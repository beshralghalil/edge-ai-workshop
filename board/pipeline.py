"""The monitoring pipeline, in the variants the lectures compare.

camera -> copy -> preprocess (colour, size) -> NPU -> postprocess (people, zone, decision) -> draw

Frames come from the camera driver (or a clip that behaves like it: NV12, 2560 x 1920, 15 FPS, a queue of
4 buffers). Run one frame after the other, or as threads joined by queues. Every stage is timed, and every
frame carries the camera's timestamp: latency = how old the frame is when the decision is made, including
the time it waited in the driver's queue."""
import contextlib
import queue
import threading
import time

import cv2
import numpy as np
import psutil

from board import v4l2
from board.camera import ClipCapture, nv12_resize, nv12_to_bgr
from board.npu import Model, core_load, stats
from helpers import detect_people, draw, feet, in_zone, nms, unletterbox

DEFAULTS = dict(model="yolov8s_int8.rknn", pre="fast", post="fast", capture="oldest", view="auto", mode="sequential",
                workers=1, queue="drop", source="clip", seconds=8, realtime=True, conf=0.25, zone=None)
CHOICES = dict(pre={"naive", "fast", "rga"}, post={"naive", "fast"}, capture={"oldest", "newest"},
               view={"auto", "full", "half"},
               mode={"sequential", "threaded"}, queue={"unbounded", "drop"}, source={"clip", "camera"})
CLEAR_AFTER = 5          # consecutive frames with nobody in the zone before the interlock reports CLEAR
VIEW = 0.5               # the console view: half the camera's size (view="auto": the naive version shows the full frame)
# The RGA is not driven from Python here (no librga in the image), so pre="rga" is EMULATED: the CPU makes
# the same pictures straight from the driver's buffer (no copy), and the stage lasts as long as the RGA job.
# 7.3 ms = one RGA job with three outputs (two of them full-size RGB) from an ISP frame, measured on this
# board in a production pipeline. Ours has two outputs, so this is on the safe side.
RGA_MS = 7.3


def validate(opts, max_seconds=10):
    unknown = set(opts) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    o = dict(DEFAULTS, **opts)
    for k, allowed in CHOICES.items():
        if o[k] not in allowed:
            raise ValueError(f"{k} must be one of {sorted(allowed)}")
    o["workers"] = int(np.clip(o["workers"], 1, 3))
    o["seconds"] = float(np.clip(o["seconds"], 1, max_seconds))
    o["conf"] = float(np.clip(o["conf"], 0.05, 0.95))
    o["realtime"] = bool(o["realtime"])
    z = np.asarray(o["zone"], np.float32)
    if z.ndim != 2 or z.shape[1] != 2 or not 3 <= len(z) <= 32:
        raise ValueError("zone must be a list of 3 to 32 [x, y] points")
    o["zone"] = z.round().astype(int).tolist()
    return o


# ------------------------------------------------------------------ preprocessing: two pictures per frame
# x: the model's input (640 x 640 RGB, letterboxed), view: the console's picture (BGR)
def pre_naive(nv12, w, h, stride, vs=1.0):
    """Correct but wasteful: the whole frame to BGR, float32 everywhere, numpy padding, a copying colour swap."""
    img = nv12_to_bgr(nv12, w, h, stride=stride)            # 2560 x 1920 x 3
    f = img.astype(np.float32) / 255.0                      # 4x the bytes of the frame
    s = min(640 / w, 640 / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(f, (nw, nh))
    px, py = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.pad(r, ((py, 640 - nh - py), (px, 640 - nw - px), (0, 0)), constant_values=114 / 255)
    rgb = canvas[:, :, ::-1].copy()                         # BGR -> RGB by copying
    view = img if vs == 1.0 else cv2.resize(img, (int(w * vs), int(h * vs)))
    return np.expand_dims((rgb * 255.0).round().astype(np.uint8), 0), s, (px, py), view


def pre_fast(nv12, w, h, stride, vs=VIEW):
    """Shrink first, then convert colour on the small picture; one pass each, no floats."""
    yuv = nv12.reshape(-1, stride)[: h * 3 // 2, :w]
    s = min(640 / w, 640 / h)
    nw, nh = int(round(w * s)) // 2 * 2, int(round(h * s)) // 2 * 2
    small = cv2.cvtColor(nv12_resize(yuv, w, h, nw, nh), cv2.COLOR_YUV2RGB_NV12)
    top, left = (640 - nh) // 2, (640 - nw) // 2
    x = cv2.copyMakeBorder(small, top, 640 - nh - top, left, 640 - nw - left, cv2.BORDER_CONSTANT,
                           value=(114, 114, 114))[None]
    view = nv12_to_bgr(nv12, w, h, vs, stride)
    return x, s, (left, top), view


def pre_rga(nv12, w, h, stride, vs=VIEW):
    """Zero-copy: the RGA reads the camera's buffer and writes both pictures in one job (emulated, see RGA_MS).
    The stand-in only picks every k-th pixel (cheap even at low CPU clocks), then waits out the RGA's time."""
    t0 = time.perf_counter()
    yuv = nv12.reshape(-1, stride)[: h * 3 // 2, :w]
    s = min(640 / w, 640 / h)
    k = max(1, round(1 / s))
    small = cv2.cvtColor(nv12_decimate(yuv, w, h, k), cv2.COLOR_YUV2RGB_NV12)
    nh, nw = small.shape[:2]
    top, left = (640 - nh) // 2, (640 - nw) // 2
    x = cv2.copyMakeBorder(small, top, 640 - nh - top, left, 640 - nw - left, cv2.BORDER_CONSTANT,
                           value=(114, 114, 114))[None]
    view = cv2.cvtColor(nv12_decimate(yuv, w, h, round(1 / vs)), cv2.COLOR_YUV2BGR_NV12)
    time.sleep(max(0.0, RGA_MS / 1000 - (time.perf_counter() - t0)))
    return x, nw / w, (left, top), view


def nv12_decimate(yuv, w, h, k):
    """Every k-th pixel of an NV12 picture, as a smaller NV12 picture (no filtering: a stand-in, not a resize)."""
    y = yuv[:h:k, ::k][: h // k // 2 * 2, : w // k // 2 * 2]
    uv = yuv[h:].reshape(h // 2, w // 2, 2)[::k, ::k][: y.shape[0] // 2, : y.shape[1] // 2]
    return np.vstack([y, uv.reshape(y.shape[0] // 2, y.shape[1])])


# ------------------------------------------------------------------ postprocessing
def post_naive(outputs, scale, pad, shape, conf):
    """Correct but wasteful: decode every cell of every grid, then a Python loop over all of them."""
    boxes, scores = [], []
    for i in range(3):
        box, cls = outputs[3 * i][0], outputs[3 * i + 1][0]
        H, W = box.shape[1:]
        stride = 640 // H
        d = box.reshape(4, 16, H, W)
        e = np.exp(d - d.max(1, keepdims=True))
        dist = ((e / e.sum(1, keepdims=True)) * np.arange(16).reshape(1, 16, 1, 1)).sum(1)
        for y in range(H):
            for x in range(W):
                if cls[0, y, x] >= conf:
                    cx, cy = x + 0.5, y + 0.5
                    boxes.append([(cx - dist[0, y, x]) * stride, (cy - dist[1, y, x]) * stride,
                                  (cx + dist[2, y, x]) * stride, (cy + dist[3, y, x]) * stride])
                    scores.append(float(cls[0, y, x]))
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    b, s = np.array(boxes, np.float32), np.array(scores, np.float32)
    k = nms(b, s, 0.45)
    return unletterbox(b[k], scale, pad, shape[1], shape[0]), s[k]


def post_fast(outputs, scale, pad, shape, conf):
    return detect_people(outputs, scale, pad, shape, conf)


# ------------------------------------------------------------------ the decision
class Interlock:
    """NOT CLEAR as soon as one person stands in the zone; CLEAR only after the zone has been empty
    for CLEAR_AFTER frames in a row. Starts NOT CLEAR: until we have looked, we do not know."""

    def __init__(self, zone):
        self.zone, self.empty = zone, 0

    def update(self, boxes):
        inside = in_zone(feet(boxes), self.zone) if len(boxes) else np.zeros(0, bool)
        self.empty = 0 if inside.any() else self.empty + 1
        return inside, self.empty >= CLEAR_AFTER


def banner(img, clear, text=None, right=""):
    """The console's view: the CLEAR / NOT CLEAR state as a bar across the top of the frame."""
    h = max(28, img.shape[0] // 16)
    col = (60, 160, 60) if clear else (40, 40, 200)
    cv2.rectangle(img, (0, 0), (img.shape[1], h), col, -1)
    text = text or ("CLEAR - beam may start" if clear else "NOT CLEAR - beam locked")
    cv2.putText(img, text, (12, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 40, (255, 255, 255), 2, cv2.LINE_AA)
    width = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, h / 40, 2)[0][0]
    cv2.putText(img, right, (img.shape[1] - width - 12, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 40, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def annotate(img, boxes, scores, zone, inside, clear, right=""):
    return banner(draw(img, boxes, scores, zone, inside), clear, right=right)


# ------------------------------------------------------------------ queues
class LatestQueue:
    """drop=True: when full, throw away the OLDEST item (live video: only the newest frame matters).
    drop=False: when full, the producer waits (file processing: no frame may be lost)."""

    def __init__(self, maxsize, drop, stop):
        self.q, self.drop, self.stop = queue.Queue(maxsize), drop, stop

    def put(self, item):
        while not self.drop and not self.stop.is_set():
            try:
                return self.q.put(item, timeout=0.2)
            except queue.Full:
                pass
        while not self.stop.is_set():
            try:
                return self.q.put_nowait(item)
            except queue.Full:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass

    def get(self):
        return self.q.get(timeout=0.2)


# ------------------------------------------------------------------ the runner
def run(o, model_path, clip, cam=None, mock_onnx=None):
    """o: validated options. Returns the measurements and the last annotated frame as JPEG bytes."""
    T = {k: [] for k in ("capture", "frame_age", "copy", "rga", "pre", "npu", "post", "draw", "latency", "arrival")}
    timeline, last, seqs = [], {}, []
    cores = ["0", "1", "2"][: o["workers"]] if o["mode"] == "threaded" else ["auto"]
    models = [Model(model_path, c, mock_onnx) for c in cores]
    w, h = (cam.w, cam.h) if cam else (2560, 1920)
    gate, zone = Interlock(o["zone"]), np.asarray(o["zone"], np.float32)
    pre_fn = pre_naive if o["pre"] == "naive" else pre_fast
    vs = 1.0 if o["view"] == "full" or (o["view"] == "auto" and o["pre"] == "naive") else VIEW
    post_fn = post_naive if o["post"] == "naive" else post_fast
    ms = lambda t0: (time.perf_counter() - t0) * 1000
    stop, errors = threading.Event(), []
    if o["source"] == "camera":
        source = cam.stream()
    else:
        source = ClipCapture(clip, w, h, paced=o["realtime"])

    def capture(cap):
        t0 = time.perf_counter()
        buf, ts, seq = cap.get(newest=o["capture"] == "newest")
        T["capture"].append(ms(t0))
        T["frame_age"].append((v4l2.now() - ts) * 1000)       # how long it waited before we took it
        seqs.append(seq)
        T["arrival"].append(v4l2.now())
        fr, t0 = {"ts": ts}, time.perf_counter()
        if o["pre"] == "rga":                                 # the RGA reads the driver's buffer: no copy
            fr["x"], fr["scale"], fr["pad"], fr["view"] = pre_rga(np.frombuffer(buf, np.uint8), w, h, cap.stride, vs)
            T["rga"].append(ms(t0))
        else:                                                 # copy it out, so the buffer can go back
            fr["nv12"], fr["stride"] = np.frombuffer(buf, np.uint8).copy(), cap.stride
            T["copy"].append(ms(t0))
        del buf
        cap.release()
        return fr

    def pre(fr):
        if "nv12" in fr:
            t0 = time.perf_counter()
            fr["x"], fr["scale"], fr["pad"], fr["view"] = pre_fn(fr.pop("nv12"), w, h, fr["stride"], vs)
            T["pre"].append(ms(t0))
        return fr

    def npu(fr, m):
        t0 = time.perf_counter()
        fr["out"] = m.infer(fr["x"])
        T["npu"].append(ms(t0))
        return fr

    def post_and_draw(fr):
        t0 = time.perf_counter()
        boxes, scores = post_fn(fr["out"], fr["scale"], fr["pad"], (h, w), o["conf"])
        inside, clear = gate.update(boxes)                   # the decision (one post thread: frames in order)
        T["post"].append(ms(t0))
        T["latency"].append((v4l2.now() - fr["ts"]) * 1000)  # age of the frame the decision is based on
        timeline.append([round(fr["ts"] - t_start, 3), len(boxes), int(inside.sum()), bool(clear), round(T["latency"][-1])])
        t1 = time.perf_counter()                             # draw + JPEG = what the console display costs
        view = fr["view"]
        k = view.shape[1] / w
        img = annotate(view, boxes * k, scores, (zone * k).round().astype(int).tolist(), inside, clear)
        last["jpg"] = cv2.imencode(".jpg", img)[1]
        T["draw"].append(ms(t1))

    loads = []

    def watch_npu():
        stop.wait(2)                                         # the driver's figure still contains the job before us
        while not stop.wait(0.5):
            loads.append(core_load())

    watcher = threading.Thread(target=watch_npu, daemon=True)
    watcher.start()
    t_start = v4l2.now()
    psutil.cpu_percent()                                     # starts the CPU-usage measurement window
    try:
        with source as cap:
            if o["mode"] == "sequential":
                while v4l2.now() - t_start < o["seconds"]:
                    post_and_draw(npu(pre(capture(cap)), models[0]))
            else:
                size = 300 if o["queue"] == "unbounded" else 1      # 300 frames = "unbounded" with a memory cap
                qs = [LatestQueue(size, o["queue"] == "drop" and o["realtime"], stop) for _ in range(3)]

                def loop(step):
                    def body():
                        try:
                            while not stop.is_set():
                                try:
                                    step()
                                except queue.Empty:
                                    pass
                        except Exception as e:      # a crashed stage must stop the pipeline, not hang it
                            errors.append(repr(e))
                            stop.set()
                    return threading.Thread(target=body, daemon=True)

                threads = [loop(lambda: qs[0].put(capture(cap))),
                           loop(lambda: qs[1].put(pre(qs[0].get()))),
                           loop(lambda: post_and_draw(qs[2].get()))]
                threads += [loop(lambda m=m: qs[2].put(npu(qs[1].get(), m))) for m in models]
                for th in threads:
                    th.start()
                while v4l2.now() - t_start < o["seconds"] and not stop.is_set():
                    time.sleep(0.05)
                stop.set()
                for th in threads:
                    th.join(timeout=2)
                if errors:
                    raise RuntimeError(f"pipeline stage crashed: {errors[0]}")
    finally:
        stop.set()
        for m in models:
            m.close()
    arrival, done = T.pop("arrival"), len(T["latency"])
    elapsed = v4l2.now() - (arrival[0] if arrival else t_start)     # opening the camera (up to 1.5 s) is not frame rate
    produced = seqs[-1] - seqs[0] + 1 if seqs else 0
    result = {"options": o, "frames_done": done, "frames_from_camera": produced,
              "dropped": max(0, produced - done), "fps": round(done / elapsed, 1),
              "latency_ms": stats(T.pop("latency")), "stages_ms": {k: stats(v) for k, v in T.items() if v},
              "cpu_percent": psutil.cpu_percent(),
              "npu_percent": {c: round(float(np.mean([v[c] for v in loads])), 1) for c in (loads[0] if loads else {})},
              "timeline": sorted(timeline),
              "timeline_columns": ["t_s", "people", "in_zone", "clear", "latency_ms"]}
    if o["pre"] == "rga":
        result["emulated"] = {"rga_ms": RGA_MS, "note": "RGA job time measured on this board; the CPU computes "
                              "the same pictures meanwhile (no librga in the image)"}
    return result, last.get("jpg")
