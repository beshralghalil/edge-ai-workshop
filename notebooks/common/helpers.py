"""Code written during the lectures and reused in later ones.

Every function here is derived step by step in the lecture named in its section header;
this file only collects the final versions so that later lectures (and the board server)
do not have to repeat them.
"""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
MEDIA = ROOT / "media"
PERSON = 0                       # COCO class id of "person", the only class our system cares about
MODEL = "yolov8s"                # the detector of all lectures: models/<MODEL>.onnx, _fp16.rknn, _int8.rknn


# ---------------------------------------------------------------- display (all lectures)
def video(name, width=720):
    """Play one of the short looping animations from animations/videos (or another .mp4, given as a path)."""
    from IPython.display import HTML, display
    mp4 = name if isinstance(name, Path) else ROOT / "animations/videos" / f"{name}.mp4"
    if not mp4.exists():
        return display(HTML(f"<i>animation {name} not rendered (see animations/render.sh)</i>"))
    data = base64.b64encode(mp4.read_bytes()).decode()
    display(HTML(f'<video width="{width}" autoplay loop muted playsinline controls '
                 f'src="data:video/mp4;base64,{data}"></video>'))


def figure(name, width=720):
    """Show one of the still figures from animations/figures."""
    from IPython.display import Image, display
    display(Image(str(ROOT / "animations/figures" / f"{name}.png"), width=width))


def show(*images, titles=None, size=5):
    """Show BGR images side by side."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size * 0.7))
    for i, (ax, im) in enumerate(zip(np.atleast_1d(axes), images)):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap="gray")
        ax.set_axis_off()
        if titles:
            ax.set_title(titles[i])
    plt.tight_layout()
    plt.show()


def bars(values, label, unit="", digits=0, lines={}, limit=None, highlight=None, chain=False, log=False):
    """A bar chart of a dict {name: number}, first entry on top.
    lines={text: x}: vertical marks. limit: end of the axis. chain: every bar starts where the one above ends."""
    import matplotlib.pyplot as plt
    names, v = list(values), np.array(list(values.values()), float)
    left = np.cumsum(v) - v if chain else np.zeros(len(v))
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.38 * len(v) + 0.25 * bool(lines)))
    ax.barh(names, v, left=left, height=0.6, color=["#d98c3f" if n == highlight else "#5b7fa6" for n in names])
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter("{x:g}")
    else:
        ax.set_xlim(0, limit or 1.12 * max((left + v).max(), *lines.values(), 0))
    for text, x in lines.items():
        ax.axvline(x, color="#444", ls="--", lw=1.5)
        ax.text(x, 1.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="#444")
    for i, x in enumerate(v):
        ax.annotate(f"{x:.{digits}f}{unit}", (left[i] + x, i), xytext=(5, 0), textcoords="offset points", va="center",
                    bbox=dict(fc="white", ec="none", pad=1))
    ax.invert_yaxis()
    ax.set_xlabel(label)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def compare_with_camera(r, milestone):
    """Three rows: this run (the board plays a recorded video), the same version with the real camera, and our target.
    The numbers of the real camera are in media/milestones.json."""
    data = json.loads((MEDIA / "milestones.json").read_text(encoding="utf-8"))
    need, real = data["requirements"], next(m for m in data["milestones"] if m["id"] == milestone)
    walks = lambda fps, ms: f"{100 * need['walking_speed_m_s'] * (1 / fps + ms / 1000):.0f} cm"
    print(f"{'':26s}{'FPS':>8s}{'latency':>12s}{'a person walks':>18s}")
    for name, fps, ms in (("this run, recorded video", r["fps"], r["latency_ms"]["p50"]),
                          ("real camera", real["fps"], real["latency_ms"])):
        print(f"{name:26s}{fps:8.1f}{f'{ms:.0f} ms':>12s}{walks(fps, ms):>18s}")
    fps, ms = need["min_fps"], need["max_latency_ms"]
    print(f"{'target':26s}{f'>= {fps}':>8s}{f'<= {ms} ms':>12s}{'<= ' + walks(fps, ms):>18s}")


def plot_runs(ms):
    """L6: the time of every single run; the first one in red."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(range(2, len(ms) + 1), ms[1:], "o", markersize=4, color="#5b7fa6")
    ax.plot(1, ms[0], "o", markersize=7, color="#c0504d")
    ax.annotate("first run", (1, ms[0]), xytext=(0, 14), textcoords="offset points")
    ax.set_ylim(0, max(ms) * 1.3)
    ax.set_xlabel("run")
    ax.set_ylabel("time (ms)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def show_nv12(raw):
    """L9: one raw camera picture as it lies in memory: brightness above the line, colour below."""
    import matplotlib.pyplot as plt
    h, w = raw.shape[0] * 2 // 3, raw.shape[1]
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(raw[::4, ::4], cmap="gray", extent=(0, w, raw.shape[0], 0))
    ax.axhline(h, color="#d98c3f", lw=2)
    ax.text(w + 40, h / 2, f"Y: brightness\n{w} × {h}", va="center")
    ax.text(w + 40, h * 1.25, "UV: colour\nhalf the width,\nhalf the height", va="center")
    ax.set_xticks([])
    ax.set_yticks([0, h, raw.shape[0]])
    plt.tight_layout()
    plt.show()


def show_scores(x, outputs):
    """L10: the model's input, and next to it the score for "person" in every cell of the three grids."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    axes[0].imshow(x[0])
    axes[0].set_title("input")
    for ax, k in zip(axes[1:], (1, 4, 7)):
        person = outputs[k][0, PERSON]
        ax.imshow(person, vmin=0, vmax=1, cmap="magma")
        ax.set_title(f"{person.shape[0]} × {person.shape[1]} cells, best {person.max():.2f}")
    for ax in axes:
        ax.set_axis_off()
    plt.tight_layout()
    plt.show()


def plot_votes(p):
    """L10: the 16 probabilities for each of the four sides of one box."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(9, 1.9), sharey=True)
    for ax, name, q in zip(axes, ("left", "top", "right", "bottom"), p):
        ax.bar(range(16), q, color="#5b7fa6")
        ax.set_title(f"{name}: {(q * np.arange(16)).sum():.1f} cells", fontsize=10)
        ax.set_xlabel("distance in cells")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_people_inside(timeline):
    """How many people are in the zone, and in colour what the system decides."""
    import matplotlib.pyplot as plt
    t, people, inside, clear, _ = np.array(timeline, float).T
    fig, ax = plt.subplots(figsize=(9, 1.9))
    ax.step(t, inside, where="post", color="#5b7fa6", lw=2)
    for start, end, ok in zip(t, t[1:], clear):
        ax.axvspan(start, end, color="#4a9a6a" if ok else "#c0504d", alpha=0.22, lw=0)
    ax.set_yticks(range(int(inside.max()) + 2))
    ax.set_ylabel("people inside")
    ax.set_xlabel("time (s)       green: CLEAR, red: NOT CLEAR")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_latency(keeps_all, newest_only, limit=200):
    """L9: the latency of every picture in two runs of board.pipeline."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for r, name, color in [(keeps_all, "keep every picture", "#c0504d"), (newest_only, "newest picture only", "#4a9a6a")]:
        t, latency = [row[0] for row in r["timeline"]], [row[4] for row in r["timeline"]]
        ax.plot(t, latency, color=color, lw=2)
        ax.text(t[-1] + 0.1, latency[-1] + 60, f"{name}\n{r['fps']:.1f} FPS", color=color, va="bottom" if latency[-1] < 1000 else "center")
    ax.axhline(limit, color="#888", lw=1, ls="--")
    ax.text(3.2, limit + 40, f"our limit: {limit} ms", color="#666", va="bottom")
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0)
    ax.set_xlabel("moment the picture was taken (s)")
    ax.set_ylabel("latency (ms)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_clear(decisions, dt, marks):
    """L13, L15: one coloured row for each entry of decisions = {name: [CLEAR or not, every dt seconds]}.
    marks = {second: text}: vertical lines."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(decisions), 1, figsize=(9, 2.4), sharex=True)
    for ax, (name, clear) in zip(axes, decisions.items()):
        for i, ok in enumerate(clear):
            ax.axvspan(i * dt, (i + 1) * dt, color="#4a9a6a" if ok else "#c0504d", alpha=0.45, lw=0)
        for t in marks:
            ax.axvline(t, color="black", lw=1.2, ls=":")
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
    for t, text in marks.items():
        axes[0].text(t, 1.05, text, ha="center", transform=axes[0].get_xaxis_transform())
    axes[-1].set_xlabel("time (s)       green: CLEAR, red: NOT CLEAR")
    axes[-1].set_xlim(0, len(clear) * dt)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- L1: measuring time and counting work
def count_macs(onnx_path=None):
    """Multiply-accumulates of all convolutions, number of weights, and number of intermediate values."""
    import onnx
    from onnx import shape_inference
    graph = shape_inference.infer_shapes(onnx.load(onnx_path or MODELS / f"{MODEL}.onnx")).graph
    shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
             for v in list(graph.value_info) + list(graph.output)}
    weights = {w.name: list(w.dims) for w in graph.initializer}
    macs = values = 0
    for node in graph.node:
        for out in node.output:
            values += int(np.prod(shape.get(out, [0])))
        if node.op_type == "Conv":
            c_out, c_in, kh, kw = weights[node.input[1]]
            _, _, h_out, w_out = shape[node.output[0]]
            macs += h_out * w_out * c_out * c_in * kh * kw
    return macs, int(sum(np.prod(d) for d in weights.values())), values


def measure(fn, runs=20, warmup=3):
    """Run fn repeatedly and return the individual durations in milliseconds."""
    for _ in range(warmup):
        fn()
    ms = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1000)
    return np.array(ms)


class OnnxYolo:
    """The detector in FP32 on the CPU with onnxruntime: our reference ("golden") model.
    Takes the same uint8 NHWC input as the NPU model and does the /255 itself."""

    def __init__(self, path=None):
        import onnxruntime as ort
        path = path or MODELS / f"{MODEL}.onnx"
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, x):
        return self.sess.run(None, {self.input: x.transpose(0, 3, 1, 2).astype(np.float32) / 255.0})


# ---------------------------------------------------------------- L3: a model as data
def draw_graph(onnx_path, max_nodes=None):
    """Draw an ONNX graph top to bottom, like Netron: one box per operation, the weights stored in the file
    beside it, an arc on the left for every connection that skips rows."""
    import matplotlib.pyplot as plt
    import onnx
    from matplotlib.patches import FancyArrowPatch
    g = onnx.load(str(onnx_path)).graph
    nodes = list(g.node)[:max_nodes]
    weights = {w.name: "×".join(map(str, w.dims)) for w in g.initializer if np.prod(w.dims) > 1}
    dims = lambda v: "×".join(str(d.dim_value or d.dim_param) for d in v.type.tensor_type.shape.dim)
    rows = [(f"{g.input[0].name} {dims(g.input[0])}", "", True)]
    made, edges = {g.input[0].name: 0}, []
    for n in nodes:
        names = [s.name for s in onnx.defs.get_schema(n.op_type).inputs]
        side = "   ".join(f"{names[min(k, len(names) - 1)]} {weights[x]}" for k, x in enumerate(n.input) if x in weights)
        edges += [(made[x], len(rows)) for x in n.input if x in made]
        made.update({o: len(rows) for o in n.output})
        rows.append((n.op_type, side, False))
    for o in g.output:
        if o.name in made:
            edges.append((made[o.name], len(rows)))
            rows.append((f"{o.name} {dims(o)}", "", True))
    fig, ax = plt.subplots(figsize=(5, 0.32 * len(rows) + 0.4))
    for i, (label, side, io) in enumerate(rows):
        ax.text(0, -i, label, ha="center", va="center", fontsize=9, color="#222" if not io else "#555",
                weight="normal" if io else "bold",
                bbox=dict(boxstyle="round,pad=0.35" if io else "square,pad=0.35", fc="white" if io else "#dbe8f6",
                          ec="#888" if io else "#5b7fa6"))
        ax.text(0.55, -i, side, ha="left", va="center", fontsize=8, color="#9a6a00")
    for a, b in edges:
        straight = b == a + 1
        ax.add_patch(FancyArrowPatch((0 if straight else -0.24, -a - 0.28 * straight),
                                     (0 if straight else -0.24, -b + 0.28 * straight),
                                     connectionstyle=f"arc3,rad={0 if straight else 0.5 / (b - a) ** 0.5}",
                                     arrowstyle="-|>", mutation_scale=8, color="#888", lw=1, shrinkA=0, shrinkB=0))
    if max_nodes and max_nodes < len(g.node):
        ax.text(0, -len(rows) + 0.3, "⋮", ha="center", va="center", fontsize=14, color="#888")
    ax.set_xlim(-1.5, 2.4)
    ax.set_ylim(-len(rows) + 0.2, 0.6)
    ax.set_axis_off()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- L4: compiling
@contextlib.contextmanager
def full_log(path):
    """Collect everything the RKNN toolkit prints in a file, also its C++ part, which Jupyter does not catch."""
    import ctypes
    import logging
    import sys
    if os.name == "nt":                                      # Windows: compiler.py stands in, there is no C++ part
        with open(path, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            yield
        return
    handlers = [h for name in list(logging.root.manager.loggerDict) + [None] for h in logging.getLogger(name).handlers
                if isinstance(h, logging.StreamHandler)]
    streams, out, fds = [h.stream for h in handlers], (sys.stdout, sys.stderr), (os.dup(1), os.dup(2))
    with open(path, "w", encoding="utf-8") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        sys.stdout = sys.stderr = f
        for h in handlers:
            h.stream = f
        try:
            yield
        finally:
            f.flush()
            ctypes.CDLL(None).fflush(None)
            for h, s in zip(handlers, streams):
                h.stream = s
            sys.stdout, sys.stderr = out
            for fd, copy in zip((1, 2), fds):
                os.dup2(copy, fd)
                os.close(copy)
            for f in Path().glob("check[0-9]_*.onnx"):       # working files of RKNN(verbose=True), 45 MB each
                f.unlink()


def read_layers(log_path):
    """The layer table of the compiler log: [(operator, "NPU" or "CPU", input shapes, output shape), ...]"""
    return re.findall(r"RKNN: \[[\d:.]+\] +\d+ +(\S+) +\S+ +(NPU|CPU) +(\S+) +(\S+)", Path(log_path).read_text(encoding="utf-8"))


def cosine(a, b):
    """1.0 = the two tensors point in exactly the same direction (same values up to a common factor)."""
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------------------------------------------------------- L8: preprocessing
def letterbox(img, size=640, pad_value=114):
    """Scale to fit a size x size square without distortion, pad the rest.
    Returns the square image, the scale factor and the padding (pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), pad_value, np.uint8)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, scale, (pad_x, pad_y)


def preprocess(bgr, size=640):
    """Camera frame (BGR) -> model input: letterboxed, RGB, uint8, shape (1, size, size, 3)."""
    sq, scale, pad = letterbox(bgr, size)
    return cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)[None], scale, pad


def unletterbox(boxes, scale, pad, w, h):
    """Boxes in network pixels -> boxes in camera-frame pixels."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = ((b[:, [0, 2]] - pad[0]) / scale).clip(0, w - 1)
    b[:, [1, 3]] = ((b[:, [1, 3]] - pad[1]) / scale).clip(0, h - 1)
    return b


def profile_steps(function, picture, rounds=10):
    """Run function(picture, step) several times. Inside it, step(name, result) notes how long the step took and how much it wrote.
    Returns {step: median ms}, {step: MB} and the last result."""
    ms, mb = {}, {}
    for _ in range(rounds):
        start = time.perf_counter()

        def step(name, result):
            nonlocal start
            ms.setdefault(name, []).append((time.perf_counter() - start) * 1000)
            mb[name] = result.nbytes / 1e6
            start = time.perf_counter()

        result = function(picture, step)
    return {name: np.median(v) for name, v in ms.items()}, mb, result


# ---------------------------------------------------------------- L10: from the output of the model to boxes
def decode(outputs, conf=0.25, size=640):
    """The 9 YOLOv8 output tensors (3 scales x [box 64ch, class 80ch, class-sum 1ch])
    -> person boxes (N, 4) in network pixels and their scores (N,)."""
    bins = np.arange(16, dtype=np.float32).reshape(1, 16, 1)
    boxes, scores = [], []
    for i in range(3):
        box, cls = (np.asarray(outputs[3 * i + k], np.float32)[0] for k in range(2))
        stride = size // box.shape[1]
        ys, xs = np.nonzero(cls[PERSON] >= conf)            # only cells that are confident about a person
        if ys.size == 0:
            continue
        logits = box[:, ys, xs].reshape(4, 16, -1)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)                        # softmax over the 16 distance bins
        d = (p * bins).sum(1)                               # expected distance per side, in cells
        cx, cy = xs + 0.5, ys + 0.5
        boxes.append(np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], 1) * stride)
        scores.append(cls[PERSON, ys, xs])
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    return np.concatenate(boxes), np.concatenate(scores)


def iou(box, boxes):
    """Intersection over union of one box (4,) with many boxes (N, 4)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.45):
    """Keep the best box, drop the boxes that overlap it by more than iou_thr, repeat.
    Returns the indices of the kept boxes."""
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        order = order[1:][iou(boxes[i], boxes[order[1:]]) <= iou_thr]
    return np.array(keep, np.int64)


def detect_people(outputs, scale, pad, frame_shape, conf=0.25, iou_thr=0.45):
    """Model outputs -> person boxes in camera-frame pixels and their scores."""
    b, s = decode(outputs, conf)
    k = nms(b, s, iou_thr)
    return unletterbox(b[k], scale, pad, frame_shape[1], frame_shape[0]), s[k]


def feet(boxes):
    """The point a person stands on: bottom centre of the box. This is what we test against the zone."""
    b = np.asarray(boxes).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], 1)


def in_zone(points, zone):
    """True for every (x, y) point that lies inside the zone polygon [(x, y), ...]."""
    poly = np.asarray(zone, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in points], bool)


def draw(bgr, boxes, scores=None, zone=None, inside=None):
    """Draw the zone and the person boxes (red if inside the zone, green otherwise)."""
    img = bgr.copy()
    t = max(1, round(img.shape[1] / 600))
    if zone is not None:
        cv2.polylines(img, [np.asarray(zone, np.int32)], True, (0, 200, 255), t + 1)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes).reshape(-1, 4).astype(int)):
        col = (60, 60, 255) if inside is not None and inside[i] else (60, 200, 60)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, t + 1)
        if scores is not None:
            cv2.putText(img, f"{scores[i]:.2f}", (x1 + 2, max(15 * t, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, col, t, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- L5: is it still accurate?
def load_labels(txt, w, h):
    """YOLO label file (class cx cy w h, normalised) -> person boxes in pixels."""
    a = np.loadtxt(txt, ndmin=2) if Path(txt).read_text().strip() else np.zeros((0, 5))
    a = a[a[:, 0] == PERSON]
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def count_hits(pred, truth, thr=0.5):
    """Number of true boxes matched one-to-one by a predicted box with IoU >= thr."""
    used, hits = set(), 0
    for b in pred:
        if len(truth) == 0:
            break
        ious = iou(b, truth)
        ious[list(used)] = 0
        j = int(ious.argmax())
        if ious[j] >= thr:
            used.add(j)
            hits += 1
    return hits


def recall_precision(preds, truths, thr=0.5):
    """Over a whole dataset: recall = found people / all people, precision = correct boxes / all boxes."""
    hits = sum(count_hits(p, t, thr) for p, t in zip(preds, truths))
    n_true = sum(len(t) for t in truths)
    n_pred = sum(len(p) for p in preds)
    return hits / max(n_true, 1), hits / max(n_pred, 1)


def evaluate(model, splits=("val", "test"), conf=0.25):
    """Recall, precision and number of people on our labelled images. model: x -> outputs (laptop or board)."""
    preds, truths = [], []
    for split in splits:
        for path in sorted((MEDIA / split / "images").glob("*.jpg")):
            img = cv2.imread(str(path))
            x, scale, pad = preprocess(img)
            preds.append(detect_people(model(x), scale, pad, img.shape, conf)[0])
            truths.append(load_labels(MEDIA / split / "labels" / f"{path.stem}.txt", img.shape[1], img.shape[0]))
    return (*recall_precision(preds, truths), sum(len(t) for t in truths))


# ---------------------------------------------------------------- L9, L15: the recorded room as camera frames
def to_nv12(bgr, w, h):
    """A video frame -> NV12 at the camera's size (centre-cropped to its aspect ratio first)."""
    sh, sw = bgr.shape[:2]
    cw = min(sw, round(sh * w / h))
    bgr = bgr[:, (sw - cw) // 2:(sw - cw) // 2 + cw]
    sh, sw = bgr.shape[:2]
    sh, sw = sh // 2 * 2, sw // 2 * 2
    yuv = cv2.cvtColor(np.ascontiguousarray(bgr[:sh, :sw]), cv2.COLOR_BGR2YUV_I420)
    u = yuv[sh:sh * 5 // 4].reshape(sh // 2, sw // 2)
    v = yuv[sh * 5 // 4:].reshape(sh // 2, sw // 2)
    uv = cv2.merge([cv2.resize(u, (w // 2, h // 2)), cv2.resize(v, (w // 2, h // 2))])   # U, V interleaved
    return np.concatenate([cv2.resize(yuv[:sh], (w, h)).ravel(), uv.ravel()])


ZONE = [[587, 1120], [2293, 1067], [2559, 1919], [267, 1919]]        # the protected area, in camera pixels


def test_run(monitor, rate=5):
    """Lecture 15: the recorded room, 17 seconds, `rate` frames per second; the camera is silent from 3.0 to 4.0 s.
    Calls monitor.picture(t, nv12) for every frame and asks monitor.clear(now) 25 times per second."""
    someone = lambda t: t < 0.95 or 5.75 <= t < 12.95                 # people in the zone, checked by hand
    silent = lambda t: 3.0 <= t < 4.0
    cap = cv2.VideoCapture(str(MEDIA / "clip.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 75)                              # the clip fades in from black
    empty, last, right, yours = 0, -9.0, [], []
    for tick in range(425):
        now, frame = tick / 25, cap.read()[1]
        if tick % (25 // rate) == 0 and not silent(now):
            empty = 0 if someone(now) or now - last > 0.5 else empty
            empty, last = empty + (not someone(now)), now
            monitor.picture(now, to_nv12(frame, 2560, 1920).reshape(2880, 2560))
        right.append(empty >= 5 and now - last <= 0.5)
        yours.append(bool(monitor.clear(now)))
    right, yours = np.array(right), np.array(yours)
    judged = np.ones(len(right), bool)                                # a quarter of a second around each change is free
    for change in np.flatnonzero(np.diff(right)):
        judged[max(change - 6, 0):change + 8] = False
    dangerous, needless = (yours & ~right & judged), (~yours & right & judged)

    plot_clear({"expected": right, "yours": yours}, 1 / 25,
               {3.0: "camera silent", 5.8: "person enters", 13.0: "person leaves"})
    print(f"dangerous: {dangerous.sum() / 25:4.1f} s  (CLEAR although it must not be; allowed: 0)")
    print(f"needless:  {needless.sum() / 25:4.1f} s  (NOT CLEAR without a reason; allowed: 1)")
    passed = not dangerous.any() and needless.sum() <= 25
    print("PASSED" if passed else "FAILED")
    return passed


# ---------------------------------------------------------------- board client (all lectures)
class Board:
    """The one RK3588 board in the room.

        board = Board()          # gives the answers recorded on our board (media/recorded/): works everywhere
        board.connect()          # from now on every call runs on the real board, and its answers are recorded"""
    record_mock = False      # answers of a mock board (a laptop) must never overwrite the real recordings

    def __init__(self, url=None, key=None, cache=MEDIA / "recorded"):
        self.url = (url or os.environ.get("EDGE_BOARD", "http://192.168.1.197:8554")).rstrip("/")
        self.key = key or os.environ.get("EDGE_KEY", "")
        self.cache = Path(cache)
        self.live = self.told = False

    def connect(self):
        """Use the real board from now on."""
        self.live = True
        print(f"connected to the real board: {self.info()['versions']['board']} at {self.url}")

    def info(self):
        """Software versions, temperatures, NPU load, cameras and the limits that apply to you."""
        return self._call("info", "GET", "/info")

    def models(self):
        return self._call("models", "GET", "/models")

    def snapshot(self, cam="door", format="jpg"):
        """The newest camera frame: a BGR image, or with format="nv12" the raw (h*3/2, w) NV12 bytes."""
        return self._call("snapshot", "GET", "/snapshot", {"cam": cam, "format": format},
                          "jpg" if format == "jpg" else "npy", params={"cam": cam, "format": format})

    def upload(self, path):
        """Put your compiled .rknn model on the board (it keeps your 3 newest)."""
        data = Path(path).read_bytes()
        return self._call("upload", "POST", "/models", {"name": Path(path).name, "bytes": _digest(data)},
                          files={"file": (Path(path).name, data)})

    def bench(self, model, runs=100, core="auto", warmup=10, workers=1):
        """Time `runs` inferences of a model on the NPU (or the board CPU for an .onnx model).
        workers=3: three copies of the model at the same time, one per NPU core."""
        job = {"model": model, "runs": runs, "core": core, "warmup": warmup, **({"workers": workers} if workers > 1 else {})}
        return self._call("bench", "POST", "/bench", job, json=job)

    def evaluate(self, model, conf=0.25):
        """(recall, precision, people) of a .rknn model on our 96 labelled images, on the NPU."""
        r = self._call("evaluate", "POST", "/evaluate", {"model": model, "conf": conf}, json={"model": model, "conf": conf})
        return r["recall"], r["precision"], r["people"]

    def infer(self, model, x, core="auto"):
        """Run one input (uint8, shape (1, H, W, 3)) on the board. Returns (outputs, info)."""
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(x, np.uint8))
        z = self._call("infer", "POST", "/infer", {"model": model, "core": core, "x": _digest(buf.getvalue())},
                       "npz", data={"model": model, "core": core}, files={"file": ("x.npy", buf.getvalue())})
        return [z[f"arr_{i}"] for i in range(len(z.files) - 1)], json.loads(str(z["info"]))

    def pipeline(self, **opts):
        """Run the monitoring pipeline on the board for a few seconds (options: see board/pipeline.py).
        Returns the measurements; result["image"] is the last annotated frame."""
        r = self._call("pipeline", "POST", "/pipeline", opts, json=opts)
        if r.get("image_jpg"):
            r["image"] = cv2.imdecode(np.frombuffer(base64.b64decode(r.pop("image_jpg")), np.uint8), cv2.IMREAD_COLOR)
        return r

    def watch(self, cam="door", width=720):
        """ClearRoom at work: camera, people, zone, decision. cam="backup" is a video of a hospital corridor.
        Without the real board you see a recording of the board watching that video."""
        from IPython.display import HTML, display
        if not self.live:
            print("(recorded on our board)")
            return video(MEDIA / "live_backup.mp4", width)
        display(HTML(f'<img src="{self.url}/stream?cam={cam}" width="{width}">'))

    # -- plumbing: replay recorded answers, or ask the real board (wait while it is busy) and record what it says
    def _call(self, name, verb, path, args=None, kind="json", **request):
        file = self.cache / f"{name}-{_digest(json.dumps(args, sort_keys=True).encode())}.{kind}"
        if not self.live:
            return self._replay(file, kind)
        import requests
        for _ in range(10):
            try:
                r = requests.request(verb, self.url + path, headers={"X-Key": self.key}, timeout=(3, 600), **request)
            except requests.ConnectionError:
                self.live = False
                raise RuntimeError(f"The board at {self.url} does not answer. Check the network, or leave out "
                                   f"board.connect() to work with recorded answers.") from None
            if r.status_code != 429:
                break
            wait = min(int(r.headers.get("Retry-After", 5)), 60)
            print(f"board busy ({r.json().get('detail')}), trying again in {wait} s")
            time.sleep(wait)
        error = None
        if not r.ok:
            detail = r.json().get("detail") if "json" in r.headers.get("content-type", "") else r.text[:200]
            error = f"the board answered {r.status_code}: {detail}"
        if (self.record_mock or not r.headers.get("X-Mock")) and (r.ok or 400 <= r.status_code < 429):
            self._record(file, r.content if r.ok else error.encode(), r.ok)
        if error:
            raise RuntimeError(error)
        return _parse(r.content, kind)

    def _record(self, file, content, ok):
        """Answers are kept as they came; refusals (wrong file, wrong shape) as text in <name>.error."""
        refused = file.with_suffix(".error")
        if not ok and file.exists():
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        (file if ok else refused).write_bytes(content)
        if ok:
            refused.unlink(missing_ok=True)
        index = self.cache / "recorded.json"
        dates = json.loads(index.read_text()) if index.exists() else {}
        dates[file.name] = time.strftime("%Y-%m-%d %H:%M")
        index.write_text(json.dumps(dates, indent=1, sort_keys=True))

    def _replay(self, file, kind):
        refused = file.with_suffix(".error")
        if not file.exists() and not refused.exists():
            raise RuntimeError("There is no recorded answer for this call. It needs the real board: "
                               "uncomment the line with board.connect().")
        if not self.told:
            index = self.cache / "recorded.json"
            date = json.loads(index.read_text()).get(file.name, "?")[:10] if index.exists() else "?"
            print(f"(recorded on our board, {date}; for the real board uncomment board.connect())")
            self.told = True
        if not file.exists():
            raise RuntimeError(refused.read_text(encoding="utf-8"))
        return _parse(file.read_bytes(), kind)


def _digest(data):
    return hashlib.sha1(data).hexdigest()[:12]


def _parse(content, kind):
    if kind == "json":
        return json.loads(content)
    if kind == "jpg":
        return cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    return np.load(io.BytesIO(content), allow_pickle=False)

def show_code(path, style="monokai"):
    from IPython.display import HTML
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer
    fmt = HtmlFormatter(
        style=style,
        noclasses=True,  # inline colors, so they don't affect other outputs
        cssstyles="color: #f8f8f2; padding: 12px; border-radius: 4px;",
    )
    return HTML(highlight(path.read_text(encoding="utf-8"), PythonLexer(), fmt))