"""The workshop's board server: one RK3588 in the room, about 30 students on the LAN, one instructor.

    python -m board.server                                   # on the board (inside the container)
    python -m board.server --config board/config.mock.yaml   # rehearsal on a laptop: ONNX on the CPU

Students may call every endpoint, within per-address limits (see config.yaml). The NPU runs one
job at a time; the live stream yields to jobs. The instructor's key (header X-Key) lifts the limits
and is needed for the real cameras in /pipeline and for deleting models."""
import argparse
import asyncio
import base64
import hmac
import io
import json
import math
import platform
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from board import pipeline, v4l2
from board.camera import make_cameras
from board.npu import CORE_MASKS, Model, core_load, rknn_header, stats
from helpers import MEDIA, MODELS, evaluate, preprocess

app = FastAPI(title="Edge AI workshop board")
S = SimpleNamespace()             # server state, filled in by main()
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}\.(rknn|onnx)")


# ------------------------------------------------------------------ telemetry (sysfs / debugfs)
def _read(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def telemetry():
    temps = {}
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        t, v = _read(z / "type"), _read(z / "temp")
        if t and v and v.lstrip("-").isdigit():
            temps[t.replace("-thermal", "")] = round(int(v) / 1000, 1)
    freq = _read("/sys/class/devfreq/fdab0000.npu/cur_freq")
    return {"temp_c": temps, "npu_load_percent": core_load(),
            "npu_mhz": int(freq) // 1_000_000 if freq and freq.isdigit() else None}


def versions():
    rt = None
    try:
        m = re.search(rb"librknnrt version: ([0-9.]+)", Path("/usr/lib/librknnrt.so").read_bytes())
        rt = m and m.group(1).decode()
    except OSError:
        pass
    drv = re.search(r"v?([0-9.]+)", _read("/sys/kernel/debug/rknpu/version") or "")
    return {"librknnrt": rt, "rknpu_driver": drv and drv.group(1),
            "kernel": platform.release(), "arch": platform.machine(),
            "os": (re.search(r'PRETTY_NAME="([^"]+)"', _read("/host/os-release") or "") or [None, None])[1],
            "board": (_read("/proc/device-tree/model") or "").strip("\0\n ") or None}


# ------------------------------------------------------------------ limits
def is_instructor(request):
    key = S.cfg["instructor_key"]
    return bool(key) and hmac.compare_digest(request.headers.get("x-key", ""), key)


def too_many(why, retry_after):
    return HTTPException(429, why, headers={"Retry-After": str(max(1, math.ceil(retry_after)))})


@app.middleware("http")
async def limits(request: Request, call_next):
    """Token bucket per address (requests_per_minute, refilled continuously) and a body-size cap."""
    L, ip = S.cfg["limits"], request.client.host
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "Content-Length required"}, 411)
        if int(size) > L["max_upload_mb"] * 2**20:
            return JSONResponse({"detail": f"request body over {L['max_upload_mb']} MB"}, 413)
    if not is_instructor(request):
        rate, now = L["requests_per_minute"] / 60, time.monotonic()
        with S.lock:
            tokens, t = S.buckets.get(ip, (L["requests_per_minute"], now))
            tokens = min(L["requests_per_minute"], tokens + (now - t) * rate)
            if tokens < 1:
                wait = math.ceil((1 - tokens) / rate)
                return JSONResponse({"detail": "too many requests, slow down"}, 429, {"Retry-After": str(wait)})
            S.buckets[ip] = (tokens - 1, now)
    response = await call_next(request)
    if S.cfg.get("mock"):
        response.headers["X-Mock"] = "1"        # the client never records mock numbers as real ones
    return response


@contextmanager
def npu_job(request):
    """One queued-or-running job per address, a bounded queue, and one job at a time on the NPU."""
    ip, boss = request.client.host, is_instructor(request)
    with S.lock:
        if not boss and ip in S.busy:
            raise too_many("you already have a job on the board; wait for it to finish", 5)
        if not boss and S.queued >= S.cfg["limits"]["max_queue"]:
            raise too_many("the board queue is full", 10)
        S.busy.add(ip)
        S.queued += 1
    try:
        with S.npu:
            yield
    except (RuntimeError, ValueError) as e:                  # bad model, wrong input...: the caller's problem
        raise HTTPException(400, str(e))
    finally:
        with S.lock:
            S.busy.discard(ip)
            S.queued -= 1


# ------------------------------------------------------------------ models
def uploads():
    f = S.data / "owners.json"
    return json.loads(f.read_text()) if f.exists() else {}


def model_path(name):
    if NAME.fullmatch(name or "") and (MODELS / name).is_file():
        return MODELS / name
    if name in uploads():
        return S.data / name
    raise HTTPException(404, f"no model called {name!r}; GET /models lists them")


@app.get("/models")
def list_models(request: Request):
    own = uploads()
    rows = [{"name": p.name, "mb": round(p.stat().st_size / 2**20, 1), "uploaded": False}
            for p in sorted(MODELS.iterdir()) if NAME.fullmatch(p.name)]
    return rows + [{"name": n, "mb": round((S.data / n).stat().st_size / 2**20, 1), "uploaded": True,
                    "yours": o["ip"] == request.client.host} for n, o in own.items()]


@app.post("/models")
async def upload_model(request: Request, file: UploadFile = File(...)):
    name, ip, boss = Path(file.filename or "").name, request.client.host, is_instructor(request)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}\.rknn", name):
        raise HTTPException(400, "file name must look like my_model.rknn (letters, digits, _ . -)")
    data = await file.read()
    head = rknn_header(data)
    if not head["valid"]:
        raise HTTPException(400, "not an .rknn file (the first bytes are not 'RKNN')")
    if head["target_platform"] != "rk3588":
        raise HTTPException(400, f"compiled for {head['target_platform']}, this board is an rk3588" if head["target_platform"]
                            else "no target chip found in the file: is it complete?")
    with S.lock:
        own = uploads()
        if (MODELS / name).exists() or (name in own and own[name]["ip"] != ip and not boss):
            raise HTTPException(409, f"{name} is taken; pick another name")
        mine = sorted((o["t"], n) for n, o in own.items() if o["ip"] == ip and n != name)
        for _, old in mine[: max(0, len(mine) - S.cfg["limits"]["uploads_per_student"] + 1)]:
            (S.data / old).unlink(missing_ok=True)           # keep the newest few per student
            del own[old]
        (S.data / name).write_bytes(data)
        own[name] = {"ip": ip, "t": time.time()}
        (S.data / "owners.json").write_text(json.dumps(own))
    return {"name": name, "mb": round(len(data) / 2**20, 1), "replaced": [n for _, n in mine if n not in own]}


@app.delete("/models/{name}")
def delete_model(name: str, request: Request):
    if not is_instructor(request):
        raise HTTPException(403, "only the instructor can delete models")
    with S.lock:
        own = uploads()
        if name not in own:
            raise HTTPException(404, f"{name} is not an uploaded model")
        (S.data / name).unlink(missing_ok=True)
        del own[name]
        (S.data / "owners.json").write_text(json.dumps(own))
    return {"deleted": name}


# ------------------------------------------------------------------ board and camera
@app.get("/info")
def info():
    return {"mock": bool(S.cfg.get("mock")), "versions": versions(), **telemetry(),
            "cameras": {n: {"fps": round(c.fps, 1), "error": c.error, "mock": c.video == str(S.clip)}
                        for n, c in S.cams.items()},
            "jobs_queued": S.queued, "default_model": S.cfg["default_model"], "zone": S.cfg["zone"],
            "limits": S.cfg["limits"]}


def camera(name):
    if name not in S.cams:
        raise HTTPException(404, f"cameras: {sorted(S.cams)}")
    return S.cams[name]


@app.get("/snapshot")
def snapshot(request: Request, cam: str = "door", format: str = "jpg"):
    c, ip, now = camera(cam), request.client.host, time.monotonic()
    if not is_instructor(request):
        wait = S.cfg["limits"]["snapshot_interval_s"] - (now - S.last_snap.get(ip, -1e9))
        if wait > 0:
            raise too_many("one snapshot per second", wait)
        S.last_snap[ip] = now
    raw, t, _ = c.latest()
    if raw is None:
        raise HTTPException(503, f"camera {cam}: {c.error}")
    hdr = {"X-Captured": f"{t:.3f}"}
    if format == "nv12":
        buf = io.BytesIO()
        np.save(buf, np.frombuffer(raw, np.uint8).reshape(c.h * 3 // 2, c.w))
        return Response(buf.getvalue(), media_type="application/octet-stream", headers=hdr)
    if format != "jpg":
        raise HTTPException(400, "format is jpg or nv12")
    img = cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(c.h * 3 // 2, c.w), cv2.COLOR_YUV2BGR_NV12)
    return Response(cv2.imencode(".jpg", img)[1].tobytes(), media_type="image/jpeg", headers=hdr)


class Live:
    """The console view of one camera, shared by every viewer. It runs the default model only while
    somebody watches, and steps aside whenever a job wants the NPU."""

    def __init__(self, cam):
        self.cam, self.viewers, self.jpg = cam, 0, None
        threading.Thread(target=self._loop, daemon=True, name=f"live-{cam.name}").start()

    def _loop(self):
        zone = (np.asarray(self.cam.zone or S.cfg["zone"]) * pipeline.VIEW).round().astype(int).tolist()   # view pixels
        model, gate, seen, done = None, pipeline.Interlock(zone), -1, deque(maxlen=20)      # done: when the last decisions fell
        while True:
            if self.viewers == 0 or self.cam.latest()[2] == seen:
                if self.viewers == 0 and model:
                    model.close()
                    model = None
                time.sleep(0.01)
                continue
            img, taken, seen = self.cam.bgr(pipeline.VIEW)
            if img is None:
                continue
            if S.queued or not S.npu.acquire(blocking=False):
                gate.empty = 0                                   # not looking = not clear (fail-safe)
                img = pipeline.banner(img, False, "NOT CLEAR - not watching: a job has the NPU")
            else:
                try:
                    model = model or Model(model_path(S.cfg["default_model"]), "auto", S.mock_onnx)
                    x, scale, pad = preprocess(img)
                    boxes, scores = pipeline.post_fast(model.infer(x), scale, pad, img.shape, pipeline.DEFAULTS["conf"])
                    inside, clear = gate.update(boxes)
                    done.append(v4l2.now())
                    rate = (len(done) - 1) / max(done[-1] - done[0], 1e-3)
                    img = pipeline.annotate(img, boxes, scores, zone, inside, clear,
                                            f"{rate:.0f} FPS, {1000 * (done[-1] - taken):.0f} ms")
                except Exception as e:  # keep the stream alive, fail safe, and show what went wrong
                    gate.empty = 0
                    img = pipeline.banner(img, False, f"NOT CLEAR - error: {e}"[:60])
                finally:
                    S.npu.release()
            self.jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


@app.get("/stream")
async def stream(request: Request, cam: str = "door"):
    live, ip, boss = S.live[camera(cam).name], request.client.host, is_instructor(request)
    if not boss and S.streams.get(ip, 0) >= 1:
        raise too_many("one stream per student", 5)
    period = 0.03 if boss else 0.1          # students get 10 frames/s: 30 viewers must fit through one link

    async def frames():
        S.streams[ip] = S.streams.get(ip, 0) + 1
        live.viewers += 1
        try:
            last = None
            while not await request.is_disconnected():
                if live.jpg is not None and live.jpg is not last:
                    last = live.jpg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + last + b"\r\n"
                await asyncio.sleep(period)
        finally:
            live.viewers -= 1
            S.streams[ip] -= 1
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------------------------ NPU jobs
class BenchJob(BaseModel):
    model: str = ""
    runs: int = 100
    warmup: int = 10
    core: str = "auto"
    workers: int = 1        # 2 or 3: that many copies of the model at the same time, each on its own NPU core


@app.post("/bench")
def bench(request: Request, job: BenchJob):
    model, runs, warmup, core = job.model or S.cfg["default_model"], job.runs, job.warmup, job.core
    path = model_path(model)
    if not (1 <= runs <= S.cfg["limits"]["max_bench_runs"] and 0 <= warmup <= 50 and core in CORE_MASKS
            and 1 <= job.workers <= 3):
        raise HTTPException(400, f"runs 1..{S.cfg['limits']['max_bench_runs']}, warmup 0..50, workers 1..3, "
                                 f"core in {list(CORE_MASKS)}")
    if job.workers > 1 and (core != "auto" or model.endswith(".onnx")):
        raise HTTPException(400, "with several workers every copy gets its own NPU core: leave core out, use a .rknn model")
    x = preprocess(cv2.imread(str(MEDIA / "images/bus.jpg")))[0]
    start = threading.Barrier(job.workers, timeout=60)

    def work(m):
        for _ in range(warmup):
            m.infer(x)
        start.wait()                                    # all copies start together
        ms, t_start = [], time.perf_counter()
        while len(ms) < runs and time.perf_counter() < t_start + 30:     # at most 30 s, even for the slow CPU model
            t0 = time.perf_counter()
            m.infer(x)
            ms.append((time.perf_counter() - t0) * 1000)
        return ms, t_start, time.perf_counter()

    with npu_job(request), ExitStack() as stack:
        cores = [str(i) for i in range(job.workers)] if job.workers > 1 else [core]
        models = [stack.enter_context(Model(path, c, S.mock_onnx)) for c in cores]
        t_before = telemetry()["temp_c"]
        with ThreadPoolExecutor(job.workers) as pool:
            done = list(pool.map(work, models))
        samples = [v for ms, _, _ in done for v in ms]
        seconds = max(end for _, _, end in done) - min(t for _, t, _ in done)
        m = models[0]
        return {"model": model, "core": core, "workers": job.workers, "runtime": m.sdk_version(),
                "load_ms": round(m.load_ms, 1), "init_ms": round(m.init_ms, 1), "latency_ms": stats(samples),
                "images_per_s": round(len(samples) / seconds, 1), "samples_ms": [round(v, 2) for v in samples],
                "temp_c_before": t_before, "temp_c_after": telemetry()["temp_c"]}


@app.post("/infer")
def infer(request: Request, model: str = Form(...), core: str = Form("auto"), file: UploadFile = File(...)):
    path = model_path(model)
    if core not in CORE_MASKS:
        raise HTTPException(400, f"core must be one of {list(CORE_MASKS)}")
    try:
        x = np.load(file.file, allow_pickle=False)
    except Exception:
        raise HTTPException(400, "file must be a .npy array (np.save)")
    if x.dtype != np.uint8 or x.ndim != 4 or x.shape[0] != 1 or x.shape[3] != 3 or not 32 <= min(x.shape[1:3]) <= max(x.shape[1:3]) <= 1280:
        raise HTTPException(400, f"input must be uint8 of shape (1, H, W, 3), got {x.dtype} {x.shape}")
    with npu_job(request), Model(path, core, S.mock_onnx) as m:
        t0 = time.perf_counter()
        outputs = m.infer(x)
        ms = (time.perf_counter() - t0) * 1000
    buf = io.BytesIO()
    np.savez(buf, *[np.asarray(o) for o in outputs],
             info=np.array(json.dumps({"model": model, "core": core, "latency_ms": round(ms, 2)})))
    return Response(buf.getvalue(), media_type="application/octet-stream")


class EvalJob(BaseModel):
    model: str
    conf: float = 0.25


@app.post("/evaluate")
def evaluate_model(request: Request, job: EvalJob):
    """Recall and precision for people on the labelled images (media/val + media/test), on the NPU: ~10 s."""
    path = model_path(job.model)
    if job.model.endswith(".onnx"):
        raise HTTPException(400, "evaluate .onnx models on your laptop: evaluate(OnnxYolo(path))")
    if not 0.01 <= job.conf <= 0.95:
        raise HTTPException(400, "conf must be 0.01..0.95")
    with npu_job(request), Model(path, "auto", S.mock_onnx) as m:
        try:
            recall, precision, people = evaluate(m.infer, conf=job.conf)
        except IndexError:
            raise ValueError("this model does not have the nine YOLOv8 outputs")
    return {"model": job.model, "conf": job.conf, "recall": recall, "precision": precision, "people": people}


@app.post("/pipeline")
def run_pipeline(request: Request, body: dict):
    try:
        o = pipeline.validate({"zone": S.cfg["zone"], "model": S.cfg["default_model"], **body},
                              S.cfg["limits"]["max_pipeline_s"])
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    if o["source"] == "camera" and not is_instructor(request):
        raise HTTPException(403, "the live cameras are for the instructor; use source='clip'")
    path, cam = model_path(o["model"]), S.cams[next(iter(S.cams))]
    with npu_job(request):
        result, jpg = pipeline.run(o, path, S.clip, cam, S.mock_onnx)
    return {**result, "image_jpg": base64.b64encode(jpg).decode() if jpg is not None else None}


# ------------------------------------------------------------------ start
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="board/config.yaml")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    cfg = yaml.safe_load((here / "config.yaml").read_text())
    if Path(args.config).resolve() != here / "config.yaml":
        cfg.update(yaml.safe_load(Path(args.config).read_text()))     # e.g. config.mock.yaml: only what differs
    if cfg["instructor_key"] in (None, "", "CHANGE-ME"):
        print("WARNING: instructor_key is not set in board/config.yaml: nobody can lift the limits")
        cfg["instructor_key"] = None
    S.cfg, S.lock, S.npu = cfg, threading.Lock(), threading.Lock()
    S.buckets, S.busy, S.queued, S.last_snap, S.streams = {}, set(), 0, {}, {}
    S.data = Path(cfg["data_dir"]) / "models"
    S.data.mkdir(parents=True, exist_ok=True)
    S.clip = MEDIA / "clip.mp4"
    S.mock_onnx = str(MODELS / "yolov8s.onnx") if cfg.get("mock") else None
    S.cams = make_cameras(cfg, S.clip)
    S.live = {n: Live(c) for n, c in S.cams.items()}
    uvicorn.run(app, host=cfg["host"], port=cfg["port"], log_level="warning")


if __name__ == "__main__":
    main()
