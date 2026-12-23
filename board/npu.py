"""NPU access. Real: RKNNLite on the board. Mock: the FP32 ONNX on the CPU with a fake NPU latency,
so the whole server (and every notebook) can be rehearsed on a laptop."""
import re
import time
from pathlib import Path

import numpy as np

LOAD = Path("/sys/kernel/debug/rknpu/load")


def core_load():
    """How busy each NPU core is right now, in percent: {"0": 24, "1": 0, "2": 0} ({} where there is no NPU)."""
    try:
        return {c: int(p) for c, p in re.findall(r"Core(\d+):\s*(\d+)%", LOAD.read_text())}
    except OSError:
        return {}


CORE_MASKS = {"auto": 0, "0": 1, "1": 2, "2": 4, "0_1": 3, "0_1_2": 7}


def rknn_header(data: bytes):
    """Cheap sanity check of an uploaded file: magic bytes + the target platform stamped inside."""
    if data[:4] != b"RKNN":
        return {"valid": False}
    m = re.search(rb'"target_platform":\s*\[\s*"([a-z0-9]+)"', data[:4_000_000]) or \
        re.search(rb'"target_platform":\s*\[\s*"([a-z0-9]+)"', data[-4_000_000:])
    return {"valid": True, "target_platform": m.group(1).decode() if m else None}


class Model:
    """with Model(path, core="0") as m: outputs = m.infer(x)   (x: uint8 NHWC)"""

    def __init__(self, path, core="auto", mock_onnx=None):
        self.path, self.core = str(path), core
        self.cpu = self.path.endswith(".onnx")                   # FP32 reference on the board's CPU
        self.mock_onnx = None if self.cpu else mock_onnx
        t0 = time.perf_counter()
        if self.cpu or mock_onnx:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(self.path if self.cpu else mock_onnx, providers=["CPUExecutionProvider"])
            self.load_ms = self.init_ms = (time.perf_counter() - t0) * 500
            return
        from rknnlite.api import RKNNLite
        self.rk = RKNNLite(verbose=False)
        if self.rk.load_rknn(self.path) != 0:
            raise RuntimeError("load_rknn failed: is this a valid .rknn file?")
        self.load_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        if self.rk.init_runtime(core_mask=CORE_MASKS[core]) != 0:
            self.rk.release()
            raise RuntimeError("init_runtime failed: wrong target_platform, or toolkit/runtime/driver "
                               "versions do not match (see /info)")
        self.init_ms = (time.perf_counter() - t1) * 1000

    def infer(self, x):
        if self.cpu or self.mock_onnx:
            if self.mock_onnx:
                time.sleep(0.02)                                 # pretend: ~20 ms on one NPU core
            xi = np.ascontiguousarray(x).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            return self.sess.run(None, {self.sess.get_inputs()[0].name: xi})
        out = self.rk.inference(inputs=[np.ascontiguousarray(x)], data_format="nhwc")
        if out is None:
            raise RuntimeError("inference failed: check the input shape/dtype against the model")
        return out

    def sdk_version(self):
        if self.cpu or self.mock_onnx:
            return "onnxruntime (CPU)" if self.cpu else "mock"
        try:
            return self.rk.get_sdk_version()
        except Exception as e:
            return str(e)

    def close(self):
        if not (self.cpu or self.mock_onnx):
            self.rk.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def stats(ms):
    a = np.asarray(ms, np.float64)
    if a.size == 0:
        return {}
    return {"n": int(a.size), "mean": round(a.mean(), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(a.max(), 2),
            "fps": round(1000 / a.mean(), 1)}

