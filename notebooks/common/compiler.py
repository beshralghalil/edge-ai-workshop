"""Takes the place of Rockchip's compiler where it cannot be installed: Windows, macOS, Python 3.13 and newer, Google Colab.
start.py puts it behind `from rknn.api import RKNN`, so the notebooks look the same on every computer.

* The settings of Lectures 4, 5 and 7: you get the file and the log that the real compiler wrote on our computer.
* Any other settings (your own experiments) need the real compiler. On Linux, and so in Google Colab, it is installed
  the first time you need it, in an environment of its own with Python 3.12."""
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from helpers import MEDIA, MODELS, preprocess

RECORDED = MEDIA / "recorded/compiler"          # written by `uv run python notebooks/common/compiler.py`
ENV = Path("compiler")                          # the real compiler, in notebooks/work/
CAN_INSTALL = sys.platform == "linux" and platform.machine() == "x86_64"

JOB = """
import json, sys
import numpy as np
from rknn.api import RKNN
job = json.loads(sys.argv[1])
rknn = RKNN(verbose=job["verbose"])
failed = (rknn.config(**job["config"]) or rknn.load_onnx(**job["onnx"]) or rknn.build(**job["build"])
          or rknn.export_rknn("compiler/out.rknn"))
if not failed and job["run"] is not None:
    x = np.load("compiler/in.npz")
    failed = rknn.init_runtime()
    np.savez("compiler/out.npz", *rknn.inference(inputs=[x[k] for k in x.files], **job["run"]))
sys.exit(1 if failed else 0)
"""


class RKNN:
    """The calls of the real class that the lectures use. Like there, 0 means success and -1 failure."""

    def __init__(self, verbose=False, **_):
        self.verbose, self.settings, self.onnx, self.result = verbose, {}, {}, None
        print("(Rockchip's compiler does not run on this computer. With the settings of the lecture you get what it wrote on ours.)")

    def config(self, **settings):
        self.settings = settings

    def load_onnx(self, model, **options):
        self.onnx = {"model": str(model), **options}
        return 0

    def build(self, do_quantization=True, dataset=None, **options):
        self.job = {"do_quantization": do_quantization, "dataset": dataset and str(dataset), **options}
        name = self._lecture()
        if name:
            self.result = RECORDED / f"{name}.rknn"
            if not self.result.exists():
                self.result = MODELS / f"{name}.rknn"
            if self.verbose:
                print((RECORDED / f"{name}.log").read_text(encoding="utf-8"))
            return 0
        failed = self._real()
        self.result = None if failed else ENV / "out.rknn"
        return failed

    def export_rknn(self, path, **_):
        if self.result is None:
            print("E export_rknn: build the model first")
            return -1
        shutil.copyfile(self.result, path)
        return 0

    def init_runtime(self, target=None, **_):
        if target:
            raise RuntimeError("Only the simulator works here: init_runtime() without a target. For the board use board.upload and board.infer.")
        return 0

    def inference(self, inputs, **options):
        name = self._lecture()
        file = RECORDED / f"{name}_bus.npz"
        if name and file.exists():
            import cv2
            bus = preprocess(cv2.imread(str(MEDIA / "images/bus.jpg")))[0]
            if options == {"data_format": "nhwc"} and np.array_equal(inputs[0], bus):
                z = np.load(file)
                return [z[f"arr_{i}"].astype(np.float32) for i in range(len(z.files))]
        if self._real(inputs, options):
            raise RuntimeError("The simulator failed, see the messages above.")
        z = np.load(ENV / "out.npz")
        return [z[f"arr_{i}"] for i in range(len(z.files))]

    def release(self):
        self.result = None

    def _lecture(self):
        """The name of our recording if these are the settings of a lecture, otherwise None."""
        left = dict(self.settings)
        mean, std = (np.ravel(left.pop(k, [])).tolist() for k in ("mean_values", "std_values"))
        model = Path(self.onnx["model"])
        if left != {"target_platform": "rk3588"} or set(self.onnx) != {"model"} or model.resolve().parent != MODELS:
            return None
        if self.job == {"do_quantization": False, "dataset": None}:
            kind = "fp16"
        elif self.job["do_quantization"] and set(self.job) == {"do_quantization", "dataset"} and self._our_photos():
            kind = "int8"
        else:
            return None
        if (mean, std) == ([], []):
            kind += "_broken"                   # the bonus of Lecture 7
        elif (mean, std) != ([0, 0, 0], [255, 255, 255]):
            return None
        name = f"{model.stem}_{kind}"
        return name if (RECORDED / f"{name}.log").exists() else None

    def _our_photos(self):
        lines = Path(self.job["dataset"]).read_text().split("\n") if self.job["dataset"] else []
        return sorted(Path(p.strip()) for p in lines if p.strip()) == sorted((MEDIA / "calib").glob("*.jpg"))

    def _real(self, inputs=None, options=None):
        """Run the real compiler in its own environment. Returns 0 or -1."""
        if not CAN_INSTALL:
            raise RuntimeError("These are not the settings of the lecture, so the real compiler has to run, and it runs only on Linux. "
                               "Open this notebook in Google Colab (link in the README).")
        python = ENV / "bin/python"
        if not (ENV / "ready").exists():
            print("installing Rockchip's compiler (once, 1.3 GB, a few minutes) ...")
            uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
            if uv[0] == sys.executable:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
            subprocess.run([*uv, "venv", "-q", "--clear", "-p", "3.12", str(ENV)], check=True)
            subprocess.run([*uv, "pip", "install", "-q", "-p", str(python), "--index-strategy", "unsafe-best-match",
                            "--extra-index-url", "https://download.pytorch.org/whl/cpu",
                            "rknn-toolkit2==2.5.0", "torch==2.2.0+cpu", "setuptools<80.1"], check=True)
            (ENV / "ready").touch()
        if inputs is not None:
            np.savez(ENV / "in.npz", *inputs)
        job = {"verbose": self.verbose, "config": self.settings, "onnx": self.onnx, "build": self.job, "run": options}
        r = subprocess.run([str(python), "-c", JOB, json.dumps(job)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if self.verbose or r.returncode:
            print(r.stdout)
        return -1 if r.returncode else 0


def record():
    """Write media/recorded/compiler/ with the real compiler (Linux on x86-64, Python 3.10 to 3.12)."""
    import os
    import tempfile

    import cv2
    from rknn.api import RKNN as Real

    from helpers import full_log
    RECORDED.mkdir(exist_ok=True)
    os.chdir(tempfile.mkdtemp())
    Path("calib.txt").write_text("\n".join(map(str, sorted((MEDIA / "calib").glob("*.jpg")))))
    normal = dict(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]])
    for name, settings, quantize in (("yolov8s_fp16", normal, False), ("yolov8s_int8", normal, True), ("yolov8n_fp16", normal, False),
                                     ("yolov8n_int8", normal, True), ("yolov8n_int8_broken", {}, True)):
        rknn = Real(verbose=True)
        with full_log("build.log"):
            rknn.config(target_platform="rk3588", **settings)
            rknn.load_onnx(model=str(MODELS / f"{name.split('_')[0]}.onnx"))
            rknn.build(do_quantization=quantize, dataset="calib.txt" if quantize else None)
        log = Path("build.log").read_text(encoding="utf-8").replace(str(MEDIA.parent) + "/", "")
        (RECORDED / f"{name}.log").write_text(log, encoding="utf-8")
        if not (MODELS / f"{name}.rknn").exists():
            rknn.export_rknn(str(RECORDED / f"{name}.rknn"))
        if name == "yolov8s_fp16":                          # Lecture 4 asks the simulator
            rknn.init_runtime()
            x = preprocess(cv2.imread(str(MEDIA / "images/bus.jpg")))[0]
            np.savez_compressed(RECORDED / f"{name}_bus.npz", *(y.astype(np.float16) for y in rknn.inference(inputs=[x], data_format="nhwc")))
        rknn.release()


if __name__ == "__main__":
    record()
