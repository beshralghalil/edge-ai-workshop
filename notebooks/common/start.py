"""The first cell of every notebook runs this file:   %run ../common/start.py

It loads helpers.py and makes notebooks/work/ the current folder: whatever a lecture writes (exported models,
logs, .rknn files) lands there, and the lecture folders stay clean."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parent
WORK = COMMON.parent / "work"
WORK.mkdir(exist_ok=True)
os.chdir(WORK)
if sys.path[-1] != str(COMMON):
    sys.path.append(str(COMMON))        # always: %run adds this folder only for the time this file runs

if "COLAB_RELEASE_TAG" in os.environ and importlib.util.find_spec("onnxslim") is None:       # Google Colab has everything but these
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxslim"], check=True)

from helpers import *  # noqa: E402, F403

if importlib.util.find_spec("rknn") is None:                # Rockchip's compiler cannot be installed on this computer
    import compiler
    sys.modules["rknn"] = sys.modules["rknn.api"] = compiler
