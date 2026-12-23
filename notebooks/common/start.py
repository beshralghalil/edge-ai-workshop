"""The first cell of every notebook runs this file:   %run ../common/start.py

It loads helpers.py and makes notebooks/work/ the current folder: whatever a lecture writes (exported models,
logs, .rknn files) lands there, and the lecture folders stay clean."""
import os
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parent
WORK = COMMON.parent / "work"
WORK.mkdir(exist_ok=True)
os.chdir(WORK)
if sys.path[-1] != str(COMMON):
    sys.path.append(str(COMMON))        # always: %run adds this folder only for the time this file runs

from helpers import *  # noqa: E402, F403
