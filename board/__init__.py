import sys
from pathlib import Path

# The server reuses the code the lectures write (notebooks/common/helpers.py) instead of keeping its own copy.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks/common"))
