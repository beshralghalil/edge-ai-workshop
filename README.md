# Edge AI Workshop: ClearRoom

You have an AI model that works on your laptop. How do you get it to run on a small computer in a hospital, fast enough and safely enough?
In two days and fifteen lectures we build **ClearRoom**, a camera system that sees whether anyone besides the patient is still in the
treatment room. It runs on a Radxa ROCK 5C (Rockchip RK3588S2).

![ClearRoom](animations/posters/A00_room_monitor.png)

## Get started

You need [git](https://git-scm.com), [uv](https://docs.astral.sh/uv/) and 2.5 GB of disk space. On Windows, do everything inside WSL2 (Ubuntu).

```bash
git clone --depth 1 <address of this repository>
cd <folder>
uv sync
uv run jupyter lab
```

Open `notebooks/day1/L1_it_works_on_my_laptop.ipynb` and run the first cell. If a video plays, everything works: videos, models and
pictures are in the repository, only the Python packages are downloaded. The list of all lectures is in Lecture 1.

## With or without the board

There is one board for the whole class. So the notebooks show answers that we recorded on it, until you remove a `#`:

```python
board = Board()          # answers recorded on our board
# board.connect()        # uncomment this line to run on the real board
```

Lecture 7 and the exercises marked *(real board)* need the board. Another address: `export EDGE_BOARD=http://<address>:8554` before you start Jupyter.

## Good to know

* **Compiling (Lectures 4, 5, 7) needs Linux on x86-64**, because Rockchip's compiler exists for nothing else that we have tested. On a Mac, use Google Colab for
  these cells (not tested by us): upload the folder without `.venv`, `!pip install rknn-toolkit2==2.5.0`, restart the session.
* **What the lectures write** (exported and compiled models, logs) is in `notebooks/work/`. You can delete it at any time.
* **Updates:** your notebooks have changed, so `git pull` will refuse. `git stash`, `git pull`, `git stash pop` keeps your work.
* **After an update** restart the kernel, otherwise the old `helpers.py` stays loaded.
* **`notebooks/common/patients.py` contains the solutions of Lecture 14.** Do not open it before.

## Not in this repository

| | Why | Where it comes from |
|---|---|---|
| `.venv/` | 1.7 GB, different on every computer | `uv sync` |
| `board/runtime/librknnrt.so` | Rockchip's own licence | `board/deploy.sh` downloads it |
| `media/hospital.mp4` | stock video, only for the live view of the board | [media/ATTRIBUTION.md](media/ATTRIBUTION.md) |

## Running the board

* `BOARD=<ssh name> board/deploy.sh` installs or updates the server on the board. Its settings and its key stay there, in `config.yaml`.
* `uv sync --group board`, then `uv run python -m board.server --config board/config.mock.yaml` runs the same server on a laptop, without an NPU.
* `animations/render.sh` renders the animations again (`render.sh a03` only those of `a03_*.py`).

Sources and licences of videos, pictures and models: [media/ATTRIBUTION.md](media/ATTRIBUTION.md)
