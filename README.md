# Edge AI Workshop: ClearRoom

You have an AI model that works on your laptop. How do you get it to run on a small computer in a hospital, fast enough and safely enough?
In two days and fifteen lectures we build **ClearRoom**, a camera system that sees whether anyone besides the patient is still in the
treatment room. It runs on a Radxa ROCK 5C (Rockchip RK3588S2).

![ClearRoom](animations/posters/A00_room_monitor.png)

## Way 1: on your own computer (needed for Lecture 7)

You need **Python 3.13** ([python.org](https://www.python.org/downloads/); 3.10 to 3.14 work, 3.15 does not yet) and 2 GB of disk space.
Install before the workshop, it downloads a lot.

1. Green button **Code → Download ZIP**, unpack it into a short path such as `C:\workshop`. (Or `git clone --depth 1` this repository.)
2. Open a terminal in this folder.

**Windows**
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\jupyter lab
```

**macOS, Linux**
```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter lab
```

With [uv](https://docs.astral.sh/uv/) instead of pip: `uv sync`, then `uv run jupyter lab`.

Open `notebooks/day1/L1_it_works_on_my_laptop.ipynb` and run the cells from the top. If a video plays, everything works. Models, videos and
pictures are already in the folder.

## Way 2: in the browser

Nothing to install, only a Google account: click *Colab*. The first cell of each notebook gets the files (about a minute).

| | Lecture | Open in |
|---|---|---|
| 1 | [It works on my laptop](notebooks/day1/L1_it_works_on_my_laptop.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day1/L1_it_works_on_my_laptop.ipynb) |
| 2 | [Meet the board](notebooks/day1/L2_meet_the_board.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day1/L2_meet_the_board.ipynb) |
| 3 | [Speaking the NPU's language](notebooks/day1/L3_speaking_the_npus_language.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day1/L3_speaking_the_npus_language.ipynb) |
| 4 | [Compiling for the chip](notebooks/day1/L4_compiling_for_the_chip.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day1/L4_compiling_for_the_chip.ipynb) |
| 5 | [Fewer bits](notebooks/day1/L5_fewer_bits.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day1/L5_fewer_bits.ipynb) |
| 6 | [Running it for real](notebooks/day1/L6_running_it_for_real.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day1/L6_running_it_for_real.ipynb) |
| 7 | [We challenge you](notebooks/day1/L7_we_challenge_you.ipynb) | needs the board |
| 8 | [Fast model, slow system](notebooks/day2/L8_fast_model_slow_system.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L8_fast_model_slow_system.ipynb) |
| 9 | [Camera and preprocessing](notebooks/day2/L9_camera_and_preprocessing.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L9_camera_and_preprocessing.ipynb) |
| 10 | [From tensors to people](notebooks/day2/L10_from_tensors_to_people.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L10_from_tensors_to_people.ipynb) |
| 11 | [Doing things at once](notebooks/day2/L11_doing_things_at_once.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L11_doing_things_at_once.ipynb) |
| 12 | [Memory and concurrency](notebooks/day2/L12_memory_and_concurrency.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L12_memory_and_concurrency.ipynb) |
| 13 | [From demo to product](notebooks/day2/L13_from_demo_to_product.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L13_from_demo_to_product.ipynb) |
| 14 | [When it breaks](notebooks/day2/L14_when_it_breaks.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L14_when_it_breaks.ipynb) |
| 15 | [Final challenge](notebooks/day2/L15_final_challenge.ipynb) | [Colab](https://colab.research.google.com/github/beshralghalil/edge-ai-workshop/blob/main/notebooks/day2/L15_final_challenge.ipynb) |

Lectures 1 to 7 are day 1, 8 to 15 day 2. Colab forgets your changes unless you choose *File → Save a copy in Drive*.

## With or without the board

There is one board for the whole class. So the notebooks show answers that we recorded on it, until you remove a `#`:

```python
board = Board()          # answers recorded on our board
# board.connect()        # uncomment this line to run on the real board
```

Lecture 7 and the exercises marked *(real board)* need the board, and a computer in the same network: Colab cannot reach it. The board has another address?
Write `board = Board("http://<address>:8554")`.

## Compiling your own model

Rockchip's compiler runs only on Linux (x86-64). On Windows and macOS, Lectures 4, 5 and 7 give you the files that it wrote on our computer.
For the exercises with **other settings or another model**:

1. Open the lecture in Colab and compile there. The first time it installs the compiler, which takes a few minutes.
2. `from google.colab import files; files.download("my_model.rknn")`
3. Put the file into `notebooks/work/` on your computer, then `board.upload("my_model.rknn")`.

## When something goes wrong

* **`py` is not found** (Windows): install Python from python.org, then open a new terminal.
* **pip finds no version of `onnxruntime` or `torch`:** your Python is too new or a 32-bit one. Take 3.13, 64-bit.
* **"DLL load failed"** (Windows): install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).
* **"No such file" during the installation** (Windows): the path of the folder is too long. Move it to `C:\workshop`.
* **After an update** of the files restart the kernel, otherwise the old `helpers.py` stays loaded.
* What the lectures write (models, logs) is in `notebooks/work/`. You can delete it at any time.
* `notebooks/common/patients.py` contains the solutions of Lecture 14. Do not open it before.

## For those who run the workshop

| Not in this repository | Why | Where it comes from |
|---|---|---|
| `board/runtime/librknnrt.so` | Rockchip's own licence | `board/deploy.sh` downloads it |
| `media/hospital.mp4` | stock video, only for the live view of the board | [media/ATTRIBUTION.md](media/ATTRIBUTION.md) |

* `BOARD=<ssh name> board/deploy.sh` installs or updates the server on the board. Its settings and its key stay there, in `config.yaml`.
* `uv sync --group board`, then `uv run python -m board.server --config board/config.mock.yaml` runs the same server on a laptop, without an NPU.
* `animations/render.sh` renders the animations again (`render.sh a03` only those of `a03_*.py`).
* The *Windows* test under **Actions** runs all lectures but the seventh on a real Windows computer. Start it by hand after bigger changes.

Sources and licences of videos, pictures and models: [media/ATTRIBUTION.md](media/ATTRIBUTION.md)
