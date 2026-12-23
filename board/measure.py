"""Measure the milestones of media/milestones.json on the REAL camera (timing only: the annotated
frame is discarded, nothing is saved). Runs on the board, in the server's image, next to the server:

    sudo podman run --rm --privileged -v /data/workshop/clearroom/app:/app:ro --entrypoint python \
        localhost/edgeai-board:latest -m board.measure [seconds] [rounds]

Start the camera control program first (one camera, 15 images per second): the
last milestone needs 15. Prints one line per milestone; copy the numbers into media/milestones.json, then re-render animations a00."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "notebooks/common")]
import yaml  # noqa: E402

from board import pipeline  # noqa: E402
from board.camera import Camera  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
secs, rounds = (float(sys.argv[1]) if len(sys.argv) > 1 else 10), (int(sys.argv[2]) if len(sys.argv) > 2 else 2)
cfg = yaml.safe_load((ROOT / "board/config.yaml").read_text())
cam = Camera(**cfg["cameras"][0])
for m in json.loads((ROOT / "media/milestones.json").read_text())["milestones"]:
    o = pipeline.validate({"zone": cfg["zone"], "seconds": secs, "source": "camera", **m["options"]}, max_seconds=60)
    runs = [pipeline.run(o, ROOT / "models" / o["model"], ROOT / "media/clip.mp4", cam)[0] for _ in range(rounds)]
    fps = sum(r["fps"] for r in runs) / rounds
    lat = sum(r["latency_ms"]["p50"] for r in runs) / rounds
    stages = {k: round(v["p50"], 1) for k, v in runs[-1]["stages_ms"].items()}
    print(f'{m["id"]:20s} fps {fps:5.1f}  latency {lat:6.0f} ms   (now in the file: {m["fps"]}, {m["latency_ms"]})  {stages}')
