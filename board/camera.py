"""Cameras. The real one reads NV12 from the ISP with V4L2 (board/v4l2.py). The mock one turns a video file
into the same thing: NV12 at the camera's size, 15 FPS, a driver-like queue of buffers. So the server and
every lecture also run on a laptop, and a clip behaves like the camera it stands in for.

Two ways to use a camera:
    cam.latest(), cam.bgr()        the newest frame, kept by a background reader (snapshots, console stream)
    with cam.stream() as cap:      the camera to yourself, frame by frame as the driver delivers them
                                   (pipeline runs); cap.get(newest=False) -> (NV12 view, timestamp, sequence)"""
import collections
import contextlib
import threading
import time

import cv2
import numpy as np

from board import v4l2
from helpers import MEDIA, to_nv12

IDLE_S = 10        # a clip stops when nobody has asked for a frame for this long (saves CPU for benchmarks)
FPS = 15           # the AR0521 sensors have one mode: 2560 x 1920 at 15 FPS
SKIP_S = 3         # the clip fades in from black; the stand-in camera starts after that
# The backup of the live view: a hospital corridor (see media/ATTRIBUTION.md); the zone is the floor in front.
BACKUP = dict(path=MEDIA / "hospital.mp4", skip_s=0, zone=[[107, 1427], [1547, 1427], [1787, 1919], [0, 1919]])
ISP_MS = 26        # a real frame reaches us 26 ms after its timestamp (measured on the board); the clip copies that


class Camera:
    """One V4L2 capture node (the ISP's main path). Once a real camera runs, it stays open: a reopened one gives
    dark pictures until the camera control program reloads its settings."""
    idle_s = float("inf")
    zone = None        # its own protected area; None = the one in config.yaml

    def __init__(self, name, video, width=2560, height=1920, **_):
        self.name, self.video, self.w, self.h = name, video, width, height
        self.frame, self.t, self.idx, self.fps, self.error = None, 0.0, 0, 0.0, None
        self.cond = threading.Condition()
        self.wanted, self.last_ask = threading.Event(), 0.0
        self.device, self.paused = threading.Lock(), threading.Event()
        threading.Thread(target=self._loop, daemon=True, name=f"cam-{name}").start()

    def open(self, buffers=4, paced=True):
        return v4l2.Capture(self.video, self.w, self.h, buffers)

    @contextlib.contextmanager
    def stream(self, buffers=4, paced=True):
        """The camera to yourself: the background reader stops until the block ends."""
        self.paused.set()
        try:
            with self.device, self.open(buffers, paced) as cap:
                yield cap
        finally:
            self.paused.clear()

    def _idle(self):
        """True when nobody asked for a frame recently; then the old frame is dropped (never serve stale images)."""
        if time.monotonic() - self.last_ask < self.idle_s and not self.paused.is_set():
            return False
        if not self.paused.is_set():
            self.wanted.clear()
            if time.monotonic() - self.last_ask < self.idle_s:    # a request slipped in meanwhile
                self.wanted.set()
                return False
        with self.cond:
            self.frame, self.fps = None, 0.0
        return True

    def _loop(self):
        backoff = 1
        while True:
            self.wanted.wait()
            if self.paused.is_set():                          # a pipeline run has the camera
                time.sleep(0.05)
                continue
            try:
                with self.device, self.open(2) as cap:
                    t_fps, n = time.monotonic(), 0
                    while not self._idle():
                        view, ts, _ = cap.get(newest=True)
                        self._store(bytes(view), ts)
                        n += 1
                        if n == 30:
                            now = time.monotonic()
                            self.fps, t_fps, n = 30 / (now - t_fps), now, 0
                        backoff = 1
                continue            # idle or paused: stop streaming, no error
            except Exception as e:  # camera unplugged, node busy...: retry with back-off
                self.error = f"{e} (retrying in {backoff}s)"
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)

    def _store(self, nv12, ts):
        with self.cond:
            self.frame, self.t, self.idx, self.error = nv12, ts, self.idx + 1, None
            self.cond.notify_all()

    def latest(self, timeout=3.0):
        """(NV12 bytes, capture time, frame number) of the newest frame. Starts the camera if it was idle
        and waits up to `timeout` s for its first frame; the frame is None if none arrived."""
        self.last_ask = time.monotonic()
        self.wanted.set()
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None, timeout)
            return self.frame, self.t, self.idx

    def bgr(self, scale=1.0):
        """The newest frame as BGR; scale < 1 shrinks it before the colour conversion (cheaper)."""
        raw, t, idx = self.latest()
        if raw is None:
            return None, t, idx
        return nv12_to_bgr(np.frombuffer(raw, np.uint8), self.w, self.h, scale), t, idx


def nv12_to_bgr(nv12, w, h, scale=1.0, stride=None):
    """NV12 bytes -> BGR image. Resizes the Y and UV planes first when scale < 1."""
    yuv = nv12.reshape(-1, stride or w)[: h * 3 // 2, :w]
    if scale == 1.0:
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
    return cv2.cvtColor(nv12_resize(yuv, w, h, int(w * scale) // 2 * 2, int(h * scale) // 2 * 2),
                        cv2.COLOR_YUV2BGR_NV12)


def nv12_resize(yuv, w, h, nw, nh):
    y = cv2.resize(yuv[:h], (nw, nh))
    uv = cv2.resize(np.ascontiguousarray(yuv[h:]).reshape(h // 2, w // 2, 2), (nw // 2, nh // 2))
    return np.vstack([y, uv.reshape(nh // 2, nw)])


class ClipCapture:
    """A video file that behaves like the camera driver: NV12 frames at FPS into `buffers` buffers. When all
    buffers are full, the new frame is dropped (as the ISP does); get() hands out the OLDEST filled buffer.
    paced=False: no frame is ever dropped, the clip waits for the reader (file processing)."""

    def __init__(self, path, width, height, buffers=4, paced=True, skip_s=SKIP_S):
        self.width, self.height, self.stride, self.paced = width, height, width, paced
        self.cond, self.done, self.free, self.held = threading.Condition(), collections.deque(), buffers, None
        self.stop, self.skip_s = threading.Event(), skip_s
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise IOError(f"cannot read {path}")
        self.thread = threading.Thread(target=self._produce, daemon=True, name="clip-camera")
        self.thread.start()

    def _produce(self):
        clip_fps, seq, t_next = self.cap.get(cv2.CAP_PROP_FPS) or 25, 0, v4l2.now()
        n_clip = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9
        first = int(self.skip_s * clip_fps) if n_clip > 2 * self.skip_s * clip_fps else 0
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        pos = first - 1
        while not self.stop.is_set():
            target = first + int(seq * clip_fps / FPS) % (n_clip - first)    # the clip's own speed, in camera frames
            if target < pos:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                pos = first - 1
            while pos < target:
                if not self.cap.grab():                       # shorter than it claimed: start again
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                    n_clip, target, pos = max(pos, first + 1), first, first - 1
                    continue
                pos += 1
            nv12 = to_nv12(self.cap.retrieve()[1], self.width, self.height)
            if self.paced:
                time.sleep(max(0.0, t_next - v4l2.now()))
                t_next = max(t_next + 1 / FPS, v4l2.now() - 1 / FPS)
            with self.cond:
                if not self.paced:
                    self.cond.wait_for(lambda: self.free > 0 or self.stop.is_set())
                if self.free > 0:                             # else: no free buffer, this frame is lost
                    self.free -= 1
                    self.done.append((nv12, v4l2.now() - ISP_MS / 1000, seq))
                    self.cond.notify_all()
            seq += 1

    def get(self, newest=False, timeout=2.0):
        with self.cond:
            self._release()
            if not self.cond.wait_for(lambda: self.done, timeout):
                raise TimeoutError("no frame from the clip")
            while newest and len(self.done) > 1:
                self.done.popleft()
                self.free += 1
            self.held = self.done.popleft()
            self.cond.notify_all()
        nv12, ts, seq = self.held
        return memoryview(nv12), ts, seq

    def release(self):
        with self.cond:
            self._release()
            self.cond.notify_all()

    def _release(self):
        if self.held is not None:
            self.held, self.free = None, self.free + 1

    def close(self):
        self.stop.set()
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=2)
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class MockCamera(Camera):
    """Loops a video file as if it were the camera."""
    idle_s = IDLE_S

    def __init__(self, name, path, width=2560, height=1920, skip_s=SKIP_S, zone=None, **_):
        self.path, self.skip_s, self.zone = path, skip_s, zone
        super().__init__(name, video=path, width=width, height=height)

    def open(self, buffers=4, paced=True):
        return ClipCapture(self.path, self.w, self.h, buffers, paced, self.skip_s)


def make_cameras(cfg, clip):
    if cfg.get("mock") or cfg.get("mock_camera"):
        cams = {c["name"]: MockCamera(c["name"], str(clip), c.get("width", 2560), c.get("height", 1920))
                for c in cfg["cameras"]}
    else:
        cams = {c["name"]: Camera(**c) for c in cfg["cameras"]}
    if BACKUP["path"].exists():              # not in the repository, see media/ATTRIBUTION.md
        cams["backup"] = MockCamera("backup", **BACKUP)
    return cams
