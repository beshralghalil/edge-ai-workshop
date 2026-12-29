"""Day 2: the demonstrations with sliders. The lectures call one function for each of them.

You do not have to read this file to follow the lectures. The pictures come from media/ceiling/ (see media/ATTRIBUTION.md)."""
import functools

import ipywidgets as widgets
import matplotlib.pyplot as plt
from IPython.display import display

from helpers import *

CEILING = MEDIA / "ceiling"
GREEN, RED, AMBER, GREY, WHITE = (90, 200, 60), (60, 60, 240), (0, 170, 255), (150, 150, 150), (255, 255, 255)      # BGR
COLOURS = [(90, 90, 90), (220, 130, 40), (40, 140, 255), (190, 80, 200), (60, 60, 230), (190, 190, 40), (20, 180, 210), (80, 170, 70),
           (170, 60, 120), (90, 120, 160), (130, 60, 30), (150, 130, 240), (40, 90, 20), (30, 30, 140)]                # one for each ID


# ---------------------------------------------------------------- sliders, and what they show
def slide(text, value, low, high, step=1, live=True):
    """A slider. live=False: the picture changes only when the mouse is released (for everything that runs the model)."""
    kind = widgets.FloatSlider if isinstance(step, float) else widgets.IntSlider
    return kind(value=value, min=low, max=high, step=step, description=text, continuous_update=live,
                style={"description_width": "230px"}, layout={"width": "620px"})


def tick(text, value=False):
    return widgets.Checkbox(value=value, description=text, indent=False, layout={"width": "620px"})


def choose(text, options):
    return widgets.Dropdown(options=options, description=text, style={"description_width": "230px"}, layout={"width": "620px"})


def film(first, last, ms=100, text="picture"):
    """A slider with a play button."""
    slider = slide(text, first, first, last)
    play = widgets.Play(value=first, min=first, max=last, interval=ms)
    widgets.link((play, "value"), (slider, "value"))
    slider.row = widgets.HBox([play, slider])
    return slider


def lab(function, width=None, **controls):
    """Shows (picture, text) = function(**values of the controls), and again after every change."""
    picture, text = widgets.Image(format="jpeg", layout={"max_width": "100%", "width": f"{width}px" if width else "auto"}), widgets.HTML()

    def update(_=None):
        image, message = function(**{name: control.value for name, control in controls.items()})
        picture.value = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        text.value = f'<div style="font-size:15px;margin:4px 0">{message}</div>'

    for control in controls.values():
        control.observe(update, "value")
    update()
    display(widgets.VBox([*(getattr(c, "row", c) for c in controls.values()), text, picture]))


def chart(fig):
    """A matplotlib figure as a picture, so that `lab` can show it."""
    fig.tight_layout()
    fig.canvas.draw()
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    return image


def write(img, text, at, colour=WHITE, size=0.6):
    """Text with a dark edge, readable on every background."""
    at = (int(at[0]), int(at[1]))
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (20, 20, 20), round(5 * size) + 1, cv2.LINE_AA)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, max(1, round(2 * size)), cv2.LINE_AA)


@functools.lru_cache
def _model():
    return OnnxYolo()


def find_people(img, conf=0.25):
    """Boxes and scores of the people in a picture, with the model of the workshop on this computer."""
    x, scale, pad = preprocess(img)
    return detect_people(_model()(x), scale, pad, img.shape, conf)


# ---------------------------------------------------------------- the ceiling camera
@functools.lru_cache
def ceiling(name):
    """(picture, boxes) of a round ceiling picture. A box: centre x, y, width, height, angle in degrees."""
    boxes = json.loads((CEILING / "boxes.json").read_text())[name]
    return cv2.imread(str(CEILING / f"{name}.jpg")), np.array(boxes, float)


def corners(box):
    return cv2.boxPoints(((float(box[0]), float(box[1])), (float(box[2]), float(box[3])), float(box[4])))


def outline(img, box, colour, thick=2):
    cv2.polylines(img, [corners(box).round().astype(int)], True, colour, thick, cv2.LINE_AA)


def turned_iou(a, b):
    """Intersection over union of two turned boxes."""
    a, b = [((float(q[0]), float(q[1])), (float(q[2]), float(q[3])), float(q[4])) for q in (a, b)]
    points = cv2.rotatedRectangleIntersection(a, b)[1]
    shared = 0 if points is None else cv2.contourArea(cv2.convexHull(points))
    return shared / (a[1][0] * a[1][1] + b[1][0] * b[1][1] - shared + 1e-9)


def standing_at(box, size):
    """Where a person stands in a round ceiling picture: the end of the box that is nearer to the middle of the picture."""
    c = corners(box)
    ends = [(c[i] + c[(i + 1) % 4]) / 2 for i in range(4)]
    return min(ends, key=lambda p: np.hypot(p[0] - size / 2, p[1] - size / 2))


def normal_view(img, direction, down, angle=90, w=800, h=600):
    """What a normal camera would see from the same place: look into `direction` (0 = top of the picture, clockwise),
    `down` = 0 is the horizon, 90 the floor below the camera. Returns the picture and where its pixels come from."""
    f = w / 2 / np.tan(np.radians(angle / 2))
    x, y = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    t = np.radians(90 - down)
    forward, depth = f * np.sin(t) - y * np.cos(t), f * np.cos(t) + y * np.sin(t)
    r = img.shape[0] / np.pi * np.arctan2(np.hypot(x, forward), depth)          # the lens: distance from the middle ~ angle
    a = np.arctan2(x, forward) + np.radians(direction)
    mx, my = (img.shape[1] / 2 + r * np.sin(a)).astype(np.float32), (img.shape[0] / 2 - r * np.cos(a)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR), (mx, my)


def side_by_side(*images, height=480):
    images = [cv2.resize(i, (round(i.shape[1] * height / i.shape[0]), height), interpolation=cv2.INTER_AREA) for i in images]
    gap = np.full((height, 8, 3), 255, np.uint8)
    return np.hstack([part for i in images for part in (i, gap)][:-1])


# ---------------------------------------------------------------- Lecture 8: camera and preprocessing
def ceiling_lab():
    """One round picture, and a normal camera that you can turn inside it."""
    img, _ = ceiling("meeting")

    def look(direction, down, angle):
        view, (mx, my) = normal_view(img, direction, down, angle)
        boxes, scores = find_people(view)
        whole = img.copy()
        edge = [np.concatenate([m[0], m[:, -1], m[-1, ::-1], m[::-1, 0]]) for m in (mx, my)]       # once around the normal picture
        cv2.polylines(whole, [np.stack(edge, 1).astype(int)], True, AMBER, 8, cv2.LINE_AA)
        return side_by_side(whole, draw(view, boxes, scores)), f"The model finds <b>{len(boxes)}</b> people in the right picture."

    lab(look, direction=slide("turn the camera (degrees)", 180, 0, 359, live=False),
        down=slide("look down (degrees)", 45, 10, 90, live=False), angle=slide("zoom out (degrees)", 90, 40, 110, live=False))


def panorama():
    """The round picture, unrolled around its middle."""
    img, _ = ceiling("meeting")
    n = img.shape[0]
    show(cv2.rotate(cv2.warpPolar(img, (n // 2, n * 3 // 2), (n / 2, n / 2), n / 2, cv2.WARP_POLAR_LINEAR),
                    cv2.ROTATE_90_COUNTERCLOCKWISE), size=12)


def _photo(view, people, lamp, exposure, gain):
    """A simple camera: less light = less signal, the noise stays; people who walk smear during the exposure time."""
    signal = (view / 255.0) ** 2.2
    smear = max(1, round(1.2 * exposure / 1000 * 170))                           # 1.2 m/s, one metre is about 170 pixels here
    blurred = cv2.blur(signal, (smear, 1))
    mask = np.zeros(view.shape[:2], np.float32)
    for x1, y1, x2, y2 in people.astype(int):
        mask[max(y1, 0):y2, max(x1 - smear // 2, 0):x2 + smear // 2] = 1
    mask = cv2.blur(mask, (9, 9))[..., None]
    signal = (signal * (1 - mask) + blurred * mask) * lamp / 100 * exposure / 20
    rng = np.random.default_rng(1)
    noisy = signal + rng.normal(0, 1, view.shape) * (0.003 + 0.02 * np.sqrt(signal))
    return (255 * np.clip(noisy * gain, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def light_lab():
    """Light, exposure time and gain: what they do to the picture and to the detector."""
    view = normal_view(ceiling("meeting")[0], 180, 45)[0]
    people = find_people(view)[0]

    def photo(lamp, exposure, gain):
        img = _photo(view, people, lamp, exposure, gain)
        boxes, scores = find_people(img)
        fps = min(15, 1000 / exposure)
        return draw(img, boxes, scores), (f"found: <b>{count_hits(boxes, people)} of {len(people)}</b> people &nbsp;·&nbsp; a walking person moves "
                                          f"<b>{1.2 * exposure / 10:.0f} cm</b> during the exposure &nbsp;·&nbsp; at most <b>{fps:.0f}</b> pictures per second")

    lab(photo, lamp=slide("light in the room (%)", 100, 1, 100, live=False), exposure=slide("exposure time (ms)", 20, 5, 200, 5, live=False),
        gain=slide("gain (amplify the signal)", 1, 1, 60, live=False))


def repair(img, gamma, local):
    """Brighter by software: gamma lifts the dark pixels, `local` spreads the contrast inside small areas (CLAHE)."""
    lab_ = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    light = (255 * (lab_[..., 0] / 255.0) ** (1 / gamma)).astype(np.uint8)
    lab_[..., 0] = cv2.createCLAHE(3.0, (8, 8)).apply(light) if local else light
    return cv2.cvtColor(lab_, cv2.COLOR_LAB2BGR)


def dark_lab():
    """A real picture from the moment when the lights went off. Can software repair it?"""
    img = cv2.imread(str(CEILING / "lights_off.jpg"))

    def fix(gamma, local):
        out = repair(img, gamma, local)
        boxes, scores = find_people(out)
        return draw(out, boxes, scores), f"found: <b>{len(boxes)}</b> of 4 people &nbsp;·&nbsp; average score: <b>{scores.mean() if len(scores) else 0:.2f}</b>"

    lab(fix, width=800, gamma=slide("brighter (gamma)", 1.0, 1.0, 4.0, 0.1, live=False), local=tick("more contrast in small areas (CLAHE)"))


def size_lab():
    """The size of the input: how many pixels are left of a person?"""
    view = normal_view(ceiling("meeting")[0], 180, 52, 108, 1600, 1200)[0]
    people = find_people(view)[0]
    middle = (people[:, :2].min(0) + people[:, 2:].max(0)) / 2

    def shrink(size, cut, stretch):
        h, w = view.shape[0] * cut // 100, view.shape[1] * cut // 100
        x = int(np.clip(middle[0] - w / 2, 0, view.shape[1] - w))
        y = int(np.clip(middle[1] - h / 2, 0, view.shape[0] - h))
        part = view[y:y + h, x:x + w]
        small = cv2.resize(part, (size, size), interpolation=cv2.INTER_AREA) if stretch else letterbox(part, size)[0]
        canvas = np.full((640, 640, 3), 114, np.uint8)                          # our model file has a fixed input of 640: a small picture
        canvas[:size, :size] = small                                            # in the corner gives the same result as a small input
        boxes, scores = find_people(canvas)
        seen = cv2.resize(small, (640, 640), interpolation=cv2.INTER_NEAREST)
        tall = min(b[3] - b[1] for b in people) * size / (h if stretch else max(h, w))
        return draw(seen, boxes * 640 / size, scores), (f"found: <b>{len(boxes)}</b> &nbsp;·&nbsp; the smaller of the two people is <b>{tall:.0f} pixels</b> tall "
                                           f"&nbsp;·&nbsp; work for the model: <b>{100 * size ** 2 / 640 ** 2:.0f} %</b> of 640 × 640")

    lab(shrink, size=slide("input of the model (pixels)", 640, 32, 640, 32, live=False),
        cut=slide("use only this part of the picture (%)", 100, 40, 100, 5, live=False), stretch=tick("stretch to a square instead of grey borders"))


def zone_lab():
    """The protected zone: who stands in it?"""
    img, boxes = ceiling("meeting")
    size = img.shape[0]

    def zone(radius, x, y, feet_count):
        centre = (size * x // 100, size * y // 100)
        inside = np.zeros((size, size), np.uint8)
        cv2.circle(inside, centre, size * radius // 100, 255, -1)
        out = np.where(inside[..., None] > 0, img, img // 3)
        cv2.circle(out, centre, size * radius // 100, AMBER, 6, cv2.LINE_AA)
        count = 0
        for b in boxes:
            point = standing_at(b, size) if feet_count else b[:2]
            hit = np.hypot(point[0] - centre[0], point[1] - centre[1]) <= size * radius / 100
            count += hit
            outline(out, b, RED if hit else GREEN, 6)
            cv2.circle(out, (int(point[0]), int(point[1])), 16, WHITE, -1, cv2.LINE_AA)
        return out, f"in the zone: <b>{count}</b> &nbsp;→&nbsp; <b>{'NOT CLEAR' if count else 'CLEAR'}</b>"

    lab(zone, width=640, radius=slide("size of the zone (%)", 18, 5, 50), x=slide("left – right (%)", 50, 20, 80), y=slide("up – down (%)", 50, 20, 80),
        feet_count=tick("test the feet (off: the middle of the box)", True))


# ---------------------------------------------------------------- Lecture 9: fast model, slow system
def what_if_lab(stages):
    """Make single stages faster and see what the whole system gains. stages = {name: ms}"""
    before = sum(stages.values())

    def total(**ms):
        fig, ax = plt.subplots(figsize=(9, 2.3), dpi=110)
        for row, values in enumerate((stages, ms)):
            left = 0
            for (name, v), colour in zip(values.items(), ("#9db4d0", "#5b7fa6", "#d98c3f", "#4a9a6a", "#8d6fb0")):
                ax.barh(row, v, left=left, color=colour, height=0.6)
                if v > 0.05 * before:
                    ax.text(left + v / 2, row, name, ha="center", va="center", color="white")
                left += v
        ax.axvline(100, color="#444", ls="--")
        ax.text(100, -0.62, "target: 100 ms = 10 FPS", ha="center")
        ax.set_yticks([0, 1], ["today", "your version"])
        ax.set_xlim(0, before * 1.03)
        ax.invert_yaxis()
        ax.set_xlabel("time for one picture (ms)")
        ax.spines[["top", "right"]].set_visible(False)
        now = max(sum(ms.values()), 1)
        return chart(fig), f"today <b>{1000 / before:.1f} FPS</b> &nbsp;→&nbsp; your version <b>{1000 / now:.1f} FPS</b>"

    lab(total, **{name: slide(f"{name} (ms)", round(ms), 0, round(ms)) for name, ms in stages.items()})


def pipeline_lab():
    """One loop, or every stage at the same time: when is each picture finished?"""
    def plan(way, prepare, model, screen):
        times, names = (prepare, model, screen), ("prepare", "model", "decide + draw")
        rhythm = sum(times) if way == "one loop" else max(times)
        fig, ax = plt.subplots(figsize=(10, 2.6), dpi=110)
        for k in range(12):
            t = k * rhythm
            for row, ms in enumerate(times):
                ax.barh(row, ms, left=t, height=0.7, color=plt.cm.tab10(k % 10), edgecolor="white")
                if t + ms / 2 < 400 and ms >= 6:
                    ax.text(t + ms / 2, row, str(k + 1), ha="center", va="center", color="white", weight="bold", clip_on=True)
                t += ms
        ax.set_yticks(range(3), names)
        ax.invert_yaxis()
        ax.set_xlim(0, 400)
        ax.set_xlabel("time (ms)          every colour and number is one picture")
        ax.spines[["top", "right"]].set_visible(False)
        return chart(fig), (f"a new result every <b>{rhythm} ms</b> = <b>{1000 / rhythm:.1f} per second</b> (the camera delivers 15) &nbsp;·&nbsp; "
                            f"work for one picture: <b>{sum(times)} ms</b>")

    lab(plan, way=choose("the stages work", [("one after the other", "one loop"), ("at the same time", "threads")]),
        prepare=slide("prepare (ms)", 8, 1, 100), model=slide("model (ms)", 39, 1, 100), screen=slide("decide + draw (ms)", 35, 1, 100))


def rooms_lab():
    """How many rooms can one board watch? The NPU with three copies of our model, from media/milestones.json."""
    most = json.loads((MEDIA / "milestones.json").read_text(encoding="utf-8"))["npu_cores"]["three_models"]["images_per_s"]

    def load(rooms, fps):
        used = {"NPU": rooms * fps / most, "RGA": rooms * fps * 0.0073, "CPU (drawing)": rooms * fps * 0.040 / 4}
        fig, ax = plt.subplots(figsize=(9, 2), dpi=110)
        ax.barh(list(used), [100 * v for v in used.values()], height=0.6,
                color=["#4a9a6a" if v <= 0.7 else "#d98c3f" if v <= 1 else "#c0504d" for v in used.values()])
        ax.axvline(70, color="#444", ls="--")
        ax.axvline(100, color="#444")
        ax.set_xlim(0, 150)
        ax.invert_yaxis()
        ax.set_xlabel("in use (%)      dashed: plan with at most 70 %, solid: no time left")
        ax.spines[["top", "right"]].set_visible(False)
        worst = max(used.values())
        return chart(fig), "possible" if worst <= 0.7 else "possible only on paper: there is no reserve" if worst <= 1 else "<b>not possible</b>"

    lab(load, rooms=slide("rooms", 1, 1, 6), fps=slide("pictures per second for each room", 10, 1, 15))


# ---------------------------------------------------------------- Lecture 10: object detection
def _found(truth, boxes):
    """For each real person (turned box): does the middle of one of the found boxes lie on them?"""
    middles = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    return [any(cv2.pointPolygonTest(corners(t), (float(x), float(y)), False) >= 0 for x, y in middles) for t in truth]


def threshold_lab(picture="000000000308"):
    """The two settings of every detector: how sure must it be, and how much may two boxes overlap?"""
    img = cv2.imread(str(MEDIA / f"val/images/{picture}.jpg"))
    truth = load_labels(MEDIA / f"val/labels/{picture}.txt", img.shape[1], img.shape[0])
    x, scale, pad = preprocess(img)
    boxes, scores = decode(_model()(x), 0.02)

    def pick(sure, overlap):
        ok = scores >= sure
        k = nms(boxes[ok], scores[ok], overlap)
        b, s = unletterbox(boxes[ok][k], scale, pad, img.shape[1], img.shape[0]), scores[ok][k]
        hits = count_hits(b, truth)
        return draw(cv2.resize(img, None, fx=1.5, fy=1.5), b * 1.5, s), (
            f"{ok.sum()} candidates → <b>{len(b)} boxes</b> &nbsp;·&nbsp; found <b>{hits} of {len(truth)}</b> people &nbsp;·&nbsp; "
            f"missed: <b>{len(truth) - hits}</b> &nbsp;·&nbsp; boxes too many: <b>{len(b) - hits}</b>")

    lab(pick, sure=slide("how sure? (score at least)", 0.25, 0.02, 0.95, 0.01), overlap=slide("overlap allowed (IoU at most)", 0.45, 0.05, 1.0, 0.05))


def rotation_lab():
    """Turn the ceiling picture and see whom the model finds."""
    img, truth = ceiling("door")
    seen = set()

    def turn(angle):
        m = cv2.getRotationMatrix2D((600, 600), angle, 1)
        out = cv2.warpAffine(img, m, (1200, 1200))
        now = [[*(m @ [t[0], t[1], 1]), t[2], t[3], t[4] - angle] for t in truth]
        found = _found(now, find_people(out)[0])
        seen.update(i for i, ok in enumerate(found) if ok)
        for t, ok in zip(now, found):
            outline(out, t, GREEN if ok else RED, 6)
        return out, (f"found now: <b>{sum(found)} of {len(truth)}</b> (green) &nbsp;·&nbsp; found in at least one position so far: "
                     f"<b>{len(seen)} of {len(truth)}</b>")

    lab(turn, width=640, angle=slide("turn the picture (degrees)", 0, 0, 345, 15, live=False))


def box_kinds(name="exhibition"):
    """The same people with straight boxes and with turned boxes."""
    img, truth = ceiling(name)
    straight, turned = img.copy(), img.copy()
    for t in truth:
        x, y, w, h = cv2.boundingRect(corners(t))
        cv2.rectangle(straight, (x, y), (x + w, y + h), RED, 4)
        outline(turned, t, GREEN, 4)
    show(straight, turned, titles=["straight boxes (YOLO detect)", "turned boxes (YOLO OBB)"], size=7)


# ---------------------------------------------------------------- Lecture 11: object tracking
@functools.lru_cache
def meeting():
    """The clip of the meeting room: pictures (as JPEG), the real people, what the detector found, and how each found person looks."""
    data = json.loads((CEILING / "meeting_clip.json").read_text())
    clip, frames, looks = cv2.VideoCapture(str(CEILING / "meeting_clip.mp4")), [], []
    for found in data["found"]:
        img = clip.read()[1]
        frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
        looks.append([_look(img, f) for f in found])
    return frames, data["people"], data["found"], looks


def _look(img, box):
    """How a person looks, as a few numbers: how often each colour appears inside the box. (Real trackers use a small neural network.)"""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [corners([*box[:2], box[2] * 0.6, box[3] * 0.7, box[4]]).astype(int)], 255)
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1, 2], mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return np.sqrt(h / max(h.sum(), 1))


class MiniTracker:
    """Tracking by detection, in its simplest form. Every known person ("track") keeps an ID.

    low:      ask the unsure detections too, before a person counts as lost     (the idea of ByteTrack)
    look:     compare the clothes too, not only the position                    (the idea of DeepSORT)
    patience: for how many pictures does the tracker remember a person it cannot see?"""
    SAME = 0.75                                                                  # clothes at least this similar: the same person

    def __init__(self, low=False, look=False, patience=10, sure=0.5):
        self.low, self.look, self.patience, self.sure = low, look, patience, sure
        self.tracks, self.next_id = [], 1

    def _match(self, tracks, found, score, limit):
        """Join the best pairs first."""
        pairs = sorted(((score(t, f), i, j) for i, t in enumerate(tracks) for j, f in enumerate(found)), key=lambda p: -p[0])
        done_t, done_f = set(), set()
        for value, i, j in pairs:
            if value >= limit and i not in done_t and j not in done_f:
                done_t.add(i)
                done_f.add(j)
                self._update(tracks[i], *found[j])
        return [t for i, t in enumerate(tracks) if i not in done_t], [f for j, f in enumerate(found) if j not in done_f]

    def _update(self, t, box, look):
        gap = t["unseen"] + 1
        t["speed"] = 0.6 * t["speed"] + 0.4 * (np.array(box[:2]) - t["last"]) / gap
        t["last"], t["box"], t["unseen"] = np.array(box[:2]), list(box[:5]), 0
        if box[5] >= self.sure:
            t["look"] = 0.9 * t["look"] + 0.1 * look

    def step(self, found, looks):
        """One new picture. Returns {ID: box} of everybody who is visible now."""
        found = list(zip(found, looks))
        for t in self.tracks:                                                     # 1. predict: where should everybody be now?
            t["speed"] = t["speed"] if t["unseen"] < 5 else t["speed"] * 0.5      # nobody walks straight on for ever
            t["box"][0] += t["speed"][0]
            t["box"][1] += t["speed"][1]
        sure, unsure = [f for f in found if f[0][5] >= self.sure], [f for f in found if f[0][5] < self.sure]

        near = lambda t, f: turned_iou(t["box"], f[0])
        alike = lambda t, f: float(t["look"] @ f[1])
        score = (lambda t, f: near(t, f) + alike(t, f) if near(t, f) > 0.1 else 0) if self.look else near
        lost, new = self._match(self.tracks, sure, score, 0.7 if self.look else 0.2)       # 2. match with the sure detections
        if self.low:
            lost, _ = self._match(lost, unsure, near, 0.3)                        # 3. then with the unsure ones
        if self.look:
            lost, new = self._match(lost, new, alike, self.SAME)                  # somebody we knew before, at another place?
        for t in lost:
            t["unseen"] += 1
        self.tracks = [t for t in self.tracks if t["unseen"] <= self.patience]    # 4. forget people after a while
        for box, look in new:                                                     # 5. everybody else is new
            self.tracks.append(dict(id=self.next_id, box=list(box[:5]), last=np.array(box[:2]), speed=np.zeros(2), look=look, unseen=0))
            self.next_id += 1
        return {t["id"]: list(t["box"]) for t in self.tracks if t["unseen"] == 0}


KINDS = {"SORT": dict(), "ByteTrack": dict(low=True), "DeepSORT": dict(look=True), "BoT-SORT": dict(low=True, look=True)}


@functools.lru_cache(maxsize=64)
def track(kind="SORT", patience=10, sure=0.5, first=0, last=None):
    """Runs the mini tracker over the clip. Returns, for every picture, {ID: box}."""
    _, _, found, looks = meeting()
    tracker = MiniTracker(**KINDS[kind], patience=patience, sure=sure)
    return [tracker.step(f, k) for f, k in zip(found[first:last], looks[first:last])]


def who_is_who(tracks, first=0):
    """For each real person: the ID that the tracker gave them in every picture (0 = not found, None = not in the room)."""
    people = meeting()[1]
    rows = {p: [] for p in ("coat", "black shirt", "blue jacket")}
    for n, now in enumerate(tracks, first):
        real = {p: box for *box, p in people[n]}
        ids = {}
        for score, i, p in sorted(((turned_iou(now[i], real[p]), i, p) for i in now for p in real), reverse=True):
            if score > 0.2 and p not in ids and i not in ids.values():              # an ID can belong to only one person
                ids[p] = i
        for p, row in rows.items():
            row.append(ids.get(p, 0) if p in real else None)
    return rows


def id_changes(rows):
    """How often did a person get another ID than before?"""
    count = 0
    for row in rows.values():
        ids = [i for i in row if i]
        count += sum(a != b for a, b in zip(ids, ids[1:]))
    return count


def _scene(n, tracks=None, first=0, trail=25, size=560):
    """Picture n of the clip, with the boxes of the detector, or with IDs and paths."""
    frames, _, found, _ = meeting()
    img = cv2.imdecode(frames[n], cv2.IMREAD_COLOR)
    if tracks is None:
        for f in found[n]:
            if f[5] >= 0.5:
                outline(img, f, GREEN)
                write(img, "person", (f[0] - 28, f[1]), size=0.5)
        return cv2.resize(img, (size, size))
    now = tracks[n - first]
    for i, box in now.items():
        colour = COLOURS[i % len(COLOURS)]
        path = [tracks[k][i][:2] for k in range(max(0, n - first - trail), n - first + 1) if i in tracks[k]]
        cv2.polylines(img, [np.array(path).round().astype(int)], False, colour, 3, cv2.LINE_AA)
        outline(img, box, colour, 3)
        write(img, f"ID {i}", (box[0] - 24, box[1]), size=0.7)
    return cv2.resize(img, (size, size))


def one_or_many(n=150):
    """Single and multiple object tracking on the same picture."""
    tracks = track("BoT-SORT", 90)
    only = min(tracks[n])
    show(_scene(n, [{i: b for i, b in now.items() if i == only} for now in tracks]), _scene(n, tracks),
         titles=["single object tracking: follow this one person", "multiple object tracking: follow everybody"], size=6)


def challenges():
    """Six difficult moments from real ceiling cameras."""
    simple = track("SORT", 10)
    part = lambda img, x, y, w, h: cv2.resize(img[y:y + h, x:x + w], (480, 360), interpolation=cv2.INTER_AREA)
    pair = lambda a, b, x, y, w, h: np.hstack([part(_scene(n, simple, trail=0, size=640), x, y, w, h)[:, 60:420] for n in (a, b)])
    crowd, truth = ceiling("exhibition")
    crowd = crowd.copy()
    for t in truth:
        outline(crowd, t, GREEN, 3)
    pictures = {"occlusion: the coat is behind the black shirt": part(_scene(506, simple, trail=0, size=640), 220, 460, 200, 150),
                "ID switch: before and after two people meet": pair(368, 378, 60, 60, 240, 180),
                "lost track: a person on a chair, half hidden by a bag": part(_scene(352, simple, trail=0, size=640), 380, 320, 200, 150),
                "crowded scene: who belongs to which box?": part(crowd, 560, 560, 480, 360),
                "motion blur: a fast walk in weak light": part(ceiling("street")[0], 60, 280, 330, 440),
                "comes back: ID 1 leaves the room, 8 seconds later ID 5 enters": pair(12, 118, 220, 460, 200, 150)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    for ax, (name, img) in zip(axes.ravel(), pictures.items()):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(name, fontsize=11)
        ax.set_axis_off()
    plt.tight_layout()
    plt.show()


def _title(img, text):
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def detection_or_tracking(first=130, last=330):
    """The same video twice: boxes only, and boxes with a memory."""
    tracks = track("BoT-SORT", 90)

    def both(n):
        ids = ", ".join(f"ID {i}" for i in tracks[n]) or "nobody"
        count = sum(f[5] >= 0.5 for f in meeting()[2][n])
        left, right = _title(_scene(n), "detection"), _title(_scene(n, tracks), "tracking")
        return side_by_side(left, right, height=594), f"detection says: <b>{count} people</b> &nbsp;·&nbsp; tracking says: <b>{ids}</b>"

    lab(both, n=film(first, last))


def step_lab(first=150, last=330):
    """One step of the tracker in slow motion."""
    steps = ["1. remember: the people of the last picture", "2. predict: where should they be now?",
             "3. detect: what does the detector find now?", "4. match: which box belongs to whom?"]

    def show_step(n, step):
        frames, _, found, _ = meeting()
        tracks = track("SORT", 10)
        gap = 6                                                                  # six pictures between "last" and "now", so that you see the movement
        img = cv2.imdecode(frames[n - gap if step < 2 else n], cv2.IMREAD_COLOR)
        img = cv2.resize(img, (1280, 1280))
        at = lambda b: [v * 2 for v in b[:4]] + [b[4]]
        guess = {}
        for i, box in tracks[n - gap].items():
            before = tracks[n - gap - 6].get(i, box)
            guess[i] = [2 * box[0] - before[0], 2 * box[1] - before[1], *box[2:]]
        if step in (0, 1):
            for i, box in tracks[n - gap].items():
                outline(img, at(box), COLOURS[i % len(COLOURS)], 5)
                write(img, f"ID {i}", (2 * box[0] - 40, 2 * box[1]), size=1.2)
        if step in (1, 3):
            for i, box in guess.items():
                outline(img, at(box), WHITE, 2)
                if step == 1:
                    a, b = tracks[n - gap][i][:2], box[:2]
                    cv2.arrowedLine(img, tuple(int(2 * v) for v in a), tuple(int(2 * v) for v in b), WHITE, 5, cv2.LINE_AA)
        if step in (2, 3):
            now = tracks[n]
            for f in found[n]:
                if f[5] >= 0.5:
                    i = max(now, key=lambda k: turned_iou(now[k], f), default=None) if step == 3 else None
                    outline(img, at(f), COLOURS[i % len(COLOURS)] if i else GREY, 6)
                    write(img, f"ID {i}" if i else "?", (2 * f[0] - 40, 2 * f[1]), size=1.2)
        return img, {0: "coloured boxes: the tracker knows these people", 1: "white boxes: the prediction, from the last movement",
                     2: "grey boxes: new detections. The detector does not know who they are",
                     3: "each new box gets the ID of the white prediction that it overlaps most"}[step]

    lab(show_step, width=640, n=slide("picture", first + 40, first, last), step=choose("step", list(zip(steps, range(4)))))


def _timeline(rows, mark=None, first=0, fps=10):
    """One row for each real person, one colour for each ID."""
    fig, ax = plt.subplots(figsize=(11, 1.9), dpi=100)
    for y, row in enumerate(rows.values()):
        start = 0
        for k in range(1, len(row) + 1):
            if k == len(row) or row[k] != row[start]:
                i, a, b = row[start], (first + start) / fps, (first + k) / fps
                if i is not None:
                    ax.barh(y, b - a, left=a, height=0.75, color="#dddddd" if i == 0 else np.array(COLOURS[i % len(COLOURS)][::-1]) / 255)
                    if i and b - a > 1.6:
                        ax.text((a + b) / 2, y, f"ID {i}", ha="center", va="center", color="white", weight="bold")
                start = k
    if mark is not None:
        ax.axvline(mark / fps, color="black", lw=1.5)
    ax.set_yticks(range(len(rows)), list(rows))
    ax.set_xlim(first / fps, (first + len(row)) / fps)
    ax.invert_yaxis()
    ax.set_xlabel("time (s)       one row for each real person, one colour for each ID       light grey: not found, white: not in the room")
    ax.spines[["top", "right"]].set_visible(False)
    return chart(fig)


def tracker_lab(first=0, last=None):
    """Choose a tracker and look for its mistakes."""
    last = last or len(meeting()[0]) - 1

    def run(kind, patience, sure, n):
        tracks = track(kind, patience, sure, first, last + 1)
        rows = who_is_who(tracks, first)
        used = {i for row in rows.values() for i in row if i}
        line = _timeline(rows, n, first)
        img = _scene(n, tracks, first, size=560)
        pad = np.full((560, line.shape[1], 3), 255, np.uint8)
        x = (line.shape[1] - 560) // 2
        pad[:, x:x + 560] = img
        return np.vstack([line, pad]), (f"real people: <b>3</b> &nbsp;·&nbsp; IDs used for them: <b>{len(used)}</b> &nbsp;·&nbsp; "
                                        f"a person got a new ID: <b>{id_changes(rows)} times</b>")

    lab(run, kind=choose("tracker (the idea of …)", list(KINDS)), patience=slide("remember a lost person (pictures)", 10, 0, 120, 5, live=False),
        sure=slide("a detection is sure from score", 0.5, 0.2, 0.9, 0.05, live=False), n=film(first, last))


def crossing(first, last, reveal=False):
    """The mini challenge: the video without IDs, or what a simple tracker makes of it."""
    tracks = track("SORT", 5, 0.5, first, last + 1) if reveal else None

    def look(n):
        return _scene(n, tracks, first, size=680), " &nbsp; ".join(f"ID {i}" for i in tracks[n - first]) if reveal else "Who is who? Follow each person."

    lab(look, n=film(first, last, 150))


# ---------------------------------------------------------------- Lecture 12: from demo to product
FAILURES = {"the camera cable is loose for 6 seconds": "camera", "the program crashes": "crash", "the program hangs": "hang", "the power is off for 3 seconds": "power"}


def survive(failure, old=False, again=False, restart=False, watchdog=0, seconds=60, step=0.1):
    """A simulation. At 10 s something fails; a person is in the room until 5 s, and again from 14 s to 24 s.
    Returns for every 0.1 s: is a person in the room, and does the system say CLEAR?"""
    START, BOOT, FAILS = 5, 20, 10                                               # seconds: start of the program, start of Linux, the failure
    inside = lambda t: t < 5 or 14 <= t < 24
    people, clear = [], []
    state, ready, connected, last, empty, said = "runs", 0, True, 0, 0, False
    for t in np.arange(0, seconds, step).round(1):
        if t == FAILS and failure != "camera":
            state = {"crash": "stopped", "hang": "hangs", "power": "no power"}[failure]
            ready = t + 2 + START if restart and failure == "crash" else t + 3 + BOOT + START if restart and failure == "power" else np.inf
        if state == "hangs" and watchdog and t >= FAILS + watchdog:              # no sign of life: stop it and start it again
            state, ready = "stopped", t + START
        if state in ("stopped", "no power") and t >= ready:
            state, connected, last, empty = "runs", True, t, 0
        cable = not (failure == "camera" and FAILS <= t < FAILS + 6)
        connected = cable and (connected or again)
        if state == "runs":
            if connected:
                last, empty = t, 0 if inside(t) else empty + 1
            said = empty >= 5 and (not old or t - last <= 0.5)
        elif state != "hangs":                                                   # nobody holds the contact: it opens. A program that hangs still holds it
            said = False
        people.append(inside(t))
        clear.append(said)
    return np.array(people), np.array(clear)


def failure_lab():
    """Something fails. Which protections keep the people safe, and bring the system back?"""
    def show_failure(failure, old, again, restart, watchdog):
        people, clear = survive(failure, old, again, restart, watchdog)
        t = np.arange(len(people)) / 10
        fig, ax = plt.subplots(figsize=(10, 2.3), dpi=100)
        for y, (values, yes, no) in enumerate([(people, "#4a7fb5", "#e6e6e6"), (clear, "#4a9a6a", "#d9a0a0"), (people & clear, "#d62f2f", "white")]):
            ax.broken_barh([(x, 0.1) for x in t[values]], (y - 0.36, 0.72), color=yes)
            ax.broken_barh([(x, 0.1) for x in t[~values]], (y - 0.36, 0.72), color=no)
        ax.axvline(10, color="black", ls="--")
        ax.set_yticks([0, 1, 2], ["a person is inside", "green: CLEAR", "DANGER"])
        ax.set_xlim(0, t[-1])
        ax.invert_yaxis()
        ax.set_xlabel("time (s)      dashed: the failure")
        ax.spines[["top", "right"]].set_visible(False)
        danger = (people & clear).sum() / 10
        return chart(fig), (f"dangerous: <b>{danger:.1f} s</b> &nbsp;·&nbsp; " + ("<b>it works again by itself</b>" if clear[-1] and _alive(clear)
                            else "<b>it does not work again: somebody has to come</b>"))

    _alive = lambda clear: not clear[150:240].all()                              # it noticed the person: so it is not only frozen on CLEAR
    lab(show_failure, failure=choose("what fails?", list(FAILURES.items())), old=tick("an old picture means NOT CLEAR"), again=tick("connect to the camera again"),
        restart=tick("start by itself after a crash or a power cut"), watchdog=slide("watchdog: restart after … s (0 = none)", 0, 0, 15))


@functools.lru_cache
def _dirty(week):
    """The entrance picture after some weeks of dust on the lens (computed): blurred, and with a grey veil. Also what the model finds."""
    clip = cv2.VideoCapture(str(MEDIA / "clip.mp4"))
    clip.set(cv2.CAP_PROP_POS_FRAMES, 340)
    veil = 0.035 * week
    img = cv2.GaussianBlur(clip.read()[1], (0, 0), 0.01 + 0.3 * week) * (1 - veil) + 170 * veil
    img = img.astype(np.uint8)
    boxes, scores = find_people(img, 0.25)
    return img, boxes, scores, cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def dirty_lens_lab():
    """The lens gets dirty, slowly. Which number tells us in time?"""
    weeks = range(0, 21, 2)
    seen = [_dirty(w) for w in weeks]
    lines = {"people found": [len(s[1]) for s in seen], "average score": [s[2].mean() for s in seen], "sharpness of the picture": [s[3] for s in seen]}
    missed = next(w for w, s in zip(weeks, seen) if len(s[1]) < len(seen[0][1]))

    def look(week, alarm):
        img, boxes, scores, _ = _dirty(week)
        fig, ax = plt.subplots(figsize=(6.2, 4), dpi=100)
        for (name, values), colour in zip(lines.items(), ("#c0504d", "#d98c3f", "#2f6fa8")):
            ax.plot(weeks, 100 * np.array(values) / values[0], "o-", color=colour, label=name)
        ax.axhline(alarm, color="#2f6fa8", ls="--", lw=1)
        ax.axvline(week, color="black", lw=1)
        ax.set(xlabel="weeks without cleaning", ylabel="% of the value with a clean lens", ylim=(0, 160))
        ax.legend(loc="upper right", ncols=2, fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        first = next((w for w, s in zip(weeks, seen) if 100 * s[3] / seen[0][3] < alarm), None)
        return side_by_side(draw(img, boxes, scores), chart(fig), height=400), (
            f"found: <b>{len(boxes)}</b> &nbsp;·&nbsp; average score: <b>{scores.mean():.2f}</b> &nbsp;·&nbsp; the sharpness alarm comes in week "
            f"<b>{first}</b>, fewer people are found from week <b>{missed}</b>")

    lab(look, week=slide("weeks without cleaning", 0, 0, 20, 2), alarm=slide("alarm if the sharpness is below (%)", 50, 1, 95))
