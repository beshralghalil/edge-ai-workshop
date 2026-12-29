"""Lecture 13: the demonstrations about data. The lecture calls one function for each of them.

The pictures are 96 pictures from two rooms, with all people labelled by hand: media/ceiling/dataset/ (see media/ATTRIBUTION.md)."""
from vision import *

DATA = CEILING / "dataset"
LABELS = json.loads((DATA / "labels.json").read_text())                     # picture -> boxes: centre x, y, width, height, angle in degrees
NAMES = sorted(LABELS)
SIZE = 640                                                                  # all pictures are 640 x 640
SECONDS_PER_BOX = 10                                                        # our estimate for drawing one box by hand


@functools.lru_cache
def load(name):
    return cv2.imread(str(DATA / name))


def sheet(images, colours=None, texts=None, columns=8, size=150):
    """Many small pictures in one, each with a coloured frame and a short text."""
    tiles = []
    for i, img in enumerate(images):
        tile = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        if colours:
            cv2.rectangle(tile, (0, 0), (size - 1, size - 1), colours[i], 9)
        if texts:
            write(tile, texts[i], (12, size - 14), size=0.45)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=WHITE))
    while len(tiles) % columns:
        tiles.append(np.full((size + 4, size + 4, 3), 255, np.uint8))
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])


# ---------------------------------------------------------------- collect
def collect_lab():
    """Which pictures of a video do we keep?"""
    people = json.loads((CEILING / "meeting_clip.json").read_text())["people"]
    clip, frames = cv2.VideoCapture(str(CEILING / "meeting_clip.mp4")), []
    for _ in people:
        frames.append(cv2.resize(clip.read()[1], (150, 150), interpolation=cv2.INTER_AREA))
    grey = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(int) for f in frames]

    def collect(every, change):
        kept = []
        for n in range(0, len(frames), round(every * 10)):                   # the clip has 10 pictures per second
            if not kept or 100 * np.mean(np.abs(grey[n] - grey[kept[-1]]) > 25) >= change:
                kept.append(n)
        boxes = sum(len(people[n]) for n in kept)
        more = f" (the first 40 of {len(kept)})" if len(kept) > 40 else ""
        return sheet([frames[n] for n in kept[:40]], texts=[f"{n / 10:.1f} s" for n in kept[:40]]), (
            f"we keep <b>{len(kept)} of {len(frames)}</b> pictures{more} &nbsp;·&nbsp; boxes to draw: <b>{boxes}</b> &nbsp;·&nbsp; "
            f"work: about <b>{boxes * SECONDS_PER_BOX / 60:.0f} minutes</b>")

    lab(collect, every=slide("look at the video every … seconds", 0.1, 0.1, 5.0, 0.1, live=False),
        change=slide("keep if … % of the picture changed", 0.0, 0.0, 10.0, 0.5, live=False))


# ---------------------------------------------------------------- clean
RAW = {}                                                                    # what is wrong with each picture in raw/ ("" = nothing)


def make_raw():
    """Writes the folder raw/: 16 good pictures, and 8 with typical problems that we have added. Returns the files."""
    folder = Path("raw")
    folder.mkdir(exist_ok=True)
    for old in folder.glob("picture_*.jpg"):
        old.unlink()
    good = [f"{room}_{n:02d}.jpg" for room, n in [("lab1", 0), ("lab1", 5), ("lab1", 11), ("lab1", 17), ("lab2", 2), ("lab2", 10), ("lab2", 11), ("lab2", 16),
                                                  ("meeting1", 1), ("meeting1", 6), ("meeting1", 12), ("meeting1", 18), ("meeting2", 3), ("meeting2", 9), ("meeting2", 15), ("meeting2", 21)]]
    pictures = [(load(n), "") for n in good]
    pictures += [(cv2.GaussianBlur(load(n), (0, 0), 4), "blurred") for n in ("lab1_08.jpg", "meeting1_15.jpg", "meeting2_06.jpg")]
    pictures += [(np.clip(load(n) * 1.03, 0, 255).astype(np.uint8), "copy") for n in (good[1], good[9], good[14])]
    pictures += [((load("lab1_20.jpg") * 0.06).astype(np.uint8), "lens covered"), (None, "broken file")]
    RAW.clear()
    for number, i in enumerate(np.random.default_rng(3).permutation(len(pictures)), 1):
        img, problem = pictures[i]
        path = folder / f"picture_{number:02d}.jpg"
        path.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes() if img is not None else b"")      # the copy was interrupted
        RAW[path.name] = problem
    return sorted(folder.glob("picture_*.jpg"))


def clean_lab(checks):
    """checks: file name -> None (cannot be opened) or its three numbers: sharp, bright, fingerprint."""
    images = {n: cv2.imread(f"raw/{n}") if c else np.full((SIZE, SIZE, 3), 60, np.uint8) for n, c in checks.items()}

    def clean(sharp, bright, copy):
        reasons, kept = {}, []
        for name, c in checks.items():
            if c is None:
                reasons[name] = "broken file"
            elif c["bright"] < bright:
                reasons[name] = "too dark"
            elif c["sharp"] < sharp:
                reasons[name] = "blurred"
            elif any(np.sum(c["fingerprint"] != checks[k]["fingerprint"]) < copy for k in kept):
                reasons[name] = "copy"
            else:
                kept.append(name)
        pair = {n for n, p in RAW.items() if p}
        lost = sum(n not in pair for n in reasons)
        return sheet(list(images.values()), [RED if n in reasons else GREEN for n in checks], [reasons.get(n, "") for n in checks]), (
            f"green: we keep <b>{len(kept)}</b> pictures, red: we remove <b>{len(reasons)}</b> &nbsp;·&nbsp; "
            f"bad pictures found: <b>{len(reasons) - lost} of {len(pair)}</b> &nbsp;·&nbsp; good pictures lost: <b>{lost}</b>")

    lab(clean, sharp=slide("remove if less sharp than", 0, 0, 800, 10), bright=slide("remove if darker than", 0, 0, 120, 1),
        copy=slide("copy if fewer bits differ than", 0, 0, 40, 1))


# ---------------------------------------------------------------- label
def draw_labels(name, boxes, colour=GREEN, thick=3):
    img = load(name).copy()
    for b in boxes:
        outline(img, b, colour, thick)
        write(img, b[5] if len(b) > 5 else "person", (b[0] - 28, b[1]), size=0.5)
    return img


def label_lab():
    """Label one person by hand, and compare with the label of the dataset."""
    img, truth = ceiling("meeting")
    person = max(truth, key=lambda b: abs(np.sin(np.radians(2 * b[4]))))     # the one that stands most diagonally
    s = 1.6
    left, top = np.clip(person[:2] - 200, 0, img.shape[0] - 400)
    view = cv2.resize(img[int(top):int(top) + 400, int(left):int(left) + 400], None, fx=s, fy=s)
    goal = [(person[0] - int(left)) * s, (person[1] - int(top)) * s, person[2] * s, person[3] * s, person[4]]

    def label(x, y, w, h, angle):
        mine, out = [x, y, w, h, angle], view.copy()
        outline(out, mine, AMBER, 3)
        same = turned_iou(mine, goal)
        if same >= 0.8:
            outline(out, goal, GREEN, 2)
        return out, f"your box and the label of the dataset: IoU <b>{same:.2f}</b>" + (" &nbsp; very good! (green: the label of the dataset)" if same >= 0.8 else "")

    lab(label, width=560, x=slide("left – right", 200, 0, 640), y=slide("up – down", 200, 0, 640), w=slide("width", 100, 20, 500),
        h=slide("height", 100, 20, 600), angle=slide("turn (degrees)", 0, -90, 90))


def wrong_labels():
    """Six labelled pictures. We have hidden a mistake in five of them. Returns: picture -> boxes (x, y, width, height, angle, class)."""
    labels = {n: [[*b, "person"] for b in LABELS[n]] for n in ("meeting1_12.jpg", "lab2_02.jpg", "meeting2_09.jpg", "lab1_05.jpg", "meeting1_18.jpg", "lab2_16.jpg")}
    a, b, c, d, e, _ = labels.values()
    a.pop(0)                                                                  # somebody is missing
    b[0][0] += 0.9 * b[0][3]                                                  # beside the person
    c[0][2:4] = c[0][3], c[0][2]                                              # width and height exchanged
    d.append([d[0][0] + 2, d[0][1] - 1, *d[0][2:]])                           # the same person twice
    e[1][5] = "chair"                                                         # the wrong class
    return labels


def show_labels(labels):
    lab(lambda n: (draw_labels(n, labels[n]), f"{len(labels[n])} labels"), width=640,
        n=choose("picture", [(f"picture {letter}", n) for letter, n in zip("ABCDEF", labels)]))


# ---------------------------------------------------------------- know the data
def data_lab():
    """Where do the people stand, how big are they, how many are there?"""
    def look(room):
        names = [n for n in NAMES if n.startswith(room)]
        boxes = np.array([b for n in names for b in LABELS[n]])
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.7), dpi=100)
        a.imshow(cv2.cvtColor(load(names[-1]), cv2.COLOR_BGR2RGB) if room else np.full((SIZE, SIZE, 3), 235, np.uint8), alpha=0.55)
        a.scatter(boxes[:, 0], boxes[:, 1], s=22, color="#d62f2f", edgecolor="white", lw=0.4)
        a.set_title("where are the people?")
        a.set_axis_off()
        b.hist(boxes[:, 3], bins=np.arange(0, 260, 20), color="#4a7fb5", edgecolor="white")
        b.set(title="how long are the boxes?", xlabel="pixels, of 640", ylabel="people")
        count = np.bincount([len(LABELS[n]) for n in names], minlength=7)
        c.bar(range(len(count)), count, color="#4a9a6a")
        c.set(title="how many people are in a picture?", xlabel="people", ylabel="pictures")
        for ax in (b, c):
            ax.spines[["top", "right"]].set_visible(False)
        return chart(fig), f"<b>{len(names)}</b> pictures, <b>{len(boxes)}</b> people &nbsp;·&nbsp; empty pictures: <b>{count[0]}</b>"

    lab(look, room=choose("pictures", [("all", ""), ("laboratory", "lab"), ("laboratory, second film", "lab2"), ("meeting room", "meeting")]))


# ---------------------------------------------------------------- split
def twins(train, test, how_many=3):
    """Test pictures (above) and the most similar training picture of each (below)."""
    small = {n: cv2.resize(cv2.cvtColor(load(n), cv2.COLOR_BGR2GRAY), (80, 80), interpolation=cv2.INTER_AREA).astype(int) for n in [*train, *test]}
    chosen = list(test)[::max(1, len(test) // how_many)][:how_many]
    near = [min(train, key=lambda t: np.abs(small[t] - small[n]).mean()) for n in chosen]
    show(*[load(n) for n in chosen], titles=[f"test: {n}" for n in chosen], size=4)
    show(*[load(n) for n in near], titles=[f"most similar in training: {n}" for n in near], size=4)


# ---------------------------------------------------------------- change the pictures
def augment(img, boxes, turn=0, mirror=False, light=1.0, blur=0, hide=0):
    """The changed picture, and the boxes that belong to it."""
    boxes = [list(b[:5]) for b in boxes]
    if mirror:
        img, boxes = img[:, ::-1], [[SIZE - x, y, w, h, -a] for x, y, w, h, a in boxes]
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), -turn, 1)               # OpenCV turns to the left, we turn to the right
    img = cv2.warpAffine(img, m, (SIZE, SIZE))
    boxes = [[*(m @ [x, y, 1]), w, h, a + turn] for x, y, w, h, a in boxes]
    img = np.clip(img * light, 0, 255).astype(np.uint8)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if hide:
        for x, y, w, h, a in boxes:
            r = np.radians(a)
            down = (0.5 - hide / 200) * h                                     # cover the end of the box
            cv2.fillPoly(img, [corners([x - down * np.sin(r), y + down * np.cos(r), w, h * hide / 100, a]).astype(int)], (114, 114, 114))
    return img, boxes


def augment_lab(name="meeting2_09.jpg"):
    def change(move, **values):
        img, boxes = augment(load(name), LABELS[name], **values)
        for b in boxes if move else LABELS[name]:
            outline(img, b, GREEN if move else RED, 3)
        return img, "The boxes move with the picture." if move else "<b>The boxes are at the old place.</b> The model would learn that the floor is a person."

    lab(change, width=560, turn=slide("turn (degrees)", 0, 0, 355, 5), mirror=tick("mirror left and right"), light=slide("light", 1.0, 0.2, 2.0, 0.1),
        blur=slide("blur", 0, 0, 8), hide=slide("hide a part of each person (%)", 0, 0, 60, 5), move=tick("move the boxes too", True))


# ---------------------------------------------------------------- does it help? one small model, many datasets
def _describe(piece):
    """A piece of 64 x 64 pixels as 1764 numbers: how strong are the edges in each direction, in each cell of 8 x 8 pixels ("HOG", 2005)."""
    grey = piece.astype(np.float32).mean(axis=2)
    dx, dy = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=1)
    direction = (np.degrees(np.arctan2(dy, dx)) % 180 / 20).astype(int) % 9
    cells = np.stack([(np.hypot(dx, dy) * (direction == k)).reshape(8, 8, 8, 8).sum(axis=(1, 3)) for k in range(9)], axis=-1)
    blocks = np.concatenate([cells[:-1, :-1], cells[1:, :-1], cells[:-1, 1:], cells[1:, 1:]], axis=-1)
    return (blocks / (np.linalg.norm(blocks, axis=-1, keepdims=True) + 1)).ravel()


def _alike(a, b):
    """How similar is every row of a to every row of b? 1 = the same."""
    return np.exp(-0.05 * np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0))


@functools.lru_cache
def _pieces():
    """For each picture: small pieces (64 x 64) with a person in it, and as many without. As numbers for the model: normal, mirrored, turned."""
    rng, pieces = np.random.default_rng(0), {}
    for name in NAMES:
        places = [(b[0], b[1], 1.1 * max(b[2:4]), 1) for b in LABELS[name]]
        while len(places) < 2 * len(LABELS[name]):
            a, r = rng.uniform(0, 2 * np.pi), rng.uniform(60, 300)
            x, y = SIZE / 2 + r * np.cos(a), SIZE / 2 + r * np.sin(a)
            if all(np.hypot(x - b[0], y - b[1]) > 0.7 * max(b[2:4]) for b in LABELS[name]):
                places.append((x, y, rng.uniform(50, 120), 0))
        cut = [cv2.resize(cv2.getRectSubPix(load(name), (int(s), int(s)), (x, y)), (64, 64)) for x, y, s, _ in places]
        views = [cut, [c[:, ::-1] for c in cut], *([np.rot90(c, k) for c in cut] for k in (1, 2, 3))]
        numbers = [np.array([_describe(c) for c in v], np.float32) for v in views]
        pieces[name] = numbers, np.array([p[3] for p in places], np.int32)
    return pieces


@functools.lru_cache(maxsize=None)
def experiment(test="new room", pictures=48, turned=False, wrong=0, seed=0):
    """Trains a small model ("is there a person in this piece?") and tests it. Returns the share of right answers.

    test: "same rooms" = random pictures of both rooms are the test; "new room" = train in one room, test in the other (average of both ways)."""
    pieces, rng, scores = _pieces(), np.random.default_rng(seed), []
    for room in ("lab", "meeting"):
        mixed = rng.permutation(NAMES)
        pool = list(mixed[24:]) if test == "same rooms" else [n for n in mixed if not n.startswith(room)]
        exam = list(mixed[:24]) if test == "same rooms" else [n for n in NAMES if n.startswith(room)]
        train = [n for n in pool if len(pieces[n][1])][:pictures]
        views = range(5) if turned else range(1)
        x = np.concatenate([pieces[n][0][v] for v in views for n in train])
        y = np.concatenate([pieces[n][1] for n in train])
        flip = rng.random(len(y)) < wrong / 100
        y = np.tile(np.where(flip, 1 - y, y), len(views))
        weights = np.linalg.solve(_alike(x, x) + np.eye(len(x)), 2.0 * y - 1)            # the training ("kernel ridge regression")
        answers = _alike(np.concatenate([pieces[n][0][0] for n in exam]), x) @ weights > 0
        scores.append(np.mean(answers == np.concatenate([pieces[n][1] for n in exam])))
    return float(np.mean(scores))


def experiment_lab():
    """Change the data, train the same model again, compare."""
    runs = []

    def run(test, pictures, turned, wrong):
        name = f"{test}, {pictures} pictures" + (", + turned copies" if turned else "") + (f", {wrong} % wrong labels" if wrong else "")
        score = 100 * experiment(test, pictures, turned, wrong)
        if name in dict(runs):
            runs.remove((name, score))
        runs.append((name, score))
        shown = runs[-7:]
        fig, ax = plt.subplots(figsize=(10, 0.8 + 0.42 * len(shown)), dpi=100)
        ax.barh(range(len(shown)), [s for _, s in shown], color=["#9db7cf"] * (len(shown) - 1) + ["#2f6fa8"], height=0.65)
        for y, (_, s) in enumerate(shown):
            ax.text(s + 0.6, y, f"{s:.0f} %", va="center", weight="bold")
        ax.set_yticks(range(len(shown)), [n for n, _ in shown])
        ax.axvline(50, color="#888", ls="--")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.set_xlabel("right answers (%)      dashed line: only guessing")
        ax.spines[["top", "right"]].set_visible(False)
        return chart(fig), f"this dataset: <b>{score:.0f} %</b> right answers"

    lab(run, test=choose("test with", [("other pictures of the same rooms", "same rooms"), ("a room that the model has never seen", "new room")]),
        pictures=slide("pictures for the training", 48, 4, 48, 4, live=False), turned=tick("add turned and mirrored copies"),
        wrong=slide("wrong labels (%)", 0, 0, 50, 5, live=False))


if __name__ == "__main__":                                                  # self-check: python notebooks/common/dataset.py
    box = LABELS["meeting2_09.jpg"][0]
    mark = np.zeros((SIZE, SIZE, 3), np.uint8)
    cv2.fillPoly(mark, [corners(box).astype(int)], WHITE)
    for turn, mirror in ((0, True), (90, False), (35, True)):               # the box must still lie on the white area after the change
        changed, (moved,) = augment(mark, [box], turn=turn, mirror=mirror)
        area = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillPoly(area, [corners(moved).astype(int)], 255)
        both, either = np.sum((area > 0) & (changed[..., 0] > 127)), np.sum((area > 0) | (changed[..., 0] > 127))
        assert both / either > 0.93, (turn, mirror, both / either)
    danger = lambda *a, **k: round(float(np.sum(np.logical_and(*survive(*a, **k)))) / 10, 1)
    assert [danger(f) for f in FAILURES.values()] == [10, 0, 10, 0]
    assert danger("camera", old=True) == 0 and danger("hang", watchdog=8) == 4 and danger("hang", watchdog=4) == 0
    assert experiment("new room", turned=True) > experiment("new room") + 0.05 > 0.55
    print("ok")
