"""A8 · Letterbox: two loops (letterbox in, box back out) and a still (the wrong way: stretching)."""
from manim import *

from style import *

K = 0.006                      # manim units per image pixel (everything drawn to scale)
W, H, N = 1280, 720, 640       # camera frame and network input size
SCALE = min(N / W, N / H)      # 0.5
PAD_Y = (N - H * SCALE) / 2    # 140
GREY_114 = "#727272"
ORIG_TL = np.array([-6.6, 3.0, 0])   # top-left corner of the camera frame on screen
NET_TL = np.array([2.76, 2.88, 0])   # top-left corner of the 640x640 square
PERSON = (400, 200, 600, 600)        # person in the camera frame (x1, y1, x2, y2)
NET_BOX = (200, 240, 300, 440)       # what the network reports
assert SCALE == 0.5 and PAD_Y == 140
assert NET_BOX == (PERSON[0] * SCALE, PERSON[1] * SCALE + PAD_Y,
                   PERSON[2] * SCALE, PERSON[3] * SCALE + PAD_Y)


def at(tl, x, y):
    """Image pixel (x right, y down) -> screen point for an image whose top-left is tl."""
    return tl + np.array([x * K, -y * K, 0])


def rect(tl, x1, y1, x2, y2, **kw):
    r = Rectangle(width=(x2 - x1) * K, height=(y2 - y1) * K, **kw)
    return r.move_to(at(tl, (x1 + x2) / 2, (y1 + y2) / 2))


def person(tl, x1, y1, x2, y2, color):
    head_d = (x2 - x1) * 0.55
    head = Circle(radius=head_d * K / 2, fill_color=color, fill_opacity=1, stroke_width=0) \
        .move_to(at(tl, (x1 + x2) / 2, y1 + head_d / 2))
    body = RoundedRectangle(width=(x2 - x1) * K, height=(y2 - y1 - head_d - 10) * K,
                            corner_radius=0.18, fill_color=color, fill_opacity=1, stroke_width=0)
    body.move_to(at(tl, (x1 + x2) / 2, (y1 + head_d + 10 + y2) / 2))
    return VGroup(head, body)


def camera_frame(tl):
    """A simple 1280x720 scene: sky, ground, a tree, two people."""
    return VGroup(
        rect(tl, 0, 0, W, H, fill_color="#20374d", fill_opacity=1, stroke_width=0),
        rect(tl, 0, 560, W, H, fill_color="#2b4a3a", fill_opacity=1, stroke_width=0),
        rect(tl, 1080, 300, 1110, 580, fill_color="#5a4632", fill_opacity=1, stroke_width=0),
        Circle(radius=110 * K, fill_color="#3c7a55", fill_opacity=1, stroke_width=0)
        .move_to(at(tl, 1095, 260)),
        person(tl, *PERSON, color="#d9a066"),
        person(tl, 820, 280, 940, 560, color="#9db4d0"),
    )


def size_label(text, mobj, side, color=DIM):
    return T(text, size=20, color=color).next_to(mobj, side, buff=0.12)


def camera_and_square():
    frame = camera_frame(ORIG_TL)
    frame_lbl = size_label("camera frame  1280 × 720", frame, UP).align_to(frame, LEFT)
    sq = rect(NET_TL, 0, 0, N, N, stroke_color=TEXT, stroke_width=2, fill_opacity=0)
    sq_lbl = size_label("network input  640 × 640", sq, UP).align_to(sq, LEFT)
    return frame, frame_lbl, sq, sq_lbl


def letterboxed(frame):
    small = frame.copy().scale(SCALE).move_to(at(NET_TL, N / 2, N / 2))
    bars = VGroup(rect(NET_TL, 0, 0, N, PAD_Y, fill_color=GREY_114, fill_opacity=1, stroke_width=0),
                  rect(NET_TL, 0, N - PAD_Y, N, N, fill_color=GREY_114, fill_opacity=1, stroke_width=0))
    pad_lbls = VGroup(*[T("pad 140", size=20, color=BG).move_to(b) for b in bars])
    return small, bars, pad_lbls


def formula(lines, color=TEXT):
    g = VGroup(*[T(l, size=24, font=MONO, color=color) for l in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
    return fit(g, max_w=2 * SAFE_X).move_to([0, -2.4, 0])


class A08aLetterbox(LoopScene):
    """1280x720 -> scale 0.5 -> 640x360 inside 640x640, grey bars of 140 on top and bottom."""

    def setup_base(self):
        self.frame, frame_lbl, self.sq, sq_lbl = camera_and_square()
        return [self.frame, frame_lbl, self.sq, sq_lbl]

    def body(self):
        f1 = formula(["scale = min(640/1280, 640/720) = 0.5"])
        self.play(FadeIn(f1), run_time=0.5)
        small, bars, pad_lbls = letterboxed(self.frame)
        self.play(TransformFromCopy(self.frame, small), run_time=1.5)
        f2 = formula(["scale = min(640/1280, 640/720) = 0.5", "pad_y = (640 − 360) / 2 = 140"])
        self.play(FadeIn(bars), FadeIn(pad_lbls), FadeTransform(f1, f2), run_time=0.8)
        self.add(self.sq)   # outline on top of the bars


class A08bUnletterbox(LoopScene):
    """A box found in network coordinates maps back: minus the padding, divided by the scale."""

    def setup_base(self):
        frame, frame_lbl, sq, sq_lbl = camera_and_square()
        small, bars, pad_lbls = letterboxed(frame)
        f = formula(["x = (x_net − pad_x) / scale", "y = (y_net − pad_y) / scale"], AMBER)
        return [frame, frame_lbl, small, bars, pad_lbls, sq, sq_lbl, f]

    def body(self):
        box = rect(NET_TL, *NET_BOX, stroke_color=GREEN, stroke_width=5, fill_opacity=0)
        under = at(NET_TL, N / 2, N) + DOWN * 0.35       # label spot under the square
        lbl = T("(200, 240) – (300, 440)", size=22, color=GREEN).move_to(under)
        self.play(Create(box), FadeIn(lbl), run_time=0.8)
        self.wait(0.6)
        lbl1 = T("− pad:  (200, 100) – (300, 300)", size=19, color=GREEN).move_to(under)
        self.play(box.animate.shift(UP * PAD_Y * K), FadeTransform(lbl, lbl1), run_time=1.0)
        self.wait(0.6)
        target = rect(ORIG_TL, *PERSON, stroke_color=GREEN, stroke_width=5, fill_opacity=0)
        lbl2 = T("÷ 0.5:  (400, 200) – (600, 600)", size=22, color=GREEN, weight="BOLD").next_to(target, UP, buff=0.1)
        self.play(Transform(box, target), FadeTransform(lbl1, lbl2), run_time=1.4)


class A08StretchWrong(StillScene):
    """The wrong way: stretch 1280x720 to 640x640 and the people get squashed."""

    def body(self):
        frame, frame_lbl, sq, sq_lbl = camera_and_square()
        stretched = frame.copy().stretch(N / W, 0).stretch(N / H, 1).move_to(sq)
        outline = sq.copy().set_stroke(RED, 4)
        wrong = T("✗ stretched", size=24, color=RED, weight="BOLD").move_to(sq_lbl, aligned_edge=LEFT)
        self.add(frame, frame_lbl, stretched, outline, wrong)
