"""A6 · Rounding vs clipping: a loop toggling the int8 range, and a still of the error curve.

All numbers are computed from a synthetic activation tensor below (no hand-drawn curves).
"""
from manim import *

from style import *

# ---- data: a bell between 0 and 3.6, a thin decaying tail, one outlier at 30 --------------
rng = np.random.default_rng(0)
N = 1_000_000
X = np.concatenate([3.6 * rng.beta(2, 4, N - 1000), 3.0 + rng.exponential(1.0, 999), [30.0]])
VMAX = 30.0


def mse(clip):
    s = clip / 255
    q = np.clip(np.round(X / s), 0, 255) * s
    return float(((q - X) ** 2).mean())


CLIPS = np.linspace(2.5, 30, 111)
ERRS = np.array([mse(cl) for cl in CLIPS])
BEST = float(CLIPS[ERRS.argmin()])
E_FULL, E_CLIP4, E_BEST = mse(30.0), mse(4.0), float(ERRS.min())
assert 5 < BEST < 25 and E_BEST < E_FULL and E_BEST < E_CLIP4   # U-shaped: both ends are worse

# ---- layout ---------------------------------------------------------------------------------
HX0, HX1 = -6.2, 2.3            # histogram x range on screen (value 0 .. 30)
HB, HH = 0.55, 2.45             # histogram baseline and max bar height
RULER_Y = -0.15
BIN = 0.5
COL_X = 3.0                     # left edge of the numbers column


def vx(v):
    return HX0 + v / VMAX * (HX1 - HX0)


def fmt(e):
    return f"{e:.1e}".replace("e-0", "e-")


def histogram():
    counts, edges = np.histogram(X, bins=int(VMAX / BIN), range=(0, VMAX))
    logc = np.log10(counts + 1)
    bars = VGroup()
    for k, lc in enumerate(logc):
        h = lc / logc.max() * HH
        bars.add(Rectangle(width=(vx(BIN) - vx(0)) * 0.85, height=max(h, 0.001), stroke_width=0,
                           fill_color=BLUE, fill_opacity=1 if h > 0 else 0)
                 .move_to([vx(edges[k] + BIN / 2), HB, 0], aligned_edge=DOWN))
    base = Line([vx(0), HB, 0], [vx(VMAX), HB, 0], color=DIM, stroke_width=1.5)
    ticks = VGroup(*[T(str(v), size=18, color=DIM).move_to([vx(v), HB - 0.2, 0]) for v in (0, 4, 10, 20, 30)])
    lbl = T("activations (count, log scale)", size=22, color=DIM).move_to([vx(0), HB + HH + 0.3, 0], aligned_edge=LEFT)
    return bars, VGroup(base, ticks, lbl), counts, logc


def ruler(hi, color):
    g = VGroup(Line([vx(0), RULER_Y, 0], [vx(hi), RULER_Y, 0], color=color, stroke_width=3))
    for q in range(0, 256, 16):
        x = vx(q * hi / 255)
        g.add(Line([x, RULER_Y + 0.1, 0], [x, RULER_Y - 0.1, 0], color=color, stroke_width=2))
    g.add(Line([vx(hi), RULER_Y + 0.14, 0], [vx(hi), RULER_Y - 0.14, 0], color=color, stroke_width=3))
    g.add(T(f"int8 range 0 … {hi}", size=20, color=color).next_to([vx(0), RULER_Y, 0], DOWN, buff=0.2)
          .align_to([vx(0), 0, 0], LEFT))
    return g


def strip(hi, color):
    """Zoom on values 0..3: one line per int8 tick that lands there."""
    box = panel(6.2, 1.2).move_to([vx(0) + 3.1, -2.4, 0])
    x0, x1 = box.get_left()[0] + 0.25, box.get_right()[0] - 0.25
    step = hi / 255
    n = int(3.0 / step) + 1
    lines = VGroup(*[Line([x0 + k * step / 3.0 * (x1 - x0), -2.75, 0], [x0 + k * step / 3.0 * (x1 - x0), -2.35, 0],
                          color=color, stroke_width=1.2 if n > 60 else 2.5) for k in range(n)])
    head = T(f"values 0 … 3:  {n} ticks", size=20, color=TEXT) \
        .next_to(box.get_top(), DOWN, buff=0.08).align_to(box, LEFT).shift(RIGHT * 0.25)
    return VGroup(box, lines, head), n


def numbers(hi, step, err, kind, color):
    return VGroup(T(f"range 0 … {hi}", size=32, weight="BOLD", color=color),
                  T(f"step {step}", size=24, color=DIM),
                  M(f'MSE {c(fmt(err), color)}', size=30),
                  T(kind, size=22, color=color)).arrange(DOWN, aligned_edge=LEFT, buff=0.25) \
        .move_to([COL_X, 0.6, 0], aligned_edge=LEFT)


class A06aRangeChoice(LoopScene):
    """Toggle: cover everything (0..30) vs clip at 4."""

    def setup_base(self):
        self.bars, self.axis, counts, logc = histogram()
        self.r = ruler(30, AMBER)
        self.s, n1 = strip(30, AMBER)
        assert n1 == 26
        self.num = numbers(30, 0.118, E_FULL, "rounding error everywhere", AMBER)
        k4 = int(4 / BIN)
        self.tail = VGroup(*self.bars[k4:])
        edge_h = np.log10(counts[k4 - 1] + counts[k4:].sum() + 1) / logc.max() * HH
        self.edge = Rectangle(width=(vx(BIN) - vx(0)) * 0.85, height=edge_h, stroke_width=0, fill_color=RED,
                              fill_opacity=1).move_to(self.bars[k4 - 1], aligned_edge=DOWN)
        return [self.bars, self.axis, self.r, self.s, self.num]

    def body(self):
        self.wait(1.5)
        s2, n2 = strip(4, GREEN)
        assert n2 == 192
        self.play(FadeTransform(self.r, ruler(4, GREEN)), FadeTransform(self.s, s2),
                  FadeTransform(self.num, numbers(4, 0.016, E_CLIP4, "clipping error on the tail", RED)), run_time=1.0)
        self.play(*[Transform(b, self.edge.copy()) for b in self.tail], run_time=1.0)
        self.wait(0.6)


class A06ErrorCurve(StillScene):
    """Total error vs clip threshold, computed from the same data."""

    def body(self):
        PX0, PX1, PY0, PY1 = -5.6, 5.6, -2.7, 2.6
        ylo, yhi = -3.4, -2.1     # log10(error)
        assert ylo < np.log10(E_BEST) and np.log10(max(E_FULL, E_CLIP4)) < yhi

        def px(v):
            return PX0 + v / VMAX * (PX1 - PX0)

        def py(e):
            return PY0 + (np.log10(e) - ylo) / (yhi - ylo) * (PY1 - PY0)

        x_ax = Arrow([PX0, PY0, 0], [PX1 + 0.4, PY0, 0], buff=0, color=DIM, stroke_width=2, tip_length=0.18)
        y_ax = Arrow([PX0, PY0, 0], [PX0, PY1 + 0.4, 0], buff=0, color=DIM, stroke_width=2, tip_length=0.18)
        x_lbl = T("clip threshold", size=22, color=DIM).next_to(x_ax, DOWN, buff=0.4).align_to(x_ax, RIGHT)
        y_lbl = T("total error (MSE, log)", size=22, color=DIM).next_to(y_ax, RIGHT, buff=0.15).align_to(y_ax, UP)
        xt = VGroup(*[T(str(v), size=20, color=DIM).move_to([px(v), PY0 - 0.25, 0]) for v in (0, 4, 10, 20, 30)])
        ok = (ERRS > 10 ** ylo) & (ERRS < 10 ** yhi)
        curve = VMobject(color=TEXT, stroke_width=5).set_points_smoothly(
            [[px(cl), py(e), 0] for cl, e in zip(CLIPS[ok], ERRS[ok])])
        dots = VGroup(
            Dot([px(4), py(E_CLIP4), 0], color=RED, radius=0.12),
            Dot([px(BEST), py(E_BEST), 0], color=GREEN, radius=0.14),
            Dot([px(30), py(E_FULL), 0], color=AMBER, radius=0.12))
        lbls = VGroup(
            T(f"0 … 4: too narrow\nclipping · {fmt(E_CLIP4)}", size=22, color=RED, line_spacing=1.0)
            .next_to(dots[0], RIGHT, buff=0.25),
            T(f"0 … {BEST:.0f}: best\n{fmt(E_BEST)}", size=22, color=GREEN, line_spacing=1.0)
            .next_to(dots[1], UP, buff=0.3),
            T(f"0 … 30: too wide\nrounding · {fmt(E_FULL)}", size=22, color=AMBER, line_spacing=1.0)
            .next_to(dots[2], UP, buff=0.3).align_to(dots[2], RIGHT))
        self.add(x_ax, y_ax, x_lbl, y_lbl, xt, curve, dots, lbls)
