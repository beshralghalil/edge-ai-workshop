"""A9 · How YOLO sees, as three short loops: the three grids, one cell's DFL box, and 8,400 guesses -> candidates."""
from manim import *

from style import *

S = 5.4                             # on-screen size of the 640x640 input
K = S / 640                         # units per input pixel
IMG_TL = np.array([-6.6, 2.95, 0])  # top-left of the input image on screen
PANEL_X = 2.95                      # centre x of the right-hand panel
PERSONS = [(192, 160, 352, 544), (420, 250, 530, 520)]   # boxes in input pixels
CELL = (8, 11)                      # picked cell on the stride-32 grid (column, row)
STRIDE = 32
SIDES = ["left", "top", "right", "bottom"]
SIDE_COLORS = [BLUE, AMBER, BLUE, AMBER]

# symmetric bump over 6 bins; centred on d it has expected value exactly d
BUMP = [.03, .10, .37, .37, .10, .03]


def dist(d):
    """16-bin probability over distances 0..15 cells with expected value d."""
    p = [0.0] * 16
    for i, w in enumerate(BUMP):
        p[int(d - 2.5) + i] = w
    return p


def at(x, y):
    return IMG_TL + np.array([x * K, -y * K, 0])


def box_rect(x1, y1, x2, y2, **kw):
    return Rectangle(width=(x2 - x1) * K, height=(y2 - y1) * K, fill_opacity=0, **kw) \
        .move_to(at((x1 + x2) / 2, (y1 + y2) / 2))


def person(x1, y1, x2, y2, color):
    head_d = (x2 - x1) * 0.55
    head = Circle(radius=head_d * K / 2, fill_color=color, fill_opacity=1, stroke_width=0) \
        .move_to(at((x1 + x2) / 2, y1 + head_d / 2))
    body = RoundedRectangle(width=(x2 - x1) * K, height=(y2 - y1 - head_d - 8) * K, corner_radius=0.15,
                            fill_color=color, fill_opacity=1, stroke_width=0) \
        .move_to(at((x1 + x2) / 2, (y1 + head_d + 8 + y2) / 2))
    return VGroup(head, body)


def grid(n, color, width):
    step = S / n
    lines = [Line(at(0, 0) + RIGHT * i * step, at(0, 640) + RIGHT * i * step) for i in range(n + 1)]
    lines += [Line(at(0, 0) + DOWN * i * step, at(640, 0) + DOWN * i * step) for i in range(n + 1)]
    return VGroup(*lines).set_stroke(color, width, opacity=0.7)


def input_image():
    img = VGroup(
        Square(S, fill_color="#20374d", fill_opacity=1, stroke_width=0).move_to(at(320, 320)),
        Rectangle(width=S, height=170 * K, fill_color="#2b4a3a", fill_opacity=1, stroke_width=0)
        .move_to(at(320, 640 - 85)),
        person(*PERSONS[0], color="#d9a066"),
        person(*PERSONS[1], color="#9db4d0"),
    )
    lbl = T("input 640 × 640", size=20, color=DIM).next_to(img, UP, buff=0.1).align_to(img, LEFT)
    return VGroup(img, lbl)


CX, CY = (CELL[0] + 0.5) * STRIDE, (CELL[1] + 0.5) * STRIDE
DISTS = [2.5, 6.5, 2.5, 5.5]   # cells; × stride gives the box sides
assert PERSONS[0] == (CX - 2.5 * STRIDE, CY - 6.5 * STRIDE, CX + 2.5 * STRIDE, CY + 5.5 * STRIDE)


class A09aGrids(LoopScene):
    def setup_base(self):
        return [input_image()]

    def body(self):
        rows = VGroup()
        specs = [(80, 8, "6,400", 0.6), (40, 16, "1,600", 1.0), (20, 32, "400", 1.6)]
        shown = None
        for i, (n, stride, count, w) in enumerate(specs):
            g = grid(n, TEXT, w)
            row = VGroup(T(f"{n} × {n} = {count} cells", size=28),
                         T(f"stride {stride} px", size=22, color=DIM)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            row.move_to([0, 2.3 - i * 1.3, 0]).align_to([-0.4, 0, 0], LEFT)
            rows.add(row)
            anims = [Create(g, lag_ratio=0.01), FadeIn(row, shift=LEFT * 0.2)]
            if shown is not None:
                anims += [FadeOut(shown), rows[i - 1].animate.set_opacity(0.5)]
            self.play(*anims, run_time=1.1)
            self.wait(0.4)
            shown = g
        total = VGroup(Line(LEFT * 2.8, RIGHT * 2.8, color=DIM),
                       M(f"total {c('8,400', AMBER)} cells", size=32, weight="BOLD")) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2).next_to(rows, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(rows.animate.set_opacity(1), FadeIn(total), run_time=0.6)


class A09bDflBox(LoopScene):
    def setup_base(self):
        cell = Square(STRIDE * K, fill_color=AMBER, fill_opacity=0.6, stroke_color=AMBER, stroke_width=3) \
            .move_to(at(CX, CY))
        return [input_image(), grid(20, TEXT, 1.2).set_stroke(opacity=0.35), cell]

    def body(self):
        rng = np.random.default_rng(9)
        probs = rng.uniform(0.005, 0.07, 80)
        probs[0] = 0.91
        bw, x0, base = 0.082, -0.45, 1.55
        bars = VGroup(*[Rectangle(width=bw * 0.7, height=max(p, 0.01) * 1.2, stroke_width=0,
                                  fill_color=GREEN if j == 0 else DIM, fill_opacity=1)
                        .move_to([x0 + j * bw, base, 0], aligned_edge=DOWN) for j, p in enumerate(probs)])
        cls_title = T("80 class scores", size=20, color=DIM).move_to([PANEL_X, 3.25, 0])
        cls_lbl = T("person 0.91", size=22, color=GREEN, weight="BOLD") \
            .next_to(bars[0], RIGHT, buff=0.15).align_to(bars[0], UP)
        self.play(FadeIn(cls_title), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.01),
                  FadeIn(cls_lbl), run_time=1.0)

        hbw, hbase = 0.1, -0.75
        hists, exps = VGroup(), VGroup()
        for k, (side, d, col) in enumerate(zip(SIDES, DISTS, SIDE_COLORS)):
            p = dist(d)
            assert abs(sum(b * pb for b, pb in enumerate(p)) - d) < 1e-9 and abs(sum(p) - 1) < 1e-9
            hx = -0.6 + k * 1.8
            h = VGroup(*[Rectangle(width=hbw * 0.8, height=max(pb, 0.006) * 2.6, stroke_width=0,
                                   fill_color=col, fill_opacity=1)
                         .move_to([hx + b * hbw, hbase, 0], aligned_edge=DOWN + LEFT) for b, pb in enumerate(p)])
            axis = Line([hx, hbase, 0], [hx + 16 * hbw, hbase, 0], color=DIM, stroke_width=1.5)
            title = T(side, size=20, color=col).move_to([hx + 0.8, 0.85, 0])
            hists.add(VGroup(axis, h, title))
            exps.add(VGroup(T(f"{d} cells", size=20), T(f"{d * STRIDE:g} px", size=20, color=col))
                     .arrange(DOWN, buff=0.08).next_to(axis, DOWN, buff=0.15))
        bins_note = T("16 bins per side: distance 0…15 cells", size=20, color=DIM).move_to([PANEL_X, 1.2, 0])
        self.play(FadeIn(bins_note), LaggedStart(*[FadeIn(h, shift=UP * 0.2) for h in hists], lag_ratio=0.15),
                  run_time=1.2)
        self.play(LaggedStart(*[FadeIn(e) for e in exps], lag_ratio=0.2), run_time=1.0)

        centre = at(CX, CY)
        arrows = VGroup(*[Arrow(centre, centre + v * d * STRIDE * K, buff=0, color=col, stroke_width=5,
                                max_tip_length_to_length_ratio=0.15)
                          for v, d, col in zip([LEFT, UP, RIGHT, DOWN], DISTS, SIDE_COLORS)])
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.2), run_time=1.0)
        self.play(Create(box_rect(*PERSONS[0], stroke_color=GREEN, stroke_width=4)), run_time=0.7)


class A09cCandidates(LoopScene):
    def setup_base(self):
        return [input_image()]

    def body(self):
        rng = np.random.default_rng(9)
        guesses = VGroup()
        for _ in range(260):
            x, y = rng.uniform(0, 640, 2)
            w, h = rng.uniform(20, 200, 2)
            guesses.add(box_rect(max(x - w / 2, 0), max(y - h / 2, 0), min(x + w / 2, 640), min(y + h / 2, 640),
                                 stroke_color=TEXT, stroke_width=1, stroke_opacity=0.5))
        near = VGroup()
        for (x1, y1, x2, y2) in PERSONS:
            for _ in range(14):
                j = rng.normal(0, 18, 4)
                near.add(box_rect(x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3],
                                  stroke_color=TEXT, stroke_width=1.2, stroke_opacity=0.5))
        keep_idx = [0, 3, 5, 9, 14, 17, 22]
        keep = VGroup(*[near[i] for i in keep_idx])
        drop = VGroup(*[b for i, b in enumerate(near) if i not in keep_idx])

        def step(text, sub, y, color=AMBER):
            return VGroup(T(text, size=28, color=color), T(sub, size=22, color=DIM)) \
                .arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([0, y, 0]).align_to([-0.4, 0, 0], LEFT)

        s0 = step("8,400 raw guesses", "only some drawn", 2.2, TEXT)
        s1 = step("1. class pre-filter", "→ background cells gone", 0.8)
        s2 = step("2. score > 0.25", f"→ {len(keep_idx)} candidates", -0.6, GREEN)
        self.play(LaggedStart(*[Create(g) for g in [*guesses, *near]], lag_ratio=0.004), FadeIn(s0), run_time=1.6)
        self.wait(0.4)
        self.play(FadeIn(s1), FadeOut(guesses), run_time=1.0)
        self.wait(0.3)
        self.play(FadeIn(s2), FadeOut(drop), keep.animate.set_stroke(GREEN, width=2.5, opacity=0.9), run_time=1.0)
