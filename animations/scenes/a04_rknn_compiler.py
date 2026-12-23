"""A4 · What the compiler does, as short loops: fuse, fold constants, tile & schedule; plus a still."""
from manim import *

from style import *

NODE_Y = 1.15        # row of graph nodes
CHIP_Y = 0.25        # weight chips under the nodes
CONST_Y = -0.6      # small grey constant nodes
DRAM_Y = -1.75       # DRAM bar
NODE_W, NODE_H = 1.45, 0.8


def node(label, x, color=BLUE, width=NODE_W, fill=PANEL):
    box = RoundedRectangle(width=width, height=NODE_H, corner_radius=0.1,
                           fill_color=fill, fill_opacity=1, stroke_color=color, stroke_width=3)
    txt = fit(T(label, size=22, color=TEXT if fill == PANEL else BG, weight="BOLD"),
              max_w=width - 0.2)
    return VGroup(box, txt).move_to([x, NODE_Y, 0])


def chip(label, x, color=BLUE):
    """Weight tensor attached under a node."""
    box = RoundedRectangle(width=0.85, height=0.42, corner_radius=0.06, fill_color=color,
                           fill_opacity=0.25, stroke_color=color, stroke_width=2)
    return VGroup(box, T(label, size=18, color=color)).move_to([x, CHIP_Y, 0])


def const(label, x):
    dot = RoundedRectangle(width=1.1, height=0.4, corner_radius=0.18, fill_color="#2a3642",
                           fill_opacity=1, stroke_color=DIM, stroke_width=1.5)
    return VGroup(dot, T(label, size=18, color=DIM)).move_to([x, CONST_Y, 0])


def edge(a, b):
    return Arrow(a.get_right(), b.get_left(), buff=0.05, stroke_width=3, color=DIM,
                 tip_length=0.15, max_tip_length_to_length_ratio=0.5)


def arc(a, b, color=DIM):
    return CurvedArrow(a.get_top() + UP * 0.02, b.get_top() + UP * 0.02, angle=-PI / 2.6,
                       color=color, stroke_width=2.5, tip_length=0.15)


def file_icon(name, color=AMBER, w=1.5, h=1.9):
    fold = 0.4
    body = Polygon([0, 0, 0], [w - fold, 0, 0], [w, -fold, 0], [w, -h, 0], [0, -h, 0],
                   fill_color=PANEL, fill_opacity=1, stroke_color=color, stroke_width=3)
    corner = Polygon([w - fold, 0, 0], [w - fold, -fold, 0], [w, -fold, 0],
                     stroke_color=color, stroke_width=3)
    label = fit(T(name, size=22, color=color, weight="BOLD"), max_w=w - 0.2) \
        .move_to([w / 2, -h * 0.62, 0])
    return VGroup(body, corner, label).move_to(ORIGIN)


def xs_for(widths, gap=0.48):
    left = -(sum(widths) + gap * (len(widths) - 1)) / 2
    return [left + sum(widths[:i]) + gap * i + widths[i] / 2 for i in range(len(widths))]


def dram_bar():
    bar = VGroup(Rectangle(width=12.8, height=0.5, fill_color="#3a2a12", fill_opacity=1,
                           stroke_color=AMBER, stroke_width=1.5),
                 T("DRAM", size=20, color=AMBER, weight="BOLD")).move_to([0, DRAM_Y, 0])
    bar[1].align_to(bar[0], LEFT).shift(RIGHT * 0.25)
    return bar


def trip(a, b):
    """Write a's result down to DRAM, read it back up into b."""
    p0 = a.get_corner(DR) + LEFT * 0.1
    p1 = b.get_corner(DL) + RIGHT * 0.1
    top = DRAM_Y + 0.27
    return VGroup(DashedLine(p0, [p0[0], top, 0], color=RED, stroke_width=2.5, dash_length=0.1),
                  Arrow([p1[0], top, 0], p1, buff=0, color=RED, stroke_width=2.5, tip_length=0.14))


def trips_label(n, color):
    return T(f"DRAM round-trips: {n}", size=24, color=color).move_to([0, DRAM_Y - 0.75, 0])


class A04aFuse(LoopScene):
    def setup_base(self):
        names = ["Conv", "BatchNorm", "Sigmoid", "Mul", "Conv"]
        widths = [1.35, 1.95, 1.7, 1.2, 1.35]
        xs = xs_for(widths, gap=0.7)
        self.n = [node(t, x, width=w) for t, x, w in zip(names, xs, widths)]
        self.e = [edge(self.n[i], self.n[i + 1]) for i in range(4)]
        self.silu = arc(self.n[1], self.n[3])
        self.trips = [trip(self.n[i], self.n[i + 1]) for i in range(3)]
        self.lbl = trips_label(3, RED)
        return [*self.n, *self.e, self.silu, dram_bar(), *self.trips, self.lbl]

    def body(self):
        flashes = [ShowPassingFlash(t.copy().set_stroke(RED, width=7), time_width=0.6) for t in self.trips]
        self.play(LaggedStart(*flashes, lag_ratio=0.3), run_time=1.6)
        conv1, mul = self.n[0], self.n[3]
        fused = node("Conv + BN + SiLU", 0, color=AMBER, width=mul.get_right()[0] - conv1.get_left()[0], fill=AMBER)
        fused.move_to([(mul.get_right()[0] + conv1.get_left()[0]) / 2, mul.get_center()[1], 0])
        self.play(*[FadeOut(m) for m in (*self.n[:4], *self.e[:3], self.silu, *self.trips, self.lbl)], run_time=0.5)
        self.play(FadeIn(fused, scale=0.9), FadeIn(trips_label(0, GREEN).move_to(self.lbl)), run_time=0.5)
        self.play(Indicate(fused, color=AMBER, scale_factor=1.05), run_time=0.8)


class A04bFoldConstants(LoopScene):
    def setup_base(self):
        names = ["Conv+BN+SiLU", "Conv", "Add", "Resize"]
        widths = [2.7, 1.35, 1.2, 1.9]
        xs = xs_for(widths, gap=0.9)
        n = [node(t, x, width=w, color=AMBER if i == 0 else BLUE, fill=AMBER if i == 0 else PANEL)
             for i, (t, x, w) in enumerate(zip(names, xs, widths))]
        self.resize = n[3]
        es = [edge(n[i], n[i + 1]) for i in range(3)]
        self.consts = [const(t, xs[3] - 1.45 * k) for t, k in (("Shape", 2), ("Gather", 1), ("Mul", 0))]
        self.cedges = [Arrow(self.consts[0].get_right(), self.consts[1].get_left(), buff=0.05, color=DIM,
                             stroke_width=2, tip_length=0.12),
                       Arrow(self.consts[1].get_right(), self.consts[2].get_left(), buff=0.05, color=DIM,
                             stroke_width=2, tip_length=0.12),
                       Arrow(self.consts[2].get_top(), self.resize.get_bottom(), buff=0.05, color=DIM,
                             stroke_width=2, tip_length=0.12)]
        self.tag = T("computed at run time", size=20, color=DIM).next_to(self.consts[0], DOWN, buff=0.3) \
            .align_to(self.consts[0], LEFT)
        mobs = [*n, *es, *self.consts, *self.cedges, self.tag]
        VGroup(*mobs).shift(DOWN * 0.6)        # centre the diagram in the frame
        return mobs

    def body(self):
        hl = SurroundingRectangle(VGroup(*self.consts), color=AMBER, buff=0.12, corner_radius=0.1)
        self.play(Create(hl), run_time=0.6)
        self.play(FadeOut(hl), FadeOut(self.tag),
                  *[FadeOut(m, target_position=self.resize.get_center(), scale=0.2) for m in self.consts],
                  *[FadeOut(m) for m in self.cedges], run_time=1.0)
        folded = node("Resize ×2", self.resize.get_center()[0], width=1.9).move_to(self.resize)
        self.play(FadeOut(self.resize), FadeIn(folded),
                  FadeIn(T("constant, computed once at build", size=20, color=GREEN)
                         .next_to(self.resize, DOWN, buff=0.5)), run_time=0.6)
        self.play(Indicate(folded, color=GREEN, scale_factor=1.08), run_time=0.8)


class A04cTiling(LoopScene):
    def setup_base(self):
        ts = 0.72
        self.tiles = VGroup(*[Square(ts, fill_color=BLUE, fill_opacity=0.55, stroke_color=BG, stroke_width=3)
                              for _ in range(16)]).arrange_in_grid(4, 4, buff=0).move_to([-5.0, 0.3, 0])
        t_lbl = T("feature map 80×80×64\n(in DRAM)", size=20, color=DIM, line_spacing=1.0) \
            .next_to(self.tiles, DOWN, buff=0.3)
        self.sram = VGroup(RoundedRectangle(width=2.3, height=3.2, corner_radius=0.12, fill_color=PANEL,
                                            fill_opacity=1, stroke_color=GREEN, stroke_width=3),
                           T("NPU SRAM", size=22, color=GREEN, weight="BOLD")).move_to([-1.5, 0.3, 0])
        self.sram[1].next_to(self.sram[0].get_top(), DOWN, buff=0.15)
        self.cores = VGroup()
        for i in range(3):
            box = RoundedRectangle(width=2.4, height=0.9, corner_radius=0.1, fill_color=PANEL,
                                   fill_opacity=1, stroke_color=AMBER, stroke_width=3)
            lbl = T(f"core {i}", size=22, color=AMBER).move_to(box).align_to(box, RIGHT).shift(LEFT * 0.25)
            self.cores.add(VGroup(box, lbl))
        self.cores.arrange(DOWN, buff=0.3).move_to([1.75, 0.3, 0])
        self.out = VGroup(*[Square(ts, fill_color=GREEN, fill_opacity=0.0, stroke_color=DIM, stroke_width=1.5)
                            for _ in range(16)]).arrange_in_grid(4, 4, buff=0).move_to([5.0, 0.3, 0])
        o_lbl = T("output", size=20, color=DIM).next_to(self.out, DOWN, buff=0.3).align_to(t_lbl, UP)
        return [self.tiles, t_lbl, self.sram, self.cores, self.out, o_lbl]

    def body(self):
        slots = [self.sram[0].get_center() + UP * (0.6 - 0.8 * k) for k in range(3)]
        for r in range(6):
            idx = [i for i in range(r * 3, r * 3 + 3) if i < 16]
            moving = [self.tiles[i].copy() for i in idx]
            self.add(*moving)
            self.play(*[self.tiles[i].animate.set_fill(opacity=0.12) for i in idx],
                      *[m.animate.scale(0.8).move_to(slots[k]) for k, m in enumerate(moving)], run_time=0.45)
            self.play(*[m.animate.move_to(self.cores[k][0].get_left() + RIGHT * 0.4) for k, m in enumerate(moving)],
                      *[self.cores[k][0].animate.set_fill(AMBER, opacity=0.35) for k in range(len(idx))],
                      run_time=0.45)
            self.play(*[FadeOut(m) for m in moving],
                      *[self.cores[k][0].animate.set_fill(PANEL, opacity=1) for k in range(len(idx))],
                      *[self.out[i].animate.set_fill(opacity=0.55) for i in idx], run_time=0.3)


class A04OneOnnxManyRknn(StillScene):
    def body(self):
        onnx = file_icon("model.onnx", color=BLUE, w=2.2, h=2.8).move_to([-4.4, 0, 0])
        targets = ["rk3588", "rk3576", "rv1106"]
        outs = VGroup(*[VGroup(file_icon(".rknn", w=1.2, h=1.45), T(t, size=24, color=AMBER)).arrange(RIGHT, buff=0.3)
                        for t in targets]).arrange(DOWN, buff=0.4).move_to([4.0, 0, 0])
        arrows = VGroup(*[Arrow(onnx.get_right(), o[0].get_left(), buff=0.25, color=DIM, stroke_width=3,
                                tip_length=0.2) for o in outs])
        tk = T("rknn-toolkit", size=24, color=DIM).move_to([-0.2, 1.75, 0])
        self.add(onnx, outs, arrows, tk)
