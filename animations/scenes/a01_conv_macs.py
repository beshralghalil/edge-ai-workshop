"""A1 · Convolution = multiply-accumulate (MAC)."""
from manim import *

from style import *

CELL = 0.56         # input grid cell size
OCELL = 0.6         # output grid cell size
IN_ORIGIN = np.array([-6.5, 2.55, 0])   # top-left corner of the 8x8 input grid
OUT_ORIGIN = np.array([2.95, 2.3, 0])   # top-left corner of the 6x6 output grid

rng = np.random.default_rng(7)
PIXELS = rng.integers(0, 10, size=(8, 8))
WEIGHTS = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])   # a Sobel edge filter


def cell_center(origin, size, r, c):
    return origin + np.array([(c + 0.5) * size, -(r + 0.5) * size, 0])


def grid(values, origin, size, color, txt_size):
    """Grid of squares with numbers; returns (squares, numbers) as VGroups indexed [r*n+c]."""
    n_r, n_c = len(values), len(values[0])
    squares, nums = VGroup(), VGroup()
    for r in range(n_r):
        for col in range(n_c):
            p = cell_center(origin, size, r, col)
            squares.add(Square(size, stroke_color=PANEL_EDGE, stroke_width=2,
                               fill_color=PANEL, fill_opacity=1).move_to(p))
            v = values[r][col]
            nums.add(T("" if v is None else minus(v), size=txt_size, color=color).move_to(p))
    return squares, nums


def counter(n):
    t = M(f"MACs: {c(f'{n:,}', AMBER)}", size=28)
    return t.move_to([OUT_ORIGIN[0] + 3 * OCELL, 2.95, 0])


class A01aConvSliding(LoopScene):
    """3x3 filter slides over the input; each position = 9 MACs = one output number."""

    def setup_base(self):
        self.sq, self.nums = grid(PIXELS.tolist(), IN_ORIGIN, CELL, TEXT, 22)
        in_lbl = T("input pixels (8×8)", size=20, color=DIM).next_to(self.sq, UP, buff=0.15).align_to(self.sq, LEFT)
        wsq, self.wnums = grid(WEIGHTS.tolist(), np.array([-0.225, 2.55, 0]), 0.55, AMBER, 22)
        wsq.set_stroke(AMBER, 2)
        w_lbl = T("3×3 filter", size=20, color=AMBER).next_to(wsq, UP, buff=0.15)
        osq, _ = grid([[None] * 6 for _ in range(6)], OUT_ORIGIN, OCELL, TEXT, 18)
        o_lbl = T("output (6×6)", size=20, color=DIM).next_to(osq, DOWN, buff=0.15)
        self.window = Square(3 * CELL, stroke_color=AMBER, stroke_width=5) \
            .move_to(cell_center(IN_ORIGIN, CELL, 1, 1))
        self.counter_m = counter(0)
        return [self.sq, self.nums, in_lbl, wsq, self.wnums, w_lbl, osq, o_lbl, self.window, self.counter_m]

    def body(self):
        p_origin = np.array([-0.525, 0.3, 0])
        p_lbl = T("pixel × weight", size=20, color=DIM).move_to([0.6, 0.6, 0])
        self.add(p_lbl)
        macs = 0
        for k in range(36):
            r, col = k // 6, k % 6
            detailed = k < 2
            prods = PIXELS[r:r + 3, col:col + 3] * WEIGHTS
            total = int(prods.sum())
            macs += 9
            out_num = T(minus(total), size=18, color=AMBER).move_to(cell_center(OUT_ORIGIN, OCELL, r, col))
            new_counter = counter(macs)
            move = self.window.animate.move_to(cell_center(IN_ORIGIN, CELL, r + 1, col + 1))
            if not detailed:
                self.play(move, FadeIn(out_num), FadeOut(self.counter_m), FadeIn(new_counter), run_time=2 / 30)
                self.counter_m = new_counter
                continue
            idx = [(r + i) * 8 + col + j for i in range(3) for j in range(3)]
            psq, pnums = grid(prods.tolist(), p_origin, 0.75, TEXT, 24)
            s_txt = M(f"Σ = {c(minus(total), AMBER)}", size=28).move_to([0.6, -2.55, 0])
            if k:
                self.play(move, run_time=0.3)
            self.play(*[self.nums[i].animate.set_color(AMBER) for i in idx], FadeIn(psq), run_time=0.3)  # not a VGroup: it would become an extra and fade out at the loop
            self.play(LaggedStart(*[TransformFromCopy(self.nums[i], pnums[j]) for j, i in enumerate(idx)],
                                  lag_ratio=0.1), run_time=1.0 if k == 0 else 0.6)
            self.play(TransformFromCopy(pnums, s_txt), run_time=0.5 if k == 0 else 0.3)
            self.play(TransformFromCopy(s_txt[2:], out_num), FadeOut(self.counter_m), FadeIn(new_counter),
                      run_time=0.4)
            self.counter_m = new_counter
            self.play(*[self.nums[i].animate.set_color(TEXT) for i in idx], FadeOut(psq), FadeOut(pnums), FadeOut(s_txt), run_time=0.3)


class A01bMacCount(LoopScene):
    """One real layer = 235,929,600 MACs; ~60 layers = 14.3 billion MACs per frame (YOLOv8s)."""

    def setup_base(self):
        def stack(x, color, label):
            maps = VGroup(*[Square(1.5, stroke_color=color, stroke_width=1.5, fill_color=PANEL,
                                   fill_opacity=1).shift([0.06 * i, 0.06 * i, 0]) for i in range(12)])
            maps.move_to([x, 1.9, 0])
            lbl = T(label, size=20, color=color).next_to(maps, DOWN, buff=0.15)
            return VGroup(maps, lbl)

        s_in, s_out = stack(-4.2, BLUE, "64 channels · 80×80"), stack(4.2, GREEN, "64 channels · 80×80")
        conv = panel(2.4, 0.9).move_to([0, 2.0, 0])
        conv_t = T("3×3 conv", size=24, color=AMBER).move_to(conv)
        a1 = Arrow(s_in[0].get_right(), conv.get_left(), buff=0.15, color=DIM)
        a2 = Arrow(conv.get_right(), s_out[0].get_left(), buff=0.15, color=DIM)
        self.diagram = VGroup(s_in, s_out, conv, conv_t, a1, a2)
        return [self.diagram]

    def body(self):
        terms = ["3", "×", "3", "×", "64", "×", "64", "×", "80", "×", "80"]
        formula = VGroup(*[T(t, size=34, color=AMBER if t != "×" else DIM, font=MONO) for t in terms]) \
            .arrange(RIGHT, buff=0.2).move_to([0, -0.3, 0])
        under = VGroup(T("filter", size=18, color=DIM).next_to(VGroup(formula[0], formula[2]), DOWN, buff=0.12),
                       T("in ch.", size=18, color=DIM).next_to(formula[4], DOWN, buff=0.12),
                       T("out ch.", size=18, color=DIM).next_to(formula[6], DOWN, buff=0.12),
                       T("positions", size=18, color=DIM).next_to(VGroup(formula[8], formula[10]), DOWN, buff=0.12))
        assert 3 * 3 * 64 * 64 * 80 * 80 == 235_929_600
        total = M(f"= {c('235,929,600', AMBER)} MACs", size=34, weight="BOLD").move_to([0, -1.6, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in formula], lag_ratio=0.06), FadeIn(under),
                  run_time=1.0)
        self.play(FadeIn(total, scale=1.3), run_time=0.5)
        self.wait(0.8)

        one = M(f"one layer = {c('235,929,600', AMBER)} MACs", size=26).move_to([0, 3.0, 0])
        self.play(FadeOut(self.diagram), FadeOut(formula), FadeOut(under), ReplacementTransform(total, one),
                  run_time=0.6)
        heights = 0.4 + 1.8 * np.abs(np.sin(np.arange(60) * 0.7)) * np.linspace(1, 0.6, 60)
        bars = VGroup(*[Rectangle(width=0.15, height=h, stroke_width=0, fill_color=BLUE, fill_opacity=0.85)
                        for h in heights]).arrange(RIGHT, buff=0.05, aligned_edge=DOWN).move_to([0, 1.0, 0])
        bars_lbl = T("≈ 60 layers", size=22, color=DIM).next_to(bars, DOWN, buff=0.2)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.03), FadeIn(bars_lbl),
                  run_time=1.5)
        frame = M(f"YOLOv8s ≈ {c('14.3 billion', AMBER)} MACs per frame", size=36, weight="BOLD") \
            .move_to([0, -1.6, 0])
        self.play(FadeIn(frame, shift=UP * 0.2), run_time=0.5)


class A01cThreeProcessors(LoopScene):
    """The same layers on one core of each processor, true to scale: 8-bit multiplications per tick of the clock."""
    N, SIDE, TICKS = 32, 3.2, 32                       # a layer: 32 x 32 multiplications
    TOP = 1.55                                         # upper edge of the grids
    WHO = [("CPU", "an instruction\nfor every row", 1, TEXT), ("GPU", "an instruction\nfor every 8 rows", 8, BLUE),
           ("NPU", "one instruction\nfor the whole layer", 32, AMBER)]      # rows per tick: 32, 256, 1024 multiplications

    def setup_base(self):
        g, lines = VGroup(), VGroup()
        for k, (name, how, rows, color) in enumerate(self.WHO):
            x = 4.4 * (k - 1)
            g.add(T(name, size=36, color=color, weight="BOLD").move_to([x - 1.6, 2.95, 0], aligned_edge=LEFT),
                  T(how, size=17, color=DIM, line_spacing=0.7).move_to([x - 0.3, 2.95, 0], aligned_edge=LEFT),
                  Square(self.SIDE, stroke_width=0, fill_color=PANEL, fill_opacity=1).move_to([x, self.TOP - self.SIDE / 2, 0]),
                  T(f"{rows * self.N} per tick", size=24, color=color, weight="BOLD").move_to([x, -2.0, 0]))
            for i in range(self.N + 1):
                d = i * self.SIDE / self.N
                for a, b in (([x - 1.6, self.TOP - d, 0], [x + 1.6, self.TOP - d, 0]), ([x - 1.6 + d, self.TOP, 0], [x - 1.6 + d, self.TOP - self.SIDE, 0])):
                    lines.add(Line(a, b, color=BG, stroke_width=1.5))
        lines.set_z_index(3)
        return [g, lines]

    def body(self):
        clock = ValueTracker(0)

        def state():
            t = min(clock.get_value(), self.TICKS - 1e-3)
            tick, part = int(t), t - int(t)
            g = VGroup()
            for k, (_, _, rows, color) in enumerate(self.WHO):
                x, row = 4.4 * (k - 1), self.SIDE / self.N
                done = rows * (tick + 1)                                      # rows finished after this tick
                layers, open_rows = divmod(done, self.N)
                shown = open_rows or self.N
                g.add(Rectangle(width=self.SIDE, height=shown * row, stroke_width=0, fill_color=color, fill_opacity=0.8)
                      .move_to([x, self.TOP - shown * row / 2, 0]))
                if rows < self.N:                                             # an instruction arrives in every tick
                    y0, y1 = 2.3, self.TOP - (shown - rows) * row
                    g.add(RoundedRectangle(width=0.5, height=0.17, corner_radius=0.05, stroke_width=0, fill_color=RED, fill_opacity=1)
                          .move_to([x, y0 + (y1 - y0) * min(1, 1.6 * part), 0]).set_z_index(4))
                elif t < 1:                                                   # the NPU gets one, at the start
                    g.add(RoundedRectangle(width=0.5, height=0.17, corner_radius=0.05, stroke_width=0, fill_color=RED, fill_opacity=1)
                          .move_to([x, 2.3 - (2.3 - self.TOP) * part, 0]).set_z_index(4))
                for n in range(layers):                                       # finished layers
                    g.add(Square(0.15, stroke_width=0, fill_color=color, fill_opacity=0.9)
                          .move_to([x - 1.5 + 0.2 * (n % 16), -2.5 - 0.2 * (n // 16), 0]))
                g.add(T(f"{layers} layer{'s' * (layers != 1)} done", size=22, color=TEXT if layers else DIM).move_to([x, -3.1, 0]))
            return g

        live = VGroup()                              # not always_redraw: it mixes up the z-indexes when objects are added
        live.add_updater(lambda m: setattr(m, "submobjects", state().submobjects), call_updater=True)
        self.add(live)
        self.play(clock.animate.set_value(self.TICKS), run_time=8, rate_func=linear)
        live.clear_updaters()
