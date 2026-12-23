"""A2 · Memory is the hidden half: shared DRAM and the roofline."""
import math

from manim import *

from style import *

BUS_Y = 0.15
DRAM_Y = -1.75
BLOCK_Y = 1.8
BLOCKS = [("CPU", DIM), ("GPU", BLUE), ("NPU", AMBER), ("ISP", GREEN), ("VPU", GREEN), ("RGA", BLUE)]

# roofline chart: log axes, data units -> screen
PEAK = 6e12          # 6 TOPS
BW = 30e9            # bytes/s of the memory roof (illustrative)
XLOG = (-1, 4)       # ops/byte from 0.1 to 10k
YLOG = (9, 13)       # ops/s from 1 G to 10 T
CH_X0, CH_X1 = -4.6, 4.2
CH_Y0, CH_Y1 = -2.05, 2.75


def cx(v):
    return CH_X0 + (math.log10(v) - XLOG[0]) / (XLOG[1] - XLOG[0]) * (CH_X1 - CH_X0)


def cy(v):
    return CH_Y0 + (math.log10(v) - YLOG[0]) / (YLOG[1] - YLOG[0]) * (CH_Y1 - CH_Y0)


def roof(ai, peak=PEAK):
    return min(peak, BW * ai)


class A02aSharedBus(LoopScene):
    """Every block moves frames through one DRAM; the bus load climbs until it saturates."""

    def setup_base(self):
        xs = np.linspace(-5.2, 3.2, len(BLOCKS))
        self.blocks = {}
        drawn = VGroup()
        for (name, col), x in zip(BLOCKS, xs):
            box = RoundedRectangle(width=1.3, height=0.8, corner_radius=0.1, stroke_color=col,
                                   stroke_width=3, fill_color=PANEL, fill_opacity=1).move_to([x, BLOCK_Y, 0])
            lbl = T(name, size=26, weight="BOLD", color=col).move_to(box)
            stub = Line(box.get_bottom(), [x, BUS_Y, 0], color=PANEL_EDGE, stroke_width=6)
            self.blocks[name] = box
            drawn.add(stub, box, lbl)
        bus = Line([-6.0, BUS_Y, 0], [4.0, BUS_Y, 0], color=PANEL_EDGE, stroke_width=10)
        bus_lbl = T("shared memory bus", size=20, color=DIM).next_to(bus, DOWN, buff=0.12).align_to(bus, LEFT)
        self.dram = RoundedRectangle(width=10.0, height=0.9, corner_radius=0.1, stroke_color=TEXT, stroke_width=2,
                                     fill_color="#26313c", fill_opacity=1).move_to([-1.0, DRAM_Y, 0])
        dram_lbl = T("DRAM", size=26, color=TEXT).move_to(self.dram)
        dram_stub = Line([-1.0, BUS_Y, 0], self.dram.get_top(), color=PANEL_EDGE, stroke_width=10)
        self.g_frame = Rectangle(width=0.7, height=4.0, stroke_color=DIM, stroke_width=2).move_to([5.6, -0.15, 0])
        g_title = T("bus load", size=20, color=DIM).next_to(self.g_frame, UP, buff=0.15)
        return [drawn, bus, bus_lbl, dram_stub, self.dram, dram_lbl, self.g_frame, g_title]

    def packet(self, src, dst, col):
        """A frame travels block -> bus -> DRAM, or DRAM -> bus -> block."""
        p = RoundedRectangle(width=0.45, height=0.3, corner_radius=0.05, fill_color=col, fill_opacity=1,
                             stroke_width=0)
        blk = self.blocks[dst if src == "DRAM" else src]
        pts = [blk.get_bottom(), [blk.get_x(), BUS_Y, 0], [-1.0, BUS_Y, 0], self.dram.get_top()]
        path = VMobject().set_points_as_corners(pts[::-1] if src == "DRAM" else pts)
        p.move_to(path.get_start())
        return p, path

    def body(self):
        g = self.g_frame
        level = ValueTracker(0.0)
        fill = always_redraw(lambda: Rectangle(
            width=0.62, height=max(0.01, level.get_value() * (g.height - 0.08)), stroke_width=0, fill_opacity=1,
            fill_color=interpolate_color(ManimColor(GREEN), ManimColor(RED), level.get_value()))
            .align_to(g.get_bottom() + UP * 0.04, DOWN).set_x(g.get_x()))
        self.add(fill)
        flows = [("ISP", "DRAM", GREEN), ("DRAM", "RGA", GREEN), ("RGA", "DRAM", BLUE),
                 ("DRAM", "NPU", BLUE), ("NPU", "DRAM", AMBER), ("DRAM", "CPU", AMBER),
                 ("DRAM", "VPU", GREEN), ("DRAM", "GPU", BLUE)]
        for wave, n in enumerate((3, 5, 8)):
            pk = [self.packet(*f) for f in flows[:n]]
            self.play(*[MoveAlongPath(p, path, rate_func=linear) for p, path in pk],
                      level.animate.set_value([0.35, 0.7, 0.97][wave]), run_time=1.2)
            self.remove(*[p for p, _ in pk])
        fill.clear_updaters()
        full = T("saturated", size=22, color=RED, weight="BOLD").next_to(g, DOWN, buff=0.15)
        self.play(FadeIn(full), Flash(g.get_top(), color=RED), run_time=0.5)


class A02bRoofline(LoopScene):
    """Roofline: doubling the TOPS raises only the flat roof; memory-bound ops stay where they are."""

    def setup_base(self):
        x_ax = Arrow([CH_X0, CH_Y0, 0], [CH_X1 + 0.3, CH_Y0, 0], buff=0, color=DIM, stroke_width=3,
                     max_tip_length_to_length_ratio=0.03)
        y_ax = Arrow([CH_X0, CH_Y0, 0], [CH_X0, CH_Y1 + 0.3, 0], buff=0, color=DIM, stroke_width=3,
                     max_tip_length_to_length_ratio=0.05)
        xt = VGroup(*[T(s, size=18, color=DIM).move_to([cx(v), CH_Y0 - 0.25, 0])
                      for v, s in [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100"), (1000, "1k"), (1e4, "10k")]])
        yt = VGroup(*[T(s, size=18, color=DIM).next_to([CH_X0, cy(v), 0], LEFT, buff=0.15)
                      for v, s in [(1e9, "1 G"), (1e10, "10 G"), (1e11, "100 G"), (1e12, "1 T"), (1e13, "10 T")]])
        x_lbl = T("operations per byte moved (log)", size=20, color=TEXT).next_to(xt, DOWN, buff=0.12)
        y_lbl = T("ops / s (log)", size=20, color=TEXT).next_to(y_ax, UP, buff=0.1).align_to(y_ax, LEFT)
        self.ridge = PEAK / BW
        lo_ai = 10 ** XLOG[0]
        slope = Line([cx(lo_ai), cy(roof(lo_ai)), 0], [cx(self.ridge), cy(PEAK), 0], color=BLUE, stroke_width=6)
        self.flat = Line([cx(self.ridge), cy(PEAK), 0], [CH_X1, cy(PEAK), 0], color=AMBER, stroke_width=6)
        slope_lbl = T("memory roof", size=20, color=BLUE).move_to(slope.point_from_proportion(0.55)).shift(UL * 0.45)
        self.flat_lbl = T("compute roof: 6 TOPS", size=20, color=AMBER).next_to(self.flat, UP, buff=0.12)
        return [x_ax, y_ax, xt, yt, x_lbl, y_lbl, slope, self.flat, slope_lbl, self.flat_lbl]

    def body(self):
        def dot(ai, frac, name, col, side):
            d = Dot([cx(ai), cy(roof(ai) * frac), 0], radius=0.1, color=col)
            return VGroup(d, T(name, size=20, color=col).next_to(d, side, buff=0.12))

        conv = dot(600, 0.6, "Conv 3×3", GREEN, DOWN)
        mem_ops = VGroup(dot(0.12, 0.9, "Transpose", RED, RIGHT), dot(0.3, 0.9, "Concat", RED, RIGHT),
                         dot(0.9, 0.9, "Add", RED, RIGHT), dot(3.0, 0.9, "Resize", RED, RIGHT))
        self.play(FadeIn(conv, scale=1.5), LaggedStart(*[FadeIn(m, scale=1.5) for m in mem_ops], lag_ratio=0.25),
                  run_time=1.2)
        self.wait(0.5)
        r = self.ridge
        flat2 = Line([cx(2 * r), cy(2 * PEAK), 0], [CH_X1, cy(2 * PEAK), 0], color=AMBER, stroke_width=6)
        slope2 = Line([cx(r), cy(PEAK), 0], [cx(2 * r), cy(2 * PEAK), 0], color=BLUE, stroke_width=6)
        flat2_lbl = T("2× the TOPS", size=20, color=AMBER).next_to(flat2, UP, buff=0.12).align_to(flat2, RIGHT)
        self.play(self.flat.animate.set_stroke(opacity=0.3), FadeOut(self.flat_lbl), Create(slope2), Create(flat2),
                  FadeIn(flat2_lbl), run_time=1.2)
        self.play(Indicate(mem_ops, color=RED, scale_factor=1.1), run_time=0.8)
