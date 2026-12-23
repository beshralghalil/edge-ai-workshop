"""A14 · The board: a camera frame's way through the RK3588S2, a call's way down the software stack,
and (still) the three versions that have to fit together."""
from manim import *

from style import *

BLOCK_Y, DRAM_Y = 0.35, -2.35


def block(name, job, x, y=BLOCK_Y, color=BLUE, w=1.65, h=1.15):
    box = RoundedRectangle(width=w, height=h, corner_radius=0.1, fill_color=PANEL, fill_opacity=1,
                           stroke_color=color, stroke_width=3)
    txt = VGroup(T(name, size=24, weight="BOLD"), fit(T(job, size=15, color=DIM), max_w=w - 0.15)).arrange(DOWN, buff=0.13)
    return VGroup(box, txt).move_to([x, y, 0])


def tile(color=AMBER, size=0.34):
    return Square(size, fill_color=color, fill_opacity=1, stroke_color=BG, stroke_width=2)


class A14aChipTour(LoopScene):
    """One frame: camera, ISP, RGA, NPU, CPU, interlock. Between two blocks it always waits in the shared memory."""

    def setup_base(self):
        chip = RoundedRectangle(width=9.0, height=4.35, corner_radius=0.2, stroke_color=DIM, stroke_width=2, fill_opacity=0) \
            .move_to([0, 1.2, 0])
        name = T("RK3588S2", size=20, color=DIM).move_to([-3.6, 3.05, 0])
        self.blocks = {n: block(n, job, x) for n, job, x in
                       (("ISP", "raw → picture", -3.3), ("RGA", "resize, colour", -1.1), ("NPU", "the model", 1.1),
                        ("CPU", "boxes, decision", 3.3))}
        idle = VGroup(block("GPU", "graphics", -1.1, 2.25, PANEL_EDGE, h=0.95), block("VPU", "video codec", 1.1, 2.25, PANEL_EDGE, h=0.95)) \
            .set_opacity(0.55)
        dram = VGroup(Rectangle(width=9.0, height=0.75, fill_color="#3a2a12", fill_opacity=1, stroke_color=AMBER, stroke_width=2),
                      T("8 GB memory, shared by all blocks", size=20, color=AMBER).shift(DOWN * 0.62)).move_to([0, DRAM_Y - 0.2, 0])
        self.dram_y = dram[0].get_center()[1]
        lines = VGroup(*[Line([b.get_x(), b.get_bottom()[1], 0], [b.get_x(), dram[0].get_top()[1], 0], color=PANEL_EDGE,
                              stroke_width=4) for b in self.blocks.values()])
        self.cam = block("camera", "15 per second", -5.75, w=1.65, color=DIM)
        self.out = block("beam", "on / off", 5.75, w=1.5, color=DIM)
        links = VGroup(Line(self.cam.get_right(), self.blocks["ISP"].get_left(), color=PANEL_EDGE, stroke_width=4),
                       Line(self.blocks["CPU"].get_right(), self.out.get_left(), color=PANEL_EDGE, stroke_width=4))
        return [chip, name, idle, dram, lines, links, self.cam, self.out, *self.blocks.values()]

    def body(self):
        t = tile().move_to(self.cam[0].get_right())
        self.play(FadeIn(t, scale=0.5), run_time=0.25)
        order = list(self.blocks.values())
        for i, b in enumerate(order):
            edge = b[0].get_left() if i == 0 else [b.get_x(), b[0].get_bottom()[1], 0]
            if i:
                self.play(t.animate.move_to([b.get_x(), self.dram_y, 0]), run_time=0.45)
            self.play(t.animate.move_to(edge), run_time=0.35)
            self.play(b[0].animate.set_stroke(AMBER, width=6).set_fill("#3a2a12"), t.animate.set_opacity(0), run_time=0.2)
            self.wait(0.25)
            if i < 3:
                t.move_to([b.get_x(), b[0].get_bottom()[1], 0])
                self.play(t.animate.set_opacity(1).move_to([b.get_x(), self.dram_y, 0]),
                          b[0].animate.set_stroke(BLUE, width=3).set_fill(PANEL), run_time=0.4)
        r = tile(GREEN).move_to(order[-1][0].get_right())
        self.play(FadeIn(r, scale=0.5), order[-1][0].animate.set_stroke(BLUE, width=3).set_fill(PANEL), run_time=0.2)
        self.play(r.animate.move_to(self.out[0].get_left()), run_time=0.35)
        self.play(FadeOut(r), self.out[0].animate.set_stroke(GREEN, width=5), run_time=0.3)


LAYERS = [("your program", "Python", BLUE), ("RKNNLite", "Python package", BLUE), ("librknnrt.so", "runtime", BLUE),
          ("rknpu", "driver in the Linux kernel", AMBER), ("NPU", "hardware", GREEN)]


class A14bSoftwareStack(LoopScene):
    """inference(): the image goes down through every layer, the result comes back up."""

    def setup_base(self):
        self.rows = []
        for i, (name, what, col) in enumerate(LAYERS):
            box = RoundedRectangle(width=7.0, height=0.95, corner_radius=0.1, fill_color=PANEL, fill_opacity=1,
                                   stroke_color=col, stroke_width=3)
            a = T(name, size=25, weight="BOLD").move_to([-3.1, 0, 0], aligned_edge=LEFT)
            b = T(what, size=18, color=DIM).move_to([3.1, 0, 0], aligned_edge=RIGHT)
            self.rows.append(VGroup(box, a, b).move_to([0, 2.6 - 1.3 * i, 0]))
        return self.rows

    def body(self):
        down_x, up_x = -4.4, 4.4
        img = VGroup(tile(size=0.5), T("image", size=18, color=AMBER).next_to([0, 0, 0], LEFT, buff=0.4)).move_to([down_x - 0.35, 2.6, 0])
        self.play(FadeIn(img), run_time=0.3)
        for r in self.rows[1:]:
            self.play(img.animate.set_y(r.get_y()), r[0].animate.set_fill("#3a2a12"), run_time=0.45)
            self.play(r[0].animate.set_fill(PANEL), run_time=0.15)
        self.play(FadeOut(img), self.rows[-1][0].animate.set_fill("#143d2c").set_stroke(width=6), run_time=0.4)
        self.wait(0.4)
        out = VGroup(tile(GREEN, 0.5), T("result", size=18, color=GREEN).next_to([0, 0, 0], RIGHT, buff=0.4)) \
            .move_to([up_x + 0.35, self.rows[-1].get_y(), 0])
        self.play(FadeIn(out), self.rows[-1][0].animate.set_fill(PANEL).set_stroke(width=3), run_time=0.3)
        self.play(out.animate.set_y(2.6), run_time=1.1)


class A14VersionTriangle(StillScene):
    """Toolkit (laptop), runtime and driver (board): each has to understand its neighbour."""

    def body(self):
        def box(name, ver, where, pos, col):
            r = RoundedRectangle(width=4.1, height=1.75, corner_radius=0.12, fill_color=PANEL, fill_opacity=1, stroke_color=col, stroke_width=3)
            t = VGroup(T(name, size=24, weight="BOLD"), T(ver, size=26, color=col, weight="BOLD"), T(where, size=17, color=DIM)) \
                .arrange(DOWN, buff=0.14)
            return VGroup(r, t).move_to(pos)
        a = box("RKNN-Toolkit2", "2.5.0", "laptop: builds the .rknn file", [0, 2.2, 0], BLUE)
        b = box("librknnrt.so", "2.5.0", "board: loads the file", [-4.0, -1.6, 0], AMBER)
        d = box("rknpu driver", "0.9.8", "board kernel: runs it on the NPU", [4.0, -1.6, 0], GREEN)
        ar = dict(color=DIM, stroke_width=4, tip_length=0.22, buff=0.15)
        e1 = Arrow(a.get_corner(DL) + RIGHT * 0.7, b.get_top(), **ar)
        e2 = Arrow(b.get_right(), d.get_left(), **ar)
        l1 = T("same version family", size=18, color=DIM).next_to(e1.get_center(), LEFT, buff=0.35)
        l2 = T("0.9.2 or newer", size=18, color=DIM).next_to(e2, UP, buff=0.15)
        self.add(a, b, d, e1, e2, l1, l2)
