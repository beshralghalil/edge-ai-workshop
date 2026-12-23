"""A15 · One operator the NPU does not have: the data leaves the NPU, visits the CPU, and comes back.
Times measured on the board: four 3x3 convolutions on 640x640, SiLU everywhere vs one Sin (32 / 85 ms)."""
from manim import *

from style import *

NPU_Y, CPU_Y = 1.45, -1.35
XS = [-4.8, -2.3, 2.3, 4.8]
ALL_NPU_MS, ONE_CPU_MS = 32, 85


def op(label, x, y, color):
    box = RoundedRectangle(width=1.75, height=0.95, corner_radius=0.1, fill_color=PANEL, fill_opacity=1,
                           stroke_color=color, stroke_width=3)
    return VGroup(box, T(label, size=23, weight="BOLD")).move_to([x, y, 0])


def lane(label, y, color):
    r = RoundedRectangle(width=13.2, height=1.75, corner_radius=0.15, fill_color=color, fill_opacity=0.07,
                         stroke_color=color, stroke_width=1.5).move_to([0, y, 0])
    return VGroup(r, T(label, size=20, color=color, weight="BOLD").move_to([-6.35, y + 0.65, 0], aligned_edge=LEFT))


class A15aCpuFallback(LoopScene):
    def setup_base(self):
        self.convs = [op("Conv", x, NPU_Y, BLUE) for x in XS]
        self.act = op("SiLU", 0, NPU_Y, BLUE)
        return [lane("NPU", NPU_Y, GREEN), lane("CPU", CPU_Y, DIM), *self.convs, self.act]

    def run(self, stops, ms, color, slow=()):
        t = Dot(radius=0.16, color=AMBER).move_to([-6.2, NPU_Y - 0.62, 0])
        self.play(FadeIn(t), run_time=0.15)
        for x, y, box in stops:
            self.play(t.animate.move_to([x, y - 0.62, 0]), run_time=0.7 if box in slow else 0.28, rate_func=linear)
            self.play(box[0].animate.set_fill("#3a2a12"), run_time=0.1)
            if box in slow:
                self.wait(0.5)
            self.play(box[0].animate.set_fill(PANEL), run_time=0.1)
        self.play(FadeOut(t), run_time=0.15)
        lbl = T(f"{ms} ms", size=36, color=color, weight="BOLD").move_to([0, -3.0, 0])
        self.play(FadeIn(lbl, shift=UP * 0.15), run_time=0.3)
        return lbl

    def body(self):
        c = self.convs
        nodes = [c[0], c[1], self.act, c[2], c[3]]
        lbl = self.run([(n.get_x(), NPU_Y, n) for n in nodes], ALL_NPU_MS, GREEN)
        self.wait(0.6)
        sin = op("Sin", 0, NPU_Y, RED)
        self.play(FadeOut(lbl), FadeOut(self.act), FadeIn(sin), run_time=0.4)
        self.play(sin.animate.move_to([0, CPU_Y, 0]), run_time=0.5)
        stops = [(n.get_x(), NPU_Y, n) for n in c[:2]] + [(0, CPU_Y, sin)] + [(n.get_x(), NPU_Y, n) for n in c[2:]]
        self.run(stops, ONE_CPU_MS, RED, slow=(sin,))
