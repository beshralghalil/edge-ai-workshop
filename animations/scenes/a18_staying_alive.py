"""A18 · A program that hangs, and the watchdog that notices. A19 · Halving the pipeline to find a bug."""
from manim import *

from style import *


class A18aWatchdog(LoopScene):
    """The program reports in regularly. The reports stop: the beam is locked, the program restarted."""
    X0, X1, Y = -4.4, 6.2, 1.55

    def setup_base(self):
        names = VGroup(T("program", size=22, color=BLUE), T("watchdog", size=22, color=AMBER), T("beam", size=22, color=DIM))
        for n, y in zip(names, (self.Y, 0.1, -1.35)):
            n.move_to([-SAFE_X, y, 0], aligned_edge=LEFT)
        lines = VGroup(*[Line([self.X0, y, 0], [self.X1, y, 0], color=PANEL_EDGE, stroke_width=3) for y in (self.Y, 0.1, -1.35)])
        axis = T("time", size=20, color=DIM).move_to([self.X1 - 0.3, -2.25, 0])
        return [names, lines, axis]

    def state(self, x0, x1, text, color):
        r = RoundedRectangle(width=x1 - x0, height=0.62, corner_radius=0.08, fill_color=color, fill_opacity=0.9, stroke_width=0) \
            .move_to([(x0 + x1) / 2, -1.35, 0])
        return VGroup(r, fit(T(text, size=20, color=BG, weight="BOLD"), max_w=x1 - x0 - 0.15).move_to(r))

    def beat(self, x):
        d = Dot([x, self.Y, 0], radius=0.11, color=BLUE)
        a = Arrow([x, self.Y - 0.15, 0], [x, 0.28, 0], buff=0, color=BLUE, stroke_width=4, tip_length=0.16)
        ok = Dot([x, 0.1, 0], radius=0.09, color=GREEN)
        return d, a, ok

    def body(self):
        beats = [-4.0, -3.2, -2.4, -1.6]
        ready = self.state(self.X0, -0.35, "ready", GREEN)
        self.play(GrowFromEdge(ready, LEFT), LaggedStart(*[AnimationGroup(FadeIn(d), GrowArrow(a), FadeIn(ok))
                  for d, a, ok in map(self.beat, beats)], lag_ratio=0.6), run_time=1.8)
        hang = VGroup(T("hangs", size=22, color=RED, weight="BOLD").move_to([-0.85, self.Y + 0.4, 0]), Cross(scale_factor=0.13, stroke_color=RED, stroke_width=6).move_to([-0.85, self.Y, 0]))
        self.play(FadeIn(hang), run_time=0.3)
        wait = Line([-1.6, 0.1, 0], [-0.35, 0.1, 0], color=AMBER, stroke_width=9)
        self.play(Create(wait), run_time=0.8, rate_func=linear)
        alarm = T("no sign of life", size=21, color=RED, weight="BOLD").move_to([0.7, 0.5, 0])
        self.play(FadeIn(alarm), FadeIn(self.state(-0.3, 4.1, "locked", RED)), run_time=0.35)
        restart = VGroup(Arrow([0.7, 0.75, 0], [0.7, self.Y - 0.12, 0], buff=0, color=AMBER, stroke_width=5, tip_length=0.18),
                         T("restart", size=21, color=AMBER, weight="BOLD").move_to([1.35, self.Y + 0.4, 0]))
        self.play(FadeIn(restart), run_time=0.35)
        boot = Line([0.7, self.Y, 0], [2.9, self.Y, 0], color=AMBER, stroke_width=9)
        self.play(Create(boot), run_time=0.7, rate_func=linear)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(d), GrowArrow(a), FadeIn(ok)) for d, a, ok in map(self.beat, [3.2, 4.0, 4.8, 5.6])], lag_ratio=0.6),
                  Succession(Wait(0.6), FadeIn(self.state(4.15, self.X1, "ready", GREEN))), run_time=1.6)


class A19aHalving(LoopScene):
    """The answer is wrong. Compare in the middle, then in the middle of the bad half."""
    NAMES = ["camera", "resize", "colours", "NPU", "decode", "NMS", "zone"]
    BUG = 2                                              # the first station with a wrong result

    def setup_base(self):
        self.xs = [-5.7 + 1.9 * i for i in range(7)]
        st = VGroup(*[VGroup(panel(1.6, 0.95), T(n, size=22)).move_to([x, 0.6, 0]) for n, x in zip(self.NAMES, self.xs)])
        ar = VGroup(*[Arrow([a + 0.8, 0.6, 0], [b - 0.8, 0.6, 0], buff=0.03, color=PANEL_EDGE, stroke_width=4, tip_length=0.12)
                      for a, b in zip(self.xs, self.xs[1:])])
        return [st, ar, T("compare with the reference:", size=24, color=DIM).move_to([-SAFE_X, 2.7, 0], aligned_edge=LEFT)]

    def body(self):
        st = self.base[0]
        lo, hi, checks = -1, 6, 0                        # everything up to lo is right, hi is known to be wrong
        self.play(st[6][0].animate.set_stroke(RED, width=4), run_time=0.4)
        while hi - lo > 1:
            mid, checks = (lo + hi) // 2, checks + 1
            bad = mid >= self.BUG
            probe = VGroup(Arrow([self.xs[mid], -1.25, 0], [self.xs[mid], 0.02, 0], buff=0, color=AMBER, stroke_width=6, tip_length=0.2),
                           T(f"check {checks}", size=22, color=AMBER).move_to([self.xs[mid], -1.55, 0]))
            self.play(FadeIn(probe, shift=UP * 0.2), run_time=0.45)
            mark = T("different" if bad else "equal", size=24, color=RED if bad else GREEN, weight="BOLD").move_to([self.xs[mid], 1.5, 0])
            self.play(FadeIn(mark), st[mid][0].animate.set_stroke(RED if bad else GREEN, width=4), run_time=0.4)
            lo, hi = (lo, mid) if bad else (mid, hi)
            off = [i for i in range(7) if i > hi or i <= lo]
            self.play(*[st[i].animate.set_opacity(0.28) for i in off], FadeOut(probe), run_time=0.45)
        assert hi == self.BUG and checks == 3
        self.play(Indicate(st[hi], color=RED, scale_factor=1.15), run_time=0.6)
        self.play(FadeIn(T(f"7 stations, {checks} checks: the bug is in “{self.NAMES[hi]}”", size=28, weight="BOLD").move_to([0, -2.6, 0])), run_time=0.35)
