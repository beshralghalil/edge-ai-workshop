"""A16 · Two ways to use three NPU cores, on the same time axis. Numbers: media/milestones.json, npu_cores."""
import json
from pathlib import Path

from manim import *

from style import *

N = json.loads((Path(__file__).resolve().parents[2] / "media/milestones.json").read_text())["npu_cores"]
X0, X1, T_MAX = -4.9, 6.2, 215            # time axis: 0..215 ms
ROWS = [2.1, 0.8, -0.5]
COLS = [BLUE, AMBER, GREEN]
px = lambda ms: X0 + (X1 - X0) * ms / T_MAX


def bar(t0, t1, y, color, label="", opacity=0.9):
    w = px(t1) - px(t0) - 0.04
    r = RoundedRectangle(width=w, height=0.8, corner_radius=min(0.08, w / 3), fill_color=color, fill_opacity=opacity,
                         stroke_width=0).move_to([(px(t0) + px(t1)) / 2, y, 0])
    return VGroup(r, T(label, size=20, color=BG, weight="BOLD").move_to(r)) if label else VGroup(r)


class Cores(LoopScene):
    def setup_base(self):
        names = VGroup(*[T(f"core {i}", size=22, color=DIM).move_to([-5.95, y, 0]) for i, y in enumerate(ROWS)])
        axis = Arrow([X0, -1.35, 0], [X1 + 0.35, -1.35, 0], buff=0, color=DIM, stroke_width=3, tip_length=0.18)
        ticks = VGroup(*[VGroup(Line([px(t), -1.43, 0], [px(t), -1.27, 0], color=DIM, stroke_width=2),
                                T(f"{t} ms" if t else "0", size=17, color=DIM).move_to([px(t), -1.72, 0])) for t in (0, 50, 100, 150, 200)])
        return [names, axis, ticks]

    def result(self, r, color):
        t = VGroup(T(f"{r['ms']:.0f} ms per image", size=28), T(f"{r['images_per_s']:.0f} images per second", size=28, color=color, weight="BOLD")) \
            .arrange(RIGHT, buff=0.8).move_to([0, -2.75, 0])
        self.play(FadeIn(t, shift=UP * 0.15), run_time=0.4)


class A16aOneModelThreeCores(Cores):
    """Every layer is cut in three; the cores wait for the slowest one after each layer."""

    def body(self):
        ms, share = N["one_model_three_cores"]["ms"], [0.22, 0.3, 0.2, 0.28]
        work = [[1.0, 0.55, 0.6], [0.6, 1.0, 0.5], [0.5, 0.6, 1.0], [1.0, 0.65, 0.55]]    # illustrative: who is slowest
        for k in range(2):
            t = k * ms
            for s, w in zip(share, work):
                dt = s * ms
                bars = [bar(t, t + dt * w[i], y, COLS[k]) for i, y in enumerate(ROWS)]
                self.play(*[GrowFromEdge(b, LEFT) for b in bars], run_time=0.55, rate_func=linear)
                sync = Line([px(t + dt), ROWS[0] + 0.55, 0], [px(t + dt), ROWS[2] - 0.55, 0], color=RED, stroke_width=3)
                self.play(FadeIn(sync), run_time=0.12)
                t += dt
            tag = T(f"image {k + 1}", size=20, color=COLS[k], weight="BOLD").move_to([px((k + 0.5) * ms), 2.95, 0])
            self.play(FadeIn(tag), run_time=0.15)
        self.result(N["one_model_three_cores"], RED)


class A16bThreeModels(Cores):
    """Three copies of the model, one per core: nobody waits."""

    def body(self):
        ms = N["three_models"]["ms"]
        for k in range(3):
            bars = [bar(k * ms, (k + 1) * ms, y, COLS[i], f"image {3 * k + i + 1}") for i, y in enumerate(ROWS)]
            self.play(*[GrowFromEdge(b, LEFT) for b in bars], run_time=1.3, rate_func=linear)
        self.result(N["three_models"], GREEN)
