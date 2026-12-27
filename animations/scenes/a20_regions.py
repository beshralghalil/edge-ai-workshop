"""A20: the same ceiling picture (wide-angle lens, drawn, not a real room) with two different regions of interest."""
import numpy as np
from manim import *

from style import *

R = 2.55                 # radius of the round lens picture
CELLS = 15               # the auto exposure divides the picture into CELLS x CELLS cells


def lens(p):
    """Room seen from the ceiling -> picture of a wide-angle lens: straight lines bend, the edge is squeezed."""
    r = np.hypot(p[0], p[1])
    return p if r < 1e-9 else p * (R * 2 / PI * np.arctan(1.1 * r) / r)


def seen(m):
    return m.insert_n_curves(60).apply_function(lens)


def rect(x0, y0, x1, y1, **kw):
    return seen(Polygon([x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], **kw))


def person(x, y, color, s=1.0):
    return VGroup(seen(Ellipse(width=0.36 * s, height=0.19 * s, fill_color=color, fill_opacity=0.75, stroke_width=0).move_to([x, y, 0])),
                  seen(Circle(0.075 * s, fill_color=color, fill_opacity=1, stroke_color=BG, stroke_width=1).move_to([x, y, 0])))


def room():
    line = dict(stroke_color=DIM, stroke_width=1.5, fill_opacity=1)
    g = VGroup(Circle(R, fill_color="#33404d", fill_opacity=1, stroke_width=0),           # ceiling
               rect(-1.9, -1.6, 1.9, 1.6, fill_color="#26313c", **line),                  # walls
               rect(-1.0, -0.8, 1.0, 0.8, fill_color="#3d4a57", **line))                  # floor
    for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        g.add(seen(Line([x, 0.8 * y, 0], [1.9 * x, 1.6 * y, 0], color=DIM, stroke_width=1.5)))
    g.add(rect(-0.95, -0.3, -0.5, 0.3, fill_color=PANEL, **line),                         # machine
          rect(-0.55, -0.1, -0.2, 0.1, fill_color=PANEL, **line),
          rect(-0.45, -0.13, 0.4, 0.13, fill_color=DIM, **line),                          # table and patient
          seen(RoundedRectangle(width=0.5, height=0.17, corner_radius=0.08, fill_color=BLUE, fill_opacity=1,
                                stroke_width=0).move_to([0.08, 0, 0])),
          seen(Circle(0.075, fill_color=BLUE, fill_opacity=1, stroke_width=0).move_to([-0.26, 0, 0])),
          person(0.55, -0.5, TEXT),
          rect(0.05, 1.0, 0.75, 1.42, fill_color="#0a0d10", **line),                      # screen on the wall
          person(0.4, 1.2, TEXT, 1.1))
    return g


class A20Regions(StillScene):
    def body(self):
        left, right = LEFT * 3.35 + DOWN * 0.15, RIGHT * 3.35 + DOWN * 0.15
        for at, title in [(left, "ROI of the person detector"), (right, "ROI of the auto exposure")]:
            self.add(Rectangle(width=6.2, height=5.4, fill_color="#000000", fill_opacity=1, stroke_width=0).move_to(at),
                     room().shift(at), T(title, size=24, weight="BOLD").move_to([at[0], 2.95, 0]))

        # left: the room is the ROI, the screen is an exclusion zone
        roi = rect(-1.9, -1.6, 1.9, 1.6)
        zone = rect(0.0, 0.95, 0.8, 1.47)
        self.add(Difference(roi, zone, fill_color=GREEN, fill_opacity=0.22, stroke_color=GREEN, stroke_width=4).shift(left),
                 zone.set_fill(RED, 0.4).set_stroke(RED, 4).shift(left))
        self.add(SurroundingRectangle(person(0.55, -0.5, TEXT).shift(left), color=TEXT, buff=0.06, stroke_width=3))
        self.add(T("exclusion zone", size=18, color=RED).move_to(left + [1.95, 2.45, 0]))

        # right: every cell that lies completely inside the round lens picture
        step, used = 2 * R / CELLS, 0
        for i in range(CELLS):
            for j in range(CELLS):
                x, y = (i - CELLS // 2) * step, (j - CELLS // 2) * step
                inside = np.hypot(abs(x) + step / 2, abs(y) + step / 2) <= R
                used += inside
                self.add(Square(step, stroke_color=AMBER, stroke_width=1, stroke_opacity=0.7, fill_color=GREEN,
                                fill_opacity=0.3 * inside).move_to(right + [x, y, 0]))
        assert 0 < used < CELLS ** 2

        legend = VGroup(*[VGroup(Square(0.2, fill_color=col, fill_opacity=0.6, stroke_color=col), T(txt, size=18, color=DIM))
                          .arrange(RIGHT, buff=0.15) for col, txt in [(GREEN, "used"), (RED, "ignored on purpose")]])
        self.add(legend.arrange(RIGHT, buff=0.8).move_to([0, -3.25, 0]))
