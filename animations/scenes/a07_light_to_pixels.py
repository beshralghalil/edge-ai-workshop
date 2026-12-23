"""A7 · From light to pixels: two loops (Bayer + demosaic, ISP chain) and a still (NV12 vs RGB)."""
from manim import *

from style import *

GW, GH = 16, 10           # pixels of our tiny image
CELL = 0.2
rng = np.random.default_rng(1)


def world():
    """The scene in display colours (0..1): sky gradient, ground, a person, a sun."""
    img = np.zeros((GH, GW, 3))
    for r in range(GH):
        img[r, :] = np.array([0.45, 0.65, 0.95]) * (0.75 + 0.25 * r / GH)
    img[7:, :] = [0.35, 0.62, 0.35]
    img[3:9, 5:7] = [0.92, 0.62, 0.38]        # body
    img[2, 5:7] = [0.95, 0.78, 0.6]           # head
    img[1:3, 12:14] = [1.0, 0.92, 0.5]        # sun
    return img


WORLD = world()
CAST = np.array([0.75, 0.9, 1.35])             # blueish light: what auto white balance must undo
EXPO = 0.3                                     # under-exposed raw
NOISE = rng.normal(0, 0.025, WORLD.shape)
LINEAR = WORLD ** 2.2                          # the sensor is linear; displays expect gamma
RAW = np.clip(LINEAR * EXPO * CAST + NOISE * EXPO, 0, 1)
AFTER_AE = np.clip(LINEAR * CAST + NOISE, 0, 1)                 # brighter, but the noise is amplified too
AFTER_AWB = np.clip(LINEAR + NOISE / CAST, 0, 1)
AFTER_DN = np.clip(LINEAR, 0, 1)
AFTER_GAMMA = np.clip(LINEAR ** (1 / 2.2), 0, 1)
assert np.allclose(AFTER_GAMMA, WORLD)


def bayer(r, c):
    return 0 if (r % 2, c % 2) == (0, 0) else 2 if (r % 2, c % 2) == (1, 1) else 1


def col(rgb):
    return ManimColor.from_rgb(np.clip(rgb, 0, 1))


def grid(arr, center, cell=CELL):
    g = VGroup()
    for r in range(GH):
        for c in range(GW):
            g.add(Square(cell, stroke_width=0, fill_color=col(arr[r, c]), fill_opacity=1))
    g.arrange_in_grid(GH, GW, buff=0).move_to(center)
    return g


def mosaic_colors(arr):
    out = np.zeros_like(arr)
    for r in range(GH):
        for c in range(GW):
            ch = bayer(r, c)
            out[r, c, ch] = arr[r, c, ch] * 3.5       # brighter so the single channel is visible
    return out


def recolor(g, arr):
    return [sq.animate.set_fill(col(arr[i // GW, i % GW])) for i, sq in enumerate(g)]


def label(text, mob, color=DIM, size=22):
    return T(text, size=size, color=color).next_to(mob, UP, buff=0.2)


class A07aBayerDemosaic(LoopScene):
    """world -> lens -> Bayer filter -> raw mosaic -> demosaic (dark, blue, noisy)."""
    CELL = 0.24

    def setup_base(self):
        y0 = 0.3
        self.pos = [np.array([-4.6, y0, 0]), np.array([0, y0, 0]), np.array([4.6, y0, 0])]
        self.w = grid(WORLD, self.pos[0], self.CELL)
        self.filt = VGroup(*[Square(self.CELL, stroke_width=0.5, stroke_color=BG,
                                    fill_color=[RED, GREEN, BLUE][bayer(i // GW, i % GW)], fill_opacity=0.55)
                             for i in range(GW * GH)]).arrange_in_grid(GH, GW, buff=0).move_to(self.pos[1])
        self.f_lbl = label("Bayer filter (RGGB)", self.filt)
        self.lens = Ellipse(width=0.3, height=1.9, color=BLUE, fill_opacity=0.15) \
            .move_to((self.w.get_right() + self.filt.get_left()) / 2)
        return [self.w, label("the world", self.w), self.filt, self.f_lbl, self.lens]

    def body(self):
        rays = VGroup(*[Arrow(self.w.get_right() + UP * dy, self.filt.get_left() + UP * dy * 0.6, buff=0.08,
                              color=AMBER, stroke_width=3, tip_length=0.14) for dy in (-0.8, 0, 0.8)])
        self.play(LaggedStart(*[GrowArrow(r) for r in rays], lag_ratio=0.2), run_time=0.8)
        mos = grid(mosaic_colors(RAW), self.pos[1], self.CELL)
        self.play(FadeIn(mos), FadeTransform(self.f_lbl, label("raw: one colour per pixel", self.filt)), run_time=1.0)
        self.wait(0.5)
        out = grid(RAW, self.pos[2], self.CELL)
        arr = Arrow(mos.get_right(), out.get_left(), buff=0.1, color=DIM, stroke_width=3, tip_length=0.15)
        self.play(GrowArrow(arr), TransformFromCopy(mos, out), FadeIn(label("demosaic", out)), run_time=1.2)


class A07bIspChain(LoopScene):
    """The demosaiced image passes AE -> AWB -> Denoise -> Gamma and ends looking like the world."""
    STEPS = [("AE", "exposure + gain", AFTER_AE), ("AWB", "white balance", AFTER_AWB),
             ("Denoise", "smooth noise", AFTER_DN), ("Gamma", "tone curve", AFTER_GAMMA)]

    def setup_base(self):
        self.img = grid(RAW, [-2.1, 0.75, 0], 0.3)
        self.lbl = label("after demosaic", self.img, TEXT, 24)
        self.ref = grid(WORLD, [4.3, 0.75, 0], 0.17)
        self.boxes = VGroup()
        for name, sub, _ in self.STEPS:
            b = panel(2.6, 1.0)
            self.boxes.add(VGroup(b, VGroup(T(name, size=24, weight="BOLD"), T(sub, size=18, color=DIM))
                                  .arrange(DOWN, buff=0.06).move_to(b)))
        self.boxes.arrange(RIGHT, buff=0.6).move_to([0, -2.45, 0])
        links = VGroup(*[Arrow(self.boxes[k].get_right(), self.boxes[k + 1].get_left(), buff=0.06, color=DIM,
                               stroke_width=2, tip_length=0.12) for k in range(3)])
        isp = T("ISP", size=22, color=DIM).next_to(self.boxes, UP, buff=0.15).align_to(self.boxes, LEFT)
        return [self.img, self.lbl, self.ref, label("the world", self.ref), self.boxes, links, isp]

    def body(self):
        cur = self.lbl
        for k, (name, _, arr) in enumerate(self.STEPS):
            new = label(f"after {name}", self.img, TEXT, 24)
            self.play(self.boxes[k][0].animate.set_stroke(AMBER, width=4), FadeTransform(cur, new),
                      *recolor(self.img, arr), run_time=1.0)
            cur = new
            self.wait(0.5)
            self.play(self.boxes[k][0].animate.set_stroke(PANEL_EDGE, width=2), run_time=0.2)
        eq = T("=", size=72, color=GREEN, weight="BOLD").move_to((self.img.get_right() + self.ref.get_left()) / 2)
        self.play(FadeIn(eq, scale=1.5), run_time=0.5)


class A07Nv12VsRgb(StillScene):
    """NV12 (Y + half-size UV, 1.5 B/px) next to RGB (3 B/px)."""

    def body(self):
        cell = 0.25
        luma = WORLD @ np.array([0.299, 0.587, 0.114])
        ygrid = grid(np.repeat(luma[..., None], 3, axis=2), [-4.0, 1.45, 0], cell)
        uv = VGroup()
        for r in range(GH // 2):
            for c2 in range(GW):
                pr, pc = 2 * r, (c2 // 2) * 2
                rgb = WORLD[pr:pr + 2, pc:pc + 2].reshape(-1, 3).mean(0)
                yv = rgb @ np.array([0.299, 0.587, 0.114])
                u, v = rgb[2] - yv, rgb[0] - yv
                tint = np.array([0.5, 0.5 - 0.6 * u, 0.5 + 1.2 * u]) if c2 % 2 == 0 else \
                    np.array([0.5 + 1.2 * v, 0.5 - 0.6 * v, 0.5])
                uv.add(Square(cell, stroke_width=0, fill_color=col(tint), fill_opacity=1))
        uv.arrange_in_grid(GH // 2, GW, buff=0).next_to(ygrid, DOWN, buff=0.5)
        y_lbl = T("Y: 1 byte/pixel", size=22).next_to(ygrid, UP, buff=0.15)
        uv_lbl = T("UV per 2×2 pixels: 0.5 byte/pixel", size=22).next_to(uv, UP, buff=0.1)
        nv_total = M(f'NV12 = {c("1.5 bytes/pixel", GREEN)}', size=28).next_to(uv, DOWN, buff=0.3)

        planes = VGroup()
        for k in range(3):
            only = np.zeros_like(WORLD)
            only[..., k] = WORLD[..., k]               # one channel per plane
            planes.add(grid(only, [3.9 - 0.3 * (1 - k), 1.05 + 0.3 * (1 - k), 0], cell))
        planes = VGroup(*planes[::-1])                 # R on top
        rgb_lbl = T("R, G, B planes", size=22).next_to(planes, UP, buff=0.15)
        rgb_total = M(f'RGB = {c("3 bytes/pixel", RED)}', size=28).next_to(planes, DOWN, buff=0.4)
        conv = Arrow([-1.2, 0.9, 0], [0.9, 0.9, 0], buff=0, color=AMBER, stroke_width=5, tip_length=0.22)
        conv_lbl = T("convert", size=22, color=AMBER).next_to(conv, UP, buff=0.12)
        mb = M(f'1080p: {c("3.1 MB", GREEN)} vs {c("6.2 MB", RED)} per frame', size=26).move_to([0, -3.1, 0])
        self.add(ygrid, uv, y_lbl, uv_lbl, nv_total, planes, rgb_lbl, rgb_total, conv, conv_lbl, mb)
