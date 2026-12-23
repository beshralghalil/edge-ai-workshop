"""A5 · Affine quantization as two short loops: the 256-tick ruler, and what one outlier does to it."""
from manim import *

from style import *

LINE_Y = 1.9        # float number line
RULER_Y = 0.15      # int8 ruler
X0, X1 = -5.5, 5.5  # screen extent of both lines
ZOOM_LO, ZOOM_HI = 0.3, 0.7   # float window shown in the zoom panel


def qparams(xmin, xmax):
    scale = (xmax - xmin) / 255
    zp = -128 - round(xmin / scale)
    return scale, zp


def quant(x, scale, zp):
    q = round(x / scale) + zp
    return q, (q - zp) * scale


SAMPLES = [-0.7, -0.2, 0.5, 1.3, 2.4, 2.9]
ZX0, ZX1, ZY = 0.75, 6.15, -1.9          # zoom panel line


def fx(x, lo, hi):
    """float -> screen x for the current range."""
    return X0 + (x - lo) / (hi - lo) * (X1 - X0)


def qx(q):
    return X0 + (q + 128) / 255 * (X1 - X0)


def zfx(x):
    return ZX0 + (x - ZOOM_LO) / (ZOOM_HI - ZOOM_LO) * (ZX1 - ZX0)


def float_labels(ticks, lo, hi):
    return VGroup(*[VGroup(Line(UP * 0.1, DOWN * 0.1, color=DIM).move_to([fx(v, lo, hi), LINE_Y, 0]),
                           T(minus(f"{v:g}"), size=20, color=DIM).move_to([fx(v, lo, hi), LINE_Y - 0.35, 0]))
                    for v in ticks])


def zticks(s):
    qmin, qmax = int(np.ceil(ZOOM_LO / s)), int(np.floor(ZOOM_HI / s))
    return VGroup(*[Line(UP * 0.16, DOWN * 0.16, color=AMBER, stroke_width=2).move_to([zfx(k * s), ZY, 0])
                    for k in range(qmin, qmax + 1)])


def formulas(scale, zp, num, color=TEXT):
    f = VGroup(T("scale = (xmax − xmin) / 255", size=22, font=MONO),
               T(f"      = {num} / 255 = {scale:.5f}", size=22, font=MONO, color=color),
               T(minus(f"zero_point = {zp}"), size=22, font=MONO, color=color),
               T("q = round(x / scale) + zero_point", size=22, font=MONO, color=AMBER)) \
        .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
    fit(f, max_w=5.9).move_to([-3.45, -1.95, 0])
    f[1].shift(RIGHT * (f[0][5].get_left()[0] - f[1][0].get_left()[0]))   # align the '=' signs
    return f


def readout(x, q, back, color):
    r = M(minus(f"{x} → q = {q} → {back:.5f}   error {c(f'{abs(back - x):.5f}', color)}"), size=20) \
        .move_to([3.45, -2.6, 0])
    return fit(r, max_w=5.9)


def ruler_base(lo=-1, hi=3):
    """Everything static: float line, int8 ruler, mapping, formula panel, zoom panel."""
    scale, zp = qparams(lo, hi)
    fline = Line([X0, LINE_Y, 0], [X1, LINE_Y, 0], color=BLUE, stroke_width=4)
    ftitle = T("float32 x", size=22, color=BLUE).next_to(fline, UP, buff=0.3).align_to(fline, LEFT)
    flabels = float_labels([-1, 0, 1, 2, 3], lo, hi)
    dots = VGroup(*[Dot([fx(v, lo, hi), LINE_Y, 0], radius=0.09, color=TEXT) for v in SAMPLES])
    ruler = Line([X0, RULER_Y, 0], [X1, RULER_Y, 0], color=AMBER, stroke_width=3)
    ticks = VGroup(*[Line(UP * 0.14, DOWN * 0.14, color=AMBER, stroke_width=2).move_to([qx(q), RULER_Y, 0])
                     for q in list(range(-128, 128, 16)) + [127]])
    qlabels = VGroup(*[T(minus(str(q)), size=20, color=AMBER).move_to([qx(q), RULER_Y - 0.4, 0])
                       for q in (-128, -64, 0, 64, 127)])
    rtitle = T("int8 q: 256 ticks (every 16th drawn)", size=22, color=AMBER) \
        .next_to(ruler, UP, buff=0.3).align_to(ruler, LEFT).shift(RIGHT * 0.15)
    maps = VGroup(DashedLine([X0, LINE_Y - 0.6, 0], [X0, RULER_Y + 0.16, 0], color=DIM),
                  DashedLine([X1, LINE_Y - 0.6, 0], [X1, RULER_Y + 0.16, 0], color=DIM))
    f_box, z_box = panel(6.2, 2.0).move_to([-3.45, -1.95, 0]), panel(6.2, 2.0).move_to([3.45, -1.95, 0])
    zline = Line([ZX0, ZY, 0], [ZX1, ZY, 0], color=DIM, stroke_width=2)
    ztitle = T("zoom: x from 0.3 to 0.7, every tick", size=18, color=DIM).next_to(z_box.get_corner(UL), DR, buff=0.15)
    return dict(scale=scale, zp=zp, fline=fline, ftitle=ftitle, flabels=flabels, dots=dots, ruler=ruler,
                ticks=ticks, qlabels=qlabels, rtitle=rtitle, maps=maps, f_box=f_box, z_box=z_box,
                zline=zline, ztitle=ztitle, form=formulas(scale, zp, 4), zt=zticks(scale))


STATIC = ["fline", "ftitle", "flabels", "dots", "ruler", "ticks", "qlabels", "rtitle", "maps",
          "f_box", "form", "z_box", "zline", "ztitle", "zt"]


class A05aQuantRuler(LoopScene):
    def setup_base(self):
        self.b = ruler_base()
        return [self.b[k] for k in STATIC if k != "maps"]

    def body(self):
        b = self.b
        self.play(Create(b["maps"]), run_time=0.8)          # xmin -> -128, xmax -> 127
        q, back = quant(0.5, b["scale"], b["zp"])
        hot = Dot([fx(0.5, -1, 3), LINE_Y, 0], radius=0.12, color=GREEN)
        drop = DashedLine([fx(0.5, -1, 3), LINE_Y, 0], [qx(q), RULER_Y, 0], color=GREEN)
        self.play(FadeIn(hot, scale=1.5), run_time=0.4)
        self.play(Create(drop), run_time=0.6)
        zdot = Dot([zfx(0.5), ZY + 0.4, 0], color=GREEN, radius=0.08)
        zlbl = T("x = 0.5", size=18, color=GREEN).next_to(zdot, RIGHT, buff=0.12)
        self.play(FadeIn(zdot), FadeIn(zlbl), run_time=0.4)
        self.play(zdot.animate.move_to([zfx(back), ZY, 0]), run_time=0.7)
        self.play(FadeIn(readout(0.5, q, back, GREEN)), run_time=0.5)


class A05bOutlier(LoopScene):
    def setup_base(self):
        self.b = ruler_base()
        return [self.b[k] for k in STATIC]

    def body(self):
        b = self.b
        lo, hi = -1, 30
        scale2, zp2 = qparams(lo, hi)
        q1, back1 = quant(0.5, b["scale"], b["zp"])
        q2, back2 = quant(0.5, scale2, zp2)
        outlier = Dot([X1 + 0.6, LINE_Y, 0], radius=0.11, color=RED)
        out_lbl = T("outlier: 30", size=20, color=RED).next_to(outlier, UP, buff=0.12).shift(LEFT * 0.4)
        self.play(FadeIn(outlier, scale=2), FadeIn(out_lbl), run_time=0.6)
        form2 = formulas(scale2, zp2, 31, RED)
        self.play(FadeOut(b["flabels"]), FadeOut(b["form"]), run_time=0.4)
        self.play(FadeIn(float_labels([-1, 10, 20, 30], lo, hi)),
                  *[d.animate.move_to([fx(v, lo, hi), LINE_Y, 0]) for d, v in zip(b["dots"], SAMPLES)],
                  outlier.animate.move_to([X1, LINE_Y, 0]),
                  out_lbl.animate.next_to([X1, LINE_Y, 0], UP, buff=0.2).shift(LEFT * 0.4),
                  FadeIn(form2), run_time=1.2)
        self.play(FadeOut(b["zt"]), run_time=0.3)
        zt2 = zticks(scale2)
        self.play(LaggedStart(*[Create(t) for t in zt2], lag_ratio=0.2), run_time=0.6)
        zdot = Dot([zfx(0.5), ZY + 0.4, 0], color=GREEN, radius=0.08)
        self.play(FadeIn(zdot), run_time=0.3)
        self.play(zdot.animate.move_to([zfx(back2), ZY, 0]), run_time=0.7)
        r2 = readout(0.5, q2, back2, RED)
        ratio = abs(back2 - 0.5) / abs(back1 - 0.5)
        assert 6 < ratio < 8
        worse = T(f"{ratio:.0f}× worse", size=24, color=RED, weight="BOLD") \
            .next_to(r2, UP, buff=0.12).align_to(b["z_box"], RIGHT).shift(LEFT * 0.25)
        self.play(FadeIn(r2), FadeIn(worse, scale=1.3), run_time=0.6)


class A05NumberFormats(StillScene):
    """What the bits of one weight are used for in FP32, FP16 and INT8."""

    def body(self):
        rows = [("FP32", [(1, RED), (8, AMBER), (23, BLUE)], "4 bytes", "about 7 digits"),
                ("FP16", [(1, RED), (5, AMBER), (10, BLUE)], "2 bytes", "about 3 digits"),
                ("INT8", [(8, GREEN)], "1 byte", "256 values")]
        w = 0.245
        for (name, parts, size, prec), y in zip(rows, (2.0, 0.3, -1.4)):
            self.add(T(name, size=30, weight="BOLD").move_to([-6.5, y, 0], aligned_edge=LEFT))
            x = -5.0
            for n, col in parts:
                for _ in range(n):
                    self.add(Square(w, fill_color=col, fill_opacity=0.85, stroke_color=BG, stroke_width=2).stretch_to_fit_height(0.62)
                             .move_to([x + w / 2, y, 0]))
                    x += w
            self.add(T(size, size=24).move_to([3.2, y, 0], aligned_edge=LEFT),
                     T(prec, size=20, color=DIM).move_to([4.6, y, 0], aligned_edge=LEFT))
        key = VGroup(*[VGroup(Square(0.24, fill_color=col, fill_opacity=0.85, stroke_width=0), T(t, size=20, color=DIM)).arrange(RIGHT, buff=0.15)
                       for t, col in (("sign", RED), ("exponent: how large", AMBER), ("fraction: how exact", BLUE), ("one of 256 steps", GREEN))]) \
            .arrange(RIGHT, buff=0.6).move_to([0, -2.95, 0])
        self.add(fit(key, max_w=13))
