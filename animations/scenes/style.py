"""Shared look for all workshop clips (see ../STORYBOARD.md).

Frame: 1280x720 px = 14.22 x 8 manim units (1 unit = 90 px); safe area x in [-6.66, 6.66], y in [-3.55, 3.55].
Loops subclass LoopScene, still images subclass StillScene.
"""
import manimpango
from manim import (
    DOWN, UP, FadeIn, FadeOut, Rectangle, Restore, Scene, Text, VGroup, config,
)

# ---- palette -------------------------------------------------------------
BG = "#0f1419"
TEXT = "#e8edf2"
DIM = "#8a98a6"
AMBER = "#ffb020"
GREEN = "#3ccf8e"
RED = "#ff5d5d"
BLUE = "#4ea1ff"
PANEL = "#182028"
PANEL_EDGE = "#2a3642"

FONT = "Inter" if "Inter" in manimpango.list_fonts() else "DejaVu Sans"
MONO = "DejaVu Sans Mono"

# ---- layout --------------------------------------------------------------
MARGIN = 0.45            # 40 px
SAFE_X = 7.11 - MARGIN   # 6.66
SAFE_Y = 4.0 - MARGIN    # 3.55

config.background_color = BG


def T(text, size=24, color=TEXT, weight="NORMAL", font=None, **kw):
    """Plain text in the house font. Use MONO for numbers that must align."""
    return Text(text, font=font or FONT, font_size=size, color=color, weight=weight, **kw)


def M(markup, size=24, color=TEXT, font=None, **kw):
    """MarkupText, e.g. M('error <span foreground="#ff5d5d">0.014</span>')."""
    from manim import MarkupText
    return MarkupText(markup, font=font or FONT, font_size=size, color=color, **kw)


def fit(mobj, max_w=None, max_h=None):
    """Shrink (never grow) a mobject so it fits a box."""
    if max_w and mobj.width > max_w:
        mobj.scale_to_fit_width(max_w)
    if max_h and mobj.height > max_h:
        mobj.scale_to_fit_height(max_h)
    return mobj


def panel(width, height, color=PANEL, edge=PANEL_EDGE, radius=0.12):
    from manim import RoundedRectangle
    return RoundedRectangle(width=width, height=height, corner_radius=radius,
                            fill_color=color, fill_opacity=1, stroke_color=edge, stroke_width=2)


def c(text, color):
    """Colour a fragment inside M() markup."""
    return f'<span foreground="{color}">{text}</span>'


def check_layout(scene, where, bottom=-SAFE_Y, skip=()):
    """Warn when content leaves the safe area. Mobjects with `free = True` are skipped."""
    for m in scene.mobjects:
        if m in skip or getattr(m, "free", False) or (m.width == 0 and m.height == 0):
            continue
        l, r = m.get_left()[0], m.get_right()[0]
        t, b = m.get_top()[1], m.get_bottom()[1]
        bad = []
        if l < -SAFE_X - 0.02 or r > SAFE_X + 0.02:
            bad.append(f"x[{l:.2f},{r:.2f}]")
        if t > SAFE_Y + 0.02:
            bad.append(f"top {t:.2f}")
        if b < bottom - 0.02:
            bad.append(f"bottom {b:.2f}")
        if bad:
            print(f"LAYOUT WARNING [{type(scene).__name__} @ {where}] {type(m).__name__}: {' '.join(bad)}")


class LoopScene(Scene):
    """A short, seamless, caption-free loop showing one idea.

    setup_base() returns the static mobjects that are on screen at frame 0.
    body() animates. Afterwards everything added is faded out and every base
    mobject is restored, so the last frame equals the first and the clip loops.
    Keep it short (about 5-12 s) and use labels, not sentences: the notebook explains.
    """
    HOLD_END = 1.2          # seconds the final state stays before looping back

    def setup_base(self):
        return []

    def construct(self):
        self.base = list(self.setup_base())
        for m in self.base:
            m.save_state()
        self.add(*self.base)
        self.wait(0.3)
        self.body()
        check_layout(self, "end")
        self.wait(self.HOLD_END)
        extra = [m for m in self.mobjects if m not in self.base]
        anims = [FadeOut(m) for m in extra] + [self._back(m) for m in self.base]
        if anims:
            self.play(*anims, run_time=0.6)
        self.wait(0.3)

    def _back(self, m):
        """Return a base mobject to its saved state; one that was faded out fades back in."""
        if m in self.mobjects:
            return Restore(m)
        m.restore()
        return FadeIn(m)


class StillScene(Scene):
    """A still image (rendered with -s, last frame saved as PNG). body() just builds it."""

    def construct(self):
        self.body()
        check_layout(self, "still")


def minus(s):
    """Typographic minus sign for numbers ('-64' -> '−64')."""
    return str(s).replace("-", "−")
