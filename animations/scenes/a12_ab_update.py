"""A12 · A/B update, as two short loops: a successful update that commits, and a failed one that rolls back."""
from manim import *

from style import *

DEV_X = -3.5          # device centre x
RIGHT_X = 3.75        # right column centre x


class Slot:
    def __init__(self, name, y, ver, state, color, edge=PANEL_EDGE):
        self.y = y
        self.box = RoundedRectangle(width=5.2, height=1.15, corner_radius=0.12, fill_color=PANEL, fill_opacity=1,
                                    stroke_color=edge, stroke_width=4 if edge != PANEL_EDGE else 3) \
            .move_to([DEV_X, y, 0])
        self.name = T(f"slot {name}", size=22, weight="BOLD").move_to(self.box).align_to(self.box, LEFT).shift(RIGHT * 0.3)
        self.ver, self.state = self.texts(ver, state, color)

    def texts(self, ver, state, color):
        v = T(ver, size=22, font=MONO).move_to([DEV_X - 0.2, self.y, 0])
        s = T(state, size=20, color=color).move_to(self.box).align_to(self.box, RIGHT).shift(LEFT * 0.3)
        return v, s

    def set(self, ver, state, color, edge=None):
        v, s = self.texts(ver, state, color)
        anims = [FadeOut(self.ver), FadeOut(self.state), FadeIn(v), FadeIn(s),
                 self.box.animate.set_stroke(edge or color, width=4 if edge != PANEL_EDGE else 3)]
        self.ver, self.state = v, s
        return anims

    def parts(self):
        return [self.box, self.name, self.ver, self.state]


def check_row(label, ok):
    mark = T("✓" if ok else "✗", size=22, color=GREEN if ok else RED, weight="BOLD")
    return VGroup(T(label, size=20), mark).arrange(RIGHT, buff=0.25)


class AbUpdate(LoopScene):
    """Shared device, flags and health panel; frame 0 shows A running v1.4 and B as the spare."""

    def flag_text(self, boot, try_once):
        return VGroup(M(f'next boot: {c(boot, AMBER)}', size=20, font=MONO),
                      M(f'try once:  {c(try_once, AMBER)}', size=20, font=MONO)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(self.flag_box).align_to(self.flag_box, LEFT) \
            .shift(RIGHT * 0.3 + DOWN * 0.15)

    def set_flags(self, boot, try_once):
        new = self.flag_text(boot, try_once)
        old, self.flags = self.flags, new
        return [FadeOut(old), FadeIn(new)]

    def setup_base(self):
        self.frame = panel(5.9, 5.3).move_to([DEV_X, 0.35, 0])
        dev_lbl = T("the device", size=20, color=DIM).next_to(self.frame.get_top(), DOWN, buff=0.15)
        self.a = Slot("A", 1.6, "v1.4", "running", GREEN, GREEN)
        self.b = Slot("B", 0.25, "v1.3", "spare", DIM)
        self.boot = VGroup(RoundedRectangle(width=5.2, height=0.75, corner_radius=0.1, fill_color=BG, fill_opacity=1,
                                            stroke_color=DIM, stroke_width=2),
                           T("bootloader", size=20, color=DIM)).move_to([DEV_X, -1.3, 0])
        self.boot[1].move_to(self.boot[0])
        self.server = VGroup(RoundedRectangle(width=3.4, height=0.9, corner_radius=0.3, fill_color=PANEL, fill_opacity=1,
                                              stroke_color=BLUE, stroke_width=2),
                             T("update server: v1.5", size=20, color=BLUE)).move_to([RIGHT_X, 2.55, 0])
        self.server[1].move_to(self.server[0])
        self.flag_box = panel(3.6, 1.35).move_to([RIGHT_X, 0.95, 0])
        flag_head = T("boot flags", size=18, color=DIM).next_to(self.flag_box.get_top(), DOWN, buff=0.08) \
            .align_to(self.flag_box, LEFT).shift(RIGHT * 0.3)
        self.flags = self.flag_text("A", "no")
        self.health = panel(3.6, 2.4).move_to([RIGHT_X, -1.15, 0])
        h_head = T("health check", size=18, color=DIM).next_to(self.health.get_top(), DOWN, buff=0.08) \
            .align_to(self.health, LEFT).shift(RIGHT * 0.3)
        # slot texts and flags are separate base items: they are swapped during the clip and restored at the end
        return [self.frame, dev_lbl, *self.a.parts(), *self.b.parts(), self.boot, self.server,
                self.flag_box, flag_head, self.flags, self.health, h_head]

    def download(self, bar_time=1.0):
        pkg = VGroup(RoundedRectangle(width=1.0, height=0.55, corner_radius=0.08, fill_color=BLUE, fill_opacity=0.9,
                                      stroke_width=0), T("v1.5", size=18, color=BG, weight="BOLD"))
        pkg[1].move_to(pkg[0])
        pkg.move_to(self.server)
        bar_bg = Rectangle(width=2.0, height=0.18, stroke_color=DIM, stroke_width=1.5).move_to([DEV_X + 0.95, 0.25, 0])
        bar = Rectangle(width=2.0, height=0.18, fill_color=BLUE, fill_opacity=1, stroke_width=0) \
            .move_to(bar_bg).stretch_to_fit_width(0.01).align_to(bar_bg, LEFT)
        self.play(pkg.animate.scale(0.7).move_to(self.b.box.get_center() + LEFT * 0.4),
                  FadeOut(self.b.ver), FadeOut(self.b.state), FadeIn(bar_bg), FadeIn(bar), run_time=0.6)
        self.play(bar.animate.stretch_to_fit_width(2.0).align_to(bar_bg, LEFT), run_time=bar_time, rate_func=linear)
        checks = VGroup(check_row("checksum", True), check_row("signature", True)) \
            .arrange(RIGHT, buff=0.5).next_to(self.b.box, DOWN, buff=0.12)
        self.play(FadeIn(checks), run_time=0.4)
        # the slot's old texts were faded out above; set() fades them out again (harmless) and brings the new ones
        self.play(FadeOut(pkg), FadeOut(bar), FadeOut(bar_bg), *self.b.set("v1.5", "verified", BLUE), run_time=0.4)
        self.wait(0.3)
        self.play(FadeOut(checks), *self.set_flags("B", "yes"), run_time=0.4)
        self.wait(0.3)

    def reboot(self):
        veil = Rectangle(width=self.frame.width, height=self.frame.height, fill_color=BLACK, fill_opacity=0.85,
                         stroke_width=0).move_to(self.frame)
        txt = T("rebooting…", size=26, color=DIM).move_to(veil)
        self.play(FadeIn(veil), FadeIn(txt), run_time=0.3)
        self.wait(0.4)
        self.play(FadeOut(veil), FadeOut(txt), run_time=0.3)
        self.play(self.boot[0].animate.set_stroke(AMBER, width=4), self.boot[1].animate.set_color(AMBER), run_time=0.25)
        self.play(self.boot[0].animate.set_stroke(DIM, width=2), self.boot[1].animate.set_color(DIM), run_time=0.25)

    def rows(self, specs):
        rows = [check_row(label, ok) for label, ok in specs]
        for i, r in enumerate(rows):
            r.move_to(self.health).align_to(self.health, LEFT).shift(RIGHT * 0.3 + UP * (0.45 - 0.45 * i))
        return rows


class A12aUpdateCommit(AbUpdate):
    def body(self):
        self.download()
        self.reboot()
        self.play(*self.a.set("v1.4", "spare", DIM, PANEL_EDGE), *self.b.set("v1.5", "booting…", AMBER),
                  *self.set_flags("B", "used"), run_time=0.4)
        rows = self.rows([("camera frames", True), ("NPU init", True), ("FPS ≥ 8", True)])
        self.play(LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.4), run_time=1.0)
        self.play(*self.b.set("v1.5", "running", GREEN), *self.set_flags("B", "no"), run_time=0.6)


class A12bUpdateRollback(AbUpdate):
    def body(self):
        self.download(bar_time=0.7)
        self.reboot()
        self.play(*self.a.set("v1.4", "spare", DIM, PANEL_EDGE), *self.b.set("v1.5", "booting…", AMBER),
                  *self.set_flags("B", "used"), run_time=0.4)
        rows = self.rows([("camera frames", True), ("NPU init", False)])
        self.play(FadeIn(rows[0]), run_time=0.3)
        self.play(FadeIn(rows[1]), *self.b.set("v1.5", "NPU error", RED), run_time=0.4)
        wd_bg = Rectangle(width=3.0, height=0.2, stroke_color=DIM, stroke_width=1.5) \
            .move_to(self.health.get_bottom() + UP * 0.35)
        wd = Rectangle(width=3.0, height=0.2, fill_color=RED, fill_opacity=0.9, stroke_width=0).move_to(wd_bg)
        wd_lbl = T("watchdog", size=16, color=DIM).next_to(wd_bg, UP, buff=0.08)
        self.play(FadeIn(wd_bg), FadeIn(wd), FadeIn(wd_lbl), run_time=0.2)
        self.play(wd.animate.stretch_to_fit_width(0.01).align_to(wd_bg, LEFT), run_time=1.3, rate_func=linear)
        self.play(*[FadeOut(m) for m in (*rows, wd, wd_bg, wd_lbl)], run_time=0.3)
        self.reboot()
        self.play(*self.a.set("v1.4", "running", GREEN), *self.b.set("v1.5", "rolled back", RED, PANEL_EDGE),
                  *self.set_flags("A", "no"), run_time=0.6)
