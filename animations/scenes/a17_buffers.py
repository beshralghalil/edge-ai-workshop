"""A17 · Where a frame lives: the driver's queue, copies, zero-copy, and a buffer that is overwritten too early."""
from manim import *

from style import *

FRAME_MS, ROUND_MS, SLOTS = 66.7, 165, 4          # camera interval, one round of the INT8 version, driver buffers


def simulate(n_rounds, round_ms=ROUND_MS):
    """What the driver queue holds. Events: a frame arrives, is lost, or the program takes the oldest.
    A freed buffer is filled again about two frames later; with that, the ages match the board's for four versions."""
    queue, ages, free_at, dropped, events = [], [], [0.0] * SLOTS, 0, []
    t_cam, t_prog, k = 0.0, 0.0, 0
    while len(ages) < n_rounds:
        if queue and t_prog <= t_cam:
            f = queue.pop(0)
            ages.append(t_prog - f[1])
            free_at.append(t_prog + 2 * FRAME_MS)
            events.append(("take", t_prog, f[0], list(queue), dropped))
            t_prog += round_ms
            continue
        ready = [t for t in free_at if t <= t_cam]
        if ready:
            free_at.remove(min(ready))
            queue.append((k, t_cam))
        else:
            dropped += 1
        events.append(("in" if ready else "drop", t_cam, k, list(queue), dropped))
        if not ages:
            t_prog = t_cam                         # the program waits for its first frame
        t_cam, k = t_cam + FRAME_MS, k + 1
    return events, ages


EVENTS, AGES = simulate(12)
for round_ms, measured in ((165, 482), (490, 1830), (110, 283), (85, 182)):       # media/milestones.json
    assert abs(sum(simulate(60, round_ms)[1][-30:]) / 30 - measured) < 0.16 * measured, (round_ms, measured)


def frame_card(k, color=BLUE, w=1.35, h=0.95):
    r = RoundedRectangle(width=w, height=h, corner_radius=0.08, fill_color="#22303d", fill_opacity=1,
                         stroke_color=color, stroke_width=3)
    return VGroup(r, T(f"#{k}", size=24, weight="BOLD").move_to(r))


class A17aDriverQueue(LoopScene):
    """The camera fills four buffers; a slow program always gets the oldest one; new frames find no place."""
    QX = [0.9, -0.65, -2.2, -3.75]                 # slot 0 = oldest, next to the program
    Y = 0.75

    def setup_base(self):
        slots = VGroup(*[DashedVMobject(RoundedRectangle(width=1.4, height=1.0, corner_radius=0.08, stroke_color=DIM,
                                                         stroke_width=2), num_dashes=26).move_to([x, self.Y, 0]) for x in self.QX])
        cam = VGroup(panel(1.35, 1.35).set_stroke(BLUE, width=3), T("camera", size=21, color=BLUE)).move_to([-5.85, self.Y, 0])
        prog = VGroup(panel(2.3, 1.7).set_stroke(AMBER, width=3).move_to([4.6, self.Y, 0]),
                      T("program", size=22, color=AMBER).move_to([4.6, self.Y + 1.15, 0]))
        lab = VGroup(T("4 buffers in the driver", size=22, color=DIM).move_to([-1.42, self.Y + 1.15, 0]),
                     T("a frame every 67 ms", size=20, color=BLUE).move_to([-SAFE_X, self.Y - 1.05, 0], aligned_edge=LEFT),
                     T("165 ms per frame", size=20, color=AMBER).move_to([4.6, self.Y - 1.2, 0]))
        box = panel(2 * SAFE_X, 1.25).move_to([0, -2.6, 0])
        heads = VGroup(T("frames thrown away", size=20, color=DIM).move_to([-3.3, -2.25, 0]),
                       T("age of the picture in the program", size=20, color=DIM).move_to([3.0, -2.25, 0]))
        return [slots, cam, prog, lab, box, heads]

    def body(self):
        cards, held = {}, None
        n = T("0", size=32, weight="BOLD").move_to([-3.3, -2.8, 0])
        age = T("0 ms", size=32, color=GREEN, weight="BOLD").move_to([3.0, -2.8, 0])
        self.play(FadeIn(n), FadeIn(age), run_time=0.2)
        takes = 0
        for kind, t, k, queue, dropped in EVENTS:
            if takes == 8:
                break
            if kind == "in":
                c_ = frame_card(k).move_to([-5.85, self.Y, 0])
                cards[k] = c_
                self.play(c_.animate.move_to([self.QX[len(queue) - 1], self.Y, 0]), run_time=0.22)
            elif kind == "drop":
                c_ = frame_card(k, RED).move_to([-5.85, self.Y, 0])
                m = T(str(dropped), size=32, color=RED, weight="BOLD").move_to(n)
                self.play(c_.animate.shift(DOWN * 1.75).set_opacity(0), ReplacementTransform(n, m), run_time=0.3)
                self.remove(c_)
                n = m
            else:
                ms = AGES[takes]
                new = T(f"{ms:.0f} ms", size=32, color=GREEN if ms < 100 else AMBER if ms < 300 else RED, weight="BOLD").move_to(age)
                moves = [cards[k].animate.move_to([4.6, self.Y, 0])]
                moves += [cards[q[0]].animate.move_to([self.QX[i], self.Y, 0]) for i, q in enumerate(queue)]
                out = [FadeOut(held)] if held else []
                self.play(*moves, *out, ReplacementTransform(age, new), run_time=0.32)
                held, age, takes = cards[k], new, takes + 1


def stage(name, x, y, color):
    return VGroup(panel(1.75, 0.95).set_stroke(color, width=3), T(name, size=24, color=color, weight="BOLD")).move_to([x, y, 0])


def buffer(label, mb, x, color=PANEL_EDGE):
    h = 0.5 + 0.026 * mb
    r = RoundedRectangle(width=1.6, height=h, corner_radius=0.06, fill_color="#22303d", fill_opacity=1, stroke_color=color, stroke_width=3)
    r.move_to([x, -1.75 + h / 2, 0])
    return VGroup(r, T(label, size=18).move_to(r), T(f"{mb:g} MB", size=19, color=DIM).next_to(r, DOWN, buff=0.12))


class A17bManyCopies(LoopScene):
    """The CPU version: every step writes a whole new picture into memory (sizes of our naive code)."""
    BUFS = [("NV12", 7.4), ("copy", 7.4), ("BGR", 14.7), ("floats", 59.0), ("small", 3.7), ("input", 1.2)]
    XS = [-5.6, -3.4, -1.2, 1.0, 3.2, 5.4]

    def setup_base(self):
        mem = VGroup(DashedLine([-SAFE_X, -1.8, 0], [SAFE_X, -1.8, 0], color=PANEL_EDGE), T("memory", size=20, color=DIM).move_to([-6.1, -2.95, 0]))
        return [mem, stage("CPU", 0, 2.55, AMBER)]

    def body(self):
        total, count = 0, T("written: 0 MB", size=28, weight="BOLD").move_to([4.6, 2.55, 0])
        first = buffer(*self.BUFS[0], self.XS[0], BLUE)
        self.play(FadeIn(first, shift=UP * 0.2), FadeIn(count), run_time=0.4)
        for a, b, (label, mb) in zip(self.XS, self.XS[1:], self.BUFS[1:]):
            new = buffer(label, mb, b, RED if mb > 20 else PANEL_EDGE)
            up = Arrow([a, 0.35, 0], [-0.35, 2.0, 0], buff=0, color=AMBER, stroke_width=4, tip_length=0.18)
            down = Arrow([0.35, 2.0, 0], [b, max(new[0].get_top()[1] + 0.08, 0.35), 0], buff=0, color=AMBER, stroke_width=4, tip_length=0.18)
            total += mb
            m = T(f"written: {total:.0f} MB", size=28, color=RED if total > 50 else TEXT, weight="BOLD").move_to(count)
            self.play(GrowArrow(up), run_time=0.25)
            self.play(GrowArrow(down), FadeIn(new, shift=DOWN * 0.15), ReplacementTransform(count, m), run_time=0.35)
            self.play(FadeOut(up), FadeOut(down), run_time=0.12)
            count = m


class A17cZeroCopy(LoopScene):
    """Zero-copy: the frame stays where the camera put it; the blocks only pass on a ticket (the buffer's handle)."""
    XS = {"ISP": -4.6, "RGA": 0.0, "NPU": 4.6}

    def setup_base(self):
        st = VGroup(stage("ISP", -4.6, 1.2, GREEN), stage("RGA", 0, 1.2, BLUE), stage("NPU", 4.6, 1.2, AMBER))
        cpu = VGroup(stage("CPU", 0, 3.0, DIM), T("touches no pixel", size=20, color=DIM).move_to([2.35, 3.0, 0]))
        mem = VGroup(DashedLine([-SAFE_X, -1.8, 0], [SAFE_X, -1.8, 0], color=PANEL_EDGE), T("memory", size=20, color=DIM).move_to([-6.1, -2.95, 0]))
        return [st, cpu, mem]

    def body(self):
        a, b = buffer("NV12", 7.4, -2.3, GREEN), buffer("input", 1.2, 2.3, BLUE)
        ticket = lambda n: VGroup(RoundedRectangle(width=0.75, height=0.42, corner_radius=0.06, fill_color=AMBER, fill_opacity=1, stroke_width=0),
                                  T(n, size=18, color=BG, weight="BOLD"))
        arrow = lambda p, q, col: Arrow(p, q, buff=0.05, color=col, stroke_width=5, tip_length=0.2)
        w1 = arrow([-4.4, 0.7, 0], [-2.7, a[0].get_top()[1], 0], GREEN)
        self.play(GrowArrow(w1), FadeIn(a), run_time=0.6)
        t1 = ticket("fd 7").move_to([-4.6, 1.95, 0])
        self.play(FadeIn(t1), run_time=0.2)
        self.play(t1.animate.move_to([0, 1.95, 0]), FadeOut(w1), run_time=0.6)
        r = arrow([-1.9, a[0].get_top()[1], 0], [-0.3, 0.7, 0], BLUE)
        w2 = arrow([0.3, 0.7, 0], [1.9, b[0].get_top()[1], 0], BLUE)
        self.play(GrowArrow(r), run_time=0.35)
        self.play(GrowArrow(w2), FadeIn(b), run_time=0.45)
        t2 = ticket("fd 9").move_to([0.9, 1.95, 0])
        self.play(FadeIn(t2), run_time=0.2)
        self.play(t2.animate.move_to([4.6, 1.95, 0]), FadeOut(r), FadeOut(w2), run_time=0.6)
        r2 = arrow([2.7, b[0].get_top()[1], 0], [4.3, 0.7, 0], AMBER)
        done = VGroup(T("copies by the CPU:", size=26), T("0", size=32, color=GREEN, weight="BOLD")).arrange(RIGHT, buff=0.25).move_to([3.6, -2.75, 0])
        self.play(GrowArrow(r2), FadeIn(done), run_time=0.45)


def person(x, color):
    return VGroup(Circle(0.17, fill_color=color, fill_opacity=1, stroke_width=0).move_to([x, 0.42, 0]),
                  RoundedRectangle(width=0.42, height=0.8, corner_radius=0.1, fill_color=color, fill_opacity=1, stroke_width=0).move_to([x, -0.2, 0]))


class A17dOverwritten(LoopScene):
    """One buffer, two threads: the camera writes picture 2 into it while the program still works on picture 1."""

    def setup_base(self):
        box = VGroup(panel(5.2, 2.9), T("the one buffer", size=22, color=DIM).move_to([0, 1.85, 0]))
        cam = stage("camera", -5.4, 0, BLUE)
        npu = stage("NPU", 5.4, 0, AMBER)
        return [box, cam, npu]

    def body(self):
        p1 = person(-1.6, "#d9a066")
        tag = lambda s, col: T(s, size=22, color=col).move_to([-1.75, 1.15, 0])
        t1 = tag("picture 1", BLUE)
        w = lambda: Arrow([-4.5, 0, 0], [-2.65, 0, 0], buff=0.05, color=BLUE, stroke_width=5, tip_length=0.2)
        a = w()
        self.play(GrowArrow(a), FadeIn(p1), FadeIn(t1), run_time=0.45)
        r = Arrow([2.65, 0, 0], [4.5, 0, 0], buff=0.05, color=AMBER, stroke_width=5, tip_length=0.2)
        busy = T("40 ms …", size=22, color=AMBER).move_to([5.4, -0.8, 0])
        self.play(FadeOut(a), GrowArrow(r), FadeIn(busy), run_time=0.45)
        self.play(FadeOut(r), run_time=0.15)
        p2, t2, a = person(1.4, "#d9a066"), tag("picture 2", RED), w()
        self.play(GrowArrow(a), FadeOut(p1), FadeIn(p2), FadeOut(t1), FadeIn(t2), run_time=0.5)
        self.play(FadeOut(a), run_time=0.15)
        box = Rectangle(width=0.75, height=1.35, stroke_color=RED, stroke_width=5).move_to([5.4, 0, 0]).set_opacity(0)
        self.add(box)
        self.play(box.animate.set_stroke(opacity=1).move_to([-1.6, 0, 0]), FadeOut(busy), run_time=0.7)
        note = T("the box of picture 1 on picture 2", size=26, color=RED, weight="BOLD").move_to([0, -2.5, 0])
        self.play(FadeIn(note, shift=UP * 0.15), run_time=0.35)
