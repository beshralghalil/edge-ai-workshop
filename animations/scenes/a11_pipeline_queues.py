"""A11 · Live pipeline queues, as two short loops: an unbounded queue vs a 1-slot drop-oldest queue."""
from manim import *

from style import *

Y = 1.3                                    # conveyor height
XS = {"camera": -5.775, "pre": -3.475, "queue": -1.45, "NPU": 0.575, "post": 2.875, "screen": 5.7}
BOX_W, BOX_H = 1.75, 1.3
CARD_W, CARD_H = 1.45, 1.0
PILE_DY = 0.2                              # vertical step between piled-up queue cards
PILE_MAX = 7                               # cards drawn in the pile (rest shown as a count)
CARD_FILL = "#22303d"
METRIC_Y = -2.45                           # centre of the stats panel


def card(k, color=BLUE, show_t=True):
    """Frame card: number and capture timestamp (camera runs at 30 FPS)."""
    rect = RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.08,
                            fill_color=CARD_FILL, fill_opacity=1, stroke_color=color, stroke_width=3)
    num = T(f"#{k}", size=24, color=TEXT, weight="BOLD")
    parts = [num]
    if show_t:
        parts.append(T(f"t={k / 30:.2f} s", size=19, color=DIM))
    txt = VGroup(*parts).arrange(DOWN, buff=0.06).move_to(rect)
    g = VGroup(rect, txt)
    g.k = k
    return g


def at(name):
    return np.array([XS[name], Y, 0])


def conveyor(mode, color):
    """Static part: stages, arrows, rates and the mode label."""
    boxes = {}
    g = VGroup()
    for name in ("camera", "pre", "NPU", "post", "screen"):
        box = panel(1.9 if name == "screen" else BOX_W, BOX_H).set_stroke(AMBER, width=4).move_to(at(name))
        boxes[name] = box
        g.add(box, T(name, size=22, color=AMBER).next_to(box, UP, buff=0.15))
    names = list(boxes)
    g.add(*[Arrow(boxes[a].get_right(), boxes[b].get_left(), buff=0.08, color=PANEL_EDGE, stroke_width=4,
                  max_tip_length_to_length_ratio=0.12) for a, b in zip(names, names[1:])])
    g.add(T("30 FPS", size=22, color=BLUE).next_to(boxes["camera"], DOWN, buff=0.15),
          T("25 FPS (40 ms)", size=22, color=RED).next_to(boxes["NPU"], DOWN, buff=0.15),
          T(mode, size=30, color=color, weight="BOLD").move_to([-SAFE_X, SAFE_Y, 0], aligned_edge=UL))
    return g


def metric_panel(heads, xs):
    return VGroup(panel(2 * SAFE_X, 1.3).move_to([0, METRIC_Y, 0]),
                  *[T(h, size=20, color=DIM).move_to([x, METRIC_Y + 0.4, 0]) for h, x in zip(heads, xs)])


def metric_vals(vals, cols, xs):
    return VGroup(*[T(v, size=32, color=col, weight="BOLD").move_to([x, METRIC_Y - 0.2, 0])
                    for v, col, x in zip(vals, cols, xs)])


def lat(t):
    """Latency of the frame on screen after t s: screen shows frame 25t, captured at 25t/30 s."""
    return 0.1 + t / 6


assert abs(lat(23.4) - 4.0) < 1e-9 and abs((23.4 - 25 * 23.4 / 30) + 0.1 - lat(23.4)) < 1e-9


class A11aUnboundedQueue(LoopScene):
    XS3 = [-4.3, 0, 4.3]

    def setup_base(self):
        return [conveyor("Unbounded queue", RED),
                metric_panel(["time running", "FPS on screen", "capture → screen latency"], self.XS3)]

    def body(self):
        s = ValueTracker(0.0)          # simulated seconds since start (time-lapse)

        def pile():
            q = round(5 * s.get_value())        # 30 in, 25 out: 5 extra frames per second
            g = VGroup(*[RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.08,
                                          fill_color=CARD_FILL, fill_opacity=1, stroke_color=RED,
                                          stroke_width=3).move_to(at("queue") + DOWN * PILE_DY * i)
                         for i in range(min(q, PILE_MAX))][::-1])
            lbl = T(f"queue: {q} frames", size=22, color=RED)
            lbl.move_to(at("queue") + DOWN * (PILE_DY * (PILE_MAX - 1) + CARD_H / 2 + 0.3))
            return VGroup(g, lbl)

        def stage(name, frame_fn):
            return always_redraw(lambda: card(max(frame_fn(s.get_value()), 0)).move_to(at(name)))

        def metrics():
            t = s.get_value()
            return metric_vals([f"{t:.0f} s", "25", f"{lat(t):.1f} s"],
                               [TEXT, GREEN, RED if lat(t) > 0.5 else TEXT], self.XS3)

        live = [always_redraw(pile),
                stage("camera", lambda t: round(30 * t)), stage("pre", lambda t: round(30 * t) - 1),
                stage("NPU", lambda t: round(25 * t)), stage("post", lambda t: round(25 * t) - 1),
                stage("screen", lambda t: round(25 * t) - 2), always_redraw(metrics)]
        self.add(*live)
        self.play(s.animate.set_value(23.4), run_time=7.0, rate_func=rate_functions.ease_in_quad)
        for m in live:
            m.clear_updaters()
        ring = RoundedRectangle(width=4.0, height=1.1, corner_radius=0.1, color=RED, stroke_width=4) \
            .move_to([self.XS3[2], METRIC_Y, 0])
        self.play(Create(ring), run_time=0.5)


class A11bDropOldest(LoopScene):
    XS2 = [-2.6, 2.6]

    def setup_base(self):
        slot = DashedVMobject(RoundedRectangle(width=CARD_W + 0.15, height=CARD_H + 0.15, corner_radius=0.1,
                                               color=GREEN, stroke_width=3), num_dashes=24).move_to(at("queue"))
        slot_lbl = T("queue: 1 slot", size=22, color=GREEN).move_to(at("queue") + DOWN * 1.25)
        return [conveyor("Drop-oldest, queue size 1", GREEN), slot, slot_lbl,
                metric_panel(["FPS on screen", "capture → screen latency"], self.XS2)]

    def body(self):
        k = 700
        state = {"npu": card(k).move_to(at("NPU")), "post": card(k - 1).move_to(at("post")),
                 "scr": card(k - 2).move_to(at("screen")), "cam": card(k + 2).move_to(at("camera")),
                 "pre": card(k + 1).move_to(at("pre")), "waiting": None, "next": k + 3}
        self.play(*[FadeIn(state[n]) for n in ("npu", "post", "scr", "cam", "pre")],
                  FadeIn(metric_vals(["25", "≈ 70 ms"], [GREEN, GREEN], self.XS2)), run_time=0.5)

        def arrive():
            """pre → slot, camera → pre, a new frame at the camera. Knocks out the waiting card."""
            anims, dropped = [], state["waiting"]
            if dropped is not None:
                dropped[0].set_stroke(RED)
                anims += [dropped.animate.rotate(-0.5).shift(DOWN * 1.0 + RIGHT * 0.2).set_opacity(0.0),
                          FadeIn(tag := T(f"#{dropped.k} dropped", size=22, color=RED)
                                 .move_to(at("queue") + DOWN * 1.7))]
            new_cam = card(state["next"]).move_to(at("camera")).set_opacity(0)
            self.add(new_cam)
            anims += [state["pre"].animate.move_to(at("queue")), state["cam"].animate.move_to(at("pre")),
                      new_cam.animate.set_opacity(1)]
            self.play(*anims, run_time=0.7)
            if dropped is not None:
                self.remove(dropped)
                self.wait(0.4)
                self.play(FadeOut(tag), run_time=0.3)
            state.update(waiting=state["pre"], pre=state["cam"], cam=new_cam, next=state["next"] + 1)

        def npu_takes():
            self.play(FadeOut(state["scr"]), state["post"].animate.move_to(at("screen")),
                      state["npu"].animate.move_to(at("post")), state["waiting"].animate.move_to(at("NPU")),
                      run_time=0.7)
            state.update(scr=state["post"], post=state["npu"], npu=state["waiting"], waiting=None)

        for _ in range(2):
            arrive()
            arrive()
            npu_takes()
