"""A0 · The project: a person monitor for a radiation-therapy room (side view), and the system behind it.

The room pieces (room, Figure, walk, screen_texts) are reused by the progress-check clips."""
import json
from pathlib import Path

from manim import *

from style import *

CONCRETE = "#2b3640"
FLOOR, CEIL = -2.7, 2.7
ROOM_X = (-6.8, 0.9)                         # inner walls of the treatment room
DOOR_TOP = -0.3                              # door in the shielding wall (x 0.9 .. 1.5)
CAMS = [((-5.6, CEIL - 0.2), -55), ((0.5, CEIL - 0.2), -120)]   # ceiling cameras: position, view direction (deg)
FOV, REACH = 70, 8.0
STAFF_HOME, STAFF_WORK, STAFF_BACK = 2.3, -1.6, 0.2   # x: control room, beside the couch, just past the door
OPERATOR_X = 3.4
SCREEN = np.array([5.1, 0.3, 0])
BUTTON = np.array([4.08, -1.14, 0])
SEEN_IN, SEEN_OUT = ROOM_X[1] - 0.3, ROOM_X[1] + 0.25   # where the system has noticed someone entering / leaving


def in_room(x):
    return ROOM_X[0] < x < ROOM_X[1]


def sees(cam, x):
    """Does this camera see the body of a person standing at x?"""
    (cx, cy), d = cam
    v = np.array([x - cx, FLOOR + 1.0 - cy])
    if not in_room(x) or np.linalg.norm(v) > REACH:
        return False
    ang = np.degrees(np.arctan2(v[1], v[0]))
    return abs((ang - d + 180) % 360 - 180) <= FOV / 2


assert not any(sees(cm, STAFF_HOME) for cm in CAMS) and all(sees(cm, STAFF_WORK) for cm in CAMS)
assert all(any(sees(cm, x) for cm in CAMS) for x in np.linspace(STAFF_WORK, ROOM_X[1] - 0.01, 50))  # no blind spot


class Figure(VGroup):
    """A side-view person with feet on the floor at x. swing in -1..1 moves the legs; reach lifts the arm."""

    def __init__(self, x, color=TEXT):
        super().__init__()
        self.x, self.color_ = x, color
        self.pose()

    def pose(self, swing=0.0, reach=False):
        x, col, f = self.x, self.color_, FLOOR
        hip, sh = np.array([x, f + 0.85, 0]), np.array([x, f + 1.42, 0])

        def limb(o, a, ln, w):
            return Line(o, o + ln * np.array([np.sin(a), -np.cos(a), 0]), color=col, stroke_width=w) \
                .set_cap_style(CapStyleType.ROUND)

        a = 0.5 * swing
        parts = [limb(hip, a, 0.85, 14), limb(hip, -a, 0.85, 14),
                 RoundedRectangle(width=0.42, height=0.8, corner_radius=0.19, fill_color=col, fill_opacity=1,
                                  stroke_width=0).move_to([x, f + 1.17, 0]),
                 limb(sh, 1.75 if reach else -0.8 * a, 0.62, 11),
                 Circle(radius=0.2, fill_color=col, fill_opacity=1, stroke_width=0).move_to([x, f + 1.8, 0])]
        if self.submobjects:     # change the parts in place: play() keeps drawing the parts it saw at its start
            for old, new in zip(self.submobjects, parts):
                old.become(new)
        else:
            self.add(*parts)
        return self


def walk(fig, x1, split=None, speed=2.4):
    """Walk at constant speed from the current x to x1; the stride starts and ends with the feet together.
    With split=x, returns two animations (until the person passes x, and the rest) to play one after the other."""
    x0, dist = fig.x, abs(x1 - fig.x)

    def part(g0, g1):
        def update(m, a):
            g = g0 + (g1 - g0) * a
            m.x = x0 + (x1 - x0) * g
            m.pose(swing=min(1, 6 * g, 6 * (1 - g)) * np.sin(2 * np.pi * dist * g / 0.9))
        return UpdateFromAlphaFunc(fig, update, run_time=dist * (g1 - g0) / speed, rate_func=linear)

    if split is None:
        return part(0, 1)
    k = (split - x0) / (x1 - x0)
    return part(0, k), part(k, 1)


def slab(xa, ya, xb, yb, color=CONCRETE):
    return Rectangle(width=xb - xa, height=yb - ya, fill_color=color, fill_opacity=1, stroke_width=0) \
        .move_to([(xa + xb) / 2, (ya + yb) / 2, 0])


def cone(cam, color=GREEN):
    """The camera's field of view, cut off by the walls, floor and ceiling."""
    (cx, cy), d = cam
    sector = Sector(radius=REACH, angle=FOV * DEGREES, start_angle=(d - FOV / 2) * DEGREES, arc_center=[cx, cy, 0])
    inside = slab(ROOM_X[0], FLOOR, ROOM_X[1], CEIL)
    cn = Intersection(sector, inside, fill_color=color, fill_opacity=0.14, stroke_width=0)
    cn.free = True
    return cn


def camera_icon(cam):
    (cx, cy), d = cam
    body = RoundedRectangle(width=0.46, height=0.24, corner_radius=0.06, fill_color="#0b0f13", fill_opacity=1,
                            stroke_color=DIM, stroke_width=2).move_to([cx, cy, 0])
    return VGroup(Line([cx, CEIL, 0], [cx, cy, 0], color=DIM, stroke_width=3), body,
                  Dot([cx, cy, 0] + 0.12 * np.array([np.cos(d * DEGREES), np.sin(d * DEGREES), 0]),
                      radius=0.05, color=AMBER))


def room():
    """Everything that does not move: bunker, linac, couch, patient, control-room desk and screen."""
    shell = VGroup(slab(-7.2, FLOOR - 0.18, 7.2, FLOOR, "#222c35"), slab(-7.2, CEIL, 1.5, CEIL + 0.4),
                   slab(-7.2, FLOOR, ROOM_X[0], CEIL), slab(ROOM_X[1], DOOR_TOP, 1.5, CEIL))
    linac = VGroup(
        RoundedRectangle(width=1.4, height=CEIL - 1.2 - FLOOR, corner_radius=0.12)
        .move_to([-5.9, (FLOOR + CEIL - 1.2) / 2, 0]),
        RoundedRectangle(width=3.0, height=0.65, corner_radius=0.12).move_to([-3.75, 1.17, 0]),
        Polygon([-3.15, 0.85, 0], [-2.25, 0.85, 0], [-2.45, 0.35, 0], [-2.95, 0.35, 0]),
    ).set_fill(PANEL, 1).set_stroke(DIM, 2)
    linac_lbl = T("linac", size=18, color=DIM).move_to([-4.0, 1.17, 0])
    couch = VGroup(slab(-1.6, FLOOR, -1.0, -1.1, "#3a4652"), slab(-4.7, -1.1, -0.4, -0.9, "#3a4652"))
    patient = VGroup(RoundedRectangle(width=3.0, height=0.42, corner_radius=0.2).move_to([-2.55, -0.69, 0]),
                     Circle(radius=0.22).move_to([-4.3, -0.67, 0])).set_fill(BLUE, 0.95).set_stroke(width=0)
    desk = VGroup(slab(3.75, -1.32, 6.6, -1.2, PANEL_EDGE), slab(6.3, FLOOR, 6.45, -1.32, PANEL_EDGE),
                  slab(SCREEN[0] - 0.1, -1.2, SCREEN[0] + 0.1, SCREEN[1] - 1.0, PANEL_EDGE))
    screen = RoundedRectangle(width=2.9, height=2.0, corner_radius=0.12, fill_color="#0b0f13", fill_opacity=1,
                              stroke_color=PANEL_EDGE, stroke_width=3).move_to(SCREEN)
    button = RoundedRectangle(width=0.26, height=0.1, corner_radius=0.03, fill_color=DIM, fill_opacity=1,
                              stroke_width=0).move_to(BUTTON)
    lamp = RoundedRectangle(width=0.4, height=0.2, corner_radius=0.05, fill_color="#3a3020", fill_opacity=1,
                            stroke_color=DIM, stroke_width=1.5).move_to([1.2, DOOR_TOP + 0.35, 0])
    labels = VGroup(T("treatment room", size=20, color=DIM).move_to([-3.0, FLOOR - 0.5, 0]),
                    T("control room", size=20, color=DIM).move_to([4.2, FLOOR - 0.5, 0]))
    g = VGroup(shell, linac, linac_lbl, couch, patient, desk, screen, button, lamp, labels)
    g.linac, g.screen, g.button, g.lamp = linac, screen, button, lamp
    g.free = True                      # the bunker runs off the frame on purpose
    return g


def beam_on(rm):
    glow = rm.linac[2].copy().set_fill(AMBER, 0.8).set_stroke(AMBER, 3)
    beam = Polygon([-2.95, 0.35, 0], [-2.45, 0.35, 0], [-2.15, -0.48, 0], [-3.25, -0.48, 0],
                   fill_color=AMBER, fill_opacity=0.3, stroke_width=0)
    return VGroup(glow, beam, rm.lamp.copy().set_fill(AMBER, 1).set_stroke(AMBER, 2))


def screen_texts(state, sub, beam, beam_color, banner_color):
    banner = VGroup(RoundedRectangle(width=2.6, height=0.62, corner_radius=0.08, fill_color=banner_color,
                                     fill_opacity=0.95, stroke_width=0),
                    T(state, size=21, color=BG, weight="BOLD"))
    banner[1].move_to(banner[0])
    banner.move_to(SCREEN + UP * 0.55)
    return VGroup(banner, fit(T(sub, size=16, color=TEXT), 2.6).move_to(SCREEN + DOWN * 0.05),
                  M(f'beam: {c(beam, beam_color)}', size=18).move_to(SCREEN + DOWN * 0.6))


def alarm():
    """Sound waves above the screen."""
    o = SCREEN + UP * 1.12
    return VGroup(Dot(o, radius=0.07, color=RED),
                  *[Arc(radius=r, start_angle=40 * DEGREES, angle=100 * DEGREES, arc_center=o, color=RED,
                        stroke_width=5) for r in (0.3, 0.55, 0.8)])


class RoomScene(LoopScene):
    """The side-view room with live cameras: each cone turns red while a person stands in it."""

    def setup_base(self):
        self.rm = room()
        self.cones = [cone(cm) for cm in CAMS]
        self.staff = Figure(STAFF_HOME, TEXT)
        self.operator = Figure(OPERATOR_X, DIM)
        self.status = screen_texts(*self.first_status())
        return [*self.cones, self.rm, *[camera_icon(cm) for cm in CAMS], self.operator, self.status, self.staff]

    def first_status(self):
        return "ROOM CLEAR", "patient only", "ready", GREEN, GREEN

    def watch(self, people):
        for k, cn in enumerate(self.cones):
            cn.add_updater(lambda m, k=k: m.set_fill(
                RED if any(sees(CAMS[k], p.x) for p in people) else GREEN, opacity=0.14))

    def unwatch(self):
        for cn in self.cones:
            cn.clear_updaters()

    def sound_alarm(self, blinks=2):
        ring = alarm()
        self.play(FadeIn(ring), self.rm.screen.animate.set_stroke(RED, 6), run_time=0.2)
        for o in (0.15, 1) * blinks:
            self.play(*[a.animate.set_stroke(opacity=o) for a in ring[1:]], ring[0].animate.set_fill(opacity=o),
                      run_time=0.25)

    def set_status(self, *args, run_time=0.25):
        old, self.status = self.status, screen_texts(*args)
        return AnimationGroup(FadeOut(old), FadeIn(self.status), run_time=run_time)


class A00RoomMonitor(RoomScene):
    HOLD_END = 1.5

    def body(self):
        s, rm = self.staff, self.rm
        self.watch([s])
        # 1. a staff member goes in to position the patient
        w1, w2 = walk(s, STAFF_WORK, split=SEEN_IN)
        self.play(w1)
        self.play(w2, self.set_status("NOT CLEAR", "1 person in the room", "locked", RED, RED))
        self.wait(1.0)
        # 2. they leave; the system waits until the room has stayed empty for a moment
        w1, w2 = walk(s, STAFF_HOME, split=SEEN_OUT)
        self.play(w1)
        self.play(w2, self.set_status("CONFIRMING", "room empty for 2 s ...", "locked", RED, AMBER))
        bar_bg = Rectangle(width=2.2, height=0.1, fill_color=PANEL_EDGE, fill_opacity=1, stroke_width=0) \
            .move_to(SCREEN + DOWN * 0.32)
        bar = bar_bg.copy().set_fill(AMBER).stretch(0.01, 0, about_edge=LEFT)
        self.add(bar_bg, bar)
        self.play(bar.animate.stretch(100, 0, about_edge=LEFT), run_time=1.2, rate_func=linear)
        self.play(FadeOut(bar_bg), FadeOut(bar),
                  self.set_status("ROOM CLEAR", "patient only", "ready", GREEN, GREEN), run_time=0.3)
        self.wait(0.3)
        # 3. the operator starts the irradiation
        reach = self.operator.copy().pose(reach=True)
        rest = self.operator.copy()
        self.play(Transform(self.operator, reach), rm.button.animate.set_fill(GREEN), run_time=0.35)
        on = beam_on(rm)
        self.play(Transform(self.operator, rest), FadeIn(on),
                  self.set_status("ROOM CLEAR", "irradiation running", "ON", AMBER, GREEN), run_time=0.4)
        self.wait(1.0)
        # 4. someone walks in during the irradiation: the interlock stops the beam at once
        w1, w2 = walk(s, STAFF_BACK, split=SEEN_IN)
        self.play(w1)
        self.play(w2, FadeOut(on, run_time=0.25), rm.button.animate(run_time=0.25).set_fill(DIM),
                  self.set_status("NOT CLEAR", "person entered", "STOPPED", RED, RED))
        self.sound_alarm()
        self.unwatch()


# ---------------------------------------------------------------- progress checks (one clip per milestone)
MS = json.loads((Path(__file__).resolve().parents[2] / "media/milestones.json").read_text())
WALK = MS["requirements"]["walking_speed_m_s"]        # scene units are metres, so this is also units per second


def delay_s(m):
    """Worst case from a person entering to the beam stopping: wait for the next frame, then process it."""
    return 1 / m["fps"] + m["latency_ms"] / 1000


def meets(m):
    r = MS["requirements"]
    return m["fps"] >= r["min_fps"] and m["latency_ms"] <= r["max_latency_ms"]


class ProgressScene(RoomScene):
    """The beam is on and someone walks in. How far do they get before our system, as it is at this
    milestone, stops the beam? The track at the top shows every milestone so far."""
    IDX = 0
    HOLD_END = 2.0
    Y = 2.95                                    # height of the milestone track (above the alarm waves)

    def setup_base(self):
        self.m = MS["milestones"][self.IDX]
        base = super().setup_base()
        self.beam = beam_on(self.rm)
        xs = np.linspace(1.75, 6.3, len(MS["milestones"]))    # just right of the wall, clear of the edge
        track = VGroup(Line([xs[0], self.Y, 0], [xs[-1], self.Y, 0], color=PANEL_EDGE, stroke_width=3))
        for i, (mi, x) in enumerate(zip(MS["milestones"], xs)):
            p = [x, self.Y, 0]
            dot = Dot(p, radius=0.09, color=GREEN if meets(mi) else RED) if i < self.IDX else \
                Circle(radius=0.09, color=AMBER if i == self.IDX else DIM, stroke_width=2).move_to(p)
            track.add(dot, T(mi["short"], size=13, color=TEXT if i == self.IDX else DIM).move_to([x, self.Y - 0.36, 0]))
        self.here = Circle(radius=0.18, color=AMBER, stroke_width=3).move_to([xs[self.IDX], self.Y, 0])
        legend = M(f'{c("●", GREEN)} ≥ {MS["requirements"]["min_fps"]} FPS and '
                   f'≤ {MS["requirements"]["max_latency_ms"]} ms', size=13, color=DIM).move_to([(xs[0] + xs[-1]) / 2, self.Y + 0.42, 0])
        return [*base, self.beam, track, self.here, legend]

    def first_status(self):
        return "ROOM CLEAR", self.numbers(), "ON", AMBER, GREEN

    def numbers(self):
        m = self.m
        return f'{m["fps"]:.1f} FPS · {m["latency_ms"]:.0f} ms'

    def body(self):
        s, m = self.staff, self.m
        self.watch([s])
        x_stop = ROOM_X[1] - WALK * delay_s(m)                  # where the person is when the beam stops
        w1, w2 = walk(s, x_stop - WALK * 0.3, split=x_stop, speed=WALK)   # the alarm stops them 0.3 s later
        self.play(w1)
        mark = VGroup(Line([x_stop, FLOOR + 0.08, 0], [ROOM_X[1], FLOOR + 0.08, 0], color=RED, stroke_width=6),
                      *[Line([x, FLOOR - 0.05, 0], [x, FLOOR + 0.22, 0], color=RED, stroke_width=4)
                        for x in (x_stop, ROOM_X[1])])
        dist = T(f"{100 * (ROOM_X[1] - x_stop):.0f} cm", size=22, color=RED, weight="BOLD") \
            .move_to([(x_stop + ROOM_X[1]) / 2, FLOOR - 0.5, 0])
        self.play(w2, FadeOut(self.beam, run_time=0.25), FadeIn(mark, run_time=0.25), FadeIn(dist, run_time=0.25),
                  self.set_status("NOT CLEAR", self.numbers(), "STOPPED", RED, RED))
        dot = Dot(self.here.get_center(), radius=0.09, color=GREEN if meets(m) else RED)
        self.play(FadeIn(dot, scale=2), run_time=0.3)
        self.sound_alarm(blinks=1)
        self.unwatch()


for _i, _m in enumerate(MS["milestones"]):
    globals()[f"A00Progress{_i + 1}"] = type(f"A00Progress{_i + 1}", (ProgressScene,), {"IDX": _i})


def block(text, sub, color, w=2.6, h=1.1):
    g = VGroup(RoundedRectangle(width=w, height=h, corner_radius=0.12, fill_color=PANEL, fill_opacity=1,
                                stroke_color=color, stroke_width=3),
               VGroup(T(text, size=22, weight="BOLD"), T(sub, size=16, color=DIM)).arrange(DOWN, buff=0.08))
    g[1].move_to(g[0])
    return g


class A00SystemChain(StillScene):
    """From light in the room to the beam-enable signal: the chain we build in this workshop."""

    def body(self):
        cams = VGroup(*[block(f"camera {i + 1}", "ceiling", BLUE, w=2.1, h=0.85) for i in range(2)]) \
            .arrange(DOWN, buff=0.3).move_to([-5.3, 0.2, 0])
        board = RoundedRectangle(width=6.3, height=3.6, corner_radius=0.2, stroke_color=AMBER, stroke_width=3,
                                 fill_opacity=0).move_to([-0.15, 0.2, 0])
        board_lbl = T("sensor board: RK3588 (CPU + NPU)", size=20, color=AMBER).next_to(board, UP, buff=0.12)
        steps = VGroup(block("pre", "resize", DIM, 1.35, 1.0), block("NPU", "YOLOv8s", AMBER, 1.35, 1.0),
                       block("post", "boxes", DIM, 1.35, 1.0), block("rule", "zone", GREEN, 1.35, 1.0)) \
            .arrange(RIGHT, buff=0.18).move_to(board).shift(DOWN * 0.1)
        outs = VGroup(block("interlock", "beam enable", RED, 2.6, 1.0), block("console", "clear / not clear", GREEN, 2.6, 1.0)) \
            .arrange(DOWN, buff=0.5).move_to([5.25, 0.2, 0])
        arrows = VGroup(*[Arrow(c.get_right(), board.get_left() + UP * (0.45 - 0.9 * i), buff=0.1, color=DIM,
                                stroke_width=3, tip_length=0.15) for i, c in enumerate(cams)])
        arrows.add(*[Arrow(steps[i].get_right(), steps[i + 1].get_left(), buff=0.03, color=DIM, stroke_width=3,
                           tip_length=0.12, max_tip_length_to_length_ratio=0.5) for i in range(3)])
        arrows.add(*[Arrow(board.get_right(), o.get_left(), buff=0.1, color=DIM, stroke_width=3, tip_length=0.15)
                     for o in outs])
        note = T("everything stays inside the room: no video leaves the sensor", size=18, color=DIM) \
            .move_to([0, -2.6, 0])
        self.add(cams, board, board_lbl, steps, outs, arrows, note)
