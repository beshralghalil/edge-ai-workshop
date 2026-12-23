"""A3 · Latency vs throughput, as three short loops: sequential, pipelined, and a bottleneck stage."""
from manim import *

from style import *

LANES = ["capture", "NPU", "post"]
FRAME_COLORS = [BLUE, AMBER, GREEN, "#c27cff", "#ff8fab", "#5ad1e6", "#f2e863"]
X0 = -5.0          # time 0 on screen
MS = 0.083         # screen units per millisecond
T_END = 120        # ms shown
LANE_H = 0.6
LANE_GAP = 0.25
TOP = 1.6          # y of the first lane


def schedule(stages, frames, pipelined, period=0):
    """(frame, lane, start_ms, dur_ms). Pipelined: frame f is captured at f*period at the earliest,
    and a stage starts as soon as the frame is ready and the stage is free."""
    free = [0.0] * len(stages)
    done_prev = 0.0
    out = []
    for f in range(frames):
        t = f * period if pipelined else done_prev
        for s, d in enumerate(stages):
            t = max(t, free[s])
            out.append((f, s, t, d))
            t += d
            free[s] = t
        done_prev = t
    return out


def latencies(sched):
    first, last = {}, {}
    for f, s, t, d in sched:
        first.setdefault(f, t)
        last[f] = t + d
    return [last[f] - first[f] for f in sorted(first)]


SEQ = schedule([10, 10, 10], 5, False)
PIPE = schedule([10, 10, 10], 12, True, period=10)
SLOW = schedule([10, 22, 10], 13, True, period=10)
# self-checks: latency 30 ms in both, throughput 33 vs 100 FPS, and a growing latency behind a 22 ms stage
assert latencies(SEQ)[:3] == [30, 30, 30] and latencies(PIPE)[:3] == [30, 30, 30]
assert [t for f, s, t, d in SEQ if s == 0][:3] == [0, 30, 60] and [t for f, s, t, d in PIPE if s == 0][:3] == [0, 10, 20]
assert latencies(SLOW)[:3] == [42, 54, 66]


def lane_y(i):
    return TOP - i * (LANE_H + LANE_GAP)


def chart(title):
    """Static part: title, lane labels, tracks, time axis. Index 1 + 2*i is lane i's label."""
    g = VGroup(T(title, size=28, weight="BOLD").move_to([X0, TOP + 0.85, 0], aligned_edge=LEFT))
    for i, name in enumerate(LANES):
        g.add(T(name, size=24, color=DIM).move_to([X0 - 0.3, lane_y(i), 0], aligned_edge=RIGHT))
        g.add(Line([X0, lane_y(i) - LANE_H / 2 - 0.04, 0], [X0 + T_END * MS, lane_y(i) - LANE_H / 2 - 0.04, 0],
                   color=PANEL_EDGE, stroke_width=1.5))
    ay = lane_y(len(LANES) - 1) - LANE_H / 2 - 0.45
    g.add(Line([X0, ay, 0], [X0 + T_END * MS, ay, 0], color=DIM, stroke_width=2))
    for t in range(0, T_END + 1, 20):
        g.add(Line([X0 + t * MS, ay + 0.06, 0], [X0 + t * MS, ay - 0.06, 0], color=DIM, stroke_width=2))
        g.add(T(str(t), size=18, color=DIM).move_to([X0 + t * MS, ay - 0.25, 0]))
    g.add(T("ms", size=18, color=DIM).move_to([X0 + T_END * MS + 0.55, ay - 0.25, 0]))
    return g


def run_clock(scene, sched, t, run_time=5.0):
    """Sweep a time cursor (tracker t, in ms) from 0 to T_END; each block grows while the cursor is inside it."""
    blocks = VGroup()
    for f, s, start, dur in sched:
        if start >= T_END:
            continue
        dur = min(dur, T_END - start)
        col = FRAME_COLORS[f % len(FRAME_COLORS)]

        def make(f=f, s=s, start=start, dur=dur, col=col):
            w = float(np.clip(t.get_value() - start, 0, dur)) * MS
            r = Rectangle(width=max(w - 0.03, 0.001), height=LANE_H, stroke_width=0, fill_color=col,
                          fill_opacity=0.9 if w > 0 else 0)
            r.move_to([X0 + start * MS, lane_y(s), 0], aligned_edge=LEFT)
            g = VGroup(r)
            if dur >= 6 and t.get_value() >= start + dur * 0.6:
                g.add(T(f"F{f + 1}", size=18, color=BG, weight="BOLD").move_to([X0 + (start + dur / 2) * MS, lane_y(s), 0]))
            return g

        blocks.add(always_redraw(make))
    top, bot = lane_y(0) + LANE_H / 2 + 0.1, lane_y(len(LANES) - 1) - LANE_H / 2 - 0.1
    cursor = always_redraw(lambda: Line([X0 + t.get_value() * MS, top, 0], [X0 + t.get_value() * MS, bot, 0],
                                        color=TEXT, stroke_width=2, stroke_opacity=0.7))
    scene.add(blocks, cursor)
    scene.play(t.animate.set_value(T_END), run_time=run_time, rate_func=linear)
    for b in blocks:
        b.clear_updaters()
    scene.remove(cursor)
    return blocks


def bracket(sched, f, color=AMBER):
    """Bracket under the last lane, from frame f's capture start to its post end."""
    rows = [b for b in sched if b[0] == f]
    a, b = rows[0][2], rows[-1][2] + rows[-1][3]
    y = lane_y(len(LANES) - 1) - LANE_H / 2 - 0.2
    xa, xb = X0 + a * MS, X0 + b * MS
    return VGroup(Line([xa, y, 0], [xb, y, 0], color=color, stroke_width=4),
                  Line([xa, y + 0.1, 0], [xa, y - 0.1, 0], color=color, stroke_width=4),
                  Line([xb, y + 0.1, 0], [xb, y - 0.1, 0], color=color, stroke_width=4))


def stats(latency, fps, lat_color=AMBER):
    return M(f'latency {c(latency, lat_color)}      throughput {c(fps, BLUE)}', size=30).move_to([0, -2.3, 0])


class A03aSequential(LoopScene):
    def setup_base(self):
        return [chart("One loop: a frame finishes before the next starts")]

    def body(self):
        run_clock(self, SEQ, ValueTracker(0.0))
        self.play(Create(bracket(SEQ, 1)), FadeIn(stats("30 ms", "33 FPS")), run_time=0.6)


class A03bPipelined(LoopScene):
    def setup_base(self):
        return [chart("Pipelined: every stage works on a different frame")]

    def body(self):
        run_clock(self, PIPE, ValueTracker(0.0))
        self.play(Create(bracket(PIPE, 1)), FadeIn(stats("30 ms", "100 FPS")), run_time=0.6)


class A03cBottleneck(LoopScene):
    def setup_base(self):
        return [chart("Pipelined, but the NPU needs 22 ms")]

    def body(self):
        t = ValueTracker(0.0)
        npu_start = {f: st for f, s, st, d in SLOW if s == 1}
        cap_end = {f: st + d for f, s, st, d in SLOW if s == 0}

        def queue_lbl():
            n = sum(1 for f in cap_end if cap_end[f] <= t.get_value() < npu_start[f])
            return T(f"waiting for the NPU: {n}", size=24, color=RED if n else DIM) \
                .move_to([0, -1.6, 0])

        q = always_redraw(queue_lbl)
        self.add(q)
        run_clock(self, SLOW, t)
        q.clear_updaters()
        lats = " → ".join(f"{v:.0f}" for v in latencies(SLOW)[:3]) + " ms …"
        npu_lbl = self.base[0][3]
        self.play(FadeIn(stats(lats, "45 FPS", RED)), npu_lbl.animate.set_color(RED), run_time=0.6)


# ---- A03d: the same walk on three screens ------------------------------------------------------------------
WALK_S, V = 8.0, 1.2                                    # one lap; fastest moment 1.2 m/s, as in Lecture 1
UNIT = 2.15                                             # units per metre on the screen
SCREENS = [(10, 100), (10, 1000), (2, 100)]             # FPS, latency in ms


def position(t):
    """Metres from the middle of the room. Periodic, so the clip loops without a pause."""
    return -V * WALK_S / (2 * np.pi) * np.cos(2 * np.pi * t / WALK_S)


def shown(t, fps, latency_ms):
    """The moment whose picture is on the screen at time t: the newest one that is already finished."""
    return np.floor((t - latency_ms / 1000) * fps + 1e-6) / fps


for _fps, _ms in SCREENS:                               # the promise of the right column: never further off than the reach
    assert max(abs(position(t) - position(shown(t, _fps, _ms))) for t in np.arange(0, WALK_S, 0.01)) <= V * (1 / _fps + _ms / 1000)


class A03dFpsVsLatency(Scene):
    """One person walks; three systems show them. Smooth is not the same as up to date."""
    X0, W = 0.55, 8.1
    LANES = [2.2, 0.55, -1.1, -2.75]

    def walker(self, t, y, color):
        from a00_room_monitor import FLOOR, Figure
        f = Figure(0, color).pose(swing=np.sin(2 * np.pi * position(t) / 0.55))
        return f.scale(0.58, about_point=[0, FLOOR, 0]).shift([self.X0 + UNIT * position(t), y - 0.62 - FLOOR, 0])

    def construct(self):
        clock = ValueTracker(0)
        for x, s in [(-5.95, "FPS"), (-4.65, "latency"), (5.75, "off by up to")]:
            self.add(T(s, size=20, color=DIM).move_to([x, 1.55, 0]))
        self.add(T("the room", size=24).move_to([-5.3, self.LANES[0], 0]))
        for y, screen in zip(self.LANES, [None, *SCREENS]):
            self.add(panel(self.W, 1.42).move_to([self.X0, y, 0]))
            if screen:
                fps, ms = screen
                self.add(T(str(fps), size=30, color=BLUE, weight="BOLD").move_to([-5.95, y, 0]),
                         T(f"{ms} ms" if ms < 1000 else "1 s", size=30, color=AMBER, weight="BOLD").move_to([-4.65, y, 0]),
                         T(f"{100 * V * (1 / fps + ms / 1000):.0f} cm", size=30, weight="BOLD").move_to([5.75, y, 0]))

        def moving():
            t = clock.get_value()
            real = self.X0 + UNIT * position(t)
            g = VGroup(DashedLine([real, self.LANES[0] - 0.71, 0], [real, self.LANES[-1] - 0.71, 0], color=DIM, stroke_width=2),
                       self.walker(t, self.LANES[0], TEXT))
            for y, (fps, ms) in zip(self.LANES[1:], SCREENS):
                x = self.X0 + UNIT * position(shown(t, fps, ms))
                if abs(x - real) > 0.02:
                    g.add(Line([x, y - 0.64, 0], [real, y - 0.64, 0], color=RED, stroke_width=7))
                g.add(self.walker(shown(t, fps, ms), y, BLUE))
            return g

        self.add(always_redraw(moving))
        check_layout(self, "start")
        self.play(clock.animate.set_value(WALK_S), run_time=WALK_S, rate_func=linear)


# Where the targets of Lecture 1 come from: one step (60 cm) at walking speed, shared by three parts.
STEP_CM = 60
BUDGET = [("next picture", 100, BLUE), ("our answer", 200, AMBER), ("beam off + reserve", 200, GREEN)]
assert sum(ms for _, ms, _ in BUDGET) == round(1000 * STEP_CM / 100 / V)


class A03eTimeBudget(LoopScene):
    """One step into the room is a time budget: the floor above and the clock below share one axis."""
    X, W, FLOOR_Y, BAR_Y = -5.2, 10.4, -0.35, -1.75

    def at(self, ms):
        return self.X + self.W * ms / 500

    def walker(self, ms):
        from a00_room_monitor import FLOOR, Figure
        f = Figure(0, TEXT).pose(swing=-np.cos(np.pi * ms / 500))
        return f.scale(1.15, about_point=[0, FLOOR, 0]).shift([self.at(ms), self.FLOOR_Y - FLOOR, 0])

    def setup_base(self):
        g = VGroup(Line([self.X - 0.9, self.FLOOR_Y, 0], [self.X + self.W + 0.9, self.FLOOR_Y, 0], color=PANEL_EDGE, stroke_width=5))
        for cm in range(0, STEP_CM + 1, 20):
            x = self.X + self.W * cm / STEP_CM
            g.add(Line([x, self.FLOOR_Y, 0], [x, self.FLOOR_Y - 0.12, 0], color=DIM, stroke_width=3),
                  T("door" if cm == 0 else f"{cm} cm", size=22, color=DIM).move_to([x, self.FLOOR_Y - 0.38, 0]))
        g.add(Rectangle(width=self.W, height=0.8, stroke_color=PANEL_EDGE, stroke_width=2, fill_color=PANEL, fill_opacity=1)
              .move_to([self.X, self.BAR_Y, 0], aligned_edge=LEFT))
        for ms in range(0, 501, 100):
            g.add(T(f"{ms} ms" if ms else "0", size=20, color=DIM).move_to([self.at(ms), self.BAR_Y - 0.68, 0]))
        return [g]

    def body(self):
        clock = ValueTracker(0)

        def moving():
            t, start = clock.get_value(), 0
            g = VGroup(DashedLine([self.at(t), self.FLOOR_Y - 0.62, 0], [self.at(t), self.BAR_Y + 0.4, 0], color=DIM, stroke_width=2), self.walker(t))
            for name, ms, color in BUDGET:
                if t > start + 1:
                    part = min(t - start, ms)
                    g.add(Rectangle(width=self.W * part / 500, height=0.8, stroke_width=0, fill_color=color, fill_opacity=0.9)
                          .move_to([self.at(start), self.BAR_Y, 0], aligned_edge=LEFT))
                    if part >= 0.95 * ms:
                        g.add(fit(T(name, size=24, color=BG, weight="BOLD"), max_w=self.W * ms / 500 - 0.2).move_to([self.at(start + ms / 2), self.BAR_Y, 0]),
                              T(f"{ms} ms", size=26, color=color, weight="BOLD").move_to([self.at(start + ms / 2), self.BAR_Y - 1.2, 0]))
                start += ms
            on = t < 499
            g.add(T("beam on" if on else "beam off", size=30, color=RED if on else GREEN, weight="BOLD").move_to([0, 3.0, 0]))
            return g

        live = always_redraw(moving)
        self.add(live)
        self.play(clock.animate.set_value(500), run_time=5, rate_func=linear)
        live.clear_updaters()
