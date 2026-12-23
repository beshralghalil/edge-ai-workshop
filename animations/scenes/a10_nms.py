"""A10 · Non-maximum suppression: a short loop (keep the best, delete look-alikes) and a still of the crowd case."""
from manim import *

from style import *

IOU_THR = 0.45

# candidate boxes in screen units (x1, y1, x2, y2), y up, with their scores
CANDS = {
    "A1": ((-5.05, -1.6, -3.55, 2.0), 0.91), "A2": ((-5.2, -1.5, -3.6, 2.1), 0.84),
    "A3": ((-4.95, -1.8, -3.4, 1.8), 0.77), "A4": ((-5.3, -1.2, -3.7, 2.2), 0.62),
    "A5": ((-4.9, -1.4, -3.3, 2.3), 0.48), "A6": ((-5.0, -0.6, -3.6, 2.0), 0.35),
    "B1": ((-2.5, -1.5, -1.3, 1.3), 0.88), "B2": ((-2.6, -1.4, -1.35, 1.45), 0.73),
    "B3": ((-2.45, -1.65, -1.2, 1.2), 0.66), "B4": ((-2.7, -1.3, -1.4, 1.3), 0.41),
    "B5": ((-2.55, -1.5, -1.25, 1.5), 0.30),
}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)


def nms(cands, thr):
    order = sorted(cands, key=lambda k: -cands[k][1])
    keep, gone = [], set()
    for k in order:
        if k in gone:
            continue
        keep.append(k)
        gone |= {o for o in order if o not in gone and o != k and iou(cands[k][0], cands[o][0]) > thr}
    return keep


# self-check: every look-alike overlaps its best box by more than the threshold, the two people not at all
assert nms(CANDS, IOU_THR) == ["A1", "B1"]
assert all(iou(CANDS["A1"][0], CANDS[k][0]) > IOU_THR for k in CANDS if k[0] == "A" and k != "A1")
assert all(iou(CANDS["B1"][0], CANDS[k][0]) > IOU_THR for k in CANDS if k[0] == "B" and k != "B1")

CROWD = {"P1": ((-5.0, -1.6, -3.4, 2.0), 0.90), "P2": ((-4.6, -1.7, -3.0, 1.9), 0.80)}
CROWD_IOU = iou(CROWD["P1"][0], CROWD["P2"][0])
assert 0.45 < CROWD_IOU < 0.6


def box(r, color=TEXT, width=2, opacity=0.8):
    x1, y1, x2, y2 = r
    return Rectangle(width=x2 - x1, height=y2 - y1, stroke_color=color, stroke_width=width,
                     stroke_opacity=opacity).move_to([(x1 + x2) / 2, (y1 + y2) / 2, 0])


def person(r, color):
    x1, y1, x2, y2 = r
    w = (x2 - x1) * 0.62
    head = Circle(radius=w * 0.33, fill_color=color, fill_opacity=1, stroke_width=0) \
        .move_to([(x1 + x2) / 2, y2 - w * 0.4, 0])
    body = RoundedRectangle(width=w, height=(y2 - y1) - w * 0.9, corner_radius=0.15, fill_color=color,
                            fill_opacity=1, stroke_width=0).move_to([(x1 + x2) / 2, y1 + ((y2 - y1) - w * 0.9) / 2 + 0.05, 0])
    return VGroup(head, body)


def inter_rect(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return Rectangle(width=x2 - x1, height=y2 - y1, stroke_width=0, fill_color=RED, fill_opacity=0.35) \
        .move_to([(x1 + x2) / 2, (y1 + y2) / 2, 0])


class A10aNms(LoopScene):
    def setup_base(self):
        self.boxes = {k: box(r) for k, (r, s) in CANDS.items()}
        scene_bg = panel(6.3, 5.3).move_to([-3.45, 0.35, 0])
        people = VGroup(person((-5.0, -1.55, -3.6, 1.95), "#d9a066"), person((-2.45, -1.45, -1.35, 1.25), "#9db4d0"))
        return [scene_bg, people, *self.boxes.values()]

    def body(self):
        boxes = self.boxes
        order = sorted(CANDS, key=lambda k: -CANDS[k][1])
        head = T("sorted by score", size=22, color=DIM).move_to([0.5, 2.75, 0], aligned_edge=LEFT)
        rows = {k: T(f"{k}  {CANDS[k][1]:.2f}", size=22, font=MONO).move_to([0.5, 2.3 - i * 0.42, 0], aligned_edge=LEFT)
                for i, k in enumerate(order)}
        self.play(FadeIn(head), LaggedStart(*[FadeIn(rows[k], shift=LEFT * 0.2) for k in order], lag_ratio=0.05),
                  run_time=0.9)
        status = {}

        def set_status(k, text, color):
            s = T(text, size=20, color=color).move_to([2.6, rows[k].get_center()[1], 0], aligned_edge=LEFT)
            old = status.get(k)
            status[k] = s
            return [FadeIn(s)] + ([FadeOut(old)] if old else [])

        def keep(k):
            boxes[k].set_z_index(2)
            return [boxes[k].animate.set_stroke(AMBER, width=5, opacity=1), rows[k].animate.set_color(AMBER),
                    *set_status(k, "keep", AMBER)]

        def compare(best, k):
            v = iou(CANDS[best][0], CANDS[k][0])
            if v > IOU_THR:
                return True, [boxes[k].animate.set_stroke(RED, opacity=1), rows[k].animate.set_color(DIM),
                              *set_status(k, f"IoU {v:.2f} → delete", RED)]
            return False, [*set_status(k, f"IoU {v:.2f} → stays", GREEN)]

        def sweep(best, ks):
            anims, dead = [], []
            for k in ks:
                d, a = compare(best, k)
                anims += a
                dead += [k] if d else []
            self.play(*anims, run_time=0.7)
            self.wait(0.3)
            self.play(*[FadeOut(boxes[k]) for k in dead], run_time=0.4)

        self.play(*keep("A1"), run_time=0.5)
        # one comparison in detail: the overlap area
        hi = inter_rect(CANDS["A1"][0], CANDS["A2"][0])
        self.play(boxes["A2"].animate.set_stroke(BLUE, width=4, opacity=1), FadeIn(hi), run_time=0.5)
        self.play(*compare("A1", "A2")[1], run_time=0.5)
        self.wait(0.5)
        self.play(FadeOut(hi), FadeOut(boxes["A2"]), run_time=0.3)
        sweep("A1", [k for k in order if k not in ("A1", "A2")])
        self.play(*keep("B1"), run_time=0.5)
        sweep("B1", [k for k in order if k[0] == "B" and k != "B1"])
        tags = VGroup(*[T(f"person {CANDS[k][1]:.2f}", size=20, color=BG, weight="BOLD")
                        .next_to(boxes[k], UP, buff=0.0).align_to(boxes[k], LEFT) for k in ("A1", "B1")])
        tag_bg = VGroup(*[BackgroundRectangle(t, color=AMBER, fill_opacity=1, buff=0.05) for t in tags])
        self.play(FadeIn(tag_bg), FadeIn(tags), run_time=0.5)
        for k in ("A1", "B1"):       # z_index is not part of save_state: reset so the loop's last frame = first
            boxes[k].set_z_index(0)


class A10Crowd(StillScene):
    def body(self):
        scene_bg = panel(6.3, 5.3).move_to([-3.45, 0.35, 0])
        crowd = VGroup(person((-4.95, -1.55, -3.55, 1.95), "#d9a066"), person((-4.45, -1.65, -3.15, 1.85), "#9db4d0"))
        p1 = box(CROWD["P1"][0], AMBER, 5, 1)
        p2 = DashedVMobject(box(CROWD["P2"][0], RED, 4, 1), num_dashes=40)
        hi = inter_rect(CROWD["P1"][0], CROWD["P2"][0])
        note = VGroup(
            T("two people, really overlapping", size=28, weight="BOLD"),
            M(f'IoU {c(f"{CROWD_IOU:.2f}", RED)} > {IOU_THR}  →  {c("one person deleted", RED)}', size=26),
            M(f'threshold {c("0.6", GREEN)}  →  {c("both kept", GREEN)}', size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        fit(note, max_w=6.0).move_to([0.5, 0.6, 0], aligned_edge=LEFT)
        self.add(scene_bg, hi, crowd, p1, p2, note)
