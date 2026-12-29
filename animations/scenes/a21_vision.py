"""A21: three stills for day 2: one model with several heads, the loop of a tracker, and the way of the data."""
from manim import *

from style import *


def block(title, sub, width, height, edge=PANEL_EDGE, size=26):
    text = VGroup(T(title, size=size, weight="BOLD"), T(sub, size=18, color=DIM)).arrange(DOWN, buff=0.14)
    box = panel(width, height, edge=edge)
    return VGroup(box, fit(text, width - 0.3).move_to(box))


def arrow(a, b, color=DIM):
    return Arrow(a, b, buff=0.08, stroke_width=4, color=color, max_tip_length_to_length_ratio=0.18, tip_length=0.2)


class A21Heads(StillScene):
    def body(self):
        picture = block("picture", "640 × 640", 2.0, 1.5).move_to([-5.6, 0, 0])
        backbone = VGroup(*[RoundedRectangle(width=0.42, height=h, corner_radius=0.06, fill_color=BLUE, fill_opacity=0.85, stroke_width=0)
                            for h in (3.6, 3.0, 2.4, 1.9, 1.5)]).arrange(RIGHT, buff=0.13).move_to([-2.5, 0, 0])
        self.add(picture, backbone, arrow(picture.get_right(), backbone.get_left()),
                 T("backbone (shared)", size=24, weight="BOLD").next_to(backbone, UP, buff=0.3),
                 T("finds edges, clothes, bodies", size=19, color=DIM).next_to(backbone, DOWN, buff=0.3),
                 T("heads (small)", size=24, weight="BOLD").move_to([1.9, 3.2, 0]), T("answers", size=24, weight="BOLD").move_to([5.1, 3.2, 0]))
        heads = [("box", "where is somebody?", AMBER, "4 sides + score"), ("pose", "where are the joints?", GREEN, "17 points"),
                 ("role", "patient or staff?", BLUE, "2 scores"), ("camera", "is the lens covered?", RED, "1 score")]
        for i, (name, sub, color, out) in enumerate(heads):
            y = 2.1 - 1.4 * i
            head = block(name, sub, 3.0, 1.1, edge=color, size=24).move_to([1.9, y, 0])
            answer = T(out, size=22, color=color).move_to([5.1, y, 0])
            self.add(head, answer, arrow([backbone.get_right()[0], y * 0.25, 0], head.get_left()), arrow(head.get_right(), [3.95, y, 0]))


class A21TrackingLoop(StillScene):
    def body(self):
        steps = [("1  predict", "where should everybody be now?", AMBER, [-3.6, 1.7, 0]), ("2  detect", "where are people in this picture?", BLUE, [3.6, 1.7, 0]),
                 ("3  match", "which box belongs to whom?", GREEN, [3.6, -1.7, 0]), ("4  update", "new IDs, lost people, new speed", TEXT, [-3.6, -1.7, 0])]
        boxes = [block(a, b, 4.9, 1.6, edge=color, size=30).move_to(at) for a, b, color, at in steps]
        a, b, c_, d = boxes
        self.add(*boxes, arrow(a.get_right(), b.get_left()), arrow(b.get_bottom(), c_.get_top()), arrow(c_.get_left(), d.get_right()),
                 arrow(d.get_top(), a.get_bottom()), T("once for every picture", size=24, color=DIM))


class A21DataLoop(StillScene):
    """The way of the data (Lecture 13)."""
    def body(self):
        steps = [("collect", "choose pictures", BLUE), ("clean", "remove bad ones", BLUE), ("label", "draw the boxes", BLUE), ("split", "training and test", BLUE),
                 ("augment", "make variations", AMBER), ("train", "same model", GREEN), ("test", "in a new room", GREEN), ("look at mistakes", "what is missing?", RED)]
        x = [-5.2, -1.75, 1.75, 5.2]
        boxes = [block(a, b, 2.75, 1.5, edge=color, size=26).move_to([x[i] if i < 4 else x[7 - i], 1.5 if i < 4 else -1.5, 0]) for i, (a, b, color) in enumerate(steps)]
        self.add(*boxes)
        for a, b in zip(boxes[:3], boxes[1:4]):
            self.add(arrow(a.get_right(), b.get_left()))
        for a, b in zip(boxes[4:7], boxes[5:8]):
            self.add(arrow(a.get_left(), b.get_right()))
        self.add(arrow(boxes[3].get_bottom(), boxes[4].get_top()), arrow(boxes[7].get_top(), boxes[0].get_bottom()),
                 T("again and again", size=24, color=DIM))
