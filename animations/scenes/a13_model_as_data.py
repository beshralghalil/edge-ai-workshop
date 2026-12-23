"""A13 · A model as data: torch.onnx.export runs forward once and records every operation as a graph node;
the weights leave the Python objects and become tensors in the file."""
from manim import *

from style import *

COL_X = 2.0                     # graph column (right panel)
ROW0, STEP = 2.5, 0.75           # graph rows, top to bottom
NODE_W, NODE_H = 1.7, 0.44
CODE = [
    "class Tiny(nn.Module):",
    "  def __init__(self):",
    "    self.conv1 = nn.Conv2d(3, 8, 3)",
    "    self.conv2 = nn.Conv2d(8, 16, 3)",
    "",
    "  def forward(self, x):",
    "    x = silu(self.conv1(x))",
    "    return silu(self.conv2(x))",
]


def row(i):
    return ROW0 - i * STEP


def op(label, i, color=BLUE):
    box = RoundedRectangle(width=NODE_W, height=NODE_H, corner_radius=0.08, fill_color=PANEL,
                           fill_opacity=1, stroke_color=color, stroke_width=2.5)
    return VGroup(box, T(label, size=19, color=TEXT, weight="BOLD")).move_to([COL_X, row(i), 0])


def io(label, i):
    txt = T(label, size=17, color=DIM)
    box = RoundedRectangle(width=txt.width + 0.4, height=NODE_H, corner_radius=NODE_H / 2,
                           fill_color=BG, fill_opacity=1, stroke_color=DIM, stroke_width=2)
    return VGroup(box, txt).move_to([COL_X, row(i), 0])


def chip(label):
    txt = T(label, size=15, color=AMBER)
    box = RoundedRectangle(width=txt.width + 0.24, height=0.34, corner_radius=0.05, fill_color=AMBER,
                           fill_opacity=0.18, stroke_color=AMBER, stroke_width=1.5)
    return VGroup(box, txt.move_to(box))


def down(a, b):
    return Arrow(a.get_bottom(), b.get_top(), buff=0.02, stroke_width=2.5, color=DIM,
                 tip_length=0.1, max_tip_length_to_length_ratio=0.5)


def code_block():
    cw = T("M" * 20, size=17, font=MONO).width / 20         # mono advance, to keep the indentation
    lines = VGroup()
    for k, s in enumerate(CODE):
        y = 2.55 - k * 0.38
        if not s:
            lines.add(VectorizedPoint([-6.25, y, 0]))
            continue
        t = T(s.strip(), size=17, font=MONO, color=TEXT)
        lines.add(t.move_to([-6.25, y, 0], aligned_edge=LEFT).shift(RIGHT * cw * (len(s) - len(s.lstrip()))))
    return lines


def obj(name, chips, y):
    """A Python object holding its weight tensors."""
    head = T(name, size=16, font=MONO, color=DIM)
    box = panel(5.2, 1.05, color=BG).move_to([-3.75, y, 0])
    head.move_to(box.get_corner(UL) + [0.15, -0.2, 0], aligned_edge=UL)
    VGroup(*chips).arrange(RIGHT, buff=0.15).move_to(box.get_corner(DL) + [0.15, 0.25, 0], aligned_edge=DL)
    return VGroup(box, head, *chips)


class A13aPytorchToOnnx(LoopScene):
    def setup_base(self):
        self.left = panel(5.6, 6.45).move_to([-3.75, -0.225, 0])
        self.right = panel(6.4, 6.45).move_to([3.35, -0.225, 0])
        self.t_left = T("PyTorch", size=26, weight="BOLD").move_to([-3.75, 3.3, 0])
        self.t_right = T("tiny.onnx", size=26, weight="BOLD", font=MONO).move_to([3.35, 3.3, 0])
        self.code = code_block()
        fit(self.code, max_w=5.2)
        self.w = [[chip("weight 8×3×3×3"), chip("bias 8")], [chip("weight 16×8×3×3"), chip("bias 16")]]
        self.o1 = obj("self.conv1 : Conv2d", self.w[0], -1.0)
        self.o2 = obj("self.conv2 : Conv2d", self.w[1], -2.3)
        self.py = VGroup(self.left, self.code, self.o1, self.o2)
        return [self.py, self.right, self.t_left, self.t_right]

    def layer(self, line, conv_row, chips, prev):
        """One forward line: Conv (+ its weights), then SiLU as Sigmoid and Mul, with x feeding both."""
        self.play(self.hl.animate.move_to([self.hl.get_center()[0], line.get_center()[1], 0]), run_time=0.35)
        conv, sig, mul = op("Conv", conv_row), op("Sigmoid", conv_row + 1), op("Mul", conv_row + 2)
        side = VGroup(*[c.copy() for c in chips]).arrange(RIGHT, buff=0.12)
        side.next_to(conv, RIGHT, buff=0.25)
        self.play(FadeIn(conv, target_position=line.get_right(), scale=0.5), GrowArrow(down(prev, conv)),
                  *[TransformFromCopy(c, s) for c, s in zip(chips, side)], run_time=0.8)
        skip = CurvedArrow(conv.get_left() + LEFT * 0.02, mul.get_left() + LEFT * 0.02, angle=PI / 1.6,
                           color=DIM, stroke_width=2.5, tip_length=0.12)
        brace = Brace(VGroup(sig, mul), RIGHT, buff=0.15, color=DIM)
        tag = T("silu", size=17, font=MONO, color=DIM).next_to(brace, RIGHT, buff=0.12)
        self.play(FadeIn(sig, target_position=line.get_right(), scale=0.5), GrowArrow(down(conv, sig)),
                  run_time=0.45)
        self.play(FadeIn(mul, target_position=line.get_right(), scale=0.5), GrowArrow(down(sig, mul)),
                  Create(skip), FadeIn(brace), FadeIn(tag), run_time=0.6)
        return mul

    def body(self):
        export = T("torch.onnx.export(tiny, x)", size=19, font=MONO, color=AMBER).move_to([0, 3.3, 0])
        gap = Arrow([-0.85, -0.2, 0], [0.05, -0.2, 0], buff=0, color=AMBER, stroke_width=4, tip_length=0.18)
        self.play(FadeIn(export), GrowArrow(gap), run_time=0.5)
        img = io("image 1×3×64×64", 0)
        self.hl = SurroundingRectangle(self.code[6], color=AMBER, buff=0.07, corner_radius=0.05)
        self.hl.stretch_to_fit_width(5.3).move_to([-3.75, self.code[5].get_center()[1], 0])
        self.play(FadeIn(img, shift=DOWN * 0.2), Create(self.hl), run_time=0.5)
        last = self.layer(self.code[6], 1, self.w[0], img)
        last = self.layer(self.code[7], 4, self.w[1], last)
        out = io("features 1×16×16×16", 7)
        self.play(FadeIn(out, shift=DOWN * 0.2), GrowArrow(down(last, out)), run_time=0.5)
        self.play(FadeOut(self.hl), self.py.animate.set_opacity(0.18), self.t_left.animate.set_opacity(0.3),
                  self.right.animate.set_stroke(AMBER, width=3), self.t_right.animate.set_color(AMBER),
                  run_time=0.8)
