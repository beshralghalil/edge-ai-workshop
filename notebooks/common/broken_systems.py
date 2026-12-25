"""The broken systems of Lecture 14: ClearRoom systems with one fault each.

STUDENTS: this file contains the solutions. Do not open it before you have written down your diagnosis.

A working System takes a camera picture through three stations: pre -> model -> post."""
import cv2
import numpy as np

from helpers import OnnxYolo, decode, letterbox, nms, preprocess, unletterbox


class System:
    """Works. This is the reference."""
    complaint = "none"

    def __init__(self):
        self.net = OnnxYolo()

    def pre(self, picture):
        """Camera picture (BGR) -> model input, scale, padding."""
        return preprocess(picture)

    def model(self, x):
        """Model input -> nine arrays."""
        return self.net(x)

    def post(self, outputs, scale, pad, shape):
        """Nine arrays -> boxes in the camera picture, scores."""
        boxes, scores = decode(outputs, 0.25)
        keep = nms(boxes, scores)
        return unletterbox(boxes[keep], scale, pad, shape[1], shape[0]), scores[keep]

    def __call__(self, picture):
        x, scale, pad = self.pre(picture)
        return self.post(self.model(x), scale, pad, picture.shape)


class Broken1(System):
    complaint = "Since the last update it finds fewer people. No error message."

    def pre(self, picture):
        square, scale, pad = letterbox(picture)
        return square[None], scale, pad                                  # BGR: the colour swap is missing


class Broken2(System):
    complaint = "It finds everybody, but the boxes are in the wrong place. In square pictures they are right."

    def post(self, outputs, scale, pad, shape):
        return super().post(outputs, scale, (0, 0), shape)               # the padding is not taken off


class Broken3(System):
    complaint = "Our test with a single picture passes. In the room, the boxes are always a little behind the people."

    def model(self, x):
        new = self.net(x)
        old, self.waiting = getattr(self, "waiting", new), new           # always the answer to the previous picture
        return old


class Broken4(System):
    complaint = "We calibrated the model again. The scores are as good as before, but the boxes are not."

    def model(self, x):
        return [np.clip(o, -2.5, 2.5) if o.shape[1] == 64 else o for o in super().model(x)]    # range far too small


class Broken5(System):
    complaint = "The boxes are right, but the program is several times slower than the benchmark of the model."

    def model(self, x):
        for _ in range(3):
            self.net = OnnxYolo()                                        # loads the file again for every picture
        return self.net(x)


class Broken6(System):
    complaint = "Perfect in the office. In the treatment room it misses the people at the far end."

    def pre(self, picture):
        x, scale, pad = super().pre(picture)
        tiny = cv2.resize(x[0], (160, 160))                              # somebody shrinks twice
        return cv2.resize(tiny, (640, 640))[None], scale, pad


BROKEN = {1: Broken1, 2: Broken2, 3: Broken3, 4: Broken4, 5: Broken5, 6: Broken6}


def broken_system(number):
    """broken_system(1) ... broken_system(6) have one fault each. broken_system(0) has none: it is the reference."""
    system = BROKEN.get(number, System)()
    print(f"System {number}, complaint: {system.complaint}")
    return system
