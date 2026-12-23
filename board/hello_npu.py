"""The smallest program that runs our detector on the board:
    python hello_npu.py yolov8s_int8.rknn bus.jpg"""
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

model_path, image_path = sys.argv[1:]

image = cv2.imread(image_path)                                     # BGR, any size
scale = 640 / max(image.shape[:2])
small = cv2.resize(image, None, fx=scale, fy=scale)
square = np.full((640, 640, 3), 114, np.uint8)                     # pad to a square, do not squash
square[:small.shape[0], :small.shape[1]] = small
x = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)[None]                  # RGB, uint8, (1, 640, 640, 3)

npu = RKNNLite()
try:
    if npu.load_rknn(model_path) != 0:                             # 1. read the file
        sys.exit("load_rknn failed: no such file?")
    if npu.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:       # 2. prepare one NPU core for it
        sys.exit("init_runtime failed: the reason is in the FIRST line above that starts with E")
    for i in range(5):
        start = time.perf_counter()
        outputs = npu.inference(inputs=[x], data_format="nhwc")    # 3. run it
        print(f"run {i + 1}: {(time.perf_counter() - start) * 1000:.0f} ms")
    print("outputs:", [o.shape for o in outputs])
finally:
    npu.release()                                                  # 4. give the NPU back, whatever happened
