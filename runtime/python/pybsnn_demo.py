#!/usr/bin/env python3
"""YOLOv13 detection demo on BST NX-7100-D032-M (BSNN runtime via ctypes).

The compiled packages are the raw-head export; NMS runs here on CPU:

  output0 [1, 84, 8400]  rows 0..3 = box(cx,cy,w,h), rows 4..83 = 80 class
  scores (v10 ceiling-free decode already folded into the graph)

Usage (on the board):
    python3 pybsnn_demo.py -i bus.jpg -m /path/to/yolov13n
    python3 pybsnn_demo.py -i bus.jpg -m /path/to/yolov13n --loop 100
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsnn_runtime import (BSNNModel, BSNN_TENSOR_FP16, BSNN_TENSOR_FP32,
                          BSNN_TENSOR_NCHW, BSNN_TENSOR_NHWC)

IMG_W = IMG_H = 640
NUM_CLASSES = 80
YOLO13_ANCHORS = 8400
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "coco_names.txt")) as f:
    COCO_NAMES = [line.strip() for line in f if line.strip()]


def class_color(cid):
    rng = np.random.RandomState(cid * 37 + 7)
    return tuple(int(c) for c in rng.randint(60, 255, 3))


def nms(boxes, scores, iou_thr):
    """boxes: [N, 4] x1y1x2y2. returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


# ------------------------------- runtime -----------------------------------
class Yolov13Demo(object):
    def __init__(self, model_path, conf=CONF_THRESHOLD, iou=NMS_THRESHOLD):
        self.model = BSNNModel(model_path)
        self.conf = conf
        self.iou = iou
        self.img_size = self._detect_size()
        for a in self.model.in_attrs:
            print(f"[yolov13] input  {a}")
        for a in self.model.out_attrs:
            print(f"[yolov13] output {a}")

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def _detect_size(self):
        dims = self.model.in_attrs[0].dims
        hw = [d for d in dims if d not in (1, 3)]
        return hw[0] if hw else IMG_W

    # input construction from the runtime attr (FP16 NCHW for FP16 compile)
    def preprocess(self, img_bgr):
        sz = self.img_size
        ih, iw = img_bgr.shape[:2]
        r = min(sz / ih, sz / iw)
        nh, nw = int(round(ih * r)), int(round(iw * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        top, left = (sz - nh) // 2, (sz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = rgb.transpose(2, 0, 1)[None]  # [1,3,S,S]
        return (nchw.astype(np.float16).tobytes(), r, left, top)

    def outputs_as_float(self, outs):
        """Convert FP16/FP32 raw bytes into float arrays.

        Reshapes use the element count plus the known graph layout, not the
        reported dims order (runtimes differ on dim permutation; the memory
        layout is channels-first [1, 84, 8400] everywhere).
        """
        arrs = []
        for i, o in enumerate(outs):
            attr = self.model.out_attrs[i]
            dt = np.float16 if attr.dtype == BSNN_TENSOR_FP16 else np.float32
            arr = np.frombuffer(o, dtype=dt).astype(np.float32)
            dims = list(attr.dims)
            if YOLO13_ANCHORS in dims:
                j = dims.index(YOLO13_ANCHORS)
                chans = dims[j - 1] if j > 0 else NUM_CLASSES + 4
                arrs.append(arr.reshape(1, chans, YOLO13_ANCHORS))
            else:
                arrs.append(arr.reshape(dims))
        return arrs

    def run(self, image_path, loop=1):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)
        data, gain, pad_x, pad_y = self.preprocess(img)

        t0 = time.perf_counter()
        outs = self.model.inference([data])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        print(f"-> bsnn model inference time : {infer_ms:.3f} ms "
              f"({1000.0 / infer_ms:.2f} FPS)")

        arrs = self.outputs_as_float(outs)
        ih, iw = img.shape[:2]
        objs = self._det(arrs[0], gain, pad_x, pad_y, iw, ih)
        self._draw(img, objs)
        for o in objs:
            print(f"  - {COCO_NAMES[o['class_id']]} {o['score']:.3f} "
                  f"box={[int(v) for v in o['box']]}")
        return img

    # ------------------------------ det ------------------------------------
    def _det(self, out, gain, pad_x, pad_y, iw, ih):
        # raw attr dims [1, 84, 8400] (channels-first): transpose -> [8400, 84]
        # anchor rows = 4 box(cx,cy,w,h) + 80 class scores.
        pred = out.reshape(NUM_CLASSES + 4, -1).T
        scores = pred[:, 4:]
        cls_ids = scores.argmax(1)
        confs = scores.max(1)
        m = confs >= self.conf
        pred, cls_ids, confs = pred[m], cls_ids[m], confs[m]

        boxes = np.empty((len(pred), 4), dtype=np.float32)
        if len(pred):
            cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes[:, 0] = (cx - w / 2 - pad_x) / gain
            boxes[:, 1] = (cy - h / 2 - pad_y) / gain
            boxes[:, 2] = (cx + w / 2 - pad_x) / gain
            boxes[:, 3] = (cy + h / 2 - pad_y) / gain
            boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, iw - 1)
            boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, ih - 1)
        keep = nms(boxes, confs, self.iou)
        objs = [{"class_id": int(cls_ids[i]), "score": float(confs[i]),
                 "box": boxes[i]} for i in keep]
        objs.sort(key=lambda o: -o["score"])
        return objs

    # ------------------------------ drawing --------------------------------
    @staticmethod
    def _draw(img, objs):
        for o in objs:
            c = class_color(o["class_id"])
            x1, y1, x2, y2 = [int(v) for v in o["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, f"{COCO_NAMES[o['class_id']]} {o['score']:.2f}",
                        (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)


def resolve_default_model():
    cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "../../model/a2000l/yolov13n"))
    return cand if os.path.isdir(cand) else "./yolov13n"


def main():
    ap = argparse.ArgumentParser(description="YOLOv13 A2000 python demo")
    ap.add_argument("-i", "--image", default=None, help="default: ../../test_data/bus.jpg")
    ap.add_argument("-m", "--model", default=None, help="default: the yolov13n package")
    ap.add_argument("-o", "--output", default="./pybsnn_result.jpg")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    ap.add_argument("--iou", type=float, default=NMS_THRESHOLD)
    ap.add_argument("--loop", type=int, default=1,
                    help="inference repetitions for timing")
    args = ap.parse_args()

    if args.image is None:
        cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "../../test_data/bus.jpg"))
        args.image = cand if os.path.isfile(cand) else "./bus.jpg"
    if args.model is None:
        args.model = resolve_default_model()
    print(f"[Info] model: {args.model}")

    demo = Yolov13Demo(args.model, args.conf, args.iou)
    try:
        for _ in range(max(1, args.loop)):
            img = demo.run(args.image)
        if args.output and img is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            cv2.imwrite(args.output, img)
            print(f"-> Saved result to {args.output}")
        print("SUCCESS")
    finally:
        demo.close()


if __name__ == "__main__":
    main()
