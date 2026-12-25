#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export YOLOv13 official .pt checkpoints to ONNX (raw head output).

Uses the iMoonLab/yolov13 repository source code to load the checkpoints
(ultralytics 8.3.x alone lacks the DSC3k2 blocks). Detect.export=True gives
the raw [1,84,8400] head: rows 0..3 box(cx,cy,w,h) rows 4..83 class scores
(v10-style ceiling-free decode already folded into the graph), NMS on CPU.

Usage:
    python export_onnx_yolov13.py                   # all of n/s/l/x
    python export_onnx_yolov13.py --sizes n s       # subset
    python export_onnx_yolov13.py --pt-dir assets/pt --out-dir assets/onnx

Environment: torch, onnx; the iMoonLab/yolov13 checkout is needed on sys.path
(point --yolov13-code at it).
"""
import argparse
import os
import sys

import torch

SIZES = ["n", "s", "l", "x"]


def export_one(size, pt_dir, out_dir, y13_code):
    sys.path.insert(0, y13_code)
    pt = os.path.join(pt_dir, f"yolov13{size}.pt")
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    m = ck["model"].float().eval()
    for p in m.parameters():
        p.requires_grad = False

    head = m.model[-1]
    head.export = True  # raw [1,84,8400]

    x = torch.randn(1, 3, 640, 640)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"yolov13{size}.onnx")
    # opset 13 per the upstream repo recommendation
    torch.onnx.export(
        m, x, out,
        opset_version=13,
        input_names=["images"],
        output_names=["output0"],
        do_constant_folding=True,
    )
    print("exported", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    ap.add_argument("--pt-dir", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "assets", "pt"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "assets", "onnx"))
    ap.add_argument("--yolov13-code", default="/tmp/yolov13-code",
                    help="path to the iMoonLab/yolov13 checkout")
    args = ap.parse_args()

    for s in args.sizes:
        export_one(s, args.pt_dir, args.out_dir, args.yolov13_code)


if __name__ == "__main__":
    main()
