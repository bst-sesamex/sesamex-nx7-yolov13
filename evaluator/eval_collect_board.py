#!/usr/bin/env python3
"""Collect strict raw FP16 output evidence on an NX-7100-D032-M board.

The saved NPZ includes image IDs, exact input-byte hashes, output names/shapes,
and dtype metadata.  The same FP16 input bytes are widened to FP32 by the PC
reference evaluator before ONNX Runtime execution.
"""
import argparse
import hashlib
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsnn_runtime import BSNNModel
from eval_common import (HALF, MEAN, input_bytes, preprocess_cls, preprocess_det,
                         pick_images, save_pack, sha256_bytes)


def _prep(img, task, size):
    if task == "det":
        return preprocess_det(img, size)
    mean, std = (HALF, HALF) if task == "cls224h" else (MEAN, np.array([0.229, 0.224, 0.225], dtype=np.float32))
    resize_side = {224: 256, 256: 292, 384: 404}.get(size, int(size * 1.15))
    return preprocess_cls(img, size, resize_side, mean, std)


def _dtype(dtype):
    if dtype == 2:
        return np.dtype("<f2")
    if dtype == 7:
        return np.dtype("<f4")
    raise ValueError(f"unsupported board output dtype {dtype}; expected FP16/FP32")


def _package_hashes(model_dir):
    result = {}
    for name in ("metadata.bin", "weight_0.bin", "weight_1.bin",
                 "low_level_dag_0.bin", "rvv_lib.bin"):
        path = os.path.join(model_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        h = hashlib.sha256()
        with open(path, "rb") as fp:
            for block in iter(lambda: fp.read(1 << 20), b""):
                h.update(block)
        result[name] = {"size": os.path.getsize(path), "sha256": h.hexdigest()}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="compiled package directory")
    ap.add_argument("--images", required=True)
    ap.add_argument("--task", choices=("det", "cls224", "cls224h"), required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-out", required=True)
    args = ap.parse_args()

    model = BSNNModel(args.model)
    try:
        if model.n_inputs != 1 or not model.in_attrs:
            raise ValueError(f"expected one model input, got {model.n_inputs}")
        dims = list(model.in_attrs[0].dims)
        if len(dims) != 4 or dims[0] != 1 or dims[1] != 3 or dims[2] != dims[3]:
            raise ValueError(f"unsupported input contract: {dims}")
        size = int(dims[2])
        output_names = [a.name for a in model.out_attrs]
        output_shapes = [list(a.dims) for a in model.out_attrs]
        output_dtypes = [a.dtype for a in model.out_attrs]
        output_np_dtypes = [_dtype(a.dtype) for a in model.out_attrs]
        if len(output_names) != 1 or output_shapes[0] != [1, 84, 8400]:
            raise ValueError(f"YOLOv13 requires one [1,84,8400] output, got {output_names} {output_shapes}")

        images = pick_images(args.images, args.limit, args.seed)
        print(f"model={args.model} task={args.task} input={dims} images={len(images)}")
        rows, hashes = [], []
        for i, path in enumerate(images):
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f"failed to read selected image: {path}")
            x32 = _prep(img, args.task, size)
            x16, _ = input_bytes(x32)
            payload = x16.tobytes()
            if len(payload) != int(np.prod(dims)) * 2:
                raise ValueError(f"{path}: input byte length does not match {dims}")
            outs = model.inference([payload])
            if len(outs) != len(model.out_attrs):
                raise ValueError(f"{path}: output count {len(outs)} != {len(model.out_attrs)}")
            row = []
            for j, raw in enumerate(outs):
                expected = int(np.prod(output_shapes[j])) * output_np_dtypes[j].itemsize
                if len(raw) != expected:
                    raise ValueError(f"{path}: output {j} byte length {len(raw)} != {expected}")
                arr = np.frombuffer(raw, dtype=output_np_dtypes[j]).reshape(output_shapes[j])
                arr32 = arr.astype(np.float32)
                if not np.isfinite(arr32).all():
                    raise ValueError(f"{path}: non-finite output {output_names[j]}")
                row.append(arr32)
            rows.append(row)
            hashes.append(sha256_bytes(payload))
            if (i + 1) % 10 == 0:
                print(f"  [{i + 1}/{len(images)}]")
        save_pack(args.save_out, rows, images, hashes, output_names,
                  output_shapes, [str(x) for x in output_dtypes],
                  extra={"input_name": np.asarray(model.in_attrs[0].name),
                         "input_shape": np.asarray(json.dumps(dims)),
                         "preprocess": np.asarray("det_letterbox_640_rgb255_fp16" if args.task == "det" else args.task),
                         "package_dir": np.asarray(os.path.abspath(args.model)),
                         "package_files": np.asarray(json.dumps(_package_hashes(args.model), sort_keys=True))})
        print("saved", args.save_out)
    finally:
        model.close()


if __name__ == "__main__":
    main()
