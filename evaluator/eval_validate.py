#!/usr/bin/env python3
"""Create FP32 references and strictly compare raw ONNX/board outputs.

The comparison is positional and deliberately happens before decode/NMS.  A
model-level PASS requires exact image/tensor contracts, finite values, cosine
similarity >= 0.99, and raw MAE <= 0.05 by default.  COCO AP is a separate
post-processing metric and is not substituted for these raw metrics.
"""
import argparse
import hashlib
import json
import os
import sys

import cv2
import numpy as np

try:
    from eval_common import (HALF, MEAN, PANEL_SHA256, STD, input_bytes,
                             panel_sha256, pick_images, preprocess_cls,
                             preprocess_det, save_pack, sha256_bytes)
except ImportError:  # allow importing as evaluator.eval_validate
    from .eval_common import (HALF, MEAN, PANEL_SHA256, STD, input_bytes,
                              panel_sha256, pick_images, preprocess_cls,
                              preprocess_det, save_pack, sha256_bytes)

COSINE_PASS = 0.99
MAE_PASS = 0.05


def _prep(img, task, size):
    if task == "det":
        return preprocess_det(img, size)
    mean, std = (HALF, HALF) if task == "cls224h" else (MEAN, STD)
    resize_side = {224: 256, 256: 292, 384: 404}.get(size, int(size * 1.15))
    return preprocess_cls(img, size, resize_side, mean, std)


def collect_onnx(onnx_path, images, task):
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"expected one ONNX input, got {len(inputs)}")
    input_attr = inputs[0]
    ishape = list(input_attr.shape)
    if len(ishape) != 4 or not all(isinstance(x, int) for x in ishape):
        raise ValueError(f"dynamic/invalid input shape: {ishape}")
    size = int(ishape[2]) if ishape[2] == ishape[3] else 640
    output_attrs = sess.get_outputs()
    output_names = [x.name for x in output_attrs]
    output_shapes = [list(x.shape) for x in output_attrs]
    output_dtypes = [x.type for x in output_attrs]
    rows, hashes = [], []
    for i, path in enumerate(images):
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"failed to read selected image: {path}")
        x32 = _prep(img, task, size)
        x16, x_for_ort = input_bytes(x32)
        payload = x16.tobytes()
        outs = sess.run(None, {input_attr.name: x_for_ort})
        if len(outs) != len(output_attrs):
            raise ValueError(f"{path}: output count changed during inference")
        row = []
        for expected, out in zip(output_attrs, outs):
            arr = np.asarray(out, dtype=np.float32)
            if list(arr.shape) != list(expected.shape):
                raise ValueError(f"{path}: output {expected.name} shape {arr.shape} != {expected.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{path}: non-finite ONNX output {expected.name}")
            row.append(arr)
        rows.append(row)
        hashes.append(sha256_bytes(payload))
        if (i + 1) % 20 == 0:
            print(f"  [{i + 1}/{len(images)}]")
    return rows, hashes, output_names, output_shapes, output_dtypes, input_attr.name, ishape


def _as_rows(raw, count):
    """Normalize new 1-D object packs and legacy one-output dense packs."""
    if raw.ndim == 1:
        if len(raw) != count:
            raise ValueError(f"outs has {len(raw)} rows, expected {count}")
        rows = []
        for item in raw.tolist():
            if isinstance(item, np.ndarray) and item.dtype != object:
                rows.append([item])
            else:
                rows.append(list(item))
        return rows
    if raw.shape[0] != count:
        raise ValueError(f"outs has {raw.shape[0]} rows, expected {count}")
    # Legacy collector wrote a dense object/numeric array for its single output.
    return [[np.asarray(raw[i])] for i in range(count)]


def _ids(pack, count):
    if "image_ids" in pack.files:
        ids = [str(x) for x in pack["image_ids"].tolist()]
    elif "images" in pack.files:
        ids = [os.path.basename(str(x)) for x in pack["images"].tolist()]
    else:
        raise ValueError("pack lacks image_ids/images provenance")
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError("image IDs are missing, duplicated, or miscounted")
    return ids


def _hashes(pack, count):
    if "input_sha256" not in pack.files:
        return None
    hashes = [str(x) for x in pack["input_sha256"].tolist()]
    if len(hashes) != count or any(len(x) != 64 for x in hashes):
        raise ValueError("invalid input_sha256 coverage")
    return hashes


def _output_names(pack, tensor_count):
    if "output_names" not in pack.files:
        return [f"tensor{i}" for i in range(tensor_count)]
    names = [str(x) for x in pack["output_names"].tolist()]
    if len(names) != tensor_count:
        raise ValueError("output_names count does not match first output row")
    return names


def _metric(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} != {y.shape}")
    if x.size == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("empty or non-finite tensor")
    xr, yr = x.reshape(-1), y.reshape(-1)
    delta = yr - xr
    nx, ny = np.linalg.norm(xr), np.linalg.norm(yr)
    if nx == 0 and ny == 0:
        cosine = 1.0
    elif nx == 0 or ny == 0:
        cosine = float("nan")
    else:
        cosine = float(np.dot(xr, yr) / (nx * ny))
    return {
        "mae": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "relative_l2": float(np.linalg.norm(delta) / nx) if nx else None,
        "cosine": cosine,
        "elements": int(x.size),
    }


def _summary(rows):
    fields = ("mae", "max_abs", "relative_l2", "cosine")
    result = {}
    for field in fields:
        vals = np.asarray([r[field] for r in rows if r[field] is not None and np.isfinite(r[field])],
                          dtype=np.float64)
        result[field] = {
            "n": int(vals.size),
            "minimum": float(vals.min()) if vals.size else None,
            "mean": float(vals.mean()) if vals.size else None,
            "p95": float(np.percentile(vals, 95)) if vals.size else None,
            "maximum": float(vals.max()) if vals.size else None,
        }
    return result


def compare(refpack, boardpack, cosine_threshold=COSINE_PASS,
            mae_threshold=MAE_PASS):
    ref_images = refpack["images"].tolist() if "images" in refpack.files else []
    board_images = boardpack["images"].tolist() if "images" in boardpack.files else []
    count = len(ref_images) if ref_images else (len(refpack["outs"]) if "outs" in refpack.files else 0)
    if count <= 0:
        raise ValueError("reference pack has no images")
    if "outs" not in refpack.files or "outs" not in boardpack.files:
        raise ValueError("both packs must contain outs")
    refs, boards = _as_rows(refpack["outs"], count), _as_rows(boardpack["outs"], count)
    if len(refs) != len(boards):
        raise ValueError(f"image count mismatch: {len(refs)} != {len(boards)}")
    ref_ids, board_ids = _ids(refpack, count), _ids(boardpack, count)
    if ref_ids != board_ids:
        mismatch = next((i for i, (a, b) in enumerate(zip(ref_ids, board_ids)) if a != b), 0)
        raise ValueError(f"image order/identity mismatch at {mismatch}: {ref_ids[mismatch]} != {board_ids[mismatch]}")
    ref_hashes, board_hashes = _hashes(refpack, count), _hashes(boardpack, count)
    if ref_hashes is not None and board_hashes is not None and ref_hashes != board_hashes:
        raise ValueError("FP16 input byte hashes differ between reference and board packs")

    tensor_count = len(refs[0])
    if tensor_count == 0:
        raise ValueError("reference rows contain no tensors")
    if any(len(row) != tensor_count for row in refs + boards):
        raise ValueError("tensor count differs between images")
    names_ref = _output_names(refpack, tensor_count)
    names_board = _output_names(boardpack, tensor_count)
    if names_ref != names_board:
        raise ValueError(f"output name/order mismatch: {names_ref} != {names_board}")

    per_image = []
    per_tensor = {name: [] for name in names_ref}
    all_values = {name: [[], []] for name in names_ref}
    for i, (rrow, brow) in enumerate(zip(refs, boards)):
        if len(rrow) != len(brow):
            raise ValueError(f"tensor count mismatch at image {i}")
        image_record = {"image_id": ref_ids[i], "tensors": {}}
        for name, ref, board in zip(names_ref, rrow, brow):
            metric = _metric(ref, board)
            metric["shape"] = list(np.asarray(ref).shape)
            metric["pass"] = (metric["cosine"] >= cosine_threshold and
                               metric["mae"] <= mae_threshold)
            image_record["tensors"][name] = metric
            per_tensor[name].append(metric)
            all_values[name][0].append(np.asarray(ref, dtype=np.float64).reshape(-1))
            all_values[name][1].append(np.asarray(board, dtype=np.float64).reshape(-1))
        per_image.append(image_record)

    tensor_summary = {name: _summary(values) for name, values in per_tensor.items()}
    for name, (xparts, yparts) in all_values.items():
        x, y = np.concatenate(xparts), np.concatenate(yparts)
        global_metric = _metric(x, y)
        tensor_summary[name]["global"] = global_metric
    raw_metrics, box_metrics, score_metrics = [], [], []
    for row in per_image:
        raw = next(iter(row["tensors"].values()))
        raw_metrics.append(raw)
        # YOLOv13's one raw output is [1,84,8400].
        ref = refs[len(raw_metrics) - 1][0]
        board = boards[len(raw_metrics) - 1][0]
        if np.asarray(ref).shape == (1, 84, 8400):
            box_metrics.append(_metric(np.asarray(ref)[:, :4], np.asarray(board)[:, :4]))
            score_metrics.append(_metric(np.asarray(ref)[:, 4:], np.asarray(board)[:, 4:]))
    result = {
        "images": count,
        "image_ids": {"count": count, "first": ref_ids[0], "last": ref_ids[-1]},
        "panel_sha256": panel_sha256(ref_ids),
        "expected_panel_sha256": PANEL_SHA256,
        "raw_output_count": tensor_count,
        "output_names": names_ref,
        "thresholds": {"cosine_min": cosine_threshold, "mae_max": mae_threshold},
        "tensors": tensor_summary,
        "raw": _summary(raw_metrics),
        "boxes": _summary(box_metrics) if box_metrics else None,
        "scores": _summary(score_metrics) if score_metrics else None,
        "per_image": per_image,
    }
    passed = all(m["pass"] for rows in per_tensor.values() for m in rows)
    result["result"] = "PASS" if passed else "FAIL"
    print(json.dumps(result, indent=2))
    return passed, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("onnx",), default="onnx")
    ap.add_argument("--model")
    ap.add_argument("--images")
    ap.add_argument("--task", choices=("det", "cls224", "cls224h"), default=None)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-out")
    ap.add_argument("--compare", nargs=2, metavar=("REF.npz", "BOARD.npz"))
    ap.add_argument("--cosine-threshold", type=float, default=COSINE_PASS)
    ap.add_argument("--mae-threshold", type=float, default=MAE_PASS)
    args = ap.parse_args()

    if args.compare:
        with np.load(args.compare[0], allow_pickle=True) as ref, np.load(args.compare[1], allow_pickle=True) as board:
            passed, _ = compare(ref, board, args.cosine_threshold, args.mae_threshold)
        return 0 if passed else 1
    if not args.model or not args.images or not args.save_out:
        ap.error("--model, --images, and --save-out are required unless --compare is used")
    task = args.task or ("det" if "yolo" in os.path.basename(args.model) else "cls224")
    images = pick_images(args.images, args.limit, args.seed)
    print(f"backend=onnx model={args.model} task={task} images={len(images)}")
    rows, hashes, names, shapes, dtypes, input_name, input_shape = collect_onnx(args.model, images, task)
    save_pack(args.save_out, rows, images, hashes, names, shapes, dtypes,
              extra={"input_name": np.asarray(input_name),
                     "input_shape": np.asarray(json.dumps(input_shape)),
                     "preprocess": np.asarray("det_letterbox_640_rgb255_fp16" if task == "det" else task),
                     "onnx_sha256": np.asarray(hashlib.sha256(open(args.model, "rb").read()).hexdigest())})
    print("saved", args.save_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
