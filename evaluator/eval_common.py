#!/usr/bin/env python3
"""Shared deterministic input and NPZ evidence helpers for YOLOv13 eval."""
import hashlib
import json
import os
import random

import cv2
import numpy as np

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HALF = np.full(3, 0.5, dtype=np.float32)
PANEL_SHA256 = "f018bb5767ad90e02304ff0953b8a30d3aee8a44bd1095822544f0daaefd094b"


def preprocess_det(img_bgr, size=640):
    ih, iw = img_bgr.shape[:2]
    r = min(size / ih, size / iw)
    nh, nw = int(round(ih * r)), int(round(iw * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None]


def preprocess_cls(img_bgr, size, resize_side, mean, std):
    h, w = img_bgr.shape[:2]
    scale = resize_side / float(min(h, w))
    nh, nw = max(int(round(h * scale)), size), max(int(round(w * scale)), size)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top, left = (nh - size) // 2, (nw - size) // 2
    crop = resized[top:top + size, left:left + size]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - mean) / std
    return rgb.transpose(2, 0, 1)[None]


def pick_images(image_dir, limit=100, seed=0):
    files = []
    for root, _, names in os.walk(image_dir):
        for name in sorted(names):
            if name.lower().endswith(EXTS):
                files.append(os.path.join(root, name))
    files.sort()
    if len(files) < limit:
        raise ValueError(f"{image_dir}: found {len(files)} images, need {limit}")
    files = random.Random(seed).sample(files, limit)
    files.sort()
    return files


def image_ids(images):
    ids = [os.path.basename(p) for p in images]
    if len(ids) != len(set(ids)):
        raise ValueError("image basenames are not unique; use a flat/image-ID-stable panel")
    return ids


def input_bytes(x32):
    x16 = np.asarray(x32, dtype="<f2")
    return x16, x16.astype(np.float32)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def panel_sha256(ids):
    payload = ("\n".join(ids) + "\n").encode()
    return hashlib.sha256(payload).hexdigest()


def _object_rows(rows):
    out = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        out[i] = list(row)
    return out


def save_pack(path, rows, images, input_hashes, output_names, output_shapes,
              output_dtypes, extra=None):
    ids = image_ids(images)
    if len(rows) != len(ids) or len(input_hashes) != len(ids):
        raise ValueError("pack rows, images, and input hashes must have equal length")
    data = {
        "outs": _object_rows(rows),
        "images": np.asarray(images),
        "image_ids": np.asarray(ids),
        "input_sha256": np.asarray(input_hashes),
        "output_names": np.asarray(output_names),
        "output_shapes": np.asarray([json.dumps(x, separators=(",", ":"))
                                     for x in output_shapes]),
        "output_dtypes": np.asarray(output_dtypes),
        "panel_sha256": np.asarray(panel_sha256(ids)),
    }
    if extra:
        data.update(extra)
    np.savez(path, **data)


def json_load_array(pack, key, default=None):
    if key not in pack.files:
        return default
    value = pack[key]
    if np.ndim(value) == 0:
        return value.item()
    return value.tolist()
