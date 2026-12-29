#!/usr/bin/env python3
"""Rewrite supported grouped Conv nodes as mathematically equivalent dense Conv.

The NX-7100-D032-M 2.2.0 compiler rejects the YOLOv13-L group=4 convolution in
``/model.3/conv/Conv``.  A grouped convolution is equivalent to a dense
convolution whose weight matrix is block diagonal.  This script performs only
that restricted rewrite and refuses ambiguous graphs; it does not change the
model's inputs, outputs, or numerical operations elsewhere.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def _attribute(node, name, default):
    for attr in node.attribute:
        if attr.name == name:
            return attr.i
    return default


def _set_attribute(node, name, value):
    for attr in node.attribute:
        if attr.name == name:
            attr.i = int(value)
            return
    node.attribute.append(onnx.helper.make_attribute(name, int(value)))


def _initializer_map(graph):
    return {x.name: x for x in graph.initializer}


def rewrite(src: Path, dst: Path, expected_groups=(4,)):
    model = onnx.load(str(src))
    onnx.checker.check_model(model)
    initializers = _initializer_map(model.graph)
    candidates = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        group = _attribute(node, "group", 1)
        if group not in expected_groups:
            continue
        if len(node.input) < 2 or node.input[1] not in initializers:
            raise ValueError(f"grouped Conv {node.name!r} has no weight initializer")
        weight = numpy_helper.to_array(initializers[node.input[1]])
        if weight.ndim != 4:
            raise ValueError(f"{node.name}: expected rank-4 Conv weight, got {weight.shape}")
        out_channels, channels_per_group, kh, kw = weight.shape
        if out_channels % group:
            raise ValueError(f"{node.name}: output channels {out_channels} not divisible by {group}")
        candidates.append((node, group, weight, out_channels, channels_per_group, kh, kw))

    if not candidates:
        raise ValueError("no supported grouped Conv node found")
    if len(candidates) != 1:
        names = ", ".join(n.name or "<unnamed>" for n, *_ in candidates)
        raise ValueError(f"refusing to rewrite {len(candidates)} grouped Conv nodes: {names}")

    node, group, weight, out_channels, channels_per_group, kh, kw = candidates[0]
    dense_in_channels = channels_per_group * group
    dense = np.zeros((out_channels, dense_in_channels, kh, kw), dtype=weight.dtype)
    outputs_per_group = out_channels // group
    for g in range(group):
        dense[g * outputs_per_group:(g + 1) * outputs_per_group,
              g * channels_per_group:(g + 1) * channels_per_group] = \
            weight[g * outputs_per_group:(g + 1) * outputs_per_group]

    dense_init = numpy_helper.from_array(dense, name=node.input[1])
    for i, init in enumerate(model.graph.initializer):
        if init.name == node.input[1]:
            model.graph.initializer[i].CopyFrom(dense_init)
            break
    else:  # pragma: no cover - guarded above
        model.graph.initializer.append(dense_init)
    _set_attribute(node, "group", 1)

    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    off_diagonal_zero = True
    for out_group in range(group):
        for in_group in range(group):
            if out_group == in_group:
                continue
            block = dense[
                out_group * outputs_per_group:(out_group + 1) * outputs_per_group,
                in_group * channels_per_group:(in_group + 1) * channels_per_group,
            ]
            off_diagonal_zero &= bool(np.all(block == 0))
    return {
        "source": str(src),
        "destination": str(dst),
        "node": node.name,
        "groups_before": int(group),
        "groups_after": 1,
        "original_weight_shape": list(weight.shape),
        "rewritten_weight_shape": list(dense.shape),
        "zero_cross_group_weights": off_diagonal_zero,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    result = rewrite(args.source, args.destination)
    print(result)


if __name__ == "__main__":
    main()
