简体中文 | [English](./README.md)

# evaluator — FP32/board FP16 consistency

`eval_validate.py` creates an ONNX Runtime FP32 reference on the PC and
`eval_collect_board.py` runs the BSTNNX package on the board. Both compare raw outputs
for the same inputs using MAE and cosine similarity. YOLOv13 has **one** raw output
`[1,84,8400]`, not three raw heads.

## Fixed policy

- Dataset: COCO val2017; sorted directory, `random.Random(0)`, 100 images.
- Panel basename SHA256: `f018bb5767ad90e02304ff0953b8a30d3aee8a44bd1095822544f0daaefd094b`.
- Preprocessing: letterbox 640, padding 114, BGR-to-RGB, `/255`, NCHW.
- The board receives little-endian FP16 bytes; the PC widens those same FP16 values to FP32
  for ONNX Runtime.
- Comparison is before decode/NMS; detection AP is a separate post-processing metric.

Definitions:

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

The default raw verdict requires cosine >= 0.99 and MAE <= 0.05. Two zero vectors have
cosine 1; a one-sided zero norm or any non-finite value fails. The evaluator rejects
image-count/order, input-hash, tensor-count, output-name/order, shape, element-count, and
finite-value mismatches; it never silently truncates with `min()`.

## Fixed-panel board results

2026-12-23

| Model | Images | Raw MAE mean | Raw MAE P95 | Raw MAE max | Raw cosine min | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `yolov13n` | 100 | 0.01650618 | 0.02317616 | 0.02510565 | 0.999988230 | PASS |
| `yolov13s` | 100 | 0.00708491 | 0.00807464 | 0.00912894 | 0.999999332 | PASS |
| `yolov13l` | 100 | 0.00818388 | 0.01016493 | 0.01143343 | 0.999998782 | PASS |
| `yolov13x` | 100 | 0.00610158 | 0.00677133 | 0.00754109 | 0.999999480 | PASS |

On-board `bsnn-sampbench` consumed the exact FP16 bytes used by all four references. Input/output hashes were checked, and the repeated first frame was bit-identical for each model. See the [board report](../benchmarks/a2000l/board_retest_20261223.json) for the box/score breakdown. COCO AP was not measured in this retest.


## Usage

### 1. Board collection

```bash
python3 eval_collect_board.py \
  --model ../model/a2000l/yolov13n --task det \
  --images /path/to/coco/val2017 --limit 100 --seed 0 \
  --save-out /tmp/yolov13n_board.npz
```

The collector records image IDs, per-frame FP16 input-byte hashes, output name/shape/dtype,
and package file hashes. It rejects anything other than one `[1,84,8400]` output, a wrong
byte length, or non-finite values. A first-frame repeat can be added to the board run.

### 2. PC reference

```bash
python3 eval_validate.py --backend onnx \
  --model ../conversion/assets/onnx/yolov13n.onnx --task det \
  --images /path/to/coco/val2017 --limit 100 --seed 0 \
  --save-out /tmp/yolov13n_fp32.npz
```

### 3. Compare

```bash
python3 eval_validate.py \
  --compare /tmp/yolov13n_fp32.npz /tmp/yolov13n_board.npz
```

`--model` is not required in compare mode. Thresholds can be explicitly set with
`--cosine-threshold` and `--mae-threshold`, but images must not be filtered to manufacture
PASS. The report includes per-image MAE/cosine and minimum/mean/P95/maximum for raw, boxes
(`[0:4]`), and scores (`[4:84]`). COCO AP50–95/AP50/AP75 should be written as a separate
report and cannot replace raw consistency metrics.
