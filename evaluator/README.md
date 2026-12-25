[English](./README_en.md) | 简体中文

# evaluator — FP32/板端 FP16 一致性验证

`eval_validate.py` 在 PC 上生成 ONNX Runtime FP32 reference，`eval_collect_board.py`
在板端运行 BSTNNX 包；两者对同一批输入的 raw 输出比较 MAE 和余弦相似度。
YOLOv13 当前是**单一** raw 输出 `[1,84,8400]`，不是三个 raw head。

## 固定验证口径

- 数据集：COCO val2017；按排序目录和 `random.Random(0)` 抽取 100 张；
- panel basename SHA256：`f018bb5767ad90e02304ff0953b8a30d3aee8a44bd1095822544f0daaefd094b`；
- 预处理：letterbox 640、padding 114、BGR→RGB、/255、NCHW；
- 板端接收 little-endian FP16 bytes；PC reference 使用相同 FP16 bytes 提升为 FP32；
- 对比发生在 decode/NMS 之前，检测 AP 是独立的后处理指标。

公式：

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

默认 raw 判定阈值为 cosine≥0.99 且 MAE≤0.05。两个零向量的 cosine 定义为 1；仅一侧
为零或出现非有限值时失败。评估器会严格拒绝图片数量/顺序、输入 hash、tensor 数量、
输出名称顺序、shape、元素数或有限值不一致，禁止使用 `min()` 静默截断。

## 固定 100 图板端实测

2026-12-23

| 模型 | 图数 | Raw MAE 均值 | Raw MAE P95 | Raw MAE 最大值 | Raw 余弦最小值 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| `yolov13n` | 100 | 0.01650618 | 0.02317616 | 0.02510565 | 0.999988230 | PASS |
| `yolov13s` | 100 | 0.00708491 | 0.00807464 | 0.00912894 | 0.999999332 | PASS |
| `yolov13l` | 100 | 0.00818388 | 0.01016493 | 0.01143343 | 0.999998782 | PASS |
| `yolov13x` | 100 | 0.00610158 | 0.00677133 | 0.00754109 | 0.999999480 | PASS |

板端 `bsnn-sampbench` 与四份 FP32 reference 使用同一批 FP16 输入字节。已核对输入、输出 SHA256，四个模型的首帧重复输出均逐字节相同。Box/score 分项见[实测记录](../benchmarks/a2000l/board_retest_20261223.json)。本轮未测 COCO AP。


## 使用

### 1. 板端采集

```bash
python3 eval_collect_board.py \
  --model ../model/a2000l/yolov13n --task det \
  --images /path/to/coco/val2017 --limit 100 --seed 0 \
  --save-out /tmp/yolov13n_board.npz
```

采集器会保存 image IDs、每帧输入 FP16 byte hash、输出名称/shape/dtype、包文件 hash，
并采集前检查输出为单一 `[1,84,8400]`、byte length 正确、finite。重复首帧检查可在
板端采集流程中额外执行。

### 2. PC reference

```bash
python3 eval_validate.py --backend onnx \
  --model ../conversion/assets/onnx/yolov13n.onnx --task det \
  --images /path/to/coco/val2017 --limit 100 --seed 0 \
  --save-out /tmp/yolov13n_fp32.npz
```

### 3. 比较

```bash
python3 eval_validate.py \
  --compare /tmp/yolov13n_fp32.npz /tmp/yolov13n_board.npz
```

`--model` 在 `--compare` 模式不需要。可通过 `--cosine-threshold` 和 `--mae-threshold`
显式设置门槛，但不得借此筛图伪造 PASS。输出包含逐图 MAE/cosine，以及 raw、boxes
(`[0:4]`) 和 scores (`[4:84]`) 的 minimum/mean/P95/maximum。建议将检测 COCO
AP50–95/AP50/AP75 另存为独立报告，不能用它替代 raw 一致性。
