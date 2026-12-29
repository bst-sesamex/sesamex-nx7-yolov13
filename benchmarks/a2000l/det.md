[English](./det_en.md) | 简体中文

# Benchmark — YOLOv13 目标检测

| 项目 | 值 |
|---|---|
| 任务 | 目标检测，`yolov13n/s/l/x` |
| 芯片 | NX-7100-D032-M |
| 精度 | FP16（BSTNNX `f16`） |
| 输入 | 640×640 RGB letterbox，batch 1 |
| 指标 | device FPS、board wall FPS；纯推理，含 submit/wait，不含前后处理 |
| 工具 | `bsnn-sampbench`，板端硬件管线 |
| 迭代 | p=1/p=4，各 3 轮，每轮 500 帧，带 warmup |
| runtime | libbsnnrt v1.5.7 |

## 板端实测

2026-12-23 — 每种并行度执行 3 轮，每轮 500 成功帧。下表为中位数，预热帧不计入。

| 模型 | p=1 设备 FPS | p=1 板端墙钟 FPS | p=4 设备 FPS | p=4 板端墙钟 FPS |
|---|---:|---:|---:|---:|
| `yolov13n` | 201.322 | 76.046 | 201.438 | 127.314 |
| `yolov13s` | 164.193 | 70.316 | 164.147 | 126.694 |
| `yolov13l` | 35.888 | 27.738 | 35.860 | 35.827 |
| `yolov13x` | 24.215 | 20.245 | 24.180 | 24.164 |

[逐轮数据与 p=1 / 100 帧补充对照](./board_retest_20261223.json)


## 复现

```bash
# host side: deploy with SSH key/alias; no password argument
bash tools/deploy_to_board.sh <board-host-or-ssh-alias> a2000l

# board side, from repository root; defaults to 3 trials and p=1/4
bash tools/benchmark_all.sh a2000l 500
```

单模型命令：

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/<variant>/metadata.bin -l 500 -p 1
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/<variant>/metadata.bin -l 500 -p 4
```

每轮须确认成功帧数为 500，并记录设备窗口 FPS 和板端墙钟 FPS。两种 FPS 都不包含
图像解码、letterbox、CPU 后处理或 NMS。
