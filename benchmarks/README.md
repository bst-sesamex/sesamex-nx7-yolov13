简体中文 | [English](./README_en.md)

# benchmarks — NX-7100-D032-M 板端 FPS

> YOLOv13 n/s/l/x 的纯推理吞吐。device FPS 与 board wall FPS 分开记录，不是端到端 FPS。

## 实测结果

2026-12-23 已完成四个模型的复测，详见 [NX-7100-D032-M FPS 表](./a2000l/det.md)和[逐轮实测记录](./a2000l/board_retest_20261223.json)。


## 测量协议

- NX-7100-D032-M，FP16，batch 1；
- 每个模型 p=1 和 p=4 各 3 轮；
- 每轮 500 帧，带 warmup；
- `device FPS` 是设备 timing window；`board wall FPS` 是板端墙钟；
- 不包含图像解码、预处理、CPU 后处理或 NMS。

详细条件见 [a2000l/det.md](./a2000l/det.md)。

## 复现

```bash
bash tools/deploy_to_board.sh <board-host-or-ssh-alias> a2000l
# on board, from repository root
bash tools/benchmark_all.sh a2000l 500
```

`tools/benchmark_all.sh` 默认 `TRIALS=3`、`PARALLELS="1 4"`，每个 trial 输出独立日志。
