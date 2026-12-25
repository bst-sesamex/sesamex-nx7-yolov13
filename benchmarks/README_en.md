简体中文 | [English](./README.md)

# benchmarks — NX-7100-D032-L board FPS

> Pure-inference throughput for YOLOv13 n/s/l/x. Device FPS and board-wall FPS are reported
> separately; neither is end-to-end FPS.

## Results

All four models were tested on 2026-12-23. See the [NX-7100-D032-L FPS table](./a2000l/det_en.md) and [per-trial report](./a2000l/board_retest_20261223.json).


## Measurement protocol

- NX-7100-D032-L, FP16, batch 1;
- p=1 and p=4, three trials per model;
- 500 frames per trial with warmup;
- **device FPS** is the device timing window; **board wall FPS** is board wall-clock throughput;
- image decode, preprocessing, CPU postprocessing, and NMS are excluded.

See [a2000l/det.md](./a2000l/det.md) for the detailed protocol.

## Reproduce

```bash
bash tools/deploy_to_board.sh <board-host-or-ssh-alias> a2000l
# on board, from repository root
bash tools/benchmark_all.sh a2000l 500
```

`tools/benchmark_all.sh` defaults to `TRIALS=3` and `PARALLELS="1 4"`, writing one log per
trial.
