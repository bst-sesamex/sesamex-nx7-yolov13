简体中文 | [English](./det.md)

# Benchmark — YOLOv13 object detection

| item | value |
|---|---|
| task | object detection, `yolov13n/s/l/x` |
| chip | NX-7100-D032-L |
| precision | FP16 (BSTNNX `f16`) |
| input | 640x640 RGB letterbox, batch 1 |
| metrics | device FPS and board-wall FPS; pure inference, submit/wait included, pre/post excluded |
| tool | `bsnn-sampbench`, board hardware pipeline |
| trials | p=1/p=4, three trials each, 500 frames per trial, warmup enabled |
| runtime | libbsnnrt v1.5.7 |

## Board measurements

2026-12-23 — Three warmup-excluded trials of 500 successful frames per setting (medians).

| Model | p=1 device FPS | p=1 board-wall FPS | p=4 device FPS | p=4 board-wall FPS |
|---|---:|---:|---:|---:|
| `yolov13n` | 201.322 | 76.046 | 201.438 | 127.314 |
| `yolov13s` | 164.193 | 70.316 | 164.147 | 126.694 |
| `yolov13l` | 35.888 | 27.738 | 35.860 | 35.827 |
| `yolov13x` | 24.215 | 20.245 | 24.180 | 24.164 |

[Per-trial report and p=1/100-frame baseline](./board_retest_20261223.json)


## Reproduce

```bash
# host side: deploy through an SSH key/alias; no password argument
bash tools/deploy_to_board.sh <board-host-or-ssh-alias> a2000l

# board side, from repository root; defaults to three trials and p=1/4
bash tools/benchmark_all.sh a2000l 500
```

Single-model commands:

```bash
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/<variant>/metadata.bin -l 500 -p 1
/userdata/bsnn/app/bsnn-sampbench \
  -m model/a2000l/<variant>/metadata.bin -l 500 -p 4
```

Verify 500 successful frames per trial and record device-window FPS separately from board-wall
FPS. Neither includes image decode, letterbox, CPU postprocessing, or NMS.
