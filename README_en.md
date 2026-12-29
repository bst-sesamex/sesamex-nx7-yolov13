English | [简体中文](./README.md)

# sesamex-nx7-yolov13

YOLOv13 object detection on BST **NX-7100-D032-M** with BSTNNX FP16.

- **Task**: detect 80 COCO classes and return boxes, class labels, and confidence scores.
- **Upstream**: [iMoonLab YOLOv13](https://github.com/iMoonLab/YOLOv13) (AGPL-3.0)
- **Toolchain**: `bst_ai_tools:2.2.0-a2000l`, BSTNNX 0.0.17-prod
- **Board runtime**: libbsnnrt v1.5.7 (BSNN 0.13 API), OpenCV 4.6

## 1. Model and parameters

| Item | Value |
|---|---|
| Input | 640×640 RGB, letterbox padding 114, NCHW |
| Normalization | `/255` |
| Output | `output0 [1,84,8400]`; first 4 rows are `cx,cy,w,h`, remaining rows are class scores; NMS runs on CPU |
| Classes | 80 (COCO) |
| Precision | FP16 |
| batch | 1 |

## 2. Supported models and board FPS

> Test conditions: NX-7100-D032-M, batch 1, `bsnn-sampbench -l 100 -p 1`; `FPS` is the device-timed value printed by the tool.

| Model | Params | FPS |
|---|---:|---:|
| `yolov13n` | 2.5M | 201.23 |
| `yolov13s` | 9.0M | 164.19 |
| `yolov13l` | 27.6M | 35.90 |
| `yolov13x` | 64.0M | 24.21 |

> Parameter counts are from upstream. FPS excludes image decoding, preprocessing, and CPU postprocessing. See the [board report](./benchmarks/a2000l/det_en.md) for device and board-wall FPS at p=1 and p=4.

## 3. Directory layout

```text
├── README.md / README_cn.md / README_en.md   Chinese / Chinese / English
├── use.md                       directory overview
├── runtime_envs.md              board and toolchain versions
├── LICENSE                      Apache-2.0 (code and configuration)
├── manifest.yaml                package checks, compilation, and board results
├── conversion/                  ONNX export and NX-7100-D032-M compilation
├── model/a2000l/                 n/s/x packages; L is built locally
├── runtime/cpp/                 C++ board demo
├── runtime/python/              Python board demo
├── evaluator/                   fixed 100-image evaluation
├── benchmarks/                  NX-7100-D032-M FPS and board reports
├── test_data/                   test images and visual examples
└── tools/                       verification, deployment, and benchmarking
```

Each compiled package contains `metadata.bin`, `weight_0.bin`, `weight_1.bin`, `low_level_dag_0.bin`, and `rvv_lib.bin`.

## 4. Model conversion

```bash
python3 conversion/export_onnx_yolov13.py --yolov13-code /path/to/YOLOv13
```

Weights and ONNX files are in [conversion/assets/](./conversion/assets/).

## 5. Model compilation

```bash
bash conversion/compile.sh           # n/s/l/x
bash conversion/compile.sh yolov13l  # L only
```

L uses an equivalent block-diagonal convolution rewrite and `-salm auto` (SAL=0.9). See the [compilation guide](./conversion/README_en.md) for staging and verification. Simulation is `SKIP`.

## 6. Board test

### 6.1 Fixed panel and numerical evaluation

See the [evaluation guide](./evaluator/README_en.md) and the [FPS procedure](./benchmarks/a2000l/det_en.md).

### 6.2 C++ demo

```bash
cd runtime/cpp && bash build.sh
./build/yolov13_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov13n -o result.jpg
```

### 6.3 Python demo

```bash
python3 runtime/python/pybsnn_demo.py -i test_data/bus.jpg -m model/a2000l/yolov13n -o result.jpg
```

## 7. Visual examples

| | File |
|---|---|
| C++ demo | [Board output](./test_data/yolov13n_cpp_a2000l.jpg) |
| Python demo | [Board output](./test_data/yolov13n_py_a2000l.jpg) |

## 8. Validation standard

Compare ONNX Runtime FP32 and board FP16 raw outputs on the same FP16 inputs for 100 fixed COCO val2017 images. Each image must meet cosine similarity ≥ 0.99 and MAE ≤ 0.05.

| Model | Min cosine similarity | Max MAE | Result |
|---|---:|---:|---|
| `yolov13n` | 0.999988230 | 0.02510565 | PASS |
| `yolov13s` | 0.999999332 | 0.00912894 | PASS |
| `yolov13l` | 0.999998782 | 0.01143343 | PASS |
| `yolov13x` | 0.999999480 | 0.00754109 | PASS |

See the [evaluation guide](./evaluator/README_en.md) for mean MAE, P95, and reproduction steps.

## 9. License

- **Code, configuration, and documentation**: Apache-2.0; see [LICENSE](./LICENSE).
- **Upstream weights and compiled packages**: AGPL-3.0.
