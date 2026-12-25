[English](./README_en.md) | 简体中文

# sesamex-nx7-yolov13

YOLOv13 目标检测在 BST **NX-7100-D032-L** 上的 BSTNNX FP16 部署包。

- **用途**：检测 COCO 80 类目标，输出边界框、类别和置信度。
- **上游**：[iMoonLab YOLOv13](https://github.com/iMoonLab/YOLOv13)（AGPL-3.0）
- **工具链**：`bst_ai_tools:2.2.0-a2000l`，BSTNNX 0.0.17-prod
- **板端 runtime**：libbsnnrt v1.5.7（BSNN 0.13 API），OpenCV 4.6

## 1. 模型与参数

| 参数 | 值 |
|---|---|
| 输入 | 640×640 RGB，letterbox 补边 114，NCHW |
| 归一化 | `/255` |
| 输出 | `output0 [1,84,8400]`，前 4 行为 `cx,cy,w,h`，其余为类别分数；CPU 执行 NMS |
| 类别数 | 80（COCO） |
| 精度 | FP16 |
| batch | 1 |

## 2. 支持的模型与板端 FPS

> 测试条件：NX-7100-D032-L，batch 1，`bsnn-sampbench -l 100 -p 1`；取终端直接打印的 `FPS`（设备计时）。

| 模型 | 参数量 | FPS |
|---|---:|---:|
| `yolov13n` | 2.5M | 201.23 |
| `yolov13s` | 9.0M | 164.19 |
| `yolov13l` | 27.6M | 35.90 |
| `yolov13x` | 64.0M | 24.21 |

> 参数量取自上游。FPS 不含图像解码、预处理和 CPU 后处理。p=1/p=4 的设备 FPS 与板端墙钟 FPS 见[实测报告](./benchmarks/a2000l/det.md)。

## 3. 目录结构

```text
├── README.md / README_cn.md / README_en.md   中文 / 中文 / English
├── use.md                       目录用途速览
├── runtime_envs.md              板端与工具链版本
├── LICENSE                      Apache-2.0（代码与配置）
├── manifest.yaml                包校验信息、编译与实测结果
├── conversion/                  ONNX 导出与 NX-7100-D032-L 编译
├── model/a2000l/                 n/s/x 编译包；L 本地生成
├── runtime/cpp/                 C++ 板端 demo
├── runtime/python/              Python 板端 demo
├── evaluator/                   固定 100 图评估
├── benchmarks/                  NX-7100-D032-L FPS 与实测报告
├── test_data/                   测试图与可视化输出
└── tools/                       校验、部署与测速脚本
```

每个编译包包含 `metadata.bin`、`weight_0.bin`、`weight_1.bin`、`low_level_dag_0.bin` 和 `rvv_lib.bin`。

## 4. 模型转换

```bash
python3 conversion/export_onnx_yolov13.py --yolov13-code /path/to/YOLOv13
```

权重和 ONNX 存放在 [conversion/assets/](./conversion/assets/)。

## 5. 模型编译

```bash
bash conversion/compile.sh           # n/s/l/x
bash conversion/compile.sh yolov13l  # 单独编译 L
```

L 使用等价块对角卷积改写和 `-salm auto`（SAL=0.9）；提取与校验步骤见[编译说明](./conversion/README.md)。仿真为 `SKIP`。

## 6. 板端测试

### 6.1 固定 panel 与数值评估

见[评估说明](./evaluator/README.md)；测速命令见[板端 FPS](./benchmarks/a2000l/det.md)。

### 6.2 C++ demo

```bash
cd runtime/cpp && bash build.sh
./build/yolov13_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov13n -o result.jpg
```

### 6.3 Python demo

```bash
python3 runtime/python/pybsnn_demo.py -i test_data/bus.jpg -m model/a2000l/yolov13n -o result.jpg
```

## 7. 可视化示例

| | 文件 |
|---|---|
| C++ demo | [板端输出](./test_data/yolov13n_cpp_a2000l.jpg) |
| Python demo | [板端输出](./test_data/yolov13n_py_a2000l.jpg) |

## 8. 验证标准

固定 COCO val2017 100 张图，使用同一批 FP16 输入比较 ONNX Runtime FP32 和板端 FP16 的原始输出。逐图要求余弦相似度 ≥ 0.99、MAE ≤ 0.05。

| 模型 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---:|---:|---|
| `yolov13n` | 0.999988230 | 0.02510565 | PASS |
| `yolov13s` | 0.999999332 | 0.00912894 | PASS |
| `yolov13l` | 0.999998782 | 0.01143343 | PASS |
| `yolov13x` | 0.999999480 | 0.00754109 | PASS |

MAE 均值、P95 和复现步骤见[评估说明](./evaluator/README.md)。

## 9. 许可

- **代码、配置与文档**：Apache-2.0，见 [LICENSE](./LICENSE)。
- **上游权重与编译包**：AGPL-3.0。
