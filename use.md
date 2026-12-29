简体中文 | [English](./use_en.md)

# use — 目录说明

1. `model/`
   - NX-7100-D032-M BSTNNX FP16：Git 自带 `yolov13n/s/x`；`yolov13l` 按[转换说明](./conversion/README.md)本地编译并放入此目录。每包五个 runtime 文件。
2. `runtime/`
   - 板端部署工程：`cpp/` 为 CMake C++ demo，`python/` 为 ctypes 直调 libbsnnrt 的 Python demo。
3. `conversion/`
   - `.pt` 到 `[1,84,8400]` raw ONNX 导出、L 的 group convolution 等价改写和 NX-7100-D032-M 编译脚本。
4. `evaluator/`
   - 固定 COCO val2017 seed=0 的 100 图 raw 评价，同时报告 MAE 和余弦相似度。
5. `benchmarks/`
   - NX-7100-D032-M p=1/p=4、3×500 的 device FPS 与 board wall FPS 测量口径。
6. `test_data/`
   - demo 测试图。
7. `tools/`
   - 包/资产校验、SSH 部署和 benchmark 脚本。

当前包编译阶段已通过；板端 FPS 和固定 panel 结果必须以 manifest 的真实证据为准，
不能由包目录存在推断板端 PASS。
