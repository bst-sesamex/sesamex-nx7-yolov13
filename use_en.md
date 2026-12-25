简体中文 | [English](./use.md)

# use — Directory guide

1. `model/`
   - NX-7100-D032-L BSTNNX FP16: Git includes `yolov13n/s/x`; build and stage `yolov13l` locally using the [conversion guide](./conversion/README_en.md). Each package has five runtime files.
2. `runtime/`
   - On-board deployment: `cpp/` is the CMake C++ demo and `python/` calls libbsnnrt through ctypes.
3. `conversion/`
   - `.pt` to `[1,84,8400]` raw ONNX export, the equivalent L grouped-convolution rewrite, and NX-7100-D032-L compilation.
4. `evaluator/`
   - Fixed COCO val2017 seed-0 100-image raw comparison reporting both MAE and cosine similarity.
5. `benchmarks/`
   - NX-7100-D032-L p=1/p=4, 3x500 device-FPS and board-wall-FPS procedure.
6. `test_data/`
   - Demo images.
7. `tools/`
   - Package/asset verification, SSH deployment, and benchmark helpers.

Compiler-stage success is recorded separately from board validation. A package directory must
not be treated as a board PASS without runtime evidence in `manifest.yaml`.
