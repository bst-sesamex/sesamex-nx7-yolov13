简体中文 | [English](./README.md)

# conversion — export and compilation

The pipeline exports iMoonLab `.pt` checkpoints to one `[1,84,8400]` raw-head ONNX
and compiles it to an NX-7100-D032-L BSTNNX FP16 package with
`bst_ai_tools:2.2.0-a2000l`.

```
.pt --export_onnx_yolov13.py--> .onnx --compile.sh--> output/a2000l/<variant>/<variant>.tgz
```

| file | purpose |
|---|---|
| `export_onnx_yolov13.py` | n/s/l/x export, opset 13, 640x640, raw head |
| `rewrite_group_conv.py` | mathematically equivalent L group=4 to group=1 block-diagonal rewrite |
| `assets/pt/`, `assets/onnx/` | n/s/l/x upstream assets |
| `compile.sh` | NX-7100-D032-L FP16 batch compile; L automatically rewrites and uses `-salm auto` |

## Usage

```bash
python3 ../tools/verify_assets.py
bash compile.sh                         # all n/s/l/x
bash compile.sh yolov13n                # one ordinary model
bash compile.sh yolov13l                # L: temporary equivalent rewrite + SAL selection
# A fresh checkout includes n/s/x; extract only the five L runtime files:
tar -xzf output/a2000l/yolov13l/yolov13l.tgz -C ../model/a2000l \
    yolov13l/{metadata,weight_0,weight_1,low_level_dag_0,rvv_lib}.bin
python3 ../tools/verify_models.py --repo ..
```

The L package is built locally and not tracked by Git. Verify that package hashes match
`manifest.yaml` before comparing with the published board measurements.

Ordinary compile command:

```text
bst_run -m=<variant>.onnx -it=f16 -t=A2000L -sr -ss --no-color
```

L compile command:

```text
bst_run -m=yolov13l.onnx -it=f16 -t=A2000L -sr -ss -salm auto --no-color
```

`-it=f16` selects FP16 compilation. `-sr -ss` is compile-only, so simulation is explicitly
`SKIP`. Each package retains only five runtime files: `metadata.bin`, `weight_0.bin`,
`weight_1.bin`, `low_level_dag_0.bin`, and `rvv_lib.bin`.

## Output contract

| output | shape | contents |
|---|---|---|
| `output0` | `[1,84,8400]` | rows 0..3 are box(cx,cy,w,h), rows 4..83 are 80 class scores |

8400 is the sum of the 80x80, 40x40, and 20x20 feature-map points. CPU-side code performs
confidence filtering, NMS, and the inverse letterbox transform.

## Equivalent L rewrite

The original L graph contains a group=4 `/model.3/conv/Conv` with weight shape
`[256,64,3,3]`, which triggers E9002 in the NX-7100-D032-L toolchain. The script accepts and
rewrites only this unambiguous grouped Conv: it places the four group weights in the
diagonal blocks of a `[256,256,3,3]` dense weight, keeps cross-group elements zero, and
sets `group` to 1. The source ONNX is never overwritten; the rewritten graph is written
only to the temporary compile workspace. ONNX checker and FP32 equivalence checks are
required; this build measured MAE/max-absolute error 0 and cosine 1 on a random 640x640
input.

`manifest.yaml` records the selected SAL and each compiler stage. Compiler success is not
board validation; board raw MAE/cosine, FPS, and runtime status are documented separately.
