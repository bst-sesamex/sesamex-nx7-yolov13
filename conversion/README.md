[English](./README_en.md) | 简体中文

# conversion — 模型导出与编译

流程：iMoonLab `.pt` 导出单一 `[1,84,8400]` raw-head ONNX，再用
`bst_ai_tools:2.2.0-a2000l` 编译为 NX-7100-D032-M BSTNNX FP16 包。

```
.pt --export_onnx_yolov13.py--> .onnx --compile.sh--> output/a2000l/<variant>/<variant>.tgz
```

| 文件 | 说明 |
|---|---|
| `export_onnx_yolov13.py` | n/s/l/x 导出，opset 13、640×640、raw head |
| `rewrite_group_conv.py` | L 的 group=4→group=1 块对角数学等价改写 |
| `assets/pt/`、`assets/onnx/` | n/s/l/x 上游资产 |
| `compile.sh` | NX-7100-D032-M FP16 批量编译；L 自动 rewrite + `-salm auto` |

## 使用

```bash
python3 ../tools/verify_assets.py
bash compile.sh                         # 全部 n/s/l/x
bash compile.sh yolov13n                # 单个普通模型
bash compile.sh yolov13l                # L：临时等价改写，选择 SAL
# 新 checkout 自带 n/s/x；从编译归档仅提取 L 的五个 runtime 文件：
tar -xzf output/a2000l/yolov13l/yolov13l.tgz -C ../model/a2000l \
    yolov13l/{metadata,weight_0,weight_1,low_level_dag_0,rvv_lib}.bin
python3 ../tools/verify_models.py --repo ..
```

L 编译包是本地产物，不随 Git 交付。比对本次实测数据前，先运行校验脚本确认包哈希与
`manifest.yaml` 一致。

普通编译命令：

```text
bst_run -m=<variant>.onnx -it=f16 -t=A2000L -sr -ss --no-color
```

L 使用：

```text
bst_run -m=yolov13l.onnx -it=f16 -t=A2000L -sr -ss -salm auto --no-color
```

`-it=f16` 表示 FP16 编译；`-sr -ss` 是 compile-only，simulation 明确为 `SKIP`。
每个正式包只保留五个 runtime 文件：`metadata.bin`、`weight_0.bin`、`weight_1.bin`、
`low_level_dag_0.bin`、`rvv_lib.bin`。

## 输出合同

| 输出 | 形状 | 内容 |
|---|---|---|
| `output0` | `[1,84,8400]` | 0..3 为 box(cx,cy,w,h)，4..83 为 80 类分数 |

8400 是 80×80、40×40、20×20 三层特征图点数之和。CPU 侧执行置信度过滤、NMS
和 letterbox 逆变换。

## L 等价改写

原始 L 图的 `/model.3/conv/Conv` 为 group=4，权重 `[256,64,3,3]`，在 NX-7100-D032-M
工具链上触发 E9002。脚本只接受且只改写这一个明确的 grouped Conv：将原四组权重
放进 `[256,256,3,3]` 的对角块，跨组元素保持零，并把 `group` 设为 1。原始 ONNX
不覆盖，改写图只写入编译临时工作目录。改写前后须通过 ONNX checker 和 FP32 等价
检查；本轮随机 640×640 输入的 MAE/max-abs 为 0、cosine 为 1。

`manifest.yaml` 记录本轮选中的 SAL 和每个编译阶段。编译成功不代表板端验证完成；
板端 raw MAE/cosine、FPS 和 runtime 状态见仓库顶层文档与 evaluator。
