[English](./README_en.md) | 简体中文

# tools — 辅助脚本

| 脚本 | 用途 |
|---|---|
| `verify_models.py` | 要求 NX-7100-D032-M 的 n/s/l/x 四个包完整，并校验 manifest SHA256 |
| `verify_assets.py` | 校验 `conversion/assets/` 的 pt/onnx SHA256 |
| `download_assets.sh` | 资产校验快捷入口 |
| `deploy_to_board.sh <ssh-host-or-alias> [chip]` | 通过 SSH key/alias 推包并在板端编译 demo |
| `benchmark_all.sh [chip] [loops]` | 板端全部包 p=1/p=4、3×500 `bsnn-sampbench` |

部署脚本不接受密码、不写入凭据，也不关闭 `StrictHostKeyChecking`；认证和 host-key
策略由 SSH 配置负责。

```bash
python3 tools/verify_models.py
python3 tools/verify_assets.py
bash tools/deploy_to_board.sh <board-host-or-ssh-alias> a2000l
# 部署脚本不复制 tools/、evaluator/；需要时单独复制：
scp -r tools evaluator <board-host-or-ssh-alias>:/userdata/nx7100-yolov13/
# 在板端部署目录运行：
bash tools/benchmark_all.sh a2000l 500
```

包完整性只代表 package 可用，不代表板端 runtime 或数值验证 PASS。
