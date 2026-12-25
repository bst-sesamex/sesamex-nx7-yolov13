简体中文 | [English](./README.md)

# tools — helper scripts

| script | purpose |
|---|---|
| `verify_models.py` | require complete NX-7100-D032-L n/s/l/x inventory and verify manifest SHA256 |
| `verify_assets.py` | verify pt/onnx SHA256 under `conversion/assets/` |
| `download_assets.sh` | asset-verification shortcut |
| `deploy_to_board.sh <ssh-host-or-alias> [chip]` | deploy through SSH and build the board demo |
| `benchmark_all.sh [chip] [loops]` | run all packages through `bsnn-sampbench` at p=1/p=4, 3x500 |

The deployment script accepts no password, writes no credential, and does not disable
`StrictHostKeyChecking`; authentication and host-key policy remain in the SSH configuration.

```bash
python3 tools/verify_models.py
python3 tools/verify_assets.py
bash tools/deploy_to_board.sh <board-host-or-ssh-alias> a2000l
# Deployment does not copy tools/ or evaluator/; copy them separately as needed:
scp -r tools evaluator <board-host-or-ssh-alias>:/userdata/nx7100-yolov13/
# On the board, from the deployment directory:
bash tools/benchmark_all.sh a2000l 500
```

Package completeness means the artifacts are present; it is not board runtime or numeric
validation PASS.
