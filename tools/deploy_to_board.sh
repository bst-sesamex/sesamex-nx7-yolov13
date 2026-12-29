#!/usr/bin/env bash
# Push runtime, model packages, and test data to an NX-7100-D032-M board.
#
# Usage:
#   bash tools/deploy_to_board.sh <board-host-or-ssh-alias> [a2000l]
#
# Authentication and host-key policy are intentionally delegated to the user's
# SSH configuration.  The script never accepts, stores, or prints passwords and
# does not disable StrictHostKeyChecking.
set -euo pipefail

BOARD=${1:?usage: deploy_to_board.sh <board-host-or-ssh-alias> [chip]}
CHIP=${2:-a2000l}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
REMOTE=/userdata/nx7100-yolov13

case "$CHIP" in
    a2000l) ;;
    *) echo "[error] unsupported chip: $CHIP (expected a2000l)" >&2; exit 2 ;;
esac

ssh_board() { ssh "$BOARD" "$@"; }

echo "[deploy] board=$BOARD chip=$CHIP -> $REMOTE"
ssh_board "mkdir -p $REMOTE/model/$CHIP $REMOTE/runtime $REMOTE/test_data"

model_archive="$(mktemp /tmp/y13_models_${CHIP}.XXXXXX.tgz)"
runtime_archive="$(mktemp /tmp/y13_runtime.XXXXXX.tgz)"
cleanup() { rm -f "$model_archive" "$runtime_archive"; }
trap cleanup EXIT

tar czf "$model_archive" -C "$REPO/model/$CHIP" .
scp "$model_archive" "$BOARD:/tmp/y13_models_$CHIP.tgz"
ssh_board "tar xzf /tmp/y13_models_$CHIP.tgz -C $REMOTE/model/$CHIP && rm /tmp/y13_models_$CHIP.tgz"

tar czf "$runtime_archive" -C "$REPO" runtime test_data
scp "$runtime_archive" "$BOARD:/tmp/y13_runtime.tgz"
ssh_board "tar xzf /tmp/y13_runtime.tgz -C $REMOTE && rm /tmp/y13_runtime.tgz"

ssh_board "cd $REMOTE/runtime/cpp && bash build.sh > /tmp/y13_build.log 2>&1 && tail -2 /tmp/y13_build.log"
echo "[deploy] done. On the board:"
echo "  cd $REMOTE/runtime/cpp && sh run_demo.sh $CHIP"
