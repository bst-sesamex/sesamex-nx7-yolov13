#!/bin/sh
# Run fixed sampbench trials over every package on the board.
# Run ON THE BOARD from the repository root after deployment.
set -eu
CHIP=${1:-a2000l}
LOOPS=${2:-500}
SB=${SB:-/userdata/bsnn/app/bsnn-sampbench}
TRIALS=${TRIALS:-3}
PARALLELS=${PARALLELS:-"1 4"}
OUT_DIR=${OUT_DIR:-/tmp/yolov13-sampbench-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT_DIR"

for d in model/$CHIP/*/; do
    [ -d "$d" ] || continue
    v=$(basename "$d")
    for p in $PARALLELS; do
        trial=1
        while [ "$trial" -le "$TRIALS" ]; do
            log="$OUT_DIR/${v}-p${p}-${trial}.log"
            echo "== $v p=$p trial=$trial loops=$LOOPS =="
            "$SB" -m "$d/metadata.bin" -l "$LOOPS" -p "$p" >"$log" 2>&1
            if grep -E "^IPS|^FPS" "$log"; then
                :
            else
                echo "[error] no FPS line in $log" >&2
                exit 1
            fi
            trial=$((trial + 1))
        done
    done
done
echo "logs: $OUT_DIR"
