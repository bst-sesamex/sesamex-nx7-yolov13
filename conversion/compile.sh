#!/usr/bin/env bash
# Compile YOLOv13 ONNX models to BSTNNX FP16 packages for NX-7100-D032-L.
#
# Usage:
#   bash compile.sh                         # all n/s/l/x variants
#   bash compile.sh yolov13s                # one variant
#   bash compile.sh "" /path/to/onnx-dir    # all variants from another directory
#
# yolov13l is compiled from a temporary, mathematically equivalent group=1
# block-diagonal rewrite.  The source ONNX remains unchanged in assets/onnx.
set -euo pipefail

ONLY=${1:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONNX_DIR=${2:-$HERE/assets/onnx}
WORKSPACE=${WORKSPACE:-/tmp/y13_compile}
IMAGE=bst_ai_tools:2.2.0-a2000l
DOCKER_CMD=${DOCKER_CMD:-docker}
CHIP=A2000L

shopt -s nullglob
files=("$ONNX_DIR"/yolov13*.onnx)
if [[ -n "$ONLY" ]]; then
    MODELS=("$ONLY")
else
    MODELS=()
    for f in "${files[@]}"; do
        MODELS+=("$(basename "$f" .onnx)")
    done
    mapfile -t MODELS < <(printf '%s\n' "${MODELS[@]}" | sort -u)
fi
[[ ${#MODELS[@]} -gt 0 && -n "${MODELS[0]}" ]] || {
    echo "[error] no yolov13*.onnx under $ONNX_DIR" >&2
    exit 1
}

mkdir -p "$WORKSPACE" "$WORKSPACE/result_${CHIP}"
for m in "${MODELS[@]}"; do
    src="$ONNX_DIR/$m.onnx"
    [[ -f "$src" ]] || { echo "[error] missing $src" >&2; exit 1; }
    if [[ "$m" == yolov13l ]]; then
        echo "[rewrite] $src -> $WORKSPACE/$m.onnx"
        python3 "$HERE/rewrite_group_conv.py" "$src" "$WORKSPACE/$m.onnx" \
            > "$WORKSPACE/rewrite_${m}.json"
    else
        cp -f "$src" "$WORKSPACE/$m.onnx"
    fi
done

fail=0
for m in "${MODELS[@]}"; do
    log="$WORKSPACE/log_${CHIP}_${m}.txt"
    rm -rf "$WORKSPACE/result_${CHIP}/$m"
    extra=""
    [[ "$m" == yolov13l ]] && extra="-salm auto"
    echo "[compile] $CHIP $m $extra"
    if "$DOCKER_CMD" run --rm --network host \
            -v "$WORKSPACE:/workspace" \
            -v "$WORKSPACE/result_${CHIP}:/workspace/ai_toolchain_result" \
            "$IMAGE" bash -c \
            "cd /workspace && bst_run -m=${m}.onnx -it=f16 -t=${CHIP} -sr -ss ${extra} --no-color" \
            > "$log" 2>&1; then
        echo "  -> PASS ($log)"
    else
        echo "  -> FAIL (see $log)"
        grep -E "FAILED|Failed stage|ERROR|E[0-9]{4}" "$log" | head -8 || true
        fail=$((fail + 1))
    fi
done

echo "[done] failures: $fail"
dst="$HERE/output/${CHIP,,}"
mkdir -p "$dst"
for m in "${MODELS[@]}"; do
    if [[ -d "$WORKSPACE/result_${CHIP}/$m" ]]; then
        rm -rf "$dst/$m"
        cp -r "$WORKSPACE/result_${CHIP}/$m" "$dst/$m"
    fi
done
echo "[done] packages in $dst/"
exit "$fail"
