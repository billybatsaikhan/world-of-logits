#!/usr/bin/env bash
# Usage: scripts/run.sh <experiment dir>. Pushes the kernel to Kaggle, then watches it with watch.sh.
# The GPU comes from <experiment dir>/accelerator.txt (NvidiaTeslaT4 if missing).
set -u
source "$(dirname "$0")/kag.sh"
EXP="$1"
SLUG=$(python -c "import json;print(json.load(open('$EXP/kernel-metadata.json'))['id'])")
ACC=$(cat "$EXP/accelerator.txt" 2>/dev/null || echo NvidiaTeslaT4)
DIR="results/${SLUG#*/}"; mkdir -p "$DIR"
out=$(kag kernels push -p "$EXP" --accelerator "$ACC" 2>&1)
echo "$(date -u +%FT%TZ) push $SLUG on $ACC"$'\n'"$out" | tee "$DIR/push.txt"
if ! echo "$out" | grep -qi "successfully pushed"; then echo "push failed, not watching"; exit 1; fi
exec bash "$(dirname "$0")/watch.sh" "$SLUG"
