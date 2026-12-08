#!/usr/bin/env bash
# Usage: scripts/run.sh <experiment dir>. Pushes the kernel to Kaggle on a T4, waits, then fetches results.
set -u
source "$(dirname "$0")/kag.sh"
EXP="$1"
SLUG=$(python -c "import json,sys;print(json.load(open('$EXP/kernel-metadata.json'))['id'])")
kag kernels push -p "$EXP" --accelerator NvidiaTeslaT4 || exit 1
deadline=$(( $(date +%s) + 340*60 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep 300
  st=$(kag kernels status "$SLUG"); echo "$(date -u +%H:%M) $st"
  if echo "$st" | grep -qiE "complete|error|cancel"; then break; fi
done
bash "$(dirname "$0")/fetch.sh" "$SLUG"
