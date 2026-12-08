#!/usr/bin/env bash
# Usage: scripts/run.sh <experiment dir>. Pushes the kernel to Kaggle, posts progress every 15 minutes, then fetches results.
# The GPU comes from <experiment dir>/accelerator.txt (NvidiaTeslaT4 if missing), e.g. NvidiaTeslaP100.
set -u
source "$(dirname "$0")/kag.sh"
EXP="$1"
SLUG=$(python -c "import json;print(json.load(open('$EXP/kernel-metadata.json'))['id'])")
ACC=$(cat "$EXP/accelerator.txt" 2>/dev/null || echo NvidiaTeslaT4)
DIR="results/${SLUG#*/}"; mkdir -p "$DIR"
git config user.name "kaggle-bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
post() { git add results; git commit -q -m "$1" || true; git pull -q --rebase || true; git push -q || true; }
{ echo "$(date -u +%FT%TZ) push $SLUG on $ACC"; kag kernels push -p "$EXP" --accelerator "$ACC"; } | tee "$DIR/push.txt"
post "push $SLUG on $ACC"
deadline=$(( $(date +%s) + 330*60 ))
n=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep 300; n=$((n+1))
  st=$(kag kernels status "$SLUG")
  echo "$(date -u +%FT%TZ) $st" | tee -a "$DIR/run_status.txt"
  if echo "$st" | grep -qiE "complete|error|cancel"; then break; fi
  if [ $((n % 3)) -eq 0 ]; then post "progress $SLUG"; fi
done
bash "$(dirname "$0")/fetch.sh" "$SLUG"
