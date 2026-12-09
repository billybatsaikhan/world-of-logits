#!/usr/bin/env bash
# Usage: scripts/watch.sh <user/kernel-slug>. Polls every 5 minutes, posts progress every 15, fetches results at the end.
set -u
source "$(dirname "$0")/kag.sh"
SLUG="$1"; DIR="results/${SLUG#*/}"; mkdir -p "$DIR"
git config user.name "kaggle-bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
post() { git add results; git commit -q -m "$1" || true; for i in 1 2 3; do git pull -q --rebase || { git rebase --abort; git pull -q --rebase -X theirs; }; git push -q && break; sleep 5; done; }
deadline=$(( $(date +%s) + 330*60 )); n=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  st=$(kag kernels status "$SLUG")
  echo "$(date -u +%FT%TZ) $st" | tee -a "$DIR/run_status.txt"
  if echo "$st" | grep -qiE "complete|error|cancel|not found"; then break; fi
  if [ $((n % 3)) -eq 0 ]; then post "progress $SLUG"; fi
  n=$((n+1)); sleep 300
done
bash "$(dirname "$0")/fetch.sh" "$SLUG"
