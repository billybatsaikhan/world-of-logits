#!/usr/bin/env bash
# One quick status check of every kernel listed in control/check.txt (one user/slug per line).
# A finished kernel gets its results fetched and is removed from the list.
set -u
source "$(dirname "$0")/kag.sh"
touch control/check.txt
for SLUG in $(grep -v '^#' control/check.txt | tr -d '\r' | awk 'NF'); do
  DIR="results/${SLUG#*/}"; mkdir -p "$DIR"
  st=$(kag kernels status "$SLUG")
  echo "$(date -u +%FT%TZ) $st" | tee -a "$DIR/check_status.txt"
  if echo "$st" | grep -qiE "complete|error|cancel|not found"; then
    bash "$(dirname "$0")/fetch.sh" "$SLUG"
    grep -vxF "$SLUG" control/check.txt > control/check.tmp; mv control/check.tmp control/check.txt
  fi
done
