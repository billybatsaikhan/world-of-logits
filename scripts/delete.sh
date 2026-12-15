#!/usr/bin/env bash
# Usage: scripts/delete.sh <user/kernel-slug>. Deletes a Kaggle notebook, which also drops its queued runs.
set -u
source "$(dirname "$0")/kag.sh"
SLUG="$1"; mkdir -p results/_account
{ echo "$(date -u +%FT%TZ) delete $SLUG"; kag kernels delete "$SLUG" -y; } | tee -a results/_account/deletions.txt
