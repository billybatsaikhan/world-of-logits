#!/usr/bin/env bash
# Usage: scripts/fetch.sh <user/kernel-slug>. Saves status, log and output files under results/<slug>/.
set -u
source "$(dirname "$0")/kag.sh"
SLUG="$1"; DIR="results/${SLUG#*/}"; mkdir -p "$DIR"
kag kernels status "$SLUG" | tee "$DIR/status.txt"
kag kernels output "$SLUG" -p "$DIR" -o | tail -20
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DIR/fetched_at.txt"
# keep the repo small: drop big binary outputs, keep the log, json, csv and png
find "$DIR" -name "*.npy" -delete
ls -la "$DIR"
# account overview: your most recently run kernels, to spot anything holding the GPU
mkdir -p results/_account
kag kernels list --mine --sort-by dateRun --page-size 10 > results/_account/recent_kernels.txt
