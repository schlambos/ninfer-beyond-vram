#!/bin/bash
# Run run_speed.py with GPU state recorded immediately before and after the run.
set -euo pipefail
OUTDIR=$1
shift
mkdir -p "$(dirname "$OUTDIR")"
TMP=${OUTDIR}.gpu-start.$$
trap 'rm -f "$TMP"' EXIT
{
  printf 'command:'
  printf ' %q' "$@"
  printf '\n'
  date -u
  nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,utilization.memory,memory.used,memory.free --format=csv,noheader
} > "$TMP"
"$@" --outdir "$OUTDIR"
mv "$TMP" "$OUTDIR/gpu-start.txt"
{
  date -u
  nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,utilization.memory,memory.used,memory.free --format=csv,noheader
} > "$OUTDIR/gpu-end.txt"
trap - EXIT
