#!/bin/bash
# AW1 Glimmer M3 screen T: tree budget against chain width on the sustained1024 prompt, 1024 tokens,
# chunk 512, all attention on the device. Every run is compared with the plain greedy reference.
# Usage: m3_tree.sh [BIN]
set -o pipefail
cd "$(dirname "$0")"
E=$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/tree
mkdir -p $E
export BIN=${1:-/home/matt/ninfer-lab/build/glimmer-m3/apps/ninfer}
export OUT=$E NEW=1024 PCHUNK=512 CTX=131072
export PROMPT="Write a long, detailed numbered list of 120 short practical tips for organizing a home workshop, one tip per line, no introduction."
./telemetry.sh $E/telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
fail=0; diffs=0
run() { echo "$(date +%T) $1"
        ./m2_probe.sh "$@" > /dev/null
        grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }
        line=$(./m2_row.sh "$1" ${REF:-}); echo "$line | $(grep -E '^summary +(model elapsed|dflash2 rounds)' "$OUT/$1.log" | awk '{print $NF}' | tr '\n' ' ') | $(grep 'host rows:' "$OUT/$1.log" | grep -oE '[0-9.]+ GiB of weights read, [0-9.]+ s')"
        case "$line" in *": DIFF"*|*": EMPTY"*) diffs=1;; esac; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
run m3-plain none 0 "${AA[@]}"
export REF=m3-plain
run m3-c5 dflash2 5 "${AA[@]}"
run m3-t5 dflash2 5 "${AA[@]}" --draft-tree 5
run m3-t7 dflash2 7 "${AA[@]}" --draft-tree 7
run m3-t9 dflash2 9 "${AA[@]}" --draft-tree 9
run m3-t11 dflash2 11 "${AA[@]}" --draft-tree 11
run m3-c5-again dflash2 5 "${AA[@]}"
[ $fail = 0 ] && [ $diffs = 0 ] && echo M3_TREE_OK || echo "M3_TREE_FAILED fail=$fail diffs=$diffs"
