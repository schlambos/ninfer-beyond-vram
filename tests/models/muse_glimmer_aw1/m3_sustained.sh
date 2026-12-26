#!/bin/bash
# AW1 Glimmer M3 screen S: the M3 candidate against the M2 build on the sustained1024 prompt, 1024
# tokens, chunk 512, all attention on the device. Both builds run the same placements and drafting;
# every run is compared with the plain greedy reference of its own build.
# Usage: m3_sustained.sh
set -o pipefail
cd "$(dirname "$0")"
E=$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/sustained
mkdir -p $E
export OUT=$E NEW=1024 PCHUNK=512 CTX=131072
export PROMPT="Write a long, detailed numbered list of 120 short practical tips for organizing a home workshop, one tip per line, no introduction."
./telemetry.sh $E/telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
fail=0; diffs=0
run() { echo "$(date +%T) $1 [${BIN##*/build/}]"
        ./m2_probe.sh "$@" > /dev/null
        grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }
        line=$(./m2_row.sh "$1" ${REF:-}); echo "$line | $(grep -E '^summary +(model elapsed|dflash2 rounds)' "$OUT/$1.log" | awk '{print $NF}' | tr '\n' ' ') | $(grep -E 'host rows' "$OUT/$1.log" | tr '\n' ' ')"
        case "$line" in *": DIFF"*|*": EMPTY"*) diffs=1;; esac; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")

# The M2 control, so the two builds are compared on the same day and the same thermals.
export BIN=/home/matt/ninfer-lab/build/glimmer-m2/apps/ninfer
run m2-plain none 0 "${AA[@]}"
export REF=m2-plain
run m2-c5 dflash2 5 "${AA[@]}"
run m2-t5 dflash2 5 "${AA[@]}" --draft-tree 5

export BIN=/home/matt/ninfer-lab/build/glimmer-m3/apps/ninfer
run m3-plain none 0 "${AA[@]}"
export REF=m3-plain
run m3-c5 dflash2 5 "${AA[@]}"
run m3-t5 dflash2 5 "${AA[@]}" --draft-tree 5
run m3-t5-again dflash2 5 "${AA[@]}" --draft-tree 5
# The layout control: the M3 build with M2's 144-byte execution view and M2's chain.
NINFER_HOST_ROWS_LAYOUT=interleaved144 run m3-c5-i144 dflash2 5 "${AA[@]}"
[ $fail = 0 ] && [ $diffs = 0 ] && echo M3_SUSTAINED_OK || echo "M3_SUSTAINED_FAILED fail=$fail diffs=$diffs"
exit $(( fail + diffs ))
