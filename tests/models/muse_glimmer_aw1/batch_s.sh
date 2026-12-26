#!/bin/bash
# M2 batch S: sustained1024 prompt, 1024 tokens, chunk 512, fans at max (owner's request 26 Dec).
# Placement and draft-width screen on the sustained case; plain reference for exactness.
set -o pipefail
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/sustained NEW=1024 PCHUNK=512
export PROMPT="Write a long, detailed numbered list of 120 short practical tips for organizing a home workshop, one tip per line, no introduction."
mkdir -p $OUT
./telemetry.sh $OUT/telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
fail=0; diffs=0
run() { echo "$(date +%T) $1"; ./m2_probe.sh "$@" > /dev/null; grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }
        line=$(./m2_row.sh "$1" ${REF:-}); echo "$line | $(grep -E '^summary +(model elapsed|dflash2 rounds)' $OUT/$1.log | awk '{print $NF}' | tr '\n' ' ') | $(grep 'host rows:' $OUT/$1.log | grep -oE '[0-9.]+ GiB of weights read, [0-9.]+ s')"
        case "$line" in *": DIFF"*|*": EMPTY"*) diffs=1;; esac; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
run s-aa-plain none 0 "${AA[@]}"
export REF=s-aa-plain
run s-aa-c5 dflash2 5 "${AA[@]}"
run s-hl6-c5 dflash2 5 --host-layers-from 6
run s-aa-c4 dflash2 4 "${AA[@]}"
run s-aa-c7 dflash2 7 "${AA[@]}"
run s-aa-t7 dflash2 7 "${AA[@]}" --draft-tree 7
NINFER_HOST_GPU_SHARE=0 run s-aa-c5-share0 dflash2 5 "${AA[@]}"
NINFER_HOST_GPU_SHARE=0.13 run s-aa-c5-share13 dflash2 5 "${AA[@]}"
NINFER_HOST_ROWS_THREADS=16 run s-aa-c5-t16 dflash2 5 "${AA[@]}"
run s-aa-c5-again dflash2 5 "${AA[@]}"
REF= BIN=$E/m1-clean-bin/ninfer run s-m1-hl6-c5 dflash2 5 --host-layers-from 6 --prefill-chunk 512
[ $fail = 0 ] && [ $diffs = 0 ] && echo BATCH_S_OK || echo "BATCH_S_FAILED fail=$fail diffs=$diffs"
