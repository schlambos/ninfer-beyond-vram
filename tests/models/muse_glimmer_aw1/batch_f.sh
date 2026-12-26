#!/bin/bash
# M2 batch F: exactness matrix (chunk 512 everywhere), placement screen, M1 attribution. 512 tokens.
set -o pipefail
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/probes NEW=512 PCHUNK=512
./telemetry.sh $OUT/batch_f-telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
fail=0; diffs=0
run() { echo "$(date +%T) $1"; ./m2_probe.sh "$@" > /dev/null; grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }
        line=$(./m2_row.sh "$1" ${REF:-}); echo "$line"; case "$line" in *": DIFF"*|*": EMPTY"*) diffs=1;; esac; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
run f-aa-plain none 0 "${AA[@]}"
export REF=f-aa-plain
for w in 3 4 5 7 9 11 15; do run f-aa-c$w dflash2 $w "${AA[@]}"; done
for tr in 7 11 15 23 31; do run f-aa-t$tr dflash2 7 "${AA[@]}" --draft-tree $tr; done
ADAPT=1 run f-aa-adapt dflash2 15 "${AA[@]}"
run f-aa-c5-nograph dflash2 5 "${AA[@]}" --no-cuda-graph
NINFER_STREAM_ROWS=0 run f-aa-c5-cpuprompt dflash2 5 "${AA[@]}"
NINFER_STREAM_ROWS=0 REF= run f-aa-plain-cpuprompt none 0 "${AA[@]}"
REF=f-aa-plain-cpuprompt NINFER_STREAM_ROWS=0 run f-aa-c5-cpuprompt2 dflash2 5 "${AA[@]}"
# Placements: plain references are placement-independent (same bits), so all compare to f-aa-plain.
run f-hl6-c5 dflash2 5 --host-layers-from 6
run f-hl9-c5 dflash2 5 --host-layers-from 9
run f-glob-c5 dflash2 5 --host-layers-from 0 --tensor-residency "global:attn_=device"
# Attribution of the M1 -> M2 difference: M1 executable vs M2 in M1 prompt order, hl6.
REF= BIN=$E/m1-clean-bin/ninfer run f-m1-hl6-c5 dflash2 5 --host-layers-from 6
REF=f-m1-hl6-c5 NINFER_M1_PROMPT_ORDER=1 NINFER_STREAM_ROWS=256 run f-m2asm1-hl6-c5 dflash2 5 --host-layers-from 6
[ $fail = 0 ] && [ $diffs = 0 ] && echo BATCH_F_OK || echo "BATCH_F_FAILED fail=$fail diffs=$diffs"
