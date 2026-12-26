#!/bin/bash
# AW1 Glimmer M3 screen S: the M3 candidate against the AUTHORITATIVE M2 CLI on the sustained1024
# prompt, 1024 tokens, chunk 512, all attention on the device, same day and same thermals.
#   M2 control: /home/matt/ninfer-lab/bin-glimmer-m2/ninfer (4aadda7d..., the deployed release)
#   M3:         /home/matt/ninfer-lab/build/glimmer-m3/apps/ninfer
# Set SKIP_M2=1 to retain the already captured authoritative M2 controls and run only M3.
set -o pipefail
cd "$(dirname "$0")"
E=${M3_SCREEN_DIR:-$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/sustained}
mkdir -p $E
export OUT=$E NEW=1024 PCHUNK=512 CTX=131072
export PROMPT="Write a long, detailed numbered list of 120 short practical tips for organizing a home workshop, one tip per line, no introduction."
./telemetry.sh $E/telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
fail=0; diffs=0
run() { echo "$(date +%T) $1 [${BIN##*/ninfer-lab/}]"
        ./m2_probe.sh "$@" > /dev/null
        grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }
        line=$(./m2_row.sh "$1" ${REF:-})
        echo "$line"
        grep -E 'host rows|read by|whole matrix|FFN device loan|went back|tree-nodes' "$OUT/$1.log" | sed 's/^/    /'
        case "$line" in *": DIFF"*|*": EMPTY"*) diffs=1;; esac; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")

if [ "${SKIP_M2:-0}" != 1 ]; then
  export BIN=/home/matt/ninfer-lab/bin-glimmer-m2/ninfer
  run m2-plain none 0 "${AA[@]}"
  export REF=m2-plain
  run m2-c5 dflash2 5 "${AA[@]}"
fi

export BIN=/home/matt/ninfer-lab/build/glimmer-m3/apps/ninfer
run m3-plain none 0 "${AA[@]}"
export REF=m3-plain
run m3-c5 dflash2 5 "${AA[@]}"
run m3-t5 dflash2 5 "${AA[@]}" --draft-tree 5
run m3-t5-auto dflash2 5 "${AA[@]}" --draft-tree auto
# Track B: the KV page pool sized for the whole 131,072-token context, and the FFN device loan.
NINFER_FFN_LOAN_MIB=1400 run m3-t5-loan dflash2 5 "${AA[@]}" --draft-tree 5 --kv-page-budget 1716
[ $fail = 0 ] && [ $diffs = 0 ] && echo M3_SUSTAINED_OK || echo "M3_SUSTAINED_FAILED fail=$fail diffs=$diffs"
exit $(( fail + diffs ))
