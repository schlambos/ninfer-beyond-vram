#!/bin/bash
# M2 batch B: isolate plain vs drafted divergence by prompt route.
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/probes NEW=128
run() { NEW=${NEW} ./m2_probe.sh "$@" > /dev/null; ./m2_row.sh "$1" ${REF:-}; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
run b-aa-plain none 0 "${AA[@]}"
REF=b-aa-plain run b-aa-d5 dflash2 5 "${AA[@]}"
NINFER_STREAM_ROWS=0 run b-aa-cpu-plain none 0 "${AA[@]}"
NINFER_STREAM_ROWS=0 REF=b-aa-cpu-plain run b-aa-cpu-d5 dflash2 5 "${AA[@]}"
run b-hl6-plain none 0 --host-layers-from 6
REF=b-hl6-plain run b-hl6-d5 dflash2 5 --host-layers-from 6
echo BATCH_B_DONE
