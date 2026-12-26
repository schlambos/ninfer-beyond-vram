#!/bin/bash
# M2 batch D: which verification route breaks plain == drafted at 512 tokens (all-attention).
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/probes NEW=512
run() { ./m2_probe.sh "$@" > /dev/null; ./m2_row.sh "$1" ${REF:-}; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
export REF=c-aa-plain
NINFER_HOST_ROWS_TILED=0 run d-aa-d5-untiled dflash2 5 "${AA[@]}"
run d-aa-d1 dflash2 1 "${AA[@]}"
run d-aa-d3 dflash2 3 "${AA[@]}"
run d-aa-d5-nograph dflash2 5 "${AA[@]}" --no-cuda-graph
REF= run d-aa-plain-nograph none 0 "${AA[@]}" --no-cuda-graph
REF=c-aa-plain NINFER_HOST_ROWS=0 run d-aa-d5-gpumapped dflash2 5 "${AA[@]}"
echo BATCH_D_DONE
