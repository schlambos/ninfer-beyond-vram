#!/bin/bash
# M2 batch C: 512-token plain vs drafted, M2 all-attention (streamed and CPU prompt) and M1 control.
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/probes NEW=512
run() { ./m2_probe.sh "$@" > /dev/null; ./m2_row.sh "$1" ${REF:-}; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
run c-aa-plain none 0 "${AA[@]}"
REF=c-aa-plain run c-aa-d5 dflash2 5 "${AA[@]}"
NINFER_STREAM_ROWS=0 REF=c-aa-plain run c-aa-cpu-d5 dflash2 5 "${AA[@]}"
REF=c-aa-plain run c-aa-d5-nograph dflash2 5 "${AA[@]}" --no-cuda-graphs
NINFER_HOST_GPU_SHARE=0 REF=c-aa-plain run c-aa-d5-share0 dflash2 5 "${AA[@]}"
BIN=$E/m1-clean-bin/ninfer run c-m1-hl6-plain none 0 --host-layers-from 6
BIN=$E/m1-clean-bin/ninfer REF=c-m1-hl6-plain run c-m1-hl6-d5 dflash2 5 --host-layers-from 6
echo BATCH_C_DONE
