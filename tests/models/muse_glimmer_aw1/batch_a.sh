#!/bin/bash
# M2 batch A: placement screen at 131,072 context, DFlash2 x5, 512 greedy tokens; M1 regression.
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/probes
./telemetry.sh $E/probes/batch_a-telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
M1=$E/m1-clean-bin/ninfer
run() { echo "$(date +%T) start $1"; NEW=${NEW:-512} ./m2_probe.sh "$@" > /dev/null; ./m2_row.sh "$1" ${REF:-}; }
NEW=192 BIN=$M1 run a-m1-hl6-192 dflash2 5 --host-layers-from 6
NEW=192 NINFER_M1_PROMPT_ORDER=1 NINFER_STREAM_ROWS=256 REF=a-m1-hl6-192 run a-m2asm1-hl6-192 dflash2 5 --host-layers-from 6
run a-allattn-plain none 0 --host-layers-from 0 --tensor-residency "attn_=device"
REF=a-allattn-plain run a-hl6 dflash2 5 --host-layers-from 6
REF=a-allattn-plain run a-allattn dflash2 5 --host-layers-from 0 --tensor-residency "attn_=device"
REF=a-allattn-plain run a-hl9 dflash2 5 --host-layers-from 9
REF=a-allattn-plain run a-allattn-2 dflash2 5 --host-layers-from 0 --tensor-residency "attn_=device"
REF=a-allattn-plain run a-hl6-2 dflash2 5 --host-layers-from 6
echo BATCH_A_DONE
