#!/bin/bash
# M2 batch E: is the plain/drafted difference the prompt chunk size? Matched chunks, 512 tokens.
set -o pipefail
cd "$(dirname "$0")"
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z
export OUT=$E/probes NEW=512
fail=0
run() { ./m2_probe.sh "$@" > /dev/null; grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }; ./m2_row.sh "$1" ${REF:-}; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")
run e-aa-plain-c512 none 0 "${AA[@]}" --prefill-chunk 512
REF=e-aa-plain-c512 run e-aa-d5-c512 dflash2 5 "${AA[@]}" --prefill-chunk 512
BIN=$E/m1-clean-bin/ninfer run e-m1-plain-c1024 none 0 --host-layers-from 6 --prefill-chunk 1024
BIN=$E/m1-clean-bin/ninfer REF=e-m1-plain-c1024 run e-m1-d5-c1024 dflash2 5 --host-layers-from 6 --prefill-chunk 1024
[ $fail = 0 ] && echo BATCH_E_OK || echo BATCH_E_FAILED
