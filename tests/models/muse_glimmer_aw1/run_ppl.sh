#!/bin/bash
# AW1 Glimmer perplexity reference (wikitext-40k, ctx 4096, stride 2048) with the wide-prefill
# streaming path on and off: the same NLL proves the streamed pass is the device route's bits.
cd /home/matt/ninfer-lab/glimmer-run
G=/home/matt/ninfer-lab/glimmer-run
while ! grep -q THERMAL_DONE $G/thermal.out 2>/dev/null; do sleep 15; done
E=/home/matt/ninfer-lab/evidence/glimmer-20261225/ppl
mkdir -p $E
export NINFER_DEVICE_PROFILES=$G/device-profiles.json
M=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-aw1.ninfer
T=/home/matt/ninfer-lab/evidence/20261223T102533Z/infer/wikitext-40k.txt
PPL=/home/matt/ninfer-lab/build/glimmer-base/apps/ninfer-perplexity
for v in "stream NINFER_STREAM_ROWS=256" "cpu NINFER_STREAM_ROWS=0"; do
  set -- $v
  start=$(date +%s)
  env $2 timeout 5400 $PPL $M --text $T --context 4096 --stride 2048 --embedding-residency host \
    --host-layers-from 10 --output $E/$1 > $E/$1.log 2>&1
  echo "$1: exit=$? $(( $(date +%s) - start ))s $(grep -iE "mean_nll|perplexity|scored" $E/$1.log | tail -3 | tr '\n' ' ')"
done
echo PPL_DONE
