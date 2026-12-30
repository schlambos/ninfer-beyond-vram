#!/bin/bash
# score_ref.sh TAG MODEL: MODEL scored under the reference's own launch flags on AW2 (disk
# experts, 65536 context, no device profile, no structured output, no single-bank switch, no
# graft), otherwise like score.sh. Writes TAG.out.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
S=/home/matt/nemochonk-opt/stq-sim
TAG=$1; M=$2
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
unset NINFER_NANO_ONE_BANK
{
  echo "== $TAG $M (reference flags) $(date +%T)"
  $B $M --model-id m --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency disk --max-context 65536 --spec none --prompt-logprobs > $Q/$TAG.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 900); do
    curl -sf localhost:8080/health >/dev/null && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    grep -E "engine \| Mistral 5|capacity \|" $Q/$TAG.log | sed -E 's/^.*INFO  //'
    python3 $Q/simdump5.py $Q/$TAG.json http://127.0.0.1:8080/v1 m >> $Q/$TAG.log 2>&1
    python3 $Q/simdump5.py $Q/${TAG}_own.json http://127.0.0.1:8080/v1 m own >> $Q/$TAG.log 2>&1
    echo "corpus:"
    python3 $Q/margin.py $S/ref_exact.json $Q/$TAG.json
    echo "own answers:"
    python3 $Q/margin.py $S/ref_exact_own.json $Q/${TAG}_own.json
  else
    echo "FAILED to start"
    grep ERROR $Q/$TAG.log | tail -3
  fi
  kill -TERM $pid 2>/dev/null
  while kill -0 $pid 2>/dev/null; do sleep 1; done
  sleep 3
} >> $Q/$TAG.out 2>&1
