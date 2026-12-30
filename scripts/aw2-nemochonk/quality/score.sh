#!/bin/bash
# score.sh TAG MODEL [extra flags...]: score MODEL against the preserved clean reference with
# top-5 margins (simdump5.py, margin.py) under the live serving flags plus the extra flags.
# Writes TAG.out next to the other quality logs.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
S=/home/matt/nemochonk-opt/stq-sim
TAG=$1; M=$2; shift 2
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
export NINFER_NANO_ONE_BANK=1
{
  echo "== $TAG $M $* $(date +%T)"
  $B $M --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency host --structured-output --spec none --prefill-chunk 256 --max-context 262144 \
    --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json --prompt-logprobs "$@" \
    > $Q/$TAG.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 600); do
    curl -sf localhost:8080/health >/dev/null && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    grep -E "engine \| Mistral 5|capacity \|" $Q/$TAG.log | sed -E 's/^.*INFO  //'
    python3 $Q/simdump5.py $Q/$TAG.json http://127.0.0.1:8080/v1 Mistral-5-Nano-95B-A7B-Unbound >> $Q/$TAG.log 2>&1
    python3 $Q/simdump5.py $Q/${TAG}_own.json http://127.0.0.1:8080/v1 Mistral-5-Nano-95B-A7B-Unbound own >> $Q/$TAG.log 2>&1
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
