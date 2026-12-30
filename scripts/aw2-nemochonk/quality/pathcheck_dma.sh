#!/bin/bash
# pathcheck_dma.sh ARTIFACT MANIFEST_TAG: the decode-versus-scoring check with every expert miss
# copied to the GPU, to see whether the decode path's divergence comes from CPU expert products.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
URL=http://127.0.0.1:8080
M=$1; G=$Q/manifests/$2.json
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
export NINFER_NANO_ONE_BANK=1
{
  echo "== pathcheck_dma $M $2 $(date +%T)"
  $B $M --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency host --structured-output --spec none --prefill-chunk 256 --max-context 262144 \
    --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json --engram-graft $G --prompt-logprobs \
    --expert-dma-share 1 > $Q/pathcheck_dma.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 600); do
    curl -sf localhost:8080/health >/dev/null && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    python3 $Q/pathcheck.py $URL/v1 Mistral-5-Nano-95B-A7B-Unbound $Q/fresh/data/wikipedia_en/00.txt 300
    python3 $Q/pathcheck.py $URL/v1 Mistral-5-Nano-95B-A7B-Unbound $Q/fresh/data/code/01.txt 300
  else
    echo "FAILED to start"
    grep ERROR $Q/pathcheck_dma.log | tail -3
  fi
  kill -TERM $pid 2>/dev/null
  while kill -0 $pid 2>/dev/null; do sleep 1; done
  sleep 3
} >> $Q/pathcheck_dma.out 2>&1
