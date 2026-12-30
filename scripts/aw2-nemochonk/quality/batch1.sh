#!/bin/bash
# batch1.sh: ungrafted exactbanks on AW2 under different scoring configurations, each scored
# against the preserved clean reference with simdump5.py and margin.py. Logs to batch1.out.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
M=/home/matt/nemochonk-opt/stq-frontier/exactbanks.ninfer
S=/home/matt/nemochonk-opt/stq-sim
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
export NINFER_NANO_ONE_BANK=1
run() {
  tag=$1; shift
  echo "== $tag $* $(date +%T)" >> $Q/batch1.out
  $B $M --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency host --structured-output --spec none --prefill-chunk 256 --max-context 262144 \
    --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json --prompt-logprobs "$@" \
    > $Q/$tag.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 600); do
    curl -sf localhost:8080/health >/dev/null && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    grep -E "engine \| Mistral 5|capacity \|" $Q/$tag.log | sed -E 's/^.*INFO  //' >> $Q/batch1.out
    python3 $Q/simdump5.py $Q/$tag.json http://127.0.0.1:8080/v1 Mistral-5-Nano-95B-A7B-Unbound >> $Q/$tag.log 2>&1
    python3 $Q/simdump5.py $Q/${tag}_own.json http://127.0.0.1:8080/v1 Mistral-5-Nano-95B-A7B-Unbound own >> $Q/$tag.log 2>&1
    echo "corpus:" >> $Q/batch1.out
    python3 $Q/margin.py $S/ref_exact.json $Q/$tag.json >> $Q/batch1.out 2>&1
    echo "own answers:" >> $Q/batch1.out
    python3 $Q/margin.py $S/ref_exact_own.json $Q/${tag}_own.json >> $Q/batch1.out 2>&1
  else
    echo "FAILED to start" >> $Q/batch1.out
    grep -E "ERROR" $Q/$tag.log | tail -3 >> $Q/batch1.out
  fi
  kill -TERM $pid 2>/dev/null
  while kill -0 $pid 2>/dev/null; do sleep 1; done
  sleep 3
}
: > $Q/batch1.out
run base256
run chunk4096 --prefill-chunk 4096
run chunk2048 --prefill-chunk 2048
run chunk1024 --prefill-chunk 1024
run chunk128 --prefill-chunk 128
run gpu256 --expert-dma-share 1
echo "BATCH1_DONE $(date +%T)" >> $Q/batch1.out
