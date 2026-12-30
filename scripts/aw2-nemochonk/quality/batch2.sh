#!/bin/bash
# batch2.sh: the live configuration on the fresh material (graft on and off), its speed, the
# decode-versus-scoring path check, the same artifact's similarity with top-5 margins, and the
# perplexity of the fresh texts and of the graft holdout. Logs to batch2.out.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
M=/home/matt/nemochonk-opt/stq-frontier/exactbanks.ninfer
S=/home/matt/nemochonk-opt/stq-sim
G=/home/matt/nemochonk-opt/stq-graft/manifests/t650_cf010.json
URL=http://127.0.0.1:8080
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
export NINFER_NANO_ONE_BANK=1
: > $Q/batch2.out
start() {
  log=$1; shift
  $B $M --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency host --structured-output --spec none --prefill-chunk 256 --max-context 262144 \
    --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json "$@" > $log 2>&1 &
  pid=$!
  for i in $(seq 600); do
    curl -sf localhost:8080/health >/dev/null && return 0
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  echo "FAILED to start $log" >> $Q/batch2.out
  grep ERROR $log | tail -3 >> $Q/batch2.out
  return 1
}
stop() { kill -TERM $pid 2>/dev/null; while kill -0 $pid 2>/dev/null; do sleep 1; done; sleep 3; }

if start $Q/live.log --engram-graft $G --prompt-logprobs; then
  echo "== live grafted $(date +%T)" >> $Q/batch2.out
  python3 ~/engram-donor/eval_run.py $URL $Q/fresh/fresh_questions.jsonl $Q/fresh_live_eval.json >> $Q/batch2.out 2>&1
  python3 ~/engram-donor/eval_run.py $URL ~/engram-donor/eval_set.jsonl $Q/live_eval65.json >> $Q/batch2.out 2>&1
  python3 ~/nemochonk-opt/bench_quick.py $Q/live.log 2 400 $URL/v1/chat/completions Mistral-5-Nano-95B-A7B-Unbound > $Q/live_bench.txt 2>&1
  tail -9 $Q/live_bench.txt >> $Q/batch2.out
  python3 $Q/pathcheck.py $URL/v1 Mistral-5-Nano-95B-A7B-Unbound $Q/fresh/data/wikipedia_en/00.txt 300 >> $Q/batch2.out 2>&1
  python3 $Q/pathcheck.py $URL/v1 Mistral-5-Nano-95B-A7B-Unbound $Q/fresh/data/code/01.txt 300 >> $Q/batch2.out 2>&1
  python3 $Q/simdump5.py $Q/live.json $URL/v1 Mistral-5-Nano-95B-A7B-Unbound >> $Q/live.log 2>&1
  python3 $Q/simdump5.py $Q/live_own.json $URL/v1 Mistral-5-Nano-95B-A7B-Unbound own >> $Q/live.log 2>&1
  echo "corpus:" >> $Q/batch2.out
  python3 $Q/margin.py $S/ref_exact.json $Q/live.json >> $Q/batch2.out 2>&1
  echo "own answers:" >> $Q/batch2.out
  python3 $Q/margin.py $S/ref_exact_own.json $Q/live_own.json >> $Q/batch2.out 2>&1
  stop
fi
if start $Q/live_off.log --prompt-logprobs; then
  echo "== live ungrafted $(date +%T)" >> $Q/batch2.out
  python3 ~/engram-donor/eval_run.py $URL $Q/fresh/fresh_questions.jsonl $Q/fresh_live_off_eval.json >> $Q/batch2.out 2>&1
  python3 ~/engram-donor/eval_run.py $URL ~/engram-donor/eval_set.jsonl $Q/live_off_eval65.json >> $Q/batch2.out 2>&1
  stop
fi
bash $Q/pplq.sh fresh_live fresh $M live >> $Q/batch2.out 2>&1
bash $Q/pplq.sh fresh_live_off fresh $M >> $Q/batch2.out 2>&1
bash $Q/pplq.sh ho_live ho $M live >> $Q/batch2.out 2>&1
bash $Q/pplq.sh ho_live_off ho $M >> $Q/batch2.out 2>&1
echo "BATCH2_DONE $(date +%T)" >> $Q/batch2.out
