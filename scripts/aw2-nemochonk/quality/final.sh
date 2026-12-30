#!/bin/bash
# final.sh ARTIFACT MANIFEST [CHUNK] [off]: the chosen configuration measured the way the baseline
# was (batch2.sh): the 65 earlier and 86 fresh questions, speed, the decode-versus-scoring path
# check, similarity with top-5 margins, and the fresh-text and holdout perplexity. With "off" the
# graft is left out and only the two question sets run. Writes final.out / final_off.out.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
S=/home/matt/nemochonk-opt/stq-sim
URL=http://127.0.0.1:8080
M=$1; NAME=$2; CHUNK=${3:-256}; MODE=${4:-on}
OUT=$Q/final${MODE:+_$MODE}.out
G=""; [ "$MODE" = on ] && G="--engram-graft $Q/manifests/$NAME.json"
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
export NINFER_NANO_ONE_BANK=1
{
  echo "== final $M $NAME chunk $CHUNK graft $MODE $(date +%T)"
  $B $M --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency host --structured-output --spec none --prefill-chunk $CHUNK --max-context 262144 \
    --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json $G --prompt-logprobs \
    > $Q/final_$MODE.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 600); do
    curl -sf localhost:8080/health >/dev/null && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    grep -E "engine \| Mistral 5|capacity \|" $Q/final_$MODE.log | sed -E 's/^.*INFO  //'
    python3 ~/engram-donor/eval_run.py $URL ~/engram-donor/eval_set.jsonl $Q/final_${MODE}_eval65.json
    python3 ~/engram-donor/eval_run.py $URL $Q/fresh/fresh_questions.jsonl $Q/final_${MODE}_fresh_eval.json
    if [ "$MODE" = on ]; then
      python3 ~/nemochonk-opt/bench_quick.py $Q/final_$MODE.log 2 400 $URL/v1/chat/completions Mistral-5-Nano-95B-A7B-Unbound > $Q/final_bench.txt 2>&1
      tail -9 $Q/final_bench.txt
      python3 $Q/pathcheck.py $URL/v1 Mistral-5-Nano-95B-A7B-Unbound $Q/fresh/data/wikipedia_en/00.txt 300
      python3 $Q/pathcheck.py $URL/v1 Mistral-5-Nano-95B-A7B-Unbound $Q/fresh/data/code/01.txt 300
      python3 $Q/simdump5.py $Q/final.json $URL/v1 Mistral-5-Nano-95B-A7B-Unbound >> $Q/final_$MODE.log 2>&1
      python3 $Q/simdump5.py $Q/final_own.json $URL/v1 Mistral-5-Nano-95B-A7B-Unbound own >> $Q/final_$MODE.log 2>&1
      echo "corpus:"
      python3 $Q/margin.py $S/ref_exact.json $Q/final.json
      echo "own answers:"
      python3 $Q/margin.py $S/ref_exact_own.json $Q/final_own.json
    fi
  else
    echo "FAILED to start"
    grep ERROR $Q/final_$MODE.log | tail -3
  fi
  kill -TERM $pid 2>/dev/null
  while kill -0 $pid 2>/dev/null; do sleep 1; done
  sleep 3
  if [ "$MODE" = on ] && [ $ok = 1 ]; then
    bash $Q/pplq.sh fresh_final fresh $M $NAME
    bash $Q/pplq.sh ho_final ho $M $NAME
  fi
  echo "FINAL_DONE $MODE $(date +%T)"
} >> $OUT 2>&1
