#!/bin/bash
# trace_eval.sh TAG MANIFEST [MODEL]: the 65 earlier and 86 fresh knowledge questions with the
# graft's gate trace on, so the rows the graft fires on are known. Writes trace_eval_TAG.txt and
# trace_eval_TAG.out.
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
TAG=$1; G=$Q/manifests/$2.json; M=${3:-/home/matt/nemochonk-opt/stq-frontier/exactbanks.ninfer}
URL=http://127.0.0.1:8080
T=$Q/trace_eval_$TAG.txt
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
export NINFER_NANO_ONE_BANK=1
export NINFER_ENGRAM_TRACE=$T NINFER_ENGRAM_TRACE_H=$Q/trace_eval_${TAG}_h.bin
{
  echo "== trace_eval $TAG $M $(date +%T)"
  $B $M --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 \
    --expert-residency host --structured-output --spec none --prefill-chunk 256 --max-context 262144 \
    --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json --engram-graft $G > $Q/trace_eval_$TAG.log 2>&1 &
  pid=$!
  ok=0
  for i in $(seq 600); do
    curl -sf localhost:8080/health >/dev/null && { ok=1; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 1
  done
  if [ $ok = 1 ]; then
    python3 ~/engram-donor/eval_run.py $URL ~/engram-donor/eval_set.jsonl $Q/trace_eval_${TAG}_eval65.json
    python3 ~/engram-donor/eval_run.py $URL $Q/fresh/fresh_questions.jsonl $Q/trace_eval_${TAG}_fresh.json
  else
    echo "FAILED to start"
    grep ERROR $Q/trace_eval_$TAG.log | tail -3
  fi
  kill -TERM $pid 2>/dev/null
  while kill -0 $pid 2>/dev/null; do sleep 1; done
  sleep 3
  python3 - "$T" <<'PY'
import sys
rows = fires = 0
active = []
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    gate = float(line.split()[3])
    rows += 1
    if gate > 0:
        fires += 1
        active.append(gate)
print("evaluated rows", rows, "fires", fires,
      "mean active gate", round(sum(active) / max(len(active), 1), 6))
PY
} >> $Q/trace_eval_$TAG.out 2>&1
