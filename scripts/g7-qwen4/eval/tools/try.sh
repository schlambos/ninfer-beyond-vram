#!/usr/bin/env bash
# G7 Qwen4 optimization sprint: run one candidate configuration and bench it.
# usage: try.sh <tag> [extra ninfer-serve flags...]
# Env overrides: BIN PORT PLAN F_MODEL F_NGRAM F_NGRAMRES F_CTX F_CONC F_KVDTYPE
#                F_EXPRES F_EMBRES F_CACHE F_SPEC F_DRAFT F_MINP F_LOOKUP F_LOOKUPD
#                F_STRUCT F_PROFILEPATH
# Any F_* set to the literal string "-" drops that flag.
set -uo pipefail
TAG=$1; shift
EV=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-/home/matt/ninfer-lab/bin-qwen4-g7-opt/ninfer-serve}
M=/home/matt/ninfer-lab/models/qwen4
PORT=${PORT:-8080}
PLAN=${PLAN:-"short_prose_512,short_code_384,med_2k_384;short_prose_512,short_code_384,med_2k_384"}
RUN=$EV/runs/$TAG
mkdir -p "$RUN"
LOG=$RUN/server.log

F_MODEL=${F_MODEL:-$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer}
F_NGRAM=${F_NGRAM:-$M/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer}
F_NGRAMRES=${F_NGRAMRES:-disk}
F_CTX=${F_CTX:-262144}
F_CONC=${F_CONC:-1}
F_KVDTYPE=${F_KVDTYPE:-int8}
F_EXPRES=${F_EXPRES:-host}
F_EMBRES=${F_EMBRES:-host}
F_CACHE=${F_CACHE:-auto}
F_SPEC=${F_SPEC:-mtp}
F_DRAFT=${F_DRAFT:-7}
F_MINP=${F_MINP:-0.8}
F_LOOKUP=${F_LOOKUP:-8}
F_LOOKUPD=${F_LOOKUPD:-7}
F_STRUCT=${F_STRUCT:-1}
F_PROFILEPATH=${F_PROFILEPATH:-/home/matt/ninfer-lab/config/qwen4/device-profiles.json}

args=()
add() { if [ "$2" != "-" ]; then args+=("$1" "$2"); fi; }
addflag() { if [ "$2" != "-" ]; then args+=("$1"); fi; }

args+=("$F_MODEL")
add --ngram-table "$F_NGRAM"
add --ngram-residency "$F_NGRAMRES"
args+=(--model-id Qwen4-35B-A3B)
args+=(--host 127.0.0.1 --port "$PORT")
add --max-context "$F_CTX"
add --max-concurrency "$F_CONC"
add --kv-dtype "$F_KVDTYPE"
add --expert-residency "$F_EXPRES"
add --embedding-residency "$F_EMBRES"
add --expert-cache-mib "$F_CACHE"
add --spec "$F_SPEC"
add --draft-tokens "$F_DRAFT"
add --draft-min-p "$F_MINP"
add --lookup-ngram "$F_LOOKUP"
add --lookup-draft-tokens "$F_LOOKUPD"
if [ "$F_STRUCT" = "1" ]; then args+=(--structured-output); fi
args+=(--device-profile auto)
add --device-profile-path "$F_PROFILEPATH"

printf '%s\n' "FLAGS: ${args[*]} $*" > "$RUN/flags.txt"
nohup "$BIN" "${args[@]}" "$@" > "$LOG" 2>&1 &
PID=$!
echo "started pid $PID tag=$TAG"

ready=0
for i in $(seq 1 900); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 $PID 2>/dev/null; then
    echo "SERVER DIED after ${i}s"; tail -40 "$LOG"; exit 1
  fi
  sleep 1
done
if [ "$ready" != 1 ]; then echo "TIMEOUT waiting for ready"; tail -40 "$LOG"; kill $PID; exit 1; fi
echo "ready after ${i}s"

curl -s "http://127.0.0.1:$PORT/stats" > "$RUN/stats_start.json"
nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,clocks.sm,power.draw --format=csv > "$RUN/gpu_start.txt"
grep -E "expert cache|released|sparse-attention|CPU computes|engine ready|capacity \||warn|WARN" "$LOG" > "$RUN/startup.txt" || true

python3 "$EV/tools/qbench.py" --port "$PORT" --reqdir "$EV/requests" --outdir "$RUN/bench" --plan "$PLAN"

curl -s "http://127.0.0.1:$PORT/stats" > "$RUN/stats_end.json"
nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,clocks.sm,power.draw --format=csv > "$RUN/gpu_end.txt"

kill $PID 2>/dev/null
for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 1; done
kill -9 $PID 2>/dev/null
wait $PID 2>/dev/null
echo "done tag=$TAG"
