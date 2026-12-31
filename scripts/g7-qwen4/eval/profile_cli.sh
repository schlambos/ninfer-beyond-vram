#!/bin/bash
# Profile one short greedy CLI generation with Nsight on G7.
set -euo pipefail
TAG=$1
ARTIFACT=$2
PROXY=$3
GRAPH_MODE=${4:-graph}
LAB=/home/matt/ninfer-lab
ROOT=$LAB/src/qwen4-g7-opt
OUT=$LAB/evidence/qwen4-intel-speed-20261230/profiles/$TAG
BIN=${NINFER_BIN:-$LAB/bin-qwen4-ud35/ninfer}
TABLE=$LAB/models/qwen4/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
PROFILE=$LAB/config/qwen4/device-profiles.json
REQUEST=$ROOT/scripts/g7-qwen4/eval/requests/short_prose_256.json
mkdir -p "$OUT"
printf '%s\n' "artifact=$ARTIFACT" "proxy=$PROXY" "graph_mode=$GRAPH_MODE" "binary=$BIN" "request=$REQUEST" > "$OUT/command.txt"
cd "$OUT"
export NINFER_Q6K_PROXY=$PROXY
export NINFER_DEVICE_PROFILES=$PROFILE
/usr/local/bin/nsys profile --trace=cuda,nvtx --cuda-graph-trace="$GRAPH_MODE" --force-overwrite=true --output="$OUT/profile" \
  "$BIN" "$ARTIFACT" \
  --messages "$REQUEST" --max-new 256 --temperature 0 \
  --ngram-table "$TABLE" --ngram-residency disk \
  --max-context 262144 --kv-dtype int8 \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --spec mtp --draft-tokens 7 --draft-min-p 0.8 --lookup-ngram 8 --lookup-draft-tokens 7 \
  > "$OUT/stdout.txt" 2> "$OUT/stderr.txt"
/usr/local/bin/nsys stats -r cuda_gpu_kern_sum -r cuda_gpu_mem_time_sum -r cuda_api_sum \
  --format column "$OUT/profile.nsys-rep" > "$OUT/stats.txt"
if [ "${SKIP_HASH:-0}" != 1 ]; then
  sha256sum "$ARTIFACT" "$BIN" "$OUT/profile.nsys-rep" > "$OUT/SHA256SUMS"
fi
