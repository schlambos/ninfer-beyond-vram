#!/usr/bin/env bash
# G7 Qwen4-35B-A3B engineered Q6_K heads with full target scoring and proposal-only proxy.
set -euo pipefail
M=/home/matt/ninfer-lab/models/qwen4
exec /home/matt/ninfer-lab/bin-qwen4-intel-speed/ninfer-serve \
  /home/matt/ninfer-lab/models/qwen4-intel-speed/candidate-q6k-head.ninfer \
  --ngram-table $M/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer \
  --ngram-residency disk \
  --model-id Qwen4-35B-A3B \
  --host "${QWEN4_BIND_HOST:-127.0.0.1}" --port 8080 \
  --max-context 262144 --max-concurrency 1 \
  --kv-dtype int8 \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --spec mtp --draft-tokens 7 --draft-min-p 0.8 --lookup-ngram 8 --lookup-draft-tokens 7 \
  --structured-output \
  --device-profile auto --device-profile-path /home/matt/ninfer-lab/config/qwen4/device-profiles.json \
  "$@"
