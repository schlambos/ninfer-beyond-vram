#!/usr/bin/env bash
# Precision Qwen4-35B-A3B launcher (Quadro RTX 3000 Mobile 6 GB, sm_75, i7-10750H).
# Promoted 2027-01-02: bin-exp-precision (sm_75 Strip4 T=8 down kernel, Q6KProxyHead
# target verify rescore, 32 MiB staging, dynamic round_columns=8 multi-stream draft cap).
#
# Profiles (override via QWEN4_PROFILE=fast|lossless|quad):
#   fast     (default): 2 streams @ 262K, top-6 + token-alpha -> 82.4 tok/s 5w mean
#                       (up to 98.3 tok/s code), 98.7 tok/s 2-stream agg, 15/15 eval, +0.8%/+1.0% PPL
#   lossless          : 2 streams @ 262K, full top-8 (13/13 SHA-256 bit-exact vs stock)
#                       -> 92.6 tok/s 2-stream agg (use QWEN4_MAX_CONCURRENCY=1 for 78.8 tok/s 5w mean)
#   quad              : 4 streams @ 65K + gdn-state-fp16, top-6 + alpha -> 134.3 tok/s 4-stream agg
#                       (set QWEN4_EXPERTS_PER_TOKEN=8 for 123.3 tok/s pure lossless 4-stream)
#
# NOTE (Precision laptop DPTF thermal rule): keep Intel HWP CPU governor on `powersave`
# with EPP `balance_performance`; forcing `performance` triggers Dell EC GPU throttling (4.5x drop).
set -euo pipefail

ROOT=/home/attila/ninfer-qwen
PROFILE="${QWEN4_PROFILE:-fast}"

# Proven sm_75 + VRAM + multi-stream runtime optimizations
export NINFER_Q6K_PROXY_TARGET="${NINFER_Q6K_PROXY_TARGET:-128}"
export NINFER_STAGING_MIB="${NINFER_STAGING_MIB:-32}"
export NINFER_DOWN_STRIP4_T8="${NINFER_DOWN_STRIP4_T8:-1}"
export NINFER_BATCH_ROUND_COLS="${NINFER_BATCH_ROUND_COLS:-8}"

case "$PROFILE" in
  fast)
    DEFAULT_CONC=2
    DEFAULT_CTX=262144
    DEFAULT_TOPK=6
    EXTRA_FLAGS=()
    ;;
  lossless)
    DEFAULT_CONC=2
    DEFAULT_CTX=262144
    DEFAULT_TOPK=8
    EXTRA_FLAGS=()
    ;;
  quad)
    DEFAULT_CONC=4
    DEFAULT_CTX=65536
    DEFAULT_TOPK=6
    EXTRA_FLAGS=(--gdn-state-fp16)
    ;;
  *)
    echo "Unknown QWEN4_PROFILE='$PROFILE' (expected: fast, lossless, quad)" >&2
    exit 2
    ;;
esac

CONC="${QWEN4_MAX_CONCURRENCY:-$DEFAULT_CONC}"
CTX="${QWEN4_MAX_CONTEXT:-$DEFAULT_CTX}"
TOPK="${QWEN4_EXPERTS_PER_TOKEN:-$DEFAULT_TOPK}"

if [ "$TOPK" != "8" ]; then
  EXTRA_FLAGS+=(--experts-per-token "$TOPK" --expert-token-alpha)
fi

exec "$ROOT/bin-exp-precision/ninfer-serve" \
  "$ROOT/models/qwen4-intel-speed/candidate-q6k-head.ninfer" \
  --ngram-table "$ROOT/models/qwen4/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer" \
  --ngram-residency disk \
  --model-id Qwen4-35B-A3B \
  --host "${QWEN4_BIND_HOST:-127.0.0.1}" \
  --port "${QWEN4_PORT:-8097}" \
  --max-context "$CTX" \
  --max-concurrency "$CONC" \
  --kv-dtype int8 \
  --qsa-indexer-dtype int8 \
  --kv-resident 8192 \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --spec mtp --draft-tokens 7 --draft-min-p 0.8 --lookup-ngram 8 --lookup-draft-tokens 7 \
  --structured-output \
  --device-profile auto \
  --device-profile-path "$ROOT/config/device-profiles.json" \
  "${EXTRA_FLAGS[@]}" \
  "$@"
