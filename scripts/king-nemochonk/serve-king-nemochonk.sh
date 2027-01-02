#!/usr/bin/env bash
# Parameterized launcher for NemoChonk Nano 95B-A7B Unbound (dense6) on 8 GB VRAM + 64 GB RAM
# desktop hosts (tested on RTX 3070 8 GB sm_86 + Ryzen 7 7800X3D AVX-512 + PCIe 4.0 x16).
#
# Usage:
#   NINFER_BIN=/path/to/ninfer-serve MODEL=/path/to/dense6.ninfer ./serve-king-nemochonk.sh [mtp128k|plain256k]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${NINFER_BIN:-$REPO_ROOT/build/apps/ninfer-serve}"
MODEL="${MODEL:?Set MODEL=/path/to/dense6.ninfer}"
TEMPLATE="${TEMPLATE:-$REPO_ROOT/tools/chat_templates/mistral5.jinja}"

PROFILE="${1:-mtp128k}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
PREFILL_CHUNK="${PREFILL_CHUNK:-1024}"
RESERVE="${THINKING_ANSWER_RESERVE:-256}"

case "$PROFILE" in
  mtp128k)
    CTX="${CTX:-131072}"
    SPEC="${SPEC:-mtp}"
    DRAFT_TOKENS="${DRAFT_TOKENS:-2}"
    LOOKUP_NGRAM="${LOOKUP_NGRAM:-0}"
    ;;
  plain256k)
    CTX="${CTX:-262144}"
    SPEC="${SPEC:-none}"
    DRAFT_TOKENS="${DRAFT_TOKENS:-0}"
    LOOKUP_NGRAM="${LOOKUP_NGRAM:-0}"
    ;;
  *)
    echo "usage: $0 [mtp128k|plain256k]" >&2
    exit 1
    ;;
esac

export NINFER_NANO_ONE_BANK=1

SPEC_ARGS=()
if [[ "$SPEC" == "none" ]]; then
  SPEC_ARGS=(--spec none)
else
  SPEC_ARGS=(--spec "$SPEC" --draft-tokens "$DRAFT_TOKENS")
  if [[ "$LOOKUP_NGRAM" != "0" ]]; then
    SPEC_ARGS+=(--lookup-ngram "$LOOKUP_NGRAM")
  fi
fi

exec "$BIN" \
  "$MODEL" \
  --model-id Mistral-5-Nano-95B-A7B-Unbound \
  --host "$HOST" --port "$PORT" \
  --max-concurrency 1 \
  --max-context "$CTX" \
  --kv-dtype fp8 \
  --expert-residency host \
  --prefill-chunk "$PREFILL_CHUNK" \
  --structured-output \
  --chat-template "$TEMPLATE" \
  --thinking-answer-reserve "$RESERVE" \
  "${SPEC_ARGS[@]}" \
  --no-webui
