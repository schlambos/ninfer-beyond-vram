#!/bin/bash
# AW1 Glimmer probe: one greedy generation with the given placement and drafting, its token ids
# saved for replay comparison, the summary kept. Usage:
#   glimmer_probe.sh NAME HOST_LAYERS_FROM SPEC DRAFT_TOKENS [extra args...]
# SPEC: none|dflash2. DRAFT_TOKENS ignored for none. Writes $OUT/NAME.{log,ids}.
set -u
NAME=$1; HL=$2; SPEC=$3; DT=$4; shift 4
BIN=/home/matt/ninfer-lab/build/glimmer-base/apps/ninfer
M=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-aw1.ninfer
OUT=/home/matt/ninfer-lab/evidence/glimmer-20261225/probes
mkdir -p "$OUT"
export NINFER_DEVICE_PROFILES=/home/matt/ninfer-lab/glimmer-run/device-profiles.json
export NINFER_HOST_ROWS_STATS=1
PROMPT=${PROMPT:-"Write a C++ function that returns the n-th Fibonacci number using an iterative loop, then explain its time complexity in two sentences."}
args=(--prompt "$PROMPT" --max-context "${CTX:-8192}" --max-new "${NEW:-128}" --reasoning-effort low
      --temperature 0 --embedding-residency host --print-token-ids --chat-template /home/matt/ninfer-lab/glimmer-run/template-pinned.jinja)
[ "$HL" != "none" ] && args+=(--host-layers-from "$HL")
if [ "$SPEC" = "dflash2" ]; then args+=(--spec dflash2 --draft-tokens "$DT"); [ -z "${ADAPT:-}" ] && args+=(--no-draft-probes); else args+=(--spec none); fi
timeout "${TIMEOUT:-900}" "$BIN" "$M" "${args[@]}" "$@" > "$OUT/$NAME.log" 2>&1
echo "exit=$?" >> "$OUT/$NAME.log"
grep -E "^summary +(decode speed|prefill speed|gpu weights used|free after startup|planned device total)|host rows:|draft|accept|exit=" "$OUT/$NAME.log" | head -20
