#!/bin/bash
# AW1 Glimmer M2 probe: one greedy generation with a given binary, placement and drafting; token ids
# kept for exact comparison. Usage:
#   m2_probe.sh NAME SPEC DRAFT_TOKENS [extra ninfer args: --host-layers-from N --tensor-residency ...]
# Env: BIN (default the M2 build), OUT, CTX (131072), NEW (192), PROMPT, ADAPT, TIMEOUT.
set -u
NAME=$1; SPEC=$2; DT=$3; shift 3
BIN=${BIN:-/home/matt/ninfer-lab/build/glimmer-m2/apps/ninfer}
M=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-aw1.ninfer
OUT=${OUT:-/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z/probes}
mkdir -p "$OUT"
export NINFER_DEVICE_PROFILES=/home/matt/ninfer-lab/glimmer-run/device-profiles.json
export NINFER_HOST_ROWS_STATS=1
PROMPT=${PROMPT:-"Write a C++ function that returns the n-th Fibonacci number using an iterative loop, then explain its time complexity in two sentences."}
args=(--prompt "$PROMPT" --max-context "${CTX:-131072}" --max-new "${NEW:-192}" --reasoning-effort low
      --temperature 0 --prefill-chunk "${PCHUNK:-512}" --embedding-residency host --print-token-ids --chat-template /home/matt/ninfer-lab/glimmer-run/template-pinned.jinja)
if [ "$SPEC" = "dflash2" ]; then args+=(--spec dflash2 --draft-tokens "$DT"); [ -z "${ADAPT:-}" ] && args+=(--no-draft-probes); else args+=(--spec none); fi
{ echo "bin=$BIN sha=$(sha256sum "$BIN" | cut -c1-16) env: $(env | grep ^NINFER_ | tr '\n' ' ')"; echo "args: $*"; } > "$OUT/$NAME.log"
timeout "${TIMEOUT:-1200}" "$BIN" "$M" "${args[@]}" "$@" >> "$OUT/$NAME.log" 2>&1
rc=$?
echo "exit=$rc" >> "$OUT/$NAME.log"
exit "$rc"
