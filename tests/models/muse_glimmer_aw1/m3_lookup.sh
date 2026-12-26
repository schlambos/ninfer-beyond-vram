#!/bin/bash
# AW1 Glimmer M3 screen L: context-lookup drafting on Glimmer. Two prompts, because the mechanism
# only pays where the output repeats its input:
#   original  the sustained1024 prompt (free-form generation: the headline benchmark's shape)
#   copy      "repeat the passage below verbatim" (a copy-heavy case, reported separately)
# Every run is compared with its own plain greedy reference.
# Usage: m3_lookup.sh [BIN]
set -o pipefail
cd "$(dirname "$0")"
E=$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/lookup
mkdir -p $E
export BIN=${1:-/home/matt/ninfer-lab/build/glimmer-m2/apps/ninfer}
export OUT=$E NEW=1024 PCHUNK=512 CTX=131072
./telemetry.sh $E/telemetry.csv & TEL=$!; trap "kill $TEL" EXIT
fail=0; diffs=0
run() { echo "$(date +%T) $1"
        ./m2_probe.sh "$@" > /dev/null
        grep -q "^exit=0" "$OUT/$1.log" || { echo "STAGE FAILED: $1"; fail=1; }
        line=$(./m2_row.sh "$1" ${REF:-}); echo "$line | $(grep -E '^summary +(model elapsed|dflash2 rounds)' "$OUT/$1.log" | awk '{print $NF}' | tr '\n' ' ') | $(grep 'host rows:' "$OUT/$1.log" | grep -oE '[0-9.]+ GiB of weights read, [0-9.]+ s')"
        case "$line" in *": DIFF"*|*": EMPTY"*) diffs=1;; esac; }
AA=(--host-layers-from 0 --tensor-residency "attn_=device")

export PROMPT="Write a long, detailed numbered list of 120 short practical tips for organizing a home workshop, one tip per line, no introduction."
run orig-plain none 0 "${AA[@]}"
export REF=orig-plain
run orig-c5 dflash2 5 "${AA[@]}"
run orig-c5-l8-5  dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 5
run orig-c5-l8-15 dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 15
run orig-c5-l8-31 dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 31

export PROMPT="Repeat the following passage verbatim, exactly as written, with no commentary before or after it:

The workshop bench is the centre of every project. Keep its top clear, its edges square, and its
vices tight. A board that is not flat will mislead every cut that follows it, and a board that is
not square will compound the error at every joint. Check the top with a straightedge at the start
of each session, not once a year. When a board cups, plane it; when it twists, replace it. Store
the straightedge beside the saw so that checking is easier than skipping. Label the drawers by
contents, not by project. Return every tool to its shadow before the lights go off, and the next
morning starts at full speed instead of with a search."
run copy-plain none 0 "${AA[@]}"
export REF=copy-plain
run copy-c5 dflash2 5 "${AA[@]}"
run copy-c5-l8-5  dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 5
run copy-c5-l8-15 dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 15
run copy-c5-l8-31 dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 31
run copy-c5-l8-63 dflash2 5 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 63
run copy-l8-31-specnone none 0 "${AA[@]}" --lookup-ngram 8 --lookup-draft-tokens 31
[ $fail = 0 ] && [ $diffs = 0 ] && echo M3_LOOKUP_OK || echo "M3_LOOKUP_FAILED fail=$fail diffs=$diffs"
