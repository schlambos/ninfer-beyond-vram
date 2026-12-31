#!/bin/bash
# Targeted validation of the integrated Qwen4 candidate on G7.
set -euo pipefail
LAB=/home/matt/ninfer-lab
ROOT=$LAB/src/qwen4-g7-opt
PY=$LAB/venv/bin/python
E=$LAB/evidence/qwen4-intel-speed-20261230
A=$LAB/models/qwen4-intel-speed/candidate-q6k-head.ninfer
B=$LAB/bin-qwen4-intel-speed/ninfer-serve
cd "$ROOT"
if pgrep -x ninfer-serve || pgrep -x ninfer; then
  printf '%s\n' 'another NInfer process is running' >&2
  exit 1
fi
"$PY" scripts/g7-qwen4/eval/run_generation.py --artifact "$A" --binary "$B" \
  --workloads "$E/inputs/workloads.json" --outdir "$E/generation-final-candidate-full" \
  --split final-candidate-full --q6k-proxy 0
"$PY" scripts/g7-qwen4/eval/run_generation.py --artifact "$A" --binary "$B" \
  --workloads "$E/inputs/workloads.json" --outdir "$E/generation-final-proposal-only" \
  --split final-proposal-only --q6k-proxy 1
"$PY" scripts/g7-qwen4/eval/compare_generations.py \
  --reference "$E/generation-integrated-candidate-full" \
  --incumbent "$E/generation-integrated-proposal-proxy" \
  --candidate-full "$E/generation-final-candidate-full" \
  --candidate-deployed "$E/generation-final-proposal-only" \
  --out "$E/final-generation-comparison.json"
export SKIP_HASH=1
NINFER_BIN=$LAB/bin-qwen4-full-proxy/ninfer scripts/g7-qwen4/eval/profile_cli.sh \
  full-layout-proposal-proxy-nodes "$A" 1 node
NINFER_BIN=$LAB/bin-qwen4-intel-speed/ninfer scripts/g7-qwen4/eval/profile_cli.sh \
  final-full-nodes "$A" 0 node
NINFER_BIN=$LAB/bin-qwen4-intel-speed/ninfer scripts/g7-qwen4/eval/profile_cli.sh \
  final-proposal-only-nodes "$A" 1 node
"$PY" scripts/g7-qwen4/eval/analyze_node_profiles.py \
  --profiles "$E/profiles" --out "$E/profiles/node-head-costs-final.json" \
  full-layout-proposal-proxy-nodes final-full-nodes final-proposal-only-nodes
