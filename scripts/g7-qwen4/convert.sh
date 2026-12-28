#!/bin/bash
set -euo pipefail
L=$HOME/ninfer-lab
M=$L/models/qwen4-ud35
cd "$L/src/qwen4-g7-opt"
py=$L/venv/bin/python
root=$L/models/qwen4
if (( $# == 0 )); then set -- IQ2_S; fi
mkdir -p "$M/conv"
for q in "$@"; do
  model=$M/Qwen4-35B-A3B-UD3.5-$q-ninfer-v4.ninfer
  test ! -e "$model"
  "$py" -m tools.convert --model "$M/qwen4-release" --recipe qwen3_8_flash_next_gguf \
    --components text,vision,mtp --artifact-version 4 \
    --source gguf="$M/gguf/UD-$q/Qwen4-35B-A3B-UD-$q-00001-of-00002.gguf" \
    --source ngram="$root/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer" \
    --source vision="$M/gguf/mmproj-BF16.gguf" --device cpu --rows-per-chunk 65536 \
    --name "qwen4-35b-a3b-ud35-${q,,}" --proposal --out "$model" > "$M/conv/$q.log" 2>&1 ||
    { tail -16 "$M/conv/$q.log"; exit 1; }
  tail -1 "$M/conv/$q.log"
done
