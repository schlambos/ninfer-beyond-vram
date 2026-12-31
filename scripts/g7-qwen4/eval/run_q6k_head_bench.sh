#!/bin/bash
# Build and run the donated standalone dense-vector benchmark on the real Qwen4 head.
set -euo pipefail
ROOT=/home/matt/ninfer-lab/src/qwen4-g7-opt
LAB=/home/matt/ninfer-lab
OUT=$LAB/evidence/qwen4-intel-speed-20261230/operator
BIN=$LAB/build/qwen4-g7-opt-sm75/standalone-bench/gguf_dense_vec_bench
GGUF=${RAON_GGUF:-$LAB/models/qwen4-ud35/gguf/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf}
SUFFIX=
OUTPUT=FP32
if [ "${GGUF_OUT_BF16:-0}" = 1 ]; then
  SUFFIX=-bf16
  OUTPUT=BF16
fi
mkdir -p "$OUT" "$(dirname "$BIN")"
cd "$ROOT"
printf '%s\n' "root=$ROOT" "binary=$BIN" "gguf=$GGUF" "output=$OUTPUT" "source=bench/ops/gguf_dense_vec/gguf_dense_vec_bench.cu" "variants=variants_t.inc" > "$OUT/q6k-head-command$SUFFIX.txt"
/usr/local/cuda-13.4/bin/nvcc \
  -DNINFER_SM8X_COMPAT=1 -DNINFER_TIER_TURING=1 "-DVARIANTS_INC=\"variants_t.inc\"" \
  -I bench/ops/gguf_dense_vec -I src/ops/linear/gguf \
  -I third_party/ggml-quants/include -I third_party/ggml-quants/src \
  -O3 -DNDEBUG -std=c++20 --generate-code='arch=compute_75,code=[sm_75]' \
  --extended-lambda -Xcudafe=--diag_suppress=177 \
  -x cu bench/ops/gguf_dense_vec/gguf_dense_vec_bench.cu -o "$BIN"
sha256sum "$BIN" "$GGUF" bench/ops/gguf_dense_vec/gguf_dense_vec_bench.cu \
  bench/ops/gguf_dense_vec/variants_t.inc > "$OUT/q6k-head-sha256$SUFFIX.txt"
for T in "$@"; do
  RAON_GGUF=$GGUF "$BIN" q6_head248320x2048 "$T" | tee "$OUT/q6k-head-T$T$SUFFIX.txt"
done
