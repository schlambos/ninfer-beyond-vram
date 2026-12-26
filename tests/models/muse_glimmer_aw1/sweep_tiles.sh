#!/bin/bash
# Build the tiled Q4_K gate standalone per register-tile shape, memcmp it against gguf_cpu_rows,
# and time it on 16 threads. Shapes: ROWSxTOKENS.
set -u
cd /home/matt/ninfer-lab/src/glimmer-aw1
B=/home/matt/ninfer-lab/build/glimmer-test
G=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
OUT=/home/matt/ninfer-lab/evidence/glimmer-20261225/tile-sweep
mkdir -p $OUT
cp $B/src/ops/libninfer_ops.a $OUT/ops_notiled.a
ar d $OUT/ops_notiled.a gguf_cpu_q4k_tiled.cpp.o 2>/dev/null
INC="-I/home/matt/ninfer-lab/src/glimmer-aw1/src/ops/moe_experts -Iinclude -Isrc -Ithird_party/ggml-quants/src -isystem /usr/local/cuda-13.4/targets/x86_64-linux/include"
LIBS="$OUT/ops_notiled.a $B/src/core/libninfer_core.a $B/src/core/libninfer_core_device.a"
for shape in 4x2 4x4 8x2 6x3 8x4 3x4 2x8; do
  R=${shape%x*}; T=${shape#*x}
  g++-13 -O3 -std=c++20 -mavx2 -mfma -mf16c -mavxvnni -ffp-contract=off -DNINFER_CPU_EXPERT_X86=1 \
    -DNINFER_Q4K_ROWS=$R -DNINFER_Q4K_TOKENS=$T $INC -c /home/matt/ninfer-lab/glimmer-run/gguf_cpu_q4k_tiled.next.cpp -o $OUT/k_$shape.o 2> $OUT/build_$shape.log || { echo "$shape: build failed"; tail -3 $OUT/build_$shape.log; continue; }
  g++-13 -O2 -std=c++20 $INC tests/models/muse_glimmer_aw1/q4k_tiled_test.cpp $OUT/k_$shape.o \
    -Wl,--start-group $LIBS -Wl,--end-group -L/usr/local/cuda-13.4/lib64 -lcudart -lcuda -lcublas -lcublasLt -lpthread -ldl \
    -o $OUT/test_$shape 2>> $OUT/build_$shape.log || { echo "$shape: link failed"; tail -5 $OUT/build_$shape.log; continue; }
  echo "== $shape"; timeout 600 $OUT/test_$shape $G 30 16 | tee $OUT/run_$shape.txt
done
echo SWEEP_DONE
