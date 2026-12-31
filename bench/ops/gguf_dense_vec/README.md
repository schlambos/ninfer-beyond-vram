# Dense GGUF vector-product microbench (WP3, raon-opt2)

Standalone harnesses; not part of the CMake benchmark set (they stub the three symbols the vector-kernel header takes from the
library, so they link with nothing else, and read the real model tensors so the card streams real data: random weights draw more
power and clock lower on the RTX 2060).

`gguf_dense_vec_bench.cu`  Q6_K / Q8_0 vector products at 1..8 columns, launched back to back inside a CUDA graph over a pool of
distinct matrices (cold weights, the engine's pattern), every variant checked bit for bit against the first one.
`gguf_pool.h`              minimal GGUF reader for the tensors the shapes use.
`variants_t.inc`           Q6_K: legacy launch, plain static-K, staged shapes, streaming-read floor (T = 1..4, 7, 8).
`variants_q8.inc`          Q8_0: Decoder<Q8_0> vs the aligned single-warp routes and Rows/Warps variants (T = 1..8).
`variants_sweep.inc`       staged Rows x Warps sweep for the head and the 5120x2560 products.
`jobs` mode                `gguf_dense_vec_bench jobs`: a layer's q/k/v/g as 4 launches or one staged jobs launch.

Build (G7; compile line of ggml_vec_q6_k.cu from `ninja -t commands` plus the stub TU defined in the harness):

    nvcc -DNINFER_SM8X_COMPAT=1 -DNINFER_TIER_TURING=1 -DVARIANTS_INC='"variants_t.inc"' \
      -I bench/ops/gguf_dense_vec -I src/ops/linear/gguf -I third_party/ggml-quants/include -I third_party/ggml-quants/src \
      -O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_75,code=[sm_75] --extended-lambda -Xcudafe=--diag_suppress=177 \
      -x cu bench/ops/gguf_dense_vec/gguf_dense_vec_bench.cu -o gguf_dense_vec_bench
    RAON_GGUF=.../raon-1-mini-Q6_K.gguf RAON_GGUF2=.../dflash-raon-1-mini-Q8_0.gguf ./gguf_dense_vec_bench q6_5120x2560 1
    GGUF_OUT_BF16=1 RAON_GGUF=.../qwen4-iq2-xs.gguf ./gguf_dense_vec_bench q6_head248320x2048 2
    (GGUF_OUT_BF16 checks and times BF16 output like the Qwen4 head and skips the FP32-only FLOOR line.)
    (arguments: shape-substring, T; shapes q6_5120x2560 q6_2560x5120 q6_576x2560 q6_1088x2560 q6_12032x2560 q6_2560x12032
     q6_head259840x2560 q6_head248320x2048 q8_7680x576 q8_2560x1088 q8_8192x2560 q8_2560x8192 q8_2560x2560 q8_640x2560)

`bench/models/raon1/rda_chain_bench.cpp` times one RDA layer's whole GPU chain as a graph of 18 layers in the variants the executor
switches between (serial/grouped products, one or three convolutions, side chain serial or on a GraphBranch, KDA kernel); it links
the worktree's kernels.cu and ggml_vec objects with the test link line (see ninfer_raon1_test in a configured tree).
