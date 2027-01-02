#pragma once

// InfiX-V1 kernels: BF16 embedding/RMSNorm/SwiGLU rounding, per-head QK RMSNorm with partial FP32
// RoPE, BF16 cache attention with learned sinks over full or sliding windows, FP32 router with bias
// and renormalized top-k, and MXFP4 routed experts read through pointer tables.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::infix_v1::kernels {

void embed(const __nv_bfloat16* table, const std::int32_t* ids, int tokens, int hidden,
           __nv_bfloat16* out, cudaStream_t stream);

void rmsnorm_bf16(const __nv_bfloat16* x, const float* w, int hidden, int tokens, float eps,
                  __nv_bfloat16* out, cudaStream_t stream);

void add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::int64_t n, cudaStream_t stream);

void clamped_swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, int width,
                         int tokens, float limit, __nv_bfloat16* out, cudaStream_t stream);

struct QkvPostArgs {
    const __nv_bfloat16* q_in = nullptr; // [T][heads * qk_dim], token major
    const __nv_bfloat16* k_in = nullptr;
    const __nv_bfloat16* v_in = nullptr;
    const float* q_norm       = nullptr; // [qk_dim]
    const float* k_norm       = nullptr;
    __nv_bfloat16* q_out      = nullptr; // [T][heads * qk_dim]
    __nv_bfloat16* k_cache    = nullptr; // [sequences][kv_heads][slots][qk_dim]
    __nv_bfloat16* v_cache    = nullptr; // [sequences][kv_heads][slots][v_dim]
    const std::int32_t* sequences = nullptr; // [T]
    const std::int32_t* positions = nullptr; // [T]
    int tokens = 0, query_heads = 0, kv_heads = 0, qk_dim = 0, v_dim = 0;
    int rotary_dim = 0;
    float rope_theta = 0.0f, eps = 0.0f;
    std::int64_t k_head_stride = 0, k_seq_stride = 0, v_head_stride = 0, v_seq_stride = 0;
    int slots = 0, ring = 0;
};
void qkv_post(const QkvPostArgs& args, cudaStream_t stream);

struct AttentionArgs {
    const __nv_bfloat16* q = nullptr; // [rows][query_heads * qk_dim]
    __nv_bfloat16* out     = nullptr; // [rows][query_heads * v_dim]
    const __nv_bfloat16* k_cache = nullptr; // [sequences][kv_heads][slots][qk_dim]
    const __nv_bfloat16* v_cache = nullptr;
    const std::int32_t* sequences = nullptr; // [rows]
    const std::int32_t* positions = nullptr;
    const float* sinks            = nullptr; // [query_heads]
    // Noncausal drafter block appended logically after the cyclic prefix.
    const __nv_bfloat16 *block_k = nullptr, *block_v = nullptr, *block_sinks = nullptr;
    const std::int32_t* valid_columns = nullptr;
    int rows = 0, query_heads = 0, kv_heads = 0, qk_dim = 0, v_dim = 0;
    std::int64_t k_head_stride = 0, k_seq_stride = 0, v_head_stride = 0, v_seq_stride = 0;
    int slots = 0, ring = 0, window = 0;
    float scale = 0.0f;
};
void attention(const AttentionArgs& args, cudaStream_t stream);

// x BF16 [tokens][hidden]; router FP32 [experts][hidden]; bias FP32 [experts]. Outputs ids I32
// [tokens * top_k] and weights FP32 [tokens * top_k], pair p = token * top_k + slot, descending by
// sigmoid(logit) + bias (ties to the lower expert id), probabilities renormalized (unbiased) and
// multiplied by `scale`.
void router_topk(const __nv_bfloat16* x, const float* router, const float* bias, int tokens,
                 int hidden, int experts, int top_k, float scale, std::int32_t* ids,
                 float* weights, float* probabilities, cudaStream_t stream);

// Groups the pairs of a call by expert. counts [experts], starts [experts], sorted_pairs [pairs]
// stores original pair indices grouped by expert (ascending expert order).
void route_group(const std::int32_t* ids, int pairs, int experts, std::int32_t* counts,
                 std::int32_t* starts, std::int32_t* sorted_pairs, cudaStream_t stream);

void moe_gate_up(const __nv_bfloat16* x, int tokens, int hidden, int width, int top_k,
                 float limit, const void* const* gate_table, const void* const* up_table,
                 std::int64_t row_bytes, int experts, const std::int32_t* counts,
                 const std::int32_t* starts, const std::int32_t* sorted_pairs, float* middle,
                 cudaStream_t stream, const int* subset = nullptr);

void moe_down(const void* const* down_table, std::int64_t row_bytes, int experts, int hidden,
              int width, int top_k, const std::int32_t* counts, const std::int32_t* starts,
              const std::int32_t* sorted_pairs, const float* middle, const float* weights,
              float* out_fp32, cudaStream_t stream, const int* subset = nullptr);

void sum_routes(const float* products, int tokens, int top_k, int hidden,
                __nv_bfloat16* out, cudaStream_t stream);

// y[t][i] (out BF16 [T][N]) = round_bf16(sum_k x[t][k] * w[i][k]), FP32 accumulation. x BF16
// [T][K] row major, w BF16 [N][K] row major. Uses cuBLAS on devices that support BF16 GEMM and a
// SIMT fallback otherwise.
void linear_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int tokens,
                 int out_rows, int in_cols, void* cublas_handle, cudaStream_t stream);

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);

} // namespace ninfer::models::infix_v1::kernels
