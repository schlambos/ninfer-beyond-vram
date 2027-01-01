#pragma once

// XingChen-AGI Xing4.1-Flash (Xing4_1FlashForCausalLM) CUDA kernels:
// - Absorbed MLA without sinks/gates/SWA (YaRN scaled attention, trailing interleaved RoPE).
// - 1:1 token-level DSA Lightning Indexer (leading half-split NeoX RoPE, full LayerNorm with
//   mean subtraction + weight + bias on k_norm, FP32 weights_proj, ReLU scoring, exact causal
//   top-2048 radix selection).
// - FP32 sigmoid + e_score_correction_bias top-k routing (unbiased normalized weights * scale,
//   zero cache-favoring route bias), unclamped SwiGLU, and decode lookahead publication.
// Ported and adapted from ninfer models/hy4_flash/kernels.h (854fc8542 / 5cd05f3b7).

#include "core/expert_lookahead.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::xing4_1_flash::kernels {

// FP32 matrix product: out[t][m] = sum_k w[m][k] * x[t][k].
void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out, cudaStream_t stream);

// BF16 matrix products (row-major w[m][k], x[n][k] -> out[n][m]).
void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream);
void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream, int ldc = 0);

// BF16 strided batched GEMM with FP32 output (row-major):
// out[h][t][n] = sum_k a[t][h][k] * b[h][n][k]
// (`b_by_input`: b is [heads][k][n] instead; `b_head_stride`: stride between heads of b, n*k if 0).
void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream, bool b_by_input = false,
                                std::int64_t b_head_stride = 0);

// Row-wise RMSNorm: out[t] = rms_norm(x[t], eps) * w (rows of width `n`, `x_stride` apart).
void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream);

// Split q [T][heads][qk_nope + qk_rope] FP32 into q_nope [T][heads][qk_nope] BF16 and trailing
// interleaved-rotated q_pe [T][heads][qk_rope] FP32.
void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, float cos_sin_scale,
                    __nv_bfloat16* q_nope_bf16, float* q_pe_out, cudaStream_t stream);

// Assemble absorbed Q [T][heads][kv_lora + qk_rope] F16 from q_abs [T][heads][kv_lora] FP32 and
// q_pe [T][heads][qk_rope] FP32.
void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream);

// MLA KV latent post: RMSNorm(kv_pe[:, :kv_lora], lora_eps) * kv_norm (optionally turned into
// STQ basis) + trailing interleaved RoPE on kv_pe[:, kv_lora:] -> F16 [kv_lora + qk_rope] into
// cache[seq][slot].
struct MlaKvPostArgs {
    const float* kv_pe = nullptr; // [T][kv_lora + qk_rope]
    int tokens = 0, kv_lora = 512, qk_rope = 64;
    const float* kv_norm          = nullptr; // [kv_lora]
    float rms_eps                 = 1e-6F;
    const std::int32_t* positions = nullptr;
    const std::int32_t* slots     = nullptr;
    const float* freq             = nullptr; // [qk_rope / 2]
    float cos_sin_scale           = 1.0F;
    __half* cache                 = nullptr;
    std::int64_t seq_stride       = 0;       // __half elements between sequences
    const std::int32_t* sequences = nullptr; // null -> single `sequence`
    int sequence                  = 0;
    RpbhInput basis;
};
void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream);

// Leading half-split (NeoX) RoPE in-place on [T][heads][dim]: rotates dims [0..rope_dim-1]
// in pairs (p, p + rope_dim/2), leaving [rope_dim..dim-1] untouched. Safe for query-only use.
void rotate_neox_leading_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                             const std::int32_t* positions, const float* freq, float cos_sin_scale,
                             cudaStream_t stream);

// 1:1 DSA Indexer K post: full LayerNorm(index_dim, eps) with mean subtraction + weight + bias,
// followed by leading half-split (NeoX) RoPE on [0..rope_dim-1], written as F16 [index_dim] into
// idx_k_cache[seq][slot].
struct IndexerKPostArgs {
    const float* k_raw            = nullptr; // [T][index_dim]
    int tokens = 0, index_dim = 128, rope_dim = 64;
    const float* k_norm           = nullptr; // [index_dim]
    const float* k_norm_bias      = nullptr; // [index_dim]
    float eps                     = 1e-6F;
    const std::int32_t* positions = nullptr;
    const std::int32_t* slots     = nullptr;
    const float* freq             = nullptr; // [rope_dim / 2]
    float cos_sin_scale           = 1.0F;
    __half* cache                 = nullptr; // [S][max_ctx][index_dim]
    std::int64_t seq_stride       = 0;       // __half elements between sequences
    const std::int32_t* sequences = nullptr; // null -> single `sequence`
    int sequence                  = 0;
};
void indexer_k_post(const IndexerKPostArgs& args, cudaStream_t stream);

// 1:1 token-level DSA indexer scoring over causal keys g in [0..positions[t]]:
//   scores[t][g] = score_scale * sum_h relu(iq[t][h] . k_cache[seq][g]) * weights[t][h]
// where score_scale = (index_heads^-0.5) * (index_dim^-0.5).
// Skips rows whose positions[t] + 1 <= top_k (which use dense attention).
struct IndexerScoreArgs {
    const float* iq               = nullptr; // [T][index_heads][index_dim]
    const float* weights          = nullptr; // [T][index_heads]
    float score_scale             = 1.0F;
    int tokens = 0, index_heads = 64, index_dim = 128, top_k = 2048, width = 0;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const __half* k_cache         = nullptr; // [S][max_ctx][index_dim]
    std::int64_t k_seq_stride     = 0;       // __half elements between sequences
    float* scores                 = nullptr; // [T][width]
};
void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream);

// Micro-batched prompt indexer scoring (up to kIndexerPromptBatch=32 tokens per call) using
// FP32 GEMM over 4096-key tiles.
inline constexpr int kIndexerPromptBatch = 32;
[[nodiscard]] std::size_t indexer_prompt_scores_bytes(int index_heads, int index_dim);
void indexer_prompt_scores(const IndexerScoreArgs& args, int first_position, void* workspace,
                           std::size_t workspace_bytes, cudaStream_t stream);

// Exact 1:1 causal top-k token selection from scores[t][0..positions[t]]:
// - When positions[t] + 1 <= top_k: writes out_count[t] = 0 (signals dense causal [0..pos]).
// - Otherwise: selects exact top_k indices in ascending order (ties broken by lowest index),
//   writes out_pos[t][0..top_k-1] and out_count[t] = top_k.
void indexer_select_tokens(const float* scores, int width, int tokens,
                           const std::int32_t* positions, int top_k, std::int32_t* out_pos,
                           std::int32_t* out_count, cudaStream_t stream);

// Absorbed MLA attention over F16 KV latent [kv_lora + qk_rope] (1 KV head, V = first kv_lora
// elements), WITHOUT sinks or sliding window.
// When vis_count[t] > 0: attends over vis_pos[t][0..vis_count[t]-1].
// When vis_count[t] == 0: attends densely over causal [0..positions[t]].
struct MlaAttentionArgs {
    const __half* q               = nullptr; // [T][heads][kv_lora + qk_rope]
    int tokens = 0, heads = 128, kv_lora = 512, qk_rope = 64;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const __half* cache           = nullptr; // [S][max_ctx][kv_lora + qk_rope]
    std::int64_t cache_seq_stride = 0;       // __half elements
    const std::int32_t* vis_pos   = nullptr; // [T][top_k]
    const std::int32_t* vis_count = nullptr; // [T] (0 => dense [0..pos])
    int top_k                     = 2048;
    float scale                   = 0.13086080F;
    int splits                    = 1;
    float* partial                = nullptr; // mla_attention_workspace_floats
    __nv_bfloat16* out            = nullptr; // [T][heads][kv_lora]
};
[[nodiscard]] std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora,
                                                         int splits);
void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream);

// Batched prompt absorbed MLA attention without sinks:
// - Positions < dense_below attend densely via contiguous key runs (kMlaRunTokens=32).
// - Positions >= dense_below gather vis_pos[t][0..vis_count[t]-1] (kMlaGatherTokens=8).
struct MlaPromptArgs {
    const __half* q             = nullptr; // [T][heads][kv_lora + qk_rope]
    int tokens = 0, heads = 128, kv_lora = 512, qk_rope = 64;
    int first_position          = 0;
    const __half* cache         = nullptr; // sequence's [max_ctx][kv_lora + qk_rope]
    int dense_below             = 2048;
    const std::int32_t* vis_pos = nullptr;
    const std::int32_t* vis_count = nullptr;
    int top_k                   = 2048;
    float scale                 = 0.13086080F;
    __nv_bfloat16* out          = nullptr; // [T][heads][kv_lora]
};
[[nodiscard]] std::size_t mla_prompt_attention_bytes(int heads, int kv_lora, int qk_rope, int keys);
void mla_prompt_attention(const MlaPromptArgs& args, void* workspace, std::size_t workspace_bytes,
                          cudaStream_t stream);

// Maximum experts/top-k supported by router kernel.
inline constexpr int kMaxRoutedExperts = 1024, kMaxExpertsPerToken = 32;

// Pure FP32 sigmoid + correction bias top-k routing (NO cache-favoring route bias):
//   scores = sigmoid(logits)
//   pick top_k by scores + bias (higher score first, lower id on ties)
//   weights = scores[picked] / (sum(scores[picked]) + 1e-20) * scale (when norm_topk_prob=true).
void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, bool norm_topk_prob, std::int32_t* ids, float* weights,
                        cudaStream_t stream);

// Unclamped SwiGLU (dense MLP & shared expert): out = bf16(silu(gate) * up).
void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream);

// Unclamped SwiGLU for routed experts (matching CPU gguf_cpu_swiglu_bf16 & STQ decode limit=0):
// out = bf16(portable_silu(gate * sc) * (up * sc)).
void unclamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width,
                      const float* scale, int per_token, __nv_bfloat16* out,
                      std::int64_t out_stride, cudaStream_t stream, bool split = false);

// Fused unclamped SwiGLU + planar Q8_1 quantization (for GGUF/mixed fallback).
void unclamped_swiglu_q8_1(const float* x, std::int64_t x_stride, int rows, int width,
                           const float* scale, int per_token, void* q8_out, bool transposed,
                           cudaStream_t stream);

// Unclamped SwiGLU fused with GGUF matrix activation quantization (wide GGUF fallback).
void unclamped_swiglu_matrix(const float* x, int pairs, int width, const float* scale,
                             int per_token, const ops::gguf::MoeMatrixActivation& plan,
                             const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream,
                             bool split = false);

// y[t] = sum_k weights[t*top_k+k] * rows[t*top_k+k] (or from 2^-32 fixed-point sums).
void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream);

// Add one masked expert subset's weighted rows into 2^-32 fixed-point sums.
void moe_weighted_rows_add(const float* rows, const std::int32_t* ids, const float* weights,
                           int tokens, int per_token, int row_values, unsigned long long* fixed,
                           cudaStream_t stream);

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream);

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream);
void add_two_f32(float* dst, const float* a, const float* b, std::int64_t n, cudaStream_t stream);

// F16-sum activation guard & unscale (matches deepseek_v41 / hy4_flash).
inline constexpr float kF16SumLimit = 16384.0F;
__host__ __device__ inline int f16_sum_exponent(float largest) {
    if (!(largest > kF16SumLimit) || !(largest <= 3.40282347e38F)) { return 0; }
    int k = 0;
    frexpf(largest / kF16SumLimit, &k);
    return k;
}
void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream);
void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream);
void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);

// Publishes predicted expert IDs (and optional FP16 router weights) in rank-major order
// [k * tokens + t] to mapped pinned ring for async NVMe/GPU prefetch (never alters real routing).
void publish_expert_lookahead(const std::int32_t* d_ids, int tokens, int top_k,
                              std::uint32_t target_li, std::uint32_t kind,
                              std::uint32_t* d_seq, ExpertLookaheadRing* mapped_ring,
                              cudaStream_t stream, const float* d_weights = nullptr);

} // namespace ninfer::models::xing4_1_flash::kernels
