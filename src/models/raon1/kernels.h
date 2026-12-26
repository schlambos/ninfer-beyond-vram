#pragma once

// KRAFTON Raon-1 Mini CUDA kernels:
// - 4-stream Helmert mHC (ported from krafton-ai/llama.cpp raon-hc-fuse.cu)
// - 18-layer Raon Delta Attention: depthwise conv1d+SiLU, distinct erase/write gates,
//   L2-norm, and KDA recurrent scan (ported from krafton-ai/llama.cpp gated_delta_net.cu)
// - 7-layer NoPE Gated MLA with 16-bit BF16 KV cache (adapted from models/hy4_flash/kernels.cu)
// - SiTU-GLU 4/25 (reusing models/inkling2/situ.h bit-for-bit with CPU experts)
// - Sigmoid+bias top-6 routing, 2^-32 fixed-point MoE combine, 5-layer effort steering
// - Turing sm_75-tuned BF16 GEMV/GEMM avoiding slow cuBLAS BF16 software emulation

#include "core/expert_route_bias.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::raon1::kernels {

// FP32 matrix product: out[t][m] = sum_k w[m][k] * x[t][k].
// Column-independent for n <= 8 (bit-exact plain vs drafted).
void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out, cudaStream_t stream);

// BF16 matrix product with FP32 output: out[t][m] = sum_k w[m][k] * x[t][k].
// Column-independent custom warp-GEMV for n <= 8; on sm_75 (cc < 800) uses FP32-cast cublasSgemm
// when scratch is provided (2.3x faster than cuBLAS BF16 software emulation with exact FP32 math).
void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   float* f32_scratch, std::size_t f32_scratch_floats, cudaStream_t stream);

// Batched head BF16->FP32 product:
//   out[t][h][n] = sum_k a[t][h][k] * b[h][n][k]
// Column-independent warp-GEMV for tokens <= 8; tiled FP32 GEMM for tokens > 8 on sm_75.
void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                const __nv_bfloat16* b, float* out, cudaStream_t stream);

// Token embedding gather (BF16 table -> stream 0 of h [T][4][H] FP32) and stream replicate.
void gather_bf16_to_f32(const __nv_bfloat16* table, const std::int32_t* tokens, int count,
                        int hidden, std::int64_t dst_stride, float* dst, cudaStream_t stream);
void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream);

// Fused 4-stream Raon Helmert mHC pre + RMSNorm:
//   Computes RMS(h[t]), mixraw = fn @ h[t], mixes = mixraw / rms, pre[4], post[4], comb[16],
//   mixed = sum_s pre[s] * h[t][s], out = rms_norm(mixed, rms_eps) * norm_w.
void hc_pre_norm(const float* h, const __nv_bfloat16* fn, const float* scale, const float* base,
                 const float* norm_w, int tokens, int hidden, float mhc_eps, float rms_eps,
                 float post_mag, float* post_out, float* comb_out, __nv_bfloat16* norm_bf16,
                 float* norm_f32, cudaStream_t stream);

// In-place 4-stream mHC post update:
//   h[t][idst][d] = sub_out[t][d] * post[t][idst] + sum_isrc h[t][isrc][d] * comb[t][idst + 4*isrc]
void hc_post_inplace(float* h, const float* sub_out, const float* post, const float* comb,
                     int tokens, int hidden, cudaStream_t stream);

// Final collapse: mean_s h[t][s] -> RMSNorm(output_norm, rms_eps) -> BF16 [T][H].
void hc_final_norm(const float* h, const float* output_norm, int tokens, int hidden, float rms_eps,
                   __nv_bfloat16* out_bf16, cudaStream_t stream);

// Row-wise RMSNorm: out[t] = rms_norm(x[t], eps) * w.
void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out_bf16, float* out_f32, cudaStream_t stream);

// --- RDA (Raon Delta Attention) kernels ---
// Causal depthwise conv1d (kernel=4) + SiLU on [T][dim] using conv_state_in [3][dim].
// Writes silu(conv) to out [T][dim] and updated state [3][dim] to conv_state_out (may alias in).
void rda_conv_silu(const float* x_in, const float* conv_state_in, const float* conv_w, int tokens,
                   int dim, float* x_out, float* conv_state_out, cudaStream_t stream);

// Slide conv_state_live [3][dim] forward by `kept` tokens (0..tokens) using saved raw verify inputs.
void rda_conv_commit(float* conv_state_live, const float* raw_x, int kept, int dim,
                     cudaStream_t stream);

// Fused RDA gates + erase/write ratio + Q/K L2-normalization (eps=1e-6):
//   g_out[t][h][d] = gate_lb * sigmoid(-ssm_a[h] * (fb_out[t][h][d] + dt_bias[h][d]))
//   v[t][h][d]    *= exp(softplus(-beta_raw[t][h]) - softplus(-(beta_raw[t][h] + rda_raw[t][h])))
//   beta_out[t][h] = sigmoid(beta_raw[t][h])
//   q[t][h], k[t][h] /= max(||.||_2, 1e-6)
void rda_prep_gates_and_norm(float* q, float* k, float* v, const float* fb_out,
                             const float* dt_bias, const float* ssm_a, const float* beta_raw,
                             const float* rda_raw, int tokens, int heads, int head_dim,
                             float gate_lb, float* g_out, float* beta_out, cudaStream_t stream);

// KDA recurrence scan (ported from krafton-ai/llama.cpp gated_delta_net_cuda<128, KDA=true>):
//   curr_state / next_state: [heads][128][128] FP32 (M[h][col][i] = S[h][i][col], may alias).
//   attn_out: [T][heads][128] FP32 (may be null during commit fast-forward).
void rda_recurrence(const float* q, const float* k, const float* v, const float* g,
                    const float* beta, const float* curr_state, float* attn_out, float* next_state,
                    int tokens, int heads, cudaStream_t stream);

// Per-head RMSNorm(attn_out, o_norm, rms_eps) * sigmoid(g2) -> BF16 [T][heads * head_dim].
void rda_norm_gate(const float* attn_out, const float* o_norm, const float* g2, int tokens,
                   int heads, int head_dim, float rms_eps, __nv_bfloat16* out_bf16,
                   cudaStream_t stream);

// --- NoPE Gated MLA kernels (16-bit BF16 KV cache) ---
void split_q_nope_extra(const float* q, int tokens, int heads, int qk_nope, int qk_extra,
                        __nv_bfloat16* q_nope_bf16, __nv_bfloat16* q_extra_bf16,
                        cudaStream_t stream);

void kv_norm_append_bf16(const float* kv_a, const float* kv_a_norm, int tokens, int kv_lora,
                         int qk_extra, float eps, const std::int32_t* positions,
                         const std::int32_t* sequences, int single_seq, __nv_bfloat16* kv_cache,
                         std::int64_t kv_seq_stride, cudaStream_t stream);

void pack_q_absorbed_bf16(const float* q_abs, const __nv_bfloat16* q_extra, int tokens, int heads,
                          int kv_lora, int qk_extra, __nv_bfloat16* q_packed, cudaStream_t stream);

struct MlaAttentionArgs {
    const __nv_bfloat16* q_packed = nullptr; // [T][heads][kv_lora + qk_extra]
    int tokens                    = 0;
    int heads                     = 0;
    int kv_lora                   = 0;
    int qk_extra                  = 0;
    const std::int32_t* positions = nullptr; // [T]
    const std::int32_t* sequences = nullptr; // [T] or null -> single_seq
    int sequence                  = 0;
    const __nv_bfloat16* kv_cache = nullptr; // [seq][pos][kv_lora + qk_extra]
    std::int64_t kv_seq_stride    = 0;
    float scale                   = 0.0F; // 1 / sqrt(192)
    int splits                    = 1;
    float* partial                = nullptr; // mla_attention_workspace_floats
    __nv_bfloat16* out            = nullptr; // [T][heads][kv_lora]
};
[[nodiscard]] std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora,
                                                         int splits);
void mla_attention_bf16(const MlaAttentionArgs& args, cudaStream_t stream);

void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream);

// --- SiTU-GLU, MoE, Steering, Helpers ---
void situ_dense(const float* gate, const float* up, int rows, int width, float gate_cap,
                float up_cap, __nv_bfloat16* out, cudaStream_t stream);

void situ_interleaved(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                      __nv_bfloat16* out, cudaStream_t stream);

// Fused SiTU -> BF16 round -> Q8_1 vector activation (ported from inkling2/kernels.cu:situ_q8_f4).
void situ_q8(const float* gu, int pairs, int width, float gate_cap, float up_cap,
             void* q8_out, cudaStream_t stream);

void situ_matrix(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                 const ops::gguf::MoeMatrixActivation& plan, const ops::gguf::MoeRouting& routing,
                 void* out, cudaStream_t stream);

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held = {});

void moe_combine_replace(float* y, int tokens, int width, const unsigned long long* fixed,
                         cudaStream_t stream);

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream);

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream);

// Per-token effort steering: dst[t][d] += alphas[t] * steer[d].
void add_effort_steer(float* dst, const float* steer, const float* alphas, int tokens, int width,
                      cudaStream_t stream);

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* in, float* out, std::int64_t n, cudaStream_t stream);

} // namespace ninfer::models::raon1::kernels
