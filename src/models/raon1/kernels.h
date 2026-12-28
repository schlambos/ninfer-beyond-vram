#pragma once

// KRAFTON Raon-1 Mini CUDA kernels:
// - 4-stream Helmert mHC (ported from krafton-ai/llama.cpp raon-hc-fuse.cu)
// - 18-layer Raon Delta Attention: depthwise conv1d+SiLU, distinct erase/write gates,
//   L2-norm, and KDA recurrent scan (ported from krafton-ai/llama.cpp gated_delta_net.cu,
//   plus bit-exact smem-tiled BT=16 prefill scan and Turing sm_75 chunked WY BT=16 Tensor Core
//   recurrence adapted from NInfer ops/linear_attention/gated_delta_net/chunked/)
// - 7-layer NoPE Gated MLA with 16-bit BF16 KV cache:
//   * Unabsorbed query-tiled causal Turing sm_75 Flash-MLA (DKQ=192, DV=128) ported/adapted from
//     krafton-ai/llama.cpp build_attn_mla_expand + NInfer ops/softmax_attention/dense/causal_cache/bf16/prompt_sm75.cuh
//   * Absorbed Turing sm_75 FP16-TC split-K decode/verify with CUDA-graph-safe exact FP32 overflow fallback
//     (adapted from NInfer small_t_sm75.cuh + common/bf16_attention.cuh)
// - SiTU-GLU 4/25 (reusing models/inkling2/situ.h bit-for-bit with CPU experts)
// - Streaming span-grouped prompt MoE helpers (adapted from KurrynDev13/Basalt-Ada prompt_moe.cpp)
// - Sigmoid+bias top-6 routing, 2^-32 fixed-point MoE combine, 5-layer effort steering
// - Turing sm_75-tuned FP16-TC GEMM helpers avoiding slow cuBLAS BF16 software emulation

#include "core/expert_route_bias.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::raon1::kernels {

// Initialize dynamic shared memory attributes outside CUDA Graph capture.
void init_sm75_kernels();

// FP32 matrix product: out[t][m] = sum_k w[m][k] * x[t][k].
// Column-independent for n <= 8 (bit-exact plain vs drafted).
void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out, cudaStream_t stream);

// FP16-in / FP32-accum matrix product on Tensor Cores: out[t][m] = sum_k w[m][k] * x[t][k].
void gemm_f16_f32(int m, int n, int k, const __half* w, const __half* x, float* out,
                  cudaStream_t stream);

// BF16 -> FP16 conversion with FP16 range check (< 65504, matching bf16_attention.cuh).
// Sets *overflow_flag = 1 if any element exceeds FP16 range (or is non-finite).
void bf16_to_f16_checked(const __nv_bfloat16* in, __half* out, std::int64_t n, int* overflow_flag,
                         cudaStream_t stream);

// Verifies every FP16 value is finite; sets *overflow_flag = 1 if any Inf/NaN is found.
void check_f16_finite(const __half* in, std::int64_t n, int* overflow_flag, cudaStream_t stream);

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

// ---- WP4 fused kernels (bit-identical to the separate kernels they replace) ----------------------
// Scratch of the multi-CTA hc_pre_norm: partials [kHcFusedMaxTokens][18] FP32 (any contents) and
// counters [kHcFusedMaxTokens] unsigned, zero at first use (the kernel leaves them zero).
inline constexpr int kHcFusedMaxTokens = 8;
struct HcFusedWork {
    float* partials          = nullptr;
    unsigned int* counters   = nullptr;
    int rows_per_cta         = 0; // 1..6 mix rows a CTA scans (tests sweep it); 0 = by token count
};
// The sub-block output a hc_post applies: either `sub_out` [T][H] FP32, or (sub_out == nullptr) the MoE
// tail: y = float(double(int64(fixed (+ products when *cpu_flag != 0))) * 2^-32) + shared, then
// fmaf(alphas[t], steer[d], y) when steer != nullptr and alphas[t] != 0 -- exactly add_fixed,
// moe_combine_replace, add_f32 and add_effort_steer in that order. `fixed` is only read.
struct HcPostInputs {
    const float* sub_out                  = nullptr;
    const unsigned long long* fixed       = nullptr;
    const unsigned long long* products    = nullptr;
    const std::int32_t* cpu_flag          = nullptr;
    const float* shared                   = nullptr;
    const float* steer                    = nullptr;
    const float* alphas                   = nullptr;
};
// True when the fused kernels may run: NINFER_RAON_WP4 bit 2, 1..8 tokens, hidden 2560.
bool hc_fused_supported(int tokens, int hidden);
// h <- hc_post(h, post, comb, sub-block output) when `post` is given (post_io / comb_io are read for it),
// then hc_pre_norm of the new h (post_io / comb_io, norm_bf16 and norm_f32 written as hc_pre_norm does),
// and, when q8_out is not null, the planar q8_1 activation of norm_bf16 (gguf::vector_activation_bytes(
// hidden, tokens) bytes) as gguf::quantize_vector_activation writes it. With post == nullptr it is
// hc_pre_norm (+ quantize).
void hc_pre_norm_fused(const HcPostInputs* post, float* h, const __nv_bfloat16* fn,
                       const float* scale, const float* base, const float* norm_w, int tokens,
                       int hidden, float mhc_eps, float rms_eps, float post_mag, float* post_io,
                       float* comb_io, __nv_bfloat16* norm_bf16, float* norm_f32, void* q8_out,
                       const HcFusedWork& work, cudaStream_t stream);
// h <- hc_post(h, post_in, comb_in, sub-block output) alone (the layers whose output is tapped, the
// last layer): the same statements as hc_post_inplace after the tail kernels.
void hc_post_tail(const HcPostInputs& post, float* h, const float* post_in, const float* comb_in,
                  int tokens, int hidden, cudaStream_t stream);

// Final collapse: mean_s h[t][s] -> RMSNorm(output_norm, rms_eps) -> BF16 [T][H].
void hc_final_norm(const float* h, const float* output_norm, int tokens, int hidden, float rms_eps,
                   __nv_bfloat16* out_bf16, cudaStream_t stream);

// Row-wise RMSNorm: out[t] = rms_norm(x[t], eps) * w.
void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out_bf16, float* out_f32, cudaStream_t stream);

// --- RDA (Raon Delta Attention) kernels ---
void rda_conv_silu(const float* x_in, const float* conv_state_in, const float* conv_w, int tokens,
                   int dim, float* x_out, float* conv_state_out, cudaStream_t stream);

// The q, k and v causal convolutions of one layer in one launch (stream 0 = q, 1 = k, 2 = v): each is
// rda_conv_silu on its own arguments, bit for bit (tokens <= 8; more tokens run the three launches).
struct RdaConv3 {
    const float* x_in[3];
    const float* state_in[3];
    const float* conv_w[3];
    float* x_out[3];
    float* state_out[3];
};
void rda_conv_silu3(const RdaConv3& args, int tokens, int dim, cudaStream_t stream);

void rda_conv_commit(float* conv_state_live, const float* raw_x, int kept, int dim,
                     cudaStream_t stream);

// rda_conv_commit of `sets` consecutive state sets in one launch: set s (a layer's q, k or v
// convolution) is conv_states + s * 3 * dim, its raw inputs raw + s * raw_stride.
void rda_conv_commit_sets(float* conv_states, const float* raw, int kept, int dim,
                          std::int64_t raw_stride, int sets, cudaStream_t stream);

void rda_prep_gates_and_norm(float* q, float* k, float* v, const float* fb_out,
                             const float* dt_bias, const float* ssm_a, const float* beta_raw,
                             const float* rda_raw, int tokens, int heads, int head_dim,
                             float gate_lb, float* g_out, float* beta_out, cudaStream_t stream);

void rda_recurrence(const float* q, const float* k, const float* v, const float* g,
                    const float* beta, const float* curr_state, float* attn_out, float* next_state,
                    int tokens, int heads, cudaStream_t stream);
// 2..15 tokens run the shared-memory kernel (rda_recurrence_kda128_smem_kernel: the same per-lane
// arithmetic with q, k, exp(g) and v staged once a CTA) when on; from 16 tokens it always does, and
// one token keeps the plain kernel. NINFER_RAON_RDA_SMEM_KDA (default on); mode -1 re-reads it,
// 0 forces off, 1 on (tests).
void set_rda_recurrence_smem_small(int mode);

// Turing sm_75 chunked WY (BT=16, D=128) FP16-in/FP32-accum Tensor Core KDA prefill recurrence
// with zero-sync device-side exact FP32 fallback on FP16 range overflow.
[[nodiscard]] std::size_t rda_recurrence_chunk16_tc_workspace_bytes(int tokens, int heads);
void rda_recurrence_chunk16_tc_sm75(const float* q, const float* k, const float* v, const float* g,
                                    const float* beta, const float* curr_state, float* attn_out,
                                    float* next_state, int tokens, int heads, void* workspace,
                                    float* state_backup, int* chunk_overflow_flag,
                                    cudaStream_t stream);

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

// Unabsorbed causal MLA prefill helpers (DKQ=192=128+64, DV=128, exact bilinear equivalence)
void scatter_q_head_major_f16(const float* q_chunk, int chunk_off, int chunk_len, int span_tokens,
                              int heads, int qk_nope, int qk_extra, __half* q_nope_out,
                              __half* q_ex_out, int* overflow_flag, cudaStream_t stream);

void extract_mla_kv_f16(const __nv_bfloat16* kv_cache, int kv_base, int s_kv, int kv_lora,
                        int qk_extra, __half* c_kv_out, __half* k_ex_out, int* overflow_flag,
                        cudaStream_t stream);

// Expands compressed KV chunk c_kv_f16 [s_kv, kv_lora] into head-major FP16 K_nope & V [heads, s_kv, head_dim].
void mla_expand_kv_f16(int heads, int s_kv, int kv_lora, int head_dim, const __half* w_kb_f16,
                       const __half* w_vb_f16, const __half* c_kv_f16, __half* k_nope_out,
                       __half* v_out, cudaStream_t stream);

struct MlaUnabsArgs {
    const __half* q_nope = nullptr; // [heads][T_q][128]
    const __half* q_ex   = nullptr; // [heads][T_q][64]
    const __half* k_nope = nullptr; // [heads][S_kv][128]
    const __half* k_ex   = nullptr; // [S_kv][64]
    const __half* v_mat  = nullptr; // [heads][S_kv][128]
    float* o_acc         = nullptr; // [heads][T_q][128] FP32
    float* m_buf         = nullptr; // [heads][T_q] FP32
    float* l_buf         = nullptr; // [heads][T_q] FP32
    int heads            = 40;
    int t_q              = 0;
    int s_kv             = 0;
    int q_base_pos       = 0;
    int kv_base_pos      = 0;
    float scale          = 0.0F;
    bool first_kv_chunk  = true;
    bool final_kv_chunk  = true;
};
void mla_unabs_prefill_sm75(const MlaUnabsArgs& args, cudaStream_t stream);

// Fused transpose-read + sigmoid gate multiply from head-major [heads, span_tokens, v_dim]
// to token-major BF16 [chunk_len, heads * v_dim].
void mla_gate_mul_head_major(const float* attn_head_major, int chunk_off, int chunk_len,
                             int span_tokens, int heads, int v_dim, const float* gate_tok_major,
                             __nv_bfloat16* out_tok_major, cudaStream_t stream);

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

// CTA schedule of the absorbed decode/verify MLA kernel at widths T = 2..8 (12 splits). mtiles[T]:
// 16-row MMA tiles per CTA (4 = the original 64-row CTA, 2, 1); min_blocks[T]: CTAs per SM the
// launch bounds cap registers for. Every choice computes bit-identical results (the key partition
// and the per-row arithmetic do not depend on the tiling). Default from NINFER_RAON_MLA_WAVE
// ("legacy", "auto", or "T=MxB[,T=MxB...]"); the setter is for tests and benchmarks and must run
// before the first launch of the width (CUDA graphs bake the choice at capture). "auto" (default) is
// 2x2 (two 32-row CTAs per SM) at T = 2, 4, 5 and the original 4x1 at T = 3, 6, 7, 8; "legacy" is 4x1
// everywhere.
struct MlaVerifySchedule {
    std::int8_t mtiles[9];
    std::int8_t min_blocks[9];
};
[[nodiscard]] MlaVerifySchedule mla_verify_schedule();
void set_mla_verify_schedule(const MlaVerifySchedule& sch);

void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream);

// --- SiTU-GLU, Streaming Prompt MoE, Steering, Helpers ---
void situ_dense(const float* gate, const float* up, int rows, int width, float gate_cap,
                float up_cap, __nv_bfloat16* out, cudaStream_t stream);

void situ_dense_f16(const float* gate, const float* up, int rows, int width, float gate_cap,
                    float up_cap, __half* out, cudaStream_t stream);

void situ_interleaved(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                      __nv_bfloat16* out, cudaStream_t stream);

void situ_interleaved_f16(const float* gu, int n, int width, float gate_cap, float up_cap,
                          __half* out, cudaStream_t stream);

void situ_q8(const float* gu, int pairs, int width, float gate_cap, float up_cap,
             void* q8_out, cudaStream_t stream);

void situ_matrix(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                 const ops::gguf::MoeMatrixActivation& plan, const ops::gguf::MoeRouting& routing,
                 void* out, cudaStream_t stream);

void gather_rows_bf16_to_f16(const __nv_bfloat16* src, const std::int32_t* tok_idx, int n,
                             int hidden, __half* dst, int* overflow_flag, cudaStream_t stream);

void gather_rows_bf16(const __nv_bfloat16* src, const std::int32_t* tok_idx, int n, int hidden,
                      __nv_bfloat16* dst, cudaStream_t stream);

void scatter_add_weighted_f32(float* dst, const float* src, const std::int32_t* tok_idx,
                              const float* wt, int n, int hidden, cudaStream_t stream);

// WP4 per-layer latency kernels. NINFER_RAON_WP4 is a bit mask read once (default: all on):
//   1 warp-per-token router, 2 fused hc_post/tail + multi-CTA hc_pre_norm (+Q8 epilogue),
//   4 cross-layer deferred tail/hc_post, 8 pre-publish reorder (fixed-sum memset after the publish,
//   missing-pass gate-up zeroing before the wait),
//   16 router GEMV + route selection in one launch. 0 restores the one-thread router and the separate
//   tail/hc kernels.
enum Wp4Bits : unsigned {
    kWp4Route = 1U, kWp4HcFuse = 2U, kWp4Defer = 4U, kWp4Reorder = 8U, kWp4RouterFuse = 16U
};
bool wp4_enabled(unsigned bit);

// Sigmoid+bias top-k route. Dispatches to the warp-per-token kernel (bit-identical outputs) unless
// the mask above disables it or the shape is outside its range.
void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held = {});

// The original one-thread-per-token router (the reference the warp kernel is tested against).
void route_sigmoid_bias_reference(const float* logits, const float* bias, int tokens, int experts,
                                  int top_k, float scale, std::int32_t* ids, float* weights,
                                  cudaStream_t stream, const ExpertRouteBias& held = {});

// Router GEMV (out[t][e] = sum_k w[e][k] x[t][k], gemm_f32's arithmetic) and the route selection in one
// launch: logits, ids [tokens][top_k] and weights come out as gemm_f32 followed by route_sigmoid_bias
// produce them. `counter` is one unsigned word, zero between launches (left zero by the kernel).
bool router_gemv_route_supported(int experts, int tokens, int hidden, int top_k);
void router_gemv_route(int experts, int tokens, int hidden, const float* w, const float* x,
                       float* logits, const float* bias, int top_k, float scale, std::int32_t* ids,
                       float* weights, unsigned int* counter, cudaStream_t stream,
                       const ExpertRouteBias& held = {});

void moe_combine_replace(float* y, int tokens, int width, const unsigned long long* fixed,
                         cudaStream_t stream);

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream);

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream);

void add_effort_steer(float* dst, const float* steer, const float* alphas, int tokens, int width,
                      cudaStream_t stream);

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* in, float* out, std::int64_t n, cudaStream_t stream);

} // namespace ninfer::models::raon1::kernels
