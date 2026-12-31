#include "models/xing4_1_flash/kernels.h"

#include "core/device_launch.h"
#include "ops/common/cublas_call.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/rope_angle.cuh"
#include "ops/common/route_order.cuh"
#include "ops/common/route_rank.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/matrix_activation.cuh"
#include "ops/linear/gguf/q8_1_value.cuh"
#include "ops/linear/stq/orbit_hadamard.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::xing4_1_flash::kernels {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("xing4_1_flash: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

#define NINFER_CUDA_CHECK(call) check_cuda((call), #call)

constexpr int kGemvRows = 8;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffU, v, off); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_down_sync(0xffffffffU, v, off)); }
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float silu_f(float x) { return x / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float total     = 0.0F;
    if (warp == 0) {
        total = lane < warps ? smem[lane] : 0.0F;
        total = warp_sum(total);
        if (lane == 0) { smem[0] = total; }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

__global__ void gemv_f32_kernel(int m, int n, int k, const float* __restrict__ w,
                                const float* __restrict__ x, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= m) { return; }
    const float* wr = w + std::int64_t(row) * k;
    float acc[kGemvRows];
    for (int t = 0; t < n; ++t) { acc[t] = 0.0F; }
    const int k4      = k >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < n; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int i = (k4 << 2) + threadIdx.x; i < k; i += blockDim.x) {
        const float wv = wr[i];
        for (int t = 0; t < n; ++t) { acc[t] += wv * x[std::int64_t(t) * k + i]; }
    }
    __shared__ float smem[8];
    for (int t = 0; t < n; ++t) {
        const float s = block_sum(acc[t], smem);
        if (threadIdx.x == 0) { out[std::int64_t(t) * m + row] = s; }
    }
}

__global__ void rms_rows_kernel(const float* __restrict__ x, std::int64_t x_stride, int n,
                                int tokens, const float* __restrict__ w, float eps,
                                __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const float* row = x + std::int64_t(t) * x_stride;
    float sq         = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i] * inv_rms * w[i];
        if (out != nullptr) { out[std::int64_t(t) * n + i] = __float2bfloat16(v); }
        if (out_f32 != nullptr) { out_f32[std::int64_t(t) * n + i] = v; }
    }
}

// MLA query split + trailing interleaved RoPE (adjacent pairs (2p, 2p+1) on [qk_nope..qk_dim)).
__global__ void split_rotate_q_kernel(const float* __restrict__ q, int tokens, int heads,
                                      int qk_nope, int qk_rope,
                                      const std::int32_t* __restrict__ positions,
                                      const float* __restrict__ freq, float cos_sin_scale,
                                      __nv_bfloat16* __restrict__ q_nope_bf16,
                                      float* __restrict__ q_pe_out) {
    const int th = blockIdx.x;
    if (th >= tokens * heads) { return; }
    const int t          = th / heads;
    const int qk_dim     = qk_nope + qk_rope;
    const float* src     = q + std::int64_t(th) * qk_dim;
    __nv_bfloat16* dst_n = q_nope_bf16 + std::int64_t(th) * qk_nope;
    for (int i = threadIdx.x; i < qk_nope; i += blockDim.x) {
        dst_n[i] = __float2bfloat16(src[i]);
    }
    const int pairs = qk_rope >> 1;
    float* dst_p    = q_pe_out + std::int64_t(th) * qk_rope;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(positions[t]), freq[p], &s, &c);
        s *= cos_sin_scale;
        c *= cos_sin_scale;
        const float x0   = src[qk_nope + 2 * p];
        const float x1   = src[qk_nope + 2 * p + 1];
        dst_p[2 * p]     = x0 * c - x1 * s;
        dst_p[2 * p + 1] = x0 * s + x1 * c;
    }
}

__global__ void pack_absorbed_q_kernel(const float* __restrict__ q_abs,
                                       const float* __restrict__ q_pe, int tokens, int heads,
                                       int kv_lora, int qk_rope, __half* __restrict__ out_q) {
    const int th = blockIdx.x;
    if (th >= tokens * heads) { return; }
    const int total = kv_lora + qk_rope;
    const float* a  = q_abs + std::int64_t(th) * kv_lora;
    const float* pe = q_pe + std::int64_t(th) * qk_rope;
    __half* dst     = out_q + std::int64_t(th) * total;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        dst[i] = __float2half(i < kv_lora ? a[i] : pe[i - kv_lora]);
    }
}

template <bool Turned>
__global__ void mla_kv_post_kernel(MlaKvPostArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int lat_dim = a.kv_lora + a.qk_rope;
    const float* src  = a.kv_pe + std::int64_t(t) * lat_dim;
    float sq          = 0.0F;
    for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
        const float v = src[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(a.kv_lora) + a.rms_eps);
    const int seq       = a.sequences ? a.sequences[t] : a.sequence;
    const int pos       = a.positions[t];
    const int slot      = a.slots ? a.slots[t] : pos;
    __half* dst         = a.cache + std::int64_t(seq) * a.seq_stride + std::int64_t(slot) * lat_dim;
    if constexpr (Turned) {
        extern __shared__ float shared[];
        float* values = shared;
        float* turned = shared + a.kv_lora;
        for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
            values[i] = src[i] * inv_rms * a.kv_norm[i];
        }
        const float unit = rsqrtf(float(a.basis.block));
        for (int round = 0; round < a.basis.rounds; ++round) {
            const std::int32_t* permutation = a.basis.permutation + std::int64_t(round) * a.kv_lora;
            const std::int8_t* signs        = a.basis.signs + std::int64_t(round) * a.kv_lora;
            __syncthreads();
            for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
                turned[i] = values[permutation[i]] * float(signs[i]) * unit;
            }
            ops::detail::hadamard_blocks(turned, a.kv_lora, a.basis.block);
            float* const last = values;
            values            = turned;
            turned            = last;
        }
        for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
            dst[i] = __float2half(values[i]);
        }
    } else {
        for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
            dst[i] = __float2half(src[i] * inv_rms * a.kv_norm[i]);
        }
    }
    const int pairs = a.qk_rope >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(pos), a.freq[p], &s, &c);
        s *= a.cos_sin_scale;
        c *= a.cos_sin_scale;
        const float x0             = src[a.kv_lora + 2 * p];
        const float x1             = src[a.kv_lora + 2 * p + 1];
        dst[a.kv_lora + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[a.kv_lora + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Leading half-split (NeoX) RoPE in-place on x[T][heads][dim]:
// rotates [0..rope_dim-1] in pairs (p, p + rope_dim/2), leaves [rope_dim..dim-1] untouched.
__global__ void rotate_neox_leading_f32_kernel(float* __restrict__ x, int tokens, int heads,
                                               int dim, int rope_dim,
                                               const std::int32_t* __restrict__ positions,
                                               const float* __restrict__ freq,
                                               float cos_sin_scale) {
    const int half        = rope_dim >> 1;
    const std::int64_t id = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n  = std::int64_t(tokens) * heads * half;
    if (id >= n) { return; }
    const int p  = int(id % half);
    const int th = int(id / half);
    const int t  = th / heads;
    float* row   = x + std::int64_t(th) * dim;
    float s, c;
    ninfer::ops::rope_sincos(float(positions[t]), freq[p], &s, &c);
    s *= cos_sin_scale;
    c *= cos_sin_scale;
    const float x0 = row[p];
    const float x1 = row[p + half];
    row[p]         = x0 * c - x1 * s;
    row[p + half]  = x0 * s + x1 * c;
}

// 1:1 DSA Indexer K post: full LayerNorm(index_dim, eps) with mean subtraction, weight, and bias,
// then leading half-split (NeoX) RoPE on [0..rope_dim-1], stored as F16 [index_dim].
__global__ void indexer_k_post_kernel(IndexerKPostArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int d      = a.index_dim;
    const float* src = a.k_raw + std::int64_t(t) * d;
    extern __shared__ float sh[]; // [d] normalized values + [8] reduction scratch
    float* kn    = sh;
    float* rsmem = sh + d;

    float sum = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { sum += src[i]; }
    const float mean = block_sum(sum, rsmem) / float(d);

    float var_sum = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float diff = src[i] - mean;
        var_sum += diff * diff;
    }
    const float inv_std = rsqrtf(block_sum(var_sum, rsmem) / float(d) + a.eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        kn[i] = (src[i] - mean) * inv_std * a.k_norm[i] + a.k_norm_bias[i];
    }
    __syncthreads();

    const int seq  = a.sequences ? a.sequences[t] : a.sequence;
    const int pos  = a.positions[t];
    const int slot = a.slots ? a.slots[t] : pos;
    __half* dst    = a.cache + std::int64_t(seq) * a.seq_stride + std::int64_t(slot) * d;

    const int half = a.rope_dim >> 1;
    for (int p = threadIdx.x; p < half; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(pos), a.freq[p], &s, &c);
        s *= a.cos_sin_scale;
        c *= a.cos_sin_scale;
        const float x0 = kn[p];
        const float x1 = kn[p + half];
        dst[p]         = __float2half(x0 * c - x1 * s);
        dst[p + half]  = __float2half(x0 * s + x1 * c);
    }
    for (int i = a.rope_dim + threadIdx.x; i < d; i += blockDim.x) {
        dst[i] = __float2half(kn[i]);
    }
}

// 1:1 token-level DSA indexer scoring for decode/verify/branches: causal keys g in [0..pos].
__global__ void indexer_scores_kernel(IndexerScoreArgs a) {
    const int t   = blockIdx.y;
    const int g   = blockIdx.x * blockDim.y + threadIdx.y;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if (pos + 1 <= a.top_k || g > pos) { return; }
    const int seq    = a.sequences ? a.sequences[t] : a.sequence;
    const __half* pk = a.k_cache + std::int64_t(seq) * a.k_seq_stride +
                       std::int64_t(g) * a.index_dim;
    const float* qt  = a.iq + std::int64_t(t) * a.index_heads * a.index_dim;
    const float* wt  = a.weights + std::int64_t(t) * a.index_heads;
    const int lane   = threadIdx.x; // 0..31
    float kreg[4];
    for (int i = 0; i < 4; ++i) {
        const int c = lane + i * 32;
        kreg[i]     = c < a.index_dim ? __half2float(pk[c]) : 0.0F;
    }
    float total = 0.0F;
    for (int h = 0; h < a.index_heads; ++h) {
        const float* qh = qt + h * a.index_dim;
        float dot       = 0.0F;
        for (int i = 0; i < 4; ++i) {
            const int c = lane + i * 32;
            if (c < a.index_dim) { dot += qh[c] * kreg[i]; }
        }
        dot = warp_sum(dot);
        if (lane == 0) { total += fmaxf(dot, 0.0F) * wt[h]; }
    }
    if (lane == 0) { a.scores[std::int64_t(t) * a.width + g] = total * a.score_scale; }
}

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
    if (isnan(f)) { return 0U; }
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

// One block per token: exact 1:1 causal radix top-k over [0..pos] (n = pos + 1).
// When n <= top_k, sets out_count[t] = 0 to signal dense causal attention [0..pos].
__global__ void indexer_select_tokens_kernel(const float* __restrict__ scores, int width,
                                             int tokens,
                                             const std::int32_t* __restrict__ positions, int top_k,
                                             std::int32_t* __restrict__ out_pos,
                                             std::int32_t* __restrict__ out_count) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int n = positions[t] + 1;
    if (n <= top_k) {
        if (threadIdx.x == 0) { out_count[t] = 0; }
        return;
    }
    const float* row     = scores + std::int64_t(t) * width;
    constexpr int kWarps = 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ std::int32_t counts[kWarps][16];

    std::uint32_t thresh = 0U;
    int above            = 0;
    for (int shift = 28; shift >= 0; shift -= 4) {
        int count = 0;
        for (int g = threadIdx.x; (g & ~31) < n; g += blockDim.x) {
            std::uint32_t key = 0U;
            bool held         = g < n;
            if (held) {
                key  = float_to_ordered_u32(row[g]);
                held = shift == 28 || (key >> (shift + 4)) == thresh;
            }
            std::uint32_t mask = __ballot_sync(0xffffffffU, held);
            for (int bit = 0; bit < 4; ++bit) {
                const std::uint32_t ones = __ballot_sync(0xffffffffU, (key >> (shift + bit)) & 1U);
                mask &= (lane >> bit) & 1 ? ones : ~ones;
            }
            count += __popc(mask);
        }
        if (lane < 16) { counts[warp][lane] = count; }
        __syncthreads();
        int digit = 0, more = above;
        for (int d = 15; d >= 0; --d) {
            int here = 0;
            for (int w = 0; w < kWarps; ++w) { here += counts[w][d]; }
            digit = d;
            if (more + here >= top_k) { break; }
            more += here;
        }
        above  = more;
        thresh = (thresh << 4) | std::uint32_t(digit);
        __syncthreads();
    }

    const int need_eq = top_k - above;
    std::int32_t* dst = out_pos + std::int64_t(t) * top_k;
    int taken_gt = 0, taken_eq = 0;
    for (int first = 0; first < n; first += blockDim.x) {
        const int g             = first + threadIdx.x;
        const std::uint32_t key = g < n ? float_to_ordered_u32(row[g]) : 0U;
        const bool gt = g < n && key > thresh, eq = g < n && key == thresh;
        const std::uint32_t gts = __ballot_sync(0xffffffffU, gt);
        const std::uint32_t eqs = __ballot_sync(0xffffffffU, eq);
        if (lane == 0) {
            counts[warp][0] = __popc(gts);
            counts[warp][1] = __popc(eqs);
        }
        __syncthreads();
        const std::uint32_t before = (1U << lane) - 1U;
        int gt_at = taken_gt + __popc(gts & before), eq_at = taken_eq + __popc(eqs & before);
        for (int w = 0; w < kWarps; ++w) {
            if (w < warp) {
                gt_at += counts[w][0];
                eq_at += counts[w][1];
            }
            taken_gt += counts[w][0];
            taken_eq += counts[w][1];
        }
        __syncthreads();
        if (gt || (eq && eq_at < need_eq)) {
            dst[gt_at + min(eq_at, need_eq)] = g;
        }
    }
    if (threadIdx.x == 0) { out_count[t] = top_k; }
}

struct IndexerFoldArgs {
    const float* dots;
    const float* weights;
    float scale;
    int heads, keys, first_key, first_position, top_k;
    float* scores;
    int width;
};

__global__ void indexer_fold_kernel(IndexerFoldArgs a) {
    const int t   = blockIdx.y;
    const int g   = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = a.first_position + t;
    if (g >= a.keys || pos + 1 <= a.top_k || a.first_key + g > pos) { return; }
    const float* dots = a.dots + std::int64_t(t) * a.heads * a.keys + g;
    const float* w    = a.weights + std::int64_t(t) * a.heads;
    float total       = 0.0F;
    for (int h = 0; h < a.heads; ++h) {
        total += fmaxf(dots[std::int64_t(h) * a.keys], 0.0F) * w[h];
    }
    a.scores[std::int64_t(t) * a.width + a.first_key + g] = total * a.scale;
}

__global__ void half_to_f32_kernel(const __half* __restrict__ x, float* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __half2float(x[i]); }
}

// Absorbed MLA split-K attention WITHOUT sinks or sliding window.
__global__ void mla_attention_split_kernel(MlaAttentionArgs a) {
    const int th    = blockIdx.x;
    const int split = blockIdx.y;
    const int t     = th / a.heads;
    if (t >= a.tokens) { return; }

    const int seq            = a.sequences ? a.sequences[t] : a.sequence;
    const int pos            = a.positions[t];
    const int lat_dim        = a.kv_lora + a.qk_rope;
    const bool indexed       = a.vis_count != nullptr && a.vis_count[t] > 0;
    const int vis_n          = indexed ? a.vis_count[t] : (pos + 1);
    const std::int32_t* vpos = indexed ? (a.vis_pos + std::int64_t(t) * a.top_k) : nullptr;

    const int begin = int(std::int64_t(vis_n) * split / a.splits);
    const int end   = int(std::int64_t(vis_n) * (split + 1) / a.splits);

    constexpr int kWarps = 4, kReads = 3, kValueReads = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int value_words = a.kv_lora / 8, row_words = lat_dim / 8;
    const uint4* qh = reinterpret_cast<const uint4*>(a.q + std::int64_t(th) * lat_dim);
    const uint4* kc =
        reinterpret_cast<const uint4*>(a.cache + std::int64_t(seq) * a.cache_seq_stride);
    const auto eight = [](const uint4& w, float* out) {
        const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
        for (int i = 0; i < 4; ++i) {
            __half2 pair;
            pair.x         = __ushort_as_half(static_cast<unsigned short>(words[i]));
            pair.y         = __ushort_as_half(static_cast<unsigned short>(words[i] >> 16));
            out[2 * i]     = __half2float(pair.x);
            out[2 * i + 1] = __half2float(pair.y);
        }
    };
    float qv[kReads][8];
    for (int i = 0; i < kReads; ++i) {
        const int c = lane + i * 32;
        eight(c < row_words ? qh[c] : make_uint4(0U, 0U, 0U, 0U), qv[i]);
    }
    float acc[kValueReads][8] = {};
    float m_val               = -1e30F;
    float l_val               = 0.0F;
    for (int idx = begin + warp; idx < end; idx += kWarps) {
        const int kp     = indexed ? vpos[idx] : idx;
        const uint4* row = kc + std::int64_t(kp) * row_words;
        float kv[kReads][8];
        float dot = 0.0F;
        for (int i = 0; i < kReads; ++i) {
            const int c = lane + i * 32;
            if (c < row_words) {
                eight(row[c], kv[i]);
                for (int e = 0; e < 8; ++e) { dot += qv[i][e] * kv[i][e]; }
            } else {
                for (int e = 0; e < 8; ++e) { kv[i][e] = 0.0F; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) { dot += __shfl_xor_sync(0xffffffffU, dot, off); }
        const float score = dot * a.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = l_val > 0.0F ? expf(m_val - m_new) : 0.0F;
        const float w     = expf(score - m_new);
        l_val             = l_val * alpha + w;
        for (int i = 0; i < kValueReads; ++i) {
            for (int e = 0; e < 8; ++e) { acc[i][e] = acc[i][e] * alpha + w * kv[i][e]; }
        }
        m_val = m_new;
    }

    __shared__ float maxima[kWarps], sums[kWarps], parts[kWarps][kValueReads * 32 * 8];
    if (lane == 0) { maxima[warp] = l_val > 0.0F ? m_val : -1e30F; }
    __syncthreads();
    float m_all = maxima[0];
    for (int w = 1; w < kWarps; ++w) { m_all = fmaxf(m_all, maxima[w]); }
    const float mine = l_val > 0.0F ? expf(m_val - m_all) : 0.0F;
    if (lane == 0) { sums[warp] = l_val * mine; }
    for (int i = 0; i < kValueReads; ++i) {
        for (int e = 0; e < 8; ++e) { parts[warp][(lane + i * 32) * 8 + e] = acc[i][e] * mine; }
    }
    __syncthreads();
    float l_all = 0.0F;
    for (int w = 0; w < kWarps; ++w) { l_all += sums[w]; }

    if (a.splits == 1) {
        const float inv = l_all > 0.0F ? (1.0F / l_all) : 0.0F;
        __nv_bfloat16* o = a.out + std::int64_t(th) * a.kv_lora;
        for (int c = threadIdx.x; c < value_words * 8; c += blockDim.x) {
            float sum = 0.0F;
            for (int w = 0; w < kWarps; ++w) { sum += parts[w][c]; }
            o[c] = __float2bfloat16(sum * inv);
        }
    } else {
        const std::size_t stride = std::size_t(a.kv_lora) + 2;
        float* dst = a.partial + (std::size_t(th) * a.splits + split) * stride;
        if (threadIdx.x == 0) {
            dst[0] = m_all;
            dst[1] = l_all;
        }
        for (int c = threadIdx.x; c < value_words * 8; c += blockDim.x) {
            float sum = 0.0F;
            for (int w = 0; w < kWarps; ++w) { sum += parts[w][c]; }
            dst[2 + c] = sum;
        }
    }
}

__global__ void mla_attention_reduce_kernel(MlaAttentionArgs a) {
    const int th = blockIdx.x;
    if (th >= a.tokens * a.heads) { return; }
    const std::size_t stride = std::size_t(a.kv_lora) + 2;
    const float* base        = a.partial + std::size_t(th) * a.splits * stride;
    float m_max              = -1e30F;
    for (int s = 0; s < a.splits; ++s) {
        if (base[s * stride + 1] > 0.0F) { m_max = fmaxf(m_max, base[s * stride]); }
    }
    float denom = 0.0F;
    for (int s = 0; s < a.splits; ++s) {
        const float ms = base[s * stride];
        const float ls = base[s * stride + 1];
        if (ls > 0.0F) { denom += ls * expf(ms - m_max); }
    }
    const float inv  = denom > 0.0F ? (1.0F / denom) : 0.0F;
    __nv_bfloat16* o = a.out + std::int64_t(th) * a.kv_lora;
    for (int c = threadIdx.x; c < a.kv_lora; c += blockDim.x) {
        float sum = 0.0F;
        for (int s = 0; s < a.splits; ++s) {
            const float ms = base[s * stride];
            const float ls = base[s * stride + 1];
            if (ls > 0.0F) { sum += base[s * stride + 2 + c] * expf(ms - m_max); }
        }
        o[c] = __float2bfloat16(sum * inv);
    }
}

__global__ void mla_gather_rows_kernel(const __half* __restrict__ cache,
                                       const std::int32_t* __restrict__ vis_pos,
                                       const std::int32_t* __restrict__ vis_count, int top_k,
                                       int row_words, uint2* __restrict__ rows) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= top_k) { return; }
    const bool held   = i < vis_count[t];
    const uint2* from = reinterpret_cast<const uint2*>(cache) +
                        (held ? std::int64_t(vis_pos[std::int64_t(t) * top_k + i]) * row_words : 0);
    uint2* to         = rows + (std::int64_t(t) * top_k + i) * row_words;
    for (int c = threadIdx.x; c < row_words; c += blockDim.x) {
        to[c] = held ? from[c] : make_uint2(0U, 0U);
    }
}

constexpr float kMlaWeightScale = 32768.0F;

struct MlaWeightArgs {
    const float* scores;
    __half* weights;
    int keys, heads, first_key;
    const std::int32_t* vis_count;
    float scale;
};

// Standard causal softmax weights (NO sinks!) scaled by kMlaWeightScale for FP16 precision.
__global__ void mla_prompt_weights_kernel(MlaWeightArgs a) {
    const int th = blockIdx.x, t = th / a.heads;
    const int hi     = a.vis_count != nullptr ? a.vis_count[t] : (a.first_key + t + 1);
    const float* s   = a.scores + std::int64_t(th) * a.keys;
    __half* w        = a.weights + std::int64_t(th) * a.keys;
    __shared__ float smem[8];
    float best = -INFINITY;
    for (int j = threadIdx.x; j < hi; j += blockDim.x) {
        best = fmaxf(best, s[j] * a.scale);
    }
    for (int i = 16; i > 0; i >>= 1) { best = fmaxf(best, __shfl_xor_sync(0xffffffffU, best, i)); }
    if ((threadIdx.x & 31) == 0) { smem[threadIdx.x >> 5] = best; }
    __syncthreads();
    for (int i = 0; i < blockDim.x / 32; ++i) { best = fmaxf(best, smem[i]); }
    __syncthreads();
    float sum = 0.0F;
    for (int j = threadIdx.x; j < hi; j += blockDim.x) { sum += expf(s[j] * a.scale - best); }
    const float denom = block_sum(sum, smem);
    const float k     = denom > 0.0F ? (kMlaWeightScale / denom) : 0.0F;
    for (int j = threadIdx.x; j < a.keys; j += blockDim.x) {
        w[j] = __float2half(j < hi ? expf(s[j] * a.scale - best) * k : 0.0F);
    }
}

// Pure FP32 sigmoid + correction bias top-k routing (NO cache-favoring ExpertRouteBias).
__global__ void route_sigmoid_bias_kernel(const float* __restrict__ logits,
                                          const float* __restrict__ bias, int tokens, int experts,
                                          int top_k, float scale, bool norm_topk_prob,
                                          std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights) {
    const int t = blockIdx.x, e = threadIdx.x, warp = e >> 5;
    if (t >= tokens) { return; }
    extern __shared__ float s_values[];
    const int candidates = (blockDim.x >> 5) * top_k;
    int* s_ids           = reinterpret_cast<int*>(s_values + candidates);
    float* s_scores      = s_values + 2 * candidates;
    int* s_chosen        = reinterpret_cast<int*>(s_scores + top_k);
    const bool real      = e < experts;
    const float score    = real ? sigmoid_f(logits[std::int64_t(t) * experts + e]) : 0.0F;
    const float value    = real ? ops::route_order(score + (bias != nullptr ? bias[e] : 0.0F))
                                : -INFINITY;
    const int place      = ops::warp_route_rank(value);
    if (place < top_k) {
        s_values[warp * top_k + place] = value;
        s_ids[warp * top_k + place]    = e;
    }
    __syncthreads();
    if (real && place < top_k) {
        const int rank = ops::candidate_route_rank(s_values, s_ids, candidates, value, e);
        if (rank < top_k) {
            s_scores[rank] = score;
            s_chosen[rank] = e;
        }
    }
    __syncthreads();
    if (e < top_k) {
        float w_val = s_scores[e];
        if (norm_topk_prob) {
            float sum = 0.0F;
            for (int k = 0; k < top_k; ++k) { sum += s_scores[k]; }
            w_val = w_val / (sum + 1e-20F);
        }
        ids[t * top_k + e]     = s_chosen[e];
        weights[t * top_k + e] = w_val * scale;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(silu_f(gate[i]) * up[i]); }
}

__global__ void unclamped_swiglu_kernel(const float* __restrict__ gate,
                                        const float* __restrict__ up, std::int64_t x_stride,
                                        int rows, int width, const float* __restrict__ scale,
                                        int per_token, __nv_bfloat16* __restrict__ out,
                                        std::int64_t out_stride) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= width) { return; }
    const float sc        = scale != nullptr ? scale[r / per_token] : 1.0F;
    const std::int64_t at = std::int64_t(r) * x_stride + i;
    const float g         = gate[at] * sc;
    const float u         = up[at] * sc;
    out[std::int64_t(r) * out_stride + i] = __float2bfloat16(ops::portable_silu(g) * u);
}

__global__ void unclamped_swiglu_q8_1_kernel(const float* __restrict__ x, std::int64_t x_stride,
                                             int rows, int width, const float* __restrict__ scale,
                                             int per_token, std::int8_t* __restrict__ qs,
                                             half2* __restrict__ ds, bool transposed) {
    const int r = int(blockIdx.y);
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (r >= rows || i >= width) { return; }
    const float sc = scale != nullptr ? scale[r / per_token] : 1.0F;
    const float* p = x + std::int64_t(r) * x_stride;
    const float g  = p[i] * sc;
    const float u  = p[width + i] * sc;
    const float v  = __bfloat162float(__float2bfloat16(ops::portable_silu(g) * u));
    ops::gguf::quantize_q8_1_value<true>(v, i, r, qs, ds, width, transposed);
}

__global__ void moe_combine_replace_kernel(float* __restrict__ y, int tokens, int width,
                                           const float* __restrict__ rows,
                                           const float* __restrict__ weights, int top_k,
                                           const unsigned long long* __restrict__ fixed) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * width;
    if (idx >= total) { return; }
    if (fixed != nullptr) {
        y[idx] = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[idx])) *
                                    (1.0 / 4294967296.0));
        return;
    }
    const int t = int(idx / width);
    const int i = int(idx % width);
    float acc   = 0.0F;
    for (int k = 0; k < top_k; ++k) {
        acc += weights[t * top_k + k] * rows[std::int64_t(t * top_k + k) * width + i];
    }
    y[idx] = acc;
}

__global__ void moe_weighted_rows_add_kernel(const float* __restrict__ rows,
                                             const std::int32_t* __restrict__ ids,
                                             const float* __restrict__ weights, int per_token,
                                             int row_values,
                                             unsigned long long* __restrict__ fixed) {
    const std::int64_t first = std::int64_t(blockIdx.x) * per_token;
    for (int r = threadIdx.x; r < row_values; r += blockDim.x) {
        unsigned long long sum = 0;
        for (int k = 0; k < per_token; ++k) {
            const std::int64_t p = first + k;
            if (ids[p] < 0) { continue; }
            sum += static_cast<unsigned long long>(
                ops::fixed_product(rows[p * row_values + r], weights[p]));
        }
        fixed[std::int64_t(blockIdx.x) * row_values + r] += sum;
    }
}

__global__ void add_fixed_kernel(unsigned long long* __restrict__ sums,
                                 const unsigned long long* __restrict__ products,
                                 const std::int32_t* __restrict__ flag, std::int64_t n) {
    if (*flag == 0) { return; }
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { sums[i] += products[i]; }
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src,
                               std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

__global__ void add_two_f32_kernel(float* __restrict__ dst, const float* __restrict__ a,
                                   const float* __restrict__ b, std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += a[i] + b[i]; }
}

__global__ void guard_columns_kernel(__nv_bfloat16* __restrict__ x, int rows, int columns,
                                     float* __restrict__ scale) {
    const int c = blockIdx.x;
    if (c >= columns) { return; }
    __nv_bfloat16* col = x + std::int64_t(c) * rows;
    float max_sum      = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < rows; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float s       = 0.0F;
        for (int j = 0; j < 4; ++j) { s += __bfloat162float(col[base + sub + j]); }
        s += __shfl_xor_sync(0xffffffffU, s, 1);
        s += __shfl_xor_sync(0xffffffffU, s, 2);
        s += __shfl_xor_sync(0xffffffffU, s, 4);
        max_sum = fmaxf(max_sum, fabsf(s));
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    max_sum        = warp_max(max_sum);
    if (lane == 0) { smem[warp] = max_sum; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float m = lane < warps ? smem[lane] : 0.0F;
        m       = warp_max(m);
        if (lane == 0) { smem[0] = m; }
    }
    __syncthreads();
    const int k = f16_sum_exponent(smem[0]);
    if (threadIdx.x == 0) { scale[c] = ldexpf(1.0F, k); }
    if (k > 0) {
        const float inv = ldexpf(1.0F, -k);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) {
            col[i] = __float2bfloat16(__bfloat162float(col[i]) * inv);
        }
    }
}

__global__ void unscale_columns_kernel(float* __restrict__ out, std::int64_t stride, int rows,
                                       int columns, const float* __restrict__ scale) {
    const int c = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= columns || r >= rows) { return; }
    const float sc = scale[c];
    if (sc != 1.0F) { out[std::int64_t(c) * stride + r] *= sc; }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

__global__ void publish_expert_lookahead_kernel(const std::int32_t* __restrict__ d_ids,
                                                const float* __restrict__ d_weights, int tokens,
                                                int top_k, std::uint32_t target_li,
                                                std::uint32_t kind,
                                                std::uint32_t* __restrict__ d_seq,
                                                ExpertLookaheadRing* __restrict__ ring) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        const std::uint32_t seq = (*d_seq) + 1U;
        *d_seq                  = seq;
        s_seq                   = seq;
    }
    __syncthreads();
    const std::uint32_t seq = s_seq;
    ExpertLookaheadSlot& sl = ring->slots[seq & (kExpertLookaheadRingSize - 1U)];
    const int total         = min(tokens * top_k, int(kExpertLookaheadMaxIds));
    const bool has_w        = d_weights != nullptr;
    for (int i = int(threadIdx.x); i < total; i += int(blockDim.x)) {
        const int r   = i / tokens;
        const int t   = i % tokens;
        const int idx = t * top_k + r;
        sl.ids[i]     = d_ids[idx];
        if (has_w) { sl.score_fp16[i] = __half_as_ushort(__float2half(d_weights[idx])); }
    }
    if (threadIdx.x == 0) {
        sl.target_li  = target_li;
        sl.tokens     = std::uint32_t(tokens);
        sl.top_k      = std::uint32_t(top_k);
        sl.count      = std::uint32_t(total);
        sl.kind       = kind;
        sl.has_scores = has_w ? 1U : 0U;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        sl.seq           = seq;
        __threadfence_system();
        ring->latest_seq = seq;
    }
}

} // namespace

void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out,
              cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (n <= kGemvRows) {
        gemv_f32_kernel<<<m, 256, 0, stream>>>(m, n, k, w, x, out);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasSgemm(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, k, x, k, &beta,
                    out, m) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("xing4_1_flash: cublasSgemm failed");
    }
}

void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, CUDA_R_16BF, k, x,
                     CUDA_R_16BF, k, &beta, out, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("xing4_1_flash: cublasGemmEx (bf16->f32) failed");
    }
}

void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream, int ldc) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, CUDA_R_16BF, k, x,
                     CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, ldc > 0 ? ldc : m, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("xing4_1_flash: cublasGemmEx (bf16->bf16) failed");
    }
}

void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream, bool b_by_input, std::int64_t b_head_stride) {
    if (tokens <= 0 || heads <= 0) { return; }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmStridedBatchedEx(blas.handle(), b_by_input ? CUBLAS_OP_N : CUBLAS_OP_T,
                                   CUBLAS_OP_N, n, tokens, k, &alpha, b, CUDA_R_16BF,
                                   b_by_input ? n : k,
                                   b_head_stride != 0 ? b_head_stride : std::int64_t(n) * k, a,
                                   CUDA_R_16BF, a_token_stride, a_head_stride, &beta, out,
                                   CUDA_R_32F, out_token_stride, out_head_stride, heads,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
        CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("xing4_1_flash: cublasGemmStridedBatchedEx failed");
    }
}

void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    rms_rows_kernel<<<tokens, 256, 0, stream>>>(x, x_stride, n, tokens, w, eps, out, out_f32);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, float cos_sin_scale,
                    __nv_bfloat16* q_nope_bf16, float* q_pe_out, cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    split_rotate_q_kernel<<<tokens * heads, 128, 0, stream>>>(
        q, tokens, heads, qk_nope, qk_rope, positions, freq, cos_sin_scale, q_nope_bf16, q_pe_out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    pack_absorbed_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q_abs, q_pe, tokens, heads, kv_lora, qk_rope, out_q);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    if (args.basis.rounds > 0) {
        const std::size_t shared = 2 * sizeof(float) * std::size_t(args.kv_lora);
        mla_kv_post_kernel<true><<<args.tokens, 256, shared, stream>>>(args);
    } else {
        mla_kv_post_kernel<false><<<args.tokens, 256, 0, stream>>>(args);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rotate_neox_leading_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                             const std::int32_t* positions, const float* freq, float cos_sin_scale,
                             cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * heads * (rope_dim >> 1);
    if (total <= 0) { return; }
    rotate_neox_leading_f32_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        x, tokens, heads, dim, rope_dim, positions, freq, cos_sin_scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_k_post(const IndexerKPostArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    const std::size_t shmem = (std::size_t(args.index_dim) + 8) * sizeof(float);
    indexer_k_post_kernel<<<args.tokens, 128, shmem, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream) {
    if (args.width <= 0 || args.tokens <= 0) { return; }
    dim3 block(32, 4);
    dim3 grid((args.width + 3) / 4, args.tokens);
    indexer_scores_kernel<<<grid, block, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kIndexerKeys = 4096;

} // namespace

std::size_t indexer_prompt_scores_bytes(int index_heads, int index_dim) {
    return (std::size_t(index_dim) + std::size_t(kIndexerPromptBatch) * index_heads) *
           kIndexerKeys * sizeof(float);
}

void indexer_prompt_scores(const IndexerScoreArgs& args, int first_position, void* workspace,
                           std::size_t workspace_bytes, cudaStream_t stream) {
    if (args.sequences != nullptr || first_position < 0 || args.tokens <= 0 ||
        args.tokens > kIndexerPromptBatch ||
        workspace_bytes < indexer_prompt_scores_bytes(args.index_heads, args.index_dim)) {
        throw std::invalid_argument("xing4_1_flash indexer_prompt_scores: invalid call");
    }
    const int total_keys = first_position + args.tokens;
    if (total_keys <= args.top_k) { return; } // every token in this batch attends densely
    const __half* k_rows = args.k_cache + std::int64_t(args.sequence) * args.k_seq_stride;
    auto* keys           = static_cast<float*>(workspace);
    float* dots          = keys + std::int64_t(kIndexerKeys) * args.index_dim;
    for (int p = 0; p < total_keys; p += kIndexerKeys) {
        const int count      = std::min(kIndexerKeys, total_keys - p);
        const std::int64_t n = std::int64_t(count) * args.index_dim;
        half_to_f32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
            k_rows + std::int64_t(p) * args.index_dim, keys, n);
        NINFER_CUDA_CHECK(cudaGetLastError());
        gemm_f32(count, args.tokens * args.index_heads, args.index_dim, keys, args.iq, dots,
                 stream);
        const dim3 grid((count + 255) / 256, args.tokens);
        indexer_fold_kernel<<<grid, 256, 0, stream>>>(
            {dots, args.weights, args.score_scale, args.index_heads, count, p, first_position,
             args.top_k, args.scores, args.width});
        NINFER_CUDA_CHECK(cudaGetLastError());
    }
}

void indexer_select_tokens(const float* scores, int width, int tokens,
                           const std::int32_t* positions, int top_k, std::int32_t* out_pos,
                           std::int32_t* out_count, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    indexer_select_tokens_kernel<<<tokens, 256, 0, stream>>>(scores, width, tokens, positions,
                                                             top_k, out_pos, out_count);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora, int splits) {
    return std::size_t(tokens) * heads * splits * (std::size_t(kv_lora) + 2);
}

void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream) {
    if (args.kv_lora % 8 != 0 || args.kv_lora > 512 || args.qk_rope % 8 != 0 ||
        args.kv_lora + args.qk_rope > 768 || args.splits < 1) {
        throw std::invalid_argument("xing4_1_flash mla_attention: unsupported latent rows");
    }
    if (args.tokens <= 0) { return; }
    const int th = args.tokens * args.heads;
    dim3 grid(th, args.splits);
    mla_attention_split_kernel<<<grid, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
    if (args.splits > 1) {
        mla_attention_reduce_kernel<<<th, 256, 0, stream>>>(args);
        NINFER_CUDA_CHECK(cudaGetLastError());
    }
}

namespace {

// Sized for Xing's 128 attention heads (4x Hy4's 32 heads) so prompt workspace stays ~62 MiB.
constexpr int kMlaRunTokens    = 32;
constexpr int kMlaGatherTokens = 8;

std::size_t mla_aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

struct MlaGroup {
    __half* keys;
    float* scores;
    __half* weights;
    float* out;
};

std::size_t mla_group_bytes(int tokens, int heads, int kv_lora, int row, int keys, int key_rows) {
    const std::size_t cells = std::size_t(tokens) * heads;
    return mla_aligned(std::size_t(key_rows) * row * 2) + mla_aligned(cells * keys * 4) +
           mla_aligned(cells * keys * 2) + mla_aligned(cells * kv_lora * 4);
}

MlaGroup mla_group(void* workspace, int tokens, int heads, int row, int keys, int key_rows) {
    auto* at                = static_cast<std::uint8_t*>(workspace);
    const std::size_t cells = std::size_t(tokens) * heads;
    MlaGroup g{};
    g.keys = reinterpret_cast<__half*>(at);
    at += mla_aligned(std::size_t(key_rows) * row * 2);
    g.scores = reinterpret_cast<float*>(at);
    at += mla_aligned(cells * keys * 4);
    g.weights = reinterpret_cast<__half*>(at);
    at += mla_aligned(cells * keys * 2);
    g.out = reinterpret_cast<float*>(at);
    return g;
}

void mla_product(cublasOperation_t left, int m, int n, int k, float alpha, const __half* a, int lda,
                 std::int64_t stride_a, const __half* b, int ldb, std::int64_t stride_b, float* c,
                 int ldc, std::int64_t stride_c, int batch, cudaStream_t stream) {
    const ops::detail::CublasCall blas(stream);
    const float beta          = 0.0F;
    const cublasStatus_t done = cublasGemmStridedBatchedEx(
        blas.handle(), left, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F, lda, stride_a, b,
        CUDA_R_16F, ldb, stride_b, &beta, c, CUDA_R_32F, ldc, stride_c, batch, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (done != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("xing4_1_flash: prompt attention cuBLAS product failed");
    }
}

} // namespace

std::size_t mla_prompt_attention_bytes(int heads, int kv_lora, int qk_rope, int keys) {
    const int row = kv_lora + qk_rope;
    return std::max(
        mla_group_bytes(kMlaRunTokens, heads, kv_lora, row, keys + kMlaRunTokens - 1,
                        keys + kMlaRunTokens - 1),
        mla_group_bytes(kMlaGatherTokens, heads, kv_lora, row, keys, keys * kMlaGatherTokens));
}

void mla_prompt_attention(const MlaPromptArgs& a, void* workspace, std::size_t workspace_bytes,
                          cudaStream_t stream) {
    const int row    = a.kv_lora + a.qk_rope;
    const int widest = std::max(a.top_k, a.dense_below);
    if (a.tokens <= 0 || a.heads <= 0 || row % 4 != 0 || widest <= 0 || a.first_position < 0 ||
        workspace_bytes < mla_prompt_attention_bytes(a.heads, a.kv_lora, a.qk_rope, widest)) {
        throw std::invalid_argument("xing4_1_flash mla_prompt_attention: invalid call");
    }
    const auto finish = [&](const MlaWeightArgs& w, const __half* values, std::int64_t stride_v,
                            const MlaGroup& g, int t0, int count, int batch) {
        const int cells = count * a.heads;
        mla_prompt_weights_kernel<<<cells, 256, 0, stream>>>(w);
        NINFER_CUDA_CHECK(cudaGetLastError());
        const int queries = cells / batch;
        mla_product(CUBLAS_OP_N, a.kv_lora, queries, w.keys, 1.0F / kMlaWeightScale, values, row,
                    stride_v, g.weights, w.keys, std::int64_t(queries) * w.keys, g.out, a.kv_lora,
                    std::int64_t(queries) * a.kv_lora, batch, stream);
        f32_to_bf16(g.out, a.out + std::int64_t(t0) * a.heads * a.kv_lora,
                    std::int64_t(cells) * a.kv_lora, stream);
    };
    const int runs = std::clamp(a.dense_below - a.first_position, 0, a.tokens);
    for (int t0 = 0; t0 < runs; t0 += kMlaRunTokens) {
        const int count  = std::min(kMlaRunTokens, runs - t0);
        const int first  = a.first_position + t0;
        const int keys   = first + count;
        const MlaGroup g = mla_group(workspace, kMlaRunTokens, a.heads, row,
                                     widest + kMlaRunTokens - 1, widest + kMlaRunTokens - 1);
        const int cells  = count * a.heads;
        mla_product(CUBLAS_OP_T, keys, cells, row, 1.0F, a.cache, row, 0,
                    a.q + std::int64_t(t0) * a.heads * row, row, 0, g.scores, keys, 0, 1, stream);
        finish({g.scores, g.weights, keys, a.heads, first, nullptr, a.scale}, a.cache, 0, g, t0,
               count, 1);
    }
    for (int t0 = runs; t0 < a.tokens; t0 += kMlaGatherTokens) {
        const int count  = std::min(kMlaGatherTokens, a.tokens - t0);
        const MlaGroup g = mla_group(workspace, kMlaGatherTokens, a.heads, row, a.top_k,
                                     a.top_k * kMlaGatherTokens);
        const dim3 grid((a.top_k + 7) / 8, count), block(32, 8);
        mla_gather_rows_kernel<<<grid, block, 0, stream>>>(
            a.cache, a.vis_pos + std::int64_t(t0) * a.top_k, a.vis_count + t0, a.top_k, row / 4,
            reinterpret_cast<uint2*>(g.keys));
        NINFER_CUDA_CHECK(cudaGetLastError());
        const std::int64_t token = std::int64_t(a.top_k) * row;
        mla_product(CUBLAS_OP_T, a.top_k, a.heads, row, 1.0F, g.keys, row, token,
                    a.q + std::int64_t(t0) * a.heads * row, row, std::int64_t(a.heads) * row,
                    g.scores, a.top_k, std::int64_t(a.heads) * a.top_k, count, stream);
        finish({g.scores, g.weights, a.top_k, a.heads, 0, a.vis_count + t0, a.scale}, g.keys, token,
               g, t0, count, count);
    }
}

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, bool norm_topk_prob, std::int32_t* ids, float* weights,
                        cudaStream_t stream) {
    if (tokens <= 0) { return; }
    const int threads = (experts + 31) / 32 * 32;
    if (experts > kMaxRoutedExperts || top_k > kMaxExpertsPerToken || top_k > experts) {
        throw std::invalid_argument("Xing4.1-Flash router: at most 1024 experts and 32 per token");
    }
    const std::size_t shmem = std::size_t(threads / 32 + 1) * top_k * 2 * sizeof(float);
    route_sigmoid_bias_kernel<<<tokens, threads, shmem, stream>>>(
        logits, bias, tokens, experts, top_k, scale, norm_topk_prob, ids, weights);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream) {
    const std::int64_t total = std::int64_t(rows) * width;
    if (total <= 0) { return; }
    swiglu_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(gate, up, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void unclamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width,
                      const float* scale, int per_token, __nv_bfloat16* out,
                      std::int64_t out_stride, cudaStream_t stream, bool split) {
    if (rows <= 0 || width <= 0) { return; }
    dim3 block(256);
    dim3 grid((width + 255) / 256, rows);
    unclamped_swiglu_kernel<<<grid, block, 0, stream>>>(
        x, x + (split ? std::int64_t(rows) * x_stride : std::int64_t(width)), x_stride, rows, width,
        scale, std::max(per_token, 1), out, out_stride);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void unclamped_swiglu_q8_1(const float* x, std::int64_t x_stride, int rows, int width,
                           const float* scale, int per_token, void* q8_out, bool transposed,
                           cudaStream_t stream) {
    if (rows <= 0 || width <= 0) { return; }
    auto* qs = static_cast<std::int8_t*>(q8_out);
    auto* ds = reinterpret_cast<half2*>(
        static_cast<std::byte*>(q8_out) +
        ops::gguf::vector_activation_scales_offset(width, rows));
    dim3 grid((width + 255) / 256, rows);
    unclamped_swiglu_q8_1_kernel<<<grid, 256, 0, stream>>>(
        x, x_stride, rows, width, scale, std::max(per_token, 1), qs, ds, transposed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

struct UnclampedMiddle {
    const float* __restrict__ gate;
    const float* __restrict__ up;
    std::int64_t stride;
    const float* __restrict__ scale;
    int per_token;

    __device__ __forceinline__ float4 operator()(int pair, int i0) const {
        const float sc  = scale != nullptr ? scale[pair / per_token] : 1.0F;
        const float4 g4 = *reinterpret_cast<const float4*>(gate + pair * stride + i0);
        const float4 u4 = *reinterpret_cast<const float4*>(up + pair * stride + i0);
        const auto one  = [sc](float a, float b) {
            return __bfloat162float(__float2bfloat16(ops::portable_silu(a * sc) * (b * sc)));
        };
        return make_float4(one(g4.x, u4.x), one(g4.y, u4.y), one(g4.z, u4.z), one(g4.w, u4.w));
    }
};

void unclamped_swiglu_matrix(const float* x, int pairs, int width, const float* scale,
                             int per_token, const ops::gguf::MoeMatrixActivation& plan,
                             const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream,
                             bool split) {
    ops::gguf::quantize_moe_glu_activation(
        plan, routing, pairs,
        UnclampedMiddle{x, x + (split ? std::int64_t(pairs) * width : std::int64_t(width)),
                        std::int64_t(split ? 1 : 2) * width, scale, std::max(per_token, 1)},
        out, stream);
}

void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    if (total <= 0) { return; }
    moe_combine_replace_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        y, tokens, width, rows, weights, top_k, fixed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void moe_weighted_rows_add(const float* rows, const std::int32_t* ids, const float* weights,
                           int tokens, int per_token, int row_values, unsigned long long* fixed,
                           cudaStream_t stream) {
    if (tokens <= 0 || per_token <= 0 || row_values <= 0) { return; }
    moe_weighted_rows_add_kernel<<<tokens, 256, 0, stream>>>(rows, ids, weights, per_token,
                                                             row_values, fixed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    add_fixed_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        sums, static_cast<const unsigned long long*>(products), flag, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    add_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_two_f32(float* dst, const float* a, const float* b, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    add_two_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, a, b, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream) {
    if (columns <= 0) { return; }
    guard_columns_kernel<<<columns, 256, 0, stream>>>(x, rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream) {
    if (columns <= 0 || out_rows <= 0) { return; }
    dim3 block(256);
    dim3 grid((out_rows + 255) / 256, columns);
    unscale_columns_kernel<<<grid, block, 0, stream>>>(out, out_stride, out_rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(in, out, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void publish_expert_lookahead(const std::int32_t* d_ids, int tokens, int top_k,
                              std::uint32_t target_li, std::uint32_t kind, std::uint32_t* d_seq,
                              ExpertLookaheadRing* mapped_ring, cudaStream_t stream,
                              const float* d_weights) {
    if (tokens <= 0 || top_k <= 0 || d_seq == nullptr || mapped_ring == nullptr) { return; }
    publish_expert_lookahead_kernel<<<1, 256, 0, stream>>>(d_ids, d_weights, tokens, top_k,
                                                           target_li, kind, d_seq, mapped_ring);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::xing4_1_flash::kernels
