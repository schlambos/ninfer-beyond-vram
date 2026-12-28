#pragma once

// Decode / verify MLA attention using FP16 Tensor Cores (mma.sync.m16n8k16) with
// FP32 accumulation and Split-KV parallelism for T = 1..8 on sm_80+ (RTX 3090 sm_86).
//
// Ported and adapted from jesdga95/basalt @ dab75a331d6839ecad534e726705b9fb0ff41625:
//   - src/models/hy4flash/kernels/mla.cu:466 (attend_mma_kernel)
//   - src/models/hy4flash/kernels/mla_rows.cuh (RowF16)
//   - include/basalt/kernels/mma_f16.cuh (ldsm4, ldsm4t, mma16816h, MmaSmemCache)
//
// MIT License
// Copyright (c) 2026 Jesús Gulfo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Adaptations for NInfer Hy4.1-Flash (Apache-2.0):
// 1. Adds Split-KV partitioning along blockIdx.z so T=1..8 decode/verify occupies
//    32-64 blocks across RTX 3090's 82 SMs while reusing the existing d_attn_partial
//    buffer (T * mma_splits <= 64, ZERO extra persistent VRAM allocations).
// 2. Copies pre-packed F16 Q directly via uint4 into shared memory (no FP16 pre-scale
//    underflow) and applies a.scale in FP32 inside softmax before expf.
// 3. Reads dynamic positions, sequences, vis_count, vis_pos, and ring indexing from
//    device pointers for full CUDA Graph capture/replay compatibility.
// 4. Emits unnormalized (m_s, l_s, acc[0..511]) partials compatible with NInfer's
//    existing mla_attention_reduce_kernel (which folds in the per-head sink once).
// 5. Guards against empty splits (split_n == 0) and -INFINITY - (-INFINITY) NaNs.

#include "models/hy4_flash/kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ninfer::models::hy4_flash::kernels::mma_decode {

constexpr int kKvLora   = 512;
constexpr int kQkRope   = 64;
constexpr int kRowWidth = kKvLora + kQkRope; // 576 F16 elements (1152 B, 16-byte aligned)
constexpr int kMmaCells = 32;                // KV rows per shared-memory tile
constexpr int kLd       = 584;               // smem row stride in uint16_t (1168 B, bank-conflict free, 16B aligned)
constexpr int kPLd      = 40;                // smem P stride in uint16_t (80 B, 16B aligned)

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// Adapted from basalt/include/basalt/kernels/mma_f16.cuh (MIT)
__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(p))));
}

__device__ __forceinline__ void ldsm4t(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(p))));
}

__device__ __forceinline__ void mma16816h(float (&c)[4], const std::uint32_t (&a)[4],
                                          std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// Dynamic shared memory bytes for G groups of 16 heads (G=1: 61,632 B; G=2: 85,888 B).
// Single-FP16 P@V MMA (Ozaki ph_lo stripped: 2x fewer P@V Tensor Core MMAs, lower SMEM/regs).
template <int G>
constexpr std::size_t mma_decode_smem() {
    constexpr int M = 16 * G;
    return (std::size_t(M) * kLd + std::size_t(kMmaCells) * kLd + std::size_t(M) * kPLd) *
               sizeof(std::uint16_t) +
           (std::size_t(2) * M * 32 + std::size_t(3) * M) * sizeof(float);
}

// Per-device cache for cudaFuncSetAttribute opt-in (adapted from basalt mma_f16.cuh, MIT).
struct MmaSmemCache {
    static constexpr int kMaxDevs = 32;
    std::atomic<std::int8_t> state[kMaxDevs]{}; // 0 unqueried, 1 usable, -1 rejected
};

template <typename KernelFn>
inline bool mma_smem_ready(MmaSmemCache& cache, KernelFn kernel, std::size_t smem_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { return false; }
    const auto try_enable = [dev, kernel, smem_bytes]() {
        int cc_major = 0;
        const bool ok =
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) ==
                cudaSuccess &&
            cc_major >= 8 &&
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes)) == cudaSuccess;
        if (!ok) { (void)cudaGetLastError(); }
        return ok;
    };
    if (dev >= MmaSmemCache::kMaxDevs) { return try_enable(); }
    const std::int8_t s = cache.state[dev].load(std::memory_order_acquire);
    if (s != 0) { return s > 0; }
    const bool ok = try_enable();
    cache.state[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

// Shared on-device visible-token count & dynamic split count so attend_mma_split_kernel and
// mla_attention_reduce_mma_kernel always agree while keeping CUDA graph grid dims fixed.
// Gives each active split >= ~32-64 KV rows (eliminating 32-split reduce overhead on short ctx).
__device__ __forceinline__ int mma_vis_n(const MlaAttentionArgs& a, int t) {
    const int pos      = a.positions[t];
    const bool swa     = a.window_size > 0;
    const bool indexed = !swa && a.vis_count != nullptr && a.vis_count[t] > 0;
    return swa ? min(pos + 1, a.window_size) : (indexed ? a.vis_count[t] : (pos + 1));
}

__device__ __forceinline__ int mma_effective_splits(int vis_n, int max_splits) {
    const int wanted = (vis_n + 63) >> 6; // ceil(vis_n / 64): ~2 tiles/split
    return max(1, min(max_splits, wanted));
}

// Split-KV FP16 Tensor-Core absorbed MLA attention (RowF16 layout, 576 * 2 B rows).
// Grid:  dim3(heads / (16 * G), tokens, splits)
// Block: 256 threads (8 warps)
template <int G>
__global__ void __launch_bounds__(256) attend_mma_split_kernel(MlaAttentionArgs a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int W      = kRowWidth;          // 576
    constexpr int W8     = W / 8;              // 72 uint4 chunks per row
    constexpr int M      = 16 * G;             // heads handled by this block
    constexpr int kPer   = (kMmaCells * W8) / 256; // 32 * 72 / 256 = 9 exact
    static_assert(kMmaCells * W8 == kPer * 256, "tile divides evenly across 256 threads");

    const int tid   = threadIdx.x;
    const int w     = tid >> 5;
    const int lane  = tid & 31;
    const int h0    = blockIdx.x * M;
    const int t     = blockIdx.y;
    const int split = blockIdx.z;

    const int seq        = a.sequences ? a.sequences[t] : a.sequence;
    const int pos        = a.positions[t];
    const bool swa       = a.window_size > 0;
    const bool indexed   = !swa && a.vis_count != nullptr && a.vis_count[t] > 0;
    const int vis_n      = mma_vis_n(a, t);
    const int eff_splits = mma_effective_splits(vis_n, a.splits);
    if (split >= eff_splits) { return; }

    const int lo      = swa ? max(0, pos - a.window_size + 1) : 0;
    const int begin   = (vis_n * split) / eff_splits;
    const int end     = (vis_n * (split + 1)) / eff_splits;
    const int split_n = end - begin;

    const std::size_t p_stride = std::size_t(kKvLora) + 2;

    // Uniform early exit for empty splits.
    if (split_n <= 0) {
        if (tid < M) {
            const std::size_t th = std::size_t(t) * a.heads + std::size_t(h0 + tid);
            float* dst           = a.partial + (th * std::size_t(a.splits) + split) * p_stride;
            dst[0]               = -1e30F;
            dst[1]               = 0.0F;
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char smraw[];
    std::uint16_t* qh = reinterpret_cast<std::uint16_t*>(smraw);
    std::uint16_t* ks = qh + M * kLd;
    std::uint16_t* ph = ks + kMmaCells * kLd;
    float* sp         = reinterpret_cast<float*>(ph + M * kPLd); // [2][M][32]
    float* alpha_s       = sp + 2 * M * 32;
    float* l_s           = alpha_s + M;
    float* m_s           = l_s + M;

    const std::int32_t* vpos =
        indexed ? (a.vis_pos + std::int64_t(t) * a.top_k) : nullptr;
    const std::uint16_t* q_src =
        reinterpret_cast<const std::uint16_t*>(a.q + (std::int64_t(t) * a.heads + h0) * W);
    const std::uint16_t* kc =
        reinterpret_cast<const std::uint16_t*>(a.cache + std::int64_t(seq) * a.cache_seq_stride);

    // Load exact F16 Q verbatim (scale is applied in FP32 inside softmax to avoid subnormal loss).
#pragma unroll
    for (int i = tid; i < M * W8; i += 256) {
        const int h = i / W8;
        const int e = i - h * W8;
        *reinterpret_cast<uint4*>(qh + h * kLd + e * 8) =
            reinterpret_cast<const uint4*>(q_src)[i];
    }

    // Running online softmax state per warp (each warp tracks 2*G heads).
    // Sink is intentionally NOT included here; mla_attention_reduce_kernel adds sinks[h] once.
    float m[2 * G];
    float l[2 * G];
#pragma unroll
    for (int hh = 0; hh < 2 * G; ++hh) {
        m[hh] = -1e30F;
        l[hh] = 0.0F;
    }
    if (tid < M) {
        m_s[tid] = -1e30F;
        l_s[tid] = 0.0F;
    }

    // Output accumulator: each warp keeps 16 heads of group rg and 64*G latent dims.
    float acc[8 * G][4];
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0F;
    }

    const int id = lane >> 3;
    const int r8 = lane & 7;
    const int rg = w % G;
    const int dq = w / G;
    const int kh = (w / G) & 1;
    const int cp = w / (2 * G);

    // Software-pipelined tile prefetch into registers.
    uint4 pre[kPer];
    auto fetch = [&](int j0) {
        const int tn = min(kMmaCells, split_n - j0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i  = tid + k * 256;
            const int c  = i / W8;
            const int ch = i - c * W8;
            pre[k]       = make_uint4(0, 0, 0, 0);
            if (c < tn) {
                const int j    = begin + j0 + c;
                const int kp   = vpos ? vpos[j] : (lo + j);
                const int cell = a.ring > 0 ? (kp % a.ring) : kp;
                pre[k] = *reinterpret_cast<const uint4*>(kc + std::size_t(cell) * W + ch * 8);
            }
        }
    };

    const float scale = a.scale;
    fetch(0);
    for (int j0 = 0; j0 < split_n; j0 += kMmaCells) {
        const int tn = min(kMmaCells, split_n - j0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i  = tid + k * 256;
            const int c  = i / W8;
            const int ch = i - c * W8;
            *reinterpret_cast<uint4*>(ks + c * kLd + ch * 8) = pre[k];
        }
        __syncthreads();
        if (j0 + kMmaCells < split_n) { fetch(j0 + kMmaCells); }

        // S = Q @ K^T (FP16 Tensor Core, FP32 accumulate; 576 dims split into two 288-dim halves).
        {
            float cf[G][4];
#pragma unroll
            for (int nt = 0; nt < G; ++nt) {
                cf[nt][0] = cf[nt][1] = cf[nt][2] = cf[nt][3] = 0.0F;
            }
#pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                const int kb = (kh * 18 + kk * 2) * 16;
                std::uint32_t b[G][4];
#pragma unroll
                for (int nt = 0; nt < G; ++nt) {
                    ldsm4(b[nt], ks + ((cp * G + nt) * 8 + r8) * kLd + kb + id * 8);
                }
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    std::uint32_t ah[4];
                    ldsm4(ah, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kd + (id >> 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < G; ++nt) {
                        mma16816h(cf[nt], ah, b[nt][2 * s2], b[nt][2 * s2 + 1]);
                    }
                }
            }
            const int row = rg * 16 + (lane >> 2);
#pragma unroll
            for (int nt = 0; nt < G; ++nt) {
                const int col                         = (cp * G + nt) * 8 + (lane & 3) * 2;
                sp[(kh * M + row) * 32 + col]         = cf[nt][0];
                sp[(kh * M + row) * 32 + col + 1]     = cf[nt][1];
                sp[(kh * M + row + 8) * 32 + col]     = cf[nt][2];
                sp[(kh * M + row + 8) * 32 + col + 1] = cf[nt][3];
            }
        }
        __syncthreads();

        // Running online softmax (scale applied in FP32; NaN-safe for -1e30F init).
#pragma unroll
        for (int hh = 0; hh < 2 * G; ++hh) {
            const int h      = w * 2 * G + hh;
            const bool valid = lane < tn;
            const float sc   = valid ? (sp[h * 32 + lane] + sp[(M + h) * 32 + lane]) * scale : -1e30F;
            float mx         = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o));
            }
            const float nm    = fmaxf(m[hh], mx);
            const float alpha = (m[hh] <= -1e29F || nm <= -1e29F) ? 0.0F : expf(m[hh] - nm);
            const float p     = (valid && nm > -1e29F) ? expf(sc - nm) : 0.0F;
            float sum         = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sum += __shfl_xor_sync(0xffffffffU, sum, o);
            }
            l[hh]                  = l[hh] * alpha + sum;
            m[hh]                  = nm;
            ph[h * kPLd + lane]    = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h]     = l[hh];
                m_s[h]     = nm;
            }
        }
        __syncthreads();

        // O = O * alpha + P @ V (single-FP16 Tensor Core MMA, FP32 accumulate).
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)];
            const float a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8 * G; ++j) {
                acc[j][0] *= a0;
                acc[j][1] *= a0;
                acc[j][2] *= a1;
                acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                std::uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4 * G; ++jj) {
                    std::uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 * G + jj * 16 +
                                  (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();

    // Store unnormalized (m_s, l_s, acc[0..511]) for mla_attention_reduce_kernel.
    const int row        = rg * 16 + (lane >> 2);
    const std::size_t t0 = (std::size_t(t) * a.heads + std::size_t(h0 + row)) * a.splits + split;
    const std::size_t t1 =
        (std::size_t(t) * a.heads + std::size_t(h0 + row + 8)) * a.splits + split;
    float* dst0 = a.partial + t0 * p_stride;
    float* dst1 = a.partial + t1 * p_stride;
    if (dq == 0 && (lane & 3) == 0) {
        dst0[0] = m_s[row];
        dst0[1] = l_s[row];
        dst1[0] = m_s[row + 8];
        dst1[1] = l_s[row + 8];
    }
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) {
        const int d = dq * 64 * G + j * 8 + (lane & 3) * 2;
        *reinterpret_cast<float2*>(dst0 + 2 + d) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(dst1 + 2 + d) = make_float2(acc[j][2], acc[j][3]);
    }
#else
    (void)a;
#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
}

// Companion reduce kernel for attend_mma_split_kernel: reads only eff_splits slots computed
// identically on-device via mma_effective_splits(mma_vis_n(a, t), a.splits), avoiding 32-split
// memory traffic on short contexts while keeping CUDA graph shapes fixed.
__global__ void mla_attention_reduce_mma_kernel(MlaAttentionArgs a) {
    const int th = blockIdx.x;
    if (th >= a.tokens * a.heads) { return; }
    const int t              = th / a.heads;
    const int h              = th % a.heads;
    const int eff_splits     = mma_effective_splits(mma_vis_n(a, t), a.splits);
    const std::size_t stride = std::size_t(a.kv_lora) + 2;
    const float* base        = a.partial + std::size_t(th) * a.splits * stride;

    if (eff_splits == 1) {
        const float m_val = base[0];
        const float l_val = base[1];
        const float sink  = a.sinks[h];
        const float m_fin = fmaxf(m_val, sink);
        const float s_old = expf(m_val - m_fin);
        const float denom = l_val * s_old + expf(sink - m_fin);
        __nv_bfloat16* o  = a.out + std::int64_t(th) * a.kv_lora;
        for (int c = threadIdx.x; c < a.kv_lora; c += blockDim.x) {
            o[c] = __float2bfloat16((base[2 + c] * s_old) / denom);
        }
        return;
    }

    __shared__ float s_w[32];
    __shared__ float s_denom;
    if (threadIdx.x == 0) {
        float m_max = a.sinks[h];
        for (int s = 0; s < eff_splits; ++s) { m_max = fmaxf(m_max, base[s * stride]); }
        float denom = expf(a.sinks[h] - m_max);
        for (int s = 0; s < eff_splits; ++s) {
            const float ms = base[s * stride];
            const float ls = base[s * stride + 1];
            const float w  = (ls > 0.0F) ? expf(ms - m_max) : 0.0F;
            s_w[s]         = w;
            denom += ls * w;
        }
        s_denom = denom;
    }
    __syncthreads();
    const float denom = s_denom;
    __nv_bfloat16* o  = a.out + std::int64_t(th) * a.kv_lora;
    for (int c = threadIdx.x; c < a.kv_lora; c += blockDim.x) {
        float sum = 0.0F;
        for (int s = 0; s < eff_splits; ++s) {
            const float w = s_w[s];
            if (w > 0.0F) { sum += base[s * stride + 2 + c] * w; }
        }
        o[c] = __float2bfloat16(sum / denom);
    }
}

// Returns chosen split count (<= 32) satisfying tokens * splits <= 64, fitting existing
// d_attn_partial allocated as mla_attention_workspace_floats(8, max_nh, 512, 8).
// Override with NINFER_HY4_DECODE_MLA_MMA_SPLITS (1..32, capped so tokens * splits <= 64).
// Single-pass FP16 Tensor-Core MLA attention for DFly2.1 drafter (16 heads/CTA, grid=(heads/16, K)).
// Handles target sparse/dense history + draft_k[0..draft_k_offset+q] + optional sinks with zero
// extra workspace buffer (61,664 B dynamic SMEM).
constexpr std::size_t dfly21_mma_smem() { return mma_decode_smem<1>() + 32; }

__global__ void __launch_bounds__(256) attend_dfly21_mma_kernel(Dfly21MlaArgs a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int G    = 1;
    constexpr int W    = kRowWidth;              // 576
    constexpr int W8   = W / 8;                  // 72
    constexpr int M    = 16;                     // 16 heads per CTA
    constexpr int kPer = (kMmaCells * W8) / 256; // 9

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int h0   = blockIdx.x * M;
    const int q    = blockIdx.y;
    if (q >= a.K || h0 >= a.heads) { return; }

    const int vc       = a.vis_count ? a.vis_count[0] : 0;
    const bool indexed = (vc > 0 && a.vis_pos != nullptr);
    const int n_hist   = (a.hist_cache != nullptr) ? (indexed ? vc : a.anchor_pos) : 0;
    const int n_self   = a.causal ? (a.draft_k_offset + q + 1) : (a.draft_k_offset + a.K);
    const int total_n  = n_hist + n_self;

    extern __shared__ __align__(16) unsigned char smraw[];
    std::uint16_t* qh     = reinterpret_cast<std::uint16_t*>(smraw);
    std::uint16_t* ks     = qh + M * kLd;
    std::uint16_t* ph     = ks + kMmaCells * kLd;
    float* sp             = reinterpret_cast<float*>(ph + M * kPLd); // [2][M][32]
    float* alpha_s        = sp + 2 * M * 32;
    float* l_s            = alpha_s + M;
    float* m_s            = l_s + M;
    std::uint8_t* s_valid = reinterpret_cast<std::uint8_t*>(m_s + M);

    const std::uint16_t* q_src =
        reinterpret_cast<const std::uint16_t*>(a.q + (std::int64_t(q) * a.heads + h0) * W);
    const std::uint16_t* hc = reinterpret_cast<const std::uint16_t*>(a.hist_cache);
    const std::uint16_t* dk = reinterpret_cast<const std::uint16_t*>(a.draft_k);

#pragma unroll
    for (int i = tid; i < M * W8; i += 256) {
        const int h = i / W8;
        const int e = i - h * W8;
        *reinterpret_cast<uint4*>(qh + h * kLd + e * 8) =
            reinterpret_cast<const uint4*>(q_src)[i];
    }

    float m[2] = {-1e30F, -1e30F};
    float l[2] = {0.0F, 0.0F};
    if (tid < M) {
        m_s[tid] = -1e30F;
        l_s[tid] = 0.0F;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0F;
    }

    const int id = lane >> 3;
    const int r8 = lane & 7;
    const int dq = w;
    const int kh = w & 1;
    const int cp = w >> 1;

    uint4 pre[kPer];
    auto fetch = [&](int j0) {
        const int tn = min(kMmaCells, total_n - j0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i  = tid + k * 256;
            const int c  = i / W8;
            const int ch = i - c * W8;
            pre[k]       = make_uint4(0, 0, 0, 0);
            if (c < tn) {
                const int j = j0 + c;
                if (j < n_hist) {
                    const int kp = indexed ? a.vis_pos[j] : j;
                    if (kp >= 0 && kp < a.anchor_pos) {
                        pre[k] = *reinterpret_cast<const uint4*>(hc + std::size_t(kp) * W + ch * 8);
                    }
                } else {
                    const int ci = j - n_hist;
                    pre[k] = *reinterpret_cast<const uint4*>(dk + std::size_t(ci) * W + ch * 8);
                }
            }
        }
    };

    const float scale = a.scale;
    if (total_n > 0) { fetch(0); }
    for (int j0 = 0; j0 < total_n; j0 += kMmaCells) {
        const int tn = min(kMmaCells, total_n - j0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i  = tid + k * 256;
            const int c  = i / W8;
            const int ch = i - c * W8;
            *reinterpret_cast<uint4*>(ks + c * kLd + ch * 8) = pre[k];
        }
        if (tid < kMmaCells) {
            std::uint8_t ok = 0;
            if (tid < tn) {
                const int j = j0 + tid;
                if (j < n_hist) {
                    const int kp = indexed ? a.vis_pos[j] : j;
                    ok           = (kp >= 0 && kp < a.anchor_pos) ? std::uint8_t{1} : std::uint8_t{0};
                } else {
                    ok = 1;
                }
            }
            s_valid[tid] = ok;
        }
        __syncthreads();
        if (j0 + kMmaCells < total_n) { fetch(j0 + kMmaCells); }

        // S = Q @ K^T
        {
            float cf[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int kk = 0; kk < 9; ++kk) {
                const int kb = (kh * 18 + kk * 2) * 16;
                std::uint32_t b[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    std::uint32_t ah[4];
                    ldsm4(ah, qh + ((id & 1) * 8 + r8) * kLd + kd + (id >> 1) * 8);
                    mma16816h(cf, ah, b[2 * s2], b[2 * s2 + 1]);
                }
            }
            const int row                 = lane >> 2;
            const int col                 = cp * 8 + (lane & 3) * 2;
            sp[(kh * M + row) * 32 + col]         = cf[0];
            sp[(kh * M + row) * 32 + col + 1]     = cf[1];
            sp[(kh * M + row + 8) * 32 + col]     = cf[2];
            sp[(kh * M + row + 8) * 32 + col + 1] = cf[3];
        }
        __syncthreads();

        // Online softmax
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h      = w * 2 + hh;
            const bool valid = (lane < tn) && (s_valid[lane] != 0);
            const float sc   = valid ? (sp[h * 32 + lane] + sp[(M + h) * 32 + lane]) * scale : -1e30F;
            float mx         = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o));
            }
            const float nm    = fmaxf(m[hh], mx);
            const float alpha = (m[hh] <= -1e29F || nm <= -1e29F) ? 0.0F : expf(m[hh] - nm);
            const float p     = (valid && nm > -1e29F) ? expf(sc - nm) : 0.0F;
            float sum         = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sum += __shfl_xor_sync(0xffffffffU, sum, o);
            }
            l[hh]               = l[hh] * alpha + sum;
            m[hh]               = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h]     = l[hh];
                m_s[h]     = nm;
            }
        }
        __syncthreads();

        // O = O * alpha + P @ V
        {
            const float a0 = alpha_s[lane >> 2];
            const float a1 = alpha_s[(lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0;
                acc[j][1] *= a0;
                acc[j][2] *= a1;
                acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                std::uint32_t ah[4];
                ldsm4(ah, ph + ((id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    std::uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 +
                                  (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();

    // Finalize directly into BF16 output (fold optional sinks).
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    auto calc_inv = [&](int row) -> float {
        const float mv = m_s[row], lv = l_s[row];
        if (a.sinks != nullptr) {
            const float sink  = a.sinks[h0 + row];
            const float m_fin = fmaxf(mv, sink);
            const float s_old = (mv <= -1e29F) ? 0.0F : expf(mv - m_fin);
            const float denom = lv * s_old + expf(sink - m_fin);
            return (denom > 0.0F) ? (s_old / denom) : 0.0F;
        }
        return (lv > 0.0F) ? (1.0F / lv) : 0.0F;
    };
    const float inv0 = calc_inv(row0);
    const float inv1 = calc_inv(row1);
    __nv_bfloat16* o0 = a.out + (std::int64_t(q) * a.heads + h0 + row0) * kKvLora;
    __nv_bfloat16* o1 = a.out + (std::int64_t(q) * a.heads + h0 + row1) * kKvLora;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dq * 64 + j * 8 + (lane & 3) * 2;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[j][0] * inv0, acc[j][1] * inv0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[j][2] * inv1, acc[j][3] * inv1);
        *reinterpret_cast<__nv_bfloat162*>(o0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(o1 + d) = b1;
    }
#else
    (void)a;
#endif
}

inline int decode_mma_splits(int tokens) noexcept {
    static const int override_splits = []() {
        const char* e = std::getenv("NINFER_HY4_DECODE_MLA_MMA_SPLITS");
        if (!e || !e[0]) { return 0; }
        const long v = std::strtol(e, nullptr, 10);
        return (v >= 1 && v <= 32) ? int(v) : 0;
    }();
    const int max_safe = (tokens > 0) ? (64 / tokens > 1 ? 64 / tokens : 1) : 8;
    if (override_splits > 0) {
        return override_splits < max_safe ? override_splits : max_safe;
    }
    if (tokens <= 2) { return 32; }
    if (tokens <= 4) { return 16; }
    if (tokens <= 8) { return 8; }
    if (tokens <= 16) { return 4; }
    return max_safe < 2 ? max_safe : 2;
}

inline MmaSmemCache& smem_cache_g1() noexcept {
    static MmaSmemCache cache;
    return cache;
}
inline MmaSmemCache& smem_cache_g2() noexcept {
    static MmaSmemCache cache;
    return cache;
}
inline MmaSmemCache& smem_cache_dfly() noexcept {
    static MmaSmemCache cache;
    return cache;
}

inline bool mla_attention_decode_mma(const MlaAttentionArgs& args, int* out_splits,
                                     cudaStream_t stream) {
    static const bool enabled = []() {
        const char* e = std::getenv("NINFER_HY4_DECODE_MLA_MMA");
        return !(e && e[0] == '0');
    }();
    if (!enabled || args.prefill_pos0 >= 0 || args.tokens < 1 || args.tokens > 32 ||
        args.kv_lora != kKvLora || args.qk_rope != kQkRope || (args.heads % 16) != 0 ||
        args.partial == nullptr || args.q == nullptr || args.cache == nullptr) {
        return false;
    }
    // Verify 16-byte alignment required for uint4 loads.
    if (((reinterpret_cast<std::uintptr_t>(args.q) |
          reinterpret_cast<std::uintptr_t>(args.cache)) &
         15ULL) != 0 ||
        (args.cache_seq_stride & 7LL) != 0) {
        return false;
    }

    const int mma_splits = decode_mma_splits(args.tokens);
    MlaAttentionArgs ma  = args;
    ma.splits            = mma_splits;

    if ((args.heads % 32) == 0) {
        constexpr std::size_t smem = mma_decode_smem<2>();
        if (!mma_smem_ready(smem_cache_g2(), attend_mma_split_kernel<2>, smem)) { return false; }
        attend_mma_split_kernel<2><<<dim3(args.heads / 32, args.tokens, mma_splits), 256, smem,
                                     stream>>>(ma);
    } else {
        constexpr std::size_t smem = mma_decode_smem<1>();
        if (!mma_smem_ready(smem_cache_g1(), attend_mma_split_kernel<1>, smem)) { return false; }
        attend_mma_split_kernel<1><<<dim3(args.heads / 16, args.tokens, mma_splits), 256, smem,
                                     stream>>>(ma);
    }
    if (out_splits != nullptr) { *out_splits = mma_splits; }
    return true;
}

inline bool dfly21_mla_attention_mma(const Dfly21MlaArgs& args, cudaStream_t stream) {
    static const bool enabled = []() {
        const char* e = std::getenv("NINFER_HY4_DECODE_MLA_MMA");
        return !(e && e[0] == '0');
    }();
    if (!enabled || args.K < 1 || args.kv_lora != kKvLora || args.qk_rope != kQkRope ||
        (args.heads % 16) != 0 || args.q == nullptr || args.draft_k == nullptr ||
        args.out == nullptr) {
        return false;
    }
    if (((reinterpret_cast<std::uintptr_t>(args.q) |
          reinterpret_cast<std::uintptr_t>(args.draft_k) |
          reinterpret_cast<std::uintptr_t>(args.hist_cache)) &
         15ULL) != 0) {
        return false;
    }
    constexpr std::size_t smem = dfly21_mma_smem();
    if (!mma_smem_ready(smem_cache_dfly(), attend_dfly21_mma_kernel, smem)) { return false; }
    attend_dfly21_mma_kernel<<<dim3(args.heads / 16, args.K), 256, smem, stream>>>(args);
    return true;
}

} // namespace ninfer::models::hy4_flash::kernels::mma_decode
