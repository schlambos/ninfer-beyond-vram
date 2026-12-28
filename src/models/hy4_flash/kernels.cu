#include "models/hy4_flash/kernels.h"
#include "models/hy4_flash/mla_mma_decode.cuh"
#include "models/hy4_flash/prefill_opt.h"
#include "ops/linear/gguf/q8_1_value.cuh"

#include "core/device_launch.h"
#include "ops/common/cublas_call.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/rope_angle.cuh"
#include "ops/common/route_order.cuh"
#include "ops/common/route_rank.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/matrix_activation.cuh"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer::models::hy4_flash::kernels {

void launch_zero_census_bf16(const __nv_bfloat16* out, int rows, int width,
                             std::int64_t out_stride, int per_token, int layer, int tokens,
                             cudaStream_t stream);
void launch_zero_census_q8(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                           const float* scale, int per_token, const std::int8_t* qs,
                           const half2* ds, bool transposed, int layer, int tokens,
                           cudaStream_t stream);
template <class Act>
void launch_zero_census_matrix(const Act& act, const ops::gguf::MoeMatrixActivation& plan,
                               const ops::gguf::MoeRouting& routing, int pairs, const void* out,
                               int per_token, int layer, int tokens, cudaStream_t stream);

// Adapted from d0d20224e engram_gather_kernel / engram_fill_kernel.
// Keep GGUF bytes intact for the native engram_decode_norm kernel.
__global__ void engram_gather_kernel(const int2* slots, const std::uint8_t* fetched,
                                     std::uint8_t* cache, std::uint8_t* out, int bytes) {
    const int i = int(blockIdx.x);
    const int2 m = slots[i];
    for (int j = int(threadIdx.x); j < bytes; j += blockDim.x) {
        const auto value = m.y < 0 ? cache[std::size_t(m.x) * bytes + j]
                                   : fetched[std::size_t(m.y) * bytes + j];
        if (m.x >= 0 && m.y >= 0) { cache[std::size_t(m.x) * bytes + j] = value; }
        out[std::size_t(i) * bytes + j] = value;
    }
}
void engram_gather(const int2* slots, const std::uint8_t* fetched, std::uint8_t* cache,
                   std::uint8_t* out, int rows, int bytes, cudaStream_t stream) {
    engram_gather_kernel<<<rows, 64, 0, stream>>>(slots, fetched, cache, out, bytes);
    if (cudaGetLastError() != cudaSuccess) { throw std::runtime_error("Engram gather failed"); }
}

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash: ") + what + ": " + cudaGetErrorString(err));
    }
}

#define NINFER_CUDA_CHECK(call) check_cuda((call), #call)

constexpr int kGemvRows          = 8;
constexpr int kIhcSplitK         = 8;
constexpr int kIhcNormSplit      = 8;
constexpr int kIhcMaxSplitTokens = 24;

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

__device__ __forceinline__ float block_max(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_max(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float best      = -1e30F;
    if (warp == 0) {
        best = lane < warps ? smem[lane] : -1e30F;
        best = warp_max(best);
        if (lane == 0) { smem[0] = best; }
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
    const int k4 = k >> 2;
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

// Fast 1-warp-per-row FP32 GEMV (zero __syncthreads, float4 coalesced loads, T=1..32 in chunks).
template <int kMaxTc>
__global__ void __launch_bounds__(128)
gemv_f32_warp_kernel(int m, int n, int k, const float* __restrict__ w,
                     const float* __restrict__ x, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = int(blockIdx.x) * 4 + warp;
    const int t0   = int(blockIdx.y) * kMaxTc;
    const int tc   = min(kMaxTc, n - t0);
    if (row >= m || tc <= 0) { return; }
    const int k4      = k >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(w + std::int64_t(row) * k);
    float acc[kMaxTc];
#pragma unroll
    for (int lt = 0; lt < kMaxTc; ++lt) { acc[lt] = 0.0F; }
    for (int i = lane; i < k4; i += 32) {
        const float4 wv = __ldg(wr4 + i);
#pragma unroll
        for (int lt = 0; lt < kMaxTc; ++lt) {
            if (lt < tc) {
                const float4 xv =
                    __ldg(reinterpret_cast<const float4*>(x + std::int64_t(t0 + lt) * k) + i);
                acc[lt] = fmaf(wv.x, xv.x, acc[lt]);
                acc[lt] = fmaf(wv.y, xv.y, acc[lt]);
                acc[lt] = fmaf(wv.z, xv.z, acc[lt]);
                acc[lt] = fmaf(wv.w, xv.w, acc[lt]);
            }
        }
    }
#pragma unroll
    for (int lt = 0; lt < kMaxTc; ++lt) {
        if (lt < tc) {
            const float s = warp_sum(acc[lt]);
            if (lane == 0) { out[std::int64_t(t0 + lt) * m + row] = s; }
        }
    }
}

// Fast 1-warp-per-row BF16 router GEMV (uint4 8xBF16 coalesced loads, zero __syncthreads, T=1..32).
template <int kMaxTc>
__global__ void __launch_bounds__(128)
gemv_bf16_f32_router_kernel(int m, int n, int k, const __nv_bfloat16* __restrict__ w,
                            const __nv_bfloat16* __restrict__ x, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = int(blockIdx.x) * 4 + warp;
    const int t0   = int(blockIdx.y) * kMaxTc;
    const int tc   = min(kMaxTc, n - t0);
    if (row >= m || tc <= 0) { return; }
    const int k8     = k >> 3;
    const uint4* w8  = reinterpret_cast<const uint4*>(w + std::int64_t(row) * k);
    float acc[kMaxTc];
#pragma unroll
    for (int lt = 0; lt < kMaxTc; ++lt) { acc[lt] = 0.0F; }
    for (int i = lane; i < k8; i += 32) {
        const uint4 wv = __ldg(w8 + i);
        __nv_bfloat162 wb0, wb1, wb2, wb3;
        memcpy(&wb0, &wv.x, 4);
        memcpy(&wb1, &wv.y, 4);
        memcpy(&wb2, &wv.z, 4);
        memcpy(&wb3, &wv.w, 4);
        const float2 wf0 = __bfloat1622float2(wb0);
        const float2 wf1 = __bfloat1622float2(wb1);
        const float2 wf2 = __bfloat1622float2(wb2);
        const float2 wf3 = __bfloat1622float2(wb3);
#pragma unroll
        for (int lt = 0; lt < kMaxTc; ++lt) {
            if (lt < tc) {
                const uint4 xv =
                    __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t0 + lt) * k) + i);
                __nv_bfloat162 xb0, xb1, xb2, xb3;
                memcpy(&xb0, &xv.x, 4);
                memcpy(&xb1, &xv.y, 4);
                memcpy(&xb2, &xv.z, 4);
                memcpy(&xb3, &xv.w, 4);
                const float2 xf0 = __bfloat1622float2(xb0);
                const float2 xf1 = __bfloat1622float2(xb1);
                const float2 xf2 = __bfloat1622float2(xb2);
                const float2 xf3 = __bfloat1622float2(xb3);
                acc[lt] = fmaf(wf0.x, xf0.x, acc[lt]);
                acc[lt] = fmaf(wf0.y, xf0.y, acc[lt]);
                acc[lt] = fmaf(wf1.x, xf1.x, acc[lt]);
                acc[lt] = fmaf(wf1.y, xf1.y, acc[lt]);
                acc[lt] = fmaf(wf2.x, xf2.x, acc[lt]);
                acc[lt] = fmaf(wf2.y, xf2.y, acc[lt]);
                acc[lt] = fmaf(wf3.x, xf3.x, acc[lt]);
                acc[lt] = fmaf(wf3.y, xf3.y, acc[lt]);
            }
        }
    }
#pragma unroll
    for (int lt = 0; lt < kMaxTc; ++lt) {
        if (lt < tc) {
            const float s = warp_sum(acc[lt]);
            if (lane == 0) { out[std::int64_t(t0 + lt) * m + row] = s; }
        }
    }
}

__global__ void gather_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ table,
                                          const std::int32_t* __restrict__ tokens, int count,
                                          int hidden, std::int64_t dst_stride,
                                          float* __restrict__ dst) {
    const int t = blockIdx.x;
    if (t >= count) { return; }
    const __nv_bfloat16* src = table + std::int64_t(tokens[t]) * hidden;
    float* row               = dst + std::int64_t(t) * dst_stride;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) { row[i] = __bfloat162float(src[i]); }
}

__global__ void expand_streams_kernel(float* __restrict__ h, int tokens, int streams, int hidden) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * hidden;
    if (idx >= total) { return; }
    const int t = int(idx / hidden);
    const int i = int(idx % hidden);
    const float v = h[std::int64_t(t) * streams * hidden + i];
    for (int s = 1; s < streams; ++s) {
        h[(std::int64_t(t) * streams + s) * hidden + i] = v;
    }
}

// Split-K iHC projection kernel: block (row, sp, tchunk) computes partial dot product for row in
// [0, M) over k slice `sp` and up to kGemvRows tokens; row 0 also accumulates sum(h^2).
// Adapted with register-lean per-chunk unrolling (dunkman/Basalt-Ampere @ 8c8de244a).
__global__ void ihc_mix_splitk_kernel(int m, int n, int k, const float* __restrict__ fn,
                                      const float* __restrict__ h, float* __restrict__ partials) {
    const int row = blockIdx.x;
    const int sp  = blockIdx.y;
    const int t0  = blockIdx.z * kGemvRows;
    const int tn  = min(kGemvRows, n - t0);
    if (tn <= 0) { return; }
    const int k4      = k >> 2;
    const int c0      = (k4 * sp) / kIhcSplitK;
    const int c1      = (k4 * (sp + 1)) / kIhcSplitK;
    const float4* wr4 = reinterpret_cast<const float4*>(fn + std::int64_t(row) * k);
    float acc[kGemvRows];
    float sq[kGemvRows];
#pragma unroll
    for (int t = 0; t < kGemvRows; ++t) {
        acc[t] = 0.0F;
        sq[t]  = 0.0F;
    }
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < tn; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(h + std::int64_t(t0 + t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            if (row == 0) { sq[t] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w; }
        }
    }
    __shared__ float smem[8];
    const int slots = m + 1;
    for (int t = 0; t < tn; ++t) {
        const float s = block_sum(acc[t], smem);
        if (threadIdx.x == 0) {
            partials[(std::int64_t(t0 + t) * slots + row) * kIhcSplitK + sp] = s;
        }
        if (row == 0) {
            const float s2 = block_sum(sq[t], smem);
            if (threadIdx.x == 0) {
                partials[(std::int64_t(t0 + t) * slots + m) * kIhcSplitK + sp] = s2;
            }
        }
    }
}

__global__ void ihc_splitk_reduce_kernel(int n, int streams, int hidden,
                                         const float* __restrict__ partials,
                                         const float* __restrict__ scale,
                                         const float* __restrict__ base, float rms_eps,
                                         float hc_eps, float hc_mag, float* __restrict__ pre,
                                         float* __restrict__ post) {
    const int t = blockIdx.x;
    if (t >= n || threadIdx.x >= 2 * streams) { return; }
    const int m     = 2 * streams;
    const int slots = m + 1;
    float sq_sum    = 0.0F;
    for (int sp = 0; sp < kIhcSplitK; ++sp) {
        sq_sum += partials[(std::int64_t(t) * slots + m) * kIhcSplitK + sp];
    }
    const float inv_rms = rsqrtf(sq_sum / float(streams * hidden) + rms_eps);
    const int r         = threadIdx.x;
    float dot           = 0.0F;
    for (int sp = 0; sp < kIhcSplitK; ++sp) {
        dot += partials[(std::int64_t(t) * slots + r) * kIhcSplitK + sp];
    }
    const float mv = dot * inv_rms;
    if (r < streams) {
        pre[t * streams + r] = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
    } else {
        const int s           = r - streams;
        post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
    }
}

__global__ void ihc_split_wide_kernel(const float* __restrict__ h, const float* __restrict__ mixes,
                                      int tokens, int streams, int hidden,
                                      const float* __restrict__ scale,
                                      const float* __restrict__ base, float rms_eps, float hc_eps,
                                      float hc_mag, float* __restrict__ pre,
                                      float* __restrict__ post) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int k        = streams * hidden;
    const float* row   = h + std::int64_t(t) * k;
    float sq           = 0.0F;
    const int k4       = k >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 v = row4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(k) + rms_eps);
    const int m         = 2 * streams;
    if (threadIdx.x < m) {
        const int r    = threadIdx.x;
        const float mv = mixes[std::int64_t(t) * m + r] * inv_rms;
        if (r < streams) {
            pre[t * streams + r] = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
        } else {
            const int s           = r - streams;
            post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
        }
    }
}

__global__ void ihc_head_pre_kernel(const float* __restrict__ h, const float* __restrict__ mixes,
                                    int tokens, int streams, int hidden,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    float rms_eps, float hc_eps, float* __restrict__ pre) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int k        = streams * hidden;
    const float4* row4 = reinterpret_cast<const float4*>(h + std::int64_t(t) * k);
    float sq           = 0.0F;
    for (int i = threadIdx.x; i < (k >> 2); i += blockDim.x) {
        const float4 v = row4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(k) + rms_eps);
    if (threadIdx.x < streams) {
        const int s          = threadIdx.x;
        const float mv       = mixes[std::int64_t(t) * streams + s] * inv_rms;
        pre[t * streams + s] = sigmoid_f(mv * scale[0] + base[s]) + hc_eps;
    }
}

template <bool Guard>
__global__ void ihc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                    const float* __restrict__ w, int tokens, int streams,
                                    int hidden, float rms_eps, __nv_bfloat16* __restrict__ out,
                                    float* __restrict__ out_f32, float* __restrict__ guard_scale) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    float pr[4];
    for (int s = 0; s < streams; ++s) { pr[s] = pre[t * streams + s]; }
    const float* ht = h + std::int64_t(t) * streams * hidden;
    float sq        = 0.0F;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float y = 0.0F;
        for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
        sq += y * y;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(hidden) + rms_eps);
    float max_sum       = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < hidden; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float gsum    = 0.0F;
        for (int j = 0; j < 4; ++j) {
            const int i = base + sub + j;
            float y     = 0.0F;
            for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
            const float val = y * inv_rms * w[i];
            if (out_f32 != nullptr) { out_f32[std::int64_t(t) * hidden + i] = val; }
            const __nv_bfloat16 b = __float2bfloat16(val);
            if (!Guard) {
                if (out != nullptr) { out[std::int64_t(t) * hidden + i] = b; }
            } else {
                out[std::int64_t(t) * hidden + i] = b;
                gsum += __bfloat162float(b);
            }
        }
        if constexpr (Guard) {
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 1);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 2);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 4);
            max_sum = fmaxf(max_sum, fabsf(gsum));
        }
    }
    if constexpr (Guard) {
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
        if (threadIdx.x == 0) { guard_scale[t] = ldexpf(1.0F, k); }
        if (k > 0) {
            const float inv = ldexpf(1.0F, -k);
            __nv_bfloat16* row = out + std::int64_t(t) * hidden;
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
                row[i] = __float2bfloat16(__bfloat162float(row[i]) * inv);
            }
        }
    }
}


// Multi-CTA float4 iHC pre-norm helpers (8 CTAs/token on sm_86 -> 8x SM occupancy for T=1..16).
__global__ void __launch_bounds__(128)
ihc_pre_norm_sq_split_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                             int tokens, int streams, int hidden, float* __restrict__ sq_out) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    if (t >= tokens) { return; }
    const int h4 = hidden >> 2;
    const int c0 = (h4 * sp) / kIhcNormSplit;
    const int c1 = (h4 * (sp + 1)) / kIhcNormSplit;
    float pr[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) { pr[s] = (s < streams) ? pre[t * streams + s] : 0.0F; }
    const float4* ht4 = reinterpret_cast<const float4*>(h + std::int64_t(t) * streams * hidden);
    float sq = 0.0F;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        float4 y = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int s = 0; s < streams; ++s) {
            const float4 hs = ht4[std::int64_t(s) * h4 + i];
            const float p   = pr[s];
            y.x = fmaf(p, hs.x, y.x);
            y.y = fmaf(p, hs.y, y.y);
            y.z = fmaf(p, hs.z, y.z);
            y.w = fmaf(p, hs.w, y.w);
        }
        sq += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    }
    __shared__ float smem[8];
    const float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) { sq_out[t * kIhcNormSplit + sp] = tot; }
}

__global__ void __launch_bounds__(128)
ihc_pre_norm_apply_split_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                const float* __restrict__ w, const float* __restrict__ sq_in,
                                int tokens, int streams, int hidden, float rms_eps,
                                __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    if (t >= tokens) { return; }
    float sq_sum = 0.0F;
#pragma unroll
    for (int k = 0; k < kIhcNormSplit; ++k) { sq_sum += sq_in[t * kIhcNormSplit + k]; }
    const float inv_rms = rsqrtf(sq_sum / float(hidden) + rms_eps);
    float pr[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) { pr[s] = (s < streams) ? pre[t * streams + s] : 0.0F; }
    const int h4      = hidden >> 2;
    const int c0      = (h4 * sp) / kIhcNormSplit;
    const int c1      = (h4 * (sp + 1)) / kIhcNormSplit;
    const float4* ht4 = reinterpret_cast<const float4*>(h + std::int64_t(t) * streams * hidden);
    const float4* w4  = reinterpret_cast<const float4*>(w);
    float4* o32       = out_f32 ? reinterpret_cast<float4*>(out_f32 + std::int64_t(t) * hidden) : nullptr;
    uint2* ob16       = out ? reinterpret_cast<uint2*>(out + std::int64_t(t) * hidden) : nullptr;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        float4 y = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int s = 0; s < streams; ++s) {
            const float4 hs = ht4[std::int64_t(s) * h4 + i];
            const float p   = pr[s];
            y.x = fmaf(p, hs.x, y.x);
            y.y = fmaf(p, hs.y, y.y);
            y.z = fmaf(p, hs.z, y.z);
            y.w = fmaf(p, hs.w, y.w);
        }
        const float4 wv = w4[i];
        const float4 v  = make_float4(y.x * inv_rms * wv.x, y.y * inv_rms * wv.y,
                                      y.z * inv_rms * wv.z, y.w * inv_rms * wv.w);
        if (o32 != nullptr) { o32[i] = v; }
        if (ob16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
            uint2 pack;
            memcpy(&pack.x, &b0, 4);
            memcpy(&pack.y, &b1, 4);
            ob16[i] = pack;
        }
    }
}

// Multi-CTA iHC pre-norm apply + bit-exact planar Q8_1 activation write (8 CTAs/token, 8 warps/CTA).
// Each warp owns a contiguous 32-element Q8_1 block (requires hidden % (kIhcNormSplit * 32) == 0).
__global__ void __launch_bounds__(256)
ihc_pre_norm_apply_split_q8_1_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                     const float* __restrict__ w, const float* __restrict__ sq_in,
                                     int tokens, int streams, int hidden, float rms_eps,
                                     __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32,
                                     std::int8_t* __restrict__ qs, half2* __restrict__ ds,
                                     bool transposed) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    if (t >= tokens) { return; }
    float sq_sum = 0.0F;
#pragma unroll
    for (int k = 0; k < kIhcNormSplit; ++k) { sq_sum += sq_in[t * kIhcNormSplit + k]; }
    const float inv_rms = rsqrtf(sq_sum / float(hidden) + rms_eps);
    float pr[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) { pr[s] = (s < streams) ? pre[t * streams + s] : 0.0F; }
    const int c0        = (hidden * sp) / kIhcNormSplit;
    const int c1        = (hidden * (sp + 1)) / kIhcNormSplit;
    const float* ht     = h + std::int64_t(t) * streams * hidden;
    float* o32          = out_f32 ? (out_f32 + std::int64_t(t) * hidden) : nullptr;
    __nv_bfloat16* ob16 = out ? (out + std::int64_t(t) * hidden) : nullptr;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        float y = 0.0F;
        for (int s = 0; s < streams; ++s) { y = fmaf(pr[s], ht[std::int64_t(s) * hidden + i], y); }
        const float v          = y * inv_rms * w[i];
        const __nv_bfloat16 bv = __float2bfloat16(v);
        if (o32 != nullptr) { o32[i] = v; }
        if (ob16 != nullptr) { ob16[i] = bv; }
        ops::gguf::quantize_q8_1_value<true>(__bfloat162float(bv), i, t, qs, ds, hidden,
                                             transposed);
    }
}

// Multi-CTA float4 fused add(a, b) + RMSNorm + iHC post update (8 CTAs/token).
__global__ void __launch_bounds__(128)
moe_post_sq_split_kernel(const float* __restrict__ a, const float* __restrict__ b,
                         int tokens, int hidden, float* __restrict__ sq_out) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    if (t >= tokens) { return; }
    const int h4      = hidden >> 2;
    const int c0      = (h4 * sp) / kIhcNormSplit;
    const int c1      = (h4 * (sp + 1)) / kIhcNormSplit;
    const float4* ra4 = reinterpret_cast<const float4*>(a + std::int64_t(t) * hidden);
    const float4* rb4 = b ? reinterpret_cast<const float4*>(b + std::int64_t(t) * hidden) : nullptr;
    float sq = 0.0F;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        float4 v = ra4[i];
        if (rb4 != nullptr) {
            const float4 bv = rb4[i];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) { sq_out[t * kIhcNormSplit + sp] = tot; }
}

__global__ void __launch_bounds__(128)
moe_post_apply_split_kernel(float* __restrict__ h, const float* __restrict__ a,
                            const float* __restrict__ b, const float* __restrict__ norm_w,
                            const float* __restrict__ post, const float* __restrict__ sq_in,
                            int tokens, int streams, int hidden, float eps) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    if (t >= tokens) { return; }
    float sq_sum = 0.0F;
#pragma unroll
    for (int k = 0; k < kIhcNormSplit; ++k) { sq_sum += sq_in[t * kIhcNormSplit + k]; }
    const float inv_rms = rsqrtf(sq_sum / float(hidden) + eps);
    float ps[8];
    for (int s = 0; s < streams; ++s) { ps[s] = post[t * streams + s]; }
    const int h4      = hidden >> 2;
    const int c0      = (h4 * sp) / kIhcNormSplit;
    const int c1      = (h4 * (sp + 1)) / kIhcNormSplit;
    const float4* ra4 = reinterpret_cast<const float4*>(a + std::int64_t(t) * hidden);
    const float4* rb4 = b ? reinterpret_cast<const float4*>(b + std::int64_t(t) * hidden) : nullptr;
    const float4* w4  = reinterpret_cast<const float4*>(norm_w);
    float4* ht4       = reinterpret_cast<float4*>(h + std::int64_t(t) * streams * hidden);
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        float4 v = ra4[i];
        if (rb4 != nullptr) {
            const float4 bv = rb4[i];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        const float4 wv = w4[i];
        const float4 y  = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y,
                                      v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
        for (int s = 0; s < streams; ++s) {
            float4 hs = ht4[std::int64_t(s) * h4 + i];
            const float p = ps[s];
            hs.x = fmaf(p, y.x, hs.x);
            hs.y = fmaf(p, y.y, hs.y);
            hs.z = fmaf(p, y.z, hs.z);
            hs.w = fmaf(p, y.w, hs.w);
            ht4[std::int64_t(s) * h4 + i] = hs;
        }
    }
}

// Single-CTA vectorized float4 fallback (used when scratch==nullptr or T>16 or hidden%4!=0).
// Adapted from chonk.cpp hy4-ops.cu (hy4_ihc_post_fused_f32_kernel, MIT).
__global__ void moe_post_ihc_fused_kernel(float* __restrict__ h, const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          const float* __restrict__ norm_w,
                                          const float* __restrict__ post, int tokens, int streams,
                                          int hidden, float eps) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const float* ra = a + std::int64_t(t) * hidden;
    const float* rb = b ? (b + std::int64_t(t) * hidden) : nullptr;
    __shared__ float smem[8];
    if ((hidden & 3) == 0) {
        const int h4      = hidden >> 2;
        const float4* ra4 = reinterpret_cast<const float4*>(ra);
        const float4* rb4 = rb ? reinterpret_cast<const float4*>(rb) : nullptr;
        float sq = 0.0F;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 v = ra4[i];
            if (rb4 != nullptr) {
                const float4 bv = rb4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv_rms = rsqrtf(block_sum(sq, smem) / float(hidden) + eps);
        float ps[8];
        for (int s = 0; s < streams; ++s) { ps[s] = post[t * streams + s]; }
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        float4* ht4      = reinterpret_cast<float4*>(h + std::int64_t(t) * streams * hidden);
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 v = ra4[i];
            if (rb4 != nullptr) {
                const float4 bv = rb4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            const float4 wv = w4[i];
            const float4 y  = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y,
                                          v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
            for (int s = 0; s < streams; ++s) {
                float4 hs = ht4[std::int64_t(s) * h4 + i];
                const float p = ps[s];
                hs.x = fmaf(p, y.x, hs.x);
                hs.y = fmaf(p, y.y, hs.y);
                hs.z = fmaf(p, y.z, hs.z);
                hs.w = fmaf(p, y.w, hs.w);
                ht4[std::int64_t(s) * h4 + i] = hs;
            }
        }
        return;
    }
    float sq = 0.0F;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = rb ? (ra[i] + rb[i]) : ra[i];
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(hidden) + eps);
    float ps[8];
    for (int s = 0; s < streams; ++s) { ps[s] = post[t * streams + s]; }
    float* ht = h + std::int64_t(t) * streams * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = rb ? (ra[i] + rb[i]) : ra[i];
        const float y = v * inv_rms * norm_w[i];
        for (int s = 0; s < streams; ++s) {
            ht[std::int64_t(s) * hidden + i] += ps[s] * y;
        }
    }
}

__global__ void ihc_post_kernel(float* __restrict__ h, const float* __restrict__ y,
                                const float* __restrict__ post, int tokens, int streams,
                                int hidden) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * hidden;
    if (idx >= total) { return; }
    const int t    = int(idx / hidden);
    const int i    = int(idx % hidden);
    const float yv = y[idx];
    for (int s = 0; s < streams; ++s) {
        h[(std::int64_t(t) * streams + s) * hidden + i] += post[t * streams + s] * yv;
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

__global__ void rms_rows_q8_1_kernel(const float* __restrict__ x, std::int64_t x_stride, int n,
                                     int tokens, const float* __restrict__ w, float eps,
                                     __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32,
                                     std::int8_t* __restrict__ qs, half2* __restrict__ ds,
                                     bool transposed) {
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
        const float v          = row[i] * inv_rms * w[i];
        const __nv_bfloat16 bv = __float2bfloat16(v);
        if (out != nullptr) { out[std::int64_t(t) * n + i] = bv; }
        if (out_f32 != nullptr) { out_f32[std::int64_t(t) * n + i] = v; }
        ops::gguf::quantize_q8_1_value<true>(__bfloat162float(bv), i, t, qs, ds, n, transposed);
    }
}

__global__ void rotate_heads_f32_kernel(float* __restrict__ x, int tokens, int heads, int dim,
                                        int rope_dim, const std::int32_t* __restrict__ positions,
                                        const float* __restrict__ freq) {
    const int pairs       = rope_dim >> 1;
    const std::int64_t id = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n  = std::int64_t(tokens) * heads * pairs;
    if (id >= n) { return; }
    const int p   = int(id % pairs);
    const int th  = int(id / pairs);
    const int t   = th / heads;
    const int off = dim - rope_dim + 2 * p;
    float* ptr    = x + std::int64_t(th) * dim + off;
    float s, c;
    ninfer::ops::rope_sincos(float(positions[t]), freq[p], &s, &c);
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0]         = x0 * c - x1 * s;
    ptr[1]         = x0 * s + x1 * c;
}

__global__ void split_rotate_q_kernel(const float* __restrict__ q, int tokens, int heads,
                                      int qk_nope, int qk_rope,
                                      const std::int32_t* __restrict__ positions,
                                      const float* __restrict__ freq,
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
    const int total  = kv_lora + qk_rope;
    const float* a   = q_abs + std::int64_t(th) * kv_lora;
    const float* pe  = q_pe + std::int64_t(th) * qk_rope;
    __half* dst      = out_q + std::int64_t(th) * total;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        dst[i] = __float2half(i < kv_lora ? a[i] : pe[i - kv_lora]);
    }
}

__global__ void mla_kv_post_kernel(MlaKvPostArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int lat_dim  = a.kv_lora + a.qk_rope;
    const float* src   = a.kv_pe + std::int64_t(t) * lat_dim;
    float sq           = 0.0F;
    for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
        const float v = src[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(a.kv_lora) + a.rms_eps);
    const int seq       = a.sequences ? a.sequences[t] : a.sequence;
    const int pos       = a.positions[t];
    const int raw_slot  = a.slots ? a.slots[t] : pos;
    const int slot      = a.ring > 0 ? (raw_slot % a.ring) : raw_slot;
    __half* dst         = a.cache + std::int64_t(seq) * a.seq_stride + std::int64_t(slot) * lat_dim;
    for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
        dst[i] = __float2half(src[i] * inv_rms * a.kv_norm[i]);
    }
    const int pairs = a.qk_rope >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(pos), a.freq[p], &s, &c);
        const float x0           = src[a.kv_lora + 2 * p];
        const float x1           = src[a.kv_lora + 2 * p + 1];
        dst[a.kv_lora + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[a.kv_lora + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Pool update kernel: runs one block per token that completes a pool (pos % kpool == kpool - 1),
// reading earlier pool members from the current call when they precede token `t` in the same
// sequence, otherwise from `tail_iv` / `tail_ig`. A second tiny pass persists the final incomplete
// tail slots for each sequence.
__global__ void indexer_pool_complete_kernel(IndexerPoolArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if ((pos % a.kpool) != a.kpool - 1) { return; }
    const int seq        = a.sequences ? a.sequences[t] : a.sequence;
    const int pool_idx   = pos / a.kpool;
    const int pool_start = pool_idx * a.kpool;
    const int d          = a.index_dim;
    const float* seq_tiv = a.tail_iv + std::int64_t(seq) * a.tail_seq_stride;
    const float* seq_tig = a.tail_ig + std::int64_t(seq) * a.tail_seq_stride;

    extern __shared__ float sh[];
    float* pooled = sh; // [d]
    float* rsmem  = sh + d;

    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float lg[8];
        float vv[8];
        float mx = -1e30F;
        for (int m = 0; m < a.kpool; ++m) {
            const int back = (a.kpool - 1) - m;
            const int src_t = t - back;
            const bool in_call = src_t >= 0 &&
                                 (a.sequences == nullptr || a.sequences[src_t] == seq) &&
                                 a.positions[src_t] == pool_start + m;
            const int tail_slot = (pool_start + m) % a.tail_ring;
            const float gv = in_call ? a.ig[std::int64_t(src_t) * d + c]
                                     : seq_tig[std::int64_t(tail_slot) * d + c];
            const float val = in_call ? a.iv[std::int64_t(src_t) * d + c]
                                      : seq_tiv[std::int64_t(tail_slot) * d + c];
            lg[m] = gv + a.comp_ape[m * d + c];
            vv[m] = val;
            mx    = fmaxf(mx, lg[m]);
        }
        float sum = 0.0F;
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = expf(lg[m] - mx);
            sum += lg[m];
        }
        float acc = 0.0F;
        for (int m = 0; m < a.kpool; ++m) { acc += (lg[m] / sum) * vv[m]; }
        pooled[c] = acc;
    }
    __syncthreads();
    float sq = 0.0F;
    for (int c = threadIdx.x; c < d; c += blockDim.x) { sq += pooled[c] * pooled[c]; }
    const float inv_rms = rsqrtf(block_sum(sq, rsmem) / float(d) + a.rms_eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) { pooled[c] = pooled[c] * inv_rms * a.comp_norm[c]; }
    __syncthreads();

    __half* dst   = a.pool_cache + std::int64_t(seq) * a.pool_seq_stride + std::int64_t(pool_idx) * d;
    const int n_nope = d - a.rope_dim;
    for (int c = threadIdx.x; c < n_nope; c += blockDim.x) { dst[c] = __float2half(pooled[c]); }
    const int pairs = a.rope_dim >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(pool_start), a.freq[p], &s, &c);
        const float x0           = pooled[n_nope + 2 * p];
        const float x1           = pooled[n_nope + 2 * p + 1];
        dst[n_nope + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[n_nope + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

__global__ void indexer_tail_store_kernel(IndexerPoolArgs a) {
    // Store every non-completing token into tail_ring (ring >= 32 prevents speculative verify from
    // clobbering slots needed by accepted prefixes on partial acceptance).
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if (pos % a.kpool == a.kpool - 1) { return; }
    const int slot = pos % a.tail_ring;
    const int seq  = a.sequences ? a.sequences[t] : a.sequence;
    if (t + a.tail_ring < a.tokens &&
        (a.sequences == nullptr || a.sequences[t + a.tail_ring] == seq)) {
        return;
    }
    const int d    = a.index_dim;
    float* dst_iv  = a.tail_iv + std::int64_t(seq) * a.tail_seq_stride + std::int64_t(slot) * d;
    float* dst_ig  = a.tail_ig + std::int64_t(seq) * a.tail_seq_stride + std::int64_t(slot) * d;
    const float* si = a.iv + std::int64_t(t) * d;
    const float* sg = a.ig + std::int64_t(t) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        dst_iv[c] = si[c];
        dst_ig[c] = sg[c];
    }
}

__global__ void indexer_scores_kernel(IndexerScoreArgs a) {
    const int t     = blockIdx.y;
    const int pos   = a.positions[t];
    const int group = pos / a.kpool;
    const int g     = blockIdx.x * blockDim.y + threadIdx.y;
    if (t >= a.tokens || g >= group) { return; }
    const int seq         = a.sequences ? a.sequences[t] : a.sequence;
    const __half* pk      = a.pool_cache + std::int64_t(seq) * a.pool_seq_stride +
                            std::int64_t(g) * a.index_dim;
    const float* qt       = a.iq + std::int64_t(t) * a.index_heads * a.index_dim;
    const float* wt       = a.weights + std::int64_t(t) * a.index_heads;
    const int lane        = threadIdx.x; // 0..31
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
    if (lane == 0) { a.scores[std::int64_t(t) * a.width + g] = total * a.weight_scale; }
}

// Single-block per token top-k pool selector using bit-accurate FP32 radix threshold on IEEE-754
// order-preserving uint32 keys, then expanding selected pools + tail into sorted positions.
__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
    std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

__global__ void indexer_select_pools_kernel(const float* __restrict__ scores, int width, int tokens,
                                            const std::int32_t* __restrict__ positions, int kpool,
                                            int top_k, bool select_tail,
                                            std::int32_t* __restrict__ out_pos,
                                            std::int32_t* __restrict__ out_count) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int pos        = positions[t];
    const int group      = pos / kpool;
    const int n_top_pool = top_k / kpool - (select_tail ? 1 : 0);
    if (group <= n_top_pool) {
        if (threadIdx.x == 0) { out_count[t] = 0; } // signals dense [0..pos]
        return;
    }
    const float* row = scores + std::int64_t(t) * width;
    __shared__ std::uint32_t s_lo;
    __shared__ int s_cnt;
    if (threadIdx.x == 0) { s_lo = 0U; }
    __syncthreads();
    // 32-step binary search on ordered uint32 to find exact threshold such that count(> thresh) <= n_top_pool <= count(>= thresh).
    for (int bit = 31; bit >= 0; --bit) {
        const std::uint32_t mid = s_lo | (1U << bit);
        int local               = 0;
        for (int g = threadIdx.x; g < group; g += blockDim.x) {
            if (float_to_ordered_u32(row[g]) >= mid) { ++local; }
        }
        if (threadIdx.x == 0) { s_cnt = 0; }
        __syncthreads();
        if (local > 0) { atomicAdd(&s_cnt, local); }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_cnt >= n_top_pool) { s_lo = mid; }
        }
        __syncthreads();
    }
    const std::uint32_t thresh = s_lo;
    // Count strictly greater elements to know how many equal-to-thresh ties (lowest g first) to take.
    if (threadIdx.x == 0) { s_cnt = 0; }
    __syncthreads();
    int gt = 0;
    for (int g = threadIdx.x; g < group; g += blockDim.x) {
        if (float_to_ordered_u32(row[g]) > thresh) { ++gt; }
    }
    if (gt > 0) { atomicAdd(&s_cnt, gt); }
    __syncthreads();
    const int need_eq = n_top_pool - s_cnt;
    // Single-warp scan in ascending g order to write sorted positions directly.
    if (threadIdx.x == 0) {
        std::int32_t* dst = out_pos + std::int64_t(t) * top_k;
        int written       = 0;
        int eq_taken      = 0;
        for (int g = 0; g < group; ++g) {
            const std::uint32_t key = float_to_ordered_u32(row[g]);
            if (key > thresh || (key == thresh && eq_taken < need_eq)) {
                if (key == thresh) { ++eq_taken; }
                for (int m = 0; m < kpool; ++m) { dst[written++] = g * kpool + m; }
            }
        }
        if (select_tail) {
            for (int p = group * kpool; p <= pos; ++p) { dst[written++] = p; }
        }
        out_count[t] = written;
    }
}

// Unified absorbed MLA attention kernel: 1 block per (token, head, split), 128 threads (4 warps).
// Each thread holds 4 elements of V (512 / 128 = 4) and 5 elements of Q (576 = 128 * 4 + 64).
__global__ void mla_attention_split_kernel(MlaAttentionArgs a) {
    const int th    = blockIdx.x;
    const int split = blockIdx.y;
    const int t     = th / a.heads;
    const int h     = th % a.heads;
    if (t >= a.tokens) { return; }

    const int seq     = a.sequences ? a.sequences[t] : a.sequence;
    const int pos     = a.positions[t];
    const int lat_dim = a.kv_lora + a.qk_rope;
    const bool swa    = a.window_size > 0;
    const int vis_n   = swa ? min(pos + 1, a.window_size)
                            : (a.vis_count != nullptr && a.vis_count[t] > 0 ? a.vis_count[t]
                                                                             : (pos + 1));
    const int lo      = swa ? max(0, pos - a.window_size + 1) : 0;
    const bool indexed = !swa && a.vis_count != nullptr && a.vis_count[t] > 0;
    const std::int32_t* vpos = indexed ? (a.vis_pos + std::int64_t(t) * a.top_k) : nullptr;

    const int begin = (vis_n * split) / a.splits;
    const int end   = (vis_n * (split + 1)) / a.splits;

    const __half* qh = a.q + std::int64_t(th) * lat_dim;
    const __half* kc = a.cache + std::int64_t(seq) * a.cache_seq_stride;

    // Load Q into registers: each of 128 threads handles 4 dims of kv_lora + optional rope dim.
    const int tid = threadIdx.x;
    float qv[4];
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 128;
        qv[i]       = c < a.kv_lora ? __half2float(qh[c]) : 0.0F;
    }
    const float q_rope = tid < a.qk_rope ? __half2float(qh[a.kv_lora + tid]) : 0.0F;

    float m_val = -1e30F;
    float l_val = 0.0F;
    __shared__ float smem[8];

    for (int idx = begin; idx < end; ++idx) {
        const int kp      = indexed ? vpos[idx] : (lo + idx);
        const int slot    = a.ring > 0 ? (kp % a.ring) : kp;
        const __half* row = kc + std::int64_t(slot) * lat_dim;
        float dot         = 0.0F;
        float vr[4];
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 128;
            const float kv = c < a.kv_lora ? __half2float(row[c]) : 0.0F;
            vr[i]          = kv;
            dot += qv[i] * kv;
        }
        if (tid < a.qk_rope) { dot += q_rope * __half2float(row[a.kv_lora + tid]); }
        const float score = block_sum(dot, smem) * a.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float w     = expf(score - m_new);
        l_val             = l_val * alpha + w;
        for (int i = 0; i < 4; ++i) { acc[i] = acc[i] * alpha + w * vr[i]; }
        m_val = m_new;
    }

    if (a.splits == 1) {
        const float sink  = a.sinks[h];
        const float m_fin = fmaxf(m_val, sink);
        const float s_old = expf(m_val - m_fin);
        const float denom = l_val * s_old + expf(sink - m_fin);
        const float inv   = s_old / denom;
        __nv_bfloat16* o  = a.out + std::int64_t(th) * a.kv_lora;
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 128;
            if (c < a.kv_lora) { o[c] = __float2bfloat16(acc[i] * inv); }
        }
    } else {
        const std::size_t stride = std::size_t(a.kv_lora) + 2;
        float* dst = a.partial + (std::size_t(th) * a.splits + split) * stride;
        if (tid == 0) {
            dst[0] = m_val;
            dst[1] = l_val;
        }
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 128;
            if (c < a.kv_lora) { dst[2 + c] = acc[i]; }
        }
    }
}

__global__ void mla_attention_reduce_kernel(MlaAttentionArgs a) {
    const int th = blockIdx.x;
    if (th >= a.tokens * a.heads) { return; }
    const int h              = th % a.heads;
    const std::size_t stride = std::size_t(a.kv_lora) + 2;
    const float* base        = a.partial + std::size_t(th) * a.splits * stride;
    __shared__ float s_w[32];
    __shared__ float s_denom;
    if (a.splits <= 32) {
        if (threadIdx.x == 0) {
            float m_max = a.sinks[h];
            for (int s = 0; s < a.splits; ++s) { m_max = fmaxf(m_max, base[s * stride]); }
            float denom = expf(a.sinks[h] - m_max);
            for (int s = 0; s < a.splits; ++s) {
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
            for (int s = 0; s < a.splits; ++s) {
                const float w = s_w[s];
                if (w > 0.0F) { sum += base[s * stride + 2 + c] * w; }
            }
            o[c] = __float2bfloat16(sum / denom);
        }
        return;
    }
    float m_max = a.sinks[h];
    for (int s = 0; s < a.splits; ++s) { m_max = fmaxf(m_max, base[s * stride]); }
    float denom = expf(a.sinks[h] - m_max);
    for (int s = 0; s < a.splits; ++s) {
        const float ms = base[s * stride];
        const float ls = base[s * stride + 1];
        if (ls > 0.0F) { denom += ls * expf(ms - m_max); }
    }
    __nv_bfloat16* o = a.out + std::int64_t(th) * a.kv_lora;
    for (int c = threadIdx.x; c < a.kv_lora; c += blockDim.x) {
        float sum = 0.0F;
        for (int s = 0; s < a.splits; ++s) {
            const float ms = base[s * stride];
            const float ls = base[s * stride + 1];
            if (ls > 0.0F) { sum += base[s * stride + 2 + c] * expf(ms - m_max); }
        }
        o[c] = __float2bfloat16(sum / denom);
    }
}

__global__ void mla_gate_mul_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                    std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(attn[i] * sigmoid_f(gate[i])); }
}

__global__ void mla_gate_mul_q8_1_kernel(const float* __restrict__ attn,
                                         const float* __restrict__ gate, int tokens, int width,
                                         std::int8_t* __restrict__ qs, half2* __restrict__ ds,
                                         bool transposed) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || i >= width) { return; }
    const std::int64_t idx = std::int64_t(t) * width + i;
    const float v = __bfloat162float(__float2bfloat16(attn[idx] * sigmoid_f(gate[idx])));
    ops::gguf::quantize_q8_1_value<true>(v, i, t, qs, ds, width, transposed);
}

__device__ __constant__ std::int8_t kIq4NlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float decode_engram_elem(QType fmt, const std::uint8_t* row, int elem) {
    const int blk = elem >> 5;
    const int sub = elem & 31;
    if (fmt == QType::GGUF_Q4_0) {
        const std::uint8_t* p = row + blk * 18;
        __half d_h;
        memcpy(&d_h, p, 2);
        const float d   = __half2float(d_h);
        const int byte  = p[2 + (sub & 15)];
        const int nib   = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
        return float(nib - 8) * d;
    }
    if (fmt == QType::GGUF_IQ4_NL) {
        const std::uint8_t* p = row + blk * 18;
        __half d_h;
        memcpy(&d_h, p, 2);
        const float d   = __half2float(d_h);
        const int byte  = p[2 + (sub & 15)];
        const int nib   = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
        return float(kIq4NlTable[nib]) * d;
    }
    // GGUF_Q8_0
    const std::uint8_t* p = row + blk * 34;
    __half d_h;
    memcpy(&d_h, p, 2);
    const float d         = __half2float(d_h);
    const std::int8_t q   = static_cast<std::int8_t>(p[2 + sub]);
    return float(q) * d;
}

__global__ void engram_decode_norm_kernel(QType fmt, const std::uint8_t* __restrict__ raw_rows,
                                          int row_bytes, int tokens, int n_cols, int head_dim,
                                          const float* __restrict__ lookup_norm,
                                          const std::uint8_t* __restrict__ valid,
                                          __nv_bfloat16* __restrict__ out) {
    const int tc = blockIdx.x;
    if (tc >= tokens * n_cols) { return; }
    const int t    = tc / n_cols;
    const int col  = tc % n_cols;
    const bool ok  = valid == nullptr || valid[t] != 0;
    const std::uint8_t* rptr = raw_rows + std::int64_t(tc) * row_bytes;
    __nv_bfloat16* dst       = out + std::int64_t(tc) * head_dim;
    if (!ok) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) { dst[i] = __float2bfloat16(0.0F); }
        return;
    }
    extern __shared__ float sh[];
    float* vals  = sh;
    float* rsmem = sh + head_dim;
    float sq     = 0.0F;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = decode_engram_elem(fmt, rptr, i);
        vals[i]       = v;
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq, rsmem) / float(head_dim) + kEngramEps);
    const float* ln     = lookup_norm + std::int64_t(col) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        dst[i] = __float2bfloat16(vals[i] * inv_rms * ln[i]);
    }
}

// Multi-CTA float4 engram_apply: grid=(S, T), 1 block per (stream, token) -> 4x occupancy,
// float4 coalesced loads, fused vsq+hsq+ksq+dot single reduction pass.
__global__ void __launch_bounds__(256) engram_apply_kernel(EngramApplyArgs a) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= a.tokens || s >= a.streams) { return; }
    if (a.valid != nullptr && a.valid[t] == 0) { return; }
    const int S         = a.streams;
    const int H         = a.hidden;
    float* hs           = a.h + (std::int64_t(t) * S + s) * H;
    const float* kvt    = a.kv + std::int64_t(t) * (S + 1) * H;
    const float* val_in = kvt + std::int64_t(S) * H;
    const float* val_b  = a.kv_b + std::int64_t(S) * H;
    const float* ks     = kvt + std::int64_t(s) * H;
    const float* kb     = a.kv_b + std::int64_t(s) * H;
    const float* gw     = a.gate_w + std::int64_t(s) * H;
    const float* hcs    = a.hc_scale + std::int64_t(s) * H;
    __shared__ float smem[8];

    float vsq = 0.0F, hsq = 0.0F, ksq = 0.0F, dot = 0.0F;
    if ((H & 3) == 0) {
        const int h4       = H >> 2;
        const float4* vi4  = reinterpret_cast<const float4*>(val_in);
        const float4* vb4  = reinterpret_cast<const float4*>(val_b);
        float4* hs4        = reinterpret_cast<float4*>(hs);
        const float4* ks4  = reinterpret_cast<const float4*>(ks);
        const float4* kb4  = reinterpret_cast<const float4*>(kb);
        const float4* gw4  = reinterpret_cast<const float4*>(gw);
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 vi = vi4[i], vb = vb4[i];
            const float4 vv = make_float4(vi.x + vb.x, vi.y + vb.y, vi.z + vb.z, vi.w + vb.w);
            vsq += vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
            const float4 hv = hs4[i];
            const float4 k0 = ks4[i], k1 = kb4[i];
            const float4 kv = make_float4(k0.x + k1.x, k0.y + k1.y, k0.z + k1.z, k0.w + k1.w);
            const float4 g4 = gw4[i];
            hsq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            ksq += kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
            dot += hv.x * kv.x * g4.x + hv.y * kv.y * g4.y + hv.z * kv.z * g4.z + hv.w * kv.w * g4.w;
        }
        const float v_inv_rms = rsqrtf(block_sum(vsq, smem) / float(H) + kEngramEps);
        const float h_inv     = rsqrtf(block_sum(hsq, smem) / float(H) + kEngramEps);
        const float k_inv     = rsqrtf(block_sum(ksq, smem) / float(H) + kEngramEps);
        const float d_val     = block_sum(dot, smem) * h_inv * k_inv * rsqrtf(float(H));
        const float mag       = sqrtf(fmaxf(fabsf(d_val), 1e-6F));
        const float g         = sigmoid_f(d_val < 0.0F ? -mag : mag);
        const float4* pg4     = reinterpret_cast<const float4*>(a.pre_gamma);
        const float4* hcs4    = reinterpret_cast<const float4*>(hcs);
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            const float4 vi = vi4[i], vb = vb4[i], pg = pg4[i], sc = hcs4[i];
            float4 hv       = hs4[i];
            hv.x = fmaf((vi.x + vb.x) * v_inv_rms * pg.x, g + sc.x, hv.x);
            hv.y = fmaf((vi.y + vb.y) * v_inv_rms * pg.y, g + sc.y, hv.y);
            hv.z = fmaf((vi.z + vb.z) * v_inv_rms * pg.z, g + sc.z, hv.z);
            hv.w = fmaf((vi.w + vb.w) * v_inv_rms * pg.w, g + sc.w, hv.w);
            hs4[i] = hv;
        }
        return;
    }
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v  = val_in[i] + val_b[i];
        const float hv = hs[i];
        const float kv = ks[i] + kb[i];
        vsq += v * v;
        hsq += hv * hv;
        ksq += kv * kv;
        dot += hv * kv * gw[i];
    }
    const float v_inv_rms = rsqrtf(block_sum(vsq, smem) / float(H) + kEngramEps);
    const float h_inv     = rsqrtf(block_sum(hsq, smem) / float(H) + kEngramEps);
    const float k_inv     = rsqrtf(block_sum(ksq, smem) / float(H) + kEngramEps);
    const float d_val     = block_sum(dot, smem) * h_inv * k_inv * rsqrtf(float(H));
    const float mag       = sqrtf(fmaxf(fabsf(d_val), 1e-6F));
    const float g         = sigmoid_f(d_val < 0.0F ? -mag : mag);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float sig = (val_in[i] + val_b[i]) * v_inv_rms * a.pre_gamma[i];
        hs[i] += sig * (g + hcs[i]);
    }
}

// One block per token, one thread per expert: the experts are ranked by score plus bias (larger
// first, lower id on ties) among each warp's best top_k (ops/common/route_rank.cuh), and the best
// top_k's scores are renormalized over their sum times `scale`. Ported for Hy4.1 M5 T5 from upstream
// iamwavecut/ninfer-all #1380 (976e0aa19, Apache-2.0, "rank experts in parallel"). It selects the
// same experts in the same order as the top_k sequential argmax passes it replaces (M4
// 52cb5229a), and sums the weights in that order with the same expression, so ids and weights keep
// their bits (tests/models/hy4_flash/test_t5_kernels.cpp compares both kernels).
__global__ void route_sigmoid_bias_kernel(const float* __restrict__ logits,
                                          const float* __restrict__ bias, int tokens, int experts,
                                          int top_k, float scale, std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights, ExpertRouteBias held) {
    const int t = blockIdx.x, e = threadIdx.x, warp = e >> 5;
    if (t >= tokens) { return; }
    extern __shared__ float s_values[]; // the candidates' values and ids, the chosen scores and ids
    const int candidates = (blockDim.x >> 5) * top_k;
    int* s_ids           = reinterpret_cast<int*>(s_values + candidates);
    float* s_scores      = s_values + 2 * candidates;
    int* s_chosen        = reinterpret_cast<int*>(s_scores + top_k);
    const bool real      = e < experts;
    const float score    = real ? sigmoid_f(logits[std::int64_t(t) * experts + e]) : 0.0F;
    const float value    = real ? ops::route_order(score + (bias != nullptr ? bias[e] : 0.0F) +
                                                   expert_route_bonus(held, e))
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
        float sum = 0.0F;
        for (int k = 0; k < top_k; ++k) { sum += s_scores[k]; }
        ids[t * top_k + e]     = s_chosen[e];
        weights[t * top_k + e] = s_scores[e] * (scale / fmaxf(sum, 1e-20F));
    }
}

// M4's sequential-argmax router (52cb5229a), kept for an exact A/B of the ported ranker and as the
// fallback past kMaxRoutedExperts / kMaxExpertsPerToken (NINFER_HY4_T5_ROUTER=0 selects it).
__global__ void route_sigmoid_bias_serial_kernel(const float* __restrict__ logits,
                                          const float* __restrict__ bias, int tokens, int experts,
                                          int top_k, float scale, std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights, ExpertRouteBias held) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    extern __shared__ float s_scores[];
    float* s_biased = s_scores + experts;
    const float* lg = logits + std::int64_t(t) * experts;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int nwarp = blockDim.x >> 5;
    for (int e = tid; e < experts; e += blockDim.x) {
        const float sc = sigmoid_f(lg[e]);
        const float b  = sc + (bias != nullptr ? bias[e] : 0.0F) + expert_route_bonus(held, e);
        s_scores[e] = sc;
        s_biased[e] = ops::route_order(b);
    }
    __syncthreads();

    __shared__ float w_val[32];
    __shared__ int w_idx[32];
    __shared__ float s_picked_w[32];
    float sum = 0.0F;
    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi   = -1;
        for (int e = tid; e < experts; e += blockDim.x) {
            const float v = s_biased[e];
            if (v > bv || (v == bv && (bi < 0 || e < bi))) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffU, bv, off);
            const int oi   = __shfl_down_sync(0xffffffffU, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            w_val[warp] = bv;
            w_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float fbv = (lane < nwarp) ? w_val[lane] : -INFINITY;
            int fbi   = (lane < nwarp) ? w_idx[lane] : -1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffU, fbv, off);
                const int oi   = __shfl_down_sync(0xffffffffU, fbi, off);
                if (ov > fbv || (ov == fbv && oi >= 0 && (fbi < 0 || oi < fbi))) {
                    fbv = ov;
                    fbi = oi;
                }
            }
            if (lane == 0) {
                s_biased[fbi]     = -INFINITY;
                ids[t * top_k + k] = fbi;
                const float w     = s_scores[fbi];
                s_picked_w[k]     = w;
                sum += w;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv = scale / fmaxf(sum, 1e-20F);
        for (int k = 0; k < top_k; ++k) { weights[t * top_k + k] = s_picked_w[k] * inv; }
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(silu_f(gate[i]) * up[i]); }
}

__global__ void swiglu_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   int rows, int width, std::int8_t* __restrict__ qs,
                                   half2* __restrict__ ds, bool transposed) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= width) { return; }
    const std::int64_t idx = std::int64_t(r) * width + i;
    const float v = __bfloat162float(__float2bfloat16(silu_f(gate[idx]) * up[idx]));
    ops::gguf::quantize_q8_1_value<true>(v, i, r, qs, ds, width, transposed);
}

__global__ void clamped_swiglu_kernel(const float* __restrict__ x, std::int64_t x_stride, int rows,
                                      int width, float limit, const float* __restrict__ scale,
                                      int per_token, __nv_bfloat16* __restrict__ out,
                                      std::int64_t out_stride) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= width) { return; }
    const float sc = scale != nullptr ? scale[r / per_token] : 1.0F;
    const float* p = x + std::int64_t(r) * x_stride;
    const float g  = fminf(p[i] * sc, limit);
    const float u  = fminf(fmaxf(p[width + i] * sc, -limit), limit);
    // silu.h's SiLU, which the CPU's share of the decode misses computes bit for bit
    // (gguf_cpu_clamped_swiglu_bf16 without BF16 inputs).
    out[std::int64_t(r) * out_stride + i] = __float2bfloat16(ops::portable_silu(g) * u);
}

__global__ void clamped_swiglu_q8_1_kernel(const float* __restrict__ x, std::int64_t x_stride,
                                           int rows, int width, float limit,
                                           const float* __restrict__ scale, int per_token,
                                           std::int8_t* __restrict__ qs, half2* __restrict__ ds,
                                           bool transposed) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= width) { return; }
    const float sc = scale != nullptr ? scale[r / per_token] : 1.0F;
    const float* p = x + std::int64_t(r) * x_stride;
    const float g  = fminf(p[i] * sc, limit);
    const float u  = fminf(fmaxf(p[width + i] * sc, -limit), limit);
    const float v  = __bfloat162float(__float2bfloat16(ops::portable_silu(g) * u));
    ops::gguf::quantize_q8_1_value<true>(v, i, r, qs, ds, width, transposed);
}

__global__ void prefetch_l2_ranges_kernel(L2PrefetchArgs args) {
    const std::size_t tid    = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x * 128ULL;
    for (int r = 0; r < args.count; ++r) {
        const auto* base    = static_cast<const std::uint8_t*>(args.ptr[r]);
        const std::size_t n = args.bytes[r];
        if (base == nullptr || n == 0) { continue; }
        for (std::size_t off = tid * 128ULL; off < n; off += stride) {
            const std::uint8_t* addr = base + off;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
    }
}

__global__ void moe_combine_replace_kernel(float* __restrict__ y, int tokens, int width,
                                           const float* __restrict__ rows,
                                           const float* __restrict__ weights, int top_k,
                                           const unsigned long long* __restrict__ fixed,
                                           __nv_bfloat16* __restrict__ out_bf16) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * width;
    if (idx >= total) { return; }
    float val;
    if (fixed != nullptr) {
        val = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[idx])) *
                                 (1.0 / 4294967296.0));
    } else {
        const int t = int(idx / width);
        const int i = int(idx % width);
        float acc   = 0.0F;
        for (int k = 0; k < top_k; ++k) {
            acc += weights[t * top_k + k] * rows[std::int64_t(t * top_k + k) * width + i];
        }
        val = acc;
    }
    if (y != nullptr) { y[idx] = val; }
    if (out_bf16 != nullptr) { out_bf16[idx] = __float2bfloat16(val); }
}

__global__ void moe_combine_replace_q8_1_kernel(
    float* __restrict__ y, int tokens, int width, const float* __restrict__ rows,
    const float* __restrict__ weights, int top_k, const unsigned long long* __restrict__ fixed,
    std::int8_t* __restrict__ qs, half2* __restrict__ ds, bool transposed,
    __nv_bfloat16* __restrict__ out_bf16) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || i >= width) { return; }
    const std::int64_t idx = std::int64_t(t) * width + i;
    float val;
    if (fixed != nullptr) {
        val = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[idx])) *
                                 (1.0 / 4294967296.0));
    } else {
        float acc = 0.0F;
        for (int k = 0; k < top_k; ++k) {
            acc += weights[t * top_k + k] * rows[std::int64_t(t * top_k + k) * width + i];
        }
        val = acc;
    }
    const __nv_bfloat16 bv = __float2bfloat16(val);
    if (y != nullptr) { y[idx] = val; }
    if (out_bf16 != nullptr) { out_bf16[idx] = bv; }
    ops::gguf::quantize_q8_1_value<true>(__bfloat162float(bv), i, t, qs, ds, width, transposed);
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

__global__ void f32_to_bf16_guard_kernel(const float* __restrict__ in,
                                          __nv_bfloat16* __restrict__ out, int rows, int columns,
                                          float* __restrict__ scale) {
    const int c = blockIdx.x;
    if (c >= columns) { return; }
    const float* src   = in + std::int64_t(c) * rows;
    __nv_bfloat16* col = out + std::int64_t(c) * rows;
    float max_sum      = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < rows; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float s       = 0.0F;
        for (int j = 0; j < 4; ++j) {
            const int i          = base + sub + j;
            const __nv_bfloat16 b = __float2bfloat16(src[i]);
            col[i]               = b;
            s += __bfloat162float(b);
        }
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

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

} // namespace

void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out,
              cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (m >= 128 && n <= 32 && (k & 3) == 0) {
        const int blocks = (m + 3) / 4;
        if (n <= 2) {
            gemv_f32_warp_kernel<2><<<dim3(blocks, 1), 128, 0, stream>>>(m, n, k, w, x, out);
        } else if (n <= 4) {
            gemv_f32_warp_kernel<4><<<dim3(blocks, 1), 128, 0, stream>>>(m, n, k, w, x, out);
        } else {
            gemv_f32_warp_kernel<8><<<dim3(blocks, (n + 7) / 8), 128, 0, stream>>>(m, n, k, w, x,
                                                                                   out);
        }
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (n <= kGemvRows) {
        gemv_f32_kernel<<<m, 256, 0, stream>>>(m, n, k, w, x, out);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasSgemm(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, k, x, k, &beta, out,
                    m) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasSgemm failed");
    }
}

void gemv_bf16_f32_router(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                          float* out, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (n <= 32 && (k & 7) == 0) {
        const int blocks = (m + 3) / 4;
        if (n <= 2) {
            gemv_bf16_f32_router_kernel<2><<<dim3(blocks, 1), 128, 0, stream>>>(m, n, k, w, x, out);
        } else if (n <= 4) {
            gemv_bf16_f32_router_kernel<4><<<dim3(blocks, 1), 128, 0, stream>>>(m, n, k, w, x, out);
        } else {
            gemv_bf16_f32_router_kernel<8><<<dim3(blocks, (n + 7) / 8), 128, 0, stream>>>(
                m, n, k, w, x, out);
        }
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    gemm_bf16_f32(m, n, k, w, x, out, stream);
}

void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream, int ldc) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const int out_ld = ldc > 0 ? ldc : m;
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_32F, out_ld,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmEx (bf16->f32) failed");
    }
}

void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream, int ldc) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const int out_ld = ldc > 0 ? ldc : m;
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, out_ld,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmEx (bf16->bf16) failed");
    }
}

void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream, bool b_by_input,
                                std::int64_t b_head_stride) {
    if (tokens <= 0 || heads <= 0) { return; }
    // Column-major view:
    // - Default (b_by_input=false): B_h stored row-major [n, k] => OP_T, lda=k.
    // - b_by_input=true (upstream ninfer-all ab36a6faf): B_h stored row-major [k, n] => OP_N, lda=n.
    const ops::detail::CublasCall blas(stream);
    const float alpha = 1.0F, beta = 0.0F;
    const cublasOperation_t op_b = b_by_input ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int ldb                = b_by_input ? n : k;
    const std::int64_t stride_b  = b_head_stride > 0 ? b_head_stride : std::int64_t(n) * k;
    if (cublasGemmStridedBatchedEx(
            blas.handle(), op_b, CUBLAS_OP_N, n, tokens, k, &alpha, b, CUDA_R_16BF, ldb,
            stride_b, a, CUDA_R_16BF, a_token_stride, a_head_stride, &beta, out,
            CUDA_R_32F, out_token_stride, out_head_stride, heads, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmStridedBatchedEx failed");
    }
}

namespace {

// Shared-head vectorized __dp4a Q8_0 batched-head GEMV for T=1..32 (4 warps/block, 1 warp per
// output row, 4 lanes per 32-elem Q8_0 block -> 8 blocks in parallel per warp).
// Adapted from jesdga95/basalt @ dab75a331 src/models/hy4flash/kernels/mla.cu (MIT), upgraded to
// cooperative SMEM Q8_0 activation quantization + sm_86 __dp4a + optional fused pack_absorbed_q.
template <int kMaxTc, bool FusedPack>
__global__ void __launch_bounds__(128) batched_head_gemv_q8_0_dp4a_kernel(
    int tokens, int heads, int n, int k, const __nv_bfloat16* __restrict__ a, int a_head_stride,
    int a_token_stride, const std::uint8_t* __restrict__ b, std::int64_t b_row_bytes,
    float* __restrict__ out, int out_head_stride, int out_token_stride,
    __half* __restrict__ out_q_packed, const float* __restrict__ q_pe, int qk_rope) {
    constexpr int kWarps = 4;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int h          = int(blockIdx.y);
    const int t0         = int(blockIdx.z) * kMaxTc;
    const int tc         = min(kMaxTc, tokens - t0);
    if (h >= heads || tc <= 0) { return; }

    const int nb = k >> 5; // <= 32 (k <= 1024)
    __shared__ std::int32_t s_aq[kMaxTc][256]; // [tc][nb * 8] packed int8x4
    __shared__ float s_ad[kMaxTc][32];         // [tc][nb] block scales

    // Step 1: Cooperatively quantize a[t0..t0+tc-1][h][0..k-1] into SMEM Q8_0 once for all 4 rows.
    const int total_blks = tc * nb;
    for (int bidx = warp; bidx < total_blks; bidx += kWarps) {
        const int lt  = bidx / nb;
        const int blk = bidx - lt * nb;
        const float v = __bfloat162float(
            a[std::int64_t(t0 + lt) * a_token_stride + std::int64_t(h) * a_head_stride +
              (blk << 5) + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
        }
        const float dx     = amax * (1.0F / 127.0F);
        const float inv_dx = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
        const int qi       = __float2int_rn(v * inv_dx);
        const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
        const std::uint32_t b1 = __shfl_down_sync(0xffffffffU, b0, 1);
        const std::uint32_t b2 = __shfl_down_sync(0xffffffffU, b0, 2);
        const std::uint32_t b3 = __shfl_down_sync(0xffffffffU, b0, 3);
        if ((lane & 3) == 0) {
            const std::uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            s_aq[lt][blk * 8 + (lane >> 2)] = static_cast<std::int32_t>(packed);
        }
        if (lane == 0) { s_ad[lt][blk] = dx; }
    }
    __syncthreads();

    // Step 2: 1 warp per output row r = blockIdx.x * 4 + warp; 4 lanes/block => 8 blocks/iter.
    const int r = int(blockIdx.x) * kWarps + warp;
    if (r < n) {
        const std::uint8_t* brow = b + std::int64_t(h * n + r) * b_row_bytes;
        const int sub_blk        = lane >> 2;
        const int pair_in_blk    = lane & 3;
        float acc[kMaxTc];
#pragma unroll
        for (int lt = 0; lt < kMaxTc; ++lt) { acc[lt] = 0.0F; }

        for (int blk0 = 0; blk0 < nb; blk0 += 8) {
            const int blk = blk0 + sub_blk;
            if (blk < nb) {
                const std::uint8_t* bp = brow + blk * 34;
                __half dh;
                memcpy(&dh, bp, 2);
                const float dw = __half2float(dh);
                // bp + 2 + pair_in_blk * 8 is always 2-byte aligned (34-byte Q8_0 blocks).
                const std::uint16_t* u16 =
                    reinterpret_cast<const std::uint16_t*>(bp + 2 + pair_in_blk * 8);
                const std::int32_t wq0 = static_cast<std::int32_t>(
                    std::uint32_t(u16[0]) | (std::uint32_t(u16[1]) << 16));
                const std::int32_t wq1 = static_cast<std::int32_t>(
                    std::uint32_t(u16[2]) | (std::uint32_t(u16[3]) << 16));
                const int aq_off = blk * 8 + pair_in_blk * 2;
#pragma unroll
                for (int lt = 0; lt < kMaxTc; ++lt) {
                    if (lt < tc) {
                        const std::int32_t aq0 = s_aq[lt][aq_off];
                        const std::int32_t aq1 = s_aq[lt][aq_off + 1];
                        int idot = __dp4a(wq0, aq0, 0);
                        idot     = __dp4a(wq1, aq1, idot);
                        acc[lt]  = fmaf(dw * s_ad[lt][blk], float(idot), acc[lt]);
                    }
                }
            }
        }

        const int packed_dim = n + qk_rope;
#pragma unroll
        for (int lt = 0; lt < kMaxTc; ++lt) {
            if (lt < tc) {
                const float sum = warp_sum(acc[lt]);
                if (lane == 0) {
                    if constexpr (FusedPack) {
                        const std::int64_t th = std::int64_t(t0 + lt) * heads + h;
                        out_q_packed[th * packed_dim + r] = __float2half(sum);
                    } else {
                        out[std::int64_t(t0 + lt) * out_token_stride +
                            std::int64_t(h) * out_head_stride + r] = sum;
                    }
                }
            }
        }
    }

    // Step 3: Fused pack_absorbed_q RoPE tail copy once per (head, token-chunk) in blockIdx.x == 0.
    if constexpr (FusedPack) {
        if (blockIdx.x == 0 && q_pe != nullptr && qk_rope > 0) {
            const int packed_dim = n + qk_rope;
            const int total_pe   = tc * qk_rope;
            for (int idx = threadIdx.x; idx < total_pe; idx += blockDim.x) {
                const int lt          = idx / qk_rope;
                const int j           = idx - lt * qk_rope;
                const std::int64_t th = std::int64_t(t0 + lt) * heads + h;
                out_q_packed[th * packed_dim + n + j] =
                    __float2half(q_pe[th * qk_rope + j]);
            }
        }
    }
}

template <bool FusedPack>
void launch_head_q8_dp4a(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                         int a_head_stride, int a_token_stride, const std::uint8_t* b_q8,
                         std::int64_t b_row_bytes, float* out, int out_head_stride,
                         int out_token_stride, __half* out_q_packed, const float* q_pe,
                         int qk_rope, cudaStream_t stream) {
    const int nblocks = (n + 3) / 4;
    if (tokens <= 2) {
        dim3 grid(nblocks, heads, 1);
        batched_head_gemv_q8_0_dp4a_kernel<2, FusedPack><<<grid, 128, 0, stream>>>(
            tokens, heads, n, k, a, a_head_stride, a_token_stride, b_q8, b_row_bytes, out,
            out_head_stride, out_token_stride, out_q_packed, q_pe, qk_rope);
    } else if (tokens <= 4) {
        dim3 grid(nblocks, heads, 1);
        batched_head_gemv_q8_0_dp4a_kernel<4, FusedPack><<<grid, 128, 0, stream>>>(
            tokens, heads, n, k, a, a_head_stride, a_token_stride, b_q8, b_row_bytes, out,
            out_head_stride, out_token_stride, out_q_packed, q_pe, qk_rope);
    } else {
        dim3 grid(nblocks, heads, (tokens + 7) / 8);
        batched_head_gemv_q8_0_dp4a_kernel<8, FusedPack><<<grid, 128, 0, stream>>>(
            tokens, heads, n, k, a, a_head_stride, a_token_stride, b_q8, b_row_bytes, out,
            out_head_stride, out_token_stride, out_q_packed, q_pe, qk_rope);
    }
}

} // namespace

void batched_head_gemv_q8_0_bf16(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                 int a_head_stride, int a_token_stride,
                                 const std::uint8_t* b_q8, std::int64_t b_row_bytes, float* out,
                                 int out_head_stride, int out_token_stride, cudaStream_t stream,
                                 __half* out_q_packed, const float* q_pe, int qk_rope) {
    if (tokens <= 0 || heads <= 0 || n <= 0 || k <= 0) { return; }
    if ((k & 31) != 0 || k > 1024) {
        throw std::invalid_argument(
            "batched_head_gemv_q8_0_bf16: k must be a multiple of 32 and <= 1024");
    }
    if (out_q_packed != nullptr) {
        launch_head_q8_dp4a<true>(tokens, heads, n, k, a, a_head_stride, a_token_stride, b_q8,
                                  b_row_bytes, out, out_head_stride, out_token_stride, out_q_packed,
                                  q_pe, qk_rope, stream);
    } else {
        launch_head_q8_dp4a<false>(tokens, heads, n, k, a, a_head_stride, a_token_stride, b_q8,
                                   b_row_bytes, out, out_head_stride, out_token_stride, nullptr,
                                   nullptr, 0, stream);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void gather_bf16_to_f32(const __nv_bfloat16* table, const std::int32_t* tokens, int count,
                        int hidden, std::int64_t dst_stride, float* dst, cudaStream_t stream) {
    if (count <= 0) { return; }
    gather_bf16_to_f32_kernel<<<count, 256, 0, stream>>>(table, tokens, count, hidden, dst_stride,
                                                         dst);
    check_cuda(cudaGetLastError(), "gather_bf16_to_f32");
}

void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * hidden;
    expand_streams_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(h, tokens, streams, hidden);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t ihc_mix_scratch_floats(int tokens, int streams) {
    return std::size_t(tokens) * (std::size_t(2 * streams + 1) * kIhcSplitK + kIhcNormSplit);
}

void ihc_mix_split(const IhcMixArgs& args, cudaStream_t stream) {
    const int m = 2 * args.streams;
    const int k = args.streams * args.hidden;
    if (args.tokens <= kIhcMaxSplitTokens && (k & 3) == 0) {
        dim3 grid(m, kIhcSplitK, (args.tokens + kGemvRows - 1) / kGemvRows);
        ihc_mix_splitk_kernel<<<grid, 256, 0, stream>>>(m, args.tokens, k, args.fn, args.h,
                                                        args.scratch);
        NINFER_CUDA_CHECK(cudaGetLastError());
        ihc_splitk_reduce_kernel<<<args.tokens, 32, 0, stream>>>(
            args.tokens, args.streams, args.hidden, args.scratch, args.scale, args.base,
            args.rms_eps, args.hc_eps, args.hc_mag, args.pre, args.post);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    gemm_f32(m, args.tokens, k, args.fn, args.h, args.scratch, stream);
    ihc_split_wide_kernel<<<args.tokens, 256, 0, stream>>>(
        args.h, args.scratch, args.tokens, args.streams, args.hidden, args.scale, args.base,
        args.rms_eps, args.hc_eps, args.hc_mag, args.pre, args.post);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void ihc_head_norm(const float* h, const float* fn, const float* scale, const float* base,
                   const float* output_norm, float* scratch, int tokens, int streams, int hidden,
                   float rms_eps, float hc_eps, __nv_bfloat16* out, float* out_f32,
                   cudaStream_t stream) {
    float* mixes = scratch;
    float* pre   = scratch + std::size_t(tokens) * streams;
    gemm_f32(streams, tokens, streams * hidden, fn, h, mixes, stream);
    ihc_head_pre_kernel<<<tokens, 256, 0, stream>>>(h, mixes, tokens, streams, hidden, scale, base,
                                                    rms_eps, hc_eps, pre);
    NINFER_CUDA_CHECK(cudaGetLastError());
    float* norm_scr =
        (scratch != nullptr) ? (scratch + std::size_t(tokens) * 2 * streams) : nullptr;
    ihc_pre_norm(h, pre, output_norm, tokens, streams, hidden, rms_eps, out, out_f32, stream,
                 nullptr, norm_scr);
}

template <bool Guard>
__global__ void ihc_splitk_reduce_pre_norm_kernel(
    const float* __restrict__ h, const float* __restrict__ partials,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ w, int tokens, int streams, int hidden,
    float mix_rms_eps, float hc_eps, float hc_mag, float norm_eps,
    float* __restrict__ pre, float* __restrict__ post,
    __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32,
    float* __restrict__ guard_scale) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    __shared__ float s_pre[8];
    if (threadIdx.x < 2 * streams) {
        const int m     = 2 * streams;
        const int slots = m + 1;
        float sq_sum    = 0.0F;
        for (int sp = 0; sp < kIhcSplitK; ++sp) {
            sq_sum += partials[(std::int64_t(t) * slots + m) * kIhcSplitK + sp];
        }
        const float inv_rms_m = rsqrtf(sq_sum / float(streams * hidden) + mix_rms_eps);
        const int r           = threadIdx.x;
        float dot             = 0.0F;
        for (int sp = 0; sp < kIhcSplitK; ++sp) {
            dot += partials[(std::int64_t(t) * slots + r) * kIhcSplitK + sp];
        }
        const float mv = dot * inv_rms_m;
        if (r < streams) {
            const float pv         = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
            s_pre[r]               = pv;
            pre[t * streams + r]   = pv;
        } else {
            const int s            = r - streams;
            post[t * streams + s]  = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
        }
    }
    __syncthreads();
    float pr[4];
    for (int s = 0; s < streams; ++s) { pr[s] = s_pre[s]; }
    const float* ht = h + std::int64_t(t) * streams * hidden;
    float sq        = 0.0F;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float y = 0.0F;
        for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
        sq += y * y;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(hidden) + norm_eps);
    float max_sum       = 0.0F;
    for (int base_i = (threadIdx.x / 8) * 32; base_i < hidden; base_i += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float gsum    = 0.0F;
        for (int j = 0; j < 4; ++j) {
            const int i = base_i + sub + j;
            float y     = 0.0F;
            for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
            const float val = y * inv_rms * w[i];
            if (out_f32 != nullptr) { out_f32[std::int64_t(t) * hidden + i] = val; }
            const __nv_bfloat16 b = __float2bfloat16(val);
            if (!Guard) {
                if (out != nullptr) { out[std::int64_t(t) * hidden + i] = b; }
            } else {
                out[std::int64_t(t) * hidden + i] = b;
                gsum += __bfloat162float(b);
            }
        }
        if constexpr (Guard) {
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 1);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 2);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 4);
            max_sum = fmaxf(max_sum, fabsf(gsum));
        }
    }
    if constexpr (Guard) {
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
        if (threadIdx.x == 0) { guard_scale[t] = ldexpf(1.0F, k); }
        if (k > 0) {
            const float inv = ldexpf(1.0F, -k);
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
                out[std::int64_t(t) * hidden + i] =
                    __float2bfloat16(__bfloat162float(out[std::int64_t(t) * hidden + i]) * inv);
            }
        }
    }
}

// Multi-CTA stage-1: reduce split-k iHC partials -> pre/post AND compute partial sq(y) over H/8.
__global__ void __launch_bounds__(128)
ihc_splitk_reduce_sq_split_kernel(const float* __restrict__ h, const float* __restrict__ partials,
                                  const float* __restrict__ scale, const float* __restrict__ base,
                                  int tokens, int streams, int hidden, float mix_rms_eps,
                                  float hc_eps, float hc_mag, float* __restrict__ pre,
                                  float* __restrict__ post, float* __restrict__ sq_out) {
    const int sp = blockIdx.x;
    const int t  = blockIdx.y;
    if (t >= tokens) { return; }
    __shared__ float s_pre[8];
    if (threadIdx.x < 2 * streams) {
        const int m     = 2 * streams;
        const int slots = m + 1;
        float sq_sum    = 0.0F;
#pragma unroll
        for (int k = 0; k < kIhcSplitK; ++k) {
            sq_sum += partials[(std::int64_t(t) * slots + m) * kIhcSplitK + k];
        }
        const float inv_rms_m = rsqrtf(sq_sum / float(streams * hidden) + mix_rms_eps);
        const int r           = threadIdx.x;
        float dot             = 0.0F;
#pragma unroll
        for (int k = 0; k < kIhcSplitK; ++k) {
            dot += partials[(std::int64_t(t) * slots + r) * kIhcSplitK + k];
        }
        const float mv = dot * inv_rms_m;
        if (r < streams) {
            const float pv = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
            s_pre[r]       = pv;
            if (sp == 0) { pre[t * streams + r] = pv; }
        } else if (sp == 0) {
            const int s           = r - streams;
            post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
        }
    }
    __syncthreads();
    float pr[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) { pr[s] = (s < streams) ? s_pre[s] : 0.0F; }
    const int h4      = hidden >> 2;
    const int c0      = (h4 * sp) / kIhcNormSplit;
    const int c1      = (h4 * (sp + 1)) / kIhcNormSplit;
    const float4* ht4 = reinterpret_cast<const float4*>(h + std::int64_t(t) * streams * hidden);
    float sq = 0.0F;
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        float4 y = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int s = 0; s < streams; ++s) {
            const float4 hs = ht4[std::int64_t(s) * h4 + i];
            const float p   = pr[s];
            y.x = fmaf(p, hs.x, y.x);
            y.y = fmaf(p, hs.y, y.y);
            y.z = fmaf(p, hs.z, y.z);
            y.w = fmaf(p, hs.w, y.w);
        }
        sq += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    }
    __shared__ float smem[8];
    const float tot = block_sum(sq, smem);
    if (threadIdx.x == 0) { sq_out[t * kIhcNormSplit + sp] = tot; }
}

void ihc_mix_pre_norm(const IhcMixArgs& mix_args, const float* norm_w, float norm_eps,
                      __nv_bfloat16* out, float* out_f32, cudaStream_t stream,
                      float* guard_scale, void* q8_out, bool q8_transposed) {
    static const bool fuse = []() {
        const char* e = std::getenv("NINFER_HY4_FUSE_IHC");
        return !(e && e[0] == '0');
    }();
    const bool want_q8 =
        (q8_out != nullptr && guard_scale == nullptr && mix_args.tokens <= kIhcMaxSplitTokens &&
         mix_args.streams <= 4 && (mix_args.hidden % (kIhcNormSplit * 32)) == 0 &&
         (!q8_transposed || (mix_args.hidden & 127) == 0));
    if ((fuse || want_q8) && mix_args.tokens <= kIhcMaxSplitTokens && mix_args.streams <= 4 &&
        ((mix_args.streams * mix_args.hidden) & 3) == 0) {
        const int m = 2 * mix_args.streams;
        const int k = mix_args.streams * mix_args.hidden;
        dim3 grid(m, kIhcSplitK, (mix_args.tokens + kGemvRows - 1) / kGemvRows);
        ihc_mix_splitk_kernel<<<grid, 256, 0, stream>>>(m, mix_args.tokens, k, mix_args.fn,
                                                        mix_args.h, mix_args.scratch);
        NINFER_CUDA_CHECK(cudaGetLastError());
        if (guard_scale != nullptr) {
            ihc_splitk_reduce_pre_norm_kernel<true><<<mix_args.tokens, 256, 0, stream>>>(
                mix_args.h, mix_args.scratch, mix_args.scale, mix_args.base, norm_w,
                mix_args.tokens, mix_args.streams, mix_args.hidden, mix_args.rms_eps,
                mix_args.hc_eps, mix_args.hc_mag, norm_eps, mix_args.pre, mix_args.post, out,
                out_f32, guard_scale);
        } else if (mix_args.tokens <= kIhcMaxSplitTokens && (mix_args.hidden & 3) == 0) {
            float* sq_buf = mix_args.scratch +
                            std::size_t(mix_args.tokens) * std::size_t(m + 1) * kIhcSplitK;
            dim3 ngrid(kIhcNormSplit, mix_args.tokens);
            ihc_splitk_reduce_sq_split_kernel<<<ngrid, 128, 0, stream>>>(
                mix_args.h, mix_args.scratch, mix_args.scale, mix_args.base, mix_args.tokens,
                mix_args.streams, mix_args.hidden, mix_args.rms_eps, mix_args.hc_eps,
                mix_args.hc_mag, mix_args.pre, mix_args.post, sq_buf);
            if (want_q8) {
                auto* base = static_cast<std::byte*>(q8_out);
                auto* qs   = reinterpret_cast<std::int8_t*>(base);
                auto* ds   = reinterpret_cast<half2*>(
                    base + ops::gguf::vector_activation_scales_offset(mix_args.hidden,
                                                                      mix_args.tokens));
                ihc_pre_norm_apply_split_q8_1_kernel<<<ngrid, 256, 0, stream>>>(
                    mix_args.h, mix_args.pre, norm_w, sq_buf, mix_args.tokens, mix_args.streams,
                    mix_args.hidden, norm_eps, out, out_f32, qs, ds, q8_transposed);
            } else {
                ihc_pre_norm_apply_split_kernel<<<ngrid, 128, 0, stream>>>(
                    mix_args.h, mix_args.pre, norm_w, sq_buf, mix_args.tokens, mix_args.streams,
                    mix_args.hidden, norm_eps, out, out_f32);
            }
        } else {
            ihc_splitk_reduce_pre_norm_kernel<false><<<mix_args.tokens, 256, 0, stream>>>(
                mix_args.h, mix_args.scratch, mix_args.scale, mix_args.base, norm_w,
                mix_args.tokens, mix_args.streams, mix_args.hidden, mix_args.rms_eps,
                mix_args.hc_eps, mix_args.hc_mag, norm_eps, mix_args.pre, mix_args.post, out,
                out_f32, nullptr);
        }
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    ihc_mix_split(mix_args, stream);
    ihc_pre_norm(mix_args.h, mix_args.pre, norm_w, mix_args.tokens, mix_args.streams,
                 mix_args.hidden, norm_eps, out, out_f32, stream, guard_scale, mix_args.scratch,
                 q8_out, q8_transposed);
}

void ihc_pre_norm(const float* h, const float* pre, const float* w, int tokens, int streams,
                  int hidden, float rms_eps, __nv_bfloat16* out, float* out_f32,
                  cudaStream_t stream, float* guard_scale, float* scratch, void* q8_out,
                  bool q8_transposed) {
    const bool want_q8 =
        (q8_out != nullptr && guard_scale == nullptr && scratch != nullptr &&
         tokens <= kIhcMaxSplitTokens && streams <= 4 &&
         (hidden % (kIhcNormSplit * 32)) == 0 && (!q8_transposed || (hidden & 127) == 0));
    if (guard_scale != nullptr) {
        ihc_pre_norm_kernel<true><<<tokens, 256, 0, stream>>>(
            h, pre, w, tokens, streams, hidden, rms_eps, out, out_f32, guard_scale);
    } else if (scratch != nullptr && tokens <= kIhcMaxSplitTokens && streams <= 4 &&
               (hidden & 3) == 0) {
        dim3 ngrid(kIhcNormSplit, tokens);
        ihc_pre_norm_sq_split_kernel<<<ngrid, 128, 0, stream>>>(h, pre, tokens, streams, hidden,
                                                                scratch);
        if (want_q8) {
            auto* base = static_cast<std::byte*>(q8_out);
            auto* qs   = reinterpret_cast<std::int8_t*>(base);
            auto* ds   = reinterpret_cast<half2*>(
                base + ops::gguf::vector_activation_scales_offset(hidden, tokens));
            ihc_pre_norm_apply_split_q8_1_kernel<<<ngrid, 256, 0, stream>>>(
                h, pre, w, scratch, tokens, streams, hidden, rms_eps, out, out_f32, qs, ds,
                q8_transposed);
        } else {
            ihc_pre_norm_apply_split_kernel<<<ngrid, 128, 0, stream>>>(
                h, pre, w, scratch, tokens, streams, hidden, rms_eps, out, out_f32);
        }
    } else {
        ihc_pre_norm_kernel<false><<<tokens, 256, 0, stream>>>(
            h, pre, w, tokens, streams, hidden, rms_eps, out, out_f32, nullptr);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}


void moe_post_ihc_fused(float* h, const float* a, const float* b, const float* norm_w,
                        const float* post, int tokens, int streams, int hidden, float eps,
                        cudaStream_t stream, float* scratch) {
    if (tokens <= 0) { return; }
    if (scratch != nullptr && tokens <= 16 && streams <= 8 && (hidden & 3) == 0) {
        dim3 ngrid(kIhcNormSplit, tokens);
        moe_post_sq_split_kernel<<<ngrid, 128, 0, stream>>>(a, b, tokens, hidden, scratch);
        moe_post_apply_split_kernel<<<ngrid, 128, 0, stream>>>(h, a, b, norm_w, post, scratch,
                                                               tokens, streams, hidden, eps);
    } else {
        moe_post_ihc_fused_kernel<<<tokens, 256, 0, stream>>>(h, a, b, norm_w, post, tokens,
                                                              streams, hidden, eps);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void ihc_post(float* h, const float* y, const float* post, int tokens, int streams, int hidden,
              cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * hidden;
    ihc_post_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(h, y, post, tokens, streams,
                                                                  hidden);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream) {
    rms_rows_kernel<<<tokens, 256, 0, stream>>>(x, x_stride, n, tokens, w, eps, out, out_f32);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rms_rows_q8_1(const float* x, std::int64_t x_stride, int n, int tokens, const float* w,
                   float eps, __nv_bfloat16* out, float* out_f32, void* q8_out, bool transposed,
                   cudaStream_t stream) {
    if (tokens <= 0 || n <= 0) { return; }
    auto* base = static_cast<std::byte*>(q8_out);
    auto* qs   = reinterpret_cast<std::int8_t*>(base);
    auto* ds   = reinterpret_cast<half2*>(
        base + ops::gguf::vector_activation_scales_offset(n, tokens));
    rms_rows_q8_1_kernel<<<tokens, 256, 0, stream>>>(x, x_stride, n, tokens, w, eps, out, out_f32,
                                                     qs, ds, transposed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rotate_heads_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                      const std::int32_t* positions, const float* freq, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(tokens) * heads * (rope_dim >> 1);
    rotate_heads_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        x, tokens, heads, dim, rope_dim, positions, freq);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, __nv_bfloat16* q_nope_bf16,
                    float* q_pe_out, cudaStream_t stream) {
    split_rotate_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q, tokens, heads, qk_nope, qk_rope, positions, freq, q_nope_bf16, q_pe_out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream) {
    pack_absorbed_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q_abs, q_pe, tokens, heads, kv_lora, qk_rope, out_q);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream) {
    mla_kv_post_kernel<<<args.tokens, 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_pool_update(const IndexerPoolArgs& args, cudaStream_t stream) {
    const std::size_t shmem = (std::size_t(args.index_dim) + 8) * sizeof(float);
    indexer_pool_complete_kernel<<<args.tokens, 128, shmem, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
    indexer_tail_store_kernel<<<args.tokens, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream) {
    if (args.width <= 0 || args.tokens <= 0) { return; }
    dim3 block(32, 4);
    dim3 grid((args.width + 3) / 4, args.tokens);
    indexer_scores_kernel<<<grid, block, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_select_pools(const float* scores, int width, int tokens, const std::int32_t* positions,
                          int kpool, int top_k, bool select_tail, std::int32_t* out_pos,
                          std::int32_t* out_count, cudaStream_t stream) {
    indexer_select_pools_kernel<<<tokens, 256, 0, stream>>>(
        scores, width, tokens, positions, kpool, top_k, select_tail, out_pos, out_count);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora, int splits) {
    return std::size_t(tokens) * heads * splits * (std::size_t(kv_lora) + 2);
}

namespace {

// Online softmax for dense/SWA Tensor-Core absorbed MLA prefill (in-place FP32 weights).
// Grid: TH = tb * heads blocks, Block: 128 threads.
__global__ void mla_dense_online_softmax_f32_kernel(
    float* __restrict__ scores_probs,
    float* __restrict__ m_buf, float* __restrict__ l_buf, float* __restrict__ alpha_buf,
    int TH, int heads, int p0, int k_start, int bk, int window_size, bool first_block) {
    const int th = blockIdx.x;
    if (th >= TH) { return; }
    const int tid  = threadIdx.x;
    const int t    = th / heads;
    const int pos  = p0 + t;
    const int lo   = (window_size > 0) ? max(0, pos - window_size + 1) : 0;
    const int j_lo = max(0, lo - k_start);
    const int j_hi = min(bk, pos - k_start + 1);

    float* row = scores_probs + std::int64_t(th) * bk;

    if (j_lo >= j_hi) {
        for (int j = tid; j < bk; j += blockDim.x) { row[j] = 0.0F; }
        if (tid == 0) {
            if (first_block) {
                m_buf[th] = -1e30F;
                l_buf[th] = 0.0F;
            }
            alpha_buf[th] = 1.0F;
        }
        return;
    }

    __shared__ float smem[8];
    float local_m = -1e30F;
    for (int j = j_lo + tid; j < j_hi; j += blockDim.x) {
        local_m = fmaxf(local_m, row[j]);
    }
    const float m_blk = block_max(local_m, smem);
    const float m_old = first_block ? -1e30F : m_buf[th];
    const float m_new = fmaxf(m_old, m_blk);
    const float alpha = first_block ? 0.0F : expf(m_old - m_new);

    float sum_w = 0.0F;
    for (int j = tid; j < bk; j += blockDim.x) {
        if (j >= j_lo && j < j_hi) {
            const float w = expf(row[j] - m_new);
            sum_w += w;
            row[j] = w;
        } else {
            row[j] = 0.0F;
        }
    }
    const float total_w = block_sum(sum_w, smem);
    if (tid == 0) {
        m_buf[th]     = m_new;
        l_buf[th]     = (first_block ? 0.0F : l_buf[th] * alpha) + total_w;
        alpha_buf[th] = first_block ? 1.0F : alpha;
    }
}

// Convert contiguous K_blk [bk][lat_dim] (__half) -> V_f32 [bk][kv_lora] (float).
__global__ void mla_cast_v_f32_kernel(const __half* __restrict__ k_blk,
                                      float* __restrict__ v_f32,
                                      int bk, int lat_dim, int kv_lora) {
    const int j = blockIdx.x;
    if (j >= bk) { return; }
    const __half* src = k_blk + std::int64_t(j) * lat_dim;
    float* dst        = v_f32 + std::int64_t(j) * kv_lora;
    for (int c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        dst[c] = __half2float(src[c]);
    }
}

// Per-row rescale of FP32 O_acc; skips rows with alpha == 1.0F in 1 load.
__global__ void mla_rescale_acc_kernel(float* __restrict__ acc,
                                       const float* __restrict__ alpha_buf,
                                       int TH, int kv_lora) {
    const int th = blockIdx.x;
    if (th >= TH) { return; }
    const float a = alpha_buf[th];
    if (a == 1.0F) { return; }
    float* row = acc + std::int64_t(th) * kv_lora;
    if ((kv_lora & 3) == 0) {
        float4* row4 = reinterpret_cast<float4*>(row);
        const int n4 = kv_lora >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = row4[i];
            v.x *= a;
            v.y *= a;
            v.z *= a;
            v.w *= a;
            row4[i] = v;
        }
    } else {
        for (int c = threadIdx.x; c < kv_lora; c += blockDim.x) { row[c] *= a; }
    }
}

// Final sink-aware normalization and FP32 -> BF16 cast (shared by dense & sparse TC paths).
__global__ void mla_finalize_bf16_kernel(const float* __restrict__ acc,
                                         const float* __restrict__ m_buf,
                                         const float* __restrict__ l_buf,
                                         const float* __restrict__ sinks,
                                         __nv_bfloat16* __restrict__ out,
                                         int TH, int heads, int kv_lora) {
    const int th = blockIdx.x;
    if (th >= TH) { return; }
    const int h       = th % heads;
    const float m_val = m_buf[th];
    const float l_val = l_buf[th];
    const float sink  = sinks[h];
    const float m_fin = fmaxf(m_val, sink);
    const float s_old = expf(m_val - m_fin);
    const float denom = l_val * s_old + expf(sink - m_fin);
    const float inv   = s_old / denom;
    const float* src  = acc + std::int64_t(th) * kv_lora;
    __nv_bfloat16* o  = out + std::int64_t(th) * kv_lora;
    for (int c = threadIdx.x; c < kv_lora; c += blockDim.x) {
        o[c] = __float2bfloat16(src[c] * inv);
    }
}

// Single-pass gather of sparse top_k KV rows into BOTH K_f16 [tb][top_k][lat_dim] (for FP16 TC Q@K^T)
// and V_f32 [tb][top_k][kv_lora] (for pure IEEE FP32 P@V).
// Grid: (top_k, tb), Block: 128 threads.
__global__ void mla_sparse_gather_kv_f16_f32_kernel(
    const __half* __restrict__ kc,
    const std::int32_t* __restrict__ vis_pos,
    const std::int32_t* __restrict__ vis_count,
    __half* __restrict__ k_dst_all,
    float* __restrict__ v_dst_all,
    int t0, int p0, int top_k, int lat_dim, int kv_lora) {
    const int j        = blockIdx.x;
    const int ti       = blockIdx.y;
    const int t        = t0 + ti;
    const int vc       = vis_count[t];
    const bool indexed = (vc > 0);
    const int vis_n    = indexed ? vc : (p0 + ti + 1);
    __half* k_dst      = k_dst_all + (std::int64_t(ti) * top_k + j) * lat_dim;
    float* v_dst       = v_dst_all + (std::int64_t(ti) * top_k + j) * kv_lora;

    if (j < vis_n) {
        const int kp      = indexed ? vis_pos[std::int64_t(t) * top_k + j] : j;
        const __half* src = kc + std::int64_t(kp) * lat_dim;
        for (int c = threadIdx.x; c < lat_dim; c += blockDim.x) {
            const __half h = src[c];
            k_dst[c]       = h;
            if (c < kv_lora) { v_dst[c] = __half2float(h); }
        }
    } else {
        for (int c = threadIdx.x; c < lat_dim; c += blockDim.x) {
            k_dst[c] = __float2half(0.0F);
            if (c < kv_lora) { v_dst[c] = 0.0F; }
        }
    }
}

// Single-pass exact in-place FP32 row softmax for sparse Tensor-Core MLA prefill.
// Grid: TH = tb * heads, Block: 256 threads.
__global__ void mla_sparse_softmax_f32_kernel(float* __restrict__ scores_probs,
                                              float* __restrict__ m_buf,
                                              float* __restrict__ l_buf,
                                              const std::int32_t* __restrict__ vis_count,
                                              int TH, int heads, int t0, int p0, int top_k) {
    const int th = blockIdx.x;
    if (th >= TH) { return; }
    const int tid   = threadIdx.x;
    const int ti    = th / heads;
    const int t     = t0 + ti;
    const int vc    = vis_count[t];
    const int vis_n = min(top_k, vc > 0 ? vc : (p0 + ti + 1));

    float* row = scores_probs + std::int64_t(th) * top_k;

    __shared__ float smem[8];
    float local_m = -1e30F;
    for (int j = tid; j < vis_n; j += blockDim.x) { local_m = fmaxf(local_m, row[j]); }
    const float m_val = block_max(local_m, smem);

    float sum_w = 0.0F;
    for (int j = tid; j < top_k; j += blockDim.x) {
        if (j < vis_n) {
            const float w = expf(row[j] - m_val);
            sum_w += w;
            row[j] = w;
        } else {
            row[j] = 0.0F;
        }
    }
    const float total_w = block_sum(sum_w, smem);
    if (tid == 0) {
        m_buf[th] = m_val;
        l_buf[th] = total_w;
    }
}

inline std::size_t tc_align256(std::size_t n) { return (n + 255ULL) & ~255ULL; }

bool mla_attention_tensorcore_prefill(const MlaAttentionArgs& a, cudaStream_t stream) {
    if (prefill_opt::mla_attention_prefill_v2(a, stream)) { return true; }
    static const bool tc_enabled = []() {
        const char* e = std::getenv("NINFER_HY4_MLA_TC");
        return !(e && e[0] == '0');
    }();
    if (!tc_enabled || a.splits != 1 || a.tokens < 16 || a.prefill_pos0 < 0 ||
        a.sequences != nullptr || a.prefill_scratch == nullptr ||
        a.prefill_scratch_bytes < (4ULL << 20)) {
        return false;
    }

    const int lat_dim   = a.kv_lora + a.qk_rope;
    const bool swa      = a.window_size > 0;
    const bool dense    = swa || a.top_k <= 0 || a.vis_pos == nullptr || a.vis_count == nullptr ||
                          (a.prefill_pos0 + a.tokens <= a.top_k);
    const __half* kc    = a.cache + std::int64_t(a.sequence) * a.cache_seq_stride;
    auto* base          = static_cast<std::uint8_t*>(a.prefill_scratch);
    const float alpha_s = a.scale;
    const float one_f   = 1.0F;
    const float zero_f  = 0.0F;

    if (dense) {
        auto need_dense = [&](int tb, int bk) -> std::size_t {
            const std::size_t th = std::size_t(tb) * a.heads;
            std::size_t off      = 0;
            off += tc_align256(th * a.kv_lora * sizeof(float));             // O_acc
            off += tc_align256(th * bk * sizeof(float));                    // S_f32 / P_f32 in-place
            off += tc_align256(std::size_t(bk) * a.kv_lora * sizeof(float));// V_f32
            off += tc_align256(th * sizeof(float)) * 3;                     // m, l, alpha
            return off;
        };
        int bk = 512;
        int tb = std::min(a.tokens, 128);
        while (tb >= 16 && need_dense(tb, bk) > a.prefill_scratch_bytes) { tb /= 2; }
        if (tb < 16 || need_dense(tb, bk) > a.prefill_scratch_bytes) {
            bk = 256;
            tb = std::min(a.tokens, 128);
            while (tb >= 16 && need_dense(tb, bk) > a.prefill_scratch_bytes) { tb /= 2; }
        }
        if (tb < 16 || need_dense(tb, bk) > a.prefill_scratch_bytes) { return false; }

        for (int t0 = 0; t0 < a.tokens; t0 += tb) {
            const int cur_tb = std::min(tb, a.tokens - t0);
            const int TH     = cur_tb * a.heads;
            const int p0     = a.prefill_pos0 + t0;
            const int kp_lo  = swa ? std::max(0, p0 - a.window_size + 1) : 0;
            const int kp_hi  = p0 + cur_tb - 1;

            std::size_t off = 0;
            auto* O_acc     = reinterpret_cast<float*>(base + off);
            off += tc_align256(std::size_t(TH) * a.kv_lora * sizeof(float));
            auto* SP_f32    = reinterpret_cast<float*>(base + off);
            off += tc_align256(std::size_t(TH) * bk * sizeof(float));
            auto* V_f32     = reinterpret_cast<float*>(base + off);
            off += tc_align256(std::size_t(bk) * a.kv_lora * sizeof(float));
            auto* m_buf     = reinterpret_cast<float*>(base + off);
            off += tc_align256(std::size_t(TH) * sizeof(float));
            auto* l_buf     = reinterpret_cast<float*>(base + off);
            off += tc_align256(std::size_t(TH) * sizeof(float));
            auto* alpha_buf = reinterpret_cast<float*>(base + off);

            const __half* q_sub = a.q + std::int64_t(t0) * a.heads * lat_dim;
            bool first_block    = true;
            for (int k_pos = kp_lo; k_pos <= kp_hi;) {
                int cur_bk          = std::min(bk, kp_hi - k_pos + 1);
                const __half* k_blk = nullptr;
                if (a.ring > 0) {
                    const int slot0 = k_pos % a.ring;
                    cur_bk          = std::min(cur_bk, a.ring - slot0);
                    k_blk           = kc + std::int64_t(slot0) * lat_dim;
                } else {
                    k_blk = kc + std::int64_t(k_pos) * lat_dim;
                }

                // GEMM 1: FP16 Tensor Core w/ FP32 accumulate (exact inputs Q, K are already __half)
                {
                    const ops::detail::CublasCall blas(stream);
                    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, cur_bk, TH, lat_dim,
                                     &alpha_s, k_blk, CUDA_R_16F, lat_dim, q_sub, CUDA_R_16F,
                                     lat_dim, &zero_f, SP_f32, CUDA_R_32F, cur_bk,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                        CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("hy4_flash: dense MLA TC QK cublasGemmEx failed");
                    }
                }
                // In-place exact FP32 online softmax
                mla_dense_online_softmax_f32_kernel<<<TH, 128, 0, stream>>>(
                    SP_f32, m_buf, l_buf, alpha_buf, TH, a.heads, p0, k_pos, cur_bk,
                    a.window_size, first_block);
                NINFER_CUDA_CHECK(cudaGetLastError());

                if (!first_block) {
                    mla_rescale_acc_kernel<<<TH, 128, 0, stream>>>(O_acc, alpha_buf, TH, a.kv_lora);
                    NINFER_CUDA_CHECK(cudaGetLastError());
                }
                // Cast cur_bk x kv_lora V slice to FP32 and run exact IEEE FP32 SGEMM
                mla_cast_v_f32_kernel<<<cur_bk, 128, 0, stream>>>(k_blk, V_f32, cur_bk, lat_dim,
                                                                  a.kv_lora);
                NINFER_CUDA_CHECK(cudaGetLastError());
                {
                    const ops::detail::CublasCall blas(stream);
                    const float beta = first_block ? 0.0F : 1.0F;
                    if (cublasSgemm(blas.handle(), CUBLAS_OP_N, CUBLAS_OP_N, a.kv_lora, TH, cur_bk,
                                    &one_f, V_f32, a.kv_lora, SP_f32, cur_bk, &beta, O_acc,
                                    a.kv_lora) != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("hy4_flash: dense MLA TC PV cublasSgemm failed");
                    }
                }
                first_block = false;
                k_pos += cur_bk;
            }
            mla_finalize_bf16_kernel<<<TH, 128, 0, stream>>>(
                O_acc, m_buf, l_buf, a.sinks, a.out + std::int64_t(t0) * a.heads * a.kv_lora, TH,
                a.heads, a.kv_lora);
            NINFER_CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }

    // Sparse indexed path: gather K_f16 + V_f32 per token, FP16 TC Q@K^T + exact FP32 softmax + FP32 P@V.
    auto need_sparse = [&](int tb) -> std::size_t {
        const std::size_t th = std::size_t(tb) * a.heads;
        std::size_t off      = 0;
        off += tc_align256(std::size_t(tb) * a.top_k * lat_dim * sizeof(__half)); // K_f16
        off += tc_align256(std::size_t(tb) * a.top_k * a.kv_lora * sizeof(float));// V_f32
        off += tc_align256(th * a.top_k * sizeof(float));                         // SP_f32
        off += tc_align256(th * a.kv_lora * sizeof(float));                       // O_f32
        off += tc_align256(th * sizeof(float)) * 2;                               // m, l
        return off;
    };
    int tb = std::min(a.tokens, 16);
    while (tb >= 1 && need_sparse(tb) > a.prefill_scratch_bytes) { --tb; }
    if (tb < 1) { return false; }

    for (int t0 = 0; t0 < a.tokens; t0 += tb) {
        const int cur_tb = std::min(tb, a.tokens - t0);
        const int TH     = cur_tb * a.heads;
        const int p0     = a.prefill_pos0 + t0;

        std::size_t off = 0;
        auto* K_f16     = reinterpret_cast<__half*>(base + off);
        off += tc_align256(std::size_t(cur_tb) * a.top_k * lat_dim * sizeof(__half));
        auto* V_f32     = reinterpret_cast<float*>(base + off);
        off += tc_align256(std::size_t(cur_tb) * a.top_k * a.kv_lora * sizeof(float));
        auto* SP_f32    = reinterpret_cast<float*>(base + off);
        off += tc_align256(std::size_t(TH) * a.top_k * sizeof(float));
        auto* O_f32     = reinterpret_cast<float*>(base + off);
        off += tc_align256(std::size_t(TH) * a.kv_lora * sizeof(float));
        auto* m_buf     = reinterpret_cast<float*>(base + off);
        off += tc_align256(std::size_t(TH) * sizeof(float));
        auto* l_buf     = reinterpret_cast<float*>(base + off);

        const __half* q_sub = a.q + std::int64_t(t0) * a.heads * lat_dim;

        mla_sparse_gather_kv_f16_f32_kernel<<<dim3(a.top_k, cur_tb), 128, 0, stream>>>(
            kc, a.vis_pos, a.vis_count, K_f16, V_f32, t0, p0, a.top_k, lat_dim, a.kv_lora);
        NINFER_CUDA_CHECK(cudaGetLastError());

        {
            const ops::detail::CublasCall blas(stream);
            if (cublasGemmStridedBatchedEx(
                    blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, a.top_k, a.heads, lat_dim, &alpha_s,
                    K_f16, CUDA_R_16F, lat_dim, std::int64_t(a.top_k) * lat_dim, q_sub,
                    CUDA_R_16F, lat_dim, std::int64_t(a.heads) * lat_dim, &zero_f, SP_f32,
                    CUDA_R_32F, a.top_k, std::int64_t(a.heads) * a.top_k, cur_tb,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hy4_flash: sparse MLA TC QK batched GEMM failed");
            }
        }
        mla_sparse_softmax_f32_kernel<<<TH, 256, 0, stream>>>(
            SP_f32, m_buf, l_buf, a.vis_count, TH, a.heads, t0, p0, a.top_k);
        NINFER_CUDA_CHECK(cudaGetLastError());

        {
            const ops::detail::CublasCall blas(stream);
            if (cublasSgemmStridedBatched(
                    blas.handle(), CUBLAS_OP_N, CUBLAS_OP_N, a.kv_lora, a.heads, a.top_k, &one_f,
                    V_f32, a.kv_lora, std::int64_t(a.top_k) * a.kv_lora, SP_f32, a.top_k,
                    std::int64_t(a.heads) * a.top_k, &zero_f, O_f32, a.kv_lora,
                    std::int64_t(a.heads) * a.kv_lora, cur_tb) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hy4_flash: sparse MLA TC PV batched SGEMM failed");
            }
        }
        mla_finalize_bf16_kernel<<<TH, 128, 0, stream>>>(
            O_f32, m_buf, l_buf, a.sinks, a.out + std::int64_t(t0) * a.heads * a.kv_lora, TH,
            a.heads, a.kv_lora);
        NINFER_CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

} // namespace

void prepare_decode_mla_mma() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("NINFER_HY4_DECODE_MLA_MMA");
        return !(e && e[0] == '0');
    }();
    if (!enabled) { return; }
    (void)mma_decode::mma_smem_ready(mma_decode::smem_cache_g1(),
                                     mma_decode::attend_mma_split_kernel<1>,
                                     mma_decode::mma_decode_smem<1>());
    (void)mma_decode::mma_smem_ready(mma_decode::smem_cache_g2(),
                                     mma_decode::attend_mma_split_kernel<2>,
                                     mma_decode::mma_decode_smem<2>());
    (void)mma_decode::mma_smem_ready(mma_decode::smem_cache_dfly(),
                                     mma_decode::attend_dfly21_mma_kernel,
                                     mma_decode::dfly21_mma_smem());
}

void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream) {
    if (mla_attention_tensorcore_prefill(args, stream)) {
        // Position 0 (BOS/sink) is attended by every subsequent position across 41 MoE layers;
        // match the exact scalar reduction on pos 0 (~2 us) to eliminate BOS rounding bias.
        if (args.prefill_pos0 == 0 && args.tokens >= 1) {
            MlaAttentionArgs bos = args;
            bos.tokens = 1;
            bos.splits = 1;
            mla_attention_split_kernel<<<dim3(bos.heads, 1), 128, 0, stream>>>(bos);
            NINFER_CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    int mma_splits = 0;
    if (mma_decode::mla_attention_decode_mma(args, &mma_splits, stream)) {
        NINFER_CUDA_CHECK(cudaGetLastError());
        MlaAttentionArgs red = args;
        red.splits           = mma_splits;
        const int th         = red.tokens * red.heads;
        mma_decode::mla_attention_reduce_mma_kernel<<<th, 256, 0, stream>>>(red);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int th = args.tokens * args.heads;
    dim3 grid(th, args.splits);
    mla_attention_split_kernel<<<grid, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
    if (args.splits > 1) {
        mla_attention_reduce_kernel<<<th, 256, 0, stream>>>(args);
        NINFER_CUDA_CHECK(cudaGetLastError());
    }
}

void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    mla_gate_mul_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(attn, gate, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void mla_gate_mul_q8_1(const float* attn, const float* gate, int tokens, int width, void* q8_out,
                       bool transposed, cudaStream_t stream) {
    if (tokens <= 0 || width <= 0) { return; }
    const auto sink = ops::gguf::make_q8_sink(q8_out, width, tokens, transposed);
    dim3 grid((width + 255) / 256, tokens);
    mla_gate_mul_q8_1_kernel<<<grid, 256, 0, stream>>>(attn, gate, tokens, width, sink.qs, sink.ds,
                                                       transposed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void engram_decode_norm(QType format, const std::uint8_t* raw_rows, int row_bytes, int tokens,
                        int n_cols, int head_dim, const float* lookup_norm,
                        const std::uint8_t* valid, __nv_bfloat16* out, cudaStream_t stream) {
    const std::size_t shmem = (std::size_t(head_dim) + 8) * sizeof(float);
    engram_decode_norm_kernel<<<tokens * n_cols, 128, shmem, stream>>>(
        format, raw_rows, row_bytes, tokens, n_cols, head_dim, lookup_norm, valid, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void engram_apply(const EngramApplyArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.streams <= 0) { return; }
    engram_apply_kernel<<<dim3(args.streams, args.tokens), 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held) {
    if (tokens <= 0) { return; }
    static const bool serial = [] {
        const char* e = std::getenv("NINFER_HY4_T5_ROUTER");
        return e && e[0] == '0';
    }();
    if (serial || experts > kMaxRoutedExperts || top_k > kMaxExpertsPerToken || top_k > experts) {
        route_sigmoid_bias_serial(logits, bias, tokens, experts, top_k, scale, ids, weights, stream,
                                  held);
        return;
    }
    const int threads       = (experts + 31) / 32 * 32;
    const std::size_t shmem = std::size_t(threads / 32 + 1) * top_k * 2 * sizeof(float);
    route_sigmoid_bias_kernel<<<tokens, threads, shmem, stream>>>(logits, bias, tokens, experts,
                                                                  top_k, scale, ids, weights, held);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

// Fused FP32 router GEMV + sigmoid + bias top-k selection in a single launch (zero sync,
// CUDA-graph safe, 100% bit-exact to gemv_f32_kernel + route_sigmoid_bias_kernel).
// All m blocks compute their exact row logits with identical float4 accumulation + block_sum
// order; the winning last block resets *done_counter=0 and executes the exact warp_route_rank +
// candidate_route_rank epilogue over all n tokens using L2-coherent loads (__ldcg).
__global__ void gemv_f32_fused_route_kernel(int m, int n, int k, const float* __restrict__ w,
                                            const float* __restrict__ x,
                                            float* __restrict__ logits,
                                            const float* __restrict__ bias, int top_k, float scale,
                                            std::int32_t* __restrict__ ids,
                                            float* __restrict__ weights,
                                            unsigned int* __restrict__ done_counter,
                                            ExpertRouteBias held) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= m) { return; }
    const float* wr = w + std::int64_t(row) * k;
    float acc[kGemvRows];
    for (int t = 0; t < n; ++t) { acc[t] = 0.0F; }
    const int k4      = k >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    for (int i = tid; i < k4; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < n; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int i = (k4 << 2) + tid; i < k; i += blockDim.x) {
        const float wv = wr[i];
        for (int t = 0; t < n; ++t) { acc[t] += wv * x[std::int64_t(t) * k + i]; }
    }
    __shared__ float smem_sum[8];
    for (int t = 0; t < n; ++t) {
        const float s = block_sum(acc[t], smem_sum);
        if (tid == 0) { logits[std::int64_t(t) * m + row] = s; }
    }

    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(done_counter, 1u);
        const int last          = (prev + 1u == static_cast<unsigned int>(m));
        if (last) {
            *done_counter = 0u;
            __threadfence();
        }
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) { return; }

    extern __shared__ float s_values[];
    const int ngroup     = (m + 255) >> 8;
    const int nwarps_tot = (m + 31) >> 5;
    const int candidates = nwarps_tot * top_k;
    int* s_ids           = reinterpret_cast<int*>(s_values + candidates);
    float* s_scores      = s_values + 2 * candidates;
    int* s_chosen        = reinterpret_cast<int*>(s_scores + top_k);
    const int warp       = tid >> 5;

    for (int t = 0; t < n; ++t) {
        float my_score[4];
        float my_value[4];
        int my_place[4];
        for (int g = 0; g < ngroup; ++g) {
            const int e     = (g << 8) + tid;
            const bool real = e < m;
            const float sc  = real ? sigmoid_f(__ldcg(logits + std::int64_t(t) * m + e)) : 0.0F;
            const float val = real ? ops::route_order(sc + (bias != nullptr ? bias[e] : 0.0F) +
                                                      expert_route_bonus(held, e))
                                   : -INFINITY;
            const int place = ops::warp_route_rank(val);
            my_score[g]     = sc;
            my_value[g]     = val;
            my_place[g]     = place;
            const int gw    = (g << 3) + warp;
            if (gw < nwarps_tot && place < top_k) {
                s_values[gw * top_k + place] = val;
                s_ids[gw * top_k + place]    = e;
            }
        }
        __syncthreads();
        for (int g = 0; g < ngroup; ++g) {
            const int e     = (g << 8) + tid;
            const bool real = e < m;
            if (real && my_place[g] < top_k) {
                const int rank =
                    ops::candidate_route_rank(s_values, s_ids, candidates, my_value[g], e);
                if (rank < top_k) {
                    s_scores[rank] = my_score[g];
                    s_chosen[rank] = e;
                }
            }
        }
        __syncthreads();
        if (tid < top_k) {
            float sum = 0.0F;
            for (int j = 0; j < top_k; ++j) { sum += s_scores[j]; }
            ids[t * top_k + tid]     = s_chosen[tid];
            weights[t * top_k + tid] = s_scores[tid] * (scale / fmaxf(sum, 1e-20F));
        }
        __syncthreads();
    }
}

// Fast fused 1-warp-per-row float4 FP32 router GEMV + exact sigmoid+bias top-k selection.
// 8 warps/block (256 threads/block -> 64 blocks for m=512 instead of 512), zero GEMV __syncthreads,
// exact 1.0F / (1.0F + expf(-x)) sigmoid_f, and exact warp_route_rank/candidate_route_rank
// epilogue on the winning last block. Supports n = 1..24 in chunks of 8 tokens (single pass for T<=8).
template <int kMaxTc>
__global__ void __launch_bounds__(256) gemv_f32_warp_route_kernel(
    int m, int n, int k, const float* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ logits, const float* __restrict__ bias, int top_k, float scale,
    std::int32_t* __restrict__ ids, float* __restrict__ weights,
    unsigned int* __restrict__ done_counter, ExpertRouteBias held) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = int(blockIdx.x) * 8 + warp;
    if (row < m) {
        const int k4      = k >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(w + std::int64_t(row) * k);
        for (int t0 = 0; t0 < n; t0 += kMaxTc) {
            const int tc = min(kMaxTc, n - t0);
            float acc[kMaxTc];
#pragma unroll
            for (int lt = 0; lt < kMaxTc; ++lt) { acc[lt] = 0.0F; }
            for (int i = lane; i < k4; i += 32) {
                const float4 wv = __ldg(wr4 + i);
#pragma unroll
                for (int lt = 0; lt < kMaxTc; ++lt) {
                    if (lt < tc) {
                        const float4 xv = __ldg(
                            reinterpret_cast<const float4*>(x + std::int64_t(t0 + lt) * k) + i);
                        acc[lt] = fmaf(wv.x, xv.x, acc[lt]);
                        acc[lt] = fmaf(wv.y, xv.y, acc[lt]);
                        acc[lt] = fmaf(wv.z, xv.z, acc[lt]);
                        acc[lt] = fmaf(wv.w, xv.w, acc[lt]);
                    }
                }
            }
#pragma unroll
            for (int lt = 0; lt < kMaxTc; ++lt) {
                if (lt < tc) {
                    const float s = warp_sum(acc[lt]);
                    if (lane == 0) { logits[std::int64_t(t0 + lt) * m + row] = s; }
                }
            }
        }
    }
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(done_counter, 1u);
        const int last          = (prev + 1u == gridDim.x);
        if (last) {
            *done_counter = 0u;
            __threadfence();
        }
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) { return; }

    extern __shared__ float s_values[];
    const int ngroup     = (m + 255) >> 8;
    const int nwarps_tot = (m + 31) >> 5;
    const int candidates = nwarps_tot * top_k;
    int* s_ids           = reinterpret_cast<int*>(s_values + candidates);
    float* s_scores      = s_values + 2 * candidates;
    int* s_chosen        = reinterpret_cast<int*>(s_scores + top_k);

    for (int t = 0; t < n; ++t) {
        float my_score[4];
        float my_value[4];
        int my_place[4];
        for (int g = 0; g < ngroup; ++g) {
            const int e     = (g << 8) + tid;
            const bool real = e < m;
            const float sc  = real ? sigmoid_f(__ldcg(logits + std::int64_t(t) * m + e)) : 0.0F;
            const float val = real ? ops::route_order(sc + (bias != nullptr ? bias[e] : 0.0F) +
                                                      expert_route_bonus(held, e))
                                   : -INFINITY;
            const int place = ops::warp_route_rank(val);
            my_score[g]     = sc;
            my_value[g]     = val;
            my_place[g]     = place;
            const int gw    = (g << 3) + warp;
            if (gw < nwarps_tot && place < top_k) {
                s_values[gw * top_k + place] = val;
                s_ids[gw * top_k + place]    = e;
            }
        }
        __syncthreads();
        for (int g = 0; g < ngroup; ++g) {
            const int e     = (g << 8) + tid;
            const bool real = e < m;
            if (real && my_place[g] < top_k) {
                const int rank =
                    ops::candidate_route_rank(s_values, s_ids, candidates, my_value[g], e);
                if (rank < top_k) {
                    s_scores[rank] = my_score[g];
                    s_chosen[rank] = e;
                }
            }
        }
        __syncthreads();
        if (tid < top_k) {
            float sum = 0.0F;
            for (int j = 0; j < top_k; ++j) { sum += s_scores[j]; }
            ids[t * top_k + tid]     = s_chosen[tid];
            weights[t * top_k + tid] = s_scores[tid] * (scale / fmaxf(sum, 1e-20F));
        }
        __syncthreads();
    }
}

void gemv_f32_route(int m, int n, int k, const float* w, const float* x, float* logits,
                    const float* bias, int top_k, float scale, std::int32_t* ids, float* weights,
                    unsigned int* done_counter, cudaStream_t stream,
                    const ExpertRouteBias& held) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    static const bool serial = [] {
        const char* e = std::getenv("NINFER_HY4_T5_ROUTER");
        return e && e[0] == '0';
    }();
    if (serial || done_counter == nullptr || n > 24 || m > kMaxRoutedExperts ||
        top_k > kMaxExpertsPerToken || top_k > m) {
        gemm_f32(m, n, k, w, x, logits, stream);
        route_sigmoid_bias(logits, bias, n, m, top_k, scale, ids, weights, stream, held);
        return;
    }
    const int nwarps_tot    = (m + 31) >> 5;
    const int candidates    = nwarps_tot * top_k;
    const std::size_t shmem = std::size_t(candidates + top_k) * 2 * sizeof(float);
    if ((k & 3) == 0) {
        const int blocks = (m + 7) >> 3;
        if (n <= 4) {
            gemv_f32_warp_route_kernel<4><<<blocks, 256, shmem, stream>>>(
                m, n, k, w, x, logits, bias, top_k, scale, ids, weights, done_counter, held);
        } else {
            gemv_f32_warp_route_kernel<8><<<blocks, 256, shmem, stream>>>(
                m, n, k, w, x, logits, bias, top_k, scale, ids, weights, done_counter, held);
        }
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (n > kGemvRows) {
        gemm_f32(m, n, k, w, x, logits, stream);
        route_sigmoid_bias(logits, bias, n, m, top_k, scale, ids, weights, stream, held);
        return;
    }
    gemv_f32_fused_route_kernel<<<m, 256, shmem, stream>>>(
        m, n, k, w, x, logits, bias, top_k, scale, ids, weights, done_counter, held);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void route_sigmoid_bias_serial(const float* logits, const float* bias, int tokens, int experts,
                               int top_k, float scale, std::int32_t* ids, float* weights,
                               cudaStream_t stream, const ExpertRouteBias& held) {
    const std::size_t shmem = std::size_t(experts) * 2 * sizeof(float);
    route_sigmoid_bias_serial_kernel<<<tokens, 256, shmem, stream>>>(
        logits, bias, tokens, experts, top_k, scale, ids, weights, held);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream) {
    const std::int64_t total = std::int64_t(rows) * width;
    swiglu_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(gate, up, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void swiglu_q8_1(const float* gate, const float* up, int rows, int width, void* q8_out,
                 bool transposed, cudaStream_t stream) {
    if (rows <= 0 || width <= 0) { return; }
    const auto sink = ops::gguf::make_q8_sink(q8_out, width, rows, transposed);
    dim3 grid((width + 255) / 256, rows);
    swiglu_q8_1_kernel<<<grid, 256, 0, stream>>>(gate, up, rows, width, sink.qs, sink.ds,
                                                 transposed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void clamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                    const float* scale, int per_token, __nv_bfloat16* out, std::int64_t out_stride,
                    cudaStream_t stream, int census_layer, int census_tokens) {
    dim3 block(256);
    dim3 grid((width + 255) / 256, rows);
    clamped_swiglu_kernel<<<grid, block, 0, stream>>>(
        x, x_stride, rows, width, limit, scale, per_token, out, out_stride);
    NINFER_CUDA_CHECK(cudaGetLastError());
    if (zero_census_enabled()) {
        launch_zero_census_bf16(out, rows, width, out_stride, per_token, census_layer,
                                census_tokens, stream);
    }
}

void clamped_swiglu_q8_1(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                         const float* scale, int per_token, void* q8_out, bool transposed,
                         cudaStream_t stream, int census_layer, int census_tokens) {
    if (rows <= 0 || width <= 0) { return; }
    const auto sink = ops::gguf::make_q8_sink(q8_out, width, rows, transposed);
    dim3 grid((width + 255) / 256, rows);
    clamped_swiglu_q8_1_kernel<<<grid, 256, 0, stream>>>(
        x, x_stride, rows, width, limit, scale, per_token, sink.qs, sink.ds, transposed);
    NINFER_CUDA_CHECK(cudaGetLastError());
    if (zero_census_enabled()) {
        launch_zero_census_q8(x, x_stride, rows, width, limit, scale, per_token, sink.qs, sink.ds,
                              transposed, census_layer, census_tokens, stream);
    }
}

void prefetch_l2_ranges(const L2PrefetchArgs& args, cudaStream_t stream) {
    if (args.count <= 0) { return; }
    prefetch_l2_ranges_kernel<<<8, 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

struct ClampedMiddle {
    const float* __restrict__ x;
    int width;
    float limit;
    const float* __restrict__ scale;
    int per_token;

    __device__ __forceinline__ float4 operator()(int pair, int i0) const {
        const float sc   = scale != nullptr ? scale[pair / per_token] : 1.0F;
        const float* p   = x + std::int64_t(pair) * (2 * width);
        const float4 g4  = *reinterpret_cast<const float4*>(p + i0);
        const float4 u4  = *reinterpret_cast<const float4*>(p + width + i0);
        const auto one   = [this, sc](float a, float b) {
            const float g = fminf(a * sc, limit);
            const float u = fminf(fmaxf(b * sc, -limit), limit);
            return __bfloat162float(__float2bfloat16(ops::portable_silu(g) * u));
        };
        return make_float4(one(g4.x, u4.x), one(g4.y, u4.y), one(g4.z, u4.z), one(g4.w, u4.w));
    }
};

void clamped_swiglu_matrix(const float* x, int pairs, int width, float limit, const float* scale,
                           int per_token, const ops::gguf::MoeMatrixActivation& plan,
                           const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream,
                           int census_layer, int census_tokens) {
    const ClampedMiddle middle{x, width, limit, scale, std::max(per_token, 1)};
    ops::gguf::quantize_moe_glu_activation(plan, routing, pairs, middle, out, stream);
    if (zero_census_enabled()) {
        launch_zero_census_matrix(middle, plan, routing, pairs, out, per_token, census_layer,
                                  census_tokens, stream);
    }
}

void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream,
                         __nv_bfloat16* out_bf16) {
    const std::int64_t total = std::int64_t(tokens) * width;
    moe_combine_replace_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        y, tokens, width, rows, weights, top_k, fixed, out_bf16);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void moe_combine_replace_q8_1(float* y, int tokens, int width, const float* rows,
                              const float* weights, int top_k, const unsigned long long* fixed,
                              void* q8_out, bool transposed, cudaStream_t stream,
                              __nv_bfloat16* out_bf16) {
    if (tokens <= 0 || width <= 0) { return; }
    auto* base = static_cast<std::byte*>(q8_out);
    auto* qs   = reinterpret_cast<std::int8_t*>(base);
    auto* ds   = reinterpret_cast<half2*>(
        base + ops::gguf::vector_activation_scales_offset(width, tokens));
    dim3 grid((width + 255) / 256, tokens);
    moe_combine_replace_q8_1_kernel<<<grid, 256, 0, stream>>>(
        y, tokens, width, rows, weights, top_k, fixed, qs, ds, transposed, out_bf16);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

__global__ void moe_weighted_rows_add_kernel(const float* __restrict__ rows,
                                             const std::int32_t* __restrict__ ids,
                                             const float* __restrict__ weights, int per_token,
                                             int row_values, unsigned long long* __restrict__ fixed) {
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

void moe_weighted_rows_add(const float* rows, const std::int32_t* ids, const float* weights,
                           int tokens, int per_token, int row_values, unsigned long long* fixed,
                           cudaStream_t stream) {
    if (tokens <= 0 || per_token <= 0 || row_values <= 0) { return; }
    moe_weighted_rows_add_kernel<<<tokens, 256, 0, stream>>>(rows, ids, weights, per_token,
                                                             row_values, fixed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

__global__ void gather_compact_pairs_kernel(const std::int32_t* __restrict__ all_ids,
                                            const float* __restrict__ all_wt,
                                            const __nv_bfloat16* __restrict__ all_x,
                                            const float* __restrict__ all_guard,
                                            const std::int32_t* __restrict__ comp_pairs,
                                            int top_k, int lat,
                                            std::int32_t* __restrict__ comp_ids,
                                            float* __restrict__ comp_wt,
                                            __nv_bfloat16* __restrict__ comp_x,
                                            float* __restrict__ comp_guard,
                                            std::int32_t* __restrict__ comp_tok) {
    const int j   = blockIdx.x;
    const int p   = comp_pairs[j];
    const int tok = p / top_k;
    if (threadIdx.x == 0) {
        comp_ids[j] = all_ids[p];
        comp_wt[j]  = all_wt[p];
        comp_tok[j] = tok;
        if (comp_guard != nullptr) {
            comp_guard[j] = all_guard != nullptr ? all_guard[tok] : 1.0F;
        }
    }
    const auto* src = reinterpret_cast<const std::uint32_t*>(all_x + std::int64_t(tok) * lat);
    auto* dst       = reinterpret_cast<std::uint32_t*>(comp_x + std::int64_t(j) * lat);
    const int pairs2 = lat >> 1;
    for (int i = threadIdx.x; i < pairs2; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void gather_compact_pairs(const std::int32_t* all_ids, const float* all_wt,
                          const __nv_bfloat16* all_x, const float* all_guard,
                          const std::int32_t* comp_pairs, int num_pairs, int top_k, int lat,
                          std::int32_t* comp_ids, float* comp_wt, __nv_bfloat16* comp_x,
                          float* comp_guard, std::int32_t* comp_tok, cudaStream_t stream) {
    if (num_pairs <= 0) { return; }
    gather_compact_pairs_kernel<<<num_pairs, 256, 0, stream>>>(
        all_ids, all_wt, all_x, all_guard, comp_pairs, top_k, lat,
        comp_ids, comp_wt, comp_x, comp_guard, comp_tok);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

__global__ void scatter_weighted_rows_add_kernel(const float* __restrict__ rows,
                                                 const std::int32_t* __restrict__ comp_tok,
                                                 const float* __restrict__ comp_wt,
                                                 int row_values,
                                                 unsigned long long* __restrict__ fixed) {
    const int j = blockIdx.x;
    const std::int64_t tok = comp_tok[j];
    const float w = comp_wt[j];
    const float* src = rows + std::int64_t(j) * row_values;
    unsigned long long* dst = fixed + tok * row_values;
    for (int r = threadIdx.x; r < row_values; r += blockDim.x) {
        atomicAdd(dst + r, static_cast<unsigned long long>(ops::fixed_product(src[r], w)));
    }
}

void scatter_weighted_rows_add(const float* rows, const std::int32_t* comp_tok,
                               const float* comp_wt, int num_pairs, int row_values,
                               unsigned long long* fixed, cudaStream_t stream) {
    if (num_pairs <= 0 || row_values <= 0) { return; }
    scatter_weighted_rows_add_kernel<<<num_pairs, 256, 0, stream>>>(
        rows, comp_tok, comp_wt, row_values, fixed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream) {
    add_fixed_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        sums, static_cast<const unsigned long long*>(products), flag, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream) {
    add_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream) {
    guard_columns_kernel<<<columns, 256, 0, stream>>>(x, rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16_guard(const float* in, __nv_bfloat16* out, int rows, int columns, float* scale,
                       cudaStream_t stream) {
    if ((rows & 31) != 0) {
        f32_to_bf16(in, out, std::int64_t(columns) * rows, stream);
        guard_columns(out, rows, columns, scale, stream);
        return;
    }
    f32_to_bf16_guard_kernel<<<columns, 256, 0, stream>>>(in, out, rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((out_rows + 255) / 256, columns);
    unscale_columns_kernel<<<grid, block, 0, stream>>>(out, out_stride, out_rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(in, out, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}


// ---- DFly2.1 native speculative drafter kernels ----

__global__ void dfly21_split_kv_b_bf16_kernel(const __nv_bfloat16* __restrict__ raw, int heads,
                                              int qk_nope, int v_dim, int kv_lora,
                                              __nv_bfloat16* __restrict__ k_b,
                                              __nv_bfloat16* __restrict__ v_b) {
    const int h = blockIdx.x;
    if (h >= heads) { return; }
    const int head_rows = qk_nope + v_dim;
    const __nv_bfloat16* src = raw + std::int64_t(h) * head_rows * kv_lora;
    // Transpose K: [qk_nope][kv_lora] -> [kv_lora][qk_nope]
    __nv_bfloat16* dst_k = k_b + std::int64_t(h) * kv_lora * qk_nope;
    const int kn = kv_lora * qk_nope;
    for (int idx = threadIdx.x; idx < kn; idx += blockDim.x) {
        const int j = idx / qk_nope;
        const int k = idx % qk_nope;
        dst_k[idx]  = src[std::int64_t(k) * kv_lora + j];
    }
    // Copy V: [v_dim][kv_lora]
    __nv_bfloat16* dst_v = v_b + std::int64_t(h) * v_dim * kv_lora;
    const __nv_bfloat16* src_v = src + std::int64_t(qk_nope) * kv_lora;
    const int vn = v_dim * kv_lora;
    for (int idx = threadIdx.x; idx < vn; idx += blockDim.x) {
        dst_v[idx] = src_v[idx];
    }
}

__global__ void dfly21_rmsnorm_concat_f32_kernel(const float* __restrict__ a,
                                                 const float* __restrict__ wa,
                                                 const float* __restrict__ b,
                                                 const float* __restrict__ wb, int d, float eps,
                                                 float* __restrict__ out_2d) {
    const int part   = blockIdx.x;
    const float* src = (part == 0) ? a : b;
    const float* w   = (part == 0) ? wa : wb;
    float* dst       = out_2d + std::int64_t(part) * d;
    float sq         = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = src[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        dst[i] = src[i] * inv_rms * w[i];
    }
}

__global__ void dfly21_mtp_add_gates_kernel(float* __restrict__ h, const float* __restrict__ fused,
                                            const float* __restrict__ gate0,
                                            const float* __restrict__ gate1,
                                            const float* __restrict__ gate2, int K, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) { return; }
    const float f = fused[i];
    if (K >= 1 && gate0 != nullptr) { h[i] += gate0[i] * f; }
    if (K >= 2 && gate1 != nullptr) { h[std::int64_t(d) + i] += gate1[i] * f; }
    if (K >= 3 && gate2 != nullptr) { h[std::int64_t(2) * d + i] += gate2[i] * f; }
}

__global__ void dfly21_mla_attention_kernel(Dfly21MlaArgs a) {
    const int th = blockIdx.x;
    const int q  = th / a.heads;
    const int h  = th % a.heads;
    if (q >= a.K) { return; }

    const int lat_dim = a.kv_lora + a.qk_rope;
    const int vc      = a.vis_count ? a.vis_count[0] : 0;
    const bool indexed = (vc > 0 && a.vis_pos != nullptr);
    const int n_hist  = indexed ? vc : a.anchor_pos;
    const int n_self  = a.causal ? (a.draft_k_offset + q + 1) : (a.draft_k_offset + a.K);

    const __half* qh = a.q + std::int64_t(th) * lat_dim;
    const int tid    = threadIdx.x;

    float qv[4];
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 128;
        qv[i]       = c < a.kv_lora ? __half2float(qh[c]) : 0.0F;
    }
    const float q_rope = tid < a.qk_rope ? __half2float(qh[a.kv_lora + tid]) : 0.0F;

    float m_val = -1e30F;
    float l_val = 0.0F;
    __shared__ float smem[8];

    // 1. Target KV history
    if (a.hist_cache != nullptr) {
        for (int idx = 0; idx < n_hist; ++idx) {
            const int kp = indexed ? a.vis_pos[idx] : idx;
            if (kp < 0 || kp >= a.anchor_pos) { continue; }
            const __half* row = a.hist_cache + std::int64_t(kp) * lat_dim;
            float dot         = 0.0F;
            float vr[4];
            for (int i = 0; i < 4; ++i) {
                const int c    = tid + i * 128;
                const float kv = c < a.kv_lora ? __half2float(row[c]) : 0.0F;
                vr[i]          = kv;
                dot += qv[i] * kv;
            }
            if (tid < a.qk_rope) { dot += q_rope * __half2float(row[a.kv_lora + tid]); }
            const float score = block_sum(dot, smem) * a.scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float w     = expf(score - m_new);
            l_val             = l_val * alpha + w;
            for (int i = 0; i < 4; ++i) { acc[i] = acc[i] * alpha + w * vr[i]; }
            m_val = m_new;
        }
    }

    // 2. Current draft block keys (causal 0..q or full 0..K-1)
    for (int c_idx = 0; c_idx < n_self; ++c_idx) {
        const __half* row = a.draft_k + std::int64_t(c_idx) * lat_dim;
        float dot         = 0.0F;
        float vr[4];
        for (int i = 0; i < 4; ++i) {
            const int c    = tid + i * 128;
            const float kv = c < a.kv_lora ? __half2float(row[c]) : 0.0F;
            vr[i]          = kv;
            dot += qv[i] * kv;
        }
        if (tid < a.qk_rope) { dot += q_rope * __half2float(row[a.kv_lora + tid]); }
        const float score = block_sum(dot, smem) * a.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float w     = expf(score - m_new);
        l_val             = l_val * alpha + w;
        for (int i = 0; i < 4; ++i) { acc[i] = acc[i] * alpha + w * vr[i]; }
        m_val = m_new;
    }

    float inv = 0.0F;
    if (a.sinks != nullptr) {
        const float sink  = a.sinks[h];
        const float m_fin = fmaxf(m_val, sink);
        const float s_old = expf(m_val - m_fin);
        const float denom = l_val * s_old + expf(sink - m_fin);
        inv               = s_old / denom;
    } else {
        inv = (l_val > 0.0F) ? (1.0F / l_val) : 0.0F;
    }
    __nv_bfloat16* o = a.out + std::int64_t(th) * a.kv_lora;
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 128;
        if (c < a.kv_lora) { o[c] = __float2bfloat16(acc[i] * inv); }
    }
}

__global__ void dfly21_residual_norm_add_kernel(float* __restrict__ h, const float* __restrict__ sub,
                                                const float* __restrict__ norm_w, int K, int d,
                                                float eps) {
    const int t = blockIdx.x;
    if (t >= K) { return; }
    float* ht       = h + std::int64_t(t) * d;
    const float* st = sub + std::int64_t(t) * d;
    if (norm_w == nullptr) {
        for (int i = threadIdx.x; i < d; i += blockDim.x) { ht[i] += st[i]; }
        return;
    }
    float sq = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = st[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        ht[i] += st[i] * inv_rms * norm_w[i];
    }
}

__global__ void dfly21_scale_f32_kernel(float* __restrict__ x, int n,
                                        const float* __restrict__ scale_ptr) {
    const float s = scale_ptr[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) { x[i] *= s; }
}

__global__ void dfly21_argmax_stage1_kernel(const float* __restrict__ logits, int vocab,
                                            float* __restrict__ tmp_val,
                                            std::int32_t* __restrict__ tmp_idx,
                                            bool want_stats) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38F;
    float sec_v  = -3.402823466e+38F;
    int best_i   = 0;
    float sum_e  = 0.0F;
    for (int i = bid * blockDim.x + tid; i < vocab; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            if (want_stats) {
                sum_e = (best_v > -1e30F) ? (sum_e * __expf(best_v - v) + 1.0F) : 1.0F;
                sec_v = best_v;
            }
            best_v = v;
            best_i = i;
        } else if (want_stats) {
            sum_e += __expf(v - best_v);
            if (v > sec_v) { sec_v = v; }
        }
    }
    __shared__ float sv[256];
    __shared__ float sv2[256];
    __shared__ float ss[256];
    __shared__ int si[256];
    sv[tid]  = best_v;
    sv2[tid] = sec_v;
    ss[tid]  = sum_e;
    si[tid]  = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v1 = sv[tid], v2 = sv[tid + s];
            const int i1 = si[tid], i2 = si[tid + s];
            const float s1 = sv2[tid], s2 = sv2[tid + s];
            const float e1 = ss[tid], e2 = ss[tid + s];
            if (v2 > v1 || (v2 == v1 && i2 < i1)) {
                if (want_stats) {
                    ss[tid]  = e2 + ((v1 > -1e30F) ? e1 * __expf(v1 - v2) : 0.0F);
                    sv2[tid] = fmaxf(v1, s2);
                }
                sv[tid] = v2;
                si[tid] = i2;
            } else {
                if (want_stats) {
                    ss[tid]  = e1 + ((v2 > -1e30F) ? e2 * __expf(v2 - v1) : 0.0F);
                    sv2[tid] = fmaxf(s1, v2);
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        tmp_val[bid] = sv[0];
        tmp_idx[bid] = si[0];
        if (want_stats) {
            tmp_val[64 + bid]  = sv2[0];
            tmp_val[128 + bid] = ss[0];
        }
    }
}

__global__ void dfly21_argmax_stage2_kernel(const float* __restrict__ tmp_val,
                                            const std::int32_t* __restrict__ tmp_idx, int n,
                                            std::int32_t* __restrict__ out_tok,
                                            float* __restrict__ out_p_top1,
                                            float* __restrict__ out_margin) {
    const int tid = threadIdx.x;
    const bool want_stats = (out_p_top1 != nullptr || out_margin != nullptr);
    __shared__ float sv[64];
    __shared__ float sv2[64];
    __shared__ float ss[64];
    __shared__ int si[64];
    sv[tid]  = (tid < n) ? tmp_val[tid] : -3.402823466e+38F;
    sv2[tid] = (tid < n && want_stats) ? tmp_val[64 + tid] : -3.402823466e+38F;
    ss[tid]  = (tid < n && want_stats) ? tmp_val[128 + tid] : 0.0F;
    si[tid]  = (tid < n) ? tmp_idx[tid] : 0;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            const float v1 = sv[tid], v2 = sv[tid + s];
            const int i1 = si[tid], i2 = si[tid + s];
            const float s1 = sv2[tid], s2 = sv2[tid + s];
            const float e1 = ss[tid], e2 = ss[tid + s];
            if (v2 > v1 || (v2 == v1 && i2 < i1)) {
                if (want_stats) {
                    ss[tid]  = e2 + ((v1 > -1e30F) ? e1 * __expf(v1 - v2) : 0.0F);
                    sv2[tid] = fmaxf(v1, s2);
                }
                sv[tid] = v2;
                si[tid] = i2;
            } else {
                if (want_stats) {
                    ss[tid]  = e1 + ((v2 > -1e30F) ? e2 * __expf(v2 - v1) : 0.0F);
                    sv2[tid] = fmaxf(s1, v2);
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_tok[0] = si[0];
        if (out_p_top1 != nullptr) {
            out_p_top1[0] = (ss[0] > 0.0F) ? (1.0F / ss[0]) : 1.0F;
        }
        if (out_margin != nullptr) {
            out_margin[0] = (sv2[0] > -1e30F) ? (sv[0] - sv2[0]) : 0.0F;
        }
    }
}

__global__ void publish_expert_lookahead_kernel(const std::int32_t* __restrict__ d_ids,
                                                const float* __restrict__ d_weights,
                                                int tokens, int top_k, std::uint32_t target_li,
                                                std::uint32_t kind, std::uint32_t* __restrict__ d_seq,
                                                ExpertLookaheadRing* __restrict__ ring) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        s_seq = d_seq[0] + 1U;
        d_seq[0] = s_seq;
    }
    __syncthreads();
    ExpertLookaheadSlot* slot = &ring->slots[s_seq & (kExpertLookaheadRingSize - 1U)];
    const int n = min(tokens * top_k, int(kExpertLookaheadMaxIds));
    // Transpose [tokens][top_k] -> rank-major [top_k][tokens] so slot->ids[0..] visits
    // highest-score top-rank predictions across all tokens first.
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int k  = i / tokens;
        const int t  = i - k * tokens;
        const int si = t * top_k + k;
        slot->ids[i] = d_ids[si];
        if (d_weights != nullptr) {
            slot->score_fp16[i] = __half_as_ushort(__float2half_rn(d_weights[si]));
        }
    }
    if (threadIdx.x == 0) {
        slot->target_li  = target_li;
        slot->tokens     = std::uint32_t(tokens);
        slot->top_k      = std::uint32_t(top_k);
        slot->count      = std::uint32_t(n);
        slot->kind       = kind;
        slot->has_scores = (d_weights != nullptr) ? std::uint8_t{1} : std::uint8_t{0};
        slot->seq        = s_seq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // One system fence guarantees all payload + slot->seq writes reach host RAM before
        // latest_seq advances (host polls latest_seq first, then checks slot->seq).
        __threadfence_system();
        ring->latest_seq = s_seq;
    }
}

__global__ void dfly21_confidence_head_kernel(const float* __restrict__ h_s,
                                              const float* __restrict__ lc_low,
                                              const float* __restrict__ conf_w,
                                              const float* __restrict__ conf_b, int d, int rank,
                                              bool with_lc, float* __restrict__ out_prob) {
    float acc = 0.0F;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { acc += h_s[i] * conf_w[i]; }
    if (with_lc && lc_low != nullptr) {
        for (int i = threadIdx.x; i < rank; i += blockDim.x) { acc += lc_low[i] * conf_w[d + i]; }
    }
    __shared__ float smem[8];
    const float sum = block_sum(acc, smem);
    if (threadIdx.x == 0) {
        const float logit = sum + (conf_b ? conf_b[0] : 0.0F);
        out_prob[0]       = 1.0F / (1.0F + expf(-logit));
    }
}

void dfly21_split_kv_b_bf16(const __nv_bfloat16* raw, int heads, int qk_nope, int v_dim,
                            int kv_lora, __nv_bfloat16* k_b, __nv_bfloat16* v_b,
                            cudaStream_t stream) {
    dfly21_split_kv_b_bf16_kernel<<<heads, 256, 0, stream>>>(raw, heads, qk_nope, v_dim, kv_lora,
                                                             k_b, v_b);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dfly21_rmsnorm_concat_f32(const float* a, const float* wa, const float* b, const float* wb,
                               int d, float eps, float* out_2d, cudaStream_t stream) {
    dfly21_rmsnorm_concat_f32_kernel<<<2, 256, 0, stream>>>(a, wa, b, wb, d, eps, out_2d);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dfly21_mtp_add_gates(float* h, const float* fused, const float* gate0, const float* gate1,
                          const float* gate2, int K, int d, cudaStream_t stream) {
    dfly21_mtp_add_gates_kernel<<<(d + 255) / 256, 256, 0, stream>>>(h, fused, gate0, gate1, gate2,
                                                                     K, d);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dfly21_mla_attention(const Dfly21MlaArgs& args, cudaStream_t stream) {
    if (args.K <= 0 || args.heads <= 0) { return; }
    if (mma_decode::dfly21_mla_attention_mma(args, stream)) {
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    dfly21_mla_attention_kernel<<<args.K * args.heads, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dfly21_residual_norm_add(float* h, const float* sub, const float* norm_w, int K, int d,
                              float eps, cudaStream_t stream) {
    if (K <= 0) { return; }
    dfly21_residual_norm_add_kernel<<<K, 256, 0, stream>>>(h, sub, norm_w, K, d, eps);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dfly21_scale_f32(float* x, int n, const float* scale_ptr, cudaStream_t stream) {
    dfly21_scale_f32_kernel<<<1, 128, 0, stream>>>(x, n, scale_ptr);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dfly21_argmax_f32(const float* logits, int vocab, float* tmp_val, std::int32_t* tmp_idx,
                       std::int32_t* out_tok, cudaStream_t stream,
                       float* out_p_top1, float* out_margin) {
    constexpr int kBlocks = 64;
    const bool want_stats = (out_p_top1 != nullptr || out_margin != nullptr);
    dfly21_argmax_stage1_kernel<<<kBlocks, 256, 0, stream>>>(logits, vocab, tmp_val, tmp_idx,
                                                             want_stats);
    dfly21_argmax_stage2_kernel<<<1, 64, 0, stream>>>(tmp_val, tmp_idx, kBlocks, out_tok,
                                                      out_p_top1, out_margin);
}

void publish_expert_lookahead(const std::int32_t* d_ids, int tokens, int top_k,
                              std::uint32_t target_li, std::uint32_t kind,
                              std::uint32_t* d_seq, ExpertLookaheadRing* mapped_ring,
                              cudaStream_t stream, const float* d_weights) {
    if (!d_ids || !d_seq || !mapped_ring || tokens <= 0 || top_k <= 0) { return; }
    publish_expert_lookahead_kernel<<<1, 256, 0, stream>>>(
        d_ids, d_weights, tokens, top_k, target_li, kind, d_seq, mapped_ring);
}

void dfly21_confidence_head(const float* h_s, const float* lc_low, const float* conf_w,
                            const float* conf_b, int d, int rank, bool with_lc, float* out_prob,
                            cudaStream_t stream) {
    dfly21_confidence_head_kernel<<<1, 256, 0, stream>>>(h_s, lc_low, conf_w, conf_b, d, rank,
                                                         with_lc, out_prob);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

namespace {

enum CensusField {
    V_VALUES,
    V_BF16_ZERO,
    V_BF16_NEG_ZERO,
    V_Q8_ZERO,
    V_BF16_NONZERO_Q8_ZERO,
    V_BLOCKS,
    V_BF16_ZERO_BLOCKS,
    V_Q8_ZERO_BLOCKS,
    V_Q8_ZERO_CORRECTION_NONZERO_BLOCKS,
    M_VALUES,
    M_BF16_ZERO,
    M_BF16_NEG_ZERO,
    M_Q8_ZERO,
    M_BF16_NONZERO_Q8_ZERO,
    M_UNSUPPORTED_VALUES,
    CENSUS_FIELD_COUNT
};

struct ZeroCensusCounts {
    unsigned long long v[CENSUS_FIELD_COUNT];
};

constexpr int kCensusAggregate = 64;
constexpr int kCensusDomains = 3;
constexpr int kCensusRecords = (kCensusAggregate + 1) * kCensusDomains;
ZeroCensusCounts* g_zero_counts = nullptr;
const char* g_zero_path = nullptr;
bool g_zero_enabled = false;

const char* const kCensusFieldNames[CENSUS_FIELD_COUNT] = {
    "vector_values", "vector_bf16_zero", "vector_bf16_negative_zero", "vector_q8_zero",
    "vector_bf16_nonzero_q8_zero", "vector_blocks", "vector_bf16_zero_blocks",
    "vector_q8_zero_blocks", "vector_q8_zero_correction_nonzero_blocks", "matrix_values",
    "matrix_bf16_zero", "matrix_bf16_negative_zero", "matrix_q8_zero",
    "matrix_bf16_nonzero_q8_zero", "matrix_unsupported_values"};

int zero_census_domain(int rows, int per_token) {
    const int tokens = rows / std::max(per_token, 1);
    return tokens <= 24 ? 1 : 2;
}

int zero_census_domain_override(int rows, int per_token, int tokens) {
    return tokens > 0 ? (tokens <= 24 ? 1 : 2) : zero_census_domain(rows, per_token);
}

const char* zero_census_domain_name(int domain) {
    static const char* const names[kCensusDomains] = {"all", "narrow", "wide"};
    return names[domain];
}

__device__ void zero_census_atomic_add(ZeroCensusCounts* counts, int layer, int domain, int field,
                                       unsigned int value) {
    if (value == 0) { return; }
    const int li = layer >= 0 && layer < kCensusAggregate ? layer : kCensusAggregate;
    atomicAdd(&counts[li * kCensusDomains + domain].v[field],
              static_cast<unsigned long long>(value));
    if (domain != 0) {
        atomicAdd(&counts[li * kCensusDomains].v[field],
                  static_cast<unsigned long long>(value));
    }
    if (li != kCensusAggregate) {
        atomicAdd(&counts[kCensusAggregate * kCensusDomains + domain].v[field],
                  static_cast<unsigned long long>(value));
        if (domain != 0) {
            atomicAdd(&counts[kCensusAggregate * kCensusDomains].v[field],
                      static_cast<unsigned long long>(value));
        }
    }
}

__device__ void zero_census_reduce_add(ZeroCensusCounts* counts, int layer, int domain,
                                       unsigned int* delta) {
    for (int field = 0; field < CENSUS_FIELD_COUNT; ++field) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            delta[field] += __shfl_down_sync(0xffffffffU, delta[field], offset);
        }
    }
    if ((threadIdx.x & 31) == 0) {
        for (int field = 0; field < CENSUS_FIELD_COUNT; ++field) {
            zero_census_atomic_add(counts, layer, domain, field, delta[field]);
        }
    }
}

__global__ void zero_census_bf16_kernel(const __nv_bfloat16* __restrict__ out, int rows, int width,
                                        std::int64_t out_stride, int blocks_per_row, int total,
                                        int layer, int domain, ZeroCensusCounts* counts) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int linear = int(blockIdx.x) * 8 + warp;
    const int row = linear / blocks_per_row;
    const int block = linear - row * blocks_per_row;
    const int i = block * 32 + lane;
    const bool valid = linear < total && row < rows && i < width;
    const bool full = linear < total && row < rows && block * 32 + 31 < width;
    const unsigned short bits =
        valid ? __bfloat16_as_ushort(out[std::int64_t(row) * out_stride + i]) : 0;
    const bool zero = valid && (bits & 0x7fffU) == 0;
    const unsigned int zero_mask = __ballot_sync(0xffffffffU, zero);
    unsigned int delta[CENSUS_FIELD_COUNT] = {};
    delta[V_VALUES] = valid;
    delta[V_BF16_ZERO] = zero;
    delta[V_BF16_NEG_ZERO] = valid && bits == 0x8000U;
    delta[V_BLOCKS] = full && lane == 0;
    delta[V_BF16_ZERO_BLOCKS] = full && lane == 0 && zero_mask == 0xffffffffU;
    zero_census_reduce_add(counts, layer, domain, delta);
}

__device__ std::int64_t zero_census_q8_index(int row, int i, int width, bool transposed) {
    if (!transposed) { return std::int64_t(row) * width + i; }
    const int e = i % 128;
    return std::int64_t(row) * width + (e / 16) * (width / 128) * 16 + (i / 128) * 16 + e % 16;
}

__global__ void zero_census_q8_kernel(
    const float* __restrict__ x, std::int64_t x_stride, int rows, int width, float limit,
    const float* __restrict__ scale, int per_token, const std::int8_t* __restrict__ qs,
    const half2* __restrict__ ds, bool transposed, int blocks_per_row, int total, int layer,
    int domain, ZeroCensusCounts* counts) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int linear = int(blockIdx.x) * 8 + warp;
    const int row = linear / blocks_per_row;
    const int block = linear - row * blocks_per_row;
    const int i = block * 32 + lane;
    const bool valid = linear < total && row < rows && i < width;
    const bool full = linear < total && row < rows && block * 32 + 31 < width;
    float value = 0.0F;
    int q = 0;
    if (valid) {
        const float sc = scale != nullptr ? scale[row / per_token] : 1.0F;
        const float* p = x + std::int64_t(row) * x_stride;
        const float g = fminf(p[i] * sc, limit);
        const float u = fminf(fmaxf(p[width + i] * sc, -limit), limit);
        value = __bfloat162float(__float2bfloat16(ops::portable_silu(g) * u));
        q = qs[zero_census_q8_index(row, i, width, transposed)];
    }
    const unsigned int bits = __float_as_uint(value);
    const bool bf16_zero = valid && (bits & 0x7fffffffU) == 0;
    const bool q8_zero = valid && q == 0;
    const unsigned int bf16_mask = __ballot_sync(0xffffffffU, bf16_zero);
    const unsigned int q8_mask = __ballot_sync(0xffffffffU, q8_zero);
    bool correction_nonzero = false;
    if (full) {
        const half2 meta = ds[std::int64_t(row) * (width / 32) + block];
        correction_nonzero = transposed ? __half_as_short(meta.y) != 0
                                        : __half2float(meta.y) != 0.0F;
    }
    unsigned int delta[CENSUS_FIELD_COUNT] = {};
    delta[V_VALUES] = valid;
    delta[V_BF16_ZERO] = bf16_zero;
    delta[V_BF16_NEG_ZERO] = valid && bits == 0x80000000U;
    delta[V_Q8_ZERO] = q8_zero;
    delta[V_BF16_NONZERO_Q8_ZERO] = valid && !bf16_zero && q8_zero;
    delta[V_BLOCKS] = full && lane == 0;
    delta[V_BF16_ZERO_BLOCKS] = full && lane == 0 && bf16_mask == 0xffffffffU;
    delta[V_Q8_ZERO_BLOCKS] = full && lane == 0 && q8_mask == 0xffffffffU;
    delta[V_Q8_ZERO_CORRECTION_NONZERO_BLOCKS] =
        full && lane == 0 && q8_mask == 0xffffffffU && correction_nonzero;
    zero_census_reduce_add(counts, layer, domain, delta);
}

template <class Act>
__global__ void zero_census_matrix_kernel(
    Act act, const std::int32_t* __restrict__ sorted,
    const ops::gguf::matrix_detail::Block* __restrict__ blocks, int k, int columns, int layer,
    int domain, ZeroCensusCounts* counts) {
    const int column = int(blockIdx.x);
    const std::int64_t i0 =
        (std::int64_t(blockIdx.y) * blockDim.x + threadIdx.x) * 4;
    const bool valid = i0 < k;
    float4 values = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const ops::gguf::matrix_detail::Block* block = nullptr;
    if (valid) {
        values = act(sorted[column], int(i0));
        block = blocks + (i0 / 128) * columns + column;
    }
    const float value[4] = {values.x, values.y, values.z, values.w};
    unsigned int delta[CENSUS_FIELD_COUNT] = {};
    for (int j = 0; j < 4; ++j) {
        const bool element_valid = valid && i0 + j < k;
        const unsigned int bits = __float_as_uint(value[j]);
        const bool bf16_zero = element_valid && (bits & 0x7fffffffU) == 0;
        const int q = element_valid ? block->qs[i0 % 128 + j] : 0;
        const bool q8_zero = element_valid && q == 0;
        delta[M_VALUES] += element_valid;
        delta[M_BF16_ZERO] += bf16_zero;
        delta[M_BF16_NEG_ZERO] += element_valid && bits == 0x80000000U;
        delta[M_Q8_ZERO] += q8_zero;
        delta[M_BF16_NONZERO_Q8_ZERO] += element_valid && !bf16_zero && q8_zero;
    }
    zero_census_reduce_add(counts, layer, domain, delta);
}

__global__ void zero_census_unsupported_kernel(int total, int layer, int domain,
                                                ZeroCensusCounts* counts) {
    unsigned int delta[CENSUS_FIELD_COUNT] = {};
    for (int i = int(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int(gridDim.x) * blockDim.x) {
        delta[M_UNSUPPORTED_VALUES] += 1;
    }
    zero_census_reduce_add(counts, layer, domain, delta);
}

} // namespace

bool zero_census_enabled() noexcept { return g_zero_enabled; }

void initialize_zero_census(cudaStream_t stream) {
    if (g_zero_enabled) { throw std::logic_error("hy4 zero census initialized twice"); }
    const char* path = std::getenv("NINFER_HY4_ZERO_CENSUS");
    if (path == nullptr || *path == '\0') { return; }
    struct stat st {};
    if (::stat(path, &st) == 0) {
        throw std::runtime_error(std::string("hy4 zero census refuses existing path: ") + path);
    }
    if (errno != ENOENT) {
        throw std::runtime_error(std::string("hy4 zero census stat failed: ") +
                                 std::strerror(errno));
    }
    ZeroCensusCounts* counts = nullptr;
    try {
        NINFER_CUDA_CHECK(cudaMalloc(&counts, sizeof(ZeroCensusCounts) * kCensusRecords));
        NINFER_CUDA_CHECK(cudaMemsetAsync(counts, 0, sizeof(ZeroCensusCounts) * kCensusRecords,
                                         stream));
        NINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        if (counts != nullptr) { (void)cudaFree(counts); }
        throw;
    }
    g_zero_counts = counts;
    g_zero_path = path;
    g_zero_enabled = true;
}

void launch_zero_census_bf16(const __nv_bfloat16* out, int rows, int width,
                             std::int64_t out_stride, int per_token, int layer, int tokens,
                             cudaStream_t stream) {
    if (!g_zero_enabled || rows <= 0 || width <= 0) { return; }
    const int blocks_per_row = (width + 31) / 32;
    const int total = rows * blocks_per_row;
    zero_census_bf16_kernel<<<(total + 7) / 8, 256, 0, stream>>>(
        out, rows, width, out_stride, blocks_per_row, total, layer,
        zero_census_domain_override(rows, per_token, tokens), g_zero_counts);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void launch_zero_census_q8(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                           const float* scale, int per_token, const std::int8_t* qs,
                           const half2* ds, bool transposed, int layer, int tokens,
                           cudaStream_t stream) {
    if (!g_zero_enabled || rows <= 0 || width <= 0) { return; }
    const int blocks_per_row = (width + 31) / 32;
    const int total = rows * blocks_per_row;
    zero_census_q8_kernel<<<(total + 7) / 8, 256, 0, stream>>>(
        x, x_stride, rows, width, limit, scale, per_token, qs, ds, transposed, blocks_per_row,
        total, layer, zero_census_domain_override(rows, per_token, tokens), g_zero_counts);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

template <class Act>
void launch_zero_census_matrix(const Act& act, const ops::gguf::MoeMatrixActivation& plan,
                               const ops::gguf::MoeRouting& routing, int pairs, const void* out,
                               int per_token, int layer, int tokens, cudaStream_t stream) {
    if (!g_zero_enabled || pairs <= 0 || plan.k <= 0) { return; }
    const int domain = zero_census_domain_override(pairs, per_token, tokens);
    if (plan.sm70 || plan.fp4) {
        const int total = pairs * plan.k;
        zero_census_unsupported_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            total, layer, domain, g_zero_counts);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(unsigned(pairs), unsigned((plan.k_padded + 4 * 128 - 1) / (4 * 128)));
    zero_census_matrix_kernel<Act><<<grid, 128, 0, stream>>>(
        act, routing.sorted, static_cast<const ops::gguf::matrix_detail::Block*>(out), plan.k,
        pairs, layer, domain, g_zero_counts);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void dump_zero_census(cudaStream_t stream) noexcept {
    (void)stream;
    if (!g_zero_enabled) { return; }
    g_zero_enabled = false;
    if (const cudaError_t error = cudaDeviceSynchronize(); error != cudaSuccess) {
        std::fprintf(stderr, "hy4 zero census sync failed: %s\n", cudaGetErrorString(error));
        return;
    }
    std::vector<ZeroCensusCounts> host(kCensusRecords);
    if (const cudaError_t error =
            cudaMemcpy(host.data(), g_zero_counts, sizeof(ZeroCensusCounts) * kCensusRecords,
                       cudaMemcpyDeviceToHost);
        error != cudaSuccess) {
        std::fprintf(stderr, "hy4 zero census copy failed: %s\n", cudaGetErrorString(error));
        return;
    }
    const int fd = ::open(g_zero_path, O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (fd < 0) {
        std::fprintf(stderr, "hy4 zero census open failed for %s: %s\n", g_zero_path,
                     std::strerror(errno));
        return;
    }
    std::FILE* file = fdopen(fd, "w");
    if (file == nullptr) {
        std::fprintf(stderr, "hy4 zero census fdopen failed for %s: %s\n", g_zero_path,
                     std::strerror(errno));
        close(fd);
        return;
    }
    std::fprintf(file, "{\n  \"schema\": 1,\n  \"narrow_max_tokens\": 24,\n  \"records\": [");
    bool first = true;
    for (int li = 0; li <= kCensusAggregate; ++li) {
        for (int domain = 0; domain < kCensusDomains; ++domain) {
            const auto& counts = host[li * kCensusDomains + domain];
            bool any = false;
            for (int field = 0; field < CENSUS_FIELD_COUNT; ++field) {
                any = any || counts.v[field] != 0;
            }
            if (!any) { continue; }
            std::fprintf(file, "%s\n    {\"layer\": %d, \"domain\": \"%s\"", first ? "" : ",",
                         li == kCensusAggregate ? -1 : li, zero_census_domain_name(domain));
            first = false;
            for (int field = 0; field < CENSUS_FIELD_COUNT; ++field) {
                std::fprintf(file, ", \"%s\": %llu", kCensusFieldNames[field], counts.v[field]);
            }
            std::fprintf(file, "}");
        }
    }
    std::fprintf(file, "\n  ]\n}\n");
    std::fclose(file);
    (void)cudaFree(g_zero_counts);
    g_zero_counts = nullptr;
    g_zero_path = nullptr;
}

} // namespace ninfer::models::hy4_flash::kernels
