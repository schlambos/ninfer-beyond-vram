#include "models/raon1/kernels.h"

#include "core/device_launch.h"
#include "models/inkling2/situ.h"
#include "ops/common/cublas_call.h"
#include "ops/common/fixed_point.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/matrix_activation.cuh"
#include "ops/softmax_attention/common/bf16_attention.cuh"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace ninfer::models::raon1::kernels {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("raon1: ") + what + ": " + cudaGetErrorString(err));
    }
}

#define RAON_CUDA_CHECK(call) check_cuda((call), #call)

int current_cc() {
    static std::mutex mu;
    static std::unordered_map<int, int> ccs;
    int dev = 0;
    RAON_CUDA_CHECK(cudaGetDevice(&dev));
    std::lock_guard lock(mu);
    auto it = ccs.find(dev);
    if (it != ccs.end()) { return it->second; }
    int major = 0, minor = 0;
    RAON_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    RAON_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    int cc = major * 100 + minor * 10;
    ccs.emplace(dev, cc);
    return cc;
}

cublasHandle_t cublas_handle(cudaStream_t stream) {
    static std::mutex mu;
    static std::unordered_map<int, cublasHandle_t> handles;
    int dev = 0;
    RAON_CUDA_CHECK(cudaGetDevice(&dev));
    cublasHandle_t h = nullptr;
    {
        std::lock_guard lock(mu);
        auto it = handles.find(dev);
        if (it == handles.end()) {
            if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("raon1: cublasCreate failed");
            }
            handles.emplace(dev, h);
        } else {
            h = it->second;
        }
    }
    if (cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("raon1: cublasSetStream failed");
    }
    return h;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffU, v, off); }
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0F / (1.0F + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0F + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0F ? x : logf(1.0F + expf(x)); }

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
    const float r = smem[0];
    __syncthreads();
    return r;
}

// Column-independent FP32 GEMV for n <= 8 (exact plain vs drafted parity).
constexpr int kGemvMaxN = 8;

__global__ void gemv_f32_kernel(int m, int n, int k, const float* __restrict__ w,
                                const float* __restrict__ x, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= m) { return; }
    const float* wr = w + std::int64_t(row) * k;
    float acc[kGemvMaxN];
#pragma unroll
    for (int t = 0; t < kGemvMaxN; ++t) { acc[t] = 0.0F; }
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

// Column-independent warp-per-row BF16->FP32 GEMV for n <= 8 (vectorized 8xBF16 loads).
// 4 warps per block = 4 output rows per block -> full occupancy on Turing sm_75.
constexpr int kBf16GemvWarps = 4;

__global__ void gemv_bf16_f32_kernel(int m, int n, int k, const __nv_bfloat16* __restrict__ w,
                                     const __nv_bfloat16* __restrict__ x, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * kBf16GemvWarps + warp;
    if (row >= m) { return; }
    const __nv_bfloat16* wr = w + std::int64_t(row) * k;
    float acc[kGemvMaxN];
#pragma unroll
    for (int t = 0; t < kGemvMaxN; ++t) { acc[t] = 0.0F; }

    if ((k & 7) == 0) {
        const int k8     = k >> 3;
        const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = wr8[i];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float2 wf0 = __bfloat1622float2(w0);
            const float2 wf1 = __bfloat1622float2(w1);
            const float2 wf2 = __bfloat1622float2(w2);
            const float2 wf3 = __bfloat1622float2(w3);
            for (int t = 0; t < n; ++t) {
                const uint4 xv = reinterpret_cast<const uint4*>(x + std::int64_t(t) * k)[i];
                const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[t] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                         fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                         fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                         fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[t]))))))));
            }
        }
    } else {
        for (int i = lane; i < k; i += 32) {
            const float wv = __bfloat162float(wr[i]);
            for (int t = 0; t < n; ++t) {
                acc[t] = fmaf(wv, __bfloat162float(x[std::int64_t(t) * k + i]), acc[t]);
            }
        }
    }
    for (int t = 0; t < n; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) { out[std::int64_t(t) * m + row] = s; }
    }
}

// General SIMT tiled BF16->FP32 GEMM fallback (used only when scratch unavailable or batched head).
__global__ void batched_head_gemv_bf16_f32_kernel(int tokens, int heads, int n, int k,
                                                  const __nv_bfloat16* __restrict__ a,
                                                  const __nv_bfloat16* __restrict__ b,
                                                  float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * kBf16GemvWarps + warp;
    const int h    = blockIdx.y;
    if (row >= n || h >= heads) { return; }
    const __nv_bfloat16* br = b + (std::int64_t(h) * n + row) * k;
    float acc[kGemvMaxN];
#pragma unroll
    for (int t = 0; t < kGemvMaxN; ++t) { acc[t] = 0.0F; }
    const int k8     = k >> 3;
    const uint4* br8 = reinterpret_cast<const uint4*>(br);
    for (int i = lane; i < k8; i += 32) {
        const uint4 bv   = br8[i];
        const float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        const float2 bf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
        const float2 bf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
        for (int t = 0; t < tokens; ++t) {
            const __nv_bfloat16* ar = a + (std::int64_t(t) * heads + h) * k;
            const uint4 av   = reinterpret_cast<const uint4*>(ar)[i];
            const float2 af0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
            const float2 af1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
            const float2 af2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.z));
            const float2 af3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.w));
            acc[t] = fmaf(bf0.x, af0.x, fmaf(bf0.y, af0.y,
                     fmaf(bf1.x, af1.x, fmaf(bf1.y, af1.y,
                     fmaf(bf2.x, af2.x, fmaf(bf2.y, af2.y,
                     fmaf(bf3.x, af3.x, fmaf(bf3.y, af3.y, acc[t]))))))));
        }
    }
    for (int t = 0; t < tokens; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) { out[(std::int64_t(t) * heads + h) * n + row] = s; }
    }
}

// Tiled BF16->FP32 batched head GEMM for prefill (tokens > 8): 32x32 tile per CTA.
__global__ void batched_head_gemm_bf16_f32_tiled_kernel(int tokens, int heads, int n, int k,
                                                        const __nv_bfloat16* __restrict__ a,
                                                        const __nv_bfloat16* __restrict__ b,
                                                        float* __restrict__ out) {
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];
    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15 -> 256 threads
    const int m0 = blockIdx.x * BM; // row in n (0..n-1)
    const int n0 = blockIdx.y * BN; // token (0..tokens-1)
    const int h  = blockIdx.z;
    if (h >= heads) { return; }

    const __nv_bfloat16* bh = b + std::int64_t(h) * n * k;
    float c00 = 0.0F, c01 = 0.0F, c10 = 0.0F, c11 = 0.0F;
    const int tid = ty * 16 + tx; // 0..255
    for (int kb = 0; kb < k; kb += BK) {
        // Load sA[32][16] from b[h][m0..m0+31][kb..kb+15]
        for (int idx = tid; idx < BM * BK; idx += 256) {
            const int r = idx / BK, c = idx % BK;
            const int gm = m0 + r, gk = kb + c;
            sA[r][c] = (gm < n && gk < k) ? __bfloat162float(bh[std::int64_t(gm) * k + gk]) : 0.0F;
        }
        // Load sB[32][16] from a[n0..n0+31][h][kb..kb+15]
        for (int idx = tid; idx < BN * BK; idx += 256) {
            const int r = idx / BK, c = idx % BK;
            const int gt = n0 + r, gk = kb + c;
            sB[r][c] = (gt < tokens && gk < k)
                           ? __bfloat162float(a[(std::int64_t(gt) * heads + h) * k + gk])
                           : 0.0F;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < BK; ++i) {
            const float a0 = sA[ty][i], a1 = sA[ty + 16][i];
            const float b0 = sB[tx][i], b1 = sB[tx + 16][i];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }
    const int r0 = m0 + ty, r1 = m0 + ty + 16;
    const int t0 = n0 + tx, t1 = n0 + tx + 16;
    if (r0 < n && t0 < tokens) out[(std::int64_t(t0) * heads + h) * n + r0] = c00;
    if (r0 < n && t1 < tokens) out[(std::int64_t(t1) * heads + h) * n + r0] = c01;
    if (r1 < n && t0 < tokens) out[(std::int64_t(t0) * heads + h) * n + r1] = c10;
    if (r1 < n && t1 < tokens) out[(std::int64_t(t1) * heads + h) * n + r1] = c11;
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
    float* base = h + std::int64_t(t) * streams * hidden;
    const float v = base[i];
    for (int s = 1; s < streams; ++s) { base[s * hidden + i] = v; }
}

// --- Fused 4-stream Raon Helmert mHC Pre + RMSNorm ---
// Exact port of krafton-ai/llama.cpp ggml/src/ggml-cuda/raon-hc-fuse.cu (raon_hc_a/b/d).
__device__ __constant__ float kHelmert[12] = {
    // cm[j + m*3] for m in 0..3, j in 0..2:
    // j=0: +1/sqrt(2), -1/sqrt(2), 0, 0
    // j=1: +1/sqrt(6), +1/sqrt(6), -2/sqrt(6), 0
    // j=2: +1/sqrt(12), +1/sqrt(12), +1/sqrt(12), -3/sqrt(12)
    0.7071067811865475F,  0.4082482904638630F,  0.2886751345948129F,
   -0.7071067811865475F,  0.4082482904638630F,  0.2886751345948129F,
    0.0F,                -0.8164965809277260F,  0.2886751345948129F,
    0.0F,                 0.0F,                -0.8660254037844386F
};

__global__ void hc_pre_norm_kernel(const float* __restrict__ h, const __nv_bfloat16* __restrict__ fn,
                                   const float* __restrict__ scale, const float* __restrict__ base,
                                   const float* __restrict__ norm_w, int hidden, float mhc_eps,
                                   float rms_eps, float post_mag, float* __restrict__ post_out,
                                   float* __restrict__ comb_out, __nv_bfloat16* __restrict__ norm_bf16,
                                   float* __restrict__ norm_f32) {
    const int t     = blockIdx.x;
    const int tid   = threadIdx.x; // 256 threads
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int ncols = 4 * hidden;  // 10240
    const float* ht = h + std::int64_t(t) * ncols;

    float sq = 0.0F;
    float acc[17];
#pragma unroll
    for (int m = 0; m < 17; ++m) { acc[m] = 0.0F; }

    // Vectorized 4-float scan over h[t][0..10239], reading h once and fn[0..16] coherently.
    const int ncols4 = ncols >> 2;
    const float4* ht4 = reinterpret_cast<const float4*>(ht);
    for (int i = tid; i < ncols4; i += blockDim.x) {
        const float4 hv = ht4[i];
        sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sq))));
        const int col = i << 2;
#pragma unroll
        for (int m = 0; m < 17; ++m) {
            const uint2 fv = *reinterpret_cast<const uint2*>(fn + std::int64_t(m) * ncols + col);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fv.y));
            acc[m] = fmaf(f0.x, hv.x, fmaf(f0.y, hv.y, fmaf(f1.x, hv.z, fmaf(f1.y, hv.w, acc[m]))));
        }
    }

    __shared__ float s_red[18][8];
    __shared__ float s_mix[17];
    __shared__ float s_pre[4];
    __shared__ float s_z[9];
    __shared__ float s_r[12];
    __shared__ float s_rt[12];
    __shared__ float s_e[16];
    __shared__ float s_neg[16];
    __shared__ float s_rms_inv;

    sq = warp_sum(sq);
    if (lane == 0) { s_red[0][warp] = sq; }
#pragma unroll
    for (int m = 0; m < 17; ++m) {
        const float vm = warp_sum(acc[m]);
        if (lane == 0) { s_red[m + 1][warp] = vm; }
    }
    __syncthreads();

    // Warp 0 reduces all 18 totals (lanes 0..7)
    if (tid < 18) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { tot += s_red[tid][w]; }
        s_red[tid][0] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        const float rms = sqrtf(s_red[0][0] / float(ncols) + mhc_eps);
        s_rms_inv       = 1.0F / rms;
    }
    __syncthreads();

    if (tid < 17) { s_mix[tid] = s_red[tid + 1][0] * s_rms_inv; }
    __syncthreads();

    if (tid < 4) {
        s_pre[tid] = sigmoid_f(s_mix[tid] * scale[0] + base[tid]);
        post_out[std::int64_t(t) * 4 + tid] =
            post_mag * sigmoid_f(s_mix[4 + tid] * scale[1] + base[4 + tid]);
    }
    if (tid < 9) { s_z[tid] = s_mix[8 + tid] * scale[2] + base[8 + tid]; }
    __syncthreads();

    // Exact Helmert chart (raon_hc_d_f32): r = H @ z^T, rt = r^T, e = H @ rt = H @ z @ H^T
    if (tid < 12) {
        const int m = tid % 4, n = tid / 4;
        s_r[tid] = fmaf(kHelmert[2 + m * 3], s_z[2 + n * 3],
                        fmaf(kHelmert[1 + m * 3], s_z[1 + n * 3],
                             fmaf(kHelmert[0 + m * 3], s_z[0 + n * 3], 0.0F)));
    }
    __syncthreads();
    if (tid < 12) {
        const int i0 = tid % 3, i1 = tid / 3;
        s_rt[tid] = s_r[i1 + i0 * 4];
    }
    __syncthreads();
    if (tid < 16) {
        const int m = tid % 4, n = tid / 4;
        const float ev = fmaf(kHelmert[2 + m * 3], s_rt[2 + n * 3],
                              fmaf(kHelmert[1 + m * 3], s_rt[1 + n * 3],
                                   fmaf(kHelmert[0 + m * 3], s_rt[0 + n * 3], 0.0F)));
        s_e[tid] = ev;
        const float chart = (m == n ? 0.625F : 0.125F);
        s_neg[tid]        = -(ev / chart);
    }
    __syncthreads();
    if (tid < 16) {
        float rho = 0.0F;
#pragma unroll
        for (int i = 0; i < 16; ++i) { rho = fmaxf(rho, s_neg[i]); }
        rho += 1.0F;
        const int m = tid % 4, n = tid / 4;
        const float chart = (m == n ? 0.625F : 0.125F);
        const float ident = (m == n ? 1.0F : 0.0F);
        const float phi   = s_e[tid] / rho + chart;
        const float gamma = sigmoid_f(scale[3]);
        comb_out[std::int64_t(t) * 16 + tid] = ident + gamma * (phi - ident);
    }

    // Stream collapse + RMSNorm over hidden (2560 = 10 * 256 -> exact 10 elements/thread in regs!)
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float local_sq = 0.0F;
    for (int d = tid; d < hidden; d += blockDim.x) {
        const float v = p0 * ht[d] + p1 * ht[hidden + d] + p2 * ht[2 * hidden + d] +
                        p3 * ht[3 * hidden + d];
        local_sq = fmaf(v, v, local_sq);
    }
    __shared__ float s_norm[8];
    const float tot_sq = block_sum(local_sq, s_norm);
    const float inv    = rsqrtf(tot_sq / float(hidden) + rms_eps);
    for (int d = tid; d < hidden; d += blockDim.x) {
        const float v = p0 * ht[d] + p1 * ht[hidden + d] + p2 * ht[2 * hidden + d] +
                        p3 * ht[3 * hidden + d];
        const float y = v * inv * norm_w[d];
        if (norm_bf16) { norm_bf16[std::int64_t(t) * hidden + d] = __float2bfloat16(y); }
        if (norm_f32) { norm_f32[std::int64_t(t) * hidden + d] = y; }
    }
}

__global__ void hc_post_inplace_kernel(float* __restrict__ h, const float* __restrict__ sub_out,
                                       const float* __restrict__ post,
                                       const float* __restrict__ comb, int tokens, int hidden) {
    const int t = int(blockIdx.x);
    if (t >= tokens) { return; }
    const float* pt = post + std::int64_t(t) * 4;
    const float* ct = comb + std::int64_t(t) * 16;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0], c01 = ct[4], c02 = ct[8],  c03 = ct[12];
    const float c10 = ct[1], c11 = ct[5], c12 = ct[9],  c13 = ct[13];
    const float c20 = ct[2], c21 = ct[6], c22 = ct[10], c23 = ct[14];
    const float c30 = ct[3], c31 = ct[7], c32 = ct[11], c33 = ct[15];
    float* ht       = h + std::int64_t(t) * 4 * hidden;
    const float* sb = sub_out + std::int64_t(t) * hidden;
    if ((hidden & 3) == 0) {
        const int h4 = hidden >> 2;
        auto* h0 = reinterpret_cast<float4*>(ht);
        auto* h1 = reinterpret_cast<float4*>(ht + hidden);
        auto* h2 = reinterpret_cast<float4*>(ht + 2 * hidden);
        auto* h3 = reinterpret_cast<float4*>(ht + 3 * hidden);
        const auto* s4 = reinterpret_cast<const float4*>(sb);
        for (int i = int(threadIdx.x); i < h4; i += int(blockDim.x)) {
            const float4 x0 = h0[i], x1 = h1[i], x2 = h2[i], x3 = h3[i], sv = s4[i];
            h0[i] = make_float4(
                sv.x * p0 + x0.x * c00 + x1.x * c01 + x2.x * c02 + x3.x * c03,
                sv.y * p0 + x0.y * c00 + x1.y * c01 + x2.y * c02 + x3.y * c03,
                sv.z * p0 + x0.z * c00 + x1.z * c01 + x2.z * c02 + x3.z * c03,
                sv.w * p0 + x0.w * c00 + x1.w * c01 + x2.w * c02 + x3.w * c03);
            h1[i] = make_float4(
                sv.x * p1 + x0.x * c10 + x1.x * c11 + x2.x * c12 + x3.x * c13,
                sv.y * p1 + x0.y * c10 + x1.y * c11 + x2.y * c12 + x3.y * c13,
                sv.z * p1 + x0.z * c10 + x1.z * c11 + x2.z * c12 + x3.z * c13,
                sv.w * p1 + x0.w * c10 + x1.w * c11 + x2.w * c12 + x3.w * c13);
            h2[i] = make_float4(
                sv.x * p2 + x0.x * c20 + x1.x * c21 + x2.x * c22 + x3.x * c23,
                sv.y * p2 + x0.y * c20 + x1.y * c21 + x2.y * c22 + x3.y * c23,
                sv.z * p2 + x0.z * c20 + x1.z * c21 + x2.z * c22 + x3.z * c23,
                sv.w * p2 + x0.w * c20 + x1.w * c21 + x2.w * c22 + x3.w * c23);
            h3[i] = make_float4(
                sv.x * p3 + x0.x * c30 + x1.x * c31 + x2.x * c32 + x3.x * c33,
                sv.y * p3 + x0.y * c30 + x1.y * c31 + x2.y * c32 + x3.y * c33,
                sv.z * p3 + x0.z * c30 + x1.z * c31 + x2.z * c32 + x3.z * c33,
                sv.w * p3 + x0.w * c30 + x1.w * c31 + x2.w * c32 + x3.w * c33);
        }
    } else {
        for (int d = int(threadIdx.x); d < hidden; d += int(blockDim.x)) {
            const float x0 = ht[d], x1 = ht[hidden + d], x2 = ht[2 * hidden + d], x3 = ht[3 * hidden + d];
            const float sv = sb[d];
            ht[d]              = sv * p0 + x0 * c00 + x1 * c01 + x2 * c02 + x3 * c03;
            ht[hidden + d]     = sv * p1 + x0 * c10 + x1 * c11 + x2 * c12 + x3 * c13;
            ht[2 * hidden + d] = sv * p2 + x0 * c20 + x1 * c21 + x2 * c22 + x3 * c23;
            ht[3 * hidden + d] = sv * p3 + x0 * c30 + x1 * c31 + x2 * c32 + x3 * c33;
        }
    }
}

// --- WP4: fused hc_post (+ MoE tail) + multi-CTA hc_pre_norm (+ Q8_1 epilogue) ---------------------
// One launch replaces, for a decode / verify step of up to four tokens (hidden 2560; wider steps run the
// prologue fused and hc_pre_norm_kernel unchanged, see hc_pre_norm_fused):
//   add_fixed + moe_combine_replace + add_f32 + add_effort_steer + hc_post_inplace + hc_pre_norm
//   + quantize_vector_activation
// with the same float operations in the same order, so every output is bit-identical:
//  * the tail terms (2^-32 fixed sum + optional CPU products, shared output, effort steer) are computed
//    per element with the statements of the kernels they replace, then fed to the hc_post statements
//    (FMUL + four FFMA in stream order, written with explicit intrinsics after the SASS of
//    hc_post_inplace_kernel);
//  * hc_pre_norm_kernel's 256 "virtual threads" keep their exact accumulation (element i = v + 256 j,
//    j ascending, fmaf chains as written) and its warp_sum + sequential 8-warp reduction, but the 17
//    mix rows are split over CTAs of one token (rows_per_cta rows each; CTA 0 also takes the sum of
//    squares): one SM's L2 port, not DRAM, is what bounds the 388 KB scan (10 us with everything in L2,
//    measured), so one CTA per token is the slow shape. The last CTA to arrive (atomic counter,
//    self-resetting) gathers the 18 totals, runs the Helmert chart / sigmoids / collapse + RMSNorm exactly
//    as before and writes h, post, comb;
//  * the planar q8_1 activation of norm_bf16 (what gguf::quantize_vector_activation writes) is produced in
//    the same kernel from shared memory, one lane per 32-value block: the block maximum (exact in any order),
//    the block sum as the butterfly's own tree (quantize_q8_1_value adds lane l and l ^ 16, then ^ 8, ^ 4,
//    ^ 2, ^ 1, every lane ending with the same bits) and ops::gguf::q8_1_scale / q8_1_round's arithmetic.
// Every CTA of a token reads h / post / comb / the tail inputs before it arrives and only the last CTA writes
// h, post, comb, so the in-place update is race free.
// Pattern: hc_post + hc_pre fusion (pending write + read) after iamwavecut/ninfer-all@60c6a287b:
// src/ops/hyper_connection/hyper_connection.cu (Apache-2.0) and krafton-ai/llama.cpp@c7997d43a:
// ggml/src/ggml-cuda/raon-hc-fuse.cu (MIT), whose raon_hc_* kernels Raon's own hc kernels derive from;
// the arithmetic is Raon's (unchanged). The q8_1 values are ops/linear/gguf/q8_1_value.cuh's.
constexpr int kHcHidden  = 2560;
constexpr int kHcCols    = 4 * kHcHidden; // 10240
constexpr int kHcRows    = 17;
constexpr int kHcThreads = 256;
constexpr int kHcIters   = kHcCols / 4 / kHcThreads; // 10 float4 per virtual thread
static_assert(kHcCols % (4 * kHcThreads) == 0 && kHcIters == 10);

struct HcFusedArgs {
    float* h;
    const __nv_bfloat16* fn;
    const float* scale;
    const float* base;
    const float* norm_w;
    float mhc_eps, rms_eps, post_mag;
    float* post;
    float* comb;
    __nv_bfloat16* norm_bf16;
    float* norm_f32;
    ops::gguf::Q8Sink q8;
    // prologue inputs
    const float* sub_out;                    // Mode 1
    const unsigned long long* fixed;         // Mode 2: 2^-32 fixed-point sums
    const unsigned long long* products;      // optional CPU expert products
    const std::int32_t* cpu_flag;
    const float* shared;
    const float* steer;
    const float* alphas;
    float* partials;                         // [T][18]
    unsigned int* counters;                  // [T], zero between launches
    int tokens;
    int rows_per_cta;
};

// ops::gguf::quantize_q8_1_value for N values of one lane (one 32-value block each) with the N shuffle
// chains issued together so their latencies overlap (the idea of quantize_q8_1_pairs in q8_1_value.cuh,
// for single values): the same operations per value in the same order, hence the same bytes. Value n of
// the lane is element `first + 256 n` of column `column` (k values a column); every lane of the warp takes
// part.
template <int N>
__device__ __forceinline__ void hc_quantize_lockstep(const float (&x)[N], int first, int column,
                                                     std::int8_t* __restrict__ qs,
                                                     half2* __restrict__ ds, int k, int stride) {
    float amax[N];
#pragma unroll
    for (int n = 0; n < N; ++n) { amax[n] = fabsf(x[n]); }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            amax[n] = fmaxf(amax[n], __shfl_xor_sync(0xffffffffu, amax[n], offset, 32));
        }
    }
    float sum[N];
    std::int8_t q[N];
    float d[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        d[n] = ops::gguf::q8_1_scale(amax[n]);
        std::int8_t unused;
        ops::gguf::q8_1_round<true>(x[n], x[n], amax[n], d[n], q[n], unused);
        sum[n] = x[n];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int n = 0; n < N; ++n) { sum[n] += __shfl_xor_sync(0xffffffffu, sum[n], offset, 32); }
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        const int i = first + stride * n;
        qs[std::int64_t(column) * k + i] = q[n];
        if (i % 32 == 0) { ds[std::int64_t(column) * (k / 32) + i / 32] = make_half2(d[n], sum[n]); }
    }
}

// The new h of the four streams for float4 column i, from the old four and the sub-block output sv:
// hc_post_inplace_kernel's statements.
__device__ __forceinline__ void hc_post_mix(const float4 x0, const float4 x1, const float4 x2,
                                            const float4 x3, const float4 sv, const float* pt,
                                            const float* ct, float4& n0, float4& n1, float4& n2,
                                            float4& n3) {
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0], c01 = ct[4], c02 = ct[8],  c03 = ct[12];
    const float c10 = ct[1], c11 = ct[5], c12 = ct[9],  c13 = ct[13];
    const float c20 = ct[2], c21 = ct[6], c22 = ct[10], c23 = ct[14];
    const float c30 = ct[3], c31 = ct[7], c32 = ct[11], c33 = ct[15];
    // sv * p, then x0..x3 FMAs in stream order: the SASS of hc_post_inplace_kernel (FMUL, 4 FFMA). Written
    // with explicit intrinsics so no fusion choice can differ between the two kernels.
    const auto mix = [](float sv, float p, float x0, float c0, float x1, float c1, float x2, float c2,
                        float x3, float c3) {
        float acc = __fmul_rn(sv, p);
        acc       = __fmaf_rn(x0, c0, acc);
        acc       = __fmaf_rn(x1, c1, acc);
        acc       = __fmaf_rn(x2, c2, acc);
        return __fmaf_rn(x3, c3, acc);
    };
    n0 = make_float4(mix(sv.x, p0, x0.x, c00, x1.x, c01, x2.x, c02, x3.x, c03),
                     mix(sv.y, p0, x0.y, c00, x1.y, c01, x2.y, c02, x3.y, c03),
                     mix(sv.z, p0, x0.z, c00, x1.z, c01, x2.z, c02, x3.z, c03),
                     mix(sv.w, p0, x0.w, c00, x1.w, c01, x2.w, c02, x3.w, c03));
    n1 = make_float4(mix(sv.x, p1, x0.x, c10, x1.x, c11, x2.x, c12, x3.x, c13),
                     mix(sv.y, p1, x0.y, c10, x1.y, c11, x2.y, c12, x3.y, c13),
                     mix(sv.z, p1, x0.z, c10, x1.z, c11, x2.z, c12, x3.z, c13),
                     mix(sv.w, p1, x0.w, c10, x1.w, c11, x2.w, c12, x3.w, c13));
    n2 = make_float4(mix(sv.x, p2, x0.x, c20, x1.x, c21, x2.x, c22, x3.x, c23),
                     mix(sv.y, p2, x0.y, c20, x1.y, c21, x2.y, c22, x3.y, c23),
                     mix(sv.z, p2, x0.z, c20, x1.z, c21, x2.z, c22, x3.z, c23),
                     mix(sv.w, p2, x0.w, c20, x1.w, c21, x2.w, c22, x3.w, c23));
    n3 = make_float4(mix(sv.x, p3, x0.x, c30, x1.x, c31, x2.x, c32, x3.x, c33),
                     mix(sv.y, p3, x0.y, c30, x1.y, c31, x2.y, c32, x3.y, c33),
                     mix(sv.z, p3, x0.z, c30, x1.z, c31, x2.z, c32, x3.z, c33),
                     mix(sv.w, p3, x0.w, c30, x1.w, c31, x2.w, c32, x3.w, c33));
}

// The MoE tail of four consecutive elements (float4 column i of token t): add_fixed (CPU products when
// flagged) -> moe_combine_replace -> add_f32 (shared) -> add_effort_steer, the statements of those
// kernels per element, with 16-byte loads. Split in two so a caller can issue every load of several
// columns before any arithmetic (each load is a full L2 round trip).
struct HcTailRaw {
    ulonglong2 u0, u1, q0, q1;
    float4 sh, st;
};
__device__ __forceinline__ void hc_tail_load(const HcFusedArgs& a, int t, int i, bool add_cpu,
                                             HcTailRaw& r) {
    const std::int64_t base = std::int64_t(t) * kHcHidden + 4 * i;
    const auto* fx          = reinterpret_cast<const ulonglong2*>(a.fixed + base);
    r.u0 = fx[0];
    r.u1 = fx[1];
    if (add_cpu) {
        const auto* pr = reinterpret_cast<const ulonglong2*>(a.products + base);
        r.q0 = pr[0];
        r.q1 = pr[1];
    }
    r.sh = *reinterpret_cast<const float4*>(a.shared + base);
    if (a.steer != nullptr) {
        // scalar loads: the steer vector is a weight blob with no 16-byte alignment guarantee
        r.st = make_float4(a.steer[4 * i], a.steer[4 * i + 1], a.steer[4 * i + 2], a.steer[4 * i + 3]);
    }
}
__device__ __forceinline__ float4 hc_tail_finish(const HcFusedArgs& a, bool add_cpu, float alpha,
                                                 const HcTailRaw& r) {
    ulonglong2 u0 = r.u0, u1 = r.u1;
    if (add_cpu) {
        u0.x += r.q0.x; u0.y += r.q0.y; u1.x += r.q1.x; u1.y += r.q1.y;
    }
    const auto cvt = [](unsigned long long u) {
        return static_cast<float>(static_cast<double>(static_cast<std::int64_t>(u)) *
                                  (1.0 / 4294967296.0));
    };
    float4 y = make_float4(cvt(u0.x), cvt(u0.y), cvt(u1.x), cvt(u1.y));
    y.x += r.sh.x; y.y += r.sh.y; y.z += r.sh.z; y.w += r.sh.w;
    if (a.steer != nullptr && alpha != 0.0F) {
        y.x = fmaf(alpha, r.st.x, y.x); y.y = fmaf(alpha, r.st.y, y.y);
        y.z = fmaf(alpha, r.st.z, y.z); y.w = fmaf(alpha, r.st.w, y.w);
    }
    return y;
}

// One float4 column of the prologue, loaded: the old four streams and the sub-block output (or its raw tail
// terms).
template <int Mode>
struct HcColumn {
    float4 x0, x1, x2, x3, sv;
    HcTailRaw raw;
};
template <int Mode>
__device__ __forceinline__ void hc_column_load(const HcFusedArgs& a, int t, int i, bool add_cpu,
                                               HcColumn<Mode>& c) {
    const float* ht = a.h + std::int64_t(t) * kHcCols;
    c.x0 = reinterpret_cast<const float4*>(ht)[i];
    c.x1 = reinterpret_cast<const float4*>(ht + kHcHidden)[i];
    c.x2 = reinterpret_cast<const float4*>(ht + 2 * kHcHidden)[i];
    c.x3 = reinterpret_cast<const float4*>(ht + 3 * kHcHidden)[i];
    if constexpr (Mode == 1) {
        c.sv = reinterpret_cast<const float4*>(a.sub_out + std::int64_t(t) * kHcHidden)[i];
    } else {
        hc_tail_load(a, t, i, add_cpu, c.raw);
    }
}
template <int Mode>
__device__ __forceinline__ void hc_column_mix(const HcFusedArgs& a, const HcColumn<Mode>& c,
                                              const float* pt, const float* ct, bool add_cpu,
                                              float alpha, float4& n0, float4& n1, float4& n2,
                                              float4& n3) {
    float4 sv;
    if constexpr (Mode == 1) { sv = c.sv; } else { sv = hc_tail_finish(a, add_cpu, alpha, c.raw); }
    hc_post_mix(c.x0, c.x1, c.x2, c.x3, sv, pt, ct, n0, n1, n2, n3);
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// Mode 0: no prologue (h as is); 1: hc_post with a given sub-block output; 2: hc_post with the MoE tail.
// The new h of the whole token into shared memory (the same bytes in every CTA of the token).
template <int Mode>
__device__ __forceinline__ void hc_prologue(const HcFusedArgs& a, int t, float4* __restrict__ hs4,
                                            int tid) {
    constexpr int kH4 = kHcHidden / 4;
    if constexpr (Mode == 0) {
        const float4* g4 = reinterpret_cast<const float4*>(a.h + std::int64_t(t) * kHcCols);
        float4 v[kHcIters];
#pragma unroll
        for (int j = 0; j < kHcIters; ++j) { v[j] = g4[tid + kHcThreads * j]; }
#pragma unroll
        for (int j = 0; j < kHcIters; ++j) { hs4[tid + kHcThreads * j] = v[j]; }
    } else {
        const float* pt = a.post + std::int64_t(t) * 4;
        const float* ct = a.comb + std::int64_t(t) * 16;
        bool add_cpu = false;
        float alpha  = 0.0F;
        if constexpr (Mode == 2) {
            add_cpu = a.products != nullptr && (a.cpu_flag == nullptr || *a.cpu_flag != 0);
            alpha   = a.alphas != nullptr ? a.alphas[t] : 0.0F;
        }
        constexpr int kSlots = (kH4 + kHcThreads - 1) / kHcThreads; // 3
        HcColumn<Mode> col[kSlots];
#pragma unroll
        for (int k = 0; k < kSlots; ++k) {
            const int i = tid + kHcThreads * k;
            if (i < kH4) { hc_column_load<Mode>(a, t, i, add_cpu, col[k]); }
        }
#pragma unroll
        for (int k = 0; k < kSlots; ++k) {
            const int i = tid + kHcThreads * k;
            if (i < kH4) {
                float4 n0, n1, n2, n3;
                hc_column_mix<Mode>(a, col[k], pt, ct, add_cpu, alpha, n0, n1, n2, n3);
                hs4[i]           = n0;
                hs4[kH4 + i]     = n1;
                hs4[2 * kH4 + i] = n2;
                hs4[3 * kH4 + i] = n3;
            }
        }
    }
}

template <int Mode, int R>
__global__ void __launch_bounds__(kHcThreads) hc_fused_kernel(HcFusedArgs a) {
    __shared__ __align__(16) float hs[kHcCols];
    __shared__ float s_red[R + 1][8];
    __shared__ float s_tot[18];
    __shared__ float s_sb[21];
    __shared__ float s_mix[17];
    __shared__ float s_pre[4];
    __shared__ float s_z[9];
    __shared__ float s_r[12];
    __shared__ float s_rt[12];
    __shared__ float s_e[16];
    __shared__ float s_neg[16];
    __shared__ float s_rms_inv;
    __shared__ float s_norm[8];
    __shared__ float s_amax[80];
    __shared__ float s_dq[80];
    __shared__ float s_rq[80];
    __shared__ int s_slow; // a q8_1 block with 0 < max < 2^-112 exists (never for real activations)
    __shared__ bool s_last;
    const int t    = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    auto* hs4      = reinterpret_cast<float4*>(hs);

    // 0. L2 prefetches (one warp issues them, so the others go straight to phase A): this CTA's mix rows of fn,
    //    and, from CTA 0, the norm weights and chart constants the last CTA will need. Plain loads here would
    //    sit in front of phase A's loads in the SM's miss queue and delay them by a DRAM round trip.
    const int m0    = int(blockIdx.x) * R;
    const int nrows = min(R, kHcRows - m0);
    if (warp == 7) {
        const char* rowp = reinterpret_cast<const char*>(a.fn + std::int64_t(m0) * kHcCols);
        for (int l = lane; l < nrows * (kHcCols * 2 / 128); l += 32) { prefetch_l2(rowp + l * 128); }
        if (blockIdx.x == 0) {
            for (int l = lane; l < kHcHidden * 4 / 128; l += 32) {
                prefetch_l2(reinterpret_cast<const char*>(a.norm_w) + l * 128);
            }
            if (lane == 0) {
                prefetch_l2(a.scale);
                prefetch_l2(a.base);
                prefetch_l2(a.base + 16);
            }
        }
    }
    if (tid == 0) { s_slow = 0; }

    // A. new h (prologue) or h itself into shared memory; the same bytes every CTA of the token computes.
    hc_prologue<Mode>(a, t, hs4, tid);
    __syncthreads();

    // B. this CTA's mix rows (and, for CTA 0, the sum of squares) over h in hc_pre_norm_kernel's order.
    const bool do_sq = blockIdx.x == 0;
    float sq = 0.0F;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { acc[r] = 0.0F; }
    uint2 fv[kHcIters][R]; // every fn load first (one L2 round trip), then the FMAs
#pragma unroll
    for (int j = 0; j < kHcIters; ++j) {
        const int col = (tid + kHcThreads * j) << 2;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            fv[j][r] = (r < nrows)
                           ? *reinterpret_cast<const uint2*>(a.fn + std::int64_t(m0 + r) * kHcCols + col)
                           : make_uint2(0U, 0U);
        }
    }
#pragma unroll
    for (int j = 0; j < kHcIters; ++j) {
        const int i     = tid + kHcThreads * j;
        const float4 hv = hs4[i];
        if (do_sq) { sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sq)))); }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nrows) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fv[j][r].x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fv[j][r].y));
                acc[r] = fmaf(f0.x, hv.x, fmaf(f0.y, hv.y, fmaf(f1.x, hv.z, fmaf(f1.y, hv.w, acc[r]))));
            }
        }
    }
    if (do_sq) {
        sq = warp_sum(sq);
        if (lane == 0) { s_red[R][warp] = sq; }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nrows) {
            const float vm = warp_sum(acc[r]);
            if (lane == 0) { s_red[r][warp] = vm; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float* part = a.partials + std::int64_t(t) * 18;
        if (do_sq) {
            float tot = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) { tot += s_red[R][w]; }
            part[0] = tot;
        }
        for (int r = 0; r < nrows; ++r) {
            float tot = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) { tot += s_red[r][w]; }
            part[1 + m0 + r] = tot;
        }
        __threadfence();
        const unsigned int prev = atomicAdd(a.counters + t, 1U);
        s_last = prev == gridDim.x - 1U;
    }
    __syncthreads();
    if (!s_last) { return; }
    __threadfence();
    // The last CTA: the partials come from L2 (one round trip), while the new h goes out.
    float ld_part = 0.0F;
    if (tid < 18) { ld_part = __ldcg(a.partials + std::int64_t(t) * 18 + tid); }
    float ld_sb = 0.0F;
    if (tid >= 32 && tid < 32 + 21) { ld_sb = tid < 32 + 4 ? a.scale[tid - 32] : a.base[tid - 32 - 4]; }
    float nw[kHcHidden / kHcThreads];
#pragma unroll
    for (int j = 0; j < kHcHidden / kHcThreads; ++j) { nw[j] = a.norm_w[tid + kHcThreads * j]; }
    if (tid == 0) { a.counters[t] = 0U; } // every CTA of this token has arrived
    if (tid < 18) { s_tot[tid] = ld_part; }
    if (tid >= 32 && tid < 32 + 21) { s_sb[tid - 32] = ld_sb; }
    __syncthreads();
    // The new h goes out from warps 1-7 while warp 0 computes the chart below (the store path of one SM takes
    // ~1300 cycles for 40 KB, which would otherwise sit in front of the barrier). Every other CTA of this token
    // has finished reading the old h (they arrived), and this CTA's shared copy is not touched until block_sum.
    if constexpr (Mode != 0) {
        if (warp != 0) {
            auto* g4 = reinterpret_cast<float4*>(a.h + std::int64_t(t) * kHcCols);
            for (int i = tid - 32; i < kHcCols / 4; i += kHcThreads - 32) { g4[i] = hs4[i]; }
        }
    }

    // C. Helmert chart etc. from the 18 totals (hc_pre_norm_kernel), one warp, no block barriers.
    const int ncols = kHcCols;
    const float* scale = s_sb;      // [4]
    const float* base  = s_sb + 4;  // [17]
    if (warp == 0) {
        if (tid == 0) {
            const float rms = sqrtf(s_tot[0] / float(ncols) + a.mhc_eps);
            s_rms_inv       = 1.0F / rms;
        }
        __syncwarp();
        if (tid < 17) { s_mix[tid] = s_tot[tid + 1] * s_rms_inv; }
        __syncwarp();
        if (tid < 4) {
            s_pre[tid] = sigmoid_f(s_mix[tid] * scale[0] + base[tid]);
            a.post[std::int64_t(t) * 4 + tid] =
                a.post_mag * sigmoid_f(s_mix[4 + tid] * scale[1] + base[4 + tid]);
        }
        if (tid < 9) { s_z[tid] = s_mix[8 + tid] * scale[2] + base[8 + tid]; }
        __syncwarp();
        if (tid < 12) {
            const int m = tid % 4, n = tid / 4;
            s_r[tid] = fmaf(kHelmert[2 + m * 3], s_z[2 + n * 3],
                            fmaf(kHelmert[1 + m * 3], s_z[1 + n * 3],
                                 fmaf(kHelmert[0 + m * 3], s_z[0 + n * 3], 0.0F)));
        }
        __syncwarp();
        if (tid < 12) {
            const int i0 = tid % 3, i1 = tid / 3;
            s_rt[tid] = s_r[i1 + i0 * 4];
        }
        __syncwarp();
        if (tid < 16) {
            const int m = tid % 4, n = tid / 4;
            const float ev = fmaf(kHelmert[2 + m * 3], s_rt[2 + n * 3],
                                  fmaf(kHelmert[1 + m * 3], s_rt[1 + n * 3],
                                       fmaf(kHelmert[0 + m * 3], s_rt[0 + n * 3], 0.0F)));
            s_e[tid]          = ev;
            const float chart = (m == n ? 0.625F : 0.125F);
            s_neg[tid]        = -(ev / chart);
        }
        __syncwarp();
        if (tid < 16) {
            float rho = 0.0F;
#pragma unroll
            for (int i = 0; i < 16; ++i) { rho = fmaxf(rho, s_neg[i]); }
            rho += 1.0F;
            const int m       = tid % 4, n = tid / 4;
            const float chart = (m == n ? 0.625F : 0.125F);
            const float ident = (m == n ? 1.0F : 0.0F);
            const float phi   = s_e[tid] / rho + chart;
            const float gamma = sigmoid_f(scale[3]);
            a.comb[std::int64_t(t) * 16 + tid] = ident + gamma * (phi - ident);
        }
    }
    __syncthreads();

    // D. Stream collapse + RMSNorm over hidden (virtual thread tid: d = tid + 256 j).
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float vv[kHcHidden / kHcThreads];
    float local_sq = 0.0F;
#pragma unroll
    for (int j = 0; j < kHcHidden / kHcThreads; ++j) {
        const int d = tid + kHcThreads * j;
        // hc_pre_norm_kernel's SASS: FMUL(p1, h1), FFMA(p0, h0, .), FFMA(p2, h2, .), FFMA(p3, h3, .)
        float v = __fmul_rn(p1, hs[kHcHidden + d]);
        v       = __fmaf_rn(p0, hs[d], v);
        v       = __fmaf_rn(p2, hs[2 * kHcHidden + d], v);
        v       = __fmaf_rn(p3, hs[3 * kHcHidden + d], v);
        vv[j]    = v;
        local_sq = fmaf(v, v, local_sq);
    }
    const float tot_sq = block_sum(local_sq, s_norm);
    const float inv    = rsqrtf(tot_sq / float(kHcHidden) + a.rms_eps);
    // D3a: the outputs; the bf16-rounded values (what quantize_vector_activation reads) go to shared memory
    // (h is dead after D1: every thread has passed block_sum's barriers), one 32-value q8_1 block a row of 33.
    float* xs = hs;
#pragma unroll
    for (int j = 0; j < kHcHidden / kHcThreads; ++j) {
        const int d   = tid + kHcThreads * j;
        const float y = vv[j] * inv * nw[j];
        const __nv_bfloat16 yb = __float2bfloat16(y);
        if (a.norm_bf16) { a.norm_bf16[std::int64_t(t) * kHcHidden + d] = yb; }
        if (a.norm_f32) { a.norm_f32[std::int64_t(t) * kHcHidden + d] = y; }
        xs[(j * 8 + warp) * 33 + lane] = __bfloat162float(yb);
    }
    if (a.q8.qs != nullptr) {
        if (a.q8.transposed) { __trap(); } // not used on this path (PTQ1_0 lane form)
        __syncthreads();
        // D3b: the 80 blocks' max and sum, one lane each, from shared memory (no shuffles). The maximum is exact
        // in any order; the sum is quantize_q8_1_value's xor butterfly written as the tree it computes
        // (offsets 16, 8, 4, 2, 1: x[l] + x[l + 16], then + the lane 8 on, ...), every lane ending with the same
        // bits.
        if (tid < 80) {
            const float* blk = xs + tid * 33;
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) { v[i] = blk[i]; }
            float amax = fabsf(v[0]);
#pragma unroll
            for (int i = 1; i < 32; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
            float s16[16], s8[8], s4[4];
#pragma unroll
            for (int i = 0; i < 16; ++i) { s16[i] = v[i] + v[i + 16]; }
#pragma unroll
            for (int i = 0; i < 8; ++i) { s8[i] = s16[i] + s16[i + 8]; }
#pragma unroll
            for (int i = 0; i < 4; ++i) { s4[i] = s8[i] + s8[i + 4]; }
            const float s2a = s4[0] + s4[2], s2b = s4[1] + s4[3];
            const float bsum = s2a + s2b;
            // The block's scale d = q8_1_scale(amax) and r = 1 / d (q8_1_round's reciprocal) once a block, so the
            // 32 values' loop below has neither a reciprocal (a subroutine call) nor a branch in it; the block's
            // (d, sum) pair is stored here.
            const float dq = ops::gguf::q8_1_scale(amax);
            s_amax[tid] = amax;
            s_dq[tid]   = dq;
            s_rq[tid]   = __frcp_rn(dq);
            a.q8.ds[std::int64_t(t) * (kHcHidden / 32) + tid] = make_half2(dq, bsum);
            if (amax != 0.0F && amax < 0x1p-112f) { atomicOr(&s_slow, 1); }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kHcHidden / kHcThreads; ++j) {
            const int b      = j * 8 + warp;
            const int d_idx  = tid + kHcThreads * j;
            const float amax = s_amax[b];
            const float dq   = s_dq[b];
            const float r    = s_rq[b];
            const float x    = xs[b * 33 + lane];
            // ops::gguf::q8_1_round<true> for one value (x0 = x1 = x), the fast case; a zero block gives 0.
            const float p = __fmul_rn(x, r);
            const float f = roundf(__fmaf_rn(__fmaf_rn(-p, dq, x), r, p));
            const std::int8_t q = amax == 0.0F ? std::int8_t(0) : static_cast<std::int8_t>(f);
            a.q8.qs[std::int64_t(t) * kHcHidden + d_idx] = q;
        }
        if (s_slow != 0) { // blocks with 0 < amax < 2^-112 divide, as q8_1_round does: redo those values
#pragma unroll 1
            for (int j = 0; j < kHcHidden / kHcThreads; ++j) {
                const int b      = j * 8 + warp;
                const float amax = s_amax[b];
                if (amax != 0.0F && amax < 0x1p-112f) {
                    const float x = xs[b * 33 + lane];
                    a.q8.qs[std::int64_t(t) * kHcHidden + tid + kHcThreads * j] =
                        static_cast<std::int8_t>(roundf(x / s_dq[b]));
                }
            }
        }
    }
}

// h <- hc_post(h, tail or sub_out) with no norm after it (tap layers, the last layer): the prologue of
// the fused kernel on its own, five CTAs of 128 columns each per token.
template <int Mode>
__global__ void __launch_bounds__(128) hc_post_tail_kernel(HcFusedArgs a) {
    constexpr int kH4 = kHcHidden / 4;
    const int t = int(blockIdx.y);
    float* ht   = a.h + std::int64_t(t) * kHcCols;
    const int i = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (i >= kH4) { return; }
    const float* pt = a.post + std::int64_t(t) * 4;
    const float* ct = a.comb + std::int64_t(t) * 16;
    bool add_cpu = false;
    float alpha  = 0.0F;
    if constexpr (Mode == 2) {
        add_cpu = a.products != nullptr && (a.cpu_flag == nullptr || *a.cpu_flag != 0);
        alpha   = a.alphas != nullptr ? a.alphas[t] : 0.0F;
    }
    HcColumn<Mode> col;
    hc_column_load<Mode>(a, t, i, add_cpu, col);
    float4 n0, n1, n2, n3;
    hc_column_mix<Mode>(a, col, pt, ct, add_cpu, alpha, n0, n1, n2, n3);
    reinterpret_cast<float4*>(ht)[i]                 = n0;
    reinterpret_cast<float4*>(ht + kHcHidden)[i]     = n1;
    reinterpret_cast<float4*>(ht + 2 * kHcHidden)[i] = n2;
    reinterpret_cast<float4*>(ht + 3 * kHcHidden)[i] = n3;
}

__global__ void hc_final_norm_kernel(const float* __restrict__ h, const float* __restrict__ norm_w,
                                     int hidden, float rms_eps, __nv_bfloat16* __restrict__ out) {
    const int t     = blockIdx.x;
    const int tid   = threadIdx.x;
    const float* ht = h + std::int64_t(t) * 4 * hidden;
    float sq        = 0.0F;
    for (int d = tid; d < hidden; d += blockDim.x) {
        const float m = 0.25F * (ht[d] + ht[hidden + d] + ht[2 * hidden + d] + ht[3 * hidden + d]);
        sq            = fmaf(m, m, sq);
    }
    __shared__ float smem[8];
    const float inv = rsqrtf(block_sum(sq, smem) / float(hidden) + rms_eps);
    for (int d = tid; d < hidden; d += blockDim.x) {
        const float m = 0.25F * (ht[d] + ht[hidden + d] + ht[2 * hidden + d] + ht[3 * hidden + d]);
        out[std::int64_t(t) * hidden + d] = __float2bfloat16(m * inv * norm_w[d]);
    }
}

__global__ void rms_rows_kernel(const float* __restrict__ x, std::int64_t x_stride, int n,
                                const float* __restrict__ w, float eps,
                                __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_f32) {
    const int t     = blockIdx.x;
    const float* xr = x + std::int64_t(t) * x_stride;
    float sq        = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { sq = fmaf(xr[i], xr[i], sq); }
    __shared__ float smem[8];
    const float inv = rsqrtf(block_sum(sq, smem) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float y = xr[i] * inv * w[i];
        if (out_bf16) { out_bf16[std::int64_t(t) * n + i] = __float2bfloat16(y); }
        if (out_f32) { out_f32[std::int64_t(t) * n + i] = y; }
    }
}

// --- RDA kernels ---
// Parallel 2D depthwise 1D conv (kernel=4) + SiLU for prefill (T > 8): bit-exact with serial scan!
// Note: state_in may alias state_out, so state_out is updated by a tiny 1D kernel right after.
__global__ void rda_conv_silu_2d_kernel(const float* __restrict__ x_in,
                                        const float* __restrict__ state_in,
                                        const float* __restrict__ conv_w, int tokens, int dim,
                                        float* __restrict__ x_out) {
    const int c  = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int t0 = int(blockIdx.y) * 8;
    if (c >= dim || t0 >= tokens) { return; }
    const float4 w = *reinterpret_cast<const float4*>(conv_w + std::int64_t(c) * 4);
    auto load_x = [&](int idx) -> float {
        if (idx < 0) { return state_in[std::int64_t(3 + idx) * dim + c]; }
        return x_in[std::int64_t(idx) * dim + c];
    };
    float s0 = load_x(t0 - 3);
    float s1 = load_x(t0 - 2);
    float s2 = load_x(t0 - 1);
    const int t_end = min(tokens, t0 + 8);
    for (int t = t0; t < t_end; ++t) {
        const float cur = x_in[std::int64_t(t) * dim + c];
        const float val = w.x * s0 + w.y * s1 + w.z * s2 + w.w * cur;
        x_out[std::int64_t(t) * dim + c] = silu_f(val);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

__global__ void rda_conv_state_tail_kernel(const float* __restrict__ x_in,
                                           const float* __restrict__ state_in, int tokens, int dim,
                                           float* __restrict__ state_out) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= dim) { return; }
    // Read all 3 values before writing (handles state_out == state_in cleanly).
    const float a0 = (tokens >= 3) ? x_in[std::int64_t(tokens - 3) * dim + c]
                                   : state_in[std::int64_t(tokens) * dim + c];
    const float a1 = (tokens >= 2) ? x_in[std::int64_t(tokens - 2) * dim + c]
                                   : state_in[std::int64_t(tokens + 1) * dim + c];
    const float a2 = (tokens >= 1) ? x_in[std::int64_t(tokens - 1) * dim + c]
                                   : state_in[std::int64_t(2) * dim + c];
    state_out[0 * std::int64_t(dim) + c] = a0;
    state_out[1 * std::int64_t(dim) + c] = a1;
    state_out[2 * std::int64_t(dim) + c] = a2;
}

__global__ void rda_conv_silu_kernel(const float* __restrict__ x_in,
                                     const float* __restrict__ state_in,
                                     const float* __restrict__ conv_w, int tokens, int dim,
                                     float* __restrict__ x_out, float* __restrict__ state_out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) { return; }
    const float w0 = conv_w[std::int64_t(c) * 4 + 0];
    const float w1 = conv_w[std::int64_t(c) * 4 + 1];
    const float w2 = conv_w[std::int64_t(c) * 4 + 2];
    const float w3 = conv_w[std::int64_t(c) * 4 + 3];
    float s0 = state_in[0 * std::int64_t(dim) + c];
    float s1 = state_in[1 * std::int64_t(dim) + c];
    float s2 = state_in[2 * std::int64_t(dim) + c];
    for (int t = 0; t < tokens; ++t) {
        const float cur = x_in[std::int64_t(t) * dim + c];
        const float val = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        x_out[std::int64_t(t) * dim + c] = silu_f(val);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    state_out[0 * std::int64_t(dim) + c] = s0;
    state_out[1 * std::int64_t(dim) + c] = s1;
    state_out[2 * std::int64_t(dim) + c] = s2;
}

// The three q/k/v causal convolutions of a layer in one launch (tokens <= 8): block b of
// ceil(dim / 256) per stream takes stream b / blocks, each thread one channel exactly as
// rda_conv_silu_kernel does, so every output and state is that kernel's bit for bit.
__global__ void rda_conv_silu3_kernel(RdaConv3 a, int tokens, int dim, int blocks_per_stream) {
    const int stream_id = int(blockIdx.x) / blocks_per_stream;
    const int c         = (int(blockIdx.x) - stream_id * blocks_per_stream) * blockDim.x + threadIdx.x;
    if (c >= dim) { return; }
    const float* __restrict__ x_in     = a.x_in[stream_id];
    const float* __restrict__ state_in = a.state_in[stream_id];
    const float* __restrict__ conv_w   = a.conv_w[stream_id];
    float* __restrict__ x_out          = a.x_out[stream_id];
    float* __restrict__ state_out      = a.state_out[stream_id];
    const float w0 = conv_w[std::int64_t(c) * 4 + 0];
    const float w1 = conv_w[std::int64_t(c) * 4 + 1];
    const float w2 = conv_w[std::int64_t(c) * 4 + 2];
    const float w3 = conv_w[std::int64_t(c) * 4 + 3];
    float s0 = state_in[0 * std::int64_t(dim) + c];
    float s1 = state_in[1 * std::int64_t(dim) + c];
    float s2 = state_in[2 * std::int64_t(dim) + c];
    for (int t = 0; t < tokens; ++t) {
        const float cur = x_in[std::int64_t(t) * dim + c];
        const float val = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        x_out[std::int64_t(t) * dim + c] = silu_f(val);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    state_out[0 * std::int64_t(dim) + c] = s0;
    state_out[1 * std::int64_t(dim) + c] = s1;
    state_out[2 * std::int64_t(dim) + c] = s2;
}

__global__ void rda_conv_commit_kernel(float* __restrict__ state, const float* __restrict__ raw_x,
                                       int kept, int dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) { return; }
    float s0 = state[0 * std::int64_t(dim) + c];
    float s1 = state[1 * std::int64_t(dim) + c];
    float s2 = state[2 * std::int64_t(dim) + c];
    for (int t = 0; t < kept; ++t) {
        s0 = s1;
        s1 = s2;
        s2 = raw_x[std::int64_t(t) * dim + c];
    }
    state[0 * std::int64_t(dim) + c] = s0;
    state[1 * std::int64_t(dim) + c] = s1;
    state[2 * std::int64_t(dim) + c] = s2;
}

// rda_conv_commit_kernel over `gridDim.y` state sets at once (WP6): set s is states + s * 3 * dim
// with raw inputs raw + s * raw_stride; the same per-channel loop, so every state element gets the
// bits the one-set launches gave it.
__global__ void rda_conv_commit_sets_kernel(float* __restrict__ states,
                                            const float* __restrict__ raw, int kept, int dim,
                                            std::int64_t raw_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) { return; }
    float* state       = states + std::int64_t(blockIdx.y) * 3 * dim;
    const float* raw_x = raw + std::int64_t(blockIdx.y) * raw_stride;
    float s0           = state[0 * std::int64_t(dim) + c];
    float s1           = state[1 * std::int64_t(dim) + c];
    float s2           = state[2 * std::int64_t(dim) + c];
    for (int t = 0; t < kept; ++t) {
        s0 = s1;
        s1 = s2;
        s2 = raw_x[std::int64_t(t) * dim + c];
    }
    state[0 * std::int64_t(dim) + c] = s0;
    state[1 * std::int64_t(dim) + c] = s1;
    state[2 * std::int64_t(dim) + c] = s2;
}

__global__ void rda_prep_gates_and_norm_kernel(float* __restrict__ q, float* __restrict__ k,
                                               float* __restrict__ v,
                                               const float* __restrict__ fb_out,
                                               const float* __restrict__ dt_bias,
                                               const float* __restrict__ ssm_a,
                                               const float* __restrict__ beta_raw,
                                               const float* __restrict__ rda_raw, int heads,
                                               int head_dim, float gate_lb,
                                               float* __restrict__ g_out,
                                               float* __restrict__ beta_out) {
    const int th   = blockIdx.x;
    const int t    = th / heads;
    const int h    = th % heads;
    const int d    = threadIdx.x; // 128 threads = head_dim
    const std::int64_t off = (std::int64_t(t) * heads + h) * head_dim + d;
    const int bh           = t * heads + h;

    // 1. Per-head-per-dim decay gate log_alpha
    const float u      = (fb_out[off] + dt_bias[h * head_dim + d]) * (-ssm_a[h]);
    g_out[off]         = gate_lb * sigmoid_f(u);

    // 2. Erase/write ratio folded into V, plus beta = sigmoid(beta_raw)
    const float br     = beta_raw[bh];
    const float rr     = rda_raw[bh];
    const float erase  = softplus_f(-br);
    const float write  = softplus_f(-(br + rr));
    const float ratio  = expf(erase - write);
    v[off]            *= ratio;
    if (d == 0) { beta_out[bh] = sigmoid_f(br); }

    // 3. L2-norm Q and K per head (eps = 1e-6, exact HF F.normalize / ggml_l2_norm)
    const float qv = q[off];
    const float kv = k[off];
    __shared__ float sq[4], sk[4];
    const float q_sum = block_sum(qv * qv, sq);
    const float k_sum = block_sum(kv * kv, sk);
    q[off]            = qv / fmaxf(sqrtf(q_sum), 1e-6F);
    k[off]            = kv / fmaxf(sqrtf(k_sum), 1e-6F);
}

// Exact port of krafton-ai/llama.cpp ggml/src/ggml-cuda/gated_delta_net.cu (S_v=128, KDA=true).
// 4 warps/CTA, 4 cols/warp, 8 lanes/col -> 16 rows/lane held in registers across all `tokens`.
__global__ void __launch_bounds__(128, 2)
rda_recurrence_kda128_kernel(const float* __restrict__ q, const float* __restrict__ k,
                             const float* __restrict__ v, const float* __restrict__ g,
                             const float* __restrict__ beta, const float* __restrict__ curr_state,
                             float* __restrict__ attn_out, float* __restrict__ next_state,
                             int tokens, int heads) {
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 32 / cols_per_warp; // 8
    constexpr int rows_per_lane = S_v / lanes_per_col; // 16
    constexpr float scale       = 0.08838834764831845F; // 1 / sqrt(128)

    const int h           = blockIdx.x;
    const int col_group   = blockIdx.y; // 0..7 (8 CTAs per head * 16 cols/CTA = 128 cols)
    const int lane        = threadIdx.x; // 0..31
    const int warp        = threadIdx.y; // 0..3
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane % lanes_per_col;
    const int col         = (col_group * 4 + warp) * cols_per_warp + col_in_warp;

    const std::int64_t state_off = std::int64_t(h) * S_v * S_v + std::int64_t(col) * S_v;
    const float* s_in            = curr_state + state_off;
    float* s_out                 = next_state + state_off;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = s_in[r * lanes_per_col + lane_in_col];
    }

    for (int t = 0; t < tokens; ++t) {
        const std::int64_t th_off = (std::int64_t(t) * heads + h) * S_v;
        const float* q_t          = q + th_off;
        const float* k_t          = k + th_off;
        const float* v_t          = v + th_off;
        const float* g_t          = g + th_off;
        const float beta_val      = beta[t * heads + h];

        float k_reg[rows_per_lane], q_reg[rows_per_lane], exp_g[rows_per_lane];
        float kv_shard = 0.0F;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r]    = k_t[i];
            q_reg[r]    = q_t[i];
            exp_g[r]    = expf(g_t[i]);
            kv_shard    = fmaf(exp_g[r] * s_shard[r], k_reg[r], kv_shard);
        }
#pragma unroll
        for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
            kv_shard += __shfl_xor_sync(0xffffffffU, kv_shard, off, lanes_per_col);
        }
        const float delta_col = (v_t[col] - kv_shard) * beta_val;

        float attn_partial = 0.0F;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r]   = fmaf(exp_g[r], s_shard[r], k_reg[r] * delta_col);
            attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial);
        }
#pragma unroll
        for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
            attn_partial += __shfl_xor_sync(0xffffffffU, attn_partial, off, lanes_per_col);
        }
        if (attn_out && lane_in_col == 0) { attn_out[th_off + col] = attn_partial * scale; }
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_out[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

// Bit-exact shared-memory tiled KDA recurrence (BT=16): stages q, k, exp(g), v, beta ONCE per CTA
// so expf(g) and global loads of q/k/g drop by 16x with 0.000000000 difference vs kda128_kernel.
template <int BT>
__global__ void __launch_bounds__(128, 2)
rda_recurrence_kda128_smem_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                  const float* __restrict__ v, const float* __restrict__ g,
                                  const float* __restrict__ beta,
                                  const float* __restrict__ curr_state,
                                  float* __restrict__ attn_out, float* __restrict__ next_state,
                                  int tokens, int heads) {
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 32 / cols_per_warp; // 8
    constexpr int rows_per_lane = S_v / lanes_per_col; // 16
    constexpr float scale       = 0.08838834764831845F;

    const int h           = blockIdx.x;
    const int col_group   = blockIdx.y;
    const int lane        = threadIdx.x;
    const int warp        = threadIdx.y;
    const int tid         = warp * 32 + lane; // 0..127
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane % lanes_per_col;
    const int col0        = col_group * 16;
    const int local_col   = warp * cols_per_warp + col_in_warp;
    const int col         = col0 + local_col;

    const std::int64_t state_off = std::int64_t(h) * S_v * S_v + std::int64_t(col) * S_v;
    const float* s_in            = curr_state + state_off;
    float* s_out                 = next_state + state_off;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = s_in[r * lanes_per_col + lane_in_col];
    }

    __shared__ float s_q[BT][S_v];
    __shared__ float s_k[BT][S_v];
    __shared__ float s_eg[BT][S_v];
    __shared__ float s_v[BT][16];
    __shared__ float s_beta[BT];

    for (int t0 = 0; t0 < tokens; t0 += BT) {
        const int cnt = min(BT, tokens - t0);
        for (int b = 0; b < cnt; ++b) {
            const std::int64_t th_off = (std::int64_t(t0 + b) * heads + h) * S_v;
            s_q[b][tid]               = __ldg(&q[th_off + tid]);
            s_k[b][tid]               = __ldg(&k[th_off + tid]);
            s_eg[b][tid]              = expf(__ldg(&g[th_off + tid]));
            if (tid < 16) { s_v[b][tid] = __ldg(&v[th_off + col0 + tid]); }
            if (tid == 0) { s_beta[b] = __ldg(&beta[(t0 + b) * heads + h]); }
        }
        __syncthreads();

        for (int b = 0; b < cnt; ++b) {
            const float* qt      = s_q[b];
            const float* kt      = s_k[b];
            const float* egt     = s_eg[b];
            const float beta_val = s_beta[b];

            float k_reg[rows_per_lane], eg_reg[rows_per_lane];
            float kv_shard = 0.0F;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r]    = kt[i];
                eg_reg[r]   = egt[i];
                kv_shard    = fmaf(eg_reg[r] * s_shard[r], k_reg[r], kv_shard);
            }
#pragma unroll
            for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
                kv_shard += __shfl_xor_sync(0xffffffffU, kv_shard, off, lanes_per_col);
            }
            const float delta_col = (s_v[b][local_col] - kv_shard) * beta_val;

            float attn_partial = 0.0F;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i  = r * lanes_per_col + lane_in_col;
                s_shard[r]   = fmaf(eg_reg[r], s_shard[r], k_reg[r] * delta_col);
                attn_partial = fmaf(s_shard[r], qt[i], attn_partial);
            }
#pragma unroll
            for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
                attn_partial += __shfl_xor_sync(0xffffffffU, attn_partial, off, lanes_per_col);
            }
            if (attn_out && lane_in_col == 0) {
                const std::int64_t th_off = (std::int64_t(t0 + b) * heads + h) * S_v;
                attn_out[th_off + col]    = attn_partial * scale;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_out[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

// Conditional exact FP32 fallback (zero-sync device-side guard for chunked WY FP16-TC).
template <int BT>
__global__ void __launch_bounds__(128, 2)
rda_recurrence_kda128_smem_if_flag_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, const float* __restrict__ g,
                                          const float* __restrict__ beta,
                                          const float* __restrict__ curr_state,
                                          float* __restrict__ attn_out,
                                          float* __restrict__ next_state, int tokens, int heads,
                                          const int* __restrict__ flag) {
    if (*flag == 0) { return; }
    constexpr int S_v           = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 32 / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    constexpr float scale       = 0.08838834764831845F;

    const int h           = blockIdx.x;
    const int col_group   = blockIdx.y;
    const int lane        = threadIdx.x;
    const int warp        = threadIdx.y;
    const int tid         = warp * 32 + lane;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane % lanes_per_col;
    const int col0        = col_group * 16;
    const int local_col   = warp * cols_per_warp + col_in_warp;
    const int col         = col0 + local_col;

    const std::int64_t state_off = std::int64_t(h) * S_v * S_v + std::int64_t(col) * S_v;
    const float* s_in            = curr_state + state_off;
    float* s_out                 = next_state + state_off;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = s_in[r * lanes_per_col + lane_in_col];
    }

    __shared__ float s_q[BT][S_v];
    __shared__ float s_k[BT][S_v];
    __shared__ float s_eg[BT][S_v];
    __shared__ float s_v[BT][16];
    __shared__ float s_beta[BT];

    for (int t0 = 0; t0 < tokens; t0 += BT) {
        const int cnt = min(BT, tokens - t0);
        for (int b = 0; b < cnt; ++b) {
            const std::int64_t th_off = (std::int64_t(t0 + b) * heads + h) * S_v;
            s_q[b][tid]               = __ldg(&q[th_off + tid]);
            s_k[b][tid]               = __ldg(&k[th_off + tid]);
            s_eg[b][tid]              = expf(__ldg(&g[th_off + tid]));
            if (tid < 16) { s_v[b][tid] = __ldg(&v[th_off + col0 + tid]); }
            if (tid == 0) { s_beta[b] = __ldg(&beta[(t0 + b) * heads + h]); }
        }
        __syncthreads();
        for (int b = 0; b < cnt; ++b) {
            float k_reg[rows_per_lane], eg_reg[rows_per_lane];
            float kv_shard = 0.0F;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r]    = s_k[b][i];
                eg_reg[r]   = s_eg[b][i];
                kv_shard    = fmaf(eg_reg[r] * s_shard[r], k_reg[r], kv_shard);
            }
#pragma unroll
            for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
                kv_shard += __shfl_xor_sync(0xffffffffU, kv_shard, off, lanes_per_col);
            }
            const float delta_col = (s_v[b][local_col] - kv_shard) * s_beta[b];
            float attn_partial    = 0.0F;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i  = r * lanes_per_col + lane_in_col;
                s_shard[r]   = fmaf(eg_reg[r], s_shard[r], k_reg[r] * delta_col);
                attn_partial = fmaf(s_shard[r], s_q[b][i], attn_partial);
            }
#pragma unroll
            for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
                attn_partial += __shfl_xor_sync(0xffffffffU, attn_partial, off, lanes_per_col);
            }
            if (attn_out && lane_in_col == 0) {
                attn_out[(std::int64_t(t0 + b) * heads + h) * S_v + col] = attn_partial * scale;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_out[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

// Chunked WY KDA (BT=16, D=128) for Turing sm_75 (adapted from NInfer gated_delta_net/chunked/).
// Stage 1: Single global read of g/k/q/v, exact FP32 midpoint-shifted L & M (zero overflow even
// at gate_lower_bound = -5.0), register-only unrolled (I+L) forward solve, 0 bytes stack frame.
__device__ __forceinline__ int swz2(int row, int col) {
    return (((col >> 3) ^ (row & 1)) << 3) | (col & 7);
}
__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, off); }
    return v;
}

__global__ void __launch_bounds__(128, 2)
rda_kda_chunk16_prep_kernel(const float* __restrict__ q, const float* __restrict__ k,
                            const float* __restrict__ v, const float* __restrict__ g,
                            const float* __restrict__ beta, int tokens, int heads, int n_chunks,
                            __half* __restrict__ w_k_out, __half* __restrict__ u0_out,
                            __half* __restrict__ q_beg_out, __half* __restrict__ k_end_out,
                            __half* __restrict__ m_out, float* __restrict__ g_end_out,
                            int* __restrict__ ovf_flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int BT       = 16;
    constexpr int D        = 128;
    constexpr float scale  = 0.08838834764831845F;
    constexpr float kLog2E = 1.4426950408889634074F;

    const int c                 = int(blockIdx.x);
    const int h                 = int(blockIdx.y);
    const int tid               = int(threadIdx.x);
    const int warp              = tid >> 5;
    const int lane              = tid & 31;
    const int t0                = c * BT;
    const int tn                = min(BT, tokens - t0);
    const std::int64_t hc       = std::int64_t(h) * n_chunks + c;
    const std::int64_t mat_base = hc * BT * D;

    __shared__ float s_kp[BT][D];
    __shared__ float s_km[BT][D];
    __shared__ float s_qp[BT][D];
    __shared__ float s_L[BT][BT + 1];
    __shared__ float s_beta[BT];

    if (tid < BT) {
        s_beta[tid] = (tid < tn) ? __ldg(&beta[(t0 + tid) * heads + h]) : 0.0F;
    }

    float G_reg[BT], k_reg[BT], q_reg[BT];
    float sum_g                   = 0.0F;
    float g_mid                   = 0.0F;
    const int mid_idx             = tn >> 1;
    const std::int64_t row_stride = std::int64_t(heads) * D;
    const std::int64_t base0      = (std::int64_t(t0) * heads + h) * D + tid;
#pragma unroll
    for (int b = 0; b < BT; ++b) {
        if (b < tn) {
            const std::int64_t off = base0 + std::int64_t(b) * row_stride;
            sum_g += __ldg(&g[off]);
            k_reg[b] = __ldg(&k[off]);
            q_reg[b] = __ldg(&q[off]) * scale;
        } else {
            k_reg[b] = 0.0F;
            q_reg[b] = 0.0F;
        }
        G_reg[b] = sum_g;
        if (b == mid_idx) { g_mid = sum_g; }
    }
    const float g_last = sum_g;
    bool ok            = (g_last >= -150.0F);
    auto exp2_f        = [](float x) {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    };
    const float eg_mid      = exp2_f(g_mid * kLog2E);
    const float eg_lm       = exp2_f((g_last - g_mid) * kLog2E);
    g_end_out[hc * D + tid] = eg_mid * eg_lm;
    __syncthreads();

#pragma unroll
    for (int b = 0; b < BT; ++b) {
        float ep = 0.0F, em = 0.0F;
        if (b < tn) {
            ep = exp2_f((G_reg[b] - g_mid) * kLog2E);
            em = __frcp_rn(ep);
        }
        const float kv = k_reg[b];
        const float qv = q_reg[b];
        s_kp[b][tid]   = kv * ep;
        s_km[b][tid]   = kv * em;
        s_qp[b][tid]   = qv * ep;
        const float ke = kv * (eg_lm * em);
        const float qb = qv * (ep * eg_mid);
        if (!(fabsf(ke) < 65504.0F && fabsf(qb) < 65504.0F)) { ok = false; }
        k_end_out[mat_base + b * D + tid] = __float2half_rn(ke);
        q_beg_out[mat_base + b * D + tid] = __float2half_rn(qb);
        k_reg[b]                          = s_beta[b] * kv * (ep * eg_mid);
    }
    __syncthreads();

    const std::int64_t m_base = hc * BT * BT;
    for (int t = warp; t < BT; t += 4) {
        const float bt  = s_beta[t];
        const float kp0 = s_kp[t][lane], kp1 = s_kp[t][lane + 32], kp2 = s_kp[t][lane + 64],
                    kp3 = s_kp[t][lane + 96];
        const float qp0 = s_qp[t][lane], qp1 = s_qp[t][lane + 32], qp2 = s_qp[t][lane + 64],
                    qp3 = s_qp[t][lane + 96];
        for (int r = 0; r <= t; ++r) {
            const float km0 = s_km[r][lane], km1 = s_km[r][lane + 32], km2 = s_km[r][lane + 64],
                        km3 = s_km[r][lane + 96];
            float dL        = fmaf(kp0, km0, fmaf(kp1, km1, fmaf(kp2, km2, kp3 * km3)));
            float dM        = fmaf(qp0, km0, fmaf(qp1, km1, fmaf(qp2, km2, qp3 * km3)));
            dL              = warp_sum_xor(dL);
            dM              = warp_sum_xor(dM);
            if (lane == 0) {
                s_L[t][r] = (r < t) ? (bt * dL) : 0.0F;
                const float mv = (t < tn && r < tn) ? dM : 0.0F;
                if (!(fabsf(mv) < 65504.0F)) { ok = false; }
                m_out[m_base + t * BT + r] = __float2half_rn(mv);
            }
        }
        if (lane > t && lane < BT) {
            s_L[t][lane]                  = 0.0F;
            m_out[m_base + t * BT + lane] = __float2half_rn(0.0F);
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < BT; ++t) {
        float val = k_reg[t];
#pragma unroll
        for (int r = 0; r < t; ++r) { val = fmaf(-s_L[t][r], k_reg[r], val); }
        k_reg[t] = val;
        if (!(fabsf(val) < 65504.0F)) { ok = false; }
        w_k_out[mat_base + t * D + tid] = __float2half_rn(val);
    }

#pragma unroll
    for (int b = 0; b < BT; ++b) {
        q_reg[b] = (b < tn) ? (s_beta[b] * __ldg(&v[base0 + std::int64_t(b) * row_stride])) : 0.0F;
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        float val = q_reg[t];
#pragma unroll
        for (int r = 0; r < t; ++r) { val = fmaf(-s_L[t][r], q_reg[r], val); }
        q_reg[t] = val;
        if (!(fabsf(val) < 65504.0F)) { ok = false; }
        u0_out[mat_base + t * D + tid] = __float2half_rn(val);
    }

    if (!ok && ovf_flag != nullptr) { atomicExch(ovf_flag, 1); }
#endif
}

// Stage 2: Inter-chunk state passing on Turing sm_75 Tensor Cores (BT=16, BN=64, 2 CTAs/head).
__global__ void __launch_bounds__(128, 2)
rda_kda_chunk16_state_bn64_sm75_kernel(const __half* __restrict__ w_k, const __half* __restrict__ u0,
                                       const __half* __restrict__ q_beg,
                                       const __half* __restrict__ k_end,
                                       const __half* __restrict__ m_mat,
                                       const float* __restrict__ g_end,
                                       const float* __restrict__ curr_state,
                                       float* __restrict__ attn_out, float* __restrict__ next_state,
                                       int tokens, int heads, int n_chunks,
                                       int* __restrict__ ovf_flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int BT = 16;
    constexpr int D  = 128;
    constexpr int BN = 64;

    const int h    = int(blockIdx.x);
    const int col0 = int(blockIdx.y) * BN;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    float s_reg[2][8][4];
    const float* s_in_h = curr_state + std::int64_t(h) * D * D;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0     = col0 + nt * 8 + 2 * lid;
            const int c1     = c0 + 1;
            s_reg[mt][nt][0] = s_in_h[std::int64_t(c0) * D + r0];
            s_reg[mt][nt][1] = s_in_h[std::int64_t(c1) * D + r0];
            s_reg[mt][nt][2] = s_in_h[std::int64_t(c0) * D + r1];
            s_reg[mt][nt][3] = s_in_h[std::int64_t(c1) * D + r1];
        }
    }

    __shared__ __half s_S[D * BN];
    __shared__ __half s_mat[BT * D];
    __shared__ __half s_u[BT * BN];
    __shared__ __half s_M[BT * BT];
    __shared__ float s_gend[D];

    const unsigned sm_S   = static_cast<unsigned>(__cvta_generic_to_shared(s_S));
    const unsigned sm_mat = static_cast<unsigned>(__cvta_generic_to_shared(s_mat));
    const unsigned sm_u   = static_cast<unsigned>(__cvta_generic_to_shared(s_u));
    const unsigned sm_M   = static_cast<unsigned>(__cvta_generic_to_shared(s_M));
    auto sw8 = [](int r, int c) { return (((c >> 3) ^ (r & 7)) << 3) | (c & 7); };
    auto pk2 = [](float a, float b) {
        const __half2 h2 = __floats2half2_rn(a, b);
        return *reinterpret_cast<const unsigned*>(&h2);
    };
    auto ld4 = [](unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(addr));
    };
    auto ld4t = [](unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(addr));
    };
    auto mma = [](float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned b0) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                     : "r"(a0), "r"(a1), "r"(b0));
    };

    bool ok = true;
    for (int c = 0; c < n_chunks; ++c) {
        const int t0                = c * BT;
        const std::int64_t hc       = std::int64_t(h) * n_chunks + c;
        const std::int64_t mat_base = hc * BT * D;

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col  = nt * 8 + 2 * lid;
                const float v0 = s_reg[mt][nt][0], v1 = s_reg[mt][nt][1];
                const float v2 = s_reg[mt][nt][2], v3 = s_reg[mt][nt][3];
                if (!(fabsf(v0) < 65504.0F && fabsf(v1) < 65504.0F && fabsf(v2) < 65504.0F &&
                      fabsf(v3) < 65504.0F)) {
                    ok = false;
                }
                *reinterpret_cast<unsigned*>(&s_S[r0 * BN + sw8(r0, col)]) = pk2(v0, v1);
                *reinterpret_cast<unsigned*>(&s_S[r1 * BN + sw8(r1, col)]) = pk2(v2, v3);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vec = tid + i * 128, r = vec >> 4, d = (vec & 15) << 3;
            *reinterpret_cast<int4*>(&s_mat[r * D + sw8(r, d)]) =
                __ldg(reinterpret_cast<const int4*>(w_k + mat_base + r * D + d));
        }
        __syncthreads();

        float u_acc[2][4] = {{0}};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned a0, a1, a2, a3, b00, b01, b10, b11;
            const int ar = lane & 15, ac = k * 16 + ((lane >> 4) & 1) * 8;
            ld4(a0, a1, a2, a3, sm_mat + unsigned((ar * D + sw8(ar, ac)) * 2));
            const int br = k * 16 + (lane & 15), bc = warp * 16 + ((lane >> 4) & 1) * 8;
            ld4t(b00, b01, b10, b11, sm_S + unsigned((br * BN + sw8(br, bc)) * 2));
            mma(u_acc[0][0], u_acc[0][1], u_acc[0][2], u_acc[0][3], a0, a1, b00);
            mma(u_acc[1][0], u_acc[1][1], u_acc[1][2], u_acc[1][3], a0, a1, b10);
            mma(u_acc[0][0], u_acc[0][1], u_acc[0][2], u_acc[0][3], a2, a3, b01);
            mma(u_acc[1][0], u_acc[1][1], u_acc[1][2], u_acc[1][3], a2, a3, b11);
        }

        const int ur0        = gid;
        const int ur1        = gid + 8;
        const __half* u0_ptr = u0 + mat_base;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int lc     = warp * 16 + nt * 8 + 2 * lid;
            const int gc     = col0 + lc;
            const float2 u00 = __half22float2(*reinterpret_cast<const __half2*>(&u0_ptr[ur0 * D + gc]));
            const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&u0_ptr[ur1 * D + gc]));
            const float v0   = u00.x - u_acc[nt][0], v1 = u00.y - u_acc[nt][1];
            const float v2   = u01.x - u_acc[nt][2], v3 = u01.y - u_acc[nt][3];
            if (!(fabsf(v0) < 65504.0F && fabsf(v1) < 65504.0F && fabsf(v2) < 65504.0F &&
                  fabsf(v3) < 65504.0F)) {
                ok = false;
            }
            *reinterpret_cast<unsigned*>(&s_u[ur0 * BN + sw8(ur0, lc)]) = pk2(v0, v1);
            *reinterpret_cast<unsigned*>(&s_u[ur1 * BN + sw8(ur1, lc)]) = pk2(v2, v3);
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vec = tid + i * 128, r = vec >> 4, d = (vec & 15) << 3;
            *reinterpret_cast<int4*>(&s_mat[r * D + sw8(r, d)]) =
                __ldg(reinterpret_cast<const int4*>(q_beg + mat_base + r * D + d));
        }
        if (tid < 32) {
            const int r = tid >> 1, col = (tid & 1) << 3;
            *reinterpret_cast<int4*>(&s_M[r * BT + swz2(r, col)]) =
                __ldg(reinterpret_cast<const int4*>(m_mat + hc * BT * BT + r * BT + col));
        }
        __syncthreads();

        float o_acc[2][4] = {{0}};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned a0, a1, a2, a3, b00, b01, b10, b11;
            const int ar = lane & 15, ac = k * 16 + ((lane >> 4) & 1) * 8;
            ld4(a0, a1, a2, a3, sm_mat + unsigned((ar * D + sw8(ar, ac)) * 2));
            const int br = k * 16 + (lane & 15), bc = warp * 16 + ((lane >> 4) & 1) * 8;
            ld4t(b00, b01, b10, b11, sm_S + unsigned((br * BN + sw8(br, bc)) * 2));
            mma(o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3], a0, a1, b00);
            mma(o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3], a0, a1, b10);
            mma(o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3], a2, a3, b01);
            mma(o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3], a2, a3, b11);
        }
        {
            unsigned a0, a1, a2, a3, b00, b01, b10, b11;
            const int ar = lane & 15, ac = ((lane >> 4) & 1) * 8;
            ld4(a0, a1, a2, a3, sm_M + unsigned((ar * BT + swz2(ar, ac)) * 2));
            const int br = lane & 15, bc = warp * 16 + ((lane >> 4) & 1) * 8;
            ld4t(b00, b01, b10, b11, sm_u + unsigned((br * BN + sw8(br, bc)) * 2));
            mma(o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3], a0, a1, b00);
            mma(o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3], a0, a1, b10);
            mma(o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3], a2, a3, b01);
            mma(o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3], a2, a3, b11);
        }
        if (attn_out) {
            const int gt0 = t0 + ur0, gt1 = t0 + ur1;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int gc = col0 + warp * 16 + nt * 8 + 2 * lid;
                if (gt0 < tokens) {
                    *reinterpret_cast<float2*>(&attn_out[(std::int64_t(gt0) * heads + h) * D + gc]) =
                        make_float2(o_acc[nt][0], o_acc[nt][1]);
                }
                if (gt1 < tokens) {
                    *reinterpret_cast<float2*>(&attn_out[(std::int64_t(gt1) * heads + h) * D + gc]) =
                        make_float2(o_acc[nt][2], o_acc[nt][3]);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vec = tid + i * 128, r = vec >> 4, d = (vec & 15) << 3;
            *reinterpret_cast<int4*>(&s_mat[r * D + sw8(r, d)]) =
                __ldg(reinterpret_cast<const int4*>(k_end + mat_base + r * D + d));
        }
        s_gend[tid] = __ldg(&g_end[hc * D + tid]);
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float g0 = s_gend[warp * 32 + mt * 16 + gid];
            const float g1 = s_gend[warp * 32 + mt * 16 + gid + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_reg[mt][nt][0] *= g0;
                s_reg[mt][nt][1] *= g0;
                s_reg[mt][nt][2] *= g1;
                s_reg[mt][nt][3] *= g1;
            }
        }

        unsigned a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        {
            const int row_b  = ((lane >> 4) & 1) * 8 + (lane & 7);
            const int col_d0 = warp * 32 + ((lane >> 3) & 1) * 8;
            const int col_d1 = col_d0 + 16;
            ld4t(a0_0, a1_0, a2_0, a3_0, sm_mat + unsigned((row_b * D + sw8(row_b, col_d0)) * 2));
            ld4t(a0_1, a1_1, a2_1, a3_1, sm_mat + unsigned((row_b * D + sw8(row_b, col_d1)) * 2));
        }
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            unsigned b00, b01, b10, b11;
            const int br = lane & 15, bc = nb * 16 + ((lane >> 4) & 1) * 8;
            ld4t(b00, b01, b10, b11, sm_u + unsigned((br * BN + sw8(br, bc)) * 2));
            const int n0 = nb * 2, n1 = n0 + 1;
            mma(s_reg[0][n0][0], s_reg[0][n0][1], s_reg[0][n0][2], s_reg[0][n0][3], a0_0, a1_0, b00);
            mma(s_reg[0][n1][0], s_reg[0][n1][1], s_reg[0][n1][2], s_reg[0][n1][3], a0_0, a1_0, b10);
            mma(s_reg[0][n0][0], s_reg[0][n0][1], s_reg[0][n0][2], s_reg[0][n0][3], a2_0, a3_0, b01);
            mma(s_reg[0][n1][0], s_reg[0][n1][1], s_reg[0][n1][2], s_reg[0][n1][3], a2_0, a3_0, b11);
            mma(s_reg[1][n0][0], s_reg[1][n0][1], s_reg[1][n0][2], s_reg[1][n0][3], a0_1, a1_1, b00);
            mma(s_reg[1][n1][0], s_reg[1][n1][1], s_reg[1][n1][2], s_reg[1][n1][3], a0_1, a1_1, b10);
            mma(s_reg[1][n0][0], s_reg[1][n0][1], s_reg[1][n0][2], s_reg[1][n0][3], a2_1, a3_1, b01);
            mma(s_reg[1][n1][0], s_reg[1][n1][1], s_reg[1][n1][2], s_reg[1][n1][3], a2_1, a3_1, b11);
        }
        __syncthreads();
    }

    float* s_out_h = next_state + std::int64_t(h) * D * D;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp * 32 + mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0                         = col0 + nt * 8 + 2 * lid;
            const int c1                         = c0 + 1;
            s_out_h[std::int64_t(c0) * D + r0]   = s_reg[mt][nt][0];
            s_out_h[std::int64_t(c1) * D + r0]   = s_reg[mt][nt][1];
            s_out_h[std::int64_t(c0) * D + r1]   = s_reg[mt][nt][2];
            s_out_h[std::int64_t(c1) * D + r1]   = s_reg[mt][nt][3];
        }
    }
    if (!ok && ovf_flag != nullptr) { atomicExch(ovf_flag, 1); }
#endif
}

__global__ void rda_norm_gate_kernel(const float* __restrict__ attn_out,
                                     const float* __restrict__ o_norm,
                                     const float* __restrict__ g2, int heads, int head_dim,
                                     float rms_eps, __nv_bfloat16* __restrict__ out_bf16) {
    const int th           = blockIdx.x;
    const int d            = threadIdx.x;
    const std::int64_t off = std::int64_t(th) * head_dim + d;
    const float v          = attn_out[off];
    __shared__ float smem[4];
    const float inv = rsqrtf(block_sum(v * v, smem) / float(head_dim) + rms_eps);
    const float y   = (v * inv * o_norm[d]) * sigmoid_f(g2[off]);
    out_bf16[off]   = __float2bfloat16(y);
}

// --- NoPE Gated MLA kernels (16-bit BF16 KV cache, adapted from hy4_flash/kernels.cu) ---
__global__ void split_q_nope_extra_kernel(const float* __restrict__ q, int tokens, int heads,
                                          int qk_nope, int qk_extra,
                                          __nv_bfloat16* __restrict__ q_nope,
                                          __nv_bfloat16* __restrict__ q_extra_out) {
    const int qk_dim       = qk_nope + qk_extra;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(tokens) * heads * qk_dim;
    if (idx >= tot) { return; }
    const int d  = int(idx % qk_dim);
    const int th = int(idx / qk_dim);
    if (d < qk_nope) {
        q_nope[std::int64_t(th) * qk_nope + d] = __float2bfloat16(q[idx]);
    } else {
        q_extra_out[std::int64_t(th) * qk_extra + (d - qk_nope)] = __float2bfloat16(q[idx]);
    }
}

__global__ void kv_norm_append_bf16_kernel(const float* __restrict__ kv_a,
                                           const float* __restrict__ kv_a_norm, int kv_lora,
                                           int qk_extra, float eps,
                                           const std::int32_t* __restrict__ positions,
                                           const std::int32_t* __restrict__ sequences,
                                           int single_seq, __nv_bfloat16* __restrict__ kv_cache,
                                           std::int64_t kv_seq_stride) {
    const int t      = blockIdx.x;
    const int lat_d  = kv_lora + qk_extra;
    const int seq    = sequences ? sequences[t] : single_seq;
    const int pos    = positions[t];
    const float* src = kv_a + std::int64_t(t) * lat_d;
    __nv_bfloat16* dst =
        kv_cache + std::int64_t(seq) * kv_seq_stride + std::int64_t(pos) * lat_d;

    float sq = 0.0F;
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) { sq = fmaf(src[i], src[i], sq); }
    __shared__ float smem[8];
    const float inv = rsqrtf(block_sum(sq, smem) / float(kv_lora) + eps);
    for (int i = threadIdx.x; i < kv_lora; i += blockDim.x) {
        dst[i] = __float2bfloat16(src[i] * inv * kv_a_norm[i]);
    }
    for (int i = threadIdx.x; i < qk_extra; i += blockDim.x) {
        dst[kv_lora + i] = __float2bfloat16(src[kv_lora + i]);
    }
}

__global__ void pack_q_absorbed_bf16_kernel(const float* __restrict__ q_abs,
                                            const __nv_bfloat16* __restrict__ q_extra, int tokens,
                                            int heads, int kv_lora, int qk_extra,
                                            __nv_bfloat16* __restrict__ q_packed) {
    const int lat_d        = kv_lora + qk_extra;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(tokens) * heads * lat_d;
    if (idx >= tot) { return; }
    const int d  = int(idx % lat_d);
    const int th = int(idx / lat_d);
    if (d < kv_lora) {
        q_packed[idx] = __float2bfloat16(q_abs[std::int64_t(th) * kv_lora + d]);
    } else {
        q_packed[idx] = q_extra[std::int64_t(th) * qk_extra + (d - kv_lora)];
    }
}

// Causal absorbed MLA attention over BF16 [576] KV rows (512 latent + 64 NoPE extra).
// 1 CTA = (token t, head h, split s) with 256 threads (kv_lora=512 -> 2 elems/thread in regs!).
__global__ void mla_attention_bf16_split_kernel(MlaAttentionArgs a) {
    const int th      = blockIdx.x;
    const int split   = blockIdx.y;
    const int t       = th / a.heads;
    if (t >= a.tokens) { return; }

    const int seq   = a.sequences ? a.sequences[t] : a.sequence;
    const int pos   = a.positions[t];
    const int lat_d = a.kv_lora + a.qk_extra; // 576
    const int vis_n = pos + 1;
    const int per   = (vis_n + a.splits - 1) / a.splits;
    const int k0    = split * per;
    const int k1    = min(k0 + per, vis_n);

    const __nv_bfloat16* q_row = a.q_packed + std::int64_t(th) * lat_d;
    const __nv_bfloat16* kv_sq = a.kv_cache + std::int64_t(seq) * a.kv_seq_stride;

    // Cache Q in shared memory (576 floats = 2.3 KiB)
    __shared__ float s_q[640];
    __shared__ float s_red[8];
    for (int d = threadIdx.x; d < lat_d; d += blockDim.x) { s_q[d] = __bfloat162float(q_row[d]); }
    __syncthreads();

    // Each thread accumulates 2 output dims of kv_lora=512 (d0 = tid, d1 = tid + 256)
    const int tid = threadIdx.x;
    float acc0 = 0.0F, acc1 = 0.0F;
    float m_run = -__int_as_float(0x7f800000);
    float l_run = 0.0F;

    for (int p = k0; p < k1; ++p) {
        const __nv_bfloat16* kv = kv_sq + std::int64_t(p) * lat_d;
        // Dot product over lat_d = 576: 256 threads cover 0..255, 256..511, and tid<64 covers 512..575
        float v0 = __bfloat162float(kv[tid]);
        float v1 = __bfloat162float(kv[tid + 256]);
        float dot = fmaf(s_q[tid], v0, s_q[tid + 256] * v1);
        if (tid < a.qk_extra) {
            dot = fmaf(s_q[a.kv_lora + tid], __bfloat162float(kv[a.kv_lora + tid]), dot);
        }
        const float score = block_sum(dot, s_red) * a.scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (p == k0) ? 0.0F : expf(m_run - m_new);
        const float beta  = expf(score - m_new);
        acc0              = fmaf(acc0, alpha, beta * v0);
        acc1              = fmaf(acc1, alpha, beta * v1);
        l_run             = fmaf(l_run, alpha, beta);
        m_run             = m_new;
    }

    if (a.splits == 1) {
        const float inv = l_run > 0.0F ? (1.0F / l_run) : 0.0F;
        __nv_bfloat16* out_row = a.out + std::int64_t(th) * a.kv_lora;
        out_row[tid]           = __float2bfloat16(acc0 * inv);
        out_row[tid + 256]     = __float2bfloat16(acc1 * inv);
    } else {
        const std::size_t stride = std::size_t(a.kv_lora) + 2;
        float* dst = a.partial + (std::size_t(th) * a.splits + split) * stride;
        dst[tid]       = acc0;
        dst[tid + 256] = acc1;
        if (tid == 0) {
            dst[a.kv_lora + 0] = m_run;
            dst[a.kv_lora + 1] = l_run;
        }
    }
}


// 40-head shared-KV tiled Flash-MLA kernel for Turing sm_75 (exact Raon-1 Mini: heads=40, kv_lora=512, qk_extra=64).
// 1 CTA = (token t, split s), 640 threads = 20 warps (2 query heads per warp: h0=warp, h1=warp+20, lane=0..31).
// All 40 query heads share ONE cooperative vectorized uint4 load of BK=8 BF16 KV rows into FP32 smem (18 KiB),
// giving 40x less KV VRAM traffic, 16x fewer __syncthreads(), warp-shuffle-only dot reductions, shared float2 smem
// reads across both heads per warp, and bit-identical FP32 softmax & V accumulation.
__global__ void __launch_bounds__(640, 1) mla_attention_bf16_shared40_kernel(MlaAttentionArgs a) {
    constexpr int kHeads = 40;
    constexpr int kKv    = 512;
    constexpr int kLat   = 576; // 512 + 64
    constexpr int kBK    = 8;

    const int t     = blockIdx.x;
    const int split = blockIdx.y;
    if (t >= a.tokens) { return; }

    const int tid  = threadIdx.x; // 0..639
    const int warp = tid >> 5;    // 0..19
    const int lane = tid & 31;    // 0..31
    const int h0   = warp;        // 0..19
    const int h1   = warp + 20;   // 20..39

    const int seq   = a.sequences ? a.sequences[t] : a.sequence;
    const int pos   = a.positions[t];
    const int vis_n = pos + 1;
    const int per   = (vis_n + a.splits - 1) / a.splits;
    const int k0    = split * per;
    const int k1    = min(k0 + per, vis_n);

    const int th0               = t * kHeads + h0;
    const int th1               = t * kHeads + h1;
    const __nv_bfloat162* q0_v2 = reinterpret_cast<const __nv_bfloat162*>(
        a.q_packed + std::int64_t(th0) * kLat);
    const __nv_bfloat162* q1_v2 = reinterpret_cast<const __nv_bfloat162*>(
        a.q_packed + std::int64_t(th1) * kLat);
    const __nv_bfloat16* kv_sq  = a.kv_cache + std::int64_t(seq) * a.kv_seq_stride;

    // Pack Q as 9x bf162 per head (18 regs for BOTH heads) -> 576 dims/warp, zero register spill!
    __nv_bfloat162 q0_p[9];
    __nv_bfloat162 q1_p[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        q0_p[j] = q0_v2[32 * j + lane];
        q1_p[j] = q1_v2[32 * j + lane];
    }

    float acc0[16];
    float acc1[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc0[j] = 0.0F;
        acc1[j] = 0.0F;
    }
    float m0 = -__int_as_float(0x7f800000), l0 = 0.0F;
    float m1 = -__int_as_float(0x7f800000), l1 = 0.0F;

    // 8 x 576 floats = 18,432 B smem, zero bank conflicts on float2 lane access!
    __shared__ float s_kv[kBK][kLat];

    for (int p0 = k0; p0 < k1; p0 += kBK) {
        const int cnt        = min(kBK, k1 - p0);
        const int total_vecs = cnt * 72; // 72 uint4s (8xBF16 each) = 576 elements/row; <= 576 <= 640 threads!
        if (tid < total_vecs) {
            const int b    = tid / 72;
            const int vcol = tid - b * 72;
            const int d0   = vcol * 8;
            const uint4 raw = reinterpret_cast<const uint4*>(
                kv_sq + std::int64_t(p0 + b) * kLat)[vcol];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            s_kv[b][d0 + 0] = f0.x;
            s_kv[b][d0 + 1] = f0.y;
            s_kv[b][d0 + 2] = f1.x;
            s_kv[b][d0 + 3] = f1.y;
            s_kv[b][d0 + 4] = f2.x;
            s_kv[b][d0 + 5] = f2.y;
            s_kv[b][d0 + 6] = f3.x;
            s_kv[b][d0 + 7] = f3.y;
        }
        __syncthreads();

        for (int b = 0; b < cnt; ++b) {
            const float2* kv2 = reinterpret_cast<const float2*>(s_kv[b]);
            float dot0 = 0.0F, dot1 = 0.0F;
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const float2 kv_v = kv2[32 * j + lane];
                const float2 q0_f = __bfloat1622float2(q0_p[j]);
                const float2 q1_f = __bfloat1622float2(q1_p[j]);
                dot0 = fmaf(q0_f.x, kv_v.x, fmaf(q0_f.y, kv_v.y, dot0));
                dot1 = fmaf(q1_f.x, kv_v.x, fmaf(q1_f.y, kv_v.y, dot1));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot0 += __shfl_xor_sync(0xffffffffU, dot0, off);
                dot1 += __shfl_xor_sync(0xffffffffU, dot1, off);
            }
            const float sc0   = dot0 * a.scale;
            const float sc1   = dot1 * a.scale;
            const float m0_n  = fmaxf(m0, sc0);
            const float m1_n  = fmaxf(m1, sc1);
            const bool first  = (p0 + b == k0);
            const float a0    = first ? 0.0F : expf(m0 - m0_n);
            const float a1    = first ? 0.0F : expf(m1 - m1_n);
            const float b0    = expf(sc0 - m0_n);
            const float b1    = expf(sc1 - m1_n);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 kv_v = kv2[32 * j + lane];
                acc0[2 * j + 0]   = fmaf(acc0[2 * j + 0], a0, b0 * kv_v.x);
                acc0[2 * j + 1]   = fmaf(acc0[2 * j + 1], a0, b0 * kv_v.y);
                acc1[2 * j + 0]   = fmaf(acc1[2 * j + 0], a1, b1 * kv_v.x);
                acc1[2 * j + 1]   = fmaf(acc1[2 * j + 1], a1, b1 * kv_v.y);
            }
            l0 = fmaf(l0, a0, b0);
            l1 = fmaf(l1, a1, b1);
            m0 = m0_n;
            m1 = m1_n;
        }
        __syncthreads();
    }

    if (a.splits == 1) {
        const float inv0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
        const float inv1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
        __nv_bfloat162* out0 = reinterpret_cast<__nv_bfloat162*>(a.out + std::int64_t(th0) * kKv);
        __nv_bfloat162* out1 = reinterpret_cast<__nv_bfloat162*>(a.out + std::int64_t(th1) * kKv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out0[32 * j + lane] = __floats2bfloat162_rn(acc0[2 * j + 0] * inv0, acc0[2 * j + 1] * inv0);
            out1[32 * j + lane] = __floats2bfloat162_rn(acc1[2 * j + 0] * inv1, acc1[2 * j + 1] * inv1);
        }
    } else {
        const std::size_t stride = std::size_t(kKv) + 2;
        float* dst0              = a.partial + (std::size_t(th0) * a.splits + split) * stride;
        float* dst1              = a.partial + (std::size_t(th1) * a.splits + split) * stride;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = 64 * j + 2 * lane;
            dst0[d + 0] = acc0[2 * j + 0];
            dst0[d + 1] = acc0[2 * j + 1];
            dst1[d + 0] = acc1[2 * j + 0];
            dst1[d + 1] = acc1[2 * j + 1];
        }
        if (lane == 0) {
            dst0[kKv + 0] = m0;
            dst0[kKv + 1] = l0;
            dst1[kKv + 0] = m1;
            dst1[kKv + 1] = l1;
        }
    }
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t b0,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ std::uint32_t bf162_to_half2_u32(__nv_bfloat162 v) {
    const float2 f = __bfloat1622float2(v);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_k8_inplace(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ int swz8(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ unsigned pack_f16x2_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ float exp2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
#endif

// Range check matching ops/softmax_attention/common/bf16_attention.cuh (biased exp <= 142 -> |x| < 2^16).
__device__ __forceinline__ bool bf16x2_fits_f16(unsigned bits) {
    return ((bits >> 7) & 0xffu) <= 142u && ((bits >> 23) & 0xffu) <= 142u;
}

__device__ __forceinline__ unsigned bf162_to_f162_checked(__nv_bfloat162 v, bool& ok) {
    const unsigned bits = *reinterpret_cast<const unsigned*>(&v);
    if (!bf16x2_fits_f16(bits)) { ok = false; }
    const float2 f  = __bfloat1622float2(v);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned*>(&h);
}

__global__ void bf16_to_f16_checked_kernel(const __nv_bfloat16* __restrict__ in,
                                           __half* __restrict__ out, std::int64_t n,
                                           int* __restrict__ overflow_flag) {
    const std::int64_t n2  = n >> 1;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool ok                = true;
    if (idx < n2) {
        const __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(in)[idx];
        reinterpret_cast<unsigned*>(out)[idx] = bf162_to_f162_checked(v, ok);
    }
    if (idx == n2 && (n & 1) != 0) {
        const float v = __bfloat162float(in[n - 1]);
        if (!(fabsf(v) < 65504.0F)) { ok = false; }
        out[n - 1] = __float2half_rn(v);
    }
    if (!ok && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
}

#if defined(NINFER_SM75_FORMS)
__global__ void bf16_to_f16_vec8_kernel(const uint4* __restrict__ in, uint4* __restrict__ out,
                                        std::int64_t vectors, int* __restrict__ overflow_flag) {
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vectors) { return; }
    const bool fits = ops::store_bf16x8_as_half(out + idx, in[idx]);
    if (!fits && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
}
#endif

__device__ __forceinline__ bool f16x2_has_nonfinite(unsigned pair) {
    return (pair & 0x7c00u) == 0x7c00u || (pair & 0x7c000000u) == 0x7c000000u;
}

__global__ void check_f16_finite_kernel(const __half* __restrict__ in, std::int64_t n,
                                        int* __restrict__ overflow_flag) {
    const std::int64_t n2  = n >> 1;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool ok                = true;
    if (idx < n2) {
        ok = !f16x2_has_nonfinite(reinterpret_cast<const unsigned*>(in)[idx]);
    }
    if (idx == n2 && (n & 1) != 0) {
        const unsigned short h = __half_as_ushort(in[n - 1]);
        ok = !f16x2_has_nonfinite(h);
    }
    if (!ok && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
}

// Use the 16-byte load shape from the small-T Turing attention staging path
// (NInfer c503c6622), scanning the same exponent fields as the unaligned/tail path.
__global__ void check_f16_finite_vec8_kernel(const uint4* __restrict__ in, std::int64_t vectors,
                                             int* __restrict__ overflow_flag) {
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vectors) { return; }
    const uint4 word = in[idx];
    if (f16x2_has_nonfinite(word.x) || f16x2_has_nonfinite(word.y) ||
        f16x2_has_nonfinite(word.z) || f16x2_has_nonfinite(word.w)) {
        atomicExch(overflow_flag, 1);
    }
}

// --- Unabsorbed causal MLA prefill kernels (DKQ=192=128+64, DV=128, exact bilinear equivalence) ---
// Ported/adapted from krafton-ai/llama.cpp (build_attn_mla_expand, c7997d43a) and NInfer
// ops/softmax_attention/dense/causal_cache/bf16/prompt_sm75.cuh.
__global__ void scatter_q_head_major_f16_kernel(const float* __restrict__ q_chunk, int chunk_off,
                                                int chunk_len, int span_tokens, int heads,
                                                int qk_nope, int qk_extra,
                                                __half* __restrict__ q_nope_out,
                                                __half* __restrict__ q_ex_out,
                                                int* __restrict__ overflow_flag) {
    const int qk_dim       = qk_nope + qk_extra;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(chunk_len) * heads * qk_dim;
    if (idx >= tot) { return; }
    const int d       = int(idx % qk_dim);
    const int th      = int(idx / qk_dim);
    const int t_local = th / heads;
    const int h       = th % heads;
    const float v     = q_chunk[idx];
    if (!(fabsf(v) < 65504.0F) && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
    const __half hv = __float2half_rn(v);
    if (d < qk_nope) {
        q_nope_out[(std::int64_t(h) * span_tokens + (chunk_off + t_local)) * qk_nope + d] = hv;
    } else {
        q_ex_out[(std::int64_t(h) * span_tokens + (chunk_off + t_local)) * qk_extra +
                 (d - qk_nope)] = hv;
    }
}

__global__ void extract_mla_kv_f16_kernel(const __nv_bfloat16* __restrict__ kv_cache, int kv_base,
                                          int s_kv, int kv_lora, int qk_extra,
                                          __half* __restrict__ c_kv_out,
                                          __half* __restrict__ k_ex_out,
                                          int* __restrict__ overflow_flag) {
    const int lat2         = (kv_lora + qk_extra) >> 1;
    const int kv2          = kv_lora >> 1;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(s_kv) * lat2;
    if (idx >= tot) { return; }
    const int p            = int(idx / lat2);
    const int c2           = int(idx % lat2);
    const __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(
        kv_cache + std::int64_t(kv_base + p) * (kv_lora + qk_extra))[c2];
    bool ok           = true;
    const unsigned h2 = bf162_to_f162_checked(v, ok);
    if (!ok && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
    if (c2 < kv2) {
        reinterpret_cast<unsigned*>(c_kv_out + std::int64_t(p) * kv_lora)[c2] = h2;
    } else {
        reinterpret_cast<unsigned*>(k_ex_out + std::int64_t(p) * qk_extra)[c2 - kv2] = h2;
    }
}

#if defined(NINFER_SM75_FORMS)
__global__ void extract_mla_kv_f16_vec8_kernel(const uint4* __restrict__ cache, int kv_base,
                                              int s_kv, int latent_vectors, int extra_vectors,
                                              uint4* __restrict__ latent, uint4* __restrict__ extra,
                                              int* __restrict__ overflow_flag) {
    const int row_vectors = latent_vectors + extra_vectors;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= std::int64_t(s_kv) * row_vectors) { return; }
    const auto row = idx / row_vectors;
    const int column = int(idx % row_vectors);
    auto* dst = column < latent_vectors
                    ? latent + row * latent_vectors + column
                    : extra + row * extra_vectors + column - latent_vectors;
    const uint4 word = cache[std::int64_t(kv_base) * row_vectors + idx];
    const bool fits = ops::store_bf16x8_as_half(dst, word);
    if (!fits && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
}
#endif

// Turing sm_75 query-tiled causal unabsorbed Flash-MLA (DKQ=192=128+64, DV=128).
// Interleaved mma.m16n8k8 + ldmatrix_x4/ldmatrix_x4_t + XOR swizzle + longest-first CTA scheduling
// + exact per-tile final normalization (tile_is_final) across multi-chunk KV streaming.
template <int Warps, int Bc, int MinBlocks>
__global__ void __launch_bounds__(Warps * 32, MinBlocks)
mla_unabs_prefill_sm75_kernel(MlaUnabsArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int Br      = Warps * 16;
    constexpr int Threads = Warps * 32;
    constexpr int QKNt    = Bc / 8;
    constexpr int PVNt    = 16; // 128 / 8
    constexpr int PVKs    = Bc / 16;
    constexpr int NVecKV  = (Bc * 16) / Threads;
    constexpr int NVecKE  = (Bc * 8) / Threads;
    constexpr float kLog2E = 1.4426950408889634074F;

    const int n_qtiles  = (a.t_q + Br - 1) / Br;
    const int qtile     = (n_qtiles - 1) - int(blockIdx.x); // longest-first causal scheduling
    const int h         = int(blockIdx.y);
    const int q0        = qtile * Br;
    const int tile_rows = min(Br, a.t_q - q0);
    const int max_q_abs = a.q_base_pos + q0 + tile_rows - 1;
    if (a.kv_base_pos > max_q_abs) { return; }

    const bool tile_is_final = a.final_kv_chunk || (a.kv_base_pos + a.s_kv > max_q_abs);
    const int kv_limit       = min(a.s_kv, max_q_abs - a.kv_base_pos + 1);
    const int tid            = int(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int warp_row0      = warp * 16;
    const int gid            = lane >> 2;
    const int lid            = lane & 3;

    __shared__ __half s_kn[Bc * 128];
    __shared__ __half s_ke[Bc * 64];
    __shared__ __half s_v[Bc * 128];

    const __half* qn_h = a.q_nope + std::int64_t(h) * a.t_q * 128;
    const __half* qe_h = a.q_ex + std::int64_t(h) * a.t_q * 64;
    const __half* kn_h = a.k_nope + std::int64_t(h) * a.s_kv * 128;
    const __half* v_h  = a.v_mat + std::int64_t(h) * a.s_kv * 128;

    int4 kn_pref[NVecKV], ke_pref[NVecKE], v_pref[NVecKV];
#pragma unroll
    for (int i = 0; i < NVecKV; ++i) {
        const int c = tid + i * Threads, r = c >> 4, d = (c & 15) << 3;
        kn_pref[i] = (r < kv_limit) ? __ldg(reinterpret_cast<const int4*>(
                                          kn_h + std::int64_t(r) * 128 + d))
                                    : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < NVecKE; ++i) {
        const int c = tid + i * Threads, r = c >> 3, d = (c & 7) << 3;
        ke_pref[i] = (r < kv_limit) ? __ldg(reinterpret_cast<const int4*>(
                                          a.k_ex + std::int64_t(r) * 64 + d))
                                    : make_int4(0, 0, 0, 0);
    }

    const int qrow0 = q0 + warp_row0 + gid;
    const int qrow1 = qrow0 + 8;
    unsigned qn_reg[8][4], qe_reg[4][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d0 = k * 16 + 2 * lid, d1 = d0 + 8;
        if (qrow0 < a.t_q) {
            qn_reg[k][0] = *reinterpret_cast<const unsigned*>(qn_h + std::int64_t(qrow0) * 128 + d0);
            qn_reg[k][2] = *reinterpret_cast<const unsigned*>(qn_h + std::int64_t(qrow0) * 128 + d1);
        } else {
            qn_reg[k][0] = qn_reg[k][2] = 0u;
        }
        if (qrow1 < a.t_q) {
            qn_reg[k][1] = *reinterpret_cast<const unsigned*>(qn_h + std::int64_t(qrow1) * 128 + d0);
            qn_reg[k][3] = *reinterpret_cast<const unsigned*>(qn_h + std::int64_t(qrow1) * 128 + d1);
        } else {
            qn_reg[k][1] = qn_reg[k][3] = 0u;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d0 = k * 16 + 2 * lid, d1 = d0 + 8;
        if (qrow0 < a.t_q) {
            qe_reg[k][0] = *reinterpret_cast<const unsigned*>(qe_h + std::int64_t(qrow0) * 64 + d0);
            qe_reg[k][2] = *reinterpret_cast<const unsigned*>(qe_h + std::int64_t(qrow0) * 64 + d1);
        } else {
            qe_reg[k][0] = qe_reg[k][2] = 0u;
        }
        if (qrow1 < a.t_q) {
            qe_reg[k][1] = *reinterpret_cast<const unsigned*>(qe_h + std::int64_t(qrow1) * 64 + d0);
            qe_reg[k][3] = *reinterpret_cast<const unsigned*>(qe_h + std::int64_t(qrow1) * 64 + d1);
        } else {
            qe_reg[k][1] = qe_reg[k][3] = 0u;
        }
    }

    float acc[PVNt][4];
    float m0, m1, l0, l1;
    if (a.first_kv_chunk) {
        m0 = -CUDART_INF_F;
        m1 = -CUDART_INF_F;
        l0 = 0.0F;
        l1 = 0.0F;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F; }
    } else {
        m0 = (qrow0 < a.t_q) ? a.m_buf[std::int64_t(h) * a.t_q + qrow0] : -CUDART_INF_F;
        m1 = (qrow1 < a.t_q) ? a.m_buf[std::int64_t(h) * a.t_q + qrow1] : -CUDART_INF_F;
        l0 = (qrow0 < a.t_q && lid == 0) ? a.l_buf[std::int64_t(h) * a.t_q + qrow0] : 0.0F;
        l1 = (qrow1 < a.t_q && lid == 0) ? a.l_buf[std::int64_t(h) * a.t_q + qrow1] : 0.0F;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
            if (qrow0 < a.t_q) {
                const float2 v0 = *reinterpret_cast<const float2*>(
                    a.o_acc + (std::int64_t(h) * a.t_q + qrow0) * 128 + d0);
                acc[n][0] = v0.x;
                acc[n][1] = v0.y;
            } else {
                acc[n][0] = acc[n][1] = 0.0F;
            }
            if (qrow1 < a.t_q) {
                const float2 v1 = *reinterpret_cast<const float2*>(
                    a.o_acc + (std::int64_t(h) * a.t_q + qrow1) * 128 + d0);
                acc[n][2] = v1.x;
                acc[n][3] = v1.y;
            } else {
                acc[n][2] = acc[n][3] = 0.0F;
            }
        }
    }

    const int b_rin        = lane & 7;
    const int b_koff       = ((lane >> 3) & 1) << 3;
    const unsigned kn_base = smem_u32(s_kn) + unsigned(b_rin * 256) + (unsigned(lane >> 4) << 11);
    const unsigned kn_as   = unsigned((b_koff >> 3) << 4);
    const unsigned kn_r    = unsigned(b_rin << 4);
    const unsigned ke_base = smem_u32(s_ke) + unsigned(b_rin * 128) + (unsigned(lane >> 4) << 10);
    const unsigned ke_as   = unsigned((b_koff >> 3) << 4);
    const unsigned ke_r    = unsigned(b_rin << 4);
    const unsigned v_base =
        smem_u32(s_v) + unsigned(((lane >> 3) & 1) * 2048) + unsigned(b_rin * 256);
    const unsigned v_as  = unsigned((lane >> 4) << 4);
    const unsigned v_r   = unsigned(b_rin << 4);
    const float scale_l2 = a.scale * kLog2E;
    const int qabs0      = (qrow0 < a.t_q) ? (a.q_base_pos + qrow0) : -1;
    const int qabs1      = (qrow1 < a.t_q) ? (a.q_base_pos + qrow1) : -1;

    for (int k0 = 0; k0 < kv_limit; k0 += Bc) {
#pragma unroll
        for (int i = 0; i < NVecKV; ++i) {
            const int c = tid + i * Threads, r = c >> 4, d = (c & 15) << 3;
            *reinterpret_cast<int4*>(&s_kn[r * 128 + swz8(r, d)]) = kn_pref[i];
        }
#pragma unroll
        for (int i = 0; i < NVecKE; ++i) {
            const int c = tid + i * Threads, r = c >> 3, d = (c & 7) << 3;
            *reinterpret_cast<int4*>(&s_ke[r * 64 + swz8(r, d)]) = ke_pref[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NVecKV; ++i) {
            const int c = tid + i * Threads, r = c >> 4, d = (c & 15) << 3;
            v_pref[i] = (k0 + r < kv_limit) ? __ldg(reinterpret_cast<const int4*>(
                                                  v_h + std::int64_t(k0 + r) * 128 + d))
                                            : make_int4(0, 0, 0, 0);
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
        unsigned bf[QKNt][2];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned ck = unsigned(k << 5);
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                ldmatrix_x4(bf[nt2][0], bf[nt2][1], bf[nt2 + 1][0], bf[nt2 + 1][1],
                            kn_base + unsigned(nt2 * 2048) + ((ck | kn_as) ^ kn_r));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_k8_inplace(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                               qn_reg[k][0], qn_reg[k][1], bf[nt][0]);
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_k8_inplace(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                               qn_reg[k][2], qn_reg[k][3], bf[nt][1]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned ck = unsigned(k << 5);
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                ldmatrix_x4(bf[nt2][0], bf[nt2][1], bf[nt2 + 1][0], bf[nt2 + 1][1],
                            ke_base + unsigned(nt2 * 1024) + ((ck | ke_as) ^ ke_r));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_k8_inplace(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                               qe_reg[k][0], qe_reg[k][1], bf[nt][0]);
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_k8_inplace(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                               qe_reg[k][2], qe_reg[k][3], bf[nt][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < NVecKV; ++i) {
            const int c = tid + i * Threads, r = c >> 4, d = (c & 15) << 3;
            *reinterpret_cast<int4*>(&s_v[r * 128 + swz8(r, d)]) = v_pref[i];
        }

        const int k_abs0 = a.kv_base_pos + k0;
        const bool full_tile =
            (q0 + Br <= a.t_q) && (k0 + Bc <= kv_limit) && (k_abs0 + Bc - 1 <= a.q_base_pos + q0);
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int kl0 = k0 + nt * 8 + 2 * lid, kl1 = kl0 + 1;
                const int ka0 = a.kv_base_pos + kl0, ka1 = a.kv_base_pos + kl1;
                score[nt][0] =
                    (qrow0 < a.t_q && kl0 < kv_limit && ka0 <= qabs0) ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] =
                    (qrow0 < a.t_q && kl1 < kv_limit && ka1 <= qabs0) ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] =
                    (qrow1 < a.t_q && kl0 < kv_limit && ka0 <= qabs1) ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] =
                    (qrow1 < a.t_q && kl1 < kv_limit && ka1 <= qabs1) ? score[nt][3] : -CUDART_INF_F;
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float nm0_s  = nm0 * scale_l2;
        const float nm1_s  = nm1 * scale_l2;
        const float alpha0 = (m0 > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(m0, scale_l2, -nm0_s)) : 0.0F;
        const float alpha1 = (m1 > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(m1, scale_l2, -nm1_s)) : 0.0F;

        unsigned p_frag[PVKs][4];
        float bl0 = 0.0F, bl1 = 0.0F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = (full_tile || score[nt][0] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_s))
                                  : 0.0F;
            const float p01 = (full_tile || score[nt][1] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_s))
                                  : 0.0F;
            const float p10 = (full_tile || score[nt][2] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_s))
                                  : 0.0F;
            const float p11 = (full_tile || score[nt][3] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_s))
                                  : 0.0F;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = pack_f16x2_u32(p00, p01);
                p_frag[pk][1] = pack_f16x2_u32(p10, p11);
            } else {
                p_frag[pk][2] = pack_f16x2_u32(p00, p01);
                p_frag[pk][3] = pack_f16x2_u32(p10, p11);
            }
        }
        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }
        __syncthreads();

        const int knext = k0 + Bc;
        if (knext < kv_limit) {
#pragma unroll
            for (int i = 0; i < NVecKV; ++i) {
                const int c = tid + i * Threads, r = c >> 4, d = (c & 15) << 3;
                kn_pref[i] = (knext + r < kv_limit)
                                 ? __ldg(reinterpret_cast<const int4*>(
                                       kn_h + std::int64_t(knext + r) * 128 + d))
                                 : make_int4(0, 0, 0, 0);
            }
#pragma unroll
            for (int i = 0; i < NVecKE; ++i) {
                const int c = tid + i * Threads, r = c >> 3, d = (c & 7) << 3;
                ke_pref[i] = (knext + r < kv_limit)
                                 ? __ldg(reinterpret_cast<const int4*>(
                                       a.k_ex + std::int64_t(knext + r) * 64 + d))
                                 : make_int4(0, 0, 0, 0);
            }
        }

        unsigned vf[4][2];
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
#pragma unroll
            for (int n4 = 0; n4 < PVNt; n4 += 4) {
                const unsigned ckv0 = unsigned(n4 << 4);
                const unsigned ckv2 = unsigned((n4 + 2) << 4);
                ldmatrix_x4_t(vf[0][0], vf[0][1], vf[1][0], vf[1][1],
                              v_base + unsigned(k * 4096) + ((ckv0 | v_as) ^ v_r));
                ldmatrix_x4_t(vf[2][0], vf[2][1], vf[3][0], vf[3][1],
                              v_base + unsigned(k * 4096) + ((ckv2 | v_as) ^ v_r));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_k8_inplace(acc[n4 + j][0], acc[n4 + j][1], acc[n4 + j][2], acc[n4 + j][3],
                                   p_frag[k][0], p_frag[k][1], vf[j][0]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_k8_inplace(acc[n4 + j][0], acc[n4 + j][1], acc[n4 + j][2], acc[n4 + j][3],
                                   p_frag[k][2], p_frag[k][3], vf[j][1]);
                }
            }
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

    if (tile_is_final) {
        const float inv0 = (l0 > 0.0F) ? __frcp_rn(l0) : 0.0F;
        const float inv1 = (l1 > 0.0F) ? __frcp_rn(l1) : 0.0F;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
            if (qrow0 < a.t_q) {
                *reinterpret_cast<float2*>(a.o_acc + (std::int64_t(h) * a.t_q + qrow0) * 128 + d0) =
                    make_float2(acc[n][0] * inv0, acc[n][1] * inv0);
            }
            if (qrow1 < a.t_q) {
                *reinterpret_cast<float2*>(a.o_acc + (std::int64_t(h) * a.t_q + qrow1) * 128 + d0) =
                    make_float2(acc[n][2] * inv1, acc[n][3] * inv1);
            }
        }
    } else {
        if (lid == 0) {
            if (qrow0 < a.t_q) {
                a.m_buf[std::int64_t(h) * a.t_q + qrow0] = m0;
                a.l_buf[std::int64_t(h) * a.t_q + qrow0] = l0;
            }
            if (qrow1 < a.t_q) {
                a.m_buf[std::int64_t(h) * a.t_q + qrow1] = m1;
                a.l_buf[std::int64_t(h) * a.t_q + qrow1] = l1;
            }
        }
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
            if (qrow0 < a.t_q) {
                *reinterpret_cast<float2*>(a.o_acc + (std::int64_t(h) * a.t_q + qrow0) * 128 + d0) =
                    make_float2(acc[n][0], acc[n][1]);
            }
            if (qrow1 < a.t_q) {
                *reinterpret_cast<float2*>(a.o_acc + (std::int64_t(h) * a.t_q + qrow1) * 128 + d0) =
                    make_float2(acc[n][2], acc[n][3]);
            }
        }
    }
#endif
}

__global__ void mla_gate_mul_head_major_kernel(const float* __restrict__ attn_hm, int chunk_off,
                                               int chunk_len, int span_tokens, int heads, int v_dim,
                                               const float* __restrict__ gate_tm,
                                               __nv_bfloat16* __restrict__ out_tm) {
    const int width        = heads * v_dim;
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(chunk_len) * width;
    if (idx >= tot) { return; }
    const int t   = int(idx / width);
    const int col = int(idx % width);
    const int h   = col / v_dim;
    const int d   = col % v_dim;
    const float a = attn_hm[(std::int64_t(h) * span_tokens + (chunk_off + t)) * v_dim + d];
    out_tm[idx]   = __float2bfloat16(a * sigmoid_f(gate_tm[idx]));
}

// --- Absorbed Turing sm_75 FP16-TC Multi-Token Shared-KV Split-K MLA Decode/Verify ---
// Adapted from NInfer ops/softmax_attention/dense/causal_cache/bf16/small_t_sm75.cuh +
// common/bf16_attention.cuh: out-of-line exact FP32 fallback guarantees 100% CUDA-Graph safety
// and exact BF16 numerics if any Q or KV element exceeds FP16 range (>= 65504).
template <int MTiles>
__device__ __noinline__ void mla_decode_exact_fp32_fallback(
    const __nv_bfloat16* __restrict__ q_packed, const __nv_bfloat16* __restrict__ kv_cache,
    const std::int32_t* __restrict__ positions, int tokens, int splits, float scale,
    float* __restrict__ partial, int row_base, int total_rows, int split, int k0_split,
    int k1_split) {
    constexpr int kHeads = 40, kLat = 576, kKv = 512;
    constexpr int Br    = MTiles * 16;
    constexpr int Warps = MTiles * 4;
    const int tid       = int(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    for (int r = row_base + warp; r < min(row_base + Br, total_rows); r += Warps) {
        const int t       = r / kHeads;
        const int qabs    = positions[t];
        const int r_end   = min(k1_split, qabs + 1);
        const auto* qv    = reinterpret_cast<const __nv_bfloat162*>(q_packed + std::int64_t(r) * kLat);
        float q_f[18];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const float2 f = __bfloat1622float2(qv[32 * j + lane]);
            q_f[2 * j]     = f.x;
            q_f[2 * j + 1] = f.y;
        }
        float acc[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) { acc[j] = 0.0F; }
        float m = -CUDART_INF_F, l = 0.0F;
        for (int p = k0_split; p < r_end; ++p) {
            const auto* kv = reinterpret_cast<const __nv_bfloat162*>(kv_cache + std::int64_t(p) * kLat);
            float dot      = 0.0F;
            float kv_f[16];
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const float2 f = __bfloat1622float2(kv[32 * j + lane]);
                dot            = fmaf(q_f[2 * j], f.x, fmaf(q_f[2 * j + 1], f.y, dot));
                if (j < 8) {
                    kv_f[2 * j]     = f.x;
                    kv_f[2 * j + 1] = f.y;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) { dot += __shfl_xor_sync(0xffffffffU, dot, off); }
            const float sc = dot * scale;
            const float mn = fmaxf(m, sc);
            const float a  = (p == k0_split) ? 0.0F : expf(m - mn);
            const float b  = expf(sc - mn);
#pragma unroll
            for (int j = 0; j < 16; ++j) { acc[j] = fmaf(acc[j], a, b * kv_f[j]); }
            l = fmaf(l, a, b);
            m = mn;
        }
        float* dst = partial + (std::size_t(r) * splits + split) * (kKv + 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[64 * j + 2 * lane + 0] = acc[2 * j];
            dst[64 * j + 2 * lane + 1] = acc[2 * j + 1];
        }
        if (lane == 0) {
            dst[kKv]     = m;
            dst[kKv + 1] = l;
        }
    }
}

// MTiles: 16-row MMA tiles per CTA (4 warps each). MinBlocks: CTAs per SM the register budget is
// capped for. The row-to-CTA tiling is free as long as 64 % (16 * MTiles) == 0 (see kGroupRows below).
template <int MTiles, int Bc, int MinBlocks = 1>
__global__ void __launch_bounds__(MTiles * 128, MinBlocks)
mla_decode_tc_safe_sm75_kernel(MlaAttentionArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kHeads   = 40;
    constexpr int kLat     = 576;
    constexpr int Br       = MTiles * 16;
    constexpr int Threads  = MTiles * 128;
    constexpr int QKNt     = Bc / 8;
    constexpr int PVKs     = Bc / 16;
    constexpr float kLog2E = 1.4426950408889634074F;

    // 16-byte KV loads a thread has in flight before its first staging store (Turing copies
    // synchronously, so serial load-use rounds expose the full DRAM latency each; batching after
    // ninfer-all@60c6a287b small_t_sm75.cuh kStageBatch).
    constexpr int kStageBatch = 3;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* s_kv  = reinterpret_cast<__half*>(smem_raw);
    float* s_part = reinterpret_cast<float*>(smem_raw + Bc * kLat * sizeof(__half));

    const int m_blk      = int(blockIdx.x);
    const int split      = int(blockIdx.y);
    const int row_base   = m_blk * Br;
    const int total_rows = a.tokens * kHeads;
    if (row_base >= total_rows) { return; }

    const __nv_bfloat16* kv_sq = a.kv_cache + std::int64_t(a.sequence) * a.kv_seq_stride;
    const int tid              = int(threadIdx.x);
    const int warp             = tid >> 5;
    const int lane             = tid & 31;
    const int mt               = warp >> 2;
    const int w_sub            = warp & 3;
    const int gid              = lane >> 2;
    const int lid              = lane & 3;

    const int r0    = row_base + mt * 16 + gid;
    const int r1    = r0 + 8;
    const int t0    = (r0 < total_rows) ? (r0 / kHeads) : (a.tokens - 1);
    const int t1    = (r1 < total_rows) ? (r1 / kHeads) : (a.tokens - 1);
    const int qabs0 = (r0 < total_rows) ? a.positions[t0] : -1;
    const int qabs1 = (r1 < total_rows) ? a.positions[t1] : -1;

    // A split's key range depends on the largest position among the rows it is shared with. The
    // original CTA covered 64 rows (MTiles = 4), so that range is taken over the 64-row group the
    // CTA's rows lie in, whatever MTiles is: tile boundaries, and with them the online-softmax and
    // split-merge order of every row, are then identical at MTiles 4, 2 and 1 (bit-exact wave
    // filling). Other MTiles (the T = 1 launch, 3) keep one CTA's own rows as the group.
    constexpr int kGroupRows = (64 % Br == 0) ? 64 : Br;
    const int group_base     = (row_base / kGroupRows) * kGroupRows;
    const int t_first        = group_base / kHeads;
    const int t_last = min(a.tokens - 1, (min(group_base + kGroupRows, total_rows) - 1) / kHeads);
    int min_qabs      = 0x7fffffff;
    int max_qabs      = -1;
    for (int t = t_first; t <= t_last; ++t) {
        const int p = a.positions[t];
        min_qabs    = min(min_qabs, p);
        max_qabs    = max(max_qabs, p);
    }
    const int max_vis  = max_qabs + 1;
    const int per      = (max_vis + a.splits - 1) / a.splits;
    const int k0_split = split * per;
    const int k1_split = min(k0_split + per, max_vis);

    const int k_begin = w_sub * 144;
    const int d_base  = w_sub * 128;
    unsigned q_reg[9][4];
    bool q_ok                = true;
    const __nv_bfloat16* qr0 = (r0 < total_rows) ? (a.q_packed + std::int64_t(r0) * kLat + k_begin) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < total_rows) ? (a.q_packed + std::int64_t(r1) * kLat + k_begin) : nullptr;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int d0 = k * 16 + 2 * lid, d1 = d0 + 8;
        if (qr0) {
            q_reg[k][0] = bf162_to_f162_checked(*reinterpret_cast<const __nv_bfloat162*>(qr0 + d0), q_ok);
            q_reg[k][2] = bf162_to_f162_checked(*reinterpret_cast<const __nv_bfloat162*>(qr0 + d1), q_ok);
        } else {
            q_reg[k][0] = q_reg[k][2] = 0u;
        }
        if (qr1) {
            q_reg[k][1] = bf162_to_f162_checked(*reinterpret_cast<const __nv_bfloat162*>(qr1 + d0), q_ok);
            q_reg[k][3] = bf162_to_f162_checked(*reinterpret_cast<const __nv_bfloat162*>(qr1 + d1), q_ok);
        } else {
            q_reg[k][1] = q_reg[k][3] = 0u;
        }
    }
    if constexpr (Br < kGroupRows) {
        // The 64-row CTA voted on every Q element of its group for the exact-FP32 fallback; the CTAs
        // of a smaller tiling also scan their siblings' rows so that the decision stays the same.
        const int g_end = min(group_base + kGroupRows, total_rows);
        for (int r = group_base; r < g_end; ++r) {
            if (r >= row_base && r < row_base + Br) { continue; }
            const unsigned* qw = reinterpret_cast<const unsigned*>(a.q_packed + std::int64_t(r) * kLat);
            for (int i = tid; i < kLat / 2; i += Threads) { q_ok = q_ok && bf16x2_fits_f16(qw[i]); }
        }
    }
    if (__syncthreads_and(q_ok ? 1 : 0) == 0) {
        mla_decode_exact_fp32_fallback<MTiles>(a.q_packed, kv_sq, a.positions, a.tokens, a.splits,
                                               a.scale, a.partial, row_base, total_rows, split,
                                               k0_split, k1_split);
        return;
    }

    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0F; }
    float m0 = -CUDART_INF_F, l0 = 0.0F, m1 = -CUDART_INF_F, l1 = 0.0F;

    const int b_rin             = lane & 7;
    const int b_koff            = ((lane >> 3) & 1) << 3;
    const unsigned kv_base_addr = smem_u32(s_kv);
    const float scale_l2        = a.scale * kLog2E;
    const int qk_r_in_tile      = b_rin + ((lane >> 4) << 3);
    const int pv_r_in_tile      = b_rin + (((lane >> 3) & 1) << 3);
    const int pv_c_in_tile      = (lane >> 4) << 3;
    const int sp_mt_off         = mt * 4 * 16 * Bc;
    // XOR the n8-block index of a row with a function of the row so that a half-warp of LDS.64 / STS
    // touches 32 distinct banks (Bc = 16: rows alternate 0/16 banks, XOR with bit 1 of gid; Bc = 32:
    // every row starts at bank 0, XOR with gid & 3). A pure permutation of the exchange buffer.
    const int sp_x              = (Bc == 16) ? ((gid >> 1) & 1) : (gid & 3);

    for (int p0 = k0_split; p0 < k1_split; p0 += Bc) {
        const int cnt = min(Bc, k1_split - p0);
        bool kv_ok    = true;
        // Stage the tile: every 16-byte load of a batch is issued before its first store.
        constexpr int kItems = (Bc * 72 + Threads - 1) / Threads;
#pragma unroll
        for (int kb = 0; kb < kItems; kb += kStageBatch) {
            uint4 raw[kStageBatch];
#pragma unroll
            for (int j = 0; j < kStageBatch; ++j) {
                const int vi = tid + (kb + j) * Threads;
                const int b  = vi / 72, vcol = vi - b * 72;
                raw[j]       = make_uint4(0, 0, 0, 0);
                if (kb + j < kItems && vi < Bc * 72 && b < cnt) {
                    raw[j] = __ldg(reinterpret_cast<const uint4*>(
                                       kv_sq + std::int64_t(p0 + b) * kLat) + vcol);
                }
            }
#pragma unroll
            for (int j = 0; j < kStageBatch; ++j) {
                const int vi = tid + (kb + j) * Threads;
                if (kb + j < kItems && vi < Bc * 72) {
                    const int b = vi / 72, vcol = vi - b * 72, d0 = vcol * 8;
                    auto* dst = &s_kv[b * kLat + swz8(b, d0)];
                    if (b < cnt) {
                        // Also used by Turing causal attention (bcf2c9c5b7). Preserve the per-CTA
                        // overflow vote even when a previous vector overflowed.
                        kv_ok = ops::store_bf16x8_as_half(dst, raw[j]) && kv_ok;
                    } else {
                        ops::store_vec(dst, make_uint4(0, 0, 0, 0));
                    }
                }
            }
        }
        if (__syncthreads_and(kv_ok ? 1 : 0) == 0) {
            mla_decode_exact_fp32_fallback<MTiles>(a.q_packed, kv_sq, a.positions, a.tokens,
                                                   a.splits, a.scale, a.partial, row_base,
                                                   total_rows, split, k0_split, k1_split);
            return;
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
        unsigned bf[QKNt][2];
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int kcol = k_begin + k * 16 + b_koff;
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                const int r = nt2 * 8 + qk_r_in_tile;
                ldmatrix_x4(bf[nt2][0], bf[nt2][1], bf[nt2 + 1][0], bf[nt2 + 1][1],
                            kv_base_addr + unsigned((r * kLat + swz8(r, kcol)) * 2));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_k8_inplace(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                               q_reg[k][0], q_reg[k][1], bf[nt][0]);
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_k8_inplace(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                               q_reg[k][2], q_reg[k][3], bf[nt][1]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int pc = ((nt ^ sp_x) * 8) + 2 * lid;
            s_part[sp_mt_off + ((w_sub * 16 + gid) * Bc) + pc + 0]     = score[nt][0];
            s_part[sp_mt_off + ((w_sub * 16 + gid) * Bc) + pc + 1]     = score[nt][1];
            s_part[sp_mt_off + ((w_sub * 16 + gid + 8) * Bc) + pc + 0] = score[nt][2];
            s_part[sp_mt_off + ((w_sub * 16 + gid + 8) * Bc) + pc + 1] = score[nt][3];
        }
        __syncthreads();

        const bool full_tile = (cnt == Bc) && (p0 + Bc - 1 <= min_qabs);
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int c0 = nt * 8 + 2 * lid, c1 = c0 + 1;
            const int pq0 = ((nt ^ sp_x) * 8) + 2 * lid, pq1 = pq0 + 1;
            const int b0 = sp_mt_off + gid * Bc, b1 = sp_mt_off + (gid + 8) * Bc;
            float s00 = s_part[b0 + pq0] + s_part[b0 + 16 * Bc + pq0] + s_part[b0 + 32 * Bc + pq0] +
                        s_part[b0 + 48 * Bc + pq0];
            float s01 = s_part[b0 + pq1] + s_part[b0 + 16 * Bc + pq1] + s_part[b0 + 32 * Bc + pq1] +
                        s_part[b0 + 48 * Bc + pq1];
            float s10 = s_part[b1 + pq0] + s_part[b1 + 16 * Bc + pq0] + s_part[b1 + 32 * Bc + pq0] +
                        s_part[b1 + 48 * Bc + pq0];
            float s11 = s_part[b1 + pq1] + s_part[b1 + 16 * Bc + pq1] + s_part[b1 + 32 * Bc + pq1] +
                        s_part[b1 + 48 * Bc + pq1];
            if (!full_tile) {
                s00 = (c0 < cnt && p0 + c0 <= qabs0) ? s00 : -CUDART_INF_F;
                s01 = (c1 < cnt && p0 + c1 <= qabs0) ? s01 : -CUDART_INF_F;
                s10 = (c0 < cnt && p0 + c0 <= qabs1) ? s10 : -CUDART_INF_F;
                s11 = (c1 < cnt && p0 + c1 <= qabs1) ? s11 : -CUDART_INF_F;
            }
            score[nt][0] = s00;
            score[nt][1] = s01;
            score[nt][2] = s10;
            score[nt][3] = s11;
            bm0          = fmaxf(bm0, fmaxf(s00, s01));
            bm1          = fmaxf(bm1, fmaxf(s10, s11));
        }
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));
        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float nm0_s  = nm0 * scale_l2;
        const float nm1_s  = nm1 * scale_l2;
        const float alpha0 = (m0 > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(m0, scale_l2, -nm0_s)) : 0.0F;
        const float alpha1 = (m1 > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(m1, scale_l2, -nm1_s)) : 0.0F;

        unsigned p_frag[PVKs][4];
        float bl0 = 0.0F, bl1 = 0.0F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = (full_tile || score[nt][0] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_s))
                                  : 0.0F;
            const float p01 = (full_tile || score[nt][1] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_s))
                                  : 0.0F;
            const float p10 = (full_tile || score[nt][2] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_s))
                                  : 0.0F;
            const float p11 = (full_tile || score[nt][3] > -CUDART_INF_F)
                                  ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_s))
                                  : 0.0F;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = pack_f16x2_u32(p00, p01);
                p_frag[pk][1] = pack_f16x2_u32(p10, p11);
            } else {
                p_frag[pk][2] = pack_f16x2_u32(p00, p01);
                p_frag[pk][3] = pack_f16x2_u32(p10, p11);
            }
        }
        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= alpha0;
            acc[j][1] *= alpha0;
            acc[j][2] *= alpha1;
            acc[j][3] *= alpha1;
        }

        unsigned vf[4][2];
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            const int r = k * 16 + pv_r_in_tile;
#pragma unroll
            for (int n4 = 0; n4 < 16; n4 += 4) {
                const int c0 = d_base + n4 * 8 + pv_c_in_tile;
                const int c2 = d_base + (n4 + 2) * 8 + pv_c_in_tile;
                ldmatrix_x4_t(vf[0][0], vf[0][1], vf[1][0], vf[1][1],
                              kv_base_addr + unsigned((r * kLat + swz8(r, c0)) * 2));
                ldmatrix_x4_t(vf[2][0], vf[2][1], vf[3][0], vf[3][1],
                              kv_base_addr + unsigned((r * kLat + swz8(r, c2)) * 2));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_k8_inplace(acc[n4 + j][0], acc[n4 + j][1], acc[n4 + j][2], acc[n4 + j][3],
                                   p_frag[k][0], p_frag[k][1], vf[j][0]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_k8_inplace(acc[n4 + j][0], acc[n4 + j][1], acc[n4 + j][2], acc[n4 + j][3],
                                   p_frag[k][2], p_frag[k][3], vf[j][1]);
                }
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const std::size_t stride = 514;
    if (r0 < total_rows) {
        float* dst = a.partial + (std::size_t(r0) * a.splits + split) * stride;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst[d_base + j * 8 + 2 * lid + 0] = acc[j][0];
            dst[d_base + j * 8 + 2 * lid + 1] = acc[j][1];
        }
        if (w_sub == 0 && lid == 0) {
            dst[512] = (m0 > -CUDART_INF_F) ? (m0 * a.scale) : -CUDART_INF_F;
            dst[513] = l0;
        }
    }
    if (r1 < total_rows) {
        float* dst = a.partial + (std::size_t(r1) * a.splits + split) * stride;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dst[d_base + j * 8 + 2 * lid + 0] = acc[j][2];
            dst[d_base + j * 8 + 2 * lid + 1] = acc[j][3];
        }
        if (w_sub == 0 && lid == 0) {
            dst[512] = (m1 > -CUDART_INF_F) ? (m1 * a.scale) : -CUDART_INF_F;
            dst[513] = l1;
        }
    }
#endif
}

// --- Streaming span-grouped prompt MoE kernels (adapted from Basalt-Ada prompt_moe.cpp) ---
__global__ void gather_rows_bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ src,
                                               const std::int32_t* __restrict__ tok_idx, int n,
                                               int hidden, __half* __restrict__ dst,
                                               int* __restrict__ overflow_flag) {
    const int row = int(blockIdx.x);
    if (row >= n) { return; }
    const int t   = tok_idx[row];
    const auto* s = reinterpret_cast<const __nv_bfloat162*>(src + std::int64_t(t) * hidden);
    auto* d       = reinterpret_cast<unsigned*>(dst + std::int64_t(row) * hidden);
    const int h2  = hidden >> 1;
    bool ok       = true;
    for (int i = int(threadIdx.x); i < h2; i += int(blockDim.x)) {
        d[i] = bf162_to_f162_checked(s[i], ok);
    }
    if (!ok && overflow_flag != nullptr) { atomicExch(overflow_flag, 1); }
}

__global__ void gather_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                        const std::int32_t* __restrict__ tok_idx, int n, int hidden,
                                        __nv_bfloat16* __restrict__ dst) {
    const int row = int(blockIdx.x);
    if (row >= n) { return; }
    const int t   = tok_idx[row];
    const auto* s = reinterpret_cast<const uint4*>(src + std::int64_t(t) * hidden);
    auto* d       = reinterpret_cast<uint4*>(dst + std::int64_t(row) * hidden);
    const int h8  = hidden >> 3;
    for (int i = int(threadIdx.x); i < h8; i += int(blockDim.x)) { d[i] = s[i]; }
}

__global__ void situ_interleaved_f16_kernel(const float* __restrict__ gu, int n, int width,
                                            float gate_cap, float up_cap,
                                            __half* __restrict__ out) {
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(n) * width;
    if (idx >= tot) { return; }
    const int r      = int(idx / width);
    const int c      = int(idx % width);
    const float* row = gu + std::int64_t(r) * (2 * width);
    out[idx]         = __float2half_rn(inkling2::situ(row[c], row[width + c], gate_cap, up_cap));
}

__global__ void scatter_add_weighted_f32_kernel(float* __restrict__ dst,
                                                const float* __restrict__ src,
                                                const std::int32_t* __restrict__ tok_idx,
                                                const float* __restrict__ wt, int n, int hidden) {
    const int row = int(blockIdx.x);
    if (row >= n) { return; }
    const int t    = tok_idx[row];
    const float w  = wt[row];
    const auto* s4 = reinterpret_cast<const float4*>(src + std::int64_t(row) * hidden);
    auto* d4       = reinterpret_cast<float4*>(dst + std::int64_t(t) * hidden);
    const int h4   = hidden >> 2;
    for (int i = int(threadIdx.x); i < h4; i += int(blockDim.x)) {
        const float4 sv = s4[i];
        float4 dv       = d4[i];
        dv.x            = fmaf(w, sv.x, dv.x);
        dv.y            = fmaf(w, sv.y, dv.y);
        dv.z            = fmaf(w, sv.z, dv.z);
        dv.w            = fmaf(w, sv.w, dv.w);
        d4[i]           = dv;
    }
}

// Turing sm_75 FP16 Tensor Core (PTX mma.sync.aligned.m16n8k8, FP32 accumulators) 40-head shared-KV
// Flash-MLA prefill kernel (heads=40, kv_lora=512, qk_extra=64, splits=1).
// 1 CTA = 1 token across all 40 heads (3 M-tiles of 16 x 4 sub-warps = 12 warps = 384 threads).
// Cooperative BK=16 KV load into 18.25 KiB __half smem (40x KV sharing), K-split QK^T across all 12 warps,
// register-only quad-shuffle FP32 online softmax (zero S/P smem roundtrip), and 128-dim/warp FP32-accum P@V!
__global__ void __launch_bounds__(384, 2) mla_attention_bf16_tc40_prefill_kernel(MlaAttentionArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kHeads = 40;
    constexpr int kKv    = 512;
    constexpr int kLat   = 576;
    constexpr int kBK    = 16;
    constexpr int kKvPad = 584; // 576 + 8 avoids bank conflicts on half loads

    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }

    const int tid    = threadIdx.x; // 0..383
    const int warp   = tid >> 5;    // 0..11
    const int lane   = tid & 31;    // 0..31
    const int m_tile = warp >> 2;   // 0..2 (rows 0..15, 16..31, 32..47)
    const int w_sub  = warp & 3;    // 0..3 (K-quarter for QK^T; 128-dim output slice for P@V)
    const int g      = lane >> 2;   // 0..7
    const int tl     = lane & 3;    // 0..3

    const int r0 = m_tile * 16 + g;
    const int r1 = r0 + 8;

    const int seq   = a.sequences ? a.sequences[t] : a.sequence;
    const int pos   = a.positions[t];
    const int vis_n = pos + 1;

    const __nv_bfloat16* q_tok = a.q_packed + std::int64_t(t) * kHeads * kLat;
    const __nv_bfloat16* q_r0  = (r0 < kHeads) ? (q_tok + std::int64_t(r0) * kLat) : nullptr;
    const __nv_bfloat16* q_r1  = (r1 < kHeads) ? (q_tok + std::int64_t(r1) * kLat) : nullptr;
    const __nv_bfloat16* kv_sq = a.kv_cache + std::int64_t(seq) * a.kv_seq_stride;

    // 18,688 B (s_kv) + 12,288 B (s_part) = 30,976 B -> 2 CTAs/SM on sm_75!
    __shared__ __half s_kv[kBK][kKvPad];
    __shared__ float s_part[3][4][16][16];

    // 16 n=8 tiles * 4 floats = 64 accumulator floats covering [w_sub*128 .. w_sub*128 + 127]
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc[j][0] = 0.0F; acc[j][1] = 0.0F; acc[j][2] = 0.0F; acc[j][3] = 0.0F;
    }
    float m0 = -__int_as_float(0x7f800000), l0 = 0.0F;
    float m1 = -__int_as_float(0x7f800000), l1 = 0.0F;

    const int k_begin = w_sub * 144; // 576 / 4 = 144 = 18 steps of k=8
    const int d_base  = w_sub * 128;

    for (int p0 = 0; p0 < vis_n; p0 += kBK) {
        const int cnt = min(kBK, vis_n - p0);

        // 1. Cooperative vectorized uint4 (8xBF16 -> 8x__half) load of BK=16 KV rows (16*72 = 1152 vecs = 3/thread)
        for (int vi = tid; vi < kBK * 72; vi += 384) {
            const int b    = vi / 72;
            const int vcol = vi - b * 72;
            const int d0   = vcol * 8;
            __half2* dst2  = reinterpret_cast<__half2*>(&s_kv[b][d0]);
            if (b < cnt) {
                const uint4 raw = reinterpret_cast<const uint4*>(
                    kv_sq + std::int64_t(p0 + b) * kLat)[vcol];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                dst2[0] = __floats2half2_rn(f0.x, f0.y);
                dst2[1] = __floats2half2_rn(f1.x, f1.y);
                dst2[2] = __floats2half2_rn(f2.x, f2.y);
                dst2[3] = __floats2half2_rn(f3.x, f3.y);
            } else {
                const __half2 z = __floats2half2_rn(0.0F, 0.0F);
                dst2[0] = z; dst2[1] = z; dst2[2] = z; dst2[3] = z;
            }
        }
        __syncthreads();

        // 2. QK^T on FP16 Tensor Cores (each sub-warp computes 144 K-dims = 18 mma steps for cols 0..7 & 8..15)
        float qk0_0 = 0.0F, qk0_1 = 0.0F, qk0_2 = 0.0F, qk0_3 = 0.0F;
        float qk1_0 = 0.0F, qk1_1 = 0.0F, qk1_2 = 0.0F, qk1_3 = 0.0F;
#pragma unroll
        for (int ks = 0; ks < 144; ks += 8) {
            const int kk = k_begin + ks + 2 * tl;
            const std::uint32_t a0 = q_r0 ? bf162_to_half2_u32(*reinterpret_cast<const __nv_bfloat162*>(q_r0 + kk)) : 0U;
            const std::uint32_t a1 = q_r1 ? bf162_to_half2_u32(*reinterpret_cast<const __nv_bfloat162*>(q_r1 + kk)) : 0U;
            const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&s_kv[g][kk]);
            const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&s_kv[g + 8][kk]);
            mma_m16n8k8_f32_f16(qk0_0, qk0_1, qk0_2, qk0_3, a0, a1, b0, qk0_0, qk0_1, qk0_2, qk0_3);
            mma_m16n8k8_f32_f16(qk1_0, qk1_1, qk1_2, qk1_3, a0, a1, b1, qk1_0, qk1_1, qk1_2, qk1_3);
        }
        s_part[m_tile][w_sub][g][2 * tl + 0]     = qk0_0;
        s_part[m_tile][w_sub][g][2 * tl + 1]     = qk0_1;
        s_part[m_tile][w_sub][g + 8][2 * tl + 0] = qk0_2;
        s_part[m_tile][w_sub][g + 8][2 * tl + 1] = qk0_3;
        s_part[m_tile][w_sub][g][8 + 2 * tl + 0] = qk1_0;
        s_part[m_tile][w_sub][g][8 + 2 * tl + 1] = qk1_1;
        s_part[m_tile][w_sub][g + 8][8 + 2 * tl + 0] = qk1_2;
        s_part[m_tile][w_sub][g + 8][8 + 2 * tl + 1] = qk1_3;
        __syncthreads();

        // 3. Reduce K-partials + register-only quad-shuffle FP32 online softmax
        const int c0 = 2 * tl, c1 = 2 * tl + 1, c2 = 8 + 2 * tl, c3 = 8 + 2 * tl + 1;
        float s00 = 0.0F, s01 = 0.0F, s02 = 0.0F, s03 = 0.0F;
        float s10 = 0.0F, s11 = 0.0F, s12 = 0.0F, s13 = 0.0F;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            s00 += s_part[m_tile][w][g][c0];
            s01 += s_part[m_tile][w][g][c1];
            s02 += s_part[m_tile][w][g][c2];
            s03 += s_part[m_tile][w][g][c3];
            s10 += s_part[m_tile][w][g + 8][c0];
            s11 += s_part[m_tile][w][g + 8][c1];
            s12 += s_part[m_tile][w][g + 8][c2];
            s13 += s_part[m_tile][w][g + 8][c3];
        }
        const float ninf = -__int_as_float(0x7f800000);
        s00 = (c0 < cnt) ? (s00 * a.scale) : ninf;
        s01 = (c1 < cnt) ? (s01 * a.scale) : ninf;
        s02 = (c2 < cnt) ? (s02 * a.scale) : ninf;
        s03 = (c3 < cnt) ? (s03 * a.scale) : ninf;
        s10 = (c0 < cnt) ? (s10 * a.scale) : ninf;
        s11 = (c1 < cnt) ? (s11 * a.scale) : ninf;
        s12 = (c2 < cnt) ? (s12 * a.scale) : ninf;
        s13 = (c3 < cnt) ? (s13 * a.scale) : ninf;

        float mt0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
        float mt1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffU, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffU, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffU, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffU, mt1, 2));

        const float m0_n = fmaxf(m0, mt0);
        const float m1_n = fmaxf(m1, mt1);
        const float a0_s = (p0 == 0) ? 0.0F : expf(m0 - m0_n);
        const float a1_s = (p0 == 0) ? 0.0F : expf(m1 - m1_n);

        const float p00 = (c0 < cnt) ? expf(s00 - m0_n) : 0.0F;
        const float p01 = (c1 < cnt) ? expf(s01 - m0_n) : 0.0F;
        const float p02 = (c2 < cnt) ? expf(s02 - m0_n) : 0.0F;
        const float p03 = (c3 < cnt) ? expf(s03 - m0_n) : 0.0F;
        const float p10 = (c0 < cnt) ? expf(s10 - m1_n) : 0.0F;
        const float p11 = (c1 < cnt) ? expf(s11 - m1_n) : 0.0F;
        const float p12 = (c2 < cnt) ? expf(s12 - m1_n) : 0.0F;
        const float p13 = (c3 < cnt) ? expf(s13 - m1_n) : 0.0F;

        float lt0 = (p00 + p01) + (p02 + p03);
        float lt1 = (p10 + p11) + (p12 + p13);
        lt0 += __shfl_xor_sync(0xffffffffU, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffffU, lt0, 2);
        lt1 += __shfl_xor_sync(0xffffffffU, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffffU, lt1, 2);

        l0 = fmaf(l0, a0_s, lt0);
        l1 = fmaf(l1, a1_s, lt1);
        m0 = m0_n;
        m1 = m1_n;

        // Pack P directly into mma.m16n8k8 A-fragments (zero smem!)
        const __half2 ph0_0 = __floats2half2_rn(p00, p01);
        const __half2 ph1_0 = __floats2half2_rn(p10, p11);
        const __half2 ph0_8 = __floats2half2_rn(p02, p03);
        const __half2 ph1_8 = __floats2half2_rn(p12, p13);
        const std::uint32_t pa0_0 = *reinterpret_cast<const std::uint32_t*>(&ph0_0);
        const std::uint32_t pa1_0 = *reinterpret_cast<const std::uint32_t*>(&ph1_0);
        const std::uint32_t pa0_8 = *reinterpret_cast<const std::uint32_t*>(&ph0_8);
        const std::uint32_t pa1_8 = *reinterpret_cast<const std::uint32_t*>(&ph1_8);

        // 4. Rescale running FP32 accumulators + P @ V on FP16 Tensor Cores (16 n=8 tiles = 128 output dims/warp)
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= a0_s;
            acc[j][1] *= a0_s;
            acc[j][2] *= a1_s;
            acc[j][3] *= a1_s;
            const int d_col = d_base + j * 8 + g;
            const __half2 vb0 = __halves2half2(s_kv[2 * tl + 0][d_col], s_kv[2 * tl + 1][d_col]);
            const __half2 vb8 = __halves2half2(s_kv[8 + 2 * tl + 0][d_col], s_kv[8 + 2 * tl + 1][d_col]);
            const std::uint32_t b0_u = *reinterpret_cast<const std::uint32_t*>(&vb0);
            const std::uint32_t b8_u = *reinterpret_cast<const std::uint32_t*>(&vb8);
            mma_m16n8k8_f32_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                pa0_0, pa1_0, b0_u,
                                acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            mma_m16n8k8_f32_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                pa0_8, pa1_8, b8_u,
                                acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        }
        __syncthreads();
    }

    const float inv0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
    const float inv1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
    if (r0 < kHeads) {
        __nv_bfloat162* out0 = reinterpret_cast<__nv_bfloat162*>(
            a.out + std::int64_t(t * kHeads + r0) * kKv + d_base);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out0[j * 4 + tl] = __floats2bfloat162_rn(acc[j][0] * inv0, acc[j][1] * inv0);
        }
    }
    if (r1 < kHeads) {
        __nv_bfloat162* out1 = reinterpret_cast<__nv_bfloat162*>(
            a.out + std::int64_t(t * kHeads + r1) * kKv + d_base);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out1[j * 4 + tl] = __floats2bfloat162_rn(acc[j][2] * inv1, acc[j][3] * inv1);
        }
    }
#endif
}

__global__ void mla_attention_bf16_reduce_kernel(int th_total, int kv_lora, int splits,
                                                 const float* __restrict__ partial,
                                                 __nv_bfloat16* __restrict__ out) {
    const int th  = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads -> 2 elems each for kv_lora=512
    if (th >= th_total) { return; }
    const std::size_t stride = std::size_t(kv_lora) + 2;
    const float* base        = partial + std::size_t(th) * splits * stride;

    float m_all = -__int_as_float(0x7f800000);
    for (int s = 0; s < splits; ++s) { m_all = fmaxf(m_all, base[s * stride + kv_lora + 0]); }
    float l_all = 0.0F, acc0 = 0.0F, acc1 = 0.0F;
    for (int s = 0; s < splits; ++s) {
        const float ms = base[s * stride + kv_lora + 0];
        const float ls = base[s * stride + kv_lora + 1];
        if (ls <= 0.0F) { continue; }
        const float w = expf(ms - m_all);
        l_all         = fmaf(w, ls, l_all);
        acc0          = fmaf(w, base[s * stride + tid], acc0);
        acc1          = fmaf(w, base[s * stride + tid + 256], acc1);
    }
    const float inv        = l_all > 0.0F ? (1.0F / l_all) : 0.0F;
    __nv_bfloat16* out_row = out + std::int64_t(th) * kv_lora;
    out_row[tid]           = __float2bfloat16(acc0 * inv);
    out_row[tid + 256]     = __float2bfloat16(acc1 * inv);
}

__global__ void mla_gate_mul_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                    std::int64_t n, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(attn[i] * sigmoid_f(gate[i])); }
}

// --- SiTU-GLU, Router, MoE Combine, Steering ---
__global__ void situ_dense_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  std::int64_t n, float gate_cap, float up_cap,
                                  __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16(inkling2::situ(gate[i], up[i], gate_cap, up_cap));
    }
}

__global__ void situ_dense_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      std::int64_t n, float gate_cap, float up_cap,
                                      __half* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2half_rn(inkling2::situ(gate[i], up[i], gate_cap, up_cap));
    }
}

__global__ void situ_interleaved_kernel(const float* __restrict__ gu, int pairs, int width,
                                        float gate_cap, float up_cap,
                                        __nv_bfloat16* __restrict__ out) {
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(pairs) * width;
    if (idx >= tot) { return; }
    const int p    = int(idx / width);
    const int i    = int(idx % width);
    const float* r = gu + std::int64_t(p) * (2 * width);
    out[idx]       = __float2bfloat16(inkling2::situ(r[i], r[width + i], gate_cap, up_cap));
}

// Fused float4 warp-shuffle SiTU -> BF16 round -> Q8_1 vector activation.
// Ported from src/models/inkling2/kernels.cu:situ_q8_f4_kernel (unit scale for Raon-1).
__global__ void __launch_bounds__(128)
situ_q8_f4_kernel(const float* __restrict__ gu, int width, float gate_cap, float up_cap,
                  std::int8_t* __restrict__ qs, half2* __restrict__ ds) {
    const int p  = int(blockIdx.x);
    const int q  = int(blockIdx.y) * 128 + int(threadIdx.x);
    const int r0 = 4 * q;
    if (r0 >= width) { return; }
    const float* row = gu + std::int64_t(p) * (2 * width);
    const float4 gv  = *reinterpret_cast<const float4*>(row + r0);
    const float4 uv  = *reinterpret_cast<const float4*>(row + width + r0);
    const auto one   = [&](float g, float u) {
        return __bfloat162float(__float2bfloat16(inkling2::situ(g, u, gate_cap, up_cap)));
    };
    float v[4] = {one(gv.x, uv.x), one(gv.y, uv.y), one(gv.z, uv.z), one(gv.w, uv.w)};
    const unsigned mask8 = 0xFFu << (int(threadIdx.x) & 24);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, o)); }
    float t[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { t[e] = v[e] + __shfl_xor_sync(mask8, v[e], 4); }
#pragma unroll
    for (int e = 0; e < 4; ++e) { t[e] += __shfl_xor_sync(mask8, t[e], 2); }
#pragma unroll
    for (int e = 0; e < 4; ++e) { t[e] += __shfl_xor_sync(mask8, t[e], 1); }
    const float sum = (t[0] + t[1]) + (t[2] + t[3]);
    const float d   = amax / 127.0F;
    char4 c         = make_char4(0, 0, 0, 0);
    if (d != 0.0F) {
        c = make_char4(static_cast<signed char>(roundf(v[0] / d)),
                       static_cast<signed char>(roundf(v[1] / d)),
                       static_cast<signed char>(roundf(v[2] / d)),
                       static_cast<signed char>(roundf(v[3] / d)));
    }
    *reinterpret_cast<char4*>(qs + std::int64_t(p) * width + r0) = c;
    if ((q & 7) == 0) {
        ds[std::int64_t(p) * (width / 32) + (q >> 3)] = make_half2(__float2half(d), __float2half(sum));
    }
}

struct SituMiddle {
    const float* gate_up;
    int width;
    float beta, linear_beta;

    __device__ __forceinline__ float one(int pair, int i) const {
        const float* base = gate_up + std::int64_t(pair) * (2 * width);
        return inkling2::situ(base[i], base[width + i], beta, linear_beta);
    }

    __device__ __forceinline__ float4 operator()(int pair, int i0) const {
        return make_float4(one(pair, i0), one(pair, i0 + 1), one(pair, i0 + 2), one(pair, i0 + 3));
    }
};

// Sigmoid + bias top-6 routing with NaN-safe ordering (matches commit 1c9160fde).
__global__ void route_sigmoid_bias_kernel(const float* __restrict__ logits,
                                          const float* __restrict__ bias, int experts, int top_k,
                                          float scale, std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights, ExpertRouteBias held) {
    const int t = blockIdx.x;
    if (threadIdx.x != 0) { return; }
    const float* row = logits + std::int64_t(t) * experts;
    constexpr int kMaxK = 16;
    float best_sel[kMaxK];
    float best_sc[kMaxK];
    int best_id[kMaxK];
    for (int k = 0; k < top_k; ++k) {
        best_sel[k] = -__int_as_float(0x7f800000);
        best_sc[k]  = 0.0F;
        best_id[k]  = -1;
    }
    for (int e = 0; e < experts; ++e) {
        const float sc  = sigmoid_f(row[e]);
        const float b   = bias ? bias[e] : 0.0F;
        const float hb  = expert_route_bonus(held, e);
        const float sel = sc + b + hb;
        if (sel != sel) { continue; } // NaN-safe
        int pos = top_k;
        while (pos > 0 && (sel > best_sel[pos - 1] ||
                           (sel == best_sel[pos - 1] && (best_id[pos - 1] < 0 || e < best_id[pos - 1])))) {
            --pos;
        }
        if (pos < top_k) {
            for (int j = top_k - 1; j > pos; --j) {
                best_sel[j] = best_sel[j - 1];
                best_sc[j]  = best_sc[j - 1];
                best_id[j]  = best_id[j - 1];
            }
            best_sel[pos] = sel;
            best_sc[pos]  = sc;
            best_id[pos]  = e;
        }
    }
    float sum = 0.0F;
    for (int k = 0; k < top_k; ++k) { sum += best_sc[k]; }
    const float denom = fmaxf(sum, 1e-20F);
    for (int k = 0; k < top_k; ++k) {
        ids[t * top_k + k]     = best_id[k] >= 0 ? best_id[k] : k;
        weights[t * top_k + k] = (best_sc[k] / denom) * scale;
    }
}

// --- WP4: warp-per-token router -------------------------------------------------------------------
// Same selection and weights as route_sigmoid_bias_kernel above, bit for bit, by one warp per token
// instead of one thread: lane l scores experts l, l + 32, ... (sigmoid_f, the bias and the held-expert
// bonus added in the same order), then top_k rounds of "the lanes' best heads" pick the winner by
// (score descending, expert index ascending) with NaN scores never a candidate, exactly the total
// order the sequential insertion list realises. The weights are the winners' unbiased scores summed
// in rank order from 0.0f (same additions), divided by max(sum, 1e-20f) and multiplied by `scale`.
// Fewer than top_k candidates leave the id at its rank and the weight at (0 / denom) * scale as before.
// Pattern and key mapping adapted from iamwavecut/ninfer-all@60c6a287b:src/ops/moe_route/moe_route.cu
// (select_token / order_key / warp_best, Apache-2.0); the scoring is Raon's.
__device__ __forceinline__ unsigned int route_order_key(float value) {
    // A score as an unsigned key in score order, both zeros one key (they tie in the float compare
    // of the reference kernel). Never 0 for a number: -inf maps to 0x007fffff.
    const unsigned int u = __float_as_uint(value == 0.0F ? 0.0F : value);
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

// One token's routing by the calling warp (all 32 lanes). `row` holds the token's logits; they are read
// with ld.cg because the fused router GEMV's last CTA reads rows other CTAs wrote.
template <int PerLane>
__device__ __forceinline__ void route_token_warp(const float* __restrict__ row,
                                                 const float* __restrict__ bias, int experts,
                                                 int top_k, float scale, int lane,
                                                 std::int32_t* __restrict__ ids_t,
                                                 float* __restrict__ weights_t,
                                                 const ExpertRouteBias& held) {
    unsigned int key[PerLane]; // 0 = no candidate
    float sc[PerLane];
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e = lane + 32 * i;
        key[i]      = 0u;
        sc[i]       = 0.0F;
        if (e < experts) {
            const float s   = sigmoid_f(__ldcg(row + e));
            const float b   = bias ? bias[e] : 0.0F;
            const float hb  = expert_route_bonus(held, e);
            const float sel = s + b + hb;
            sc[i]           = s;
            if (sel == sel) { key[i] = route_order_key(sel); } // NaN-safe
        }
    }
    int my_id   = -1; // lane r keeps rank r
    float my_sc = 0.0F;
#pragma unroll 1
    for (int r = 0; r < top_k; ++r) {
        // The lane's best head: the largest key, the lowest expert (= lowest i) among equals.
        unsigned int top = key[0];
        int li           = 0;
#pragma unroll
        for (int i = 1; i < PerLane; ++i) {
            if (key[i] > top) {
                top = key[i];
                li  = i;
            }
        }
        int win = lane + 32 * li;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned int other = __shfl_xor_sync(0xffffffffu, top, offset);
            const int other_win      = __shfl_xor_sync(0xffffffffu, win, offset);
            if (other > top || (other == top && other_win < win)) {
                top = other;
                win = other_win;
            }
        }
        const int owner = win & 31, slot = win >> 5;
        float w_sc      = 0.0F;
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            if (i == slot) { w_sc = sc[i]; }
        }
        w_sc = __shfl_sync(0xffffffffu, w_sc, owner);
        if (top != 0u) {
            if (lane == owner) {
#pragma unroll
                for (int i = 0; i < PerLane; ++i) {
                    if (i == slot) { key[i] = 0u; }
                }
            }
            if (lane == r) {
                my_id = win;
                my_sc = w_sc;
            }
        }
    }
    float sum = 0.0F;
    for (int r = 0; r < top_k; ++r) { sum += __shfl_sync(0xffffffffu, my_sc, r); }
    const float denom = fmaxf(sum, 1e-20F);
    if (lane < top_k) {
        ids_t[lane]     = my_id >= 0 ? my_id : lane;
        weights_t[lane] = (my_sc / denom) * scale;
    }
}

template <int PerLane>
__global__ void __launch_bounds__(128)
    route_sigmoid_bias_warp_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                   int tokens, int experts, int top_k, float scale,
                                   std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                   ExpertRouteBias held) {
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= tokens) { return; } // whole warps only
    route_token_warp<PerLane>(logits + std::int64_t(t) * experts, bias, experts, top_k, scale, lane,
                              ids + t * top_k, weights + t * top_k, held);
}

// The router GEMV (gemv_f32_kernel's arithmetic, one CTA a logit row) with the route selection folded in:
// the last CTA to finish (atomic counter, self-resetting) routes every token with one warp each. One
// launch instead of two on the pre-publish critical path.
// gemv_f32_kernel runs 256 threads a CTA, which at 128 rows is 4 CTAs a SM and a second wave of 8 CTAs; this
// kernel runs 128 physical threads that each play two of its 256 "virtual" threads (v = p and p + 128),
// so every per-thread accumulation (elements v + 256 j in ascending j, the same fused statements) and
// every reduction step (warp_sum over the 32 lanes of virtual warp w, then the eight warp totals through
// warp_sum) is the original's, and all 128 CTAs are resident at once.
template <int PerLane>
__global__ void __launch_bounds__(128)
    gemv_f32_route_kernel(int m, int n, int k, const float* __restrict__ w,
                          const float* __restrict__ x, float* __restrict__ out,
                          const float* __restrict__ bias, int top_k, float scale,
                          std::int32_t* __restrict__ ids, float* __restrict__ weights,
                          ExpertRouteBias held, unsigned int* __restrict__ counter) {
    const int row = blockIdx.x;
    const float* wr = w + std::int64_t(row) * k;
    float acc_lo[kGemvMaxN], acc_hi[kGemvMaxN]; // virtual threads p and p + 128
#pragma unroll
    for (int t = 0; t < kGemvMaxN; ++t) { acc_lo[t] = 0.0F; acc_hi[t] = 0.0F; }
    const int k4      = k >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    // Every weight load (and token 0's input) is issued before the first FMA: the loop of gemv_f32_kernel
    // pays one L2 round trip per iteration, this pays one. Per virtual thread the elements are still
    // v + 256 j in ascending j with the same statement.
    constexpr int kIter = 3; // ceil(640 / 256); k4 <= 768 (hidden <= 3072) takes this path
    if (k4 <= 256 * kIter) {
        float4 wl[kIter], wh[kIter], xl[kIter], xh[kIter];
#pragma unroll
        for (int j = 0; j < kIter; ++j) {
            const int il = int(threadIdx.x) + 256 * j, ih = il + 128;
            if (il < k4) { wl[j] = wr4[il]; xl[j] = reinterpret_cast<const float4*>(x)[il]; }
            if (ih < k4) { wh[j] = wr4[ih]; xh[j] = reinterpret_cast<const float4*>(x)[ih]; }
        }
#pragma unroll
        for (int j = 0; j < kIter; ++j) {
            const int il = int(threadIdx.x) + 256 * j, ih = il + 128;
            if (il < k4) { acc_lo[0] += wl[j].x * xl[j].x + wl[j].y * xl[j].y + wl[j].z * xl[j].z + wl[j].w * xl[j].w; }
            if (ih < k4) { acc_hi[0] += wh[j].x * xh[j].x + wh[j].y * xh[j].y + wh[j].z * xh[j].z + wh[j].w * xh[j].w; }
        }
#pragma unroll
        for (int t = 1; t < kGemvMaxN; ++t) {
            if (t < n) {
#pragma unroll
                for (int j = 0; j < kIter; ++j) {
                    const int il = int(threadIdx.x) + 256 * j, ih = il + 128;
                    if (il < k4) {
                        const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[il];
                        acc_lo[t] += wl[j].x * xv.x + wl[j].y * xv.y + wl[j].z * xv.z + wl[j].w * xv.w;
                    }
                    if (ih < k4) {
                        const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[ih];
                        acc_hi[t] += wh[j].x * xv.x + wh[j].y * xv.y + wh[j].z * xv.z + wh[j].w * xv.w;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float* acc = half == 0 ? acc_lo : acc_hi;
            for (int i = int(threadIdx.x) + 128 * half; i < k4; i += 256) {
                const float4 wv = wr4[i];
#pragma unroll
                for (int t = 0; t < kGemvMaxN; ++t) {
                    if (t < n) {
                        const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[i];
                        acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                    }
                }
            }
        }
    }
    // (k is a multiple of 4 on the routed shape; the scalar tail of gemv_f32_kernel does not exist here.)
    __shared__ float smem[8];
    __shared__ bool s_last;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
#pragma unroll
    for (int t = 0; t < kGemvMaxN; ++t) {
        if (t >= n) { break; }
        const float lo = warp_sum(acc_lo[t]); // virtual warp `warp`
        const float hi = warp_sum(acc_hi[t]); // virtual warp 4 + `warp`
        if (lane == 0) {
            smem[warp]     = lo;
            smem[4 + warp] = hi;
        }
        __syncthreads();
        float total = 0.0F;
        if (warp == 0) {
            total = lane < 8 ? smem[lane] : 0.0F;
            total = warp_sum(total);
            if (lane == 0) { out[std::int64_t(t) * m + row] = total; }
        }
        __syncthreads(); // smem is reused by the next token
    }
    if (threadIdx.x == 0) {
        __threadfence();
        s_last = atomicAdd(counter, 1U) == gridDim.x - 1U;
    }
    __syncthreads();
    if (!s_last) { return; }
    __threadfence();
    if (threadIdx.x == 0) { *counter = 0U; }
    for (int t = warp; t < n; t += 4) {
        route_token_warp<PerLane>(out + std::int64_t(t) * m, bias, m, top_k, scale, lane,
                                  ids + t * top_k, weights + t * top_k, held);
    }
}

__global__ void moe_combine_replace_kernel(float* __restrict__ y,
                                           const unsigned long long* __restrict__ fixed,
                                           std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = static_cast<float>(static_cast<double>(static_cast<std::int64_t>(fixed[i])) * (1.0 / 4294967296.0)); }
}

__global__ void add_fixed_kernel(unsigned long long* __restrict__ sums,
                                 const unsigned long long* __restrict__ products,
                                 const std::int32_t* __restrict__ flag, std::int64_t n) {
    if (flag != nullptr && *flag == 0) { return; }
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { sums[i] += products[i]; }
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src,
                               std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

__global__ void add_effort_steer_kernel(float* __restrict__ dst, const float* __restrict__ steer,
                                        const float* __restrict__ alphas, int tokens, int width) {
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(tokens) * width;
    if (idx >= tot) { return; }
    const int t   = int(idx / width);
    const int d   = int(idx % width);
    const float a = alphas[t];
    if (a != 0.0F) { dst[idx] = fmaf(a, steer[d], dst[idx]); }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __bfloat162float(in[i]); }
}

// --- Decode/verify MLA CTA schedule (T = 2..8, 12 splits) ---
// Wave filling: the rows (40 heads x T tokens) of a verify call are cut into CTAs of MTiles 16-row
// tiles. The original 4-tile CTA leaves 24..60 CTAs on 30 SMs (a 6-CTA second wave at T = 4, 80%
// fill at T = 2/3/5/6, three of four tiles of the last CTA padding at T = 2); smaller CTAs fill the
// waves, optionally two per SM. Per-row arithmetic is independent of MTiles: Bc = 16, the 4-way
// K split, 12 splits and the split key ranges (kGroupRows in the kernel) are all unchanged.
// Wave-fill policy after ninfer-all@e630ec624 small_t.cpp float_partial_ctas_per_sm (Apache-2.0).

MlaVerifySchedule parse_mla_verify_schedule() {
    MlaVerifySchedule sch{};
    for (int t = 0; t < 9; ++t) {
        sch.mtiles[t]     = 4;
        sch.min_blocks[t] = 1;
    }
    // Default ("auto"), from the standalone sweep on the RTX 2060 (32K and 129K context, T = 2..8, all
    // schedules bit-identical): two 2-tile CTAs per SM where the 4-tile tiling leaves a partial wave
    // or padding (T = 2, 4, 5: 24, 36, 48 CTAs of 30 SMs), the 4-tile CTA elsewhere (T = 3, 6, 7, 8:
    // 2-6% faster, one KV staging per 4 tiles).
    for (int t : {2, 4, 5}) {
        sch.mtiles[t]     = 2;
        sch.min_blocks[t] = 2;
    }
    const char* env = std::getenv("NINFER_RAON_MLA_WAVE");
    if (env == nullptr || std::string(env) == "auto") { return sch; }
    if (std::string(env) == "legacy") {
        for (int t = 2; t <= 8; ++t) {
            sch.mtiles[t]     = 4;
            sch.min_blocks[t] = 1;
        }
        return sch;
    }
    // "T=MxB[,T=MxB...]" on top of "auto", e.g. "4=2x2,5=4x1"; MxB in {4x1, 2x1, 2x2}.
    const char* p = env;
    while (*p != '\0') {
        int t = 0, m = 0, b = 0, used = 0;
        if (std::sscanf(p, "%d=%dx%d%n", &t, &m, &b, &used) == 3 && t >= 2 && t <= 8 &&
            ((m == 4 && b == 1) || (m == 2 && (b == 1 || b == 2)))) {
            sch.mtiles[t]     = std::int8_t(m);
            sch.min_blocks[t] = std::int8_t(b);
            p += used;
            if (*p == ',') { ++p; }
        } else {
            throw std::runtime_error(std::string("raon1: bad NINFER_RAON_MLA_WAVE: ") + env);
        }
    }
    return sch;
}

MlaVerifySchedule& mla_verify_schedule_storage() {
    static MlaVerifySchedule sch = parse_mla_verify_schedule();
    return sch;
}

template <int M, int B>
void launch_mla_verify_tiles(const MlaAttentionArgs& args, int th_total, cudaStream_t stream) {
    constexpr int kSmem = 16 * 576 * int(sizeof(__half)) + M * 4 * 16 * 16 * int(sizeof(float));
    static_assert(kSmem <= 48 * 1024, "needs no dynamic-smem opt-in");
    const dim3 grid((th_total + 16 * M - 1) / (16 * M), args.splits);
    mla_decode_tc_safe_sm75_kernel<M, 16, B><<<grid, M * 128, kSmem, stream>>>(args);
}

void launch_mla_verify(const MlaAttentionArgs& args, int th_total, cudaStream_t stream) {
    const auto& sch = mla_verify_schedule_storage();
    const int t     = args.tokens;
    const int m     = (t >= 2 && t <= 8) ? sch.mtiles[t] : 4;
    const int b     = (t >= 2 && t <= 8) ? sch.min_blocks[t] : 1;
    if (m == 2 && b == 2) {
        launch_mla_verify_tiles<2, 2>(args, th_total, stream);
    } else if (m == 2 && b == 1) {
        launch_mla_verify_tiles<2, 1>(args, th_total, stream);
    } else {
        launch_mla_verify_tiles<4, 1>(args, th_total, stream);
    }
}

} // namespace

void init_sm75_kernels() {
    static std::once_flag once;
    std::call_once(once, [] {
        (void)mla_verify_schedule_storage(); // parse NINFER_RAON_MLA_WAVE here, not inside a graph capture
        if (current_cc() >= 750) {
            constexpr int kSm3_32 = 32 * 576 * int(sizeof(__half)) + 3 * 4 * 16 * 32 * int(sizeof(float));
            RAON_CUDA_CHECK(cudaFuncSetAttribute(mla_decode_tc_safe_sm75_kernel<3, 32>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 kSm3_32));
        }
    });
}

MlaVerifySchedule mla_verify_schedule() { return mla_verify_schedule_storage(); }

void set_mla_verify_schedule(const MlaVerifySchedule& sch) { mla_verify_schedule_storage() = sch; }

void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out,
              cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (n <= kGemvMaxN) {
        gemv_f32_kernel<<<m, 256, 0, stream>>>(m, n, k, w, x, out);
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasSgemm(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, k, x, k,
                    &beta, out, m) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("raon1: cublasSgemm failed");
    }
}

void gemm_f16_f32(int m, int n, int k, const __half* w, const __half* x, float* out,
                  cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, out, CUDA_R_32F, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("raon1: cublasGemmEx (f16->f32) failed");
    }
}

void bf16_to_f16_checked(const __nv_bfloat16* in, __half* out, std::int64_t n, int* overflow_flag,
                         cudaStream_t stream) {
    if (n <= 0) { return; }
#if defined(NINFER_SM75_FORMS)
    const auto addresses = reinterpret_cast<std::uintptr_t>(in) | reinterpret_cast<std::uintptr_t>(out);
    if ((n & 7) == 0 && (addresses & 15) == 0 && current_cc() >= 750) {
        const std::int64_t vectors = n / 8;
        bf16_to_f16_vec8_kernel<<<int((vectors + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), vectors, overflow_flag);
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    const std::int64_t work = (n + 1) >> 1;
    bf16_to_f16_checked_kernel<<<int((work + 255) / 256), 256, 0, stream>>>(in, out, n,
                                                                            overflow_flag);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void check_f16_finite(const __half* in, std::int64_t n, int* overflow_flag, cudaStream_t stream) {
    if (n <= 0 || overflow_flag == nullptr) { return; }
    if ((n & 7) == 0 && (reinterpret_cast<std::uintptr_t>(in) & 15) == 0) {
        const std::int64_t vectors = n / 8;
        check_f16_finite_vec8_kernel<<<int((vectors + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(in), vectors, overflow_flag);
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t work = (n + 1) >> 1;
    check_f16_finite_kernel<<<int((work + 255) / 256), 256, 0, stream>>>(in, n, overflow_flag);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   float* f32_scratch, std::size_t f32_scratch_floats, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (n <= kGemvMaxN) {
        const int blocks = (m + kBf16GemvWarps - 1) / kBf16GemvWarps;
        gemv_bf16_f32_kernel<<<blocks, kBf16GemvWarps * 32, 0, stream>>>(m, n, k, w, x, out);
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
    // On Turing sm_75 (cc < 800), cuBLAS BF16 runs slow software emulation (2.3 TFLOP/s vs 5.2 TFLOP/s FP32).
    // Cast to FP32 and use cublasSgemm when scratch fits: exact FP32 accumulation + 2.3x faster.
    const std::size_t need = std::size_t(m) * k + std::size_t(n) * k;
    if (current_cc() < 800 && f32_scratch != nullptr && need <= f32_scratch_floats) {
        float* w_f32 = f32_scratch;
        float* x_f32 = f32_scratch + std::size_t(m) * k;
        bf16_to_f32(w, w_f32, std::int64_t(m) * k, stream);
        bf16_to_f32(x, x_f32, std::int64_t(n) * k, stream);
        gemm_f32(m, n, k, w_f32, x_f32, out, stream);
        return;
    }
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_32F, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("raon1: cublasGemmEx (bf16->f32) failed");
    }
}

void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                const __nv_bfloat16* b, float* out, cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || n <= 0 || k <= 0) { return; }
    if (tokens <= kGemvMaxN && (k & 7) == 0) {
        const dim3 grid((n + kBf16GemvWarps - 1) / kBf16GemvWarps, heads);
        batched_head_gemv_bf16_f32_kernel<<<grid, kBf16GemvWarps * 32, 0, stream>>>(
            tokens, heads, n, k, a, b, out);
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid((n + 31) / 32, (tokens + 31) / 32, heads);
    const dim3 block(16, 16);
    batched_head_gemm_bf16_f32_tiled_kernel<<<grid, block, 0, stream>>>(
        tokens, heads, n, k, a, b, out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void gather_bf16_to_f32(const __nv_bfloat16* table, const std::int32_t* tokens, int count,
                        int hidden, std::int64_t dst_stride, float* dst, cudaStream_t stream) {
    if (count <= 0) { return; }
    gather_bf16_to_f32_kernel<<<count, 256, 0, stream>>>(table, tokens, count, hidden, dst_stride,
                                                         dst);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(tokens) * hidden;
    if (tot <= 0 || streams <= 1) { return; }
    expand_streams_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(h, tokens, streams, hidden);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void hc_pre_norm(const float* h, const __nv_bfloat16* fn, const float* scale, const float* base,
                 const float* norm_w, int tokens, int hidden, float mhc_eps, float rms_eps,
                 float post_mag, float* post_out, float* comb_out, __nv_bfloat16* norm_bf16,
                 float* norm_f32, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    hc_pre_norm_kernel<<<tokens, 256, 0, stream>>>(h, fn, scale, base, norm_w, hidden, mhc_eps,
                                                   rms_eps, post_mag, post_out, comb_out, norm_bf16,
                                                   norm_f32);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void hc_post_inplace(float* h, const float* sub_out, const float* post, const float* comb,
                     int tokens, int hidden, cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0) { return; }
    hc_post_inplace_kernel<<<tokens, 256, 0, stream>>>(h, sub_out, post, comb, tokens, hidden);
    RAON_CUDA_CHECK(cudaGetLastError());
}

bool hc_fused_supported(int tokens, int hidden) {
    return wp4_enabled(kWp4HcFuse) && hidden == kHcHidden && tokens >= 1 && tokens <= kHcFusedMaxTokens;
}

namespace {

int hc_rows_per_cta(int tokens) {
    static const int forced = [] {
        const char* v = std::getenv("NINFER_RAON_HC_ROWS");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : 0;
    }();
    if (forced >= 1) { return forced; }
    // One SM's L2 port bounds the mix-row scan, so spread the 17 rows of a token over as many CTAs as
    // keep the grid within the 30 SMs (measured best per token count).
    if (tokens <= 1) { return 1; }
    if (tokens <= 3) { return 2; }
    return 3;
}

int hc_mc_max_tokens() {
    static const int v = [] {
        const char* e = std::getenv("NINFER_RAON_HC_MC_MAX_T");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 4;
    }();
    return v;
}

HcFusedArgs hc_fused_args(const HcPostInputs* post, float* h, const __nv_bfloat16* fn,
                          const float* scale, const float* base, const float* norm_w, int tokens,
                          float mhc_eps, float rms_eps, float post_mag, float* post_io,
                          float* comb_io, __nv_bfloat16* norm_bf16, float* norm_f32, void* q8_out,
                          const HcFusedWork& work) {
    HcFusedArgs a{};
    a.h = h; a.fn = fn; a.scale = scale; a.base = base; a.norm_w = norm_w;
    a.mhc_eps = mhc_eps; a.rms_eps = rms_eps; a.post_mag = post_mag;
    a.post = post_io; a.comb = comb_io; a.norm_bf16 = norm_bf16; a.norm_f32 = norm_f32;
    a.q8 = ops::gguf::make_q8_sink(q8_out, kHcHidden, tokens, false);
    if (post != nullptr) {
        a.sub_out = post->sub_out; a.fixed = post->fixed; a.products = post->products;
        a.cpu_flag = post->cpu_flag; a.shared = post->shared; a.steer = post->steer;
        a.alphas = post->alphas;
    }
    a.partials = work.partials; a.counters = work.counters;
    a.tokens = tokens;
    int rows = work.rows_per_cta >= 1 ? work.rows_per_cta : hc_rows_per_cta(tokens);
    a.rows_per_cta = rows <= 1 ? 1 : (rows == 2 ? 2 : 3); // instantiated: 1, 2, 3
    return a;
}

} // namespace

void hc_pre_norm_fused(const HcPostInputs* post, float* h, const __nv_bfloat16* fn,
                       const float* scale, const float* base, const float* norm_w, int tokens,
                       int hidden, float mhc_eps, float rms_eps, float post_mag, float* post_io,
                       float* comb_io, __nv_bfloat16* norm_bf16, float* norm_f32, void* q8_out,
                       const HcFusedWork& work, cudaStream_t stream) {
    if (!hc_fused_supported(tokens, hidden)) {
        throw std::invalid_argument("raon1 hc_pre_norm_fused: unsupported shape");
    }
    if (tokens > hc_mc_max_tokens()) {
        // Wide verify: no SM headroom for a CTA-per-row-group scan (measured: no faster than the single-CTA
        // kernel), so keep hc_pre_norm_kernel but still fold the prologue (hc_post / MoE tail) into one kernel
        // and quantize with the ggml kernel. Same bytes either way.
        if (post != nullptr) { hc_post_tail(*post, h, post_io, comb_io, tokens, hidden, stream); }
        hc_pre_norm(h, fn, scale, base, norm_w, tokens, hidden, mhc_eps, rms_eps, post_mag, post_io,
                    comb_io, norm_bf16, norm_f32, stream);
        if (q8_out != nullptr) {
            if (norm_bf16 == nullptr) { throw std::invalid_argument("raon1 hc_pre_norm_fused: q8 needs norm_bf16"); }
            ops::gguf::quantize_vector_activation(norm_bf16, hidden, tokens, nullptr, q8_out, stream,
                                                  false);
        }
        return;
    }
    const HcFusedArgs a = hc_fused_args(post, h, fn, scale, base, norm_w, tokens, mhc_eps, rms_eps,
                                        post_mag, post_io, comb_io, norm_bf16, norm_f32, q8_out, work);
    const dim3 grid((kHcRows + a.rows_per_cta - 1) / a.rows_per_cta, unsigned(tokens));
    const int mode = post == nullptr ? 0 : (post->sub_out != nullptr ? 1 : 2);
#define WP4_HC_LAUNCH(M, RR) hc_fused_kernel<M, RR><<<grid, kHcThreads, 0, stream>>>(a)
#define WP4_HC_BY_ROWS(M)                                                                          \
    switch (a.rows_per_cta) {                                                                      \
    case 1: WP4_HC_LAUNCH(M, 1); break;                                                            \
    case 2: WP4_HC_LAUNCH(M, 2); break;                                                            \
    default: WP4_HC_LAUNCH(M, 3); break;                                                           \
    }
    if (mode == 0) { WP4_HC_BY_ROWS(0) }
    else if (mode == 1) { WP4_HC_BY_ROWS(1) }
    else { WP4_HC_BY_ROWS(2) }
#undef WP4_HC_BY_ROWS
#undef WP4_HC_LAUNCH
    RAON_CUDA_CHECK(cudaGetLastError());
}

void hc_post_tail(const HcPostInputs& post, float* h, const float* post_in, const float* comb_in,
                  int tokens, int hidden, cudaStream_t stream) {
    if (!hc_fused_supported(tokens, hidden)) {
        throw std::invalid_argument("raon1 hc_post_tail: unsupported shape");
    }
    HcFusedArgs a{};
    a.h = h; a.post = const_cast<float*>(post_in); a.comb = const_cast<float*>(comb_in);
    a.sub_out = post.sub_out; a.fixed = post.fixed; a.products = post.products;
    a.cpu_flag = post.cpu_flag; a.shared = post.shared; a.steer = post.steer; a.alphas = post.alphas;
    a.tokens = tokens;
    const dim3 grid((kHcHidden / 4 + 127) / 128, unsigned(tokens));
    if (post.sub_out != nullptr) {
        hc_post_tail_kernel<1><<<grid, 128, 0, stream>>>(a);
    } else {
        hc_post_tail_kernel<2><<<grid, 128, 0, stream>>>(a);
    }
    RAON_CUDA_CHECK(cudaGetLastError());
}

void hc_final_norm(const float* h, const float* output_norm, int tokens, int hidden, float rms_eps,
                   __nv_bfloat16* out_bf16, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    hc_final_norm_kernel<<<tokens, 256, 0, stream>>>(h, output_norm, hidden, rms_eps, out_bf16);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out_bf16, float* out_f32, cudaStream_t stream) {
    if (tokens <= 0 || n <= 0) { return; }
    rms_rows_kernel<<<tokens, 256, 0, stream>>>(x, x_stride, n, w, eps, out_bf16, out_f32);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_conv_silu(const float* x_in, const float* conv_state_in, const float* conv_w, int tokens,
                   int dim, float* x_out, float* conv_state_out, cudaStream_t stream) {
    if (tokens <= 0 || dim <= 0) { return; }
    if (tokens > 8) {
        const dim3 grid((dim + 255) / 256, (tokens + 7) / 8);
        rda_conv_silu_2d_kernel<<<grid, 256, 0, stream>>>(x_in, conv_state_in, conv_w, tokens, dim,
                                                          x_out);
        rda_conv_state_tail_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(
            x_in, conv_state_in, tokens, dim, conv_state_out);
    } else {
        rda_conv_silu_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(x_in, conv_state_in, conv_w,
                                                                    tokens, dim, x_out,
                                                                    conv_state_out);
    }
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_conv_silu3(const RdaConv3& args, int tokens, int dim, cudaStream_t stream) {
    if (tokens <= 0 || dim <= 0) { return; }
    if (tokens > 8) {
        for (int i = 0; i < 3; ++i) {
            rda_conv_silu(args.x_in[i], args.state_in[i], args.conv_w[i], tokens, dim, args.x_out[i],
                          args.state_out[i], stream);
        }
        return;
    }
    const int per_stream = (dim + 255) / 256;
    rda_conv_silu3_kernel<<<3 * per_stream, 256, 0, stream>>>(args, tokens, dim, per_stream);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_conv_commit(float* conv_state_live, const float* raw_x, int kept, int dim,
                     cudaStream_t stream) {
    if (kept <= 0 || dim <= 0) { return; }
    rda_conv_commit_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(conv_state_live, raw_x, kept, dim);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_conv_commit_sets(float* conv_states, const float* raw, int kept, int dim,
                          std::int64_t raw_stride, int sets, cudaStream_t stream) {
    if (kept <= 0 || dim <= 0 || sets <= 0) { return; }
    const dim3 grid((dim + 255) / 256, unsigned(sets));
    rda_conv_commit_sets_kernel<<<grid, 256, 0, stream>>>(conv_states, raw, kept, dim, raw_stride);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_prep_gates_and_norm(float* q, float* k, float* v, const float* fb_out,
                             const float* dt_bias, const float* ssm_a, const float* beta_raw,
                             const float* rda_raw, int tokens, int heads, int head_dim,
                             float gate_lb, float* g_out, float* beta_out, cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    rda_prep_gates_and_norm_kernel<<<tokens * heads, head_dim, 0, stream>>>(
        q, k, v, fb_out, dt_bias, ssm_a, beta_raw, rda_raw, heads, head_dim, gate_lb, g_out,
        beta_out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

namespace {
std::atomic<int> g_rda_smem_small{-1}; // -1: from the environment
bool rda_smem_small() {
    const int v = g_rda_smem_small.load(std::memory_order_relaxed);
    if (v >= 0) { return v != 0; }
    static const bool env = [] {
        const char* e = std::getenv("NINFER_RAON_RDA_SMEM_KDA");
        if (e == nullptr || *e == '\0') { return true; }
        const std::string_view s(e);
        return !(s == "0" || s == "off" || s == "false" || s == "no");
    }();
    return env;
}
} // namespace

void set_rda_recurrence_smem_small(int mode) { g_rda_smem_small.store(mode, std::memory_order_relaxed); }

void rda_recurrence(const float* q, const float* k, const float* v, const float* g,
                    const float* beta, const float* curr_state, float* attn_out, float* next_state,
                    int tokens, int heads, cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    const dim3 grid(heads, 8); // 8 col-groups * 16 cols = 128
    const dim3 block(32, 4);   // 4 warps/CTA
    if (tokens >= 16 || (tokens >= 2 && rda_smem_small())) {
        rda_recurrence_kda128_smem_kernel<16><<<grid, block, 0, stream>>>(
            q, k, v, g, beta, curr_state, attn_out, next_state, tokens, heads);
    } else {
        rda_recurrence_kda128_kernel<<<grid, block, 0, stream>>>(q, k, v, g, beta, curr_state,
                                                                 attn_out, next_state, tokens,
                                                                 heads);
    }
    RAON_CUDA_CHECK(cudaGetLastError());
}

std::size_t rda_recurrence_chunk16_tc_workspace_bytes(int tokens, int heads) {
    if (tokens <= 0 || heads <= 0) { return 0; }
    const std::size_t c     = std::size_t((tokens + 15) / 16);
    const std::size_t h     = std::size_t(heads);
    auto a256               = [](std::size_t n) { return (n + 255) & ~std::size_t(255); };
    const std::size_t mat_b = a256(h * c * 16 * 128 * sizeof(__half));
    const std::size_t m_b   = a256(h * c * 16 * 16 * sizeof(__half));
    const std::size_t g_b   = a256(h * c * 128 * sizeof(float));
    return 4 * mat_b + m_b + g_b + 256;
}

void rda_recurrence_chunk16_tc_sm75(const float* q, const float* k, const float* v, const float* g,
                                    const float* beta, const float* curr_state, float* attn_out,
                                    float* next_state, int tokens, int heads, void* workspace,
                                    float* state_backup, int* chunk_overflow_flag,
                                    cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    if (tokens < 32 || workspace == nullptr || current_cc() < 750) {
        rda_recurrence(q, k, v, g, beta, curr_state, attn_out, next_state, tokens, heads, stream);
        return;
    }
    const int n_chunks      = (tokens + 15) / 16;
    auto a256               = [](std::size_t n) { return (n + 255) & ~std::size_t(255); };
    const std::size_t h     = std::size_t(heads);
    const std::size_t c     = std::size_t(n_chunks);
    const std::size_t mat_b = a256(h * c * 16 * 128 * sizeof(__half));
    const std::size_t m_b   = a256(h * c * 16 * 16 * sizeof(__half));
    auto* base              = static_cast<std::uint8_t*>(workspace);
    auto* w_k               = reinterpret_cast<__half*>(base);
    auto* u0                = reinterpret_cast<__half*>(base + mat_b);
    auto* q_beg             = reinterpret_cast<__half*>(base + 2 * mat_b);
    auto* k_end             = reinterpret_cast<__half*>(base + 3 * mat_b);
    auto* m_mat             = reinterpret_cast<__half*>(base + 4 * mat_b);
    auto* g_end             = reinterpret_cast<float*>(base + 4 * mat_b + m_b);

    const float* s_src = curr_state;
    if (chunk_overflow_flag != nullptr) {
        RAON_CUDA_CHECK(cudaMemsetAsync(chunk_overflow_flag, 0, sizeof(int), stream));
        if (curr_state == next_state && state_backup != nullptr) {
            RAON_CUDA_CHECK(cudaMemcpyAsync(state_backup, curr_state,
                                            h * 128 * 128 * sizeof(float), cudaMemcpyDeviceToDevice,
                                            stream));
            s_src = state_backup;
        }
    }

    rda_kda_chunk16_prep_kernel<<<dim3(unsigned(n_chunks), unsigned(heads)), 128, 0, stream>>>(
        q, k, v, g, beta, tokens, heads, n_chunks, w_k, u0, q_beg, k_end, m_mat, g_end,
        chunk_overflow_flag);
    rda_kda_chunk16_state_bn64_sm75_kernel<<<dim3(unsigned(heads), 2U), 128, 0, stream>>>(
        w_k, u0, q_beg, k_end, m_mat, g_end, s_src, attn_out, next_state, tokens, heads, n_chunks,
        chunk_overflow_flag);
    if (chunk_overflow_flag != nullptr && (curr_state != next_state || state_backup != nullptr)) {
        rda_recurrence_kda128_smem_if_flag_kernel<16>
            <<<dim3(unsigned(heads), 8U), dim3(32U, 4U), 0, stream>>>(
                q, k, v, g, beta, s_src, attn_out, next_state, tokens, heads, chunk_overflow_flag);
    }
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_norm_gate(const float* attn_out, const float* o_norm, const float* g2, int tokens,
                   int heads, int head_dim, float rms_eps, __nv_bfloat16* out_bf16,
                   cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    rda_norm_gate_kernel<<<tokens * heads, head_dim, 0, stream>>>(attn_out, o_norm, g2, heads,
                                                                  head_dim, rms_eps, out_bf16);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void split_q_nope_extra(const float* q, int tokens, int heads, int qk_nope, int qk_extra,
                        __nv_bfloat16* q_nope_bf16, __nv_bfloat16* q_extra_bf16,
                        cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(tokens) * heads * (qk_nope + qk_extra);
    if (tot <= 0) { return; }
    split_q_nope_extra_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(
        q, tokens, heads, qk_nope, qk_extra, q_nope_bf16, q_extra_bf16);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void kv_norm_append_bf16(const float* kv_a, const float* kv_a_norm, int tokens, int kv_lora,
                         int qk_extra, float eps, const std::int32_t* positions,
                         const std::int32_t* sequences, int single_seq, __nv_bfloat16* kv_cache,
                         std::int64_t kv_seq_stride, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    kv_norm_append_bf16_kernel<<<tokens, 256, 0, stream>>>(
        kv_a, kv_a_norm, kv_lora, qk_extra, eps, positions, sequences, single_seq, kv_cache,
        kv_seq_stride);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void pack_q_absorbed_bf16(const float* q_abs, const __nv_bfloat16* q_extra, int tokens, int heads,
                          int kv_lora, int qk_extra, __nv_bfloat16* q_packed, cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(tokens) * heads * (kv_lora + qk_extra);
    if (tot <= 0) { return; }
    pack_q_absorbed_bf16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(
        q_abs, q_extra, tokens, heads, kv_lora, qk_extra, q_packed);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void scatter_q_head_major_f16(const float* q_chunk, int chunk_off, int chunk_len, int span_tokens,
                              int heads, int qk_nope, int qk_extra, __half* q_nope_out,
                              __half* q_ex_out, int* overflow_flag, cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(chunk_len) * heads * (qk_nope + qk_extra);
    if (tot <= 0) { return; }
    scatter_q_head_major_f16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(
        q_chunk, chunk_off, chunk_len, span_tokens, heads, qk_nope, qk_extra, q_nope_out, q_ex_out,
        overflow_flag);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void extract_mla_kv_f16(const __nv_bfloat16* kv_cache, int kv_base, int s_kv, int kv_lora,
                        int qk_extra, __half* c_kv_out, __half* k_ex_out, int* overflow_flag,
                        cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(s_kv) * ((kv_lora + qk_extra) >> 1);
    if (tot <= 0) { return; }
#if defined(NINFER_SM75_FORMS)
    const auto addresses = reinterpret_cast<std::uintptr_t>(kv_cache) |
                           reinterpret_cast<std::uintptr_t>(c_kv_out) |
                           reinterpret_cast<std::uintptr_t>(k_ex_out);
    if (((kv_lora | qk_extra) & 7) == 0 && (addresses & 15) == 0 && current_cc() >= 750) {
        const std::int64_t vectors = tot / 4;
        extract_mla_kv_f16_vec8_kernel<<<int((vectors + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(kv_cache), kv_base, s_kv, kv_lora / 8, qk_extra / 8,
            reinterpret_cast<uint4*>(c_kv_out), reinterpret_cast<uint4*>(k_ex_out), overflow_flag);
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    extract_mla_kv_f16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(
        kv_cache, kv_base, s_kv, kv_lora, qk_extra, c_kv_out, k_ex_out, overflow_flag);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void mla_expand_kv_f16(int heads, int s_kv, int kv_lora, int head_dim, const __half* w_kb_f16,
                       const __half* w_vb_f16, const __half* c_kv_f16, __half* k_nope_out,
                       __half* v_out, cudaStream_t stream) {
    if (heads <= 0 || s_kv <= 0) { return; }
    const float alpha = 1.0F, beta = 0.0F;
    cublasHandle_t blas = cublas_handle(stream);
    if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, s_kv, kv_lora, &alpha,
                                   w_kb_f16, CUDA_R_16F, head_dim,
                                   std::int64_t(kv_lora) * head_dim, c_kv_f16, CUDA_R_16F, kv_lora,
                                   0, &beta, k_nope_out, CUDA_R_16F, head_dim,
                                   std::int64_t(head_dim) * s_kv, heads, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("raon1: cublasGemmStridedBatchedEx (K_nope expand) failed");
    }
    if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, head_dim, s_kv, kv_lora, &alpha,
                                   w_vb_f16, CUDA_R_16F, kv_lora,
                                   std::int64_t(head_dim) * kv_lora, c_kv_f16, CUDA_R_16F, kv_lora,
                                   0, &beta, v_out, CUDA_R_16F, head_dim,
                                   std::int64_t(head_dim) * s_kv, heads, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("raon1: cublasGemmStridedBatchedEx (V expand) failed");
    }
}

void mla_unabs_prefill_sm75(const MlaUnabsArgs& args, cudaStream_t stream) {
    if (args.t_q <= 0 || args.s_kv <= 0 || args.heads <= 0) { return; }
    const dim3 grid((args.t_q + 127) / 128, args.heads);
    mla_unabs_prefill_sm75_kernel<8, 64, 1><<<grid, 256, 0, stream>>>(args);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void mla_gate_mul_head_major(const float* attn_head_major, int chunk_off, int chunk_len,
                             int span_tokens, int heads, int v_dim, const float* gate_tok_major,
                             __nv_bfloat16* out_tok_major, cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(chunk_len) * heads * v_dim;
    if (tot <= 0) { return; }
    mla_gate_mul_head_major_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(
        attn_head_major, chunk_off, chunk_len, span_tokens, heads, v_dim, gate_tok_major,
        out_tok_major);
    RAON_CUDA_CHECK(cudaGetLastError());
}

std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora, int splits) {
    if (splits <= 1) { return 0; }
    return std::size_t(tokens) * heads * splits * (std::size_t(kv_lora) + 2);
}

void mla_attention_bf16(const MlaAttentionArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0 || args.heads <= 0) { return; }
    const int th_total = args.tokens * args.heads;
    if (args.heads == 40 && args.kv_lora == 512 && args.qk_extra == 64 &&
        (reinterpret_cast<std::uintptr_t>(args.kv_cache) & 15U) == 0) {
        if (args.tokens > 8 && args.splits == 1 && current_cc() >= 750) {
            mla_attention_bf16_tc40_prefill_kernel<<<args.tokens, 384, 0, stream>>>(args);
            RAON_CUDA_CHECK(cudaGetLastError());
        } else if (args.splits > 1 && args.sequences == nullptr && current_cc() >= 750) {
            init_sm75_kernels();
            if (args.tokens == 1) {
                constexpr int kSm3_32 =
                    32 * 576 * int(sizeof(__half)) + 3 * 4 * 16 * 32 * int(sizeof(float));
                const dim3 grid(1, args.splits);
                mla_decode_tc_safe_sm75_kernel<3, 32><<<grid, 384, kSm3_32, stream>>>(args);
            } else {
                launch_mla_verify(args, th_total, stream);
            }
            RAON_CUDA_CHECK(cudaGetLastError());
        } else {
            const dim3 grid(args.tokens, args.splits);
            mla_attention_bf16_shared40_kernel<<<grid, 640, 0, stream>>>(args);
            RAON_CUDA_CHECK(cudaGetLastError());
        }
    } else {
        const dim3 grid(th_total, args.splits);
        mla_attention_bf16_split_kernel<<<grid, 256, 0, stream>>>(args);
        RAON_CUDA_CHECK(cudaGetLastError());
    }
    if (args.splits > 1) {
        mla_attention_bf16_reduce_kernel<<<th_total, 256, 0, stream>>>(
            th_total, args.kv_lora, args.splits, args.partial, args.out);
        RAON_CUDA_CHECK(cudaGetLastError());
    }
}

void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream) {
    const std::int64_t n = std::int64_t(tokens) * width;
    if (n <= 0) { return; }
    mla_gate_mul_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(attn, gate, n, out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void situ_dense(const float* gate, const float* up, int rows, int width, float gate_cap,
                float up_cap, __nv_bfloat16* out, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(rows) * width;
    if (n <= 0) { return; }
    situ_dense_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gate, up, n, gate_cap, up_cap, out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void situ_dense_f16(const float* gate, const float* up, int rows, int width, float gate_cap,
                    float up_cap, __half* out, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(rows) * width;
    if (n <= 0) { return; }
    situ_dense_f16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gate, up, n, gate_cap, up_cap,
                                                                    out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void situ_interleaved(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                      __nv_bfloat16* out, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(pairs) * width;
    if (n <= 0) { return; }
    situ_interleaved_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gu, pairs, width, gate_cap,
                                                                      up_cap, out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void situ_interleaved_f16(const float* gu, int n, int width, float gate_cap, float up_cap,
                          __half* out, cudaStream_t stream) {
    const std::int64_t tot = std::int64_t(n) * width;
    if (tot <= 0) { return; }
    situ_interleaved_f16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(gu, n, width, gate_cap,
                                                                            up_cap, out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void gather_rows_bf16_to_f16(const __nv_bfloat16* src, const std::int32_t* tok_idx, int n,
                             int hidden, __half* dst, int* overflow_flag, cudaStream_t stream) {
    if (n <= 0 || hidden <= 0) { return; }
    gather_rows_bf16_to_f16_kernel<<<n, 256, 0, stream>>>(src, tok_idx, n, hidden, dst,
                                                          overflow_flag);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void gather_rows_bf16(const __nv_bfloat16* src, const std::int32_t* tok_idx, int n, int hidden,
                      __nv_bfloat16* dst, cudaStream_t stream) {
    if (n <= 0 || hidden <= 0) { return; }
    gather_rows_bf16_kernel<<<n, 256, 0, stream>>>(src, tok_idx, n, hidden, dst);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void scatter_add_weighted_f32(float* dst, const float* src, const std::int32_t* tok_idx,
                              const float* wt, int n, int hidden, cudaStream_t stream) {
    if (n <= 0 || hidden <= 0) { return; }
    scatter_add_weighted_f32_kernel<<<n, 256, 0, stream>>>(dst, src, tok_idx, wt, n, hidden);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void situ_q8(const float* gu, int pairs, int width, float gate_cap, float up_cap,
             void* q8_out, cudaStream_t stream) {
    if (pairs <= 0 || width <= 0) { return; }
    auto* base = static_cast<std::uint8_t*>(q8_out);
    auto* qs   = reinterpret_cast<std::int8_t*>(base);
    auto* ds   = reinterpret_cast<half2*>(base + ops::gguf::vector_activation_scales_offset(width, pairs));
    const dim3 grid(unsigned(pairs), unsigned((width / 4 + 127) / 128));
    situ_q8_f4_kernel<<<grid, 128, 0, stream>>>(gu, width, gate_cap, up_cap, qs, ds);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void situ_matrix(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                 const ops::gguf::MoeMatrixActivation& plan, const ops::gguf::MoeRouting& routing,
                 void* out, cudaStream_t stream) {
    if (pairs <= 0 || width <= 0) { return; }
    ops::gguf::quantize_moe_glu_activation(plan, routing, pairs,
                                           SituMiddle{gu, width, gate_cap, up_cap}, out, stream);
}

bool wp4_enabled(unsigned bit) {
    static const unsigned mask = [] {
        const char* v = std::getenv("NINFER_RAON_WP4");
        return v != nullptr && v[0] != '\0' ? unsigned(std::strtoul(v, nullptr, 0)) : 0xFFFFFFFFu;
    }();
    return (mask & bit) != 0;
}

void route_sigmoid_bias_reference(const float* logits, const float* bias, int tokens, int experts,
                                  int top_k, float scale, std::int32_t* ids, float* weights,
                                  cudaStream_t stream, const ExpertRouteBias& held) {
    if (tokens <= 0) { return; }
    route_sigmoid_bias_kernel<<<tokens, 32, 0, stream>>>(logits, bias, experts, top_k, scale, ids,
                                                         weights, held);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held) {
    if (tokens <= 0) { return; }
    if (wp4_enabled(kWp4Route) && top_k >= 1 && top_k <= 16 && experts >= 1 && experts <= 512) {
        // Up to eight tokens (a decode or verify step): one warp a CTA so the tokens spread over SMs.
        const int warps = tokens <= 8 ? 1 : 4;
        const int grid  = (tokens + warps - 1) / warps;
        if (experts <= 128) {
            route_sigmoid_bias_warp_kernel<4><<<grid, 32 * warps, 0, stream>>>(
                logits, bias, tokens, experts, top_k, scale, ids, weights, held);
        } else if (experts <= 256) {
            route_sigmoid_bias_warp_kernel<8><<<grid, 32 * warps, 0, stream>>>(
                logits, bias, tokens, experts, top_k, scale, ids, weights, held);
        } else {
            route_sigmoid_bias_warp_kernel<16><<<grid, 32 * warps, 0, stream>>>(
                logits, bias, tokens, experts, top_k, scale, ids, weights, held);
        }
        RAON_CUDA_CHECK(cudaGetLastError());
        return;
    }
    route_sigmoid_bias_reference(logits, bias, tokens, experts, top_k, scale, ids, weights, stream,
                                 held);
}

bool router_gemv_route_supported(int experts, int tokens, int hidden, int top_k) {
    return wp4_enabled(kWp4RouterFuse) && wp4_enabled(kWp4Route) && tokens >= 1 &&
           tokens <= kGemvMaxN && experts >= 1 && experts <= 512 && top_k >= 1 && top_k <= 16 &&
           hidden > 0 && hidden % 4 == 0;
}

void router_gemv_route(int experts, int tokens, int hidden, const float* w, const float* x,
                       float* logits, const float* bias, int top_k, float scale, std::int32_t* ids,
                       float* weights, unsigned int* counter, cudaStream_t stream,
                       const ExpertRouteBias& held) {
    if (!router_gemv_route_supported(experts, tokens, hidden, top_k)) {
        throw std::invalid_argument("raon1 router_gemv_route: unsupported shape");
    }
    if (experts <= 128) {
        gemv_f32_route_kernel<4><<<experts, 128, 0, stream>>>(experts, tokens, hidden, w, x, logits,
                                                              bias, top_k, scale, ids, weights, held,
                                                              counter);
    } else if (experts <= 256) {
        gemv_f32_route_kernel<8><<<experts, 128, 0, stream>>>(experts, tokens, hidden, w, x, logits,
                                                              bias, top_k, scale, ids, weights, held,
                                                              counter);
    } else {
        gemv_f32_route_kernel<16><<<experts, 128, 0, stream>>>(experts, tokens, hidden, w, x, logits,
                                                               bias, top_k, scale, ids, weights, held,
                                                               counter);
    }
    RAON_CUDA_CHECK(cudaGetLastError());
}

void moe_combine_replace(float* y, int tokens, int width, const unsigned long long* fixed,
                         cudaStream_t stream) {
    const std::int64_t n = std::int64_t(tokens) * width;
    if (n <= 0) { return; }
    moe_combine_replace_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(y, fixed, n);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    add_fixed_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        sums, static_cast<const unsigned long long*>(products), flag, n);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    add_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void add_effort_steer(float* dst, const float* steer, const float* alphas, int tokens, int width,
                      cudaStream_t stream) {
    const std::int64_t n = std::int64_t(tokens) * width;
    if (n <= 0) { return; }
    add_effort_steer_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, steer, alphas, tokens,
                                                                      width);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(in, out, n);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32(const __nv_bfloat16* in, float* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    bf16_to_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(in, out, n);
    RAON_CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::raon1::kernels
