#include "models/raon1/kernels.h"

#include "core/device_launch.h"
#include "models/inkling2/situ.h"
#include "ops/common/cublas_call.h"
#include "ops/common/fixed_point.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/matrix_activation.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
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
    const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t tot = std::int64_t(tokens) * hidden;
    if (idx >= tot) { return; }
    const int t = int(idx / hidden);
    const int d = int(idx % hidden);
    float* ht       = h + std::int64_t(t) * 4 * hidden;
    const float x0  = ht[d];
    const float x1  = ht[hidden + d];
    const float x2  = ht[2 * hidden + d];
    const float x3  = ht[3 * hidden + d];
    const float sub = sub_out[idx];
    const float* pt = post + std::int64_t(t) * 4;
    const float* ct = comb + std::int64_t(t) * 16;
    // comb[idst + 4 * isrc] matches raon_hc_dp_f32
    const float y0 = sub * pt[0] + x0 * ct[0] + x1 * ct[4] + x2 * ct[8]  + x3 * ct[12];
    const float y1 = sub * pt[1] + x0 * ct[1] + x1 * ct[5] + x2 * ct[9]  + x3 * ct[13];
    const float y2 = sub * pt[2] + x0 * ct[2] + x1 * ct[6] + x2 * ct[10] + x3 * ct[14];
    const float y3 = sub * pt[3] + x0 * ct[3] + x1 * ct[7] + x2 * ct[11] + x3 * ct[15];
    ht[d]              = y0;
    ht[hidden + d]     = y1;
    ht[2 * hidden + d] = y2;
    ht[3 * hidden + d] = y3;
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
#endif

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

} // namespace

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
    const std::int64_t tot = std::int64_t(tokens) * hidden;
    if (tot <= 0) { return; }
    hc_post_inplace_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(h, sub_out, post, comb,
                                                                       tokens, hidden);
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
    rda_conv_silu_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(x_in, conv_state_in, conv_w, tokens,
                                                                dim, x_out, conv_state_out);
    RAON_CUDA_CHECK(cudaGetLastError());
}

void rda_conv_commit(float* conv_state_live, const float* raw_x, int kept, int dim,
                     cudaStream_t stream) {
    if (kept <= 0 || dim <= 0) { return; }
    rda_conv_commit_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(conv_state_live, raw_x, kept, dim);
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

void rda_recurrence(const float* q, const float* k, const float* v, const float* g,
                    const float* beta, const float* curr_state, float* attn_out, float* next_state,
                    int tokens, int heads, cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    const dim3 grid(heads, 8); // 8 col-groups * 16 cols = 128
    const dim3 block(32, 4);   // 4 warps/CTA
    rda_recurrence_kda128_kernel<<<grid, block, 0, stream>>>(q, k, v, g, beta, curr_state, attn_out,
                                                             next_state, tokens, heads);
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

void situ_interleaved(const float* gu, int pairs, int width, float gate_cap, float up_cap,
                      __nv_bfloat16* out, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(pairs) * width;
    if (n <= 0) { return; }
    situ_interleaved_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(gu, pairs, width, gate_cap,
                                                                      up_cap, out);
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

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held) {
    if (tokens <= 0) { return; }
    route_sigmoid_bias_kernel<<<tokens, 32, 0, stream>>>(logits, bias, experts, top_k, scale, ids,
                                                         weights, held);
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
