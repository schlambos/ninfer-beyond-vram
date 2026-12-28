#include "models/hy4_flash/prefill_opt.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "ops/common/cublas_call.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::hy4_flash::prefill_opt {

namespace {

inline void check_cuda_prefill(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash prefill_opt ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

inline std::size_t align256(std::size_t n) { return (n + 255ULL) & ~255ULL; }

// ---- 1. Vectorized FP32 <-> BF16 conversion kernels --------------------------------------------

__global__ void f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst,
                                        std::size_t n4) {
    const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v           = src[i];
        const __nv_bfloat162 b0  = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 b1  = __float22bfloat162_rn(make_float2(v.z, v.w));
        std::uint32_t u0, u1;
        std::memcpy(&u0, &b0, sizeof(u0));
        std::memcpy(&u1, &b1, sizeof(u1));
        dst[i] = make_uint2(u0, u1);
    }
}

__global__ void bf16_to_f32_vec4_kernel(const uint2* __restrict__ src, float4* __restrict__ dst,
                                        std::size_t n4) {
    const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint2 u = src[i];
        __nv_bfloat162 b0, b1;
        std::memcpy(&b0, &u.x, sizeof(b0));
        std::memcpy(&b1, &u.y, sizeof(b1));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        dst[i]          = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void f32_to_bf16_scalar_kernel(const float* __restrict__ src,
                                          __nv_bfloat16* __restrict__ dst, std::size_t n) {
    const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

__global__ void bf16_to_f32_scalar_kernel(const __nv_bfloat16* __restrict__ src,
                                          float* __restrict__ dst, std::size_t n) {
    const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

// ---- 2. Shared Warp/Block Helpers & Ampere MMA Primitives --------------------------------------

__device__ __forceinline__ float pf_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, m)); }
    return v;
}

__device__ __forceinline__ float pf_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, m); }
    return v;
}

__device__ __forceinline__ float pf_block_max(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = pf_warp_max(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        v                = (lane < nwarps) ? smem[lane] : -INFINITY;
        v                = pf_warp_max(v);
        if (lane == 0) { smem[0] = v; }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float pf_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = pf_warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        v                = (lane < nwarps) ? smem[lane] : 0.0F;
        v                = pf_warp_sum(v);
        if (lane == 0) { smem[0] = v; }
    }
    __syncthreads();
    return smem[0];
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t pf_cvta_smem(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void pf_ldsm4(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(pf_cvta_smem(p)));
}

__device__ __forceinline__ void pf_ldsm4t(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(pf_cvta_smem(p)));
}

__device__ __forceinline__ void pf_mma16816h(float (&c)[4], const std::uint32_t (&a)[4],
                                             std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ---- 3. FP16 Tensor-Core Dense/SWA MLA Prefill Kernels -----------------------------------------

// Online softmax for dense/SWA Tensor-Core absorbed MLA prefill emitting FP16 probabilities P_f16
// directly for FP16 Tensor-Core P@V cublasGemmEx (eliminates V_f32 cast & FP32 SGEMM).
__global__ void mla_dense_online_softmax_f16_kernel(
    const float* __restrict__ scores, __half* __restrict__ probs_f16,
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

    const float* srow = scores + std::int64_t(th) * bk;
    __half* prow      = probs_f16 + std::int64_t(th) * bk;

    if (j_lo >= j_hi) {
        const __half hz = __float2half(0.0F);
        for (int j = tid; j < bk; j += blockDim.x) { prow[j] = hz; }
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
        local_m = fmaxf(local_m, srow[j]);
    }
    const float m_blk = pf_block_max(local_m, smem);
    const float m_old = first_block ? -1e30F : m_buf[th];
    const float m_new = fmaxf(m_old, m_blk);
    const float alpha = first_block ? 0.0F : expf(m_old - m_new);

    float sum_w = 0.0F;
    const __half hz = __float2half(0.0F);
    for (int j = tid; j < bk; j += blockDim.x) {
        if (j >= j_lo && j < j_hi) {
            const float w = expf(srow[j] - m_new);
            sum_w += w;
            prow[j] = __float2half_rn(w);
        } else {
            prow[j] = hz;
        }
    }
    const float total_w = pf_block_sum(sum_w, smem);
    if (tid == 0) {
        m_buf[th]     = m_new;
        l_buf[th]     = (first_block ? 0.0F : l_buf[th] * alpha) + total_w;
        alpha_buf[th] = first_block ? 1.0F : alpha;
    }
}

__global__ void mla_rescale_acc_pf_kernel(float* __restrict__ acc,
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

__global__ void mla_finalize_bf16_pf_kernel(const float* __restrict__ acc,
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
    const float sink  = sinks ? sinks[h] : -1e30F;
    const float m_fin = sinks ? fmaxf(m_val, sink) : m_val;
    const float s_old = expf(m_val - m_fin);
    const float denom = l_val * s_old + (sinks ? expf(sink - m_fin) : 0.0F);
    const float inv   = (denom > 0.0F) ? (s_old / denom) : 0.0F;
    const float* src  = acc + std::int64_t(th) * kv_lora;
    __nv_bfloat16* o  = out + std::int64_t(th) * kv_lora;
    if ((kv_lora & 3) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        uint2* o2        = reinterpret_cast<uint2*>(o);
        const int n4     = kv_lora >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v          = s4[i];
            const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x * inv, v.y * inv));
            const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z * inv, v.w * inv));
            std::uint32_t u0, u1;
            std::memcpy(&u0, &b0, sizeof(u0));
            std::memcpy(&u1, &b1, sizeof(u1));
            o2[i] = make_uint2(u0, u1);
        }
    } else {
        for (int c = threadIdx.x; c < kv_lora; c += blockDim.x) {
            o[c] = __float2bfloat16(src[c] * inv);
        }
    }
}

// Sparse gather ONLY K_f16 (vectorized uint4, 3.2x smaller than K_f16+V_f32!) for fallback path.
__global__ void mla_sparse_gather_k_f16_kernel(
    const __half* __restrict__ kc, const std::int32_t* __restrict__ vis_pos,
    const std::int32_t* __restrict__ vis_count, __half* __restrict__ k_dst_all,
    int t0, int p0, int top_k, int lat_dim) {
    const int j        = blockIdx.x;
    const int ti       = blockIdx.y;
    const int t        = t0 + ti;
    const int vc       = vis_count[t];
    const bool indexed = (vc > 0);
    const int vis_n    = indexed ? vc : (p0 + ti + 1);
    __half* k_dst      = k_dst_all + (std::int64_t(ti) * top_k + j) * lat_dim;

    if ((lat_dim & 7) == 0) {
        const int w8 = lat_dim >> 3;
        auto* d4     = reinterpret_cast<uint4*>(k_dst);
        if (j < vis_n) {
            const int kp     = indexed ? vis_pos[std::int64_t(t) * top_k + j] : j;
            const auto* s4   = reinterpret_cast<const uint4*>(kc + std::int64_t(kp) * lat_dim);
            for (int c = threadIdx.x; c < w8; c += blockDim.x) { d4[c] = s4[c]; }
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            for (int c = threadIdx.x; c < w8; c += blockDim.x) { d4[c] = z; }
        }
    } else {
        if (j < vis_n) {
            const int kp      = indexed ? vis_pos[std::int64_t(t) * top_k + j] : j;
            const __half* src = kc + std::int64_t(kp) * lat_dim;
            for (int c = threadIdx.x; c < lat_dim; c += blockDim.x) { k_dst[c] = src[c]; }
        } else {
            const __half hz = __float2half(0.0F);
            for (int c = threadIdx.x; c < lat_dim; c += blockDim.x) { k_dst[c] = hz; }
        }
    }
}

__global__ void mla_sparse_softmax_f16_kernel(
    const float* __restrict__ scores, __half* __restrict__ probs_f16,
    float* __restrict__ m_buf, float* __restrict__ l_buf,
    const std::int32_t* __restrict__ vis_count, int TH, int heads, int t0, int p0, int top_k) {
    const int th = blockIdx.x;
    if (th >= TH) { return; }
    const int tid   = threadIdx.x;
    const int ti    = th / heads;
    const int t     = t0 + ti;
    const int vc    = vis_count[t];
    const int vis_n = min(top_k, vc > 0 ? vc : (p0 + ti + 1));

    const float* srow = scores + std::int64_t(th) * top_k;
    __half* prow      = probs_f16 + std::int64_t(th) * top_k;

    __shared__ float smem[8];
    float local_m = -1e30F;
    for (int j = tid; j < vis_n; j += blockDim.x) { local_m = fmaxf(local_m, srow[j]); }
    const float m_val = pf_block_max(local_m, smem);

    float sum_w     = 0.0F;
    const __half hz = __float2half(0.0F);
    for (int j = tid; j < top_k; j += blockDim.x) {
        if (j < vis_n) {
            const float w = expf(srow[j] - m_val);
            sum_w += w;
            prow[j] = __float2half_rn(w);
        } else {
            prow[j] = hz;
        }
    }
    const float total_w = pf_block_sum(sum_w, smem);
    if (tid == 0) {
        m_buf[th] = m_val;
        l_buf[th] = total_w;
    }
}

// ---- 4. Fused 8-Warp Sparse FlashMLA Prefill Kernel (Basalt 431587ab0, MIT) --------------------
// One block per query token & group of 16*G heads (G=2 covers all 32 sparse heads in 1 block,
// reading each sparse KV cell ONCE from DRAM into shared memory with ZERO K/V/SP scratch traffic).

constexpr int kFlashCells = 32;
constexpr int kFlashW     = 576; // kv_lora(512) + qk_rope(64)
constexpr int kFlashLd    = 584; // bank-conflict-free stride in fp16 elements (1168 B, 16B aligned)
constexpr int kFlashPLd   = 40;  // bank-conflict-free P stride in fp16 elements (80 B, 16B aligned)

template <int G>
constexpr std::size_t flash_mla_smem() {
    constexpr int M = 16 * G;
    return (std::size_t(M) * kFlashLd + std::size_t(kFlashCells) * kFlashLd +
            std::size_t(M) * kFlashPLd) *
               sizeof(std::uint16_t) +
           (std::size_t(2) * M * 32 + std::size_t(2) * M) * sizeof(float);
}

struct FlashSmemCache {
    static constexpr int kMaxDevs = 32;
    std::atomic<std::int8_t> state[kMaxDevs]{};
};

template <typename KernelFn>
inline bool flash_smem_ready(FlashSmemCache& cache, KernelFn kernel, std::size_t smem_bytes) {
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
    if (dev >= FlashSmemCache::kMaxDevs) { return try_enable(); }
    const std::int8_t s = cache.state[dev].load(std::memory_order_acquire);
    if (s != 0) { return s > 0; }
    const bool ok = try_enable();
    cache.state[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

template <int G>
__global__ void __launch_bounds__(256)
    attend_sparse_prefill_mma_kernel(kernels::MlaAttentionArgs a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int W    = kFlashW;
    constexpr int W8   = W / 8; // 72 uint4 chunks/row
    constexpr int M    = 16 * G;
    constexpr int kPer = (kFlashCells * W8) / 256; // 9 exact
    static_assert(kFlashCells * W8 == kPer * 256);

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int h0   = blockIdx.x * M;
    const int t    = blockIdx.y;

    const int pos      = a.positions[t];
    const int vc       = (a.vis_count != nullptr) ? a.vis_count[t] : 0;
    const bool indexed = (vc > 0);
    const int vis_n    = indexed ? vc : (pos + 1);
    const std::int32_t* vpos =
        indexed ? (a.vis_pos + std::size_t(t) * std::size_t(a.top_k)) : nullptr;
    const __half* kc = a.cache + std::size_t(a.sequence) * std::size_t(a.cache_seq_stride);

    extern __shared__ __align__(16) unsigned char smraw[];
    auto* qh      = reinterpret_cast<std::uint16_t*>(smraw);
    auto* ks      = qh + M * kFlashLd;
    auto* ph      = ks + kFlashCells * kFlashLd;
    auto* sp      = reinterpret_cast<float*>(ph + M * kFlashPLd); // [2][M][32]
    auto* alpha_s = sp + 2 * M * 32;
    auto* l_s     = alpha_s + M;

    // Load Q[t][h0..h0+M-1][576] F16 directly into shared memory via coalesced uint4 loads.
    const __half* q_row = a.q + (std::size_t(t) * std::size_t(a.heads) + std::size_t(h0)) * W;
    for (int i = tid; i < M * W8; i += 256) {
        const int h  = i / W8;
        const int ch = i - h * W8;
        *reinterpret_cast<uint4*>(qh + h * kFlashLd + ch * 8) =
            *reinterpret_cast<const uint4*>(q_row + h * W + ch * 8);
    }

    // Running softmax state initialized with learnable sinks (exact mathematical sink fold).
    float m[2 * G], l[2 * G];
#pragma unroll
    for (int hh = 0; hh < 2 * G; ++hh) {
        const int h = h0 + w * 2 * G + hh;
        m[hh]       = a.sinks ? a.sinks[h] : -1e30F;
        l[hh]       = a.sinks ? 1.0F : 0.0F;
    }
    if (tid < M) { l_s[tid] = a.sinks ? 1.0F : 0.0F; }

    float acc[8 * G][4];
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0F; }

    const int id = lane >> 3;
    const int r8 = lane & 7;
    const int rg = w % G;
    const int dq = w / G;
    const int kh = (w / G) & 1;
    const int cp = w / (2 * G);

    uint4 pre[kPer];
    auto fetch = [&](int j0) {
        const int tn = min(kFlashCells, vis_n - j0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i  = tid + k * 256;
            const int c  = i / W8;
            const int ch = i - c * W8;
            pre[k]       = make_uint4(0, 0, 0, 0);
            if (c < tn) {
                const int j    = j0 + c;
                const int kp   = vpos ? vpos[j] : j;
                const int cell = a.ring > 0 ? (kp % a.ring) : kp;
                pre[k] = *reinterpret_cast<const uint4*>(kc + std::size_t(cell) * W + ch * 8);
            }
        }
    };

    const float scale = a.scale;
    if (vis_n > 0) { fetch(0); }
    for (int j0 = 0; j0 < vis_n; j0 += kFlashCells) {
        const int tn = min(kFlashCells, vis_n - j0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i  = tid + k * 256;
            const int c  = i / W8;
            const int ch = i - c * W8;
            *reinterpret_cast<uint4*>(ks + c * kFlashLd + ch * 8) = pre[k];
        }
        __syncthreads();
        if (j0 + kFlashCells < vis_n) { fetch(j0 + kFlashCells); }

        // S = Q @ K^T (FP16 TC, FP32 accum; 576 = 2 * 288 dims)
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
                    pf_ldsm4(b[nt], ks + ((cp * G + nt) * 8 + r8) * kFlashLd + kb + id * 8);
                }
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    std::uint32_t ah[4];
                    pf_ldsm4(ah, qh + (rg * 16 + (id & 1) * 8 + r8) * kFlashLd + kd + (id >> 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < G; ++nt) {
                        pf_mma16816h(cf[nt], ah, b[nt][2 * s2], b[nt][2 * s2 + 1]);
                    }
                }
            }
            float* spk = sp + kh * (M * 32);
#pragma unroll
            for (int nt = 0; nt < G; ++nt) {
                const int r0  = rg * 16 + (lane >> 2);
                const int col = (cp * G + nt) * 8 + (lane & 3) * 2;
                spk[r0 * 32 + col]           = cf[nt][0];
                spk[r0 * 32 + col + 1]       = cf[nt][1];
                spk[(r0 + 8) * 32 + col]     = cf[nt][2];
                spk[(r0 + 8) * 32 + col + 1] = cf[nt][3];
            }
        }
        __syncthreads();

        // Online softmax over 32 cells -> single FP16 P matrix (no Ozaki split)
        {
#pragma unroll
            for (int hh = 0; hh < 2 * G; ++hh) {
                const int h = w * 2 * G + hh;
                const float s =
                    (lane < tn) ? (sp[h * 32 + lane] + sp[(M + h) * 32 + lane]) * scale : -INFINITY;
                const float mx = pf_warp_max(s);
                const float nm = fmaxf(m[hh], mx);
                const float al = expf(m[hh] - nm);
                const float p  = (lane < tn) ? expf(s - nm) : 0.0F;
                ph[h * kFlashPLd + lane] = __half_as_ushort(__float2half_rn(p));
                const float ps = pf_warp_sum(p);
                if (lane == 0) {
                    alpha_s[h] = al;
                    l[hh]      = l[hh] * al + ps;
                    m[hh]      = nm;
                    l_s[h]     = l[hh];
                }
            }
        }
        __syncthreads();

        // O = O * alpha + P @ V (FP16 TC, FP32 accum)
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
                pf_ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kFlashPLd + s2 * 16 +
                                 (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4 * G; ++jj) {
                    std::uint32_t b[4];
                    pf_ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kFlashLd + dq * 64 * G +
                                     jj * 16 + (id >> 1) * 8);
                    pf_mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    pf_mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();

    // Normalize and write BF16 directly to a.out [tokens][heads][512].
    const int row0   = rg * 16 + (lane >> 2);
    const int row1   = row0 + 8;
    const float inv0 = (l_s[row0] > 0.0F) ? (1.0F / l_s[row0]) : 0.0F;
    const float inv1 = (l_s[row1] > 0.0F) ? (1.0F / l_s[row1]) : 0.0F;
    __nv_bfloat16* o0 =
        a.out + (std::size_t(t) * std::size_t(a.heads) + std::size_t(h0 + row0)) * 512;
    __nv_bfloat16* o1 =
        a.out + (std::size_t(t) * std::size_t(a.heads) + std::size_t(h0 + row1)) * 512;
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) {
        const int d              = dq * 64 * G + j * 8 + (lane & 3) * 2;
        const __nv_bfloat162 b0  = __float22bfloat162_rn(make_float2(acc[j][0] * inv0,
                                                                      acc[j][1] * inv0));
        const __nv_bfloat162 b1  = __float22bfloat162_rn(make_float2(acc[j][2] * inv1,
                                                                      acc[j][3] * inv1));
        *reinterpret_cast<__nv_bfloat162*>(o0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(o1 + d) = b1;
    }
#else
    (void)a;
#endif
}

FlashSmemCache& flash_smem_g1() {
    static FlashSmemCache c;
    return c;
}
FlashSmemCache& flash_smem_g2() {
    static FlashSmemCache c;
    return c;
}

// ---- 5. Fused 8-Warp FP16 Tensor-Core Indexer Scores (Basalt-Ada 2f75e527a, MIT) ---------------
// Grid: dim3((max_g + 63) / 64, tokens), Block: 256 threads (8 warps).
// Computes scores[t][g] = weight_scale * sum_{h=0..15} max(0, dot(q[t][h], k_pool[g])) * w[t][h]
// using mma.sync.m16n8k16 (16 heads x 8 pools/warp x 128 dims) with 3-shuffle cross-head reduce.

__global__ void __launch_bounds__(256)
    indexer_scores_prefill_tc_kernel(kernels::IndexerScoreArgs a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int kLd = 136; // 128 + 8 fp16 elements (272 B, 16-byte aligned, bank-conflict-free)
    const int t       = blockIdx.y;
    const int g_blk   = blockIdx.x * 64;
    if (t >= a.tokens) { return; }
    const int pos   = a.positions[t];
    const int group = pos / a.kpool;
    if (g_blk >= group) { return; }

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) std::uint16_t sq[16 * kLd];
    __shared__ __align__(16) std::uint16_t sk[64 * kLd];
    __shared__ float sw[16];

    const float* qt = a.iq + std::size_t(t) * 16 * 128;
    for (int i = tid; i < 16 * 128; i += 256) {
        const int h     = i >> 7;
        const int c     = i & 127;
        sq[h * kLd + c] = __half_as_ushort(__float2half_rn(qt[i]));
    }
    if (tid < 16) { sw[tid] = a.weights[std::size_t(t) * 16 + tid]; }

    const __half* kc = a.pool_cache + std::size_t(a.sequence) * std::size_t(a.pool_seq_stride);
    for (int i = tid; i < 64 * 16; i += 256) {
        const int r  = i >> 4;
        const int ch = i & 15;
        const int g  = g_blk + r;
        *reinterpret_cast<uint4*>(sk + r * kLd + ch * 8) =
            (g < group) ? *reinterpret_cast<const uint4*>(kc + std::size_t(g) * 128 + ch * 8)
                        : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int id = lane >> 3;
    const int r8 = lane & 7;
    float cf[4]  = {0.0F, 0.0F, 0.0F, 0.0F};

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int kb = kk * 32;
        std::uint32_t b[4];
        pf_ldsm4(b, sk + (w * 8 + r8) * kLd + kb + id * 8);
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int kd = kb + s2 * 16;
            std::uint32_t ah[4];
            pf_ldsm4(ah, sq + ((id & 1) * 8 + r8) * kLd + kd + (id >> 1) * 8);
            pf_mma16816h(cf, ah, b[2 * s2], b[2 * s2 + 1]);
        }
    }

    const int grp  = lane >> 2; // 0..7 -> heads grp and grp+8
    const int tid4 = lane & 3;  // 0..3 -> pools tid4*2 and tid4*2+1
    const float w0 = sw[grp];
    const float w1 = sw[grp + 8];
    float v0       = fmaxf(cf[0], 0.0F) * w0 + fmaxf(cf[2], 0.0F) * w1;
    float v1       = fmaxf(cf[1], 0.0F) * w0 + fmaxf(cf[3], 0.0F) * w1;

    // Reduce across all 8 groups (stride 4 lanes) -> sum over all 16 heads!
    v0 += __shfl_xor_sync(0xffffffffU, v0, 16);
    v0 += __shfl_xor_sync(0xffffffffU, v0, 8);
    v0 += __shfl_xor_sync(0xffffffffU, v0, 4);
    v1 += __shfl_xor_sync(0xffffffffU, v1, 16);
    v1 += __shfl_xor_sync(0xffffffffU, v1, 8);
    v1 += __shfl_xor_sync(0xffffffffU, v1, 4);

    if (grp == 0) {
        const int g0 = g_blk + w * 8 + tid4 * 2;
        float* dst   = a.scores + std::int64_t(t) * a.width;
        if (g0 < group) { dst[g0] = v0 * a.weight_scale; }
        if (g0 + 1 < group) { dst[g0 + 1] = v1 * a.weight_scale; }
    }
#else
    (void)a;
#endif
}

} // namespace

// ---- Public API Implementations ----------------------------------------------------------------

void f32_to_bf16_vec(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
    if (count == 0) { return; }
    if ((count & 3ULL) == 0ULL &&
        (reinterpret_cast<std::uintptr_t>(src) & 15ULL) == 0ULL &&
        (reinterpret_cast<std::uintptr_t>(dst) & 7ULL) == 0ULL) {
        const std::size_t n4 = count >> 2;
        const int blocks     = int(std::min<std::size_t>((n4 + 255ULL) / 256ULL, 4096ULL));
        f32_to_bf16_vec4_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        const int blocks = int(std::min<std::size_t>((count + 255ULL) / 256ULL, 4096ULL));
        f32_to_bf16_scalar_kernel<<<blocks, 256, 0, stream>>>(src, dst, count);
    }
    check_cuda_prefill(cudaGetLastError(), "kernel launch");
}

void bf16_to_f32_vec(const __nv_bfloat16* src, float* dst, std::size_t count, cudaStream_t stream) {
    if (count == 0) { return; }
    if ((count & 3ULL) == 0ULL &&
        (reinterpret_cast<std::uintptr_t>(src) & 7ULL) == 0ULL &&
        (reinterpret_cast<std::uintptr_t>(dst) & 15ULL) == 0ULL) {
        const std::size_t n4 = count >> 2;
        const int blocks     = int(std::min<std::size_t>((n4 + 255ULL) / 256ULL, 4096ULL));
        bf16_to_f32_vec4_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(src), reinterpret_cast<float4*>(dst), n4);
    } else {
        const int blocks = int(std::min<std::size_t>((count + 255ULL) / 256ULL, 4096ULL));
        bf16_to_f32_scalar_kernel<<<blocks, 256, 0, stream>>>(src, dst, count);
    }
    check_cuda_prefill(cudaGetLastError(), "kernel launch");
}

bool mla_attention_prefill_v2(const kernels::MlaAttentionArgs& a, cudaStream_t stream) {
    static const bool tc_enabled = []() {
        const char* e = std::getenv("NINFER_HY4_MLA_TC");
        return !(e && e[0] == '0');
    }();
    static const bool pv_f16_enabled = []() {
        const char* e = std::getenv("NINFER_HY4_MLA_TC_PV_F16");
        return !(e && e[0] == '0');
    }();
    static const bool sparse_flash_enabled = []() {
        const char* e = std::getenv("NINFER_HY4_MLA_SPARSE_FLASH");
        return !(e && e[0] == '0');
    }();

    if (!tc_enabled || a.splits != 1 || a.tokens < 16 || a.prefill_pos0 < 0 ||
        a.sequences != nullptr) {
        return false;
    }

    const int lat_dim   = a.kv_lora + a.qk_rope;
    const bool swa      = a.window_size > 0;
    const bool dense    = swa || a.top_k <= 0 || a.vis_pos == nullptr || a.vis_count == nullptr ||
                          (a.prefill_pos0 + a.tokens <= a.top_k);
    const __half* kc    = a.cache + std::int64_t(a.sequence) * a.cache_seq_stride;
    const float alpha_s = a.scale;
    const float one_f   = 1.0F;
    const float zero_f  = 0.0F;

    // Fast path 1: Fused 8-warp FlashMLA Tensor-Core kernel for sparse indexed prefill.
    // Eliminates 100% of K_f16/V_f32/SP_f32 DRAM traffic and micro-batching!
    if (!dense && sparse_flash_enabled && a.kv_lora == 512 && a.qk_rope == 64 &&
        (a.heads % 16) == 0 && a.positions != nullptr) {
        if ((a.heads % 32) == 0) {
            constexpr std::size_t smem = flash_mla_smem<2>();
            if (flash_smem_ready(flash_smem_g2(), attend_sparse_prefill_mma_kernel<2>, smem)) {
                dim3 grid(a.heads / 32, a.tokens);
                attend_sparse_prefill_mma_kernel<2><<<grid, 256, smem, stream>>>(a);
                check_cuda_prefill(cudaGetLastError(), "kernel launch");
                return true;
            }
        }
        {
            constexpr std::size_t smem = flash_mla_smem<1>();
            if (flash_smem_ready(flash_smem_g1(), attend_sparse_prefill_mma_kernel<1>, smem)) {
                dim3 grid(a.heads / 16, a.tokens);
                attend_sparse_prefill_mma_kernel<1><<<grid, 256, smem, stream>>>(a);
                check_cuda_prefill(cudaGetLastError(), "kernel launch");
                return true;
            }
        }
    }

    if (!pv_f16_enabled || a.prefill_scratch == nullptr || a.prefill_scratch_bytes < (4ULL << 20)) { return false; }
    auto* base = static_cast<std::uint8_t*>(a.prefill_scratch);

    // Fast path 2: Dense / SWA FP16 Tensor-Core Q@K^T + online softmax -> P_f16 + FP16 TC P@V
    // reading V straight from KV cache (zero V_f32 cast, zero FP32 SGEMM!).
    if (dense) {
        auto need_dense = [&](int tb, int bk) -> std::size_t {
            const std::size_t th = std::size_t(tb) * a.heads;
            std::size_t off      = 0;
            off += align256(th * a.kv_lora * sizeof(float));  // O_acc
            off += align256(th * bk * sizeof(float));         // S_f32
            off += align256(th * bk * sizeof(__half));        // P_f16
            off += align256(th * sizeof(float)) * 3;          // m, l, alpha
            return off;
        };
        int bk = 512;
        int tb = std::min(a.tokens, 256);
        while (tb >= 16 && need_dense(tb, bk) > a.prefill_scratch_bytes) { tb /= 2; }
        if (tb < 16 || need_dense(tb, bk) > a.prefill_scratch_bytes) {
            bk = 256;
            tb = std::min(a.tokens, 256);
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
            off += align256(std::size_t(TH) * a.kv_lora * sizeof(float));
            auto* S_f32     = reinterpret_cast<float*>(base + off);
            off += align256(std::size_t(TH) * bk * sizeof(float));
            auto* P_f16     = reinterpret_cast<__half*>(base + off);
            off += align256(std::size_t(TH) * bk * sizeof(__half));
            auto* m_buf     = reinterpret_cast<float*>(base + off);
            off += align256(std::size_t(TH) * sizeof(float));
            auto* l_buf     = reinterpret_cast<float*>(base + off);
            off += align256(std::size_t(TH) * sizeof(float));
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

                // GEMM 1: S = scale * K^T @ Q (FP16 TC, FP32 accum)
                {
                    const ops::detail::CublasCall blas(stream);
                    if (cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, cur_bk, TH, lat_dim,
                                     &alpha_s, k_blk, CUDA_R_16F, lat_dim, q_sub, CUDA_R_16F,
                                     lat_dim, &zero_f, S_f32, CUDA_R_32F, cur_bk,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                        CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("hy4_flash: dense MLA TC QK cublasGemmEx failed");
                    }
                }
                // Online softmax -> P_f16
                mla_dense_online_softmax_f16_kernel<<<TH, 128, 0, stream>>>(
                    S_f32, P_f16, m_buf, l_buf, alpha_buf, TH, a.heads, p0, k_pos, cur_bk,
                    a.window_size, first_block);
                check_cuda_prefill(cudaGetLastError(), "kernel launch");

                if (!first_block) {
                    mla_rescale_acc_pf_kernel<<<TH, 128, 0, stream>>>(O_acc, alpha_buf, TH,
                                                                      a.kv_lora);
                    check_cuda_prefill(cudaGetLastError(), "kernel launch");
                }
                // GEMM 2: O = beta * O + V @ P_f16 directly from k_blk (FP16 TC, FP32 accum!)
                {
                    const ops::detail::CublasCall blas(stream);
                    const float beta = first_block ? 0.0F : 1.0F;
                    if (cublasGemmEx(blas.handle(), CUBLAS_OP_N, CUBLAS_OP_N, a.kv_lora, TH, cur_bk,
                                     &one_f, k_blk, CUDA_R_16F, lat_dim, P_f16, CUDA_R_16F, cur_bk,
                                     &beta, O_acc, CUDA_R_32F, a.kv_lora, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("hy4_flash: dense MLA TC PV cublasGemmEx failed");
                    }
                }
                first_block = false;
                k_pos += cur_bk;
            }
            mla_finalize_bf16_pf_kernel<<<TH, 128, 0, stream>>>(
                O_acc, m_buf, l_buf, a.sinks, a.out + std::int64_t(t0) * a.heads * a.kv_lora, TH,
                a.heads, a.kv_lora);
            check_cuda_prefill(cudaGetLastError(), "kernel launch");
        }
        return true;
    }

    // Fast path 3 (Fallback for sparse when FlashMLA unavailable/disabled):
    // Gather ONLY K_f16 (zero V_f32!) + FP16 TC batched Q@K^T & P@V with larger tb (up to 64).
    auto need_sparse = [&](int tb) -> std::size_t {
        const std::size_t th = std::size_t(tb) * a.heads;
        std::size_t off      = 0;
        off += align256(std::size_t(tb) * a.top_k * lat_dim * sizeof(__half)); // K_f16
        off += align256(th * a.top_k * sizeof(float));                         // S_f32
        off += align256(th * a.top_k * sizeof(__half));                        // P_f16
        off += align256(th * a.kv_lora * sizeof(float));                       // O_f32
        off += align256(th * sizeof(float)) * 2;                               // m, l
        return off;
    };
    int tb = std::min(a.tokens, 64);
    while (tb >= 1 && need_sparse(tb) > a.prefill_scratch_bytes) { --tb; }
    if (tb < 1) { return false; }

    for (int t0 = 0; t0 < a.tokens; t0 += tb) {
        const int cur_tb = std::min(tb, a.tokens - t0);
        const int TH     = cur_tb * a.heads;
        const int p0     = a.prefill_pos0 + t0;

        std::size_t off = 0;
        auto* K_f16     = reinterpret_cast<__half*>(base + off);
        off += align256(std::size_t(cur_tb) * a.top_k * lat_dim * sizeof(__half));
        auto* S_f32     = reinterpret_cast<float*>(base + off);
        off += align256(std::size_t(TH) * a.top_k * sizeof(float));
        auto* P_f16     = reinterpret_cast<__half*>(base + off);
        off += align256(std::size_t(TH) * a.top_k * sizeof(__half));
        auto* O_f32     = reinterpret_cast<float*>(base + off);
        off += align256(std::size_t(TH) * a.kv_lora * sizeof(float));
        auto* m_buf     = reinterpret_cast<float*>(base + off);
        off += align256(std::size_t(TH) * sizeof(float));
        auto* l_buf     = reinterpret_cast<float*>(base + off);

        const __half* q_sub = a.q + std::int64_t(t0) * a.heads * lat_dim;

        mla_sparse_gather_k_f16_kernel<<<dim3(a.top_k, cur_tb), 128, 0, stream>>>(
            kc, a.vis_pos, a.vis_count, K_f16, t0, p0, a.top_k, lat_dim);
        check_cuda_prefill(cudaGetLastError(), "kernel launch");

        {
            const ops::detail::CublasCall blas(stream);
            if (cublasGemmStridedBatchedEx(
                    blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, a.top_k, a.heads, lat_dim, &alpha_s,
                    K_f16, CUDA_R_16F, lat_dim, std::int64_t(a.top_k) * lat_dim, q_sub,
                    CUDA_R_16F, lat_dim, std::int64_t(a.heads) * lat_dim, &zero_f, S_f32,
                    CUDA_R_32F, a.top_k, std::int64_t(a.heads) * a.top_k, cur_tb,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hy4_flash: sparse MLA TC QK batched GEMM failed");
            }
        }
        mla_sparse_softmax_f16_kernel<<<TH, 256, 0, stream>>>(
            S_f32, P_f16, m_buf, l_buf, a.vis_count, TH, a.heads, t0, p0, a.top_k);
        check_cuda_prefill(cudaGetLastError(), "kernel launch");

        {
            const ops::detail::CublasCall blas(stream);
            if (cublasGemmStridedBatchedEx(
                    blas.handle(), CUBLAS_OP_N, CUBLAS_OP_N, a.kv_lora, a.heads, a.top_k, &one_f,
                    K_f16, CUDA_R_16F, lat_dim, std::int64_t(a.top_k) * lat_dim, P_f16,
                    CUDA_R_16F, a.top_k, std::int64_t(a.heads) * a.top_k, &zero_f, O_f32,
                    CUDA_R_32F, a.kv_lora, std::int64_t(a.heads) * a.kv_lora, cur_tb,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hy4_flash: sparse MLA TC PV batched GEMM failed");
            }
        }
        mla_finalize_bf16_pf_kernel<<<TH, 128, 0, stream>>>(
            O_f32, m_buf, l_buf, a.sinks, a.out + std::int64_t(t0) * a.heads * a.kv_lora, TH,
            a.heads, a.kv_lora);
        check_cuda_prefill(cudaGetLastError(), "kernel launch");
    }
    return true;
}

bool indexer_scores_prefill_tc(const kernels::IndexerScoreArgs& args, int max_pos,
                               cudaStream_t stream) {
    static const bool enabled = []() {
        const char* e = std::getenv("NINFER_HY4_INDEXER_TC");
        return !(e && e[0] == '0');
    }();
    if (!enabled || args.tokens <= 0 || args.width <= 0 || args.sequences != nullptr ||
        args.index_heads != 16 || args.index_dim != 128 || args.kpool <= 0) {
        return false;
    }
    const int max_g = std::min(args.width, max_pos / args.kpool);
    if (max_g <= 0) { return true; } // No completed pools yet for any token in this tile.
    int dev = 0, cc_major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cc_major < 8) {
        return false;
    }
    dim3 grid((max_g + 63) / 64, args.tokens);
    indexer_scores_prefill_tc_kernel<<<grid, 256, 0, stream>>>(args);
    check_cuda_prefill(cudaGetLastError(), "kernel launch");
    return true;
}

// ---- 6. Parallel Memcpy & SweepTilePipe --------------------------------------------------------

void parallel_memcpy(ReadPool* pool, void* dst, const void* src, std::size_t bytes) {
    constexpr std::size_t kMinParallelBytes = 1ULL << 20; // 1 MiB
    if (!pool || bytes < kMinParallelBytes) {
        std::memcpy(dst, src, bytes);
        return;
    }
    constexpr std::size_t kChunks = 4;
    const std::size_t per         = (bytes + kChunks - 1) / kChunks;
    auto* d                       = static_cast<std::uint8_t*>(dst);
    const auto* s                 = static_cast<const std::uint8_t*>(src);
    pool->run(kChunks, [&](std::size_t c) {
        const std::size_t off = c * per;
        if (off >= bytes) { return; }
        const std::size_t len = std::min(per, bytes - off);
        std::memcpy(d + off, s + off, len);
    });
}

SweepTilePipe::SweepTilePipe(int total_tokens, int tile_tokens, int row_floats, bool use_bf16,
                             bool allow_async_gpu_stage)
    : total_tokens_(total_tokens),
      tile_tokens_(tile_tokens),
      row_elems_(std::size_t(row_floats)),
      elem_bytes_(use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float)),
      bf16_(use_bf16),
      async_(false) {
    const std::size_t total_bytes = std::size_t(total_tokens_) * row_elems_ * elem_bytes_;
    h_all_.resize(total_bytes);

    const std::size_t tile_bytes = std::size_t(tile_tokens_) * row_elems_ * elem_bytes_;
    const std::size_t aligned_tile_bytes = align256(tile_bytes);
    copy_pool_ = std::make_unique<ReadPool>(4, "sweep memcpy");

    // Try to allocate double-buffered async GPU + pinned staging. Gracefully fall back to
    // single-buffered sync if GPU memory is too tight.
    if (allow_async_gpu_stage) {
        std::size_t free_b = 0, total_b = 0;
        const std::size_t need_vram = aligned_tile_bytes * 4;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            free_b >= need_vram + (32ULL << 20)) {
            try {
                for (int s = 0; s < 2; ++s) {
                    d_in_stage_[s]  = DeviceBuffer(aligned_tile_bytes);
                    d_out_stage_[s] = DeviceBuffer(aligned_tile_bytes);
                    h_in_pin_[s]    = std::make_unique<PinnedHostBuffer>(tile_bytes);
                    h_out_pin_[s]   = std::make_unique<PinnedHostBuffer>(tile_bytes);
                }
                check_cuda_prefill(cudaStreamCreateWithFlags(&xfer_stream_, cudaStreamNonBlocking),
                                   "create xfer_stream");
                for (int s = 0; s < 2; ++s) {
                    check_cuda_prefill(
                        cudaEventCreateWithFlags(&h2d_done_[s], cudaEventDisableTiming),
                        "h2d_done");
                    check_cuda_prefill(
                        cudaEventCreateWithFlags(&comp_in_done_[s], cudaEventDisableTiming),
                        "comp_in_done");
                    check_cuda_prefill(
                        cudaEventCreateWithFlags(&comp_out_ready_[s], cudaEventDisableTiming),
                        "comp_out_ready");
                    check_cuda_prefill(
                        cudaEventCreateWithFlags(&d2h_done_[s], cudaEventDisableTiming),
                        "d2h_done");
                }
                async_ = true;
            } catch (...) {
                // Clean partial state and fall back to sync single-buffered path.
                for (int s = 0; s < 2; ++s) {
                    if (h2d_done_[s]) { cudaEventDestroy(h2d_done_[s]); h2d_done_[s] = nullptr; }
                    if (comp_in_done_[s]) {
                        cudaEventDestroy(comp_in_done_[s]);
                        comp_in_done_[s] = nullptr;
                    }
                    if (comp_out_ready_[s]) {
                        cudaEventDestroy(comp_out_ready_[s]);
                        comp_out_ready_[s] = nullptr;
                    }
                    if (d2h_done_[s]) { cudaEventDestroy(d2h_done_[s]); d2h_done_[s] = nullptr; }
                    d_in_stage_[s]  = {};
                    d_out_stage_[s] = {};
                    h_in_pin_[s].reset();
                    h_out_pin_[s].reset();
                }
                if (xfer_stream_) {
                    cudaStreamDestroy(xfer_stream_);
                    xfer_stream_ = nullptr;
                }
                async_ = false;
            }
        }
    }

    if (!async_) {
        h_in_pin_[0] = std::make_unique<PinnedHostBuffer>(tile_bytes);
        if (bf16_) { d_in_stage_[0] = DeviceBuffer(aligned_tile_bytes); }
    }
}

SweepTilePipe::~SweepTilePipe() {
    try {
        flush_stores();
        flush_loads();
    } catch (...) {}
    for (int s = 0; s < 2; ++s) {
        if (h2d_done_[s]) { cudaEventDestroy(h2d_done_[s]); }
        if (comp_in_done_[s]) { cudaEventDestroy(comp_in_done_[s]); }
        if (comp_out_ready_[s]) { cudaEventDestroy(comp_out_ready_[s]); }
        if (d2h_done_[s]) { cudaEventDestroy(d2h_done_[s]); }
    }
    if (xfer_stream_) { cudaStreamDestroy(xfer_stream_); }
}

void SweepTilePipe::kick_h2d_slot(int slot, int t0, int tn) {
    if (in_slot_comp_used_[slot]) {
        // Ensure compute_stream has finished reading d_in_stage_[slot] before overwriting it.
        check_cuda_prefill(cudaStreamWaitEvent(xfer_stream_, comp_in_done_[slot], 0),
                           "xfer wait comp_in_done");
    }
    if (in_slot_inflight_[slot]) {
        // Ensure prior H2D from h_in_pin_[slot] finished before CPU overwrites h_in_pin_[slot].
        check_cuda_prefill(ninfer::wait_for_event(h2d_done_[slot]), "wait h2d_done reuse");
        in_slot_inflight_[slot] = false;
    }
    const std::size_t bytes = std::size_t(tn) * row_elems_ * elem_bytes_;
    const std::size_t off   = std::size_t(t0) * row_elems_ * elem_bytes_;
    parallel_memcpy(copy_pool_.get(), h_in_pin_[slot]->data(), h_all_.data() + off, bytes);
    check_cuda_prefill(cudaMemcpyAsync(d_in_stage_[slot].p, h_in_pin_[slot]->data(), bytes,
                                       cudaMemcpyHostToDevice, xfer_stream_),
                       "pipe tile H2D");
    check_cuda_prefill(cudaEventRecord(h2d_done_[slot], xfer_stream_), "record h2d_done");
    in_slot_inflight_[slot] = true;
    in_slot_t0_[slot]       = t0;
}

void SweepTilePipe::reap_d2h_slot(int slot) {
    if (!out_slot_inflight_[slot]) { return; }
    check_cuda_prefill(ninfer::wait_for_event(d2h_done_[slot]), "wait d2h_done");
    const std::size_t bytes = std::size_t(out_slot_tn_[slot]) * row_elems_ * elem_bytes_;
    const std::size_t off   = std::size_t(out_slot_t0_[slot]) * row_elems_ * elem_bytes_;
    parallel_memcpy(copy_pool_.get(), h_all_.data() + off, h_out_pin_[slot]->data(), bytes);
    out_slot_inflight_[slot] = false;
    out_slot_t0_[slot]       = -1;
    out_slot_tn_[slot]       = 0;
}

void SweepTilePipe::begin_read_pass(int start_t0, int end_t0) {
    if (!async_ || start_t0 >= end_t0) { return; }
    const int tn0   = std::min(tile_tokens_, end_t0 - start_t0);
    const int slot0 = (start_t0 / tile_tokens_) & 1;
    kick_h2d_slot(slot0, start_t0, tn0);
}

void SweepTilePipe::acquire_load(int t0, int tn, int end_t0, float* d_h_f32,
                                 cudaStream_t compute_stream) {
    const std::size_t elems = std::size_t(tn) * row_elems_;
    const std::size_t bytes = elems * elem_bytes_;
    if (!async_) {
        const std::size_t off = std::size_t(t0) * row_elems_ * elem_bytes_;
        parallel_memcpy(copy_pool_.get(), h_in_pin_[0]->data(), h_all_.data() + off, bytes);
        if (bf16_) {
            check_cuda_prefill(cudaMemcpyAsync(d_in_stage_[0].p, h_in_pin_[0]->data(), bytes,
                                               cudaMemcpyHostToDevice, compute_stream),
                               "sync bf16 H2D");
            bf16_to_f32_vec(static_cast<const __nv_bfloat16*>(d_in_stage_[0].p), d_h_f32, elems,
                            compute_stream);
        } else {
            check_cuda_prefill(cudaMemcpyAsync(d_h_f32, h_in_pin_[0]->data(), bytes,
                                               cudaMemcpyHostToDevice, compute_stream),
                               "sync f32 H2D");
        }
        check_cuda_prefill(ninfer::wait_for_stream(compute_stream), "sync load wait");
        return;
    }

    const int slot = (t0 / tile_tokens_) & 1;
    if (!in_slot_inflight_[slot] || in_slot_t0_[slot] != t0) { kick_h2d_slot(slot, t0, tn); }
    check_cuda_prefill(cudaStreamWaitEvent(compute_stream, h2d_done_[slot], 0),
                       "compute wait h2d_done");
    if (bf16_) {
        bf16_to_f32_vec(static_cast<const __nv_bfloat16*>(d_in_stage_[slot].p), d_h_f32, elems,
                        compute_stream);
    } else {
        check_cuda_prefill(cudaMemcpyAsync(d_h_f32, d_in_stage_[slot].p, bytes,
                                           cudaMemcpyDeviceToDevice, compute_stream),
                           "pipe tile D2D");
    }
    check_cuda_prefill(cudaEventRecord(comp_in_done_[slot], compute_stream), "record comp_in_done");
    in_slot_comp_used_[slot] = true;

    // Immediately kick H2D for next tile (t0 + tile_tokens_) into the opposite slot while
    // compute_stream executes the current tile!
    const int next_t0 = t0 + tile_tokens_;
    if (next_t0 < end_t0) {
        const int next_tn   = std::min(tile_tokens_, end_t0 - next_t0);
        const int next_slot = slot ^ 1;
        kick_h2d_slot(next_slot, next_t0, next_tn);
    }
}

void SweepTilePipe::launch_store(int t0, int tn, const float* d_h_f32,
                                 cudaStream_t compute_stream) {
    const std::size_t elems = std::size_t(tn) * row_elems_;
    const std::size_t bytes = elems * elem_bytes_;
    if (!async_) {
        if (bf16_) {
            f32_to_bf16_vec(d_h_f32, static_cast<__nv_bfloat16*>(d_in_stage_[0].p), elems,
                            compute_stream);
            check_cuda_prefill(cudaMemcpyAsync(h_in_pin_[0]->data(), d_in_stage_[0].p, bytes,
                                               cudaMemcpyDeviceToHost, compute_stream),
                               "sync bf16 D2H");
        } else {
            check_cuda_prefill(cudaMemcpyAsync(h_in_pin_[0]->data(), d_h_f32, bytes,
                                               cudaMemcpyDeviceToHost, compute_stream),
                               "sync f32 D2H");
        }
        check_cuda_prefill(ninfer::wait_for_stream(compute_stream), "sync store wait");
        const std::size_t off = std::size_t(t0) * row_elems_ * elem_bytes_;
        parallel_memcpy(copy_pool_.get(), h_all_.data() + off, h_in_pin_[0]->data(), bytes);
        return;
    }

    const int slot = (t0 / tile_tokens_) & 1;
    // Reap tile (k-2) from this slot (typically already completed while tile k-1 & k computed!).
    reap_d2h_slot(slot);

    if (bf16_) {
        f32_to_bf16_vec(d_h_f32, static_cast<__nv_bfloat16*>(d_out_stage_[slot].p), elems,
                        compute_stream);
    } else {
        check_cuda_prefill(cudaMemcpyAsync(d_out_stage_[slot].p, d_h_f32, bytes,
                                           cudaMemcpyDeviceToDevice, compute_stream),
                           "pipe store D2D");
    }
    check_cuda_prefill(cudaEventRecord(comp_out_ready_[slot], compute_stream),
                       "record comp_out_ready");
    check_cuda_prefill(cudaStreamWaitEvent(xfer_stream_, comp_out_ready_[slot], 0),
                       "xfer wait comp_out_ready");
    check_cuda_prefill(cudaMemcpyAsync(h_out_pin_[slot]->data(), d_out_stage_[slot].p, bytes,
                                       cudaMemcpyDeviceToHost, xfer_stream_),
                       "pipe tile D2H");
    check_cuda_prefill(cudaEventRecord(d2h_done_[slot], xfer_stream_), "record d2h_done");
    out_slot_inflight_[slot] = true;
    out_slot_t0_[slot]       = t0;
    out_slot_tn_[slot]       = tn;
}

void SweepTilePipe::flush_stores() {
    if (!async_) { return; }
    reap_d2h_slot(0);
    reap_d2h_slot(1);
}

void SweepTilePipe::flush_loads() {
    if (!async_) { return; }
    for (int s = 0; s < 2; ++s) {
        if (in_slot_inflight_[s]) {
            check_cuda_prefill(ninfer::wait_for_event(h2d_done_[s]), "flush h2d_done");
            in_slot_inflight_[s] = false;
            in_slot_t0_[s]       = -1;
        }
        if (in_slot_comp_used_[s]) {
            check_cuda_prefill(ninfer::wait_for_event(comp_in_done_[s]), "flush comp_in_done");
            in_slot_comp_used_[s] = false;
        }
    }
}

} // namespace ninfer::models::hy4_flash::prefill_opt
