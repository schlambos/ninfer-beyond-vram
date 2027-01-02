#include "models/infix_v1/kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace ninfer::models::infix_v1::kernels {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256;

__device__ __forceinline__ float e2m1(int code) {
    // PRMT selects twice the FP4 magnitude without indexed local loads.
    const float value = float(__byte_perm(0x03020100, 0x0c080604, code & 7) & 255) * .5f;
    return __uint_as_float(__float_as_uint(value) | ((unsigned(code) & 8) << 28));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
    return v;
}

__global__ void embed_kernel(const bf16* __restrict__ table, const std::int32_t* __restrict__ ids,
                             int tokens, int hidden, bf16* __restrict__ out) {
    const int64_t total = int64_t(tokens) * hidden;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int t   = int(i / hidden);
        const int d   = int(i % hidden);
        out[i]        = table[int64_t(ids[t]) * hidden + d];
    }
}

__global__ void rmsnorm_kernel(const bf16* __restrict__ x, const float* __restrict__ w,
                               int hidden, int tokens, float eps, bf16* __restrict__ out) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= tokens) { return; }
    __shared__ float warp_sums[8];
    const bf16* row = x + int64_t(t) * hidden;
    float sum       = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __bfloat162float(row[i]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) { warp_sums[tid >> 5] = sum; }
    __syncthreads();
    __shared__ float inv;
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < int(blockDim.x + 31) / 32; ++i) { total += warp_sums[i]; }
        inv = rsqrtf(total / float(hidden) + eps);
    }
    __syncthreads();
    bf16* dst = out + int64_t(t) * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(row[i]) * inv * w[i]);
    }
}

__global__ void add_bf16_kernel(bf16* __restrict__ dst, const bf16* __restrict__ src,
                                std::int64_t n) {
    for (std::int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void clamped_swiglu_kernel(const bf16* __restrict__ gate,
                                      const bf16* __restrict__ up, int width, int tokens,
                                      float limit, bf16* __restrict__ out) {
    const int64_t total = int64_t(tokens) * width;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * blockDim.x) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float silu = g / (1.0f + expf(-g));
        out[i]           = __float2bfloat16_rn(silu * u);
    }
}

struct QkPostKernelArgs {
    const bf16* in             = nullptr;
    const float* norm          = nullptr;
    bf16* out                  = nullptr;
    bf16* cache                = nullptr;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int in_heads = 0, qk_dim = 0, rotary_dim = 0;
    float theta = 0.0f, eps = 0.0f;
    std::int64_t head_stride = 0, seq_stride = 0;
    int slots = 0, ring = 0;
};

__global__ void qk_post_kernel(QkPostKernelArgs a) {
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int d   = a.qk_dim;
    const int tid = threadIdx.x;
    __shared__ float warp_sums[8];
    __shared__ float inv;
    __shared__ bf16 normed[256];
    const bf16* row = a.in + (int64_t(t) * a.in_heads + h) * d;
    float sum       = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = __bfloat162float(row[i]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) { warp_sums[tid >> 5] = sum; }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < int(blockDim.x + 31) / 32; ++i) { total += warp_sums[i]; }
        inv = rsqrtf(total / float(d) + a.eps);
    }
    __syncthreads();
    for (int i = tid; i < d; i += blockDim.x) {
        normed[i] = __float2bfloat16_rn(__bfloat162float(row[i]) * inv * a.norm[i]);
    }
    __syncthreads();
    const int pos = a.positions[t];
    const int half = a.rotary_dim / 2;
    const float posf = float(pos);
    const int seq  = a.sequences ? a.sequences[t] : 0;
    const int slot = a.ring ? (pos % a.ring) : pos;
    for (int i = tid; i < d; i += blockDim.x) {
        float val = __bfloat162float(normed[i]);
        if (i < a.rotary_dim) {
            const int pair = i % half;
            const float freq =
                powf(a.theta, -2.0f * float(pair) / float(a.rotary_dim));
            const float angle = posf * freq;
            const float c     = cosf(angle);
            const float s     = sinf(angle);
            if (i < half) {
                val = __bfloat162float(normed[i]) * c -
                      __bfloat162float(normed[i + half]) * s;
            } else {
                val = __bfloat162float(normed[i]) * c +
                      __bfloat162float(normed[i - half]) * s;
            }
        }
        const bf16 b = __float2bfloat16_rn(val);
        if (a.out) {
            a.out[(int64_t(t) * a.in_heads + h) * d + i] = b;
        } else {
            a.cache[int64_t(seq) * a.seq_stride + int64_t(h) * a.head_stride +
                    int64_t(slot) * d + i] = b;
        }
    }
}

__global__ void v_store_kernel(const bf16* __restrict__ v_in, bf16* __restrict__ v_cache,
                               const std::int32_t* __restrict__ sequences,
                               const std::int32_t* __restrict__ positions, int kv_heads,
                               int v_dim, std::int64_t head_stride, std::int64_t seq_stride,
                               int ring) {
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int seq  = sequences[t];
    const int pos  = positions[t];
    const int slot = ring ? (pos % ring) : pos;
    const bf16* src = v_in + (int64_t(t) * kv_heads + h) * v_dim;
    bf16* dst       = v_cache + int64_t(seq) * seq_stride + int64_t(h) * head_stride +
                int64_t(slot) * v_dim;
    for (int i = tid; i < v_dim; i += blockDim.x) { dst[i] = src[i]; }
}

__global__ void attention_kernel(AttentionArgs a) {
    const int row  = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = a.query_heads / a.kv_heads;
    if (warp >= group) { return; }
    const int head = kvh * group + warp;
    const int seq  = a.sequences[a.block_k ? 0 : row];
    const int pos  = a.positions[row];
    const bf16* qhead = a.q + (int64_t(row) * a.query_heads + head) * a.qk_dim;
    float qreg[8];
    const int nq = (a.qk_dim + 31) / 32;
    for (int i = 0; i < nq; ++i) {
        const int d = lane + 32 * i;
        qreg[i]     = d < a.qk_dim ? __bfloat162float(qhead[d]) : 0.0f;
    }
    float acc[8];
    const int nv = (a.v_dim + 31) / 32;
    for (int i = 0; i < nv; ++i) { acc[i] = 0.0f; }
    const float sink = a.block_sinks ? __bfloat162float(a.block_sinks[head]) : a.sinks[head];
    float m = sink, l = 1.0f;
    const int lo = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    const bf16* kbase =
        a.k_cache + int64_t(seq) * a.k_seq_stride + int64_t(kvh) * a.k_head_stride;
    const bf16* vbase =
        a.v_cache + int64_t(seq) * a.v_seq_stride + int64_t(kvh) * a.v_head_stride;
    const int frontier = a.block_k ? a.positions[0] : pos + 1;
    const int end = a.block_k ? frontier + a.valid_columns[0] : frontier;
    for (int key = lo; key < end; ++key) {
        const int slot    = a.ring ? (key % a.ring) : key;
        const int local = (key - frontier) * a.kv_heads + kvh;
        const bf16* krow = key >= frontier ? a.block_k + local * a.qk_dim
                                          : kbase + int64_t(slot) * a.qk_dim;
        float dot         = 0.0f;
        for (int i = 0; i < nq; ++i) {
            const int d = lane + 32 * i;
            if (d < a.qk_dim) { dot += qreg[i] * __bfloat162float(krow[d]); }
        }
        dot = warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0) * a.scale;
        const float new_m = fmaxf(m, dot);
        const float alpha = expf(m - new_m);
        const float p     = expf(dot - new_m);
        l                 = l * alpha + p;
        for (int i = 0; i < nv; ++i) { acc[i] *= alpha; }
        const bf16* vrow = key >= frontier ? a.block_v + local * a.v_dim
                                          : vbase + int64_t(slot) * a.v_dim;
        for (int i = 0; i < nv; ++i) {
            const int d = lane + 32 * i;
            if (d < a.v_dim) { acc[i] += p * __bfloat162float(vrow[d]); }
        }
        m = new_m;
    }
    const float inv = 1.0f / l;
    bf16* orow      = a.out + (int64_t(row) * a.query_heads + head) * a.v_dim;
    for (int i = 0; i < nv; ++i) {
        const int d = lane + 32 * i;
        if (d < a.v_dim) { orow[d] = __float2bfloat16_rn(acc[i] * inv); }
    }
}

__global__ void router_scores(const bf16* x, const float* router, int hidden, float* scores) {
    // Retain the original summation order, independent block per expert.
    __shared__ float sums[8];
    const int e = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    float acc = 0.f;
    for (int i = tid; i < hidden; i += 256) {
        acc += __bfloat162float(x[t * hidden + i]) * router[e * hidden + i];
    }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { sums[tid >> 5] = acc; }
    __syncthreads();
    if (!tid) {
        float total = 0.f;
        for (int i = 0; i < 8; ++i) { total += sums[i]; }
        scores[t * gridDim.x + e] = 1.f / (1.f + expf(-total));
    }
}

__global__ void router_topk_kernel(const float* scores, const float* bias, int experts,
                                   int top_k, float scale, int* ids, float* weights) {
    extern __shared__ float sh[];
    const int t = blockIdx.x, tid = threadIdx.x;
    float* sprob = sh;
    float* sbias = sprob + experts;
    for (int e = tid; e < experts; e += blockDim.x) {
        sbias[e] = bias[e];
        sprob[e] = scores[t * experts + e];
    }
    __syncthreads();
    if (tid == 0) {
        constexpr int kMaxTopK = 32;
        if (top_k > kMaxTopK) { return; }
        float keys[kMaxTopK];
        int sel[kMaxTopK];
        for (int j = 0; j < top_k; ++j) {
            keys[j] = -INFINITY;
            sel[j]  = -1;
        }
        for (int e = 0; e < experts; ++e) {
            const float key = sprob[e] + sbias[e];
            // Iterating ascending expert ids: a tie never displaces an earlier (lower) id.
            int pos = top_k;
            for (int j = 0; j < top_k; ++j) {
                if (key > keys[j]) {
                    pos = j;
                    break;
                }
            }
            if (pos < top_k) {
                for (int j = top_k - 1; j > pos; --j) {
                    keys[j] = keys[j - 1];
                    sel[j]  = sel[j - 1];
                }
                keys[pos] = key;
                sel[pos]  = e;
            }
        }
        float total = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            if (sel[j] >= 0) { total += sprob[sel[j]]; }
        }
        const float inv = 1.0f / (total + 1e-20f);
        for (int j = 0; j < top_k; ++j) {
            ids[int64_t(t) * top_k + j]     = sel[j];
            weights[int64_t(t) * top_k + j] = sel[j] >= 0 ? sprob[sel[j]] * inv * scale : 0.0f;
        }
    }
}

__global__ void route_group_kernel(const std::int32_t* __restrict__ ids, int pairs, int experts,
                                   std::int32_t* __restrict__ counts,
                                   std::int32_t* __restrict__ starts,
                                   std::int32_t* __restrict__ sorted_pairs) {
    extern __shared__ int cursor[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    for (int e = tid; e < experts; e += nt) { counts[e] = 0; }
    __syncthreads();
    for (int p = tid; p < pairs; p += nt) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { atomicAdd(&counts[e], 1); }
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < experts; ++e) {
            starts[e] = run;
            cursor[e] = run;
            run += counts[e];
        }
    }
    __syncthreads();
    for (int p = tid; p < pairs; p += nt) {
        const int e = ids[p];
        if (e >= 0 && e < experts) {
            const int at = atomicAdd(&cursor[e], 1);
            sorted_pairs[at] = p;
        }
    }
}

constexpr int kRowsPerBlock = 8;

__global__ __launch_bounds__(256) void moe_gate_up_kernel(
    const bf16* __restrict__ x, int tokens, int hidden, int width, int top_k, float limit,
    const void* const* __restrict__ gate_table, const void* const* __restrict__ up_table,
    std::int64_t row_bytes, int experts, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ starts, const std::int32_t* __restrict__ sorted_pairs,
    float* __restrict__ middle, const int* subset) {
    if (subset && blockIdx.x >= subset[0]) { return; }
    const int e = subset ? subset[1 + blockIdx.x] : blockIdx.x;
    const int n = counts[e];
    if (n == 0) { return; }
    extern __shared__ unsigned char smem[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * kRowsPerBlock + warp;
    unsigned char* wg = smem + int64_t(warp) * 2 * row_bytes;
    unsigned char* wu = wg + row_bytes;
    bf16* sx = reinterpret_cast<bf16*>(smem + int64_t(kRowsPerBlock) * 2 * row_bytes);
    if (row < width) {
        const auto* g = static_cast<const unsigned char*>(gate_table[e]) + int64_t(row) * row_bytes;
        const auto* u = static_cast<const unsigned char*>(up_table[e]) + int64_t(row) * row_bytes;
        if ((row_bytes & 3) == 0) {
            const auto* g4 = reinterpret_cast<const std::uint32_t*>(g);
            const auto* u4 = reinterpret_cast<const std::uint32_t*>(u);
            auto* wg4      = reinterpret_cast<std::uint32_t*>(wg);
            auto* wu4      = reinterpret_cast<std::uint32_t*>(wu);
            const int words = int(row_bytes / 4);
            for (int i = lane; i < words; i += 32) {
                wg4[i] = g4[i];
                wu4[i] = u4[i];
            }
        } else {
            for (int i = lane; i < row_bytes; i += 32) {
                wg[i] = g[i];
                wu[i] = u[i];
            }
        }
    }
    const int start = starts[e];
    const int blocks = hidden / 32;
    for (int q = 0; q < n; ++q) {
        const int pair  = sorted_pairs[start + q];
        const int token = pair / top_k;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            sx[i + 2 * (i >> 5)] = x[int64_t(token) * hidden + i];
        }
        __syncthreads();
        if (row < width) {
            float dg = 0.0f, du = 0.0f;
            for (int b = lane; b < blocks; b += 32) {
                const unsigned char* bg = wg + b * 17;
                const unsigned char* bu = wu + b * 17;
                const float sg = ldexpf(1.0f, int(bg[0]) - 127);
                const float su = ldexpf(1.0f, int(bu[0]) - 127);
                const unsigned char* cg = bg + 1;
                const unsigned char* cu = bu + 1;
                // Stagger the activation blocks across shared-memory banks.
                const int base = b * 34;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float xl = __bfloat162float(sx[base + j]);
                    const float xh = __bfloat162float(sx[base + j + 16]);
                    dg += e2m1(cg[j] & 15) * sg * xl + e2m1(cg[j] >> 4) * sg * xh;
                    du += e2m1(cu[j] & 15) * su * xl + e2m1(cu[j] >> 4) * su * xh;
                }
            }
            dg = warp_sum(dg);
            du = warp_sum(du);
            if (lane == 0) {
                if (limit > 0.0f) {
                    dg = fminf(dg, limit);
                    du = fminf(fmaxf(du, -limit), limit);
                }
                const float silu = dg / (1.0f + expf(-dg));
                middle[int64_t(pair) * width + row] = silu * du;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void moe_down_kernel(
    const void* const* __restrict__ down_table, std::int64_t row_bytes, int hidden, int width,
    int top_k, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ starts, const std::int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ middle, const float* __restrict__ weights,
    float* __restrict__ out_fp32, const int* subset) {
    if (subset && blockIdx.x >= subset[0]) { return; }
    const int e = subset ? subset[1 + blockIdx.x] : blockIdx.x;
    const int n = counts[e];
    if (n == 0) { return; }
    extern __shared__ unsigned char smem[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.y * kRowsPerBlock + warp;
    unsigned char* w = smem + int64_t(warp) * row_bytes;
    float* smid = reinterpret_cast<float*>(smem + int64_t(kRowsPerBlock) * row_bytes);
    if (row < hidden) {
        const auto* src = static_cast<const unsigned char*>(down_table[e]) + int64_t(row) * row_bytes;
        if ((row_bytes & 3) == 0) {
            const auto* s4 = reinterpret_cast<const std::uint32_t*>(src);
            auto* w4       = reinterpret_cast<std::uint32_t*>(w);
            const int words = int(row_bytes / 4);
            for (int i = lane; i < words; i += 32) { w4[i] = s4[i]; }
        } else {
            for (int i = lane; i < row_bytes; i += 32) { w[i] = src[i]; }
        }
    }
    const int start = starts[e];
    const int blocks = width / 32;
    for (int q = 0; q < n; ++q) {
        const int pair  = sorted_pairs[start + q];
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            smid[i + (i >> 5)] = middle[int64_t(pair) * width + i];
        }
        __syncthreads();
        if (row < hidden) {
            float dot = 0.0f;
            for (int b = lane; b < blocks; b += 32) {
                const unsigned char* bw = w + b * 17;
                const float s = ldexpf(1.0f, int(bw[0]) - 127);
                const unsigned char* c = bw + 1;
                const int base = b * 33;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    dot += e2m1(c[j] & 15) * s * smid[base + j] +
                           e2m1(c[j] >> 4) * s * smid[base + j + 16];
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                out_fp32[int64_t(pair) * hidden + row] = weights[pair] * dot;
            }
        }
        __syncthreads();
    }
}

// HY4's fixed-sum approach: reduce in original route order independent of bank arrival.
__global__ void sum_routes_kernel(const float* products, int top_k, int hidden, bf16* out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) { return; }
    float sum = 0;
    for (int k = 0; k < top_k; ++k) {
        sum += products[(blockIdx.y * top_k + k) * hidden + col];
    }
    out[blockIdx.y * hidden + col] = __float2bfloat16_rn(sum);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, bf16* __restrict__ out,
                                   std::int64_t n) {
    for (std::int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(in[i]);
    }
}

// Fallback BF16 linear: one warp per output row; y[t][r] = sum_k x[t][k] * w[r][k].
__global__ void linear_fallback_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                       bf16* __restrict__ y, int tokens, int out_rows,
                                       int in_cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    const int t    = blockIdx.y;
    if (row >= out_rows || t >= tokens) { return; }
    const bf16* xr = x + int64_t(t) * in_cols;
    const bf16* wr = w + int64_t(row) * in_cols;
    float acc      = 0.0f;
    for (int k = lane; k < in_cols; k += 32) {
        acc += __bfloat162float(xr[k]) * __bfloat162float(wr[k]);
    }
    acc = warp_sum(acc);
    if (lane == 0) { y[int64_t(t) * out_rows + row] = __float2bfloat16_rn(acc); }
}

} // namespace

void embed(const bf16* table, const std::int32_t* ids, int tokens, int hidden, bf16* out,
           cudaStream_t stream) {
    const int64_t total = int64_t(tokens) * hidden;
    const int blocks    = int((total + kThreads - 1) / kThreads);
    embed_kernel<<<blocks, kThreads, 0, stream>>>(table, ids, tokens, hidden, out);
}

void rmsnorm_bf16(const bf16* x, const float* w, int hidden, int tokens, float eps, bf16* out,
                  cudaStream_t stream) {
    rmsnorm_kernel<<<tokens, kThreads, 0, stream>>>(x, w, hidden, tokens, eps, out);
}

void add_bf16(bf16* dst, const bf16* src, std::int64_t n, cudaStream_t stream) {
    const int blocks = int(std::min<std::int64_t>((n + kThreads - 1) / kThreads, 65535));
    add_bf16_kernel<<<blocks, kThreads, 0, stream>>>(dst, src, n);
}

void clamped_swiglu_bf16(const bf16* gate, const bf16* up, int width, int tokens, float limit,
                         bf16* out, cudaStream_t stream) {
    const int64_t total = int64_t(tokens) * width;
    const int blocks    = int(std::min<std::int64_t>((total + kThreads - 1) / kThreads, 65535));
    clamped_swiglu_kernel<<<blocks, kThreads, 0, stream>>>(gate, up, width, tokens, limit, out);
}

void qkv_post(const QkvPostArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    QkPostKernelArgs base;
    base.positions  = args.positions;
    base.sequences  = args.sequences;
    base.qk_dim     = args.qk_dim;
    base.rotary_dim = args.rotary_dim;
    base.theta      = args.rope_theta;
    base.eps        = args.eps;
    base.head_stride = args.k_head_stride;
    base.seq_stride  = args.k_seq_stride;
    base.slots       = args.slots;
    base.ring        = args.ring;
    QkPostKernelArgs q = base;
    q.in               = args.q_in;
    q.norm             = args.q_norm;
    q.out              = args.q_out;
    q.in_heads         = args.query_heads;
    if (args.q_in && args.q_out) {
        qk_post_kernel<<<dim3(args.tokens, args.query_heads), 128, 0, stream>>>(q);
    }
    QkPostKernelArgs k = base;
    k.in               = args.k_in;
    k.norm             = args.k_norm;
    k.cache            = args.k_cache;
    k.in_heads         = args.kv_heads;
    if (args.k_in && args.k_cache) {
        qk_post_kernel<<<dim3(args.tokens, args.kv_heads), 128, 0, stream>>>(k);
    }
    if (args.v_in && args.v_cache) {
        v_store_kernel<<<dim3(args.tokens, args.kv_heads), 128, 0, stream>>>(
            args.v_in, args.v_cache, args.sequences, args.positions, args.kv_heads, args.v_dim,
            args.v_head_stride, args.v_seq_stride, args.ring);
    }
}

void attention(const AttentionArgs& args, cudaStream_t stream) {
    if (args.rows <= 0) { return; }
    const int group = args.query_heads / args.kv_heads;
    const int threads = group * 32;
    attention_kernel<<<dim3(args.rows, args.kv_heads), threads, 0, stream>>>(args);
}

void router_topk(const bf16* x, const float* router, const float* bias, int tokens, int hidden,
                 int experts, int top_k, float scale, std::int32_t* ids, float* weights,
                 float* probabilities, cudaStream_t stream) {
    const int threads = 256;
    const std::size_t shared = sizeof(float) * 2 * std::size_t(experts);
    router_scores<<<dim3(experts, tokens), threads, 0, stream>>>(x, router, hidden, probabilities);
    router_topk_kernel<<<tokens, threads, shared, stream>>>(probabilities, bias, experts, top_k,
                                                           scale, ids, weights);
}

void route_group(const std::int32_t* ids, int pairs, int experts, std::int32_t* counts,
                 std::int32_t* starts, std::int32_t* sorted_pairs, cudaStream_t stream) {
    const int threads = 512;
    route_group_kernel<<<1, threads, sizeof(int) * std::size_t(experts), stream>>>(
        ids, pairs, experts, counts, starts, sorted_pairs);
}

void moe_gate_up(const bf16* x, int tokens, int hidden, int width, int top_k, float limit,
                 const void* const* gate_table, const void* const* up_table, std::int64_t row_bytes,
                 int experts, const std::int32_t* counts, const std::int32_t* starts,
                 const std::int32_t* sorted_pairs, float* middle, cudaStream_t stream,
                 const int* subset) {
    const std::size_t shared =
        std::size_t(kRowsPerBlock) * 2 * std::size_t(row_bytes) +
        std::size_t(hidden / 32) * 34 * sizeof(bf16);
    const int y_blocks = (width + kRowsPerBlock - 1) / kRowsPerBlock;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(moe_gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(shared + 16384));
        configured = true;
    }
    moe_gate_up_kernel<<<dim3(experts, y_blocks), 256, shared, stream>>>(
        x, tokens, hidden, width, top_k, limit, gate_table, up_table, row_bytes, experts, counts,
        starts, sorted_pairs, middle, subset);
}

void moe_down(const void* const* down_table, std::int64_t row_bytes, int experts, int hidden,
              int width, int top_k, const std::int32_t* counts, const std::int32_t* starts,
              const std::int32_t* sorted_pairs, const float* middle, const float* weights,
              float* out_fp32, cudaStream_t stream, const int* subset) {
    const std::size_t shared =
        std::size_t(kRowsPerBlock) * std::size_t(row_bytes) + std::size_t(width / 32) * 33 * sizeof(float);
    const int y_blocks = (hidden + kRowsPerBlock - 1) / kRowsPerBlock;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(moe_down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(shared + 16384));
        configured = true;
    }
    moe_down_kernel<<<dim3(experts, y_blocks), 256, shared, stream>>>(
        down_table, row_bytes, hidden, width, top_k, counts, starts, sorted_pairs, middle, weights,
        out_fp32, subset);
}

void sum_routes(const float* products, int tokens, int top_k, int hidden, bf16* out,
                cudaStream_t stream) {
    sum_routes_kernel<<<dim3((hidden + 255) / 256, tokens), 256, 0, stream>>>(
        products, top_k, hidden, out);
}

void f32_to_bf16(const float* in, bf16* out, std::int64_t n, cudaStream_t stream) {
    const int blocks = int(std::min<std::int64_t>((n + kThreads - 1) / kThreads, 65535));
    f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(in, out, n);
}

void linear_bf16(const bf16* x, const bf16* w, bf16* y, int tokens, int out_rows, int in_cols,
                 void* cublas_handle, cudaStream_t stream) {
    // cuBLAS may select a different reduction for GEMM vs GEMV. Verified columns
    // must have exactly the same rounding as single-token target steps.
    if (tokens > 1 && tokens <= 8) {
        for (int i = 0; i < tokens; ++i) {
            linear_bf16(x + i * in_cols, w, y + i * out_rows, 1, out_rows, in_cols,
                        cublas_handle, stream);
        }
        return;
    }
    auto* handle = static_cast<cublasHandle_t>(cublas_handle);
    if (handle != nullptr) {
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t status = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, out_rows, tokens, in_cols, &alpha, w, CUDA_R_16BF,
            in_cols, x, CUDA_R_16BF, in_cols, &beta, y, CUDA_R_16BF, out_rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status == CUBLAS_STATUS_SUCCESS) { return; }
    }
    const int y_blocks = (out_rows + 7) / 8;
    linear_fallback_kernel<<<dim3(y_blocks, tokens), 256, 0, stream>>>(x, w, y, tokens, out_rows,
                                                                       in_cols);
}

} // namespace ninfer::models::infix_v1::kernels
