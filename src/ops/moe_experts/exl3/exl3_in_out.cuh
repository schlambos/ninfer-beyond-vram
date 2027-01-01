// src/kernels/cuda/exl3_in_out.cuh - the activation kernels of exl3_kernels.cu: the copies, the grouped expert input,
// middle and output stages with their kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_common.cuh"
#include "ops/common/fixed_point.cuh"

#include "pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::exl3_kernels {
namespace {

__global__ void exl3_copy_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}

__global__ void exl3_copy_f4_kernel(const float4* __restrict__ x, float4* __restrict__ y, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) y[i] = x[i];
}

// The group whose entries [grp_start[g], grp_start[g + 1]) hold e, or -1.
__device__ __forceinline__ int group_of(const int32_t* __restrict__ grp_start, int ng, int e) {
    if (ng <= 0 || e < grp_start[0] || e >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// An activation as the tensor cores read it: per 128-value block a power-of-two scale s (the block's largest
// magnitude to [2^13, 2^14)), and v s = hi + lo as two fp16 values, so hi + lo carries about 22 bits of v.  Each
// 16-value tile is stored in mma B-fragment order: position 4 t + j holds input 2 t + {0, 1, 8, 9}[j].
struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;   // 1 / s per block
};

__device__ __forceinline__ int frag_pos(int i) {   // the stored position of input i of a block
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Over a block of 128 threads: thread i's value v of block `blk` of row `row` (n values a row) into the split form.
__device__ __forceinline__ void split128(float v, float* smax, const ActRef& a, size_t row, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    // amax = f 2^ex, f in [0.5, 1); the scales are powers of two built from the exponent bits.  A block below 2^-100
    // (zero, subnormal, or too small for 2^(14 - ex) to be finite) is stored as exact zeros.
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
    const float x = v * s;
    const __half h = __float2half_rn(x);
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos(tx);
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(x - __half2float(h));
    if (tx == 0) a.inv[row * (size_t) (n / kHad) + blk] = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
}

// x[m][e] = H (suh_m * x[tok[e]]) for the gate (m = 0) and the up (m = 1) matrix of entry e\x27s expert, split.
// Grid (2 n_embd / 128, cap), 128 threads. Each matrix is its own expert blob [codes | suh | svh].
__device__ __forceinline__ void exl3_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                              const unsigned long long* __restrict__ grp_gate,
                                              const unsigned long long* __restrict__ grp_up,
                                              const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups,
                                              const int32_t* __restrict__ ent_tok,
                                              const __nv_bfloat16* __restrict__ x, ActRef xa,
                                              size_t gate_vec, size_t up_vec, int n_embd, int n_ff, long long cap) {
    pdl_launch_dependents();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int nb = n_embd / kHad, m = bx / nb, b = bx % nb, i = b * kHad + tx;
    const unsigned long long base = m ? grp_up[g] : grp_gate[g];
    const __half* suh = (const __half*) (base + (m ? up_vec : gate_vec));
    const float v = fwht128(__bfloat162float(x[(size_t) ent_tok[e] * n_embd + i]) * __half2float(suh[i]), sm, tx);
    split128(v, smax, xa, (size_t) m * cap + e, n_embd, b, tx);
}

__global__ void __launch_bounds__(kHad) exl3_in_kernel(const unsigned long long* __restrict__ grp_gate,
                                                       const unsigned long long* __restrict__ grp_up,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const __nv_bfloat16* __restrict__ x, ActRef xa,
                                                       size_t gate_vec, size_t up_vec, int n_embd, int n_ff, long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_gate, grp_up, grp_start, n_groups, ent_tok, x,
                  xa, gate_vec, up_vec, n_embd, n_ff, cap);
}

// h[e] = H (suh_d * silu(g) * u), split,  g = H (gate inner) * svh_g,  u = H (up inner) * svh_u.
// Grid (n_ff / 128, cap).  When swiglu_limit > 0: g capped at limit, u clamped to [-limit, limit].
__device__ __forceinline__ void exl3_mid_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const unsigned long long* __restrict__ grp_gate,
                                               const unsigned long long* __restrict__ grp_up,
                                               const unsigned long long* __restrict__ grp_down,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                               ActRef ha, size_t gate_vec, size_t up_vec, size_t down_vec,
                                               int n_embd, int n_ff, long long cap, float swiglu_limit) {
    pdl_launch_dependents();
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    const __half* gv_vec = (const __half*) (grp_gate[g] + gate_vec);
    const __half* uv_vec = (const __half*) (grp_up[g] + up_vec);
    const __half* dv_vec = (const __half*) (grp_down[g] + down_vec);
    float gv = fwht128(gu[(size_t) e * n_ff + i], sm, tx) * __half2float(gv_vec[n_embd + i]);
    float uv = fwht128(gu[((size_t) cap + e) * n_ff + i], sm, tx) * __half2float(uv_vec[n_embd + i]);
    if (swiglu_limit > 0.f) {
        gv = fminf(gv, swiglu_limit);
        uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
    }
    const float h = (gv / (1.f + expf(-gv))) * uv;
    split128(fwht128(h * __half2float(dv_vec[i]), sm, tx), smax, ha, (size_t) e, n_ff, bx, tx);
}

__global__ void __launch_bounds__(kHad) exl3_mid_kernel(const unsigned long long* __restrict__ grp_gate,
                                                        const unsigned long long* __restrict__ grp_up,
                                                        const unsigned long long* __restrict__ grp_down,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                                        ActRef ha, size_t gate_vec, size_t up_vec, size_t down_vec,
                                                        int n_embd, int n_ff, long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_gate, grp_up, grp_down, grp_start, n_groups, gu,
                   ha, gate_vec, up_vec, down_vec, n_embd, n_ff, cap, swiglu_limit);
}

// out[dst[e]] = H (down inner) * svh_d.  Grid (n_embd / 128, cap).
__device__ __forceinline__ void exl3_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                               const unsigned long long* __restrict__ grp_down,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                               float* __restrict__ out, size_t down_vec, int n_embd, int n_ff) {
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    const __half* svh = (const __half*) (grp_down[g] + down_vec) + n_ff;
    out[(size_t) ent_dst[e] * n_embd + i] = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(svh[i]);
}

__global__ void __launch_bounds__(kHad) exl3_out_kernel(const unsigned long long* __restrict__ grp_down,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                                        float* __restrict__ out, size_t down_vec, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_down, grp_start, n_groups, ent_dst, dn, out,
                   down_vec, n_embd, n_ff);
}

// Fused weighted 2^-32 fixed-point accumulation directly into stage.fixed[tok][hidden],
// bit-identical to expert_sum_kernel, eliminating rows_out global memory traffic and launch_expert_sum.
__global__ void __launch_bounds__(kHad) exl3_out_fixed_kernel(
    const unsigned long long* __restrict__ grp_down, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ ent_tok, const float* __restrict__ weights,
    const float* __restrict__ dn, unsigned long long* __restrict__ fixed_out,
    size_t down_vec, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    pdl_wait();
    const int e = blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = blockIdx.x * kHad + threadIdx.x;
    const __half* svh = (const __half*) (grp_down[g] + down_vec) + n_ff;
    const float val = fwht128(dn[(size_t) e * n_embd + i], sm, threadIdx.x) * __half2float(svh[i]);
    const float w   = weights[ent_dst[e]];
    const long long fp = ninfer::ops::fixed_product(val, w);
    atomicAdd(&fixed_out[(size_t) ent_tok[e] * n_embd + i], static_cast<unsigned long long>(fp));
}

}  // namespace
}  // namespace ninfer::ops::exl3_kernels
