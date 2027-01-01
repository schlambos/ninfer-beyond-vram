// src/kernels/cuda/exl3_rows.cuh - the rows kernels of exl3_kernels.cu: the trellis rows products on tensor cores for
// the EXL3 rates and the multi-rate PAIR1 kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_in_out.cuh"

#include "pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::exl3_kernels {
namespace {

__device__ __forceinline__ void rows_cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint32_t*) smem_ptr = __ldg((const uint32_t*) glob_ptr);
#endif
}

__device__ __forceinline__ void rows_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void rows_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Stage 4 consecutive single-band PAIR1 tiles (width W <= 32 uint32s, tile stride `stride` uint32s) into dst[4][32].
__device__ __forceinline__ void rows_issue_half_ca4(uint32_t (*dst)[32], const uint32_t* th, int W, int stride,
                                                    int lane) {
    if (lane < W) {
#pragma unroll
        for (int i = 0; i < 4; ++i) rows_cp_async_ca_4(&dst[i][lane], th + (size_t) i * (size_t) stride + lane);
    }
    rows_cp_async_commit();
}

struct RowsArgs {
    const unsigned long long* grp_ptr;
    const unsigned long long* grp_ptr_b = nullptr; // second matrix's blobs (up), when n_mat == 2
    const int32_t* grp_start;
    const int32_t* n_groups;
    ActRef x;            // [n_mat][cap][n_in] split: the entries' transformed inputs
    float* out;          // [n_mat][cap][n_out]: their inner products
    size_t mat_off;      // the first matrix in the blob
    size_t mat_stride;   // bytes from one matrix to the next
    long long cap;
    int n_mat, n_in, n_out;
    const int32_t* grp_idx = nullptr;      // null: groups 0..*n_groups-1; non-null: bucket indices
    const uint32_t* grp_mat_off = nullptr; // null: scalar mat_off; non-null: per-group byte offset
    int bucket_n = 0;                      // count of groups in grp_idx when grp_idx != nullptr
};

// d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    // m16n8k16 FP16 tensor-core MMA requires sm_80+; host entry refuses EXL3 below sm_80.
    // Trap rather than emit silent wrong numbers if ever reached on sm_75/Turing.
    __trap();
#endif
}

// One tile's A fragment from lane l's eight states.  mul1: lane l's eight steps are outputs l / 4 (steps 0..3) and
// l / 4 + 8 (steps 4..7) against inputs 2 (l % 4) + {0, 1, 8, 9}, the fragment's rows g, g + 8 and columns 2 t,
// 2 t + 1, 2 t + 8, 2 t + 9.  A weight is the mul1 codebook's fp16 value, two to an hfma2.  PAIR1: lane l's pairs
// 4 l .. 4 l + 3 are its odd steps 8 l + 1, + 3, + 5, + 7; pair 4 l + i decodes to inputs 2 (l % 4) + 8 (i % 2) and
// + 1 at output l / 4 + 8 (i / 2), so register r holds the pair's two weights at the same fragment slot.
template<int K2, int N = 0>
__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    if constexpr (N) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        constexpr int kPair[4] = {0, 2, 1, 3};   // the pair of A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = pair_bits_rot3(st[2 * kPair[r] + 1], p.mult, p.mask0, m1);
    } else {
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
        const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
        const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
        constexpr int kStep[4] = {0, 4, 2, 6};   // the first of the two steps in A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
            const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
            a[r] = *(const uint32_t*) &w;
        }
    }
}

// One warp, blocks [b0, b1) of 128 inputs of one band of 16 outputs, entries row0 .. row0 + nc - 1 (nc <= 8) of
// one expert: a block's tile words and activations are loaded first, then the tensor cores sum its hi and lo parts,
// and each block's hi and lo sums are scaled into running sums, added at the end.  Up to four entries (NARROW) share
// one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one
// for the lo parts, with the same sums in the same order, so an entry's result does not depend on the others.  A
// column past the entries reads the last entry's row and is never written.  The warp's sums go to
// part[entry][output].
template<int K2, int N, bool NARROW>
__device__ __forceinline__ void band_rows(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16],
                                          uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
    constexpr int W = tile_words<K2, N>();
    using LW = LaneWin<K2, N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    // the entry of B column gid, and of C columns 2 tig, 2 tig + 1
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (N > 0) {
        float* p_rl = &part[0][0];
        if (b0 < b1) {
            if constexpr (!NARROW) {
#pragma unroll
                for (int j = 0; j < 4; ++j) p_rl[j * 32 + lane] = 0.f;
            }
            auto issue_half = [&](int stage, int hidx) {
                const uint32_t* th = tiles + (size_t) (4 * hidx) * tile_stride<K2, N>();
                rows_issue_half_ca4(wsmem[stage], th, W, (int) tile_stride<K2, N>(), lane);
            };
            if (!preloaded) issue_half(0, 2 * b0);
#pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                auto do_half = [&](int half) {
                    const bool has_next = (half == 0) || (b + 1 < b1);
                    if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                    uint2 h[4], l[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                        if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                    }
                    if (has_next) rows_cp_async_wait<1>();
                    else rows_cp_async_wait<0>();
                    __syncwarp();
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t* cur = wsmem[half][i];
                        uint32_t w0[LW::NW], st[8], a[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = cur[lw.idx[j]];
                        lw.states(w0, st);
                        tile_frag<K2, N>(st, a);
                        mma16816(dh, a, h[i].x, h[i].y);
                        if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                    }
                    __syncwarp();
                };
                if constexpr (NARROW) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) do_half(half);
                } else {
#pragma unroll 1
                    for (int half = 0; half < 2; ++half) do_half(half);
                }
                const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = j & 1 ? s1 : s0;
                    rh[j] = fmaf(dh[j], sc, rh[j]);
                    if constexpr (!NARROW) p_rl[j * 32 + lane] = fmaf(dl[j], sc, p_rl[j * 32 + lane]);
                }
            }
        }
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (NARROW) run[j] = rh[j] + __shfl_xor_sync(0xffffffffu, rh[j], 2);
            else run[j] = rh[j] + (b0 < b1 ? p_rl[j * 32 + lane] : 0.f);
        }
        if constexpr (!NARROW) __syncwarp();
        if (NARROW && tig >= 2) return;
        if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
        if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
    } else {
        (void) wsmem;
        (void) preloaded;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * tile_stride<K2, N>();
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
            float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t w[8][LW::NW];
            uint2 h[8], l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(tb + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<K2, N>(st, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
            }
        }
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)   // NARROW: columns 4..7 (lanes with tig 2, 3) are the lo parts of columns 0..3
            run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        if (NARROW && tig >= 2) return;
        if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
        if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
    }
}

// Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input
// blocks, and their sums are added in warp order.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void band_entries(const uint32_t* __restrict__ tiles, const ActRef& x, size_t row0, int nc,
                                             int n_in, float* __restrict__ out, int n_out, int band,
                                             float (*part)[8][16], uint32_t (*wsmem)[2][4][32], bool preloaded,
                                             bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows<K2, N, true>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp],
                               N > 0 ? wsmem[warp] : nullptr, lane, preloaded);
    else
        band_rows<K2, N, false>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp],
                                N > 0 ? wsmem[warp] : nullptr, lane, preloaded);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

// The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores
// [OT/2][IT][2][tile], so a band is half of an output tile pair.
template<int K2, int N>
__host__ __device__ constexpr size_t band_words(int band, int kt_n) {
    constexpr int W = tile_words<K2, N>();
    return N ? (size_t) ((band / 2) * kt_n * 2 * W + (band % 2) * W) : (size_t) band * kt_n * W;
}

// Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over
// the groups past the grid's.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void exl3_rows_stage(const RowsArgs& a, unsigned bx, unsigned by,
                                                float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    constexpr int W = tile_words<K2, N>();
    const int bands = a.n_out / 16, m = bx / bands, band = bx % bands, kt_n = a.n_in / 16;
    const unsigned long long* gptr = (m && a.grp_ptr_b) ? a.grp_ptr_b : a.grp_ptr;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if constexpr (N > 0) {
        if ((int) by < ng && b0 < b1) {
            const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
            if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
                const uint32_t* t0 = (const uint32_t*) (gptr[g0]) +
                                     band_words<K2, N>(band, kt_n) + (size_t) (8 * b0) * tile_stride<K2, N>();
                rows_issue_half_ca4(wsmem[warp][0], t0, W, (int) tile_stride<K2, N>(), lane);
                preloaded = true;
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    else if ((int) by < ng) {
        const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
        const char* t0 = (const char*) (gptr[g0]) +
                         band_words<K2, N>(band, kt_n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * tile_stride<K2, N>() * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
#endif
    pdl_wait();
    for (int bi = by; bi < ng; bi += gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const uint32_t* tiles = (const uint32_t*) (gptr[g]) + band_words<K2, N>(band, kt_n);
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = bi + (int) gridDim.y < ng;
        for (int e = e0; e < e1; e += 8)
            band_entries<K2, N, NWARP>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                       band, part, wsmem, preloaded && (bi == (int) by) && (e == e0),
                                       e + 8 < e1 || more_groups);
    }
}

template<int K2, int N, int NWARP>
__global__ void __launch_bounds__(32 * NWARP, N > 0 ? (NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) : 1)
exl3_rows_kernel(RowsArgs a) {
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[N > 0 ? NWARP : 1][2][4][32];
    exl3_rows_stage<K2, N, NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem);
}


// Dedicated NARROW (nc <= 4) 2-band fused mul1 kernel: eliminates the NARROW=false register bloat
// (140 -> ~80 regs), reuses transformed activations 2x across two consecutive 16-row bands (32 rows/block),
// and preserves the exact FP32 accumulation order per row.
template<int K2, int NWARP, int MINBLK>
__global__ void __launch_bounds__(32 * NWARP, MINBLK)
exl3_rows_narrow_band2_kernel(RowsArgs a) {
    __shared__ float part[NWARP][2][4][16];
    const int bands2 = a.n_out / 32;
    const int m = (int) blockIdx.x / bands2;
    const int band0 = 2 * ((int) blockIdx.x % bands2);
    const unsigned long long* gptr = (m && a.grp_ptr_b) ? a.grp_ptr_b : a.grp_ptr;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    const int kt_n = a.n_in / 16;
    constexpr int W = tile_words<K2, 0>();
    using LW = LaneWin<K2, 0>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    pdl_launch_dependents();
    pdl_wait();
    for (int bi = (int) blockIdx.y; bi < ng; bi += (int) gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const int g_e0 = a.grp_start[g], g_e1 = a.grp_start[g + 1];
        const size_t bstride = (size_t) kt_n * W;
        const uint32_t* t0 = (const uint32_t*) (gptr[g]) + (size_t) band0 * bstride;
        const uint32_t* t1 = t0 + bstride;
        for (int e0 = g_e0; e0 < g_e1; e0 += 4) {
        const int nc = min(4, g_e1 - e0);
        const size_t xrow = (size_t) (e0 + min(eb, nc - 1)) * a.n_in;
        const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? xm.lo : xm.hi) + xrow) + tig;
        const float* __restrict__ inv0 = xm.inv + (size_t) (e0 + min(ec0, nc - 1)) * nb;
        const float* __restrict__ inv1 = xm.inv + (size_t) (e0 + min(ec1, nc - 1)) * nb;
        float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const uint32_t* __restrict__ tb0 = t0 + (size_t) (8 * b) * W;
            const uint32_t* __restrict__ tb1 = t1 + (size_t) (8 * b) * W;
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
            float dh0[4] = {0.f, 0.f, 0.f, 0.f}, dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 h = __ldg(xh + 32 * b + 4 * i);
                uint32_t w0[LW::NW], w1[LW::NW], st[8], af[4];
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(tb0 + i * W + lw.idx[j]);
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w1[j] = __ldg(tb1 + i * W + lw.idx[j]);
                lw.states(w0, st);
                tile_frag<K2, 0>(st, af);
                mma16816(dh0, af, h.x, h.y);
                lw.states(w1, st);
                tile_frag<K2, 0>(st, af);
                mma16816(dh1, af, h.x, h.y);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = (j & 1) ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                rh1[j] = fmaf(dh1[j], sc, rh1[j]);
            }
        }
        float r0[4], r1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
            r1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
        }
        if (tig < 2) {
            if (ec0 < nc) {
                part[warp][0][ec0][gid] = r0[0]; part[warp][0][ec0][gid + 8] = r0[2];
                part[warp][1][ec0][gid] = r1[0]; part[warp][1][ec0][gid + 8] = r1[2];
            }
            if (ec1 < nc) {
                part[warp][0][ec1][gid] = r0[1]; part[warp][0][ec1][gid + 8] = r0[3];
                part[warp][1][ec1][gid] = r1[1]; part[warp][1][ec1][gid + 8] = r1[3];
            }
        }
        __syncthreads();
        if (threadIdx.x < 32 * nc) {
            const int c = threadIdx.x >> 5, b2 = (threadIdx.x >> 4) & 1, o = threadIdx.x & 15;
            float v = part[0][b2][c][o];
#pragma unroll
            for (int ww = 1; ww < NWARP; ++ww) v += part[ww][b2][c][o];
            om[(size_t) (e0 + c) * a.n_out + 16 * (band0 + b2) + o] = v;
        }
        if (e0 + 4 < g_e1 || bi + (int) gridDim.y < ng) __syncthreads();
        }
    }
}

}  // namespace
}  // namespace ninfer::ops::exl3_kernels
