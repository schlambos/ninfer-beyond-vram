#pragma once

// Ampere (sm_86) fused & VRAM-streaming GGUF MoE kernels for Hy4.1-Flash decode/verify (T=1..8),
// plus bit-exact warp-coalesced Q8_0 -> BF16 slice dequantization.
//
// Reuse / attribution:
//   - Q4_K/Q6_K exact decoders, dot4/__dp4a math, and cp.async SMEM ring adapted from in-tree
//     ggml_bridge_vec.cuh (moe_decode_up_kernel, moe_shares_kernel, Apache-2.0).
//   - Q8_1 quantization uses in-tree ops::gguf::quantize_q8_1_value<true> (q8_1_value.cuh).
//   - Clamped SwiGLU uses in-tree ops::portable_silu (ops/common/silu.h) + BF16 rounding matching
//     hy4_flash/kernels.cu clamped_swiglu_q8_1_kernel bit-for-bit.
//   - VRAM ld.acquire.gpu + __nanosleep(10) work-stealing loop adapted from mirage-project/mirage@mpk
//     (12b0502caf, Apache-2.0).
//   - Evict-first streaming loads (__ldcs / ld.global.cs) for uncached experts adapted from
//     turboderp-org/exllamav3 (a7c9ade294, MIT) & schlambos/ninfer-nemochonk-3090 (0c731e004).

#include "core/device_poll.cuh"
#include "core/streaming_expert_sync.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::gguf::detail::vec {

// Streaming-aware 16-byte / 4-byte loads to protect RTX 3090's 6 MiB L2 on uncached experts.
template <bool Stream>
__device__ __forceinline__ uint4 hy4_load_u4(const uint4* p) {
    if constexpr (Stream) { return __ldcs(p); }
    return *p;
}

template <bool Stream>
__device__ __forceinline__ std::uint32_t hy4_load_u32(const std::uint32_t* p) {
    if constexpr (Stream) { return __ldcs(p); }
    return *p;
}

// Q4_K decode with optional evict-first (__ldcs) streaming loads, matching Decoder<Q4_K> bit-for-bit.
template <bool Stream>
__device__ __forceinline__ void hy4_decode_q4_k(const std::uint8_t* b, int u, Slice& s) {
    const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
    int sc, m;
    scale_min_k4(b + 4, u, sc, m);
    s.f[0]          = dm.x * float(sc);
    s.f[1]          = dm.y * float(m);
    const uint4* qs = reinterpret_cast<const uint4*>(b + 16 + 32 * (u / 2));
    const uint4 a0  = hy4_load_u4<Stream>(qs);
    const uint4 a1  = hy4_load_u4<Stream>(qs + 1);
    const int shift = 4 * (u & 1);
    const std::uint32_t v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { s.w[i] = int((v[i] >> shift) & 0x0F0F0F0Fu); }
}

template <bool Stream>
__device__ __forceinline__ std::uint32_t hy4_u32_a2(const std::uint8_t* p) {
    if constexpr (Stream) {
        const auto* h = reinterpret_cast<const std::uint16_t*>(p);
        return std::uint32_t(__ldcs(h)) | (std::uint32_t(__ldcs(h + 1)) << 16);
    }
    return u32_a2(p);
}

// Q6_K decode with optional evict-first streaming loads, matching Decoder<Q6_K> bit-for-bit.
template <bool Stream>
__device__ __forceinline__ void hy4_decode_q6_k(const std::uint8_t* b, int u, Slice& s) {
    const int h            = u / 4;
    const int q            = u % 4;
    const float d          = half_at(b + 208);
    const auto* sc         = reinterpret_cast<const std::int8_t*>(b + 192 + 8 * h);
    s.f[0]                 = d * float(sc[2 * q]);
    s.f[1]                 = d * float(sc[2 * q + 1]);
    const std::uint8_t* ql = b + 64 * h + 32 * (q & 1);
    const std::uint8_t* qh = b + 128 + 32 * h;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t vl = hy4_u32_a2<Stream>(ql + 4 * i);
        const std::uint32_t vh = hy4_u32_a2<Stream>(qh + 4 * i);
        const std::uint32_t v  = ((vl >> (4 * (q >> 1))) & 0x0F0F0F0Fu) |
                                (((vh >> (2 * q)) << 4) & 0x30303030u);
        s.w[i] = int(v ^ 0xE0E0E0E0u ^ ((v & 0x20202020u) * 6u));
    }
}

struct Hy4StreamGuArgs {
    const void* const* gu_tables;          // [E] pointers to Q4_K [2*width, lat]
    std::int64_t row_bytes;                // 864 for Q4_K lat=1536
    int width;                             // 1536 (must be multiple of 32)
    int lat;                               // 1536 (must be multiple of 32)
    int top_k;                             // 16
    int pairs;                             // T * top_k (<= 128)
    float swiglu_limit;                    // 10.0F
    const std::int32_t* ids;               // [pairs] (cached_ids or missing_ids, -1 for inactive)
    const std::int32_t* expert_list;       // [1 + M]: expert_list[0] = M, expert_list[1..M] = e
    const std::int8_t* x_qs;               // [T][lat] Q8_1 activations
    const half2* x_ds;                     // [T][lat/32] Q8_1 scales+sums
    const float* x_guard;                  // optional [T] guard scale (or nullptr)
    std::int8_t* out_qs;                   // [pairs][width] output Q8_1 middle qs
    half2* out_ds;                         // [pairs][width/32] output Q8_1 middle ds
    float* out_fp32;                       // optional [pairs][2*width] FP32 [gate; up] for Q4->STQ
    // Streaming sync (null for cached straight-through pass):
    ninfer::streaming::StreamLayerCtrl* ctrl;
    const std::uint32_t* d_sequence;       // device monotonic epoch counter
};

// 82-CTA persistent fused Q4_K gate_up + clamped_swiglu_q8_1 kernel.
// Each work-tile computes 32 contiguous output rows (1 complete Q8_1 block!) for one expert `e`,
// across all routed pairs of `e` (C=1,2,4 columns at a time), fusing gate+up x_q8 reuse,
// exact clamped SwiGLU + BF16 rounding, and warp-level Q8_1 quantization straight to out_qs/out_ds.
// Zero FP32 d_moe_gu_out global round-trip, zero separate clamped_swiglu_q8_1 launch!
template <int T, bool Streaming, bool OutFp32 = false>
__launch_bounds__(128, 4) __global__ void hy4_moe_gu_clamped_q8_kernel(Hy4StreamGuArgs p) {
    ninfer::pdl::arch_enter();
    constexpr int kWarps = 4; // 128 threads/CTA -> 8 rows/warp = 32 rows/tile (= 1 Q8_1 group)
    constexpr int kRowsPerWarp = 8;
    constexpr int kChunkMax    = (T == 1) ? 1 : ((T <= 2) ? 2 : 4);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int M = p.expert_list[0];
    if (M <= 0) { return; }
    const int num_tiles = p.width >> 5; // 1536 / 32 = 48 tiles per expert

    __shared__ std::uint32_t s_seq;
    __shared__ int s_e;
    __shared__ int s_tile;
    __shared__ int s_done;
    __shared__ int s_pairs[8];
    __shared__ int s_tokens[8];
    __shared__ int s_n;
    __shared__ float s_mid[4][32]; // 512 B SMEM for 32-element Q8_1 group across up to 4 pairs

    if constexpr (Streaming) {
        if (tid == 0) {
            const std::uint32_t seq = *p.d_sequence;
            s_seq = seq;
            while (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_tables_ready) != seq) {
                if (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_layer_abort) == seq) {
                    s_done = 1;
                    break;
                }
                ninfer::core::device_poll_pause(10);
            }
            if (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_layer_abort) == seq) {
                s_done = 1;
            } else {
                s_done = 0;
            }
        }
        __syncthreads();
        if (s_done) { return; }
    }

    const int slices = p.lat >> 5; // 48
    const int full   = slices >> 5; // 1
    const int rem    = slices & 31; // 16
    constexpr int kPerBlock = 8; // Q4_K: 256 / 32
    constexpr int kBlockBytes = 144;
    const std::int64_t lane_off = std::int64_t(lane / kPerBlock) * kBlockBytes;
    const int sub = lane % kPerBlock;

    // Straight-through static assignment for cached pass; dynamic VRAM work-stealing for streaming.
    const int total_units = M * num_tiles;
    int static_unit = int(blockIdx.x);

    for (;;) {
        if constexpr (Streaming) {
            if (tid == 0) {
                const std::uint32_t seq = s_seq;
                int chosen_e = -1, chosen_t = -1, unfinished = 0;
                // Rotate start index by blockIdx.x to spread atomic cursor traffic across experts.
                const int start = int(blockIdx.x) % M;
                for (int step = 0; step < M; ++step) {
                    const int e = p.expert_list[1 + ((start + step) % M)];
                    const std::uint32_t cur =
                        ninfer::streaming::ld_relaxed_gpu_u32(&p.ctrl->d_gu_tile_cursor[e]);
                    if (cur >= unsigned(num_tiles)) { continue; }
                    unfinished = 1;
                    if (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_gu_ready[e]) == seq) {
                        const std::uint32_t t = atomicAdd(&p.ctrl->d_gu_tile_cursor[e], 1u);
                        if (t < unsigned(num_tiles)) {
                            chosen_e = e;
                            chosen_t = int(t);
                            break;
                        }
                    }
                }
                if (chosen_e < 0 && unfinished) {
                    if (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_layer_abort) == seq) {
                        unfinished = 0;
                    } else {
                        ninfer::core::device_poll_pause(10);
                    }
                }
                s_e    = chosen_e;
                s_tile = chosen_t;
                s_done = (chosen_e < 0 && !unfinished) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) { return; }
            if (s_e < 0) { continue; }
        } else {
            if (static_unit >= total_units) { return; }
            if (tid == 0) {
                s_e    = p.expert_list[1 + (static_unit / num_tiles)];
                s_tile = static_unit % num_tiles;
            }
            static_unit += int(gridDim.x);
            __syncthreads();
        }

        const int expert   = s_e;
        const int row_base = s_tile * 32;

        // Collect all pairs routed to `expert` (pairs <= 128 -> single 1-warp scan, max 8 pairs!).
        if (tid < 32) {
            int count = 0;
            for (int base = 0; base < p.pairs; base += 32) {
                const int idx    = base + lane;
                const bool match = (idx < p.pairs) && (p.ids[idx] == expert);
                const unsigned m = __ballot_sync(0xFFFFFFFFu, match);
                if (match) {
                    const int pos = count + __popc(m & ((1u << lane) - 1u));
                    if (pos < 8) {
                        s_pairs[pos]  = idx;
                        s_tokens[pos] = idx / p.top_k;
                    }
                }
                count += __popc(m);
            }
            if (lane == 0) { s_n = count; }
        }
        __syncthreads();

        const int n = s_n;
        if (n <= 0) { continue; }

        const auto* base_ptr = static_cast<const std::uint8_t*>(p.gu_tables[expert]);
        const int w_row0     = row_base + warp * kRowsPerWarp;

        // Process pairs in chunks of C (1, 2, or 4) reusing decoded Q4_K weights across C tokens.
        for (int c0 = 0; c0 < n; c0 += kChunkMax) {
            const int m = min(kChunkMax, n - c0);

            auto run_chunk = [&]<int C>() {
                // Two sub-passes of R=4 rows per warp -> 8 rows/warp (32 rows/CTA).
                // Each pass processes gate[r] and up[width + r] sharing every x_q8 load!
#pragma unroll
                for (int subp = 0; subp < 2; ++subp) {
                    constexpr int R = 4;
                    const int r0 = w_row0 + subp * R;
                    const std::uint8_t* gp[R];
                    const std::uint8_t* up[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        gp[r] = base_ptr + std::int64_t(r0 + r) * p.row_bytes;
                        up[r] = base_ptr + std::int64_t(p.width + r0 + r) * p.row_bytes;
                    }
                    float acc_g[R][C];
                    float acc_u[R][C];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int j = 0; j < C; ++j) { acc_g[r][j] = acc_u[r][j] = 0.0f; }
                    }

                    auto load_act = [&](int j, int sl, int (&a)[8]) -> float2 {
                        const int tok = s_tokens[c0 + min(j, m - 1)];
                        const auto* v =
                            reinterpret_cast<const int4*>(p.x_qs + std::int64_t(tok) * p.lat + 32 * sl);
                        const int4 v0 = v[0], v1 = v[1];
                        a[0] = v0.x; a[1] = v0.y; a[2] = v0.z; a[3] = v0.w;
                        a[4] = v1.x; a[5] = v1.y; a[6] = v1.z; a[7] = v1.w;
                        return __half22float2(p.x_ds[std::int64_t(tok) * slices + sl]);
                    };

                    // Full 32-slice iterations (for lat=1536, full=1 -> slices 0..31).
                    for (int it = 0; it < full; ++it) {
                        int a[C][8];
                        float2 f[C];
#pragma unroll
                        for (int j = 0; j < C; ++j) { f[j] = load_act(j, lane + 32 * it, a[j]); }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const std::int64_t off =
                                lane_off + std::int64_t(32 / kPerBlock) * it * kBlockBytes;
                            Slice sg, su;
                            hy4_decode_q4_k<Streaming>(gp[r] + off, sub, sg);
                            hy4_decode_q4_k<Streaming>(up[r] + off, sub, su);
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                acc_g[r][j] += Decoder<GGML_TYPE_Q4_K>::dot(sg, a[j], f[j].x, f[j].y);
                                acc_u[r][j] += Decoder<GGML_TYPE_Q4_K>::dot(su, a[j], f[j].x, f[j].y);
                            }
                        }
                    }

                    // Remainder slices (for lat=1536, rem=16 -> R*rem = 64 items = 2 full 32-lane rounds).
                    const int items = R * rem;
                    for (int round = 0; 32 * round < items; ++round) {
                        const int item = lane + 32 * round;
                        float tg[C], tu[C];
#pragma unroll
                        for (int j = 0; j < C; ++j) { tg[j] = tu[j] = 0.0f; }
                        if (item < items) {
                            const int sl = 32 * full + (item % rem);
                            const int rr = item / rem;
                            const std::int64_t off =
                                std::int64_t(sl / kPerBlock) * kBlockBytes;
                            Slice sg, su;
                            hy4_decode_q4_k<Streaming>(gp[rr] + off, sl % kPerBlock, sg);
                            hy4_decode_q4_k<Streaming>(up[rr] + off, sl % kPerBlock, su);
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                int a[8];
                                const float2 f = load_act(j, sl, a);
                                tg[j] = Decoder<GGML_TYPE_Q4_K>::dot(sg, a, f.x, f.y);
                                tu[j] = Decoder<GGML_TYPE_Q4_K>::dot(su, a, f.x, f.y);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int wanted = r * rem + lane;
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                const float vg = __shfl_sync(0xFFFFFFFFu, tg[j], wanted & 31);
                                const float vu = __shfl_sync(0xFFFFFFFFu, tu[j], wanted & 31);
                                if (lane < rem && (wanted >> 5) == round) {
                                    acc_g[r][j] += vg;
                                    acc_u[r][j] += vu;
                                }
                            }
                        }
                    }

                    // Warp butterfly reduction + exact Hy4.1 clamped SwiGLU -> SMEM s_mid[j][0..31].
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int j = 0; j < C; ++j) {
                            float vg = acc_g[r][j];
                            float vu = acc_u[r][j];
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                vg += __shfl_xor_sync(0xFFFFFFFFu, vg, off);
                                vu += __shfl_xor_sync(0xFFFFFFFFu, vu, off);
                            }
                            if (lane == 0 && j < m) {
                                const float sc =
                                    p.x_guard != nullptr ? p.x_guard[s_tokens[c0 + j]] : 1.0f;
                                const int local_r = warp * kRowsPerWarp + subp * R + r;
                                if constexpr (OutFp32) {
                                    float* dst = p.out_fp32 +
                                                 std::int64_t(s_pairs[c0 + j]) * (2 * p.width);
                                    dst[row_base + local_r]           = vg * sc;
                                    dst[p.width + row_base + local_r] = vu * sc;
                                } else {
                                    const float g = fminf(vg * sc, p.swiglu_limit);
                                    const float u =
                                        fminf(fmaxf(vu * sc, -p.swiglu_limit), p.swiglu_limit);
                                    s_mid[j][local_r] = __bfloat162float(
                                        __float2bfloat16(ops::portable_silu(g) * u));
                                }
                            }
                        }
                    }
                }
                if constexpr (!OutFp32) {
                    __syncthreads();
                    // Quantize all `m` pairs' 32-element Q8_1 blocks in parallel across the 4 warps!
                    if (warp < m) {
                        const float v = s_mid[warp][lane];
                        ops::gguf::quantize_q8_1_value<true>(v, row_base + lane, s_pairs[c0 + warp],
                                                             p.out_qs, p.out_ds, p.width, false);
                    }
                    __syncthreads();
                }
            };

            if constexpr (kChunkMax == 1) {
                run_chunk.template operator()<1>();
            } else if (m == 1) {
                run_chunk.template operator()<1>();
            } else if (m == 2 || kChunkMax == 2) {
                run_chunk.template operator()<2>();
            } else {
                run_chunk.template operator()<4>();
            }
        }
    }
}

struct Hy4StreamDownArgs {
    const void* const* dn_tables;          // [E] pointers to Q4_K or Q6_K [lat, width]
    std::int64_t row_bytes;                // 864 (Q4_K) or 1260 (Q6_K)
    int lat;                               // 1536 (rows, multiple of 16)
    int width;                             // 1536 (k, multiple of 32)
    int top_k;                             // 16
    int pairs;                             // T * top_k (<= 128)
    const std::int32_t* ids;               // [pairs]
    const std::int32_t* expert_list;       // [1 + M]
    const float* weights;                  // [pairs] router weights
    const std::int8_t* mid_qs;             // [pairs][width] Q8_1 middles
    const half2* mid_ds;                   // [pairs][width/32] Q8_1 scales+sums
    unsigned long long* fixed_sums;        // [T][lat] 2^-32 fixed-point accumulator
    // Streaming sync + retirement (null for cached pass):
    ninfer::streaming::StreamLayerCtrl* ctrl;
    ninfer::streaming::StreamHostRetire* retire;
    const std::uint32_t* d_sequence;
    int layer_idx;
};

// 82-CTA persistent multi-column batched Q4_K / Q6_K down streaming kernel.
// Fixes device_profiles.json Q6_K "one" fallback reloading weights per token for T=2..8!
// Each tile computes 16 output rows (4 warps x 4 rows/warp; 1536/16 = 96 tiles/expert),
// reusing each decoded Q4_K/Q6_K row across C=1,2,4 tokens sharing expert `e`.
// Last tile of streaming pass posts single 4B h_retired_epoch[layer_idx] = seq.
template <ggml_type type, int T, bool Streaming>
__launch_bounds__(128, 4) __global__ void hy4_moe_down_streaming_kernel(Hy4StreamDownArgs p) {
    ninfer::pdl::arch_enter();
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K);
    constexpr int kWarps       = 4;
    constexpr int R            = 4; // 16 rows per CTA tile -> 96 tiles/expert
    constexpr int kChunkMax    = (T == 1) ? 1 : ((T <= 2) ? 2 : 4);
    constexpr int kPerBlock    = 8; // 256 / 32
    constexpr int kBlockBytes  = (type == GGML_TYPE_Q4_K) ? 144 : 210;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int M = p.expert_list[0];
    if (M <= 0) {
        if constexpr (Streaming) {
            if (blockIdx.x == 0 && tid == 0 && p.retire != nullptr) {
                ninfer::streaming::st_release_sys_u32(&p.retire->h_retired_epoch[p.layer_idx],
                                                      *p.d_sequence);
            }
        }
        return;
    }

    const int num_tiles   = (p.lat + (kWarps * R) - 1) / (kWarps * R); // 96
    const std::uint32_t total_tiles = std::uint32_t(M * num_tiles);

    __shared__ std::uint32_t s_seq;
    __shared__ int s_e;
    __shared__ int s_tile;
    __shared__ int s_done;
    __shared__ int s_pairs[8];
    __shared__ int s_tokens[8];
    __shared__ float s_w[8];
    __shared__ int s_n;

    if constexpr (Streaming) {
        if (tid == 0) {
            s_seq  = *p.d_sequence;
            s_done = (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_layer_abort) == s_seq) ? 1 : 0;
        }
        __syncthreads();
        if (s_done) {
            if (blockIdx.x == 0 && tid == 0 && p.retire != nullptr) {
                ninfer::streaming::st_release_sys_u32(&p.retire->h_retired_epoch[p.layer_idx],
                                                      s_seq);
            }
            return;
        }
    }

    const int slices = p.width >> 5; // 48
    const int full   = slices >> 5;  // 1
    const int rem    = slices & 31;  // 16
    const std::int64_t lane_off = std::int64_t(lane / kPerBlock) * kBlockBytes;
    const int sub = lane % kPerBlock;

    int static_unit = int(blockIdx.x);
    for (;;) {
        if constexpr (Streaming) {
            if (tid == 0) {
                const std::uint32_t seq = s_seq;
                int chosen_e = -1, chosen_t = -1, unfinished = 0;
                const int start = int(blockIdx.x) % M;
                for (int step = 0; step < M; ++step) {
                    const int e = p.expert_list[1 + ((start + step) % M)];
                    const std::uint32_t cur =
                        ninfer::streaming::ld_relaxed_gpu_u32(&p.ctrl->d_dn_tile_cursor[e]);
                    if (cur >= unsigned(num_tiles)) { continue; }
                    unfinished = 1;
                    if (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_dn_ready[e]) == seq) {
                        const std::uint32_t t = atomicAdd(&p.ctrl->d_dn_tile_cursor[e], 1u);
                        if (t < unsigned(num_tiles)) {
                            chosen_e = e;
                            chosen_t = int(t);
                            break;
                        }
                    }
                }
                if (chosen_e < 0 && unfinished) {
                    if (ninfer::streaming::ld_acquire_gpu_u32(&p.ctrl->d_layer_abort) == seq) {
                        if (blockIdx.x == 0 && p.retire != nullptr) {
                            ninfer::streaming::st_release_sys_u32(
                                &p.retire->h_retired_epoch[p.layer_idx], seq);
                        }
                        unfinished = 0;
                    } else {
                        ninfer::core::device_poll_pause(10);
                    }
                }
                s_e    = chosen_e;
                s_tile = chosen_t;
                s_done = (chosen_e < 0 && !unfinished) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) { return; }
            if (s_e < 0) { continue; }
        } else {
            if (static_unit >= int(total_tiles)) { return; }
            if (tid == 0) {
                s_e    = p.expert_list[1 + (static_unit / num_tiles)];
                s_tile = static_unit % num_tiles;
            }
            static_unit += int(gridDim.x);
            __syncthreads();
        }

        const int expert   = s_e;
        const int row_base = s_tile * (kWarps * R);

        if (tid < 32) {
            int count = 0;
            for (int base = 0; base < p.pairs; base += 32) {
                const int idx    = base + lane;
                const bool match = (idx < p.pairs) && (p.ids[idx] == expert);
                const unsigned m = __ballot_sync(0xFFFFFFFFu, match);
                if (match) {
                    const int pos = count + __popc(m & ((1u << lane) - 1u));
                    if (pos < 8) {
                        s_pairs[pos]  = idx;
                        s_tokens[pos] = idx / p.top_k;
                        s_w[pos]      = p.weights[idx];
                    }
                }
                count += __popc(m);
            }
            if (lane == 0) { s_n = count; }
        }
        __syncthreads();

        const int n = s_n;
        if (n > 0) {
            const auto* base_ptr = static_cast<const std::uint8_t*>(p.dn_tables[expert]);
            const int r0         = row_base + warp * R;
            const std::uint8_t* rp[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                rp[r] = base_ptr + std::int64_t(min(r0 + r, p.lat - 1)) * p.row_bytes;
            }

            auto decode_blk = [&](const std::uint8_t* blk, int u, Slice& sl) {
                if constexpr (type == GGML_TYPE_Q4_K) {
                    hy4_decode_q4_k<Streaming>(blk, u, sl);
                } else {
                    hy4_decode_q6_k<Streaming>(blk, u, sl);
                }
            };

            for (int c0 = 0; c0 < n; c0 += kChunkMax) {
                const int m = min(kChunkMax, n - c0);
                auto run_chunk = [&]<int C>() {
                    float acc[R][C];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int j = 0; j < C; ++j) { acc[r][j] = 0.0f; }
                    }
                    auto load_mid = [&](int j, int sl, int (&a)[8]) -> float2 {
                        const int pr  = s_pairs[c0 + min(j, m - 1)];
                        const auto* v = reinterpret_cast<const int4*>(
                            p.mid_qs + std::int64_t(pr) * p.width + 32 * sl);
                        const int4 v0 = v[0], v1 = v[1];
                        a[0] = v0.x; a[1] = v0.y; a[2] = v0.z; a[3] = v0.w;
                        a[4] = v1.x; a[5] = v1.y; a[6] = v1.z; a[7] = v1.w;
                        return __half22float2(p.mid_ds[std::int64_t(pr) * slices + sl]);
                    };

                    for (int it = 0; it < full; ++it) {
                        int a[C][8];
                        float2 f[C];
#pragma unroll
                        for (int j = 0; j < C; ++j) { f[j] = load_mid(j, lane + 32 * it, a[j]); }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            Slice sl;
                            decode_blk(rp[r] + lane_off +
                                           std::int64_t(32 / kPerBlock) * it * kBlockBytes,
                                       sub, sl);
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                acc[r][j] += Decoder<type>::dot(sl, a[j], f[j].x, f[j].y);
                            }
                        }
                    }

                    const int items = R * rem;
                    for (int round = 0; 32 * round < items; ++round) {
                        const int item = lane + 32 * round;
                        float tail[C];
#pragma unroll
                        for (int j = 0; j < C; ++j) { tail[j] = 0.0f; }
                        if (item < items) {
                            const int sl = 32 * full + (item % rem);
                            const int rr = item / rem;
                            Slice s;
                            decode_blk(rp[rr] + std::int64_t(sl / kPerBlock) * kBlockBytes,
                                       sl % kPerBlock, s);
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                int a[8];
                                const float2 f = load_mid(j, sl, a);
                                tail[j] = Decoder<type>::dot(s, a, f.x, f.y);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int wanted = r * rem + lane;
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                const float t = __shfl_sync(0xFFFFFFFFu, tail[j], wanted & 31);
                                if (lane < rem && (wanted >> 5) == round) { acc[r][j] += t; }
                            }
                        }
                    }

#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int row = r0 + r;
#pragma unroll
                        for (int j = 0; j < C; ++j) {
                            float val = acc[r][j];
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
                            }
                            if (lane == 0 && j < m && row < p.lat) {
                                const auto fp = static_cast<unsigned long long>(
                                    ops::fixed_product(val, s_w[c0 + j]));
                                atomicAdd(p.fixed_sums + std::int64_t(s_tokens[c0 + j]) * p.lat + row,
                                          fp);
                            }
                        }
                    }
                };
                if constexpr (kChunkMax == 1) {
                    run_chunk.template operator()<1>();
                } else if (m == 1) {
                    run_chunk.template operator()<1>();
                } else if (m == 2 || kChunkMax == 2) {
                    run_chunk.template operator()<2>();
                } else {
                    run_chunk.template operator()<4>();
                }
            }
        }

        if constexpr (Streaming) {
            __syncthreads();
            if (tid == 0 && p.retire != nullptr) {
                __threadfence();
                if (ninfer::streaming::atomic_add_acq_rel_gpu_u32(&p.ctrl->d_dn_done_tiles, 1u) +
                        1u ==
                    total_tiles) {
                    __threadfence_system();
                    ninfer::streaming::st_release_sys_u32(&p.retire->h_retired_epoch[p.layer_idx],
                                                          s_seq);
                }
            }
        }
    }
}

} // namespace ninfer::ops::gguf::detail::vec
