// 4-way set-associative VRAM tail cache for host-VMM Mistral 5 sparse-attention KV rows.
//
// Ported and adapted from basalt (https://github.com/jesdga95/basalt @ b67d291c2, commit cf67a36 /
// PR #5084, src/models/mistral5/kernels/sdsa_tail_cache.cuh, MIT License, Copyright (c) 2026 Jesus
// Gulfo and contributors), alongside host-RAM KV concepts from QEngine
// (https://github.com/bpx03/QEngine @ f5d940ad8, MIT License, Copyright (c) 2026 Krzysztof Jagus).
//
// Mapped host-VMM reads bypass L2, so multi-token verify windows and repeated sparse-attention
// tokens would otherwise re-fetch shared KV rows over PCIe. Filling this 16,384-slot cache
// (4,096 sets x 4 ways) once per layer keeps intra-window and cross-token hits in VRAM with one
// 128-bit L2 cv tag load per lookup.
//
// The trailing kKvTailSets words at tags + kKvTailSlots hold per-set state: bit 0 is 1 = FREE,
// 0 = BUSY, and bits 1..2 are the round-robin victim way (0..3). Memset to 0xff initializes all
// tags to -1 (empty) and all sets to FREE.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {

inline constexpr int kKvTailWays    = 4;
inline constexpr int kKvTailSets    = 4096;
inline constexpr int kKvTailSlots   = kKvTailSets * kKvTailWays; // 16,384 rows per layer
inline constexpr int kKvTailTagInts = kKvTailSlots + kKvTailSets; // 20,480 int32s (80 KiB)

inline constexpr std::size_t kv_tail_tag_bytes() {
    return std::size_t(kKvTailTagInts) * sizeof(std::int32_t);
}

inline constexpr std::size_t kv_tail_data_bytes(std::size_t row_bytes) {
    return std::size_t(kKvTailSlots) * row_bytes;
}

struct KvTail {
    std::uint8_t* data = nullptr;
    std::int32_t* tags = nullptr;
};

#if defined(__CUDACC__)

__device__ __forceinline__ int kv_tail_set(int key) {
    // High-bit Fibonacci hash (>> 20 for 4,096 sets) avoids collisions on stride-4096 keys.
    return int(((std::uint32_t(key) * 2654435761u) >> 20) & std::uint32_t(kKvTailSets - 1));
}

__device__ __forceinline__ std::int32_t kv_ld_relaxed_s32(const std::int32_t* p) {
    std::int32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    v = *reinterpret_cast<const volatile std::int32_t*>(p);
#endif
    return v;
}

__device__ __forceinline__ std::uint32_t kv_ld_relaxed_u32(const std::uint32_t* p) {
    std::uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    v = *reinterpret_cast<const volatile std::uint32_t*>(p);
#endif
    return v;
}

__device__ __forceinline__ void kv_st_relaxed_s32(std::int32_t* p, std::int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" : : "l"(p), "r"(v));
#else
    *reinterpret_cast<volatile std::int32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void kv_st_release_s32(std::int32_t* p, std::int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" : : "l"(p), "r"(v));
#else
    __threadfence();
    *reinterpret_cast<volatile std::int32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void kv_st_release_u32(std::uint32_t* p, std::uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(p), "r"(v));
#else
    __threadfence();
    *reinterpret_cast<volatile std::uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ std::uint32_t kv_cas_acquire_u32(std::uint32_t* p, std::uint32_t cmp,
                                                            std::uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    std::uint32_t old;
    asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old)
                 : "l"(p), "r"(cmp), "r"(val));
    return old;
#else
    return atomicCAS(p, cmp, val);
#endif
}

__device__ __forceinline__ void kv_tail_invalidate(std::int32_t* tail_tags, int key) {
    if (!tail_tags || key < 0) { return; }
    const int base = kv_tail_set(key) * kKvTailWays;
#pragma unroll
    for (int w = 0; w < kKvTailWays; ++w) {
        if (kv_ld_relaxed_s32(tail_tags + base + w) == key) {
            atomicCAS(tail_tags + base + w, key, -1);
        }
    }
}

__device__ __forceinline__ int4 kv_tail_load_tags_cv(const std::int32_t* tags, int set) {
    const int4* p = reinterpret_cast<const int4*>(tags) + set;
    int4 v;
#if defined(__CUDA_ARCH__)
    asm volatile("ld.global.cv.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ const std::uint8_t* tail_row_ptr(KvTail tail, int key, std::size_t rb) {
    if (tail.data && tail.tags && key >= 0) {
        const int set  = kv_tail_set(key);
        const int4 t   = kv_tail_load_tags_cv(tail.tags, set);
        const int base = set * kKvTailWays;
        if (t.x == key) { return tail.data + std::size_t(base) * rb; }
        if (t.y == key) { return tail.data + std::size_t(base + 1) * rb; }
        if (t.z == key) { return tail.data + std::size_t(base + 2) * rb; }
        if (t.w == key) { return tail.data + std::size_t(base + 3) * rb; }
    }
    return nullptr;
}

// Grid-stride warp fill. When all rows fit within top_k (no sparse selection), deduplicate so
// keys [0, pos + rows) are each checked once instead of `rows` times. Spin-free claim: if another
// warp holds a set, skip filling so attend falls back cleanly to zero-copy host-VMM reads.
static __global__ void __launch_bounds__(256) kv_tail_fill_kernel(
    const int* __restrict__ position, const int* __restrict__ sel, int rows, int top_k, int fill_k,
    const std::uint8_t* __restrict__ kv_host, KvTail tail, std::size_t rb) {
    if (!kv_host || !tail.data || !tail.tags) { return; }
    const int lane       = threadIdx.x & 31;
    const int warp_id    = int(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int total_w    = int(gridDim.x * (blockDim.x >> 5));
    const int base_pos   = *position;
    const int max_end    = base_pos + rows;
    const bool dense_all = max_end <= top_k;
    const int total_work = dense_all ? max_end : (rows * fill_k);
    for (int idx = warp_id; idx < total_work; idx += total_w) {
        std::int32_t key = -1;
        if (dense_all) {
            key = idx;
        } else {
            const int r = idx / fill_k;
            const int j = idx - r * fill_k;
            const int n = base_pos + r + 1;
            key         = (n > top_k) ? __ldg(sel + std::size_t(r) * top_k + j)
                                      : (j < n ? j : -1);
        }
        if (key < 0) { continue; }
    const int set        = kv_tail_set(key);
    const int base       = set * kKvTailWays;
    auto* st_ptr         = reinterpret_cast<std::uint32_t*>(tail.tags + kKvTailSlots + set);
    int slot             = -1;
    std::uint32_t cur_st = 0;
    if (lane == 0) {
        const std::int32_t f0 = kv_ld_relaxed_s32(tail.tags + base);
        const std::int32_t f1 = kv_ld_relaxed_s32(tail.tags + base + 1);
        const std::int32_t f2 = kv_ld_relaxed_s32(tail.tags + base + 2);
        const std::int32_t f3 = kv_ld_relaxed_s32(tail.tags + base + 3);
        if (f0 != key && f1 != key && f2 != key && f3 != key) {
            cur_st = kv_ld_relaxed_u32(st_ptr);
            if ((cur_st & 1u) == 1u &&
                kv_cas_acquire_u32(st_ptr, cur_st, cur_st & ~1u) == cur_st) {
                const std::int32_t t0 = kv_ld_relaxed_s32(tail.tags + base);
                const std::int32_t t1 = kv_ld_relaxed_s32(tail.tags + base + 1);
                const std::int32_t t2 = kv_ld_relaxed_s32(tail.tags + base + 2);
                const std::int32_t t3 = kv_ld_relaxed_s32(tail.tags + base + 3);
                if (t0 == key || t1 == key || t2 == key || t3 == key) {
                    kv_st_release_u32(st_ptr, cur_st | 1u);
                } else {
                    int w;
                    if (t0 == -1) { w = 0; }
                    else if (t1 == -1) { w = 1; }
                    else if (t2 == -1) { w = 2; }
                    else if (t3 == -1) { w = 3; }
                    else { w = int((cur_st >> 1) & 3u); }
                    slot = base + w;
                    kv_st_relaxed_s32(tail.tags + slot, -2);
                }
            }
        }
    }
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (slot < 0) { continue; }
        __syncwarp();
        __threadfence();
        const std::uint8_t* src = kv_host + std::size_t(key) * rb;
        std::uint8_t* dst       = tail.data + std::size_t(slot) * rb;
        const int n4            = int(rb >> 4);
        for (int i = lane; i < n4; i += 32) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            kv_st_release_s32(tail.tags + slot, key);
            kv_st_release_u32(st_ptr, (cur_st + 2u) | 1u);
        }
    }
}

#endif // defined(__CUDACC__)

} // namespace ninfer::models::mistral5::kernels
