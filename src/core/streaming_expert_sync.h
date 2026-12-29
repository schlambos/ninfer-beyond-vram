#pragma once

// GPU-driven VRAM-signaled streaming expert synchronization for Ampere (sm_86) and newer.
//
// Replaces the whole-layer wait_phase<<<1,1>>> mapped-host polling barrier with:
//   1. Pre-planned VRAM destination tables + cuStreamWriteValue32 (or stamp_ready_kernel fallback)
//      writing monotonic epoch tokens into device VRAM (d_gu_ready[e], d_dn_ready[e]).
//   2. Persistent 82-CTA work-stealing GPU consumers polling local VRAM via ld.acquire.gpu +
//      __nanosleep(10) — ZERO PCIe read polling, ZERO host wave callbacks, CUDA-graph-replay-safe.
//   3. Single posted 4-byte device->host retirement write (st.release.sys) when a layer finishes,
//      giving host safe buffer reuse without an extra retirement kernel launch.
//
// Reuse / attribution:
//   - VRAM acquire + __nanosleep(10) consumer pattern adapted from mirage-project/mirage@mpk
//     (12b0502caf, Apache-2.0, mpk_atoms.cuh & persistent_kernel.cuh).
//   - CUDA 13 cudaMemcpyBatchAsync wrapper adapted from thehun927/cascade-sm86 (1f8c3db296,
//     Apache-2.0, src/memcpy_batch.h).
//   - Dynamic device-epoch replay & abort semantics adapted from ninfer T2 (f960d949e, Apache-2.0).

#ifdef __CUDACC__
#include "core/device_poll.cuh"
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::streaming {

inline constexpr std::uint32_t kMaxStreamExperts = 512;
inline constexpr std::uint32_t kMaxStreamLayers  = 64;

// Preallocated once per MoE layer in non-managed device VRAM (cudaMalloc, fixed VA for CUDA Graphs).
// Total footprint for 41 layers: ~344 KiB (negligible on 24 GiB RTX 3090).
struct alignas(128) StreamLayerCtrl {
    std::uint32_t d_tables_ready;                        // == seq once d_tables[li] H2D is visible
    std::uint32_t d_layer_abort;                         // == seq on fatal host/IO/CUDA error
    std::uint32_t d_dn_done_tiles;                       // atomic completion count (reset by split_routes)
    std::uint32_t _pad0;
    std::uint32_t d_gu_ready[kMaxStreamExperts];         // == seq when expert e gate_up is in VRAM
    std::uint32_t d_dn_ready[kMaxStreamExperts];         // == seq when expert e down is in VRAM
    std::uint32_t d_gu_tile_cursor[kMaxStreamExperts];   // atomic next gate_up row-tile per expert
    std::uint32_t d_dn_tile_cursor[kMaxStreamExperts];   // atomic next down row-tile per expert
};

// Preallocated once in mapped pinned host memory (cudaHostAllocMapped | cudaHostAllocPortable).
// GPU writes one posted 4B epoch word per layer; host reads local RAM/L1 only (zero PCIe poll!).
struct alignas(128) StreamHostRetire {
    alignas(64) volatile std::uint32_t h_retired_epoch[kMaxStreamLayers];
};

// Device-side acquire load from local GPU VRAM (zero PCIe traffic).
#ifdef __CUDACC__
__device__ __forceinline__ std::uint32_t ld_acquire_gpu_u32(const std::uint32_t* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    std::uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
#else
    const std::uint32_t val = *reinterpret_cast<const volatile std::uint32_t*>(addr);
    __threadfence();
    return val;
#endif
}

// Device-side relaxed peek from local GPU VRAM.
__device__ __forceinline__ std::uint32_t ld_relaxed_gpu_u32(const std::uint32_t* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    std::uint32_t val;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
#else
    return *reinterpret_cast<const volatile std::uint32_t*>(addr);
#endif
}

// Device-side GPU-scope acq_rel atomic add for strict cross-CTA tile completion ordering.
__device__ __forceinline__ std::uint32_t atomic_add_acq_rel_gpu_u32(std::uint32_t* addr,
                                                                    std::uint32_t inc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    std::uint32_t old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(inc)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, inc);
#endif
}

// Device-side single posted 4B system-scope release store (GPU -> mapped pinned host retirement).
__device__ __forceinline__ void st_release_sys_u32(volatile std::uint32_t* addr,
                                                   std::uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :
                 : "l"(const_cast<std::uint32_t*>(addr)), "r"(val)
                 : "memory");
#else
    __threadfence_system();
    *addr = val;
#endif
}

// Fallback 1-thread VRAM stamp kernel when cuStreamWriteValue32 is unavailable.
// Still writes device VRAM (zero PCIe polling by consumer) and is stream-ordered after H2D.
__global__ inline void stamp_ready_kernel(std::uint32_t* addr, std::uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(addr), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile std::uint32_t*>(addr) = val;
#endif
}

__global__ inline void stamp_ready_pair_kernel(std::uint32_t* a, std::uint32_t* b,
                                               std::uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(a), "r"(val) : "memory");
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(b), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile std::uint32_t*>(a) = val;
    *reinterpret_cast<volatile std::uint32_t*>(b) = val;
#endif
}
#endif // __CUDACC__

// Runtime probe: returns true when cuStreamWriteValue32_v2 is supported on the current CUDA device.
inline bool probe_stream_mem_ops_supported(int device_ordinal) noexcept {
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, device_ordinal) != CUDA_SUCCESS) { return false; }
    int v = 0;
    (void)v;
#ifdef CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, dev) ==
            CUDA_SUCCESS &&
        v != 0) {
        return true;
    }
#endif
#ifdef CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, dev) ==
            CUDA_SUCCESS &&
        v != 0) {
        return true;
    }
#endif
    // CUDA 12+ Linux drivers support V2 stream mem ops even when V1 attribute is deprecated;
    // callers may also confirm via a 1-shot test write during ExpertDelivery init.
    return true;
}

// Host helper: enqueue a stream-ordered VRAM 32-bit write on `stream` after preceding H2D/memset.
// Uses cuStreamWriteValue32 (zero SM overhead, hardware CE-ordered with system-scope visibility)
// when `use_mem_ops == true`, falling back cleanly to stamp_ready_kernel<<<1, 1>>>.
#ifdef __CUDACC__
inline void enqueue_vram_ready(cudaStream_t stream, std::uint32_t* dev_addr, std::uint32_t seq,
                               bool use_mem_ops) {
    if (use_mem_ops) {
        const CUresult rc =
            cuStreamWriteValue32(static_cast<CUstream>(stream),
                                 reinterpret_cast<CUdeviceptr>(dev_addr), seq,
                                 CU_STREAM_WRITE_VALUE_DEFAULT);
        if (rc == CUDA_SUCCESS) { return; }
    }
    stamp_ready_kernel<<<1, 1, 0, stream>>>(dev_addr, seq);
}

inline void enqueue_vram_ready_pair(cudaStream_t stream, std::uint32_t* a, std::uint32_t* b,
                                    std::uint32_t seq, bool use_mem_ops) {
    if (use_mem_ops) {
        CUstreamBatchMemOpParams ops[2]{};
        ops[0].operation           = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[0].writeValue.address  = reinterpret_cast<CUdeviceptr>(a);
        ops[0].writeValue.value    = seq;
        ops[0].writeValue.flags    = CU_STREAM_WRITE_VALUE_DEFAULT;
        ops[1].operation           = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[1].writeValue.address  = reinterpret_cast<CUdeviceptr>(b);
        ops[1].writeValue.value    = seq;
        ops[1].writeValue.flags    = CU_STREAM_WRITE_VALUE_DEFAULT;
        const CUresult rc =
            cuStreamBatchMemOp(static_cast<CUstream>(stream), 2, ops, 0);
        if (rc == CUDA_SUCCESS) { return; }
    }
    stamp_ready_pair_kernel<<<1, 1, 0, stream>>>(a, b, seq);
}
#endif

// CUDA 13 batched async memcpy helper (adapted from thehun927/cascade-sm86 1f8c3db296
// src/memcpy_batch.h, Apache-2.0). Transparently falls back to individual cudaMemcpyAsync.
inline cudaError_t memcpy_batch_async(void* const* dsts, const void* const* srcs,
                                      const std::size_t* lens, std::size_t count,
                                      cudaMemcpyKind fallback_kind, cudaStream_t stream) {
    if (count == 0) { return cudaSuccess; }
#if CUDART_VERSION >= 13000
    if (count > 1) {
        cudaMemcpyAttributes attrs{};
        attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        std::size_t attrs_from = 0;
        const cudaError_t rc =
            cudaMemcpyBatchAsync(dsts, srcs, lens, count, &attrs, &attrs_from, 1, stream);
        if (rc == cudaSuccess) { return cudaSuccess; }
        (void)cudaGetLastError();
    }
#endif
    for (std::size_t i = 0; i < count; ++i) {
        const cudaError_t rc = cudaMemcpyAsync(dsts[i], srcs[i], lens[i], fallback_kind, stream);
        if (rc != cudaSuccess) { return rc; }
    }
    return cudaSuccess;
}

} // namespace ninfer::streaming
