// Lossless 12-bit + rare-overflow BF16E4 compression and fused GEMV for text/output_head.
// Adapted from NeoXider/llm-compression-measurements (commit 72cf137cb, MIT, poc/bf16_gemv_bench.cu).
// Layout per row (cols must be a multiple of 256):
//   sm[cols]                   : cols bytes (sign<<7 | mant7), accessed as uint2 (8 weights/lane)
//   e4[cols / 2]               : cols/2 bytes (8x 4-bit exp offsets 0..14, 15=escape), uint32/lane
//   bases[cols / 32] + ovf_off : padded to 128B cache line (uint8 base exp per 32 weights + uint32 ovf_start)
// For Hy4.1-Flash cols=3072: 3072 + 1536 + 128 = 4736 B = 37 x 128B lines (77.08%, -162.2 MiB VRAM).

#include "models/hy4_flash/bf16e4_head.h"

#include "core/device_wait.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ninfer::models::hy4_flash {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash bf16e4_head: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(std::uint16_t b) {
    return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

template <int T, bool OutBf16, typename OutT>
__global__ void __launch_bounds__(256)
gemv_bf16e4_kernel(const std::uint8_t* __restrict__ packed,
                   const std::uint8_t* __restrict__ ovf,
                   const __nv_bfloat16* __restrict__ X,
                   OutT* __restrict__ Y,
                   int rows, int cols, int row_bytes) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= rows) { return; }

    const int steps           = cols >> 8; // cols / 256
    const int e4_off          = cols;
    const int bas_off         = cols + (cols >> 1);
    const int ovf_off_at      = bas_off + (cols >> 5);
    const std::uint8_t* row   = packed + static_cast<std::size_t>(warp) * row_bytes;
    const uint2* sm_ptr       = reinterpret_cast<const uint2*>(row);
    const std::uint32_t* e4_p = reinterpret_cast<const std::uint32_t*>(row + e4_off);
    const std::uint8_t* bas_p = row + bas_off;
    const std::uint32_t ovf_start =
        __ldg(reinterpret_cast<const std::uint32_t*>(row + ovf_off_at));

    const int g_in_step = lane >> 2;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { acc[t] = 0.0F; }

    int esc_running = 0;
    for (int step = 0; step < steps; ++step) {
        const uint2 sm8          = __ldg(sm_ptr + step * 32 + lane);
        const std::uint32_t e8   = __ldg(e4_p + step * 32 + lane);
        const std::uint32_t base = static_cast<std::uint32_t>(__ldg(bas_p + step * 8 + g_in_step));

        const std::uint32_t eq15    = e8 & (e8 >> 1) & (e8 >> 2) & (e8 >> 3) & 0x11111111U;
        const std::uint32_t any_esc = __any_sync(0xffffffffU, eq15 != 0U);

        std::uint16_t w[8];
        if (__builtin_expect(!any_esc, 1)) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.x >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> (k * 4)) & 0xFU;
                w[k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | ((base - off) << 7) |
                                                  (b & 0x7FU));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.y >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> ((k + 4) * 4)) & 0xFU;
                w[4 + k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | ((base - off) << 7) |
                                                      (b & 0x7FU));
            }
        } else {
            const int esc = __popc(eq15);
            int incl      = esc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_up_sync(0xffffffffU, incl, o);
                if (lane >= o) { incl += n; }
            }
            int before = esc_running + incl - esc;
            esc_running += __shfl_sync(0xffffffffU, incl, 31);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.x >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> (k * 4)) & 0xFU;
                const std::uint32_t e   = (off == 15U)
                                              ? static_cast<std::uint32_t>(__ldg(ovf + ovf_start + before++))
                                              : (base - off);
                w[k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | (e << 7) | (b & 0x7FU));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.y >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> ((k + 4) * 4)) & 0xFU;
                const std::uint32_t e   = (off == 15U)
                                              ? static_cast<std::uint32_t>(__ldg(ovf + ovf_start + before++))
                                              : (base - off);
                w[4 + k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | (e << 7) | (b & 0x7FU));
            }
        }

        const float fw0 = bf16_bits_to_f32(w[0]), fw1 = bf16_bits_to_f32(w[1]);
        const float fw2 = bf16_bits_to_f32(w[2]), fw3 = bf16_bits_to_f32(w[3]);
        const float fw4 = bf16_bits_to_f32(w[4]), fw5 = bf16_bits_to_f32(w[5]);
        const float fw6 = bf16_bits_to_f32(w[6]), fw7 = bf16_bits_to_f32(w[7]);
        const int c     = step * 256 + lane * 8;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                X + static_cast<std::size_t>(t) * cols + c));
            acc[t] = fmaf(fw0, bf16_bits_to_f32(xv.x & 0xFFFFU), acc[t]);
            acc[t] = fmaf(fw1, bf16_bits_to_f32(xv.x >> 16), acc[t]);
            acc[t] = fmaf(fw2, bf16_bits_to_f32(xv.y & 0xFFFFU), acc[t]);
            acc[t] = fmaf(fw3, bf16_bits_to_f32(xv.y >> 16), acc[t]);
            acc[t] = fmaf(fw4, bf16_bits_to_f32(xv.z & 0xFFFFU), acc[t]);
            acc[t] = fmaf(fw5, bf16_bits_to_f32(xv.z >> 16), acc[t]);
            acc[t] = fmaf(fw6, bf16_bits_to_f32(xv.w & 0xFFFFU), acc[t]);
            acc[t] = fmaf(fw7, bf16_bits_to_f32(xv.w >> 16), acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { s += __shfl_down_sync(0xffffffffU, s, o); }
        if (lane == 0) {
            const std::size_t idx = static_cast<std::size_t>(t) * rows + warp;
            if constexpr (OutBf16) {
                Y[idx] = __float2bfloat16(s);
            } else {
                Y[idx] = s;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
unpack_bf16e4_rows_kernel(const std::uint8_t* __restrict__ packed,
                          const std::uint8_t* __restrict__ ovf,
                          int row_start, int row_count, int cols, int row_bytes,
                          __nv_bfloat16* __restrict__ out) {
    const int local_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    if (local_row >= row_count) { return; }

    const int global_row      = row_start + local_row;
    const int steps           = cols >> 8;
    const int e4_off          = cols;
    const int bas_off         = cols + (cols >> 1);
    const int ovf_off_at      = bas_off + (cols >> 5);
    const std::uint8_t* row   = packed + static_cast<std::size_t>(global_row) * row_bytes;
    const uint2* sm_ptr       = reinterpret_cast<const uint2*>(row);
    const std::uint32_t* e4_p = reinterpret_cast<const std::uint32_t*>(row + e4_off);
    const std::uint8_t* bas_p = row + bas_off;
    const std::uint32_t ovf_start =
        __ldg(reinterpret_cast<const std::uint32_t*>(row + ovf_off_at));

    const int g_in_step = lane >> 2;
    auto* dst_row =
        reinterpret_cast<uint4*>(out + static_cast<std::size_t>(local_row) * cols);

    int esc_running = 0;
    for (int step = 0; step < steps; ++step) {
        const uint2 sm8          = __ldg(sm_ptr + step * 32 + lane);
        const std::uint32_t e8   = __ldg(e4_p + step * 32 + lane);
        const std::uint32_t base = static_cast<std::uint32_t>(__ldg(bas_p + step * 8 + g_in_step));

        const std::uint32_t eq15    = e8 & (e8 >> 1) & (e8 >> 2) & (e8 >> 3) & 0x11111111U;
        const std::uint32_t any_esc = __any_sync(0xffffffffU, eq15 != 0U);

        std::uint16_t w[8];
        if (__builtin_expect(!any_esc, 1)) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.x >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> (k * 4)) & 0xFU;
                w[k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | ((base - off) << 7) |
                                                  (b & 0x7FU));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.y >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> ((k + 4) * 4)) & 0xFU;
                w[4 + k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | ((base - off) << 7) |
                                                      (b & 0x7FU));
            }
        } else {
            const int esc = __popc(eq15);
            int incl      = esc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int n = __shfl_up_sync(0xffffffffU, incl, o);
                if (lane >= o) { incl += n; }
            }
            int before = esc_running + incl - esc;
            esc_running += __shfl_sync(0xffffffffU, incl, 31);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.x >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> (k * 4)) & 0xFU;
                const std::uint32_t e   = (off == 15U)
                                              ? static_cast<std::uint32_t>(__ldg(ovf + ovf_start + before++))
                                              : (base - off);
                w[k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | (e << 7) | (b & 0x7FU));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::uint32_t b   = (sm8.y >> (k * 8)) & 0xFFU;
                const std::uint32_t off = (e8 >> ((k + 4) * 4)) & 0xFU;
                const std::uint32_t e   = (off == 15U)
                                              ? static_cast<std::uint32_t>(__ldg(ovf + ovf_start + before++))
                                              : (base - off);
                w[4 + k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | (e << 7) | (b & 0x7FU));
            }
        }
        uint4 pack;
        pack.x = static_cast<std::uint32_t>(w[0]) | (static_cast<std::uint32_t>(w[1]) << 16);
        pack.y = static_cast<std::uint32_t>(w[2]) | (static_cast<std::uint32_t>(w[3]) << 16);
        pack.z = static_cast<std::uint32_t>(w[4]) | (static_cast<std::uint32_t>(w[5]) << 16);
        pack.w = static_cast<std::uint32_t>(w[6]) | (static_cast<std::uint32_t>(w[7]) << 16);
        dst_row[step * 32 + lane] = pack;
    }
}

__global__ void verify_bf16_eq_kernel(const std::uint16_t* __restrict__ a,
                                      const std::uint16_t* __restrict__ b,
                                      std::size_t n,
                                      std::uint32_t* __restrict__ diffs) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t str = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::uint32_t local = 0;
    for (std::size_t i = idx; i < n; i += str) {
        if (a[i] != b[i]) { ++local; }
    }
    if (local != 0U) { atomicAdd(diffs, local); }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void bf16e4_ldsm4(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(p))));
}

__device__ __forceinline__ void bf16e4_mma16816(float (&c)[4], const std::uint32_t (&a)[4],
                                                std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Unpack 256 BF16 weights of one row at `step` (32 lanes x 8 weights/lane) into dst_u4[lane].
__device__ __forceinline__ void unpack_bf16e4_step(
    const std::uint8_t* __restrict__ row, const std::uint8_t* __restrict__ ovf,
    std::uint32_t ovf_start, int cols, int step, int lane, int& esc_running,
    uint4* __restrict__ dst_u4) {
    const int e4_off          = cols;
    const int bas_off         = cols + (cols >> 1);
    const uint2* sm_ptr       = reinterpret_cast<const uint2*>(row);
    const std::uint32_t* e4_p = reinterpret_cast<const std::uint32_t*>(row + e4_off);
    const std::uint8_t* bas_p = row + bas_off;
    const int g_in_step       = lane >> 2;

    const uint2 sm8          = __ldg(sm_ptr + step * 32 + lane);
    const std::uint32_t e8   = __ldg(e4_p + step * 32 + lane);
    const std::uint32_t base = static_cast<std::uint32_t>(__ldg(bas_p + step * 8 + g_in_step));
    const std::uint32_t eq15 = e8 & (e8 >> 1) & (e8 >> 2) & (e8 >> 3) & 0x11111111U;
    const std::uint32_t any_esc = __any_sync(0xffffffffU, eq15 != 0U);

    std::uint16_t w[8];
    if (__builtin_expect(!any_esc, 1)) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t b   = (sm8.x >> (k * 8)) & 0xFFU;
            const std::uint32_t off = (e8 >> (k * 4)) & 0xFU;
            w[k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | ((base - off) << 7) | (b & 0x7FU));
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t b   = (sm8.y >> (k * 8)) & 0xFFU;
            const std::uint32_t off = (e8 >> ((k + 4) * 4)) & 0xFU;
            w[4 + k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | ((base - off) << 7) |
                                                  (b & 0x7FU));
        }
    } else {
        const int esc = __popc(eq15);
        int incl      = esc;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffU, incl, o);
            if (lane >= o) { incl += n; }
        }
        int before = esc_running + incl - esc;
        esc_running += __shfl_sync(0xffffffffU, incl, 31);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t b   = (sm8.x >> (k * 8)) & 0xFFU;
            const std::uint32_t off = (e8 >> (k * 4)) & 0xFU;
            const std::uint32_t e   = (off == 15U)
                                          ? static_cast<std::uint32_t>(__ldg(ovf + ovf_start + before++))
                                          : (base - off);
            w[k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | (e << 7) | (b & 0x7FU));
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t b   = (sm8.y >> (k * 8)) & 0xFFU;
            const std::uint32_t off = (e8 >> ((k + 4) * 4)) & 0xFU;
            const std::uint32_t e   = (off == 15U)
                                          ? static_cast<std::uint32_t>(__ldg(ovf + ovf_start + before++))
                                          : (base - off);
            w[4 + k] = static_cast<std::uint16_t>(((b & 0x80U) << 8) | (e << 7) | (b & 0x7FU));
        }
    }
    uint4 pack;
    pack.x       = static_cast<std::uint32_t>(w[0]) | (static_cast<std::uint32_t>(w[1]) << 16);
    pack.y       = static_cast<std::uint32_t>(w[2]) | (static_cast<std::uint32_t>(w[3]) << 16);
    pack.z       = static_cast<std::uint32_t>(w[4]) | (static_cast<std::uint32_t>(w[5]) << 16);
    pack.w       = static_cast<std::uint32_t>(w[6]) | (static_cast<std::uint32_t>(w[7]) << 16);
    dst_u4[lane] = pack;
}

// Ampere BF16 Tensor-Core fused BF16E4 unpack + GEMM for T=5..32 (pins T=7..32 near DRAM roof,
// eliminating the T=7/8 register-spill cliff and the T>8 708 MiB DRAM unpack roundtrip).
template <int kNTiles, bool OutBf16, typename OutT>
__global__ void __launch_bounds__(256)
gemm_bf16e4_mma_kernel(const std::uint8_t* __restrict__ packed,
                       const std::uint8_t* __restrict__ ovf,
                       const __nv_bfloat16* __restrict__ X,
                       OutT* __restrict__ Y,
                       int rows, int cols, int row_bytes, int T) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int kNPad = kNTiles * 8;
    constexpr int kLd   = 264; // 256 + 8 uint16_t pad (16B aligned, bank-conflict free)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = int(blockIdx.x) * 16;
    if (r0 >= rows) { return; }

    __shared__ __align__(16) std::uint16_t ws[16 * kLd];
    __shared__ __align__(16) std::uint16_t xs[kNPad * kLd];

    const int steps      = cols >> 8;
    const int ovf_off_at = cols + (cols >> 1) + (cols >> 5);
    const int gr0        = r0 + warp * 2;
    const int gr1        = gr0 + 1;
    const std::uint8_t* row0 = (gr0 < rows) ? (packed + static_cast<std::size_t>(gr0) * row_bytes) : nullptr;
    const std::uint8_t* row1 = (gr1 < rows) ? (packed + static_cast<std::size_t>(gr1) * row_bytes) : nullptr;
    const std::uint32_t ovf0 = row0 ? __ldg(reinterpret_cast<const std::uint32_t*>(row0 + ovf_off_at)) : 0U;
    const std::uint32_t ovf1 = row1 ? __ldg(reinterpret_cast<const std::uint32_t*>(row1 + ovf_off_at)) : 0U;
    int esc0 = 0, esc1 = 0;

    float cf[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        cf[nt][0] = cf[nt][1] = cf[nt][2] = cf[nt][3] = 0.0F;
    }

    const int id = lane >> 3;
    const int r8 = lane & 7;
    const int kb = warp * 32; // 8 warps split K=256 into 8x 32-col slices (2 MMAs/warp/step)

    for (int step = 0; step < steps; ++step) {
        // 1. Each warp unpacks 2 rows of 256 BF16 weights into ws[16][kLd].
        if (row0) {
            unpack_bf16e4_step(row0, ovf, ovf0, cols, step, lane, esc0,
                               reinterpret_cast<uint4*>(ws + (warp * 2) * kLd));
        } else {
            reinterpret_cast<uint4*>(ws + (warp * 2) * kLd)[lane] = make_uint4(0, 0, 0, 0);
        }
        if (row1) {
            unpack_bf16e4_step(row1, ovf, ovf1, cols, step, lane, esc1,
                               reinterpret_cast<uint4*>(ws + (warp * 2 + 1) * kLd));
        } else {
            reinterpret_cast<uint4*>(ws + (warp * 2 + 1) * kLd)[lane] = make_uint4(0, 0, 0, 0);
        }

        // 2. Cooperatively load X[0..T-1][step*256 .. +256] into xs[kNPad][kLd].
        const int x_col = step * 256;
        for (int idx = tid; idx < kNPad * 32; idx += 256) {
            const int t  = idx >> 5;
            const int c8 = idx & 31;
            uint4 xv     = make_uint4(0, 0, 0, 0);
            if (t < T) {
                xv = __ldg(reinterpret_cast<const uint4*>(
                    X + static_cast<std::size_t>(t) * cols + x_col + c8 * 8));
            }
            reinterpret_cast<uint4*>(xs + t * kLd)[c8] = xv;
        }
        __syncthreads();

        // 3. Each warp executes m16n8k16 BF16 MMA over its 32-col slice [kb .. kb+31].
        std::uint32_t ah0[4], ah1[4];
        bf16e4_ldsm4(ah0, ws + ((id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
        bf16e4_ldsm4(ah1, ws + ((id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            std::uint32_t bh[4];
            bf16e4_ldsm4(bh, xs + (nt * 8 + r8) * kLd + kb + id * 8);
            bf16e4_mma16816(cf[nt], ah0, bh[0], bh[1]);
            bf16e4_mma16816(cf[nt], ah1, bh[2], bh[3]);
        }
        __syncthreads();
    }

    // 4. Reduce across the 8 K-split warps one 8-token tile at a time using ws as 4 KiB FP32 scratch.
    float* red     = reinterpret_cast<float*>(ws); // [8][16][8] = 1024 floats = 4096 B <= 8448 B
    const int mrow = lane >> 2;
    const int ncol = (lane & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        __syncthreads();
        const int base            = warp * 128;
        red[base + mrow * 8 + ncol]       = cf[nt][0];
        red[base + mrow * 8 + ncol + 1]   = cf[nt][1];
        red[base + (mrow + 8) * 8 + ncol] = cf[nt][2];
        red[base + (mrow + 8) * 8 + ncol + 1] = cf[nt][3];
        __syncthreads();
        if (tid < 128) {
            const int lr = tid >> 3;
            const int lc = tid & 7;
            const int gr = r0 + lr;
            const int t  = nt * 8 + lc;
            if (gr < rows && t < T) {
                float s = 0.0F;
#pragma unroll
                for (int w = 0; w < 8; ++w) { s += red[w * 128 + lr * 8 + lc]; }
                const std::size_t idx = static_cast<std::size_t>(t) * rows + gr;
                if constexpr (OutBf16) {
                    Y[idx] = __float2bfloat16(s);
                } else {
                    Y[idx] = s;
                }
            }
        }
    }
#else
    (void)packed; (void)ovf; (void)X; (void)Y; (void)rows; (void)cols; (void)row_bytes; (void)T;
#endif
}

template <bool OutBf16, typename OutT>
void dispatch_gemv(const std::uint8_t* packed, const std::uint8_t* ovf, const __nv_bfloat16* x,
                   OutT* out, int rows, int cols, int row_bytes, int T, cudaStream_t stream) {
    if (T < 1 || T > 32) {
        throw std::invalid_argument("hy4_flash bf16e4_head: gemv T out of range [1..32]: " +
                                    std::to_string(T));
    }
    if (T <= 4) {
        const int threads = 256;
        const int blocks  = (rows + 7) / 8;
        switch (T) {
        case 1: gemv_bf16e4_kernel<1, OutBf16><<<blocks, threads, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes); break;
        case 2: gemv_bf16e4_kernel<2, OutBf16><<<blocks, threads, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes); break;
        case 3: gemv_bf16e4_kernel<3, OutBf16><<<blocks, threads, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes); break;
        case 4: gemv_bf16e4_kernel<4, OutBf16><<<blocks, threads, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes); break;
        }
        return;
    }
    const int blocks = (rows + 15) / 16;
    if (T <= 8) {
        gemm_bf16e4_mma_kernel<1, OutBf16><<<blocks, 256, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes, T);
    } else if (T <= 16) {
        gemm_bf16e4_mma_kernel<2, OutBf16><<<blocks, 256, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes, T);
    } else if (T <= 24) {
        gemm_bf16e4_mma_kernel<3, OutBf16><<<blocks, 256, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes, T);
    } else {
        gemm_bf16e4_mma_kernel<4, OutBf16><<<blocks, 256, 0, stream>>>(packed, ovf, x, out, rows, cols, row_bytes, T);
    }
}

} // namespace

Bf16E4Head Bf16E4Head::pack_from_source(const Bf16E4HeadSource& src, cudaStream_t stream) {
    if (!src.valid() || (src.cols % 256) != 0) {
        throw std::invalid_argument("hy4_flash bf16e4_head: invalid source geometry");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int rows      = src.rows;
    const int cols      = src.cols;
    const int steps     = cols / 256;
    const int groups    = cols / 32;
    const int hdr_bytes = ((groups + 4 + 127) / 128) * 128;
    const int row_bytes = cols + (cols / 2) + hdr_bytes;

    std::ifstream in(src.file_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("hy4_flash bf16e4_head: cannot open " + src.file_path.string());
    }
    in.seekg(static_cast<std::streamoff>(src.file_offset), std::ios::beg);
    if (!in) {
        throw std::runtime_error("hy4_flash bf16e4_head: seek failed");
    }

    const std::size_t raw_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * 2ULL;
    std::vector<std::uint16_t> h_raw(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    in.read(reinterpret_cast<char*>(h_raw.data()), static_cast<std::streamsize>(raw_bytes));
    if (!in) {
        throw std::runtime_error("hy4_flash bf16e4_head: short read of text/output_head");
    }
    in.close();
#if defined(__linux__)
    {
        const int fd = ::open(src.file_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, static_cast<off_t>(src.file_offset),
                                  static_cast<off_t>(src.total_bytes), POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }
#endif

    std::vector<std::uint8_t> h_packed(static_cast<std::size_t>(rows) * static_cast<std::size_t>(row_bytes), 0);
    const unsigned n_threads = std::max(1U, std::min<unsigned>(8U, std::thread::hardware_concurrency()));
    std::vector<std::vector<std::uint8_t>> thread_ovf(n_threads);
    std::vector<std::uint32_t> row_ovf_local(static_cast<std::size_t>(rows), 0);

    auto pack_slice = [&](unsigned tid) {
        const int r0 = (rows * int(tid)) / int(n_threads);
        const int r1 = (rows * int(tid + 1)) / int(n_threads);
        auto& ovf    = thread_ovf[tid];
        ovf.reserve(static_cast<std::size_t>(r1 - r0) * 2);
        const int e4_off  = cols;
        const int bas_off = cols + (cols / 2);
        for (int r = r0; r < r1; ++r) {
            const std::uint16_t* w = h_raw.data() + static_cast<std::size_t>(r) * cols;
            std::uint8_t* dst      = h_packed.data() + static_cast<std::size_t>(r) * row_bytes;
            std::uint8_t* sm       = dst;
            auto* e4               = reinterpret_cast<std::uint32_t*>(dst + e4_off);
            std::uint8_t* bases    = dst + bas_off;
            row_ovf_local[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(ovf.size());
            for (int g = 0; g < groups; ++g) {
                std::uint8_t mx = 0;
                const std::uint16_t* wg = w + g * 32;
                for (int i = 0; i < 32; ++i) {
                    const std::uint8_t e = static_cast<std::uint8_t>((wg[i] >> 7) & 0xFFU);
                    if (e > mx) { mx = e; }
                }
                bases[g] = mx;
            }
            for (int step = 0; step < steps; ++step) {
                for (int lane = 0; lane < 32; ++lane) {
                    const std::uint32_t base = bases[step * 8 + (lane >> 2)];
                    std::uint32_t e8         = 0;
                    const int c0             = step * 256 + lane * 8;
                    for (int k = 0; k < 8; ++k) {
                        const std::uint16_t v   = w[c0 + k];
                        const std::uint32_t sgn = v >> 15;
                        const std::uint32_t e   = (v >> 7) & 0xFFU;
                        const std::uint32_t m   = v & 0x7FU;
                        sm[c0 + k]              = static_cast<std::uint8_t>((sgn << 7) | m);
                        const std::uint32_t df  = base - e;
                        const std::uint32_t off = (df < 15U) ? df : 15U;
                        if (off == 15U) { ovf.push_back(static_cast<std::uint8_t>(e)); }
                        e8 |= (off << (4 * k));
                    }
                    e4[step * 32 + lane] = e8;
                }
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) { workers.emplace_back(pack_slice, t); }
    for (auto& th : workers) { th.join(); }

    std::size_t total_ovf = 0;
    std::vector<std::uint32_t> slice_base(n_threads, 0);
    for (unsigned t = 0; t < n_threads; ++t) {
        slice_base[t] = static_cast<std::uint32_t>(total_ovf);
        total_ovf += thread_ovf[t].size();
    }
    std::vector<std::uint8_t> h_ovf(std::max<std::size_t>(total_ovf, 16), 0);
    const int ovf_off_at = cols + (cols / 2) + groups;
    for (unsigned t = 0; t < n_threads; ++t) {
        if (!thread_ovf[t].empty()) {
            std::memcpy(h_ovf.data() + slice_base[t], thread_ovf[t].data(), thread_ovf[t].size());
        }
        const int r0 = (rows * int(t)) / int(n_threads);
        const int r1 = (rows * int(t + 1)) / int(n_threads);
        for (int r = r0; r < r1; ++r) {
            const std::uint32_t abs_off = slice_base[t] + row_ovf_local[static_cast<std::size_t>(r)];
            std::memcpy(h_packed.data() + static_cast<std::size_t>(r) * row_bytes + ovf_off_at,
                        &abs_off, 4);
        }
    }

    Bf16E4Head out;
    out.rows_         = rows;
    out.cols_         = cols;
    out.row_bytes_    = row_bytes;
    out.escape_count_ = total_ovf;
    out.d_packed_     = DeviceBuffer(h_packed.size());
    out.d_ovf_        = DeviceBuffer(h_ovf.size());
    out.vram_bytes_   = h_packed.size() + h_ovf.size();
    out.d_packed_.copy_from_host(h_packed.data(), h_packed.size());
    out.d_ovf_.copy_from_host(h_ovf.data(), h_ovf.size());

    // Verify 100% bit-exact GPU round-trip in 4096-row chunks (peak temp VRAM = 48 MiB, freed immediately)
    {
        constexpr int kVerifyChunk = 4096;
        const std::size_t chunk_elems = static_cast<std::size_t>(kVerifyChunk) * cols;
        DeviceBuffer d_ref(chunk_elems * 2);
        DeviceBuffer d_unp(chunk_elems * 2);
        DeviceBuffer d_diff(4);
        check_cuda(cudaMemsetAsync(d_diff.p, 0, 4, stream), "bf16e4 verify memset");
        for (int r0 = 0; r0 < rows; r0 += kVerifyChunk) {
            const int rc = std::min(kVerifyChunk, rows - r0);
            const std::size_t n_el = static_cast<std::size_t>(rc) * cols;
            check_cuda(cudaMemcpyAsync(d_ref.p, h_raw.data() + static_cast<std::size_t>(r0) * cols,
                                       n_el * 2, cudaMemcpyHostToDevice, stream),
                       "bf16e4 verify H2D");
            out.unpack_rows(r0, rc, static_cast<__nv_bfloat16*>(d_unp.p), stream);
            verify_bf16_eq_kernel<<<128, 256, 0, stream>>>(
                static_cast<const std::uint16_t*>(d_ref.p),
                static_cast<const std::uint16_t*>(d_unp.p), n_el,
                static_cast<std::uint32_t*>(d_diff.p));
        }
        std::uint32_t h_diff = 0;
        check_cuda(cudaMemcpyAsync(&h_diff, d_diff.p, 4, cudaMemcpyDeviceToHost, stream),
                   "bf16e4 verify D2H");
        check_cuda(ninfer::wait_for_stream(stream), "bf16e4 verify sync");
        if (h_diff != 0U) {
            throw std::runtime_error("hy4_flash bf16e4_head: GPU bit-exact round-trip failed (" +
                                     std::to_string(h_diff) + " mismatched elements)");
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::fprintf(stderr,
                 "hy4_flash: BF16E4 lossless text/output_head %.2f MiB -> %.2f MiB "
                 "(saved %.2f MiB, escapes=%llu [%.4f%%], GPU round-trip 0 bit diffs in %.0f ms)\n",
                 double(raw_bytes) / 1048576.0, double(out.vram_bytes_) / 1048576.0,
                 double(raw_bytes - out.vram_bytes_) / 1048576.0,
                 static_cast<unsigned long long>(total_ovf),
                 100.0 * double(total_ovf) / (double(rows) * double(cols)), ms);
    return out;
}

void Bf16E4Head::gemv_bf16(const __nv_bfloat16* x, int T, __nv_bfloat16* out,
                           cudaStream_t stream) const {
    dispatch_gemv<true>(static_cast<const std::uint8_t*>(d_packed_.p),
                        static_cast<const std::uint8_t*>(d_ovf_.p), x, out, rows_, cols_,
                        row_bytes_, T, stream);
}

void Bf16E4Head::gemv_f32(const __nv_bfloat16* x, int T, float* out, cudaStream_t stream) const {
    dispatch_gemv<false>(static_cast<const std::uint8_t*>(d_packed_.p),
                         static_cast<const std::uint8_t*>(d_ovf_.p), x, out, rows_, cols_,
                         row_bytes_, T, stream);
}

void Bf16E4Head::unpack_rows(int row_start, int row_count, __nv_bfloat16* out_bf16,
                             cudaStream_t stream) const {
    if (row_count <= 0) { return; }
    const int threads = 256;
    const int blocks  = (row_count + 7) / 8;
    unpack_bf16e4_rows_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const std::uint8_t*>(d_packed_.p), static_cast<const std::uint8_t*>(d_ovf_.p),
        row_start, row_count, cols_, row_bytes_, out_bf16);
}

} // namespace ninfer::models::hy4_flash
