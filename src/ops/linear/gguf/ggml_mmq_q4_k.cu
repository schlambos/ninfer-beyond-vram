// The integer tensor-core product for one block type, in its own unit so the heavy template builds in
// parallel with the others.
#include "ggml_bridge_mmq.cuh"
#include "ggml_mmq_q4_k.h"

NINFER_GGUF_MATRIX_INSTANCE(GGML_TYPE_Q4_K);

namespace ninfer::ops::gguf {
namespace {

// Adapted from vendored ggml-cuda/{mmq,mmq-load-tiles,mmq-vec-dot}.cuh
// (MIT, Copyright (c) 2023-2026 The ggml authors; third_party/ggml-quants/LICENSE)
// and NInfer's dc9fa7a5 cp.async path. Keep the packed 144-byte row in shared
// memory: its stride already gives a bank-conflict-free ldmatrix. Decode both
// nibbles in registers and reuse the block's identical eight half2 factors.
// Every 32-value group keeps its own Q8_1 scale and sum; both additions to
// the FP32 accumulator are in the original q8_1_q8_1_mma order.
constexpr int kRows = 128, kCols = 128, kThreads = 256;
constexpr int kWords = 36;
constexpr int kStage = kWords * (kRows + kCols);
static_assert(sizeof(block_q4_K) == 4 * kWords && MMQ_TILE_Y_K == kWords);

__global__ __launch_bounds__(kThreads)
void uniform_q4k_kernel(const char* __restrict__ x, const int* __restrict__ y,
                         int blocks, int columns, float* __restrict__ out, int stride) {
#if defined(MMQ_ASYNC_TILES_AVAILABLE) && defined(TURING_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    using TileA = tile<16, 8, int>;
    using TileB = tile<8, 8, int>;
    using TileC = tile<16, 8, int>;
    constexpr int nx = 2, ny = kCols / (nx * TileC::J);
    // Keep the current weight tile in L2 across adjacent blocks. In the
    // opposite order a Glimmer FFN would traverse 71 MiB between uses.
    const int row = blockIdx.y * kRows;
    const int col = blockIdx.x * kCols;
    const int i0 = (threadIdx.y / nx) * (nx * TileC::I);
    const int j0 = (threadIdx.y % nx) * TileC::J;
    extern __shared__ int buffer[];
    const auto stage = [&](int* dst, int b) {
        ggml_cuda_mmq_stage_tile_x<GGML_TYPE_Q4_K, kRows, kThreads, 16>(
            dst, x, row * blocks + b, blocks);
    };
    // As in mul_mat_q_process_tile, alternate the two 128-value halves
    // of the activation. Staging two complete 256-value tiles exceeds Ada's
    // shared memory limit. The packed weights can stay double buffered.
    auto* act0 = buffer + 2 * kRows * kWords;
    const auto stage_half = [&](int h) {
        ggml_cuda_mmq_stage_tile_y<kCols, kThreads>(
            act0 + (h & 1) * kCols * kWords, y + (h * columns + col) * kWords);
    };
    float sum[ny][nx][TileC::ne] = {};
    stage(buffer, 0);
    stage_half(0);
    for (int b = 0; b < blocks; ++b) {
        cp_async_wait_all();
        __syncthreads();
        int* raw = buffer + (b & 1) * kRows * kWords;
        if (b + 1 < blocks) { stage(buffer + ((b + 1) & 1) * kRows * kWords, b + 1); }
        const int* a = raw + i0 * kWords;
        const int* act = act0 + j0 * kWords;
        stage_half(2 * b + 1);
        float2 dm[nx][2];
#pragma unroll
        for (int n = 0; n < nx; ++n) {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int i = n * TileA::I + TileC::get_i(2 * l);
                const auto* w = reinterpret_cast<const block_q4_K*>(a + i * kWords);
                const half2 signed_dm = w->dm * make_half2(1.0f, -1.0f);
                dm[n][l] = __half22float2(signed_dm * make_half2(w->scales[0] & 63,
                                                                  w->scales[4] & 63));
            }
        }
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            if (pair == 2) {
                cp_async_wait_all();
                __syncthreads();
                if (b + 1 < blocks) { stage_half(2 * b + 2); }
            }
            TileA packed[nx];
#pragma unroll
            for (int n = 0; n < nx; ++n) {
                load_ldmatrix(packed[n], a + n * TileA::I * kWords + 4 + pair * 8, kWords);
            }
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                TileA weights[nx];
#pragma unroll
                for (int n = 0; n < nx; ++n) {
#pragma unroll
                    for (int l = 0; l < TileA::ne; ++l) {
                        weights[n].x[l] = (packed[n].x[l] >> (4 * hi)) & 0x0f0f0f0f;
                    }
                }
                const int slice = (pair % 2) * 2 + hi;
#pragma unroll
                for (int j = 0; j < ny; ++j) {
                    const int* yj = act + (pair / 2 * kCols + j * nx * TileC::J) * kWords;
                    TileB B;
                    load_ldmatrix(B, yj + 4 + slice * 8, kWords);
                    float2 ds[2];
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        ds[l] = __half22float2(reinterpret_cast<const half2*>(yj)[
                            TileC::get_j(l) * kWords + slice]);
                    }
#pragma unroll
                    for (int n = 0; n < nx; ++n) {
                        TileC C;
                        mma(C, weights[n], B);
#pragma unroll
                        for (int l = 0; l < TileC::ne; ++l) {
                            sum[j][n][l] += dm[n][l/2].x * ds[l%2].x * C.x[l];
                            sum[j][n][l] += dm[n][l/2].y * ds[l%2].y;
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ny; ++j) {
#pragma unroll
        for (int n = 0; n < nx; ++n) {
#pragma unroll
            for (int l = 0; l < TileC::ne; ++l) {
                const int c = col + j0 + j * nx * TileC::J + TileC::get_j(l);
                const int r = row + i0 + n * TileC::I + TileC::get_i(l);
                out[c * stride + r] = sum[j][n][l];
            }
        }
    }
#endif
}

} // namespace

bool uniform_q4k_fits(int rows, int k, int columns) {
    const auto& device = detail::device_facts();
    if (device.cc != GGML_CUDA_CC_ADA_LOVELACE || !ggml_cuda_mmq_async_tiles_available(device.cc) ||
        columns < kCols || columns % kCols || rows % kRows || k % 512 ||
        device.shared_per_block_optin < 2 * kStage * sizeof(int) ||
        matrix_shares_scales(static_cast<GgmlType>(GGML_TYPE_Q4_K), columns)) { return false; }
    const auto launch = detail::select_matrix_launch<GGML_TYPE_Q4_K>(rows, columns, 16, k);
    return !launch.fixup;
}

void uniform_q4k_matrix(const void* weight, int rows, int k, const void* activation,
                        int columns, float* out, int stride, cudaStream_t stream) {
    constexpr int bytes = 2 * kStage * sizeof(int);
    raise_dynamic_shared_memory(uniform_q4k_kernel, bytes);
    uniform_q4k_kernel<<<dim3(columns / kCols, rows / kRows), dim3(32, kThreads / 32),
                         bytes, stream>>>(static_cast<const char*>(weight),
                                           static_cast<const int*>(activation), k / 256,
                                           columns, out, stride);
    detail::check(cudaGetLastError(), "uniform Q4_K matrix product");
}

} // namespace ninfer::ops::gguf
