#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_a16_rows.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/common/device_tier.h"

namespace ninfer::ops::detail {
namespace {

// q8_a16_rows_block's register loads and exact INT8 conversion, with the
// two-way K split, lane assignment, scaled FMAs and final reduction of
// q8_a16_simt_kernel<SimtR4T4W2G16S2>. A full DFlash verification has four
// columns. The Agnes projections have no partial 256-input phase per warp.
template <int K, class Output>
__global__ void q8_verify_rows(Q8LinearOperands a, Output output) {
    using Schedule = q8_instances::SimtR4T4W2G16S2;
    constexpr int R = Schedule::kBlockRows, T = Schedule::kBlockTokens;
    constexpr int W = Schedule::kWarpsPerRow;
    static_assert(W == 2 && K % (W * 256) == 0);
    __shared__ float partial[R][W][T];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int local_row = warp / W, split = warp % W;
    const int row = int(blockIdx.x) * R + local_row;
    const int begin = split * (K / W) + lane * 8;
    const auto group = std::int64_t(row) * a.padded_k + begin;
    const auto* codes = a.codes + group;
    const auto* scales = a.scales + (group / 32) * 2;
    float acc[T] = {};
    pdl::arch_wait_release();
    const auto* xs = pdl::arch_coherent(a.x) + begin;
#pragma unroll
    for (int k = 0; k < K / W; k += 256) {
        const uint2 packed = load_vec<uint2>(codes + k);
        const auto bits = q8_rows_load_scale(scales + (k / 32) * 2);
        const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
        float w[8];
        q8_rows_decode(make_uint4(packed.x, packed.y, 0, 0), 0, w);
#pragma unroll
        for (auto& v : w) { v *= scale; }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 values = load_vec<uint4>(xs + t * K + k);
            const unsigned words[] = {values.x, values.y, values.z, values.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = bf16x2_bits_to_float2(words[j]);
                acc[t] = fmaf(w[2 * j], x.x, acc[t]);
                acc[t] = fmaf(w[2 * j + 1], x.y, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (!lane) { partial[local_row][split][t] = sum; }
    }
    __syncthreads();
    if (!split && !lane) {
        float sums[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            sums[t] = partial[local_row][0][t] + partial[local_row][1][t];
        }
        linear_finish_row(output, LinearIdentityEpilogue{}, row, 0, sums, T);
    }
}

template <class Output>
void verify_or_simt(const Tensor& x, const Weight& w, Output output, cudaStream_t stream) {
    using Schedule = q8_instances::SimtR4T4W2G16S2;
    const auto a = q8_linear_operands(x, w);
    if (a.rows % Schedule::kBlockRows != 0 ||
        (a.k != 2560 && !(a.k == 6144 && a.rows == 2560))) {
        return launch_q8_a16_simt<Schedule>(a, output, LinearIdentityEpilogue{}, stream);
    }
    validate_q8_operands(a);
    pdl::launch_arch(dim3(a.rows / Schedule::kBlockRows), dim3(Schedule::kThreads), 0, stream,
                     a.k == 2560 ? q8_verify_rows<2560, Output> : q8_verify_rows<6144, Output>,
                     a, output);
    CUDA_CHECK(cudaGetLastError());
}

void verify_q8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (out.dtype == DType::FP32) {
        return verify_or_simt(x, w, LinearFp32Output{static_cast<float*>(out.data), w.n}, stream);
    }
    verify_or_simt(x, w, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n}, stream);
}

// The runtime-shape routes of a product no shape table names, such as a tensor-parallel rank's
// share of a projection: unified templates whose rows and K come from the operands. A BF16 result
// takes the instances the shape tables use; an FP32 result (a rank's partial sum) the same
// schedules writing FP32.

template <class Schedule>
void mma_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_mma<Schedule>(q8_linear_operands(x, w),
        LinearFp32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void simt_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_simt<Schedule>(q8_linear_operands(x, w),
        LinearFp32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void sliced_k_mma_fp32(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_sliced_k_mma<Schedule>(q8_linear_operands(x, w),
        LinearFp32Output{static_cast<float*>(out.data), w.n}, LinearIdentityEpilogue{}, stream);
}

} // namespace

Q8Launch select_q8_general_launch(std::int32_t tokens, DType out) {
    using namespace q8_instances;
    if (tokens == 4 && current_device_tier() == DeviceTier::Ampere) { return verify_q8; }
    if (out == DType::FP32) {
        if (tokens <= 4) return simt_fp32<SimtR4T4W2G16S2>;
        if (tokens <= 16) return sliced_k_mma_fp32<SlicedR16T16W4S2>;
        if (tokens <= 32) return sliced_k_mma_fp32<SlicedR16T32W4S2>;
        if (tokens <= 64) return mma_fp32<MmaR32T64>;
        return mma_fp32<MmaR64T128>;
    }
    if (tokens <= 4) {
        // A Blackwell card takes blocks of eight rows: the grid of a 2048-wide projection then
        // fits the card at once, so the kernel after it reads its weights beside it
        // (core/pdl_arch.cuh). Qwen4-35B-A3B on an RTX 5090: 0.6% a token at one column, 0.9-1.5%
        // a drafted round; the sums differ from the four-row blocks' in their order.
        return current_device_tier() == DeviceTier::Blackwell ? launch_q8_a16_simt_r8_t4
                                                              : launch_q8_a16_simt_r4_t4_w2_g16_s2;
    }
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    return launch_q8_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
