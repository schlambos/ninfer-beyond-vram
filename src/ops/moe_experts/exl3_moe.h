#pragma once
// EXL3 mul1 routed experts on the GPU (adapted from Basalt-4090's MIT-licensed exl3 kernels, which
// follow ExLlamaV3's mul1 trellis layout/codebook). One blob per matrix per expert: [codes|suh|svh].
#include "core/qtype.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

[[nodiscard]] bool exl3_moe_type_supported(QType format) noexcept;

// Scratch bytes (256-aligned) for a call of `pairs` entries with `experts` bank entries.
[[nodiscard]] std::size_t exl3_moe_scratch_bytes(int pairs, int experts, int hidden, int width);

// When fixed_out != nullptr && weights != nullptr, accumulates weighted 2^-32 fixed-point products
// directly into fixed_out[tok][hidden] (skipping rows_out and expert_sum_kernel). Otherwise writes
// rows_out[sorted[i]][hidden].
void exl3_moe_grouped(int hidden, int width, int top, int experts, QType gate_type, QType up_type,
                      QType down_type, const void* const* gate_table, const void* const* up_table,
                      const void* const* down_table, const int32_t* bounds, const int32_t* sorted,
                      const int32_t* active, const int32_t* active_count, int pairs,
                      const void* x_bf16, float* rows_out, unsigned long long* fixed_out,
                      const float* weights, void* scratch, cudaStream_t stream);

} // namespace ninfer::ops
