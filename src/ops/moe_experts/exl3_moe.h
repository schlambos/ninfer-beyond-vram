#pragma once
// EXL3 mul1 routed experts on the GPU (adapted from Basalt-4090's MIT-licensed exl3 kernels, which
// follow ExLlamaV3's mul1 trellis layout/codebook). One blob per matrix per expert: [codes|suh|svh].
#include "core/qtype.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

[[nodiscard]] bool exl3_moe_type_supported(QType format) noexcept;

// Scratch bytes (256-aligned) for a decode/small-batch grouped call.
[[nodiscard]] std::size_t exl3_moe_scratch_bytes(int pairs, int experts, int hidden, int width);

// Scratch bytes (256-aligned) for dual-stream FP16 dequant + cuBLAS GEMM prefill over any span size.
[[nodiscard]] std::size_t exl3_moe_prefill_scratch_bytes(int hidden, int width);

// Decode / small-batch grouped EXL3 forward (bit-exact mul1).
// When fixed_out != nullptr && weights != nullptr, accumulates weighted 2^-32 fixed-point products
// directly into fixed_out[tok][hidden] (skipping rows_out and expert_sum_kernel).
void exl3_moe_grouped(int hidden, int width, int top, int experts, QType gate_type, QType up_type,
                      QType down_type, const void* const* gate_table, const void* const* up_table,
                      const void* const* down_table, const int32_t* bounds, const int32_t* sorted,
                      const int32_t* active, const int32_t* active_count, int pairs,
                      const void* x_bf16, float* rows_out, unsigned long long* fixed_out,
                      const float* weights, void* scratch, cudaStream_t stream);

// Wide-span prefill EXL3 forward: dual-stream batched exl3_dequant (DQ=8 ring, DQB=4 batch)
// overlapped with cuBLAS FP16 Tensor Core GEMMs + SwiGLU + weighted scatter-add.
// Writes to fixed_out (2^-32 atomicAdd) if fixed_out != nullptr, else to fp32_out (zeroed then atomicAdd).
void exl3_moe_prefill_fp16(int hidden, int width, int top, int experts, QType gate_type,
                           QType up_type, QType down_type, const void* const* gate_table,
                           const void* const* up_table, const void* const* down_table,
                           const int32_t* bounds, const int32_t* sorted, const int32_t* active,
                           const int32_t* active_count, int tokens, const void* x_bf16,
                           const float* weights, unsigned long long* fixed_out, float* fp32_out,
                           void* scratch, cudaStream_t stream);

} // namespace ninfer::ops
