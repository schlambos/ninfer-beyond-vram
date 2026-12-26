#pragma once

// AW1 Glimmer: a tiled CPU product of Q4_K matrices for decode and multi-column verification
// widths, with the bits of ops::gguf_cpu_rows (and so of the GPU's vector kernels) for every column.
//
// gguf_cpu_rows takes one row at a time and, for each of its blocks, re-reads every token's
// activation, then reduces each slice's eight dot lanes horizontally. At 8 or more columns that
// activation traffic from L2 bounds it (measured on an i9-14900HX: 6.6 ms a Glimmer layer at 8
// columns, 13 ms at 16, against 3.45 ms at one, which the memory bounds). This product:
//
//  - repacks each row's 128 code bytes per block (q4k_tiled_repack) so that the eight 32-bit lanes
//    of a dot-product register hold the eight slices of the block: lane s of code vector k is
//    values 4k..4k+3 of slice s, the low nibbles vector 2j and the high nibbles 2j + 1 of byte
//    vector j. Eight vpdpbusd (or maddubs + madd) over k leave every slice's whole integer dot in
//    its own lane, with no horizontal reduction. The activation is interleaved the same way.
//  - tiles four rows by two tokens in registers, so one activation load feeds four rows and one
//    weight load two tokens, and runs K in chunks whose activation for every token stays in L1,
//    over sub-blocks of sixteen rows whose FP32 partials stay in L1/L2.
//
// The arithmetic per slice is gguf_cpu_rows' Minimum form, each step rounded and in its order:
// p = ((d * sc) * a) * float(dot) - (dmin * m) * s, added to lane (slice mod 32) of the row's 32
// partial sums in increasing slice order, which then meet as a warp's butterfly does. Integer dots
// do not depend on their order. Built without floating-point contraction.

#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Whether this CPU runs the tiled product (AVX2 with FMA and F16C; AVX-VNNI where present).
[[nodiscard]] bool q4k_tiled_available() noexcept;

// The repacked bytes of `blocks` consecutive Q4_K blocks (144 bytes each, the same size): each
// block's 16-byte header as stored, then its codes in the tiled order.
void q4k_tiled_repack(const std::uint8_t* src, std::uint8_t* dst, std::size_t blocks) noexcept;

// Token t's q8_1 codes of `x` (gguf_cpu_rows' layout) in the tiled order: tokens * x.k() bytes.
void q4k_tiled_interleave(const GgufCpuActivation& x, std::int8_t* out) noexcept;

// The floats rows [row_begin, row_end) of a call need in `scratch`.
[[nodiscard]] std::size_t q4k_tiled_scratch_floats(int tokens) noexcept;

// y[t * y_stride + r] = row r . x[t] for rows [row_begin, row_end) and every token of x, the
// rows' bytes repacked (`w.data`) and the codes interleaved (`codes`). The bits of gguf_cpu_rows.
void q4k_tiled_rows(const GgufCpuMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch) noexcept;

} // namespace ninfer::ops
