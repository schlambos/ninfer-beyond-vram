#pragma once

// AW1 Glimmer M3 (track A): a lossless compact execution view of Q4_K matrices for the tiled CPU
// product, and the tile itself over that view.
//
// A stored Q4_K block is 144 bytes: an FP16 scale d, an FP16 minimum dmin, twelve bytes of packed
// 6-bit scales and minimums for the block's eight 32-value slices, and 128 bytes of 4-bit codes.
// A full census of the pinned target GGUF (tests/models/muse_glimmer_aw1/q4k_census.cpp, all
// 108,802,304 Q4_K blocks) found that in EVERY block the eight unpacked scale integers are equal
// to one another and the eight minimum integers likewise: 0 exceptions over the 52 x 3 FFN
// matrices (80,990,208 blocks), the attention matrices, the head and the token table. The scale
// need not equal the minimum.
//
// That structure is what these layouts exploit. Every layout keeps the 128 code bytes untouched
// and in the tiled order; only a block's 16-byte header changes:
//
//   Interleaved144  the header as stored, in front of the codes (the M2 layout, the control)
//   Split144        the same header in a stream of its own, the codes in a 64-byte-aligned stream
//   Split136        two precomputed FP32 factors (d*sc, dmin*m) instead of the header: the
//                   product's bits, not the header's bytes
//   Split134        d, dmin (FP16) and one packed scale/minimum pair: 6 bytes, byte-exact
//   Split132        d_lo, dmin_lo and a 16-bit index of (d_hi, dmin_hi, sc, m): 4 bytes, byte-exact
//                   through a per-matrix table
//
// Split134 and Split132 recover the stored header bit for bit, so they are storage formats as well
// as execution views; Split136 is an execution view only and needs the original blocks kept.
// Split134 and Split132 need a uniform block: q4k_compact_repack reports how many blocks of a
// matrix are not, and the caller keeps such a matrix on the 144-byte layouts.
//
// The arithmetic is unchanged: a uniform block's factors are the broadcast of what the eight-lane
// decode computed, and the eight activation scales, the eight activation sums and the 32 lanes a
// row accumulates are untouched.
//
// This is not Meta's fractional INT4 format. `src/core/fractional_q4.cuh`'s FractionalQ4Block is
// also 132 bytes, but its arithmetic is (q + offset) * scale with a fractional FP16 offset, and
// the census found only 10.0% of the FFN blocks have both A = d*sc and -B/A exactly representable
// in FP16. Split132 is a different, reversible encoding of the stored Q4_K header.

#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

enum class Q4KTiledError {
    None,
    TruncatedSource,
    DestinationTooSmall,
    TooManyTuples,
    NonUniform,
    InvalidArgument,
};

enum class Q4KTiledLayout {
    Interleaved144,
    Split144,
    Split136,
    Split134,
    Split132,
};

// The bytes per block of each stream, and whether the layout recovers the stored header.
struct Q4KTiledLayoutInfo {
    int code_stride = 144; // bytes from a block's codes to the next block's
    int meta_stride = 144; // bytes from a block's header to the next block's
    int code_offset = 16;  // where a block's codes start in Interleaved144
    bool reversible = true;
    bool needs_uniform = false;
};

[[nodiscard]] Q4KTiledLayoutInfo q4k_tiled_layout_info(Q4KTiledLayout layout) noexcept;
// Bytes a CPU product reads for one block in this layout (the Split132 table is separate).
[[nodiscard]] int q4k_tiled_block_bytes(Q4KTiledLayout layout) noexcept;

// A repacked matrix: where each row's blocks keep their codes and their headers.
struct Q4KTiledMatrix {
    const std::uint8_t* codes = nullptr;    // codes + index(r, g) * code_stride
    const std::uint8_t* meta  = nullptr;    // meta  + index(r, g) * meta_stride
    const std::uint32_t* table = nullptr;   // Split132: (d_hi << 24) | (dmin_hi << 16) | (sc << 8) | m
    int rows = 0, k = 0, blocks = 0;        // blocks: per row
    int code_stride = 144, meta_stride = 144;
    Q4KTiledLayout layout = Q4KTiledLayout::Interleaved144;
    static constexpr int panel = 8;
    bool panelled = false; // [row / panel][block][row % panel] instead of [row][block]

    [[nodiscard]] std::size_t index(int row, int block) const noexcept {
        if (!panelled) { return std::size_t(row) * blocks + block; }
        return std::size_t(row / panel * panel) * blocks + block * panel + row % panel;
    }
};

// Restores one complete stored 144-byte block, including its header and original code order.
// Returns false for an invalid view/range/buffer or for Split136, which is not reversible.
bool q4k_tiled_restore_block(const Q4KTiledMatrix& w, int row, int block,
                             std::uint8_t* out, std::size_t out_bytes) noexcept;

// The M2 view of a buffer q4k_tiled_repack filled (144-byte blocks, header then codes).
[[nodiscard]] Q4KTiledMatrix q4k_tiled_view(const std::uint8_t* repacked, int rows, int k) noexcept;

// What a repack wrote, and what it could not write.
struct Q4KTiledRepack {
    std::size_t code_bytes = 0;    // the 64-byte-aligned code stream
    std::size_t meta_bytes = 0;    // the header stream
    std::size_t table_entries = 0; // Split132
    std::uint64_t nonuniform = 0;  // blocks whose eight scales or eight minimums differ
    bool fits = true;              // false: the table or the stream was too small
    Q4KTiledError error = Q4KTiledError::None;
};

// Checked repack for storage/validation callers. No source or destination byte is read or written
// until the source length and destination capacities have been validated.
Q4KTiledRepack q4k_tiled_repack_checked(const std::uint8_t* src, std::size_t src_bytes,
                                        std::uint8_t* codes, std::size_t codes_bytes,
                                        std::uint8_t* meta, std::size_t meta_bytes,
                                        std::uint32_t* table, std::size_t table_capacity,
                                        std::size_t blocks, Q4KTiledLayout layout) noexcept;


// Repacks `blocks` consecutive stored Q4_K blocks (144 bytes each) of one matrix.
//
// Interleaved144 writes `blocks` * 144 bytes into `codes` (meta is unused and must equal codes).
// Every other layout writes `blocks` * 128 code bytes into `codes` and `blocks` * meta_stride
// bytes into `meta`; Split132 also fills `table` (at most `table_capacity` entries, indices in
// ascending first-seen order) and returns fits = false when the matrix has more distinct
// (d_hi, dmin_hi, sc, m) tuples than that.
Q4KTiledRepack q4k_tiled_repack_layout(const std::uint8_t* src, std::uint8_t* codes,
                                       std::uint8_t* meta, std::uint32_t* table,
                                       std::size_t table_capacity, std::size_t blocks,
                                       Q4KTiledLayout layout) noexcept;

// The same over a range of `blocks` blocks whose Split132 tuple table is already built
// (q4k_tiled_tuple_table): several threads repack disjoint ranges of one matrix at once.
// Nonzero panel_blocks is the number of blocks in one row, for whole panels of split rows.
Q4KTiledRepack q4k_tiled_repack_range(const std::uint8_t* src, std::uint8_t* codes,
                                      std::uint8_t* meta, const std::uint32_t* table,
                                      std::size_t table_entries, std::size_t blocks,
                                      Q4KTiledLayout layout, int panel_blocks = 0) noexcept;

// The table Split132 needs for `blocks` stored blocks: its entries ascending by tuple value (so a
// range finds its index by a binary search) and their number.
std::size_t q4k_tiled_tuple_table(const std::uint8_t* src, std::size_t blocks,
                                  std::uint32_t* table, std::size_t capacity,
                                  std::uint64_t* nonuniform) noexcept;

// Recovers the stored 16-byte header of block `block` of a repacked matrix.
void q4k_tiled_header(const Q4KTiledMatrix& w, int row, int block, std::uint8_t* out) noexcept;

// Whether this CPU runs the tiled product (AVX2 with FMA and F16C; AVX-VNNI where present).
[[nodiscard]] bool q4k_tiled_available() noexcept;

// The repacked bytes of `blocks` consecutive Q4_K blocks (144 bytes each, the same size): each
// block's 16-byte header as stored, then its codes in the tiled order.
void q4k_tiled_repack(const std::uint8_t* src, std::uint8_t* dst, std::size_t blocks) noexcept;

// The q8_1 codes of `x` in tiled order [block][token][256]: tokens * x.k() bytes.
void q4k_tiled_interleave(const GgufCpuActivation& x, std::int8_t* out) noexcept;

// The floats rows [row_begin, row_end) of a call need in `scratch`.
[[nodiscard]] std::size_t q4k_tiled_scratch_floats(int tokens) noexcept;

// y[t * y_stride + r] = row r . x[t] for rows [row_begin, row_end) and every token of x, over the
// repacked matrix `w` and the interleaved activation `codes`. The bits of gguf_cpu_rows.
// Set block_major only for load_q4k_tiles (scale and sum planes in the codes' order).
void q4k_tiled_rows(const Q4KTiledMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch, bool block_major = false) noexcept;
// M2 compatibility: a buffer filled by q4k_tiled_repack is the Interleaved144 view.
void q4k_tiled_rows(const GgufCpuMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch) noexcept;

} // namespace ninfer::ops
