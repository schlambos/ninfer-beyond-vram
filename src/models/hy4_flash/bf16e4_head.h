#pragma once

// Lossless 12-bit + rare-overflow BF16E4 compression and fused GEMV for text/output_head.
// Adapted from NeoXider/llm-compression-measurements (commit 72cf137cb, MIT, poc/bf16_gemv_bench.cu)
// with per-32-weight base exponents, 128B-aligned warp-coalesced layout, zero-escape warp fast path,
// and tiled bit-exact BF16 unpack fallback for wide scoring/prefill (T > 8).

#include "core/device_buffer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>

namespace ninfer::models::hy4_flash {

struct Bf16E4HeadSource {
    std::filesystem::path file_path;
    std::uint64_t file_offset = 0;
    std::uint64_t total_bytes = 0;
    int rows                  = 0;
    int cols                  = 0;
    [[nodiscard]] bool valid() const noexcept { return total_bytes > 0 && rows > 0 && cols > 0; }
};

class Bf16E4Head {
public:
    Bf16E4Head() = default;
    ~Bf16E4Head() = default;
    Bf16E4Head(Bf16E4Head&&) noexcept = default;
    Bf16E4Head& operator=(Bf16E4Head&&) noexcept = default;
    Bf16E4Head(const Bf16E4Head&) = delete;
    Bf16E4Head& operator=(const Bf16E4Head&) = delete;

    // Streams raw BF16 rows from `src`, compresses into 128B-aligned BF16E4 on device,
    // verifies 100% bit-exact round-trip on GPU (throws on any single-bit mismatch), and
    // frees all temporary staging buffers before returning.
    [[nodiscard]] static Bf16E4Head pack_from_source(const Bf16E4HeadSource& src,
                                                     cudaStream_t stream);

    [[nodiscard]] bool valid() const noexcept { return rows_ > 0 && cols_ > 0 && d_packed_.p != nullptr; }
    [[nodiscard]] int rows() const noexcept { return rows_; }
    [[nodiscard]] int cols() const noexcept { return cols_; }
    [[nodiscard]] int row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] std::uint64_t raw_bytes() const noexcept {
        return std::uint64_t(rows_) * std::uint64_t(cols_) * 2ULL;
    }
    [[nodiscard]] std::uint64_t escape_count() const noexcept { return escape_count_; }

    // Fused GEMV for T in [1..8]: out[t][r] = sum_k W[r][k] * x[t][k] (FP32 accumulation).
    void gemv_bf16(const __nv_bfloat16* x, int T, __nv_bfloat16* out, cudaStream_t stream) const;
    void gemv_f32(const __nv_bfloat16* x, int T, float* out, cudaStream_t stream) const;

    // Exact bit-for-bit unpack of rows [row_start, row_start + row_count) into dense BF16 [row_count][cols].
    void unpack_rows(int row_start, int row_count, __nv_bfloat16* out_bf16,
                     cudaStream_t stream) const;

private:
    DeviceBuffer d_packed_;
    DeviceBuffer d_ovf_;
    int rows_                   = 0;
    int cols_                   = 0;
    int row_bytes_              = 0;
    std::uint64_t vram_bytes_   = 0;
    std::uint64_t escape_count_ = 0;
};

} // namespace ninfer::models::hy4_flash
