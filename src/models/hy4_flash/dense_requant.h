#pragma once

// Opt-in load-time requantization for Hy4-Flash dense Q8_0 matrices and BF16 output_head.
//
// Reuse / attribution:
// - Deferred load-time streaming requantization pattern adapted from Matt's
//   schlambos/ninfer-nemochonk-3090 commit 3b5e0162b (--dense-bits, Apache-2.0) and
//   bf16e4_head.cu (Apache-2.0, posix_fadvise page-cache eviction).
// - Exact GGUF block_q6_K (make_qx_quants + quantize_row_q6_K_ref) and block_q8_0
//   (quantize_row_q8_0_ref) quantizers ported from llama.cpp/ggml/src/ggml-quants.c (MIT).
//
// Controlled via opt-in environment variables (both default to 0 / disabled):
// - NINFER_HY4_DENSE_Q6K=0|1|2:
//     0: disabled (default)
//     1: requantize attention/{gate,output}, moe/{shared_gate,shared_up,shared_down},
//        and dense mlp/{gate,up,down} from GGUF Q8_0 -> GGUF Q6_K (~1,001 MiB VRAM saved)
//     2: level 1 + attention/q_b and moe/{routed_down,routed_up} (~1,230 MiB VRAM saved)
// - NINFER_HY4_HEAD_QUANT=0|q8_0|q6_k:
//     0: disabled (default; uses existing BF16E4 lossless head)
//     q8_0: requantize text/output_head BF16 -> GGUF Q8_0 (376.1 MiB vs 545.8 MiB BF16E4)
//     q6_k: requantize text/output_head BF16 -> GGUF Q6_K (290.4 MiB vs 545.8 MiB BF16E4)

#include "core/qtype.h"
#include "models/qwen3_5/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ninfer::models::hy4_flash {

using qwen3_5::WeightId;

inline constexpr std::size_t kRequantWeightTag = std::size_t{1} << 62;

[[nodiscard]] inline bool is_requant_weight_id(WeightId id) noexcept {
    return id.index != std::numeric_limits<std::size_t>::max() &&
           (id.index & kRequantWeightTag) != 0;
}

[[nodiscard]] inline std::size_t requant_weight_index(WeightId id) noexcept {
    return id.index & ~kRequantWeightTag;
}

[[nodiscard]] inline WeightId make_requant_weight_id(std::size_t idx) noexcept {
    return WeightId{kRequantWeightTag | idx};
}

enum class HeadQuantMode : int {
    None = 0,
    Q8_0 = 1,
    Q6_K = 2,
};

[[nodiscard]] int dense_q6k_level() noexcept;
[[nodiscard]] HeadQuantMode head_quant_mode() noexcept;
[[nodiscard]] QType head_quant_qtype(HeadQuantMode mode) noexcept;
[[nodiscard]] const char* head_quant_name(HeadQuantMode mode) noexcept;

struct RequantSource {
    std::string name;
    std::filesystem::path file_path;
    std::uint64_t file_offset = 0;
    std::uint64_t src_bytes   = 0;
    QType src_qtype           = QType::GGUF_Q8_0;
    QType dst_qtype           = QType::GGUF_Q6_K;
    std::int32_t rows         = 0;
    std::int32_t cols         = 0;
};

struct RequantMatrix {
    std::string name;
    QType qtype             = QType::GGUF_Q6_K;
    std::int32_t rows       = 0;
    std::int32_t cols       = 0;
    std::int64_t row_bytes  = 0;
    std::byte* device_ptr   = nullptr;
    std::size_t device_bytes = 0;
};

class DenseRequantPool {
public:
    DenseRequantPool() = default;
    ~DenseRequantPool();
    DenseRequantPool(const DenseRequantPool&)            = delete;
    DenseRequantPool& operator=(const DenseRequantPool&) = delete;
    DenseRequantPool(DenseRequantPool&& other) noexcept;
    DenseRequantPool& operator=(DenseRequantPool&& other) noexcept;

    static DenseRequantPool pack_all(const std::vector<RequantSource>& sources);

    [[nodiscard]] bool empty() const noexcept { return matrices_.empty(); }
    [[nodiscard]] std::size_t count() const noexcept { return matrices_.size(); }
    [[nodiscard]] std::size_t total_device_bytes() const noexcept { return total_bytes_; }
    [[nodiscard]] const RequantMatrix& at(std::size_t idx) const { return matrices_.at(idx); }

private:
    std::byte* device_base_ = nullptr;
    std::size_t total_bytes_ = 0;
    std::vector<RequantMatrix> matrices_;
};

} // namespace ninfer::models::hy4_flash
