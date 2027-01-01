#pragma once

// The forward pass of XingChen-AGI Xing4.1-Flash (Xing4_1FlashForCausalLM) over a loaded Model.
// Ported and adapted from ninfer models/hy4_flash/executor.h (854fc8542 / 5cd05f3b7).
//
// Each sequence owns an F16 compressed MLA KV latent cache ([max_ctx][576]) for all 45 layers
// and an F16 1:1 DSA indexer key cache ([max_ctx][128]) for the 12 "full" indexer layers
// (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41). Shared indexer layers reuse ONLY the selected
// token indices from the preceding full layer while maintaining independent MLA KV caches.
// Supports 1..64 sequences, prompt chunks & 1-sweep compact-bank prompt spans, elastic wide
// workspace, GPU-signaled VRAM-streaming STQ decode, pinned HostTier SLRU + async io_uring
// delivery, decode router lookahead, CPU expert share, context-lookup verification/commit,
// checkpoints, and host context images.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/expert_disk.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/score_rows.h"
#include "models/xing4_1_flash/model.h"
#include "ninfer/model_enums.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::xing4_1_flash {

struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct ExecutorOptions {
    bool image_blocks                  = false;
    bool nvfp4_a4                      = true;
    std::uint32_t max_context          = 32768;
    std::uint32_t prefill_chunk        = 1024;
    std::uint32_t sequences            = 1;
    bool cuda_graphs                   = true;
    std::uint32_t lookup_tokens        = 0;
    std::uint32_t shared_rows          = 0;
    std::uint64_t kv_page_budget_bytes = 0;
    bool checkpoints                   = true;
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<ExpertRouteCounts> expert_profile;
    std::optional<float> expert_dma_share;
    std::vector<double> expert_split;
    std::uint32_t expert_cpu_threads = 0;
    ExpertDiskReads expert_disk{};
};

struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    bool logits = false;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes          = 0;
    std::uint64_t kv_backed_bytes   = 0;
    std::uint64_t workspace_bytes   = 0;
    std::uint64_t drafter_bytes     = 0;
    std::uint32_t kv_pages          = 0;
    std::uint64_t kv_page_bytes     = 0;
    std::uint32_t kv_page_positions = 0;
    ExpertDeliveryMemory experts;
};

struct SequenceSnapshot {
    std::uint32_t position = 0;
};

struct SequenceImage {
    std::uint32_t position = 0;
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows = 256;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    [[nodiscard]] ExecutorMemory rank_memory(std::size_t rank) const noexcept;
    void reset(std::uint32_t sequence, bool keep_pages = false);
    [[nodiscard]] bool paged_kv() const noexcept;
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept;
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t sequence, std::uint32_t tokens) const;
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t sequence) const;
    [[nodiscard]] bool reserve_pages(std::uint32_t sequence, std::uint32_t tokens);
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    void warm_up();
    void check_experts() const;
    void recover();
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    [[nodiscard]] std::string expert_cpu_description() const;
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    [[nodiscard]] std::vector<std::uint32_t> expert_ends() const;

    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows);
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take);
    void forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    void forward_prompt_branches(std::uint32_t sequence, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);
    void forward_pieces(std::span<const PromptPiece> pieces);
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;

    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    [[nodiscard]] std::uint32_t verify_tokens() const noexcept;
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> accepted);

    [[nodiscard]] SequenceSnapshot snapshot(std::uint32_t sequence);
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& snap);
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const;

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page = 0);
    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t position) const;
    std::uint32_t take_image_floor(std::uint32_t sequence);
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);

    [[nodiscard]] cudaStream_t head_stream() const noexcept;

private:
    void warm_up_calls();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::xing4_1_flash
