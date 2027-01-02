#pragma once

// The forward pass of InfiX-V1-preview over a loaded Model: one sequence per slot, prompt chunks
// and single-token decode steps. BF16 residual rows match the reference's rounding boundaries;
// full attention uses linear BF16 planes, sliding attention uses bounded BF16 rings.
// Routed MXFP4 experts run through ExpertDelivery's pointer tables when
// the model keeps them off the GPU.

#include "core/device.h"
#include <cuda_bf16.h>
#include "core/device_buffer.h"
#include "core/decode_graph.h"
#include "core/growable_region.h"
#include "models/dspine/runtime.h"
#include "core/expert_delivery.h"
#include "core/tensor.h"
#include "models/infix_v1/model.h"
#include "models/score_rows.h"
#include "models/expert_profile.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::infix_v1 {

struct ExecutorOptions {
    std::uint32_t max_context   = 4096;
    std::uint32_t prefill_chunk = 256;
    std::uint32_t sequences     = 1;
    std::uint32_t max_logit_rows = 4;
    std::optional<std::uint64_t> expert_cache_bytes;
    std::uint64_t expert_keep_free_bytes = 256ULL << 20;
    bool checkpoints = false;
    std::uint32_t lookup_tokens = 0;
    std::uint32_t draft_tokens = 0;
    std::filesystem::path draft_model;
    bool cuda_graphs = false;
    ExpertDiskReads expert_disk{};
    std::optional<ExpertRouteCounts> expert_profile;
};

struct PromptPiece {
    std::uint32_t sequence;
    std::span<const std::int32_t> tokens;
    bool logits;
};
struct SequenceSnapshot {
    std::uint32_t position = 0;
};

struct ExecutorMemory {
    std::uint64_t kv_backed_bytes = 0, drafter_bytes = 0;
    std::uint32_t kv_pages = 0, kv_page_positions = 0;
    std::uint64_t kv_bytes         = 0;
    std::uint64_t workspace_bytes  = 0;
    std::uint64_t logits_bytes     = 0;
    std::uint64_t weights_bytes    = 0;
    ExpertDeliveryMemory experts{};
};

class Executor {
public:
    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    [[nodiscard]] const Model& model() const noexcept { return model_; }

    static constexpr std::uint32_t kMaxLogitRows = 256;
    void reset(std::uint32_t sequence, bool keep_pages = false);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    [[nodiscard]] ExecutorMemory rank_memory(std::size_t) const { return memory(); }
    [[nodiscard]] bool paged_kv() const { return false; }
    [[nodiscard]] std::uint32_t kv_pool_pages() const { return 0; }
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t, std::uint32_t) const { return 0; }
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t) const { return 0; }
    bool reserve_pages(std::uint32_t, std::uint32_t) { return true; }
    void trim_pages(std::uint32_t, std::uint32_t) {}
    [[nodiscard]] cudaStream_t head_stream() const { return stream_; }
    [[nodiscard]] std::uint32_t prompt_step() const { return options_.prefill_chunk; }
    [[nodiscard]] std::uint32_t draft_tokens() const { return options_.draft_tokens; }
    [[nodiscard]] std::uint32_t verify_tokens() const {
        return std::max(options_.draft_tokens, options_.lookup_tokens);
    }
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> configs);
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    void forward_pieces(std::span<const PromptPiece> pieces);
    void forward_branches(std::uint32_t, std::span<const std::int32_t>,
                          std::span<const std::uint32_t>);
    void verify(std::span<const std::uint32_t>, std::span<const std::int32_t>,
                std::span<const std::uint32_t>);
    void commit(std::span<const std::uint32_t>, std::span<const std::uint32_t>);
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
               std::size_t first_row, const LogitRows& take);
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& snap);
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t from) const;
    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t) const { return 0; }
    std::uint32_t take_image_floor(std::uint32_t) { return 0; }
    SequenceSnapshot save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                std::span<std::byte* const> pages, std::size_t page_bytes,
                                std::size_t first_page);
    void load_image(std::uint32_t sequence, const SequenceSnapshot& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);

    // Runs up to prefill_chunk tokens (longer spans in chunks) at the sequence's next positions and
    // leaves the logits of the last `logit_rows` tokens in logits_data() (BF16 [logit_rows][vocab]).
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows);

    [[nodiscard]] const __nv_bfloat16* logits_data() const noexcept {
        return static_cast<const __nv_bfloat16*>(logits_.p);
    }
    [[nodiscard]] std::uint32_t logit_rows() const noexcept { return logit_rows_; }
    [[nodiscard]] std::uint32_t vocab() const noexcept { return int(model_.config().vocab_size); }

    void synchronize() const;
    void check_experts() const;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertDeliveryMemory expert_memory() const noexcept;
    [[nodiscard]] std::string expert_description() const;
    [[nodiscard]] const ExpertDelivery* delivery() const noexcept { return delivery_.get(); }

private:
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool snapshot = false);
    void copy_rings(bool save);
    void load_drafter();
    struct LayerCache {
        DeviceBuffer k, v, saved_k, saved_v;
        int slots = 0, ring = 0, window = 0;
        int kv_heads = 0, qk_dim = 0, v_dim = 0;
        std::int64_t k_head_stride = 0, k_seq_stride = 0, v_head_stride = 0, v_seq_stride = 0;
        DeviceBuffer tables; // [4][experts] pointers (device-resident experts only)
    };

    void process_chunk(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t start_pos, std::uint32_t logit_rows);
    void* alloc(std::size_t bytes);

    const Model& model_;
    DeviceContext& device_;
    ExecutorOptions options_;
    cudaStream_t stream_ = nullptr;
    void* cublas_        = nullptr;
    std::vector<std::uint32_t> positions_;
    std::vector<LayerCache> cache_;
    std::unique_ptr<WorkspaceArena> workspace_;
    std::size_t workspace_bytes_ = 0;
    std::uint64_t kv_bytes_      = 0;
    DeviceBuffer logits_;
    std::uint32_t logit_rows_    = 0;
    int max_rows_                = 0;
    DeviceBuffer d_tokens_, d_positions_, d_sequences_;
    DeviceBuffer counts_, starts_, sorted_pairs_, ids_, weights_f_;
    DeviceBuffer products_;
    GrowableRegion elastic_products_;
    std::size_t decode_bytes_ = 0;
    DeviceBuffer probabilities_, subset_counts_;
    cudaEvent_t bank_done_[2]{};
    std::map<int, DecodeGraphExecutable> graphs_;
    dflash2::Config draft_config_;
    std::vector<DeviceBuffer> draft_weights_;
    DeviceBuffer draft_embedding_;
    std::unique_ptr<dspine::Runtime> spine_;
    std::uint32_t verifying_ = 0;
    std::unique_ptr<ExpertDelivery> delivery_;
    ExpertDeliveryStats startup_stats_{};
    std::vector<DeviceBuffer> resident_tables_;
};

} // namespace ninfer::models::infix_v1
