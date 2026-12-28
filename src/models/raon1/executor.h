#pragma once

// Forward, decode, speculative verification, checkpointing, and context-image serialization for
// KRAFTON Raon-1 Mini (Raon1MiniForCausalLM). Plugs directly into runtime::SequenceCore<Raon1Instance>.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/raon1/model.h"
#include "models/score_rows.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/model_enums.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::raon1 {

struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct ExecutorOptions {
    std::uint32_t max_context   = 131072;
    std::uint32_t prefill_chunk = 512;
    std::uint32_t sequences     = 1;
    bool cuda_graphs            = true;
    std::uint32_t draft_tokens  = 0;
    std::uint32_t lookup_tokens = 0;
    bool checkpoints            = true;
    bool dflash2                = false;
    bool image_blocks           = false;

    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<ExpertRouteCounts> expert_profile;
    std::optional<float> expert_dma_share;
    std::uint32_t expert_cpu_threads = 0;
    float expert_route_bias          = 0.0F;
    bool expert_route_bias_prompts   = false;
    ExpertDiskReads expert_disk{};
    bool kv_grow                     = true;
    KvCacheStorage kv_cache          = KvCacheStorage::BFloat16;
    std::uint64_t kv_page_budget_bytes = 0;
    bool share_context               = false;
    // ExpertDelivery CPU promotion & pacing options
    std::uint32_t expert_promote_misses     = 0;
    std::uint32_t expert_bg_fills_per_token = 1;
    bool expert_pace_rounds                 = false;
};

// CUPTI-free host timers of the decode and verify steps (ports of mistral5's StepHostTimings,
// schlambos/ninfer-nemochonk-3090@5735c34b5, Apache-2.0): what runtime::SequenceCore folds into
// the host_work "inter_step" counters when an executor has them.
struct StepHostTimings {
    std::uint64_t graph_launch_ns    = 0; // cudaGraphLaunch of a replayed step
    std::uint64_t graph_launch_calls = 0;
    std::uint64_t eager_launch_ns    = 0; // a step launched layer by layer (warm, uncaptured, failed)
    std::uint64_t eager_launch_calls = 0;
    std::uint64_t embed_gather_ns    = 0; // the step's tokens, positions and alphas to the device
};

// Counters of the speculative-round machinery, for the round log line.
struct RoundCounters {
    std::uint64_t graph_captures      = 0; // graphs captured and instantiated
    std::uint64_t graph_capture_ns    = 0;
    std::uint64_t graphs_failed       = 0; // keys that fell back to eager launches for good
    std::uint64_t commit_replays      = 0; // partial/full-accept RDA commits replayed from a graph
    std::uint64_t commit_eager        = 0; // the same, launched kernel by kernel
    std::uint64_t drafter_deferred    = 0; // plain-step drafter commits left for a later flush
    std::uint64_t drafter_flushes     = 0; // flushes of such commits
    std::uint64_t drafter_flush_columns = 0;
};

struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    bool logits = false;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes          = 0;
    std::uint64_t kv_backed_bytes   = 0;
    bool kv_grows                   = false;
    std::uint32_t kv_pages          = 0;
    std::uint64_t kv_page_bytes     = 0;
    std::uint32_t kv_page_positions = 0;
    std::uint64_t workspace_bytes   = 0;
    std::uint64_t drafter_bytes     = 0;
    ExpertDeliveryMemory experts;
};

struct SequenceSnapshot {
    std::uint32_t position = 0;
    float effort_alpha     = 0.05F;
    std::array<std::uint64_t, 2> lora{};
};

struct SequenceImage {
    std::uint32_t position = 0;
    float effort_alpha     = 0.05F;
    std::array<std::uint64_t, 2> lora{};
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows     = 256;
    static constexpr std::uint32_t kMaxLookupDrafts  = 16;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    [[nodiscard]] ExecutorMemory rank_memory(std::size_t rank) const;

    void reset(std::uint32_t sequence, bool keep_pages = false);
    void set_effort_alpha(std::uint32_t sequence, float alpha);
    [[nodiscard]] float effort_alpha(std::uint32_t sequence) const;
    void set_lora(std::uint32_t sequence, std::span<const float> scales,
                  std::array<std::uint64_t, 2> key);
    [[nodiscard]] std::array<std::uint64_t, 2> lora_key(std::uint32_t sequence) const;

    [[nodiscard]] bool paged_kv() const noexcept { return false; }
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept { return 0; }
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t, std::uint32_t) const { return 0; }
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t) const { return 0; }
    [[nodiscard]] bool reserve_pages(std::uint32_t, std::uint32_t) { return true; }
    void trim_pages(std::uint32_t, std::uint32_t) {}

    [[nodiscard]] std::uint64_t shared_bytes() const noexcept { return 0; }
    [[nodiscard]] std::uint32_t shared_positions() const noexcept { return 0; }
    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const;
    [[nodiscard]] std::uint32_t backed_positions(std::uint32_t sequence) const;
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;

    void warm_up();
    void check_experts() const;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    [[nodiscard]] std::string expert_cpu_description() const;
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    [[nodiscard]] std::uint32_t narrow_feed_width() const noexcept { return 8; }
    [[nodiscard]] StepHostTimings step_host_timings() const noexcept;
    [[nodiscard]] RoundCounters round_counters() const noexcept;
    // While on, a single-sequence decode() step leaves the drafter's commit of its position for
    // later: the next draft(), verify(), forward() or snapshot of the sequence commits every
    // position left in one pass (NINFER_RAON_DEFER_COMMIT=0 disables it). The runtime turns it on
    // for the rounds its policy steps plainly, where no draft comes soon to need the context.
    void defer_drafter_commits(bool on) noexcept;

    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::uint32_t state_at = 0);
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
    [[nodiscard]] std::uint32_t block_drafts() const noexcept;
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept);
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> configs = {},
               std::span<const std::int32_t> lengths        = {});

    // The proposal the last draft() call left on the device (dspine::Runtime::proposal_planes): the
    // sixteen candidate ids and proposal probabilities of each of its `steps` positions, valid
    // until the next draft() call changes `serial`. Empty before the first call or without
    // DFlash2.
    struct ProposalPlanes {
        const std::int32_t* ids = nullptr;
        const float* q          = nullptr;
        std::uint32_t steps     = 0;
        std::uint64_t serial    = 0;
    };
    [[nodiscard]] ProposalPlanes proposal_planes() const noexcept;

    [[nodiscard]] cudaStream_t head_stream() const noexcept;
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& from);
    void set_mid_span_checkpoint(std::uint32_t sequence, std::uint32_t position);
    [[nodiscard]] std::optional<SequenceSnapshot> take_mid_span_checkpoint(std::uint32_t sequence);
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

    void idle_rebalance();
    void prompt_phase(bool active, std::uint32_t reused = 0, std::uint32_t total = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::raon1
