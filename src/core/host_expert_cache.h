#pragma once

// Dynamic pinned-RAM expert cache (HostTier) with multi-size-class pools,
// THP-backed zero-copy 4 KiB-aligned O_DIRECT staging, strict VRAM exclusivity,
// and score-gated decaying-LFU+recency or fixed S3-FIFO replacement.
// S3-FIFO foundation adapted from chonk.cpp (donor-v242 5385768b:
// new/src/chonk/host-tier.{h,cpp}:270-308 & new/src/chonk/moe-cache-lru.h:345-354, MIT);
// score-gated admission & THP hugepage registration written for Hy4.1 Milestone 2.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ninfer {

struct HostExpertCacheStats {
    std::uint64_t hits             = 0;
    std::uint64_t misses           = 0;
    std::uint64_t inserts          = 0;
    std::uint64_t evictions        = 0;
    std::uint64_t ghost_hits       = 0;
    std::uint64_t rejected_inserts = 0;
    std::uint64_t vram_releases    = 0;
    std::uint64_t slots_total      = 0;
    std::uint64_t slots_used       = 0;
    std::uint64_t pinned_bytes     = 0;
    bool using_thp                 = false;
    const char* policy_name        = "score";
};

class HostExpertCache {
public:
    static constexpr std::size_t kMaxBlobs    = 4;
    static constexpr std::size_t kDirectAlign = 4096;

    // Multi-size-class constructor: each layer supplies its raw blob sizes.
    HostExpertCache(std::uint64_t budget_bytes, std::size_t max_experts,
                    std::span<const std::vector<std::uint64_t>> layer_blob_bytes);

    // Uniform constructor (single size class across all layers).
    // direct_io=false omits the 4 KiB O_DIRECT prefix bounce padding for GPU-DMA-only tiers.
    HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers, std::size_t max_experts,
                    std::span<const std::uint64_t> blob_bytes, bool direct_io = true);

    // Per-expert multi-size-class constructor (for STQ mixed bit-width experts within a layer):
    // expert_pool[layer * max_experts + expert] gives the pool index in pool_blob_bytes.
    HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers, std::size_t max_experts,
                    std::span<const std::vector<std::uint64_t>> pool_blob_bytes,
                    std::span<const std::uint64_t> pool_max_slots,
                    std::vector<std::uint8_t> expert_pool);

    ~HostExpertCache();
    HostExpertCache(const HostExpertCache&)            = delete;
    HostExpertCache& operator=(const HostExpertCache&) = delete;

    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] std::size_t pool_count() const noexcept;
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept;
    [[nodiscard]] bool has_free(std::size_t layer) const noexcept;
    [[nodiscard]] bool has_free(std::size_t layer, std::int32_t expert) const noexcept;
    [[nodiscard]] std::size_t blob_cap(std::int32_t slot, std::size_t blob_idx) const noexcept;
    [[nodiscard]] bool contains(std::size_t layer, std::int32_t expert) const noexcept;
    [[nodiscard]] bool contains_concurrent(std::size_t layer, std::int32_t expert) const noexcept;

    // Seed long-horizon scores from routing profile counts [layer][expert].
    void seed_scores(const std::vector<std::vector<std::uint64_t>>& counts) noexcept;
    // Update score on decode/verify route and decay once per decode pass.
    void on_route(std::size_t layer, std::int32_t expert, float weight) noexcept;
    void on_pass_end() noexcept;

    void begin_epoch() noexcept;
    void pin_for_rounds(std::int32_t slot) noexcept;
    void release_round_pins() noexcept;
    void pin_pref(std::int32_t slot) noexcept;
    void unpin_pref(std::int32_t slot) noexcept;

    [[nodiscard]] std::int32_t lookup(std::size_t layer, std::int32_t expert,
                                      bool count_stats = true) noexcept;
    [[nodiscard]] const std::byte* blob_data(std::int32_t slot,
                                             std::size_t blob_idx) const noexcept;

    struct ResidentEntry {
        std::size_t layer     = 0;
        std::int32_t expert   = -1;
        const std::byte* data = nullptr;
    };

    // Snapshot of currently resident (layer, expert, blob0) entries for shard relocation.
    [[nodiscard]] std::vector<ResidentEntry> resident_entries() const;

    // Returns -1 if already cached, no victim available, or rejected by admission gate
    // (caller then streams through zero-copy staging without evicting a hot HostTier slot).
    // When `evicted` is non-null and a resident entry is evicted to make room, writes its
    // (layer, expert); otherwise writes {0, -1}.
    [[nodiscard]] std::int32_t stage_begin(std::size_t layer, std::int32_t expert,
                                           std::span<const std::uint32_t> prefixes,
                                           bool bypass_gate = false,
                                           std::pair<std::size_t, std::int32_t>* evicted = nullptr);
    [[nodiscard]] std::uint8_t* stage_buf(std::int32_t slot, std::size_t blob_idx) noexcept;
    void stage_commit(std::int32_t slot, bool force_main = false) noexcept;
    // Commit a staged slot and atomically hold 1 prefetch pin on it (thread-safe for zero-copy
    // direct-to-HostTier NVMe lookahead without pf_mem_base or CPU memcpy).
    [[nodiscard]] std::int32_t stage_commit_pinned(std::int32_t slot, bool force_main = false) noexcept;
    // Touch a known pinned/resident slot on hit (promotes SLRU probationary -> protected).
    void touch_hit(std::int32_t slot, bool count_stats = true) noexcept;
    void stage_abort(std::int32_t slot) noexcept;

    // Switch SLRU protected fraction between narrow (default 70%) and wide-Q (default 50%)
    // to prevent probationary thrashing at Q>=12.
    void set_wide_slru_mode(bool wide_q) noexcept;
    // Contiguous pinned slab (base, bytes) list for io_uring IORING_REGISTER_BUFFERS.
    [[nodiscard]] std::vector<std::pair<void*, std::size_t>> registered_regions() const;

    void release_to_vram(std::size_t layer, std::int32_t expert) noexcept;
    void clear() noexcept;
    [[nodiscard]] HostExpertCacheStats stats() const noexcept;
    // Read-only raw route score for narrow T3 acceptance fixtures. This does not include the
    // recency tie-breaker used by victim selection and does not mutate statistics.
    [[nodiscard]] float route_score(std::size_t layer, std::int32_t expert) const noexcept;

private:
    struct Pool;
    std::vector<std::unique_ptr<Pool>> pools_;
    std::vector<std::uint8_t> layer_pool_;
    std::vector<std::uint8_t> expert_pool_;
    std::size_t num_layers_  = 0;
    std::size_t max_experts_ = 0;

    [[nodiscard]] std::size_t pool_index(std::size_t layer, std::int32_t expert) const noexcept {
        if (!expert_pool_.empty()) {
            if (layer >= num_layers_ || expert < 0 || static_cast<std::size_t>(expert) >= max_experts_) {
                return pools_.size();
            }
            return expert_pool_[layer * max_experts_ + static_cast<std::size_t>(expert)];
        }
        return layer < layer_pool_.size() ? layer_pool_[layer] : pools_.size();
    }
    std::size_t total_capacity_ = 0;
    std::uint64_t pinned_bytes_ = 0;
    bool using_thp_             = false;
    bool score_policy_          = true;

    static constexpr std::int32_t encode_handle(std::size_t pi, std::int32_t local) noexcept {
        return static_cast<std::int32_t>((pi << 24) | static_cast<std::size_t>(local));
    }
    static constexpr std::size_t decode_pool(std::int32_t handle) noexcept {
        return static_cast<std::size_t>(handle >> 24);
    }
    static constexpr std::int32_t decode_local(std::int32_t handle) noexcept {
        return handle & 0x00FFFFFF;
    }
};

} // namespace ninfer
