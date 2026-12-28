#pragma once

// Which routed experts a device expert cache holds, decided by how often decode and verification
// calls route to them, for every MoE family with host or disk experts. Each such call adds one to
// the count of every (token, expert) pair it routes. Every `every` decode passes a round swaps the
// most routed experts the cache lacks into the slots of the least routed ones it holds, at most
// `swaps` of them over all layers, best gain first, each only when its candidate's count reaches
// `gain_ratio` times the victim's plus `min_gain` (and at least `min_count`); then every count is
// multiplied by `decay`, so the cache follows the conversation and forgets what it stopped routing.
// A miss the GPU copies anyway may also take a slot at once, under the same rule against the
// coldest expert its call does not route; a miss the CPU computes enters only through a round, so
// the CPU's share of the misses moves no expert bytes across the bus.
//
// A layer's counts settle near a steady sum: `every` passes of a token's routes between rounds,
// over 1 - decay (steady()). A routing profile seeds them at that sum (seed()), so the experts it
// placed keep their slots until the conversation's own routes beat them.
//
// Prompt handling (PromptPolicy):
// - Legacy (default for backward compatibility with unrelated families until opted in): prompt
//   counts join persistent counts and scale down to steady(per_pass) * prompt_scale; prompt_scale
//   <= 0 strictly ignores prompt counts instead of bypassing the cap, and settle() honors swaps == 0.
// - Isolate (adapted from iamwavecut/ninfer-all PR #1453, 59fb9ce51412ed07b7d1bb1c2207088c8598f187,
//   Apache-2.0, which deletes ExpertTier::prompt and settle outright): prompt routes NEVER mutate
//   persistent decode counts, cold order, or pass state, and settle() never evicts decode slots.
//   Bounded transient per-prompt counts stay available via order_count() / prompt_count() for
//   within-prompt ordering, but only inside a session begin_prompt() opened; a route that arrives
//   outside one is dropped (prompt_routes_dropped), and end_prompt() / cancel_prompt() / reset()
//   retire the session.
//
// Optional victim-only recent-hit protection (recent_protect_passes, recent_protect_bonus) adapted
// from jesdga95/basalt PR #4823 (f0c2f8516fdb / 9b682b098def973f4ac95121ca1232975c2c5388, MIT,
// tier_policy.hpp look_score): protects decode experts routed within the last N decode passes
// against transient eviction while leaving candidate admission scores and persistent counts
// unchanged. Basalt's +2 lookups become an additive bonus on this tier's route counts, and
// Basalt's 8 * n_layers ticks become 8 decode passes.
//
// A speculative verification round's routes are never learned before the verifier has accepted
// them: they are journaled (spec_begin / spec_route) and only the committed columns are applied
// (spec_commit). A rejected row leaves no count, no replacement age, no access stamp, no
// decode-recency window and no clock tick, and nothing is ever subtracted afterwards.
//
// Slots of one pool are interchangeable: a candidate replaces a victim of its own pool (one pool
// per layer when every layer owns its slots, as Flash-Next's cache does; one for each slot size in
// ExpertDelivery's). The tier keeps no slots and copies nothing; the cache that owns the slots
// reports each expert's state and carries the swaps out: a victim leaves at once (the CPU or a copy
// serves it from then on), a candidate is pending until its copy has landed.
//
// The constants: a round every four decode passes, up to 64 swaps, decay 0.95, a candidate's count
// at least 1.5 times its victim's plus 2. Measured with host experts and 512-token replies after a
// 2K prompt against Strata's earlier ones (every four, 96 swaps, decay 0.7, plus 1.5, no ratio):
// Qwen3.6-35B-A3B +14.9% (RTX 5090, 6 GiB cache), Flint +4.5%, Inkling 2 +1.8%, Qwen3.8-Flash-Next
// +0.9%, Gemma 4 26B +0.4% (RTX 3060); the slow decay and the ratio stop the cache from trading
// experts whose counts differ by a token's routes.

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ninfer {

struct ExpertTierOptions {
    enum class PromptPolicy : std::uint8_t { Legacy, Isolate };

    std::uint32_t every = 4;  // decode passes between rounds; 0: no rounds
    std::uint32_t swaps = 64; // swaps a round, at most, over every pool (0: decay + demand-admit only)
    float decay         = 0.95F;
    float min_gain      = 2.0F;
    float min_count     = 2.0F;
    float gain_ratio    = 1.5F;
    float seed_scale    = 1.0F;  // scales steady() when seeding from routing profile
    float prompt_scale  = 1.0F;  // Legacy only: scales steady() cap for prompt histograms (<=0 ignores)
    bool lru_ties       = false; // break equal-count ties by oldest stamp (adapted from Basalt-Ada yields_before)
    bool cost_aware     = false;
    PromptPolicy prompt_policy          = PromptPolicy::Legacy;
    std::uint32_t recent_protect_passes = 0;    // Basalt #4823 victim-only recent-hit window (0 = off)
    float recent_protect_bonus          = 1.0F; // additive victim score bonus inside recent_protect_passes
};

class ExpertTier {
public:
    enum class State : std::uint8_t { Out, Pending, Held };

    // experts[l]: layer l's routed experts; pools[l]: the slot pool layer l's experts live in.
    ExpertTier(std::vector<std::uint32_t> experts, std::vector<std::uint32_t> pools,
               ExpertTierOptions options = {});

    [[nodiscard]] const ExpertTierOptions& options() const noexcept { return options_; }
    [[nodiscard]] std::size_t layers() const noexcept { return experts_.size(); }

    // One decode or verification call's routes through `layer`: every id in range counts once.
    void route(std::size_t layer, std::span<const std::int32_t> ids);
    void route(std::size_t layer, std::int32_t expert, float pairs);

    enum class Service { Ram, Cpu, File };
    void observe(Service kind, double microseconds);
    void backing(std::size_t layer, std::int32_t expert, bool file, bool cpu = false);
    [[nodiscard]] float ratio(Service kind = Service::File) const;
    [[nodiscard]] float priority(std::size_t layer, std::int32_t expert) const;
    // The same score a victim selection uses: priority() plus the recent-hit protection bonus, so
    // a scan that picks a slot to evict ranks exactly as admission_victim() and round_swaps() do.
    [[nodiscard]] float victim_priority(std::size_t layer, std::int32_t expert) const;
    void set(std::size_t layer, std::int32_t expert, State state);
    [[nodiscard]] State state(std::size_t layer, std::int32_t expert) const;
    [[nodiscard]] float count(std::size_t layer, std::int32_t expert) const;
    // Free slots of `pool` a round may fill without a victim.
    void set_free(std::uint32_t pool, std::uint32_t slots);
    // Forgets every count and state: nothing held, no free slots, no passes.
    void reset();
    // The sum a layer's counts settle near when each pass routes `per_pass` pairs through it; 0
    // without rounds or decay, where no sum is steady.
    [[nodiscard]] float steady(float per_pass) const noexcept;
    struct Stats {
        std::uint64_t decode_routes           = 0;
        std::uint64_t prompt_routes_isolated  = 0;
        std::uint64_t prompt_routes_legacy    = 0;
        std::uint64_t prompt_routes_dropped   = 0;
        std::uint64_t prompt_sessions_started = 0;
        std::uint64_t prompt_sessions_retired = 0;
        std::uint64_t prompt_sessions_cancel  = 0;
        std::uint64_t transient_scalings      = 0;
        std::uint64_t decode_passes           = 0;
        std::uint64_t rounds_run              = 0;
        std::uint64_t swaps_proposed          = 0;
        std::uint64_t swaps_free_fill         = 0;
        std::uint64_t swaps_evict_proposed    = 0;
        std::uint64_t settle_calls            = 0;
        std::uint64_t settle_suppressed       = 0;
        std::uint64_t settle_swaps_proposed   = 0;
        std::uint64_t admit_queries           = 0;
        std::uint64_t admit_hits              = 0;
        std::uint64_t admit_rejected          = 0;
        std::uint64_t admit_blocked_busy      = 0;
        std::uint64_t admit_protected_recent  = 0;
        std::uint64_t spec_rounds_journaled  = 0;
        std::uint64_t spec_rounds_unfit      = 0;
        std::uint64_t spec_rounds_stale      = 0;
        std::uint64_t spec_rounds_incomplete = 0;
        std::uint64_t spec_rounds_discarded  = 0;
        std::uint64_t spec_calls_unjournaled = 0;
        // Explicitly tagged wide Decode calls retain M4's physical-only path; this counts that
        // bounded behavior so it cannot be mistaken for accepted learning.
        std::uint64_t wide_decode_skipped = 0;
        std::uint64_t spec_committed_pairs   = 0;
        std::uint64_t spec_rejected_pairs    = 0;
    };

    // Sets `layer`'s counts to the shares of `counts` (a routing profile's, per expert) of
    // steady(per_pass); without a steady sum, to the counts themselves (0 when seed_scale == 0).
    // Idempotent: resets stamp and decode-recency age for `layer`.
    void seed(std::size_t layer, std::span<const std::uint64_t> counts, float per_pass);
    // Transient per-prompt lifecycle (used under PromptPolicy::Isolate; safe no-op cleanup in Legacy).
    void begin_prompt();
    void end_prompt();
    void cancel_prompt();
    [[nodiscard]] bool prompt_active() const noexcept { return prompt_active_; }
    [[nodiscard]] std::uint64_t prompt_generation() const noexcept { return prompt_gen_; }
    [[nodiscard]] float prompt_count(std::size_t layer, std::int32_t expert) const;
    // Within-prompt ordering score: transient prompt count when active for `layer`, else count().
    [[nodiscard]] float order_count(std::size_t layer, std::int32_t expert) const;
    // Wide call's routes through `layer`. Under Legacy, adds into persistent counts and caps to
    // steady(per_pass) * prompt_scale (prompt_scale <= 0 ignores). Under Isolate, updates bounded
    // transient prompt counts only and leaves persistent decode state and cold order untouched.
    void prompt(std::size_t layer, std::span<const std::uint32_t> counts, float per_pass);
    // Narrow prompt tail call's routes: under Isolate, records into transient prompt counts only
    // (no decode pass advance, no cold refresh, no persistent mutation). Under Legacy, routes as
    // ordinary narrow counts.
    void prompt_narrow(std::size_t layer, std::span<const std::uint32_t> counts, float per_pass);
    // Deferred, acceptance-driven learning of a speculative verification round.
    //
    // route() mutates five things at once: the count, the replacement age, the access stamp, the
    // decode-recency window and the global clock. Subtracting the count afterwards is therefore
    // not a rollback: a rejected row keeps its recent-hit protection, its stamp order and its age
    // for the rest of the round, and a decay or a round that ran in between makes the subtraction
    // wrong. So a speculative round is journaled instead of learned, and only the columns the
    // verifier committed are ever applied. Nothing is subtracted, so no state shared with
    // unrelated legitimate work is rewound, and a rejected row leaves no trace at all.
    struct SpecRow {
        std::uint32_t first_column = 0; // the round's first column of this request row
        std::uint32_t columns      = 0; // its columns in the round (the first is its anchor)
    };
    // What spec_commit applied, for a caller that keeps a second persistent learner of its own
    // (ExpertDelivery's HostTier S3-FIFO scores) in step with the tier.
    struct SpecApplied {
        std::uint32_t layer = 0;
        std::int32_t expert = -1;
        std::uint32_t pairs  = 0;
    };
    static constexpr std::uint32_t kSpecMaxRows            = 64;
    static constexpr std::uint32_t kSpecMaxColumns         = 64;
    static constexpr std::uint32_t kSpecMaxPairsPerColumn  = 64;
    static constexpr std::uint32_t kSpecMaxJournalPairs    = 1U << 15; // 128 KiB of ids, at most
    // Opens a round of `rows` request rows (their column ranges must tile [0, columns) in order)
    // of `pairs_per_column` pairs each. Returns false when the round does not fit the bounded
    // journal; the caller then learns nothing from it rather than learning from unverified rows.
    [[nodiscard]] bool spec_begin(std::span<const SpecRow> rows, std::uint32_t pairs_per_column);
    // One column's expert ids for `layer`, in pair order: exactly pairs_per_column entries.
    // Identical duplicate records are idempotent capture retries; conflicting duplicates close
    // the journal as incomplete rather than letting the last writer choose the learned routes.
    void spec_route(std::size_t layer, std::uint32_t column, std::span<const std::int32_t> ids);
    // A whole layer's ids of the open round, in pair order: columns * pairs_per_column entries.
    void spec_route_layer(std::size_t layer, std::span<const std::int32_t> ids);
    // A speculative call that arrived with no open journal: its routes are not learned.
    void spec_unjournaled() noexcept;
    void note_wide_decode_skipped() noexcept { ++stats_.wide_decode_skipped; }
    // Applies the routes of the first committed[i] columns of row i, layer by layer and expert by
    // expert ascending, exactly as a call that had known the acceptance would have applied them,
    // then clears the journal. A round whose decode pass or replacement ages moved since it was
    // journaled is stale: it is dropped instead, never learned from unverified or decayed
    // evidence. Returns the applied (layer, expert, pairs) in application order; the span is
    // valid until the next call into the tier.
    [[nodiscard]] std::span<const SpecApplied> spec_commit(std::span<const std::uint32_t> committed);
    void spec_discard() noexcept;
    [[nodiscard]] bool spec_open() const noexcept { return spec_open_; }
    [[nodiscard]] std::uint32_t decode_pass() const noexcept { return decode_pass_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    struct Victim {
        std::uint32_t layer = 0;
        std::int32_t expert = -1; // -1: none qualifies
    };
    // For a miss of `layer` the GPU copies anyway, with `pairs` routes in its call: among the
    // coldest held experts of its pool as the last pass, seed or prompt ended (the first 32 still
    // held), the first that `busy` (a flag per expert of `layer`, the call's routes) does not mark
    // and whose count, times gain_ratio plus min_gain, the candidate's with these pairs reaches.
    [[nodiscard]] Victim admission_victim(std::size_t layer, std::int32_t expert, float pairs,
                                          std::span<const unsigned char> busy);

    struct Swap {
        std::uint32_t layer = 0;
        std::int32_t in     = -1;
        // The victim (of the same pool), or out == -1 for a free slot.
        std::uint32_t out_layer = 0;
        std::int32_t out        = -1;
        float gain              = 0;
    };
    // Ends a decode pass. Every `every` passes: the round's swaps, best gain first, and the counts'
    // decay. The caller carries them out and reports the states.
    [[nodiscard]] std::vector<Swap> end_pass();
    // Every swap the counts call for now, best gain first, by the round's rule without its cap,
    // and no pass or decay: after a prompt has joined its routes (prompt()), the cache its reply
    // starts with.
    [[nodiscard]] std::vector<Swap> settle();

private:
    struct Entry {
        float count = 0;
        float age = 0;
        std::uint64_t stamp = 0;
        std::uint32_t last_decode_pass = 0; // 1-indexed pass when last routed in decode (0 = never)
        bool file = false, cpu = false;
        State state = State::Out;
    };
    static constexpr float kMaxTransientSum = 4096.0F;
    std::uint64_t clock_ = 0;
    std::uint32_t decode_pass_ = 0;
    double ram_us_ = 0, cpu_us_ = 0, file_us_ = 0;
    std::vector<float> inflation_;
    bool prompt_active_ = false;
    std::uint64_t prompt_gen_ = 0;
    std::vector<float> prompt_counts_;
    std::vector<std::uint8_t> prompt_layer_seen_;
    Stats stats_{};
    // The bounded speculative journal: spec_ids_[((layer * columns) + column) * ppc + pair].
    std::vector<SpecRow> spec_rows_;
    std::vector<std::int32_t> spec_ids_;
    std::vector<std::uint8_t> spec_seen_;
    std::vector<float> spec_inflation_;
    std::vector<SpecApplied> spec_applied_;
    std::vector<std::uint32_t> spec_counts_;
    std::uint32_t spec_columns_ = 0, spec_ppc_ = 0, spec_pass_ = 0, spec_filled_ = 0;
    bool spec_open_ = false;
    // Observational item-5 sidecar hooks; no policy state is changed by these methods.
    void replay_event(const char* op, std::size_t layer, std::int32_t expert, float pairs,
                      const void* counts = nullptr, std::size_t count_size = 0,
                      std::uint8_t count_bytes = 4) const noexcept;
    float key(std::size_t i, float extra = 0) const;
    float victim_bonus(std::size_t i) const noexcept;
    float victim_key(std::size_t i) const;
    void add_transient_prompt(std::size_t layer, std::span<const std::uint32_t> counts,
                              float per_pass);
    void retire_prompt(bool cancelled) noexcept;
    void refresh_cold();
    // Drops an open speculative journal because a persistent-state boundary made it stale (a
    // seed, reset or settlement): the round can no longer be applied as the routes of the pass it
    // was journaled in. Prompt brackets are not such a boundary under Isolate. close_journal()
    // closes it without counting a reason.
    void invalidate_journal() noexcept;
    void close_journal() noexcept;
    [[nodiscard]] std::vector<Swap> round_swaps(std::size_t cap) const;
    [[nodiscard]] std::size_t index(std::size_t layer, std::int32_t expert) const;

    ExpertTierOptions options_;
    std::vector<std::uint32_t> experts_, pools_;
    std::vector<std::size_t> offset_; // first entry of each layer
    std::vector<Entry> entries_;
    std::vector<std::uint32_t> free_; // by pool
    // By pool: held entries with their counts as the last pass ended, coldest first (lower entry
    // first among equal counts), and the first one still held. A pass orders only the first
    // kColdOrdered of them; a scan that reaches past the ordered ones orders the rest by the same
    // counts (cold_ordered_), so the order is a whole sort's at the cost of a selection.
    struct ColdItem {
        float score = 0;
        std::uint64_t stamp = 0;
        std::size_t entry = 0;
        bool operator<(const ColdItem& o) const noexcept {
            if (score != o.score) { return score < o.score; }
            if (stamp != o.stamp) { return stamp < o.stamp; }
            return entry < o.entry;
        }
    };
    std::vector<std::vector<ColdItem>> cold_;
    std::vector<std::size_t> cold_next_, cold_ordered_;
    static constexpr std::size_t kScan        = 64;
    static constexpr std::size_t kColdOrdered = 512;
    void order_cold(std::uint32_t pool, std::size_t at);
    std::vector<std::uint32_t> layer_of_; // by entry
    std::uint32_t passes_ = 0;
};

} // namespace ninfer
