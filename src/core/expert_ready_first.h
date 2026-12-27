#pragma once

// Hy4.1 M5 T2: ready-first route scheduling and exact contribution accounting.
//
// The readiness loop is ported from jesdga95/basalt PR #2685 (merge
// 049eb66e12b664013251ed04d20d22be6af32a08), and its follow-up refactor
// 3cc1d748d58c636149c2db1dcfe15a4be5e3f44e (FileReads::next_landed), MIT,
// Copyright (c) 2026 Jesús Gulfo.  Basalt computes CPU rows as each blob lands;
// this component keeps that ready/pending/failed, exactly-once dispatch protocol
// but consumes device-visible expert completions instead of doing CPU math.
//
// A completion is not a submission: the producer must supply the stable
// destination, its byte count, and every prerequisite fence.  The scheduler
// never guesses a pointer or releases a destination.  Projection splitting is
// opt-in; without a gate/up product completion and a scratch lease, an expert is
// dispatched only as a whole expert.

#include "core/expert_ready_first_protocol.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace ninfer::hy41_t2 {

enum class ReadState : std::uint8_t { Pending = 0, Ready = 1, Failed = 2 };
enum class Projection : std::uint8_t { GateUp = 0, Down = 1, Full = 2 };
enum class CompletionKind : std::uint8_t { Weights = 0, Product = 1 };
enum class Source : std::uint8_t { Resident = 0, Prefetched = 1, Ram = 2, File = 3 };

// One logical router contribution.  `ordinal` is the stable pair/route ordinal;
// it is not an expert-slot index.  Duplicate experts therefore retain distinct
// ordinals while sharing one materialization.
struct Route {
    std::uint64_t generation = 0;
    std::uint32_t layer = 0;
    std::uint32_t ordinal = 0;
    std::uint32_t row = 0;
    std::int32_t expert = -1;
};

struct CallRoutes {
    std::uint64_t generation = 0;
    std::uint32_t layer = 0;
    std::uint32_t experts = 0;
    std::vector<Route> routes;
    // These four sets partition the valid, routed experts.  The first three are
    // already device-visible at begin; file experts start Pending.
    std::vector<std::int32_t> resident;
    std::vector<std::int32_t> prefetched;
    std::vector<std::int32_t> ram;
    std::vector<std::int32_t> file;
};

// Build the consumer call from the existing split_routes lists.  Each list is
// [count, experts...], as ExpertDelivery::Call exposes it.  T4/integration
// copies these device lists and the original ids to host, then supplies the
// missing-expert source classifier from its actual residency/completion state.
using SourceFn = std::function<Source(std::uint32_t layer, std::int32_t expert)>;
[[nodiscard]] CallRoutes make_call_routes(std::uint64_t generation, std::uint32_t layer,
                                          std::uint32_t experts, std::uint32_t top_k,
                                          const std::int32_t* ids, std::size_t pairs,
                                          const std::int32_t* cached_list,
                                          const std::int32_t* missing_list,
                                          const SourceFn& classify_missing = {});

struct Completion {
    std::uint64_t generation = 0;
    std::uint32_t layer = 0;
    std::int32_t expert = -1;
    Projection projection = Projection::Full;
    CompletionKind kind = CompletionKind::Weights;
    const void* destination = nullptr;
    std::uint64_t bytes = 0;
    // Zero means no additional prerequisite.  Otherwise publish_fence() must
    // have observed this fence before the completion is accepted.
    std::uint64_t fence = 0;
    // Nonzero only for a projection-split gate/up product.  It names the
    // guarded activation scratch lease that must survive until down retires.
    std::uint64_t scratch_lease = 0;
};

struct Work {
    std::uint64_t generation = 0;
    std::uint32_t layer = 0;
    std::uint32_t wave = 0;
    Projection projection = Projection::Full;
    // Every route in this work item, in ascending route-ordinal order.  For a
    // split expert, GateUp and Down are separate work items and each contains
    // the same logical ordinals for its own stage.
    std::vector<Route> routes;
    // Unique experts materialized by this work item, ascending.
    std::vector<std::int32_t> experts;
    // Parallel to `experts`; zero for whole-expert work or an unsplit stage.
    std::vector<std::uint64_t> scratch_leases;
};

enum class NextResult : std::uint8_t { Ready = 0, Empty = 1, Backpressure = 2, Failed = 3 };
enum class PublishResult : std::uint8_t {
    Accepted = 0,
    Duplicate = 1,
    Stale = 2,
    Rejected = 3,
    Failed = 4
};

struct SchedulerStats {
    std::uint64_t routes = 0, invalid_routes = 0, experts = 0;
    std::uint64_t waves = 0, dispatched_routes = 0, acknowledgements = 0;
    std::uint64_t duplicate_completions = 0, stale_completions = 0;
    std::uint64_t rejected_completions = 0, failures = 0, cancelled = 0;
    std::uint64_t retired_leases = 0, max_in_flight = 0;
};

// Thread-safe readiness tracker and bounded dispatcher.  Producers call
// publish()/publish_fence(); the consumer calls next()/wait_next() and then
// acknowledge() after the last GPU reader of that work item.  The class does
// not own any weight or scratch memory.
class ReadyFirstScheduler {
public:
    struct Options {
        // Bounds are in unique experts per launch, not route rows.  A value of
        // zero for max_experts_per_wave means no artificial bound.
        std::size_t max_experts_per_wave = 16;
        std::size_t min_experts_per_wave = 1;
        std::size_t max_in_flight = 2;
        // If false (the default), only Whole-expert readiness is consumable.
        bool projection_split = false;
        // wait_next() coalesces a small ready set while other experts are
        // pending, up to min_experts_per_wave, instead of launching tiny waves.
        bool coalesce_small_waves = true;
    };

    ReadyFirstScheduler();
    explicit ReadyFirstScheduler(Options options);
    ~ReadyFirstScheduler() = default;
    ReadyFirstScheduler(const ReadyFirstScheduler&) = delete;
    ReadyFirstScheduler& operator=(const ReadyFirstScheduler&) = delete;

    void begin_call(const CallRoutes& call);
    // Correctness/fallback adapter only: call after ExpertDelivery::await has
    // returned successfully and its error check has passed.  This certifies
    // actual device visibility; it does not manufacture destinations or claim
    // an early completion.  Unrouted experts remain irrelevant to the call.
    void mark_all_ready_after_barrier();
    PublishResult publish(const Completion& completion);
    void publish_fence(std::uint64_t fence);

    // Non-blocking form of Basalt's next_landed(): ready work is returned even
    // when another, slower expert is still Pending.  No pending expert is
    // marked dispatched until it is actually included in `out`.
    NextResult next(Work& out);
    // Blocking form.  It wakes on any completion, not just the oldest read.
    NextResult wait_next(Work& out);

    // Called after the consumer's last read.  Acknowledgement is exactly-once;
    // a stale or duplicate acknowledgement returns false.  Retirement callbacks
    // run after the lock is released and only after the final stage's reader.
    bool acknowledge(std::uint32_t wave);
    void fail_expert(std::int32_t expert, const std::string& reason);
    void cancel();
    // Waits until no producer state is Pending and all dispatched work has
    // been acknowledged.  Failure does not make a partial result consumable.
    void wait_drained();

    [[nodiscard]] bool failed() const;
    [[nodiscard]] bool cancelled() const;
    [[nodiscard]] bool drained() const;
    [[nodiscard]] SchedulerStats stats() const;
    [[nodiscard]] std::string failure_reason() const;

    // Observability/lifetime hook for T1/T4/T6.  It is called for a scratch
    // lease only after its down (or whole-expert) consumer acknowledges.
    using RetireFn = std::function<void(std::uint64_t lease)>;
    void set_retire_callback(RetireFn fn);

private:
    struct ExpertState {
        Source source = Source::File;
        ReadState gate_up = ReadState::Pending;
        ReadState down = ReadState::Pending;
        bool gate_up_dispatched = false;
        bool down_dispatched = false;
        bool full_dispatched = false;
        bool full_acknowledged = false;
        bool gate_up_product = false;
        bool gate_up_acknowledged = false;
        bool down_acknowledged = false;
        const void* destination[2]{nullptr, nullptr};
        std::uint64_t bytes[2]{0, 0};
        std::uint64_t fence[2]{0, 0};
        const void* product_destination = nullptr;
        std::uint64_t product_bytes = 0, product_fence = 0;
        std::uint64_t scratch_lease = 0;
        bool scratch_retired = false;
    };
    struct WaveState {
        Work work;
        bool acknowledged = false;
        bool retired = false;
    };

    Options options_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    CallRoutes call_{};
    std::vector<Route> routes_;
    std::vector<ExpertState> experts_;
    std::vector<bool> routed_;
    std::vector<WaveState> waves_;
    std::vector<bool> route_dispatched_;
    std::unordered_set<std::uint64_t> fences_;
    std::uint32_t next_wave_ = 0;
    std::size_t in_flight_ = 0;
    bool active_ = false;
    bool failed_ = false;
    bool cancelled_ = false;
    std::string failure_;
    SchedulerStats stats_{};
    RetireFn retire_fn_;

    [[nodiscard]] bool eligible_locked(std::size_t e, Projection projection) const;
    [[nodiscard]] bool split_scratch_occupied_locked() const;
    [[nodiscard]] bool all_terminal_locked() const;
    [[nodiscard]] bool all_acknowledged_locked() const;
    NextResult make_work_locked(Work& out, bool wait_for_coalescing);
    void mark_failure_locked(const std::string& reason);
    void retire_locked(WaveState& wave, std::vector<std::uint64_t>& leases);
};

// Deterministic T4 stand-in.  Tests submit completions in any order, including
// duplicate, stale, short, failed and out-of-order fences; no T4 code or device
// is required.  Production binds the same publish() calls to real DMA
// completion notifications.
class SyntheticCompletionAdapter {
public:
    explicit SyntheticCompletionAdapter(ReadyFirstScheduler& scheduler) : scheduler_(scheduler) {}
    PublishResult weights(const Completion& completion) { return scheduler_.publish(completion); }
    PublishResult product(const Completion& completion) {
        Completion copy = completion;
        copy.kind = CompletionKind::Product;
        return scheduler_.publish(copy);
    }
    void fence(std::uint64_t fence) { scheduler_.publish_fence(fence); }
    void fail(std::int32_t expert, const std::string& reason) {
        scheduler_.fail_expert(expert, reason);
    }

private:
    ReadyFirstScheduler& scheduler_;
};

// Pure fixed-topology wave planner shared by the graph/replay controller and CPU tests.
//
// Fixed topology of `wave_slots` slots, each published AT MOST ONCE per call/replay in strictly
// ascending slot order:
//   slot 0            : resident/device-visible experts (already ready at split_routes time)
//   slots 1 .. W-2    : early missing waves (up to `early_experts_per_wave` whole-ready experts);
//                       Empty once all routed experts are covered or barrier fallback begins
//   slot W-1          : single final fallback wave with all remaining routed experts (once real
//                       `prepared` delivery barrier is observed), or Empty once all are covered.
// Every Ready wave's expert set is disjoint from every other Ready wave's set, and across all
// slots their union equals the routed expert set. filter_wave_kernel filters the call's full
// `ids` array against each slot's binary mask, so every logical route ordinal survives in
// exactly one wave (duplicates at different pair positions stay in that same wave). Slots
// published Empty produce all `-1` filtered IDs and perform zero expert product work.

enum class PlanEventResult : std::uint8_t { Accepted = 0, Duplicate = 1, Unrouted = 2, Rejected = 3 };

struct PlannedWave {
    std::uint32_t slot = 0;
    WaveState state = WaveState::Ready; // Ready or Empty
    std::vector<std::int32_t> experts;  // unique ascending expert ids (empty when Empty)
    bool has_missing = false;           // true if any expert is not resident-at-begin
};

class WavePlanSession {
public:
    // T4.3 projection encoding for `kind` in note_device_ready: 0 = Whole, 1 = GateUp, 2 = Down.
    WavePlanSession(std::uint32_t experts_count, std::uint32_t wave_slots,
                    std::uint32_t early_experts_per_wave,
                    const std::vector<std::uint8_t>& routed_mask,
                    const std::vector<std::uint8_t>& resident_mask);

    PlanEventResult note_device_ready(std::int32_t expert, std::uint8_t kind);

    // Publishes the lowest unpublished slot if ready to publish now. Returns std::nullopt when
    // more early completions (or allow_fallback) are needed before filling this slot.
    std::optional<PlannedWave> next_publication(bool allow_fallback);

    void mark_aborted() noexcept { aborted_ = true; }
    [[nodiscard]] bool aborted() const noexcept { return aborted_; }
    [[nodiscard]] bool fully_published() const noexcept { return next_slot_ >= wave_slots_; }
    [[nodiscard]] std::uint32_t next_slot() const noexcept { return next_slot_; }
    [[nodiscard]] std::uint64_t accepted_events() const noexcept { return accepted_events_; }
    [[nodiscard]] std::uint64_t duplicate_events() const noexcept { return duplicate_events_; }
    [[nodiscard]] std::uint64_t unrouted_events() const noexcept { return unrouted_events_; }
    [[nodiscard]] std::uint64_t rejected_events() const noexcept { return rejected_events_; }

    [[nodiscard]] static bool verify_exact_partition(
        const std::vector<PlannedWave>& waves, std::uint32_t experts_count,
        std::uint32_t wave_slots, const std::vector<std::uint8_t>& routed_mask);

private:
    [[nodiscard]] bool full_ready(std::uint32_t e) const noexcept;

    std::uint32_t experts_count_ = 0, wave_slots_ = 0, early_experts_per_wave_ = 1;
    std::uint32_t next_slot_ = 0;
    bool aborted_ = false;
    std::vector<std::uint8_t> routed_, resident_, ready_bits_, assigned_;
    std::vector<int> assigned_slot_;
    std::uint64_t accepted_events_ = 0, duplicate_events_ = 0, unrouted_events_ = 0,
                  rejected_events_ = 0;
};

// Exact 2^-32 fixed-point contribution sum, using the same fixed_product as
// ggml_bridge_vec.cuh.  Integer addition is associative modulo 2^64, so wave
// partitioning cannot change the final sum; route/product identity is checked
// separately by the scheduler tests.
[[nodiscard]] unsigned long long fixed_contribution(float value, float weight);
[[nodiscard]] unsigned long long fixed_sum(const float* values, const float* weights,
                                           std::size_t count);

} // namespace ninfer::hy41_t2
