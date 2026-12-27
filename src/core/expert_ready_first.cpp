#include "core/expert_ready_first.h"

// fixed_point.cuh uses CUDA's host/device qualifiers.  Include the runtime
// when the build provides it; the Mac-only offline test supplies the same
// qualifiers as no-ops and takes fixed_product's portable host branch.
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#else
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#define NINFER_T2_PORTABLE_FIXED_QUALIFIERS 1
#endif
#include "ops/common/fixed_point.cuh"
#ifdef NINFER_T2_PORTABLE_FIXED_QUALIFIERS
#undef __host__
#undef __device__
#undef __forceinline__
#undef NINFER_T2_PORTABLE_FIXED_QUALIFIERS
#endif

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::hy41_t2 {
namespace {

constexpr std::size_t projection_index(Projection projection) {
    return projection == Projection::Down ? 1U : 0U;
}

std::size_t source_rank(Source source) {
    switch (source) {
    case Source::Resident: return 0;
    case Source::Prefetched: return 1;
    case Source::Ram: return 2;
    case Source::File: return 3;
    }
    return 4;
}

std::size_t projection_rank(Projection projection, bool split) {
    if (!split) { return projection == Projection::Full ? 0U : 3U; }
    switch (projection) {
    case Projection::Down: return 0; // finish the guarded product before new GU
    case Projection::GateUp: return 1;
    case Projection::Full: return 2;
    }
    return 3;
}

bool same_completion(const void* a_dst, std::uint64_t a_bytes, std::uint64_t a_fence,
                     const void* b_dst, std::uint64_t b_bytes, std::uint64_t b_fence) {
    return a_dst == b_dst && a_bytes == b_bytes && a_fence == b_fence;
}

} // namespace

ReadyFirstScheduler::ReadyFirstScheduler() : ReadyFirstScheduler(Options{}) {}

ReadyFirstScheduler::ReadyFirstScheduler(Options options) : options_(options) {
    if (options_.max_in_flight == 0) {
        throw std::invalid_argument("ready-first: max_in_flight must be nonzero");
    }
    if (options_.max_experts_per_wave != 0 && options_.min_experts_per_wave == 0) {
        throw std::invalid_argument("ready-first: min_experts_per_wave must be nonzero");
    }
    if (options_.max_experts_per_wave != 0 &&
        options_.min_experts_per_wave > options_.max_experts_per_wave) {
        throw std::invalid_argument("ready-first: minimum wave exceeds maximum wave");
    }
    if (options_.projection_split &&
        (options_.max_in_flight != 1 || options_.max_experts_per_wave != 1)) {
        // The first split implementation has one guarded middle scratch and
        // one expert per wave.  A per-expert scratch pool can relax this later;
        // silently sharing the scratch across outstanding waves would be wrong.
        throw std::invalid_argument(
            "ready-first: projection split requires one expert and one in-flight wave");
    }
}

CallRoutes make_call_routes(std::uint64_t generation, std::uint32_t layer,
                            std::uint32_t experts, std::uint32_t top_k,
                            const std::int32_t* ids, std::size_t pairs,
                            const std::int32_t* cached_list,
                            const std::int32_t* missing_list,
                            const SourceFn& classify_missing) {
    if (experts == 0 || top_k == 0 || pairs > std::numeric_limits<std::uint32_t>::max() ||
        (pairs != 0 && ids == nullptr)) {
        throw std::invalid_argument("ready-first: invalid route adapter geometry");
    }
    CallRoutes call;
    call.generation = generation;
    call.layer = layer;
    call.experts = experts;
    call.routes.reserve(pairs);
    for (std::size_t p = 0; p < pairs; ++p) {
        call.routes.push_back(Route{generation, layer, std::uint32_t(p),
                                    std::uint32_t(p / top_k), ids[p]});
    }
    std::vector<bool> classified(experts, false);
    const auto append = [&](const std::int32_t* list, std::vector<std::int32_t>& output,
                            bool missing) {
        if (list == nullptr) { return; }
        const std::int32_t count = list[0];
        if (count < 0 || std::size_t(count) > experts) {
            throw std::invalid_argument("ready-first: invalid split expert count");
        }
        output.reserve(std::size_t(count));
        for (std::int32_t i = 0; i < count; ++i) {
            const std::int32_t e = list[1 + i];
            if (e < 0 || std::size_t(e) >= experts || classified[std::size_t(e)]) {
                throw std::invalid_argument("ready-first: invalid or duplicate split expert");
            }
            classified[std::size_t(e)] = true;
            if (!missing) {
                output.push_back(e);
            } else {
                const Source source = classify_missing ? classify_missing(layer, e) : Source::File;
                switch (source) {
                case Source::Prefetched: call.prefetched.push_back(e); break;
                case Source::Ram: call.ram.push_back(e); break;
                case Source::File: call.file.push_back(e); break;
                case Source::Resident:
                    throw std::invalid_argument("ready-first: missing expert classified resident");
                }
            }
        }
    };
    append(cached_list, call.resident, false);
    // The missing classifier writes the three missing source sets directly;
    // this dummy output keeps the list-walking code shared and checked.
    std::vector<std::int32_t> missing_dummy;
    append(missing_list, missing_dummy, true);
    return call;
}

void ReadyFirstScheduler::begin_call(const CallRoutes& call) {
    std::lock_guard lock(mutex_);
    try {
        if (call.experts == 0) { throw std::invalid_argument("ready-first: empty expert table"); }
        call_ = call;
        routes_ = call.routes;
        std::sort(routes_.begin(), routes_.end(), [](const Route& a, const Route& b) {
            return a.ordinal < b.ordinal;
        });
        experts_.assign(call.experts, ExpertState{});
        waves_.clear();
        route_dispatched_.assign(routes_.size() * 2, false);
        fences_.clear();
        next_wave_ = 0;
        in_flight_ = 0;
        active_ = true;
        failed_ = false;
        cancelled_ = false;
        failure_.clear();
        stats_ = SchedulerStats{};
        stats_.routes = routes_.size();
        stats_.experts = call.experts;

        std::unordered_set<std::uint32_t> ordinals;
        std::vector<bool> routed(call.experts, false);
        routed_.assign(call.experts, false);
        for (const auto& route : routes_) {
            if (route.generation != call.generation || route.layer != call.layer) {
                throw std::invalid_argument("ready-first: route generation/layer does not match call");
            }
            if (!ordinals.insert(route.ordinal).second) {
                throw std::invalid_argument("ready-first: duplicate route ordinal");
            }
            if (route.expert < 0) {
                ++stats_.invalid_routes; // padding: no contribution, but retain its identity
                continue;
            }
            if (std::size_t(route.expert) >= call.experts) {
                throw std::invalid_argument("ready-first: positive route id outside expert table");
            }
            routed[std::size_t(route.expert)] = true;
            routed_[std::size_t(route.expert)] = true;
        }

        std::vector<bool> classified(call.experts, false);
        const auto classify = [&](const std::vector<std::int32_t>& list, Source source) {
            for (const auto e : list) {
                if (e < 0 || std::size_t(e) >= call.experts) {
                    throw std::invalid_argument("ready-first: source id outside expert table");
                }
                auto& state = experts_[std::size_t(e)];
                if (classified[std::size_t(e)]) {
                    throw std::invalid_argument("ready-first: expert occurs in two source sets");
                }
                classified[std::size_t(e)] = true;
                state.source = source;
                if (source != Source::File) {
                    // The begin contract says these bytes and their table entries
                    // are already visible on the device.
                    state.gate_up = state.down = ReadState::Ready;
                }
            }
        };
        classify(call.resident, Source::Resident);
        classify(call.prefetched, Source::Prefetched);
        classify(call.ram, Source::Ram);
        classify(call.file, Source::File);
        for (std::size_t e = 0; e < call.experts; ++e) {
            if (routed[e] && !classified[e]) {
                throw std::invalid_argument("ready-first: routed expert has no source classification");
            }
        }
        changed_.notify_all();
    } catch (...) {
        active_ = false;
        failed_ = true;
        cancelled_ = false;
        failure_ = "ready-first: invalid call partition";
        experts_.clear();
        routed_.clear();
        routes_.clear();
        waves_.clear();
        route_dispatched_.clear();
        in_flight_ = 0;
        ++stats_.failures;
        changed_.notify_all();
        throw;
    }
}

void ReadyFirstScheduler::mark_all_ready_after_barrier() {
    std::lock_guard lock(mutex_);
    if (!active_ || failed_ || cancelled_) {
        throw std::logic_error("ready-first: barrier admission on an inactive/failed call");
    }
    for (std::size_t e = 0; e < experts_.size(); ++e) {
        if (e >= routed_.size() || !routed_[e]) { continue; }
        auto& state = experts_[e];
        if (state.gate_up == ReadState::Pending) { state.gate_up = ReadState::Ready; }
        if (state.down == ReadState::Pending) { state.down = ReadState::Ready; }
    }
    changed_.notify_all();
}

PublishResult ReadyFirstScheduler::publish(const Completion& completion) {
    std::lock_guard lock(mutex_);
    if (!active_ || completion.generation != call_.generation || completion.layer != call_.layer) {
        ++stats_.stale_completions;
        return PublishResult::Stale;
    }
    if (failed_ || cancelled_) { return PublishResult::Failed; }
    if (completion.expert < 0 || std::size_t(completion.expert) >= experts_.size()) {
        ++stats_.rejected_completions;
        return PublishResult::Rejected;
    }
    auto& state = experts_[std::size_t(completion.expert)];
    if (completion.kind == CompletionKind::Product) {
        if (state.gate_up_product && state.scratch_lease == completion.scratch_lease &&
            state.product_destination == completion.destination &&
            state.product_bytes == completion.bytes && state.product_fence == completion.fence) {
            ++stats_.duplicate_completions;
            return PublishResult::Duplicate;
        }
        // A product is evidence of completed compute, not another weight read.
        // It must name the same guarded lease that authorized gate/up dispatch.
        if (!options_.projection_split || completion.projection != Projection::GateUp ||
            completion.scratch_lease == 0 || completion.destination == nullptr ||
            completion.bytes == 0 || state.gate_up != ReadState::Ready ||
            !state.gate_up_dispatched || state.gate_up_product ||
            state.scratch_lease != completion.scratch_lease ||
            (completion.fence != 0 && !fences_.contains(completion.fence))) {
            ++stats_.rejected_completions;
            return PublishResult::Rejected;
        }
        state.gate_up_product = true;
        state.product_destination = completion.destination;
        state.product_bytes = completion.bytes;
        state.product_fence = completion.fence;
        changed_.notify_all();
        return PublishResult::Accepted;
    }

    if (completion.destination == nullptr || completion.bytes == 0 ||
        (completion.projection != Projection::GateUp && completion.scratch_lease != 0)) {
        ++stats_.rejected_completions;
        return PublishResult::Rejected;
    }
    if (completion.fence != 0 && !fences_.contains(completion.fence)) {
        // Leave the state Pending: the same completion can be retried after
        // its prerequisite fence is published.
        ++stats_.rejected_completions;
        return PublishResult::Rejected;
    }
    const auto publish_one = [&](Projection projection, ReadState& read_state, std::size_t slot) {
        if (read_state == ReadState::Failed) { return PublishResult::Failed; }
        if (read_state == ReadState::Ready) {
            if (completion.projection == Projection::GateUp &&
                completion.scratch_lease != state.scratch_lease) {
                ++stats_.rejected_completions;
                return PublishResult::Rejected;
            }
            // Initially resident/RAM entries have no producer metadata.  A
            // repeated notification for an already visible expert is harmless.
            if (state.destination[slot] == nullptr ||
                same_completion(state.destination[slot], state.bytes[slot], state.fence[slot],
                                completion.destination, completion.bytes, completion.fence)) {
                ++stats_.duplicate_completions;
                return PublishResult::Duplicate;
            }
            ++stats_.rejected_completions;
            return PublishResult::Rejected;
        }
        read_state = ReadState::Ready;
        state.destination[slot] = completion.destination;
        state.bytes[slot] = completion.bytes;
        state.fence[slot] = completion.fence;
        if (projection == Projection::GateUp && completion.scratch_lease != 0) {
            if (state.scratch_lease != 0 && state.scratch_lease != completion.scratch_lease) {
                read_state = ReadState::Pending;
                state.destination[slot] = nullptr;
                state.bytes[slot] = state.fence[slot] = 0;
                ++stats_.rejected_completions;
                return PublishResult::Rejected;
            }
            state.scratch_lease = completion.scratch_lease;
        }
        return PublishResult::Accepted;
    };

    PublishResult result = PublishResult::Accepted;
    if (completion.projection == Projection::Full) {
        // Validate both sides before the first write: a whole-expert
        // completion is one identity and must not partially update a pair.
        for (std::size_t slot = 0; slot < 2; ++slot) {
            const auto read_state = slot == 0 ? state.gate_up : state.down;
            if (read_state == ReadState::Failed) {
                return PublishResult::Failed;
            }
            if (read_state == ReadState::Ready && state.destination[slot] != nullptr &&
                !same_completion(state.destination[slot], state.bytes[slot], state.fence[slot],
                                 completion.destination, completion.bytes, completion.fence)) {
                ++stats_.rejected_completions;
                return PublishResult::Rejected;
            }
        }
        const auto first = publish_one(Projection::GateUp, state.gate_up, 0);
        const auto second = publish_one(Projection::Down, state.down, 1);
        if (first == PublishResult::Rejected || second == PublishResult::Rejected) {
            result = PublishResult::Rejected;
        } else if (first == PublishResult::Failed || second == PublishResult::Failed) {
            result = PublishResult::Failed;
        } else if (first == PublishResult::Duplicate && second == PublishResult::Duplicate) {
            result = PublishResult::Duplicate;
        }
    } else {
        const std::size_t slot = projection_index(completion.projection);
        result = publish_one(completion.projection,
                             slot == 0 ? state.gate_up : state.down, slot);
    }
    if (result == PublishResult::Accepted || result == PublishResult::Duplicate) {
        changed_.notify_all();
    }
    return result;
}

void ReadyFirstScheduler::publish_fence(std::uint64_t fence) {
    if (fence == 0) { return; }
    std::lock_guard lock(mutex_);
    fences_.insert(fence);
    changed_.notify_all();
}

bool ReadyFirstScheduler::split_scratch_occupied_locked() const {
    if (!options_.projection_split) { return false; }
    for (const auto& state : experts_) {
        if (state.gate_up_dispatched && !state.down_acknowledged) { return true; }
    }
    return false;
}

bool ReadyFirstScheduler::eligible_locked(std::size_t e, Projection projection) const {
    const auto& state = experts_[e];
    if (failed_ || cancelled_ || e >= routed_.size() || !routed_[e]) { return false; }
    switch (projection) {
    case Projection::Full:
        return !split_scratch_occupied_locked() && !state.full_dispatched &&
               !state.gate_up_dispatched && !state.down_dispatched &&
               state.gate_up == ReadState::Ready && state.down == ReadState::Ready;
    case Projection::GateUp:
        return options_.projection_split && !split_scratch_occupied_locked() &&
               !state.full_dispatched && !state.gate_up_dispatched &&
               state.gate_up == ReadState::Ready && state.scratch_lease != 0 &&
               !state.scratch_retired;
    case Projection::Down:
        return options_.projection_split && !state.full_dispatched && !state.down_dispatched &&
               state.gate_up_dispatched && state.gate_up_acknowledged && state.gate_up_product &&
               state.down == ReadState::Ready && state.scratch_lease != 0 &&
               !state.scratch_retired;
    }
    return false;
}

NextResult ReadyFirstScheduler::make_work_locked(Work& out, bool wait_for_coalescing) {
    if (failed_ || cancelled_) { return NextResult::Failed; }
    struct Candidate {
        std::size_t expert;
        Projection projection;
        std::size_t source_rank;
        std::size_t projection_rank;
    };
    std::vector<Candidate> candidates;
    std::size_t pending = 0;
    for (std::size_t e = 0; e < experts_.size(); ++e) {
        const auto& state = experts_[e];
        if (e < routed_.size() && routed_[e] &&
            (state.gate_up == ReadState::Pending || state.down == ReadState::Pending)) {
            ++pending;
        }
        for (const auto projection : {Projection::GateUp, Projection::Full, Projection::Down}) {
            if (eligible_locked(e, projection)) {
                candidates.push_back({e, projection, source_rank(state.source),
                                      projection_rank(projection, options_.projection_split)});
            }
        }
    }
    if (candidates.empty()) { return NextResult::Empty; }
    if (in_flight_ >= options_.max_in_flight) { return NextResult::Backpressure; }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.source_rank != b.source_rank) { return a.source_rank < b.source_rank; }
        if (a.projection_rank != b.projection_rank) {
            return a.projection_rank < b.projection_rank;
        }
        return a.expert < b.expert;
    });
    const auto projection = candidates.front().projection;
    std::vector<std::size_t> selected;
    for (const auto& candidate : candidates) {
        if (candidate.projection != projection) { continue; }
        if (options_.max_experts_per_wave != 0 &&
            selected.size() >= options_.max_experts_per_wave) {
            break;
        }
        selected.push_back(candidate.expert);
    }
    if (wait_for_coalescing && options_.coalesce_small_waves && pending != 0 &&
        selected.size() < options_.min_experts_per_wave) {
        return NextResult::Empty;
    }

    // Source priority chooses the wave; the materialized subset itself keeps
    // the existing ascending expert-list layout.
    std::sort(selected.begin(), selected.end());
    out = Work{};
    out.generation = call_.generation;
    out.layer = call_.layer;
    out.wave = next_wave_++;
    out.projection = projection;
    out.experts.reserve(selected.size());
    out.scratch_leases.reserve(selected.size());
    for (const auto e : selected) {
        auto& state = experts_[e];
        out.experts.push_back(std::int32_t(e));
        out.scratch_leases.push_back(projection == Projection::Full ? 0 : state.scratch_lease);
        if (projection == Projection::GateUp) { state.gate_up_dispatched = true; }
        if (projection == Projection::Down) { state.down_dispatched = true; }
        if (projection == Projection::Full) { state.full_dispatched = true; }
        for (std::size_t r = 0; r < routes_.size(); ++r) {
            if (routes_[r].expert != std::int32_t(e)) { continue; }
            const std::size_t stage = projection == Projection::Down ? 1U : 0U;
            if (route_dispatched_[r * 2 + stage]) {
                mark_failure_locked("ready-first: duplicate logical route dispatch");
                return NextResult::Failed;
            }
            route_dispatched_[r * 2 + stage] = true;
            out.routes.push_back(routes_[r]);
        }
    }
    std::sort(out.routes.begin(), out.routes.end(), [](const Route& a, const Route& b) {
        return a.ordinal < b.ordinal;
    });
    waves_.push_back(WaveState{out, false, false});
    ++in_flight_;
    ++stats_.waves;
    stats_.dispatched_routes += out.routes.size();
    stats_.max_in_flight = std::max<std::uint64_t>(stats_.max_in_flight, in_flight_);
    return NextResult::Ready;
}

NextResult ReadyFirstScheduler::next(Work& out) {
    std::lock_guard lock(mutex_);
    if (!active_) { return NextResult::Empty; }
    return make_work_locked(out, false);
}

NextResult ReadyFirstScheduler::wait_next(Work& out) {
    std::unique_lock lock(mutex_);
    if (!active_) { return NextResult::Empty; }
    for (;;) {
        const auto result = make_work_locked(out, true);
        if (result == NextResult::Ready || result == NextResult::Failed) { return result; }
        if (result == NextResult::Backpressure) {
            changed_.wait(lock);
            continue;
        }
        if (failed_ || cancelled_ || !active_) { return NextResult::Failed; }
        // If no producer can change the state and no reader can release a
        // backpressure slot, sleeping would be a deadlock.
        bool pending = false;
        for (std::size_t e = 0; e < experts_.size(); ++e) {
            const auto& state = experts_[e];
            pending = pending || (e < routed_.size() && routed_[e] &&
                      (state.gate_up == ReadState::Pending || state.down == ReadState::Pending));
        }
        const bool backpressure = in_flight_ >= options_.max_in_flight;
        if (!pending && !backpressure) { return NextResult::Empty; }
        changed_.wait(lock);
    }
}

bool ReadyFirstScheduler::acknowledge(std::uint32_t wave) {
    std::vector<std::uint64_t> leases;
    {
        std::lock_guard lock(mutex_);
        auto it = std::find_if(waves_.begin(), waves_.end(), [&](const WaveState& w) {
            return w.work.wave == wave && w.work.generation == call_.generation;
        });
        if (it == waves_.end() || it->acknowledged) { return false; }
        it->acknowledged = true;
        if (in_flight_ == 0) {
            mark_failure_locked("ready-first: acknowledgement underflow");
            return false;
        }
        --in_flight_;
        ++stats_.acknowledgements;
        for (const auto e : it->work.experts) {
            auto& state = experts_[std::size_t(e)];
            if (it->work.projection == Projection::GateUp) {
                state.gate_up_acknowledged = true;
            } else {
                if (it->work.projection == Projection::Full) { state.full_acknowledged = true; }
                // Down and whole-expert work are the last readers of the
                // guarded gate/up product.  Full fallback also releases a
                // lease reserved by an unused split completion.
                retire_locked(*it, leases);
                if (it->work.projection == Projection::Down) {
                    state.down_dispatched = true;
                    state.down_acknowledged = true;
                }
            }
        }
        changed_.notify_all();
    }
    if (retire_fn_) {
        for (const auto lease : leases) { retire_fn_(lease); }
    }
    return true;
}

void ReadyFirstScheduler::retire_locked(WaveState& wave, std::vector<std::uint64_t>& leases) {
    if (wave.retired) { return; }
    wave.retired = true;
    for (const auto e : wave.work.experts) {
        auto& state = experts_[std::size_t(e)];
        if (state.scratch_lease != 0 && !state.scratch_retired) {
            state.scratch_retired = true;
            leases.push_back(state.scratch_lease);
            ++stats_.retired_leases;
        }
    }
}

void ReadyFirstScheduler::mark_failure_locked(const std::string& reason) {
    if (!failed_) { ++stats_.failures; }
    failed_ = true;
    if (failure_.empty()) { failure_ = reason; }
    // A failed read must not leave a captured wait asleep forever.  Producers
    // can still finish their physical reads, but their completions cannot make
    // this call consumable.
    for (auto& state : experts_) {
        if (state.gate_up == ReadState::Pending) { state.gate_up = ReadState::Failed; }
        if (state.down == ReadState::Pending) { state.down = ReadState::Failed; }
    }
    changed_.notify_all();
}

void ReadyFirstScheduler::fail_expert(std::int32_t expert, const std::string& reason) {
    std::lock_guard lock(mutex_);
    if (!active_ || expert < 0 || std::size_t(expert) >= experts_.size()) { return; }
    auto& state = experts_[std::size_t(expert)];
    state.gate_up = state.down = ReadState::Failed;
    mark_failure_locked(reason.empty() ? "ready-first: expert read failed" : reason);
}

void ReadyFirstScheduler::cancel() {
    std::lock_guard lock(mutex_);
    if (!active_ || cancelled_) { return; }
    cancelled_ = true;
    ++stats_.cancelled;
    if (failure_.empty()) { failure_ = "ready-first: call cancelled"; }
    for (auto& state : experts_) {
        if (state.gate_up == ReadState::Pending) { state.gate_up = ReadState::Failed; }
        if (state.down == ReadState::Pending) { state.down = ReadState::Failed; }
    }
    changed_.notify_all();
}

bool ReadyFirstScheduler::all_terminal_locked() const {
    for (std::size_t e = 0; e < experts_.size(); ++e) {
        if (e >= routed_.size() || !routed_[e]) { continue; }
        const auto& state = experts_[e];
        if (state.gate_up == ReadState::Pending || state.down == ReadState::Pending) { return false; }
    }
    return true;
}

bool ReadyFirstScheduler::all_acknowledged_locked() const {
    for (const auto& wave : waves_) {
        if (!wave.acknowledged) { return false; }
    }
    // Failure/cancellation teardown drains physical work, not a partial
    // logical result.  A successful call, however, is not drained until every
    // routed expert has executed its required contribution exactly once.
    if (failed_ || cancelled_) { return true; }
    for (std::size_t e = 0; e < experts_.size(); ++e) {
        if (e >= routed_.size() || !routed_[e]) { continue; }
        const auto& state = experts_[e];
        if (state.full_dispatched) {
            if (!state.full_acknowledged) { return false; }
        } else if (state.gate_up_dispatched || state.down_dispatched) {
            if (!state.gate_up_acknowledged || !state.down_acknowledged ||
                !state.gate_up_product) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

void ReadyFirstScheduler::wait_drained() {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return !active_ || (all_terminal_locked() && all_acknowledged_locked()); });
}

bool ReadyFirstScheduler::failed() const {
    std::lock_guard lock(mutex_);
    return failed_;
}
bool ReadyFirstScheduler::cancelled() const {
    std::lock_guard lock(mutex_);
    return cancelled_;
}
bool ReadyFirstScheduler::drained() const {
    std::lock_guard lock(mutex_);
    return !active_ || (all_terminal_locked() && all_acknowledged_locked());
}
SchedulerStats ReadyFirstScheduler::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}
std::string ReadyFirstScheduler::failure_reason() const {
    std::lock_guard lock(mutex_);
    return failure_;
}
void ReadyFirstScheduler::set_retire_callback(RetireFn fn) {
    std::lock_guard lock(mutex_);
    retire_fn_ = std::move(fn);
}

WavePlanSession::WavePlanSession(std::uint32_t experts_count, std::uint32_t wave_slots,
                                 std::uint32_t early_experts_per_wave,
                                 const std::vector<std::uint8_t>& routed_mask,
                                 const std::vector<std::uint8_t>& resident_mask)
    : experts_count_(experts_count), wave_slots_(wave_slots),
      early_experts_per_wave_(early_experts_per_wave),
      routed_(routed_mask), resident_(resident_mask), ready_bits_(experts_count, 0),
      assigned_(experts_count, 0), assigned_slot_(experts_count, -1) {
    if (experts_count == 0 || wave_slots < 2 || early_experts_per_wave == 0 ||
        routed_mask.size() != experts_count || resident_mask.size() != experts_count) {
        throw std::invalid_argument("ready-first plan: invalid geometry or mask size");
    }
    for (std::uint32_t e = 0; e < experts_count; ++e) {
        if (resident_[e] != 0) {
            if (!routed_[e]) {
                throw std::invalid_argument("ready-first plan: resident expert is not routed");
            }
            ready_bits_[e] = 3;
            assigned_[e] = 1; // assigned to slot 0 by construction
            assigned_slot_[e] = 0;
        }
    }
}

bool WavePlanSession::full_ready(std::uint32_t e) const noexcept {
    return (ready_bits_[e] & 3u) == 3u;
}

PlanEventResult WavePlanSession::note_device_ready(std::int32_t expert, std::uint8_t kind) {
    if (aborted_ || expert < 0 || static_cast<std::uint32_t>(expert) >= experts_count_ ||
        kind > 2) {
        ++rejected_events_;
        return PlanEventResult::Rejected;
    }
    const auto e = static_cast<std::uint32_t>(expert);
    if (!routed_[e] || resident_[e]) {
        ++unrouted_events_;
        return PlanEventResult::Unrouted;
    }
    // kind encoding matches T4.3 transport::Projection: 0 Whole, 1 GateUp, 2 Down.
    const std::uint8_t mask = kind == 0 ? 3u : (kind == 1 ? 1u : 2u);
    if ((ready_bits_[e] & mask) == mask) {
        ++duplicate_events_;
        return PlanEventResult::Duplicate;
    }
    ready_bits_[e] |= mask;
    ++accepted_events_;
    return PlanEventResult::Accepted;
}

std::optional<PlannedWave> WavePlanSession::next_publication(bool allow_fallback) {
    if (aborted_ || next_slot_ >= wave_slots_) { return std::nullopt; }
    const auto all_assigned = [&] {
        for (std::uint32_t e = 0; e < experts_count_; ++e) {
            if (routed_[e] && !assigned_[e]) { return false; }
        }
        return true;
    };

    const std::uint32_t slot = next_slot_;
    PlannedWave wave;
    wave.slot = slot;

    if (slot == 0) {
        wave.state = WaveState::Ready;
        for (std::uint32_t e = 0; e < experts_count_; ++e) {
            if (routed_[e] && resident_[e]) { wave.experts.push_back(static_cast<std::int32_t>(e)); }
        }
        if (wave.experts.empty()) { wave.state = WaveState::Empty; }
    } else {
        const bool last_slot = slot + 1 == wave_slots_;
        if (allow_fallback) {
            // All remaining experts belong in the single final fallback wave (slot W-1), which
            // mirrors M4's whole missing project after `prepared`. Unused early slots are Empty.
            if (!last_slot) {
                wave.state = WaveState::Empty;
            } else {
                for (std::uint32_t e = 0; e < experts_count_; ++e) {
                    if (routed_[e] && !assigned_[e]) {
                        wave.experts.push_back(static_cast<std::int32_t>(e));
                        wave.has_missing = true;
                    }
                }
                wave.state = wave.experts.empty() ? WaveState::Empty : WaveState::Ready;
            }
        } else {
            // Before the delivery barrier: early missing waves only for whole-ready missing
            // experts; once every routed expert is already covered, publish deterministic
            // Empty markers for the remaining slots without waiting for `prepared`.
            if (last_slot) {
                // Final slot can publish before `prepared` only when every remaining unassigned
                // routed expert is already whole-ready (nothing would be left for fallback).
                bool any_remaining = false;
                bool all_remaining_ready = true;
                for (std::uint32_t e = 0; e < experts_count_; ++e) {
                    if (!routed_[e] || assigned_[e]) { continue; }
                    any_remaining = true;
                    if (resident_[e] || !full_ready(e)) { all_remaining_ready = false; }
                    wave.experts.push_back(static_cast<std::int32_t>(e));
                    wave.has_missing = true;
                }
                if (all_remaining_ready && any_remaining) {
                    wave.state = WaveState::Ready;
                } else if (!any_remaining) {
                    wave.state = WaveState::Empty;
                    wave.has_missing = false;
                } else {
                    wave.experts.clear();
                    wave.has_missing = false;
                    return std::nullopt;
                }
            } else {
                for (std::uint32_t e = 0;
                     e < experts_count_ &&
                     wave.experts.size() < std::size_t(early_experts_per_wave_);
                     ++e) {
                    if (!routed_[e] || assigned_[e] || resident_[e] || !full_ready(e)) {
                        continue;
                    }
                    wave.experts.push_back(static_cast<std::int32_t>(e));
                    wave.has_missing = true;
                }
                if (!wave.experts.empty()) {
                    wave.state = WaveState::Ready;
                } else if (all_assigned()) {
                    wave.state = WaveState::Empty;
                    wave.has_missing = false;
                } else {
                    return std::nullopt;
                }
            }
        }
    }

    if (wave.state == WaveState::Ready) {
        for (const auto e : wave.experts) {
            const auto ue = static_cast<std::uint32_t>(e);
            assigned_[ue] = 1;
            assigned_slot_[ue] = static_cast<int>(slot);
        }
    }
    ++next_slot_;
    return wave;
}

bool WavePlanSession::verify_exact_partition(const std::vector<PlannedWave>& waves,
                                             std::uint32_t experts_count,
                                             std::uint32_t wave_slots,
                                             const std::vector<std::uint8_t>& routed_mask) {
    if (waves.size() != wave_slots || routed_mask.size() != experts_count) { return false; }
    std::vector<std::uint8_t> seen(experts_count, 0);
    for (std::uint32_t s = 0; s < wave_slots; ++s) {
        const auto& w = waves[s];
        if (w.slot != s) { return false; }
        if (w.state == WaveState::Empty) {
            if (!w.experts.empty()) { return false; }
            continue;
        }
        if (w.state != WaveState::Ready || w.experts.empty()) { return false; }
        for (std::size_t i = 0; i < w.experts.size(); ++i) {
            const auto e = w.experts[i];
            if (e < 0 || static_cast<std::uint32_t>(e) >= experts_count) { return false; }
            if (i > 0 && w.experts[i - 1] >= e) { return false; } // ascending & unique
            const auto ue = static_cast<std::uint32_t>(e);
            if (!routed_mask[ue] || seen[ue]) { return false; }
            seen[ue] = 1;
        }
    }
    for (std::uint32_t e = 0; e < experts_count; ++e) {
        if (routed_mask[e] && !seen[e]) { return false; }
    }
    return true;
}

unsigned long long fixed_contribution(float value, float weight) {
    return static_cast<unsigned long long>(ops::fixed_product(value, weight));
}

unsigned long long fixed_sum(const float* values, const float* weights, std::size_t count) {
    if (count == 0) { return 0; }
    if (values == nullptr || weights == nullptr) {
        throw std::invalid_argument("ready-first: null fixed-sum input");
    }
    unsigned long long sum = 0;
    for (std::size_t i = 0; i < count; ++i) { sum += fixed_contribution(values[i], weights[i]); }
    return sum;
}

} // namespace ninfer::hy41_t2
