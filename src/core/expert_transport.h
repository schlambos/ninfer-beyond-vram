#pragma once

// T4 (Hy4.1 M5): transport planning, projection-level readiness, bounded staging state,
// demand-aware prefetch gating and physical traffic accounting for ExpertDelivery.
//
// Portable C++ only (no CUDA headers) so the adversarial completion-order fixtures in
// tests/test_expert_transport.cpp run as a bounded CPU-only test on any host.
//
// Attribution / donor notes (see RESULT-t4.md for full dispositions):
//  - Read planning keeps Matt's weighted 62.5%/37.5% 4 MiB mirror stripe, 4 KiB O_DIRECT
//    cover and 512 KiB sub-chunking (M4 52cb5229, core/expert_mirror.h, expert_direct.h).
//  - Multi-part bounded staging state and an explicit fill/read/copy lifecycle are adapted
//    from iamwavecut/ninfer-all #1428 (676dc930e, 8c338f36d, b85613673, 00edc2b23, c5cc23199;
//    tests/test_file_read_pool.cpp at 8627b1d) for Matt's io_uring direct path.
//  - Projection-aware readiness and independent completion tracking follow the split
//    staging / ready-vs-in-flight distinctions in 13thblade/ninfer-all-QSA qsa-lookahead
//    (91af426b5, 6197215e4, f63c1b660, 5fa4371a3), Basalt #4219/#4856/#4882/#4823,
//    Basalt-Ada #112 (700f52d1c) and Basalt-Ampere's per-blob ReadState Pending/Ready/
//    Failed + wait_one() progress (include/basalt/core/file_reads.hpp, MIT, b85f4f14a),
//    adapted to raw Q4_K_M gate_up/down blobs (never STQ) and explicit range tokens.
//  - Accounting keeps requested file bytes separate from aligned O_DIRECT cover and
//    completed bytes, and never double-counts a prefetched byte later used by demand.

#include "core/expert_mirror.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer {
namespace transport {

inline constexpr std::uint64_t kDirectAlign = 4096;
inline constexpr std::uint64_t kSectorAlign = 512;

inline constexpr std::uint64_t align_up(std::uint64_t value, std::uint64_t unit) noexcept {
    return unit ? (value + unit - 1) / unit * unit : value;
}
inline constexpr std::uint64_t align_down(std::uint64_t value, std::uint64_t unit) noexcept {
    return unit ? value / unit * unit : value;
}
inline constexpr std::uint64_t direct_lead(std::uint64_t offset) noexcept {
    return offset % kDirectAlign;
}
inline constexpr std::uint64_t direct_cover(std::uint64_t offset,
                                            std::uint64_t bytes) noexcept {
    return bytes ? align_up(direct_lead(offset) + bytes, kDirectAlign) : 0;
}
inline constexpr bool is_aligned(std::uint64_t value, std::uint64_t unit) noexcept {
    return unit != 0 && value % unit == 0;
}

using Clock = std::chrono::steady_clock;
[[nodiscard]] inline std::uint64_t monotonic_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
            .count());
}

// ---------------------------------------------------------------------------
// Projection ownership
// ---------------------------------------------------------------------------

enum class Projection : std::uint8_t {
    Whole  = 0, // fallback: all blobs of an expert must land before readiness
    GateUp = 1, // Q4_K/Q6_K gate_up blob (blob 0 of a standard 2-blob Hy4 layer)
    Down   = 2  // Q4_K/Q6_K down blob (blob 1)
};

[[nodiscard]] inline const char* projection_name(Projection p) noexcept {
    switch (p) {
    case Projection::GateUp: return "gate_up";
    case Projection::Down: return "down";
    case Projection::Whole: return "whole";
    }
    return "unknown";
}

// The standard non-MXFP8 ABI has two blobs and four aliases:
//   {0,0} gate, {0,width*row_bytes} up, {0,0} [gate;up], {1,0} down.
// MXFP8's four blobs alias differently and stays Whole (no split readiness). Any other
// layout also stays Whole, giving unsupported paths the original full-expert fallback.
struct ProjectionLayout {
    bool split_ready = false;
    std::vector<Projection> blob_projection;
};

template <class Alias>
[[nodiscard]] inline ProjectionLayout infer_projection_layout(const std::vector<Alias>& aliases,
                                                              std::size_t blob_count) {
    ProjectionLayout out;
    out.blob_projection.assign(blob_count, Projection::Whole);
    if (blob_count == 2 && aliases.size() == 4 &&
        aliases[0].blob == 0 && aliases[0].offset == 0 &&
        aliases[1].blob == 0 && aliases[1].offset > 0 &&
        aliases[2].blob == 0 && aliases[2].offset == 0 &&
        aliases[3].blob == 1 && aliases[3].offset == 0) {
        out.split_ready = true;
        out.blob_projection[0] = Projection::GateUp;
        out.blob_projection[1] = Projection::Down;
    }
    return out;
}

[[nodiscard]] inline Projection blob_projection(const ProjectionLayout& layout,
                                                std::size_t blob) noexcept {
    if (blob < layout.blob_projection.size()) { return layout.blob_projection[blob]; }
    return Projection::Whole;
}

// ---------------------------------------------------------------------------
// Cold read planning
// ---------------------------------------------------------------------------

struct LogicalRead {
    std::size_t file = 0;          // artifact file index (mirror copy is chosen by offset)
    std::uint64_t offset = 0;      // logical file offset
    std::uint64_t bytes = 0;
    Projection projection = Projection::Whole;
    std::uint32_t order = 0;       // stable expert/route order within the call
    std::uint64_t destination_offset = 0; // byte offset inside the parent logical read
};

struct PhysicalRead {
    std::size_t source_index = 0;  // index in the LogicalRead input
    std::size_t file = 0;          // actual file index handed to FileReadQueue
    std::size_t base_file = 0;     // artifact file index
    std::uint64_t offset = 0;      // logical offset of this physical piece
    std::uint64_t bytes = 0;       // logical payload bytes of this piece
    std::uint64_t physical_offset = 0; // 4 KiB-aligned cover start (direct mode)
    std::uint64_t cover_bytes = 0;     // O_DIRECT cover payload (bytes when !direct)
    std::uint32_t prefix = 0;      // bytes before `offset` in its 4 KiB block
    std::uint8_t drive = 0;        // 0 = artifact/primary, 1 = mirror (weighted stripe)
    Projection projection = Projection::Whole;
    std::uint32_t order = 0;
    std::uint64_t destination_offset = 0;
    std::uint32_t schedule_rank = 0;
};

struct ColdReadPlanConfig {
    std::size_t artifact_files = 0;      // 0: no drive mirror, file indices unchanged
    std::uint64_t max_subchunk = 512ULL << 10;
    bool direct = true;
    bool gate_up_first = true;
    // 0: all GateUp ranges precede all Down ranges (Down is never dropped or cancelled).
    // >0: after every `max_gate_up_lead` GateUp pieces, admit one Down piece so the last
    // down stripe cannot be starved behind a long gate/up frontier.
    std::uint32_t max_gate_up_lead = 0;
    // Optional coalescing of adjacent pieces with matching drive/file/target before
    // sub-chunking. Disabled by default; kept for callers with many tiny extents.
    std::uint64_t coalesce_limit = 0;
};

[[nodiscard]] inline std::vector<PhysicalRead> plan_cold_reads(
    std::span<const LogicalRead> reads, const ColdReadPlanConfig& cfg) {
    std::vector<PhysicalRead> physical;
    std::size_t reserve = reads.size();
    for (const auto& r : reads) {
        if (r.bytes == 0) { continue; }
        const std::uint64_t max_piece =
            cfg.max_subchunk ? std::min<std::uint64_t>(cfg.max_subchunk, r.bytes) : r.bytes;
        reserve += static_cast<std::size_t>((r.bytes + max_piece - 1) / std::max<std::uint64_t>(1, max_piece));
    }
    physical.reserve(reserve);

    for (std::size_t i = 0; i < reads.size(); ++i) {
        const auto& r = reads[i];
        if (r.bytes == 0) { continue; }
        const std::size_t base_file = cfg.artifact_files ? (r.file % cfg.artifact_files) : r.file;
        std::uint64_t done = 0;
        while (done < r.bytes) {
            const std::uint64_t cur = r.offset + done;
            std::uint64_t max_len = r.bytes - done;
            if (cfg.artifact_files) {
                max_len = std::min<std::uint64_t>(max_len, expert_mirror_run_remaining(cur));
            }
            if (cfg.max_subchunk) { max_len = std::min(max_len, cfg.max_subchunk); }
            const std::uint64_t len = max_len;
            const std::uint8_t drive = cfg.artifact_files
                ? static_cast<std::uint8_t>(expert_mirror_copy(cur))
                : std::uint8_t(0);
            const std::size_t actual_file =
                cfg.artifact_files ? base_file + cfg.artifact_files * drive : base_file;
            PhysicalRead p;
            p.source_index = i;
            p.base_file = base_file;
            p.file = actual_file;
            p.offset = cur;
            p.bytes = len;
            p.prefix = cfg.direct ? static_cast<std::uint32_t>(cur % kDirectAlign) : 0;
            p.physical_offset = cfg.direct ? align_down(cur, kDirectAlign) : cur;
            p.cover_bytes = cfg.direct ? direct_cover(cur, len) : len;
            p.drive = drive;
            p.projection = r.projection;
            p.order = r.order;
            p.destination_offset = r.destination_offset + done;
            physical.push_back(p);
            done += len;
        }
    }

    if (!cfg.gate_up_first) {
        // Keep the existing full-expert order: all pieces sort by offset in FileReadQueue.
        for (auto& p : physical) { p.schedule_rank = 0; }
        return physical;
    }

    std::vector<std::size_t> gate_up, down, other;
    gate_up.reserve(physical.size());
    down.reserve(physical.size());
    other.reserve(physical.size());
    for (std::size_t i = 0; i < physical.size(); ++i) {
        switch (physical[i].projection) {
        case Projection::GateUp: gate_up.push_back(i); break;
        case Projection::Down: down.push_back(i); break;
        default: other.push_back(i); break;
        }
    }
    auto by_order_offset = [&](std::size_t a, std::size_t b) {
        const auto& x = physical[a];
        const auto& y = physical[b];
        if (x.order != y.order) { return x.order < y.order; }
        if (x.offset != y.offset) { return x.offset < y.offset; }
        return x.file < y.file;
    };
    std::stable_sort(gate_up.begin(), gate_up.end(), by_order_offset);
    std::stable_sort(down.begin(), down.end(), by_order_offset);

    std::uint32_t rank = 0;
    if (cfg.max_gate_up_lead == 0) {
        for (const auto i : gate_up) { physical[i].schedule_rank = 0; }
        for (const auto i : other) { physical[i].schedule_rank = 1; }
        for (const auto i : down) { physical[i].schedule_rank = 2; }
        return physical;
    }
    std::size_t gi = 0, di = 0;
    while (gi < gate_up.size() || di < down.size()) {
        for (std::uint32_t n = 0; n < cfg.max_gate_up_lead && gi < gate_up.size(); ++n) {
            physical[gate_up[gi++]].schedule_rank = rank;
        }
        ++rank;
        if (di < down.size()) { physical[down[di++]].schedule_rank = rank; }
        ++rank;
    }
    for (const auto i : other) { physical[i].schedule_rank = rank; }
    return physical;
}

// Coalesce adjacent planned pieces when they are contiguous in the same file, target,
// projection and order and do not exceed `max_bytes`. Never merges across a drive switch
// or a required direct padding boundary.
[[nodiscard]] inline std::vector<PhysicalRead> coalesce_physical_reads(
    std::span<const PhysicalRead> input, std::uint64_t max_bytes,
    std::uint8_t* destination_base = nullptr) {
    std::vector<PhysicalRead> out;
    out.reserve(input.size());
    for (const auto& p : input) {
        if (!out.empty()) {
            auto& last = out.back();
            const bool contiguous_file = last.file == p.file && last.offset + last.bytes == p.offset;
            const bool contiguous_dest = last.source_index == p.source_index &&
                last.destination_offset + last.bytes == p.destination_offset;
            const bool same_schedule = last.schedule_rank == p.schedule_rank &&
                last.projection == p.projection && last.order == p.order &&
                last.drive == p.drive;
            const bool fits = max_bytes == 0 || last.bytes + p.bytes <= max_bytes;
            if (contiguous_file && contiguous_dest && same_schedule && fits) {
                (void)destination_base;
                last.bytes += p.bytes;
                last.cover_bytes = p.cover_bytes + (p.physical_offset - last.physical_offset);
                continue;
            }
        }
        out.push_back(p);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Completion tracking & slot lifetime
// ---------------------------------------------------------------------------

struct TransferKey {
    std::uint64_t request = 0;
    std::uint64_t generation = 0; // slot generation (0: bank/scratch)
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    Projection projection = Projection::Whole;

    [[nodiscard]] bool operator==(const TransferKey& o) const noexcept {
        return request == o.request && generation == o.generation && layer == o.layer &&
               expert == o.expert && projection == o.projection;
    }
    [[nodiscard]] bool operator<(const TransferKey& o) const noexcept {
        return std::tie(layer, expert, projection, generation, request) <
               std::tie(o.layer, o.expert, o.projection, o.generation, o.request);
    }
};

struct TransferKeyHash {
    [[nodiscard]] std::size_t operator()(const TransferKey& k) const noexcept {
        std::uint64_t h = k.request * 0x9e3779b97f4a7c15ULL;
        h ^= (std::uint64_t(k.layer) << 32) ^ k.expert;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (std::uint64_t(k.generation) << 8) ^ static_cast<std::uint8_t>(k.projection);
        h ^= h >> 31;
        return static_cast<std::size_t>(h);
    }
};

struct RangeSpec {
    std::uint32_t blob = 0;
    std::size_t file = 0;
    std::uint8_t drive = 0;
    std::uint64_t offset = 0;          // logical file offset
    std::uint64_t bytes = 0;           // required logical payload
    std::uint64_t physical_offset = 0; // aligned cover start for direct reads
    std::uint64_t cover_bytes = 0;     // aligned cover required (== bytes when not direct)
    bool requires_full_cover = false;  // direct I/O: reject short padding reads
    bool requires_alignment = false;   // reject non-4 KiB cover start/size
    bool preloaded = false;            // host RAM source already present; no file range
    std::uint64_t destination_offset = 0;
};

struct RangeCompletion {
    std::uint64_t bytes_read = 0;       // logical bytes returned
    std::uint64_t cover_bytes_read = 0; // aligned cover bytes returned (direct)
    int error = 0;                      // 0 success; nonzero failure (errno or -sentinel)
    bool partial = false;               // explicit partial-transfer rejection
    std::uint64_t completed_ns = 0;
};

enum class CompletionOutcome : std::uint8_t {
    Accepted = 0,
    HostReady,
    Duplicate,
    Stale,
    ShortRead,
    IncompleteCover,
    Misaligned,
    Failed,
    Cancelled,
    IncompletePadding
};

struct ProjectionState {
    bool declared = false;
    bool finalized = false;
    bool host_ready = false;
    bool device_submitted = false;
    bool device_ready = false;
    bool failed = false;
    bool cancelled = false;
    bool host_published = false;
    bool device_published = false;
    std::uint64_t expected_bytes = 0;
    std::uint64_t declared_range_bytes = 0;
    std::uint64_t preloaded_bytes = 0;
    std::uint64_t received_bytes = 0;
    std::size_t ranges_total = 0;
    std::size_t ranges_completed = 0;
    std::uint64_t fence = 0;             // opaque event/fence id (0: none)
    bool table_required = true;
    std::uint64_t required_table_generation = 0;
    std::uint64_t uploaded_table_generation = 0;
    std::uint64_t host_ready_ns = 0;
    std::uint64_t device_ready_ns = 0;
};

struct ProjectionReadyEvent {
    TransferKey key;
    std::uint64_t bytes = 0;
    std::uint64_t fence = 0;
    std::uint64_t table_generation = 0;
    std::uint64_t ready_ns = 0;
    bool device_ready = false; // false: host data ready only; true: fence+table valid
};

// Tracks every physical stripe/range to its requested projection and slot generation.
// Rules enforced here (fixtures cover each):
//  - publication happens only after every required range was declared and completed;
//  - a short read, incomplete direct cover/padding, misalignment or partial rejection fails
//    the projection and suppresses readiness;
//  - duplicate and stale callbacks never complete a range twice or resurrect a request;
//  - host data readiness is distinct from device readiness; device readiness also requires
//    the recorded fence to be signalled and the required table generation uploaded.
class CompletionTracker {
public:
    using HostReadyFn = std::function<void(const ProjectionReadyEvent&)>;
    using DeviceReadyFn = std::function<void(const ProjectionReadyEvent&)>;

    void set_callbacks(HostReadyFn host_ready, DeviceReadyFn device_ready = {}) {
        std::lock_guard lock(mu_);
        host_ready_ = std::move(host_ready);
        device_ready_ = std::move(device_ready);
    }

    // Starts a new request/operation; all earlier tokens and projections become stale.
    std::uint64_t begin_request(std::uint64_t request_generation = 0) {
        std::lock_guard lock(mu_);
        stale_tokens_ += token_to_key_.size();
        projections_.clear();
        token_to_key_.clear();
        fence_to_keys_.clear();
        fence_signaled_.clear();
        host_ready_queue_.clear();
        device_ready_queue_.clear();
        active_request_ = request_generation ? request_generation : (active_request_ + 1);
        if (active_request_ == 0) { active_request_ = 1; }
        return active_request_;
    }

    [[nodiscard]] std::uint64_t active_request() const noexcept {
        std::lock_guard lock(mu_);
        return active_request_;
    }

    // Declares a projection and its exact expected byte count before ranges are added.
    // `expected_bytes` must equal the sum of preloaded + non-preloaded range bytes.
    void declare(const TransferKey& key, std::uint64_t expected_bytes,
                 bool table_required = true) {
        std::lock_guard lock(mu_);
        ensure_request_locked(key.request);
        auto& st = projections_[key];
        st = ProjectionState{};
        st.declared = true;
        st.expected_bytes = expected_bytes;
        st.table_required = table_required;
        st.required_table_generation = table_required ? 1 : 0;
        ++declared_total_;
    }

    // Requires a specific layer table generation (the generation must be marked uploaded
    // by mark_table_uploaded[layer] before device readiness can publish).
    bool require_table_generation(const TransferKey& key, std::uint64_t generation) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end() || !it->second.declared) { return false; }
        it->second.table_required = generation != 0;
        it->second.required_table_generation = generation;
        return true;
    }

    // Adds a physical range, returning its unique completion token. Throws
    // std::invalid_argument on a range that cannot belong to a valid plan (overflow,
    // invalid direct alignment) so tests can inject misalignment deterministically.
    std::uint64_t add_range(const TransferKey& key, const RangeSpec& spec) {
        if (spec.bytes == 0 && !spec.preloaded) {
            throw std::invalid_argument("transport: empty range");
        }
        if (spec.bytes > std::numeric_limits<std::uint64_t>::max() - spec.offset ||
            spec.cover_bytes > std::numeric_limits<std::uint64_t>::max() - spec.bytes) {
            throw std::invalid_argument("transport: range overflow");
        }
        if (spec.requires_full_cover && spec.cover_bytes < spec.bytes) {
            throw std::invalid_argument("transport: direct cover shorter than payload");
        }
        const std::uint64_t token = next_token_++;
        std::vector<ProjectionReadyEvent> events;
        {
            std::lock_guard lock(mu_);
            ensure_request_locked(key.request);
            auto it = projections_.find(key);
            if (it == projections_.end() || !it->second.declared) {
                throw std::invalid_argument("transport: range for undeclared projection");
            }
            auto& st = it->second;
            if (st.finalized) { throw std::invalid_argument("transport: range after finalize"); }
            RangeState rs;
            rs.token = token;
            rs.key = key;
            rs.blob = spec.blob;
            rs.offset = spec.offset;
            rs.bytes = spec.bytes;
            rs.physical_offset = spec.physical_offset;
            rs.cover_bytes = spec.cover_bytes;
            rs.requires_full_cover = spec.requires_full_cover;
            rs.requires_alignment = spec.requires_alignment;
            rs.preloaded = spec.preloaded;
            rs.drive = spec.drive;
            rs.completed = spec.preloaded;
            rs.completed_bytes = spec.preloaded ? spec.bytes : 0;
            rs.completed_cover = spec.preloaded ? spec.cover_bytes : 0;
            st.ranges_total += 1;
            ++ranges_declared_total_;
            st.declared_range_bytes += spec.bytes;
            if (spec.preloaded) {
                st.preloaded_bytes += spec.bytes;
                st.received_bytes += spec.bytes;
                st.ranges_completed += 1;
                ++ranges_completed_total_;
            }
            if (st.declared_range_bytes > st.expected_bytes) {
                st.failed = true;
                ++failures_;
            }
            token_to_key_.emplace(token, key);
            ranges_.emplace(token, rs);
            maybe_finalize_locked(key);
            if (!st.failed && st.declared_range_bytes == st.expected_bytes) {
                maybe_host_ready_locked(key, events, 0);
            }
        }
        dispatch(events);
        return token;
    }

    // Declares a range expected to be split by the planner; convenience wrapper around
    // plan_cold_reads that keeps the caller's logical range identity.
    std::vector<std::uint64_t> add_planned_ranges(
        const TransferKey& key, std::uint32_t blob, std::uint64_t logical_offset,
        std::span<const PhysicalRead> pieces, bool direct) {
        std::vector<std::uint64_t> tokens;
        tokens.reserve(pieces.size());
        for (const auto& p : pieces) {
            RangeSpec spec;
            spec.blob = blob;
            spec.file = p.file;
            spec.drive = p.drive;
            spec.offset = p.offset;
            spec.bytes = p.bytes;
            spec.physical_offset = p.physical_offset;
            spec.cover_bytes = direct ? direct_cover(p.offset, p.bytes) : p.bytes;
            spec.requires_full_cover = direct;
            spec.requires_alignment = direct;
            spec.destination_offset = p.offset - logical_offset;
            tokens.push_back(add_range(key, spec));
        }
        return tokens;
    }

    CompletionOutcome complete_range(std::uint64_t token, const RangeCompletion& c) {
        std::vector<ProjectionReadyEvent> events;
        CompletionOutcome outcome = CompletionOutcome::Accepted;
        bool host_ready = false;
        {
            std::lock_guard lock(mu_);
            auto rit = ranges_.find(token);
            if (rit == ranges_.end()) {
                ++stale_callbacks_;
                return CompletionOutcome::Stale;
            }
            auto& range = rit->second;
            if (range.key.request != active_request_) {
                ++stale_callbacks_;
                return CompletionOutcome::Stale;
            }
            auto pit = projections_.find(range.key);
            if (pit == projections_.end()) {
                ++stale_callbacks_;
                return CompletionOutcome::Stale;
            }
            auto& st = pit->second;
            if (range.completed || range.failed || range.cancelled) {
                ++duplicate_callbacks_;
                return CompletionOutcome::Duplicate;
            }
            if (st.failed || st.cancelled) {
                if (st.cancelled) { return CompletionOutcome::Cancelled; }
                return CompletionOutcome::Failed;
            }
            if (range.preloaded) {
                ++duplicate_callbacks_;
                return CompletionOutcome::Duplicate;
            }
            if (range.requires_full_cover) {
                if (!is_aligned(range.physical_offset, kDirectAlign) ||
                    !is_aligned(range.cover_bytes, kDirectAlign) ||
                    range.cover_bytes < range.bytes + (range.offset - range.physical_offset)) {
                    return fail_range_locked(rit, st, CompletionOutcome::Misaligned, c);
                }
            }
            if (c.partial) {
                return fail_range_locked(rit, st, CompletionOutcome::Failed, c);
            }
            if (c.error != 0) {
                return fail_range_locked(rit, st, CompletionOutcome::Failed, c);
            }
            if (c.bytes_read < range.bytes) {
                return fail_range_locked(rit, st, CompletionOutcome::ShortRead, c);
            }
            if (range.requires_full_cover) {
                if (range.cover_bytes > range.bytes &&
                    c.cover_bytes_read >= range.bytes && c.cover_bytes_read < range.cover_bytes) {
                    return fail_range_locked(rit, st, CompletionOutcome::IncompletePadding, c);
                }
                if (c.cover_bytes_read < range.cover_bytes) {
                    return fail_range_locked(rit, st,
                                             CompletionOutcome::IncompleteCover, c);
                }
            }
            range.completed = true;
            range.completed_bytes = c.bytes_read;
            range.completed_cover = c.cover_bytes_read;
            st.received_bytes += range.bytes;
            st.ranges_completed += 1;
            ++ranges_completed_total_;
            outcome = CompletionOutcome::Accepted;
            host_ready = maybe_host_ready_locked(range.key, events, c.completed_ns);
        }
        dispatch(events);
        return host_ready ? CompletionOutcome::HostReady : outcome;
    }

    CompletionOutcome reject_range(std::uint64_t token, int error = -1) {
        return complete_range(token, RangeCompletion{0, 0, error, false, monotonic_ns()});
    }

    // Attaches the producer's ordered device fence to a projection. Before host completion
    // this only records intent; publication still waits for all ranges.
    bool mark_device_submitted(const TransferKey& key, std::uint64_t fence) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end() || !it->second.declared || it->second.failed ||
            it->second.cancelled) {
            return false;
        }
        auto& st = it->second;
        if (fence != 0) {
            auto fit = fence_to_keys_.find(fence);
            if (fit != fence_to_keys_.end()) {
                for (const auto& existing : fit->second) {
                    if (!(existing == key)) {
                        // Reusing one fence for another projection/generation would make
                        // one completion alias another; reject rather than publish wrongly.
                        return false;
                    }
                }
            }
            if (st.device_submitted && st.fence != 0 && st.fence != fence) { return false; }
            fence_to_keys_[fence].push_back(key);
        }
        st.device_submitted = true;
        st.fence = fence;
        return true;
    }

    // Marks a device fence (e.g. a recorded cudaEvent_t) signalled. Publication is still
    // withheld until the required table generation was uploaded.
    std::size_t mark_fence_signaled(std::uint64_t fence, std::uint64_t now_ns = 0) {
        std::vector<ProjectionReadyEvent> events;
        std::size_t published = 0;
        {
            std::lock_guard lock(mu_);
            if (fence != 0) { fence_signaled_[fence] = true; }
            auto fit = fence_to_keys_.find(fence);
            if (fit == fence_to_keys_.end()) { return 0; }
            for (const auto& key : fit->second) {
                auto it = projections_.find(key);
                if (it == projections_.end()) { continue; }
                auto& st = it->second;
                if (st.fence != fence || st.device_ready) { continue; }
                st.device_submitted = true;
                if (maybe_device_ready_locked(key, st, events, now_ns)) { ++published; }
            }
        }
        dispatch(events);
        return published;
    }

    // Marks the layer's address table generation as uploaded (queued on the same ordered
    // stream as the data copies, or otherwise visible before the fence signals).
    std::size_t mark_table_uploaded(std::uint32_t layer, std::uint64_t generation) {
        std::vector<ProjectionReadyEvent> events;
        std::size_t published = 0;
        {
            std::lock_guard lock(mu_);
            for (auto& [key, st] : projections_) {
                if (key.layer != layer || !st.declared) { continue; }
                if (generation > st.uploaded_table_generation) {
                    st.uploaded_table_generation = generation;
                }
                if (st.host_ready && st.device_submitted && !st.device_ready) {
                    if (maybe_device_ready_locked(key, st, events, 0)) { ++published; }
                }
            }
        }
        dispatch(events);
        return published;
    }

    std::size_t cancel_request() {
        std::lock_guard lock(mu_);
        std::size_t cancelled = 0;
        for (auto& [key, st] : projections_) {
            if (st.host_published || st.failed || st.cancelled) { continue; }
            st.cancelled = true;
            ++cancelled;
        }
        cancelled_total_ += cancelled;
        for (auto& [token, range] : ranges_) {
            if (!range.completed && !range.failed) { range.cancelled = true; }
        }
        return cancelled;
    }

    bool cancel_projection(const TransferKey& key) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end()) { return false; }
        if (!it->second.cancelled && !it->second.host_published && !it->second.failed) {
            ++cancelled_total_;
        }
        it->second.cancelled = true;
        return true;
    }

    // Ends declaration for one projection. Any unaccounted expected bytes fail it instead
    // of publishing incomplete data.
    bool finalize_projection(const TransferKey& key) {
        std::vector<ProjectionReadyEvent> events;
        bool ok = false;
        {
            std::lock_guard lock(mu_);
            auto it = projections_.find(key);
            if (it == projections_.end()) { return false; }
            auto& st = it->second;
            if (st.declared && st.declared_range_bytes != st.expected_bytes) {
                st.failed = true;
                ++failures_;
            }
            ok = maybe_finalize_locked(key);
            maybe_host_ready_locked(key, events, 0);
        }
        dispatch(events);
        return ok;
    }

    // Fails any declared projection that never received all expected range bytes.
    std::size_t finalize_all() {
        std::vector<ProjectionReadyEvent> events;
        std::size_t incomplete = 0;
        {
            std::lock_guard lock(mu_);
            for (auto& [key, st] : projections_) {
                if (!st.declared || st.host_published || st.failed || st.cancelled) { continue; }
                if (st.declared_range_bytes != st.expected_bytes) {
                    st.failed = true;
                    ++failures_;
                    ++incomplete;
                    continue;
                }
                if (st.declared_range_bytes == st.expected_bytes) {
                    maybe_finalize_locked(key);
                    maybe_host_ready_locked(key, events, 0);
                }
            }
        }
        dispatch(events);
        return incomplete;
    }

    [[nodiscard]] ProjectionState state(const TransferKey& key) const {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end()) { return {}; }
        return it->second;
    }

    [[nodiscard]] std::vector<ProjectionReadyEvent> take_host_ready() {
        std::lock_guard lock(mu_);
        std::vector<ProjectionReadyEvent> out;
        out.swap(host_ready_queue_);
        return out;
    }
    [[nodiscard]] std::vector<ProjectionReadyEvent> take_device_ready() {
        std::lock_guard lock(mu_);
        std::vector<ProjectionReadyEvent> out;
        out.swap(device_ready_queue_);
        return out;
    }

    struct Counters {
        std::uint64_t declared = 0, finalized = 0, host_ready = 0, device_ready = 0;
        std::uint64_t failures = 0, cancelled = 0, duplicate_callbacks = 0,
                      stale_callbacks = 0, stale_tokens = 0;
        std::uint64_t ranges_declared = 0, ranges_completed = 0;
    };
    [[nodiscard]] Counters counters() const {
        std::lock_guard lock(mu_);
        Counters c;
        c.declared = declared_total_;
        c.finalized = finalized_total_;
        c.host_ready = host_ready_total_;
        c.device_ready = device_ready_total_;
        c.failures = failures_;
        c.cancelled = cancelled_total_;
        c.ranges_declared = ranges_declared_total_;
        c.ranges_completed = ranges_completed_total_;
        c.duplicate_callbacks = duplicate_callbacks_;
        c.stale_callbacks = stale_callbacks_;
        c.stale_tokens = stale_tokens_;
        return c;
    }

private:
    struct RangeState {
        std::uint64_t token = 0;
        TransferKey key;
        std::uint32_t blob = 0;
        std::uint64_t offset = 0;
        std::uint64_t bytes = 0;
        std::uint64_t physical_offset = 0;
        std::uint64_t cover_bytes = 0;
        bool requires_full_cover = false;
        bool requires_alignment = false;
        bool preloaded = false;
        std::uint8_t drive = 0;
        bool completed = false;
        bool failed = false;
        bool cancelled = false;
        std::uint64_t completed_bytes = 0;
        std::uint64_t completed_cover = 0;
    };

    void ensure_request_locked(std::uint64_t request) {
        if (active_request_ == 0) { active_request_ = request ? request : 1; }
        if (request != active_request_) {
            // Caller must begin_request before declaring the new generation. Keeping strict
            // rejection turns stale-generation bugs into deterministic exceptions.
            throw std::logic_error("transport: declare/add for stale request generation");
        }
    }

    bool maybe_finalize_locked(const TransferKey& key) {
        auto it = projections_.find(key);
        if (it == projections_.end()) { return false; }
        auto& st = it->second;
        if (!st.declared || st.finalized) { return st.finalized; }
        if (st.declared_range_bytes != st.expected_bytes) { return false; }
        st.finalized = true;
        ++finalized_total_;
        return true;
    }

    CompletionOutcome fail_range_locked(std::map<std::uint64_t, RangeState>::iterator rit,
                                        ProjectionState& st, CompletionOutcome outcome,
                                        const RangeCompletion& c) {
        (void)c;
        rit->second.failed = true;
        st.failed = true;
        ++failures_;
        return outcome;
    }

    bool maybe_host_ready_locked(const TransferKey& key,
                                 std::vector<ProjectionReadyEvent>& events,
                                 std::uint64_t now_ns) {
        auto it = projections_.find(key);
        if (it == projections_.end()) { return false; }
        auto& st = it->second;
        if (!st.declared || st.host_ready || st.failed || st.cancelled) { return false; }
        if (st.ranges_completed != st.ranges_total) { return false; }
        if (!maybe_finalize_locked(key)) { return false; }
        st.host_ready = true;
        ++host_ready_total_;
        st.host_ready_ns = now_ns ? now_ns : monotonic_ns();
        ProjectionReadyEvent ev;
        ev.key = key;
        ev.bytes = st.received_bytes;
        ev.ready_ns = st.host_ready_ns;
        ev.table_generation = st.uploaded_table_generation;
        ev.device_ready = false;
        if (!st.host_published) {
            st.host_published = true;
            host_ready_queue_.push_back(ev);
            if (host_ready_) { events.push_back(ev); }
        }
        if (st.device_submitted) { maybe_device_ready_locked(key, st, events, 0); }
        return true;
    }

    bool maybe_device_ready_locked(const TransferKey& key, ProjectionState& st,
                                   std::vector<ProjectionReadyEvent>& events,
                                   std::uint64_t now_ns) {
        if (!st.host_ready || !st.device_submitted || st.device_ready || st.failed ||
            st.cancelled) {
            return false;
        }
        if (st.fence != 0 && !fence_signaled_[st.fence]) { return false; }
        if (st.table_required && st.uploaded_table_generation < st.required_table_generation) {
            return false;
        }
        st.device_ready = true;
        ++device_ready_total_;
        st.device_ready_ns = now_ns ? now_ns : monotonic_ns();
        ProjectionReadyEvent ev;
        ev.key = key;
        ev.bytes = st.received_bytes;
        ev.fence = st.fence;
        ev.table_generation = st.uploaded_table_generation;
        ev.ready_ns = st.device_ready_ns;
        ev.device_ready = true;
        if (!st.device_published) {
            st.device_published = true;
            device_ready_queue_.push_back(ev);
            if (device_ready_) { events.push_back(ev); }
        }
        return true;
    }

    void dispatch(const std::vector<ProjectionReadyEvent>& events) {
        if (events.empty()) { return; }
        HostReadyFn h;
        DeviceReadyFn d;
        {
            std::lock_guard lock(mu_);
            h = host_ready_;
            d = device_ready_;
        }
        for (const auto& ev : events) {
            if (ev.device_ready) { if (d) { d(ev); } } else { if (h) { h(ev); } }
        }
    }

    mutable std::mutex mu_;
    std::uint64_t active_request_ = 0;
    std::uint64_t next_token_ = 1;
    std::uint64_t declared_total_ = 0, finalized_total_ = 0;
    std::uint64_t host_ready_total_ = 0, device_ready_total_ = 0;
    std::uint64_t cancelled_total_ = 0;
    std::uint64_t ranges_declared_total_ = 0, ranges_completed_total_ = 0;
    std::unordered_map<TransferKey, ProjectionState, TransferKeyHash> projections_;
    std::map<std::uint64_t, RangeState> ranges_;
    std::unordered_map<std::uint64_t, TransferKey> token_to_key_;
    std::unordered_map<std::uint64_t, std::vector<TransferKey>> fence_to_keys_;
    std::unordered_map<std::uint64_t, bool> fence_signaled_;
    std::vector<ProjectionReadyEvent> host_ready_queue_, device_ready_queue_;
    HostReadyFn host_ready_;
    DeviceReadyFn device_ready_;
    std::uint64_t failures_ = 0, duplicate_callbacks_ = 0, stale_callbacks_ = 0,
                  stale_tokens_ = 0;
};

// Consumer-facing producer adapter (T2 lifetime contract):
//  - poll_host() returns projections whose required host bytes are validated (not GPU-ready);
//  - poll_device() returns projections whose ordered device fence signalled AND whose layer
//    address-table generation was uploaded; only these may launch GPU consumers;
//  - split_ready() == false means the producer fell back to whole-expert readiness (unsupported
//    layout, compressed/FXS path, copy-kernel path or opt-in disabled): the consumer must keep
//    its full-expert wait and ignore absent projection events.
// Destinations and slot generations are stable until the consumer retires the generation
// through SlotLifetimeTable; a new request invalidates all earlier tokens and generations.
class ProducerAdapter {
public:
    ProducerAdapter(CompletionTracker& tracker, bool split_ready)
        : tracker_(tracker), split_enabled_(split_ready) {}

    [[nodiscard]] bool split_ready() const noexcept { return split_enabled_; }
    [[nodiscard]] std::uint64_t request() const { return tracker_.active_request(); }
    [[nodiscard]] std::vector<ProjectionReadyEvent> poll_host() {
        return tracker_.take_host_ready();
    }
    [[nodiscard]] std::vector<ProjectionReadyEvent> poll_device() {
        return split_enabled_ ? tracker_.take_device_ready()
                              : std::vector<ProjectionReadyEvent>{};
    }
    void cancel() { (void)tracker_.cancel_request(); }

private:
    CompletionTracker& tracker_;
    bool split_enabled_ = false;
};

// Host/RAM slot lifetime: a slot generation is reclaimable only after all transfer refs
// and all reader refs are released and no stale-generation ref exists. Used to pin down
// release ordering for T2/T3 and for deferred admissions in the fixtures.
class SlotLifetimeTable {
public:
    struct Slot {
        std::uint64_t generation = 1;
        std::uint32_t transfers = 0;
        std::uint32_t readers = 0;
        bool retired = false;
    };
    struct Ref {
        std::uint32_t slot = 0;
        std::uint64_t generation = 0;
        bool transfer = false;
        bool valid = false;
    };

    void add_slot(std::uint32_t slot) { slots_[slot] = Slot{1, 0, 0, false}; }
    bool retire(std::uint32_t slot) {
        auto it = slots_.find(slot);
        if (it == slots_.end()) { return false; }
        if (it->second.transfers || it->second.readers) { return false; }
        it->second.retired = true;
        return true;
    }
    bool advance_generation(std::uint32_t slot) {
        auto it = slots_.find(slot);
        if (it == slots_.end() || it->second.transfers || it->second.readers) { return false; }
        it->second.generation += 1;
        it->second.retired = false;
        return true;
    }
    Ref acquire_transfer(std::uint32_t slot, std::uint64_t generation) {
        auto it = slots_.find(slot);
        if (it == slots_.end() || it->second.retired ||
            it->second.generation != generation) {
            return {};
        }
        ++it->second.transfers;
        return Ref{slot, generation, true, true};
    }
    Ref acquire_reader(std::uint32_t slot, std::uint64_t generation) {
        auto it = slots_.find(slot);
        if (it == slots_.end() || it->second.retired ||
            it->second.generation != generation) {
            return {};
        }
        ++it->second.readers;
        return Ref{slot, generation, false, true};
    }
    bool release(Ref& ref) {
        if (!ref.valid) { return false; }
        auto it = slots_.find(ref.slot);
        ref.valid = false;
        if (it == slots_.end() || it->second.generation != ref.generation) { return false; }
        if (ref.transfer) {
            if (it->second.transfers == 0) { return false; }
            --it->second.transfers;
        } else {
            if (it->second.readers == 0) { return false; }
            --it->second.readers;
        }
        return true;
    }
    [[nodiscard]] bool reclaimable(std::uint32_t slot) const {
        auto it = slots_.find(slot);
        if (it == slots_.end()) { return false; }
        return !it->second.retired && it->second.transfers == 0 && it->second.readers == 0;
    }
    [[nodiscard]] Slot slot(std::uint32_t slot) const {
        auto it = slots_.find(slot);
        return it == slots_.end() ? Slot{} : it->second;
    }

private:
    std::unordered_map<std::uint32_t, Slot> slots_;
};

// ---------------------------------------------------------------------------
// Bounded multi-part staging state (fill -> read -> copy -> recycle)
// ---------------------------------------------------------------------------

// Models the upstream four-part staging ring within a fixed pinned byte budget. One part
// is filling, up to two may be read asynchronously, and older parts' copies may still be
// reading their pinned bytes; a part is never refilled until its copy event is retired.
class BoundedStageRing {
public:
    struct Config {
        std::size_t parts = 4;
        std::uint64_t part_bytes = 32ULL << 20; // 4 x 32 MiB = M4's 128 MiB default
        std::size_t max_reading = 2;            // at most two parts under read at once
    };
    enum class PartState : std::uint8_t { Free, Filling, Reading, Copying };

    explicit BoundedStageRing(Config cfg) : cfg_(cfg) {
        if (cfg_.parts == 0 || cfg_.max_reading == 0 || cfg_.max_reading > cfg_.parts) {
            throw std::invalid_argument("transport: invalid stage ring geometry");
        }
        parts_.resize(cfg_.parts);
    }

    [[nodiscard]] const Config& config() const noexcept { return cfg_; }
    [[nodiscard]] std::uint64_t total_bytes() const noexcept {
        return cfg_.part_bytes * cfg_.parts;
    }
    [[nodiscard]] std::size_t reading() const noexcept { return reading_; }
    [[nodiscard]] std::size_t copying() const noexcept { return copying_; }

    // Returns the part index to fill, or -1 when every free part is busy. If a part is
    // waiting behind max_reading, oldest copy-pending part must be retired via retire_copy.
    int acquire_for_fill() {
        for (std::size_t i = 0; i < parts_.size(); ++i) {
            const std::size_t idx = (cursor_ + i) % parts_.size();
            auto& p = parts_[idx];
            if (p.state == PartState::Free) {
                p.state = PartState::Filling;
                p.bytes = 0;
                p.batch = 0;
                p.fills += 1;
                return int(idx);
            }
        }
        return -1;
    }

    void note_filled(int part, std::uint64_t bytes) {
        auto& p = at(part);
        if (p.state != PartState::Filling) {
            throw std::logic_error("transport: fill on non-filling part");
        }
        if (bytes > cfg_.part_bytes) {
            throw std::invalid_argument("transport: part exceeds pinned budget");
        }
        p.bytes = bytes;
        p.state = PartState::Copying;
        ++copying_;
        cursor_ = (cur_used_next(part) + 1) % parts_.size();
    }

    // Starts reading a filled part if the read concurrency bound allows; returns the
    // assigned batch id or 0 if the caller must land an older reading part first.
    std::uint64_t start_read(int part) {
        auto& p = at(part);
        if (p.state != PartState::Copying || p.batch != 0) { return 0; }
        if (reading_ >= cfg_.max_reading) { return 0; }
        p.state = PartState::Reading;
        p.batch = ++next_batch_;
        if (reading_ == 0) { reading_started_ = monotonic_ns(); }
        ++reading_;
        read_order_.push_back(part);
        return p.batch;
    }

    // Precise state transition when a read lands: the pinned part stays busy until all
    // H2D copies issued from it have been retired.
    bool land_read(std::uint64_t batch, std::uint64_t now_ns = 0) {
        if (read_order_.empty() || batch == 0) { return false; }
        const int part = read_order_.front();
        auto& p = at(part);
        if (p.batch != batch || p.state != PartState::Reading) { return false; }
        read_order_.pop_front();
        if (reading_ > 0) { --reading_; }
        p.state = PartState::Copying;
        p.landed_ns = now_ns ? now_ns : monotonic_ns();
        p.landed_batches += 1;
        if (reading_ == 0) { last_read_span_ns_ = p.landed_ns - reading_started_; }
        return true;
    }

    bool retire_copy(int part) {
        auto& p = at(part);
        if (p.state != PartState::Copying) { return false; }
        p.state = PartState::Free;
        if (copying_ > 0) { --copying_; }
        p.recycled += 1;
        return true;
    }

    bool cancel_part(int part) {
        auto& p = at(part);
        if (p.state == PartState::Reading) {
            auto it = std::find(read_order_.begin(), read_order_.end(), part);
            if (it != read_order_.end()) { read_order_.erase(it); }
            if (reading_ > 0) { --reading_; }
            p.state = PartState::Copying;
            p.landed_ns = monotonic_ns();
            return true;
        }
        return false;
    }

    [[nodiscard]] PartState state(int part) const { return at(part).state; }
    [[nodiscard]] std::uint64_t part_bytes(int part) const { return at(part).bytes; }
    [[nodiscard]] std::uint64_t last_read_span_ns() const noexcept { return last_read_span_ns_; }
    [[nodiscard]] std::size_t fills(int part) const { return at(part).fills; }
    [[nodiscard]] std::size_t recycles(int part) const { return at(part).recycled; }

private:
    struct Part {
        PartState state = PartState::Free;
        std::uint64_t bytes = 0;
        std::uint64_t batch = 0;
        std::uint64_t landed_ns = 0;
        std::size_t fills = 0, recycled = 0, landed_batches = 0;
    };
    Part& at(int part) {
        if (part < 0 || static_cast<std::size_t>(part) >= parts_.size()) {
            throw std::out_of_range("transport: stage part out of range");
        }
        return parts_[static_cast<std::size_t>(part)];
    }
    const Part& at(int part) const {
        if (part < 0 || static_cast<std::size_t>(part) >= parts_.size()) {
            throw std::out_of_range("transport: stage part out of range");
        }
        return parts_[static_cast<std::size_t>(part)];
    }
    std::size_t cur_used_next(int part) const noexcept {
        return static_cast<std::size_t>(part);
    }

    Config cfg_;
    std::vector<Part> parts_;
    std::deque<int> read_order_;
    std::size_t cursor_ = 0, reading_ = 0, copying_ = 0;
    std::uint64_t next_batch_ = 0;
    std::uint64_t reading_started_ = 0, last_read_span_ns_ = 0;
};

// ---------------------------------------------------------------------------
// Demand-aware speculative prefetch gate
// ---------------------------------------------------------------------------

enum class PrefetchVerdict : std::uint8_t {
    Issue = 0,
    DemandBusy,
    CancelledGeneration,
    Expired,
    BudgetFull,
    AlreadyPending
};

struct PrefetchGateConfig {
    std::uint64_t max_inflight_bytes = 8ULL << 20; // bounded speculative payload
    std::uint64_t max_age_ns = 5'000'000;          // 5 ms useful lookahead deadline
    std::uint32_t max_inflight_items = 4;
};

class PrefetchGate {
public:
    explicit PrefetchGate(PrefetchGateConfig cfg = {}) : cfg_(cfg) {}

    void begin_demand() {
        std::lock_guard lock(mu_);
        demand_active_ = true;
        ++demand_epoch_;
    }
    void end_demand() {
        std::lock_guard lock(mu_);
        demand_active_ = false;
    }
    [[nodiscard]] bool demand_active() const {
        std::lock_guard lock(mu_);
        return demand_active_;
    }
    void cancel_before_generation(std::uint64_t generation) {
        std::lock_guard lock(mu_);
        if (generation > cancelled_before_) { cancelled_before_ = generation; }
    }

    PrefetchVerdict evaluate(std::uint64_t id, std::uint64_t generation, std::uint32_t bytes,
                             std::uint64_t queued_ns, std::uint64_t now_ns) {
        std::lock_guard lock(mu_);
        if (demand_active_) { return PrefetchVerdict::DemandBusy; }
        if (generation != 0 && generation <= cancelled_before_) {
            return PrefetchVerdict::CancelledGeneration;
        }
        if (cfg_.max_age_ns && now_ns && queued_ns && now_ns >= queued_ns &&
            now_ns - queued_ns > cfg_.max_age_ns) {
            return PrefetchVerdict::Expired;
        }
        if (pending_.count(id) != 0) { return PrefetchVerdict::AlreadyPending; }
        if (pending_.size() >= cfg_.max_inflight_items ||
            inflight_bytes_ + bytes > cfg_.max_inflight_bytes) {
            return PrefetchVerdict::BudgetFull;
        }
        pending_[id] = Pending{bytes, queued_ns, generation};
        inflight_bytes_ += bytes;
        ++issued_;
        return PrefetchVerdict::Issue;
    }

    void finish(std::uint64_t id, std::uint64_t bytes, bool failed, bool cancelled,
                bool used_by_demand, std::uint64_t completed_ns) {
        std::lock_guard lock(mu_);
        auto it = pending_.find(id);
        if (it != pending_.end()) {
            const std::uint64_t held = it->second.bytes;
            inflight_bytes_ -= std::min(inflight_bytes_, held);
            pending_.erase(it);
        }
        (void)bytes;
        if (failed) { ++failed_; }
        else if (cancelled) { ++cancelled_; }
        else if (used_by_demand) { ++used_; }
        else { ++unused_; }
        if (completed_ns && earliest_ == 0) { earliest_ = completed_ns; }
        if (completed_ns && completed_ns > latest_) { latest_ = completed_ns; }
    }

    struct Stats {
        std::uint64_t issued = 0, failed = 0, cancelled = 0, used = 0, unused = 0;
        std::uint64_t inflight_bytes = 0;
        std::uint64_t demand_epochs = 0;
    };
    [[nodiscard]] Stats stats() const {
        std::lock_guard lock(mu_);
        Stats s;
        s.issued = issued_;
        s.inflight_bytes = inflight_bytes_;
        s.failed = failed_;
        s.cancelled = cancelled_;
        s.used = used_;
        s.unused = unused_;
        s.demand_epochs = demand_epoch_;
        return s;
    }

private:
    struct Pending {
        std::uint32_t bytes = 0;
        std::uint64_t queued_ns = 0;
        std::uint64_t generation = 0;
    };
    PrefetchGateConfig cfg_;
    mutable std::mutex mu_;
    bool demand_active_ = false;
    std::uint64_t demand_epoch_ = 0, cancelled_before_ = 0;
    std::uint64_t inflight_bytes_ = 0;
    std::map<std::uint64_t, Pending> pending_;
    std::uint64_t failed_ = 0, cancelled_ = 0, used_ = 0, unused_ = 0, issued_ = 0;
    std::uint64_t earliest_ = 0, latest_ = 0;
};

// ---------------------------------------------------------------------------
// Physical traffic accounting
// ---------------------------------------------------------------------------

enum class TrafficClass : std::uint8_t {
    Demand = 0,
    Prefetch = 1,
    Background = 2,
    Internal = 3
};

enum class CopyDirection : std::uint8_t { H2D = 0, D2H = 1, D2D = 2 };

struct ReadAccounting {
    std::uint64_t requested_bytes = 0;       // logical payload asked of the producer
    std::uint64_t issued_bytes = 0;          // logical payload submitted to the queue
    std::uint64_t issued_cover_bytes = 0;    // aligned O_DIRECT cover submitted
    std::uint64_t completed_bytes = 0;       // logical payload returned (validated)
    std::uint64_t completed_cover_bytes = 0; // aligned cover returned (validated)
    std::uint64_t failed_bytes = 0;
    std::uint64_t cancelled_bytes = 0;
    std::uint64_t retried_bytes = 0;
    std::uint64_t duplicate_callbacks = 0;
    std::uint64_t reads_requested = 0, reads_issued = 0, reads_completed = 0,
                  reads_failed = 0, reads_cancelled = 0, reads_retried = 0;
};

struct PrefetchAccounting {
    std::uint64_t candidates = 0, issued_bytes = 0, completed_bytes = 0, failed_bytes = 0;
    std::uint64_t arrived_before_use_bytes = 0; // ready before demand arrived
    std::uint64_t joined_inflight_bytes = 0;    // demand joined an in-flight prefetch
    std::uint64_t unused_bytes = 0;             // prefetched, displaced without demand use
    std::uint64_t duplicate_bytes = 0;          // same physical prefetch reused again
    std::uint64_t cancelled_bytes = 0;
    std::uint64_t retried_bytes = 0;
    std::uint64_t demand_served_bytes = 0;      // demand H2D bytes served from prefetch
};

struct CopyAccounting {
    std::uint64_t demand_h2d_bytes = 0, prefetch_h2d_bytes = 0, background_h2d_bytes = 0,
                  internal_h2d_bytes = 0;
    std::uint64_t demand_d2h_bytes = 0, prefetch_d2h_bytes = 0, background_d2h_bytes = 0,
                  internal_d2h_bytes = 0;
    std::uint64_t demand_d2d_bytes = 0, prefetch_d2d_bytes = 0, background_d2d_bytes = 0,
                  internal_d2d_bytes = 0;
};

struct DriveAccounting {
    std::uint64_t requested_bytes = 0, issued_bytes = 0, issued_cover_bytes = 0;
    std::uint64_t completed_bytes = 0, completed_cover_bytes = 0;
    std::uint64_t failed_bytes = 0, cancelled_bytes = 0, retried_bytes = 0;
    std::uint64_t reads_requested = 0, reads_issued = 0, reads_completed = 0,
                  reads_failed = 0, reads_cancelled = 0, reads_retried = 0;
};

struct AccountingSnapshot {
    ReadAccounting demand_reads;
    ReadAccounting prefetch_reads;
    PrefetchAccounting prefetch;
    CopyAccounting copies;
    std::vector<DriveAccounting> by_drive;
    std::uint64_t queue_time_sum_ns = 0;        // sum, NOT elapsed
    std::uint64_t service_time_sum_ns = 0;      // sum, NOT elapsed
    std::uint64_t first_event_ns = 0, last_event_ns = 0;
    std::uint64_t observed_span_ns = 0;         // last - first, only over events seen
    std::uint64_t projection_host_ready = 0, projection_device_ready = 0;
};

// Thread-safe aggregate accounting. `sum_*` durations are explicitly sums over operations;
// observed_span_ns is computed from min/max event timestamps and is never a sum.
class TransportAccounting {
public:
    struct ReadTicket {
        std::uint64_t id = 0;
        bool valid = false;
    };

    ReadTicket begin_read(TrafficClass cls, const PhysicalRead& p,
                          std::uint64_t requested_ns = 0) {
        std::lock_guard lock(mu_);
        const std::uint64_t id = ++next_id_;
        auto& a = reads_for(cls);
        a.requested_bytes += p.bytes;
        a.reads_requested += 1;
        auto& d = drive_for(p.drive);
        d.requested_bytes += p.bytes;
        d.reads_requested += 1;
        tickets_[id] = Ticket{cls, p.drive, p.bytes, p.cover_bytes, requested_ns, 0, false};
        record_time_locked(requested_ns, 0, 0);
        return {id, true};
    }

    void issue_read(ReadTicket t, std::uint64_t issued_ns = 0) {
        if (!t.valid) { return; }
        std::lock_guard lock(mu_);
        auto it = tickets_.find(t.id);
        if (it == tickets_.end() || it->second.issued) { return; }
        auto& tk = it->second;
        tk.issued = true;
        tk.issued_ns = issued_ns;
        auto& a = reads_for(tk.cls);
        a.issued_bytes += tk.bytes;
        a.issued_cover_bytes += tk.cover_bytes;
        a.reads_issued += 1;
        auto& d = drive_for(tk.drive);
        d.issued_bytes += tk.bytes;
        d.issued_cover_bytes += tk.cover_bytes;
        d.reads_issued += 1;
        if (issued_ns && tk.requested_ns && issued_ns >= tk.requested_ns) {
            queue_time_sum_ns_ += issued_ns - tk.requested_ns;
        }
        record_time_locked(0, 0, issued_ns);
    }

    // `bytes_read` / `cover_bytes_read` come from the physical read result (or the
    // validated zero-copy completion). A retry is counted separately, not as new demand.
    void complete_read(ReadTicket t, std::uint64_t bytes_read, std::uint64_t cover_bytes_read,
                       bool failed, bool cancelled, bool retried,
                       std::uint64_t completed_ns = 0) {
        if (!t.valid) { return; }
        std::lock_guard lock(mu_);
        auto it = tickets_.find(t.id);
        if (it == tickets_.end()) { return; }
        if (!it->second.issued) {
            // Account issued at completion if caller only used begin+complete.
            it->second.issued = true;
            it->second.issued_ns = completed_ns;
            auto& a0 = reads_for(it->second.cls);
            a0.issued_bytes += it->second.bytes;
            a0.issued_cover_bytes += it->second.cover_bytes;
            a0.reads_issued += 1;
            auto& d0 = drive_for(it->second.drive);
            d0.issued_bytes += it->second.bytes;
            d0.issued_cover_bytes += it->second.cover_bytes;
            d0.reads_issued += 1;
        }
        const Ticket tk = it->second;
        tickets_.erase(it);
        auto& a = reads_for(tk.cls);
        auto& d = drive_for(tk.drive);
        if (cancelled) {
            a.cancelled_bytes += tk.bytes;
            a.reads_cancelled += 1;
            d.cancelled_bytes += tk.bytes;
            d.reads_cancelled += 1;
        } else if (failed) {
            a.failed_bytes += tk.bytes;
            a.reads_failed += 1;
            d.failed_bytes += tk.bytes;
            d.reads_failed += 1;
        } else {
            a.completed_bytes += std::min<std::uint64_t>(bytes_read, tk.bytes);
            a.completed_cover_bytes += std::min<std::uint64_t>(cover_bytes_read, tk.cover_bytes);
            a.reads_completed += 1;
            d.completed_bytes += std::min<std::uint64_t>(bytes_read, tk.bytes);
            d.completed_cover_bytes +=
                std::min<std::uint64_t>(cover_bytes_read, tk.cover_bytes);
            d.reads_completed += 1;
        }
        if (retried) {
            a.retried_bytes += tk.bytes;
            a.reads_retried += 1;
            d.retried_bytes += tk.bytes;
            d.reads_retried += 1;
        }
        if (completed_ns && tk.issued_ns && completed_ns >= tk.issued_ns) {
            service_time_sum_ns_ += completed_ns - tk.issued_ns;
        }
        record_time_locked(0, 0, 0, completed_ns);
    }

    void record_duplicate_callback() {
        std::lock_guard lock(mu_);
        ++duplicate_callbacks_;
    }

    // Prefetch lifecycle outcomes. Physical prefetch bytes were already counted in
    // prefetch_reads when issued; these record how the prefetched bytes ended up and
    // never add another physical read or H2D copy.
    void record_prefetch_completed(std::uint64_t bytes, TrafficClass cls) {
        std::lock_guard lock(mu_);
        (void)cls;
        prefetch_.completed_bytes += bytes;
    }
    void record_prefetch_failed(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        prefetch_.failed_bytes += bytes;
    }
    void record_prefetch_cancelled(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        prefetch_.cancelled_bytes += bytes;
    }
    void record_prefetch_unused(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        prefetch_.unused_bytes += bytes;
    }
    void record_prefetch_served_demand(std::uint64_t bytes, bool arrived_before_use,
                                       bool joined_inflight, bool duplicate_use = false) {
        std::lock_guard lock(mu_);
        if (duplicate_use) {
            // The same physical prefetched bytes served another demand use; attribute the
            // duplicate separately and do not add another physical read or H2D byte.
            prefetch_.duplicate_bytes += bytes;
            return;
        }
        prefetch_.demand_served_bytes += bytes;
        if (arrived_before_use) { prefetch_.arrived_before_use_bytes += bytes; }
        if (joined_inflight) { prefetch_.joined_inflight_bytes += bytes; }
    }
    void record_prefetch_candidate(uint64_t bytes, bool issued) {
        std::lock_guard lock(mu_);
        prefetch_.candidates += 1;
        if (issued) { prefetch_.issued_bytes += bytes; }
    }
    void record_prefetch_issued_bytes(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        prefetch_.issued_bytes += bytes;
    }
    void record_prefetch_retried(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        prefetch_.retried_bytes += bytes;
    }

    void record_copy(CopyDirection dir, std::uint64_t bytes, TrafficClass cls,
                     std::uint64_t issued_ns = 0) {
        if (bytes == 0) { return; }
        std::lock_guard lock(mu_);
        switch (cls) {
        case TrafficClass::Demand:
            if (dir == CopyDirection::H2D) { copies_.demand_h2d_bytes += bytes; }
            else if (dir == CopyDirection::D2H) { copies_.demand_d2h_bytes += bytes; }
            else { copies_.demand_d2d_bytes += bytes; }
            break;
        case TrafficClass::Prefetch:
            if (dir == CopyDirection::H2D) { copies_.prefetch_h2d_bytes += bytes; }
            else if (dir == CopyDirection::D2H) { copies_.prefetch_d2h_bytes += bytes; }
            else { copies_.prefetch_d2d_bytes += bytes; }
            break;
        case TrafficClass::Background:
            if (dir == CopyDirection::H2D) { copies_.background_h2d_bytes += bytes; }
            else if (dir == CopyDirection::D2H) { copies_.background_d2h_bytes += bytes; }
            else { copies_.background_d2d_bytes += bytes; }
            break;
        case TrafficClass::Internal:
            if (dir == CopyDirection::H2D) { copies_.internal_h2d_bytes += bytes; }
            else if (dir == CopyDirection::D2H) { copies_.internal_d2h_bytes += bytes; }
            else { copies_.internal_d2d_bytes += bytes; }
            break;
        }
        record_time_locked(0, 0, issued_ns);
    }

    void record_projection_ready(bool device_ready, std::uint64_t now_ns = 0) {
        std::lock_guard lock(mu_);
        if (device_ready) { ++projection_device_ready_; }
        else { ++projection_host_ready_; }
        record_time_locked(0, 0, 0, now_ns);
    }

    void discard_unfinished() {
        std::lock_guard lock(mu_);
        for (auto& [id, tk] : tickets_) {
            (void)id;
            auto& a = reads_for(tk.cls);
            auto& d = drive_for(tk.drive);
            a.cancelled_bytes += tk.bytes;
            a.reads_cancelled += 1;
            d.cancelled_bytes += tk.bytes;
            d.reads_cancelled += 1;
        }
        tickets_.clear();
    }

    [[nodiscard]] std::size_t pending_reads() const {
        std::lock_guard lock(mu_);
        return tickets_.size();
    }

    [[nodiscard]] std::vector<std::uint64_t> outstanding_read_ids() const {
        std::lock_guard lock(mu_);
        std::vector<std::uint64_t> out;
        out.reserve(tickets_.size());
        for (const auto& [id, tk] : tickets_) { (void)tk; out.push_back(id); }
        return out;
    }

    [[nodiscard]] AccountingSnapshot snapshot() const {
        std::lock_guard lock(mu_);
        AccountingSnapshot s;
        s.demand_reads = demand_reads_;
        s.prefetch_reads = prefetch_reads_;
        s.prefetch = prefetch_;
        s.copies = copies_;
        s.by_drive = by_drive_;
        s.queue_time_sum_ns = queue_time_sum_ns_;
        s.service_time_sum_ns = service_time_sum_ns_;
        s.first_event_ns = first_event_ns_;
        s.last_event_ns = last_event_ns_;
        s.observed_span_ns =
            (first_event_ns_ && last_event_ns_ >= first_event_ns_)
                ? last_event_ns_ - first_event_ns_ : 0;
        s.projection_host_ready = projection_host_ready_;
        s.projection_device_ready = projection_device_ready_;
        return s;
    }

private:
    struct Ticket {
        TrafficClass cls = TrafficClass::Demand;
        std::uint8_t drive = 0;
        std::uint64_t bytes = 0;
        std::uint64_t cover_bytes = 0;
        std::uint64_t requested_ns = 0;
        std::uint64_t issued_ns = 0;
        bool issued = false;
    };

    ReadAccounting& reads_for(TrafficClass cls) {
        return cls == TrafficClass::Prefetch ? prefetch_reads_ : demand_reads_;
    }
    DriveAccounting& drive_for(std::uint8_t drive) {
        if (drive >= 8) { drive = 7; }
        if (by_drive_.size() <= drive) { by_drive_.resize(std::size_t(drive) + 1); }
        return by_drive_[drive];
    }
    void record_time_locked(std::uint64_t requested_ns, std::uint64_t service_ns,
                            std::uint64_t event_ns = 0, std::uint64_t completed_ns = 0) {
        (void)service_ns;
        const std::uint64_t ts = completed_ns ? completed_ns : (event_ns ? event_ns : requested_ns);
        if (ts) {
            if (first_event_ns_ == 0 || ts < first_event_ns_) { first_event_ns_ = ts; }
            if (ts > last_event_ns_) { last_event_ns_ = ts; }
        }
    }

    mutable std::mutex mu_;
    std::uint64_t next_id_ = 0;
    std::unordered_map<std::uint64_t, Ticket> tickets_;
    ReadAccounting demand_reads_, prefetch_reads_;
    PrefetchAccounting prefetch_;
    CopyAccounting copies_;
    std::vector<DriveAccounting> by_drive_;
    std::uint64_t queue_time_sum_ns_ = 0, service_time_sum_ns_ = 0;
    std::uint64_t first_event_ns_ = 0, last_event_ns_ = 0;
    std::uint64_t projection_host_ready_ = 0, projection_device_ready_ = 0;
    std::uint64_t duplicate_callbacks_ = 0;
};

} // namespace transport
} // namespace ninfer
