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
    // Full non-sparse mirror mode: keep blobs unsplit (avoiding 512 KiB sparse subchunking
    // overhead on DRAM-less BG6) and dynamically assign each blob to the drive minimizing
    // (drive_inflight + assigned + bytes) / drive_bw via LPT scheduling.
    bool full_mirror = false;
    // Hybrid full-mirror threshold: for batches with <= full_mirror_split_max_n logical blobs
    // (default 8 = 1..4 decode experts), split each >=1 MiB blob into 2 contiguous 4K-aligned
    // unsplit pieces (~60% drive 0 + ~40% drive 1, 1 SQE/drive/blob, zero 512K subchunking);
    // for larger batches (prefill / wide verify), keep whole-blob LPT. 0 = pure whole-blob LPT.
    std::uint32_t full_mirror_split_max_n = 8U;
    // Tail-latency policy: small demand batches at the hybrid threshold stay whole on drive 0
    // (SN850), asynchronous lookahead stays whole on drive 1 (BG6), and larger demand/prefill
    // batches retain whole-blob LPT across both drives. False preserves the policies above exactly.
    bool tail_latency_aware = false;
    bool async_lookahead = false;
    // Packed-layout option: in whole-blob LPT mode, physically adjacent logical blobs form one
    // record for drive assignment only. Reads and their destination guards remain separate.
    bool group_physical_records = false;
    double drive_bw[2] = {6.4e9, 4.3e9};
    std::uint64_t drive_inflight[2] = {0, 0};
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

    if (cfg.full_mirror && cfg.artifact_files > 0) {
        std::vector<std::size_t> active;
        active.reserve(reads.size());
        for (std::size_t i = 0; i < reads.size(); ++i) {
            if (reads[i].bytes > 0) { active.push_back(i); }
        }
        const double bw0 = std::max(5.0e8, cfg.drive_bw[0]);
        const double bw1 = std::max(5.0e8, cfg.drive_bw[1]);
        std::uint64_t load[2] = {cfg.drive_inflight[0], cfg.drive_inflight[1]};
        auto emit_piece = [&](std::size_t src_idx, std::uint64_t off, std::uint64_t len,
                              std::uint64_t dst_off, std::uint8_t drive) {
            const auto& r = reads[src_idx];
            const std::size_t base_file = r.file % cfg.artifact_files;
            PhysicalRead p;
            p.source_index = src_idx;
            p.base_file = base_file;
            p.file = base_file + cfg.artifact_files * drive;
            p.offset = off;
            p.bytes = len;
            p.prefix = cfg.direct ? static_cast<std::uint32_t>(off % kDirectAlign) : 0;
            p.physical_offset = cfg.direct ? align_down(off, kDirectAlign) : off;
            p.cover_bytes = cfg.direct ? direct_cover(off, len) : len;
            p.drive = drive;
            p.projection = r.projection;
            p.order = r.order;
            p.destination_offset = dst_off;
            physical.push_back(p);
        };
        std::vector<std::size_t> remaining_lpt;
        const bool tail_single_drive = cfg.tail_latency_aware &&
            (cfg.async_lookahead ||
             (cfg.full_mirror_split_max_n > 0U && active.size() <= cfg.full_mirror_split_max_n));
        if (tail_single_drive) {
            // Keep each latency-sensitive demand blob whole on SN850, or each asynchronous
            // lookahead blob whole on BG6. Large demand/prefill batches continue below via LPT.
            remaining_lpt = active;
        } else if (cfg.full_mirror_split_max_n > 0U && active.size() <= cfg.full_mirror_split_max_n) {
            // Hybrid decode path (N <= 8 blobs = 1..4 cold experts): split each >=1 MiB blob
            // into 2 contiguous 4 KiB-aligned pieces (~60% drive 0 + ~40% drive 1) so both
            // SN850 and BG6 run in parallel at 1 SQE/drive/blob with zero 512 KiB subchunking
            // and zero tail-imbalance across small N.
            for (const std::size_t i : active) {
                const auto& r = reads[i];
                if (r.bytes >= (1ULL << 20)) {
                    // Live load-aware makespan-optimal split: equalizes (load[0]+x)/bw0 ==
                    // (load[1]+(B-x))/bw1 across SN850 and BG6 even when async prefetch backlog
                    // is live on either drive (#83.1 balance polish).
                    const double numer =
                        bw0 * (double(r.bytes) + double(load[1])) - bw1 * double(load[0]);
                    const double ideal =
                        std::clamp(numer / (bw0 + bw1), 0.0, double(r.bytes));
                    const std::uint64_t target_end = align_down(
                        r.offset + static_cast<std::uint64_t>(ideal), kDirectAlign);
                    const std::uint64_t split =
                        (target_end > r.offset) ? (target_end - r.offset) : 0ULL;
                    if (split >= (384ULL << 10) && r.bytes - split >= (384ULL << 10)) {
                        emit_piece(i, r.offset, split, r.destination_offset, 0U);
                        emit_piece(i, r.offset + split, r.bytes - split,
                                   r.destination_offset + split, 1U);
                        load[0] += split;
                        load[1] += (r.bytes - split);
                        continue;
                    }
                }
                remaining_lpt.push_back(i);
            }
        } else {
            remaining_lpt = std::move(active);
        }
        if (!remaining_lpt.empty()) {
            // Longest Processing Time (LPT) first across unsplit blobs (N >= 9 blobs: prefill &
            // wide verify, plus any <1 MiB residual blobs): balances Hy4 gate_up (2.53 MiB) and
            // down (1.27-1.85 MiB) across SN850/BG6 at ~59/41% with zero 512 KiB subchunk penalty.
            std::vector<std::vector<std::size_t>> record_groups;
            if (cfg.group_physical_records && cfg.full_mirror_split_max_n == 0U &&
                !tail_single_drive) {
                // Form groups before sorting: only consecutive, physically adjacent blobs in the
                // same file share a record. Destination guards and completion tracking are unchanged.
                for (const std::size_t i : remaining_lpt) {
                    if (!record_groups.empty()) {
                        auto& group = record_groups.back();
                        const std::size_t previous = group.back();
                        if (reads[previous].file == reads[i].file &&
                            reads[previous].offset + reads[previous].bytes == reads[i].offset &&
                            reads[previous].order + 1 == reads[i].order) {
                            group.push_back(i);
                            continue;
                        }
                    }
                    record_groups.push_back({i});
                }
                auto group_bytes = [&](const std::vector<std::size_t>& group) {
                    std::uint64_t bytes = 0;
                    for (const std::size_t i : group) { bytes += reads[i].bytes; }
                    return bytes;
                };
                std::stable_sort(record_groups.begin(), record_groups.end(),
                                 [&](const auto& a, const auto& b) {
                                     return group_bytes(a) > group_bytes(b);
                                 });
            } else {
                std::stable_sort(remaining_lpt.begin(), remaining_lpt.end(),
                                 [&](std::size_t a, std::size_t b) {
                                     return reads[a].bytes > reads[b].bytes;
                                 });
                for (const std::size_t i : remaining_lpt) { record_groups.push_back({i}); }
            }
            std::vector<std::uint8_t> assigned(reads.size(), 0U);
            std::vector<std::uint8_t> in_lpt(reads.size(), 0U);
            for (const auto& group : record_groups) {
                std::uint64_t bytes = 0;
                for (const std::size_t i : group) { bytes += reads[i].bytes; }
                const double t0 = double(load[0] + bytes) / bw0;
                const double t1 = double(load[1] + bytes) / bw1;
                const std::uint8_t drive = tail_single_drive
                    ? (cfg.async_lookahead ? std::uint8_t{1} : std::uint8_t{0})
                    : ((t1 < t0) ? 1U : 0U);
                for (const std::size_t i : group) {
                    assigned[i] = drive;
                    in_lpt[i] = 1U;
                }
                load[drive] += bytes;
            }
            for (std::size_t i = 0; i < reads.size(); ++i) {
                if (!in_lpt[i]) { continue; }
                const auto& r = reads[i];
                if (r.bytes == 0) { continue; }
                constexpr std::uint64_t kFullMaxChunk = 4ULL << 20;
                std::uint64_t done = 0;
                while (done < r.bytes) {
                    const std::uint64_t len = std::min<std::uint64_t>(r.bytes - done, kFullMaxChunk);
                    emit_piece(i, r.offset + done, len, r.destination_offset + done, assigned[i]);
                    done += len;
                }
            }
        }
    } else {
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
// Completion tracking, destination identity, fence ownership & slot lifetime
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

// Where the bytes must land. A completion is only meaningful against a *stable* destination
// generation: a slot reused for a smaller blob keeps the same address but a new generation, and
// its tail must be re-zeroed before anything reads it.
enum class DestinationKind : std::uint8_t {
    Bank = 0,       // a lent/round bank region
    Slot = 1,       // a pool cache slot
    Lent = 2,       // a lent-bank slot
    Scratch = 3,    // decode scratch / guarded activation area
    Promoted = 4,   // D2D-promoted destination
    HostStage = 5   // host staging slot (no device destination of its own)
};

[[nodiscard]] inline const char* destination_kind_name(DestinationKind k) noexcept {
    switch (k) {
    case DestinationKind::Bank: return "bank";
    case DestinationKind::Slot: return "slot";
    case DestinationKind::Lent: return "lent";
    case DestinationKind::Scratch: return "scratch";
    case DestinationKind::Promoted: return "promoted";
    case DestinationKind::HostStage: return "host_stage";
    }
    return "unknown";
}

struct DestinationRef {
    DestinationKind kind = DestinationKind::Slot;
    std::uint32_t index = 0;
    std::uint64_t generation = 0;

    [[nodiscard]] bool operator==(const DestinationRef& o) const noexcept {
        return kind == o.kind && index == o.index && generation == o.generation;
    }
    [[nodiscard]] bool operator<(const DestinationRef& o) const noexcept {
        return std::tie(kind, index, generation) < std::tie(o.kind, o.index, o.generation);
    }
};

// A half-open byte interval inside one destination.
struct Interval {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;

    [[nodiscard]] std::uint64_t end() const noexcept { return offset + bytes; }
    [[nodiscard]] bool operator==(const Interval& o) const noexcept {
        return offset == o.offset && bytes == o.bytes;
    }
    [[nodiscard]] bool operator<(const Interval& o) const noexcept {
        return offset != o.offset ? offset < o.offset : bytes < o.bytes;
    }
};

// Sorts, merges adjacent intervals and reports any real overlap. Two ranges that cover the same
// destination bytes are a defect even when their byte sums match the expectation.
inline bool normalize_intervals(std::vector<Interval>& v, bool& overlap) {
    overlap = false;
    if (v.empty()) { return true; }
    std::sort(v.begin(), v.end());
    std::vector<Interval> out;
    out.reserve(v.size());
    out.push_back(v.front());
    for (std::size_t i = 1; i < v.size(); ++i) {
        auto& last = out.back();
        if (v[i].offset < last.end()) {
            overlap = true;
            return false;
        }
        if (v[i].offset == last.end()) {
            last.bytes += v[i].bytes;
            continue;
        }
        out.push_back(v[i]);
    }
    v.swap(out);
    return true;
}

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
    IncompletePadding,
    Overlapping,      // destination intervals of two ranges overlap
    OutsideCoverage,  // a range lands outside the declared destination coverage
    Abandoned         // the request was abandoned while this range was live
};

[[nodiscard]] inline const char* outcome_name(CompletionOutcome o) noexcept {
    switch (o) {
    case CompletionOutcome::Accepted: return "accepted";
    case CompletionOutcome::HostReady: return "host_ready";
    case CompletionOutcome::Duplicate: return "duplicate";
    case CompletionOutcome::Stale: return "stale";
    case CompletionOutcome::ShortRead: return "short_read";
    case CompletionOutcome::IncompleteCover: return "incomplete_cover";
    case CompletionOutcome::Misaligned: return "misaligned";
    case CompletionOutcome::Failed: return "failed";
    case CompletionOutcome::Cancelled: return "cancelled";
    case CompletionOutcome::IncompletePadding: return "incomplete_padding";
    case CompletionOutcome::Overlapping: return "overlapping";
    case CompletionOutcome::OutsideCoverage: return "outside_coverage";
    case CompletionOutcome::Abandoned: return "abandoned";
    }
    return "unknown";
}

// Device work that has been *queued* for one destination. Publication requires the producer to
// seal the destination after the last such operation (payload copies, zero tails, address-table
// and lent-range visibility), because a fence recorded before a later zero tail says nothing
// about the bytes that tail writes.
enum class DeviceWorkKind : std::uint8_t {
    Payload = 0, // H2D/D2D copies of the projection's own bytes
    Padding = 1, // zero tail of a larger earlier blob in the same destination
    Table   = 2, // address table upload that makes the destination reachable
    Ranges  = 3  // lent-range / pointer visibility upload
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
    bool sealed = false;               // producer declared the destination's device work complete
    bool unsealed_work = false;        // work queued after sealing: publication is withdrawn
    bool destination_invalid = false;  // the destination generation was advanced underneath it
    bool coverage_declared = false;
    std::uint64_t expected_bytes = 0;
    std::uint64_t declared_range_bytes = 0;
    std::uint64_t preloaded_bytes = 0;
    std::uint64_t received_bytes = 0;
    std::size_t ranges_total = 0;
    std::size_t ranges_completed = 0;
    std::uint64_t fence = 0; // opaque event/fence id (0: none)
    bool table_required = true;
    std::uint64_t required_table_generation = 0;
    std::uint64_t uploaded_table_generation = 0;
    std::uint64_t required_range_generation = 0;
    std::uint64_t uploaded_range_generation = 0;
    std::uint64_t host_ready_ns = 0;
    std::uint64_t device_ready_ns = 0;
    std::uint64_t device_payload_bytes = 0;
    std::uint64_t device_padding_bytes = 0;
    std::uint64_t device_table_bytes = 0;
    std::uint64_t device_range_bytes = 0;
    // How much device work this destination still expects before it may be sealed. The producer
    // declares the expectation from the pieces and zero tails it owns for the destination, so a
    // projection cannot be sealed while a later copy or tail can still touch it.
    std::uint64_t expected_payload_bytes = 0;
    std::uint64_t expected_padding_bytes = 0;
    bool single_writer = true; // exactly one piece of this flush writes this destination
    DestinationRef destination;
};

struct ProjectionReadyEvent {
    TransferKey key;
    DestinationRef destination;
    std::uint64_t bytes = 0;
    std::uint64_t fence = 0;
    std::uint64_t table_generation = 0;
    std::uint64_t range_generation = 0;
    std::uint64_t ready_ns = 0;
    bool device_ready = false; // false: host data ready only; true: fence+visibility valid
};

// Tracks every physical stripe/range to its requested projection, destination and generation.
// Rules enforced here (fixtures cover each):
//  - publication happens only after every required range was declared and completed;
//  - the completed ranges must tile the declared destination coverage exactly once: overlapping
//    ranges fail even when their byte sum matches the expectation;
//  - a short read, incomplete direct cover/padding, misalignment or partial rejection fails
//    the projection and suppresses readiness;
//  - device readiness additionally requires the destination's device work to be sealed (so a
//    fence recorded before a later zero tail cannot publish), the fence to be signalled, the
//    layer address-table generation and the lent-range visibility generation to be uploaded, and
//    the destination generation to still be current;
//  - duplicate and stale callbacks never complete a range twice or resurrect a request;
//  - live metadata is bounded: a terminal range is retired into a fixed-size window, and a
//    callback for a token outside that window is rejected rather than remembered forever;
//  - a new request refuses to start while earlier work is live, so a later flush cannot silently
//    discard a completion the consumer still needs.
class CompletionTracker {
public:
    using HostReadyFn = std::function<void(const ProjectionReadyEvent&)>;
    using DeviceReadyFn = std::function<void(const ProjectionReadyEvent&)>;

    struct Config {
        std::size_t max_retired_tokens = 4096; // bounded duplicate/stale history
        std::size_t max_ready_events = 4096;   // bounded undrained publication queue
    };

    CompletionTracker() : CompletionTracker(Config{}) {}

    explicit CompletionTracker(Config cfg) : cfg_(cfg) {
        if (cfg_.max_retired_tokens == 0) { cfg_.max_retired_tokens = 1; }
        if (cfg_.max_ready_events == 0) { cfg_.max_ready_events = 1; }
    }

    void set_callbacks(HostReadyFn host_ready, DeviceReadyFn device_ready = {}) {
        std::lock_guard lock(mu_);
        host_ready_ = std::move(host_ready);
        device_ready_ = std::move(device_ready);
    }

    // True when no range or fence of the previous request is still live.
    [[nodiscard]] bool can_begin_request() const {
        std::lock_guard lock(mu_);
        return ranges_.empty() && fence_to_keys_.empty();
    }

    // Starts a new request/operation. Refuses (returns 0) while earlier work is live: the caller
    // must drain it, cancel it or explicitly abandon it, so a still-needed completion is never
    // dropped on the floor.
    std::uint64_t begin_request(std::uint64_t request_generation = 0) {
        std::lock_guard lock(mu_);
        if (!ranges_.empty() || !fence_to_keys_.empty()) { return 0; }
        retire_projections_locked();
        active_request_ = request_generation ? request_generation : (active_request_ + 1);
        if (active_request_ == 0) { active_request_ = 1; }
        return active_request_;
    }

    // Retires every live range of the current request as abandoned. Returns how many were
    // abandoned. Used by teardown/cancellation, never by a normal flush.
    std::size_t abandon_request() {
        std::lock_guard lock(mu_);
        std::size_t abandoned = 0;
        for (auto& [key, rec] : projections_) {
            (void)key;
            auto& st = rec.st;
            if (st.declared && !st.host_published && !st.failed && !st.cancelled) {
                st.failed = true;
                ++failures_;
            }
        }
        for (const auto& [token, range] : ranges_) {
            (void)range;
            ++abandoned;
            ++abandoned_ranges_;
            retired_.emplace(token, CompletionOutcome::Abandoned);
            trim_retired_locked();
        }
        ranges_.clear();
        token_to_key_.clear();
        projections_.clear();
        fence_to_keys_.clear();
        fence_signaled_.clear();
        return abandoned;
    }

    [[nodiscard]] std::uint64_t active_request() const noexcept {
        std::lock_guard lock(mu_);
        return active_request_;
    }

    // Declares a projection, its exact expected byte count and the destination coverage its
    // ranges must tile. An empty `coverage` means one interval [0, expected_bytes).
    void declare(const TransferKey& key, std::uint64_t expected_bytes,
                 bool table_required = true, DestinationRef destination = {},
                 std::vector<Interval> coverage = {}, std::uint64_t expected_payload_bytes = 0,
                 std::uint64_t expected_padding_bytes = 0, bool single_writer = true) {
        std::lock_guard lock(mu_);
        ensure_request_locked(key.request);
        auto& rec = projections_[key];
        rec = ProjectionRecord{};
        auto& st = rec.st;
        st.declared = true;
        st.expected_bytes = expected_bytes;
        st.table_required = table_required;
        st.required_table_generation = table_required ? 1 : 0;
        st.destination = destination;
        st.expected_payload_bytes = expected_payload_bytes;
        st.expected_padding_bytes = expected_padding_bytes;
        st.single_writer = single_writer;
        if (coverage.empty()) { coverage.push_back(Interval{0, expected_bytes}); }
        bool overlap = false;
        normalize_intervals(coverage, overlap);
        if (overlap) {
            st.failed = true;
            ++failures_;
            ++coverage_violations_;
        }
        rec.coverage = std::move(coverage);
        st.coverage_declared = true;
        std::uint64_t covered = 0;
        for (const auto& i : rec.coverage) { covered += i.bytes; }
        if (covered != expected_bytes) {
            st.failed = true;
            ++failures_;
            ++coverage_violations_;
        }
        ++declared_total_;
    }

    // Requires a specific layer table generation (the generation must be marked uploaded
    // by mark_table_uploaded[layer] before device readiness can publish).
    bool require_table_generation(const TransferKey& key, std::uint64_t generation) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end() || !it->second.st.declared) { return false; }
        it->second.st.table_required = generation != 0;
        it->second.st.required_table_generation = generation;
        return true;
    }

    // Requires a specific lent-range visibility generation for the layer.
    bool require_range_generation(const TransferKey& key, std::uint64_t generation) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end() || !it->second.st.declared) { return false; }
        it->second.st.required_range_generation = generation;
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
            if (it == projections_.end() || !it->second.st.declared) {
                throw std::invalid_argument("transport: range for undeclared projection");
            }
            auto& rec = it->second;
            auto& st = rec.st;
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
            rs.destination_offset = spec.destination_offset;
            st.ranges_total += 1;
            ++ranges_declared_total_;
            st.declared_range_bytes += spec.bytes;
            // Destination coverage: no overlap with an already declared range, and the interval
            // must lie inside the declared coverage. A byte sum alone proves neither.
            const Interval dest{spec.destination_offset, spec.bytes};
            bool inside = false;
            for (const auto& c : rec.coverage) {
                if (dest.offset >= c.offset && dest.end() <= c.end()) { inside = true; break; }
            }
            if (!inside) {
                st.failed = true;
                ++failures_;
                ++coverage_violations_;
            }
            for (const auto& other : rec.declared_dest) {
                if (dest.offset < other.end() && other.offset < dest.end()) {
                    st.failed = true;
                    ++failures_;
                    ++coverage_violations_;
                    break;
                }
            }
            rec.declared_dest.push_back(dest);
            if (spec.preloaded) {
                st.preloaded_bytes += spec.bytes;
                st.received_bytes += spec.bytes;
                st.ranges_completed += 1;
                ++ranges_completed_total_;
                rs.completed = true;
                rs.completed_bytes = spec.bytes;
                rs.completed_cover = spec.cover_bytes;
                rec.completed_dest.push_back(dest);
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
            if (rs.completed) { retire_range_locked(token, CompletionOutcome::Accepted); }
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
        {
            std::lock_guard lock(mu_);
            auto rit = ranges_.find(token);
            if (rit == ranges_.end()) {
                // Not live: either retired inside the bounded window (duplicate/stale with a
                // known terminal outcome) or outside it (unknown, counted separately).
                const auto ret = retired_.find(token);
                if (ret != retired_.end()) {
                    ++duplicate_callbacks_;
                    return ret->second == CompletionOutcome::Accepted ||
                                   ret->second == CompletionOutcome::HostReady
                               ? CompletionOutcome::Duplicate
                               : ret->second;
                }
                if (token >= retired_floor_ && token < next_token_) {
                    ++unknown_callbacks_;
                } else {
                    ++stale_callbacks_;
                }
                return CompletionOutcome::Stale;
            }
            auto& range = rit->second;
            if (range.key.request != active_request_) {
                ++stale_callbacks_;
                retire_range_locked(token, CompletionOutcome::Stale);
                return CompletionOutcome::Stale;
            }
            auto pit = projections_.find(range.key);
            if (pit == projections_.end()) {
                ++stale_callbacks_;
                retire_range_locked(token, CompletionOutcome::Stale);
                return CompletionOutcome::Stale;
            }
            auto& rec = pit->second;
            auto& st = rec.st;
            if (range.completed || range.failed || range.cancelled) {
                ++duplicate_callbacks_;
                retire_range_locked(token, CompletionOutcome::Duplicate);
                return CompletionOutcome::Duplicate;
            }
            if (st.failed || st.cancelled) {
                const auto out = st.cancelled ? CompletionOutcome::Cancelled
                                              : CompletionOutcome::Failed;
                range.failed = true;
                retire_range_locked(token, out);
                return out;
            }
            if (range.preloaded) {
                ++duplicate_callbacks_;
                retire_range_locked(token, CompletionOutcome::Duplicate);
                return CompletionOutcome::Duplicate;
            }
            if (range.requires_full_cover) {
                if (!is_aligned(range.physical_offset, kDirectAlign) ||
                    !is_aligned(range.cover_bytes, kDirectAlign) ||
                    range.cover_bytes < range.bytes + (range.offset - range.physical_offset)) {
                    return fail_range_locked(rit, rec, CompletionOutcome::Misaligned, c);
                }
            }
            if (c.partial) {
                return fail_range_locked(rit, rec, CompletionOutcome::Failed, c);
            }
            if (c.error != 0) {
                return fail_range_locked(rit, rec, CompletionOutcome::Failed, c);
            }
            if (c.bytes_read < range.bytes) {
                return fail_range_locked(rit, rec, CompletionOutcome::ShortRead, c);
            }
            if (range.requires_full_cover) {
                if (range.cover_bytes > range.bytes &&
                    c.cover_bytes_read >= range.bytes && c.cover_bytes_read < range.cover_bytes) {
                    return fail_range_locked(rit, rec, CompletionOutcome::IncompletePadding, c);
                }
                if (c.cover_bytes_read < range.cover_bytes) {
                    return fail_range_locked(rit, rec, CompletionOutcome::IncompleteCover, c);
                }
            }
            range.completed = true;
            range.completed_bytes = c.bytes_read;
            range.completed_cover = c.cover_bytes_read;
            st.received_bytes += range.bytes;
            st.ranges_completed += 1;
            ++ranges_completed_total_;
            rec.completed_dest.push_back(Interval{range.destination_offset, range.bytes});
            outcome = CompletionOutcome::Accepted;
            if (maybe_host_ready_locked(range.key, events, c.completed_ns)) {
                outcome = CompletionOutcome::HostReady;
            }
            retire_range_locked(token, outcome);
        }
        dispatch(events);
        return outcome;
    }

    CompletionOutcome reject_range(std::uint64_t token, int error = -1) {
        return complete_range(token, RangeCompletion{0, 0, error, false, monotonic_ns()});
    }

    // Records device work queued for a projection's destination. Must be called for every copy,
    // zero tail and visibility upload that touches the destination, before sealing.
    bool note_device_work(const TransferKey& key, std::uint64_t bytes, DeviceWorkKind kind) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end() || !it->second.st.declared) { return false; }
        auto& st = it->second.st;
        if (st.sealed) {
            // Work queued after the seal means the recorded fence no longer covers the
            // destination: withdraw device publication instead of publishing a partial state.
            st.unsealed_work = true;
            ++unsealed_work_;
            return false;
        }
        switch (kind) {
        case DeviceWorkKind::Payload: st.device_payload_bytes += bytes; break;
        case DeviceWorkKind::Padding: st.device_padding_bytes += bytes; break;
        case DeviceWorkKind::Table: st.device_table_bytes += bytes; break;
        case DeviceWorkKind::Ranges: st.device_range_bytes += bytes; break;
        }
        return true;
    }

    // Declares that no further device work will touch this destination. Only a sealed projection
    // may publish device readiness.
    // True when every byte of device work this destination expects has actually been queued.
    // A destination that still expects work can still be touched by a later copy or zero tail, so
    // it must not be sealed.
    [[nodiscard]] bool device_work_complete(const TransferKey& key) const {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end() || !it->second.st.declared) { return false; }
        const auto& st = it->second.st;
        return st.device_payload_bytes >= st.expected_payload_bytes &&
               st.device_padding_bytes >= st.expected_padding_bytes;
    }

    bool seal_device_work(const TransferKey& key) {
        std::vector<ProjectionReadyEvent> events;
        bool ok = false;
        {
            std::lock_guard lock(mu_);
            auto it = projections_.find(key);
            if (it == projections_.end() || !it->second.st.declared) { return false; }
            auto& rec = it->second;
            auto& st = rec.st;
            if (st.failed || st.cancelled || st.sealed) { return false; }
            if (st.declared_range_bytes != st.expected_bytes) { return false; }
            if (st.ranges_completed != st.ranges_total) { return false; }
            if (st.device_payload_bytes < st.expected_payload_bytes ||
                st.device_padding_bytes < st.expected_padding_bytes) {
                // Later work can still touch this destination: refuse rather than publish a fence
                // that does not cover the final bytes.
                return false;
            }
            st.sealed = true;
            ++sealed_total_;
            ok = true;
            // A fence attached and signalled before the seal must not stay stuck unpublished.
            if (st.device_submitted) { maybe_device_ready_locked(key, rec, events, 0); }
            retire_dead_fences_locked();
        }
        dispatch(events);
        return ok;
    }

    // Attaches the producer's ordered device fence to a projection. Before host completion and
    // before sealing this only records intent; publication still waits for every gate.
    bool mark_device_submitted(const TransferKey& key, std::uint64_t fence) {
        std::vector<ProjectionReadyEvent> events;
        bool ok = false;
        {
            std::lock_guard lock(mu_);
            auto it = projections_.find(key);
            if (it == projections_.end() || !it->second.st.declared || it->second.st.failed ||
                it->second.st.cancelled) {
                return false;
            }
            auto& rec = it->second;
            auto& st = rec.st;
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
            ok = true;
            maybe_device_ready_locked(key, rec, events, 0);
            retire_dead_fences_locked();
        }
        dispatch(events);
        return ok;
    }

    // Marks a device fence (e.g. a recorded cudaEvent_t) signalled. Publication is still
    // withheld until the destination is sealed and the visibility generations were uploaded.
    std::size_t mark_fence_signaled(std::uint64_t fence, std::uint64_t now_ns = 0) {
        std::vector<ProjectionReadyEvent> events;
        std::size_t published = 0;
        {
            std::lock_guard lock(mu_);
            auto fit = fence_to_keys_.find(fence);
            if (fit == fence_to_keys_.end()) { return 0; }
            if (fence != 0) { fence_signaled_[fence] = true; }
            for (const auto& key : fit->second) {
                auto it = projections_.find(key);
                if (it == projections_.end()) { continue; }
                auto& rec = it->second;
                if (rec.st.fence != fence || rec.st.device_ready) { continue; }
                rec.st.device_submitted = true;
                if (maybe_device_ready_locked(key, rec, events, now_ns)) { ++published; }
            }
            retire_dead_fences_locked();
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
            for (auto& [key, rec] : projections_) {
                auto& st = rec.st;
                if (key.layer != layer || !st.declared) { continue; }
                if (generation > st.uploaded_table_generation) {
                    st.uploaded_table_generation = generation;
                }
                if (st.host_ready && st.device_submitted && !st.device_ready) {
                    if (maybe_device_ready_locked(key, rec, events, 0)) { ++published; }
                }
            }
            retire_dead_fences_locked();
        }
        dispatch(events);
        return published;
    }

    // Marks the layer's lent-range / pointer visibility generation as uploaded.
    std::size_t mark_range_visibility(std::uint32_t layer, std::uint64_t generation) {
        std::vector<ProjectionReadyEvent> events;
        std::size_t published = 0;
        {
            std::lock_guard lock(mu_);
            for (auto& [key, rec] : projections_) {
                auto& st = rec.st;
                if (key.layer != layer || !st.declared) { continue; }
                if (generation > st.uploaded_range_generation) {
                    st.uploaded_range_generation = generation;
                }
                if (st.host_ready && st.device_submitted && !st.device_ready) {
                    if (maybe_device_ready_locked(key, rec, events, 0)) { ++published; }
                }
            }
            retire_dead_fences_locked();
        }
        dispatch(events);
        return published;
    }

    // Invalidates a destination generation (T3 reuse / a slot re-admitted for a smaller blob).
    // Every projection still bound to it can no longer publish device readiness.
    std::size_t invalidate_destination(const DestinationRef& destination) {
        std::lock_guard lock(mu_);
        std::size_t invalidated = 0;
        for (auto& [key, rec] : projections_) {
            (void)key;
            auto& st = rec.st;
            if (st.declared && st.destination == destination && !st.destination_invalid) {
                st.destination_invalid = true;
                ++invalidated;
            }
        }
        return invalidated;
    }

    std::size_t cancel_request() {
        std::lock_guard lock(mu_);
        std::size_t cancelled = 0;
        for (auto& [key, rec] : projections_) {
            (void)key;
            auto& st = rec.st;
            if (st.host_published || st.failed || st.cancelled) { continue; }
            st.cancelled = true;
            ++cancelled;
        }
        cancelled_total_ += cancelled;
        for (auto& [token, range] : ranges_) {
            (void)token;
            if (!range.completed && !range.failed) { range.cancelled = true; }
        }
        retire_dead_fences_locked();
        return cancelled;
    }

    bool cancel_projection(const TransferKey& key) {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end()) { return false; }
        auto& st = it->second.st;
        if (!st.cancelled && !st.host_published && !st.failed) {
            ++cancelled_total_;
        }
        st.cancelled = true;
        retire_dead_fences_locked();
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
            auto& st = it->second.st;
            if (st.declared && st.declared_range_bytes != st.expected_bytes) {
                st.failed = true;
                ++failures_;
            }
            ok = maybe_finalize_locked(key);
            maybe_host_ready_locked(key, events, 0);
            retire_dead_fences_locked();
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
            for (auto& [key, rec] : projections_) {
                auto& st = rec.st;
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
            retire_dead_fences_locked();
        }
        dispatch(events);
        return incomplete;
    }

    [[nodiscard]] ProjectionState state(const TransferKey& key) const {
        std::lock_guard lock(mu_);
        auto it = projections_.find(key);
        if (it == projections_.end()) { return {}; }
        return it->second.st;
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

    // Bounded live metadata, exposed so a producer and its tests can prove the state does not
    // grow with the server lifetime.
    struct Footprint {
        std::size_t live_ranges = 0;
        std::size_t live_projections = 0;
        std::size_t retired_tokens = 0;
        std::size_t live_fences = 0;
        std::size_t signalled_fences = 0;
        std::size_t queued_host_events = 0;
        std::size_t queued_device_events = 0;
        std::uint64_t retired_floor = 0;
    };
    [[nodiscard]] Footprint footprint() const {
        std::lock_guard lock(mu_);
        Footprint f;
        f.live_ranges = ranges_.size();
        f.live_projections = projections_.size();
        f.retired_tokens = retired_.size();
        f.live_fences = fence_to_keys_.size();
        f.signalled_fences = fence_signaled_.size();
        f.queued_host_events = host_ready_queue_.size();
        f.queued_device_events = device_ready_queue_.size();
        f.retired_floor = retired_floor_;
        return f;
    }

    struct Counters {
        std::uint64_t declared = 0, finalized = 0, host_ready = 0, device_ready = 0;
        std::uint64_t failures = 0, cancelled = 0, duplicate_callbacks = 0,
                      stale_callbacks = 0, stale_tokens = 0, unknown_callbacks = 0;
        std::uint64_t ranges_declared = 0, ranges_completed = 0, abandoned_ranges = 0;
        std::uint64_t coverage_violations = 0, unsealed_work = 0, sealed = 0, dropped_events = 0;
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
        c.unknown_callbacks = unknown_callbacks_;
        c.stale_tokens = stale_tokens_;
        c.abandoned_ranges = abandoned_ranges_;
        c.coverage_violations = coverage_violations_;
        c.unsealed_work = unsealed_work_;
        c.sealed = sealed_total_;
        c.dropped_events = dropped_events_;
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
        std::uint64_t destination_offset = 0;
        bool completed = false;
        bool failed = false;
        bool cancelled = false;
        std::uint64_t completed_bytes = 0;
        std::uint64_t completed_cover = 0;
    };

    struct ProjectionRecord {
        ProjectionState st;
        std::vector<Interval> coverage;
        std::vector<Interval> declared_dest;
        std::vector<Interval> completed_dest;
    };

    void ensure_request_locked(std::uint64_t request) {
        if (active_request_ == 0) { active_request_ = request ? request : 1; }
        if (request != active_request_) {
            // Caller must begin_request before declaring the new generation. Keeping strict
            // rejection turns stale-generation bugs into deterministic exceptions.
            throw std::logic_error("transport: declare/add for stale request generation");
        }
    }

    void trim_retired_locked() {
        while (retired_.size() > cfg_.max_retired_tokens) {
            const auto first = retired_.begin();
            retired_floor_ = std::max(retired_floor_, first->first + 1);
            retired_.erase(first);
        }
    }

    void retire_range_locked(std::uint64_t token, CompletionOutcome outcome) {
        ranges_.erase(token);
        token_to_key_.erase(token);
        retired_.emplace(token, outcome);
        trim_retired_locked();
    }

    // A fence is dead once every projection it covers has reached a terminal device state
    // (published, cancelled or failed). Dead fences are dropped so the fence map cannot grow
    // with the server lifetime and cannot block a quiesced next request.
    [[nodiscard]] bool fence_dead_locked(const std::vector<TransferKey>& keys) const {
        for (const auto& key : keys) {
            auto it = projections_.find(key);
            if (it == projections_.end()) { continue; }
            const auto& st = it->second.st;
            if (!st.device_published && !st.cancelled && !st.failed) { return false; }
        }
        return true;
    }

    void retire_dead_fences_locked() {
        for (auto it = fence_to_keys_.begin(); it != fence_to_keys_.end();) {
            if (fence_dead_locked(it->second)) {
                fence_signaled_.erase(it->first);
                it = fence_to_keys_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void retire_projections_locked() {
        stale_tokens_ += ranges_.size();
        for (const auto& [token, range] : ranges_) {
            (void)range;
            retired_.emplace(token, CompletionOutcome::Abandoned);
        }
        trim_retired_locked();
        ranges_.clear();
        token_to_key_.clear();
        projections_.clear();
        fence_to_keys_.clear();
        fence_signaled_.clear();
    }

    bool maybe_finalize_locked(const TransferKey& key) {
        auto it = projections_.find(key);
        if (it == projections_.end()) { return false; }
        auto& st = it->second.st;
        if (!st.declared || st.finalized) { return st.finalized; }
        if (st.declared_range_bytes != st.expected_bytes) { return false; }
        st.finalized = true;
        ++finalized_total_;
        return true;
    }

    CompletionOutcome fail_range_locked(std::map<std::uint64_t, RangeState>::iterator rit,
                                        ProjectionRecord& rec, CompletionOutcome outcome,
                                        const RangeCompletion& c) {
        (void)c;
        rit->second.failed = true;
        rec.st.failed = true;
        ++failures_;
        const std::uint64_t token = rit->second.token;
        retire_range_locked(token, outcome);
        return outcome;
    }

    bool maybe_host_ready_locked(const TransferKey& key,
                                 std::vector<ProjectionReadyEvent>& events,
                                 std::uint64_t now_ns) {
        auto it = projections_.find(key);
        if (it == projections_.end()) { return false; }
        auto& rec = it->second;
        auto& st = rec.st;
        if (!st.declared || st.host_ready || st.failed || st.cancelled) { return false; }
        if (st.ranges_completed != st.ranges_total) { return false; }
        if (!maybe_finalize_locked(key)) { return false; }
        // Destination coverage must be tiled exactly once by the completed ranges.
        std::vector<Interval> covered = rec.completed_dest;
        bool overlap = false;
        normalize_intervals(covered, overlap);
        if (overlap || covered != rec.coverage) {
            st.failed = true;
            ++failures_;
            ++coverage_violations_;
            return false;
        }
        st.host_ready = true;
        ++host_ready_total_;
        st.host_ready_ns = now_ns ? now_ns : monotonic_ns();
        ProjectionReadyEvent ev;
        ev.key = key;
        ev.destination = st.destination;
        ev.bytes = st.received_bytes;
        ev.ready_ns = st.host_ready_ns;
        ev.table_generation = st.uploaded_table_generation;
        ev.range_generation = st.uploaded_range_generation;
        ev.device_ready = false;
        if (!st.host_published) {
            st.host_published = true;
            push_event_locked(host_ready_queue_, ev);
            if (host_ready_) { events.push_back(ev); }
        }
        if (st.device_submitted) { maybe_device_ready_locked(key, rec, events, 0); }
        return true;
    }

    bool maybe_device_ready_locked(const TransferKey& key, ProjectionRecord& rec,
                                   std::vector<ProjectionReadyEvent>& events,
                                   std::uint64_t now_ns) {
        auto& st = rec.st;
        if (!st.host_ready || !st.device_submitted || st.device_ready || st.failed ||
            st.cancelled || st.unsealed_work || st.destination_invalid) {
            return false;
        }
        if (!st.sealed) { return false; }
        if (st.fence != 0 && !fence_signaled_[st.fence]) { return false; }
        if (st.table_required && st.uploaded_table_generation < st.required_table_generation) {
            return false;
        }
        if (st.uploaded_range_generation < st.required_range_generation) { return false; }
        st.device_ready = true;
        ++device_ready_total_;
        st.device_ready_ns = now_ns ? now_ns : monotonic_ns();
        ProjectionReadyEvent ev;
        ev.key = key;
        ev.destination = st.destination;
        ev.bytes = st.received_bytes;
        ev.fence = st.fence;
        ev.table_generation = st.uploaded_table_generation;
        ev.range_generation = st.uploaded_range_generation;
        ev.ready_ns = st.device_ready_ns;
        ev.device_ready = true;
        if (!st.device_published) {
            st.device_published = true;
            push_event_locked(device_ready_queue_, ev);
            if (device_ready_) { events.push_back(ev); }
        }
        return true;
    }

    void push_event_locked(std::vector<ProjectionReadyEvent>& queue,
                           const ProjectionReadyEvent& ev) {
        if (queue.size() >= cfg_.max_ready_events) {
            // Bounded undrained queue: drop the oldest and count it, never grow without limit.
            queue.erase(queue.begin());
            ++dropped_events_;
        }
        queue.push_back(ev);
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

    Config cfg_;
    mutable std::mutex mu_;
    std::uint64_t active_request_ = 0;
    std::uint64_t next_token_ = 1;
    std::uint64_t declared_total_ = 0, finalized_total_ = 0;
    std::uint64_t host_ready_total_ = 0, device_ready_total_ = 0;
    std::uint64_t cancelled_total_ = 0;
    std::uint64_t ranges_declared_total_ = 0, ranges_completed_total_ = 0;
    std::unordered_map<TransferKey, ProjectionRecord, TransferKeyHash> projections_;
    std::map<std::uint64_t, RangeState> ranges_;         // live ranges only
    std::unordered_map<std::uint64_t, TransferKey> token_to_key_;
    std::map<std::uint64_t, CompletionOutcome> retired_; // bounded terminal history
    std::uint64_t retired_floor_ = 0;
    std::unordered_map<std::uint64_t, std::vector<TransferKey>> fence_to_keys_;
    std::unordered_map<std::uint64_t, bool> fence_signaled_;
    std::vector<ProjectionReadyEvent> host_ready_queue_, device_ready_queue_;
    HostReadyFn host_ready_;
    DeviceReadyFn device_ready_;
    std::uint64_t failures_ = 0, duplicate_callbacks_ = 0, stale_callbacks_ = 0,
                  stale_tokens_ = 0, unknown_callbacks_ = 0, abandoned_ranges_ = 0,
                  coverage_violations_ = 0, unsealed_work_ = 0, sealed_total_ = 0,
                  dropped_events_ = 0;
};

// Single-owner fence table. The producer creates, records, queries and destroys its CUDA events
// on its own thread; this table is the only shared structure, it is fully synchronized, and it
// refuses to accept a fence after shutdown. T2 polls through the producer's public entry point
// and never touches private producer state.
class FenceTable {
public:
    enum class Query : std::uint8_t { Signalled = 0, Pending = 1, Error = 2 };
    enum class Insert : std::uint8_t { Ok = 0, Duplicate = 1, Full = 2, Shutdown = 3 };

    explicit FenceTable(std::size_t capacity = 2048) : capacity_(capacity ? capacity : 1) {}

    Insert publish(std::uint64_t id, std::uint64_t handle, std::uint64_t recorded_ns = 0) {
        std::lock_guard lock(mu_);
        if (shutdown_) { return Insert::Shutdown; }
        if (by_id_.count(id) != 0) { return Insert::Duplicate; }
        if (by_id_.size() >= capacity_) { return Insert::Full; }
        by_id_.emplace(id, Entry{handle, recorded_ns ? recorded_ns : monotonic_ns()});
        return Insert::Ok;
    }

    // Queries every live fence through the caller's predicate and returns the ids whose fence is
    // signalled, plus the ids whose query failed. The caller retires them (destroying the event)
    // in the same order it received them.
    void poll(const std::function<Query(std::uint64_t handle)>& query,
              std::vector<std::uint64_t>& signalled, std::vector<std::uint64_t>& failed) {
        std::lock_guard lock(mu_);
        signalled.clear();
        failed.clear();
        for (const auto& [id, entry] : by_id_) {
            const auto q = query(entry.handle);
            if (q == Query::Signalled) { signalled.push_back(id); }
            else if (q == Query::Error) { failed.push_back(id); }
        }
    }

    bool retire(std::uint64_t id, std::uint64_t* handle_out = nullptr) {
        std::lock_guard lock(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) { return false; }
        if (handle_out) { *handle_out = it->second.handle; }
        by_id_.erase(it);
        return true;
    }

    // Drains every remaining fence and returns their handles so the owner can destroy them.
    std::vector<std::uint64_t> drain() {
        std::lock_guard lock(mu_);
        std::vector<std::uint64_t> handles;
        handles.reserve(by_id_.size());
        for (const auto& [id, entry] : by_id_) {
            (void)id;
            handles.push_back(entry.handle);
        }
        by_id_.clear();
        return handles;
    }

    void shutdown() {
        std::lock_guard lock(mu_);
        shutdown_ = true;
    }

    [[nodiscard]] bool shutdown_requested() const {
        std::lock_guard lock(mu_);
        return shutdown_;
    }
    [[nodiscard]] std::size_t size() const {
        std::lock_guard lock(mu_);
        return by_id_.size();
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

private:
    struct Entry {
        std::uint64_t handle = 0;
        std::uint64_t recorded_ns = 0;
    };
    std::size_t capacity_;
    mutable std::mutex mu_;
    std::map<std::uint64_t, Entry> by_id_;
    bool shutdown_ = false;
};

// One zero-tail region that must be cleared on the ordered copy stream before sealing
// (e.g., bytes past a smaller blob reusing a slot that previously held a larger one).
struct ZeroTailRange {
    void* target = nullptr;
    std::uint64_t bytes = 0;
};

using ZeroTailMap = std::map<TransferKey, std::vector<ZeroTailRange>>;

// True when a destination carries a stable identity/generation eligible for split publication.
// A decode mini-bank Scratch slot is single-writer per flush and retired before reuse; non-zero
// generation (xport_request) distinguishes identified scratch slots from legacy untagged ones.
[[nodiscard]] inline bool destination_split_eligible(const DestinationRef& destination) noexcept {
    if (destination.kind == DestinationKind::Slot ||
        destination.kind == DestinationKind::Lent) {
        return true;
    }
    return destination.kind == DestinationKind::Scratch && destination.generation != 0;
}

// Pre-tail eligibility check for early sealing: declared, not failed/cancelled/sealed/unsealed/
// invalidated, host bytes validated, single-writer in this flush, split-eligible destination, and
// every expected payload byte already queued. Deliberately does NOT require expected padding yet,
// so the shared early-seal helper can queue each declared zero tail once before rechecking the
// complete seal gate (`projection_sealable`).
[[nodiscard]] inline bool projection_ready_for_tail_padding(const CompletionTracker& tracker,
                                                            const TransferKey& key) {
    const auto st = tracker.state(key);
    if (!st.declared || st.failed || st.cancelled || st.sealed ||
        st.unsealed_work || st.destination_invalid) {
        return false;
    }
    if (!st.host_ready) { return false; }
    if (!st.single_writer) { return false; }
    if (!destination_split_eligible(st.destination)) { return false; }
    return st.device_payload_bytes >= st.expected_payload_bytes;
}

// The complete early-seal gate, shared by `flush_pieces` and its per-read callbacks: requires
// every pre-tail eligibility condition AND complete device work (both expected payload and
// expected padding already queued and noted). A destination written by more than one piece of the
// same flush is never sealed early, because its zero tails are only ordered at the end of the flush.
[[nodiscard]] inline bool projection_sealable(const CompletionTracker& tracker,
                                              const TransferKey& key) {
    if (!projection_ready_for_tail_padding(tracker, key)) { return false; }
    return tracker.device_work_complete(key);
}

// Emits every remaining declared zero tail for `key` through `queue_zero(target, bytes)`, records
// its bytes as padding device work in `tracker`, and clears the key's queue so no tail is emitted
// twice across repeated callbacks or final-flush fallback.
template <class QueueZeroFn, class OnUnsealedWorkFn>
std::uint64_t queue_projection_zero_tails(CompletionTracker& tracker, ZeroTailMap& key_zeroes,
                                          const TransferKey& key, QueueZeroFn&& queue_zero,
                                          OnUnsealedWorkFn&& on_unsealed_work) {
    auto it = key_zeroes.find(key);
    if (it == key_zeroes.end() || it->second.empty()) { return 0; }
    std::vector<ZeroTailRange> pending;
    pending.swap(it->second);
    std::uint64_t queued_bytes = 0;
    for (const auto& range : pending) {
        if (range.bytes == 0) { continue; }
        queue_zero(range.target, range.bytes);
        if (!tracker.note_device_work(key, range.bytes, DeviceWorkKind::Padding)) {
            on_unsealed_work();
        }
        queued_bytes += range.bytes;
    }
    return queued_bytes;
}

enum class EarlySealOutcome : std::uint8_t {
    Disabled = 0,    // early sealing disabled (default-off / non-copies / wide call)
    NotEligible,     // failed, cancelled, sealed, multi-writer, unstable dest, or host/payload incomplete
    IncompleteWork,  // tails queued, but complete seal gate (including expected padding) unsatisfied
    SealRefused,     // tracker.seal_device_work() refused
    SealedNoFence,   // sealed in tracker, but fence recording fell back to whole-expert wait
    SealedAndFenced, // tails queued (if any), sealed, and ordered fence recorded
};

// Production early-seal sequence shared by ExpertDelivery::Impl::xport_try_seal(), the real-queue
// incremental-readiness fixture, and the integration device probe:
//   1. Return Disabled when early sealing is off (preserves M4 whole-wait tail order).
//   2. Require projection_ready_for_tail_padding(tracker, key) before queueing any zero tail.
//   3. Queue each declared zero tail for `key` exactly once and record its padding in `tracker`.
//   4. Recheck the complete seal gate projection_sealable(tracker, key) (payload + padding + gates).
//   5. Seal the destination in `tracker`.
//   6. Record the ordered fence after payload copies and zero tails.
template <class QueueZeroFn, class RecordFenceFn, class OnUnsealedWorkFn>
EarlySealOutcome try_early_seal_projection(CompletionTracker& tracker, ZeroTailMap& key_zeroes,
                                           const TransferKey& key, bool early_seal_enabled,
                                           QueueZeroFn&& queue_zero,
                                           RecordFenceFn&& record_fence,
                                           OnUnsealedWorkFn&& on_unsealed_work) {
    if (!early_seal_enabled) { return EarlySealOutcome::Disabled; }
    if (!projection_ready_for_tail_padding(tracker, key)) {
        return EarlySealOutcome::NotEligible;
    }
    (void)queue_projection_zero_tails(tracker, key_zeroes, key, queue_zero, on_unsealed_work);
    if (!projection_sealable(tracker, key)) { return EarlySealOutcome::IncompleteWork; }
    if (!tracker.seal_device_work(key)) { return EarlySealOutcome::SealRefused; }
    if (!record_fence(key)) { return EarlySealOutcome::SealedNoFence; }
    return EarlySealOutcome::SealedAndFenced;
}

// Consumer-facing producer adapter (T2 lifetime contract):
//  - poll_host() returns projections whose required host bytes are validated (not GPU-ready);
//  - poll_device() returns projections whose destination device work was sealed, whose ordered
//    device fence signalled AND whose layer address-table and lent-range visibility generations
//    were uploaded; only these may launch GPU consumers;
//  - split_ready() == false means the producer fell back to whole-expert readiness (unsupported
//    layout, compressed/FXS path, copy-kernel path, event exhaustion or opt-in disabled): the
//    consumer must keep its full-expert wait and ignore absent projection events.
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

// One physical read's life cycle, attributed at the queue boundary rather than at plan creation:
//   requested  -> the producer asked for this logical payload
//   submitted  -> the plan entry was handed to the queue
//   accepted   -> the queue reports the kernel actually took the submission
//   returned   -> raw bytes the queue handed back (including partial/failed results)
//   validated  -> logical bytes that passed the producer's validation
// A read that never reaches `accepted` is never counted as issued.
struct ReadAccounting {
    std::uint64_t requested_bytes = 0;
    std::uint64_t requested_cover_bytes = 0;
    std::uint64_t submitted_bytes = 0;
    std::uint64_t submitted_cover_bytes = 0;
    std::uint64_t accepted_bytes = 0;
    std::uint64_t accepted_cover_bytes = 0;
    std::uint64_t never_submitted_bytes = 0;
    std::uint64_t returned_bytes = 0;
    std::uint64_t returned_cover_bytes = 0;
    std::uint64_t validated_bytes = 0;
    std::uint64_t validated_cover_bytes = 0;
    std::uint64_t failed_bytes = 0;
    std::uint64_t cancelled_before_issue_bytes = 0;
    std::uint64_t cancelled_after_issue_bytes = 0;
    std::uint64_t retried_bytes = 0;
    std::uint64_t outstanding_bytes = 0;
    std::uint64_t exact_cover_reads = 0;  // 512-byte exact reads, no 4 KiB padding
    std::uint64_t padded_cover_reads = 0; // 4 KiB padded covers
    std::uint64_t tail_short_reads = 0;   // file-tail short reads
    std::uint64_t duplicate_callbacks = 0;
    std::uint64_t reads_requested = 0, reads_submitted = 0, reads_accepted = 0,
                  reads_returned = 0, reads_validated = 0, reads_failed = 0,
                  reads_cancelled_before_issue = 0, reads_cancelled_after_issue = 0,
                  reads_retried = 0;
};

struct PrefetchAccounting {
    std::uint64_t candidates = 0, issued_bytes = 0, completed_bytes = 0, failed_bytes = 0;
    // A join is a *candidate* until the joined bytes are actually consumed and validated.
    std::uint64_t join_candidate_bytes = 0;
    std::uint64_t join_candidate_arrived_bytes = 0; // the slot was already ready at join time
    std::uint64_t join_candidate_inflight_bytes = 0; // demand joined an in-flight prefetch
    std::uint64_t join_failed_bytes = 0;            // the join fell back or was cancelled
    std::uint64_t consumed_bytes = 0;               // joined and then validated by demand
    std::uint64_t consumed_arrived_bytes = 0;
    std::uint64_t consumed_inflight_bytes = 0;
    std::uint64_t unused_bytes = 0;                 // prefetched, displaced without demand use
    std::uint64_t duplicate_bytes = 0;              // the same physical prefetch reused again
    std::uint64_t cancelled_bytes = 0;
    std::uint64_t retried_bytes = 0;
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
    std::uint64_t requested_bytes = 0, requested_cover_bytes = 0;
    std::uint64_t submitted_bytes = 0, submitted_cover_bytes = 0;
    std::uint64_t accepted_bytes = 0, accepted_cover_bytes = 0;
    std::uint64_t never_submitted_bytes = 0;
    std::uint64_t returned_bytes = 0, returned_cover_bytes = 0;
    std::uint64_t validated_bytes = 0, validated_cover_bytes = 0;
    std::uint64_t failed_bytes = 0;
    std::uint64_t cancelled_before_issue_bytes = 0, cancelled_after_issue_bytes = 0;
    std::uint64_t retried_bytes = 0;
    std::uint64_t outstanding_bytes = 0;
    std::uint64_t reads_requested = 0, reads_submitted = 0, reads_accepted = 0,
                  reads_returned = 0, reads_validated = 0, reads_failed = 0,
                  reads_cancelled_before_issue = 0, reads_cancelled_after_issue = 0,
                  reads_retried = 0;
};

struct AccountingSnapshot {
    ReadAccounting demand_reads;
    ReadAccounting prefetch_reads;
    PrefetchAccounting prefetch;
    CopyAccounting copies;
    std::vector<DriveAccounting> by_drive;
    // CPU steady_clock nanoseconds. Sums over operations, never elapsed time.
    std::uint64_t queue_time_sum_ns = 0;   // request -> kernel acceptance
    std::uint64_t service_time_sum_ns = 0; // kernel acceptance -> completion
    std::uint64_t first_event_ns = 0, last_event_ns = 0;
    std::uint64_t observed_span_ns = 0;   // last - first over events actually seen
    // GPU visibility is represented only by fence signal, never by a CPU timestamp.
    std::uint64_t projection_host_ready = 0, projection_device_ready = 0;
    std::uint64_t epoch = 0; // increments on reset(); a delta across epochs is invalid
};

// Field-wise difference of two cumulative snapshots of the same instance and epoch.
struct AccountingDelta {
    AccountingSnapshot baseline;
    AccountingSnapshot current;
    AccountingSnapshot delta;
};

struct ConservationReport {
    bool ok = true;
    std::vector<std::string> violations;
    void fail(std::string message) {
        ok = false;
        violations.push_back(std::move(message));
    }
};

inline void subtract(ReadAccounting& out, const ReadAccounting& a, const ReadAccounting& b) {
    out.requested_bytes = a.requested_bytes - b.requested_bytes;
    out.requested_cover_bytes = a.requested_cover_bytes - b.requested_cover_bytes;
    out.submitted_bytes = a.submitted_bytes - b.submitted_bytes;
    out.submitted_cover_bytes = a.submitted_cover_bytes - b.submitted_cover_bytes;
    out.accepted_bytes = a.accepted_bytes - b.accepted_bytes;
    out.accepted_cover_bytes = a.accepted_cover_bytes - b.accepted_cover_bytes;
    out.never_submitted_bytes = a.never_submitted_bytes - b.never_submitted_bytes;
    out.returned_bytes = a.returned_bytes - b.returned_bytes;
    out.returned_cover_bytes = a.returned_cover_bytes - b.returned_cover_bytes;
    out.validated_bytes = a.validated_bytes - b.validated_bytes;
    out.validated_cover_bytes = a.validated_cover_bytes - b.validated_cover_bytes;
    out.failed_bytes = a.failed_bytes - b.failed_bytes;
    out.cancelled_before_issue_bytes =
        a.cancelled_before_issue_bytes - b.cancelled_before_issue_bytes;
    out.cancelled_after_issue_bytes =
        a.cancelled_after_issue_bytes - b.cancelled_after_issue_bytes;
    out.retried_bytes = a.retried_bytes - b.retried_bytes;
    out.outstanding_bytes = a.outstanding_bytes;
    out.exact_cover_reads = a.exact_cover_reads - b.exact_cover_reads;
    out.padded_cover_reads = a.padded_cover_reads - b.padded_cover_reads;
    out.tail_short_reads = a.tail_short_reads - b.tail_short_reads;
    out.duplicate_callbacks = a.duplicate_callbacks - b.duplicate_callbacks;
    out.reads_requested = a.reads_requested - b.reads_requested;
    out.reads_submitted = a.reads_submitted - b.reads_submitted;
    out.reads_accepted = a.reads_accepted - b.reads_accepted;
    out.reads_returned = a.reads_returned - b.reads_returned;
    out.reads_validated = a.reads_validated - b.reads_validated;
    out.reads_failed = a.reads_failed - b.reads_failed;
    out.reads_cancelled_before_issue =
        a.reads_cancelled_before_issue - b.reads_cancelled_before_issue;
    out.reads_cancelled_after_issue =
        a.reads_cancelled_after_issue - b.reads_cancelled_after_issue;
    out.reads_retried = a.reads_retried - b.reads_retried;
}

inline void subtract(DriveAccounting& out, const DriveAccounting& a, const DriveAccounting& b) {
    out.requested_bytes = a.requested_bytes - b.requested_bytes;
    out.requested_cover_bytes = a.requested_cover_bytes - b.requested_cover_bytes;
    out.submitted_bytes = a.submitted_bytes - b.submitted_bytes;
    out.submitted_cover_bytes = a.submitted_cover_bytes - b.submitted_cover_bytes;
    out.accepted_bytes = a.accepted_bytes - b.accepted_bytes;
    out.accepted_cover_bytes = a.accepted_cover_bytes - b.accepted_cover_bytes;
    out.never_submitted_bytes = a.never_submitted_bytes - b.never_submitted_bytes;
    out.returned_bytes = a.returned_bytes - b.returned_bytes;
    out.returned_cover_bytes = a.returned_cover_bytes - b.returned_cover_bytes;
    out.validated_bytes = a.validated_bytes - b.validated_bytes;
    out.validated_cover_bytes = a.validated_cover_bytes - b.validated_cover_bytes;
    out.failed_bytes = a.failed_bytes - b.failed_bytes;
    out.cancelled_before_issue_bytes =
        a.cancelled_before_issue_bytes - b.cancelled_before_issue_bytes;
    out.cancelled_after_issue_bytes =
        a.cancelled_after_issue_bytes - b.cancelled_after_issue_bytes;
    out.retried_bytes = a.retried_bytes - b.retried_bytes;
    out.outstanding_bytes = a.outstanding_bytes;
    out.reads_requested = a.reads_requested - b.reads_requested;
    out.reads_submitted = a.reads_submitted - b.reads_submitted;
    out.reads_accepted = a.reads_accepted - b.reads_accepted;
    out.reads_returned = a.reads_returned - b.reads_returned;
    out.reads_validated = a.reads_validated - b.reads_validated;
    out.reads_failed = a.reads_failed - b.reads_failed;
    out.reads_cancelled_before_issue =
        a.reads_cancelled_before_issue - b.reads_cancelled_before_issue;
    out.reads_cancelled_after_issue =
        a.reads_cancelled_after_issue - b.reads_cancelled_after_issue;
    out.reads_retried = a.reads_retried - b.reads_retried;
}

inline void subtract(PrefetchAccounting& out, const PrefetchAccounting& a,
                     const PrefetchAccounting& b) {
    out.candidates = a.candidates - b.candidates;
    out.issued_bytes = a.issued_bytes - b.issued_bytes;
    out.completed_bytes = a.completed_bytes - b.completed_bytes;
    out.failed_bytes = a.failed_bytes - b.failed_bytes;
    out.join_candidate_bytes = a.join_candidate_bytes - b.join_candidate_bytes;
    out.join_candidate_arrived_bytes =
        a.join_candidate_arrived_bytes - b.join_candidate_arrived_bytes;
    out.join_candidate_inflight_bytes =
        a.join_candidate_inflight_bytes - b.join_candidate_inflight_bytes;
    out.join_failed_bytes = a.join_failed_bytes - b.join_failed_bytes;
    out.consumed_bytes = a.consumed_bytes - b.consumed_bytes;
    out.consumed_arrived_bytes = a.consumed_arrived_bytes - b.consumed_arrived_bytes;
    out.consumed_inflight_bytes = a.consumed_inflight_bytes - b.consumed_inflight_bytes;
    out.unused_bytes = a.unused_bytes - b.unused_bytes;
    out.duplicate_bytes = a.duplicate_bytes - b.duplicate_bytes;
    out.cancelled_bytes = a.cancelled_bytes - b.cancelled_bytes;
    out.retried_bytes = a.retried_bytes - b.retried_bytes;
}

inline void subtract(CopyAccounting& out, const CopyAccounting& a, const CopyAccounting& b) {
    out.demand_h2d_bytes = a.demand_h2d_bytes - b.demand_h2d_bytes;
    out.prefetch_h2d_bytes = a.prefetch_h2d_bytes - b.prefetch_h2d_bytes;
    out.background_h2d_bytes = a.background_h2d_bytes - b.background_h2d_bytes;
    out.internal_h2d_bytes = a.internal_h2d_bytes - b.internal_h2d_bytes;
    out.demand_d2h_bytes = a.demand_d2h_bytes - b.demand_d2h_bytes;
    out.prefetch_d2h_bytes = a.prefetch_d2h_bytes - b.prefetch_d2h_bytes;
    out.background_d2h_bytes = a.background_d2h_bytes - b.background_d2h_bytes;
    out.internal_d2h_bytes = a.internal_d2h_bytes - b.internal_d2h_bytes;
    out.demand_d2d_bytes = a.demand_d2d_bytes - b.demand_d2d_bytes;
    out.prefetch_d2d_bytes = a.prefetch_d2d_bytes - b.prefetch_d2d_bytes;
    out.background_d2d_bytes = a.background_d2d_bytes - b.background_d2d_bytes;
    out.internal_d2d_bytes = a.internal_d2d_bytes - b.internal_d2d_bytes;
}

// Conservation identities that must hold for every cumulative snapshot of one instance.
[[nodiscard]] inline ConservationReport check_conservation(const AccountingSnapshot& s) {
    ConservationReport report;
    const auto check_reads = [&](const ReadAccounting& r, const char* name) {
        if (r.requested_bytes != r.submitted_bytes + r.never_submitted_bytes) {
            report.fail(std::string(name) + ": requested != submitted + never_submitted");
        }
        if (r.submitted_bytes < r.accepted_bytes) {
            report.fail(std::string(name) + ": accepted exceeds submitted");
        }
        if (r.accepted_cover_bytes < r.accepted_bytes) {
            report.fail(std::string(name) + ": accepted cover smaller than accepted payload");
        }
        if (r.validated_bytes > r.returned_bytes) {
            report.fail(std::string(name) + ": validated exceeds returned");
        }
        const std::uint64_t accounted = r.returned_bytes + r.outstanding_bytes +
                                        r.cancelled_after_issue_bytes;
        if (r.accepted_bytes < accounted) {
            report.fail(std::string(name) + ": accepted < returned + outstanding + cancelled");
        }
        if (r.reads_accepted > r.reads_submitted) {
            report.fail(std::string(name) + ": reads_accepted exceeds reads_submitted");
        }
    };
    check_reads(s.demand_reads, "demand_reads");
    check_reads(s.prefetch_reads, "prefetch_reads");

    // Per-drive totals must equal the class totals for the read classes.
    DriveAccounting total;
    for (const auto& d : s.by_drive) {
        total.requested_bytes += d.requested_bytes;
        total.submitted_bytes += d.submitted_bytes;
        total.accepted_bytes += d.accepted_bytes;
        total.returned_bytes += d.returned_bytes;
        total.validated_bytes += d.validated_bytes;
        total.outstanding_bytes += d.outstanding_bytes;
    }
    const std::uint64_t class_requested =
        s.demand_reads.requested_bytes + s.prefetch_reads.requested_bytes;
    const std::uint64_t class_submitted =
        s.demand_reads.submitted_bytes + s.prefetch_reads.submitted_bytes;
    const std::uint64_t class_accepted =
        s.demand_reads.accepted_bytes + s.prefetch_reads.accepted_bytes;
    const std::uint64_t class_returned =
        s.demand_reads.returned_bytes + s.prefetch_reads.returned_bytes;
    const std::uint64_t class_validated =
        s.demand_reads.validated_bytes + s.prefetch_reads.validated_bytes;
    if (total.requested_bytes != class_requested) {
        report.fail("by_drive requested != class requested");
    }
    if (total.submitted_bytes != class_submitted) {
        report.fail("by_drive submitted != class submitted");
    }
    if (total.accepted_bytes != class_accepted) {
        report.fail("by_drive accepted != class accepted");
    }
    if (total.returned_bytes != class_returned) {
        report.fail("by_drive returned != class returned");
    }
    if (total.validated_bytes != class_validated) {
        report.fail("by_drive validated != class validated");
    }
    if (s.prefetch.consumed_bytes > s.prefetch.join_candidate_bytes) {
        report.fail("prefetch: consumed joins exceed join candidates");
    }
    return report;
}

// Thread-safe aggregate accounting. `sum_*` durations are explicitly sums over operations;
// observed_span_ns is computed from min/max event timestamps and is never a sum. Snapshots are
// cumulative; interval accounting must difference two snapshots of the same instance and epoch.
class TransportAccounting {
public:
    struct ReadTicket {
        std::uint64_t id = 0;
        bool valid = false;
    };

    struct ReadResult {
        std::uint64_t bytes_returned = 0;
        std::uint64_t cover_returned = 0;
        std::uint64_t bytes_validated = 0;
        std::uint64_t cover_validated = 0;
        bool failed = false;
        bool cancelled = false; // after issue
        bool retried = false;
        bool exact_cover = false;
        bool tail_short = false;
        std::uint64_t completed_ns = 0;
    };

    ReadTicket begin_read(TrafficClass cls, const PhysicalRead& p,
                          std::uint64_t requested_ns = 0) {
        std::lock_guard lock(mu_);
        const std::uint64_t id = ++next_id_;
        auto& a = reads_for(cls);
        a.requested_bytes += p.bytes;
        a.requested_cover_bytes += p.cover_bytes;
        a.reads_requested += 1;
        auto& d = drive_for(p.drive);
        d.requested_bytes += p.bytes;
        d.requested_cover_bytes += p.cover_bytes;
        d.reads_requested += 1;
        tickets_[id] = Ticket{cls, p.drive, p.bytes, p.cover_bytes, requested_ns, 0, 0, false,
                              false};
        record_time_locked(requested_ns, 0, 0);
        return {id, true};
    }

    // The plan entry reached the queue. This is not "issued": only accept_read counts as issued.
    void submit_read(ReadTicket t, std::uint64_t submitted_ns = 0) {
        if (!t.valid) { return; }
        std::lock_guard lock(mu_);
        auto it = tickets_.find(t.id);
        if (it == tickets_.end() || it->second.submitted) { return; }
        auto& tk = it->second;
        tk.submitted = true;
        tk.submitted_ns = submitted_ns;
        auto& a = reads_for(tk.cls);
        a.submitted_bytes += tk.bytes;
        a.submitted_cover_bytes += tk.cover_bytes;
        a.reads_submitted += 1;
        auto& d = drive_for(tk.drive);
        d.submitted_bytes += tk.bytes;
        d.submitted_cover_bytes += tk.cover_bytes;
        d.reads_submitted += 1;
        record_time_locked(0, 0, submitted_ns);
    }

    // The queue reports the kernel actually took this submission (queue boundary).
    void accept_read(ReadTicket t, std::uint64_t accepted_ns = 0) {
        if (!t.valid) { return; }
        std::lock_guard lock(mu_);
        auto it = tickets_.find(t.id);
        if (it == tickets_.end() || it->second.accepted) { return; }
        auto& tk = it->second;
        if (!tk.submitted) {
            // A caller that only uses begin+accept still conserves the plan identity.
            tk.submitted = true;
            tk.submitted_ns = accepted_ns;
            auto& a0 = reads_for(tk.cls);
            a0.submitted_bytes += tk.bytes;
            a0.submitted_cover_bytes += tk.cover_bytes;
            a0.reads_submitted += 1;
            auto& d0 = drive_for(tk.drive);
            d0.submitted_bytes += tk.bytes;
            d0.submitted_cover_bytes += tk.cover_bytes;
            d0.reads_submitted += 1;
        }
        tk.accepted = true;
        tk.accepted_ns = accepted_ns;
        auto& a = reads_for(tk.cls);
        a.accepted_bytes += tk.bytes;
        a.accepted_cover_bytes += tk.cover_bytes;
        a.reads_accepted += 1;
        auto& d = drive_for(tk.drive);
        d.accepted_bytes += tk.bytes;
        d.accepted_cover_bytes += tk.cover_bytes;
        d.reads_accepted += 1;
        if (accepted_ns && tk.requested_ns && accepted_ns >= tk.requested_ns) {
            queue_time_sum_ns_ += accepted_ns - tk.requested_ns;
        }
        record_time_locked(0, 0, accepted_ns);
    }

    void complete_read(ReadTicket t, const ReadResult& r) {
        if (!t.valid) { return; }
        std::lock_guard lock(mu_);
        auto it = tickets_.find(t.id);
        if (it == tickets_.end()) { return; }
        const Ticket tk = it->second;
        tickets_.erase(it);
        auto& a = reads_for(tk.cls);
        auto& d = drive_for(tk.drive);
        if (!tk.submitted) {
            a.never_submitted_bytes += tk.bytes;
            d.never_submitted_bytes += tk.bytes;
        }
        if (r.cancelled) {
            if (tk.accepted) {
                a.cancelled_after_issue_bytes += tk.bytes;
                a.reads_cancelled_after_issue += 1;
                d.cancelled_after_issue_bytes += tk.bytes;
                d.reads_cancelled_after_issue += 1;
            } else {
                a.cancelled_before_issue_bytes += tk.bytes;
                a.reads_cancelled_before_issue += 1;
                d.cancelled_before_issue_bytes += tk.bytes;
                d.reads_cancelled_before_issue += 1;
            }
        } else if (r.failed) {
            a.failed_bytes += tk.bytes;
            a.reads_failed += 1;
            d.failed_bytes += tk.bytes;
            d.reads_failed += 1;
        }
        const std::uint64_t returned = std::min<std::uint64_t>(r.bytes_returned, tk.bytes);
        const std::uint64_t returned_cover =
            std::min<std::uint64_t>(r.cover_returned, tk.cover_bytes);
        a.returned_bytes += returned;
        a.returned_cover_bytes += returned_cover;
        a.reads_returned += 1;
        d.returned_bytes += returned;
        d.returned_cover_bytes += returned_cover;
        d.reads_returned += 1;
        const std::uint64_t validated = std::min<std::uint64_t>(r.bytes_validated, returned);
        const std::uint64_t validated_cover =
            std::min<std::uint64_t>(r.cover_validated, returned_cover);
        a.validated_bytes += validated;
        a.validated_cover_bytes += validated_cover;
        if (validated > 0) { a.reads_validated += 1; }
        d.validated_bytes += validated;
        d.validated_cover_bytes += validated_cover;
        if (validated > 0) { d.reads_validated += 1; }
        if (r.exact_cover) { ++a.exact_cover_reads; }
        else { ++a.padded_cover_reads; }
        if (r.tail_short) { ++a.tail_short_reads; }
        if (r.retried) {
            a.retried_bytes += tk.bytes;
            a.reads_retried += 1;
            d.retried_bytes += tk.bytes;
            d.reads_retried += 1;
        }
        if (r.completed_ns && tk.accepted_ns && r.completed_ns >= tk.accepted_ns) {
            service_time_sum_ns_ += r.completed_ns - tk.accepted_ns;
        }
        record_time_locked(0, 0, 0, r.completed_ns);
    }

    // Convenience for callers that only track the terminal state.
    void complete_read(ReadTicket t, std::uint64_t bytes_read, std::uint64_t cover_bytes_read,
                       bool failed, bool cancelled, bool retried,
                       std::uint64_t completed_ns = 0) {
        ReadResult r;
        r.bytes_returned = failed || cancelled ? 0 : bytes_read;
        r.cover_returned = failed || cancelled ? 0 : cover_bytes_read;
        r.bytes_validated = failed || cancelled ? 0 : bytes_read;
        r.cover_validated = failed || cancelled ? 0 : cover_bytes_read;
        r.failed = failed;
        r.cancelled = cancelled;
        r.retried = retried;
        r.completed_ns = completed_ns;
        complete_read(t, r);
    }

    void record_duplicate_callback(TrafficClass cls = TrafficClass::Demand) {
        std::lock_guard lock(mu_);
        ++duplicate_callbacks_;
        ++reads_for(cls).duplicate_callbacks;
    }

    // Prefetch lifecycle outcomes. Physical prefetch bytes were already counted in
    // prefetch_reads when accepted; these record how the prefetched bytes ended up and never add
    // another physical read or H2D copy. A join is only a candidate until it is consumed.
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
    void record_prefetch_join(std::uint64_t bytes, bool arrived_before_use, bool joined_inflight) {
        std::lock_guard lock(mu_);
        prefetch_.join_candidate_bytes += bytes;
        if (arrived_before_use) { prefetch_.join_candidate_arrived_bytes += bytes; }
        if (joined_inflight) { prefetch_.join_candidate_inflight_bytes += bytes; }
    }
    void record_prefetch_join_failed(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        prefetch_.join_failed_bytes += bytes;
    }
    void record_prefetch_consumed(std::uint64_t bytes, bool arrived_before_use,
                                  bool joined_inflight) {
        std::lock_guard lock(mu_);
        prefetch_.consumed_bytes += bytes;
        if (arrived_before_use) { prefetch_.consumed_arrived_bytes += bytes; }
        if (joined_inflight) { prefetch_.consumed_inflight_bytes += bytes; }
    }
    void record_prefetch_duplicate_use(std::uint64_t bytes) {
        std::lock_guard lock(mu_);
        // The same physical prefetched bytes served another demand use; attribute the duplicate
        // separately and do not add another physical read or H2D byte.
        prefetch_.duplicate_bytes += bytes;
    }
    void record_prefetch_candidate(std::uint64_t bytes, bool issued) {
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

    // Terminal accounting for every ticket still open: never submitted or not accepted counts as
    // cancelled before issue; accepted counts as cancelled after issue.
    void discard_unfinished() {
        std::lock_guard lock(mu_);
        for (auto& [id, tk] : tickets_) {
            (void)id;
            auto& a = reads_for(tk.cls);
            auto& d = drive_for(tk.drive);
            if (tk.accepted) {
                a.cancelled_after_issue_bytes += tk.bytes;
                a.reads_cancelled_after_issue += 1;
                d.cancelled_after_issue_bytes += tk.bytes;
                d.reads_cancelled_after_issue += 1;
            } else {
                if (!tk.submitted) {
                    a.never_submitted_bytes += tk.bytes;
                    d.never_submitted_bytes += tk.bytes;
                }
                a.cancelled_before_issue_bytes += tk.bytes;
                a.reads_cancelled_before_issue += 1;
                d.cancelled_before_issue_bytes += tk.bytes;
                d.reads_cancelled_before_issue += 1;
            }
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
        s.epoch = epoch_;
        // Outstanding is a live quantity: derive it from the open tickets.
        for (const auto& [id, tk] : tickets_) {
            (void)id;
            if (!tk.accepted) { continue; }
            auto& a = tk.cls == TrafficClass::Prefetch ? s.prefetch_reads : s.demand_reads;
            a.outstanding_bytes += tk.bytes;
            if (tk.drive < s.by_drive.size()) { s.by_drive[tk.drive].outstanding_bytes += tk.bytes; }
        }
        return s;
    }

    // Interval accounting: the difference between two cumulative snapshots of this instance.
    // Returns false (and an empty delta) when the baseline is from another epoch.
    [[nodiscard]] bool delta_since(const AccountingSnapshot& baseline,
                                   AccountingDelta& out) const {
        const auto now = snapshot();
        if (baseline.epoch != now.epoch) { return false; }
        out.baseline = baseline;
        out.current = now;
        AccountingSnapshot d;
        subtract(d.demand_reads, now.demand_reads, baseline.demand_reads);
        subtract(d.prefetch_reads, now.prefetch_reads, baseline.prefetch_reads);
        subtract(d.prefetch, now.prefetch, baseline.prefetch);
        subtract(d.copies, now.copies, baseline.copies);
        d.by_drive.resize(now.by_drive.size());
        for (std::size_t i = 0; i < now.by_drive.size(); ++i) {
            const DriveAccounting zero{};
            subtract(d.by_drive[i], now.by_drive[i], i < baseline.by_drive.size()
                                                      ? baseline.by_drive[i]
                                                      : zero);
        }
        d.queue_time_sum_ns = now.queue_time_sum_ns - baseline.queue_time_sum_ns;
        d.service_time_sum_ns = now.service_time_sum_ns - baseline.service_time_sum_ns;
        d.first_event_ns = now.first_event_ns;
        d.last_event_ns = now.last_event_ns;
        d.observed_span_ns = now.observed_span_ns;
        d.projection_host_ready = now.projection_host_ready - baseline.projection_host_ready;
        d.projection_device_ready =
            now.projection_device_ready - baseline.projection_device_ready;
        d.epoch = now.epoch;
        out.delta = d;
        return true;
    }

    // Clears every counter and invalidates earlier snapshots (epoch changes).
    void reset() {
        std::lock_guard lock(mu_);
        tickets_.clear();
        demand_reads_ = ReadAccounting{};
        prefetch_reads_ = ReadAccounting{};
        prefetch_ = PrefetchAccounting{};
        copies_ = CopyAccounting{};
        by_drive_.clear();
        queue_time_sum_ns_ = 0;
        service_time_sum_ns_ = 0;
        first_event_ns_ = 0;
        last_event_ns_ = 0;
        projection_host_ready_ = 0;
        projection_device_ready_ = 0;
        duplicate_callbacks_ = 0;
        ++epoch_;
    }

private:
    struct Ticket {
        TrafficClass cls = TrafficClass::Demand;
        std::uint8_t drive = 0;
        std::uint64_t bytes = 0;
        std::uint64_t cover_bytes = 0;
        std::uint64_t requested_ns = 0;
        std::uint64_t submitted_ns = 0;
        std::uint64_t accepted_ns = 0;
        bool submitted = false;
        bool accepted = false;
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
        const std::uint64_t ts =
            completed_ns ? completed_ns : (event_ns ? event_ns : requested_ns);
        if (ts) {
            if (first_event_ns_ == 0 || ts < first_event_ns_) { first_event_ns_ = ts; }
            if (ts > last_event_ns_) { last_event_ns_ = ts; }
        }
    }

    mutable std::mutex mu_;
    std::uint64_t next_id_ = 0;
    std::uint64_t epoch_ = 0;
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
