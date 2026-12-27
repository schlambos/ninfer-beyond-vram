// T4 / T4.1 (Hy4.1 M5) offline transport fixtures: projection planning, bounded completion
// tracking with destination coverage and device-work sealing, single-owner fence table,
// adversarial completion order, slot lifetimes, prefetch demand gating, queue-boundary traffic
// accounting and a mixed Q4_K/Q6_K schedule replay. Pure CPU, no CUDA, no model files.

#include "core/expert_transport.h"
#include "core/expert_prefetch_pins.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::transport;

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

template <class Error, class F>
void refused(F&& call, const std::string& message) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("accepted: " + message);
}

struct Alias {
    std::size_t blob = 0;
    std::uint64_t offset = 0;
};

// A plain (non-direct) range of `bytes` at `destination_offset`.
RangeSpec plain_range(std::uint64_t bytes, std::uint64_t destination_offset,
                      std::uint32_t blob = 0) {
    RangeSpec spec;
    spec.blob = blob;
    spec.bytes = bytes;
    spec.cover_bytes = bytes;
    spec.destination_offset = destination_offset;
    return spec;
}

RangeCompletion full_completion(std::uint64_t bytes, std::uint64_t ns = 0) {
    return RangeCompletion{bytes, bytes, 0, false, ns};
}

void test_projection_layout() {
    const std::vector<Alias> standard{{0, 0}, {0, 4096}, {0, 0}, {1, 0}};
    const auto ok = infer_projection_layout(standard, 2);
    require(ok.split_ready && ok.blob_projection[0] == Projection::GateUp &&
                ok.blob_projection[1] == Projection::Down,
            "standard two-blob Hy4 layer splits gate_up/down");
    const std::vector<Alias> mxfp8{{2, 0}, {3, 0}, {0, 0}, {1, 0}};
    const auto no = infer_projection_layout(mxfp8, 4);
    require(!no.split_ready && no.blob_projection.size() == 4 &&
                no.blob_projection[0] == Projection::Whole,
            "MXFP8 fallback stays Whole");
    const std::vector<Alias> odd{{0, 0}, {0, 0}, {0, 0}, {1, 0}};
    require(!infer_projection_layout(odd, 2).split_ready,
            "missing up offset disables split readiness");
    require(blob_projection(no, 99) == Projection::Whole,
            "out-of-range blob projection falls back to Whole");
}

void test_planner_weighted_stripes_and_alignment() {
    ColdReadPlanConfig cfg;
    cfg.artifact_files = 2;
    cfg.max_subchunk = 512ULL << 10;
    cfg.direct = true;
    // A single 4.5 MiB blob crossing the 2.5 MiB primary / 1.5 MiB mirror boundary near
    // an unaligned logical start.
    const std::vector<LogicalRead> reads{
        {0, 1000, 4'500'000, Projection::GateUp, 0, 0}};
    const auto plan = plan_cold_reads(reads, cfg);
    require(!plan.empty(), "planner produced no ranges");
    std::uint64_t total = 0;
    std::uint64_t primary = 0, mirror = 0;
    std::uint64_t covered_bytes = 0;
    for (const auto& p : plan) {
        require(p.bytes <= cfg.max_subchunk, "subchunk bound violated");
        require(p.cover_bytes == direct_cover(p.offset, p.bytes), "direct cover mismatch");
        require(is_aligned(p.physical_offset, kDirectAlign), "physical offset not 4 KiB");
        require(p.prefix == p.offset % kDirectAlign, "prefix mismatch");
        require(p.file == p.base_file + cfg.artifact_files * p.drive,
                "mirror file index mismatch");
        require(p.drive == (expert_mirror_copy(p.offset) ? 1 : 0),
                "weighted drive choice mismatch");
        total += p.bytes;
        covered_bytes += p.cover_bytes;
        if (p.drive == 0) { primary += p.bytes; } else { mirror += p.bytes; }
        if (p.offset + p.bytes < 4'500'000 + 1000) {
            // spatial run must not cross a mirror stripe boundary
            require(p.drive == (expert_mirror_copy(p.offset + p.bytes - 1) ? 1 : 0),
                    "range crossed a mirror stripe boundary");
        }
    }
    require(total == 4'500'000, "payload bytes conservation");
    require(covered_bytes >= total, "cover includes direct padding");
    require(primary > 2'500'000 && mirror > 1'500'000,
            "both weighted drive bands used");
    // No mirror: all reads on the primary file, payload preserved.
    cfg.artifact_files = 0;
    const auto flat = plan_cold_reads(reads, cfg);
    for (const auto& p : flat) {
        require(p.drive == 0 && p.file == 0, "no-mirror plan used a mirror");
    }
    // Non-direct cover is exactly payload.
    cfg.direct = false;
    const auto plain = plan_cold_reads(reads, cfg);
    for (const auto& p : plain) {
        require(p.cover_bytes == p.bytes && p.physical_offset == p.offset,
                "non-direct cover changed payload");
    }
}

void test_planner_gate_up_first_starvation_and_coalescing() {
    std::vector<LogicalRead> reads;
    // 8 experts, mixed Q4 gate/up and Q4/Q6 down, deterministic small specialised sizes.
    std::uint64_t off = 0;
    for (std::uint32_t e = 0; e < 8; ++e) {
        const std::uint64_t gu = 200'000 + (e % 3) * 17'000;
        const std::uint64_t dn = (e % 2 == 0) ? 150'000 : 243'000;
        reads.push_back({0, off, gu, Projection::GateUp, e, 0});
        off += gu + 4096;
        reads.push_back({0, off, dn, Projection::Down, e, 0});
        off += dn + 4096;
    }
    ColdReadPlanConfig full;
    full.direct = true;
    full.gate_up_first = false;
    auto full_plan = plan_cold_reads(reads, full);
    for (const auto& p : full_plan) {
        require(p.schedule_rank == 0, "full-expert order must keep one rank");
    }
    ColdReadPlanConfig gu;
    gu.direct = true;
    gu.gate_up_first = true;
    gu.max_gate_up_lead = 0;
    const auto gu_plan = plan_cold_reads(reads, gu);
    require(gu_plan.size() == full_plan.size(), "order changes count");
    std::uint32_t max_gu_rank = 0, min_down_rank = UINT32_MAX;
    for (const auto& p : gu_plan) {
        if (p.projection == Projection::GateUp) {
            max_gu_rank = std::max(max_gu_rank, p.schedule_rank);
        } else if (p.projection == Projection::Down) {
            min_down_rank = std::min(min_down_rank, p.schedule_rank);
        }
    }
    require(max_gu_rank < min_down_rank, "GateUp range scheduled after Down");
    // Bounded lead: Down appears early and the final Down piece is still present.
    ColdReadPlanConfig lead;
    lead.direct = true;
    lead.gate_up_first = true;
    lead.max_gate_up_lead = 3;
    const auto lead_plan = plan_cold_reads(reads, lead);
    std::size_t down_seen = 0;
    std::uint32_t first_down_rank = UINT32_MAX;
    for (const auto& p : lead_plan) {
        if (p.projection == Projection::Down) {
            ++down_seen;
            first_down_rank = std::min(first_down_rank, p.schedule_rank);
        }
    }
    const std::size_t total_down = std::size_t(
        std::count_if(reads.begin(), reads.end(),
                      [](const LogicalRead& r) { return r.projection == Projection::Down; }));
    require(down_seen == total_down, "starvation guard dropped a Down piece");
    require(first_down_rank < 10, "starvation guard delays first Down too long");

    // Coalescing joins adjacent pieces of the same source/projection/order/drive only.
    std::vector<PhysicalRead> parts{
        {0, 0, 0, 0, 65536, 0, 65536, 0, 0, Projection::GateUp, 0, 0, 1},
        {0, 0, 0, 65536, 65536, 65536, 65536, 0, 0, Projection::GateUp, 0, 65536, 1},
        {1, 0, 0, 0, 4096, 0, 4096, 0, 0, Projection::Down, 1, 0, 2}};
    const auto merged = coalesce_physical_reads(parts, 1ULL << 20);
    require(merged.size() == 2 && merged[0].bytes == 131072 &&
                merged[0].cover_bytes == 131072 &&
                merged[1].projection == Projection::Down,
            "coalesce did not join only compatible adjacent pieces");
    const auto capped = coalesce_physical_reads(parts, 65536);
    require(capped.size() == 3, "coalesce exceeded configured cap");
}

void test_completion_tracker_adversarial() {
    CompletionTracker tracker;
    std::vector<ProjectionReadyEvent> host_events, device_events;
    tracker.set_callbacks([&](const ProjectionReadyEvent& e) { host_events.push_back(e); },
                          [&](const ProjectionReadyEvent& e) { device_events.push_back(e); });
    const auto req = tracker.begin_request();
    require(req != 0, "first request refused");
    const TransferKey gu{req, 7, 3, 42, Projection::GateUp};
    const TransferKey dn{req, 7, 3, 42, Projection::Down};
    tracker.declare(gu, 2000, true, DestinationRef{DestinationKind::Slot, 5, 7});
    tracker.declare(dn, 1000, true, DestinationRef{DestinationKind::Slot, 5, 7});
    std::vector<std::uint64_t> gu_tok, dn_tok;
    for (int i = 0; i < 2; ++i) {
        RangeSpec spec;
        spec.blob = 0;
        spec.file = 0;
        spec.drive = 0;
        spec.offset = std::uint64_t(i) * 4096;
        spec.bytes = 1000;
        spec.physical_offset = std::uint64_t(i) * 4096;
        spec.cover_bytes = 4096;
        spec.requires_full_cover = true;
        spec.requires_alignment = true;
        spec.destination_offset = std::uint64_t(i) * 1000;
        gu_tok.push_back(tracker.add_range(gu, spec));
    }
    {
        RangeSpec spec;
        spec.blob = 1;
        spec.file = 0;
        spec.drive = 1;
        spec.offset = 4096;
        spec.bytes = 1000;
        spec.physical_offset = 4096;
        spec.cover_bytes = 4096;
        spec.requires_full_cover = true;
        spec.requires_alignment = true;
        spec.destination_offset = 0;
        dn_tok.push_back(tracker.add_range(dn, spec));
    }
    // Late first stripe: second range completes first, nothing ready yet.
    require(tracker.complete_range(gu_tok[1], RangeCompletion{1000, 4096, 0, false, 50}) ==
                CompletionOutcome::Accepted,
            "late first stripe published early");
    require(!tracker.state(gu).host_ready, "late first stripe host ready");
    require(tracker.mark_device_submitted(gu, 100), "gate_up fence attach failed");
    tracker.mark_table_uploaded(gu.layer, 1);
    require(tracker.mark_fence_signaled(100, 150) == 0,
            "gate_up device published before all ranges");
    require(tracker.complete_range(gu_tok[0], RangeCompletion{1000, 4096, 0, false, 160}) ==
                CompletionOutcome::HostReady,
            "gate_up host ready missing after late stripe");
    require(host_events.size() == 1 && device_events.empty(),
            "device readiness published before the destination was sealed");
    require(tracker.mark_fence_signaled(100, 165) == 0,
            "fence signalled before the zero tail was queued still published");
    require(tracker.seal_device_work(gu), "gate_up seal refused");
    require(tracker.state(gu).device_ready,
            "gate_up device readiness missing after seal + fence + table");
    require(tracker.state(gu).host_ready && tracker.state(gu).device_ready &&
                tracker.state(gu).host_published && tracker.state(gu).device_published,
            "gate_up device readiness missing after fence+table+ranges");
    require(host_events.size() == 1 && device_events.size() == 1,
            "host/device ready callback count after late stripe");
    require(tracker.complete_range(gu_tok[1], RangeCompletion{1000, 4096, 0, false, 0}) ==
                CompletionOutcome::Duplicate,
            "duplicate completion accepted");
    require(tracker.state(gu).received_bytes == 2000,
            "duplicate completion double counted bytes");
    // Mixed-size down completion with fence and table.
    require(tracker.mark_device_submitted(dn, 101), "down fence attach failed");
    tracker.mark_table_uploaded(dn.layer, 1);
    require(tracker.mark_fence_signaled(101, 200) == 0,
            "down published before range");
    require(tracker.complete_range(dn_tok[0], RangeCompletion{1000, 4096, 0, false, 210}) ==
                CompletionOutcome::HostReady,
            "down host ready missing");
    require(!tracker.state(dn).device_ready, "down device ready before seal");
    require(tracker.seal_device_work(dn), "down seal refused");
    require(tracker.state(dn).device_ready && device_events.size() == 2,
            "down device ready after seal+fence+table");

    // Empty/all-ready request: begin_request invalidates old tokens.
    require(tracker.can_begin_request(), "quiesced request refused a new generation");
    const auto req2 = tracker.begin_request();
    require(req2 != 0, "new request refused after quiesce");
    require(tracker.complete_range(dn_tok[0], RangeCompletion{1000, 4096, 0, false, 0}) ==
                CompletionOutcome::Duplicate,
            "already retired token accepted as stale instead of duplicate");
    const TransferKey all{req2, 0, 0, 1, Projection::Whole};
    tracker.declare(all, 500, /*table_required=*/false);
    const auto all_tok = tracker.add_range(all, plain_range(500, 0));
    require(tracker.complete_range(all_tok, full_completion(500, 300)) ==
                CompletionOutcome::HostReady,
            "all-ready host readiness");
    // cancelled projection suppresses publication and accepts no later callback.
    const TransferKey cancel{req2, 0, 1, 1, Projection::GateUp};
    tracker.declare(cancel, 1000);
    const auto cancel_tok = tracker.add_range(cancel, plain_range(1000, 0));
    require(tracker.cancel_projection(cancel), "cancel failed");
    require(tracker.complete_range(cancel_tok, full_completion(1000)) ==
                CompletionOutcome::Cancelled,
            "cancelled completion accepted");
    require(!tracker.state(cancel).host_ready, "cancelled projection ready");

    // Short read, incomplete cover/padding, misalignment, partial rejection, error.
    std::uint32_t fail_expert = 100;
    auto failing = [&](const char* name, RangeSpec spec, RangeCompletion comp,
                       CompletionOutcome expected) {
        const TransferKey key{req2, 0, fail_expert++, 1, Projection::Down};
        tracker.declare(key, spec.bytes);
        const auto token = tracker.add_range(key, spec);
        tracker.mark_device_submitted(key, 0);
        tracker.mark_table_uploaded(0, 1);
        const auto got = tracker.complete_range(token, comp);
        require(got == expected, std::string("outcome mismatch: ") + name + " got " +
                                     outcome_name(got));
        const auto st = tracker.state(key);
        require(st.failed && !st.host_ready && !st.device_ready,
                std::string("failed projection published: ") + name);
        // rejection is latched: even a good duplicate cannot publish
        require(tracker.complete_range(token, full_completion(1000, 0)) !=
                    CompletionOutcome::HostReady,
                std::string("failed projection resurrected: ") + name);
    };
    RangeSpec aligned;
    aligned.bytes = 1000;
    aligned.cover_bytes = 4096;
    aligned.requires_full_cover = true;
    aligned.requires_alignment = true;
    RangeSpec aligned_full;
    aligned_full.bytes = 4096;
    aligned_full.cover_bytes = 4096;
    aligned_full.requires_full_cover = true;
    aligned_full.requires_alignment = true;
    failing("short", aligned, RangeCompletion{999, 4096, 0, false, 0},
            CompletionOutcome::ShortRead);
    failing("cover", aligned_full, RangeCompletion{4096, 3000, 0, false, 0},
            CompletionOutcome::IncompleteCover);
    failing("padding", aligned, RangeCompletion{1000, 4000, 0, false, 0},
            CompletionOutcome::IncompletePadding);
    failing("partial", aligned, RangeCompletion{1000, 4096, 0, true, 0},
            CompletionOutcome::Failed);
    failing("error", aligned, RangeCompletion{1000, 4096, -5, false, 0},
            CompletionOutcome::Failed);
    RangeSpec misaligned;
    misaligned.bytes = 1000;
    misaligned.physical_offset = 4097;
    misaligned.cover_bytes = 8192;
    misaligned.requires_full_cover = true;
    misaligned.requires_alignment = true;
    {
        const TransferKey key{req2, 0, 50, 1, Projection::Down};
        tracker.declare(key, 1000);
        const auto token = tracker.add_range(key, misaligned);
        require(tracker.complete_range(token, RangeCompletion{1000, 8192, 0, false, 0}) ==
                    CompletionOutcome::Misaligned,
                "misaligned cover accepted");
        require(tracker.state(key).failed && !tracker.state(key).host_ready,
                "misaligned projection ready");
    }
    // range after finalize rejected; incomplete finalize fails without publication
    {
        const TransferKey key{req2, 0, 77, 1, Projection::GateUp};
        tracker.declare(key, 2000);
        const auto token = tracker.add_range(key, aligned);
        require(tracker.finalize_projection(key) == false,
                "incomplete projection finalized");
        require(tracker.state(key).failed, "incomplete finalize did not fail");
        // The token is still live: a later flush must not silently drop it.
        require(!tracker.can_begin_request(),
                "live range did not block a later flush");
        require(tracker.begin_request() == 0,
                "begin_request accepted while a range was still live");
        require(tracker.complete_range(token, full_completion(1000, 0)) !=
                    CompletionOutcome::HostReady,
                "failed projection published after a refused flush");
        (void)tracker.abandon_request();
        require(tracker.footprint().live_ranges == 0, "abandon left live ranges");
    }
    // reused fence rejection and stale fence across generations
    {
        const auto req3 = tracker.begin_request();
        require(req3 != 0, "request refused after abandoning the previous one");
        const TransferKey a{req3, 1, 1, 1, Projection::GateUp};
        const TransferKey b{req3, 1, 2, 1, Projection::Down};
        tracker.declare(a, 1000);
        tracker.declare(b, 1000);
        require(tracker.mark_device_submitted(a, 777), "fence attach failed");
        require(!tracker.mark_device_submitted(b, 777),
                "reused fence accepted for another projection");
        (void)tracker.abandon_request();
    }
    const auto counts = tracker.counters();
    std::printf("completion counters: dup=%llu stale=%llu failures=%llu ranges=%llu completed=%llu\n",
                static_cast<unsigned long long>(counts.duplicate_callbacks),
                static_cast<unsigned long long>(counts.stale_callbacks),
                static_cast<unsigned long long>(counts.failures),
                static_cast<unsigned long long>(counts.ranges_declared),
                static_cast<unsigned long long>(counts.ranges_completed));
    require(counts.duplicate_callbacks >= 1 && counts.failures >= 7,
            "completion counters wrong");
}

void test_empty_all_ready_and_finalize_all() {
    CompletionTracker tracker;
    int host_events = 0;
    tracker.set_callbacks([&](const ProjectionReadyEvent&) { ++host_events; });
    // Empty request: nothing declared, no callback, cancel is harmless.
    (void)tracker.begin_request();
    require(tracker.cancel_request() == 0 && tracker.take_host_ready().empty() &&
                tracker.take_device_ready().empty() && tracker.finalize_all() == 0,
            "empty request produced state or callbacks");
    const auto req = tracker.begin_request();
    const TransferKey key{req, 5, 9, 3, Projection::GateUp};
    tracker.declare(key, 4096);
    // preloaded host RAM range: host source ready, device fence+table+seal still required.
    tracker.add_range(key, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
    require(tracker.state(key).host_ready && host_events == 1,
            "preloaded range did not become host ready");
    require(!tracker.state(key).device_ready, "preloaded without fence/table device ready");
    tracker.mark_device_submitted(key, 900);
    tracker.mark_table_uploaded(key.layer, 1);
    require(tracker.state(key).device_ready == false, "device ready before fence");
    require(tracker.mark_fence_signaled(900, 10) == 0,
            "device published before the destination was sealed");
    require(tracker.seal_device_work(key), "preloaded seal refused");
    require(tracker.state(key).device_ready, "preloaded device ready missing");
    ProducerAdapter adapter(tracker, /*split_ready=*/true);
    require(adapter.split_ready() && adapter.request() == req, "producer adapter request");
    require(adapter.poll_device().size() == 1, "producer adapter device poll empty");
    ProducerAdapter fallback(tracker, /*split_ready=*/false);
    require(!fallback.split_ready() && fallback.poll_device().empty(),
            "disabled split adapter published device readiness");
    // finalize_all with an incomplete projection must not publish it.
    const TransferKey missing{req, 5, 10, 3, Projection::Down};
    tracker.declare(missing, 4096);
    const auto before = host_events;
    require(tracker.finalize_all() == 1, "incomplete projection not counted");
    require(!tracker.state(missing).host_ready && host_events == before,
            "incomplete projection published");
}

// Correction 1: bounded live state over a long server lifetime, split on and off.
void test_bounded_state_over_server_lifetime() {
    for (const bool split : {true, false}) {
        CompletionTracker tracker;
        ProducerAdapter adapter(tracker, split);
        std::size_t max_live_ranges = 0, max_retired = 0, max_fences = 0, max_projections = 0;
        std::uint64_t fence = 1;
        const int requests = 4000;
        for (int r = 0; r < requests; ++r) {
            const auto req = tracker.begin_request();
            require(req != 0, "quiesced request refused");
            for (std::uint32_t e = 0; e < 4; ++e) {
                const TransferKey key{req, 1, 2, e, e % 2 ? Projection::Down
                                                          : Projection::GateUp};
                tracker.declare(key, 3072, true, DestinationRef{DestinationKind::Slot, e, 1});
                std::vector<std::uint64_t> tokens;
                for (std::uint32_t i = 0; i < 3; ++i) {
                    tokens.push_back(tracker.add_range(key, plain_range(1024, i * 1024)));
                }
                for (const auto token : tokens) {
                    tracker.complete_range(token, full_completion(1024));
                }
                tracker.note_device_work(key, 3072, DeviceWorkKind::Payload);
                require(tracker.seal_device_work(key), "seal refused");
                if (split) {
                    const std::uint64_t f = fence++;
                    require(tracker.mark_device_submitted(key, f), "fence attach failed");
                    tracker.mark_table_uploaded(key.layer, 1);
                    tracker.mark_fence_signaled(f, 0);
                }
            }
            const auto fp = tracker.footprint();
            max_live_ranges = std::max(max_live_ranges, fp.live_ranges);
            max_retired = std::max(max_retired, fp.retired_tokens);
            max_fences = std::max(max_fences, fp.live_fences);
            max_projections = std::max(max_projections, fp.live_projections);
            (void)adapter.poll_host();
            (void)adapter.poll_device();
        }
        const auto fp = tracker.footprint();
        std::printf("bounded state (split=%d): requests=%d max_live_ranges=%zu max_projections=%zu "
                    "max_retired=%zu max_live_fences=%zu final_live_ranges=%zu\n",
                    split ? 1 : 0, requests, max_live_ranges, max_projections, max_retired,
                    max_fences, fp.live_ranges);
        require(max_live_ranges == 0, "ranges stayed live after every request drained");
        require(max_retired <= CompletionTracker::Config{}.max_retired_tokens,
                "retired token window grew past its bound");
        require(max_fences <= 4, "fence map grew with the server lifetime");
        require(max_projections <= 4, "projection map grew with the server lifetime");
        require(fp.live_ranges == 0 && fp.live_fences == 0,
                "final state retained live work");
    }
}

// Correction 1: a later flush must not silently discard a still-needed completion.
void test_no_silent_discard_on_later_flush() {
    CompletionTracker tracker;
    const auto req1 = tracker.begin_request();
    const TransferKey key{req1, 4, 1, 7, Projection::GateUp};
    tracker.declare(key, 1024);
    const auto token = tracker.add_range(key, plain_range(1024, 0));
    require(!tracker.can_begin_request(), "live range reported quiesced");
    require(tracker.begin_request() == 0, "begin_request accepted live work");
    // The producer drains instead: the completion still lands.
    require(tracker.complete_range(token, full_completion(1024)) == CompletionOutcome::HostReady,
            "drained completion lost");
    require(tracker.can_begin_request(), "drained request not quiesced");
    // Abandon path: an outstanding read is retired, not silently dropped, and its late callback
    // is rejected with the abandoned outcome.
    const auto req2 = tracker.begin_request();
    const TransferKey key2{req2, 4, 1, 8, Projection::GateUp};
    tracker.declare(key2, 1024);
    const auto token2 = tracker.add_range(key2, plain_range(1024, 0));
    const auto abandoned = tracker.abandon_request();
    require(abandoned == 1, "abandon did not retire the live range");
    require(tracker.complete_range(token2, full_completion(1024)) ==
                CompletionOutcome::Abandoned,
            "abandoned range accepted a late completion");
    require(tracker.counters().abandoned_ranges == 1, "abandon counter wrong");
}

// Correction 2: destination coverage must be tiled exactly once.
void test_destination_coverage() {
    {
        CompletionTracker tracker;
        const auto req = tracker.begin_request();
        const TransferKey key{req, 1, 2, 9, Projection::Down};
        tracker.declare(key, 2000, true, DestinationRef{DestinationKind::Slot, 3, 1});
        // Two ranges covering the same destination bytes: the byte sum matches, the coverage
        // does not.
        const auto ta = tracker.add_range(key, plain_range(1000, 0));
        const auto tb = tracker.add_range(key, plain_range(1000, 0));
        (void)tracker.complete_range(ta, full_completion(1000));
        const auto outcome = tracker.complete_range(tb, full_completion(1000));
        require(outcome != CompletionOutcome::HostReady,
                "overlapping destination ranges published");
        require(tracker.state(key).failed && !tracker.state(key).host_ready,
                "overlapping destination ranges left the projection ready");
        require(tracker.counters().coverage_violations >= 1, "overlap not counted");
    }
    {
        CompletionTracker tracker;
        const auto req = tracker.begin_request();
        const TransferKey key{req, 1, 2, 10, Projection::Down};
        // Two disjoint destination intervals; a range lands in the gap between them.
        tracker.declare(key, 2000, true, DestinationRef{DestinationKind::Slot, 3, 1},
                        {Interval{0, 1000}, Interval{2000, 1000}});
        const auto ta = tracker.add_range(key, plain_range(1000, 0));
        const auto tb = tracker.add_range(key, plain_range(1000, 1500));
        (void)tracker.complete_range(ta, full_completion(1000));
        const auto outcome = tracker.complete_range(tb, full_completion(1000));
        require(outcome != CompletionOutcome::HostReady, "range outside coverage published");
        require(tracker.state(key).failed, "range outside coverage did not fail");
    }
    {
        CompletionTracker tracker;
        const auto req = tracker.begin_request();
        const TransferKey key{req, 1, 2, 11, Projection::GateUp};
        tracker.declare(key, 2000, true, DestinationRef{DestinationKind::Slot, 3, 1});
        // Adjacent ranges that tile the coverage exactly, completed out of order.
        const auto ta = tracker.add_range(key, plain_range(1000, 0));
        const auto tb = tracker.add_range(key, plain_range(1000, 1000));
        (void)tracker.complete_range(tb, full_completion(1000));
        require(!tracker.state(key).host_ready, "hole published");
        require(tracker.complete_range(ta, full_completion(1000)) ==
                    CompletionOutcome::HostReady,
                "exact tiling did not publish");
    }
}

// Correction 2: device readiness requires sealed device work, visibility and a stable
// destination generation, including a larger-to-smaller slot reuse.
void test_device_seal_padding_and_visibility() {
    CompletionTracker tracker;
    const auto req = tracker.begin_request();
    const DestinationRef dest{DestinationKind::Slot, 9, 4};
    const TransferKey key{req, 4, 6, 21, Projection::GateUp};
    tracker.declare(key, 4096, true, dest);
    tracker.add_range(key, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
    require(tracker.state(key).host_ready, "preloaded projection not host ready");
    // The producer queues the payload copy and the zero tail of a larger earlier blob, but has
    // not sealed the destination yet.
    require(tracker.note_device_work(key, 4096, DeviceWorkKind::Payload), "payload note failed");
    require(tracker.note_device_work(key, 1024, DeviceWorkKind::Padding), "padding note failed");
    require(tracker.mark_device_submitted(key, 31), "fence attach failed");
    tracker.mark_table_uploaded(key.layer, 1);
    require(tracker.mark_fence_signaled(31, 100) == 0,
            "device readiness published before the zero tail was sealed");
    require(!tracker.state(key).device_ready, "unsealed destination published");
    require(tracker.seal_device_work(key), "seal refused");
    require(tracker.state(key).device_ready, "sealed destination did not publish");
    require(tracker.state(key).device_padding_bytes == 1024, "padding bytes lost");

    // Work queued after the seal withdraws publication instead of publishing a partial state.
    const TransferKey late{req, 4, 6, 22, Projection::Down};
    tracker.declare(late, 2048, true, dest);
    tracker.add_range(late, RangeSpec{1, 0, 0, 0, 2048, 0, 2048, false, false, true, 0});
    require(tracker.seal_device_work(late), "late seal refused");
    require(!tracker.note_device_work(late, 512, DeviceWorkKind::Padding),
            "post-seal work accepted");
    require(tracker.mark_device_submitted(late, 32), "late fence attach failed");
    tracker.mark_table_uploaded(late.layer, 1);
    require(tracker.mark_fence_signaled(32, 120) == 0,
            "post-seal work still published device readiness");
    require(tracker.state(late).unsealed_work, "unsealed work not latched");
    require(tracker.counters().unsealed_work == 1, "unsealed work not counted");

    // Lent-range visibility is a separate gate from the address table.
    const TransferKey vis{req, 4, 7, 23, Projection::GateUp};
    tracker.declare(vis, 1024, true, DestinationRef{DestinationKind::Lent, 2, 1});
    tracker.add_range(vis, RangeSpec{0, 0, 0, 0, 1024, 0, 1024, false, false, true, 0});
    require(tracker.require_range_generation(vis, 2), "range generation requirement refused");
    require(tracker.seal_device_work(vis), "visibility seal refused");
    require(tracker.mark_device_submitted(vis, 33), "visibility fence attach failed");
    tracker.mark_table_uploaded(vis.layer, 1);
    require(tracker.mark_fence_signaled(33, 140) == 0,
            "device readiness published before lent-range visibility");
    require(tracker.mark_range_visibility(vis.layer, 2) == 1,
            "lent-range visibility did not publish");

    // A larger-to-smaller slot reuse: the destination generation advances while a projection is
    // still bound to the old one.
    const DestinationRef older{DestinationKind::Slot, 12, 1};
    const TransferKey old_key{req, 1, 8, 31, Projection::GateUp};
    tracker.declare(old_key, 4096, true, older);
    tracker.add_range(old_key, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
    require(tracker.seal_device_work(old_key), "old seal refused");
    require(tracker.mark_device_submitted(old_key, 34), "old fence attach failed");
    tracker.mark_table_uploaded(old_key.layer, 1);
    require(tracker.invalidate_destination(older) == 1, "destination invalidation missed");
    require(tracker.mark_fence_signaled(34, 160) == 0,
            "invalidated destination published device readiness");
    const DestinationRef newer{DestinationKind::Slot, 12, 2};
    const TransferKey new_key{req, 2, 8, 31, Projection::GateUp};
    tracker.declare(new_key, 2048, true, newer);
    tracker.add_range(new_key, RangeSpec{0, 0, 0, 0, 2048, 0, 2048, false, false, true, 0});
    require(tracker.note_device_work(new_key, 2048, DeviceWorkKind::Payload), "payload note");
    require(tracker.note_device_work(new_key, 2048, DeviceWorkKind::Padding), "tail note");
    require(tracker.seal_device_work(new_key), "new seal refused");
    require(tracker.mark_device_submitted(new_key, 35), "new fence attach failed");
    tracker.mark_table_uploaded(new_key.layer, 1);
    require(tracker.mark_fence_signaled(35, 180) == 1,
            "re-admitted destination did not publish");
}

// Correction 3: single-owner fence table with capacity, query errors, late callbacks and
// shutdown.
void test_fence_table_ownership() {
    FenceTable table(2);
    require(table.publish(1, 0xA1) == FenceTable::Insert::Ok, "first publish refused");
    require(table.publish(1, 0xA2) == FenceTable::Insert::Duplicate, "duplicate id accepted");
    require(table.publish(2, 0xA2) == FenceTable::Insert::Ok, "second publish refused");
    require(table.publish(3, 0xA3) == FenceTable::Insert::Full, "capacity not enforced");
    std::vector<std::uint64_t> signalled, failed;
    table.poll([](std::uint64_t handle) {
        return handle == 0xA1 ? FenceTable::Query::Signalled : FenceTable::Query::Pending;
    }, signalled, failed);
    require(signalled.size() == 1 && signalled[0] == 1 && failed.empty(),
            "poll did not report the signalled fence");
    std::uint64_t handle = 0;
    require(table.retire(1, &handle) && handle == 0xA1, "retire did not return the handle");
    require(!table.retire(1), "retire accepted an unknown fence");
    table.poll([](std::uint64_t) { return FenceTable::Query::Error; }, signalled, failed);
    require(failed.size() == 1 && failed[0] == 2, "query error not reported");
    require(table.retire(2), "failed fence not retired");
    table.shutdown();
    require(table.shutdown_requested(), "shutdown not recorded");
    require(table.publish(4, 0xA4) == FenceTable::Insert::Shutdown,
            "late callback published after shutdown");
    require(table.drain().empty(), "drain returned handles after retirement");
    FenceTable live(4);
    live.publish(7, 0xB1);
    live.publish(8, 0xB2);
    require(live.drain().size() == 2, "drain did not return every handle");
    require(live.size() == 0, "drain left entries");
}

// Correction 3: a completed subset reaches the adapter while a later stripe is still pending.
void test_subset_reaches_adapter_while_later_stripe_pending() {
    CompletionTracker tracker;
    ProducerAdapter adapter(tracker, /*split_ready=*/true);
    const auto req = tracker.begin_request();
    const TransferKey first{req, 1, 3, 40, Projection::GateUp};
    const TransferKey second{req, 1, 3, 41, Projection::GateUp};
    tracker.declare(first, 1024, true, DestinationRef{DestinationKind::Slot, 1, 1});
    tracker.declare(second, 2048, true, DestinationRef{DestinationKind::Slot, 2, 1});
    const auto first_token = tracker.add_range(first, plain_range(1024, 0));
    const auto second_a = tracker.add_range(second, plain_range(1024, 0));
    const auto second_b = tracker.add_range(second, plain_range(1024, 1024));
    require(tracker.complete_range(first_token, full_completion(1024)) ==
                CompletionOutcome::HostReady,
            "first projection not host ready");
    require(tracker.seal_device_work(first), "first seal refused");
    require(tracker.mark_device_submitted(first, 51), "first fence attach failed");
    tracker.mark_table_uploaded(first.layer, 1);
    require(tracker.mark_fence_signaled(51, 10) == 1, "first projection not published");
    // The later stripe is still outstanding.
    require(tracker.footprint().live_ranges == 2, "later stripe not live");
    const auto device = adapter.poll_device();
    require(device.size() == 1 && device[0].key == first,
            "completed subset did not reach the adapter while a later stripe was pending");
    require(device[0].device_ready && device[0].fence == 51, "subset event fields wrong");
    // The pending stripe completes later and publishes on its own.
    (void)tracker.complete_range(second_a, full_completion(1024));
    require(tracker.complete_range(second_b, full_completion(1024)) ==
                CompletionOutcome::HostReady,
            "second projection not host ready");
    require(tracker.seal_device_work(second), "second seal refused");
    require(tracker.mark_device_submitted(second, 52), "second fence attach failed");
    require(tracker.mark_fence_signaled(52, 20) == 1, "second projection not published");
    require(adapter.poll_device().size() == 1, "second projection not delivered");
}


// Correction 1: the seal decision. A destination that still expects device work, or that more
// than one piece of the same flush writes, must not be sealed.
void test_device_work_expectation_gates_sealing() {
    CompletionTracker tracker;
    const auto req = tracker.begin_request();
    const TransferKey key{req, 1, 2, 60, Projection::GateUp};
    tracker.declare(key, 4096, /*table_required=*/false,
                    DestinationRef{DestinationKind::Slot, 4, 1}, {},
                    /*expected_payload_bytes=*/4096, /*expected_padding_bytes=*/1024,
                    /*single_writer=*/true);
    tracker.add_range(key, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
    require(tracker.state(key).host_ready, "preloaded projection not host ready");
    require(!tracker.device_work_complete(key), "work reported complete before any was queued");
    require(!projection_sealable(tracker, key), "projection sealable before its work was queued");
    require(!tracker.seal_device_work(key), "seal accepted a destination that still expects work");
    require(tracker.note_device_work(key, 4096, DeviceWorkKind::Payload), "payload note refused");
    require(projection_ready_for_tail_padding(tracker, key),
            "host/payload-complete projection not eligible to queue its zero tails");
    require(!projection_sealable(tracker, key), "sealable with the zero tail still outstanding");
    require(!tracker.seal_device_work(key), "seal accepted a missing zero tail");
    require(tracker.note_device_work(key, 1024, DeviceWorkKind::Padding), "padding note refused");
    require(tracker.device_work_complete(key), "work not complete after every byte was queued");
    require(projection_sealable(tracker, key), "projection not sealable when genuinely complete");
    require(tracker.seal_device_work(key), "seal refused a complete destination");
    require(!tracker.seal_device_work(key), "seal accepted twice");

    // Shared early-seal helper: queues declared zero tails once, rechecks projection_sealable,
    // seals, and records fence; repeated call and final drain do not duplicate tails.
    {
        const TransferKey zkey{req, 1, 2, 62, Projection::GateUp};
        tracker.declare(zkey, 4096, /*table_required=*/false,
                        DestinationRef{DestinationKind::Slot, 6, 1}, {}, 4096, 1024,
                        /*single_writer=*/true);
        tracker.add_range(zkey, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(zkey, 4096, DeviceWorkKind::Payload), "zkey payload");
        std::vector<std::uint8_t> tail(1024, 0x5A);
        ZeroTailMap kz;
        kz[zkey].push_back(ZeroTailRange{tail.data(), 512});
        kz[zkey].push_back(ZeroTailRange{tail.data() + 512, 512});
        std::size_t zero_calls = 0, fence_calls = 0, unsealed_hits = 0;
        const auto first = try_early_seal_projection(
            tracker, kz, zkey, /*early_seal_enabled=*/true,
            [&](void* dst, std::uint64_t n) {
                ++zero_calls;
                std::memset(dst, 0, static_cast<std::size_t>(n));
            },
            [&](const TransferKey& k) {
                ++fence_calls;
                return tracker.mark_device_submitted(k, 901);
            },
            [&]() { ++unsealed_hits; });
        require(first == EarlySealOutcome::SealedAndFenced, "shared helper failed zero-tail seal");
        require(zero_calls == 2 && fence_calls == 1 && unsealed_hits == 0,
                "shared helper emitted wrong tail/fence counts");
        for (const auto b : tail) { require(b == 0, "tail bytes not cleared"); }
        // Repeated attempt and tail drain must both be no-ops.
        const auto second = try_early_seal_projection(
            tracker, kz, zkey, true, [&](void*, std::uint64_t) { ++zero_calls; },
            [&](const TransferKey&) { ++fence_calls; return true; },
            [&]() { ++unsealed_hits; });
        require(second == EarlySealOutcome::NotEligible, "already-sealed projection re-sealed");
        require(queue_projection_zero_tails(
                    tracker, kz, zkey, [&](void*, std::uint64_t) { ++zero_calls; },
                    [&]() { ++unsealed_hits; }) == 0,
                "final drain emitted duplicate tail");
        require(zero_calls == 2 && fence_calls == 1 && unsealed_hits == 0,
                "repeated calls mutated tail/fence/unsealed state");
    }

    // Fence failure (e.g., event cap / CUDA error) returns SealedNoFence instead of SealedAndFenced.
    {
        const TransferKey fkey{req, 1, 2, 63, Projection::GateUp};
        tracker.declare(fkey, 4096, /*table_required=*/false,
                        DestinationRef{DestinationKind::Slot, 7, 1}, {}, 4096, 512,
                        /*single_writer=*/true);
        tracker.add_range(fkey, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(fkey, 4096, DeviceWorkKind::Payload), "fkey payload");
        ZeroTailMap kz;
        kz[fkey].push_back(ZeroTailRange{nullptr, 512});
        const auto out = try_early_seal_projection(
            tracker, kz, fkey, true, [](void*, std::uint64_t) {},
            [](const TransferKey&) { return false; }, []() {});
        require(out == EarlySealOutcome::SealedNoFence,
                "fence refusal did not report SealedNoFence");
        require(tracker.state(fkey).sealed && !tracker.state(fkey).device_submitted,
                "SealedNoFence state mismatch");
    }

    // A destination written by more than one piece of the same flush is never sealed early.
    const TransferKey shared{req, 1, 2, 61, Projection::GateUp};
    tracker.declare(shared, 4096, /*table_required=*/false,
                    DestinationRef{DestinationKind::Slot, 5, 1}, {}, 4096, 0,
                    /*single_writer=*/false);
    tracker.add_range(shared, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
    require(tracker.note_device_work(shared, 4096, DeviceWorkKind::Payload), "payload note");
    require(tracker.device_work_complete(shared), "work complete");
    require(!projection_ready_for_tail_padding(tracker, shared),
            "multi-writer destination was offered for early tail padding");
    require(!projection_sealable(tracker, shared),
            "a multi-writer destination was offered for an early seal");
    // The producer still seals it at the end of the flush, when every writer has been queued.
    require(tracker.seal_device_work(shared), "tail seal refused for a multi-writer destination");
}

// Correction 3: the prefetch-pin rollback must take the pin lock exactly once. The previous shape
// released a pin inside a lock scope and then called a lock-taking release helper, which
// self-deadlocks on a non-recursive mutex.
struct ProbeMutex {
    int acquisitions = 0;
    bool held = false;
    bool reentered = false;
    void lock() {
        if (held) { reentered = true; return; }
        held = true;
        ++acquisitions;
    }
    void unlock() { held = false; }
};

struct ProbePinTable {
    ProbeMutex mu;
    std::vector<std::uint32_t> counts;
    explicit ProbePinTable(std::size_t slots) : counts(slots, 0) {}
    ProbeMutex& mutex() { return mu; }
    std::uint32_t& count(std::int16_t slot) { return counts.at(std::size_t(slot)); }
};

void test_pin_rollback_takes_the_lock_once() {
    ProbePinTable table(4);
    table.counts[1] = 2; // the expert took a serve pin and a deferred-admission pin
    table.counts[2] = 1; // another expert's pin must survive the rollback
    std::vector<std::int16_t> pins{2, 1};
    rollback_pin_registration(table, pins, 1, /*references=*/2);
    require(table.mu.acquisitions == 1, "the rollback took the pin lock more than once");
    require(!table.mu.reentered, "the rollback re-entered the pin lock");
    require(table.counts[1] == 0, "the rolled-back references were not released");
    require(table.counts[2] == 1, "another expert's reference was released by the rollback");
    require(pins.size() == 1 && pins[0] == 2, "the rollback removed the wrong registration");

    // The defective shape: release inside a held lock through a lock-taking helper.
    ProbePinTable legacy(4);
    legacy.counts[1] = 1;
    std::vector<std::int16_t> legacy_pins{1};
    {
        std::lock_guard held(legacy.mu);
        release_pin_registrations(legacy, legacy_pins); // takes the lock again
    }
    require(legacy.mu.reentered, "the fixture did not detect the recursive-lock shape");
}

// Correction 4: a join is only useful when demand really consumed and validated prefetched bytes.
void test_join_accounting_is_honest() {
    TransportAccounting acct;
    // A prefetch that completed physically but that no demand projection ever used.
    acct.record_prefetch_join(4096, /*arrived_before_use=*/true, false);
    acct.record_prefetch_unused(4096);
    // A join that demand consumed and validated.
    acct.record_prefetch_join(2048, false, /*joined_inflight=*/true);
    acct.record_prefetch_consumed(2048, false, true);
    // A join that fell back to a cold read: the projection completes, but not from prefetch.
    acct.record_prefetch_join(1024, true, false);
    acct.record_prefetch_join_failed(1024);
    const auto snap = acct.snapshot();
    require(snap.prefetch.join_candidate_bytes == 4096 + 2048 + 1024, "join candidates wrong");
    require(snap.prefetch.consumed_bytes == 2048, "consumed bytes wrong");
    require(snap.prefetch.join_failed_bytes == 1024, "failed joins wrong");
    require(snap.prefetch.unused_bytes == 4096, "unused prefetch bytes wrong");
    require(snap.prefetch.consumed_bytes <= snap.prefetch.join_candidate_bytes,
            "more bytes consumed than joined");
    require(check_conservation(snap).ok, "conservation failed for join accounting");
}

void test_slot_lifetimes() {
    SlotLifetimeTable table;
    table.add_slot(4);
    auto tr = table.acquire_transfer(4, 1);
    auto rd = table.acquire_reader(4, 1);
    require(tr.valid && rd.valid, "slot refs not acquired");
    require(!table.reclaimable(4), "slot reclaimable while refs held");
    require(!table.retire(4), "slot retired while refs held");
    require(!table.advance_generation(4), "generation advanced while refs held");
    require(table.release(tr), "transfer release failed");
    require(!table.reclaimable(4), "slot reclaimable with reader held");
    require(table.release(rd), "reader release failed");
    require(table.reclaimable(4), "slot not reclaimable after last release");
    require(table.advance_generation(4), "generation did not advance after release");
    auto old = table.acquire_transfer(4, 1);
    require(!old.valid, "stale generation acquired");
    require(table.retire(4), "retire after generation advance failed");
}

void test_bounded_stage_ring() {
    BoundedStageRing ring(BoundedStageRing::Config{4, 32ULL << 20, 2});
    require(ring.total_bytes() == 128ULL << 20, "stage ring total changed");
    std::vector<int> parts;
    for (int i = 0; i < 4; ++i) {
        const int p = ring.acquire_for_fill();
        require(p >= 0, "stage ring refused a free part");
        ring.note_filled(p, 32ULL << 20);
        parts.push_back(p);
    }
    require(ring.acquire_for_fill() == -1, "stage ring exceeded pinned budget");
    const auto b0 = ring.start_read(parts[0]);
    const auto b1 = ring.start_read(parts[1]);
    require(b0 != 0 && b1 != 0, "stage ring did not start two reads");
    require(ring.start_read(parts[2]) == 0, "stage ring exceeded read bound");
    require(!ring.retire_copy(parts[0]), "part recycled before its read landed");
    require(ring.land_read(b0, 10), "oldest read did not land");
    require(ring.start_read(parts[2]) != 0, "free read slot not reused");
    require(ring.retire_copy(parts[0]), "copy retirement failed");
    const int reused = ring.acquire_for_fill();
    require(reused >= 0, "recycled part not available");
    ring.note_filled(reused, 1024);
    require(ring.land_read(b1, 20), "second read did not land");
    require(ring.retire_copy(parts[1]), "second copy retirement failed");
}

void test_prefetch_gate() {
    PrefetchGate gate(PrefetchGateConfig{4096, 1000, 2});
    const std::uint64_t t0 = 10'000;
    gate.begin_demand();
    require(gate.evaluate(1, 1, 1024, t0, t0 + 10) == PrefetchVerdict::DemandBusy,
            "prefetch issued during demand");
    gate.end_demand();
    require(gate.evaluate(1, 1, 1024, t0, t0 + 10) == PrefetchVerdict::Issue,
            "prefetch refused after demand");
    require(gate.evaluate(1, 1, 1024, t0, t0 + 20) == PrefetchVerdict::AlreadyPending,
            "duplicate prefetch pending accepted");
    require(gate.evaluate(2, 1, 4096, t0, t0 + 20) == PrefetchVerdict::BudgetFull,
            "prefetch exceeded byte budget");
    require(gate.evaluate(3, 1, 2048, t0, t0 + 10) == PrefetchVerdict::Issue,
            "second item under budget refused");
    require(gate.evaluate(4, 1, 1, t0, t0 + 10) == PrefetchVerdict::BudgetFull,
            "prefetch exceeded item bound");
    require(gate.evaluate(5, 1, 64, t0, t0 + 5000) == PrefetchVerdict::BudgetFull ||
                gate.evaluate(5, 1, 64, t0, t0 + 5000) == PrefetchVerdict::Expired,
            "unexpected expired verdict");
    gate.cancel_before_generation(2);
    require(gate.evaluate(6, 2, 64, t0, t0 + 10) == PrefetchVerdict::CancelledGeneration,
            "cancelled generation issued");
    gate.finish(1, 1024, false, false, true, t0 + 25);
    gate.finish(3, 2048, false, true, false, t0 + 30);
    const auto s = gate.stats();
    require(s.issued == 2 && s.used == 1 && s.cancelled == 1 && s.inflight_bytes == 0,
            "prefetch gate stats wrong");
}

// Correction 6: attribution at the queue boundary, exact vs padded covers, tails, cancellation
// before/after issue, conservation and interval deltas.
void test_accounting() {
    TransportAccounting acct;
    const std::vector<LogicalRead> reads{
        {0, 0, 1000, Projection::GateUp, 0, 0},
        {0, 4096, 2048, Projection::Down, 0, 0}};
    ColdReadPlanConfig cfg;
    cfg.artifact_files = 2;
    cfg.max_subchunk = 4096;
    const auto plan = plan_cold_reads(reads, cfg);
    require(plan.size() >= 2, "accounting plan too small");
    std::vector<TransportAccounting::ReadTicket> tickets;
    for (const auto& p : plan) {
        const auto t = acct.begin_read(TrafficClass::Demand, p, 100);
        acct.submit_read(t, 105);
        acct.accept_read(t, 110);
        tickets.push_back(t);
    }
    require(acct.pending_reads() == tickets.size(), "pending reads wrong");
    for (std::size_t i = 0; i < tickets.size(); ++i) {
        const auto& p = plan[i];
        TransportAccounting::ReadResult r;
        r.bytes_returned = p.bytes;
        r.cover_returned = p.cover_bytes;
        r.bytes_validated = p.bytes;
        r.cover_validated = p.cover_bytes;
        r.retried = (i == 0);
        r.exact_cover = (p.cover_bytes == p.bytes);
        r.completed_ns = 150;
        acct.complete_read(tickets[i], r);
    }
    acct.record_copy(CopyDirection::H2D, 3048, TrafficClass::Demand, 160);
    acct.record_copy(CopyDirection::D2H, 1024, TrafficClass::Background, 165);
    acct.record_copy(CopyDirection::D2D, 2048, TrafficClass::Background, 170);
    // Prefetch physical bytes counted once; a join is only a candidate until consumed.
    const auto pf_plan = plan_cold_reads(
        std::vector<LogicalRead>{{1, 0, 8192, Projection::GateUp, 0, 0}}, cfg);
    const auto pt = acct.begin_read(TrafficClass::Prefetch, pf_plan[0], 200);
    acct.submit_read(pt, 205);
    acct.accept_read(pt, 210);
    acct.record_prefetch_issued_bytes(pf_plan[0].bytes);
    TransportAccounting::ReadResult pf_result;
    pf_result.bytes_returned = pf_plan[0].bytes;
    pf_result.cover_returned = pf_plan[0].cover_bytes;
    pf_result.bytes_validated = pf_plan[0].bytes;
    pf_result.cover_validated = pf_plan[0].cover_bytes;
    pf_result.completed_ns = 240;
    acct.complete_read(pt, pf_result);
    acct.record_prefetch_completed(pf_plan[0].bytes, TrafficClass::Prefetch);
    acct.record_prefetch_join(pf_plan[0].bytes, /*arrived_before_use=*/true, false);
    acct.record_prefetch_join_failed(512);
    acct.record_prefetch_consumed(pf_plan[0].bytes, /*arrived_before_use=*/true, false);
    acct.record_prefetch_duplicate_use(pf_plan[0].bytes);
    acct.record_prefetch_unused(256);
    acct.record_prefetch_cancelled(128);
    acct.record_prefetch_failed(64);
    acct.record_copy(CopyDirection::H2D, 8192, TrafficClass::Prefetch, 250);

    const auto baseline = acct.snapshot();
    auto snap = acct.snapshot();
    require(snap.demand_reads.requested_bytes == 3048 &&
                snap.demand_reads.submitted_bytes == 3048 &&
                snap.demand_reads.accepted_bytes == 3048 &&
                snap.demand_reads.accepted_cover_bytes > 3048 &&
                snap.demand_reads.validated_bytes == 3048,
            "demand read accounting mismatch");
    require(snap.demand_reads.retried_bytes == plan[0].bytes &&
                snap.demand_reads.reads_retried == 1,
            "retry accounting mismatch");
    require(snap.copies.demand_h2d_bytes == 3048, "copy H2D mismatch");
    require(snap.copies.background_d2h_bytes == 1024 &&
                snap.copies.background_d2d_bytes == 2048,
            "copy D2H/D2D mismatch");
    require(snap.prefetch_reads.requested_bytes == pf_plan[0].bytes &&
                snap.prefetch_reads.accepted_bytes == pf_plan[0].bytes &&
                snap.prefetch_reads.validated_bytes == pf_plan[0].bytes,
            "prefetch physical bytes counted wrong");
    require(snap.prefetch.join_candidate_bytes == pf_plan[0].bytes &&
                snap.prefetch.consumed_bytes == pf_plan[0].bytes &&
                snap.prefetch.join_failed_bytes == 512 &&
                snap.prefetch.duplicate_bytes == pf_plan[0].bytes,
            "prefetch join/consume accounting mismatch");
    require(snap.prefetch.unused_bytes == 256 && snap.prefetch.cancelled_bytes == 128 &&
                snap.prefetch.failed_bytes == 64,
            "prefetch terminal accounting mismatch");
    std::printf("accounting times: first=%llu last=%llu span=%llu queue=%llu service=%llu\n",
                static_cast<unsigned long long>(snap.first_event_ns),
                static_cast<unsigned long long>(snap.last_event_ns),
                static_cast<unsigned long long>(snap.observed_span_ns),
                static_cast<unsigned long long>(snap.queue_time_sum_ns),
                static_cast<unsigned long long>(snap.service_time_sum_ns));
    require(snap.observed_span_ns == 250 - 100 && snap.queue_time_sum_ns > 0 &&
                snap.service_time_sum_ns > 0,
            "time accounting must expose span and separate sums");
    require(snap.copies.prefetch_h2d_bytes == 8192, "prefetch H2D mismatch");
    require(!snap.by_drive.empty() && snap.by_drive[0].requested_bytes > 0,
            "per-drive accounting empty");

    // A read cancelled before the queue accepted it must never count as issued.
    const auto unsubmitted = acct.begin_read(TrafficClass::Demand, plan[0], 300);
    const auto never_accepted = acct.begin_read(TrafficClass::Demand, plan[1], 310);
    acct.submit_read(never_accepted, 315);
    const auto accepted = acct.begin_read(TrafficClass::Demand, plan[0], 320);
    acct.submit_read(accepted, 325);
    acct.accept_read(accepted, 330);
    acct.complete_read(unsubmitted, 0, 0, false, /*cancelled=*/true, false, 340);
    acct.complete_read(never_accepted, 0, 0, false, /*cancelled=*/true, false, 345);
    acct.complete_read(accepted, 0, 0, false, /*cancelled=*/true, false, 350);
    const auto open = acct.begin_read(TrafficClass::Prefetch, plan[0], 360);
    acct.submit_read(open, 365);
    acct.accept_read(open, 370);
    require(acct.pending_reads() == 1, "open read lost");
    snap = acct.snapshot();
    require(snap.demand_reads.cancelled_before_issue_bytes ==
                plan[0].bytes + plan[1].bytes,
            "cancelled-before-issue accounting mismatch");
    require(snap.demand_reads.cancelled_after_issue_bytes == plan[0].bytes,
            "cancelled-after-issue accounting mismatch");
    require(snap.prefetch_reads.outstanding_bytes == plan[0].bytes,
            "outstanding bytes not exposed");
    const auto conservation = check_conservation(snap);
    for (const auto& v : conservation.violations) { std::printf("  conservation: %s\n", v.c_str()); }
    require(conservation.ok, "conservation identities failed");
    acct.discard_unfinished();
    require(acct.pending_reads() == 0, "discard left pending read");
    snap = acct.snapshot();
    require(snap.prefetch_reads.cancelled_after_issue_bytes >= plan[0].bytes,
            "discard did not account the accepted read");
    require(check_conservation(snap).ok, "conservation failed after discard");

    // Interval accounting: the delta of two snapshots of the same epoch.
    AccountingDelta delta;
    require(acct.delta_since(baseline, delta), "delta refused for the same epoch");
    require(delta.delta.demand_reads.validated_bytes == 0,
            "delta of an unchanged interval is not zero");
    const auto t = acct.begin_read(TrafficClass::Demand, plan[0], 400);
    acct.submit_read(t, 405);
    acct.accept_read(t, 410);
    TransportAccounting::ReadResult later;
    later.bytes_returned = plan[0].bytes;
    later.cover_returned = plan[0].cover_bytes;
    later.bytes_validated = plan[0].bytes;
    later.cover_validated = plan[0].cover_bytes;
    later.tail_short = true;
    later.completed_ns = 420;
    acct.complete_read(t, later);
    const auto after = acct.snapshot();
    require(acct.delta_since(baseline, delta), "delta refused");
    require(delta.delta.demand_reads.validated_bytes == plan[0].bytes &&
                delta.delta.demand_reads.tail_short_reads == 1,
            "interval delta wrong");
    require(after.demand_reads.validated_bytes ==
                baseline.demand_reads.validated_bytes + plan[0].bytes,
            "cumulative snapshot is not the sum of its intervals");
    // A reset invalidates earlier baselines instead of silently mixing epochs.
    acct.reset();
    require(!acct.delta_since(baseline, delta), "delta accepted across a reset");
    require(acct.snapshot().demand_reads.requested_bytes == 0, "reset left counters");
    // A deliberately broken snapshot must be reported.
    auto broken = acct.snapshot();
    broken.demand_reads.validated_bytes = broken.demand_reads.returned_bytes + 1;
    require(!check_conservation(broken).ok, "broken conservation accepted");
}

// Small deterministic replay model: two drives with independent bandwidth, requests
// submitted in FileReadQueue order (priority, file, offset). This compares ordering, not
// real hardware throughput; all numbers are derived from the synthetic sizes/rates.
struct ReplayResult {
    double first_gate_up_ready_ms = 0;
    double all_gate_up_ready_ms = 0;
    double first_expert_whole_ready_ms = 0;
    double last_down_finish_ms = 0;
    double elapsed_ms = 0;
};

ReplayResult replay_schedule(const std::vector<LogicalRead>& reads, const ColdReadPlanConfig& cfg,
                             double primary_gbs, double mirror_gbs, std::uint32_t ring_depth) {
    auto plan = plan_cold_reads(reads, cfg);
    std::stable_sort(plan.begin(), plan.end(), [](const PhysicalRead& a, const PhysicalRead& b) {
        if (a.schedule_rank != b.schedule_rank) { return a.schedule_rank < b.schedule_rank; }
        if (a.file != b.file) { return a.file < b.file; }
        return a.offset < b.offset;
    });
    // Per-drive serial bandwidth model with sub-chunk overlap approximated by total payload
    // / bandwidth; IO depth is bounded by ring_depth in the producer, represented here by
    // only allowing the first `ring_depth` submitted requests to be in flight.
    double drive_free[2] = {0, 0};
    std::vector<double> finish(plan.size(), 0);
    std::vector<double> slots(ring_depth, 0);
    double next_submit = 0;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& p = plan[i];
        auto it = std::min_element(slots.begin(), slots.end());
        const double submit = std::max(*it, next_submit);
        const double bw = p.drive == 0 ? primary_gbs : mirror_gbs;
        const double start = std::max(drive_free[p.drive], submit);
        const double ms = 1e3 * double(p.cover_bytes) / (bw * 1e9);
        const double done = start + ms;
        drive_free[p.drive] = done;
        finish[i] = done;
        *it = done;
        next_submit = 0;
    }
    ReplayResult r;
    std::vector<double> gu_last(reads.size(), 0), dn_last(reads.size(), 0);
    std::vector<int> gu_idx(reads.size(), -1), dn_idx(reads.size(), -1);
    for (std::size_t i = 0; i < reads.size(); ++i) {
        if (reads[i].projection == Projection::GateUp) { gu_idx[reads[i].order] = int(i); }
        if (reads[i].projection == Projection::Down) { dn_idx[reads[i].order] = int(i); }
    }
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& p = plan[i];
        if (p.projection == Projection::GateUp) {
            gu_last[p.order] = std::max(gu_last[p.order], finish[i]);
        } else if (p.projection == Projection::Down) {
            dn_last[p.order] = std::max(dn_last[p.order], finish[i]);
        }
        r.elapsed_ms = std::max(r.elapsed_ms, finish[i]);
    }
    r.first_gate_up_ready_ms = 1e100;
    r.first_expert_whole_ready_ms = 1e100;
    r.last_down_finish_ms = 0;
    for (std::size_t e = 0; e < reads.size(); ++e) {
        if (gu_idx[e] >= 0 && gu_last[e] > 0) {
            r.first_gate_up_ready_ms = std::min(r.first_gate_up_ready_ms, gu_last[e]);
            r.all_gate_up_ready_ms = std::max(r.all_gate_up_ready_ms, gu_last[e]);
        }
        if (gu_idx[e] >= 0 && dn_idx[e] >= 0) {
            r.first_expert_whole_ready_ms =
                std::min(r.first_expert_whole_ready_ms, std::max(gu_last[e], dn_last[e]));
        }
        r.last_down_finish_ms = std::max(r.last_down_finish_ms, dn_last[e]);
    }
    return r;
}

std::vector<LogicalRead> mixed_decode_reads() {
    std::vector<LogicalRead> reads;
    // Synthetic mixed Q4_K/Q6_K expert blobs: gate_up 2,654,208 B, Q4 down 1,327,104 B,
    // Q6 down 1,934,592 B (order-of-magnitude Hy4 sizes; ranges are synthetic).
    const std::uint64_t q4_gu = 2'654'208;
    const std::uint64_t q4_dn = 1'327'104;
    const std::uint64_t q6_dn = 1'934'592;
    std::uint64_t off = 0;
    for (std::uint32_t e = 0; e < 16; ++e) {
        const std::uint64_t gu = q4_gu + (e % 4) * 4096;
        const std::uint64_t dn = (e % 3 == 0) ? q6_dn : q4_dn;
        reads.push_back({0, off, gu, Projection::GateUp, e, 0});
        off += gu + 8192;
        reads.push_back({0, off, dn, Projection::Down, e, 0});
        off += dn + 8192;
    }
    return reads;
}

void test_schedule_replay() {
    const auto reads = mixed_decode_reads();
    ColdReadPlanConfig full;
    full.artifact_files = 1; // mirror copy on the second drive
    full.direct = true;
    full.gate_up_first = false;
    ColdReadPlanConfig gu = full;
    gu.gate_up_first = true;
    gu.max_gate_up_lead = 0;
    ColdReadPlanConfig lead = full;
    lead.gate_up_first = true;
    lead.max_gate_up_lead = 6;
    const auto r_full = replay_schedule(reads, full, 6.3, 3.7, 128);
    const auto r_gu = replay_schedule(reads, gu, 6.3, 3.7, 128);
    const auto r_lead = replay_schedule(reads, lead, 6.3, 3.7, 128);
    std::printf(
        "schedule replay (synthetic Q4/Q6, SN850=6.3 GB/s, BG6=3.7 GB/s):\n"
        "  full-expert order: first_gate_up=%.2f ms all_gate_up=%.2f first_whole=%.2f "
        "last_down=%.2f elapsed=%.2f\n"
        "  gate_up-first    : first_gate_up=%.2f ms all_gate_up=%.2f first_whole=%.2f "
        "last_down=%.2f elapsed=%.2f\n"
        "  gate_up lead=6   : first_gate_up=%.2f ms all_gate_up=%.2f first_whole=%.2f "
        "last_down=%.2f elapsed=%.2f\n",
        r_full.first_gate_up_ready_ms, r_full.all_gate_up_ready_ms,
        r_full.first_expert_whole_ready_ms, r_full.last_down_finish_ms, r_full.elapsed_ms,
        r_gu.first_gate_up_ready_ms, r_gu.all_gate_up_ready_ms,
        r_gu.first_expert_whole_ready_ms, r_gu.last_down_finish_ms, r_gu.elapsed_ms,
        r_lead.first_gate_up_ready_ms, r_lead.all_gate_up_ready_ms,
        r_lead.first_expert_whole_ready_ms, r_lead.last_down_finish_ms, r_lead.elapsed_ms);
    require(r_gu.first_gate_up_ready_ms <= r_full.first_gate_up_ready_ms,
            "gate_up-first delayed first gate_up readiness");
    require(r_gu.last_down_finish_ms <= r_full.elapsed_ms * 1.05 + 0.5,
            "gate_up-first starved down tail");
    require(std::abs(r_gu.elapsed_ms - r_full.elapsed_ms) < 0.5,
            "ordering should not change total synthetic payload work");
    require(r_lead.first_gate_up_ready_ms <= r_full.first_gate_up_ready_ms + 1.0,
            "lead quota damaged first gate_up readiness");
}

} // namespace

int main() {
    try {
        test_projection_layout();
        test_planner_weighted_stripes_and_alignment();
        test_planner_gate_up_first_starvation_and_coalescing();
        test_completion_tracker_adversarial();
        test_empty_all_ready_and_finalize_all();
        test_bounded_state_over_server_lifetime();
        test_no_silent_discard_on_later_flush();
        test_destination_coverage();
        test_device_seal_padding_and_visibility();
        test_fence_table_ownership();
        test_subset_reaches_adapter_while_later_stripe_pending();
        test_device_work_expectation_gates_sealing();
        test_pin_rollback_takes_the_lock_once();
        test_join_accounting_is_honest();
        test_slot_lifetimes();
        test_bounded_stage_ring();
        test_prefetch_gate();
        test_accounting();
        test_schedule_replay();
        std::cout << "expert_transport PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
