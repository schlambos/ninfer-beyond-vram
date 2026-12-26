// T4 (Hy4.1 M5) offline transport fixtures: projection planning, bounded staging,
// adversarial completion order, slot lifetimes, prefetch demand gating, physical traffic
// accounting and a mixed Q4_K/Q6_K schedule replay. Pure CPU, no CUDA, no model files.

#include "core/expert_transport.h"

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
    const TransferKey gu{req, 7, 3, 42, Projection::GateUp};
    const TransferKey dn{req, 7, 3, 42, Projection::Down};
    tracker.declare(gu, 2000);
    tracker.declare(dn, 1000);
    std::vector<std::uint64_t> gu_tok, dn_tok;
    for (int i = 0; i < 2; ++i) {
        gu_tok.push_back(tracker.add_range(
            gu, RangeSpec{0, 0, 0, std::uint64_t(i) * 4096, 1000, std::uint64_t(i) * 4096,
                          4096, true, true, false, std::uint64_t(i) * 1000}));
    }
    dn_tok.push_back(tracker.add_range(
        dn, RangeSpec{1, 0, 1, 4096, 1000, 4096, 4096, true, true, false, 0}));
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
    require(host_events.size() == 1 && device_events.size() == 1,
            "host/device ready callback count after late stripe");
    require(tracker.state(gu).host_ready && tracker.state(gu).device_ready &&
                tracker.state(gu).host_published && tracker.state(gu).device_published,
            "gate_up device readiness missing after fence+table+ranges");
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
    require(tracker.state(dn).device_ready && device_events.size() == 2,
            "down device ready after fence+table");

    // Empty/all-ready request: begin_request invalidates old tokens.
    const auto req2 = tracker.begin_request();
    require(tracker.complete_range(dn_tok[0], RangeCompletion{1000, 4096, 0, false, 0}) ==
                CompletionOutcome::Stale,
            "stale request token accepted");
    const TransferKey all{req2, 0, 0, 1, Projection::Whole};
    tracker.declare(all, 500, /*table_required=*/false);
    const auto all_tok = tracker.add_range(
        all, RangeSpec{0, 0, 0, 0, 500, 0, 500, false, false, false, 0});
    require(tracker.complete_range(all_tok, RangeCompletion{500, 500, 0, false, 300}) ==
                CompletionOutcome::HostReady,
            "all-ready host readiness");
    // cancelled projection suppresses publication and accepts no later callback.
    const TransferKey cancel{req2, 0, 1, 1, Projection::GateUp};
    tracker.declare(cancel, 1000);
    const auto cancel_tok = tracker.add_range(
        cancel, RangeSpec{0, 0, 0, 0, 1000, 0, 1000, false, false, false, 0});
    require(tracker.cancel_projection(cancel), "cancel failed");
    require(tracker.complete_range(cancel_tok, RangeCompletion{1000, 1000, 0, false, 0}) ==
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
        require(got == expected, std::string("outcome mismatch: ") + name);
        const auto st = tracker.state(key);
        require(st.failed && !st.host_ready && !st.device_ready,
                std::string("failed projection published: ") + name);
        // rejection is latched: even a good duplicate cannot publish
        require(tracker.complete_range(token, RangeCompletion{1000, 4096, 0, false, 0}) !=
                    CompletionOutcome::HostReady,
                std::string("failed projection resurrected: ") + name);
    };
    const RangeSpec aligned{0, 0, 0, 0, 1000, 0, 4096, true, true, false, 0};
    const RangeSpec aligned_full{0, 0, 0, 0, 4096, 0, 4096, true, true, false, 0};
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
    RangeSpec misaligned{0, 0, 0, 0, 1000, 4097, 8192, true, true, false, 0};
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
        (void)token;
    }
    // reused fence rejection and stale fence across generations
    {
        const auto req3 = tracker.begin_request();
        const TransferKey a{req3, 1, 1, 1, Projection::GateUp};
        const TransferKey b{req3, 1, 2, 1, Projection::Down};
        tracker.declare(a, 1000);
        tracker.declare(b, 1000);
        require(tracker.mark_device_submitted(a, 777), "fence attach failed");
        require(!tracker.mark_device_submitted(b, 777),
                "reused fence accepted for another projection");
    }
    const auto counts = tracker.counters();
    std::printf("completion counters: dup=%llu stale=%llu failures=%llu ranges=%llu completed=%llu\n",
                static_cast<unsigned long long>(counts.duplicate_callbacks),
                static_cast<unsigned long long>(counts.stale_callbacks),
                static_cast<unsigned long long>(counts.failures),
                static_cast<unsigned long long>(counts.ranges_declared),
                static_cast<unsigned long long>(counts.ranges_completed));
    require(counts.duplicate_callbacks >= 1 && counts.stale_callbacks >= 1 &&
                counts.failures >= 7,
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
    // preloaded host RAM range: host source ready, device fence+table still required.
    tracker.add_range(key, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
    require(tracker.state(key).host_ready && host_events == 1,
            "preloaded range did not become host ready");
    require(!tracker.state(key).device_ready, "preloaded without fence/table device ready");
    tracker.mark_device_submitted(key, 900);
    tracker.mark_table_uploaded(key.layer, 1);
    require(tracker.state(key).device_ready == false, "device ready before fence");
    require(tracker.mark_fence_signaled(900, 10) == 1, "fence did not publish preloaded");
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
        acct.issue_read(t, 110);
        tickets.push_back(t);
    }
    require(acct.pending_reads() == tickets.size(), "pending reads wrong");
    for (std::size_t i = 0; i < tickets.size(); ++i) {
        const auto& p = plan[i];
        acct.complete_read(tickets[i], p.bytes, p.cover_bytes, false, false, i == 0, 150);
    }
    acct.record_copy(CopyDirection::H2D, 3048, TrafficClass::Demand, 160);
    acct.record_copy(CopyDirection::D2H, 1024, TrafficClass::Background, 165);
    acct.record_copy(CopyDirection::D2D, 2048, TrafficClass::Background, 170);
    // Prefetch physical bytes counted once; demand reuse attributes outcome only.
    const auto pf_plan = plan_cold_reads(
        std::vector<LogicalRead>{{1, 0, 8192, Projection::GateUp, 0, 0}}, cfg);
    const auto pt = acct.begin_read(TrafficClass::Prefetch, pf_plan[0], 200);
    acct.issue_read(pt, 210);
    acct.record_prefetch_issued_bytes(pf_plan[0].bytes);
    acct.complete_read(pt, pf_plan[0].bytes, pf_plan[0].cover_bytes, false, false, false, 240);
    acct.record_prefetch_completed(pf_plan[0].bytes, TrafficClass::Prefetch);
    acct.record_prefetch_served_demand(pf_plan[0].bytes, true, false);
    acct.record_prefetch_served_demand(pf_plan[0].bytes, true, false, /*duplicate_use=*/true);
    acct.record_prefetch_served_demand(512, false, true);
    acct.record_prefetch_unused(256);
    acct.record_prefetch_cancelled(128);
    acct.record_prefetch_failed(64);
    acct.record_copy(CopyDirection::H2D, 8192, TrafficClass::Prefetch, 250);
    auto snap = acct.snapshot();
    require(snap.demand_reads.requested_bytes == 3048 &&
                snap.demand_reads.issued_bytes == 3048 &&
                snap.demand_reads.issued_cover_bytes > 3048 &&
                snap.demand_reads.completed_bytes == 3048,
            "demand read accounting mismatch");
    require(snap.demand_reads.retried_bytes == plan[0].bytes &&
                snap.demand_reads.reads_retried == 1,
            "retry accounting mismatch");
    require(snap.copies.demand_h2d_bytes == 3048, "copy H2D mismatch");
    require(snap.copies.background_d2h_bytes == 1024 &&
                snap.copies.background_d2d_bytes == 2048,
            "copy D2H/D2D mismatch");
    require(snap.prefetch_reads.requested_bytes == pf_plan[0].bytes &&
                snap.prefetch_reads.issued_bytes == pf_plan[0].bytes &&
                snap.prefetch_reads.completed_bytes == pf_plan[0].bytes,
            "prefetch physical bytes counted wrong");
    require(snap.prefetch.arrived_before_use_bytes == pf_plan[0].bytes &&
                snap.prefetch.joined_inflight_bytes == 512 &&
                snap.prefetch.duplicate_bytes == pf_plan[0].bytes &&
                snap.prefetch.demand_served_bytes == pf_plan[0].bytes + 512,
            "prefetch outcome accounting mismatch");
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

    // Failure/cancel/discard path must not leak or double count.
    const auto fail_t = acct.begin_read(TrafficClass::Demand, plan[0], 300);
    acct.issue_read(fail_t, 310);
    acct.complete_read(fail_t, 0, 0, true, false, false, 320);
    const auto cancel_t = acct.begin_read(TrafficClass::Demand, plan[1], 330);
    acct.complete_read(cancel_t, 0, 0, false, true, false, 340);
    const auto open_t = acct.begin_read(TrafficClass::Prefetch, plan[0], 350);
    acct.issue_read(open_t, 360);
    require(acct.pending_reads() == 1, "open read lost");
    acct.discard_unfinished();
    require(acct.pending_reads() == 0, "discard left pending read");
    snap = acct.snapshot();
    require(snap.demand_reads.failed_bytes >= plan[0].bytes &&
                snap.demand_reads.cancelled_bytes >= plan[1].bytes &&
                snap.prefetch_reads.cancelled_bytes >= plan[0].bytes,
            "failure/cancel/discard accounting mismatch");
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
    // Simulate a simple single-server per drive preserving submission order; reads in the
    // queue up to ring_depth delay later submissions only via completion, but with two
    // drives and serial per-drive order the completion time is max(prev on drive, submit
    // time) + bytes/bw. Submission time is when a queue slot frees up (ring depth).
    std::vector<double> slots(ring_depth, 0);
    double next_submit = 0;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& p = plan[i];
        // choose earliest free ring slot
        auto it = std::min_element(slots.begin(), slots.end());
        const double submit = std::max(*it, next_submit);
        const double bw = p.drive == 0 ? primary_gbs : mirror_gbs;
        const double start = std::max(drive_free[p.drive], submit);
        // physical hardware read is aligned cover bytes; logical payload is used for
        // ordering comparison but aligned covers keep realistic per-drive cost.
        const double ms = 1e3 * double(p.cover_bytes) / (bw * 1e9);
        const double done = start + ms;
        drive_free[p.drive] = done;
        finish[i] = done;
        *it = done;
        next_submit = 0;
    }
    ReplayResult r;
    std::vector<double> gu_ready(reads.size(), 0), dn_ready(reads.size(), 0);
    std::vector<int> gu_idx(reads.size(), -1), dn_idx(reads.size(), -1);
    for (std::size_t i = 0; i < reads.size(); ++i) {
        if (reads[i].projection == Projection::GateUp) { gu_idx[reads[i].order] = int(i); }
        if (reads[i].projection == Projection::Down) { dn_idx[reads[i].order] = int(i); }
    }
    std::vector<double> gu_last(reads.size(), 0), dn_last(reads.size(), 0);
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
        if (gu_idx[e] >= 0) {
            if (gu_last[e] > 0) {
                r.first_gate_up_ready_ms = std::min(r.first_gate_up_ready_ms, gu_last[e]);
                r.all_gate_up_ready_ms = std::max(r.all_gate_up_ready_ms, gu_last[e]);
            }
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
    // Expert-major synthetic layout: gate_up then down for each expert in offset order,
    // so the existing offset-sorted full-expert order reads them interleaved per expert.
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
    ColdReadPlanConfig gu;
    gu = full;
    gu.gate_up_first = true;
    gu.max_gate_up_lead = 0;
    ColdReadPlanConfig lead;
    lead = full;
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
