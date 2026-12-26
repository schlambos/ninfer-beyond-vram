// T4 integration-only real-device transport probe (not a benchmark suite). CPU-only
// fixtures in test_expert_transport.cpp cover adversarial completion order; this probe
// checks the actual O_DIRECT read + pinned H2D + per-projection fence path against
// synthetic mixed Q4_K/Q6_K-sized ranges and prints exposed readiness times.
//
// Invocation (after the integrator registers it, see evidence-m5-t4/integration/):
//   ./tests/test_expert_transport_device [--lead N] [--no-split]
// Returns 77 when no CUDA device or O_DIRECT queue is available.

#include "core/expert_mirror.h"
#include "core/expert_transport.h"
#include "core/file_read_queue.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::transport;

void check(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct KeyLess {
    bool operator()(const TransferKey& a, const TransferKey& b) const noexcept { return a < b; }
};

int run(int argc, char** argv) {
    std::uint32_t lead = 6;
    bool split = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--lead" && i + 1 < argc) { lead = std::uint32_t(std::stoul(argv[++i])); }
        else if (arg == "--no-split") { split = false; }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP expert_transport_device: no CUDA device\n";
        return 77;
    }

    // Synthetic artifact + byte-identical mirror: 8 mixed-size experts in interleaved
    // offset order (gate_up 2.63-2.64 MiB, Q4 down 1.33 MiB, Q6 down 1.93 MiB).
    struct Expert {
        std::uint64_t gu_off = 0, gu_bytes = 0, dn_off = 0, dn_bytes = 0;
    };
    const std::uint64_t q4_gu = 2'654'208;
    const std::uint64_t q4_dn = 1'327'104;
    const std::uint64_t q6_dn = 1'934'592;
    std::vector<Expert> experts(8);
    std::uint64_t file_bytes = 0;
    for (std::uint32_t e = 0; e < experts.size(); ++e) {
        experts[e].gu_off = file_bytes;
        experts[e].gu_bytes = q4_gu + (e % 4) * 4096;
        file_bytes += experts[e].gu_bytes + 8192;
        experts[e].dn_off = file_bytes;
        experts[e].dn_bytes = (e % 3 == 0) ? q6_dn : q4_dn;
        file_bytes += experts[e].dn_bytes + 8192;
    }
    std::mt19937 rng(20261226);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(file_bytes));
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(rng()); }

    const auto prefix = std::filesystem::temp_directory_path() /
                        ("ninfer_t4_probe_" + std::to_string(std::random_device{}()));
    const auto orig = prefix.string() + ".orig";
    const auto mirror = prefix.string() + ".mirror";
    struct Cleanup {
        std::vector<std::filesystem::path> paths;
        ~Cleanup() {
            std::error_code ec;
            for (const auto& p : paths) { std::filesystem::remove(p, ec); }
        }
    } cleanup{{orig, mirror}};
    for (const auto& path : {orig, mirror}) {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
        if (!f) { throw std::runtime_error("probe: cannot write synthetic pack"); }
    }
    std::vector<std::filesystem::path> paths{orig, mirror};
    auto queue = FileReadQueue::open(paths, true, 128);
    if (!queue) {
        std::cout << "SKIP expert_transport_device: io_uring/direct queue unavailable\n";
        return 77;
    }

    ColdReadPlanConfig cfg;
    cfg.artifact_files = 1;
    cfg.max_subchunk = 512ULL << 10;
    cfg.direct = true;
    cfg.gate_up_first = split;
    cfg.max_gate_up_lead = split ? lead : 0;
    std::vector<LogicalRead> logical;
    std::vector<TransferKey> logical_key;
    for (std::uint32_t e = 0; e < experts.size(); ++e) {
        const auto add = [&](std::uint64_t off, std::uint64_t len, Projection p) {
            LogicalRead lr;
            lr.file = 0;
            lr.offset = off;
            lr.bytes = len;
            lr.projection = split ? p : Projection::Whole;
            lr.order = e;
            logical.push_back(lr);
            TransferKey key;
            key.request = 1;
            key.layer = 0;
            key.expert = e;
            key.generation = 1;
            key.projection = lr.projection;
            logical_key.push_back(key);
        };
        add(experts[e].gu_off, experts[e].gu_bytes, Projection::GateUp);
        add(experts[e].dn_off, experts[e].dn_bytes, Projection::Down);
    }
    const auto plan = plan_cold_reads(logical, cfg);

    CompletionTracker tracker;
    TransportAccounting acct;
    struct Fence {
        cudaEvent_t event = nullptr;
        std::uint64_t id = 0;
    };
    std::vector<Fence> fences;
    std::uint64_t next_fence = 1;
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
          "cudaStreamCreate failed");
    struct StreamCleanup {
        cudaStream_t s = nullptr;
        ~StreamCleanup() { if (s) { cudaStreamDestroy(s); } }
    } stream_cleanup{stream};
    std::uint64_t first_gate_up_ns = 0, last_host_ready_ns = 0, first_device_ns = 0,
                  last_device_ns = 0;
    const std::uint64_t t0 = monotonic_ns();
    std::map<TransferKey, cudaEvent_t, KeyLess> ready_events;
    // A completion callback records timing only: no CUDA call and no fence may be recorded from
    // it, because a later zero tail or table upload would not be covered by that fence.
    std::vector<TransferKey> host_ready_keys;
    tracker.set_callbacks(
        [&](const ProjectionReadyEvent& ev) {
            if (first_gate_up_ns == 0 && ev.key.projection == Projection::GateUp) {
                first_gate_up_ns = ev.ready_ns - t0;
            }
            last_host_ready_ns = ev.ready_ns - t0;
            host_ready_keys.push_back(ev.key);
        },
        [&](const ProjectionReadyEvent& ev) {
            const auto now = ev.ready_ns - t0;
            if (first_device_ns == 0) { first_device_ns = now; }
            last_device_ns = now;
        });

    std::map<TransferKey, std::uint64_t, KeyLess> expected_bytes;
    for (std::size_t i = 0; i < logical.size(); ++i) {
        expected_bytes[logical_key[i]] += logical[i].bytes;
    }
    for (const auto& [key, n] : expected_bytes) {
        tracker.declare(key, n, /*table_required=*/true,
                        DestinationRef{DestinationKind::Slot, key.expert, key.generation}, {});
    }
    tracker.mark_table_uploaded(0, 1);

    struct Piece {
        std::uint8_t* host = nullptr;
        std::uint8_t* device = nullptr;
        std::size_t cover = 0;
        std::size_t dst = 0;
    };
    std::vector<Piece> pieces(plan.size());
    std::map<TransferKey, std::uint8_t*, KeyLess> device_base;
    for (const auto& [key, n] : expected_bytes) {
        void* dp = nullptr;
        check(cudaMalloc(&dp, n) == cudaSuccess, "cudaMalloc projection failed");
        device_base[key] = static_cast<std::uint8_t*>(dp);
    }
    std::vector<QueuedFileRead> reads;
    std::vector<std::size_t> read_piece;
    std::vector<std::uint64_t> tokens;
    std::vector<TransportAccounting::ReadTicket> tickets;
    std::map<TransferKey, std::uint64_t, KeyLess> key_offset;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& p = plan[i];
        const auto& key = logical_key[p.source_index];
        auto& piece = pieces[i];
        piece.cover = static_cast<std::size_t>(direct_cover(p.offset, p.bytes));
        void* ptr = nullptr;
        check(posix_memalign(&ptr, 4096, piece.cover) == 0, "posix_memalign failed");
        piece.host = static_cast<std::uint8_t*>(ptr);
        piece.dst = key_offset[key];
        key_offset[key] += p.bytes;
        piece.device = device_base[key] + piece.dst;
        QueuedFileRead q;
        q.file = p.file;
        q.offset = p.offset;
        q.destination = std::span<std::uint8_t>(
            piece.host + p.prefix, static_cast<std::size_t>(p.bytes));
        q.sector_aligned = true;
        q.direct_buf = piece.host;
        q.direct_cap = piece.cover;
        q.priority = p.schedule_rank;
        reads.push_back(q);
        read_piece.push_back(i);
        RangeSpec spec;
        spec.blob = 0;
        spec.file = p.base_file;
        spec.drive = p.drive;
        spec.offset = p.offset;
        spec.bytes = p.bytes;
        spec.physical_offset = p.physical_offset;
        spec.cover_bytes = p.cover_bytes;
        spec.requires_full_cover = true;
        spec.requires_alignment = true;
        spec.destination_offset = piece.dst;
        tokens.push_back(tracker.add_range(key, spec));
        tickets.push_back(acct.begin_read(TrafficClass::Demand, p, monotonic_ns()));
    }
    const auto issue_ns = monotonic_ns();
    for (auto& t : tickets) { acct.submit_read(t, issue_ns); }
    queue->read(
        reads,
        [&](std::size_t i) {
            const auto& p = plan[read_piece[i]];
            const auto& piece = pieces[read_piece[i]];
            check(cudaMemcpyAsync(piece.device, piece.host + p.prefix,
                                  static_cast<std::size_t>(p.bytes), cudaMemcpyHostToDevice,
                                  stream) == cudaSuccess,
                  "H2D copy enqueue failed");
        },
        [&](const QueuedReadResult& res) {
            const std::size_t i = read_piece[res.index];
            const auto& p = plan[i];
            const auto& q = reads[i];
            const std::uint64_t prefix = q.offset & 4095ULL;
            std::uint64_t logical_read = 0;
            if (res.error == 0 && res.bytes_read > prefix) {
                logical_read = std::min<std::uint64_t>(
                    q.destination.size(), res.bytes_read - prefix);
            }
            const auto now = monotonic_ns();
            TransportAccounting::ReadResult ar;
            ar.bytes_returned = res.bytes_read;
            ar.cover_returned = res.bytes_read;
            ar.bytes_validated = res.error == 0 ? logical_read : 0;
            ar.cover_validated = res.error == 0 ? res.bytes_read : 0;
            ar.failed = res.error != 0;
            ar.cancelled = res.fate == QueuedReadFate::Cancelled;
            ar.retried = res.attempts > 1;
            ar.exact_cover = res.bytes_read == q.destination.size();
            ar.tail_short = res.error == 0 && res.bytes_read < q.destination.size();
            ar.completed_ns = now;
            acct.complete_read(tickets[i], ar);
            RangeCompletion rc;
            rc.bytes_read = res.error == 0 ? logical_read : 0;
            rc.cover_bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.error = res.error;
            rc.completed_ns = now;
            (void)tracker.complete_range(tokens[i], rc);
            (void)p;
        },
        [&](std::size_t i) { acct.accept_read(tickets[read_piece[i]], monotonic_ns()); });

    // Every copy of this flush is queued by now, so each destination can be sealed and its fence
    // recorded in stream order.
    for (const auto& key : host_ready_keys) {
        check(tracker.seal_device_work(key), "destination seal refused");
        if (!split) { continue; }
        cudaEvent_t event = nullptr;
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventRecord(event, stream) == cudaSuccess,
              "projection fence record failed");
        const std::uint64_t id = next_fence++;
        check(tracker.mark_device_submitted(key, id), "fence attach refused");
        fences.push_back({event, id});
    }
    if (split) {
        for (const auto& f : fences) {
            check(cudaEventSynchronize(f.event) == cudaSuccess, "projection fence failed");
            (void)tracker.mark_fence_signaled(f.id, monotonic_ns());
            cudaEventDestroy(f.event);
        }
        fences.clear();
    } else {
        check(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync failed");
    }
    // Persist device bytes against the synthetic file's expected slices.
    std::uint64_t total_checked = 0;
    for (const auto& [key, n] : expected_bytes) {
        std::vector<std::uint8_t> back(static_cast<std::size_t>(n));
        check(cudaMemcpy(back.data(), device_base[key], static_cast<std::size_t>(n),
                         cudaMemcpyDeviceToHost) == cudaSuccess,
              "D2H verification failed");
        const std::size_t li = key.expert * 2 +
                               (key.projection == Projection::Down ? 1 : 0);
        const auto& lr = logical[std::min(li, logical.size() - 1)];
        if (split) {
            check(back.size() == std::size_t(lr.bytes), "unexpected projection size");
            check(std::memcmp(back.data(), bytes.data() + std::ptrdiff_t(lr.offset),
                              back.size()) == 0,
                  "split projection device bytes differ");
        } else {
            // --no-split declares one Whole projection per expert; verify its two
            // contiguous regions by their stored offsets.
            std::size_t at = 0;
            check(back.size() ==
                      std::size_t(experts[key.expert].gu_bytes +
                                  experts[key.expert].dn_bytes),
                  "unexpected whole-expert size");
            check(std::memcmp(back.data() + at, bytes.data() +
                                                   std::ptrdiff_t(experts[key.expert].gu_off),
                              std::size_t(experts[key.expert].gu_bytes)) == 0,
                  "whole gate_up device bytes differ");
            at += std::size_t(experts[key.expert].gu_bytes);
            check(std::memcmp(back.data() + at, bytes.data() +
                                                   std::ptrdiff_t(experts[key.expert].dn_off),
                              std::size_t(experts[key.expert].dn_bytes)) == 0,
                  "whole down device bytes differ");
        }
        total_checked += n;
        cudaFree(device_base[key]);
    }
    for (auto& piece : pieces) { std::free(piece.host); }
    check(cudaStreamSynchronize(stream) == cudaSuccess, "final stream sync failed");
    const auto snap = acct.snapshot();
    check(snap.demand_reads.validated_bytes == total_checked,
          "probe demand byte conservation failed");
    check(snap.demand_reads.accepted_cover_bytes >= total_checked,
          "probe aligned cover accounting failed");
    check(transport::check_conservation(snap).ok, "probe conservation identities failed");
    const auto tc = tracker.counters();
    check(tc.failures == 0 && tc.host_ready == expected_bytes.size(),
          "probe tracker host readiness count mismatch");
    if (split) {
        check(tc.device_ready == expected_bytes.size(),
              "probe tracker device readiness count mismatch");
    }
    std::printf(
        "{\"mode\":\"%s\",\"lead\":%u,\"bytes\":%llu,\"projections\":%zu,"
        "\"first_gate_up_ms\":%.3f,\"last_host_ready_ms\":%.3f,"
        "\"first_device_ready_ms\":%.3f,\"last_device_ready_ms\":%.3f,"
        "\"reads_completed\":%llu,\"cover_bytes\":%llu}\n",
        split ? "split" : "whole", lead, static_cast<unsigned long long>(total_checked),
        expected_bytes.size(), double(first_gate_up_ns) / 1e6,
        double(last_host_ready_ns) / 1e6, double(first_device_ns) / 1e6,
        double(last_device_ns) / 1e6,
        static_cast<unsigned long long>(snap.demand_reads.reads_validated),
        static_cast<unsigned long long>(snap.demand_reads.accepted_cover_bytes));
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL expert_transport_device: %s\n", error.what());
        return 1;
    }
}
