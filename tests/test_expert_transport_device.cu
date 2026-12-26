// T4.2 item 5: integration-only real-device probe for the incremental readiness binding.
//
// UNRUN here: this probe needs CUDA and a real io_uring queue. It is written against the same
// production pieces the producer uses — the real FileReadQueue driver, CompletionTracker,
// projection_sealable() and the ordered copy stream — and it asserts the ordering property the
// T4.2 correction exists for: the first projection must become consumable before the last read of
// the batch has completed, not after read() returns.
//
// Invocation (after the single integrated build):
//   tests/test_expert_transport_device --lead 6
//   tests/test_expert_transport_device --no-split
// Expected: exit 0 and one JSON line; exit 77 when CUDA or the queue backend is unavailable.

#include "core/expert_transport.h"
#include "core/file_read_queue.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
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

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

struct KeyLess {
    bool operator()(const TransferKey& a, const TransferKey& b) const { return a < b; }
};

int run(int argc, char** argv) {
    bool split = true;
    std::uint32_t lead = 6;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-split") { split = false; }
        else if (arg == "--lead" && i + 1 < argc) { lead = std::uint32_t(std::stoul(argv[++i])); }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP expert_transport_device: no CUDA device\n";
        return 77;
    }

    // A deterministic synthetic file so the probe needs no model.
    std::vector<std::uint8_t> bytes(4 * 1024 * 1024 + 8192);
    std::mt19937 rng(20261226);
    for (auto& byte : bytes) { byte = static_cast<std::uint8_t>(rng()); }
    const auto path = std::filesystem::current_path() / "ninfer_t42_device_probe.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        check(bool(out), "cannot write the probe file");
    }
    struct FileCleanup {
        std::filesystem::path p;
        ~FileCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{path};

    const std::filesystem::path paths[]{path};
    auto queue = FileReadQueue::open(paths, /*direct=*/false, /*depth=*/8);
    if (!queue) {
        std::cout << "SKIP expert_transport_device: queue backend unavailable\n";
        return 77;
    }

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
          "cudaStreamCreate failed");
    struct StreamCleanup {
        cudaStream_t s = nullptr;
        ~StreamCleanup() { if (s) { cudaStreamDestroy(s); } }
    } stream_cleanup{stream};

    // Four experts, two blobs each: the projections are real gate_up/down splits.
    struct Expert { std::uint64_t gu_off, gu_bytes, dn_off, dn_bytes; };
    std::vector<Expert> experts(4);
    std::uint64_t at = 0;
    for (std::uint32_t e = 0; e < experts.size(); ++e) {
        experts[e].gu_off = at;
        experts[e].gu_bytes = 1024 * 1024 + e * 4096;
        at += experts[e].gu_bytes + 4096;
        experts[e].dn_off = at;
        experts[e].dn_bytes = 512 * 1024 + e * 4096;
        at += experts[e].dn_bytes + 4096;
    }

    std::vector<LogicalRead> logical;
    std::vector<TransferKey> logical_key;
    for (std::uint32_t e = 0; e < experts.size(); ++e) {
        for (int half = 0; half < 2; ++half) {
            TransferKey key;
            key.request = 1;
            key.layer = 0;
            key.expert = e;
            key.generation = 1;
            key.projection = half == 0 ? Projection::GateUp : Projection::Down;
            logical.push_back({0, half == 0 ? experts[e].gu_off : experts[e].dn_off,
                               half == 0 ? experts[e].gu_bytes : experts[e].dn_bytes,
                               key.projection, e, 0});
            logical_key.push_back(key);
        }
    }
    ColdReadPlanConfig cfg;
    cfg.artifact_files = 0;
    cfg.max_subchunk = 512ULL << 10;
    cfg.direct = false;
    cfg.gate_up_first = split;
    cfg.max_gate_up_lead = split ? lead : 0;
    const auto plan = plan_cold_reads(logical, cfg);

    CompletionTracker tracker;
    const auto request = tracker.begin_request();
    check(request != 0, "request refused");
    std::map<TransferKey, std::uint64_t, KeyLess> expected_bytes, expected_payload;
    for (std::size_t i = 0; i < logical.size(); ++i) {
        logical_key[i].request = request;
        expected_bytes[logical_key[i]] += logical[i].bytes;
        expected_payload[logical_key[i]] += logical[i].bytes;
    }
    for (const auto& [key, n] : expected_bytes) {
        tracker.declare(key, n, /*table_required=*/true,
                        DestinationRef{DestinationKind::Slot, key.expert, key.generation}, {},
                        expected_payload[key], /*expected_padding_bytes=*/0,
                        /*single_writer=*/true);
    }

    std::map<TransferKey, std::uint8_t*, KeyLess> device_base;
    for (const auto& [key, n] : expected_bytes) {
        void* dp = nullptr;
        check(cudaMalloc(&dp, n) == cudaSuccess, "cudaMalloc projection failed");
        device_base[key] = static_cast<std::uint8_t*>(dp);
    }

    std::vector<QueuedFileRead> reads;
    std::vector<std::size_t> read_plan;
    std::vector<std::uint64_t> read_token;
    std::map<TransferKey, std::uint64_t, KeyLess> key_offset;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& p = plan[i];
        const auto& key = logical_key[p.source_index];
        QueuedFileRead q;
        q.file = p.file;
        q.offset = p.offset;
        q.destination = std::span<std::uint8_t>(bytes.data() + p.offset,
                                                static_cast<std::size_t>(p.bytes));
        q.sector_aligned = true;
        q.priority = p.schedule_rank;
        reads.push_back(q);
        read_plan.push_back(i);
        RangeSpec spec;
        spec.bytes = p.bytes;
        spec.cover_bytes = p.bytes;
        spec.destination_offset = key_offset[key];
        key_offset[key] += p.bytes;
        read_token.push_back(tracker.add_range(key, spec));
    }

    std::vector<ProjectionReadyEvent> device_events;
    tracker.set_callbacks({}, [&](const ProjectionReadyEvent& ev) {
        device_events.push_back(ev);
    });

    std::uint64_t reads_completed = 0;
    std::uint64_t reads_completed_at_first_device_ready = 0;
    std::uint64_t next_fence = 1;
    std::vector<std::pair<std::uint64_t, cudaEvent_t>> fences;
    const std::uint64_t t0 = monotonic_ns();
    std::uint64_t first_device_ns = 0;

    auto try_seal = [&](const TransferKey& key, std::uint64_t payload_bytes) {
        tracker.note_device_work(key, payload_bytes, DeviceWorkKind::Payload);
        if (!split) { return; }
        if (!projection_sealable(tracker, key)) { return; }
        check(tracker.seal_device_work(key), "seal refused for a complete projection");
        cudaEvent_t event = nullptr;
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventRecord(event, stream) == cudaSuccess,
              "projection fence record failed");
        const std::uint64_t fence = next_fence++;
        check(tracker.mark_device_submitted(key, fence), "fence attach refused");
        fences.emplace_back(fence, event);
    };

    queue->read(
        reads,
        [&](std::size_t i) {
            // The real per-read H2D enqueue point, on the producer thread and the ordered stream.
            const auto& p = plan[read_plan[i]];
            const auto& key = logical_key[p.source_index];
            check(cudaMemcpyAsync(device_base[key] + (p.offset - logical[p.source_index].offset),
                                  bytes.data() + p.offset, static_cast<std::size_t>(p.bytes),
                                  cudaMemcpyHostToDevice, stream) == cudaSuccess,
                  "H2D copy enqueue failed");
        },
        [&](const QueuedReadResult& res) {
            ++reads_completed;
            const std::size_t pi = read_plan[res.index];
            const auto& p = plan[pi];
            const auto& key = logical_key[p.source_index];
            RangeCompletion rc;
            rc.bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.cover_bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.error = res.error;
            rc.completed_ns = monotonic_ns();
            (void)tracker.complete_range(read_token[res.index], rc);
            try_seal(key, res.bytes_read);
            if (!device_events.empty() && reads_completed_at_first_device_ready == 0) {
                reads_completed_at_first_device_ready = reads_completed;
            }
        },
        [&](std::size_t) {});

    check(!fences.empty() || !split, "no projection was sealed from a per-read callback");
    for (const auto& [fence, event] : fences) {
        check(cudaEventSynchronize(event) == cudaSuccess, "projection fence failed");
        tracker.mark_table_uploaded(0, 1);
        tracker.mark_range_visibility(0, 1);
        if (tracker.mark_fence_signaled(fence, monotonic_ns()) > 0 && first_device_ns == 0) {
            first_device_ns = monotonic_ns() - t0;
        }
        cudaEventDestroy(event);
    }
    check(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync failed");

    // Byte equality including the regions a larger earlier blob would have left behind.
    std::uint64_t total_checked = 0;
    for (const auto& [key, n] : expected_bytes) {
        std::vector<std::uint8_t> back(static_cast<std::size_t>(n));
        check(cudaMemcpy(back.data(), device_base[key], static_cast<std::size_t>(n),
                         cudaMemcpyDeviceToHost) == cudaSuccess,
              "D2H verification failed");
        const auto& lr = logical[std::min<std::size_t>(
            key.expert * 2 + (key.projection == Projection::Down ? 1 : 0), logical.size() - 1)];
        check(std::memcmp(back.data(), bytes.data() + std::ptrdiff_t(lr.offset), back.size()) == 0,
              "projection device bytes differ from the source");
        total_checked += n;
        cudaFree(device_base[key]);
    }

    const auto snap = tracker.counters();
    check(snap.failures == 0, "tracker recorded a failure");
    if (split) {
        check(snap.device_ready == expected_bytes.size(),
              "not every projection published device readiness");
        // The property T4.2 exists for: the first projection became consumable before the batch
        // finished reading.
        check(reads_completed_at_first_device_ready > 0 &&
                  reads_completed_at_first_device_ready < reads.size(),
              "the first projection only became ready after every read had completed");
    }
    std::printf("{\"mode\":\"%s\",\"lead\":%u,\"bytes\":%llu,\"projections\":%zu,"
                "\"reads\":%llu,\"reads_at_first_ready\":%llu,\"first_device_ready_ms\":%.3f}\n",
                split ? "split" : "whole", lead, static_cast<unsigned long long>(total_checked),
                expected_bytes.size(), static_cast<unsigned long long>(reads.size()),
                static_cast<unsigned long long>(reads_completed_at_first_device_ready),
                double(first_device_ns) / 1e6);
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
