// T4.3: integration-only real-device probe for incremental readiness (including zero tails).
//
// UNRUN here: this probe needs CUDA and a real Linux io_uring queue. It drives the exact shared
// production helpers in core/expert_transport.h (`try_early_seal_projection` and
// `queue_projection_zero_tails`) with the real FileReadQueue driver, CompletionTracker, ordered
// CUDA copy stream, real zero-tail cudaMemsetAsync (over pre-filled 0xA5 slot tails), and D2H
// byte equality checks.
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

    // Deterministic synthetic file so the probe needs no model weights.
    std::vector<std::uint8_t> bytes(7 * 1024 * 1024 + 65536);
    std::mt19937 rng(20261226);
    for (auto& byte : bytes) { byte = static_cast<std::uint8_t>(rng()); }
    const auto path = std::filesystem::current_path() / "ninfer_t43_device_probe.bin";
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

    // Four experts, two blobs each (gate_up + down). Smaller blobs leave a nonzero zero-tail
    // region in their slot relative to the slot capacity, pre-filled with 0xA5 on device.
    struct Expert { std::uint64_t gu_off, gu_bytes, dn_off, dn_bytes; };
    std::vector<Expert> experts(4);
    std::uint64_t at = 0;
    std::uint64_t max_gu = 0, max_dn = 0;
    for (std::uint32_t e = 0; e < experts.size(); ++e) {
        experts[e].gu_off = at;
        experts[e].gu_bytes = 1024 * 1024 + e * 4096;
        max_gu = std::max(max_gu, experts[e].gu_bytes);
        at += experts[e].gu_bytes + 4096;
        experts[e].dn_off = at;
        experts[e].dn_bytes = 512 * 1024 + e * 4096;
        max_dn = std::max(max_dn, experts[e].dn_bytes);
        at += experts[e].dn_bytes + 4096;
    }
    // Guarantee every projection has a real zero tail (including the largest) to exercise padding.
    const std::uint64_t slot_gu_cap = max_gu + 4096;
    const std::uint64_t slot_dn_cap = max_dn + 4096;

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
    std::map<TransferKey, std::uint64_t, KeyLess> expected_bytes, expected_padding, slot_cap;
    for (std::size_t i = 0; i < logical.size(); ++i) {
        logical_key[i].request = request;
        const auto cap = logical_key[i].projection == Projection::GateUp ? slot_gu_cap : slot_dn_cap;
        expected_bytes[logical_key[i]] += logical[i].bytes;
        slot_cap[logical_key[i]] = cap;
        expected_padding[logical_key[i]] = cap - logical[i].bytes;
    }

    std::map<TransferKey, std::uint8_t*, KeyLess> device_base;
    struct DeviceCleanup {
        std::map<TransferKey, std::uint8_t*, KeyLess>& base;
        ~DeviceCleanup() {
            for (auto& [k, ptr] : base) {
                (void)k;
                if (ptr) { cudaFree(ptr); }
            }
        }
    } dev_cleanup{device_base};

    ZeroTailMap key_zeroes;
    for (const auto& [key, n] : expected_bytes) {
        const std::uint64_t cap = slot_cap[key];
        void* dp = nullptr;
        check(cudaMalloc(&dp, cap) == cudaSuccess, "cudaMalloc projection failed");
        // Fill full slot capacity with 0xA5 so any missing zero tail fails D2H verification.
        check(cudaMemsetAsync(dp, 0xA5, cap, stream) == cudaSuccess, "cudaMemsetAsync fill failed");
        device_base[key] = static_cast<std::uint8_t*>(dp);
        const std::uint64_t pad = expected_padding[key];
        if (pad > 0) {
            key_zeroes[key].push_back(ZeroTailRange{device_base[key] + n, pad});
        }
        tracker.declare(key, n, /*table_required=*/split,
                        DestinationRef{DestinationKind::Slot, key.expert, key.generation}, {}, n,
                        pad, /*single_writer=*/true);
        if (split) {
            tracker.require_table_generation(key, 1);
            tracker.require_range_generation(key, 1);
        }
    }
    if (split) {
        // Visibility uploaded on the ordered stream before any copies or fences.
        tracker.mark_table_uploaded(0, 1);
        tracker.mark_range_visibility(0, 1);
    }

    std::vector<std::vector<std::uint8_t>> read_bufs(plan.size());
    std::vector<QueuedFileRead> reads;
    std::vector<std::size_t> read_plan;
    std::vector<std::uint64_t> read_token;
    std::map<TransferKey, std::uint64_t, KeyLess> key_offset;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const auto& p = plan[i];
        const auto& key = logical_key[p.source_index];
        read_bufs[i].resize(static_cast<std::size_t>(p.bytes));
        QueuedFileRead q;
        q.file = p.file;
        q.offset = p.offset;
        q.destination = std::span<std::uint8_t>(read_bufs[i].data(), read_bufs[i].size());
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
    std::uint64_t reads_at_first_seal = 0;
    std::uint64_t reads_at_first_device_ready = 0;
    std::uint64_t early_seals = 0;
    std::uint64_t zero_tail_ops = 0;
    std::uint64_t next_fence = 1;
    std::vector<std::pair<std::uint64_t, cudaEvent_t>> fences;
    const std::uint64_t t0 = monotonic_ns();
    std::uint64_t first_device_ns = 0;

    auto queue_zero = [&](void* target, std::uint64_t n) {
        ++zero_tail_ops;
        check(cudaMemsetAsync(target, 0, static_cast<std::size_t>(n), stream) == cudaSuccess,
              "zero-tail cudaMemsetAsync failed");
    };
    auto record_fence = [&](const TransferKey& key) -> bool {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
            return false;
        }
        if (cudaEventRecord(event, stream) != cudaSuccess) {
            cudaEventDestroy(event);
            return false;
        }
        const std::uint64_t fence = next_fence++;
        if (!tracker.mark_device_submitted(key, fence)) {
            cudaEventDestroy(event);
            return false;
        }
        fences.emplace_back(fence, event);
        return true;
    };

    queue->read(
        reads,
        [&](std::size_t i) {
            // Real per-read H2D enqueue point on the producer thread and ordered stream.
            const auto& p = plan[read_plan[i]];
            const auto& key = logical_key[p.source_index];
            check(cudaMemcpyAsync(device_base[key] + (p.offset - logical[p.source_index].offset),
                                  read_bufs[i].data(), static_cast<std::size_t>(p.bytes),
                                  cudaMemcpyHostToDevice, stream) == cudaSuccess,
                  "H2D copy enqueue failed");
            check(tracker.note_device_work(key, p.bytes, DeviceWorkKind::Payload),
                  "payload note refused");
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
            const auto outcome = try_early_seal_projection(
                tracker, key_zeroes, key, /*early_seal_enabled=*/split, queue_zero, record_fence,
                []() { check(false, "unexpected unsealed work"); });
            if (outcome == EarlySealOutcome::SealedAndFenced) {
                ++early_seals;
                if (reads_at_first_seal == 0) {
                    reads_at_first_seal = reads_completed;
                    // Confirm the first projection's GPU fence can complete and publish before
                    // the remaining reads finish.
                    auto& [fid, fev] = fences.back();
                    check(cudaEventSynchronize(fev) == cudaSuccess, "first early fence failed");
                    if (tracker.mark_fence_signaled(fid, monotonic_ns()) > 0 &&
                        first_device_ns == 0) {
                        first_device_ns = monotonic_ns() - t0;
                        reads_at_first_device_ready = reads_completed;
                    }
                    cudaEventDestroy(fev);
                    fences.pop_back();
                }
            }
        },
        [&](std::size_t) {});

    // Final-flush tail drain: must emit remaining zero tails in --no-split mode and zero duplicate
    // tails in --lead (split) mode.
    for (const auto& [key, n] : expected_bytes) {
        (void)n;
        (void)queue_projection_zero_tails(tracker, key_zeroes, key, queue_zero,
                                          []() { check(false, "duplicate post-seal zero tail"); });
    }
    check(tracker.finalize_all() == 0, "unexpected incomplete projections at finalize");
    for (const auto& [key, n] : expected_bytes) {
        (void)n;
        if (!tracker.state(key).sealed) {
            check(tracker.seal_device_work(key), "final-flush seal refused");
        }
    }
    for (const auto& [fence, event] : fences) {
        check(cudaEventSynchronize(event) == cudaSuccess, "projection fence failed");
        if (tracker.mark_fence_signaled(fence, monotonic_ns()) > 0 && first_device_ns == 0) {
            first_device_ns = monotonic_ns() - t0;
        }
        cudaEventDestroy(event);
    }
    fences.clear();
    check(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync failed");

    // Byte equality for both payload bytes AND zeroed tail bytes.
    std::uint64_t total_checked = 0;
    for (const auto& [key, n] : expected_bytes) {
        const std::uint64_t cap = slot_cap[key];
        std::vector<std::uint8_t> back(static_cast<std::size_t>(cap));
        check(cudaMemcpy(back.data(), device_base[key], static_cast<std::size_t>(cap),
                         cudaMemcpyDeviceToHost) == cudaSuccess,
              "D2H verification failed");
        const auto& lr = logical[std::min<std::size_t>(
            key.expert * 2 + (key.projection == Projection::Down ? 1 : 0), logical.size() - 1)];
        check(std::memcmp(back.data(), bytes.data() + std::ptrdiff_t(lr.offset),
                          static_cast<std::size_t>(n)) == 0,
              "projection payload bytes differ from source");
        for (std::uint64_t j = n; j < cap; ++j) {
            check(back[static_cast<std::size_t>(j)] == 0,
                  "projection zero tail still holds stale 0xA5 bytes");
        }
        total_checked += cap;
    }

    const auto snap = tracker.counters();
    check(snap.failures == 0, "tracker recorded a failure");
    check(zero_tail_ops == expected_bytes.size(),
          "zero tail ops did not match projection count (omitted or duplicated)");
    if (split) {
        check(early_seals == expected_bytes.size(), "not every zero-tail projection sealed early");
        check(snap.device_ready == expected_bytes.size(),
              "not every projection published device readiness");
        check(reads_at_first_seal > 0 && reads_at_first_seal < reads.size(),
              "first zero-tail projection did not seal before final read");
        check(reads_at_first_device_ready > 0 && reads_at_first_device_ready < reads.size(),
              "first zero-tail projection did not publish device_ready before final read");
    } else {
        check(early_seals == 0, "--no-split performed early seals");
        check(snap.device_ready == 0, "--no-split published split device readiness");
    }
    std::printf("{\"mode\":\"%s\",\"lead\":%u,\"bytes\":%llu,\"projections\":%zu,"
                "\"reads\":%llu,\"zero_tail_ops\":%llu,\"early_seals\":%llu,"
                "\"reads_at_first_seal\":%llu,\"reads_at_first_ready\":%llu,"
                "\"first_device_ready_ms\":%.3f}\n",
                split ? "split" : "whole", lead, static_cast<unsigned long long>(total_checked),
                expected_bytes.size(), static_cast<unsigned long long>(reads.size()),
                static_cast<unsigned long long>(zero_tail_ops),
                static_cast<unsigned long long>(early_seals),
                static_cast<unsigned long long>(reads_at_first_seal),
                static_cast<unsigned long long>(reads_at_first_device_ready),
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
