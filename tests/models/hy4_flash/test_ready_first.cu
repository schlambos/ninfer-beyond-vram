// T2 GPU protocol and parity fixture (integration build; UNRUN by worker track).
//
// Covers the prior coverage hole and replay/failure/abort contracts:
//  - ONE cudaGraphExec_t replayed >= 5 times with new generation/epoch tokens, new device route
//    ids and different wave masks per replay, including wave publications arriving AFTER
//    cudaGraphLaunch returns (from helper threads) and out-of-order slot arrivals.
//  - Reordered arrivals, partial waves, all-empty wave slots, slot reuse across epochs and
//    within a numeric generation via fresh begin() epochs, captured begin_replay_epoch replay
//    without host begin(), stale-generation publication rejection.
//  - Failure publication mid-replay (failed wave AND later unpublished waves filter all -1,
//    bounded completion via call_error fail-stop) and abort during a device polling wait
//    (bounded graph completion, all waves filter all -1 so no logits contribution).
//  - Real Q4_K and Q6_K GateUp, clamped middle, Down products and unsigned long long fixed sums
//    bitwise vs whole-call reference for widths 1..8, duplicate and padded IDs, both eager and
//    graph replay on the narrow vector path.
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_ready_first_gpu.h"
#include "core/mapped_host_copy.h"
#include "core/qtype.h"
#include "models/hy4_flash/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::hy41_t2;
namespace K = ninfer::models::hy4_flash::kernels;
namespace gguf = ninfer::ops::gguf;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}
void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Bounded event wait: returns false on timeout instead of hanging forever on a polling bug.
bool wait_event_bounded(cudaEvent_t event, std::chrono::milliseconds timeout_ms = std::chrono::milliseconds(10000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout_ms;
    for (;;) {
        const auto status = cudaEventQuery(event);
        if (status == cudaSuccess) { return true; }
        if (status != cudaErrorNotReady) {
            check(status, "cudaEventQuery");
        }
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

struct EventGuard {
    cudaEvent_t event = nullptr;
    EventGuard() { check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "event create"); }
    ~EventGuard() { if (event) { cudaEventDestroy(event); } }
    EventGuard(const EventGuard&) = delete;
    EventGuard& operator=(const EventGuard&) = delete;
};

std::vector<std::int32_t> expected_filter(const std::vector<std::int32_t>& ids,
                                          const std::vector<std::int32_t>& mask,
                                          bool wave_ok) {
    std::vector<std::int32_t> out(ids.size(), -1);
    if (!wave_ok) { return out; }
    for (std::size_t p = 0; p < ids.size(); ++p) {
        const int e = ids[p];
        if (e >= 0 && std::size_t(e) < mask.size() && mask[std::size_t(e)] != 0) { out[p] = e; }
    }
    return out;
}

std::vector<std::int32_t> read_filtered(ReadyFirstGpu& gpu, std::uint32_t wave) {
    std::vector<std::int32_t> got(gpu.active_pairs(), 0);
    check(cudaMemcpy(got.data(), gpu.filtered_ids(wave),
                     got.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
          "read filtered ids");
    return got;
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

std::vector<int> half_fields(QType type) {
    switch (type) {
        case QType::GGUF_Q4_K: return {0, 2};
        case QType::GGUF_Q6_K: return {208};
        default: throw std::invalid_argument("ready-first fixture: unsupported format");
    }
}

// Random stored blocks with finite multipliers, adapted from
// tests/ops/linear/test_gguf_vector_rows.cpp::random_blocks.
std::vector<std::uint8_t> random_blocks(QType type, int rows, int k, std::mt19937& rng) {
    const auto block = gguf_block_shape(type);
    const std::int64_t count = std::int64_t(rows) * (k / block.elements);
    std::vector<std::uint8_t> bytes(std::size_t(count) * block.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    const float least = type == QType::GGUF_Q6_K ? 2e-5F : 0.002F;
    std::uniform_real_distribution<float> scale(least, 10 * least);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (std::int64_t i = 0; i < count; ++i) {
        auto* base = bytes.data() + i * block.bytes;
        for (const int offset : half_fields(type)) {
            const std::uint16_t bits = half_bits(scale(rng));
            std::memcpy(base + offset, &bits, sizeof(bits));
        }
    }
    return bytes;
}

std::vector<std::int32_t> make_mask(std::uint32_t experts,
                                    std::initializer_list<std::int32_t> set) {
    std::vector<std::int32_t> mask(experts, 0);
    for (const auto e : set) { mask[std::size_t(e)] = 1; }
    return mask;
}

void test_wave_protocol(cudaStream_t compute) {
    constexpr std::uint32_t pairs = 16, experts = 8, W = 3;
    const std::vector<std::int32_t> ids0{0, 1, 2, 2, -1, 7, 3, 4, 5, 6, 0, 11, 2, 1, 7, 3};
    DeviceBuffer d_ids(ids0.size() * 4);
    check(cudaMemcpy(d_ids.p, ids0.data(), d_ids.bytes, cudaMemcpyHostToDevice), "copy ids0");
    EventGuard ev_done;

    // ---------------- Eager checks on 3 slots ----------------
    ReadyFirstGpu eager(pairs, experts, W);
    eager.begin(42);
    auto mask01 = make_mask(experts, {0, 1, 2});
    require(!eager.publish(0, mask01.data(), nullptr, 41), "stale generation published");
    require(!eager.publish_failure(0, nullptr, 41), "stale failure published");
    require(!eager.publish_empty(0, 41), "stale empty published");
    require(eager.publish(0, mask01.data(), nullptr, 42), "current generation rejected");
    // Duplicate publication in one epoch is rejected by slot ledger (never overwrites live).
    bool dup_threw = false;
    try { (void)eager.publish(0, mask01.data(), nullptr, 42); } catch (const std::logic_error&) {
        dup_threw = true;
    }
    require(dup_threw, "same-epoch duplicate wave publication not rejected");
    require(eager.wait(0, compute), "ready wave reported failure");
    eager.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 0);
    const auto eager_want = expected_filter(ids0, mask01, true);
    require(read_filtered(eager, 0) == eager_want, "eager wave filter mismatch");

    // Release before retirement must throw AND must leave published/unreleased state intact.
    bool release_early_threw = false;
    try { eager.release(0); } catch (const std::logic_error&) { release_early_threw = true; }
    require(release_early_threw && !eager.is_released(0),
            "release before retirement did not fail closed");
    eager.retire(0, compute);
    require(eager.retired(0), "eager retirement word not written");
    eager.release(0);
    require(eager.is_released(0), "eager slot not marked released");

    // Failure and Empty publications clear mask and behave distinctly (Failed sets call_error,
    // Empty does not; fresh epoch per publication so failure call_error does not leak).
    eager.begin(43);
    require(eager.publish_empty(0, 43), "empty publish failed");
    require(eager.wait(0, compute), "empty wave reported failure");
    eager.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 0);
    require(read_filtered(eager, 0) == expected_filter(ids0, mask01, false),
            "empty wave emitted routes");
    eager.retire(0, compute);
    eager.release(0);
    require(!eager.failed(0), "empty wave reported failed");

    // Reuse slot 0 within the same numeric generation via a fresh begin epoch token.
    eager.begin(43, pairs);
    const auto seq_second_43 = eager.sequence();
    require(seq_second_43 != 0, "epoch sequence zero after second begin in generation 43");
    require(eager.publish_sequence(0, mask01.data(), 43, seq_second_43), "slot reuse rejected");
    require(!eager.publish_sequence(0, mask01.data(), 43, 999999),
            "publish_sequence with wrong epoch sequence accepted");
    require(eager.wait(0, compute), "reused slot wait failed");
    eager.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 0);
    eager.retire(0, compute);
    eager.release(0);

    // ---------------- ONE cudaGraphExec_t replayed 5 times ----------------
    // Graph topology: 3 fixed wave slots on compute, each wait -> filter -> retire; wave
    // outputs are kept in per-wave filtered_ids buffers so no wave overwrites another.
    ReadyFirstGpu gpu(pairs, experts, W);
    gpu.begin(100, pairs);
    check(cudaStreamSynchronize(compute), "pre-capture sync");
    check(cudaStreamBeginCapture(compute, cudaStreamCaptureModeGlobal), "begin capture protocol graph");
    for (std::uint32_t w = 0; w < W; ++w) {
        (void)gpu.wait(w, compute);
        gpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, w);
        gpu.retire(w, compute);
    }
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(compute, &graph), "end capture protocol graph");
    cudaGraphExec_t exec = nullptr;
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate protocol graph");

    std::uint32_t prev_epoch_seq = gpu.sequence();
    for (int replay = 0; replay < 5; ++replay) {
        // Rotate mask memberships AND route ids so replay 1's outputs differ from later replays.
        std::vector<std::int32_t> ids_r(pairs);
        for (std::uint32_t p = 0; p < pairs; ++p) {
            const int base = int((p + replay * 3) % 10);
            ids_r[p] = (p % 6 == replay % 6) ? -1 : (base < 8 ? base : experts + 1);
        }
        std::vector<std::int32_t> masks[W];
        for (auto& mask : masks) { mask.assign(experts, 0); }
        for (std::uint32_t e = 0; e < experts; ++e) {
            // Partition all experts into 3 disjoint rotating sets.
            const std::uint32_t bucket = (e + std::uint32_t(replay)) % W;
            masks[bucket][e] = 1;
        }
        const std::uint64_t generation = (replay == 2) ? 100 : (200 + std::uint64_t(replay));
        gpu.begin(generation, pairs); // blocks if any prior slot unreleased
        const std::uint32_t seq = gpu.sequence();
        require(seq != 0 && seq != prev_epoch_seq, "epoch sequence did not advance monotonically");
        prev_epoch_seq = seq;
        check(cudaMemcpyAsync(d_ids.p, ids_r.data(), d_ids.bytes, cudaMemcpyHostToDevice, compute),
              "upload replay ids");

        // Pre-publish only slot 0 before launch; launch graph; publish slots 1 and 2 AFTER
        // cudaGraphLaunch returns from helper threads in out-of-order slot order (2 then 1).
        require(gpu.publish_sequence(0, masks[0].data(), generation, seq), "pre-launch publish 0");
        check(cudaGraphLaunch(exec, compute), "cudaGraphLaunch protocol");
        check(cudaEventRecord(ev_done.event, compute), "record replay event");

        std::thread late2([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            if (!gpu.publish_sequence(2, masks[2].data(), generation, seq)) {
                throw std::runtime_error("late publication of slot 2 rejected");
            }
        });
        std::thread late1([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            if (!gpu.publish_sequence(1, masks[1].data(), generation, seq)) {
                throw std::runtime_error("late publication of slot 1 rejected");
            }
        });
        // Concurrent host release observer: releases slots as device retirement is seen.
        std::atomic<bool> stop_rel{false};
        std::thread releaser([&] {
            std::uint32_t released = 0;
            while (released < W && !stop_rel.load(std::memory_order_acquire)) {
                for (std::uint32_t w = 0; w < W; ++w) {
                    if (!gpu.is_released(w) && gpu.try_release_retired(w)) { ++released; }
                }
                std::this_thread::yield();
            }
        });
        late2.join();
        late1.join();
        const bool completed = wait_event_bounded(ev_done.event);
        stop_rel.store(true, std::memory_order_release);
        releaser.join();
        require(completed, "multi-replay graph timed out (baked sequence / late publish hang?)");
        check(cudaStreamSynchronize(compute), "sync after multi-replay");

        for (std::uint32_t w = 0; w < W; ++w) {
            require(read_filtered(gpu, w) == expected_filter(ids_r, masks[w], true),
                    "graph replay filtered ids did not match this replay's inputs");
            require(gpu.retired_word(w) == seq, "retirement word is not current replay sequence");
            require(gpu.is_released(w), "release worker did not release wave slot");
        }
    }

    // All-empty wave slots through the same fixed graph topology (slot reuse across gens).
    {
        gpu.begin(500, pairs);
        const auto seq = gpu.sequence();
        const auto gen = gpu.generation();
        check(cudaGraphLaunch(exec, compute), "launch all-empty graph");
        check(cudaEventRecord(ev_done.event, compute), "record all-empty event");
        for (std::uint32_t w = 0; w < W; ++w) {
            require(gpu.publish_empty_sequence(w, gen, seq), "publish empty slot");
        }
        require(wait_event_bounded(ev_done.event), "all-empty graph timed out");
        check(cudaStreamSynchronize(compute), "sync all-empty");
        for (std::uint32_t w = 0; w < W; ++w) {
            const auto filtered = read_filtered(gpu, w);
            require(filtered == std::vector<std::int32_t>(pairs, -1),
                    "all-empty wave emitted non-negative route");
            require(!gpu.failed(w), "all-empty wave marked failed");
            gpu.retire(w, compute); // retire idempotent; already retired above
            gpu.release(w);
        }
    }
    check(cudaGraphExecDestroy(exec), "destroy protocol graph exec");
    check(cudaGraphDestroy(graph), "destroy protocol graph");
    check(cudaStreamSynchronize(compute), "sync before destroy gpu");

    // ---------------- Captured begin_replay_epoch (no host begin between replays) ----------------
    {
        // Restore the reference input after the five replays rotated d_ids.
        check(cudaMemcpy(d_ids.p, ids0.data(), d_ids.bytes, cudaMemcpyHostToDevice), "restore ids0");
        ReadyFirstGpu rgpu(pairs, experts, W);
        rgpu.begin(1, pairs);
        check(cudaStreamSynchronize(compute), "sync before epoch graph capture");
        check(cudaStreamBeginCapture(compute, cudaStreamCaptureModeGlobal), "capture epoch graph");
        rgpu.begin_replay_epoch(compute); // advances sequence & generation on device each replay
        for (std::uint32_t w = 0; w < W; ++w) {
            (void)rgpu.wait(w, compute);
            rgpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, w);
            rgpu.retire(w, compute);
        }
        cudaGraph_t g = nullptr;
        check(cudaStreamEndCapture(compute, &g), "end capture epoch graph");
        cudaGraphExec_t ge = nullptr;
        check(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate epoch graph");

        std::uint32_t last_seq = rgpu.sequence();
        for (int replay = 0; replay < 4; ++replay) {
            check(cudaGraphLaunch(ge, compute), "launch epoch graph");
            check(cudaEventRecord(ev_done.event, compute), "record epoch event");
            // Host observes new device-written epoch sequence from mapped memory.
            std::uint32_t cur = last_seq;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (cur == last_seq && std::chrono::steady_clock::now() < deadline) {
                cur = rgpu.sequence();
                std::this_thread::yield();
            }
            require(cur != last_seq, "begin_replay_epoch kernel did not advance sequence");
            last_seq = cur;
            const auto gen = rgpu.generation();
            // Publish disjoint masks AFTER observing this replay's epoch (graph already running).
            for (std::uint32_t w = 0; w < W; ++w) {
                auto m = make_mask(experts, {std::int32_t((w + replay) % experts)});
                require(rgpu.publish_sequence(w, m.data(), gen, cur), "publish into epoch");
            }
            require(wait_event_bounded(ev_done.event), "epoch graph replay timed out");
            check(cudaStreamSynchronize(compute), "sync epoch replay");
            for (std::uint32_t w = 0; w < W; ++w) {
                auto m = make_mask(experts, {std::int32_t((w + replay) % experts)});
                require(read_filtered(rgpu, w) == expected_filter(ids0, m, true),
                        "device-advanced epoch replay matched stale input");
                require(rgpu.retired_word(w) == cur, "epoch graph retired sequence mismatch");
            }
            for (std::uint32_t w = 0; w < W; ++w) {
                require(rgpu.try_release_retired(w), "epoch replay slot not retired/released after sync");
            }
        }
        check(cudaGraphExecDestroy(ge), "destroy epoch graph exec");
        check(cudaGraphDestroy(g), "destroy epoch graph");
    }

    // ---------------- Failure mid-replay + unpublished later slots ----------------
    {
        ReadyFirstGpu fgpu(pairs, experts, W);
        fgpu.begin(700, pairs);
        check(cudaStreamSynchronize(compute), "sync before failure capture");
        check(cudaStreamBeginCapture(compute, cudaStreamCaptureModeGlobal), "capture failure graph");
        for (std::uint32_t w = 0; w < W; ++w) {
            (void)fgpu.wait(w, compute);
            fgpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, w);
            fgpu.retire(w, compute);
        }
        cudaGraph_t g = nullptr;
        check(cudaStreamEndCapture(compute, &g), "end capture failure graph");
        cudaGraphExec_t ge = nullptr;
        check(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate failure graph");

        fgpu.begin(701, pairs);
        const auto seq = fgpu.sequence();
        const auto gen = fgpu.generation();
        auto m0 = make_mask(experts, {0, 2});
        require(fgpu.publish_sequence(0, m0.data(), gen, seq), "failure test publish wave 0");
        check(cudaGraphLaunch(ge, compute), "launch failure graph");
        check(cudaEventRecord(ev_done.event, compute), "record failure event");
        std::thread failer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10)); // graph is polling wave 1
            (void)fgpu.publish_failure_sequence(1, gen, seq);
            // Slot 2 is deliberately NEVER published by host.
        });
        failer.join();
        require(wait_event_bounded(ev_done.event, std::chrono::milliseconds(5000)),
                "failure publication did not release later unpublished wave waits");
        check(cudaStreamSynchronize(compute), "sync failure graph");
        require(read_filtered(fgpu, 0) == expected_filter(ids0, m0, true),
                "pre-failure wave 0 filter mismatch");
        require(read_filtered(fgpu, 1) == std::vector<std::int32_t>(pairs, -1),
                "failed wave did not filter all -1");
        require(read_filtered(fgpu, 2) == std::vector<std::int32_t>(pairs, -1),
                "post-failure unpublished wave did not filter all -1");
        require(fgpu.failed(1), "failure publication not reported failed");
        for (std::uint32_t w = 0; w < W; ++w) {
            if (fgpu.is_published(w)) { fgpu.release(w); }
        }
        check(cudaGraphExecDestroy(ge), "destroy failure graph exec");
        check(cudaGraphDestroy(g), "destroy failure graph");
        check(cudaStreamSynchronize(compute), "sync after failure gpu");
    }

    // ---------------- Abort during device polling wait ----------------
    {
        ReadyFirstGpu agpu(pairs, experts, W);
        agpu.begin(800, pairs);
        check(cudaStreamSynchronize(compute), "sync before abort capture");
        check(cudaStreamBeginCapture(compute, cudaStreamCaptureModeGlobal), "capture abort graph");
        for (std::uint32_t w = 0; w < W; ++w) {
            (void)agpu.wait(w, compute);
            agpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, w);
            agpu.retire(w, compute);
        }
        cudaGraph_t g = nullptr;
        check(cudaStreamEndCapture(compute, &g), "end capture abort graph");
        cudaGraphExec_t ge = nullptr;
        check(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate abort graph");

        agpu.begin(801, pairs);
        check(cudaGraphLaunch(ge, compute), "launch abort graph (no waves published)");
        check(cudaEventRecord(ev_done.event, compute), "record abort event");
        std::this_thread::sleep_for(std::chrono::milliseconds(15)); // graph polling device waits
        // Stale-generation abort must be rejected and must NOT release the running wait.
        require(!agpu.abort(800), "stale generation abort accepted");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        require(cudaEventQuery(ev_done.event) == cudaErrorNotReady,
                "stale generation abort released current wave waits");
        agpu.abort_current();
        require(wait_event_bounded(ev_done.event, std::chrono::milliseconds(5000)),
                "abort did not unblock device polling graph in bounded time");
        check(cudaStreamSynchronize(compute), "sync abort graph");
        for (std::uint32_t w = 0; w < W; ++w) {
            require(read_filtered(agpu, w) == std::vector<std::int32_t>(pairs, -1),
                    "aborted wave emitted non-negative route ids");
        }
        require(agpu.unreleased_count() == 0, "aborted epoch left unreleased published slots");
        agpu.begin(802, pairs); // next generation unblocked after abort
        check(cudaGraphExecDestroy(ge), "destroy abort graph exec");
        check(cudaGraphDestroy(g), "destroy abort graph");
        check(cudaStreamSynchronize(compute), "sync after abort gpu");
    }
}

enum class Stage { Full, GateUp, Down };

struct ProductFixture {
    ProductFixture(QType down_type, int tokens, std::mt19937& rng, cudaStream_t stream)
        : tokens(tokens), pairs(tokens * kTopK), stream(stream) {
        const auto gu_block = gguf_block_shape(QType::GGUF_Q4_K);
        const auto dn_block = gguf_block_shape(down_type);
        gu_row = std::int64_t(kLat / gu_block.elements) * gu_block.bytes;
        dn_row = std::int64_t(kWidth / dn_block.elements) * dn_block.bytes;
        gu_type = ninfer::ops::detail::gguf_type(QType::GGUF_Q4_K);
        dn_type = ninfer::ops::detail::gguf_type(down_type);
        for (int i = 0; i < kDistinct; ++i) {
            auto gu = random_blocks(QType::GGUF_Q4_K, 2 * kWidth, kLat, rng);
            auto dn = random_blocks(down_type, kLat, kWidth, rng);
            banks.emplace_back(gu.size() + 256);
            check(cudaMemset(banks.back().p, 0, banks.back().bytes), "zero GU tail");
            banks.back().copy_from_host(gu.data(), gu.size());
            banks.emplace_back(dn.size() + 256);
            check(cudaMemset(banks.back().p, 0, banks.back().bytes), "zero down tail");
            banks.back().copy_from_host(dn.data(), dn.size());
        }
        std::vector<const void*> table(2 * std::size_t(kExperts));
        for (int e = 0; e < kExperts; ++e) {
            table[e] = banks[2 * std::size_t(e % kDistinct)].p;
            table[kExperts + e] = banks[2 * std::size_t(e % kDistinct) + 1].p;
        }
        d_table = DeviceBuffer(table.size() * sizeof(void*));
        d_table.copy_from_host(table.data(), d_table.bytes);
        tables = static_cast<const void* const*>(d_table.p);
        gu_table = gguf::MoeTable{tables, gu_row, 2 * kWidth, kLat, true, false};
        dn_table = gguf::MoeTable{tables + kExperts, dn_row, kLat, kWidth, true, false};

        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<__nv_bfloat16> x(std::size_t(tokens) * kLat);
        for (int t = 0; t < tokens; ++t) {
            const float magnitude = t == tokens - 1 && tokens > 1 ? 3e4F : 1.0F;
            for (int i = 0; i < kLat; ++i) {
                x[std::size_t(t) * kLat + i] = __float2bfloat16(magnitude * normal(rng));
            }
        }
        ids.resize(pairs);
        weights.resize(pairs);
        std::uniform_real_distribution<float> unit(0.05F, 2.5F);
        for (int p = 0; p < pairs; ++p) {
            // Duplicates, negative padding and positive out-of-range padding.
            ids[p] = p % 7 == 6 ? -1 : (p % 11 == 10 ? kExperts + 3 : (p * 3 + p / 4) % kExperts);
            weights[p] = unit(rng);
        }
        d_x = DeviceBuffer(x.size() * 2);
        d_x.copy_from_host(x.data(), d_x.bytes);
        d_scale = DeviceBuffer(std::size_t(tokens) * 4);
        d_ids = DeviceBuffer(ids.size() * 4);
        d_ids.copy_from_host(ids.data(), d_ids.bytes);
        d_w = DeviceBuffer(weights.size() * 4);
        d_w.copy_from_host(weights.data(), d_w.bytes);
        K::guard_columns(static_cast<__nv_bfloat16*>(d_x.p), kLat, tokens,
                         static_cast<float*>(d_scale.p), stream);
        d_xq = DeviceBuffer(gguf::vector_activation_bytes(kLat, tokens));
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), kLat, tokens,
                                         nullptr, d_xq.p, stream,
                                         gguf::vector_activation_transposed(gu_type, tokens));
        d_routing = DeviceBuffer(gguf::moe_routing_bytes(kExperts, pairs));
        d_gu = DeviceBuffer(std::size_t(pairs) * 2 * kWidth * 4);
        d_mid = DeviceBuffer(std::size_t(pairs) * kWidth * 2);
        d_act = DeviceBuffer(gguf::vector_activation_bytes(kWidth, pairs));
        d_fixed = DeviceBuffer(std::size_t(tokens) * kLat * 8);
        check(cudaMemset(d_gu.p, 0, d_gu.bytes), "initial zero GU buffer");
    }

    void run_stage(const std::int32_t* active_ids, Stage stage, unsigned long long* fixed) {
        const auto routing = gguf::moe_sort_routes(active_ids, pairs, kExperts, d_routing.p, stream);
        const int max_active = std::min(pairs, kExperts);
        const int chunk = tokens <= 1 ? 1 : (tokens <= 2 ? 2 : (tokens <= 4 ? 4 : 8));
        if (stage != Stage::Down) {
            // No full d_gu memset per wave: moe_vector_product writes every active pair's rows at
            // its original pair index, and inactive rows are never read for active pairs.
            gguf::MoeOutput out;
            out.f32 = static_cast<float*>(d_gu.p);
            gguf::moe_vector_product(gu_type, gu_table, routing, max_active, kTopK, kTopK,
                                     d_xq.p, tokens, out, chunk, stream);
        }
        if (stage == Stage::GateUp) { return; }
        K::clamped_swiglu(static_cast<const float*>(d_gu.p), 2 * kWidth, pairs, kWidth,
                          10.0F, static_cast<const float*>(d_scale.p), kTopK,
                          static_cast<__nv_bfloat16*>(d_mid.p), kWidth, stream);
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_mid.p), kWidth,
                                         pairs, nullptr, d_act.p, stream,
                                         gguf::vector_activation_transposed(dn_type, pairs));
        gguf::MoeOutput out;
        out.weighted = fixed;
        out.weights = static_cast<const float*>(d_w.p);
        gguf::moe_vector_product(dn_type, dn_table, routing, max_active, 1, kTopK, d_act.p,
                                 pairs, out, chunk, stream);
    }

    void compare_products(const std::vector<std::int32_t>& mask,
                          const std::vector<float>& reference_gu,
                          const std::vector<std::uint16_t>& reference_mid) {
        std::vector<float> gu(reference_gu.size());
        std::vector<std::uint16_t> mid(reference_mid.size());
        d_gu.copy_to_host(gu.data(), d_gu.bytes);
        d_mid.copy_to_host(mid.data(), d_mid.bytes);
        for (int p = 0; p < pairs; ++p) {
            const int e = ids[p];
            if (e < 0 || e >= kExperts || !mask[e]) { continue; }
            for (int r = 0; r < 2 * kWidth; ++r) {
                const std::size_t at = std::size_t(p) * 2 * kWidth + r;
                require(std::memcmp(&gu[at], &reference_gu[at], sizeof(float)) == 0,
                        "per-wave gate/up product differs");
            }
            for (int r = 0; r < kWidth; ++r) {
                const std::size_t at = std::size_t(p) * kWidth + r;
                require(mid[at] == reference_mid[at], "per-wave clamped middle differs");
            }
        }
    }

    void run() {
        check(cudaMemsetAsync(d_fixed.p, 0, d_fixed.bytes, stream), "zero reference sums");
        run_stage(static_cast<const std::int32_t*>(d_ids.p), Stage::Full,
                  static_cast<unsigned long long*>(d_fixed.p));
        check(cudaStreamSynchronize(stream), "whole reference");
        std::vector<float> reference_gu(std::size_t(pairs) * 2 * kWidth);
        std::vector<std::uint16_t> reference_mid(std::size_t(pairs) * kWidth);
        std::vector<unsigned long long> reference_fixed(std::size_t(tokens) * kLat);
        d_gu.copy_to_host(reference_gu.data(), d_gu.bytes);
        d_mid.copy_to_host(reference_mid.data(), d_mid.bytes);
        d_fixed.copy_to_host(reference_fixed.data(), d_fixed.bytes);

        DeviceBuffer d_fixed_wave(d_fixed.bytes), d_fixed_expected(d_fixed.bytes);
        ReadyFirstGpu gpu(pairs, kExperts, 2);
        gpu.begin(100 + tokens, pairs);
        const auto masks_base = std::vector<std::vector<int>>{{0, 1, 2}, {3, 4}, {5, 6, 7}};
        const std::vector<int> order{2, 0, 1};

        // Eager whole-expert waves.
        check(cudaMemsetAsync(d_fixed_wave.p, 0, d_fixed_wave.bytes, stream), "zero eager sums");
        for (const int which : order) {
            std::vector<std::int32_t> mask(kExperts, 0);
            for (const int e : masks_base[std::size_t(which)]) { mask[e] = 1; }
            const std::uint32_t slot = std::uint32_t(which % 2);
            gpu.begin(2000 + tokens * 10 + which, pairs);
            require(gpu.publish(slot, mask.data(), nullptr, gpu.generation()), "wave publish");
            require(gpu.wait(slot, stream), "wave wait");
            gpu.filter(static_cast<const std::int32_t*>(d_ids.p), stream, slot);
            run_stage(gpu.filtered_ids(slot), Stage::Full,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            gpu.retire(slot, stream);
            compare_products(mask, reference_gu, reference_mid);
            gpu.release(slot);
        }
        std::vector<unsigned long long> wave_fixed(reference_fixed.size());
        d_fixed_wave.copy_to_host(wave_fixed.data(), d_fixed_wave.bytes);
        require(wave_fixed == reference_fixed, "eager reordered wave fixed sums differ");

        // Eager GateUp/Down split opt-in stages (one-expert/one-outstanding discipline).
        check(cudaMemsetAsync(d_fixed_wave.p, 0, d_fixed_wave.bytes, stream), "zero split sums");
        for (const int which : order) {
            std::vector<std::int32_t> mask(kExperts, 0);
            for (const int e : masks_base[std::size_t(which)]) { mask[e] = 1; }
            const std::uint32_t slot = std::uint32_t(which % 2);
            gpu.begin(3000 + tokens * 10 + which, pairs);
            require(gpu.publish(slot, mask.data(), nullptr, gpu.generation()), "split publish");
            require(gpu.wait(slot, stream), "split wait");
            gpu.filter(static_cast<const std::int32_t*>(d_ids.p), stream, slot);
            run_stage(gpu.filtered_ids(slot), Stage::GateUp,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            run_stage(gpu.filtered_ids(slot), Stage::Down,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            gpu.retire(slot, stream);
            compare_products(mask, reference_gu, reference_mid);
            gpu.release(slot);
        }
        d_fixed_wave.copy_to_host(wave_fixed.data(), d_fixed_wave.bytes);
        require(wave_fixed == reference_fixed, "eager GateUp/Down split fixed sums differ");

        // ONE cudaGraphExec_t for 2 fixed Full wave slots, replayed 4 times with new masks
        // (including partial wave coverage and all-empty slots). Narrow vector products only.
        ReadyFirstGpu ggpu(pairs, kExperts, 2);
        ggpu.begin(900 + tokens, pairs);
        check(cudaStreamSynchronize(stream), "sync before product graph capture");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture product graph");
        for (std::uint32_t w = 0; w < 2; ++w) {
            (void)ggpu.wait(w, stream);
            ggpu.filter(static_cast<const std::int32_t*>(d_ids.p), stream, w);
            run_stage(ggpu.filtered_ids(w), Stage::Full,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            ggpu.retire(w, stream);
        }
        cudaGraph_t g = nullptr;
        check(cudaStreamEndCapture(stream, &g), "end capture product graph");
        cudaGraphExec_t ge = nullptr;
        check(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate product graph");

        const std::vector<std::vector<int>> reps_mask0{{0, 1, 2, 3}, {4, 5}, {0, 3}, {}};
        const std::vector<std::vector<int>> reps_mask1{{4, 5, 6, 7}, {0, 6, 7}, {3, 7}, {}};
        for (int rep = 0; rep < 4; ++rep) {
            std::vector<std::int32_t> m0(kExperts, 0), m1(kExperts, 0), union_mask(kExperts, 0);
            for (int e : reps_mask0[std::size_t(rep)]) { m0[e] = 1; union_mask[e] = 1; }
            for (int e : reps_mask1[std::size_t(rep)]) {
                require(m0[e] == 0, "graph wave masks overlap");
                m1[e] = 1;
                union_mask[e] = 1;
            }
            // Expected reference from whole-call path restricted to the union mask.
            std::vector<std::int32_t> ref_ids(ids.size(), -1);
            for (int p = 0; p < pairs; ++p) {
                const int e = ids[p];
                if (e >= 0 && e < kExperts && union_mask[e]) { ref_ids[p] = e; }
            }
            DeviceBuffer d_ref_ids(ref_ids.size() * 4);
            d_ref_ids.copy_from_host(ref_ids.data(), d_ref_ids.bytes);
            check(cudaMemsetAsync(d_fixed_expected.p, 0, d_fixed_expected.bytes, stream), "zero exp");
            run_stage(static_cast<const std::int32_t*>(d_ref_ids.p), Stage::Full,
                      static_cast<unsigned long long*>(d_fixed_expected.p));
            std::vector<unsigned long long> expected_fixed(reference_fixed.size());
            check(cudaMemcpy(expected_fixed.data(), d_fixed_expected.p, d_fixed_expected.bytes,
                             cudaMemcpyDeviceToHost), "read expected sums");

            ggpu.begin(std::uint64_t(950 + tokens * 10 + rep), pairs);
            check(cudaMemsetAsync(d_fixed_wave.p, 0, d_fixed_wave.bytes, stream), "zero graph sums");
            const auto gen = ggpu.generation();
            const auto seq = ggpu.sequence();
            require(ggpu.publish_sequence(0, m0.data(), gen, seq), "graph wave 0 publish");
            check(cudaGraphLaunch(ge, stream), "launch product graph");
            check(cudaEventRecord(ev_local.event, stream), "record product graph event");
            require(ggpu.publish_sequence(1, m1.data(), gen, seq), "graph wave 1 publish late");
            require(wait_event_bounded(ev_local.event, std::chrono::milliseconds(15000)),
                    "product graph replay timed out");
            check(cudaStreamSynchronize(stream), "sync product graph");

            d_fixed_wave.copy_to_host(wave_fixed.data(), d_fixed_wave.bytes);
            require(wave_fixed == expected_fixed, "graph replay wave fixed sums differ from reference");
            for (std::uint32_t w = 0; w < 2; ++w) {
                require(ggpu.try_release_retired(w), "product graph wave not retired/released");
            }
        }
        // Per-pair GU and middle bitwise check on the full-coverage rep (rep 0+1 union covers 0..7):
        // re-run full coverage and compare every active pair against whole-call reference.
        {
            std::vector<std::int32_t> full_a(kExperts, 0), full_b(kExperts, 0);
            for (int e = 0; e < 4; ++e) { full_a[e] = 1; }
            for (int e = 4; e < kExperts; ++e) { full_b[e] = 1; }
            ggpu.begin(3000 + tokens, pairs);
            const auto gen = ggpu.generation();
            const auto seq = ggpu.sequence();
            require(ggpu.publish_sequence(0, full_a.data(), gen, seq), "full graph publish 0");
            check(cudaMemsetAsync(d_gu.p, 0, d_gu.bytes, stream), "zero gu for graph compare");
            check(cudaGraphLaunch(ge, stream), "launch full product graph");
            require(ggpu.publish_sequence(1, full_b.data(), gen, seq), "full graph publish 1");
            check(cudaStreamSynchronize(stream), "sync full product graph");
            std::vector<std::int32_t> all_mask(kExperts, 1);
            compare_products(all_mask, reference_gu, reference_mid);
            for (std::uint32_t w = 0; w < 2; ++w) {
                require(ggpu.try_release_retired(w), "full product graph wave not retired/released");
            }
        }
        check(cudaGraphExecDestroy(ge), "destroy product graph exec");
        check(cudaGraphDestroy(g), "destroy product graph");
        check(cudaStreamSynchronize(stream), "final fixture stream sync");
    }

    static constexpr int kLat = 1536, kWidth = 1536, kTopK = 4, kExperts = 8, kDistinct = 4;
    int tokens = 0, pairs = 0;
    cudaStream_t stream = nullptr;
    std::int64_t gu_row = 0, dn_row = 0;
    gguf::GgmlType gu_type{}, dn_type{};
    std::vector<DeviceBuffer> banks;
    DeviceBuffer d_table, d_x, d_scale, d_ids, d_w, d_xq, d_routing, d_gu, d_mid, d_act, d_fixed;
    const void* const* tables = nullptr;
    gguf::MoeTable gu_table{}, dn_table{};
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    EventGuard ev_local;
};

void test_products(QType down_type, int tokens, std::mt19937& rng, cudaStream_t stream) {
    ProductFixture fixture(down_type, tokens, rng, stream);
    fixture.run();
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP ready-first CUDA fixture: no device\n";
        return 77;
    }
    try {
        cudaStream_t compute = nullptr;
        check(cudaStreamCreate(&compute), "compute stream");
        test_wave_protocol(compute);
        std::mt19937 rng(20261226);
        for (int tokens = 1; tokens <= 8; ++tokens) {
            test_products(QType::GGUF_Q4_K, tokens, rng, compute);
            test_products(QType::GGUF_Q6_K, tokens, rng, compute);
        }
        check(cudaStreamDestroy(compute), "compute stream destroy");
        std::cout << "PASS ready-first CUDA multi-replay/abort/failure protocol and Q4_K/Q6_K wave parity\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL ready-first CUDA fixture: " << error.what() << '\n';
        return 1;
    }
}
