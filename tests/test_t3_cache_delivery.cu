// Track T3 CUDA regression test for ExpertDelivery: prompt isolation, demote-reserve protection,
// sweep_plan_layer isolation, real request cancellation (no invalidate()), prompt-followed-by-
// prompt, all-busy / no-free-slot safety, two size-class pools, recovery after a cancelled prompt,
// and the untagged fallback.
//
// STATUS: AUTHORED ONLY / UNRUN ON T3 (Track T3 performs no GPU workloads or full CUDA builds).
// Registered by evidence-m5-t3/correction-1/integration-only.patch against tests/cmake/CoreTests.cmake.
// Uses only the public API present on exp/hy41-m5-t3: begin() has no phase argument here, so the
// tagged narrow-tail, semantic-phase and rejected-route fixtures live in
// tests/test_t3_cache_delivery_phase.cu, which needs the integration patch to compile.
//
// The predecessor's fixture established cancellation by calling invalidate(). invalidate() is a
// full cache reset and is not what ordinary serving cancellation does, so the cancellation cases
// here leave the cache alone and exercise the lifecycle the engine actually has: a prompt session
// that is opened and then simply never closed.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/expert_tier.h"
#include "core/pinned_memory.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kLayers = 4;
constexpr int kExperts = 16;
constexpr int kPairs = 256;
constexpr int kTail = 512;
constexpr std::uint64_t kGu = 131072;
constexpr std::uint64_t kDownSmall = 98304;
constexpr std::uint64_t kDownLarge = 114688; // distinct pool 1 size class (layers 0, 1 vs 2, 3)

__host__ __device__ unsigned char signature(int layer, int expert, int blob, std::uint64_t at) {
    auto x = std::uint32_t(at) * 0x27d4eb2du ^ std::uint32_t(layer + 1) * 0x9e3779b1u ^
             std::uint32_t(expert + 1) * 0x85ebca77u ^ std::uint32_t(blob + 1) * 0xc2b2ae3du;
    x ^= x >> 15;
    return static_cast<unsigned char>(x);
}

__global__ void verify_experts(const void* const* table, const std::int32_t* ids, int pairs,
                               int layer, std::uint64_t down_bytes,
                               unsigned long long* failures, unsigned long long* visited) {
    const int p = blockIdx.x;
    if (p >= pairs || ids[p] < 0) { return; }
    const int e = ids[p];
    if (threadIdx.x == 0) { atomicAdd(visited, 1ULL); }
    for (int b = 0; b < 2; ++b) {
        const auto* data = static_cast<const unsigned char*>(table[(b ? 3 : 2) * kExperts + e]);
        if (!data) {
            if (threadIdx.x == 0) { atomicAdd(failures, 1ULL); }
            continue;
        }
        const std::uint64_t bytes = b ? down_bytes : kGu;
        for (std::uint64_t i = threadIdx.x; i < bytes; i += blockDim.x) {
            if (data[i] != signature(layer, e, b, i)) { atomicAdd(failures, 1ULL); }
        }
        for (int i = threadIdx.x; i < kTail; i += blockDim.x) {
            const unsigned char v = data[bytes + i];
            if (v && (e + 1 == kExperts || v != signature(layer, e + 1, b, i))) {
                atomicAdd(failures, 1ULL);
            }
        }
    }
}

struct TwoPoolFixture {
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    std::vector<ExpertDeliveryLayer> layers;
    std::vector<std::filesystem::path> paths;

    static std::uint64_t down_bytes(int l) { return l < 2 ? kDownSmall : kDownLarge; }

    TwoPoolFixture(bool disk, const std::filesystem::path& dir) {
        std::array<std::ofstream, 2> out;
        if (disk) {
            for (int i = 0; i < 2; ++i) {
                paths.push_back(dir / ("t3-part-" + std::to_string(i)));
                out[i].open(paths[i], std::ios::binary);
                if (!out[i]) { throw std::runtime_error("t3 fixture open failed"); }
            }
        }
        std::uint64_t off[2]{};
        for (int l = 0; l < kLayers; ++l) {
            ExpertDeliveryLayer layer;
            layer.aliases = {{0, 0}, {0, kGu / 2}, {0, 0}, {1, 0}};
            const std::uint64_t db = down_bytes(l);
            std::array<std::byte*, 2> host{};
            if (!disk) {
                for (int b = 0; b < 2; ++b) {
                    pinned.push_back(std::make_unique<PinnedHostBuffer>(kExperts * (b ? db : kGu)));
                    host[b] = static_cast<std::byte*>(pinned.back()->data());
                }
            }
            for (int e = 0; e < kExperts; ++e) {
                std::vector<ExpertBlob> expert;
                for (int b = 0; b < 2; ++b) {
                    ExpertBlob blob;
                    blob.bytes = b ? db : kGu;
                    blob.zero_tail = kTail;
                    std::vector<unsigned char> data(blob.bytes);
                    for (std::uint64_t i = 0; i < blob.bytes; ++i) {
                        data[i] = signature(l, e, b, i);
                    }
                    if (disk) {
                        const auto split = blob.bytes / 2;
                        out[0].write(reinterpret_cast<const char*>(data.data()), split);
                        out[1].write(reinterpret_cast<const char*>(data.data() + split),
                                     blob.bytes - split);
                        blob.extents = {{0, off[0], split}, {1, off[1], blob.bytes - split}};
                        off[0] += split;
                        off[1] += blob.bytes - split;
                    } else {
                        auto* dst = host[b] + std::uint64_t(e) * blob.bytes;
                        std::memcpy(dst, data.data(), data.size());
                        blob.pinned = dst;
                        blob.pinned_region = reinterpret_cast<std::uintptr_t>(host[b]);
                    }
                    expert.push_back(std::move(blob));
                }
                layer.experts.push_back(std::move(expert));
            }
            layers.push_back(std::move(layer));
        }
    }
};

void check_ids(ExpertDelivery& del, DeviceContext& dev, int layer,
               const std::vector<std::int32_t>& ids, DeviceBuffer& d_ids,
               DeviceBuffer& d_fail, DeviceBuffer& d_vis) {
    d_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    d_fail.fill();
    d_vis.fill();
    auto call = del.begin(std::size_t(layer), static_cast<const std::int32_t*>(d_ids.p),
                          std::uint32_t(ids.size()), dev.stream);
    del.await(dev.stream);
    verify_experts<<<int(ids.size()), 128, 0, dev.stream>>>(
        del.tables(std::size_t(layer)), call.cached_ids, int(ids.size()), layer,
        TwoPoolFixture::down_bytes(layer), static_cast<unsigned long long*>(d_fail.p),
        static_cast<unsigned long long*>(d_vis.p));
    verify_experts<<<int(ids.size()), 128, 0, dev.stream>>>(
        del.tables(std::size_t(layer)), call.missing_ids, int(ids.size()), layer,
        TwoPoolFixture::down_bytes(layer), static_cast<unsigned long long*>(d_fail.p),
        static_cast<unsigned long long*>(d_vis.p));
    CUDA_CHECK(cudaStreamSynchronize(dev.stream));
    unsigned long long bad = 0, vis = 0;
    d_fail.copy_to_host(&bad, sizeof(bad));
    d_vis.copy_to_host(&vis, sizeof(vis));
    if (bad != 0 || vis != ids.size()) {
        throw std::runtime_error("verify_experts mismatch layer=" + std::to_string(layer) +
                                 " bad=" + std::to_string(bad) + " vis=" + std::to_string(vis));
    }
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); }
    else { unsetenv(name); }
#endif
}

ExpertDeliveryOptions make_t3_options(std::uint64_t cache_bytes, std::uint32_t bank_slots = 4,
                                      std::uint32_t demote_reserve = 0) {
    ExpertDeliveryOptions opts;
    opts.pair_capacity = kPairs;
    opts.top_k = 4;
    opts.cache_bytes = cache_bytes;
    opts.staging_bytes = 2ULL << 20;
    opts.banks = 2;
    opts.bank_slots = bank_slots;
    opts.decode_scratch_bank = true;
    opts.lend_banks = false;
    opts.demote_reserve = demote_reserve;
    opts.tier.every = 1;
    opts.tier.swaps = 0;
    opts.tier.decay = 0.95F;
    opts.tier.gain_ratio = 1.20F;
    opts.tier.min_gain = 1.50F;
    opts.tier.min_count = 1.0F;
    opts.tier.seed_scale = 0.05F;
    opts.tier.prompt_scale = 0.35F;
    opts.tier.lru_ties = true;
    return opts;
}

std::vector<std::int32_t> repeat(int from, int to, int rows) {
    std::vector<std::int32_t> ids;
    for (int r = 0; r < rows; ++r) {
        for (int e = from; e < to; ++e) { ids.push_back(e); }
    }
    return ids;
}

// 1. A hostile wide prompt and a sweep inside a bracketed prompt session must preserve warm decode
//    slots (zero evictions), on host and disk fixtures and two size-class pools.
void test_hostile_wide_and_sweep_isolation(DeviceContext& dev, bool disk,
                                           const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(disk, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/0);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 100 - e * 10; }
    }
    del.prime(&profile);

    for (int p = 0; p < 6; ++p) {
        for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    }
    const auto before = del.stats();

    del.prompt_phase(true);
    const auto wide_ids = repeat(8, 16, 16);
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, wide_ids, d_ids, d_fail, d_vis); }

    del.sweep_prepare(dev.stream, true);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<std::int32_t> mask;
        std::vector<std::vector<std::int32_t>> chunks;
        del.sweep_plan_layer(std::size_t(l), wide_ids.data(), wide_ids.size(), mask, chunks);
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            cudaEvent_t ready = nullptr;
            (void)del.sweep_load_chunk(std::size_t(l), int(c & 1), chunks[c], nullptr, ready, false);
            if (ready) { CUDA_CHECK(cudaStreamWaitEvent(dev.stream, ready, 0)); }
        }
    }
    del.sweep_finish(dev.stream);
    del.prompt_phase(false);

    const auto after_pf = del.stats();
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    const auto after_dec = del.stats();
    if (after_dec.evictions != before.evictions ||
        after_dec.pair_hits - after_pf.pair_hits != std::uint64_t(kLayers * 4)) {
        throw std::runtime_error("hostile wide/sweep evicted warm decode slots (disk=" +
                                 std::to_string(disk) + " ev_before=" +
                                 std::to_string(before.evictions) + " ev_after=" +
                                 std::to_string(after_dec.evictions) + ")");
    }
    std::printf("PASS hostile_wide_and_sweep_isolation (%s)\n", disk ? "disk" : "host");
}

// 2. Ordinary serving cancellation: a prompt session is opened, one chunk runs, and the request
//    ends without prompt_phase(false) and without invalidate(). The next committed decode call
//    must retire the session, and the warm decode slots must still be there.
void test_cancellation_without_invalidate(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(false, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/0);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 90; }
    }
    del.prime(&profile);
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    }
    const auto before = del.stats();

    // Chunk one of a multi-chunk prompt, then the request is cancelled between chunks.
    del.prompt_phase(true);
    const auto hostile = repeat(8, 16, 8);
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, hostile, d_ids, d_fail, d_vis); }
    // No prompt_phase(false), no invalidate(): the engine simply never runs another chunk.

    // The next request's first committed decode call must heal the leaked session.
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    const auto after = del.stats();
    if (after.evictions != before.evictions) {
        throw std::runtime_error("a cancelled prompt evicted warm decode slots (ev_before=" +
                                 std::to_string(before.evictions) + " ev_after=" +
                                 std::to_string(after.evictions) + ")");
    }
    // A later prompt session must start clean, not on the cancelled request's transient counts.
    del.prompt_phase(true);
    del.prompt_phase(false);
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    if (del.stats().evictions != before.evictions) {
        throw std::runtime_error("a prompt after a cancelled prompt evicted warm decode slots");
    }
    std::printf("PASS cancellation_without_invalidate\n");
}

// 3. Prompt followed immediately by another unrelated prompt: the second session must not inherit
//    the first's transient state, and neither may touch the persistent decode counts.
void test_prompt_then_unrelated_prompt(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(false, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/0);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 90; }
    }
    del.prime(&profile);
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    }
    const auto before = del.stats();

    for (int round = 0; round < 3; ++round) {
        del.prompt_phase(true);
        const auto a = repeat(8, 12, 8);
        for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, a, d_ids, d_fail, d_vis); }
        del.prompt_phase(false);
        // Immediately, an unrelated prompt, with no decode in between.
        del.prompt_phase(true);
        const auto b = repeat(12, 16, 8);
        for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, b, d_ids, d_fail, d_vis); }
        del.prompt_phase(false);
    }
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    if (del.stats().evictions != before.evictions) {
        throw std::runtime_error("back-to-back unrelated prompts evicted warm decode slots");
    }
    std::printf("PASS prompt_then_unrelated_prompt\n");
}

// 4. No free slots and all-busy victims: a call that routes every expert of a full cache must
//    neither evict nor admit, and an empty cache must fill opportunistically without a crash.
void test_no_free_slots_and_all_busy(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(false, dir);
    // A cache too small for every expert: the pools run out of free slots.
    auto opts = make_t3_options(1ULL << 20, /*bank_slots=*/4, /*demote_reserve=*/2);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    // Every expert of every layer, repeatedly: no victim the call does not route can exist.
    const auto everything = repeat(0, kExperts, 8);
    for (int pass = 0; pass < 4; ++pass) {
        for (int l = 0; l < kLayers; ++l) {
            check_ids(del, dev, l, everything, d_ids, d_fail, d_vis);
        }
    }
    const auto full = del.stats();
    // A call that routes everything again must move nothing: no slot it routes may be its victim.
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, everything, d_ids, d_fail, d_vis); }
    if (del.stats().evictions != full.evictions) {
        throw std::runtime_error("an all-busy call evicted a slot it routes");
    }
    std::printf("PASS no_free_slots_and_all_busy\n");
}

// 5. Empty initial cache plus a bracketed prompt fills opportunistically; an explicit invalidate()
//    still clears the prompt state and returns clean tables for the next decode.
void test_empty_cache_and_reset(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(false, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/2);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    del.prompt_phase(true);
    const auto wide_ids = repeat(4, 12, 8);
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, wide_ids, d_ids, d_fail, d_vis); }
    del.prompt_phase(false);
    del.invalidate();
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    // Repeated seed / reset / prime must restore the same state.
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 50; }
    }
    del.prime(&profile);
    del.prime(&profile);
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    std::printf("PASS empty_cache_and_reset\n");
}

// 6. Untagged fallback and the Legacy override still behave: with no prompt session open and no
//    tag, a narrow call is decode, and Legacy's prompt_scale=0 fix holds end to end.
void test_untagged_fallback_and_legacy_override(DeviceContext& dev,
                                                const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "legacy");
    TwoPoolFixture fix(false, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/0);
    opts.tier.prompt_scale = 0.0F;
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 50; }
    }
    del.prime(&profile);
    const auto wide_ids = repeat(8, 16, 12);
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, wide_ids, d_ids, d_fail, d_vis); }
    const auto st_before = del.stats();
    for (int l = 0; l < kLayers; ++l) { check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis); }
    if (del.stats().evictions != st_before.evictions) {
        throw std::runtime_error("legacy prompt_scale=0 with swaps=0 evicted warm slots");
    }
    set_env("NINFER_TIER_PROMPT_POLICY", nullptr);
    std::printf("PASS untagged_fallback_and_legacy_override\n");
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer-t3-cache-delivery-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::filesystem::remove_all(p); }
    } cleanup{path};
    try {
        DeviceContext dev(0);
        test_hostile_wide_and_sweep_isolation(dev, false, path);
        test_hostile_wide_and_sweep_isolation(dev, true, path);
        test_cancellation_without_invalidate(dev, path);
        test_prompt_then_unrelated_prompt(dev, path);
        test_no_free_slots_and_all_busy(dev, path);
        test_empty_cache_and_reset(dev, path);
        test_untagged_fallback_and_legacy_override(dev, path);
        std::printf("PASS ninfer_t3_cache_delivery_test\n");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "FAIL: %s\n", err.what());
        return 1;
    }
}
