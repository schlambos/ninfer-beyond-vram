// Track T3 CUDA regression test for ExpertDelivery prompt isolation, demote reserve protection,
// sweep_plan_layer transient isolation, prompt cancellation, empty-cache free-fill, all-busy /
// all-pending safety, two size-class pools, and untagged fallback.
//
// STATUS: AUTHORED ONLY / UNRUN ON T3 (Track T3 performs no GPU workloads or full CUDA builds;
// registered in evidence-m5-t3/integration-only.patch against tests/cmake/CoreTests.cmake).
// Uses only public APIs present on exp/hy41-m5-t3 (no ExpertPhase dependency required to compile).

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

// 1. Hostile wide prompt + sweep_plan_layer must preserve warm decode slots (0 settle evictions)
//    and never crash across host and disk fixtures and two size-class pools.
void test_hostile_wide_and_sweep_isolation(DeviceContext& dev, bool disk,
                                           const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(disk, dir);
    // ~4 slots per layer * 2 pools -> tight cache forcing contention.
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/0);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 100 - e * 10; }
    }
    del.prime(&profile);

    // Warm decode residency for experts 0..3 across all layers.
    for (int p = 0; p < 6; ++p) {
        for (int l = 0; l < kLayers; ++l) {
            check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis);
        }
    }
    const auto before = del.stats();

    // Hostile unrelated wide prompt (experts 8..15 repeated heavily) inside prompt_phase.
    del.prompt_phase(true);
    std::vector<std::int32_t> wide_ids;
    for (int r = 0; r < 16; ++r) {
        for (int e = 8; e < 16; ++e) { wide_ids.push_back(e); }
    }
    for (int l = 0; l < kLayers; ++l) {
        check_ids(del, dev, l, wide_ids, d_ids, d_fail, d_vis);
    }

    // Exercise sweep_plan_layer + sweep_load_chunk on unrelated experts 8..15.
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

    // Immediate decode return to topic A (0..3) must hit with zero evictions caused by prompt.
    const auto after_pf = del.stats();
    for (int l = 0; l < kLayers; ++l) {
        check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis);
    }
    const auto after_dec = del.stats();
    if (after_dec.evictions != before.evictions || after_dec.pair_hits - after_pf.pair_hits != kLayers * 4) {
        throw std::runtime_error("hostile wide/sweep evicted warm decode slots (disk=" +
                                 std::to_string(disk) + " ev_before=" +
                                 std::to_string(before.evictions) + " ev_after=" +
                                 std::to_string(after_dec.evictions) + ")");
    }
    std::printf("PASS hostile_wide_and_sweep_isolation (%s)\n", disk ? "disk" : "host");
}

// 2. Empty initial cache + wide prompt fills opportunistically without crash; prompt cancellation
//    (invalidate()) clears prompt state and returns clean tables for subsequent decode.
void test_empty_cache_and_cancel(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    TwoPoolFixture fix(false, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/2);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    del.prompt_phase(true);
    std::vector<std::int32_t> wide_ids;
    for (int r = 0; r < 8; ++r) {
        for (int e = 4; e < 12; ++e) { wide_ids.push_back(e); }
    }
    for (int l = 0; l < kLayers; ++l) {
        check_ids(del, dev, l, wide_ids, d_ids, d_fail, d_vis);
    }
    // Cancel mid-prompt via invalidate().
    del.invalidate();
    del.prompt_phase(false);
    for (int l = 0; l < kLayers; ++l) {
        check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis);
    }
    std::printf("PASS empty_cache_and_cancel\n");
}

// 3. Fallback when neither ExpertPhase tag is passed (wide vs narrow auto-detection still safe
//    and never crashes) + Legacy env override still works cleanly.
void test_untagged_fallback_and_legacy_override(DeviceContext& dev,
                                                const std::filesystem::path& dir) {
    set_env("NINFER_TIER_PROMPT_POLICY", "legacy");
    TwoPoolFixture fix(false, dir);
    auto opts = make_t3_options(4ULL << 20, /*bank_slots=*/8, /*demote_reserve=*/0);
    opts.tier.prompt_scale = 0.0F; // verifies T3 Legacy prompt_scale=0 fix end-to-end
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);
    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 50; }
    }
    del.prime(&profile);
    std::vector<std::int32_t> wide_ids;
    for (int r = 0; r < 12; ++r) {
        for (int e = 8; e < 16; ++e) { wide_ids.push_back(e); }
    }
    for (int l = 0; l < kLayers; ++l) {
        check_ids(del, dev, l, wide_ids, d_ids, d_fail, d_vis);
    }
    const auto st_before = del.stats();
    for (int l = 0; l < kLayers; ++l) {
        check_ids(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis);
    }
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
        test_empty_cache_and_cancel(dev, path);
        test_untagged_fallback_and_legacy_override(dev, path);
        std::printf("PASS ninfer_t3_cache_delivery_test\n");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "FAIL: %s\n", err.what());
        return 1;
    }
}
