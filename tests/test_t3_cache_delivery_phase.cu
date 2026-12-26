// Track T3 CUDA regression test for the parts of the policy that need the integration patch:
// explicit phase tagging, the semantic phase of a wide decode call inside post(), and the
// acceptance-driven speculative journal.
//
// STATUS: AUTHORED ONLY / UNRUN ON T3. This file needs
// evidence-m5-t3/correction-1/integration-only.patch (ExpertDelivery::Phase, begin()'s phase
// argument, spec_begin() and spec_commit()); it does not compile against exp/hy41-m5-t3 alone.
// tests/test_t3_cache_delivery.cu covers everything the branch's own API can express.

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
constexpr std::uint64_t kDownLarge = 114688;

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

struct Fixture {
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    std::vector<ExpertDeliveryLayer> layers;
    std::vector<std::filesystem::path> paths;

    static std::uint64_t down_bytes(int l) { return l < 2 ? kDownSmall : kDownLarge; }

    explicit Fixture(const std::filesystem::path&) {
        for (int l = 0; l < kLayers; ++l) {
            ExpertDeliveryLayer layer;
            layer.aliases = {{0, 0}, {0, kGu / 2}, {0, 0}, {1, 0}};
            const std::uint64_t db = down_bytes(l);
            std::array<std::byte*, 2> host{};
            for (int b = 0; b < 2; ++b) {
                pinned.push_back(std::make_unique<PinnedHostBuffer>(kExperts * (b ? db : kGu)));
                host[b] = static_cast<std::byte*>(pinned.back()->data());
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
                    auto* dst = host[b] + std::uint64_t(e) * blob.bytes;
                    std::memcpy(dst, data.data(), data.size());
                    blob.pinned = dst;
                    blob.pinned_region = reinterpret_cast<std::uintptr_t>(host[b]);
                    expert.push_back(std::move(blob));
                }
                layer.experts.push_back(std::move(expert));
            }
            layers.push_back(std::move(layer));
        }
    }
};

ExpertDeliveryOptions make_options() {
    ExpertDeliveryOptions opts;
    opts.pair_capacity = kPairs;
    opts.top_k = 4;
    opts.cache_bytes = 4ULL << 20;
    opts.staging_bytes = 2ULL << 20;
    opts.banks = 2;
    opts.bank_slots = 8;
    opts.decode_scratch_bank = true;
    opts.lend_banks = false;
    opts.demote_reserve = 0;
    opts.tier.every = 1;
    opts.tier.swaps = 0;
    opts.tier.decay = 0.95F;
    opts.tier.gain_ratio = 1.20F;
    opts.tier.min_gain = 1.50F;
    opts.tier.min_count = 1.0F;
    opts.tier.seed_scale = 0.05F;
    opts.tier.prompt_scale = 0.35F;
    opts.tier.lru_ties = true;
    opts.tier.prompt_policy = ExpertTierOptions::PromptPolicy::Isolate;
    opts.tier.recent_protect_passes = 8;
    opts.tier.recent_protect_bonus = 1.0F;
    return opts;
}

void call(ExpertDelivery& del, DeviceContext& dev, int layer, const std::vector<std::int32_t>& ids,
          DeviceBuffer& d_ids, DeviceBuffer& d_fail, DeviceBuffer& d_vis,
          ExpertDelivery::Phase phase = ExpertDelivery::Phase::Auto) {
    d_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    d_fail.fill();
    d_vis.fill();
    auto c = del.begin(std::size_t(layer), static_cast<const std::int32_t*>(d_ids.p),
                       std::uint32_t(ids.size()), dev.stream, {}, phase);
    del.await(dev.stream);
    verify_experts<<<int(ids.size()), 128, 0, dev.stream>>>(
        del.tables(std::size_t(layer)), c.cached_ids, int(ids.size()), layer,
        Fixture::down_bytes(layer), static_cast<unsigned long long*>(d_fail.p),
        static_cast<unsigned long long*>(d_vis.p));
    verify_experts<<<int(ids.size()), 128, 0, dev.stream>>>(
        del.tables(std::size_t(layer)), c.missing_ids, int(ids.size()), layer,
        Fixture::down_bytes(layer), static_cast<unsigned long long*>(d_fail.p),
        static_cast<unsigned long long*>(d_vis.p));
    CUDA_CHECK(cudaStreamSynchronize(dev.stream));
    unsigned long long bad = 0, vis = 0;
    d_fail.copy_to_host(&bad, sizeof(bad));
    d_vis.copy_to_host(&vis, sizeof(vis));
    if (bad != 0 || vis != ids.size()) {
        throw std::runtime_error("verify_experts mismatch layer=" + std::to_string(layer));
    }
}

// A tagged narrow prompt tail must leave the persistent decode counts alone; the same routes
// tagged decode must move them. The observable is cache residency: an expert the tier has learned
// can be admitted on a later miss, one it has not cannot.
void test_tagged_narrow_tail(DeviceContext& dev, const std::filesystem::path& dir) {
    Fixture fix(dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options());
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 100; }
    }
    del.prime(&profile);
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < kLayers; ++l) {
            call(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
        }
    }

    // Eight narrow prompt tails on unrelated experts, explicitly tagged prefill.
    del.prompt_phase(true);
    for (int p = 0; p < 8; ++p) {
        for (int l = 0; l < kLayers; ++l) {
            call(del, dev, l, {8, 9, 10, 11}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Prefill);
        }
    }
    del.prompt_phase(false);

    const auto before = del.stats();
    // The tail's experts were never learned, so a decode call routing them still misses them and
    // the warm slots stay: zero evictions.
    for (int l = 0; l < kLayers; ++l) {
        call(del, dev, l, {8, 9}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
    }
    const auto after = del.stats();
    if (after.evictions != before.evictions) {
        throw std::runtime_error("a tagged narrow prompt tail evicted a warm decode slot");
    }
    std::printf("PASS tagged_narrow_tail\n");
}

// An explicitly tagged wide decode call must not become a prompt observation inside post(): the
// tier's prompt() path is gated by the call's phase, not by call_cpu_operands.
void test_tagged_wide_decode_is_not_a_prompt(DeviceContext& dev, const std::filesystem::path& dir) {
    Fixture fix(dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options());
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 100; }
    }
    del.prime(&profile);
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < kLayers; ++l) {
            call(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
        }
    }
    const auto before = del.stats();

    // No prompt session is open, and the wide call is tagged decode.
    std::vector<std::int32_t> wide;
    for (int r = 0; r < 16; ++r) {
        for (int e = 8; e < 16; ++e) { wide.push_back(e); }
    }
    for (int l = 0; l < kLayers; ++l) {
        call(del, dev, l, wide, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
    }
    if (del.stats().evictions != before.evictions) {
        throw std::runtime_error("a tagged wide decode call was treated as a prompt observation");
    }
    std::printf("PASS tagged_wide_decode_is_not_a_prompt\n");
}

// A speculative round learns only the columns the verifier committed: the rejected columns' experts
// stay unlearned, so a later decode call still misses them, and the committed columns' experts are
// learned exactly as a plain decode call would have learned them.
void test_rejected_speculative_rows(DeviceContext& dev, const std::filesystem::path& dir) {
    Fixture fix(dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options());
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 100; }
    }
    del.prime(&profile);
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < kLayers; ++l) {
            call(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
        }
    }

    // One request row of three columns, four pairs a column (top_k): column 0 is the anchor,
    // columns 1 and 2 are drafts the verifier rejects.
    const std::vector<ExpertTier::SpecRow> rows{{0, 3}};
    if (!del.spec_begin(rows, 4)) { throw std::runtime_error("spec_begin refused a small round"); }
    const std::vector<std::int32_t> round_ids = {0, 1, 2, 3, /* column 0, committed   */
                                                 8, 9, 10, 11, /* column 1, rejected   */
                                                 12, 13, 14, 15 /* column 2, rejected   */};
    for (int l = 0; l < kLayers; ++l) {
        call(del, dev, l, round_ids, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Speculative);
    }
    const auto before = del.stats();
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto after = del.stats();

    // Nothing was admitted while the round was unverified, and committing the anchor's column
    // alone must not evict a warm slot either.
    if (after.evictions != before.evictions) {
        throw std::runtime_error("a speculative round evicted a warm decode slot");
    }
    // The rejected columns' experts were never learned: a decode call routing them still misses.
    for (int l = 0; l < kLayers; ++l) {
        call(del, dev, l, {8, 9}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
    }
    if (del.stats().evictions != before.evictions) {
        throw std::runtime_error("a rejected speculative column moved the cache");
    }
    std::printf("PASS rejected_speculative_rows\n");
}

// Verifier failure and cancellation: a round whose acceptance never arrives must learn nothing.
void test_unreported_speculative_round(DeviceContext& dev, const std::filesystem::path& dir) {
    Fixture fix(dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options());
    DeviceBuffer d_ids(kPairs * sizeof(std::int32_t)), d_fail(8), d_vis(8);

    std::vector<std::vector<std::uint64_t>> profile(kLayers, std::vector<std::uint64_t>(kExperts, 0));
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { profile[l][e] = 100; }
    }
    del.prime(&profile);
    for (int p = 0; p < 4; ++p) {
        for (int l = 0; l < kLayers; ++l) {
            call(del, dev, l, {0, 1, 2, 3}, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Decode);
        }
    }
    const auto before = del.stats();

    const std::vector<ExpertTier::SpecRow> rows{{0, 2}};
    if (!del.spec_begin(rows, 4)) { throw std::runtime_error("spec_begin refused a small round"); }
    const std::vector<std::int32_t> round_ids = {8, 9, 10, 11, 12, 13, 14, 15};
    for (int l = 0; l < kLayers; ++l) {
        call(del, dev, l, round_ids, d_ids, d_fail, d_vis, ExpertDelivery::Phase::Speculative);
    }
    // No spec_commit(): the round failed or was cancelled.
    // A later round supersedes it; nothing from the abandoned one may ever be learned.
    if (!del.spec_begin(rows, 4)) { throw std::runtime_error("spec_begin refused a second round"); }
    del.spec_commit(std::vector<std::uint32_t>{0});
    if (del.stats().evictions != before.evictions) {
        throw std::runtime_error("an unreported speculative round moved the cache");
    }
    std::printf("PASS unreported_speculative_round\n");
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer-t3-cache-delivery-phase-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::filesystem::remove_all(p); }
    } cleanup{path};
    try {
        DeviceContext dev(0);
        test_tagged_narrow_tail(dev, path);
        test_tagged_wide_decode_is_not_a_prompt(dev, path);
        test_rejected_speculative_rows(dev, path);
        test_unreported_speculative_round(dev, path);
        std::printf("PASS ninfer_t3_cache_delivery_phase_test\n");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "FAIL: %s\n", err.what());
        return 1;
    }
}
