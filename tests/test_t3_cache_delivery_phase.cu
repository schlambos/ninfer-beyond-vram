// Track T3 CUDA regression test for the parts of the policy that need the integration patch:
// explicit phase tagging, the semantic phase of a wide decode call inside post(), and the
// acceptance-driven speculative journal and its positive learning oracle.
//
// STATUS: AUTHORED ONLY / UNRUN ON T3. This file needs
// evidence-m5-t3/correction-2/integration-only.patch (ExpertDelivery::Phase, begin()'s phase
// argument, spec_begin()/spec_commit(), policy_snapshot(), and the sweep phase binding); it does
// not compile against exp/hy41-m5-t3 alone. tests/test_t3_cache_delivery.cu covers the independent
// cache-safety checks. test_t3_graph_key.cpp and tests/models/hy4_flash/test_t3_graph_phases_real.cpp
// cover graph-key composition and real same-width capture/replay respectively.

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

    Fixture(bool disk, const std::filesystem::path& dir) {
        std::array<std::ofstream, 2> out;
        if (disk) {
            for (int i = 0; i < 2; ++i) {
                paths.push_back(dir / ("t3-phase-part-" + std::to_string(i)));
                out[i].open(paths[i], std::ios::binary);
                if (!out[i]) { throw std::runtime_error("t3 phase fixture open failed"); }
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

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); }
    else { unsetenv(name); }
#endif
}

ExpertDeliveryOptions make_options(bool disk) {
    ExpertDeliveryOptions opts;
    opts.pair_capacity = kPairs;
    opts.top_k = 4;
    opts.cpu.products = nullptr;
    opts.trace = nullptr;
    // Large enough for preload_all(): the oracle then compares learning without physical
    // admissions or evictions confounding the result.
    opts.cache_bytes = 64ULL << 20;
    opts.staging_bytes = 2ULL << 20;
    opts.banks = 2;
    opts.bank_slots = 8;
    opts.decode_scratch_bank = true;
    opts.lend_banks = false;
    opts.demote_reserve = 0;
    opts.disk.direct = ExpertDirect::Off;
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
    (void)disk;
    return opts;
}

struct Buffers {
    DeviceBuffer ids{kPairs * sizeof(std::int32_t)};
    DeviceBuffer fail{8};
    DeviceBuffer visited{8};
};

void call(ExpertDelivery& del, DeviceContext& dev, int layer, const std::vector<std::int32_t>& ids,
          Buffers& b, ExpertDelivery::Phase phase = ExpertDelivery::Phase::Auto) {
    b.ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    b.fail.fill();
    b.visited.fill();
    auto c = del.begin(std::size_t(layer), static_cast<const std::int32_t*>(b.ids.p),
                       std::uint32_t(ids.size()), dev.stream, {}, phase);
    del.await(dev.stream);
    verify_experts<<<int(ids.size()), 128, 0, dev.stream>>>(
        del.tables(std::size_t(layer)), c.cached_ids, int(ids.size()), layer,
        Fixture::down_bytes(layer), static_cast<unsigned long long*>(b.fail.p),
        static_cast<unsigned long long*>(b.visited.p));
    verify_experts<<<int(ids.size()), 128, 0, dev.stream>>>(
        del.tables(std::size_t(layer)), c.missing_ids, int(ids.size()), layer,
        Fixture::down_bytes(layer), static_cast<unsigned long long*>(b.fail.p),
        static_cast<unsigned long long*>(b.visited.p));
    CUDA_CHECK(cudaStreamSynchronize(dev.stream));
    unsigned long long bad = 0, vis = 0;
    b.fail.copy_to_host(&bad, sizeof(bad));
    b.visited.copy_to_host(&vis, sizeof(vis));
    if (bad != 0 || vis != ids.size()) {
        throw std::runtime_error("verify_experts mismatch layer=" + std::to_string(layer) +
                                 " bad=" + std::to_string(bad) + " vis=" + std::to_string(vis));
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

float count(const ExpertPolicySnapshot& s, int layer, int expert) {
    return s.counts.at(s.layer_offsets.at(std::size_t(layer)) + std::size_t(expert));
}

float host_score(const ExpertPolicySnapshot& s, int layer, int expert) {
    return s.host_scores.at(s.layer_offsets.at(std::size_t(layer)) + std::size_t(expert));
}

const std::vector<std::int32_t>& committed_ids() {
    static const std::vector<std::int32_t> ids{0, 1, 1, 2};
    return ids;
}

// Three columns of four pairs. Only column zero is committed in the positive oracle. Six
// distinct experts keep every call narrow in the 16-expert fixture (2 * 6 < 16), while repeated
// IDs make the multiplicity check nontrivial.
const std::vector<std::int32_t>& round_ids() {
    static const std::vector<std::int32_t> ids{
        0, 1, 1, 2, // committed:   e0=1 e1=2 e2=1
        0, 3, 3, 4, // rejected:    e0=1 e3=2 e4=1
        1, 2, 5, 5  // rejected:    e1=1 e2=1 e5=2
    };
    return ids;
}

const std::vector<std::int32_t>& wide_round_ids() {
    // Eight distinct experts select the wide physical path when wide_min_pairs == 0.
    static const std::vector<std::int32_t> ids{0, 1, 2, 3, 4, 5, 6, 7};
    return ids;
}

void run_layers(ExpertDelivery& del, DeviceContext& dev, const std::vector<std::int32_t>& ids,
                Buffers& b, ExpertDelivery::Phase phase) {
    for (int l = 0; l < kLayers; ++l) { call(del, dev, l, ids, b, phase); }
}

void begin_round(ExpertDelivery& del, std::uint32_t columns) {
    const std::vector<ExpertTier::SpecRow> rows{{0, columns}};
    require(del.speculative_journal_enabled(), "journal is not enabled for Isolate delivery");
    require(del.spec_begin(rows, 4), "valid speculative round was refused");
}

void expect_clean_delta(const ExpertPolicySnapshot& before, const ExpertPolicySnapshot& after,
                        std::uint64_t committed, std::uint64_t rejected,
                        std::uint64_t allowed_discards = 0) {
    require(after.tier.spec_committed_pairs - before.tier.spec_committed_pairs == committed,
            "wrong committed pair multiplicity");
    require(after.tier.spec_rejected_pairs - before.tier.spec_rejected_pairs == rejected,
            "wrong rejected pair multiplicity");
    require(after.tier.spec_rounds_journaled - before.tier.spec_rounds_journaled == 1,
            "valid round was not journaled exactly once");
    require(after.tier.spec_rounds_stale == before.tier.spec_rounds_stale,
            "unexpected stale journal on a valid round");
    require(after.tier.spec_rounds_incomplete == before.tier.spec_rounds_incomplete,
            "unexpected incomplete journal on a valid round");
    require(after.tier.spec_calls_unjournaled == before.tier.spec_calls_unjournaled,
            "unexpected unjournaled call on a valid round");
    require(after.tier.spec_rounds_unfit == before.tier.spec_rounds_unfit,
            "unexpected unfit journal on a valid round");
    require(after.tier.spec_rounds_discarded - before.tier.spec_rounds_discarded ==
                allowed_discards,
            "unexpected journal discard on a valid round");
}

void require_same_learning(const ExpertPolicySnapshot& a, const ExpertPolicySnapshot& b,
                           const std::string& what) {
    require(a.counts == b.counts, what + ": ExpertTier counts differ from committed-only control");
    require(a.host_scores == b.host_scores, what + ": HostTier scores differ from committed-only control");
}

void prepare(ExpertDelivery& del) {
    require(del.preload_all(), "fixture could not preload all experts for the learning oracle");
}

// Positive oracle through the real delivery binding, with CPU products absent and trace null.
// The control is a second delivery that learns only the committed column through ordinary Decode
// calls; physical residency and eviction counters are deliberately not the oracle.
void test_speculative_committed_oracle(DeviceContext& dev, const std::filesystem::path& dir,
                                       bool disk) {
    if (disk) { set_env("NINFER_HOST_TIER_MIB", "64"); }
    else { set_env("NINFER_HOST_TIER_MIB", nullptr); }
    Fixture fix(disk, dir);
    auto opts = make_options(disk);
    require(opts.cpu.products == nullptr && opts.trace == nullptr,
            "oracle requires DMA-only delivery with tracing off");
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    Buffers b;
    prepare(del);
    const auto before = del.policy_snapshot();
    require(before.mapped_ids_ready && before.mapped_id_bytes == kPairs * sizeof(std::int32_t),
            "DMA-only journal has no guaranteed mapped ID supply");
    require(before.counts == std::vector<float>(before.counts.size(), 0.0F),
            "preload oracle did not start with zero learned counts");

    const auto control_dir = dir / (disk ? "oracle-control-disk" : "oracle-control-host");
    std::filesystem::create_directories(control_dir);
    Fixture control_fix(disk, control_dir);
    ExpertDelivery control(dev.rank(0), control_fix.paths, std::move(control_fix.layers),
                           make_options(disk));
    Buffers control_b;
    prepare(control);

    begin_round(del, 3);
    run_layers(del, dev, round_ids(), b, ExpertDelivery::Phase::Speculative);
    const auto during = del.policy_snapshot();
    require(during.speculative_open, "journal closed before verifier acceptance");
    require(!during.last_call_wide && during.last_call_speculative,
            "narrow oracle did not execute the intended speculative branch");
    require(during.counts == before.counts && during.host_scores == before.host_scores,
            "unverified rows changed persistent learning");
    require(during.tier.spec_committed_pairs == before.tier.spec_committed_pairs &&
                during.tier.spec_rejected_pairs == before.tier.spec_rejected_pairs,
            "unverified rows changed acceptance counters");

    // Physical route totals include all three columns, unlike persistent learning.
    const auto totals = del.totals();
    const std::array<std::uint64_t, 6> expected_physical{2, 3, 2, 2, 1, 2};
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 6; ++e) {
            require(totals.at(std::size_t(l)).at(std::size_t(e)) == expected_physical[std::size_t(e)],
                    "physical route total does not include every speculative row");
        }
    }

    run_layers(control, dev, committed_ids(), control_b, ExpertDelivery::Phase::Decode);
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto after = del.policy_snapshot();
    const auto control_after = control.policy_snapshot();
    expect_clean_delta(before, after, 16, 32);
    require_same_learning(after, control_after, "speculative versus committed-only");
    for (int l = 0; l < kLayers; ++l) {
        require(count(after, l, 0) == 1.0F && count(after, l, 1) == 2.0F &&
                    count(after, l, 2) == 1.0F,
                "committed identities/multiplicities are wrong");
        require(count(after, l, 3) == 0.0F && count(after, l, 4) == 0.0F &&
                    count(after, l, 5) == 0.0F,
                "a rejected-only expert was learned");
        if (disk) {
            require(host_score(after, l, 0) == 1.0F && host_score(after, l, 1) == 2.0F &&
                        host_score(after, l, 2) == 1.0F &&
                        host_score(after, l, 3) == 0.0F && host_score(after, l, 4) == 0.0F &&
                        host_score(after, l, 5) == 0.0F,
                    "HostTier did not receive exactly the committed multiplicities");
        }
    }
    // A second commit is a no-op, so HostTier and ExpertTier cannot be charged twice.
    del.spec_commit(std::vector<std::uint32_t>{1});
    require_same_learning(del.policy_snapshot(), after, "duplicate spec_commit");
    std::printf("PASS speculative_committed_oracle (%s)\n", disk ? "disk+HostTier" : "host");
}

// A tagged wide speculative call must journal too. This proves the wide physical branch cannot
// silently bypass accepted learning; the fixture observes last_call_wide directly.
void test_wide_speculative_round(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_HOST_TIER_MIB", nullptr);
    Fixture fix(false, dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options(false));
    Buffers b;
    prepare(del);
    const auto before = del.policy_snapshot();
    begin_round(del, 2);
    run_layers(del, dev, wide_round_ids(), b, ExpertDelivery::Phase::Speculative);
    const auto during = del.policy_snapshot();
    require(during.last_call_wide && during.last_call_speculative,
            "wide fixture did not select the wide speculative path");
    require(during.counts == before.counts, "wide unverified rows learned persistently");
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto after = del.policy_snapshot();
    expect_clean_delta(before, after, 16, 16);
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { require(count(after, l, e) == 1.0F, "wide committed count"); }
        for (int e = 4; e < 8; ++e) { require(count(after, l, e) == 0.0F, "wide rejected count"); }
    }
    std::printf("PASS wide_speculative_round\n");
}



// The mini-bank sweep bypasses begin(); its existing host IDs must feed the same journal. This
// fixture proves that path independently of the mapped-ID begin() path.
void test_sweep_speculative_round(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_HOST_TIER_MIB", nullptr);
    Fixture fix(false, dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options(false));
    Buffers b;
    prepare(del);
    const auto before = del.policy_snapshot();
    begin_round(del, 2);
    del.sweep_prepare(dev.stream, true);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<std::int32_t> mask;
        std::vector<std::vector<std::int32_t>> chunks;
        del.sweep_plan_layer(std::size_t(l), wide_round_ids().data(), wide_round_ids().size(),
                             mask, chunks, ExpertDelivery::Phase::Speculative);
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            cudaEvent_t ready = nullptr;
            (void)del.sweep_load_chunk(std::size_t(l), int(c & 1), chunks[c], nullptr, ready, false);
            if (ready) { CUDA_CHECK(cudaStreamWaitEvent(dev.stream, ready, 0)); }
        }
    }
    del.sweep_finish(dev.stream);
    const auto during = del.policy_snapshot();
    require(during.last_sweep_speculative && during.speculative_open,
            "mini-bank sweep did not enter the speculative journal");
    require(during.counts == before.counts, "sweep unverified rows learned persistently");
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto after = del.policy_snapshot();
    expect_clean_delta(before, after, 16, 16);
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 4; ++e) { require(count(after, l, e) == 1.0F, "sweep committed count"); }
        for (int e = 4; e < 8; ++e) { require(count(after, l, e) == 0.0F, "sweep rejected count"); }
    }
    std::printf("PASS sweep_speculative_round\n");
}

// Wide Decode is an explicit physical-only bound, not a prompt observation and not silent
// learning. Wide Speculative is covered separately above and must not increment this counter.
void test_wide_decode_bound(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_HOST_TIER_MIB", nullptr);
    Fixture fix(false, dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options(false));
    Buffers b;
    prepare(del);
    const auto before = del.policy_snapshot();
    run_layers(del, dev, wide_round_ids(), b, ExpertDelivery::Phase::Decode);
    const auto after = del.policy_snapshot();
    require(after.last_call_wide && !after.last_call_prefill && !after.last_call_speculative,
            "wide Decode was reclassified as prompt or speculative work");
    require(after.counts == before.counts, "wide Decode changed persistent learning");
    require(after.tier.wide_decode_skipped - before.tier.wide_decode_skipped == kLayers,
            "wide Decode bound was not recorded once per layer");
    std::printf("PASS wide_decode_bound\n");
}

// Missing records, an unreported round, and owner-mismatched prompt cleanup must not silently
// learn. A following valid round must still work and must not inherit the abandoned state.
void test_recovery_and_negative_controls(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_HOST_TIER_MIB", nullptr);
    Fixture fix(false, dir);
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), make_options(false));
    Buffers b;
    prepare(del);
    const auto baseline = del.policy_snapshot();

    // Owner mismatch cannot retire another request's active bracket.
    del.prompt_phase(true, 100);
    del.prompt_phase(false, 999);
    require(del.policy_snapshot().prompt_active, "owner-mismatched retire ended another bracket");
    del.prompt_phase(false, 100);
    require(!del.policy_snapshot().prompt_active, "owner-matched retire did not clean up");

    // A different owner cannot implicitly replace an active bracket. The engine's reaped-bracket
    // replacement is explicit, and starts a fresh transient generation.
    del.prompt_phase(true, 300);
    const auto before_replace = del.policy_snapshot();
    bool refused = false;
    try {
        del.prompt_phase(true, 301);
    } catch (const std::logic_error&) {
        refused = true;
    }
    require(refused && del.policy_snapshot().prompt_active,
            "an unapproved owner change retired the active bracket");
    del.prompt_phase(true, 301, true);
    const auto after_replace = del.policy_snapshot();
    require(after_replace.prompt_active &&
                after_replace.prompt_generation > before_replace.prompt_generation &&
                after_replace.prompt_owner == 301,
            "authorized stale-bracket replacement did not start a fresh generation");
    del.prompt_phase(false, 301);

    // Missing layer IDs: the round is incomplete and learns nothing.
    begin_round(del, 3);
    call(del, dev, 0, round_ids(), b, ExpertDelivery::Phase::Speculative);
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto incomplete = del.policy_snapshot();
    require(incomplete.tier.spec_rounds_incomplete == baseline.tier.spec_rounds_incomplete + 1 &&
                incomplete.tier.spec_committed_pairs == baseline.tier.spec_committed_pairs &&
                incomplete.counts == baseline.counts,
            "missing ID supply silently learned a partial round");

    // No report followed by a valid round: the abandoned round is discarded, the valid one learns.
    begin_round(del, 3);
    run_layers(del, dev, round_ids(), b, ExpertDelivery::Phase::Speculative);
    const auto abandoned = del.policy_snapshot();
    require(abandoned.counts == baseline.counts, "unreported round learned before commit");
    begin_round(del, 3);
    run_layers(del, dev, round_ids(), b, ExpertDelivery::Phase::Speculative);
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto recovered = del.policy_snapshot();
    expect_clean_delta(abandoned, recovered, 16, 32, 1);
    for (int l = 0; l < kLayers; ++l) {
        require(count(recovered, l, 0) == 1.0F && count(recovered, l, 1) == 2.0F &&
                    count(recovered, l, 2) == 1.0F && count(recovered, l, 3) == 0.0F,
                "valid round after no-report inherited abandoned learning");
    }

    // Cancellation cleanup followed immediately by verification: the first valid round is not
    // invalidated by prompt retirement, and no unexpected stale/discard event occurs.
    const auto before_prompt = del.policy_snapshot();
    del.prompt_phase(true, 200);
    call(del, dev, 0, {8, 9}, b, ExpertDelivery::Phase::Prefill);
    del.prompt_phase(false, 200);
    begin_round(del, 3);
    run_layers(del, dev, round_ids(), b, ExpertDelivery::Phase::Speculative);
    del.spec_commit(std::vector<std::uint32_t>{1});
    const auto after_prompt = del.policy_snapshot();
    expect_clean_delta(before_prompt, after_prompt, 16, 32);
    std::printf("PASS recovery_and_negative_controls\n");
}


// The journal's mapped IDs are allocated once, independently of CPU products and tracing. Compare
// otherwise identical Legacy and Isolate deliveries: the only pinned-memory delta is one ID buffer.
void test_mapped_id_accounting(DeviceContext& dev, const std::filesystem::path& dir) {
    const auto legacy_dir = dir / "id-account-legacy";
    const auto isolate_dir = dir / "id-account-isolate";
    std::filesystem::create_directories(legacy_dir);
    std::filesystem::create_directories(isolate_dir);
    set_env("NINFER_HOST_TIER_MIB", nullptr);

    set_env("NINFER_TIER_PROMPT_POLICY", "legacy");
    Fixture legacy_fix(false, legacy_dir);
    auto legacy_opts = make_options(false);
    legacy_opts.decode_scratch_bank = false; // do not let the constructor default choose policy
    legacy_opts.tier.prompt_policy = ExpertTierOptions::PromptPolicy::Legacy;
    ExpertDelivery legacy(dev.rank(0), legacy_fix.paths, std::move(legacy_fix.layers), legacy_opts);
    const auto a = legacy.policy_snapshot();

    set_env("NINFER_TIER_PROMPT_POLICY", "isolate");
    Fixture isolate_fix(false, isolate_dir);
    auto isolate_opts = make_options(false);
    isolate_opts.decode_scratch_bank = false;
    isolate_opts.tier.prompt_policy = ExpertTierOptions::PromptPolicy::Isolate;
    ExpertDelivery isolate(dev.rank(0), isolate_fix.paths, std::move(isolate_fix.layers),
                           isolate_opts);
    const auto b = isolate.policy_snapshot();
    require(!a.mapped_ids_ready && b.mapped_ids_ready,
            "journal ID supply depends on CPU products or tracing");
    require(b.mapped_id_bytes == kPairs * sizeof(std::int32_t) &&
                b.pinned_bytes == a.pinned_bytes + b.mapped_id_bytes,
            "mapped ID buffer was not accounted exactly once");
    set_env("NINFER_TIER_PROMPT_POLICY", nullptr);
    std::printf("PASS mapped_id_accounting\n");
}

// Legacy keeps M4's immediate scoring when an explicit speculative tag is present. In particular,
// deferring HostTier scoring must apply only to the Isolate journal, and spec_commit must not
// charge the same rows a second time.
void test_legacy_tagged_speculative(DeviceContext& dev, const std::filesystem::path& dir) {
    set_env("NINFER_HOST_TIER_MIB", "64");
    set_env("NINFER_TIER_PROMPT_POLICY", "legacy");
    Fixture fix(true, dir);
    auto opts = make_options(true);
    opts.tier.prompt_policy = ExpertTierOptions::PromptPolicy::Legacy;
    ExpertDelivery del(dev.rank(0), fix.paths, std::move(fix.layers), opts);
    Buffers b;
    prepare(del);
    require(!del.speculative_journal_enabled(), "Legacy unexpectedly enabled the journal");
    const auto before = del.policy_snapshot();
    run_layers(del, dev, round_ids(), b, ExpertDelivery::Phase::Speculative);
    const auto after = del.policy_snapshot();
    require(after.tier.decode_routes - before.tier.decode_routes == 24,
            "Legacy tagged speculative routes were not learned immediately");
    for (int l = 0; l < kLayers; ++l) {
        const std::array<float, 6> expected{2, 3, 2, 2, 1, 2};
        for (int e = 0; e < 6; ++e) {
            require(count(after, l, e) - count(before, l, e) == expected[std::size_t(e)],
                    "Legacy ExpertTier multiplicity mismatch");
            require(host_score(after, l, e) - host_score(before, l, e) == expected[std::size_t(e)],
                    "Legacy HostTier multiplicity mismatch");
        }
    }
    del.spec_commit(std::vector<std::uint32_t>{1});
    require_same_learning(del.policy_snapshot(), after, "Legacy duplicate commit");
    set_env("NINFER_HOST_TIER_MIB", nullptr);
    set_env("NINFER_TIER_PROMPT_POLICY", nullptr);
    std::printf("PASS legacy_tagged_speculative\n");
}

} // namespace

int main() {
    set_env("NINFER_COST_TIER", nullptr);
    set_env("NINFER_TIER_PROMPT_POLICY", nullptr);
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
        test_speculative_committed_oracle(dev, path, false);
        test_speculative_committed_oracle(dev, path, true);
        test_wide_speculative_round(dev, path);
        test_sweep_speculative_round(dev, path);
        test_wide_decode_bound(dev, path);
        test_recovery_and_negative_controls(dev, path);
        test_mapped_id_accounting(dev, path);
        test_legacy_tagged_speculative(dev, path);
        std::printf("PASS ninfer_t3_cache_delivery_phase_test\n");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "FAIL: %s\n", err.what());
        return 1;
    }
}
