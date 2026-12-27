// The host side of every MoE family's host and disk experts: the expert tier must fill free slots
// first, swap a candidate in only when its count beats the victim's, times the gain ratio, by the
// gain, pair the hottest candidates with the coldest victims of their own pool, order a round by
// gain over every pool, cap it, decay the counts, admit a candidate over a held expert its count
// beats, never one its call routes, and seed a profile's and add a prompt's counts at the steady
// sum the decay settles to. The split must give the CPU more of the misses when copies turn out slow and
// fewer when its products do, and probe a side it left unused. The pinned pool must run every index
// of a job exactly once, run after run, rethrow a job's failure, run a side once on the calling
// thread, finish every job before a failing side's error and stamp its last job's end before it
// returns; row tasks must cover a phase's rows once in about three tasks per thread.
#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/expert_tier.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace ninfer;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-4F; }

// The rule's arithmetic with plain constants (decay 0.7, gain 1.5, no ratio): the defaults are a
// measured policy, which these checks do not restate.
ExpertTierOptions plain(std::uint32_t every, std::uint32_t swaps = 96) {
    return {.every = every, .swaps = swaps, .decay = 0.7F, .min_gain = 1.5F, .min_count = 2.0F,
            .gain_ratio = 1.0F};
}

void tier_rounds() {
    using State = ExpertTier::State;
    // Two layers of eight experts, each with its own pool; a round every second pass.
    ExpertTier tier({8, 8}, {0, 1}, plain(2));
    tier.set_free(0, 2);
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(1, e, State::Held); }
    tier.route(0, std::vector<std::int32_t>{1, 1, 1, 2, 2, 3, -1, 8});
    tier.route(1, std::vector<std::int32_t>{5, 5, 5, 5, 6, 6, 6, 0});
    require(near(tier.count(0, 1), 3) && near(tier.count(0, 3), 1), "routes count once per pair");
    require(tier.end_pass().empty(), "no round before `every` passes");
    const auto swaps = tier.end_pass();
    // Layer 0 fills its free slots with experts 1 and 2 (3 is below min_count); layer 1 swaps 5
    // and 6 for its coldest held experts 1 and 2 (0 was routed once), best gain first.
    require(swaps.size() == 4, "a round's swaps: " + std::to_string(swaps.size()));
    require(swaps[0].layer == 1 && swaps[0].in == 5 && swaps[0].out_layer == 1 && swaps[0].out == 1 &&
                near(swaps[0].gain, 4),
            "the best gain comes first");
    require(swaps[1].layer == 0 && swaps[1].in == 1 && swaps[1].out == -1, "a free slot needs no victim");
    require(swaps[2].layer == 1 && swaps[2].in == 6 && swaps[2].out == 2, "the next coldest leaves next");
    require(swaps[3].layer == 0 && swaps[3].in == 2 && swaps[3].out == -1, "the second free slot");
    require(near(tier.count(1, 5), 4 * 0.7F), "a round decays every count");

    // A gain below min_gain swaps nothing; the cap keeps the best.
    ExpertTier close({4}, {0}, plain(1));
    close.set(0, 0, State::Held);
    close.route(0, std::vector<std::int32_t>{0, 0, 1, 1, 1});
    require(close.end_pass().empty(), "a candidate one route ahead does not swap");
    ExpertTier capped({4, 4}, {0, 1}, plain(1, 1));
    capped.set(0, 0, State::Held);
    capped.set(1, 0, State::Held);
    capped.route(0, std::vector<std::int32_t>{1, 1, 1});
    capped.route(1, std::vector<std::int32_t>{1, 1, 1, 1, 1});
    const auto best = capped.end_pass();
    require(best.size() == 1 && best[0].layer == 1 && best[0].in == 1, "the cap keeps the best swap");
    // Pending experts are neither candidates nor victims.
    ExpertTier pending({4}, {0}, plain(1));
    pending.set(0, 0, State::Pending);
    pending.set(0, 1, State::Held);
    pending.route(0, std::vector<std::int32_t>{0, 0, 0, 0, 0});
    require(pending.end_pass().empty(), "a pending expert is no candidate");
}

void tier_admission() {
    using State = ExpertTier::State;
    ExpertTier tier({8}, {0}, plain(0));
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(0, e, State::Held); }
    tier.route(0, std::vector<std::int32_t>{0, 0, 0, 1, 2, 2});
    require(tier.end_pass().empty(), "every = 0 runs no rounds");
    std::vector<unsigned char> busy(8, 0);
    // Coldest first: 3 (0 routes), 1 (1), 2 (2), 0 (3).
    require(tier.admission_victim(0, 7, 1, busy).expert < 0, "one pair does not beat 0 + 1.5");
    busy[3] = 1;
    const auto first = tier.admission_victim(0, 7, 3, busy);
    require(first.expert == 1, "the coldest expert the call does not route leaves");
    tier.set(0, 1, State::Out);
    const auto second = tier.admission_victim(0, 6, 5, busy);
    require(second.expert == 2, "an expert that left is not offered again");
    tier.set(0, 2, State::Out);
    require(tier.admission_victim(0, 5, 2, busy).expert < 0, "a cold candidate beats no warmer expert");
    require(tier.end_pass().empty(), "a pass ends");
    std::fill(busy.begin(), busy.end(), 0);
    // Routed since the pass began, expert 3 is no longer the one to beat.
    tier.route(0, std::vector<std::int32_t>(6, 3));
    require(tier.admission_victim(0, 7, 4, busy).expert < 0, "no held expert is cold enough");
    require(tier.admission_victim(0, 7, 5, busy).expert == 0, "the scan passes the warmed expert");

    // One pool for two layers: the victim may be another layer's.
    ExpertTier shared({4, 4}, {0, 0}, plain(0));
    shared.set(1, 2, State::Held);
    shared.set(0, 1, State::Held);
    shared.route(0, std::vector<std::int32_t>{1, 1, 1});
    require(shared.end_pass().empty(), "a pass ends");
    const auto other = shared.admission_victim(0, 3, 2, std::vector<unsigned char>(4, 0));
    require(other.layer == 1 && other.expert == 2, "a shared pool's coldest expert may be another layer's");
}

// A layer's counts settle near every * routes / (1 - decay): a routing profile seeds them at that sum
// in its shares, a prompt's routes join them and scale down to it, and the coldest seeded expert is
// the one an admission takes first.
void tier_settle() {
    using State = ExpertTier::State;
    const auto close = [](float a, double b) { return std::fabs(double(a) - b) <= 1e-5 * (1 + std::fabs(b)); };
    ExpertTier tier({4}, {0}, {.every = 4, .decay = 0.75F, .min_gain = 1.5F, .gain_ratio = 1.5F});
    require(close(tier.steady(8), 128), "the steady sum is 4 passes of 8 routes over 1 - 0.75");
    ExpertTier none({4}, {0}, plain(0));
    require(none.steady(8) == 0, "without rounds no sum is steady");
    none.seed(0, std::vector<std::uint64_t>{5, 0, 0, 0}, 8);
    require(close(none.count(0, 0), 5), "without a steady sum a seed keeps its counts");

    tier.set(0, 0, State::Held);
    tier.set(0, 1, State::Held);
    tier.seed(0, std::vector<std::uint64_t>{300, 100, 0, 0}, 8);
    require(close(tier.count(0, 0), 96) && close(tier.count(0, 1), 32) && close(tier.count(0, 2), 0),
            "a seed takes the profile's shares of the steady sum");
    const std::vector<unsigned char> busy(4, 0);
    // 1.5 * 32 + 1.5 = 49.5: 49 pairs do not take expert 1's slot, 50 do; expert 0 stays.
    require(tier.admission_victim(0, 3, 49, busy).expert < 0, "a candidate below the ratio waits");
    require(tier.admission_victim(0, 3, 50, busy).expert == 1, "the coldest seeded expert leaves first");

    // A short prompt joins as is; a long one scales the layer down to the steady sum.
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0}, 8);
    require(close(tier.count(0, 0), 96), "an empty prompt changes nothing");
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 1000, 0}, 8);
    const double scale = 128.0 / 1128.0;
    require(close(tier.count(0, 0), 96 * scale) && close(tier.count(0, 1), 32 * scale) &&
                close(tier.count(0, 2), 1000 * scale),
            "a long prompt scales the layer down to the steady sum");
    require(tier.admission_victim(0, 3, 50, busy).expert == 1, "a prompt keeps the cold order current");

    // A settle swaps every candidate its rule admits, past the round's cap, and decays nothing.
    ExpertTier wide({8}, {0}, plain(4, 1));
    for (std::int32_t e = 0; e < 4; ++e) { wide.set(0, e, State::Held); }
    wide.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 9, 9, 9, 9}, 8);
    const auto settled = wide.settle();
    require(settled.size() == 4 && settled[0].in == 4 && settled[0].out == 0,
            "a settle takes every swap, hottest candidate for the coldest victim first");
    require(close(wide.count(0, 4), 9), "a settle decays nothing");

    bool refused = false;
    try {
        tier.prompt(0, std::vector<std::uint32_t>{1, 2, 3}, 8);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a prompt of another layer's size is refused");
    refused = false;
    try {
        ExpertTier bad({4}, {0}, {.gain_ratio = 0.5F});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a gain ratio below 1 is refused");
}

// The tier as a plain whole sort states it: held experts coldest first as the pass ended (lower
// entry first among equals), candidates hottest first, every pool's swaps until the first one that
// does not gain, the best `swaps` of them over all pools.
struct WholeSortTier {
    std::vector<std::uint32_t> pool_of; // by entry
    std::vector<float> counts;
    std::vector<ExpertTier::State> states;
    std::vector<std::uint32_t> free;
    std::vector<std::vector<std::size_t>> cold;
    std::vector<std::size_t> next;
    ExpertTierOptions options;
    std::uint32_t passes = 0;

    void refresh() {
        for (auto& list : cold) { list.clear(); }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (states[i] == ExpertTier::State::Held) { cold[pool_of[i]].push_back(i); }
        }
        for (auto& list : cold) {
            std::stable_sort(list.begin(), list.end(),
                             [&](std::size_t a, std::size_t b) { return counts[a] < counts[b]; });
        }
        std::fill(next.begin(), next.end(), 0);
    }

    std::int64_t victim(std::size_t entry, float pairs, const std::vector<unsigned char>& busy) {
        const float candidate = counts[entry] + pairs;
        auto& list            = cold[pool_of[entry]];
        auto& first           = next[pool_of[entry]];
        while (first < list.size() && states[list[first]] != ExpertTier::State::Held) { ++first; }
        std::size_t held = 0;
        for (std::size_t at = first; at < list.size() && held < 32; ++at) {
            const std::size_t i = list[at];
            if (states[i] != ExpertTier::State::Held) { continue; }
            ++held;
            if (busy[i] != 0) { continue; }
            if (candidate >= options.gain_ratio * counts[i] + options.min_gain) {
                return std::int64_t(i);
            }
        }
        return -1;
    }

    std::vector<std::tuple<std::size_t, std::int64_t, float>> end_pass() {
        std::vector<std::tuple<std::size_t, std::int64_t, float>> swaps;
        if (++passes >= options.every) {
            passes = 0;
            for (std::uint32_t pool = 0; pool < cold.size(); ++pool) {
                std::vector<std::size_t> in, out;
                for (std::size_t i = 0; i < counts.size(); ++i) {
                    if (pool_of[i] != pool) { continue; }
                    if (states[i] == ExpertTier::State::Held) {
                        out.push_back(i);
                    } else if (states[i] == ExpertTier::State::Out &&
                               counts[i] >= options.min_count) {
                        in.push_back(i);
                    }
                }
                std::stable_sort(in.begin(), in.end(), [&](std::size_t a, std::size_t b) {
                    return counts[a] > counts[b];
                });
                std::stable_sort(out.begin(), out.end(), [&](std::size_t a, std::size_t b) {
                    return counts[a] < counts[b];
                });
                std::size_t n = 0;
                for (std::size_t c = 0; c < in.size(); ++c) {
                    if (c < free[pool]) {
                        swaps.emplace_back(in[c], -1, counts[in[c]]);
                        continue;
                    }
                    if (n == out.size()) { break; }
                    const float gain = counts[in[c]] - options.gain_ratio * counts[out[n]];
                    if (gain < options.min_gain) { break; }
                    swaps.emplace_back(in[c], std::int64_t(out[n++]), gain);
                }
            }
            std::stable_sort(swaps.begin(), swaps.end(), [](const auto& a, const auto& b) {
                return std::get<2>(a) > std::get<2>(b);
            });
            if (swaps.size() > options.swaps) { swaps.resize(options.swaps); }
            for (auto& count : counts) { count *= options.decay; }
        }
        refresh();
        return swaps;
    }
};

// Thousands of held experts: a pass orders only the coldest few hundred, the scans of a pass may
// pass all of them, and a round pairs a few hundred candidates with victims. Every victim and
// every round must be those of the whole sort, many passes in a row, with counts that tie, with
// and without a gain ratio.
void tier_matches_whole_sort(float gain_ratio) {
    using State                     = ExpertTier::State;
    constexpr std::uint32_t kLayers = 3, kExperts = 700;
    // Layers 0 and 1 share pool 0 (1,400 entries), layer 2 owns pool 1.
    const ExpertTierOptions options{.every = 2, .swaps = 96, .decay = 0.7F, .min_gain = 1.5F, .gain_ratio = gain_ratio};
    ExpertTier tier(std::vector<std::uint32_t>(kLayers, kExperts), {0, 0, 1}, options);
    WholeSortTier whole;
    whole.options = options;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExperts; ++e) { whole.pool_of.push_back(l < 2 ? 0 : 1); }
    }
    const std::size_t entries = whole.pool_of.size();
    whole.counts.assign(entries, 0);
    whole.states.assign(entries, State::Out);
    whole.free.assign(2, 0);
    whole.cold.resize(2);
    whole.next.assign(2, 0);
    const auto at = [](std::size_t i) {
        return std::pair{std::uint32_t(i / kExperts), std::int32_t(i % kExperts)};
    };
    const auto set = [&](std::size_t i, State state) {
        const auto [l, e] = at(i);
        tier.set(l, e, state);
        whole.states[i] = state;
    };
    std::uint64_t seed = 12345;
    const auto random  = [&](std::uint64_t n) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (seed >> 33) % n;
    };
    for (std::size_t i = 0; i < entries; ++i) {
        if (random(10) < 8) { set(i, State::Held); }
    }
    std::size_t victims = 0, swapped = 0;
    for (int pass = 0; pass < 40; ++pass) {
        // Routes: small integer counts, so many experts tie.
        for (int r = 0; r < 3000; ++r) {
            const std::size_t i = random(4) == 0 ? random(60) : random(entries);
            const auto [l, e]   = at(i);
            const float pairs   = float(1 + random(3));
            tier.route(l, e, pairs);
            whole.counts[i] += pairs;
        }
        // Misses: admissions take victims; on some passes the 600 coldest of pool 0 leave first,
        // so its scans reach past the experts a pass orders.
        if (pass % 3 == 1) {
            const auto coldest = whole.cold[0];
            for (std::size_t c = 0; c < coldest.size() && c < 600; ++c) {
                set(coldest[c], State::Out);
            }
        }
        for (int m = 0; m < 40; ++m) {
            const std::size_t miss = random(entries);
            if (whole.states[miss] != State::Out) { continue; }
            const auto [l, e] = at(miss);
            std::vector<unsigned char> busy(entries, 0), layer_busy(kExperts, 0);
            for (int b = 0; b < 6; ++b) {
                const std::size_t routed      = l * kExperts + random(kExperts);
                busy[routed]                  = 1;
                layer_busy[routed % kExperts] = 1;
            }
            const float pairs   = float(random(40));
            const auto expected = whole.victim(miss, pairs, busy);
            const auto got      = tier.admission_victim(l, e, pairs, layer_busy);
            const std::int64_t got_entry =
                got.expert < 0 ? -1 : std::int64_t(got.layer) * kExperts + got.expert;
            require(got_entry == expected, "pass " + std::to_string(pass) + ": admission victim " +
                                               std::to_string(got_entry) + " instead of " +
                                               std::to_string(expected));
            if (expected >= 0) {
                set(std::size_t(expected), State::Out);
                set(miss, State::Held);
                ++victims;
            }
        }
        const std::uint32_t free0 = std::uint32_t(random(150)), free1 = std::uint32_t(random(3));
        tier.set_free(0, free0);
        tier.set_free(1, free1);
        whole.free          = {free0, free1};
        const auto swaps    = tier.end_pass();
        const auto expected = whole.end_pass();
        require(swaps.size() == expected.size(),
                "pass " + std::to_string(pass) + ": " + std::to_string(swaps.size()) +
                    " swaps instead of " + std::to_string(expected.size()));
        for (std::size_t s = 0; s < swaps.size(); ++s) {
            const auto& [in, out, gain] = expected[s];
            const bool same =
                std::size_t(swaps[s].layer) * kExperts + std::size_t(swaps[s].in) == in &&
                (out < 0 ? swaps[s].out < 0
                         : std::size_t(swaps[s].out_layer) * kExperts + std::size_t(swaps[s].out) ==
                               std::size_t(out)) &&
                swaps[s].gain == gain;
            require(same,
                    "pass " + std::to_string(pass) + ": swap " + std::to_string(s) + " differs");
        }
        for (const auto& [in, out, gain] : expected) {
            if (out >= 0) { set(std::size_t(out), State::Out); }
            set(in, State::Held);
            ++swapped;
        }
        require(std::fabs(tier.count(0, 0) - whole.counts[0]) <= 1e-6F * (1 + whole.counts[0]),
                "counts decay alike");
    }
    require(victims > 50 && swapped > 100,
            "the scenario admits and swaps: " + std::to_string(victims) + " victims, " +
                std::to_string(swapped) + " swaps");
}

void split() {
    // Ten missing experts of 2 MB, one pair each.
    const std::vector<int> pairs(10, 1);
    ExpertSplit slow_copies;
    for (int i = 0; i < 400; ++i) {
        slow_copies.copied(10.0, 10000.0);    // 1 GB/s
        slow_copies.computed(10.0, 500.0);    // 20 GB/s of work
    }
    ExpertSplit slow_cpu;
    for (int i = 0; i < 400; ++i) {
        slow_cpu.copied(10.0, 400.0);         // 25 GB/s
        slow_cpu.computed(10.0, 20000.0);     // 0.5 GB/s of work
    }
    const auto fast_cpu_share = slow_copies.cpu_count(pairs, 2.0);
    const auto slow_cpu_share = slow_cpu.cpu_count(pairs, 2.0);
    require(fast_cpu_share > slow_cpu_share,
            "slow copies give the CPU more: " + std::to_string(fast_cpu_share) + " vs " +
                std::to_string(slow_cpu_share));
    require(fast_cpu_share >= 8 && slow_cpu_share == 0, "the faster side takes nearly all");
    // A side left out for eight calls takes one expert.
    std::size_t probes = 0;
    for (int call = 0; call < 9; ++call) { probes += slow_cpu.cpu_count(pairs, 2.0); }
    require(probes == 1, "the CPU is probed once in nine calls: " + std::to_string(probes));
    require(ExpertSplit::cpu_work(2.0, 5) > ExpertSplit::cpu_work(2.0, 1), "more pairs, more work");
    // A wide call's first experts (more pairs than the CPU takes) stay on the GPU whatever the
    // times; the CPU's share comes from the rest.
    for (const std::size_t least : {std::size_t(4), std::size_t(10), std::size_t(12)}) {
        const auto share = slow_copies.cpu_count(pairs, 2.0, least);
        require(share <= (least < pairs.size() ? pairs.size() - least : 0),
                "the first " + std::to_string(least) + " stay on the GPU: " +
                    std::to_string(share));
    }
    require(slow_copies.cpu_count(pairs, 2.0, 4) >= 5, "the faster CPU takes nearly all the rest");
}

void pool() {
    std::vector<CpuCore> hybrid{{1, 3, 0}};
    for (int i = 16; i < 32; ++i) { hybrid.push_back({0, 1ULL << i, 0}); }
    for (int i = 0; i < 16; i += 2) { hybrid.push_back({0, 3ULL << i, 1}); }
    const auto full = select_core_cpus(hybrid, 0, 0xffffffff);
    require(full.size() == 24 && full[0] == 0 && full[8] == 16, "performance cores first");
    require(select_core_cpus(hybrid, 0, 0xffff) == std::vector<int>{0, 2, 4, 6, 8, 10, 12, 14} &&
                select_core_cpus(hybrid, 0, 0xaaaa) == std::vector<int>{1, 3, 5, 7, 9, 11, 13, 15},
            "choose an allowed sibling on each core");
    require(select_core_cpus(hybrid, 1, 2) == std::vector<int>{65} &&
                select_core_cpus({}, 0, 0x40) == std::vector<int>{6} &&
                select_core_cpus(hybrid, 0, 0).empty(),
            "group and topology fallback");
    for (const bool pin : {false, true}) {
        CpuSpinPool workers(4, pin);
        unsigned expected = 4;
#ifdef _WIN32
        if (pin) { expected = std::clamp(unsigned(physical_core_cpus().size()), 1U, 4U); }
#endif
        require(workers.threads() == expected && !workers.pinned(), "caller has yet to pin");
        for (int run = 0; run < 200; ++run) {
            const std::size_t count = std::size_t(1 + run * 7 % 97);
            std::vector<std::atomic<int>> hits(count);
            if (run == 50) { workers.spin(true); }
            if (run == 150) { workers.spin(false); }
            workers.run(count, [&](std::size_t i) { hits[i].fetch_add(1); });
            for (std::size_t i = 0; i < count; ++i) {
                require(hits[i].load() == 1, "every index runs once");
            }
        }
        bool thrown = false;
        try {
            workers.run(16, [](std::size_t i) {
                if (i == 5) { throw std::runtime_error("job failure"); }
            });
        } catch (const std::runtime_error&) { thrown = true; }
        require(thrown, "a job's failure reaches the caller");
        std::atomic<int> after{0};
        workers.run(8, [&](std::size_t) { after.fetch_add(1); });
        require(after.load() == 8, "the pool runs after a failure");
        // A side runs once on the calling thread beside the jobs; a failing side still waits
        // for every job before its failure reaches the caller.
        std::vector<std::atomic<int>> hits(64);
        int sides         = 0;
        const auto caller = std::this_thread::get_id();
        workers.run(
            hits.size(), [&](std::size_t i) { hits[i].fetch_add(1); },
            [&] { sides += std::this_thread::get_id() == caller ? 1 : 100; });
        require(sides == 1, "the side runs once on the caller");
        for (const auto& hit : hits) {
            require(hit.load() == 1, "every index runs once beside a side");
        }
        require(workers.finished().time_since_epoch().count() > 0, "the last job's end is stamped");
        // finished() is the end of this run's last job once run() returns, never an earlier
        // run's: the CPU-time fits of the expert split read it.
        workers.spin(true);
        for (int run = 0; run < 20000; ++run) {
            std::atomic<std::chrono::steady_clock::rep> last{0};
            workers.run(std::size_t(1 + run % 6), [&](std::size_t) {
                const auto end = std::chrono::steady_clock::now().time_since_epoch().count();
                auto seen      = last.load();
                while (seen < end && !last.compare_exchange_weak(seen, end)) {}
            });
            require(workers.finished().time_since_epoch().count() >= last.load(),
                    "finished() is this run's last job's end");
        }
        workers.spin(false);
        std::atomic<int> late{0};
        thrown = false;
        try {
            workers.run(
                32,
                [&](std::size_t) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    late.fetch_add(1);
                },
                [] { throw std::runtime_error("side failure"); });
        } catch (const std::runtime_error&) { thrown = true; }
        require(thrown && late.load() == 32, "a failing side waits for every job");
    }
    require(pool_cpu_count() >= 1 && pool_cpu_count() <= std::max(1U, usable_cpus() - 1),
            "the default pool leaves a CPU to the rest of the process");
    require(pool_cpu_count(16, 32, 32) == 16 && pool_cpu_count(128, 256, 61) == 30 &&
                pool_cpu_count(64, 128, 30) == 15,
            "cores with siblings get a thread each, as many as a quota's share of them");
    require(pool_cpu_count(24, 24, 23) == 20 && pool_cpu_count(8, 8, 8) == 7 &&
                pool_cpu_count(24, 32, 32) == 24,
            "cores without siblings leave one CPU in eight");
    require(pool_cpu_count(1, 1, 1) == 1 && pool_cpu_count(1, 2, 2) == 1 &&
                pool_cpu_count(2, 2, 2) == 1,
            "the smallest machines keep one thread");
    require(!physical_core_cpus().empty(), "every machine has a core");
    require(parse_cpu_list("0-3,8,10-11") == std::vector<int>{0, 1, 2, 3, 8, 10, 11} &&
                parse_cpu_list("5") == std::vector<int>{5} && parse_cpu_list("").empty(),
            "a kernel CPU list names each of its CPUs");
}

// Row tasks cover every row of every part once, stay in their part, start at a multiple of the
// quantum and give a phase of one or two experts about three tasks per thread.
void rows() {
    for (const std::uint32_t threads : {1U, 4U, 15U, 29U}) {
        for (const int experts : {1, 2, 5, 12}) {
            std::vector<RowPart> parts;
            for (int e = 0; e < experts; ++e) {
                parts.push_back({640, 1.0 + 0.25 * double(e % 3)});
                parts.push_back({640, 1.0 + 0.25 * double(e % 3)});
            }
            parts.push_back({0, 1.0});
            parts.push_back({40, 1.0});
            const auto tasks = row_tasks(parts, threads, 16);
            std::vector<std::vector<int>> covered(parts.size());
            for (std::size_t p = 0; p < parts.size(); ++p) {
                covered[p].assign(std::size_t(parts[p].rows), 0);
            }
            for (const auto& task : tasks) {
                require(task.part < parts.size() && task.begin < task.end &&
                            task.end <= parts[task.part].rows && task.begin % 16 == 0,
                        "a task stays in its part on a quantum boundary");
                for (int r = task.begin; r < task.end; ++r) {
                    ++covered[task.part][std::size_t(r)];
                }
            }
            for (const auto& part : covered) {
                for (const int count : part) { require(count == 1, "every row once"); }
            }
            const double per_thread = double(tasks.size()) / double(threads);
            require(experts > 2 || threads == 1 || (per_thread >= 2.0 && per_thread <= 4.5),
                    "about three tasks per thread: " + std::to_string(tasks.size()) + " for " +
                        std::to_string(threads));
        }
    }
    require(row_tasks({}, 8, 16).empty(), "no rows, no tasks");
}

// T3 policy regressions: Legacy bug fixes (prompt_scale=0 cap bypass, settle() swaps=0 bypass),
// PR #1453-adapted Isolate lifecycle (hostile long prompt, topic switch, short->long->short,
// sweep + narrow tails, Wave 1 ce8fa362d transient ordering, cancellation, empty/all-pending/busy,
// idempotent seed(), two size-class pools), Basalt #4823 victim-only recent-hit protection
// (including whole-sort oracle equivalence with lru_ties=true), and the acceptance-driven
// speculative journal against a committed-only oracle.
void tier_t3_legacy_fixes() {
    using State = ExpertTier::State;
    // prompt_scale == 0 must strictly drop prompt routes instead of bypassing the cap.
    ExpertTier leg_zero({4}, {0},
                        {.every = 4, .swaps = 4, .decay = 0.75F, .min_gain = 1.5F,
                         .gain_ratio = 1.5F, .prompt_scale = 0.0F,
                         .prompt_policy = ExpertTierOptions::PromptPolicy::Legacy});
    leg_zero.set(0, 0, State::Held);
    leg_zero.route(0, 0, 10.0F);
    leg_zero.prompt(0, std::vector<std::uint32_t>{0, 100000, 100000, 0}, 8.0F);
    require(near(leg_zero.count(0, 0), 10.0F) && near(leg_zero.count(0, 1), 0.0F),
            "Legacy prompt_scale=0 ignores prompt routes completely");
    require(leg_zero.stats().prompt_routes_dropped == 1 &&
                leg_zero.stats().prompt_routes_legacy == 0,
            "Legacy prompt_scale=0 records dropped prompt stat");

    // settle() must honor swaps == 0 even under Legacy.
    ExpertTier leg_noswap({8}, {0},
                          {.every = 4, .swaps = 0, .decay = 0.75F, .min_gain = 1.5F,
                           .gain_ratio = 1.5F, .prompt_scale = 1.0F,
                           .prompt_policy = ExpertTierOptions::PromptPolicy::Legacy});
    for (std::int32_t e = 0; e < 4; ++e) { leg_noswap.set(0, e, State::Held); }
    leg_noswap.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 50, 50, 50, 50}, 8.0F);
    require(leg_noswap.settle().empty(), "Legacy settle() honors swaps == 0");
    require(leg_noswap.stats().settle_calls == 1 && leg_noswap.stats().settle_suppressed == 1 &&
                leg_noswap.stats().settle_swaps_proposed == 0,
            "Legacy settle() suppression stats");

    // Negative prompt_scale / seed_scale / recent_protect_bonus must be rejected.
    for (int which = 0; which < 3; ++which) {
        ExpertTierOptions bad;
        if (which == 0) { bad.prompt_scale = -0.1F; }
        if (which == 1) { bad.seed_scale = -0.1F; }
        if (which == 2) { bad.recent_protect_bonus = -0.1F; }
        bool threw = false;
        try {
            ExpertTier t({4}, {0}, bad);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "negative tier scale/bonus rejected");
    }
}

void tier_t3_isolate_lifecycle() {
    using State = ExpertTier::State;
    const ExpertTierOptions opts{
        .every = 4, .swaps = 8, .decay = 0.95F, .min_gain = 2.0F, .min_count = 2.0F,
        .gain_ratio = 1.5F, .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate,
        .recent_protect_passes = 8, .recent_protect_bonus = 1.0F};
    ExpertTier tier({16, 16}, {0, 1}, opts);
    // Seed and warm decode residency (topic A: experts 0..3).
    for (std::int32_t e = 0; e < 4; ++e) {
        tier.set(0, e, State::Held);
        tier.set(1, e, State::Held);
    }
    tier.route(0, 0, 20.0F);
    tier.route(0, 1, 15.0F);
    tier.route(0, 2, 10.0F);
    tier.route(0, 3, 5.0F);
    tier.route(1, 0, 12.0F);
    require(tier.end_pass().empty(), "pass 1");
    std::vector<float> snap0(16), snap1(16);
    for (std::int32_t e = 0; e < 16; ++e) {
        snap0[std::size_t(e)] = tier.count(0, e);
        snap1[std::size_t(e)] = tier.count(1, e);
    }
    const auto passes_before = tier.stats().decode_passes;

    // Hostile long prompt (100K+ pairs) + narrow prompt tail on unrelated experts (10..15).
    tier.begin_prompt();
    require(tier.prompt_active() && tier.prompt_generation() == 1, "prompt session started");
    std::vector<std::uint32_t> huge(16, 0);
    huge[10] = 60000;
    huge[11] = 40000;
    huge[12] = 20000;
    tier.prompt(0, huge, 16.0F);
    std::vector<std::uint32_t> tail(16, 0);
    tail[13] = 8;
    tail[14] = 4;
    tier.prompt_narrow(0, tail, 16.0F);

    // Persistent decode counts and pass counter must be bit-for-bit untouched.
    for (std::int32_t e = 0; e < 16; ++e) {
        require(tier.count(0, e) == snap0[std::size_t(e)], "persistent layer 0 untouched");
        require(tier.count(1, e) == snap1[std::size_t(e)], "persistent layer 1 untouched");
    }
    require(tier.stats().decode_passes == passes_before, "prompt_narrow does not advance pass");
    require(tier.settle().empty(), "Isolate settle() never evicts decode slots");
    require(tier.stats().transient_scalings > 0, "huge transient prompt bounded by steady()");

    // Cold order must remain on decode experts (victim 3 first, never disturbed by prompt).
    const std::vector<unsigned char> busy(16, 0);
    require(tier.admission_victim(0, 10, 12.0F, busy).expert == 3,
            "cold victim order unchanged by hostile prompt");

    // Wave 1 ce8fa362d regression check: order_count() reflects live transient prompt for seen
    // layer 0, and falls back to persistent decode count() for unseen layer 1.
    require(tier.order_count(0, 10) > tier.order_count(0, 11) &&
                tier.order_count(0, 11) > tier.order_count(0, 12) &&
                tier.order_count(0, 10) > tier.order_count(0, 0),
            "order_count ranks transient prompt leaders first");
    require(tier.prompt_count(1, 0) == 0.0F && tier.order_count(1, 0) == snap1[0],
            "unseen layer falls back to persistent count()");

    // Topic switch / repeated prompt session / cancel_prompt().
    tier.end_prompt();
    require(!tier.prompt_active() && tier.order_count(0, 10) == 0.0F &&
                tier.order_count(0, 0) == snap0[0],
            "end_prompt retires transient counts cleanly");
    tier.begin_prompt();
    require(tier.prompt_generation() == 2, "prompt generation increments");
    std::vector<std::uint32_t> topic_b(16, 0);
    topic_b[15] = 50;
    tier.prompt(0, topic_b, 16.0F);
    require(tier.order_count(0, 15) > tier.order_count(0, 10), "new topic prompt replaces old");
    tier.cancel_prompt();
    require(!tier.prompt_active() && tier.prompt_count(0, 15) == 0.0F &&
                tier.stats().prompt_sessions_cancel == 1 &&
                tier.stats().prompt_sessions_retired == 1,
            "cancel_prompt retires transient state cleanly");

    // Short -> long -> short recovery: after huge prompt, short decode immediately adapts without
    // prompt bias or frozen counts.
    tier.begin_prompt();
    tier.prompt(0, huge, 16.0F);
    tier.end_prompt();
    for (int p = 0; p < 8; ++p) {
        tier.route(0, 7, 16.0F);
        (void)tier.end_pass();
    }
    require(tier.count(0, 7) > tier.count(0, 3) * 2.0F,
            "decode adapts cleanly after short->long->short sequence");

    // steady == 0 fallback bound (kMaxTransientSum = 4096) when every == 0.
    ExpertTier no_round({4}, {0},
                        {.every = 0, .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate});
    // Outside a session a prompt route is dropped, never accumulated and never a new session.
    no_round.prompt(0, std::vector<std::uint32_t>{10000, 10000, 0, 0}, 16.0F);
    require(!no_round.prompt_active() && no_round.prompt_generation() == 0 &&
                no_round.stats().prompt_routes_dropped == 1 &&
                no_round.prompt_count(0, 0) == 0.0F,
            "a prompt route outside a session is dropped");
    no_round.begin_prompt();
    no_round.prompt(0, std::vector<std::uint32_t>{10000, 10000, 0, 0}, 16.0F);
    require(std::fabs(no_round.prompt_count(0, 0) + no_round.prompt_count(0, 1) - 4096.0F) < 1e-2F,
            "transient prompt falls back to kMaxTransientSum when steady()==0");
    no_round.reset();
    require(!no_round.prompt_active() && no_round.prompt_generation() == 0 &&
                no_round.stats().prompt_routes_isolated == 0,
            "reset() clears transient prompt state and stats");
}

void tier_t3_edge_cases_and_pools() {
    using State = ExpertTier::State;
    // Empty initial cache, all-pending, all-busy victims, two size classes (pools 0 and 1).
    ExpertTier tier({6, 6}, {0, 1},
                    {.every = 2, .swaps = 4, .decay = 0.9F, .min_gain = 1.0F, .min_count = 2.0F,
                     .gain_ratio = 1.0F, .seed_scale = 0.0F,
                     .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate});
    std::vector<unsigned char> busy(6, 0);
    require(tier.admission_victim(0, 0, 10.0F, busy).expert < 0, "empty cache yields no victim");

    // seed_scale == 0 and repeated seed() idempotency (resets stale stamp/last_decode_pass).
    tier.set(0, 0, State::Held);
    tier.route(0, 0, 5.0F);
    tier.seed(0, std::vector<std::uint64_t>{100, 50, 0, 0, 0, 0}, 8.0F);
    require(tier.count(0, 0) == 0.0F && tier.count(0, 1) == 0.0F, "seed_scale=0 zeros counts");

    // All-pending / all-busy must never be evicted.
    tier.set(0, 0, State::Pending);
    tier.set(0, 1, State::Pending);
    tier.route(0, 2, 10.0F);
    require(tier.end_pass().empty() && tier.end_pass().empty(), "pending slots never evicted");
    tier.set(0, 0, State::Held);
    tier.set(0, 1, State::Held);
    (void)tier.end_pass();
    std::fill(busy.begin(), busy.end(), 1);
    require(tier.admission_victim(0, 3, 50.0F, busy).expert < 0, "all-busy yields no victim");
    require(tier.stats().admit_blocked_busy > 0, "busy victim block counter incremented");

    // Two disjoint size-class pools: pool 0 holds 0, pool 1 holds 1; pool 0 miss cannot evict pool 1.
    tier.set(1, 0, State::Held);
    tier.set(1, 1, State::Held);
    (void)tier.end_pass();
    std::fill(busy.begin(), busy.end(), 0);
    busy[0] = 1;
    busy[1] = 1;
    require(tier.admission_victim(0, 4, 100.0F, busy).expert < 0,
            "pool 0 admission never crosses into pool 1");

    // Deferred speculative learning: nothing about a rejected row reaches the tier.
    tier.route(0, 5, 3.0F);
    require(near(tier.count(0, 5), 3.0F), "a plain route still learns immediately");
}

// The observable state of a tier that only ever saw the committed rows, against one that saw every
// row of the round through the journal and committed a prefix: counts, replacement ages, access
// stamps, decode recency, the global clock, the cold order and the stats must all agree.
void tier_t3_speculative_journal() {
    using State = ExpertTier::State;
    const ExpertTierOptions opts{
        .every = 1, .swaps = 0, .decay = 0.95F, .min_gain = 1.5F, .min_count = 1.0F,
        .gain_ratio = 1.20F, .lru_ties = true,
        .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate,
        .recent_protect_passes = 8, .recent_protect_bonus = 1.0F};
    constexpr std::uint32_t kL = 2, kE = 8, kK = 3, kCols = 5;

    // One round of two request rows, three and two columns, three pairs a column. Committed
    // columns 0, 1 and 3; rejected columns 2 and 4. Experts appear in both, so multiplicities
    // must be exact: layer 0 commits e0x2 e1x3 e2x2 e3x1 e4x1 and rejects e5 e6 e7 e3x3.
    const std::vector<ExpertTier::SpecRow> rows{{0, 3}, {3, 2}};
    const std::vector<std::vector<std::int32_t>> round_ids = {
        {0, 1, 2}, {0, 3, 4}, {5, 6, 7}, {1, 1, 2}, {3, 3, 3}, // layer 0, columns 0..4
        {2, 2, 2}, {6, 7, 7}, {0, 0, 1}, {4, 4, 4}, {5, 5, 6}, // layer 1, columns 0..4
    };
    const std::vector<std::uint32_t> committed{2, 1}; // row 0 keeps columns 0..1, row 1 keeps column 3

    const auto build = [&]() {
        auto t = std::make_unique<ExpertTier>(std::vector<std::uint32_t>{kE, kE},
                                              std::vector<std::uint32_t>{0, 0}, opts);
        for (std::uint32_t l = 0; l < kL; ++l) {
            for (std::int32_t e = 0; e < 3; ++e) { t->set(l, e, State::Held); }
        }
        // A pass of committed history, so the journal lands on a tier that already has state.
        t->route(0, 0, 4.0F);
        t->route(1, 2, 2.0F);
        (void)t->end_pass();
        return t;
    };
    const auto record_all = [&](ExpertTier& t) {
        for (std::uint32_t l = 0; l < kL; ++l) {
            for (std::uint32_t c = 0; c < kCols; ++c) {
                const auto& ids = round_ids[l * kCols + c];
                t.spec_route(l, c, std::span<const std::int32_t>(ids.data(), ids.size()));
            }
        }
    };
    const auto journal_all = [&](ExpertTier& t) {
        require(t.spec_begin(rows, kK), "the round fits the bounded journal");
        record_all(t);
    };
    const auto learn_columns = [&](ExpertTier& t, const std::vector<std::uint32_t>& keep) {
        for (std::uint32_t l = 0; l < kL; ++l) {
            std::vector<std::uint32_t> counts(kE, 0);
            for (std::size_t r = 0; r < rows.size(); ++r) {
                for (std::uint32_t c = 0; c < keep[r] && c < rows[r].columns; ++c) {
                    for (const std::int32_t e : round_ids[l * kCols + rows[r].first_column + c]) {
                        if (e >= 0 && std::uint32_t(e) < kE) { ++counts[std::size_t(e)]; }
                    }
                }
            }
            for (std::uint32_t e = 0; e < kE; ++e) {
                if (counts[e]) { t.route(l, std::int32_t(e), float(counts[e])); }
            }
        }
    };
    const auto same_state = [&](ExpertTier& a, ExpertTier& b, const char* what) {
        for (std::uint32_t l = 0; l < kL; ++l) {
            for (std::uint32_t e = 0; e < kE; ++e) {
                require(a.count(l, std::int32_t(e)) == b.count(l, std::int32_t(e)),
                        std::string(what) + ": count");
                require(a.victim_priority(l, std::int32_t(e)) == b.victim_priority(l, std::int32_t(e)),
                        std::string(what) + ": recency");
            }
        }
        require(a.stats().decode_routes == b.stats().decode_routes, std::string(what) + ": routes");
        // The cold order (which lru_ties breaks by the access stamp) must match too.
        const std::vector<unsigned char> busy(kE, 0);
        for (std::uint32_t e = 3; e < kE; ++e) {
            const auto va = a.admission_victim(0, std::int32_t(e), 1000.0F, busy);
            const auto vb = b.admission_victim(0, std::int32_t(e), 1000.0F, busy);
            require(va.layer == vb.layer && va.expert == vb.expert, std::string(what) + ": cold order");
        }
    };

    // Committed-only learning against speculative learning after rejection.
    auto oracle = build();
    learn_columns(*oracle, committed);
    auto dut = build();
    journal_all(*dut);
    require(dut->spec_open(), "the journal stays open until the verifier reports");
    same_state(*dut, *build(), "an unverified round learns nothing");
    const auto applied = dut->spec_commit(committed);
    require(!dut->spec_open(), "spec_commit closes the journal");
    same_state(*dut, *oracle, "committed-only equals speculative after rejection");
    require(dut->stats().spec_committed_pairs == 18 && dut->stats().spec_rejected_pairs == 12,
            "committed and rejected pairs are counted exactly");
    std::size_t applied_pairs = 0;
    for (const auto& a : applied) { applied_pairs += a.pairs; }
    require(applied_pairs == 18, "spec_commit reports every applied pair");
    // A rejected row grants no recent-hit protection; a committed one does.
    require(dut->victim_priority(0, 5) == dut->priority(0, 5),
            "an expert only a rejected row routed is not protected");
    require(dut->victim_priority(0, 4) > dut->priority(0, 4),
            "an expert a committed row routed is protected");

    // The round's own first layer ends the previous pass after the journal was opened: the round
    // must still be applicable, and equal to a request that learned the committed rows there.
    {
        auto t = build();
        require(t->spec_begin(rows, kK), "journal opened before the round's first layer");
        (void)t->end_pass();
        for (std::uint32_t l = 0; l < kL; ++l) {
            for (std::uint32_t c = 0; c < kCols; ++c) {
                const auto& ids = round_ids[l * kCols + c];
                t->spec_route(l, c, std::span<const std::int32_t>(ids.data(), ids.size()));
            }
        }
        const auto out = t->spec_commit(committed);
        require(!out.empty() && t->stats().spec_rounds_stale == 0,
                "a round whose own pass ended before its first route still applies");
        auto control = build();
        (void)control->end_pass();
        learn_columns(*control, committed);
        same_state(*t, *control, "a round across its own pass boundary equals committed-only");
    }

    // Identical duplicate records are idempotent graph/capture retries; conflicting duplicates
    // invalidate the round instead of letting the last writer choose the learned routes.
    {
        auto t = build();
        journal_all(*t);
        record_all(*t);
        require(t->spec_open() && t->stats().spec_rounds_incomplete == 0,
                "identical duplicate journal records are not idempotent");
        require(!t->spec_commit(committed).empty(), "identical duplicate round did not commit");
        same_state(*t, *oracle, "identical duplicate journal records");

        auto conflicting = build();
        require(conflicting->spec_begin(rows, kK), "conflicting duplicate journal");
        const auto& first = round_ids[0];
        conflicting->spec_route(0, 0, std::span<const std::int32_t>(first.data(), first.size()));
        std::vector<std::int32_t> different = first;
        different[0] = std::int32_t((different[0] + 1) % kE);
        conflicting->spec_route(0, 0,
                                std::span<const std::int32_t>(different.data(), different.size()));
        require(!conflicting->spec_open() && conflicting->stats().spec_rounds_incomplete == 1,
                "conflicting duplicate journal record was accepted");
        require(conflicting->spec_commit(committed).empty() &&
                    conflicting->stats().spec_committed_pairs == 0,
                "conflicting duplicate journal learned routes");
        same_state(*conflicting, *build(), "conflicting duplicate journal record");
    }

    // Full rejection leaves the tier exactly as it was.
    auto all_reject = build();
    journal_all(*all_reject);
    (void)all_reject->spec_commit(std::vector<std::uint32_t>{0, 0});
    same_state(*all_reject, *build(), "a fully rejected round changes nothing");

    // Full acceptance equals learning every row.
    auto all_accept = build();
    journal_all(*all_accept);
    (void)all_accept->spec_commit(std::vector<std::uint32_t>{3, 2});
    auto eager = build();
    learn_columns(*eager, std::vector<std::uint32_t>{3, 2});
    same_state(*all_accept, *eager, "a fully accepted round equals learning every row");

    // Absent or delayed acceptance: a pass boundary, a seed and an explicit discard drop the
    // round. An independent prompt bracket does not: under Isolate it changes transient state only.
    const auto stale_after = [&](const std::function<void(ExpertTier&)>& between) {
        auto t = build();
        journal_all(*t);
        between(*t);
        const std::size_t n = t->spec_commit(committed).size();
        return std::make_pair(std::move(t), n);
    };
    {
        const auto [t, n] = stale_after([](ExpertTier& x) { (void)x.end_pass(); });
        require(n == 0 && t->stats().spec_rounds_stale == 1 && t->stats().spec_committed_pairs == 0,
                "a round whose pass advanced is dropped, never learned");
        auto control = build();
        (void)control->end_pass();
        same_state(*t, *control, "a stale round leaves the tier as the pass left it");
    }
    {
        const auto [t, n] = stale_after([](ExpertTier& x) {
            x.seed(0, std::vector<std::uint64_t>{1, 1, 1, 1, 1, 1, 1, 1}, 4.0F);
        });
        require(n == 0 && t->stats().spec_rounds_stale == 1, "a round a seed overtook is dropped");
        auto control = build();
        control->seed(0, std::vector<std::uint64_t>{1, 1, 1, 1, 1, 1, 1, 1}, 4.0F);
        same_state(*t, *control, "a round a seed overtook leaves the seeded tier alone");
    }
    {
        auto t = build();
        journal_all(*t);
        t->begin_prompt();
        t->end_prompt();
        const auto out = t->spec_commit(committed);
        require(!out.empty() && t->stats().spec_rounds_stale == 0 &&
                    t->stats().spec_rounds_discarded == 0,
                "an independent prompt bracket does not invalidate a valid journal");
        auto control = build();
        learn_columns(*control, committed);
        same_state(*t, *control, "a journal across an independent prompt bracket");
    }
    {
        const auto [t, n] = stale_after([](ExpertTier& x) { x.spec_discard(); });
        require(n == 0 && t->stats().spec_committed_pairs == 0,
                "an explicitly discarded round is never learned");
    }

    // An incomplete journal (a layer that never reported) is dropped whole, never partly learned.
    {
        auto t = build();
        require(t->spec_begin(rows, kK), "incomplete journal");
        for (std::uint32_t c = 0; c < kCols; ++c) {
            const auto& ids = round_ids[c];
            t->spec_route(0, c, std::span<const std::int32_t>(ids.data(), ids.size()));
        }
        require(t->spec_commit(committed).empty() && t->stats().spec_rounds_incomplete == 1,
                "an incomplete journal is dropped whole");
        same_state(*t, *build(), "an incomplete journal leaves the tier untouched");
    }

    // A malformed record drops the round; an oversized or mis-tiled round is refused outright.
    {
        auto t = build();
        require(t->spec_begin(rows, kK), "malformed record journal");
        const std::vector<std::int32_t> short_ids{0, 1};
        t->spec_route(0, 0, std::span<const std::int32_t>(short_ids.data(), short_ids.size()));
        require(!t->spec_open() && t->stats().spec_rounds_incomplete == 1,
                "a record of the wrong width drops the round");
        require(!t->spec_begin(std::vector<ExpertTier::SpecRow>{{0, 40}, {40, 40}}, 64),
                "an oversized round is refused");
        require(!t->spec_begin(std::vector<ExpertTier::SpecRow>{{1, 2}}, kK),
                "a layout that does not tile the round is refused");
        require(!t->spec_begin(std::vector<ExpertTier::SpecRow>{}, kK),
                "an empty round is refused");
        require(t->stats().spec_rounds_unfit == 3 && !t->spec_open(),
                "a refused round leaves the journal closed");
    }

    // A journal never disturbs an open prompt session.
    {
        auto t = build();
        t->begin_prompt();
        t->prompt(0, std::vector<std::uint32_t>{0, 0, 0, 9, 0, 0, 0, 0}, 4.0F);
        require(t->prompt_active() && t->prompt_count(0, 3) > 0.0F, "prompt session open");
        journal_all(*t);
        t->spec_discard();
        require(t->prompt_active() && t->prompt_count(0, 3) > 0.0F,
                "a discarded journal leaves the prompt session alone");
    }
}


// The supported Hy4 envelope: 41 routed layers, 16 pairs per column, three request rows of eight
// columns. This is a complete valid round (15,744 journaled pairs), with mixed accepted prefixes
// and rejected suffixes, checked against a committed-only ExpertTier oracle.
void tier_t3_hy4_round_envelope() {
    constexpr std::uint32_t kLayers = 41, kExperts = 512, kPairs = 16, kColumns = 8;
    const ExpertTierOptions opts{
        .every = 1, .swaps = 0, .decay = 0.95F, .min_gain = 1.5F, .min_count = 1.0F,
        .gain_ratio = 1.20F, .lru_ties = true,
        .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate,
        .recent_protect_passes = 8, .recent_protect_bonus = 1.0F};
    ExpertTier dut(std::vector<std::uint32_t>(kLayers, kExperts),
                   std::vector<std::uint32_t>(kLayers, 0), opts);
    ExpertTier oracle(std::vector<std::uint32_t>(kLayers, kExperts),
                      std::vector<std::uint32_t>(kLayers, 0), opts);
    const std::vector<ExpertTier::SpecRow> rows{{0, kColumns}, {kColumns, kColumns},
                                                 {2 * kColumns, kColumns}};
    const std::vector<std::uint32_t> committed{3, 5, kColumns};
    require(dut.spec_begin(rows, kPairs), "Hy4 41x16 complete round fits the journal");
    std::vector<std::uint32_t> expected(kLayers * kExperts, 0);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t c = 0; c < 3 * kColumns; ++c) {
            std::vector<std::int32_t> ids(kPairs);
            for (std::uint32_t p = 0; p < kPairs; ++p) {
                // Repeated experts across rows and columns exercise exact multiplicities.
                ids[p] = std::int32_t((c * 7 + p * 3 + l) % 32);
            }
            dut.spec_route(l, c, ids);
            const std::uint32_t row = c / kColumns;
            const std::uint32_t column = c % kColumns;
            if (column < committed[row]) {
                for (const auto e : ids) { ++expected[l * kExperts + std::size_t(e)]; }
            }
        }
    }
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            const auto n = expected[l * kExperts + e];
            if (n) { oracle.route(l, std::int32_t(e), float(n)); }
        }
    }
    const auto applied = dut.spec_commit(committed);
    std::uint64_t applied_pairs = 0;
    for (const auto& a : applied) { applied_pairs += a.pairs; }
    require(applied_pairs == 10496 && dut.stats().spec_committed_pairs == 10496 &&
                dut.stats().spec_rejected_pairs == 5248,
            "Hy4 committed/rejected pair accounting");
    require(dut.stats().spec_rounds_stale == 0 && dut.stats().spec_rounds_incomplete == 0 &&
                dut.stats().spec_calls_unjournaled == 0 && dut.stats().spec_rounds_discarded == 0,
            "complete Hy4 round had an unexpected journal event");
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            require(dut.count(l, std::int32_t(e)) == oracle.count(l, std::int32_t(e)),
                    "Hy4 round differs from committed-only learning");
        }
    }
}

void tier_t3_recent_protect_and_oracle() {
    using State = ExpertTier::State;
    // Victim-only recent-hit protection: bonus protects a victim routed within 8 passes, does not
    // inflate candidate admission score, and expires strictly after 8 passes.
    const ExpertTierOptions opts{
        .every = 100, .swaps = 8, .decay = 1.0F, .min_gain = 1.0F, .min_count = 1.0F,
        .gain_ratio = 1.0F, .lru_ties = true,
        .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate,
        .recent_protect_passes = 8, .recent_protect_bonus = 1.0F};
    ExpertTier tier({4}, {0}, opts);
    tier.set(0, 0, State::Held);
    tier.route(0, 0, 2.0F); // pass 0: recent
    // Raw victim 0 threshold = 2.0 + 1.0 = 3.0; protected threshold = (2.0+1.0) + 1.0 = 4.0.
    (void)tier.end_pass(); // pass 1 begins (age = 1 <= 8)
    const std::vector<unsigned char> busy(4, 0);
    require(tier.admission_victim(0, 2, 3.0F, busy).expert < 0,
            "recent-hit bonus protects victim inside 8-pass window");
    require(tier.stats().admit_protected_recent == 1, "admit_protected_recent counted");
    // Candidate score itself is NOT inflated: expert 2 at 3.5 still fails 4.0.
    require(tier.admission_victim(0, 2, 3.5F, busy).expert < 0,
            "bonus does not inflate candidate admission score");
    // Expert 1 (never routed in decode, count 0, seeded/held) is not protected.
    ExpertTier tier_mix({4}, {0}, opts);
    tier_mix.set(0, 0, State::Held);
    tier_mix.set(0, 1, State::Held);
    tier_mix.seed(0, std::vector<std::uint64_t>{2, 2, 0, 0}, 8.0F);
    tier_mix.route(0, 0, 0.0F); // marks expert 0 recent (decode_pass_ = 0 -> last = 1)
    (void)tier_mix.end_pass();
    require(tier_mix.admission_victim(0, 2, 3.0F, busy).expert == 1,
            "unrouted seeded expert loses before recently routed peer");
    // Wait out 7 more end_pass calls (total 8 passes elapsed -> still protected on pass 8).
    for (int i = 0; i < 7; ++i) { (void)tier.end_pass(); }
    require(tier.admission_victim(0, 2, 3.0F, busy).expert < 0,
            "protection still active on 8th pass");
    // One more end_pass (9th pass elapsed) -> protection expires.
    (void)tier.end_pass();
    require(tier.admission_victim(0, 2, 3.0F, busy).expert == 0,
            "protection expires strictly after 8 passes");

    // Repeated seed() resets last_decode_pass so stale recency never leaks across prime().
    tier.route(0, 0, 1.0F);
    tier.seed(0, std::vector<std::uint64_t>{2, 2, 0, 0}, 8.0F);
    require(tier.admission_victim(0, 2, 3.0F, busy).expert == 0,
            "seed() clears stale last_decode_pass recency");

    // Whole-sort oracle equivalence with lru_ties=true and recent_protect_passes=8, bonus=1.0F.
    const ExpertTierOptions oopts{
        .every = 2, .swaps = 24, .decay = 0.85F, .min_gain = 1.5F, .min_count = 2.0F,
        .gain_ratio = 1.5F, .lru_ties = true,
        .prompt_policy = ExpertTierOptions::PromptPolicy::Isolate,
        .recent_protect_passes = 8, .recent_protect_bonus = 1.0F};
    constexpr std::uint32_t kL = 2, kE = 128;
    ExpertTier dut({kE, kE}, {0, 0}, oopts);
    const std::size_t N = kL * kE;
    std::vector<float> cnt(N, 0.0F);
    std::vector<std::uint64_t> stamp(N, 0);
    std::vector<std::uint32_t> last_dp(N, 0);
    std::vector<State> st(N, State::Out);
    std::uint64_t clk = 0, rng = 0xC0FFEE1234ULL;
    std::uint32_t dp = 0, pcnt = 0;
    const auto rnd = [&](std::uint64_t m) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (rng >> 33) % m;
    };
    const auto vkey = [&](std::size_t i) {
        const float b = (last_dp[i] > 0 && (dp + 1U - last_dp[i]) <= 8U) ? 1.0F : 0.0F;
        return cnt[i] + b;
    };
    for (std::size_t i = 0; i < N; ++i) {
        if (rnd(10) < 7) {
            st[i] = State::Held;
            stamp[i] = ++clk;
            dut.set(i / kE, std::int32_t(i % kE), State::Held);
        }
    }
    for (int pass = 0; pass < 24; ++pass) {
        for (int r = 0; r < 120; ++r) {
            const std::size_t i = rnd(3) == 0 ? rnd(32) : rnd(N);
            const float p = float(1 + rnd(3));
            dut.route(i / kE, std::int32_t(i % kE), p);
            cnt[i] += p;
            stamp[i] = ++clk;
            last_dp[i] = dp + 1U;
        }
        // Snapshot oracle victim order at pass end (after last pass ended, matching cold_).
        const auto got_swaps = dut.end_pass();
        ++dp;
        std::vector<ExpertTier::Swap> exp_swaps;
        if (++pcnt >= oopts.every) {
            pcnt = 0;
            std::vector<std::size_t> in, out;
            for (std::size_t i = 0; i < N; ++i) {
                if (st[i] == State::Held) { out.push_back(i); }
                else if (st[i] == State::Out && cnt[i] >= oopts.min_count) { in.push_back(i); }
            }
            std::sort(in.begin(), in.end(), [&](std::size_t a, std::size_t b) {
                return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b;
            });
            std::sort(out.begin(), out.end(), [&](std::size_t a, std::size_t b) {
                const float va = vkey(a), vb = vkey(b);
                return va != vb ? va < vb : a < b;
            });
            std::size_t n = 0;
            for (std::size_t c = 0; c < in.size() && n < out.size(); ++c) {
                const float cold = vkey(out[n]);
                const float gain = cnt[in[c]] - oopts.gain_ratio * cold;
                if (gain < oopts.min_gain) { break; }
                exp_swaps.push_back({std::uint32_t(in[c] / kE), std::int32_t(in[c] % kE),
                                     std::uint32_t(out[n] / kE), std::int32_t(out[n] % kE), gain});
                ++n;
            }
            if (exp_swaps.size() > oopts.swaps) { exp_swaps.resize(oopts.swaps); }
            for (auto& c : cnt) { c *= oopts.decay; }
        }
        require(got_swaps.size() == exp_swaps.size(), "oracle swap count matches");
        for (std::size_t s = 0; s < got_swaps.size(); ++s) {
            require(got_swaps[s].layer == exp_swaps[s].layer &&
                        got_swaps[s].in == exp_swaps[s].in &&
                        got_swaps[s].out_layer == exp_swaps[s].out_layer &&
                        got_swaps[s].out == exp_swaps[s].out &&
                        near(got_swaps[s].gain, exp_swaps[s].gain),
                    "oracle round swap matches with recent_protect + lru_ties");
        }
        // Check admission_victim order matches whole sort on cold_ (using post-++dp vkey + stamp).
        std::vector<std::size_t> oracle_cold;
        for (std::size_t i = 0; i < N; ++i) {
            if (st[i] == State::Held) { oracle_cold.push_back(i); }
        }
        std::sort(oracle_cold.begin(), oracle_cold.end(), [&](std::size_t a, std::size_t b) {
            const float va = vkey(a), vb = vkey(b);
            if (va != vb) { return va < vb; }
            if (stamp[a] != stamp[b]) { return stamp[a] < stamp[b]; }
            return a < b;
        });
        for (int m = 0; m < 10; ++m) {
            const std::size_t miss = rnd(N);
            if (st[miss] != State::Out) { continue; }
            const float pairs = float(1 + rnd(15));
            const std::vector<unsigned char> b(kE, 0);
            std::int64_t expected = -1;
            for (std::size_t k = 0; k < oracle_cold.size() && k < 64; ++k) {
                const std::size_t v = oracle_cold[k];
                if (cnt[miss] + pairs >= oopts.gain_ratio * vkey(v) + oopts.min_gain) {
                    expected = std::int64_t(v);
                    break;
                }
            }
            const auto got = dut.admission_victim(miss / kE, std::int32_t(miss % kE), pairs, b);
            const std::int64_t got_i =
                got.expert < 0 ? -1 : std::int64_t(got.layer) * kE + got.expert;
            require(got_i == expected, "oracle admission victim matches with recent_protect + lru_ties");
        }
    }
}

} // namespace

int main() {
    try {
        tier_rounds();
        tier_admission();
        tier_matches_whole_sort(1.0F);
        tier_matches_whole_sort(1.5F);
        tier_settle();
        tier_t3_legacy_fixes();
        tier_t3_isolate_lifecycle();
        tier_t3_edge_cases_and_pools();
        tier_t3_recent_protect_and_oracle();
        tier_t3_speculative_journal();
        tier_t3_hy4_round_envelope();
        split();
        pool();
        rows();
        std::cout << "PASS expert tier, split and pool\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
