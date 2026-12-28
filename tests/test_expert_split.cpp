// The CPU/copy split of a call's missing experts (core/expert_split.h) and the delivery thread's
// idle poll. Defaults must be the split exactly as it was (checked decision by decision against a
// verbatim copy of the previous algorithm over random lines and calls); the "width" preset must
// price a copy by what it costs a one-token call on a Dell G7 (the CPU line is 0.28 ms an expert,
// a copy 1.27 ms plus the GPU's work on the landed expert, the DMA slows the CPU), so that
// single-token calls stop paying for copies that win by less than they cost and for probes of a
// copy side that has nothing to hide behind, while wide calls keep balancing. Wiring of the
// numbers: Dell G7 /stats fits (copy 1,185-1,281 us and CPU 274-290 us per 7.53 MB expert),
// 0.26-0.34 demand copies per layer-call at one token (profile/deep/cfg/s1-base-*), and the
// cpurows bench (profile/deep/hw/cpurows-1.log).
#include "core/expert_split.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

bool near(double a, double b, double tolerance = 1e-9) { return std::fabs(a - b) <= tolerance; }

// A fixed-seed generator: the same calls on every machine.
struct Lcg {
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    std::uint32_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return std::uint32_t(state >> 33);
    }
    double unit() { return double(next()) / double(1u << 31); }
};

// ExpertSplit::cpu_count before ExpertSplitOptions existed, verbatim, over its own two fits.
class LegacySplit {
public:
    static double cpu_work(double megabytes, int pairs) {
        constexpr double kTokenWork = 0.25;
        return megabytes * (1.0 + kTokenWork * double(std::max(pairs, 1) - 1));
    }
    std::size_t cpu_count(std::span<const int> pairs, double megabytes, std::size_t gpu_least) {
        constexpr std::uint32_t kProbe = 8;
        const std::size_t n = pairs.size();
        if (n <= gpu_least) { return 0; }
        std::vector<double> work(n + 1, 0.0);
        for (std::size_t i = n; i-- > gpu_least;) {
            work[i] = work[i + 1] + cpu_work(megabytes, pairs[i]);
        }
        std::size_t gpu = n;
        double soonest  = copy_.at(double(n) * megabytes);
        for (std::size_t g = n; g-- > gpu_least;) {
            const double copies = g == 0 ? 0.0 : copy_.at(double(g) * megabytes);
            const double end    = std::max(copies, cpu_.at(work[g]));
            if (end < soonest) {
                soonest = end;
                gpu     = g;
            }
        }
        if (gpu == n && without_cpu_ >= kProbe) {
            gpu = n - 1;
        } else if (gpu == 0 && without_copies_ >= kProbe) {
            gpu = 1;
        }
        without_cpu_    = gpu < n ? 0 : without_cpu_ + 1;
        without_copies_ = gpu > 0 ? 0 : without_copies_ + 1;
        return n - gpu;
    }
    void copied(double mb, double us) { copy_.add(mb, us); }
    void computed(double work, double us) { cpu_.add(work, us); }

private:
    TimeFit copy_{10.0, 50.0};
    TimeFit cpu_{20.0, 100.0};
    std::uint32_t without_copies_ = 0, without_cpu_ = 0;
};

constexpr double kExpertMb = 7.52896; // one Raon-1 Mini expert: 4,569,600 B Q6_K + 2,959,360 B Q8_0

// The fits a Dell G7 settles on (stats of profile/deep/cfg s1-base-d, s3-2k-plain): a copy of one
// expert 1,273 us, its CPU product 274 us.
void g7_fits(ExpertSplit& split, double cpu_us = 280.0, double copy_us = 1273.0) {
    for (int i = 0; i < 400; ++i) {
        split.copied(kExpertMb, copy_us);
        split.copied(2.0 * kExpertMb, 2.0 * copy_us);
        split.computed(kExpertMb, cpu_us);
        split.computed(3.0 * kExpertMb, 3.0 * cpu_us);
    }
}

ExpertSplit width_split() {
    ExpertSplit split(expert_split_policy_preset("width", 6).split);
    g7_fits(split);
    return split;
}

// The defaults are the split as it was: the same experts to the CPU on every call of a random
// run, however the lines move, probes included.
void defaults_are_legacy() {
    Lcg rng;
    ExpertSplit now;
    LegacySplit before;
    std::size_t calls = 0, cpu_total = 0;
    for (int round = 0; round < 40; ++round) {
        const double copy_slope = 60.0 + 200.0 * rng.unit(), cpu_slope = 20.0 + 120.0 * rng.unit();
        for (int i = 0; i < 40; ++i) {
            const double mb = 1.0 + 8.0 * rng.unit();
            const double ct = (copy_slope * mb) * (0.8 + 0.4 * rng.unit());
            const double wk = ExpertSplit::cpu_work(mb, 1 + int(rng.next() % 3));
            const double ut = (cpu_slope * wk) * (0.8 + 0.4 * rng.unit());
            now.copied(mb, ct);
            before.copied(mb, ct);
            now.computed(wk, ut);
            before.computed(wk, ut);
            std::vector<int> pairs(1 + rng.next() % 40);
            for (auto& p : pairs) { p = 1 + int(rng.next() % 4); }
            std::sort(pairs.begin(), pairs.end(), std::greater<>());
            const std::size_t least = rng.next() % 4 == 0 ? rng.next() % 3 : 0;
            // Calls of every width, narrow or not: with narrow_pairs == 0 none is narrow.
            const std::size_t width = rng.next() % 2 ? 6 : 1 + rng.next() % 200;
            const auto a = now.cpu_count(pairs, mb, least, width);
            const auto b = before.cpu_count(pairs, mb, least);
            require(a == b, "default split differs from the previous one at call " +
                                std::to_string(calls) + ": " + std::to_string(a) + " vs " +
                                std::to_string(b));
            ++calls;
            cpu_total += a;
        }
    }
    require(cpu_total > 1000, "the run exercised the split: " + std::to_string(cpu_total));
    // The accessors the tier prices round copies by are unchanged for one pair.
    ExpertSplit s;
    g7_fits(s);
    require(near(s.cpu_us(kExpertMb, 1), s.cpu_us(kExpertMb), 0) &&
                near(ExpertSplit::cpu_work(2.0, 3), s.work(2.0, 3), 1e-12),
            "default pair model is cpu_work");
}

void pair_model() {
    ExpertSplitOptions o;
    o.pair_linear    = 0.05;
    o.pair_quadratic = 0.025;
    ExpertSplit s(o);
    require(near(s.work(4.0, 0), 4.0) && near(s.work(4.0, 1), 4.0), "one pair is the bytes");
    require(near(s.work(1.0, 2), 1.075) && near(s.work(1.0, 3), 1.2) && near(s.work(1.0, 4), 1.375),
            "extra pairs are 5% + 2.5% (n-1)^2: 1.075 / 1.2 / 1.375");
    // cpurows (Q6_K 61% + Q8_0 39% of an expert's bytes), 6 and 8 threads: n=2 +5..9%, n=4 +22..49%.
    require(s.work(1.0, 2) > 1.05 && s.work(1.0, 2) < 1.09 && s.work(1.0, 4) > 1.22 &&
                s.work(1.0, 4) < 1.49,
            "inside the measured band");
    require(s.work(1.0, 8) < ExpertSplit::cpu_work(1.0, 8) && s.work(1.0, 8) > s.work(1.0, 4),
            "convex, below the old quarter a pair at eight");
    require(s.cpu_marginal_us(2.0, 2) > s.cpu_marginal_us(2.0, 1), "the tier's price follows");
}

// How many of `misses` one-pair experts the CPU takes on a call of `call_pairs` pairs.
std::size_t cpu_takes(ExpertSplit& split, std::size_t misses, std::size_t call_pairs) {
    const std::vector<int> pairs(misses, 1);
    return split.cpu_count(pairs, kExpertMb, 0, call_pairs);
}

// A one-token call (6 pairs): the old split copied one expert once the CPU line passed the copy's
// 1.27 ms (five misses: 1.40 ms); the priced split keeps five on the CPU and copies one only at six.
void narrow_calls() {
    ExpertSplit old_rule;
    g7_fits(old_rule);
    ExpertSplit width = width_split();
    for (std::size_t n = 1; n <= 4; ++n) {
        require(cpu_takes(old_rule, n, 6) == n && cpu_takes(width, n, 6) == n,
                "up to four misses both keep every expert on the CPU: " + std::to_string(n));
    }
    require(cpu_takes(old_rule, 5, 6) == 4,
            "the old split copies one of five misses: " + std::to_string(cpu_takes(old_rule, 5, 6)));
    require(cpu_takes(width, 5, 6) == 5, "the priced split keeps all five on the CPU");
    // Six misses: all on the CPU 1.68 ms, against a copy of 1.27 ms + 0.2 tail beside five CPU experts
    // (1.4 ms + 0.11 of contention): one copy is right.
    require(cpu_takes(width, 6, 6) == 5, "six misses: one copy hides behind five CPU experts");
    // The same five misses on a wider call are priced the same (the width only moves probes).
    require(cpu_takes(width, 5, 12) == 5, "a two-token call prices alike");
    // A call of unknown width is never narrow.
    ExpertSplit unknown = width_split();
    for (int call = 0; call < 8; ++call) { (void)cpu_takes(unknown, 3, 0); }
    require(cpu_takes(unknown, 3, 0) == 2, "unknown width probes every eighth call");
}

// The probe of the copy side: every eighth call (one copy of 1.2 ms in a 0.8 ms call) before; a
// narrow call probes after `narrow_probe_calls` calls and only when it misses four or more experts.
void probes() {
    ExpertSplit old_rule;
    g7_fits(old_rule);
    std::size_t old_copies = 0;
    for (int call = 0; call < 90; ++call) { old_copies += cpu_takes(old_rule, 3, 6) != 3; }
    require(old_copies == 10, "the old split probes one call in nine: " + std::to_string(old_copies));

    ExpertSplit width = width_split();
    const int period  = int(width.options().narrow_probe_calls);
    require(period >= 64, "the preset probes a narrow call rarely: " + std::to_string(period));
    std::size_t copies = 0;
    for (int call = 0; call < period; ++call) { copies += cpu_takes(width, 3, 6) != 3; }
    require(copies == 0, "a narrow call with three misses never probes: " + std::to_string(copies));
    // The counter is armed: the first narrow call with four misses probes.
    require(cpu_takes(width, 4, 6) == 3, "an armed narrow probe fires on four misses");
    // And disarmed again: the next `period` calls (any misses) have none.
    copies = 0;
    for (int call = 0; call < period; ++call) { copies += cpu_takes(width, 4, 6) != 4; }
    require(copies == 0, "the narrow probe waits its period: " + std::to_string(copies));
    require(cpu_takes(width, 4, 6) == 3, "and fires again one call later");
    // A narrow call that misses three experts waits for one that misses more.
    for (int call = 0; call < period + 2; ++call) { (void)cpu_takes(width, 3, 6); }
    require(cpu_takes(width, 3, 6) == 3 && cpu_takes(width, 5, 6) == 4,
            "the armed probe waits for four misses (and five misses probe, copying one)");
    // Wide calls keep the eight-call probe, and a narrow probe never starves it.
    ExpertSplit wide = width_split();
    copies           = 0;
    for (int call = 0; call < 90; ++call) { copies += cpu_takes(wide, 3, 12) != 3; }
    require(copies == 10, "a wide call probes one in nine: " + std::to_string(copies));
    // narrow_probe=0 never probes a narrow call; narrow_copies=0 never copies one, but probes.
    ExpertSplitPolicy never = parse_expert_split_policy("narrow_probe=0", expert_split_policy_preset("width", 6), 6);
    ExpertSplit never_split(never.split);
    g7_fits(never_split);
    copies = 0;
    for (int call = 0; call < 1000; ++call) { copies += cpu_takes(never_split, 4, 6) != 4; }
    require(copies == 0, "narrow_probe=0: no narrow probes");
    ExpertSplitPolicy cpu_only = parse_expert_split_policy("narrow_copies=0,narrow_probe=0", expert_split_policy_preset("width", 6), 6);
    ExpertSplit cpu_only_split(cpu_only.split);
    g7_fits(cpu_only_split);
    for (std::size_t n = 1; n <= 6; ++n) {
        require(cpu_takes(cpu_only_split, n, 6) == n, "narrow_copies=0: all on the CPU");
    }
    require(cpu_takes(cpu_only_split, 8, 12) < 8, "and wide calls still copy");
    // The unused CPU is probed too: nothing but copies for eight calls puts one expert on the CPU.
    ExpertSplit slow_cpu(expert_split_policy_preset("width", 6).split);
    for (int i = 0; i < 400; ++i) {
        slow_cpu.copied(10.0, 400.0);
        slow_cpu.computed(10.0, 20000.0);
    }
    const std::vector<int> pairs(10, 1);
    std::size_t cpu_probes = 0;
    for (int call = 0; call < 9; ++call) { cpu_probes += slow_cpu.cpu_count(pairs, 2.0, 0, 60); }
    require(cpu_probes == 1, "the CPU is probed once in nine calls: " + std::to_string(cpu_probes));
}

// Wide calls keep balancing: the copy takes the experts with the most pairs and an end time
// below all-CPU (a verify of eight rows, ~35 distinct misses).
void wide_calls() {
    ExpertSplit width = width_split();
    ExpertSplit old_rule;
    g7_fits(old_rule);
    std::vector<int> pairs;
    for (int i = 0; i < 6; ++i) { pairs.push_back(3); }
    for (int i = 0; i < 14; ++i) { pairs.push_back(2); }
    for (int i = 0; i < 16; ++i) { pairs.push_back(1); }
    const std::size_t miss = pairs.size();
    const auto cpu_w = width.cpu_count(pairs, kExpertMb, 0, 48);
    const auto cpu_o = old_rule.cpu_count(pairs, kExpertMb, 0, 48);
    const std::size_t gpu_w = miss - cpu_w, gpu_o = miss - cpu_o;
    require(gpu_w >= 3 && gpu_w <= 9, "a wide call copies a few: " + std::to_string(gpu_w));
    require(gpu_o >= 3 && gpu_o <= 12, "(as the old split did): " + std::to_string(gpu_o));
    double all_cpu = 0;
    for (int p : pairs) { all_cpu += width.work(kExpertMb, p); }
    double rest = 0;
    for (std::size_t i = gpu_w; i < miss; ++i) { rest += width.work(kExpertMb, pairs[i]); }
    require(width.end_us(gpu_w, kExpertMb, rest) < 0.95 * width.end_us(0, kExpertMb, all_cpu),
            "the chosen split ends sooner than all-CPU by the priced model");
    // The model's own optimum: no other count ends sooner by the priced end (the first
    // `gpu_least` aside), allowing for the near-tie rule (the copy's premium is in end_us).
    for (std::size_t g = 0; g <= miss; ++g) {
        double r = 0;
        for (std::size_t i = g; i < miss; ++i) { r += width.work(kExpertMb, pairs[i]); }
        if (g == miss) { continue; }
        require(width.end_us(gpu_w, kExpertMb, rest) <= width.end_us(g, kExpertMb, r) + 1e-6,
                "g=" + std::to_string(g) + " does not beat the choice");
    }
}

// A CPU sample taken with copies in flight has the DMA's contention taken off before it joins the
// line, and the split puts the contention back where it prices copies (Sluice's additive form).
void dma_contention() {
    ExpertSplitOptions o;
    o.cpu_dma_us_per_mb = 15.0;
    ExpertSplit with_copies(o), alone;
    for (int i = 0; i < 400; ++i) {
        with_copies.computed(kExpertMb, 280.0 + 15.0 * kExpertMb, kExpertMb); // one expert copied beside it
        alone.computed(kExpertMb, 280.0);
    }
    require(std::fabs(with_copies.cpu_us(kExpertMb) - alone.cpu_us(kExpertMb)) < 1.0,
            "the contention is taken off: " + std::to_string(with_copies.cpu_us(kExpertMb)) + " vs " +
                std::to_string(alone.cpu_us(kExpertMb)));
    // Without copies beside it nothing is taken off, whatever the option.
    ExpertSplit none(o);
    for (int i = 0; i < 400; ++i) { none.computed(kExpertMb, 280.0); }
    require(std::fabs(none.cpu_us(kExpertMb) - alone.cpu_us(kExpertMb)) < 1e-6, "no copies, no change");
    // A contention estimate beyond half the sample is the model's error: at most half comes off.
    ExpertSplit clamped(o);
    for (int i = 0; i < 600; ++i) { clamped.computed(kExpertMb, 100.0, 100.0); }
    require(clamped.cpu_us(kExpertMb) > 45.0 && clamped.cpu_us(kExpertMb) < 60.0,
            "at most half the sample comes off: " + std::to_string(clamped.cpu_us(kExpertMb)));
    // end_us: the CPU side beside g copies is later by 15 us a megabyte copied, each copy costs its
    // tail and premium on top, and the end is the later of the two sides.
    ExpertSplitOptions p;
    p.cpu_dma_us_per_mb = 15.0;
    p.copy_tail_us      = 40.0;
    p.copy_premium_us   = 100.0;
    ExpertSplit priced(p);
    g7_fits(priced);
    const double copy1 = priced.copy_us(kExpertMb), cpu3 = priced.cpu_us(3.0 * kExpertMb);
    require(near(priced.end_us(0, kExpertMb, 3.0 * kExpertMb), cpu3), "no copy, no contention");
    const double expect = std::max(copy1 + 40.0, cpu3 + 15.0 * kExpertMb) + 100.0;
    require(near(priced.end_us(1, kExpertMb, 3.0 * kExpertMb), expect, 1e-6),
            "one copy: tail, contention and premium");
    require(near(priced.end_us(2, kExpertMb, 3.0 * kExpertMb),
                 std::max(priced.copy_us(2 * kExpertMb) + 80.0, cpu3 + 30.0 * kExpertMb) + 200.0, 1e-6),
            "two copies: twice each");
}

// One-token calls at the Dell G7's measured miss statistics (profile/deep/cfg s1-base-*: 6.5
// routes a call, 2.55 of them hits, 0.26-0.34 demand copies a call): the old split copies about
// that many and the priced one a fraction of it.
void one_token_replay() {
    Lcg rng;
    ExpertSplit old_rule, width = width_split();
    g7_fits(old_rule);
    std::size_t calls = 0, old_copies = 0, new_copies = 0, new_cpu = 0, old_cpu = 0;
    double model_old = 0, model_new = 0;
    for (int call = 0; call < 20000; ++call) {
        std::size_t misses = 0;
        for (int k = 0; k < 6; ++k) { misses += rng.unit() < 0.54 ? 1 : 0; } // 46% hit
        if (misses == 0) { continue; }
        ++calls;
        const auto old_cpu_n = cpu_takes(old_rule, misses, 6);
        const auto new_cpu_n = cpu_takes(width, misses, 6);
        old_copies += misses - old_cpu_n;
        new_copies += misses - new_cpu_n;
        old_cpu += old_cpu_n;
        new_cpu += new_cpu_n;
        // The judge: the priced model's own end for the split each chose.
        ExpertSplit truth = width_split();
        model_old += truth.end_us(misses - old_cpu_n, kExpertMb, double(old_cpu_n) * kExpertMb);
        model_new += truth.end_us(misses - new_cpu_n, kExpertMb, double(new_cpu_n) * kExpertMb);
    }
    const double old_rate = double(old_copies) / double(calls), new_rate = double(new_copies) / double(calls);
    // `calls` counts calls with a miss (87% of all here), the profile's rate is per layer-call.
    const double scale = double(calls) / 20000.0;
    std::cout << "one-token replay: copies per layer-call old " << old_rate * scale << " priced "
              << new_rate * scale << "; modeled end per call (us) old " << model_old / double(calls)
              << " priced " << model_new / double(calls) << "\n";
    require(old_rate * scale > 0.18 && old_rate * scale < 0.45,
            "the old split's copy rate matches the measured 0.26-0.34 a call: " +
                std::to_string(old_rate * scale));
    require(new_rate * scale < 0.4 * old_rate * scale,
            "the priced split copies far less: " + std::to_string(new_rate * scale));
    require(model_new <= model_old, "and is no slower by the priced model");
}

void idle_poll() {
    ExpertIdlePoll legacy;
    require(legacy.sleep_us(0) == 20 && legacy.sleep_us(1'000'000) == 20, "the default is a 20 us poll");
    ExpertIdlePoll deep;
    deep.deep_after_ms = 2000;
    deep.deep_poll_us  = 1000;
    require(deep.sleep_us(0) == 20 && deep.sleep_us(1999) == 20 && deep.sleep_us(2000) == 1000 &&
                deep.sleep_us(86'400'000) == 1000,
            "20 us for two seconds past the window, then 1 ms");
    const auto policy = expert_split_policy_preset("width", 6);
    require(policy.idle.poll_us == 250 && policy.idle.deep_after_ms > 0 &&
                policy.idle.deep_poll_us >= policy.idle.poll_us &&
                policy.idle.sleep_us(0) == 250 && policy.idle.sleep_us(policy.idle.deep_after_ms) == 1000,
            "the width preset polls at 250 us, then 1 ms");
}

bool throws(const std::string& spec) {
    try {
        (void)parse_expert_split_policy(spec, {}, 6);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void policy() {
    const auto legacy = expert_split_policy_preset("legacy", 6);
    require(describe_expert_split_policy(legacy) ==
                describe_expert_split_policy(ExpertSplitPolicy{}),
            "legacy is the default options");
    require(legacy.split.narrow_pairs == 0 && legacy.split.probe_calls == 8 && legacy.idle.deep_after_ms == 0,
            "legacy: nothing narrow, probe 8, no back-off");
    const auto width = expert_split_policy_preset("width", 6);
    require(width.split.narrow_pairs == 6 && width.split.narrow_probe_calls == 256 &&
                width.split.narrow_probe_misses == 4 && width.split.cpu_dma_us_per_mb > 0 &&
                width.split.copy_tail_us > 0,
            "width: narrow is six pairs");
    require(expert_split_policy_preset("width", 0).split.narrow_pairs == 0, "no top_k, nothing narrow");
    const auto custom = parse_expert_split_policy(
        "legacy, pair_lin=0.1;pair_quad=0.02 tail_us=30\tpremium_us=20 dma_us_mb=20 probe=16 "
        "narrow_probe=64 narrow_misses=3 narrow_pairs=12 narrow_copies=off poll_us=50 idle_ms=100 "
        "idle_us=2500",
        {}, 6);
    require(near(custom.split.pair_linear, 0.1) && near(custom.split.pair_quadratic, 0.02) &&
                near(custom.split.copy_tail_us, 30) && near(custom.split.copy_premium_us, 20) &&
                near(custom.split.cpu_dma_us_per_mb, 20.0) && custom.split.probe_calls == 16 &&
                custom.split.narrow_probe_calls == 64 && custom.split.narrow_probe_misses == 3 &&
                custom.split.narrow_pairs == 12 && !custom.split.narrow_copies &&
                custom.idle.poll_us == 50 && custom.idle.deep_after_ms == 100 &&
                custom.idle.deep_poll_us == 2500,
            "every key, in order, over a preset");
    require(parse_expert_split_policy("narrow_pairs=3,width", {}, 6).split.narrow_pairs == 6 &&
                parse_expert_split_policy("width,narrow_pairs=3", {}, 6).split.narrow_pairs == 3,
            "items apply in order");
    for (const char* bad : {"pair_lin=-1", "pair_lin=x", "dma_us_mb=-1", "probe=-1", "narrow_copies=2",
                            "idle_us=", "nosuchkey=1", "nosuchpreset", "tail_us=nan", "poll_us=1e9"}) {
        require(throws(bad), std::string("rejects '") + bad + "'");
    }
    // The environment: unset is the width preset, a spec overrides it, a bad spec names the variable.
    unsetenv("NINFER_TEST_SPLIT");
    require(describe_expert_split_policy(expert_split_policy_from_env("NINFER_TEST_SPLIT", 6)) ==
                describe_expert_split_policy(width),
            "unset: the width preset");
    setenv("NINFER_TEST_SPLIT", "legacy", 1);
    require(describe_expert_split_policy(expert_split_policy_from_env("NINFER_TEST_SPLIT", 6)) ==
                describe_expert_split_policy(legacy),
            "NINFER_..=legacy");
    setenv("NINFER_TEST_SPLIT", "tail_us=70", 1);
    require(near(expert_split_policy_from_env("NINFER_TEST_SPLIT", 6).split.copy_tail_us, 70) &&
                expert_split_policy_from_env("NINFER_TEST_SPLIT", 6).split.narrow_pairs == 6,
            "a key over the width preset");
    setenv("NINFER_TEST_SPLIT", "bogus=1", 1);
    bool named = false;
    try {
        (void)expert_split_policy_from_env("NINFER_TEST_SPLIT", 6);
    } catch (const std::invalid_argument& error) {
        named = std::string(error.what()).find("NINFER_TEST_SPLIT") != std::string::npos;
    }
    require(named, "a bad spec names its variable");
    unsetenv("NINFER_TEST_SPLIT");
}

} // namespace

int main() {
    try {
        defaults_are_legacy();
        pair_model();
        narrow_calls();
        probes();
        wide_calls();
        dma_contention();
        one_token_replay();
        idle_poll();
        policy();
        std::cout << "PASS expert split and idle poll\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
