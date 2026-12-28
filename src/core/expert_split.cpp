#include "core/expert_split.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace ninfer {

TimeFit::TimeFit(double a, double b) : prior_(a), a_(a), b_(b) { add(2.0, a + 2.0 * b, 4.0); }

void TimeFit::add(double x, double t, double weight) {
    constexpr double kDecay = 0.99, kPull = 1.0, kReach = 4.0;
    const double line = at(x);
    t   = std::clamp(t, line / kReach, line * kReach);
    s0_ = kDecay * s0_ + weight;
    s1_ = kDecay * s1_ + weight * x;
    s2_ = kDecay * s2_ + weight * x * x;
    t0_ = kDecay * t0_ + weight * t;
    t1_ = kDecay * t1_ + weight * x * t;
    const double m00 = s0_ + kPull, det = m00 * s2_ - s1_ * s1_;
    if (!(det > 1e-12)) { return; }
    double a = ((t0_ + kPull * prior_) * s2_ - s1_ * t1_) / det;
    double b = (m00 * t1_ - s1_ * (t0_ + kPull * prior_)) / det;
    if (a < 0) {
        a = 0;
        b = t1_ / s2_;
    }
    if (std::isfinite(a) && std::isfinite(b) && b > 0) {
        a_ = a;
        b_ = b;
    }
}

ExpertSplit::ExpertSplit() = default;
ExpertSplit::ExpertSplit(const ExpertSplitOptions& options) : options_(options) {}

double ExpertSplit::cpu_work(double megabytes, int pairs) {
    constexpr double kTokenWork = 0.25;
    return megabytes * (1.0 + kTokenWork * double(std::max(pairs, 1) - 1));
}

double ExpertSplit::work(double megabytes, int pairs) const noexcept {
    const double extra = double(std::max(pairs, 1) - 1);
    return megabytes * (1.0 + options_.pair_linear * extra + options_.pair_quadratic * extra * extra);
}

void ExpertSplit::computed(double work_units, double microseconds, double copied_mb) {
    // A sample taken while copies streamed carries their DMA's contention; the line is the CPU's
    // alone (end_us puts the contention back where the split prices copies). Never more than
    // half the sample: a contention estimate that large is the model's error, not the CPU's.
    const double k = options_.cpu_dma_us_per_mb;
    if (k > 0.0 && copied_mb > 0.0) {
        microseconds = std::max(microseconds - k * copied_mb, 0.5 * microseconds);
    }
    cpu_.add(work_units, microseconds);
}

double ExpertSplit::end_us(std::size_t gpu, double megabytes, double cpu_work_units) const noexcept {
    const double copies =
        gpu == 0 ? 0.0 : copy_.at(double(gpu) * megabytes) + double(gpu) * options_.copy_tail_us;
    double cpu = cpu_.at(cpu_work_units);
    if (gpu > 0) { cpu += options_.cpu_dma_us_per_mb * double(gpu) * megabytes; }
    return std::max(copies, cpu) + double(gpu) * options_.copy_premium_us;
}

std::size_t ExpertSplit::cpu_count(std::span<const int> pairs, double megabytes,
                                   std::size_t gpu_least, std::size_t call_pairs) {
    const std::size_t n = pairs.size();
    if (n <= gpu_least) { return 0; }
    const bool narrow = options_.narrow_pairs != 0 && call_pairs != 0 &&
                        call_pairs <= options_.narrow_pairs;
    std::vector<double> work(n + 1, 0.0); // the CPU's work on experts [g, n)
    for (std::size_t i = n; i-- > gpu_least;) {
        work[i] = work[i + 1] + this->work(megabytes, pairs[i]);
    }
    std::size_t gpu = n;
    // Every expert copied: no CPU line at all.
    double soonest = copy_.at(double(n) * megabytes) +
                     double(n) * (options_.copy_tail_us + options_.copy_premium_us);
    for (std::size_t g = n; g-- > gpu_least;) {
        const double end = end_us(g, megabytes, work[g]);
        if (end < soonest) {
            soonest = end;
            gpu     = g;
        }
    }
    if (narrow && !options_.narrow_copies) { gpu = gpu_least; }
    const std::uint32_t copy_probe = narrow ? options_.narrow_probe_calls : options_.probe_calls;
    const bool probe_here          = !narrow || n >= options_.narrow_probe_misses;
    if (gpu == n && options_.probe_calls != 0 && without_cpu_ >= options_.probe_calls) {
        gpu = n - 1;
    } else if (gpu == 0 && copy_probe != 0 && without_copies_ >= copy_probe && probe_here) {
        gpu = 1;
    }
    without_cpu_    = gpu < n ? 0 : without_cpu_ + 1;
    without_copies_ = gpu > 0 ? 0 : without_copies_ + 1;
    return n - gpu;
}

// ---- Split and idle-poll policy ----

ExpertSplitPolicy expert_split_policy_preset(std::string_view name, std::uint32_t top_k) {
    ExpertSplitPolicy policy; // "legacy": every default is the old behaviour
    if (name == "legacy") { return policy; }
    if (name == "width") {
        auto& s = policy.split;
        // Dell G7 (i7-10750H AVX2, RTX 2060 on PCIe 3.0 x8, 7.5 MB experts, DDR4-2933): the copy
        // line fits 1.2-1.3 ms an expert, the CPU line 0.27-0.29 ms; copies take the DRAM the CPU
        // streams (raw reads: CPU 40.3 -> 33.2 GB/s while the DMA takes 5.0 of its 6.45 GB/s;
        // the Q6_K/Q8_0 kernel needs 32-35 of the 38.5 the DRAM gives both, so it feels part of it:
        // Sluice's bytes / bandwidth x 0.9 would be 176 us an expert, 15 us per MB is 113 us).
        s.pair_linear       = 0.05;  // cpurows bench: n=2 +5..9%, n=4 +22..49% over n=1
        s.pair_quadratic    = 0.025;
        // What a copy costs its call beyond the copy line. The measured one-token effect (every miss
        // on the CPU, --expert-dma-share 0: 1.1-1.9 ms of a 25-26 ms service per round, profile/
        // deep/cfg s1-dma0 vs s1-base-*) and the no-loss at two to four tokens (s3-spec-dma0) are
        // matched by about 300-450 us a copied expert (wp5-data/splitsim-1.log, truths D): the GPU's
        // moe_rows1 of the landed expert after the wait (40-60 us), the CPU products queued behind
        // the copy on one stream, copies that land in lent slots instead of the tier's... Before:
        // 0.3 copies a layer-call at one token, no gain in hits. 200 is the hedge between that fit
        // and the lines' own price (the sweep decides: tail_us=).
        s.copy_tail_us      = 200.0;
        s.copy_premium_us   = 0.0;
        s.cpu_dma_us_per_mb = 15.0;
        s.probe_calls       = 8;     // wide calls: as before
        s.narrow_pairs        = top_k;
        s.narrow_probe_calls  = 256; // a probe is a ~1.5 ms call of three or four CPU experts
        s.narrow_probe_misses = 4;
        s.narrow_copies       = true;
        auto& i = policy.idle;
        // Idle package power by poll interval (G7, 12 s each, wp5-data/idlepoll-1.log): no poller
        // 1.4 W, 20 us 15.8 W, 100 us 12.2 W, 250 us 2.3 W, 1 ms 1.8 W. 250 us is the knee: a
        // request waits at most 0.3 ms for the thread to see it, 0.15 ms on average.
        i.poll_us       = 250;
        i.deep_after_ms = 5000;
        i.deep_poll_us  = 1000;
        return policy;
    }
    throw std::invalid_argument("expert split: no preset '" + std::string(name) +
                                "' (legacy, width)");
}

namespace {

// The "key=value" helpers follow parse_expert_auto_policy (core/expert_tier.cpp), this tree.
bool parse_bool(const std::string& item, const std::string& value) {
    if (value == "1" || value == "on" || value == "true" || value == "yes") { return true; }
    if (value == "0" || value == "off" || value == "false" || value == "no") { return false; }
    throw std::invalid_argument("expert split: '" + item + "' wants 0/1/on/off");
}

std::uint64_t parse_uint(const std::string& item, const std::string& value, std::uint64_t max) {
    if (value.empty() || value[0] == '-' || value[0] == '+') {
        throw std::invalid_argument("expert split: '" + item + "' wants a whole number");
    }
    errno        = 0;
    char* end    = nullptr;
    const auto n = std::strtoull(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0' || n > max) {
        throw std::invalid_argument("expert split: '" + item + "' wants a whole number up to " +
                                    std::to_string(max));
    }
    return n;
}

double parse_number(const std::string& item, const std::string& value, double lo, double hi) {
    errno         = 0;
    char* end     = nullptr;
    const double f = std::strtod(value.c_str(), &end);
    if (value.empty() || errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(f) ||
        f < lo || f > hi) {
        throw std::invalid_argument("expert split: '" + item + "' wants a number in " +
                                    std::to_string(lo) + ".." + std::to_string(hi));
    }
    return f;
}

} // namespace

ExpertSplitPolicy parse_expert_split_policy(std::string_view spec, ExpertSplitPolicy base,
                                            std::uint32_t top_k) {
    constexpr std::uint64_t kMaxCalls = 1u << 30;
    std::size_t at = 0;
    const auto separator = [](char c) {
        return c == ',' || c == ';' || c == ' ' || c == '\t' || c == '\n';
    };
    while (at < spec.size()) {
        while (at < spec.size() && separator(spec[at])) { ++at; }
        std::size_t end = at;
        while (end < spec.size() && !separator(spec[end])) { ++end; }
        if (end == at) { break; }
        const std::string item(spec.substr(at, end - at));
        at = end;
        const auto eq = item.find('=');
        if (eq == std::string::npos) {
            base = expert_split_policy_preset(item, top_k);
            continue;
        }
        const std::string key = item.substr(0, eq), value = item.substr(eq + 1);
        auto& s               = base.split;
        auto& i               = base.idle;
        if (key == "preset") {
            base = expert_split_policy_preset(value, top_k);
        } else if (key == "pair_lin") {
            s.pair_linear = parse_number(item, value, 0.0, 4.0);
        } else if (key == "pair_quad") {
            s.pair_quadratic = parse_number(item, value, 0.0, 1.0);
        } else if (key == "tail_us") {
            s.copy_tail_us = parse_number(item, value, 0.0, 1e6);
        } else if (key == "premium_us") {
            s.copy_premium_us = parse_number(item, value, 0.0, 1e6);
        } else if (key == "dma_us_mb") {
            s.cpu_dma_us_per_mb = parse_number(item, value, 0.0, 1e4);
        } else if (key == "probe") {
            s.probe_calls = std::uint32_t(parse_uint(item, value, kMaxCalls));
        } else if (key == "narrow_probe") {
            s.narrow_probe_calls = std::uint32_t(parse_uint(item, value, kMaxCalls));
        } else if (key == "narrow_misses") {
            s.narrow_probe_misses = std::uint32_t(parse_uint(item, value, 1u << 16));
        } else if (key == "narrow_pairs") {
            s.narrow_pairs = std::uint32_t(parse_uint(item, value, 1u << 16));
        } else if (key == "narrow_copies") {
            s.narrow_copies = parse_bool(item, value);
        } else if (key == "poll_us") {
            i.poll_us = std::uint32_t(parse_uint(item, value, 1u << 20));
        } else if (key == "idle_ms") {
            i.deep_after_ms = std::uint32_t(parse_uint(item, value, 1u << 30));
        } else if (key == "idle_us") {
            i.deep_poll_us = std::uint32_t(parse_uint(item, value, 1u << 20));
        } else {
            throw std::invalid_argument("expert split: unknown key '" + key + "'");
        }
    }
    return base;
}

ExpertSplitPolicy expert_split_policy_from_env(const char* environment_variable,
                                               std::uint32_t top_k) {
    const char* value = environment_variable ? std::getenv(environment_variable) : nullptr;
    const auto base   = expert_split_policy_preset("width", top_k);
    if (value == nullptr || *value == '\0') { return base; }
    try {
        return parse_expert_split_policy(value, base, top_k);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::string(environment_variable) + ": " + error.what());
    }
}

std::string describe_expert_split_policy(const ExpertSplitPolicy& p) {
    char line[384];
    std::snprintf(line, sizeof line,
                  "pair_lin=%g pair_quad=%g tail_us=%g premium_us=%g dma_us_mb=%g probe=%u "
                  "narrow_pairs=%u narrow_probe=%u narrow_misses=%u narrow_copies=%d poll_us=%u "
                  "idle_ms=%u idle_us=%u",
                  p.split.pair_linear, p.split.pair_quadratic, p.split.copy_tail_us,
                  p.split.copy_premium_us, p.split.cpu_dma_us_per_mb, p.split.probe_calls,
                  p.split.narrow_pairs, p.split.narrow_probe_calls, p.split.narrow_probe_misses,
                  int(p.split.narrow_copies), p.idle.poll_us, p.idle.deep_after_ms,
                  p.idle.deep_poll_us);
    return line;
}

} // namespace ninfer
