#pragma once

// How a decode or verification call divides the routed experts its device cache lacks between
// copies to the GPU and products on the CPU, for every MoE family with host or disk experts: the
// split whose copies and CPU products end soonest by two straight lines fitted to earlier calls'
// copy and CPU times. The GPU takes the experts with the most pairs (a copy serves all of them at
// once; the CPU's work grows with each pair), the CPU the rest. A side left unused for eight calls
// takes one expert, so both lines follow the machine.
//
// ExpertSplitOptions lets a family price a call more closely than the two lines do (the CPU's
// products slow while copies stream, a copied expert costs the GPU work after the wait, a
// single-token call that cannot hide a copy behind a long CPU line should not probe one every
// eighth call). Its defaults are the split as it always was; expert_split_policy_preset("width")
// is the Dell G7 / Raon-1 Mini rule. ExpertIdlePoll is the same package's second knob: how the
// delivery's service thread polls for a request once nothing has called it for a while.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace ninfer {

// t = a + b x, fitted by least squares with exponential forgetting and the intercept drawn toward
// its prior: how long a call's copies take for the bytes they move, or its CPU products for the
// work they do (x in megabytes, t in microseconds). The prior line seeds the fit. A sample counts at
// most four times the line's value (or a quarter of it), so a copy queued behind other transfers or
// a descheduled CPU request moves the line gradually; and a negative intercept is refitted as zero,
// the line through the origin, since samples of one size (one expert while a side only probes)
// leave the slope to the prior's point.
class TimeFit {
public:
    TimeFit(double a, double b);
    void add(double x, double t, double weight = 1.0);
    [[nodiscard]] double at(double x) const { return a_ + b_ * x; }
    [[nodiscard]] double intercept() const noexcept { return a_; }
    [[nodiscard]] double slope() const noexcept { return b_; }

private:
    double prior_, a_, b_;
    double s0_ = 0, s1_ = 0, s2_ = 0, t0_ = 0, t1_ = 0;
};

// How ExpertSplit prices a call. Every default is the split before these options existed.
struct ExpertSplitOptions {
    // The CPU's work on an expert of p pairs: megabytes x (1 + pair_linear (p-1) +
    // pair_quadratic (p-1)^2). The decode of each stored block serves every token; the products
    // add about a quarter on a machine with VNNI and Zen's wide ports (the default), and 5-10%
    // for the first extra pair, convexly more past two, on AVX2 without VNNI (Dell G7 cpurows
    // bench, Q6_K + Q8_0 weighted by the expert's bytes: n=2 +5..9%, n=4 +22..49%).
    double pair_linear    = 0.25;
    double pair_quadratic = 0.0;
    // A copied expert ends its call later than the copy line says: the GPU runs the landed expert
    // after the wait (40-60 us of moe_rows1 at one token) where a CPU expert's product is a
    // fixed-point add, the CPU's products queue behind the copies on the copy stream, and a copy
    // lands in a lent slot instead of the tier's. Microseconds per copied expert, added to the
    // copies' line. (Sluice prices its synchronous copy as PCIe + GEMV, 229 + 15 us.) On the Dell
    // G7 the measured one-token effect of dropping every copy needs 300-450 us (expert_split.cpp).
    double copy_tail_us = 0.0;
    // The split keeps an expert on the CPU unless a copy beats it by this much (microseconds per
    // copied expert, added to the call's end rather than to the copies' line): near-ties go to the
    // CPU, whose time varies less than a copy's (it queues behind round copies and other DMA).
    double copy_premium_us = 0.0;
    // A copy reads the DRAM the CPU pool streams: the CPU's products end this much later for each
    // megabyte the call copies (microseconds per megabyte: a copied expert adds 7.5 MB x this to
    // the CPU's end). Sluice's two-bus model, thehun927/cascade-sm86
    // docs/phase3_step6c_redesign.md 2.1 (Apache-2.0): +82 us of DDR5 service per concurrent 5.6 MB
    // slab, bytes / DRAM bandwidth x 0.9. The CPU line is fitted without it: a call's CPU sample
    // taken with copies in flight has it taken off first (computed()).
    double cpu_dma_us_per_mb = 0.0;
    // A side left unused for this many calls takes one expert (the lines follow the machine).
    std::uint32_t probe_calls = 8;
    // A call of at most `narrow_pairs` pairs (one token's: top_k) is narrow; 0: none is. A narrow
    // call's CPU line is short (3-4 experts of 0.28 ms) against a copy of 1.2 ms, so a copy probe
    // there is a call that waits for its probe: it probes the copy side only after this many calls
    // without a copy, and only when the call misses at least `narrow_probe_misses` experts (the
    // CPU side then has work to hide the probe behind). Dell G7, plain one-token decode: the
    // eight-call probe was about 0.11 copies a call, 35-45 us of each 1.1 ms layer-call.
    std::uint32_t narrow_pairs         = 0;
    std::uint32_t narrow_probe_calls   = 8;
    std::uint32_t narrow_probe_misses  = 1;
    // False: a narrow call copies nothing but a probe (--expert-dma-share 0 for single tokens
    // only; wider calls keep the balance).
    bool narrow_copies = true;
};

// How the delivery's service thread waits for a request once the 500 ms window after its last
// call has passed: sleep `poll_us` and look again. After `deep_after_ms` more of no call at all (0:
// never) it sleeps `deep_poll_us` instead. The first call after a pause waits at most that long
// for the thread to see it. The legacy 20 us poll is 14.5k wakeups a second that keep the package
// out of its deep C-states (a Dell G7 idles at 1.4 W with no poller, 15.8 W with the 20 us one,
// 2.3 W with 250 us) and the chassis heat-soaked when the next burst starts.
struct ExpertIdlePoll {
    std::uint32_t poll_us       = 20;
    std::uint32_t deep_after_ms = 0;
    std::uint32_t deep_poll_us  = 1000;
    // The sleep after `idle_ms` milliseconds past the active window without a request.
    [[nodiscard]] std::uint32_t sleep_us(std::int64_t idle_ms) const noexcept {
        return deep_after_ms != 0 && idle_ms >= std::int64_t(deep_after_ms) ? deep_poll_us : poll_us;
    }
};

class ExpertSplit {
public:
    ExpertSplit();
    explicit ExpertSplit(const ExpertSplitOptions& options);
    void configure(const ExpertSplitOptions& options) { options_ = options; }
    [[nodiscard]] const ExpertSplitOptions& options() const noexcept { return options_; }
    // The CPU's work on one expert of `megabytes` stored bytes with `pairs` pairs: the decode of
    // each stored block serves every token, a token's products add about a quarter. (The legacy
    // model; a split's own is work().)
    [[nodiscard]] static double cpu_work(double megabytes, int pairs);
    // The same under this split's options.
    [[nodiscard]] double work(double megabytes, int pairs) const noexcept;
    // How many of a call's missing experts the CPU computes: the last ones of `pairs` (each
    // missing expert's pairs in the call, most first), all experts `megabytes` large. The first
    // `gpu_least` stay on the GPU whatever the times. `call_pairs` is the call's width in pairs
    // (0: unknown, never narrow).
    [[nodiscard]] std::size_t cpu_count(std::span<const int> pairs, double megabytes,
                                        std::size_t gpu_least = 0, std::size_t call_pairs = 0);
    // A call's copies of `megabytes` took `microseconds`; its CPU products of `work` took theirs.
    // `copied_mb` is what the call copied beside those products (0: nothing).
    void copied(double megabytes, double microseconds) { copy_.add(megabytes, microseconds); }
    void computed(double work, double microseconds, double copied_mb = 0.0);
    // Read-only live fitted lines and cost estimates (microseconds), adapted from AW1 e336bd3ec.
    [[nodiscard]] double copy_us(double megabytes) const noexcept { return copy_.at(megabytes); }
    [[nodiscard]] double cpu_us(double megabytes, int pairs = 1) const noexcept {
        return cpu_.at(work(megabytes, pairs));
    }
    [[nodiscard]] double cpu_marginal_us(double megabytes, int pairs = 1) const noexcept {
        const double delta = cpu_.at(work(megabytes, pairs)) - cpu_.at(0.0);
        return delta > 0.0 ? delta : 0.0;
    }
    [[nodiscard]] double copy_intercept_us() const noexcept { return copy_.intercept(); }
    [[nodiscard]] double copy_slope_us_per_mb() const noexcept { return copy_.slope(); }
    [[nodiscard]] double cpu_intercept_us() const noexcept { return cpu_.intercept(); }
    [[nodiscard]] double cpu_slope_us_per_mb() const noexcept { return cpu_.slope(); }
    // When the call ends if the GPU copies `gpu` experts of `megabytes` and the CPU does `work`
    // (its clean line's time, before the DMA's contention): the model cpu_count minimizes.
    [[nodiscard]] double end_us(std::size_t gpu, double megabytes, double cpu_work_units) const noexcept;

private:
    ExpertSplitOptions options_{};
    TimeFit copy_{10.0, 50.0}; // about 20 GB/s
    TimeFit cpu_{20.0, 100.0}; // about 10 GB/s, refitted by the first CPU calls
    std::uint32_t without_copies_ = 0, without_cpu_ = 0;
};

// ---- Split and idle-poll policy: presets and "key=value" overrides (NINFER_RAON_SPLIT). ----

struct ExpertSplitPolicy {
    ExpertSplitOptions split{};
    ExpertIdlePoll idle{};
};

// "legacy": the balanced split and the 20 us idle poll as they were. "width": the Dell G7 rule
// (expert_split.cpp has the numbers and where they come from): corrected prices, single-token
// calls probe the copy side every 256 calls and only with four or more misses, and a 250 us poll
// once the 500 ms window has passed (1 ms after five more seconds of silence).
// `top_k` sets what a narrow call is (one token's pairs); 0: no call is narrow.
[[nodiscard]] ExpertSplitPolicy expert_split_policy_preset(std::string_view name,
                                                           std::uint32_t top_k = 0);
// Applies preset words and "key=value" items (commas, semicolons or blanks) to `base` in order.
// Keys: preset=legacy|width; model: pair_lin pair_quad tail_us premium_us dma_us_mb; probes: probe
// narrow_probe narrow_misses narrow_pairs narrow_copies; idle: poll_us idle_ms idle_us.
// Throws std::invalid_argument naming a bad item.
[[nodiscard]] ExpertSplitPolicy parse_expert_split_policy(std::string_view spec,
                                                          ExpertSplitPolicy base = {},
                                                          std::uint32_t top_k = 0);
// The policy for `environment_variable` (unset or empty: the "width" preset).
[[nodiscard]] ExpertSplitPolicy expert_split_policy_from_env(const char* environment_variable,
                                                             std::uint32_t top_k);
[[nodiscard]] std::string describe_expert_split_policy(const ExpertSplitPolicy& policy);

} // namespace ninfer
