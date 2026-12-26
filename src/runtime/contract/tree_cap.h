#pragma once

// AW1 Glimmer M3 (track D): an adaptive draft-tree node budget, adapted from Basalt's
// `src/models/museglimmer/tree_cap.hpp` (jesdga95/basalt PR #4889, head 7bcefb22912b6d617f63957b2571e8267f272e91,
// MIT, Copyright (c) 2026 Jesús Gulfo). The comparison, deadband, step and rebaseline rules are the
// donor's; the node counting, the range, the step size and the cost signal are adapted to NInfer
// and to this host. Basalt's own text is quoted where a rule is unchanged.
//
// NInfer's models::dspine::ProposalTree counts the nodes AFTER the anchor (budget 1..31) and its
// build() takes a depth of 1..15; Basalt counts the root (16..64). This host's round is dominated by
// host-resident FFN weight traffic (about 11 GiB a round at six verification columns on AW1), so a
// verification column is expensive and the useful budgets are far below Basalt's: the measured
// sustained1024 optimum is 5 (tests/models/muse_glimmer_aw1/m3_tree.sh), which is why the range
// here is 2..15 and the initial step 2 rather than 4.
//
// The cost signal is the whole round's wall time, not CUDA events. Basalt measures draft and verify
// with stream events because its target and drafter are both on the card; here the critical path is
// the CPU's FFN product, the handshake's queue waits and the host copy back, none of which a
// device event sees. A round's wall time is the quantity the objective is defined on
// (committed tokens per elapsed millisecond), so it is measured directly.
//
// NOT WIRED into the engine in M3: see ALIENWARE1-GLIMMER-MILESTONE-3.md. The wiring is
// `--draft-tree auto`, a controller per request in sequence_core.cpp where
// `tree.emplace().budget` is set, and one observe() per tree round. This header and its test are
// the reusable part; the fixed budget the M3 measurements selected ships instead.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ninfer::runtime {

inline constexpr int kTreeCapAuto = 0;   // --draft-tree auto
inline constexpr int kTreeCapMin  = 2;   // nodes after the anchor
inline constexpr int kTreeCapMax  = 15;
inline constexpr int kTreeCapStart = 5;  // the measured sustained1024 optimum on AW1

// The donor's bounds, adapted: auto or a count inside the range.
[[nodiscard]] inline bool tree_cap_valid_requested(int cap) noexcept {
    return cap == kTreeCapAuto || (cap >= kTreeCapMin && cap <= kTreeCapMax);
}

[[nodiscard]] inline int tree_cap_clamp(int cap) noexcept {
    return std::clamp(cap, kTreeCapMin, kTreeCapMax);
}

[[nodiscard]] inline int tree_cap_resolve(int requested) noexcept {
    return requested == kTreeCapAuto ? kTreeCapStart : requested;
}

// One ordinary tree round.
struct TreeCapObservation {
    int cap = 0;            // the budget the round's draft ran at
    int accepted_draft = 0; // drafted nodes the target's own pick confirmed
    int offered = 0;        // drafted nodes the round offered
    double wall_ms = 0.0;   // the whole round: draft, verify, accept, commit, host copy back
};

// The donor's tokens advanced: the confirmed drafts plus the correction or bonus at the first
// mismatch. -1 when the observation cannot be scored.
[[nodiscard]] inline int tree_cap_tokens_advanced(const TreeCapObservation& o) noexcept {
    if (o.accepted_draft < 0 || o.offered < o.accepted_draft || o.wall_ms < 0.0 ||
        !std::isfinite(o.wall_ms)) {
        return -1;
    }
    return o.accepted_draft + 1;
}

[[nodiscard]] inline double tree_cap_rate(const TreeCapObservation& o) noexcept {
    const int advanced = tree_cap_tokens_advanced(o);
    if (advanced < 0 || o.wall_ms <= 0.0) { return -1.0; }
    return double(advanced) / o.wall_ms * 1000.0;
}

[[nodiscard]] inline double tree_cap_acceptance(const TreeCapObservation& o) noexcept {
    if (o.offered <= 0 || o.accepted_draft < 0 || o.accepted_draft > o.offered) { return 0.0; }
    return double(o.accepted_draft) / double(o.offered);
}

struct TreeCapEvent {
    int old_cap = 0;
    int new_cap = 0;
    double prior_rate = 0.0;
    double observed_rate = 0.0;
    double delta_pct = 0.0;
    int windows = 0;
};

// The donor's controller (tree_cap.hpp, TreeCapController), with its block length, deadband,
// workload-shift threshold and rules unchanged, and its range, step and cost signal adapted as the
// file header says.
//
// "Compares consecutive blocks of ordinary decode windows. Every block advances the real
// conversation; there are no candidate-only or benchmark windows." The donor's block is 32 windows
// rather than 8 because "eight windows (~34 tokens) showed block-to-block swings of tens of
// percent, so the cap changed about once per eight windows and paid a draft-graph drop/recapture
// for noise"; NInfer's draft graphs are per width, not per cap, so a cap change costs no
// recapture, but 32 windows still averages the noise out.
struct TreeCapController {
    static constexpr int kWindowSamples   = 32;
    static constexpr int kInitialStep     = 2;
    static constexpr double kDeadband     = 0.03;
    static constexpr double kWorkloadShift = 0.20;

    [[nodiscard]] int current_cap() const noexcept { return cap_; }
    void reset() noexcept { *this = TreeCapController{}; }

    std::vector<TreeCapEvent> take_events() {
        std::vector<TreeCapEvent> out;
        out.swap(events_);
        return out;
    }

    int observe(const TreeCapObservation& o) {
        if (o.cap != cap_ || tree_cap_rate(o) < 0.0) { return cap_; }
        advanced_ += tree_cap_tokens_advanced(o);
        if (o.offered > 0) {
            accepted_ += o.accepted_draft;
            offered_ += o.offered;
        }
        wall_ms_ += o.wall_ms;
        ++samples_;
        if (samples_ < kWindowSamples) { return cap_; }

        const double acceptance = offered_ > 0 ? double(accepted_) / double(offered_) : 0.0;
        const double rate = wall_ms_ > 0.0 ? double(advanced_) / wall_ms_ * 1000.0 : 0.0;
        if (rate <= 0.0) {
            clear_block();
            return cap_;
        }

        if (!has_baseline_) {
            baseline_rate_       = rate;
            baseline_acceptance_ = acceptance;
            has_baseline_        = true;
            direction_           = -1;
            step_                = kInitialStep;
        } else if (std::abs(acceptance - baseline_acceptance_) >= kWorkloadShift) {
            // "Rebaseline on a sharp acceptance shift. This does not identify text or cause."
            baseline_rate_       = rate;
            baseline_acceptance_ = acceptance;
            direction_           = -1;
            step_                = kInitialStep;
            prior_rate_          = rate;
            has_comparison_      = true;
            clear_block();
            return cap_;
        } else {
            const double delta = rate / baseline_rate_ - 1.0;
            if (delta < -kDeadband) {
                direction_ = -direction_;
                step_      = std::max(1, step_ / 2);
            } else if (delta > kDeadband) {
                // "The current direction improved measured throughput; keep following it."
            } else if ((cap_ == kTreeCapMin && direction_ < 0) ||
                       (cap_ == kTreeCapMax && direction_ > 0)) {
                // "Within the noise band at the boundary in the direction of travel, do not oscillate."
                baseline_rate_       = rate;
                baseline_acceptance_ = acceptance;
                prior_rate_          = rate;
                has_comparison_      = true;
                clear_block();
                return cap_;
            } else {
                // "Within the noise band, keep the direction and refine the step."
                step_ = std::max(1, step_ / 2);
            }
            baseline_rate_       = rate;
            baseline_acceptance_ = acceptance;
        }

        const int next = tree_cap_clamp(cap_ + direction_ * step_);
        if (next != cap_) {
            const double delta_pct = has_comparison_ ? (rate / prior_rate_ - 1.0) * 100.0 : 0.0;
            events_.push_back(TreeCapEvent{cap_, next, has_comparison_ ? prior_rate_ : rate, rate,
                                           delta_pct, samples_});
            cap_ = next;
        } else {
            // "Reverse at the boundary so continued conversation data can search back inward."
            direction_ = -direction_;
            step_      = 1;
        }
        prior_rate_     = rate;
        has_comparison_ = true;
        clear_block();
        return cap_;
    }

private:
    int cap_           = kTreeCapStart;
    int direction_     = -1;
    int step_          = kInitialStep;
    int accepted_      = 0;
    int offered_       = 0;
    int advanced_      = 0;
    int samples_       = 0;
    double wall_ms_    = 0.0;
    double baseline_rate_       = 0.0;
    double baseline_acceptance_ = 0.0;
    double prior_rate_          = 0.0;
    bool has_baseline_   = false;
    bool has_comparison_ = false;
    std::vector<TreeCapEvent> events_;

    void clear_block() noexcept {
        accepted_ = offered_ = advanced_ = samples_ = 0;
        wall_ms_                                  = 0.0;
    }
};

} // namespace ninfer::runtime
