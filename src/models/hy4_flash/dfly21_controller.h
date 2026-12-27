#pragma once

// Hy4.1 M5 T5: cost-aware verification-width controller for DFly2.1 and context-lookup proposals.
//
// Chooses how many proposed tokens a round verifies so that the expected committed tokens per
// millisecond of the round is largest. It changes only the verification width; the target's
// verification arithmetic, sampling and commit rules are untouched (a row that is verified is
// verified exactly as M4 verifies it).
//
// Reused and adapted code (attribution):
//  - The window rule (argmax over t of expected tokens / round cost) and the per-depth survival
//    blend are ported from Basalt-Ada include/basalt/core/draft_cum.hpp DraftRuleAdapt::window and
//    draft_rule_chance (KurrynDev13/Basalt-Ada 9cee10da1, MIT, Copyright 2026 Jesus Gulfo; itself
//    adapted from NInfer models/common/speculative/controller.cpp, Apache-2.0). M4 already carries
//    the keep() form of the same rule in dfly21.h; this header adds the window form.
//  - The probe that keeps a request from being locked out of drafting by a weak early estimate is
//    adapted from MtpAdaptiveSignal::needs_probe (schlambos/ninfer-nemochonk-3090
//    aw2-qwen4-max-throughput 8a4361b40, src/runtime/contract/mtp_adaptive.h, Apache-2.0):
//    kProbeObservations = 4, kProbeInterval = 8.
//  - The round-cost prior and the fallback are M4's Dfly21DraftRuleAdapt::cost (dfly21.h), passed
//    in as the m4_cost array, so an unwarmed or signal-less controller reproduces M4's cost.
// New in T5 (no donor models expert-miss demand per verified row): the round-cost model below,
// which regresses measured round time on the round's rows and its RAM and file expert misses, and
// predicts a candidate width's misses from the recent misses per row.
//
// Pure C++ with no CUDA dependency, so the offline fixtures build on any host.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ninfer::models::hy4_flash {

inline constexpr int kT5MaxDrafts = 7;              // Hy4 DFly2.1 and lookup cap at 7 drafts
inline constexpr int kT5MaxRows   = kT5MaxDrafts + 1;
inline constexpr int kT5CostSlots = 18;              // matches kDflyRuleMax + 2 in dfly21.h
inline constexpr int kT5HistSlots = 16;              // matches kDflyRuleMax

// Survival blend identical to dfly21_draft_rule_chance (M4, dfly21.h): 0.20 history, 0.80 draft.
inline float t5_chance(float hist, float p_cal) noexcept {
    const float hc = !(hist >= 0.02F) ? 0.02F : (hist > 0.98F ? 0.98F : hist);
    const float pc = !(p_cal >= 0.01F) ? 0.01F : (p_cal > 0.99F ? 0.99F : p_cal);
    const float x  = 0.20F * std::log(hc / (1.0F - hc)) + 0.80F * std::log(pc / (1.0F - pc));
    return 1.0F / (1.0F + std::exp(-x));
}

// Demand counters of one completed round (ExpertDeliveryStats deltas). `valid` is false when the
// executor has no expert delivery or the counters went backwards (reset).
struct T5RoundDemand {
    double ram_misses  = 0.0;
    double file_misses = 0.0;
    bool valid         = false;
};

// Cumulative counters as ExpertDeliveryStats reports them (ram_miss_count, file_miss_count);
// t5_demand_delta turns two snapshots into one round's demand.
struct T5DemandCounters {
    std::uint64_t ram_misses  = 0;
    std::uint64_t file_misses = 0;
    bool present              = false;
};

inline T5RoundDemand t5_demand_delta(const T5DemandCounters& before, const T5DemandCounters& after) {
    T5RoundDemand d;
    if (!before.present || !after.present || after.ram_misses < before.ram_misses ||
        after.file_misses < before.file_misses) {
        return d;
    }
    d.ram_misses  = double(after.ram_misses - before.ram_misses);
    d.file_misses = double(after.file_misses - before.file_misses);
    d.valid       = true;
    return d;
}

// Misses a round of `rows` rows is expected to take: m_row * rows^gamma, RAM and file apart, from
// the recent rounds. gamma < 1 when rows share experts; the M3 route trace replayed at 3,801 slots
// gave gamma 0.99-1.04 for 2-4 rows (evidence-m5-t5/route_width_3801.txt), hence the 0.95 prior.
class T5ExpertDemand {
public:
    void observe(int rows, const T5RoundDemand& d) noexcept {
        if (!d.valid || rows < 1 || rows > kT5MaxRows) { return; }
        const double scale = std::pow(double(rows), gamma_);
        const double ram   = d.ram_misses / scale;
        const double file  = d.file_misses / scale;
        if (n_ < 0.5) {
            ram_row_  = ram;
            file_row_ = file;
        } else {
            ram_row_ += kAlpha * (ram - ram_row_);
            file_row_ += kAlpha * (file - file_row_);
        }
        n_ = std::min(n_ + 1.0, 1e6);
        // gamma: a decayed log-log slope of total misses on rows, shrunk toward the prior.
        const double tot = d.ram_misses + d.file_misses;
        if (tot >= 1.0) {
            const double x = std::log(double(rows)), y = std::log(tot);
            sw_ = kDecay * sw_ + 1.0;
            sx_ = kDecay * sx_ + x;
            sy_ = kDecay * sy_ + y;
            sxx_ = kDecay * sxx_ + x * x;
            sxy_ = kDecay * sxy_ + x * y;
            const double mx = sx_ / sw_, my = sy_ / sw_, vx = sxx_ / sw_ - mx * mx;
            if (vx > 0.02 && sw_ > 8.0) {
                const double slope = (sxy_ / sw_ - mx * my) / vx;
                const double w     = std::min(1.0, sw_ * vx / 4.0);
                gamma_ = std::clamp((1.0 - w) * kGammaPrior + w * slope, kGammaMin, kGammaMax);
            }
        }
    }
    [[nodiscard]] double ram(int rows) const noexcept { return ram_row_ * std::pow(double(rows), gamma_); }
    [[nodiscard]] double file(int rows) const noexcept { return file_row_ * std::pow(double(rows), gamma_); }
    [[nodiscard]] double gamma() const noexcept { return gamma_; }
    [[nodiscard]] bool warm() const noexcept { return n_ >= 3.0; }
    [[nodiscard]] double observations() const noexcept { return n_; }

private:
    static constexpr double kAlpha = 0.25, kDecay = 0.98;
    static constexpr double kGammaPrior = 0.95, kGammaMin = 0.6, kGammaMax = 1.15;
    double ram_row_ = 0.0, file_row_ = 0.0, n_ = 0.0, gamma_ = kGammaPrior;
    double sw_ = 0.0, sx_ = 0.0, sy_ = 0.0, sxx_ = 0.0, sxy_ = 0.0;
};

// Round time (ms) = b0 + b1 (rows - 1) + b2 ram_misses + b3 file_misses, a ridge regression with
// exponential forgetting over the measured rounds. Its prior is M4's cost line for b0/b1 and the
// transfer time of one Hy4 expert (~4.2 MB) for b2/b3: ~0.18 ms over PCIe 4.0 from pinned RAM
// (M4 diag1a: 23.2 GB/s) and ~0.72 ms from the two NVMe drives (M4: ~5.8 GB/s), both before
// overlap, which the fit then corrects.
class T5RoundCost {
public:
    static constexpr int kFeatures = 4;

    void observe(int rows, double ms, const T5RoundDemand& d, double winsor_lo = 0.50,
                 double winsor_hi = 1.60) noexcept {
        if (rows < 1 || rows > kT5MaxRows || !std::isfinite(ms) || !(ms > 0.0)) { return; }
        if (warm_[rows] < 2) { ++warm_[rows]; return; } // a width's first rounds capture graphs
        double ms_fit = ms;
        double ref    = 0.0;
        if (solved_ && n_ >= 8.0) {
            ref = theta_[0] + theta_[1] * double(rows - 1);
            if (demand_seen_ && d.valid) {
                ref += theta_[2] * d.ram_misses + theta_[3] * d.file_misses;
            }
        } else if (row_n_[rows] >= 3) {
            ref = row_ema_[rows];
        }
        if (ref > 0.0 && std::isfinite(ref) && winsor_hi > 1.0 && winsor_lo > 0.0 &&
            winsor_lo < 1.0) {
            ms_fit = std::clamp(ms_fit, winsor_lo * ref, winsor_hi * ref);
        }
        if (row_n_[rows] == 0) {
            row_ema_[rows] = ms_fit;
        } else {
            row_ema_[rows] += 0.25 * (ms_fit - row_ema_[rows]);
        }
        row_n_[rows] = std::min(row_n_[rows] + 1, 1 << 20);
        const double x[kFeatures] = {1.0, double(rows - 1), d.valid ? d.ram_misses : 0.0,
                                     d.valid ? d.file_misses : 0.0};
        for (int i = 0; i < kFeatures; ++i) {
            for (int j = 0; j < kFeatures; ++j) { a_[i][j] = kForget * a_[i][j] + x[i] * x[j]; }
            b_[i] = kForget * b_[i] + x[i] * ms_fit;
        }
        n_ = kForget * n_ + 1.0;
        demand_seen_ = demand_seen_ || d.valid;
        solved_ = false;
    }

    // The fitted coefficients against `prior` (b0, b1 from M4's line; b2, b3 transfer priors).
    void solve(const double (&prior)[kFeatures]) const noexcept {
        double m[kFeatures][kFeatures + 1];
        const double sigma_y = 25.0; // ms, residual scale of a round
        const double sigma_p[kFeatures] = {15.0, 8.0, 0.15, 0.5};
        for (int i = 0; i < kFeatures; ++i) {
            for (int j = 0; j < kFeatures; ++j) { m[i][j] = a_[i][j]; }
            const double p = (sigma_y * sigma_y) / (sigma_p[i] * sigma_p[i]);
            m[i][i] += p;
            m[i][kFeatures] = b_[i] + p * prior[i];
        }
        // Gaussian elimination with partial pivoting on the 4x4 (always positive definite).
        for (int c = 0; c < kFeatures; ++c) {
            int piv = c;
            for (int r = c + 1; r < kFeatures; ++r) {
                if (std::abs(m[r][c]) > std::abs(m[piv][c])) { piv = r; }
            }
            if (piv != c) {
                for (int k = 0; k <= kFeatures; ++k) { std::swap(m[c][k], m[piv][k]); }
            }
            const double inv = 1.0 / m[c][c];
            for (int r = 0; r < kFeatures; ++r) {
                if (r == c) { continue; }
                const double f = m[r][c] * inv;
                for (int k = c; k <= kFeatures; ++k) { m[r][k] -= f * m[c][k]; }
            }
        }
        for (int i = 0; i < kFeatures; ++i) { theta_[i] = m[i][kFeatures] / m[i][i]; }
        // Bounds: no negative marginal cost, and no coefficient past what the hardware allows.
        theta_[1] = std::clamp(theta_[1], 0.0, std::max(3.0 * prior[1], 30.0));
        theta_[2] = std::clamp(theta_[2], 0.0, 1.0);
        theta_[3] = std::clamp(theta_[3], 0.0, 3.0);
        theta_[0] = std::max(theta_[0], 0.25 * prior[0]);
        solved_ = true;
    }

    [[nodiscard]] double coef(int i) const noexcept { return theta_[i]; }
    [[nodiscard]] double observations() const noexcept { return n_; }
    [[nodiscard]] bool demand_seen() const noexcept { return demand_seen_; }
    [[nodiscard]] bool solved() const noexcept { return solved_; }

private:
    static constexpr double kForget = 0.985;
    double a_[kFeatures][kFeatures]{};
    double b_[kFeatures]{};
    double n_ = 0.0;
    int warm_[kT5MaxRows + 1]{};
    double row_ema_[kT5MaxRows + 1]{};
    int row_n_[kT5MaxRows + 1]{};
    bool demand_seen_ = false;
    mutable double theta_[kFeatures]{};
    mutable bool solved_ = false;
};

// Per-request survival of one proposal source by depth (M4 Dfly21SeqSurvival's decayed counts and
// Dfly21DraftRuleAdapt::fill's Beta prior), plus the probe state that prevents a lockout.
struct T5SourceSurvival {
    static constexpr float kPriorAlpha = 2.0F, kPriorMass = 3.4F;
    static constexpr int kProbeObservations = 4, kProbeInterval = 8;
    float attempts[kT5HistSlots]{};
    float accepts[kT5HistSlots]{};
    int observed_first = 0; // rounds that verified the first proposal
    int stale          = 0; // rounds since the first proposal was last verified

    void observe(int proposed, int accepted) noexcept {
        const float d = proposed > 0 ? 0.92F : 0.95F;
        for (int j = 0; j < kT5HistSlots; ++j) {
            attempts[j] *= d;
            accepts[j] *= d;
        }
        const int tested = std::min(proposed, accepted + 1);
        for (int j = 0; j < tested && j < kT5HistSlots; ++j) {
            attempts[j] += 1.0F;
            accepts[j] += j < accepted ? 1.0F : 0.0F;
        }
        if (proposed > 0) {
            observed_first = std::min(observed_first + 1, 1 << 20);
            stale          = 0;
        } else {
            stale = std::min(stale + 1, 1 << 20);
        }
    }
    void hist(float (&out)[kT5HistSlots]) const noexcept {
        const float emp0   = (kPriorAlpha + accepts[0]) / (kPriorMass + attempts[0]);
        const float deeper = emp0 < kPriorAlpha / kPriorMass ? kPriorMass * emp0 : kPriorAlpha;
        for (int j = 0; j < kT5HistSlots; ++j) {
            const float e = j == 0 ? emp0 : (deeper + accepts[j]) / (kPriorMass + attempts[j]);
            out[j]        = std::clamp(e, 0.02F, 0.98F);
        }
    }
    [[nodiscard]] bool needs_probe() const noexcept {
        return observed_first < kProbeObservations || stale >= kProbeInterval;
    }
};

// What the core passes in from M4's state, so that every signal the T5 model lacks falls back to
// exactly what M4 would use.
struct T5FallbackRule {
    float cost[kT5CostSlots]{}; // Dfly21DraftRule::cost (index = rows; 0 = a round without drafts)
    float hist[kT5HistSlots]{}; // Dfly21DraftRule::hist (DFly survival by depth)
};

struct T5ControllerConfig {
    // Least calibrated draft probability a kept draft may have (depth 0, 1, 2+): M4's
    // 0.55/0.60/0.65 (upstream f936fdd / EVICT floor). The offline sweep over 0.30-0.70 on the
    // selection request picked these same values (evidence-m5-t5/replay/floor_sweep.txt).
    float floor[3] = {0.55F, 0.60F, 0.65F};
    // Draft j continues while its window's tokens/ms does not drop below the best so far.
    // Changed from 0.04F -> 0.0F: slack widened marginal prose/JSON/sampled rounds in M5.
    float continue_slack = 0.0F;
    // Rounds of model evidence at which the T5 cost fully replaces M4's line.
    double full_weight_rounds = 24.0;
    // When true, choose() enforces floor[min(k-1, 2)] strictly before accepting draft k-1.
    // Default false preserves synthetic unit tests (test_t5_controller.cpp); enabled in serving
    // via t5_controller_config_from_env() (NINFER_DFLY_T5_CHOOSE_FLOOR, default 1).
    bool enforce_choose_floor = false;
    // When false, skip_drafts() disables periodic forced cold probing (stale >= kProbeInterval)
    // while still measuring brand-new requests (observed_first < kProbeObservations).
    // Default true preserves unit test test_probe_prevents_lockout(); disabled in serving via
    // t5_controller_config_from_env() (NINFER_DFLY_T5_PROBE, default 0).
    bool enable_periodic_probe = true;
    // Empirical super-linear expert-miss cliff gate (routes.bin decode-only unique experts/layer:
    // T=1->2 +8.96, T=2->3 +8.66, T=3->4 +9.37, T=4->5 +13.34 cliff requiring p_cum >= 0.73).
    // For draft index j >= cliff_draft_idx (j=3 -> T=4->5), require cumulative survival >= eff_cliff_p.
    // On hot streaks (per-sequence hist[0] > cliff_hot_hist), smoothly relax from cliff_cum_p
    // toward cliff_hot_p so code_t0/edit_t0/think_math keep high-acceptance T=5..8 bursts while
    // cold prose/JSON rounds stay tight at T<=4.
    int cliff_draft_idx    = 3;
    float cliff_cum_p      = 0.73F;
    float cliff_hot_p      = 0.55F;
    float cliff_hot_hist   = 0.68F;
    // Lightweight online acceptance calibration (per-depth EMA ratio actual / predicted,
    // clamped [0.60, 1.30]). Struct default false keeps unit tests deterministic; enabled in
    // serving via t5_controller_config_from_env() (NINFER_DFLY_T5_CAL, default 1).
    bool enable_online_cal = false;
    // Separate greedy vs sampled online calibration prior/clamps (matches w4-t1/t2 champion
    // greedy [4.0, 0.80..1.30] -> 18.99 code_t0 / 20.11 edit_t0 and w3-e sampled [12.0, 0.75..1.25]
    // -> 21.52 prose_sampled).
    float cal_prior         = 4.0F;
    float cal_min           = 0.80F;
    float cal_max           = 1.30F;
    float cal_sampled_prior = 12.0F;
    float cal_sampled_min   = 0.75F;
    float cal_sampled_max   = 1.25F;
    // When true (NINFER_DFLY_T5_CAL_FLOOR, default 0 for safe A/B), apply calibrated_p(j, probs[j])
    // to floor[j] for j >= 1 (keeping j == 0 strictly on raw probs[0] for M4 greedy parity!).
    bool cal_floor_j1      = false;
    // When true (NINFER_DFLY_T5_CLIFF_ONCE, default 0), enforce the T=4->5 cumulative cliff gate
    // strictly at i == cliff_draft_idx rather than re-gating T=6..8 against the T=4->5 threshold.
    bool cliff_once        = false;
    // Robust round-cost conditioning against single cold NVMe latency spikes (#174):
    // winsorize observe() ms to [cost_winsor_lo, cost_winsor_hi] * ref once warmed, and bound
    // cost_rows_[t] against both step ratio and linear slope from cost_rows_[1] (physical NVMe
    // envelope derived from #21 routes.bin; preserves all hot/cold unit-test ratios <= 1.75x).
    double cost_winsor_lo      = 0.50;
    double cost_winsor_hi      = 1.60;
    double max_step_cost_ratio = 1.75;
    double max_row_cost_slope  = 0.75;
    // Anti-collapse guard for proven high-survival streaks (enabled in serving via
    // NINFER_DFLY_T5_COLLAPSE_H=0.70, NINFER_DFLY_T5_COLLAPSE_P=0.55; struct default 0.0 keeps
    // synthetic unit tests exact). Prevents cal_ratio dip / noisy cost spike from collapsing a
    // hist[0] >= 0.70 request whose draft 0 already passed greedy j==0 into plain T=1 steps.
    float collapse_guard_hist  = 0.0F;
    float collapse_guard_p     = 0.55F;
};

inline T5ControllerConfig t5_controller_config_from_env() {
    auto parse_bool = [](const char* name, bool def) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        return std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 || std::strcmp(e, "on") == 0;
    };
    auto parse_float = [](const char* name, float def, float lo, float hi) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end == e || !std::isfinite(v)) { return def; }
        return std::clamp(v, lo, hi);
    };
    auto parse_int = [](const char* name, int def, int lo, int hi) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e) { return def; }
        return int(std::clamp<long>(v, lo, hi));
    };
    T5ControllerConfig cfg;
    cfg.floor[0]              = parse_float("NINFER_DFLY_T5_FLOOR0", 0.55F, 0.0F, 1.0F);
    cfg.floor[1]              = parse_float("NINFER_DFLY_T5_FLOOR1", 0.60F, 0.0F, 1.0F);
    cfg.floor[2]              = parse_float("NINFER_DFLY_T5_FLOOR2", 0.65F, 0.0F, 1.0F);
    cfg.continue_slack        = parse_float("NINFER_DFLY_T5_SLACK", 0.0F, 0.0F, 0.25F);
    cfg.full_weight_rounds    = double(parse_float("NINFER_DFLY_T5_FULL_ROUNDS", 24.0F, 1.0F, 1000.0F));
    cfg.enforce_choose_floor  = parse_bool("NINFER_DFLY_T5_CHOOSE_FLOOR", true);
    cfg.enable_periodic_probe = parse_bool("NINFER_DFLY_T5_PROBE", false);
    cfg.cliff_draft_idx       = parse_int("NINFER_DFLY_T5_CLIFF_J", 3, 0, kT5MaxDrafts - 1);
    cfg.cliff_cum_p           = parse_float("NINFER_DFLY_T5_CLIFF_P", 0.73F, 0.0F, 1.0F);
    cfg.cliff_hot_p           = parse_float("NINFER_DFLY_T5_CLIFF_HOT_P", 0.55F, 0.0F, 1.0F);
    cfg.cliff_hot_hist        = parse_float("NINFER_DFLY_T5_CLIFF_HOT_H", 0.68F, 0.0F, 1.0F);
    cfg.enable_online_cal     = parse_bool("NINFER_DFLY_T5_CAL", true);
    cfg.cal_prior             = parse_float("NINFER_DFLY_T5_CAL_PRIOR", 4.0F, 0.5F, 64.0F);
    cfg.cal_min               = parse_float("NINFER_DFLY_T5_CAL_MIN", 0.80F, 0.10F, 1.0F);
    cfg.cal_max               = parse_float("NINFER_DFLY_T5_CAL_MAX", 1.30F, 1.0F, 2.0F);
    cfg.cal_sampled_prior     = parse_float("NINFER_DFLY_T5_CAL_SAMPLED_PRIOR", 12.0F, 0.5F, 64.0F);
    cfg.cal_sampled_min       = parse_float("NINFER_DFLY_T5_CAL_SAMPLED_MIN", 0.75F, 0.10F, 1.0F);
    cfg.cal_sampled_max       = parse_float("NINFER_DFLY_T5_CAL_SAMPLED_MAX", 1.25F, 1.0F, 2.0F);
    cfg.cal_floor_j1          = parse_bool("NINFER_DFLY_T5_CAL_FLOOR", false);
    cfg.cliff_once            = parse_bool("NINFER_DFLY_T5_CLIFF_ONCE", false);
    cfg.cost_winsor_lo        = double(parse_float("NINFER_DFLY_T5_WINSOR_LO", 0.50F, 0.10F, 0.99F));
    cfg.cost_winsor_hi        = double(parse_float("NINFER_DFLY_T5_WINSOR_HI", 1.60F, 1.05F, 10.0F));
    cfg.max_step_cost_ratio   = double(parse_float("NINFER_DFLY_T5_MAX_STEP_RATIO", 1.75F, 1.0F, 4.0F));
    cfg.max_row_cost_slope    = double(parse_float("NINFER_DFLY_T5_MAX_ROW_SLOPE", 0.75F, 0.05F, 4.0F));
    cfg.collapse_guard_hist   = parse_float("NINFER_DFLY_T5_COLLAPSE_H", 0.70F, 0.0F, 1.0F);
    cfg.collapse_guard_p      = parse_float("NINFER_DFLY_T5_COLLAPSE_P", 0.55F, 0.0F, 1.0F);
    return cfg;
}

// The controller. One per engine (round costs and demand are the engine's); survival is the
// request's (T5SourceSurvival for lookup, M4's Dfly21SeqSurvival history for DFly via `hist`).
class T5WidthController {
public:
    explicit T5WidthController(T5ControllerConfig cfg = {}) : cfg_(cfg) {}

    // Before a round: M4's rule values. M4's cost line measures a round with its drafting, so the
    // drafter's own time is taken off it here; the T5 model measures verification alone.
    void begin_round(const T5FallbackRule& m4) noexcept {
        m4_ = m4;
        // Only strip drafter ms when M4's cost array carries real millisecond timings (avoid
        // subtracting 2.8 ms from M4's dimensionless cold-start prior cost[1] == 1.0).
        const bool m4_is_ms = m4.cost[1] > draft_base_ms_;
        const auto m4_verify = [&](int rows) {
            const double c = double(m4.cost[rows]);
            if (!m4_is_ms || rows < 2) { return c; }
            const double d = draft_base_ms_ + draft_step_ms_ * (rows - 1);
            return std::max(0.5 * c, c - d);
        };
        const double prior[T5RoundCost::kFeatures] = {
            std::max(1e-3, m4_verify(1)), std::max(0.0, m4_verify(2) - m4_verify(1)), ram_ms_prior_,
            file_ms_prior_};
        if (cost_.observations() > 0.5) { cost_.solve(prior); }
        const double w = std::min(1.0, cost_.observations() / cfg_.full_weight_rounds);
        for (int rows = 1; rows <= kT5MaxRows; ++rows) {
            const double m4c = m4_verify(rows);
            double c         = m4c;
            if (cost_.solved() && w > 0.0) {
                double t5 = cost_.coef(0) + cost_.coef(1) * double(rows - 1);
                if (cost_.demand_seen() && demand_.warm()) {
                    t5 += cost_.coef(2) * demand_.ram(rows) + cost_.coef(3) * demand_.file(rows);
                }
                c = w * t5 + (1.0 - w) * m4c;
            }
            if (!(c > 0.0) || !std::isfinite(c)) { c = m4c > 0.0 ? m4c : 1.0; }
            cost_rows_[rows] = c;
        }
        // A wider round never costs less than a narrower one, and a noisy cold NVMe spike can
        // never push marginal cost past the physical step/slope envelope from cost_rows_[1].
        for (int rows = 2; rows <= kT5MaxRows; ++rows) {
            double c = std::max(cost_rows_[rows], cost_rows_[rows - 1]);
            if (cfg_.max_step_cost_ratio > 1.0) {
                c = std::min(c, cost_rows_[rows - 1] * cfg_.max_step_cost_ratio);
            }
            if (cfg_.max_row_cost_slope > 0.0) {
                c = std::min(c, cost_rows_[1] * (1.0 + cfg_.max_row_cost_slope * double(rows - 1)));
            }
            cost_rows_[rows] = c;
        }
        const double m40 = m4.cost[0] > 0.0F ? double(m4.cost[0]) : cost_rows_[1];
        cost_plain_ = w > 0.0 && cost_.solved() ? std::min(m40, cost_rows_[1]) : m40;
    }

    // Predicted verification time of a round of `rows` rows (1..8), ms.
    [[nodiscard]] double round_cost(int rows) const noexcept {
        return cost_rows_[std::clamp(rows, 1, kT5MaxRows)];
    }
    [[nodiscard]] double draft_step_ms() const noexcept { return draft_step_ms_; }
    [[nodiscard]] double draft_base_ms() const noexcept { return draft_base_ms_; }

    // Whether to run the drafter at all this round. Survival only (no draft probabilities yet),
    // as M4's skip_drafts, but a request that has rarely verified a first draft, or not for
    // kProbeInterval rounds, always drafts (no persistent lockout).
    [[nodiscard]] bool skip_drafts(const T5SourceSurvival& seq, const float (&hist)[kT5HistSlots],
                                   int cap) const noexcept {
        if (cap <= 0) { return true; }
        // Match M4 Dfly21DraftRuleAdapt::skip_drafts (dfly21_rule.h:301): never lock out a
        // request whose survival >= 0.22 before conditional confidence filtering can pick
        // high-certainty runs (fixes w2-a/w2-e prose_sampled lockout at draft_n=5!).
        if (hist[0] >= 0.22F) { return false; }
        const bool probe = cfg_.enable_periodic_probe
                               ? seq.needs_probe()
                               : (seq.observed_first < T5SourceSurvival::kProbeObservations);
        if (probe) { return false; }
        const double one = 1.0 / cost_plain_;
        double c = 1.0, e = 1.0;
        for (int k = 1; k <= cap && k <= kT5MaxDrafts; ++k) {
            c *= double(hist[k - 1]);
            e += c;
            const double step_extra = cost_rows_[1] > 2.0 ? (draft_base_ms_ + draft_step_ms_ * k) : 0.0;
            const double ms = round_cost(k + 1) + step_extra;
            if (e / ms > one) { return false; }
        }
        return true;
    }

    // Lightweight online acceptance calibration: ratio of EMA actual accepted vs predicted p
    // per depth bucket (0, 1, 2+), with separate greedy (w2-e: prior=4.0, [0.60, 1.30]) and
    // sampled (w3-e: prior=12.0, [0.75, 1.25]) stats and clamps.
    [[nodiscard]] float cal_ratio(int j, bool greedy = true) const noexcept {
        if (!cfg_.enable_online_cal) { return 1.0F; }
        const int b      = std::clamp(j, 0, 2);
        const int r      = greedy ? 0 : 1;
        const double pri = double(greedy ? cfg_.cal_prior : cfg_.cal_sampled_prior);
        const double lo  = double(greedy ? cfg_.cal_min : cfg_.cal_sampled_min);
        const double hi  = double(greedy ? cfg_.cal_max : cfg_.cal_sampled_max);
        const double num = pri + cal_act_[r][b];
        const double den = pri + cal_pred_[r][b];
        return float(std::clamp(num / std::max(1e-6, den), lo, hi));
    }

    [[nodiscard]] float calibrated_p(int j, float p, bool greedy = true) const noexcept {
        if (!cfg_.enable_online_cal || !std::isfinite(p)) { return p; }
        return std::clamp(p * cal_ratio(j, greedy), 0.01F, 0.99F);
    }

    void observe_acceptance(const float* pred_probs, int verified_drafts, int accepted,
                            bool greedy = true) noexcept {
        if (!cfg_.enable_online_cal || !pred_probs || verified_drafts <= 0) { return; }
        const int r      = greedy ? 0 : 1;
        const int tested = std::min({verified_drafts, accepted + 1, kT5MaxDrafts});
        for (int b = 0; b < 3; ++b) {
            cal_pred_[r][b] *= kCalDecay;
            cal_act_[r][b] *= kCalDecay;
        }
        for (int j = 0; j < tested; ++j) {
            const int b   = std::min(j, 2);
            const float p = std::isfinite(pred_probs[j]) ? std::clamp(pred_probs[j], 0.01F, 0.99F) : 0.5F;
            cal_pred_[r][b] += double(p);
            cal_act_[r][b] += (j < accepted) ? 1.0 : 0.0;
        }
    }

    // Effective cumulative-survival threshold at draft depth j >= cliff_draft_idx.
    // Combines per-sequence acceptance hotness (hist[0]) with live T=4->5 marginal cost ratio
    // once the round-cost model is warmed.
    [[nodiscard]] float effective_cliff_p(const float (&hist)[kT5HistSlots]) const noexcept {
        if (!(cfg_.cliff_cum_p > 0.0F)) { return 0.0F; }
        if (cfg_.cliff_hot_p >= cfg_.cliff_cum_p) { return cfg_.cliff_cum_p; }
        float t_hot = 0.0F;
        if (cfg_.cliff_hot_hist < 1.0F && hist[0] > cfg_.cliff_hot_hist) {
            const float span = std::max(0.05F, 0.85F - cfg_.cliff_hot_hist);
            t_hot            = std::clamp((hist[0] - cfg_.cliff_hot_hist) / span, 0.0F, 1.0F);
        }
        float t_cost = 0.0F;
        if (cost_.observations() >= cfg_.full_weight_rounds && cost_rows_[4] > 0.0) {
            const float ratio = float(cost_rows_[5] / cost_rows_[4]);
            if (ratio < 1.24F) {
                t_cost = std::clamp((1.24F - ratio) / 0.14F, 0.0F, 1.0F);
            }
        }
        const float t = std::max(t_hot, t_cost);
        return cfg_.cliff_cum_p + t * (cfg_.cliff_hot_p - cfg_.cliff_cum_p);
    }

    // Streaming decision while drafting: keep draft j (probs[0..j] are calibrated probabilities).
    // Removes draft_base_ms_ sunk bias from keep() comparison (only marginal per-draft step_ms
    // applies when costs are in ms) and enforces adaptive T=4->5+ cumulative survival cliff.
    [[nodiscard]] bool keep(const float* probs, int j, const float (&hist)[kT5HistSlots],
                            bool greedy = true) const noexcept {
        if (j < 0 || j >= kT5MaxDrafts) { return false; }
        const float fp = (cfg_.cal_floor_j1 && j >= 1) ? calibrated_p(j, probs[j], greedy) : probs[j];
        if (!(fp >= cfg_.floor[std::min(j, 2)])) { return false; }
        const float cliff_p  = effective_cliff_p(hist);
        const double step_ms = cost_rows_[1] > 2.0 ? draft_step_ms_ : 0.0;
        double c = 1.0, e = 1.0, best = 1.0 / round_cost(1);
        for (int i = 0; i <= j; ++i) {
            c *= double(t5_chance(hist[i], calibrated_p(i, probs[i], greedy)));
            const bool check_cliff =
                cfg_.cliff_once ? (i == cfg_.cliff_draft_idx) : (i >= cfg_.cliff_draft_idx);
            if (check_cliff && cliff_p > 0.0F && c < double(cliff_p)) {
                return false;
            }
            e += c;
            const double r = e / (round_cost(i + 2) + step_ms * double(i + 1));
            if (i < j) {
                best = std::max(best, r);
            } else {
                return r >= best * (1.0 - double(cfg_.continue_slack));
            }
        }
        return false;
    }

    // After drafting `made` drafts: the drafts to verify (0..made), the argmax of expected
    // committed tokens (the target's own token included) over measured-and-predicted round time.
    // Basalt-Ada DraftRuleAdapt::window, with optional strict min_p floor and adaptive cliff gate.
    [[nodiscard]] int choose(const float* probs, int made, const float (&hist)[kT5HistSlots],
                             double drafted_ms, double* expected = nullptr,
                             bool greedy = true) const noexcept {
        made = std::clamp(made, 0, kT5MaxDrafts);
        const float cliff_p = effective_cliff_p(hist);
        const double sunk   = std::max(0.0, drafted_ms);
        double c = 1.0, e = 1.0;
        double best = e / (sunk + round_cost(1));
        int best_k = 0;
        double best_e = 1.0;
        for (int k = 1; k <= made; ++k) {
            const int j = k - 1;
            if (probs != nullptr && cfg_.enforce_choose_floor) {
                const float fp =
                    (cfg_.cal_floor_j1 && j >= 1) ? calibrated_p(j, probs[j], greedy) : probs[j];
                if (!(fp >= cfg_.floor[std::min(j, 2)])) { break; }
            }
            c *= double(probs ? t5_chance(hist[j], calibrated_p(j, probs[j], greedy)) : hist[j]);
            const bool check_cliff =
                cfg_.cliff_once ? (j == cfg_.cliff_draft_idx) : (j >= cfg_.cliff_draft_idx);
            if (probs != nullptr && check_cliff && cliff_p > 0.0F && c < double(cliff_p)) {
                break;
            }
            e += c;
            const double r = e / (sunk + round_cost(k + 1));
            if (r > best) {
                best   = r;
                best_k = k;
                best_e = e;
            }
        }
        // Anti-collapse guard: never drop a proven-hot sequence (hist[0] >= collapse_guard_hist)
        // back to plain T=1 when draft 0 was already made and meets collapse_guard_p.
        if (probs != nullptr && made >= 1 && best_k == 0 && cfg_.collapse_guard_hist > 0.0F &&
            hist[0] >= cfg_.collapse_guard_hist && std::isfinite(probs[0]) &&
            probs[0] >= cfg_.collapse_guard_p) {
            best_k = 1;
            best_e = 1.0 + double(t5_chance(hist[0], calibrated_p(0, probs[0], greedy)));
        }
        if (expected) { *expected = best_e; }
        return best_k;
    }

    // Lookup proposals: no per-token probability, so depth survival alone; a request whose lookup
    // survival is still unmeasured (or stale) verifies what was found, as M4 does.
    [[nodiscard]] int choose_lookup(int found, const T5SourceSurvival& seq,
                                    double* expected = nullptr) const noexcept {
        if (found <= 0) { return 0; }
        if (seq.needs_probe()) {
            if (expected) { *expected = -1.0; }
            return found;
        }
        float hist[kT5HistSlots];
        seq.hist(hist);
        return choose(nullptr, found, hist, 0.0, expected);
    }

    // After a round that verified `rows` rows (1 = a plain step): its verification ms, the
    // drafter's ms and drafts (0 when it did not run), and its demand counters.
    void observe(int rows, double verify_ms, double draft_ms, int drafts, const T5RoundDemand& d) noexcept {
        cost_.observe(rows, verify_ms, d, cfg_.cost_winsor_lo, cfg_.cost_winsor_hi);
        demand_.observe(rows, d);
        if (drafts > 0 && std::isfinite(draft_ms) && draft_ms > 0.0 && draft_ms < 1e3) {
            // draft_ms = base + step * drafts: decayed least squares against the M4 prior.
            const double x = double(drafts);
            dw_ = kDraftForget * dw_ + 1.0;
            dx_ = kDraftForget * dx_ + x;
            dy_ = kDraftForget * dy_ + draft_ms;
            dxx_ = kDraftForget * dxx_ + x * x;
            dxy_ = kDraftForget * dxy_ + x * draft_ms;
            const double lam = 4.0; // prior weight in rounds
            const double a00 = dw_ + lam, a01 = dx_, a11 = dxx_ + lam;
            const double r0 = dy_ + lam * kPriorDraftBase, r1 = dxy_ + lam * kPriorDraftStep;
            const double det = a00 * a11 - a01 * a01;
            if (det > 1e-9) {
                draft_base_ms_ = std::clamp((r0 * a11 - a01 * r1) / det, 0.0, 20.0);
                draft_step_ms_ = std::clamp((a00 * r1 - a01 * r0) / det, 0.0, 5.0);
            }
        }
    }

    // Transfer priors (ms per missed expert) for a different target; defaults are Hy4.1 on schllm.
    void set_miss_priors(double ram_ms, double file_ms) noexcept {
        ram_ms_prior_  = std::clamp(ram_ms, 0.0, 1.0);
        file_ms_prior_ = std::clamp(file_ms, 0.0, 3.0);
    }
    [[nodiscard]] const T5RoundCost& cost_model() const noexcept { return cost_; }
    [[nodiscard]] const T5ExpertDemand& demand() const noexcept { return demand_; }

private:
    double ram_ms_prior_ = 0.18, file_ms_prior_ = 0.72;
    // M4 dfly7.jsonl: 3.0 ms for one draft, 4.3 ms for seven (the 5-layer block runs once for the
    // whole block, the head and logit correction once per draft).
    static constexpr double kPriorDraftBase = 2.8, kPriorDraftStep = 0.22, kDraftForget = 0.98;
    T5ControllerConfig cfg_;
    T5FallbackRule m4_{};
    T5RoundCost cost_;
    T5ExpertDemand demand_;
    double cost_rows_[kT5MaxRows + 1]{};
    double cost_plain_ = 1.0;
    double draft_base_ms_ = kPriorDraftBase, draft_step_ms_ = kPriorDraftStep;
    double dw_ = 0.0, dx_ = 0.0, dy_ = 0.0, dxx_ = 0.0, dxy_ = 0.0;
    static constexpr double kCalDecay = 0.96;
    double cal_pred_[2][3]{}; // [0]=greedy, [1]=sampled
    double cal_act_[2][3]{};
};

} // namespace ninfer::models::hy4_flash
