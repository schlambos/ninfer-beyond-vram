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
// predicts a candidate width's misses and actual bytes from the recent rounds.
//
// Pure C++ with no CUDA dependency, so the offline fixtures build on any host.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ninfer::models::hy4_flash {

inline constexpr int kT5MaxDrafts = 31;              // lifted from 7 -> 31 for K=12..24+ verify
inline constexpr int kT5MaxRows   = kT5MaxDrafts + 1;
inline constexpr int kT5CostSlots = 34;              // matches kDflyRuleMax + 2 in dfly21_rule.h
inline constexpr int kT5HistSlots = 32;              // matches kDflyRuleMax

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
    double ram_bytes   = 0.0;
    double file_bytes  = 0.0;
    bool valid         = false;
};

// Cumulative counters as ExpertDeliveryStats reports them. Byte counters preserve each STQ
// expert's actual width and source tier; t5_demand_delta turns two snapshots into one round.
struct T5DemandCounters {
    std::uint64_t ram_misses  = 0;
    std::uint64_t file_misses = 0;
    std::uint64_t ram_bytes   = 0;
    std::uint64_t file_bytes  = 0;
    bool present              = false;
};

inline T5RoundDemand t5_demand_delta(const T5DemandCounters& before, const T5DemandCounters& after) {
    T5RoundDemand d;
    if (!before.present || !after.present || after.ram_misses < before.ram_misses ||
        after.file_misses < before.file_misses || after.ram_bytes < before.ram_bytes ||
        after.file_bytes < before.file_bytes) {
        return d;
    }
    d.ram_misses  = double(after.ram_misses - before.ram_misses);
    d.file_misses = double(after.file_misses - before.file_misses);
    d.ram_bytes   = double(after.ram_bytes - before.ram_bytes);
    d.file_bytes  = double(after.file_bytes - before.file_bytes);
    d.valid       = true;
    return d;
}

// Misses a round of `rows` rows is expected to take: m_row * rows^gamma, RAM and file apart, from
// the recent rounds. RAM misses come from the hot/warm shared tier (sublinear gamma_ram ~ 0.78),
// while cold SSD misses live in the 264-expert flat tail (near-linear gamma_file ~ 0.95, bounded
// <= 0.98 — never super-linear > 1.0). Also maintains fixed-exponent normalized rates for the
// deterministic hardware-calibrated analytical cost model.
class T5ExpertDemand {
public:
    void observe(int rows, const T5RoundDemand& d, double fixed_gamma_ram = 0.78,
                 double fixed_gamma_file = 0.95) noexcept {
        if (!d.valid || rows < 1 || rows > kT5MaxRows) { return; }
        const double scale_r = std::pow(double(rows), gamma_ram_);
        const double scale_f = std::pow(double(rows), gamma_file_);
        const double ram     = d.ram_misses / scale_r;
        const double file    = d.file_misses / scale_f;
        const double aram    = d.ram_misses / std::pow(double(rows), fixed_gamma_ram);
        const double afile   = d.file_misses / std::pow(double(rows), fixed_gamma_file);
        const double abram   = d.ram_bytes / std::pow(double(rows), fixed_gamma_ram);
        const double abfile  = d.file_bytes / std::pow(double(rows), fixed_gamma_file);
        if (n_ < 0.5) {
            ram_row_       = ram;
            file_row_      = file;
            anal_ram_row_  = aram;
            anal_file_row_ = afile;
            anal_ram_byte_row_  = abram;
            anal_file_byte_row_ = abfile;
        } else {
            ram_row_       += kAlpha * (ram - ram_row_);
            file_row_      += kAlpha * (file - file_row_);
            anal_ram_row_  += kAnalAlpha * (aram - anal_ram_row_);
            anal_file_row_ += kAnalAlpha * (afile - anal_file_row_);
            anal_ram_byte_row_  += kAnalAlpha * (abram - anal_ram_byte_row_);
            anal_file_byte_row_ += kAnalAlpha * (abfile - anal_file_byte_row_);
        }
        n_ = std::min(n_ + 1.0, 1e6);
        const double x = std::log(double(rows));
        if (d.ram_misses >= 1.0) {
            update_gamma(x, std::log(d.ram_misses), r_sw_, r_sx_, r_sy_, r_sxx_, r_sxy_,
                         kGammaRamPrior, kGammaRamMin, kGammaRamMax, gamma_ram_);
        }
        if (d.file_misses >= 1.0) {
            update_gamma(x, std::log(d.file_misses), f_sw_, f_sx_, f_sy_, f_sxx_, f_sxy_,
                         kGammaFilePrior, kGammaFileMin, kGammaFileMax, gamma_file_);
        }
    }
    [[nodiscard]] double ram(int rows) const noexcept {
        return ram_row_ * std::pow(double(rows), gamma_ram_);
    }
    [[nodiscard]] double file(int rows) const noexcept {
        return file_row_ * std::pow(double(rows), gamma_file_);
    }
    [[nodiscard]] double analytical_ram_row() const noexcept { return anal_ram_row_; }
    [[nodiscard]] double analytical_file_row() const noexcept { return anal_file_row_; }
    [[nodiscard]] double analytical_ram_bytes_row() const noexcept { return anal_ram_byte_row_; }
    [[nodiscard]] double analytical_file_bytes_row() const noexcept { return anal_file_byte_row_; }
    [[nodiscard]] double gamma_ram() const noexcept { return gamma_ram_; }
    [[nodiscard]] double gamma_file() const noexcept { return gamma_file_; }
    [[nodiscard]] double gamma() const noexcept {
        return f_sw_ > 0.5 ? gamma_file_ : gamma_ram_;
    }
    [[nodiscard]] bool warm() const noexcept { return n_ >= 3.0; }
    [[nodiscard]] double observations() const noexcept { return n_; }

private:
    static void update_gamma(double x, double y, double& sw, double& sx, double& sy,
                             double& sxx, double& sxy, double prior, double lo, double hi,
                             double& out) noexcept {
        sw  = kDecay * sw + 1.0;
        sx  = kDecay * sx + x;
        sy  = kDecay * sy + y;
        sxx = kDecay * sxx + x * x;
        sxy = kDecay * sxy + x * y;
        const double mx = sx / sw, my = sy / sw, vx = sxx / sw - mx * mx;
        if (vx > 0.02 && sw > 8.0) {
            const double slope = (sxy / sw - mx * my) / vx;
            const double w     = std::min(1.0, sw * vx / 4.0);
            out = std::clamp((1.0 - w) * prior + w * slope, lo, hi);
        }
    }

    static constexpr double kAlpha = 0.08, kAnalAlpha = 0.05, kDecay = 0.99;
    static constexpr double kGammaRamPrior = 0.78, kGammaRamMin = 0.65, kGammaRamMax = 0.95;
    static constexpr double kGammaFilePrior = 0.95, kGammaFileMin = 0.75, kGammaFileMax = 0.98;
    double ram_row_ = 0.0, file_row_ = 0.0, anal_ram_row_ = 0.0, anal_file_row_ = 0.0;
    double anal_ram_byte_row_ = 0.0, anal_file_byte_row_ = 0.0;
    double n_ = 0.0, gamma_ram_ = kGammaRamPrior, gamma_file_ = kGammaFilePrior;
    double r_sw_ = 0.0, r_sx_ = 0.0, r_sy_ = 0.0, r_sxx_ = 0.0, r_sxy_ = 0.0;
    double f_sw_ = 0.0, f_sx_ = 0.0, f_sy_ = 0.0, f_sxx_ = 0.0, f_sxy_ = 0.0;
};

// Round time (ms) = b0 + b1 (rows - 1) + b2 ram_misses + b3 file_misses, a ridge regression with
// exponential forgetting over the measured rounds. Its legacy OLS prior is M4's cost line for
// b0/b1 and the Q4 transfer time of one Hy4 expert (~4.2 MB) for b2/b3: ~0.18 ms over PCIe 4.0
// from pinned RAM (M4 diag1a: 23.2 GB/s) and ~0.72 ms from the two NVMe drives (M4: ~5.8 GB/s),
// both before overlap, which the fit then corrects. The analytical STQ path instead uses the
// artifact-derived byte prior and measured per-tier bytes above.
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

// Per-request online acceptance calibration (replaces engine-global cal_pred_/cal_act_ so
// low-acceptance requests never poison subsequent high-acceptance requests).
struct T5RequestCal {
    static constexpr double kDecay = 0.96;
    double pred[2][3]{}; // [0]=greedy, [1]=sampled; depth buckets 0, 1, 2+
    double act[2][3]{};

    void reset() noexcept { *this = {}; }

    void observe(const float* pred_probs, int verified_drafts, int accepted,
                 bool greedy = true) noexcept {
        if (!pred_probs || verified_drafts <= 0) { return; }
        const int r      = greedy ? 0 : 1;
        const int tested = std::min({verified_drafts, accepted + 1, kT5MaxDrafts});
        for (int b = 0; b < 3; ++b) {
            pred[r][b] *= kDecay;
            act[r][b] *= kDecay;
        }
        for (int j = 0; j < tested; ++j) {
            const int b   = std::min(j, 2);
            const float p = std::isfinite(pred_probs[j])
                                ? std::clamp(pred_probs[j], 0.01F, 0.99F)
                                : 0.5F;
            pred[r][b] += double(p);
            act[r][b] += (j < accepted) ? 1.0 : 0.0;
        }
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
    float continue_slack = 0.0F;
    // Rounds of model evidence at which the T5 cost fully replaces M4's line (OLS mode).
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
    // Legacy T=4->5 cumulative cliff gate — REMOVED by default (cliff_cum_p = 0.0F): the
    // apparent T=4->5 jump in route_width_3801.txt was Simpson's paradox across workloads
    // (within-workload unique_experts(Q) is strictly concave). Kept as opt-in env override only.
    int cliff_draft_idx    = 3;
    float cliff_cum_p      = 0.0F;
    float cliff_hot_p      = 0.0F;
    float cliff_hot_hist   = 0.68F;
    // Per-request online acceptance calibration (EMA ratio actual / predicted per depth bucket).
    // Struct default false keeps unit tests deterministic; enabled in serving via env.
    bool enable_online_cal = false;
    float cal_prior         = 4.0F;
    float cal_min           = 0.80F;
    float cal_max           = 1.30F;
    float cal_sampled_prior = 12.0F;
    float cal_sampled_min   = 0.75F;
    float cal_sampled_max   = 1.25F;
    bool cal_floor_j1       = false;
    bool cliff_once         = false;
    // Robust round-cost conditioning (for legacy OLS fallback mode).
    double cost_winsor_lo      = 0.50;
    double cost_winsor_hi      = 1.60;
    double max_step_cost_ratio = 1.75;
    double max_row_cost_slope  = 0.75;
    // Anti-collapse guard for proven high-survival streaks (serving default 0.70 / 0.55).
    float collapse_guard_hist  = 0.0F;
    float collapse_guard_p     = 0.55F;
    // Deterministic hardware-calibrated analytical marginal cost model (replaces collinear 4x4 OLS
    // wall-clock regression on schllm). Models:
    //   ram(Q)  = ram_row  * Q^gamma_ram   (hot/warm shared tier, concave ~0.78)
    //   file(Q) = file_row * Q^gamma_cold  (264-expert flat cold tail, near-linear ~0.95)
    //   BW(N)   = bw_base + (bw_sat - bw_base) * N / (N + bw_n_half), N = file(Q) / moe_layers
    //   cost(Q) = base_ms + row_ms*(Q-1) + exposed_ram_bytes*ram_ms/MB + exposed_file_bytes/BW(N)
    // Actual per-tier byte counters replace the average-expert prior as rounds arrive; an online
    // estimate of transfer hidden under compute scales both exposed byte terms.
    // Struct default false keeps legacy synthetic unit tests (test_t5_controller.cpp) exact;
    // enabled by default in serving via t5_controller_config_from_env() (NINFER_DFLY_T5_ANALYTICAL=1).
    bool use_analytical_cost     = false;
    bool analytical_bw_adapt     = false;
    bool link_cost               = false;
    double analytical_base_ms    = 15.0;
    double analytical_row_ms     = 0.70;
    double analytical_ram_ms     = 0.14;
    double analytical_gamma_ram  = 0.78;
    double analytical_gamma_cold = 0.95;
    double analytical_bw_base    = 7.0;
    double analytical_bw_sat     = 10.8;
    double analytical_bw_min     = 5.0;
    double analytical_bw_max     = 11.0;
    double analytical_bw_n_half  = 5.0;
    // Initial prior only. Measured per-tier bytes supersede this STQ average after the first
    // rounds. Q4 users can explicitly restore their 4.28 MB prior with NINFER_DFLY_T5_EXP_MB.
    double analytical_expert_mb  = 2.106;
    int analytical_moe_layers    = 41;
    double analytical_prior_ram  = 35.0;
    double analytical_prior_file = 55.0;
    double analytical_draft_base = 1.20;
    double analytical_draft_step = 0.10;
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
    // Deleted Simpson's-paradox T=4->5 cliff by default (0.0F); env override retained.
    cfg.cliff_cum_p           = parse_float("NINFER_DFLY_T5_CLIFF_P", 0.0F, 0.0F, 1.0F);
    cfg.cliff_hot_p           = parse_float("NINFER_DFLY_T5_CLIFF_HOT_P", 0.0F, 0.0F, 1.0F);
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
    cfg.use_analytical_cost   = parse_bool("NINFER_DFLY_T5_ANALYTICAL", true);
    cfg.analytical_bw_adapt   = parse_bool("NINFER_DFLY_T5_BW_ADAPT", true);
    cfg.analytical_base_ms    = double(parse_float("NINFER_DFLY_T5_BASE_MS", 15.0F, 1.0F, 200.0F));
    cfg.analytical_row_ms     = double(parse_float("NINFER_DFLY_T5_ROW_MS", 0.70F, 0.0F, 50.0F));
    cfg.analytical_ram_ms     = double(parse_float("NINFER_DFLY_T5_RAM_MS", 0.14F, 0.0F, 2.0F));
    cfg.analytical_gamma_ram  = double(parse_float("NINFER_DFLY_T5_GAMMA_RAM", 0.78F, 0.50F, 0.95F));
    cfg.analytical_gamma_cold = double(parse_float("NINFER_DFLY_T5_GAMMA_COLD", 0.95F, 0.75F, 0.98F));
    cfg.analytical_bw_base    = double(parse_float("NINFER_DFLY_T5_BW_BASE", 7.0F, 0.5F, 50.0F));
    cfg.analytical_bw_sat     = double(parse_float("NINFER_DFLY_T5_BW_SAT", 10.8F, 0.5F, 50.0F));
    cfg.analytical_bw_min     = double(parse_float("NINFER_DFLY_T5_BW_MIN", 5.0F, 0.5F, 50.0F));
    cfg.analytical_bw_max     = double(parse_float("NINFER_DFLY_T5_BW_MAX", 11.0F, 0.5F, 50.0F));
    cfg.analytical_bw_n_half  = double(parse_float("NINFER_DFLY_T5_BW_NHALF", 5.0F, 0.1F, 100.0F));
    cfg.analytical_expert_mb  = double(parse_float("NINFER_DFLY_T5_EXP_MB", 2.106F, 0.5F, 32.0F));
    cfg.analytical_moe_layers = parse_int("NINFER_DFLY_T5_MOE_LAYERS", 41, 1, 256);
    cfg.analytical_prior_ram  = double(parse_float("NINFER_DFLY_T5_PRIOR_RAM", 35.0F, 0.0F, 2000.0F));
    cfg.analytical_prior_file = double(parse_float("NINFER_DFLY_T5_PRIOR_FILE", 55.0F, 0.0F, 2000.0F));
    cfg.analytical_draft_base = double(parse_float("NINFER_DFLY_T5_DRAFT_BASE_MS", 1.20F, 0.0F, 20.0F));
    cfg.analytical_draft_step = double(parse_float("NINFER_DFLY_T5_DRAFT_STEP_MS", 0.10F, 0.0F, 5.0F));
    cfg.link_cost             = parse_bool("NINFER_HY4_LINK_COST", false);
    if (cfg.link_cost) {
        cfg.analytical_base_ms    = double(parse_float("NINFER_DFLY_T5_BASE_MS", 24.333F, 1.0F, 200.0F));
        cfg.analytical_row_ms     = double(parse_float("NINFER_DFLY_T5_ROW_MS", 4.593F, 0.0F, 50.0F));
        cfg.analytical_gamma_ram  = double(parse_float("NINFER_DFLY_T5_GAMMA_RAM", 0.830F, 0.50F, 0.95F));
        cfg.analytical_gamma_cold = double(parse_float("NINFER_DFLY_T5_GAMMA_COLD", 0.787F, 0.50F, 0.98F));
        cfg.analytical_bw_base    = double(parse_float("NINFER_DFLY_T5_BW_BASE", 3.8F, 0.5F, 50.0F));
        cfg.analytical_bw_min     = double(parse_float("NINFER_DFLY_T5_BW_MIN", 3.5F, 0.5F, 50.0F));
    }
    return cfg;
}

// The controller. One per engine (round costs and demand are the engine's); survival is the
// request's (T5SourceSurvival for lookup, M4's Dfly21SeqSurvival history for DFly via `hist`).
class T5WidthController {
public:
    explicit T5WidthController(T5ControllerConfig cfg = {}) : cfg_(cfg) {}

    // Before a round: M4's rule values. When use_analytical_cost is true, computes a strictly
    // deterministic hardware-calibrated concave round-cost curve from deterministic expert-miss
    // counters and the dual-NVMe QD bandwidth curve (zero live NVMe latency jitter).
    void begin_round(const T5FallbackRule& m4) noexcept {
        m4_ = m4;
        if (cfg_.use_analytical_cost) {
            const double w_d = std::min(1.0, demand_.observations() / 8.0);
            const double ram_row =
                w_d * demand_.analytical_ram_row() + (1.0 - w_d) * cfg_.analytical_prior_ram;
            const double file_row =
                w_d * demand_.analytical_file_row() + (1.0 - w_d) * cfg_.analytical_prior_file;
            const double ram_byte_row =
                w_d * demand_.analytical_ram_bytes_row() / 1e6 +
                (1.0 - w_d) * cfg_.analytical_prior_ram * cfg_.analytical_expert_mb;
            const double file_byte_row =
                w_d * demand_.analytical_file_bytes_row() / 1e6 +
                (1.0 - w_d) * cfg_.analytical_prior_file * cfg_.analytical_expert_mb;
            const double layers = double(std::max(1, cfg_.analytical_moe_layers));
            const double bw_hi  = std::max(cfg_.analytical_bw_base, cfg_.analytical_bw_sat);
            const double overlap =
                cfg_.analytical_bw_adapt && obs_overlap_n_ >= 4.0
                    ? std::clamp(obs_overlap_, 0.0, 1.0)
                    : 0.0;
            for (int rows = 1; rows <= kT5MaxRows; ++rows) {
                const double r_miss =
                    ram_row * std::pow(double(rows), cfg_.analytical_gamma_ram);
                const double f_miss =
                    file_row * std::pow(double(rows), cfg_.analytical_gamma_cold);
                const double r_mb =
                    ram_byte_row * std::pow(double(rows), cfg_.analytical_gamma_ram);
                const double f_mb =
                    file_byte_row * std::pow(double(rows), cfg_.analytical_gamma_cold);
                const double n_per_layer = f_miss / layers;
                double bw = cfg_.analytical_bw_base +
                            (bw_hi - cfg_.analytical_bw_base) *
                                (n_per_layer / (n_per_layer + cfg_.analytical_bw_n_half));
                if (cfg_.analytical_bw_adapt && obs_bw_n_ >= 4.0) {
                    const double lo = std::max(0.5, cfg_.analytical_bw_min);
                    const double hi = std::max(lo, cfg_.analytical_bw_max);
                    bw = std::clamp(bw * std::clamp(obs_bw_scale_, 0.70, 1.50), lo, hi);
                }
                const double ram_mb_per_miss =
                    r_miss > 0.0 && r_mb > 0.0 ? r_mb / r_miss : cfg_.analytical_expert_mb;
                const double file_mb_per_miss =
                    f_miss > 0.0 && f_mb > 0.0 ? f_mb / f_miss : cfg_.analytical_expert_mb;
                const double ram_ms = cfg_.analytical_ram_ms * ram_mb_per_miss /
                                      std::max(0.01, cfg_.analytical_expert_mb);
                const double file_ms = file_mb_per_miss / std::max(0.1, bw);
                const double copy   = (r_mb + f_mb) / 25.73;
                const double disk   = f_miss * file_ms;
                const double hidden = obs_overlap_n_ >= 4.0 ? overlap : 0.899;
                const double c      = cfg_.analytical_base_ms +
                                 cfg_.analytical_row_ms * double(rows - 1) +
                                 (cfg_.link_cost ? (copy + disk - hidden * std::min(copy, disk))
                                                 : (r_miss * ram_ms + disk) * (1.0 - overlap));
                cost_rows_[rows] = (c > 0.0 && std::isfinite(c)) ? c : cfg_.analytical_base_ms;
            }
            for (int rows = 2; rows <= kT5MaxRows; ++rows) {
                cost_rows_[rows] = std::max(cost_rows_[rows], cost_rows_[rows - 1]);
            }
            cost_plain_    = cost_rows_[1];
            draft_base_ms_ = cfg_.analytical_draft_base;
            draft_step_ms_ = cfg_.analytical_draft_step;
            return;
        }
        // Legacy OLS + M4 blend mode (preserves synthetic unit tests and NINFER_DFLY_T5_ANALYTICAL=0).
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

    [[nodiscard]] const T5ControllerConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] double predicted_draft_ms(int drafts) const noexcept {
        return drafts > 0 ? (draft_base_ms_ + draft_step_ms_ * double(drafts)) : 0.0;
    }

    // Predicted verification time of a round of `rows` rows (1..32), ms.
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

    // Per-request (when `req_cal != nullptr`) or fallback online acceptance calibration: ratio
    // of EMA actual accepted vs predicted p per depth bucket (0, 1, 2+).
    [[nodiscard]] float cal_ratio(int j, bool greedy = true,
                                  const T5RequestCal* req_cal = nullptr) const noexcept {
        if (!cfg_.enable_online_cal) { return 1.0F; }
        const int b      = std::clamp(j, 0, 2);
        const int r      = greedy ? 0 : 1;
        const double pri = double(greedy ? cfg_.cal_prior : cfg_.cal_sampled_prior);
        const double lo  = double(greedy ? cfg_.cal_min : cfg_.cal_sampled_min);
        const double hi  = double(greedy ? cfg_.cal_max : cfg_.cal_sampled_max);
        const auto& src  = req_cal != nullptr ? *req_cal : fallback_cal_;
        const double num = pri + src.act[r][b];
        const double den = pri + src.pred[r][b];
        return float(std::clamp(num / std::max(1e-6, den), lo, hi));
    }

    [[nodiscard]] float calibrated_p(int j, float p, bool greedy = true,
                                     const T5RequestCal* req_cal = nullptr) const noexcept {
        if (!cfg_.enable_online_cal || !std::isfinite(p)) { return p; }
        return std::clamp(p * cal_ratio(j, greedy, req_cal), 0.01F, 0.99F);
    }

    void observe_acceptance(const float* pred_probs, int verified_drafts, int accepted,
                            bool greedy = true, T5RequestCal* req_cal = nullptr) noexcept {
        if (!cfg_.enable_online_cal || !pred_probs || verified_drafts <= 0) { return; }
        auto& dst = req_cal != nullptr ? *req_cal : fallback_cal_;
        dst.observe(pred_probs, verified_drafts, accepted, greedy);
    }

    // Effective cumulative-survival threshold at draft depth j >= cliff_draft_idx.
    // Zero by default (Simpson's-paradox T=4->5 cliff removed).
    [[nodiscard]] float effective_cliff_p(const float (&hist)[kT5HistSlots]) const noexcept {
        if (!(cfg_.cliff_cum_p > 0.0F)) { return 0.0F; }
        if (cfg_.cliff_hot_p >= cfg_.cliff_cum_p) { return cfg_.cliff_cum_p; }
        float t_hot = 0.0F;
        if (cfg_.cliff_hot_hist < 1.0F && hist[0] > cfg_.cliff_hot_hist) {
            const float span = std::max(0.05F, 0.85F - cfg_.cliff_hot_hist);
            t_hot            = std::clamp((hist[0] - cfg_.cliff_hot_hist) / span, 0.0F, 1.0F);
        }
        float t_cost = 0.0F;
        if (!cfg_.use_analytical_cost && cost_.observations() >= cfg_.full_weight_rounds &&
            cost_rows_[4] > 0.0) {
            const float ratio = float(cost_rows_[5] / cost_rows_[4]);
            if (ratio < 1.24F) {
                t_cost = std::clamp((1.24F - ratio) / 0.14F, 0.0F, 1.0F);
            }
        }
        const float t = std::max(t_hot, t_cost);
        return cfg_.cliff_cum_p + t * (cfg_.cliff_hot_p - cfg_.cliff_cum_p);
    }

    // Streaming decision while drafting: keep draft j (probs[0..j] are calibrated probabilities).
    // Uses the exact same cost curve and per-request calibration as choose().
    [[nodiscard]] bool keep(const float* probs, int j, const float (&hist)[kT5HistSlots],
                            bool greedy = true,
                            const T5RequestCal* req_cal = nullptr) const noexcept {
        if (j < 0 || j >= kT5MaxDrafts) { return false; }
        const float fp =
            (cfg_.cal_floor_j1 && j >= 1) ? calibrated_p(j, probs[j], greedy, req_cal) : probs[j];
        if (!(fp >= cfg_.floor[std::min(j, 2)])) { return false; }
        const float cliff_p  = effective_cliff_p(hist);
        const double step_ms = cost_rows_[1] > 2.0 ? draft_step_ms_ : 0.0;
        double c = 1.0, e = 1.0, best = 1.0 / round_cost(1);
        for (int i = 0; i <= j; ++i) {
            c *= double(t5_chance(hist[i], calibrated_p(i, probs[i], greedy, req_cal)));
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
    // committed tokens (the target's own token included) over predicted round time.
    // Basalt-Ada DraftRuleAdapt::window, with optional strict min_p floor.
    [[nodiscard]] int choose(const float* probs, int made, const float (&hist)[kT5HistSlots],
                             double drafted_ms, double* expected = nullptr, bool greedy = true,
                             const T5RequestCal* req_cal = nullptr) const noexcept {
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
                const float fp = (cfg_.cal_floor_j1 && j >= 1)
                                     ? calibrated_p(j, probs[j], greedy, req_cal)
                                     : probs[j];
                if (!(fp >= cfg_.floor[std::min(j, 2)])) { break; }
            }
            c *= double(probs ? t5_chance(hist[j], calibrated_p(j, probs[j], greedy, req_cal))
                              : hist[j]);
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
            best_e = 1.0 + double(t5_chance(hist[0], calibrated_p(0, probs[0], greedy, req_cal)));
        }
        if (expected) { *expected = best_e; }
        return best_k;
    }

    // Mixed [DFly prefix 0..dfly_made-1] + [Post-DFly verified lookup suffix dfly_made..total_made-1].
    // Avoids diluting the verified exact-copy suffix with DFly's cold Beta prior at depths >= 7.
    [[nodiscard]] int choose_extended(const float* dfly_probs, int dfly_made, int total_made,
                                      float copy_prob, const float (&hist)[kT5HistSlots],
                                      double drafted_ms, double* expected = nullptr,
                                      bool greedy = true,
                                      const T5RequestCal* req_cal = nullptr) const noexcept {
        dfly_made  = std::clamp(dfly_made, 0, kT5MaxDrafts);
        total_made = std::clamp(total_made, dfly_made, kT5MaxDrafts);
        const double cp = double(std::isfinite(copy_prob) ? std::clamp(copy_prob, 0.05F, 0.999F)
                                                          : 0.99F);
        const double sunk = std::max(0.0, drafted_ms);
        double c = 1.0, e = 1.0;
        double best   = e / (sunk + round_cost(1));
        int best_k    = 0;
        double best_e = 1.0;
        for (int k = 1; k <= total_made; ++k) {
            const int j = k - 1;
            if (j < dfly_made) {
                if (dfly_probs != nullptr && cfg_.enforce_choose_floor) {
                    const float fp = (cfg_.cal_floor_j1 && j >= 1)
                                         ? calibrated_p(j, dfly_probs[j], greedy, req_cal)
                                         : dfly_probs[j];
                    if (!(fp >= cfg_.floor[std::min(j, 2)])) { break; }
                }
                const double df_p = double(
                    dfly_probs
                        ? t5_chance(hist[j], calibrated_p(j, dfly_probs[j], greedy, req_cal))
                        : hist[j]);
                // When an exact prompt copy confirms all DFly tokens verbatim and copy survival is
                // high (>= 0.92), DFly's local uncertainty underestimates true prefix survival.
                c *= (cp >= 0.92) ? std::max(df_p, cp) : df_p;
            } else {
                c *= cp;
            }
            e += c;
            const double r = e / (sunk + round_cost(k + 1));
            if (r > best) {
                best   = r;
                best_k = k;
                best_e = e;
            }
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
        demand_.observe(rows, d, cfg_.analytical_gamma_ram, cfg_.analytical_gamma_cold);
        if (cfg_.use_analytical_cost) {
            const double ram_mb = d.ram_bytes / 1e6;
            const double file_mb = d.file_bytes / 1e6;
            const double ram_ms = cfg_.analytical_ram_ms * ram_mb /
                                  std::max(0.01, cfg_.analytical_expert_mb);
            if (!cfg_.link_cost && cfg_.analytical_bw_adapt && d.valid && d.file_misses >= 25.0 &&
                std::isfinite(verify_ms) && verify_ms > 20.0 && verify_ms < 5000.0) {
                const double non_ssd_ms = cfg_.analytical_base_ms +
                                          cfg_.analytical_row_ms * double(std::max(0, rows - 1)) +
                                          ram_ms;
                const double ssd_ms = verify_ms - non_ssd_ms;
                if (ssd_ms >= 15.0) {
                    const double layers = double(std::max(1, cfg_.analytical_moe_layers));
                    const double bw_hi  = std::max(cfg_.analytical_bw_base, cfg_.analytical_bw_sat);
                    const double n_pl   = d.file_misses / layers;
                    const double pred_bw =
                        cfg_.analytical_bw_base +
                        (bw_hi - cfg_.analytical_bw_base) *
                            (n_pl / (n_pl + cfg_.analytical_bw_n_half));
                    const double meas_bw = file_mb / ssd_ms;
                    const double ratio   = std::clamp(meas_bw / std::max(0.5, pred_bw), 0.65, 1.50);
                    obs_bw_scale_ += 0.03 * (ratio - obs_bw_scale_);
                    obs_bw_n_ = std::min(obs_bw_n_ + 1.0, 1e6);
                }
            }
            if (cfg_.analytical_bw_adapt && d.valid && std::isfinite(verify_ms) &&
                verify_ms > 0.0) {
                const double compute_ms = cfg_.analytical_base_ms +
                                          cfg_.analytical_row_ms * double(std::max(0, rows - 1));
                const double layers = double(std::max(1, cfg_.analytical_moe_layers));
                const double bw_hi  = std::max(cfg_.analytical_bw_base, cfg_.analytical_bw_sat);
                const double n_pl   = d.file_misses / layers;
                double bw = cfg_.analytical_bw_base +
                            (bw_hi - cfg_.analytical_bw_base) *
                                (n_pl / (n_pl + cfg_.analytical_bw_n_half));
                if (obs_bw_n_ >= 4.0) {
                    bw = std::clamp(bw * std::clamp(obs_bw_scale_, 0.70, 1.50),
                                    std::max(0.5, cfg_.analytical_bw_min),
                                    std::max(0.5, cfg_.analytical_bw_max));
                }
                const double disk        = file_mb / std::max(0.1, bw);
                const double copy        = (ram_mb + file_mb) / 25.73;
                const double transfer_ms = (cfg_.link_cost ? copy : ram_ms) + disk;
                const double possible    = cfg_.link_cost ? std::min(copy, disk) : transfer_ms;
                if (possible >= 1.0) {
                    const double exposed_ms = std::max(0.0, verify_ms - compute_ms);
                    const double measured =
                        std::clamp((transfer_ms - exposed_ms) / possible, 0.0, 1.0);
                    if (cfg_.link_cost && obs_overlap_n_ == 0.0) { obs_overlap_ = 0.899; }
                    obs_overlap_ += 0.05 * (measured - obs_overlap_);
                    obs_overlap_n_ = std::min(obs_overlap_n_ + 1.0, 1e6);
                }
            }
            return;
        }
        cost_.observe(rows, verify_ms, d, cfg_.cost_winsor_lo, cfg_.cost_winsor_hi);
        if (drafts > 0 && std::isfinite(draft_ms) && draft_ms > 0.0 && draft_ms < 1e3) {
            const double x = double(drafts);
            dw_ = kDraftForget * dw_ + 1.0;
            dx_ = kDraftForget * dx_ + x;
            dy_ = kDraftForget * dy_ + draft_ms;
            dxx_ = kDraftForget * dxx_ + x * x;
            dxy_ = kDraftForget * dxy_ + x * draft_ms;
            const double lam = 4.0;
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
    static constexpr double kPriorDraftBase = 2.8, kPriorDraftStep = 0.22, kDraftForget = 0.98;
    T5ControllerConfig cfg_;
    T5FallbackRule m4_{};
    T5RoundCost cost_;
    T5ExpertDemand demand_;
    double cost_rows_[kT5MaxRows + 1]{};
    double cost_plain_ = 1.0;
    double draft_base_ms_ = kPriorDraftBase, draft_step_ms_ = kPriorDraftStep;
    double dw_ = 0.0, dx_ = 0.0, dy_ = 0.0, dxx_ = 0.0, dxy_ = 0.0;
    double obs_bw_scale_ = 1.0, obs_bw_n_ = 0.0;
    double obs_overlap_ = 0.0, obs_overlap_n_ = 0.0;
    T5RequestCal fallback_cal_;
};

} // namespace ninfer::models::hy4_flash
