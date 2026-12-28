// Hy4.1 M5 T5: CPU tests of the DFly2.1 / lookup verification-width controller
// (models/hy4_flash/dfly21_controller.h) and of the M4 rule it falls back to (dfly21_rule.h).
// No GPU, model or files: every case is synthetic and deterministic.

#include "models/hy4_flash/dfly21_controller.h"
#include "models/hy4_flash/dfly21_rule.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace hy4 = ninfer::models::hy4_flash;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

// M4's state as the core holds it, filled for a round.
hy4::T5FallbackRule m4_rule(const hy4::Dfly21DraftRuleAdapt& adapt, const hy4::Dfly21SeqSurvival& seq) {
    hy4::Dfly21DraftRule r{};
    adapt.fill(seq, r);
    hy4::T5FallbackRule out{};
    for (int i = 0; i < hy4::kT5CostSlots; ++i) { out.cost[i] = r.cost[i]; }
    for (int i = 0; i < hy4::kT5HistSlots; ++i) { out.hist[i] = r.hist[i]; }
    return out;
}

// The verification arithmetic is not the controller's: it only returns a count in [0, made].
void test_range_and_monotone_cost() {
    hy4::T5WidthController c;
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    c.begin_round(m4_rule(adapt, seq));
    for (int rows = 2; rows <= hy4::kT5MaxRows; ++rows) {
        check(c.round_cost(rows) >= c.round_cost(rows - 1), "cost is non-decreasing in rows");
        check(std::isfinite(c.round_cost(rows)) && c.round_cost(rows) > 0.0, "cost finite");
    }
    float hist[hy4::kT5HistSlots];
    for (float& h : hist) { h = 0.7F; }
    const float probs[7] = {0.99F, 0.98F, 0.97F, 0.96F, 0.95F, 0.94F, 0.93F};
    for (int made = 0; made <= 7; ++made) {
        const int k = c.choose(probs, made, hist, 3.0);
        check(k >= 0 && k <= made, "choose within [0, made]");
    }
    // NaN and out-of-range probabilities never widen a round past what was drafted.
    const float bad[7] = {NAN, 2.0F, -1.0F, INFINITY, 0.5F, 0.5F, 0.5F};
    const int k = c.choose(bad, 7, hist, 3.0);
    check(k >= 0 && k <= 7, "choose with non-finite probabilities stays in range");
}

// With no measurements the T5 cost is M4's (verification part), and confident drafts are kept.
void test_cold_start_matches_m4_prior() {
    hy4::T5WidthController c;
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    const auto m4 = m4_rule(adapt, seq);
    c.begin_round(m4);
    // M4's prior line: 1 + 0.35 (t - 1); the draft time is taken off rows >= 2.
    check(std::abs(c.round_cost(1) - double(m4.cost[1])) < 1e-6, "cold rows=1 cost is M4's");
    float hist[hy4::kT5HistSlots];
    for (float& h : hist) { h = 0.9F; }
    const float probs[7] = {0.99F, 0.99F, 0.99F, 0.99F, 0.99F, 0.99F, 0.99F};
    for (int j = 0; j < 7; ++j) { check(c.keep(probs, j, hist), "cold: confident drafts kept"); }
}

// Feeds rounds whose time is a known function of rows and misses; the fit must recover it closely
// enough that the predicted cost of each width is within 10%.
void test_cost_fit_recovers_known_line() {
    hy4::T5WidthController c;
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    unsigned s = 12345;
    const auto rnd = [&] {
        s = s * 1103515245u + 12345u;
        return double((s >> 8) & 0xFFFF) / 65535.0;
    };
    const auto truth = [](int rows, double ram, double file) {
        return 40.0 + 12.0 * (rows - 1) + 0.20 * ram + 0.70 * file;
    };
    for (int i = 0; i < 400; ++i) {
        const int rows    = 1 + int(rnd() * 8.0) % 8;
        const double ram  = 60.0 * std::pow(rows, 0.9) * (0.8 + 0.4 * rnd());
        const double file = 15.0 * std::pow(rows, 0.9) * (0.7 + 0.6 * rnd());
        const double ms   = truth(rows, ram, file) * (0.95 + 0.1 * rnd());
        c.begin_round(m4_rule(adapt, seq));
        c.observe(rows, ms, 0.0, 0, hy4::T5RoundDemand{ram, file, true});
    }
    c.begin_round(m4_rule(adapt, seq));
    for (int rows = 1; rows <= 8; ++rows) {
        const double want = truth(rows, 60.0 * std::pow(rows, 0.9), 15.0 * std::pow(rows, 0.9));
        const double got  = c.round_cost(rows);
        check(std::abs(got - want) / want < 0.10,
              "cost fit rows=" + std::to_string(rows) + " got " + std::to_string(got) + " want " +
                  std::to_string(want));
    }
    check(c.demand().gamma() > 0.75 && c.demand().gamma() < 1.05, "demand exponent near 0.9");
}

// A cold expert demand (many file misses per row) must shorten the window against a hot one at the
// same draft probabilities: the controller prices bytes, not just rows.
void test_cold_demand_shortens_window() {
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    const auto train = [&](double file_per_row) {
        hy4::T5WidthController c;
        for (int i = 0; i < 200; ++i) {
            const int rows    = 1 + i % 8;
            const double ram  = 40.0 * rows;
            const double file = file_per_row * rows;
            c.begin_round(m4_rule(adapt, seq));
            c.observe(rows, 35.0 + 3.0 * (rows - 1) + 0.18 * ram + 0.72 * file, 3.0, 7,
                      hy4::T5RoundDemand{ram, file, true});
        }
        c.begin_round(m4_rule(adapt, seq));
        return c;
    };
    const auto hot  = train(0.0);
    const auto cold = train(60.0);
    float hist[hy4::kT5HistSlots];
    for (float& h : hist) { h = 0.7F; }
    const float probs[7] = {0.9F, 0.85F, 0.8F, 0.75F, 0.7F, 0.65F, 0.6F};
    const int k_hot  = hot.choose(probs, 7, hist, 4.0);
    const int k_cold = cold.choose(probs, 7, hist, 4.0);
    check(k_cold < k_hot, "cold demand verifies fewer drafts (hot " + std::to_string(k_hot) +
                              ", cold " + std::to_string(k_cold) + ")");
}

// The objective counts the target's own token: one draft at p = 0.5 with a nearly free extra row
// is still worth verifying, and at a row cost equal to a whole round it is not.
void test_objective_counts_target_token() {
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    hy4::T5WidthController c;
    for (int i = 0; i < 100; ++i) {
        c.begin_round(m4_rule(adapt, seq));
        c.observe(1 + i % 2, 50.0 + 1.0 * (i % 2), 0.0, 0, hy4::T5RoundDemand{0, 0, true});
    }
    c.begin_round(m4_rule(adapt, seq));
    float hist[hy4::kT5HistSlots];
    for (float& h : hist) { h = 0.5F; }
    const float p[1] = {0.5F};
    check(c.choose(p, 1, hist, 0.0) == 1, "cheap extra row at p=0.5 is verified");
    hy4::T5WidthController d;
    for (int i = 0; i < 100; ++i) {
        d.begin_round(m4_rule(adapt, seq));
        d.observe(1 + i % 2, 50.0 + 50.0 * (i % 2), 0.0, 0, hy4::T5RoundDemand{0, 0, true});
    }
    d.begin_round(m4_rule(adapt, seq));
    check(d.choose(p, 1, hist, 0.0) == 0, "an extra row costing a round at p=0.5 is not verified");
}

// A request whose early drafts all fail must still be probed (no persistent cold-start lockout),
// and a request that has been probed recently and keeps failing is allowed to skip.
void test_probe_prevents_lockout() {
    hy4::T5WidthController c;
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival m4seq;
    for (int i = 0; i < 60; ++i) {
        c.begin_round(m4_rule(adapt, m4seq));
        c.observe(1 + i % 4, 40.0 + 30.0 * (i % 4), 3.0, 3, hy4::T5RoundDemand{0, 0, true});
    }
    c.begin_round(m4_rule(adapt, m4seq));
    hy4::T5SourceSurvival seq;
    float hist[hy4::kT5HistSlots];
    seq.hist(hist);
    check(!c.skip_drafts(seq, hist, 7), "a new request always drafts");
    for (int i = 0; i < 12; ++i) { seq.observe(3, 0); }
    seq.hist(hist);
    check(c.skip_drafts(seq, hist, 7), "collapsed survival skips once probed");
    int skipped = 0;
    bool probed = false;
    for (int i = 0; i < 20 && !probed; ++i) {
        if (c.skip_drafts(seq, hist, 7)) {
            seq.observe(0, 0);
            ++skipped;
        } else {
            probed = true;
        }
    }
    check(probed && skipped == hy4::T5SourceSurvival::kProbeInterval,
          "probe returns after kProbeInterval skipped rounds (" + std::to_string(skipped) + ")");
}

// The lookup source verifies what it found until its survival is measured, then trims a lookup
// whose copies keep failing.
void test_lookup_source() {
    hy4::T5WidthController c;
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival m4seq;
    for (int i = 0; i < 80; ++i) {
        c.begin_round(m4_rule(adapt, m4seq));
        c.observe(1 + i % 5, 40.0 + 20.0 * (i % 5), 0.0, 0, hy4::T5RoundDemand{0, 0, true});
    }
    c.begin_round(m4_rule(adapt, m4seq));
    hy4::T5SourceSurvival look;
    check(c.choose_lookup(4, look) == 4, "unmeasured lookup verifies what it found");
    for (int i = 0; i < 10; ++i) { look.observe(4, 4); }
    // At 20 ms a row against a 40 ms round and ~86% survival, two or three copies pay best.
    const int k_dear = c.choose_lookup(4, look);
    check(k_dear >= 2 && k_dear <= 3, "reliable lookup at dear rows takes 2-3 (" + std::to_string(k_dear) + ")");
    hy4::T5WidthController cheap;
    for (int i = 0; i < 80; ++i) {
        cheap.begin_round(m4_rule(adapt, m4seq));
        cheap.observe(1 + i % 5, 40.0 + 2.0 * (i % 5), 0.0, 0, hy4::T5RoundDemand{0, 0, true});
    }
    cheap.begin_round(m4_rule(adapt, m4seq));
    check(cheap.choose_lookup(4, look) == 4, "reliable lookup at cheap rows keeps all four");
    hy4::T5SourceSurvival bad;
    for (int i = 0; i < 10; ++i) { bad.observe(4, 0); }
    check(c.choose_lookup(4, bad) < 4, "failing lookup is trimmed");
    check(c.choose_lookup(0, bad) == 0, "no lookup, no rows");
}

// M4's own rule, unchanged by the move into dfly21_rule.h: the values its keep() and skip_drafts()
// return on a fixed case, computed by the M4 52cb5229a dfly21.h before the move
// (evidence-m5-t5/m4_rule_reference.txt).
void test_m4_rule_reference() {
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    hy4::Dfly21DraftRule r{};
    adapt.fill(seq, r);
    const float probs[7] = {0.99F, 0.9F, 0.8F, 0.7F, 0.66F, 0.6F, 0.5F};
    const bool want[7]   = {true, true, true, false, false, false, false};
    for (int j = 0; j < 7; ++j) {
        check(hy4::dfly21_draft_rule_keep(probs, j, r) == want[j],
              "M4 keep reference at depth " + std::to_string(j));
    }
    check(!hy4::Dfly21DraftRuleAdapt::skip_drafts(r, 8), "M4 skip_drafts reference");
    check(std::abs(hy4::dfly21_calibrate_joint(0.9F, 0.8F) - 0.650700F) < 1e-5F,
          "M4 joint calibration reference");
}

// Analytical hardware-calibrated cost model: deterministic (immune to live NVMe wall-clock spikes),
// strictly concave via RAM sharing + dual-NVMe QD bandwidth saturation while respecting near-linear
// cold SSD misses (gamma_cold ~ 0.95), no Simpson's-paradox T=4->5 cliff, and wide K=12..23 only
// at high confidence / verified lookup extensions.
void test_analytical_cost_and_wide_k() {
    hy4::T5ControllerConfig cfg;
    cfg.use_analytical_cost  = true;
    cfg.enforce_choose_floor = true;
    cfg.enable_online_cal    = true;
    hy4::T5WidthController c1(cfg), c2(cfg);
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    const auto m4 = m4_rule(adapt, seq);

    // Feed identical deterministic demand counters with wildly different noisy verify_ms:
    // analytical cost must be 100% invariant to wall-clock NVMe latency jitter.
    for (int i = 0; i < 40; ++i) {
        const int rows = 1 + (i % 8);
        const double ram  = 35.0 * std::pow(rows, 0.78);
        const double file = 60.0 * std::pow(rows, 0.95);
        c1.observe(rows, 40.0 + 30.0 * rows, 2.0, 7, hy4::T5RoundDemand{ram, file, true});
        c2.observe(rows, (i % 2 == 0 ? 15.0 : 250.0) * rows, 9.5, 7,
                   hy4::T5RoundDemand{ram, file, true});
    }
    c1.begin_round(m4);
    c2.begin_round(m4);
    for (int rows = 1; rows <= hy4::kT5MaxRows; ++rows) {
        check(std::abs(c1.round_cost(rows) - c2.round_cost(rows)) < 1e-9,
              "analytical cost invariant to NVMe wall-clock jitter at rows=" + std::to_string(rows));
        if (rows >= 2) {
            check(c1.round_cost(rows) >= c1.round_cost(rows - 1), "analytical cost monotone");
            check(c1.round_cost(rows) / double(rows) < c1.round_cost(rows - 1) / double(rows - 1),
                  "analytical average cost per row strictly decreases (concave)");
        }
    }
    // No fake T=4->5 cliff: smooth high-p probabilities smoothly pass j=3 (T=5).
    float hist[hy4::kT5HistSlots];
    for (float& h : hist) { h = 0.95F; }
    float probs_hi[hy4::kT5MaxDrafts];
    for (float& p : probs_hi) { p = 0.96F; }
    const int k_hi = c1.choose(probs_hi, 7, hist, c1.predicted_draft_ms(7), nullptr, true);
    check(k_hi == 7, "no T=4->5 cliff at high p (got " + std::to_string(k_hi) + ")");

    // Moderate p=0.75 stays tight (no over-drafting with gamma_cold=0.95).
    float hist_mid[hy4::kT5HistSlots];
    for (float& h : hist_mid) { h = 0.75F; }
    float probs_mid[hy4::kT5MaxDrafts];
    for (float& p : probs_mid) { p = 0.75F; }
    const int k_mid = c1.choose(probs_mid, 7, hist_mid, c1.predicted_draft_ms(7), nullptr, true);
    check(k_mid >= 1 && k_mid <= 3,
          "mid p=0.75 stays tight without over-drafting (got " + std::to_string(k_mid) + ")");

    // Post-DFly verified lookup extension (copy_prob=0.992) unlocks K=16..23 cleanly.
    const int k_ext = c1.choose_extended(probs_hi, 7, 23, 0.992F, hist, c1.predicted_draft_ms(7),
                                         nullptr, true);
    check(k_ext >= 16 && k_ext <= 23,
          "verified copy extension unlocks wide K=16..23 (got " + std::to_string(k_ext) + ")");
}

// Per-request online calibration isolation: a bad request dragging its own cal_ratio to cal_min
// must never affect a fresh request's cal_ratio or chosen width.
void test_per_request_calibration_isolation() {
    hy4::T5ControllerConfig cfg;
    cfg.use_analytical_cost  = true;
    cfg.enable_online_cal    = true;
    cfg.enforce_choose_floor = true;
    hy4::T5WidthController c(cfg);
    hy4::Dfly21DraftRuleAdapt adapt;
    hy4::Dfly21SeqSurvival seq;
    c.begin_round(m4_rule(adapt, seq));

    hy4::T5RequestCal bad_req, fresh_req;
    const float probs[7] = {0.95F, 0.95F, 0.95F, 0.95F, 0.95F, 0.95F, 0.95F};
    for (int i = 0; i < 30; ++i) {
        c.observe_acceptance(probs, 7, 0, true, &bad_req);
    }
    check(c.cal_ratio(0, true, &bad_req) <= cfg.cal_min + 1e-4F,
          "bad request cal_ratio clamped near cal_min");
    check(std::abs(c.cal_ratio(0, true, &fresh_req) - 1.0F) < 1e-6F,
          "fresh request cal_ratio unaffected by prior bad request");
}

} // namespace

int main() {
    test_range_and_monotone_cost();
    test_cold_start_matches_m4_prior();
    test_cost_fit_recovers_known_line();
    test_cold_demand_shortens_window();
    test_objective_counts_target_token();
    test_probe_prevents_lockout();
    test_lookup_source();
    test_m4_rule_reference();
    test_analytical_cost_and_wide_k();
    test_per_request_calibration_isolation();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS Hy4 T5 controller\n");
    return 0;
}
