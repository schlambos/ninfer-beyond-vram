// Hy4.1 M5 T5 offline replay: runs M4's DFly2.1 width rule and the T5 controller over recorded M4
// rounds (section_a/diag/dfly7.jsonl lines, flattened by tools/hy4_t5_replay.py into one
// whitespace record per round) and reports what the data can identify:
//
//  - calibration of each rule's acceptance chance by depth, on the depths the round verified (the
//    first rejection and the drafts before it); later depths of a rejected round are unobserved;
//  - cost prediction error of each rule's round cost on the round's observed width;
//  - the width each rule would have chosen, with expected (model) tokens/ms. Realized tokens of a
//    different width are known only when it is not wider than the recorded one (the prefix law:
//    accepted = min(k, recorded_accepted) for k <= recorded drafts); wider choices are reported as
//    unidentified, never as measured.
//
// Chronological splits by request: fit (2-5), select (6), held-out test (7, 8). Nothing is fitted
// on the test requests; the T5 model learns online from earlier rounds only.
//
// Input record (one round a line):
//   req pos nd acc dfly_ms ver_ms vmiss_layer fmiss_layer c0..c6 p0..p6
// (vmiss/fmiss per layer as dfly7.jsonl logs them, scaled by 41 layers here).

#include "models/hy4_flash/dfly21_controller.h"
#include "models/hy4_flash/dfly21_rule.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace hy4 = ninfer::models::hy4_flash;

namespace {

struct Round {
    int req = 0, pos = 0, nd = 0, acc = 0;
    double dfly_ms = 0, ver_ms = 0, vmiss = 0, fmiss = 0;
    float conf[7]{}, p1[7]{};
};

struct Acc {
    double ll = 0, brier = 0, pred = 0, y = 0;
    int n = 0;
    void add(double p, int yy) {
        p = std::clamp(p, 1e-6, 1 - 1e-6);
        ll += -(yy * std::log(p) + (1 - yy) * std::log(1 - p));
        brier += (p - yy) * (p - yy);
        pred += p;
        y += yy;
        ++n;
    }
    void print(const char* name) const {
        if (n == 0) {
            std::printf("  %-26s n=0\n", name);
            return;
        }
        std::printf("  %-26s n=%4d logloss %.4f brier %.4f mean_pred %.3f mean_y %.3f\n", name, n,
                    ll / n, brier / n, pred / n, y / n);
    }
};

struct Split {
    Acc cal_m4, cal_t5;
    double cost_abs_m4 = 0, cost_abs_t5 = 0, cost_n = 0;
    double rec_tok = 0, rec_ms = 0;          // recorded width
    double m4_tok = 0, m4_ms = 0, m4_known = 0;   // M4 rule's choice, realized when identifiable
    double t5_tok = 0, t5_ms = 0, t5_known = 0;
    double m4_exp_tok = 0, m4_exp_ms = 0, t5_exp_tok = 0, t5_exp_ms = 0;
    int rounds = 0, m4_wider = 0, t5_wider = 0;
    int t5_hist[9]{}, m4_hist[9]{}, rec_hist[9]{};
    // Identified tokens over time from two estimators independent of the T5 model: M4's own
    // online cost line, and a static least-squares fit on the fit split (see ols_*).
    double m4_ms_m4line = 0, t5_ms_m4line = 0, m4_ms_ols = 0, t5_ms_ols = 0;
    // Regret against the best width not wider than recorded (identified tokens, estimated time).
    double regret_m4 = 0, regret_t5 = 0;
};

struct Subset {
    double rounds = 0, rec_tok = 0, m4_tok = 0, t5_tok = 0, m4_k = 0, t5_k = 0;
    void add(int acc, int km4, int kt5) {
        rounds += 1;
        rec_tok += 1 + acc;
        m4_tok += std::min(km4, acc) + 1;
        t5_tok += std::min(kt5, acc) + 1;
        m4_k += km4;
        t5_k += kt5;
    }
    void print(const char* name) const {
        if (rounds == 0) { return; }
        std::printf("  %-34s n=%3.0f tok/round recorded %.2f M4 %.2f T5 %.2f; drafts verified M4 %.2f T5 %.2f\n",
                    name, rounds, rec_tok / rounds, m4_tok / rounds, t5_tok / rounds, m4_k / rounds,
                    t5_k / rounds);
    }
};

const char* split_of(int req) {
    if (req >= 2 && req <= 5) { return "fit(2-5)"; }
    if (req == 6) { return "select(6)"; }
    if (req >= 7) { return "test(7-8)"; }
    return "warm(1)";
}

} // namespace

int main(int argc, char** argv) {
    std::FILE* f = argc > 1 ? std::fopen(argv[1], "r") : stdin;
    if (!f) {
        std::perror("open");
        return 2;
    }
    std::vector<Round> rounds;
    // Static OLS on the fit split only: ver_ms = b0 + b1 (rows - 1) + b2 ram + b3 file.
    for (;;) {
        Round r;
        if (std::fscanf(f, "%d %d %d %d %lf %lf %lf %lf", &r.req, &r.pos, &r.nd, &r.acc, &r.dfly_ms,
                        &r.ver_ms, &r.vmiss, &r.fmiss) != 8) {
            break;
        }
        for (float& c : r.conf) { (void)std::fscanf(f, "%f", &c); }
        for (float& p : r.p1) { (void)std::fscanf(f, "%f", &p); }
        r.vmiss *= 41.0;
        r.fmiss *= 41.0;
        rounds.push_back(r);
    }
    if (f != stdin) { std::fclose(f); }
    std::printf("rounds %zu\n", rounds.size());
    double ols[4]{};
    {
        double a[4][5]{};
        for (const Round& r : rounds) {
            if (r.req < 2 || r.req > 5) { continue; }
            const double x[4] = {1.0, double(r.nd), r.vmiss - r.fmiss, r.fmiss};
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) { a[i][j] += x[i] * x[j]; }
                a[i][4] += x[i] * r.ver_ms;
            }
        }
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (r == c) { continue; }
                const double f = a[r][c] / a[c][c];
                for (int k = c; k < 5; ++k) { a[r][k] -= f * a[c][k]; }
            }
        }
        for (int i = 0; i < 4; ++i) { ols[i] = a[i][4] / a[i][i]; }
        std::printf("static OLS (fit split): b0 %.1f per-row %.2f ram %.3f file %.3f ms\n", ols[0],
                    ols[1], ols[2], ols[3]);
    }
    // Misses of a narrower round of k drafts: the recorded misses scaled by rows^0.95.
    const auto ols_ms = [&](const Round& r, int k) {
        const double f = std::pow(double(k + 1) / double(r.nd + 1), 0.95);
        return std::max(1.0, ols[0] + ols[1] * k + ols[2] * (r.vmiss - r.fmiss) * f + ols[3] * r.fmiss * f) +
               r.dfly_ms;
    };

    // M4's engine-wide state and the T5 controller, fed online in recorded order.
    hy4::Dfly21DraftRuleAdapt m4_adapt;
    hy4::T5ControllerConfig cfg;
    if (argc > 4) {
        cfg.floor[0] = std::strtof(argv[2], nullptr);
        cfg.floor[1] = std::strtof(argv[3], nullptr);
        cfg.floor[2] = std::strtof(argv[4], nullptr);
    }
    if (argc > 5) { cfg.continue_slack = std::strtof(argv[5], nullptr); }
    std::printf("T5 floors %.2f %.2f %.2f slack %.2f\n", cfg.floor[0], cfg.floor[1], cfg.floor[2],
                cfg.continue_slack);
    hy4::T5WidthController t5(cfg);
    std::map<int, hy4::Dfly21SeqSurvival> m4_seq;
    std::map<std::string, Split> splits;
    std::map<int, int> seen_rounds;
    Subset first3, failed, full_accept;
    for (const Round& r : rounds) {
        auto& seq = m4_seq[r.req];
        hy4::Dfly21DraftRule rule{};
        m4_adapt.fill(seq, rule);
        hy4::T5FallbackRule fb{};
        for (int i = 0; i < hy4::kT5CostSlots; ++i) { fb.cost[i] = rule.cost[i]; }
        for (int i = 0; i < hy4::kT5HistSlots; ++i) { fb.hist[i] = rule.hist[i]; }
        t5.begin_round(fb);

        float pc[7];
        for (int j = 0; j < 7; ++j) { pc[j] = hy4::dfly21_calibrate_joint(r.conf[j], r.p1[j]); }
        Split& s = splits[split_of(r.req)];
        ++s.rounds;
        // Calibration on observed depths only.
        {
            double c4 = 1.0, c5 = 1.0;
            const int tested = std::min(r.nd, r.acc + 1);
            for (int j = 0; j < tested; ++j) {
                const int y = j < r.acc ? 1 : 0;
                const double q4 = hy4::dfly21_draft_rule_chance(rule.hist[j], pc[j]);
                const double q5 = hy4::t5_chance(rule.hist[j], pc[j]);
                s.cal_m4.add(q4, y);
                s.cal_t5.add(q5, y);
                (void)c4;
                (void)c5;
            }
        }
        // Cost prediction on the observed width (M4's line includes drafting; T5's excludes it).
        const int rows = r.nd + 1;
        const double m4_pred = rule.cost[rows];
        const double t5_pred = t5.round_cost(rows) + r.dfly_ms;
        if (m4_adapt.n[rows] >= 0.5) {
            s.cost_abs_m4 += std::abs(m4_pred - (r.ver_ms + r.dfly_ms));
            s.cost_abs_t5 += std::abs(t5_pred - (r.ver_ms + r.dfly_ms));
            s.cost_n += 1;
        }
        // Width choices. The recorded round drafted nd drafts; both rules decide within them.
        int k_m4 = 0;
        while (k_m4 < r.nd && hy4::dfly21_draft_rule_keep(pc, k_m4, rule)) { ++k_m4; }
        int k_t5 = 0;
        while (k_t5 < r.nd && t5.keep(pc, k_t5, rule.hist)) { ++k_t5; }
        double exp_t5 = 0;
        k_t5 = t5.choose(pc, k_t5, rule.hist, r.dfly_ms, &exp_t5);
        const auto expect = [&](int k, double (*chance)(float, float)) {
            double c = 1, e = 1;
            for (int j = 0; j < k; ++j) {
                c *= chance(rule.hist[j], pc[j]);
                e += c;
            }
            return e;
        };
        const auto m4c = [](float h, float p) { return double(hy4::dfly21_draft_rule_chance(h, p)); };
        const auto t5c = [](float h, float p) { return double(hy4::t5_chance(h, p)); };
        s.m4_exp_tok += expect(k_m4, m4c);
        s.m4_exp_ms += rule.cost[k_m4 + 1];
        s.t5_exp_tok += expect(k_t5, t5c);
        s.t5_exp_ms += t5.round_cost(k_t5 + 1) + r.dfly_ms;
        s.rec_tok += 1 + r.acc;
        s.rec_ms += r.ver_ms + r.dfly_ms;
        ++s.rec_hist[r.nd];
        ++s.m4_hist[k_m4];
        ++s.t5_hist[k_t5];
        // Realized tokens are identified for k <= nd: min(k, acc) + 1. Their time is not measured
        // (the round ran at nd); it is the T5 cost model's estimate at k, labelled as such.
        s.m4_ms_m4line += rule.cost[k_m4 + 1];
        s.t5_ms_m4line += rule.cost[k_t5 + 1];
        s.m4_ms_ols += ols_ms(r, k_m4);
        s.t5_ms_ols += ols_ms(r, k_t5);
        if (k_m4 <= r.nd) {
            s.m4_tok += std::min(k_m4, r.acc) + 1;
            s.m4_ms += t5.round_cost(k_m4 + 1) + r.dfly_ms;
            s.m4_known += 1;
        } else {
            ++s.m4_wider;
        }
        if (k_t5 <= r.nd) {
            s.t5_tok += std::min(k_t5, r.acc) + 1;
            s.t5_ms += t5.round_cost(k_t5 + 1) + r.dfly_ms;
            s.t5_known += 1;
        } else {
            ++s.t5_wider;
        }

        {
            double best = 0;
            for (int k = 0; k <= r.nd; ++k) {
                const double rate = (std::min(k, r.acc) + 1) / (t5.round_cost(k + 1) + r.dfly_ms);
                best = std::max(best, rate);
            }
            const auto rate = [&](int k) { return (std::min(k, r.acc) + 1) / (t5.round_cost(k + 1) + r.dfly_ms); };
            s.regret_m4 += 1e3 * (best - rate(k_m4));
            s.regret_t5 += 1e3 * (best - rate(k_t5));
        }
        if (seen_rounds[r.req]++ < 3) { first3.add(r.acc, k_m4, k_t5); }
        if (r.acc == 0) { failed.add(r.acc, k_m4, k_t5); }
        if (r.acc == r.nd && r.nd == 7) { full_accept.add(r.acc, k_m4, k_t5); }
        // Learn from the recorded round (causal: after the decisions above).
        m4_adapt.observe_ms(rows, r.dfly_ms + r.ver_ms);
        seq.observe(r.nd, r.acc);
        t5.observe(rows, r.ver_ms, r.dfly_ms, r.nd, hy4::T5RoundDemand{r.vmiss - r.fmiss, r.fmiss, true});
    }
    for (const char* name : {"warm(1)", "fit(2-5)", "select(6)", "test(7-8)"}) {
        const auto it = splits.find(name);
        if (it == splits.end()) { continue; }
        const Split& s = it->second;
        std::printf("== %s rounds %d\n", name, s.rounds);
        s.cal_m4.print("M4 chance (observed)");
        s.cal_t5.print("T5 chance (observed)");
        if (s.cost_n > 0) {
            std::printf("  cost MAE (ms, observed width): M4 line %.1f  T5 model %.1f  (n=%.0f)\n",
                        s.cost_abs_m4 / s.cost_n, s.cost_abs_t5 / s.cost_n, s.cost_n);
        }
        std::printf("  recorded: %.3f tok/round, %.1f ms/round, %.2f tok/s [measured]\n",
                    s.rec_tok / s.rounds, s.rec_ms / s.rounds, 1e3 * s.rec_tok / s.rec_ms);
        std::printf("  M4 rule:  %.3f tok/round realized(prefix law, %.0f/%d identified), %.1f ms est"
                    " -> %.2f tok/s [estimated]; model %.3f tok / %.1f ms\n",
                    s.m4_known ? s.m4_tok / s.m4_known : 0.0, s.m4_known, s.rounds,
                    s.m4_known ? s.m4_ms / s.m4_known : 0.0,
                    s.m4_ms > 0 ? 1e3 * s.m4_tok / s.m4_ms : 0.0, s.m4_exp_tok / s.rounds,
                    s.m4_exp_ms / s.rounds);
        std::printf("  T5 rule:  %.3f tok/round realized(prefix law, %.0f/%d identified), %.1f ms est"
                    " -> %.2f tok/s [estimated]; model %.3f tok / %.1f ms\n",
                    s.t5_known ? s.t5_tok / s.t5_known : 0.0, s.t5_known, s.rounds,
                    s.t5_known ? s.t5_ms / s.t5_known : 0.0,
                    s.t5_ms > 0 ? 1e3 * s.t5_tok / s.t5_ms : 0.0, s.t5_exp_tok / s.rounds,
                    s.t5_exp_ms / s.rounds);
        if (s.m4_ms_m4line > 0 && s.rec_ms > 0) {
            // M4's line is in its own units until it has measured rounds; report its ratio only.
            std::printf("  identified tok/s by time estimator [estimated]: T5-model M4 %.2f T5 %.2f | "
                        "static-OLS M4 %.2f T5 %.2f | M4-line ratio T5/M4 %.3f\n",
                        1e3 * s.m4_tok / s.m4_ms, 1e3 * s.t5_tok / s.t5_ms, 1e3 * s.m4_tok / s.m4_ms_ols,
                        1e3 * s.t5_tok / s.t5_ms_ols,
                        (s.t5_tok / s.t5_ms_m4line) / (s.m4_tok / s.m4_ms_m4line));
        }
        std::printf("  mean regret vs best identified width (tok/s, estimated time): M4 %.2f  T5 %.2f\n",
                    s.regret_m4 / s.rounds, s.regret_t5 / s.rounds);
        std::printf("  width hist (drafts 0..7) recorded/M4/T5:");
        for (int k = 0; k <= 7; ++k) { std::printf(" %d:%d/%d/%d", k, s.rec_hist[k], s.m4_hist[k], s.t5_hist[k]); }
        std::printf("\n");
    }
    std::printf("== subsets (all requests)\n");
    first3.print("first 3 rounds of a request (cold)");
    failed.print("failed proposals (0 accepted)");
    full_accept.print("all 7 drafts accepted");
    std::printf("final T5 cost: b0 %.1f ms, per row %.2f ms, RAM miss %.3f ms, file miss %.3f ms, "
                "demand gamma %.3f, draft %.2f + %.2f/draft ms\n",
                t5.cost_model().coef(0), t5.cost_model().coef(1), t5.cost_model().coef(2),
                t5.cost_model().coef(3), t5.demand().gamma(), t5.draft_base_ms(), t5.draft_step_ms());
    return 0;
}
