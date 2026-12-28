// Ported and adapted from KurrynDev13/Basalt-Ada (@9cee10da: src/spec/draft_policy.cpp).
#include "runtime/contract/draft_policy.h"

#include <algorithm>

namespace ninfer::runtime {
namespace {

constexpr double kShape[] = {0.0,  1.0,  1.35, 1.7,  2.05, 2.45, 2.85, 3.25, 3.6,  3.95, 4.3,
                             4.65, 5.0,  5.35, 5.7,  6.05, 6.4,  6.75, 7.1,  7.45, 7.8,  8.15,
                             8.5,  8.85, 9.2,  9.55, 9.9,  10.25, 10.6, 10.95, 11.3, 11.65, 12.0};
static_assert(sizeof(kShape) / sizeof(kShape[0]) == DraftPolicy::kMaxT + 1);
constexpr double kResidentRow               = 0.14;
constexpr double kScaleAlpha                = 0.2;
constexpr double kCostAlpha                 = 0.1;
constexpr double kBasePrior                 = 3.0;
constexpr long kStale                       = 64;
constexpr double kTokAlpha                  = 0.05;
constexpr double kDecay                     = 0.97;
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN                    = 4.0;
constexpr int kProbes                       = 3;
constexpr float kChanceEdge[]               = {0.3F, 0.5F, 0.7F, 0.8F, 0.9F, 0.95F, 0.98F, 0.995F};
constexpr double kChanceDecay               = 0.98;
constexpr double kChancePriorN              = 10.0;
constexpr double kProbeChance               = 0.85;
constexpr double kRoundAlpha                = 0.2;

} // namespace

DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, double off_card_share,
                         bool stabilize_width)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), timed_(timed),
      stabilize_width_(timed && stabilize_width) {
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0]      = 0.0;
    shape_[1]      = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
        const double res = 1.0 + kResidentRow * double(t - 1);
        shape_[t]        = (1.0 - w) * res + w * kShape[t];
    }
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

bool DraftPolicy::unmeasured(int t) const { return base_n_[t] < kBasePrior + kProbes || !recent(t); }

int DraftPolicy::chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) { ++b; }
    return b;
}

double DraftPolicy::chance_rate(float chance) const {
    const int b    = chance_bin(chance);
    const double c = std::clamp(double(chance), 0.0, 1.0);
    return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
}

double DraftPolicy::best_rate() const {
    double hi = 0.0;
    for (int b = 0; b < kChanceBins; ++b) {
        const double top = b < kChanceBins - 1 ? double(kChanceEdge[b]) : 1.0;
        hi               = std::max(hi, (c_ok_[b] + kChancePriorN * top) / (c_n_[b] + kChancePriorN));
    }
    return hi;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

bool DraftPolicy::recent(int t) const { return base_n_[t] > 0 && round_ - seen_[t] <= kStale; }

double DraftPolicy::base(int t) const {
    if (recent(t)) { return base_[t]; }
    for (const bool lately : {true, false}) {
        const double b = base_from(t, lately);
        if (b > 0) { return b; }
    }
    return shape_[t];
}

double DraftPolicy::base_from(int t, bool lately) const {
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) { continue; }
        if (u < t) {
            below = lo;
            lo    = u;
        } else {
            hi = u;
            break;
        }
    }
    if (lo > 0 && hi > 0) {
        return base_[lo] + (base_[hi] - base_[lo]) * double(t - lo) / double(hi - lo);
    }
    if (lo > 0 && below > 0) {
        return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / double(lo - below)) * double(t - lo);
    }
    if (lo > 0) { return base_[lo] * shape_[t] / shape_[lo]; }
    if (hi > 0) { return base_[hi] * shape_[t] / shape_[hi]; }
    return -1.0;
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0 ? scale_ : 1.0) * base(t);
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) { return mtp_tok_[t]; }
    return 1.0 + 0.7 * (t - 1);
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    const int t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) { return Pick{.lookup = false, .t = t}; }
    return lookup_over(t, mtp_tokens(t) / cost_ms(t), lookup_k, match);
}

DraftPolicy::Pick DraftPolicy::choose_window(const float* chance, int n, int lookup_k,
                                             int match) const {
    Pick p;
    p.t = window(chance, n);
    if (lookup_k <= 0) { return p; }
    return lookup_over(p.t, drafter_tokens(chance, p.t) / cost_ms(p.t), lookup_k, match);
}

double DraftPolicy::drafter_tokens(const float* chance, int t) const {
    double e = 1.0, all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(chance[i]);
        e += all;
    }
    return e;
}

DraftPolicy::Pick DraftPolicy::lookup_over(int t, double base_r, int lookup_k, int match) const {
    Pick p;
    p.t            = t;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) {
            best   = r;
            best_t = k + 1;
        }
    }
    if (best_t > 0 && best > base_r * (1.0 + margin_)) {
        p.lookup = true;
        p.t      = best_t;
        return p;
    }
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (t_full > p.t && unmeasured(t_full) && q >= 0.85) {
        p.lookup = true;
        p.t      = t_full;
    }
    return p;
}

double DraftPolicy::neural_rate(int t, double expected) const {
    const double rate = expected / cost_ms(t);
    return stabilize_width_ && t <= 4 && round_ >= 8 && seen_[t] == round_ ? rate * 1.015 : rate;
}

int DraftPolicy::window(const float* chance, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    double e = 1.0, all = 1.0, best = neural_rate(1, 1.0);
    int best_t = 1;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = neural_rate(t, e);
        if (r > best) {
            best   = r;
            best_t = t;
        }
    }
    if (best_t < most && unmeasured(best_t + 1)) {
        double joint = 1.0;
        for (int i = 0; i < best_t; ++i) { joint *= chance_rate(chance[i]); }
        if (joint >= kProbeChance) { ++best_t; }
    }
    return best_t;
}

// The widths a rejection-sampling row may take (draft_policy.h): draft j is verified from
// chance[0..j] alone. `baseline` is the rate of verifying nothing, `rate(t, e)` the rate of a window
// of t expecting e tokens, `probe` the freedom to widen to a width the cost table has not measured
// (window()'s probe). The result is 1 (nothing) or the width t whose drafts 0..t-2 are verified.
template <class Rate>
int DraftPolicy::causal_width(const float* chance, int most, double baseline, bool probe,
                              const Rate& rate) const {
    int t = 1, best_t = 1;
    double e = 1.0, all = 1.0, best = baseline;
    for (int j = 0; j + 2 <= most; ++j) {
        const double a = chance_rate(chance[j]);
        // Would a window that verifies draft j beat the best that does not? Drafts after j are
        // forecast at the rate of draft j: their own confidences are functions of its value.
        bool verify    = false;
        double ahead_e = e, ahead = all;
        for (int u = j + 2; u <= most && !verify; ++u) {
            ahead *= a;
            ahead_e += ahead;
            verify = rate(u, ahead_e) > best;
        }
        // window()'s probe: the best width so far is the current one, one wider has no price yet,
        // and the drafts are near certain.
        if (!verify && probe && best_t == t && unmeasured(j + 2) && all * a >= kProbeChance) {
            verify = true;
        }
        if (!verify) { break; }
        all *= a;
        e += all;
        t              = j + 2;
        const double r = rate(t, e);
        if (r > best) {
            best   = r;
            best_t = t;
        }
    }
    return t;
}

int DraftPolicy::window_causal(const float* chance, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    return causal_width(chance, most, neural_rate(1, 1.0), /*probe=*/true,
                        [this](int t, double e) { return neural_rate(t, e); });
}

double DraftPolicy::expected_tokens(const float* chance, int t) const {
    t = std::clamp(t, 1, max_t_);
    double e = 1.0, all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(chance[i]);
        e += all;
    }
    return e;
}

DraftPolicy::Carry DraftPolicy::carry_window(const float* chance, int n,
                                             double drafter_ms) const {
    Carry out;
    const int most = std::clamp(n + 1, 1, max_t_);
    if (most < 2) { return out; }
    // Plain stepping prices itself: the plain regime's own rounds when it has run, else width 1.
    const double plain_ms = p_n_ > 0 && p_ms_ > 0.0 ? p_ms_ : cost_ms(1);
    out.against = std::max(plain_ms > 0.0 ? 1.0 / plain_ms : 0.0, drafting_rate());
    double e = 1.0, all = 1.0;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double full = cost_ms(t);
        // Every measured width includes the drafter's run; this round has none.
        const double c = std::max(full - std::max(drafter_ms, 0.0), 0.5 * full);
        const double r = c > 0.0 ? e / c : 0.0;
        if (r > out.rate) {
            out.rate = r;
            out.t    = t;
        }
    }
    out.use = out.t >= 2 && out.rate >= out.against * (1.0 + regime_.carry_margin);
    return out;
}

DraftPolicy::Carry DraftPolicy::carry_window_causal(const float* chance, int n,
                                                    double drafter_ms) const {
    Carry out;
    const int most = std::clamp(n + 1, 1, max_t_);
    if (most < 2) { return out; }
    const double plain_ms = p_n_ > 0 && p_ms_ > 0.0 ? p_ms_ : cost_ms(1);
    out.against = std::max(plain_ms > 0.0 ? 1.0 / plain_ms : 0.0, drafting_rate());
    const auto rate = [&](int t, double e) {
        const double full = cost_ms(t);
        const double c    = std::max(full - std::max(drafter_ms, 0.0), 0.5 * full);
        return c > 0.0 ? e / c : 0.0;
    };
    // Carrying at all must beat plain stepping and a drafted round by the margin, judged from the
    // first leftover draft's confidence alone.
    out.t   = causal_width(chance, most, out.against * (1.0 + regime_.carry_margin),
                           /*probe=*/false, rate);
    out.use = out.t >= 2;
    if (out.use) { out.rate = rate(out.t, expected_tokens(chance, out.t)); }
    return out;
}

DraftPolicy::Telemetry DraftPolicy::telemetry() const {
    Telemetry t;
    t.max_t = max_t_;
    t.scale = scale_;
    for (int u = 1; u <= max_t_; ++u) {
        t.cost[u]     = cost_ms(u);
        t.measured[u] = recent(u);
    }
    t.chance_ok       = c_ok_;
    t.chance_n        = c_n_;
    t.draft_tokens    = d_tok_;
    t.draft_ms        = d_ms_;
    t.plain_ms        = p_ms_;
    t.draft_rounds    = d_n_;
    t.plain_rounds    = p_n_;
    t.drafting        = drafting_;
    t.probing_plain   = probing_plain_;
    t.left            = left_;
    t.pause           = pause_;
    t.rounds          = round_;
    t.regime_rounds   = regime_round_;
    return t;
}

bool DraftPolicy::may_verify(const float* chance, int j, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    if (j < 0 || j + 2 > most) { return false; }
    double e = 1.0, all = 1.0, best = neural_rate(1, 1.0);
    int best_t = 1;
    for (int t = 2; t <= j + 1; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = neural_rate(t, e);
        if (r > best) {
            best   = r;
            best_t = t;
        }
    }
    const double hi = best_rate();
    double joint    = all * chance_rate(chance[j]);
    for (int t = j + 2; t <= most; ++t) {
        all *= t == j + 2 ? chance_rate(chance[j]) : hi;
        e += all;
        if (neural_rate(t, e) > best) { return true; }
    }
    return best_t == j + 1 && unmeasured(j + 2) && joint >= kProbeChance;
}

void DraftPolicy::observe_window(const float* chance, int t, int accepted, double round_ms) {
    observe_chances(chance, t, accepted);
    observe(false, t, accepted, 0, round_ms);
}

void DraftPolicy::observe_chances(const float* chance, int t, int accepted) {
    const int tested = std::min(t - 1, accepted + 1);
    for (int i = 0; i < tested; ++i) {
        const int b = chance_bin(chance[i]);
        c_ok_[b]    = kChanceDecay * c_ok_[b] + (i < accepted ? 1.0 : 0.0);
        c_n_[b]     = kChanceDecay * c_n_[b] + 1.0;
    }
}

void DraftPolicy::observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) { round_ms = shape_[t]; }
    if (round_ms > 0) {
        if (scale_ <= 0) { scale_ = round_ms / shape_[t]; }
        if (!recent(t)) {
            base_[t]   = base(t);
            base_n_[t] = kBasePrior;
        }
        scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t]       = (1.0 - w) * base_[t] + w * round_ms / scale_;
        base_n_[t] += 1.0;
        seen_[t] = round_;
    }
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    if (lookup && !match && t > kMaxT) { return; }
    t = std::clamp(t, 1, kMaxT);
    observe_cost(t, round_ms);
    if (lookup) {
        if (!match) { return; }
        const int b = bucket(match);
        ok_[b]      = kDecay * ok_[b] + accepted;
        bad_[b]     = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t]      = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

bool DraftPolicy::draft_next() {
    if (!timed_) { return true; }
    ++regime_round_;
    if (left_ > 0) {
        --left_;
        return drafting_;
    }
    const Regime& g    = regime_;
    const bool d_known = d_n_ >= g.probe_rounds / 2, p_known = p_n_ >= g.probe_rounds / 2;
    const double d = drafting_rate(), pl = plain_rate();
    if (!drafting_ && !probing_plain_) {
        drafting_ = true;
        d_n_      = 0;
        left_     = g.probe_rounds;
    } else if (!d_known) {
        drafting_ = true;
        left_     = g.probe_rounds;
    } else if (!p_known || (regime_round_ - p_at_ > g.plain_stale && d < g.plain_sure * pl)) {
        drafting_      = false;
        probing_plain_ = true;
        p_n_           = 0;
        left_          = g.probe_rounds;
    } else if (d >= pl) {
        drafting_      = true;
        probing_plain_ = false;
        pause_         = 0;
        left_          = g.draft_stretch;
    } else {
        drafting_      = false;
        probing_plain_ = false;
        pause_         = pause_ == 0 ? g.pause_first : std::min(2 * pause_, g.pause_most);
        left_          = pause_;
    }
    if (left_ > 0) { --left_; }
    return drafting_;
}

void DraftPolicy::observe_round(bool verified, bool drafted, int t, int tokens, double round_ms) {
    if (!timed_ || round_ms <= 0.0) { return; }
    const auto ema = [](double& v, int n, double x) { v = n == 0 ? x : v + kRoundAlpha * (x - v); };
    if (verified && drafted) {
        ema(d_tok_, d_n_, double(tokens));
        ema(d_ms_, d_n_, round_ms);
        ++d_n_;
    } else if (!verified && !drafted && t == 1) {
        ema(p_ms_, p_n_, round_ms);
        ++p_n_;
        p_at_ = regime_round_;
    }
}

} // namespace ninfer::runtime
