#pragma once

// Per-round adaptive speculative verification width & plain-vs-draft regime gate.
// Ported and adapted from KurrynDev13/Basalt-Ada (@9cee10da: include/basalt/spec/draft_policy.hpp,
// src/spec/draft_policy.cpp) for NInfer off-card MoE block drafters (Raon-1 Mini DFlash2).
//
// Given a block drafter's per-position confidence probabilities c_0..c_{n-1}:
//   E(t) = 1 + q(c_0) + q(c_0)*q(c_1) + ... (t - 1 terms)
// where q(c) is the online empirically calibrated acceptance rate across 9 confidence bins
// (finest resolution near 0.90..0.995) and cost_ms(t) is the measured EMA round latency for
// verifying t tokens (anchor + t-1 drafts) on this host (tracking distinct-expert unions, VRAM
// cache hit rate, CPU/PCIe speeds, and context growth). Chooses t* = argmax E(t) / cost_ms(t).
// Output distribution is unchanged for every t* in 1..max_t when the drafts are verified against
// the target's own draw (the coupled verification: the committed token is that draw whatever was
// drafted), and when the drafts are greedy. It is NOT unchanged when the drafts are draws of a
// proposal law verified by rejection sampling (min(1, p/q) and the residual): the committed law is
// the target's only if whether draft j is verified does not depend on draft j's value, and the
// argmax over E(t) / cost_ms(t) reads every later draft's confidence, which depends on it (and, for
// a drawn draft, its own). window_causal() and carry_window_causal() are the choices such a row may
// take: draft j is verified from the confidences of drafts 0..j alone, each the probability of the
// drafter's most likely candidate at its step (not of the candidate drawn), a function of the drafts
// before it.

#include <array>

namespace ninfer::runtime {

class DraftPolicy {
public:
    static constexpr int kMaxT    = 32;
    static constexpr int kBuckets = 4;

    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true,
                         double off_card_share = 1.0, bool stabilize_width = false);

    // The plain-vs-draft regime gate's constants (draft_next): the defaults are Basalt-Ada's,
    // retuned for no one; a deployment sets them with set_regime before its first round.
    struct Regime {
        int probe_rounds   = 8;   // rounds a regime is measured over before it is judged
        int draft_stretch  = 64;  // rounds drafting runs unjudged after it wins
        int pause_first    = 16;  // rounds of plain after drafting loses, then doubling
        int pause_most     = 256; // up to this many
        long plain_stale   = 512; // rounds after which plain is measured again
        double plain_sure  = 1.5; // while drafting is under this multiple of plain's rate
        // How far a round that verifies a block's leftover must beat plain stepping and a drafted
        // round, as a fraction (carry_window); the policy's own margin by default.
        double carry_margin = 0.03;
    };
    void set_regime(const Regime& regime) { regime_ = regime; }
    [[nodiscard]] const Regime& regime() const noexcept { return regime_; }

    struct Pick {
        bool lookup = false;
        int t       = 1; // window size (1 + drafts)
    };

    [[nodiscard]] Pick choose(int t_mtp, int lookup_k, int match) const;
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    [[nodiscard]] int window(const float* chance, int n) const;
    // The window of a row verified by rejection sampling (see the top of this file): window()'s
    // choice made one draft at a time. Draft j is verified iff the best window that verifies it
    // beats the best that does not, the drafts after j forecast at the rate of draft j's own
    // confidence (a window is never shortened once draft j is in), reading chance[0..j] only. The
    // chance[i] must not depend on draft i's value: its draw-independent confidence.
    [[nodiscard]] int window_causal(const float* chance, int n) const;
    [[nodiscard]] bool may_verify(const float* chance, int j, int n) const;
    [[nodiscard]] Pick choose_window(const float* chance, int n, int lookup_k, int match) const;
    void observe_window(const float* chance, int t, int accepted, double round_ms);
    void observe_chances(const float* chance, int t, int accepted);
    void observe_cost(int t, double round_ms);

    [[nodiscard]] bool draft_next();
    void observe_round(bool verified, bool drafted, int t, int tokens, double round_ms);
    [[nodiscard]] double drafting_rate() const { return d_ms_ > 0 ? d_tok_ / d_ms_ : 0.0; }
    [[nodiscard]] double plain_rate() const { return p_ms_ > 0 ? 1.0 / p_ms_ : 0.0; }

    [[nodiscard]] double lookup_rate(int match) const;
    [[nodiscard]] double chance_rate(float chance) const;
    [[nodiscard]] double cost_ms(int t) const;

    // E(t): the committed tokens a round verifying t (anchor and t - 1 drafts) is expected to
    // take, from the drafts' confidences.
    [[nodiscard]] double expected_tokens(const float* chance, int t) const;
    // The drafts left of a block whose earlier drafts the target has since committed itself
    // need no drafter run: their confidences are what the drafter said of them given those
    // earlier drafts. Whether a round verifying them (n of them, `chance` their confidences)
    // beats asking the drafter again, and at which width. A round that does not run the drafter
    // costs cost_ms(t) less its `drafter_ms` (every measured width includes one); it must beat
    // plain stepping and what a round that does draft takes (drafting_rate).
    struct Carry {
        bool use       = false;
        int t          = 1;
        double rate    = 0.0; // tokens a ms of the carried round
        double against = 0.0; // tokens a ms of the better of plain stepping and a drafted round
    };
    [[nodiscard]] Carry carry_window(const float* chance, int n, double drafter_ms) const;
    // carry_window() for a row verified by rejection sampling: the same prices, the width chosen
    // draft by draft as window_causal() does, whether to carry at all from the first leftover
    // draft's confidence alone. Carry::rate is the chosen window's rate, E over the carried cost.
    [[nodiscard]] Carry carry_window_causal(const float* chance, int n, double drafter_ms) const;

    // What the policy has learned, for a log line: nothing here changes a decision.
    struct Telemetry {
        int max_t       = 0;
        double scale    = 0.0;
        std::array<double, kMaxT + 1> cost{};   // cost_ms(t) as priced now
        std::array<bool, kMaxT + 1> measured{}; // t ran recently enough to price itself
        std::array<double, 9> chance_ok{}, chance_n{};
        double draft_tokens = 0.0, draft_ms = 0.0, plain_ms = 0.0; // round EMAs
        int draft_rounds = 0, plain_rounds = 0;
        bool drafting = true, probing_plain = false;
        int left = 0, pause = 0;
        long rounds = 0, regime_rounds = 0;
    };
    [[nodiscard]] Telemetry telemetry() const;

private:
    static constexpr int kChanceBins = 9;
    static int bucket(int match);
    static int chance_bin(float chance);
    [[nodiscard]] double neural_rate(int t, double expected) const;
    [[nodiscard]] double best_rate() const;
    [[nodiscard]] bool unmeasured(int t) const;
    [[nodiscard]] bool recent(int t) const;
    [[nodiscard]] double base(int t) const;
    [[nodiscard]] double base_from(int t, bool lately) const;
    [[nodiscard]] double mtp_tokens(int t) const;
    [[nodiscard]] Pick lookup_over(int t, double rate, int lookup_k, int match) const;
    [[nodiscard]] double drafter_tokens(const float* chance, int t) const;
    template <class Rate>
    [[nodiscard]] int causal_width(const float* chance, int most, double baseline, bool probe,
                                   const Rate& rate) const;

    int max_t_;
    double margin_;
    bool timed_;
    bool stabilize_width_;
    std::array<double, kMaxT + 1> shape_{};
    double scale_ = 0.0;
    std::array<double, kMaxT + 1> base_{}, base_n_{};
    std::array<long, kMaxT + 1> seen_{};
    long round_ = 0;
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};
    std::array<double, kBuckets> ok_{}, bad_{};
    std::array<double, kChanceBins> c_ok_{}, c_n_{};
    double d_tok_ = 0.0, d_ms_ = 0.0, p_ms_ = 0.0;
    int d_n_ = 0, p_n_ = 0;
    long p_at_         = -1;
    long regime_round_ = 0;
    bool drafting_ = true, probing_plain_ = false;
    int left_  = 0;
    int pause_ = 0;
    Regime regime_{};
};

} // namespace ninfer::runtime
