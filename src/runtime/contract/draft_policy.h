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
// Output distribution is unchanged for every t* in 1..max_t.

#include <array>

namespace ninfer::runtime {

class DraftPolicy {
public:
    static constexpr int kMaxT    = 32;
    static constexpr int kBuckets = 4;

    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true,
                         double off_card_share = 1.0, bool stabilize_width = false);

    struct Pick {
        bool lookup = false;
        int t       = 1; // window size (1 + drafts)
    };

    [[nodiscard]] Pick choose(int t_mtp, int lookup_k, int match) const;
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    [[nodiscard]] int window(const float* chance, int n) const;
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
};

} // namespace ninfer::runtime
