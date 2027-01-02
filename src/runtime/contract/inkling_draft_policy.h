#pragma once

// Depth-aware DSpark / DFlash2 drafter policy for Inkling 2.
//
// Ported and adapted from:
//   - bpx03/QEngine (@f5d940ad8, MIT, Copyright (c) 2026 Krzysztof Jagus):
//     src/models/inkling/drafter_policy.inc:5-25 and src/models/inkling/capi_hooks.cuh:186-278
//     (e_tp / e_tv[k] / e_rn / e_rt timing EMAs with 2x spike cap, POL_M=0.90 margin,
//      joint-probability tail cap, depth-aware plain fallback with exponential backoff).
//   - jesdga95/basalt (@b67d291c2, MIT, Copyright (c) 2026 Jesus Gulfo):
//     src/spec/draft_policy.cpp (via ninfer::runtime::DraftPolicy: 9-bin empirical confidence
//     calibration chance_rate(p) and off-card MoE verify cost shape prior).
//
// Lossless: only selects how many drafted tokens (0..max_drafts) to verify or when to run a plain
// 1-row decode step; target verification preserves exact greedy and coupled-sampled outputs.

#include "runtime/contract/draft_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace ninfer::runtime {

class InklingDraftPolicy final {
public:
    static constexpr int kMaxRows    = 8;
    static constexpr double kPolM    = 0.90; // QEngine drafter_policy.inc:24
    static constexpr int kDepthShift = 14;   // 16,384-token depth bucket

    InklingDraftPolicy(int max_drafts, double off_card_share)
        : max_rows_(std::clamp(max_drafts + 1, 1, kMaxRows)),
          policy_(max_rows_, 0.03, /*timed=*/true, off_card_share, /*stabilize_width=*/true) {}

    // Called at the start of each lone Inkling 2 decoding step before running the drafter.
    // Returns true if this step should skip the drafter and run a plain 1-row decode step.
    bool should_run_plain(std::uint64_t request_id, std::uint32_t position) {
        const int bucket = static_cast<int>(position >> kDepthShift);
        if (bucket != depth_bucket_) {
            // Context depth moved to a new 16K band: re-measure plain/verify costs at this depth
            // while keeping DraftPolicy's calibrated confidence bins.
            depth_bucket_ = bucket;
            e_tp_         = 0.0;
            e_tv_.fill(0.0);
            e_rn_       = 0.0;
            e_rt_       = 0.0;
            plain_left_ = 0;
            since_tp_   = 0;
            n_ds_       = 0;
            plain_run_  = 32;
        }
        if (request_id != last_request_id_) {
            last_request_id_ = request_id;
            // New request: do not carry a previous request's plain-fallback backoff into it.
            plain_left_ = 0;
            plain_run_  = 32;
            n_ds_       = 0;
            e_rn_       = 0.0;
            e_rt_       = 0.0;
        }
        if (e_tp_ <= 0.0 || plain_left_ > 0 || since_tp_ >= 256) {
            if (plain_left_ > 0) { --plain_left_; }
            since_tp_ = 0;
            ++plain_steps_;
            return true;
        }
        return false;
    }

    // Chooses how many of the `n` drafted tokens (0..n) to verify given their stated probabilities
    // `conf[0..n-1]`, maximizing expected committed tokens per millisecond vs plain stepping.
    // Returns 0 when a plain 1-row decode step beats every verification width.
    [[nodiscard]] int choose_drafts(const float* conf, int n, float draft_floor) const {
        if (conf == nullptr || n <= 0) { return 0; }
        const int max_k = std::min(n + 1, max_rows_);
        std::array<double, kMaxRows + 1> expected{};
        expected[1]      = 1.0;
        double joint_raw = 1.0;
        double joint_cal = 1.0;
        int limit        = 1;
        for (int k = 2; k <= max_k; ++k) {
            const float p = conf[k - 2];
            if (!std::isfinite(p) || p < 0.0F) { break; }
            joint_raw *= static_cast<double>(std::clamp(p, 0.0F, 1.0F));
            // Joint-probability floor: prune hopeless tails while letting E[k]/cost(k) govern
            // productive prefixes.
            if (draft_floor > 0.0F && joint_raw < 0.25 * static_cast<double>(draft_floor)) {
                break;
            }
            joint_cal *= policy_.chance_rate(p);
            expected[k] = expected[k - 1] + joint_cal;
            limit       = k;
        }
        if (limit <= 1) { return 0; }

        const double plain_ms = e_tp_ > 0.0 ? e_tp_ : policy_.cost_ms(1);
        const double baseline = plain_ms > 0.0 ? (kPolM / plain_ms) : 0.0;
        int best_k            = 1;
        double best_rate      = baseline;
        for (int k = 2; k <= limit; ++k) {
            const double vms = verify_ms(k);
            if (vms <= 0.0) { continue; }
            const double rate = expected[k] / vms;
            if (rate > best_rate) {
                best_rate = rate;
                best_k    = k;
            }
        }
        return best_k - 1;
    }

    void observe_plain(double plain_ms) {
        if (!(plain_ms > 0.0)) { return; }
        ema(e_tp_, plain_ms, 0.2, /*cap=*/true);
        policy_.observe_cost(1, plain_ms);
    }

    void observe_verify(const float* conf, int drafts_verified, int accepted, double verify_ms_val,
                        double draft_ms_val) {
        const int k = std::clamp(drafts_verified + 1, 1, max_rows_);
        if (conf != nullptr && k >= 2) {
            policy_.observe_chances(conf, k, accepted);
        }
        if (verify_ms_val > 0.0) {
            ema(e_tv_[k], verify_ms_val, 0.2, /*cap=*/true);
            policy_.observe_cost(k, verify_ms_val);
        }
        if (verify_ms_val > 0.0 && draft_ms_val >= 0.0) {
            ema(e_rn_, static_cast<double>(accepted + 1), 0.1, /*cap=*/false);
            ema(e_rt_, verify_ms_val + draft_ms_val, 0.1, /*cap=*/true);
            ++since_tp_;
            if (++n_ds_ >= 16 && e_tp_ > 0.0 && e_rt_ > 0.0 && e_rn_ > 0.0) {
                if (e_rn_ / e_rt_ < kPolM / e_tp_) {
                    // Drafting loses clearly over >=16 rounds at this depth: pause into plain
                    // decoding with exponential backoff, then re-probe.
                    plain_left_ = plain_run_;
                    plain_run_  = std::min(2 * plain_run_, 256);
                    n_ds_       = 0;
                    e_rn_       = 0.0;
                    e_rt_       = 0.0;
                } else {
                    plain_run_ = 32;
                }
            }
        }
    }

    [[nodiscard]] double plain_ms() const noexcept { return e_tp_; }
    [[nodiscard]] std::uint64_t plain_steps() const noexcept { return plain_steps_; }

private:
    static void ema(double& e, double x, double alpha, bool cap) noexcept {
        if (e <= 0.0) {
            e = x;
        } else {
            e = (1.0 - alpha) * e + alpha * (cap ? std::min(x, 2.0 * e) : x);
        }
    }

    [[nodiscard]] double verify_ms(int k) const {
        if (k >= 1 && k <= kMaxRows && e_tv_[k] > 0.0) { return e_tv_[k]; }
        if (e_tp_ > 0.0) {
            const double c1 = policy_.cost_ms(1);
            if (c1 > 0.0) { return e_tp_ * (policy_.cost_ms(k) / c1); }
        }
        return policy_.cost_ms(k);
    }

    int max_rows_ = 1;
    DraftPolicy policy_;
    double e_tp_ = 0.0;
    std::array<double, kMaxRows + 1> e_tv_{};
    double e_rn_                  = 0.0;
    double e_rt_                  = 0.0;
    int plain_left_               = 0;
    int since_tp_                 = 0;
    int n_ds_                     = 0;
    int plain_run_                = 32;
    int depth_bucket_             = -1;
    std::uint64_t last_request_id_ = UINT64_MAX;
    std::uint64_t plain_steps_    = 0;
};

} // namespace ninfer::runtime
