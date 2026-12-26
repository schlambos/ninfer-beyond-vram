#pragma once

// Native CUDA DFly2.1 speculative block drafter for Tencent Hy4-Flash.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/dfly21.{h,cpp},
// dfly21-adaptive.h, MIT / llama.cpp-derived) into NInfer native CUDA kernels
// and ops::gguf::vector_product with zero persistent draft KV cache and zero
// CPU-GPU index gather round-trips.

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "models/hy4_flash/bf16e4_head.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::hy4_flash {

struct Dfly21Hparams {
    std::uint32_t n_embd             = 3072;
    std::uint32_t n_layer            = 5;
    std::uint32_t n_ff               = 9216;
    std::uint32_t n_head             = 32;
    std::uint32_t n_head_kv          = 1;
    std::uint32_t q_lora_rank        = 1024;
    std::uint32_t kv_lora_rank       = 512;
    std::uint32_t qk_head_dim        = 256; // qk_nope + qk_rope
    std::uint32_t v_head_dim         = 256;
    std::uint32_t rope_dim           = 64;
    std::uint32_t vocab_size         = 120832;
    float rms_norm_eps               = 1e-5F;

    std::uint32_t block_size         = 8;
    std::int32_t mask_token_id       = 120009;
    std::vector<std::int32_t> target_kv_layers;
    std::vector<std::int32_t> target_index_layers;
    std::uint32_t target_index_topk  = 2048;
    std::string mtp_fusion           = "fuse012";
    bool sample_from_anchor          = true;
    bool attn_post_proj_norm         = true;
    bool attn_causal                 = true;
    bool gated_mla                   = true;
    bool learnable_sink              = true;
    bool enable_logit_correction     = true;
    std::uint32_t lc_rank            = 128;
    std::uint32_t lc_intermediate    = 3072;
    std::uint32_t lc_num_slots       = 7;
    bool enable_confidence_head      = true;
    bool confidence_head_with_lc     = true;
};

// Adaptive verify-length policy ported from chonk.cpp dfly21-adaptive.h (MIT).
struct Dfly21AdaptiveConfig {
    bool enabled       = false; // NINFER_DFLY_ADAPTIVE
    float alpha_miss   = 0.45F; // NINFER_DFLY_ALPHA_MISS
    float beta         = 0.72F; // NINFER_DFLY_BETA
    int k_min          = 1;     // NINFER_DFLY_K_MIN
    float cum_conf_min = 0.0F;  // NINFER_DFLY_CUM_CONF_MIN
    float conf_thresh  = 0.0F;  // NINFER_DFLY_CONF_THRESH
};

inline Dfly21AdaptiveConfig dfly21_adaptive_config_from_env() {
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
        return std::max(lo, std::min(hi, v));
    };
    auto parse_int = [](const char* name, int def, int lo, int hi) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) { return def; }
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e) { return def; }
        return int(std::max<long>(lo, std::min<long>(hi, v)));
    };
    Dfly21AdaptiveConfig cfg;
    cfg.enabled      = parse_bool("NINFER_DFLY_ADAPTIVE", false);
    cfg.alpha_miss   = parse_float("NINFER_DFLY_ALPHA_MISS", 0.45F, 0.0F, 100.0F);
    cfg.beta         = parse_float("NINFER_DFLY_BETA", 0.72F, 0.01F, 4.0F);
    cfg.k_min        = parse_int("NINFER_DFLY_K_MIN", 1, 0, 7);
    cfg.cum_conf_min = parse_float("NINFER_DFLY_CUM_CONF_MIN", 0.0F, 0.0F, 1.0F);
    cfg.conf_thresh  = parse_float("NINFER_DFLY_CONF_THRESH", 0.0F, 0.0F, 1.0F);
    return cfg;
}

struct Dfly21VramHitTracker {
    std::uint64_t prev_hits       = 0;
    std::uint64_t prev_misses     = 0;
    std::uint64_t prev_ram_miss   = 0;
    std::uint64_t prev_file_miss  = 0;
    float ema_hit                 = 1.0F;
    bool initialized              = false;

    float update(std::uint64_t hits, std::uint64_t misses, bool valid) noexcept {
        if (!valid) {
            ema_hit     = 1.0F;
            initialized = false;
            return 1.0F;
        }
        const std::uint64_t dh = hits >= prev_hits ? (hits - prev_hits) : hits;
        const std::uint64_t dm = misses >= prev_misses ? (misses - prev_misses) : misses;
        prev_hits              = hits;
        prev_misses            = misses;
        const std::uint64_t dt = dh + dm;
        if (dt > 0) {
            const float cur = float(double(dh) / double(dt));
            ema_hit         = initialized ? (0.35F * cur + 0.65F * ema_hit) : cur;
            initialized     = true;
        } else if (!initialized) {
            return 1.0F;
        }
        return std::max(0.0F, std::min(1.0F, ema_hit));
    }

    // Cost-weighted effective hit rate accounting for RAM hits (~0.25x NVMe cost) vs cold NVMe misses (1.0x).
    float update_tiered(std::uint64_t hits, std::uint64_t ram_miss, std::uint64_t file_miss,
                        float ram_weight, bool valid) noexcept {
        if (!valid) {
            ema_hit     = 1.0F;
            initialized = false;
            return 1.0F;
        }
        const std::uint64_t dh = hits >= prev_hits ? (hits - prev_hits) : hits;
        const std::uint64_t dr = ram_miss >= prev_ram_miss ? (ram_miss - prev_ram_miss) : ram_miss;
        const std::uint64_t df = file_miss >= prev_file_miss ? (file_miss - prev_file_miss) : file_miss;
        prev_hits      = hits;
        prev_ram_miss  = ram_miss;
        prev_file_miss = file_miss;
        const std::uint64_t dt = dh + dr + df;
        if (dt > 0) {
            const double weighted_miss = (double(df) + double(ram_weight) * double(dr)) / double(dt);
            const float cur = float(std::max(0.0, std::min(1.0, 1.0 - weighted_miss)));
            ema_hit         = initialized ? (0.35F * cur + 0.65F * ema_hit) : cur;
            initialized     = true;
        } else if (!initialized) {
            return 1.0F;
        }
        return std::max(0.0F, std::min(1.0F, ema_hit));
    }
};

inline int dfly21_choose_verify_len(const float* conf, int n_draft,
                                    const Dfly21AdaptiveConfig& cfg,
                                    float recent_vram_hit_rate) noexcept {
    if (n_draft <= 0) { return 0; }
    int take = n_draft;
    if (cfg.conf_thresh > 0.0F && conf != nullptr) {
        take = 0;
        while (take < n_draft && conf[take] >= cfg.conf_thresh) { ++take; }
    }
    if (take <= 0) { return 0; }

    const bool use_cum = std::isfinite(cfg.cum_conf_min) && cfg.cum_conf_min > 0.0F;
    if (!cfg.enabled && !use_cum) { return take; }
    if (conf == nullptr) { return take; }

    int k_hi = take;
    if (use_cum) {
        float surv = 1.0F;
        k_hi       = 0;
        for (int j = 0; j < take; ++j) {
            const float c = std::isfinite(conf[j]) ? std::max(0.0F, std::min(1.0F, conf[j])) : 0.0F;
            surv *= c;
            if (surv < cfg.cum_conf_min) { break; }
            k_hi = j + 1;
        }
    }
    if (!cfg.enabled) { return k_hi; }

    const int k_lo = std::max(0, std::min(cfg.k_min, take));
    if (k_hi < k_lo) { return k_hi; }

    const float hit = std::isfinite(recent_vram_hit_rate)
                          ? std::max(0.0F, std::min(1.0F, recent_vram_hit_rate))
                          : 1.0F;
    const float miss_scale = cfg.alpha_miss * (1.0F - hit);

    int best_k       = k_lo;
    float best_score = -1.0F;
    float surv       = 1.0F;
    float exp_acc    = 1.0F;
    if (k_lo == 0) {
        best_k     = 0;
        best_score = 1.0F;
    }
    for (int k = 1; k <= k_hi; ++k) {
        const float c =
            std::isfinite(conf[k - 1]) ? std::max(0.0F, std::min(1.0F, conf[k - 1])) : 0.0F;
        surv *= c;
        exp_acc += surv;
        if (k < k_lo) { continue; }
        const float cost  = 1.0F + miss_scale * (std::pow(float(k + 1), cfg.beta) - 1.0F);
        const float score = exp_acc / cost;
        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }
    return best_k;
}

struct Dfly21TargetMatrix {
    bool is_bf16                  = false;
    const Bf16E4Head* bf16e4      = nullptr;
    ops::gguf::GgmlType ggml      = ops::gguf::GgmlType::Q4_K;
    const void* data              = nullptr;
    const std::uint8_t* host_data = nullptr;
    int rows                      = 0;
    int k                         = 0;
    std::int64_t row_bytes        = 0;
};

struct Dfly21DraftRequest {
    Dfly21TargetMatrix token_embedding;
    Dfly21TargetMatrix output_head;
    const float* freq_sparse = nullptr;
    std::span<const __half* const> hist_caches;
    std::span<const std::int32_t* const> vis_pos;
    std::span<const std::int32_t* const> vis_count;
    const float* d_h_prev      = nullptr;
    std::int32_t anchor_token  = 0;
    std::int32_t anchor_pos    = 0;
    std::int32_t max_draft     = 7;
    std::int32_t* out_tokens   = nullptr;
    float* out_conf            = nullptr;
    cudaStream_t stream        = nullptr;
    // Optional Basalt-Ada streaming callbacks (adapted from Basalt-Ada 7b1d1064f dfly.cpp):
    // need(conf_so_far, s): return false to stop drafting before keeping slot s;
    // on_row(j, tok): fired as draft s = j - 1 lands on host so early Engram reads overlap GPU.
    std::function<bool(const float*, int)> need;
    std::function<void(int, std::int32_t)> on_row;
};

// Online cost-aware speculative draft-length controller ported from Basalt-Ada
// (include/basalt/core/draft_cum.hpp, commit 7b1d1064f, MIT, Copyright 2026 Jesus Gulfo;
// originally adapted from NInfer models/common/speculative/controller.cpp, Apache-2.0).
// Blends per-sequence measured survival hist[j] with DFly2.1 confidence conf[j] in log-odds
// (0.35 / 0.65) and keeps draft j while it raises expected tokens/ms against a weighted
// linear fit of measured round times cost(t).
constexpr int kDflyRuleMax = 16;
struct Dfly21DraftRule {
    float on = 0.0F;
    float cost[kDflyRuleMax + 2]{};
    float hist[kDflyRuleMax]{};
};

// Hy4.1-Flash Milestone 4 joint acceptance calibration (extended from Basalt-Ada draft_cum_acc,
// 7b1d1064f MIT). Combines DFly2.1 confidence head with exact 1-pass top-1 softmax probability
// via a strictly monotone logistic fit calibrated on 239 Hy4.1-Flash rounds and validated on
// 108 held-out rounds (-11.2% log-loss, -10.8% Brier vs uncalibrated 1-feature table).
inline float dfly21_calibrate_joint(float conf, float p_top1) noexcept {
    const float cc = !std::isfinite(conf) ? 0.10F : std::max(1e-4F, std::min(1.0F - 1e-4F, conf));
    const float lc = std::log(cc / (1.0F - cc));
    float z        = 0.0F;
    if (std::isfinite(p_top1) && p_top1 > 0.0F) {
        const float pp = std::max(1e-4F, std::min(1.0F - 1e-4F, p_top1));
        const float lp = std::log(pp / (1.0F - pp));
        z              = -0.8986F + 0.5622F * lc + 0.2059F * lp;
    } else {
        z = -0.639F + 0.733F * lc;
    }
    z = std::max(-12.0F, std::min(12.0F, z));
    return 1.0F / (1.0F + std::exp(-z));
}

inline float dfly21_draft_rule_chance(float hist, float p_cal) noexcept {
    const float hc = !(hist >= 0.02F) ? 0.02F : (hist > 0.98F ? 0.98F : hist);
    const float pc = !(p_cal >= 0.01F) ? 0.01F : (p_cal > 0.99F ? 0.99F : p_cal);
    const float x = 0.20F * std::log(hc / (1.0F - hc)) + 0.80F * std::log(pc / (1.0F - pc));
    return 1.0F / (1.0F + std::exp(-x));
}

inline bool dfly21_draft_rule_keep(const float* probs, int j, const Dfly21DraftRule& r) noexcept {
    if (!(r.on > 0.5F) || j < 0 || j >= kDflyRuleMax) { return false; }
    // Marginal probability floor (upstream f936fdd / EVICT): never pay cold MoE miss bytes
    // to verify an uncertain draft token, while allowing long chains up to max_draft=7 when confident.
    const float min_p = (j == 0) ? 0.55F : (j == 1 ? 0.60F : 0.65F);
    if (!(probs[j] >= min_p)) { return false; }
    const float cur = r.cost[j + 1];
    const float nxt = r.cost[j + 2];
    if (!(cur > 0.0F && cur <= FLT_MAX && nxt > 0.0F && nxt <= FLT_MAX)) { return false; }
    float c = 1.0F, e = 1.0F;
    for (int i = 0; i < j; ++i) {
        c = c * dfly21_draft_rule_chance(r.hist[i], probs[i]);
        e = e + c;
    }
    c = c * dfly21_draft_rule_chance(r.hist[j], probs[j]);
    return c * cur >= e * (nxt - cur);
}

struct Dfly21SeqSurvival {
    float attempts[kDflyRuleMax]{};
    float accepts[kDflyRuleMax]{};
    void observe(int drafts, int accepted) noexcept {
        const float d = drafts > 0 ? 0.92F : 0.95F;
        for (int j = 0; j < kDflyRuleMax; ++j) {
            attempts[j] *= d;
            accepts[j] *= d;
        }
        const int tested = drafts < accepted + 1 ? drafts : accepted + 1;
        for (int j = 0; j < tested && j < kDflyRuleMax; ++j) {
            attempts[j] += 1.0F;
            accepts[j] += j < accepted ? 1.0F : 0.0F;
        }
    }
};

struct Dfly21DraftRuleAdapt {
    static constexpr float kPriorAlpha = 2.0F;
    static constexpr float kPriorMass  = 3.4F;
    double ms[kDflyRuleMax + 2]{};
    double n[kDflyRuleMax + 2]{};
    int warm[kDflyRuleMax + 2]{};

    void observe_ms(int t, double round_ms) noexcept {
        if (t < 0 || t > kDflyRuleMax + 1 || !std::isfinite(round_ms) || !(round_ms > 0.0)) {
            return;
        }
        if (warm[t] < 2) { ++warm[t]; return; }
        constexpr double kA = 0.10, kDecay = 0.995;
        for (int k = 0; k <= kDflyRuleMax + 1; ++k) { n[k] *= kDecay; }
        ms[t] = n[t] < 0.5 ? round_ms : (1.0 - kA) * ms[t] + kA * round_ms;
        n[t] += 1.0;
    }

    // Linear marginal round-time fit: while hot VRAM-resident experts share concavely across T,
    // cold NVMe misses are nearly disjoint per extra token so marginal miss latency scales linearly.
    [[nodiscard]] double cost(int t) const noexcept {
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (int k = 1; k <= kDflyRuleMax + 1; ++k) {
            if (n[k] < 0.5) { continue; }
            const double w = n[k] < 16.0 ? n[k] : 16.0;
            sw += w; sx += w * k; sy += w * ms[k]; sxx += w * k * k; sxy += w * k * ms[k];
        }
        constexpr double kPriorSlope = 0.35;
        constexpr double kMinSlope   = 0.22;
        if (sw <= 0.0) { return 1.0 + kPriorSlope * double(t - 1); }
        const double my = sy / sw, mx = sx / sw, vx = sxx / sw - mx * mx;
        const double prior_b = kPriorSlope * my / (1.0 + kPriorSlope * (mx - 1.0));
        const double min_b   = kMinSlope * my / (1.0 + kMinSlope * (mx - 1.0));
        const double b       = vx > 0.05 ? (sxy / sw - mx * my) / vx : prior_b;
        const double slope   = b > min_b ? b : min_b;
        const double c       = my + slope * (double(t) - mx);
        return c > 0.05 * my ? c : 0.05 * my;
    }

    void fill(const Dfly21SeqSurvival& seq, Dfly21DraftRule& r) const noexcept {
        r.on = 1.0F;
        for (int t = 1; t <= kDflyRuleMax + 1; ++t) { r.cost[t] = float(cost(t)); }
        r.cost[0] = n[0] >= 0.5 ? float(ms[0]) : r.cost[1];
        const float emp0 = (kPriorAlpha + seq.accepts[0]) / (kPriorMass + seq.attempts[0]);
        const float deeper = emp0 < kPriorAlpha / kPriorMass ? kPriorMass * emp0 : kPriorAlpha;
        for (int j = 0; j < kDflyRuleMax; ++j) {
            const float e = j == 0 ? emp0 : (deeper + seq.accepts[j]) / (kPriorMass + seq.attempts[j]);
            r.hist[j] = e < 0.02F ? 0.02F : (e > 0.98F ? 0.98F : e);
        }
    }

    // Only skip DFly2.1 upfront when even a high-confidence round (p=0.92) cannot beat plain T=1,
    // or when observed per-sequence survival is deeply collapsed. Never lock out new requests
    // before conditional confidence filtering (conf_head + p_top1) can select high-certainty runs!
    [[nodiscard]] static bool skip_drafts(const Dfly21DraftRule& r, int cap) noexcept {
        if (!(r.on > 0.5F) || !std::isfinite(r.cost[0]) || !(r.cost[0] > 0.0F)) { return false; }
        if (r.hist[0] >= 0.22F) { return false; }
        double c = 1.0, e = 1.0;
        const double one = 1.0 / double(r.cost[0]);
        for (int t = 2; t <= cap && t <= kDflyRuleMax + 1; ++t) {
            if (!std::isfinite(r.cost[t]) || !(r.cost[t] > 0.0F)) { return false; }
            const float h = !(r.hist[t - 2] >= 0.02F) ? 0.02F : (r.hist[t - 2] > 0.98F ? 0.98F : r.hist[t - 2]);
            c *= double(h);
            e += c;
            if (e / double(r.cost[t]) > one) { return false; }
        }
        return true;
    }
};

class Dfly21Drafter {
public:
    explicit Dfly21Drafter(const std::filesystem::path& gguf_path, cudaStream_t stream);
    ~Dfly21Drafter();
    Dfly21Drafter(const Dfly21Drafter&)            = delete;
    Dfly21Drafter& operator=(const Dfly21Drafter&) = delete;

    [[nodiscard]] const Dfly21Hparams& hparams() const noexcept;
    [[nodiscard]] std::uint32_t max_draft_tokens() const noexcept;
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept;

    void run_selftest(cudaStream_t stream) const;

    std::int32_t draft(const Dfly21DraftRequest& req);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::hy4_flash
