#pragma once

// The text config of XingChen-AGI Xing4.1-Flash (Xing4_1FlashForCausalLM) as written into a v4
// .ninfer artifact (ordinary generation backbone layers 0..44; optional Layer 45 MTP deferred).
//
// Architecture (adapted from ninfer models/hy4_flash/config.h and models/deepseek_v41/config.h):
// - Standard single-stream pre-norm Transformer (H=4096, 45 layers, vocab=131072).
// - Absorbed MLA on all 45 layers (128 heads, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64,
//   v=128, YaRN factor=32, orig=32768, theta=100000, mscale=1.0, mscale_all_dim=1.0; no sinks,
//   no MLA output gate, no sliding window).
// - Dual RoPE: trailing interleaved pairs on MLA Q/K vs leading half-split (NeoX) pairs on DSA
//   indexer Q/K.
// - 1:1 token-level DSA Lightning Indexer (64 heads x 128 dim, top-2048, LayerNorm on k_norm) on
//   12 "full" layers (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41) with IndexShare: the remaining
//   33 "shared" layers reuse ONLY the selected token indices from the preceding full layer, while
//   retaining their own per-layer MLA KV caches and attention projections.
// - Dense unclamped SwiGLU on layers 0..2 (I=18432); fine-grained MoE on layers 3..44 (256 routed
//   experts, top-8, I=2048, 1 shared expert I=2048, FP32 sigmoid + e_score_correction_bias routing,
//   renormalized unbiased weights * 2.5, unclamped SwiGLU, no latent expert projections).

#include "artifact/schema.h"
#include "core/qtype.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace ninfer::models::xing4_1_flash {

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t intermediate_size       = 0;
    float rms_norm_eps                    = 1e-5F;
    float lora_norm_eps                   = 1e-6F;
    float indexer_norm_eps                = 1e-6F;

    // Absorbed MLA + YaRN.
    std::uint32_t num_attention_heads             = 0;
    std::uint32_t q_lora_rank                     = 0;
    std::uint32_t kv_lora_rank                    = 0;
    std::uint32_t qk_nope_head_dim                = 0;
    std::uint32_t qk_rope_head_dim                = 0;
    std::uint32_t v_head_dim                      = 0;
    float rope_theta                              = 100000.0F;
    float rope_factor                             = 1.0F;
    std::uint32_t rope_original_max_position      = 0;
    float rope_beta_fast                          = 32.0F;
    float rope_beta_slow                          = 1.0F;
    float rope_mscale                             = 1.0F;
    float rope_mscale_all_dim                     = 1.0F;

    // 1:1 Token-level DSA Lightning Indexer + IndexShare.
    std::uint32_t index_heads = 0;
    std::uint32_t index_dim   = 0;
    std::uint32_t index_topk  = 0;
    std::vector<bool> full_indexer;            // [num_hidden_layers] true for "full", false for "shared"
    std::vector<std::uint32_t> index_source;   // [num_hidden_layers] source full layer index
    std::vector<int> full_indexer_slot;        // [num_hidden_layers] 0..full_count-1 or -1

    // Dense + MoE.
    std::uint32_t dense_layers          = 3;
    std::uint32_t num_experts           = 0;
    std::uint32_t top_k_experts         = 0;
    std::uint32_t moe_intermediate      = 0;
    std::uint32_t shared_experts        = 1;
    float routed_scaling_factor         = 2.5F;
    bool norm_topk_prob                 = true;

    [[nodiscard]] std::uint32_t qk_head_dim() const noexcept {
        return qk_nope_head_dim + qk_rope_head_dim;
    }
    [[nodiscard]] std::uint32_t kv_latent_dim() const noexcept {
        return kv_lora_rank + qk_rope_head_dim;
    }
    [[nodiscard]] std::uint32_t shared_intermediate() const noexcept {
        return moe_intermediate * shared_experts;
    }
    [[nodiscard]] bool is_dense(std::uint32_t layer) const noexcept {
        return layer < dense_layers;
    }
    [[nodiscard]] std::uint32_t moe_layer_count() const noexcept {
        return num_hidden_layers > dense_layers ? num_hidden_layers - dense_layers : 0;
    }
    [[nodiscard]] bool is_full_indexer(std::uint32_t layer) const noexcept {
        return full_indexer[layer];
    }
    [[nodiscard]] std::uint32_t index_source_of(std::uint32_t layer) const noexcept {
        return index_source[layer];
    }
    [[nodiscard]] std::uint32_t full_indexer_count() const noexcept {
        std::uint32_t count = 0;
        for (const bool full : full_indexer) {
            if (full) { ++count; }
        }
        return count;
    }
    [[nodiscard]] static float yarn_mscale(float factor, float mscale) noexcept {
        if (factor <= 1.0F) { return 1.0F; }
        return 0.1F * mscale * std::log(factor) + 1.0F;
    }
    [[nodiscard]] float attention_scale() const noexcept {
        float scale = 1.0F / std::sqrt(float(qk_head_dim()));
        if (rope_original_max_position > 0 && rope_factor > 1.0F && rope_mscale_all_dim > 0.0F) {
            const float m = yarn_mscale(rope_factor, rope_mscale_all_dim);
            scale *= m * m;
        }
        return scale;
    }
    [[nodiscard]] float rope_cos_sin_scale() const noexcept {
        if (rope_original_max_position == 0 || rope_factor <= 1.0F) { return 1.0F; }
        if (rope_mscale > 0.0F && rope_mscale_all_dim > 0.0F) {
            return yarn_mscale(rope_factor, rope_mscale) /
                   yarn_mscale(rope_factor, rope_mscale_all_dim);
        }
        return yarn_mscale(rope_factor, rope_mscale);
    }
};

[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

} // namespace ninfer::models::xing4_1_flash
