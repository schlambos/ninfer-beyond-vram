#pragma once

// The text config of InfiX-V1-preview (InfixV1ForCausalLM) as tools/convert/infix_v1.py writes it
// into the artifact. A hybrid-attention MoE model: 30 sliding-window blocks and 12 full-attention
// blocks, per-head QK RMSNorm, partial NeoX RoPE in FP32, a learned sink logit per query head,
// layer 0 dense SwiGLU, then 288 routed MXFP4 experts (13 a token, sigmoid scores with an FP32
// router bias, renormalized and scaled) beside one shared BF16 expert, clamped SwiGLU at 16.

#include "artifact/schema.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::infix_v1 {

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0.0F;

    // Full-attention blocks.
    std::uint32_t num_attention_heads     = 0;
    std::uint32_t num_key_value_heads     = 0;
    std::uint32_t head_dim                = 0;
    std::uint32_t v_head_dim              = 0;
    float rope_theta                      = 0.0F;
    std::uint32_t rotary_dim              = 0;

    // Sliding-window blocks.
    std::uint32_t swa_num_attention_heads = 0;
    std::uint32_t swa_num_key_value_heads = 0;
    std::uint32_t swa_head_dim            = 0;
    std::uint32_t swa_v_head_dim          = 0;
    float swa_rope_theta                  = 0.0F;
    std::uint32_t swa_rotary_dim          = 0;
    std::uint32_t sliding_window          = 0;

    // Per block: true for full attention, false for sliding_attention.
    std::vector<bool> full_attention;

    // Dense + MoE.
    std::uint32_t dense_layers             = 0;
    std::uint32_t intermediate_size        = 0;
    std::uint32_t num_experts              = 0;
    std::uint32_t top_k_experts            = 0;
    std::uint32_t moe_intermediate_size    = 0;
    std::uint32_t shared_intermediate_size = 0;
    float routed_scaling_factor            = 1.0F;
    float swiglu_limit                     = 0.0F;
    float swiglu_limit_shared              = 0.0F;

    [[nodiscard]] bool sliding(std::uint32_t layer) const noexcept {
        return !full_attention.at(layer);
    }
    [[nodiscard]] bool moe(std::uint32_t layer) const noexcept { return layer >= dense_layers; }
    [[nodiscard]] std::uint32_t moe_layers() const noexcept {
        return num_hidden_layers - dense_layers;
    }
    [[nodiscard]] std::uint32_t layer_heads(std::uint32_t layer) const noexcept {
        return sliding(layer) ? swa_num_attention_heads : num_attention_heads;
    }
    [[nodiscard]] std::uint32_t layer_kv_heads(std::uint32_t layer) const noexcept {
        return sliding(layer) ? swa_num_key_value_heads : num_key_value_heads;
    }
    [[nodiscard]] std::uint32_t layer_qk_dim(std::uint32_t layer) const noexcept {
        return sliding(layer) ? swa_head_dim : head_dim;
    }
    [[nodiscard]] std::uint32_t layer_v_dim(std::uint32_t layer) const noexcept {
        return sliding(layer) ? swa_v_head_dim : v_head_dim;
    }
    [[nodiscard]] std::uint32_t layer_rotary_dim(std::uint32_t layer) const noexcept {
        return sliding(layer) ? swa_rotary_dim : rotary_dim;
    }
    [[nodiscard]] float layer_rope_theta(std::uint32_t layer) const noexcept {
        return sliding(layer) ? swa_rope_theta : rope_theta;
    }
};

// Throws artifact::ArtifactError naming the field that is missing or outside the implemented
// geometry.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

} // namespace ninfer::models::infix_v1
