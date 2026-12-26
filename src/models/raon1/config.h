#pragma once

// KRAFTON Raon-1 Mini (Raon1MiniForCausalLM): 25-layer hybrid RDA (18) + NoPE Gated MLA (7) MoE
// transformer with 4-stream Helmert mHC, SiTU-GLU (4/25), 128 routed experts (top-6) + 1 shared
// expert, 5-layer hidden-state reasoning-effort steering, and optional official Q8_0 DFlash2.

#include "artifact/schema.h"
#include "models/dflash2/config.h"
#include "ninfer/request.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::raon1 {

struct TextConfig {
    std::uint32_t hidden_size             = 0; // 2560
    std::uint32_t num_hidden_layers       = 0; // 25
    std::uint32_t num_attention_heads     = 0; // 40
    std::uint32_t head_dim                = 0; // 128
    std::uint32_t vocab_size              = 0; // 259840
    std::uint32_t max_position_embeddings = 0; // 262144
    std::uint32_t intermediate_size       = 0; // 12032 (layer 0 dense)
    std::uint32_t dense_layers            = 1; // 1
    std::uint32_t num_experts             = 0; // 128
    std::uint32_t top_k_experts           = 0; // 6
    std::uint32_t moe_intermediate        = 0; // 1088
    std::uint32_t num_shared_experts      = 1; // 1

    // MLA (NoPE, gated)
    std::uint32_t q_lora_rank      = 0; // 576
    std::uint32_t kv_lora_rank     = 0; // 512
    std::uint32_t qk_nope_head_dim = 0; // 128
    std::uint32_t qk_extra_head_dim = 0; // 64
    std::uint32_t v_head_dim       = 0; // 128

    // RDA (Raon Delta Attention)
    std::uint32_t rda_num_heads        = 0; // 40
    std::uint32_t rda_head_dim         = 0; // 128
    std::uint32_t rda_conv_kernel      = 4; // 4
    std::uint32_t rda_time_step_rank   = 0; // 128
    float rda_gate_lower_bound         = -5.0F;

    // 4-stream Helmert mHC
    std::uint32_t mhc_streams = 4;
    float mhc_eps             = 1e-5F;
    float mhc_magnitude       = 2.0F;

    // Norms, activation, routing
    float rms_norm_eps          = 1e-5F;
    float mla_latent_norm_eps   = 1e-6F;
    float situ_beta             = 4.0F;
    float situ_linear_beta      = 25.0F;
    float routed_scaling_factor = 1.0F;

    // Per-layer classification: true = MLA, false = RDA
    std::vector<bool> is_mla;

    // Reasoning-effort hidden-state steering
    std::vector<std::uint32_t> effort_layers; // {12, 14, 16, 18, 20}
    std::string effort_default = "high";
    std::unordered_map<std::string, float> effort_alpha;
    float no_thinking_alpha = 0.1F;

    [[nodiscard]] bool is_dense(std::uint32_t layer) const noexcept { return layer < dense_layers; }
    [[nodiscard]] std::uint32_t moe_layer_count() const noexcept {
        return num_hidden_layers > dense_layers ? num_hidden_layers - dense_layers : 0;
    }
    [[nodiscard]] std::uint32_t rda_dim() const noexcept { return rda_num_heads * rda_head_dim; }
    [[nodiscard]] std::uint32_t qk_head_dim() const noexcept {
        return qk_nope_head_dim + qk_extra_head_dim;
    }
    [[nodiscard]] std::uint32_t mla_kv_width() const noexcept {
        return kv_lora_rank + qk_extra_head_dim;
    }
    [[nodiscard]] std::uint32_t shared_intermediate() const noexcept {
        return moe_intermediate * num_shared_experts;
    }
    [[nodiscard]] std::uint32_t mhc_out_width() const noexcept {
        return 2 * mhc_streams + (mhc_streams - 1) * (mhc_streams - 1);
    }
    [[nodiscard]] bool has_effort_steer(std::uint32_t layer) const noexcept {
        for (std::uint32_t l : effort_layers) {
            if (l == layer) { return true; }
        }
        return false;
    }
    [[nodiscard]] std::uint32_t mla_layer_count() const noexcept {
        std::uint32_t c = 0;
        for (bool m : is_mla) { c += m ? 1U : 0U; }
        return c;
    }
    [[nodiscard]] std::uint32_t rda_layer_count() const noexcept {
        return num_hidden_layers - mla_layer_count();
    }
    // Resolve steering alpha for a request's thinking mode and reasoning effort.
    [[nodiscard]] float resolve_effort_alpha(std::optional<ReasoningEffort> effort,
                                             bool enable_thinking) const noexcept;
};

[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);
[[nodiscard]] dflash2::Config parse_dflash2_config(const artifact::Json& value,
                                                   const TextConfig& text);

} // namespace ninfer::models::raon1
