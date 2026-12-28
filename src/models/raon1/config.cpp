#include "models/raon1/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::raon1 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t require_u32(const Json& obj, const char* name) {
    if (!obj.contains(name)) {
        throw ArtifactError(std::string("Raon-1 config: missing ") + name);
    }
    const auto v = artifact::require_u64(obj.at(name), name, true);
    if (v > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string("Raon-1 config: ") + name + " exceeds u32");
    }
    return static_cast<std::uint32_t>(v);
}

float require_f32(const Json& obj, const char* name, float fallback, bool allow_neg = false) {
    if (!obj.contains(name)) { return fallback; }
    if (!obj.at(name).is_number()) {
        throw ArtifactError(std::string("Raon-1 config: ") + name + " must be numeric");
    }
    const float v = obj.at(name).get<float>();
    if (!std::isfinite(v) || (!allow_neg && v < 0.0F)) {
        throw ArtifactError(std::string("Raon-1 config: ") + name + " out of range");
    }
    return v;
}

void require(bool cond, const std::string& msg) {
    if (!cond) { throw ArtifactError("Raon-1 config: " + msg); }
}

} // namespace

float TextConfig::resolve_effort_alpha(std::optional<ReasoningEffort> effort,
                                       bool enable_thinking) const noexcept {
    const auto lookup = [&](const std::string& key, float fallback) -> float {
        const auto it = effort_alpha.find(key);
        return it != effort_alpha.end() ? it->second : fallback;
    };
    const auto none_alpha = [&]() -> float {
        const float a = lookup("none", 0.0F);
        return a > 0.0F ? a : no_thinking_alpha;
    };
    if (!enable_thinking) { return none_alpha(); }
    if (!effort) { return lookup(effort_default, 0.05F); }
    switch (*effort) {
    case ReasoningEffort::None:    return none_alpha();
    case ReasoningEffort::Minimal: return lookup("low", 0.3F);
    case ReasoningEffort::Low:     return lookup("low", 0.3F);
    case ReasoningEffort::Medium:  return lookup("medium", 0.1F);
    case ReasoningEffort::High:    return lookup("high", 0.05F);
    case ReasoningEffort::XHigh:   return lookup("xhigh", 0.02F);
    case ReasoningEffort::Max:     return lookup("max", 0.0F);
    }
    return lookup(effort_default, 0.05F);
}

TextConfig parse_text_config(const artifact::Json& value) {
    require(value.is_object(), "expected object");
    TextConfig out;
    out.hidden_size             = require_u32(value, "hidden_size");
    out.num_hidden_layers       = require_u32(value, "num_hidden_layers");
    out.num_attention_heads     = require_u32(value, "num_attention_heads");
    out.head_dim                = require_u32(value, "head_dim");
    out.vocab_size              = require_u32(value, "vocab_size");
    out.max_position_embeddings = require_u32(value, "max_position_embeddings");
    out.intermediate_size       = require_u32(value, "intermediate_size");
    out.dense_layers            = require_u32(value, "first_k_dense_replace");
    out.num_experts             = require_u32(value, "num_experts");
    out.top_k_experts           = require_u32(value, "num_experts_per_token");
    out.moe_intermediate        = require_u32(value, "moe_intermediate_size");
    out.num_shared_experts      = require_u32(value, "num_shared_experts");
    out.q_lora_rank             = require_u32(value, "q_lora_rank");
    out.kv_lora_rank            = require_u32(value, "kv_lora_rank");
    out.qk_nope_head_dim        = require_u32(value, "qk_nope_head_dim");
    out.qk_extra_head_dim       = require_u32(value, "qk_rope_head_dim");
    out.v_head_dim              = require_u32(value, "v_head_dim");
    out.rda_num_heads           = require_u32(value, "rda_num_heads");
    out.rda_head_dim            = require_u32(value, "rda_head_dim");
    out.rda_conv_kernel         = require_u32(value, "rda_conv_kernel");
    out.rda_time_step_rank      = require_u32(value, "rda_time_step_rank");
    out.mhc_streams             = require_u32(value, "raon_mhc_streams");

    out.rms_norm_eps          = require_f32(value, "rms_norm_eps", 1e-5F);
    out.mla_latent_norm_eps   = require_f32(value, "mla_latent_norm_eps", 1e-6F);
    out.mhc_eps               = require_f32(value, "mhc_eps", 1e-5F);
    out.mhc_magnitude         = require_f32(value, "mhc_magnitude", 2.0F);
    out.situ_beta             = require_f32(value, "situ_beta", 4.0F);
    out.situ_linear_beta      = require_f32(value, "situ_linear_beta", 25.0F);
    out.routed_scaling_factor = require_f32(value, "routed_scaling_factor", 1.0F);
    out.rda_gate_lower_bound  = require_f32(value, "rda_gate_lower_bound", -5.0F, true);

    require(out.mhc_streams == 4, "raon_mhc_streams must be 4");
    require(out.rda_head_dim == 128 && out.rda_conv_kernel == 4,
            "RDA requires head_dim=128 and conv_kernel=4");
    require(out.hidden_size % 32 == 0 && out.moe_intermediate % 32 == 0,
            "hidden_size and moe_intermediate must be multiples of 32");
    require(out.top_k_experts >= 1 && out.top_k_experts <= out.num_experts,
            "invalid top_k_experts");

    require(value.contains("layer_types") && value.at("layer_types").is_array() &&
                value.at("layer_types").size() == out.num_hidden_layers,
            "layer_types must have num_hidden_layers entries");
    out.is_mla.reserve(out.num_hidden_layers);
    for (const auto& entry : value.at("layer_types")) {
        require(entry.is_string(), "layer_types entry must be string");
        const std::string t = entry.get<std::string>();
        require(t == "mla" || t == "rda", "layer_types entry must be mla or rda");
        out.is_mla.push_back(t == "mla");
    }

    if (value.contains("effort_layers") && value.at("effort_layers").is_array()) {
        for (const auto& l : value.at("effort_layers")) {
            const auto idx = artifact::require_u64(l, "effort_layers", false);
            require(idx >= out.dense_layers && idx < out.num_hidden_layers,
                    "effort_layers entry must be a MoE layer");
            out.effort_layers.push_back(static_cast<std::uint32_t>(idx));
        }
    }
    if (value.contains("effort_default") && value.at("effort_default").is_string()) {
        out.effort_default = value.at("effort_default").get<std::string>();
    }
    if (value.contains("effort_alpha") && value.at("effort_alpha").is_object()) {
        for (auto it = value.at("effort_alpha").begin(); it != value.at("effort_alpha").end(); ++it) {
            require(it.value().is_number(), "effort_alpha value must be numeric");
            out.effort_alpha[it.key()] = it.value().get<float>();
        }
    }
    out.no_thinking_alpha = require_f32(value, "no_thinking_alpha", 0.1F);
    return out;
}

dflash2::Config parse_dflash2_config(const artifact::Json& value, const TextConfig& text) {
    dflash2::Config fc = dflash2::parse_config(value);
    dflash2::check_target(fc, text.hidden_size, text.vocab_size, text.num_hidden_layers, "Raon-1");
    if (fc.target_streams_per_layer != text.mhc_streams) {
        throw ArtifactError("Raon-1 DFlash2 config: target_streams_per_layer must match mhc_streams");
    }
    return fc;
}

} // namespace ninfer::models::raon1
