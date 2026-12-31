#include "models/xing4_1_flash/config.h"

#include <cmath>
#include <string>

namespace ninfer::models::xing4_1_flash {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t positive_u32(const Json& object, const char* key) {
    if (!object.contains(key)) {
        throw ArtifactError(std::string("Xing4.1-Flash config missing ") + key);
    }
    const std::uint64_t v = artifact::require_u64(object.at(key), key);
    if (v == 0 || v > 0xffffffffULL) {
        throw ArtifactError(std::string("Xing4.1-Flash config ") + key + " out of range");
    }
    return static_cast<std::uint32_t>(v);
}

std::uint32_t nonneg_u32(const Json& object, const char* key, std::uint32_t fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    const std::uint64_t v = artifact::require_u64(object.at(key), key);
    if (v > 0xffffffffULL) {
        throw ArtifactError(std::string("Xing4.1-Flash config ") + key + " out of range");
    }
    return static_cast<std::uint32_t>(v);
}

float positive_f32(const Json& object, const char* key) {
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw ArtifactError(std::string("Xing4.1-Flash config missing number ") + key);
    }
    const float v = object.at(key).get<float>();
    if (!std::isfinite(v) || v <= 0.0F) {
        throw ArtifactError(std::string("Xing4.1-Flash config ") + key + " must be positive");
    }
    return v;
}

float optional_positive_f32(const Json& object, const char* key, float fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    return positive_f32(object, key);
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    if (!value.is_object()) { throw ArtifactError("Xing4.1-Flash text config must be an object"); }
    if (!value.contains("architectures") || !value.at("architectures").is_array() ||
        value.at("architectures").empty() ||
        value.at("architectures")[0] != "Xing4_1FlashForCausalLM" ||
        value.value("model_type", "") != "xing4_1_flash") {
        throw ArtifactError("expected Xing4_1FlashForCausalLM / xing4_1_flash text config");
    }

    TextConfig c;
    c.hidden_size             = positive_u32(value, "hidden_size");
    c.vocab_size              = positive_u32(value, "vocab_size");
    c.num_hidden_layers       = positive_u32(value, "num_hidden_layers");
    c.max_position_embeddings = positive_u32(value, "max_position_embeddings");
    c.intermediate_size       = positive_u32(value, "intermediate_size");
    c.rms_norm_eps            = positive_f32(value, "rms_norm_eps");
    c.lora_norm_eps           = optional_positive_f32(value, "lora_norm_eps", 1e-6F);
    c.indexer_norm_eps        = optional_positive_f32(value, "indexer_norm_eps", 1e-6F);

    c.num_attention_heads = positive_u32(value, "num_attention_heads");
    c.q_lora_rank         = positive_u32(value, "q_lora_rank");
    c.kv_lora_rank        = positive_u32(value, "kv_lora_rank");
    c.qk_nope_head_dim    = positive_u32(value, "qk_nope_head_dim");
    c.qk_rope_head_dim    = positive_u32(value, "qk_rope_head_dim");
    c.v_head_dim          = positive_u32(value, "v_head_dim");
    c.rope_theta          = positive_f32(value, "rope_theta");

    if (value.contains("rope_scaling") && value.at("rope_scaling").is_object()) {
        const Json& rs         = value.at("rope_scaling");
        const std::string kind = rs.contains("type")        ? rs.at("type").get<std::string>()
                                 : rs.contains("rope_type") ? rs.at("rope_type").get<std::string>()
                                                            : std::string("default");
        if (kind == "yarn") {
            c.rope_factor = positive_f32(rs, "factor");
            c.rope_original_max_position =
                positive_u32(rs, "original_max_position_embeddings");
            c.rope_beta_fast      = optional_positive_f32(rs, "beta_fast", 32.0F);
            c.rope_beta_slow      = optional_positive_f32(rs, "beta_slow", 1.0F);
            c.rope_mscale         = optional_positive_f32(rs, "mscale", 1.0F);
            c.rope_mscale_all_dim = optional_positive_f32(rs, "mscale_all_dim", 1.0F);
        } else if (kind != "default") {
            throw ArtifactError("Xing4.1-Flash unsupported rope_scaling type: " + kind);
        }
    }

    c.index_heads = positive_u32(value, "index_n_heads");
    c.index_dim   = positive_u32(value, "index_head_dim");
    c.index_topk  = positive_u32(value, "index_topk");
    if (c.qk_rope_head_dim >= c.index_dim || (c.qk_rope_head_dim & 1U) != 0 ||
        c.kv_lora_rank % 8 != 0 || c.qk_rope_head_dim % 8 != 0 || c.index_dim % 32 != 0) {
        throw ArtifactError("Xing4.1-Flash MLA/indexer geometry is invalid");
    }

    if (!value.contains("indexer_types") || !value.at("indexer_types").is_array() ||
        value.at("indexer_types").size() != c.num_hidden_layers) {
        throw ArtifactError("Xing4.1-Flash config missing or mismatched indexer_types");
    }
    const Json& types = value.at("indexer_types");
    c.full_indexer.resize(c.num_hidden_layers, false);
    c.index_source.resize(c.num_hidden_layers, 0);
    c.full_indexer_slot.resize(c.num_hidden_layers, -1);
    int full_count    = 0;
    int last_full_idx = -1;
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        if (!types[i].is_string()) {
            throw ArtifactError("Xing4.1-Flash indexer_types entries must be strings");
        }
        const std::string t = types[i].get<std::string>();
        if (t == "full") {
            c.full_indexer[i]      = true;
            c.full_indexer_slot[i] = full_count++;
            c.index_source[i]      = i;
            last_full_idx          = int(i);
        } else if (t == "shared") {
            if (last_full_idx < 0) {
                throw ArtifactError(
                    "Xing4.1-Flash shared indexer layer cannot precede first full indexer layer");
            }
            c.full_indexer[i] = false;
            c.index_source[i] = std::uint32_t(last_full_idx);
        } else {
            throw ArtifactError("Xing4.1-Flash unknown indexer_types entry: " + t);
        }
    }

    if (value.contains("index_source_layer_ids") && !value.at("index_source_layer_ids").is_null()) {
        const Json& srcs = value.at("index_source_layer_ids");
        if (!srcs.is_array() || srcs.size() != c.num_hidden_layers) {
            throw ArtifactError("Xing4.1-Flash index_source_layer_ids size mismatch");
        }
        for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
            const auto src =
                static_cast<std::uint32_t>(artifact::require_u64(srcs[i], "index_source_layer_ids"));
            if (src != c.index_source[i]) {
                throw ArtifactError(
                    "Xing4.1-Flash index_source_layer_ids disagrees with indexer_types at layer " +
                    std::to_string(i));
            }
        }
    }

    c.dense_layers          = nonneg_u32(value, "first_k_dense_replace", 3);
    c.num_experts           = positive_u32(value, "n_routed_experts");
    c.top_k_experts         = positive_u32(value, "num_experts_per_tok");
    c.moe_intermediate      = positive_u32(value, "moe_intermediate_size");
    c.shared_experts        = positive_u32(value, "n_shared_experts");
    c.routed_scaling_factor = positive_f32(value, "routed_scaling_factor");
    c.norm_topk_prob        = value.value("norm_topk_prob", true);
    const std::uint32_t n_group    = nonneg_u32(value, "n_group", 1);
    const std::uint32_t topk_group = nonneg_u32(value, "topk_group", 1);
    if (n_group != 1 || topk_group != 1) {
        throw ArtifactError("Xing4.1-Flash native router expects n_group == 1 and topk_group == 1");
    }
    if (c.dense_layers >= c.num_hidden_layers || c.top_k_experts > c.num_experts) {
        throw ArtifactError("Xing4.1-Flash MoE layer / expert counts are invalid");
    }
    return c;
}

} // namespace ninfer::models::xing4_1_flash
