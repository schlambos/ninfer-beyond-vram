#include "models/infix_v1/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::infix_v1 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t integer(const Json& config, const char* name) {
    if (!config.contains(name)) {
        throw ArtifactError(std::string("InfiX config: missing ") + name);
    }
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string("InfiX config: ") + name + " exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

float real(const Json& config, const char* name, bool positive = true) {
    if (!config.contains(name) || !config.at(name).is_number()) {
        throw ArtifactError(std::string("InfiX config: ") + name + " must be a real value");
    }
    const float value = config.at(name).get<float>();
    if (!std::isfinite(value) || (positive ? value <= 0 : value < 0)) {
        throw ArtifactError(std::string("InfiX config: ") + name + " is out of range");
    }
    return value;
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    if (!value.is_object() || !value.contains("architectures") ||
        value.at("architectures") != Json::array({"InfixV1ForCausalLM"}) ||
        value.value("model_type", "") != "infix_v1") {
        throw ArtifactError("InfiX text config: architecture/model_type mismatch");
    }
    TextConfig out;
    out.hidden_size             = integer(value, "hidden_size");
    out.vocab_size              = integer(value, "vocab_size");
    out.num_hidden_layers       = integer(value, "num_hidden_layers");
    out.max_position_embeddings = integer(value, "max_position_embeddings");
    out.rms_norm_eps            = real(value, "rms_norm_eps", false);
    out.num_attention_heads     = integer(value, "num_attention_heads");
    out.num_key_value_heads     = integer(value, "num_key_value_heads");
    out.head_dim                = integer(value, "head_dim");
    out.v_head_dim              = integer(value, "v_head_dim");
    out.rope_theta              = real(value, "rope_theta");
    out.rotary_dim              = integer(value, "rotary_dim");
    out.swa_num_attention_heads = integer(value, "swa_num_attention_heads");
    out.swa_num_key_value_heads = integer(value, "swa_num_key_value_heads");
    out.swa_head_dim            = integer(value, "swa_head_dim");
    out.swa_v_head_dim          = integer(value, "swa_v_head_dim");
    out.swa_rope_theta          = real(value, "swa_rope_theta");
    out.swa_rotary_dim          = integer(value, "swa_rotary_dim");
    out.sliding_window          = integer(value, "sliding_window");
    out.dense_layers            = integer(value, "dense_layers");
    out.intermediate_size       = integer(value, "intermediate_size");
    out.num_experts             = integer(value, "num_experts");
    out.top_k_experts           = integer(value, "num_experts_per_tok");
    out.moe_intermediate_size   = integer(value, "moe_intermediate_size");
    out.shared_intermediate_size = integer(value, "shared_expert_intermediate_size");
    out.routed_scaling_factor   = real(value, "routed_scaling_factor");
    out.swiglu_limit            = real(value, "swiglu_limit", false);
    out.swiglu_limit_shared     = real(value, "swiglu_limit_shared", false);
    if (value.value("scoring_func", "") != "sigmoid" ||
        value.value("softmax_type", "") != "learnable") {
        throw ArtifactError("InfiX config: sigmoid routing and learnable attention sinks required");
    }
    if (value.value("use_moe_router_bias", false) != true ||
        value.value("need_fp32_gate", false) != true ||
        value.value("norm_topk_prob", false) != true) {
        throw ArtifactError("InfiX config: FP32 biased router and normalized top-k required");
    }
    if (!value.contains("layer_types") || !value.at("layer_types").is_array() ||
        value.at("layer_types").size() != out.num_hidden_layers) {
        throw ArtifactError("InfiX config: layer_types must name every block");
    }
    for (const auto& kind : value.at("layer_types")) {
        if (kind == "full_attention") {
            out.full_attention.push_back(true);
        } else if (kind == "sliding_attention") {
            out.full_attention.push_back(false);
        } else {
            throw ArtifactError("InfiX config: unknown layer type");
        }
    }
    if (out.dense_layers == 0 || out.dense_layers >= out.num_hidden_layers) {
        throw ArtifactError("InfiX config: dense_layers must leave MoE blocks");
    }
    // Geometry the kernels implement: head widths of at most 256, QK and V widths even, head counts
    // dividing the query heads, K a multiple of the 32-value MXFP4 block.
    for (const bool swa : {false, true}) {
        const std::uint32_t heads = swa ? out.swa_num_attention_heads : out.num_attention_heads;
        const std::uint32_t kv    = swa ? out.swa_num_key_value_heads : out.num_key_value_heads;
        const std::uint32_t qk    = swa ? out.swa_head_dim : out.head_dim;
        const std::uint32_t vd    = swa ? out.swa_v_head_dim : out.v_head_dim;
        const std::uint32_t rope  = swa ? out.swa_rotary_dim : out.rotary_dim;
        if (kv == 0 || heads % kv != 0 || qk == 0 || qk > 256 || qk % 2 != 0 || vd == 0 ||
            vd > 256 || vd % 2 != 0 || rope == 0 || rope > qk || rope % 2 != 0) {
            throw ArtifactError("InfiX config: attention geometry outside the implemented kernels");
        }
    }
    if (out.rotary_dim != out.swa_rotary_dim) {
        throw ArtifactError("InfiX config: this engine assumes one rotary width across both kinds");
    }
    if (out.hidden_size % 32 != 0 || out.moe_intermediate_size % 32 != 0 ||
        out.shared_intermediate_size % 32 != 0 || out.intermediate_size % 32 != 0 ||
        out.hidden_size > 8192 || out.top_k_experts == 0 || out.top_k_experts > out.num_experts ||
        out.num_experts > 1024 || out.sliding_window == 0) {
        throw ArtifactError("InfiX config: geometry outside the implemented kernels");
    }
    return out;
}

} // namespace ninfer::models::infix_v1
