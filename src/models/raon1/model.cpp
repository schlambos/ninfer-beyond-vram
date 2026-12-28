#include "models/raon1/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/qtype.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"
#include "ops/common/device_tier.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::raon1 {
namespace {

using qwen3_5::loading::Bindings;

constexpr std::uint64_t kRowTail = 512;

bool component_is(const artifact::Reader& reader, const char* name, std::string_view arch) {
    const auto& components = reader.directory().components;
    const auto it          = components.find(name);
    if (it == components.end()) { return false; }
    const auto& cfg = it->second.config;
    return cfg.contains("architectures") && cfg.at("architectures").is_array() &&
           !cfg.at("architectures").empty() && cfg.at("architectures").front() == arch;
}

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "Raon-1 tokenizer must expose a contiguous public domain within embedding rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

void tail(Bindings& b, WeightId id) {
    for (const auto& part : b.at(id).reference.binding.parts) {
        if (is_gguf(b.binder.geometry(part.object).format)) {
            b.binder.device_tail(part.object, kRowTail);
        }
    }
}

ops::SingleProjectionWeight single_projection(const Model& m, WeightId id) {
    return ops::prepare_linear_weight(m.input(id));
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

std::uint64_t Model::expert_pinned_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

std::uint64_t Model::expert_file_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (!blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

ops::WeightInput Model::input(WeightId id) const {
    const auto& parameter = weight(id);
    if (parameter.uses.size() != 1) {
        throw std::invalid_argument(parameter.name + ": a weight input needs exactly one use");
    }
    const auto& use = parameter.uses.front();
    return ops::WeightInput{parameter.view, use.policy, use.activation_input_divisor};
}

dflash2::Operands Model::dflash2_operands() const {
    if (!dflash2_config_ || !dflash2_ids_) {
        throw std::logic_error("Raon-1 model has no loaded DFlash2 component");
    }
    const dflash2::Config& fc = *dflash2_config_;
    const DFlash2Ids& ids     = *dflash2_ids_;
    const auto tensor_bf16 = [&](WeightId id, std::initializer_list<std::int32_t> extents) {
        const Tensor t = weight_tensor(weight(id).view, extents);
        if (t.dtype != DType::BF16) {
            throw artifact::ArtifactError(weight(id).name + ": must be BF16");
        }
        return t;
    };
    const auto h = static_cast<std::int32_t>(fc.hidden_size);
    const auto d = static_cast<std::int32_t>(fc.head_dim);

    dflash2::Operands out;
    out.context_norm        = tensor_bf16(ids.context_norm, {h});
    out.final_norm          = tensor_bf16(ids.final_norm, {h});
    out.feature_projection  = single_projection(*this, ids.feature_projection);
    out.selector_projection = single_projection(*this, ids.selector_projection);

    const Weight pred = native_weight(weight(ids.predecessor_codebook).view);
    const Weight succ = native_weight(weight(ids.successor_codebook).view);
    if (pred.qtype == QType::BF16) {
        const auto r = static_cast<std::int32_t>(fc.selector_rank);
        const auto v = static_cast<std::int32_t>(fc.vocab_size);
        out.predecessor_codebook = tensor_bf16(ids.predecessor_codebook, {r, v});
        out.successor_codebook   = tensor_bf16(ids.successor_codebook, {r, v});
    } else {
        out.predecessor_codebook_q = pred;
        out.successor_codebook_q   = succ;
    }

    out.layers.reserve(ids.layers.size());
    for (const auto& l : ids.layers) {
        dflash2::LayerOperands lo;
        lo.input_norm           = tensor_bf16(l.input_norm, {h});
        lo.post_attention_norm  = tensor_bf16(l.post_attention_norm, {h});
        lo.query_norm           = tensor_bf16(l.query_norm, {d});
        lo.key_norm             = tensor_bf16(l.key_norm, {d});
        lo.attention_base       = tensor_bf16(l.attention_base, {h, 2, 2});
        lo.mlp_base             = tensor_bf16(l.mlp_base, {h, 2, 2});
        lo.query                = single_projection(*this, l.query);
        lo.key                  = single_projection(*this, l.key);
        lo.value                = single_projection(*this, l.value);
        lo.output               = single_projection(*this, l.output);
        lo.gate                 = single_projection(*this, l.gate);
        lo.up                   = single_projection(*this, l.up);
        lo.down                 = single_projection(*this, l.down);
        lo.attention_projection = single_projection(*this, l.attention_projection);
        lo.mlp_projection       = single_projection(*this, l.mlp_projection);
        out.layers.push_back(std::move(lo));
    }
    return out;
}

bool is_raon1(const artifact::Reader& reader) {
    return component_is(reader, "text", "Raon1MiniForCausalLM");
}

bool host_embedding_suits(const artifact::Reader& reader) {
    return is_raon1(reader);
}

bool has_dflash2(const artifact::Reader& reader) {
    return is_raon1(reader) && component_is(reader, "dflash2", "DFlash2DraftModel");
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_raon1(reader)) {
        throw artifact::ArtifactError("the artifact text component is not Raon1MiniForCausalLM");
    }
    if (device.size() != 1) {
        throw std::invalid_argument("Raon-1 Mini currently runs on a single CUDA device");
    }
    if (options.dflash2 && !has_dflash2(reader)) {
        throw artifact::ArtifactError("the artifact has no Raon-1 DFlash2 component");
    }

    TextConfig config = parse_text_config(reader.directory().component("text").config);
    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config);
    Bindings b(binder);

    const std::uint64_t h        = config.hidden_size;
    const std::uint64_t vocab    = config.vocab_size;
    const std::uint64_t hc       = config.mhc_streams;
    const std::uint64_t hc_out   = config.mhc_out_width();
    const std::uint64_t n_heads  = config.num_attention_heads;
    const std::uint64_t rda_dim  = config.rda_dim();
    const std::uint64_t conv_k   = config.rda_conv_kernel;
    const std::uint64_t dt_rank  = config.rda_time_step_rank;
    const std::uint64_t q_lora   = config.q_lora_rank;
    const std::uint64_t kv_lora  = config.kv_lora_rank;
    const std::uint64_t qk_nope  = config.qk_nope_head_dim;
    const std::uint64_t qk_extra = config.qk_extra_head_dim;
    const std::uint64_t v_dim    = config.v_head_dim;
    const bool offload           = options.experts != ExpertResidency::Device;

    TextWeights weights;
    weights.token_embedding =
        b.parameter("text/token_embedding", {vocab, h}, {}, {},
                    options.host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    std::vector<std::string> head_uses{"text/final_hidden"};
    if (has_dflash2(reader)) { head_uses.emplace_back("dflash2/final_hidden"); }
    weights.output_head = b.parameter("text/output_head", {vocab, h}, std::move(head_uses));
    weights.final_norm  = b.direct("text/final_norm", {h}, QType::FP32);
    tail(b, weights.output_head);

    std::vector<ExpertBankReferences> expert_references;
    weights.layers.reserve(config.num_hidden_layers);

    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        LayerWeights layer;

        layer.hc_attn.fn    = b.parameter(p + "hc_attn/fn", {hc_out, hc * h});
        layer.hc_attn.base  = b.direct(p + "hc_attn/base", {hc_out}, QType::FP32);
        layer.hc_attn.scale = b.direct(p + "hc_attn/scale", {4}, QType::FP32);
        layer.hc_ffn.fn     = b.parameter(p + "hc_ffn/fn", {hc_out, hc * h});
        layer.hc_ffn.base   = b.direct(p + "hc_ffn/base", {hc_out}, QType::FP32);
        layer.hc_ffn.scale  = b.direct(p + "hc_ffn/scale", {4}, QType::FP32);

        layer.input_norm = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.ffn_norm   = b.direct(p + "ffn_norm", {h}, QType::FP32);

        if (!config.is_mla[i]) {
            RdaWeights rda;
            rda.q       = b.parameter(a + "q", {rda_dim, h}, {p + "attn_input"});
            rda.k       = b.parameter(a + "k", {rda_dim, h}, {p + "attn_input"});
            rda.v       = b.parameter(a + "v", {rda_dim, h}, {p + "attn_input"});
            rda.output  = b.parameter(a + "output", {h, rda_dim}, {a + "gated_out"});
            rda.conv_q  = b.direct(a + "conv_q", {rda_dim, conv_k}, QType::FP32);
            rda.conv_k  = b.direct(a + "conv_k", {rda_dim, conv_k}, QType::FP32);
            rda.conv_v  = b.direct(a + "conv_v", {rda_dim, conv_k}, QType::FP32);
            rda.f_a     = b.parameter(a + "f_a", {dt_rank, h}, {p + "attn_input"});
            rda.f_b     = b.parameter(a + "f_b", {rda_dim, dt_rank}, {a + "f_a_out"});
            rda.dt_bias = b.direct(a + "dt_bias", {rda_dim}, QType::FP32);
            rda.ssm_a   = b.direct(a + "ssm_a", {config.rda_num_heads}, QType::FP32);
            rda.beta    = b.parameter(a + "beta", {config.rda_num_heads, h}, {p + "attn_input"});
            rda.rda     = b.parameter(a + "rda", {config.rda_num_heads, h}, {p + "attn_input"});
            rda.g       = b.parameter(a + "g", {rda_dim, h}, {p + "attn_input"});
            rda.o_norm  = b.direct(a + "o_norm", {config.rda_head_dim}, QType::FP32);
            for (WeightId wid : {rda.q, rda.k, rda.v, rda.output, rda.g}) { tail(b, wid); }
            layer.rda = rda;
        } else {
            MlaWeights mla;
            mla.q_a       = b.parameter(a + "q_a", {q_lora, h}, {p + "attn_input"});
            mla.q_a_norm  = b.direct(a + "q_a_norm", {q_lora}, QType::FP32);
            mla.q_b       = b.parameter(a + "q_b", {n_heads * (qk_nope + qk_extra), q_lora},
                                        {a + "q_a_out"});
            mla.kv_a_mqa  = b.parameter(a + "kv_a_mqa", {kv_lora + qk_extra, h}, {p + "attn_input"});
            mla.kv_a_norm = b.direct(a + "kv_a_norm", {kv_lora}, QType::FP32);
            mla.k_b       = b.parameter(a + "k_b", {n_heads * kv_lora, qk_nope});
            mla.v_b       = b.parameter(a + "v_b", {n_heads * v_dim, kv_lora});
            mla.gate      = b.parameter(a + "gate", {n_heads * v_dim, h}, {p + "attn_input"});
            mla.output    = b.parameter(a + "output", {h, n_heads * v_dim}, {a + "gated_out"});
            for (WeightId wid : {mla.q_a, mla.q_b, mla.kv_a_mqa, mla.gate, mla.output}) {
                tail(b, wid);
            }
            layer.mla = mla;
        }

        if (config.is_dense(i)) {
            const std::uint64_t w = config.intermediate_size;
            layer.mlp_gate = b.parameter(p + "mlp/gate", {w, h}, {p + "mlp_input"});
            layer.mlp_up   = b.parameter(p + "mlp/up", {w, h}, {p + "mlp_input"});
            layer.mlp_down = b.parameter(p + "mlp/down", {h, w}, {p + "mlp_product"});
            tail(b, *layer.mlp_gate);
            tail(b, *layer.mlp_up);
            tail(b, *layer.mlp_down);
        } else {
            const std::uint64_t e = config.num_experts;
            const std::uint64_t w = config.moe_intermediate;
            const std::uint64_t s = config.shared_intermediate();
            const std::string m   = p + "moe/";
            MoeWeights moe;
            moe.router      = b.direct(m + "router", {e, h}, QType::FP32);
            moe.router_bias = b.direct(m + "router_bias", {e}, QType::FP32);
            moe.shared_gate = b.parameter(m + "shared_gate", {s, h}, {m + "input"});
            moe.shared_up   = b.parameter(m + "shared_up", {s, h}, {m + "input"});
            moe.shared_down = b.parameter(m + "shared_down", {h, s}, {m + "shared_product"});
            tail(b, moe.shared_gate);
            tail(b, moe.shared_up);
            tail(b, moe.shared_down);
            if (config.has_effort_steer(i)) {
                moe.effort_steer = b.direct(m + "effort_steer", {h}, QType::FP32);
            }
            if (offload) {
                const auto residency = options.experts == ExpertResidency::Host
                                           ? artifact::Residency::PinnedOrFiles
                                           : artifact::Residency::Values;
                expert_references.push_back({
                    binder.parameter(m + "gate_up", {e * 2 * w, h}, residency),
                    binder.parameter(m + "down", {e * h, w}, residency)});
                for (const auto& use : {std::pair{m + "gate_up", m + "input"},
                                        std::pair{m + "down", m + "product"}}) {
                    const auto& contract = binder.use(use.first, use.second);
                    if (!contract.activation_policy || !contract.auxiliaries.empty()) {
                        throw artifact::ArtifactError(
                            use.first +
                            ": streamed GGUF experts require an activation policy and no auxiliaries");
                    }
                }
            } else {
                moe.gate_up = b.parameter(m + "gate_up", {e * 2 * w, h}, {m + "input"});
                moe.down    = b.parameter(m + "down", {e * h, w}, {m + "product"});
                tail(b, *moe.gate_up);
                tail(b, *moe.down);
            }
            layer.moe = std::move(moe);
        }
        weights.layers.push_back(std::move(layer));
    }

    std::optional<dflash2::Config> dflash2_config;
    std::optional<DFlash2Ids> dflash2_ids;
    if (options.dflash2) {
        const dflash2::Config& fc = dflash2_config.emplace(
            parse_dflash2_config(reader.directory().component("dflash2").config, config));
        const std::uint64_t dq     = fc.query_width();
        const std::uint64_t dkv    = fc.key_width();
        const std::uint64_t inner  = fc.intermediate_size;
        const std::uint64_t rank   = fc.selector_rank;
        const std::uint64_t coeffs = 4 * std::uint64_t(fc.conv_groups());
        const auto bf16 = [&](const std::string& name, artifact::Shape shape) {
            return b.direct(name, std::move(shape), QType::BF16);
        };
        DFlash2Ids& ids = dflash2_ids.emplace();
        const std::string n = "dflash2/";
        ids.context_norm = bf16(n + "context_norm", {h});
        ids.final_norm   = bf16(n + "final_norm", {h});
        ids.feature_projection =
            b.parameter(n + "feature_projection", {h, fc.feature_width()}, {n + "target_features"});
        ids.selector_projection = b.parameter(n + "candidate_selector/hidden_projection",
                                              {rank, h}, {n + "final_hidden"});
        tail(b, ids.feature_projection);
        tail(b, ids.selector_projection);
        // Host-mapped zero-copy Q8_0 (or BF16) selector codebooks: frees ~135 MiB VRAM on 6 GiB GPU.
        ids.predecessor_codebook = b.parameter(n + "candidate_selector/predecessor_codebook",
                                               {fc.vocab_size, rank}, {}, {},
                                               artifact::Residency::Mapped);
        ids.successor_codebook   = b.parameter(n + "candidate_selector/successor_codebook",
                                               {fc.vocab_size, rank}, {}, {},
                                               artifact::Residency::Mapped);
        ids.layers.reserve(fc.num_hidden_layers);
        for (std::uint32_t l = 0; l < fc.num_hidden_layers; ++l) {
            const std::string lp = n + "layers/" + std::to_string(l) + "/";
            const std::string la = lp + "attention/";
            DFlash2LayerIds dl;
            dl.input_norm           = bf16(lp + "input_norm", {h});
            dl.post_attention_norm  = bf16(lp + "post_attention_norm", {h});
            dl.query_norm           = bf16(la + "query_norm", {fc.head_dim});
            dl.key_norm             = bf16(la + "key_norm", {fc.head_dim});
            dl.attention_base       = bf16(lp + "attention_conv/base_kernel", {2, 2, h});
            dl.mlp_base             = bf16(lp + "mlp_conv/base_kernel", {2, 2, h});
            dl.query                = b.parameter(la + "query", {dq, h}, {lp + "attention_input"});
            dl.key                  = b.parameter(la + "key", {dkv, h}, {lp + "attention_input"});
            dl.value                = b.parameter(la + "value", {dkv, h}, {lp + "attention_input"});
            dl.output               = b.parameter(la + "output", {h, dq}, {la + "output_input"});
            dl.gate                 = b.parameter(lp + "mlp/gate", {inner, h}, {lp + "mlp_input"});
            dl.up                   = b.parameter(lp + "mlp/up", {inner, h}, {lp + "mlp_input"});
            dl.down                 = b.parameter(lp + "mlp/down", {h, inner}, {lp + "mlp_product"});
            dl.attention_projection = b.parameter(lp + "attention_conv/kernel_projection",
                                                  {coeffs, h}, {lp + "attention_norm"});
            dl.mlp_projection       = b.parameter(lp + "mlp_conv/kernel_projection",
                                                  {coeffs, h}, {lp + "mlp_norm"});
            for (WeightId wid : {dl.query, dl.key, dl.value, dl.output, dl.gate, dl.up, dl.down,
                                 dl.attention_projection, dl.mlp_projection}) {
                tail(b, wid);
            }
            ids.layers.push_back(dl);
        }
    }

    InstanceInfo info;
    info.name             = reader.directory().metadata.value("name", std::string("Raon-1-Mini"));
    info.metadata_json    = reader.directory().metadata.dump();
    info.provenance_json  = reader.directory().provenance.dump();
    info.artifact_id      = reader.artifact_id();
    info.base_artifact_id = reader.base_artifact_id();
    info.expert_counts    = reader.directory().expert_counts;

    std::vector<ops::DeviceTier> tiers{ops::device_tier(device.rank(0).device)};
    std::vector<int> ccs{ops::device_compute_capability(device.rank(0).device)};
    qwen3_5::loading::apply_rank_policies(b, tiers, ccs, false);

    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    StoredExpertBanks stored_experts(
        reader, expert_references,
        {.experts = config.num_experts,
         .width   = config.moe_intermediate,
         .input   = config.hidden_size});
    if (options.experts == ExpertResidency::Host) {
        order_pinned_experts(materialization, device, reader, "raon1", stored_experts.pieces(),
                             options.expert_pinning);
    }
    auto backing = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes    = options.expert_host_bytes,
         .later_pins_bytes     = options.expert_pinning.later_pins_bytes,
         .locked_after_bytes   = options.expert_locked_bytes,
         .device_shortage_hint = qwen3_5::loading::device_experts_hint(options.experts, true)});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);

    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->expert_residency_ = options.experts;
    model->expert_banks_     = std::move(stored_experts).resolve(reader, model->backing_);
    model->dflash2_config_   = std::move(dflash2_config);
    model->dflash2_ids_      = std::move(dflash2_ids);
    if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
        for (const auto& file : reader.directory().files) {
            model->expert_files_.push_back(file.path ? options.artifact.parent_path() / *file.path
                                                     : options.artifact);
        }
    }
    return model;
}

} // namespace ninfer::models::raon1
