#include "models/infix_v1/model.h"

#include "artifact/binder.h"
#include "artifact/framing.h"
#include "artifact/views.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "models/expert_pinning.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::infix_v1 {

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

Model::~Model() = default;

namespace {

std::string hex_id(const artifact::ArtifactId& id) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(id.size() * 2);
    for (const std::byte b : id) {
        const unsigned v = std::to_integer<unsigned>(b);
        out.push_back(digits[v >> 4]);
        out.push_back(digits[v & 15]);
    }
    return out;
}

} // namespace

std::unique_ptr<Model> load_model(const std::filesystem::path& artifact, DeviceContext& device,
                                  const LoadOptions& options, const StartupObserver* observer) {
    artifact::Reader reader(artifact);
    const auto& components = reader.directory().components;
    const auto text = components.find("text");
    if (text == components.end() || !text->second.config.is_object() ||
        !text->second.config.contains("architectures") ||
        !text->second.config.at("architectures").is_array() ||
        text->second.config.at("architectures").size() != 1 ||
        text->second.config.at("architectures")[0] != "InfixV1ForCausalLM") {
        throw artifact::ArtifactError("the artifact's text component is not InfixV1ForCausalLM");
    }
    TextConfig config = parse_text_config(text->second.config);
    artifact::Binder binder(reader);
    // Same borrowed resource views and public token domain as the Raon frontend.
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    qwen3_5::FrontendResources resources;
    resources.tokenizer_json         = resource("tokenizer.json");
    resources.tokenizer_config_json  = resource("tokenizer_config.json");
    resources.chat_template_jinja    = resource("chat_template.jinja");
    resources.generation_config_json = resource("generation_config.json");
    resources.tokenizer = std::make_shared<const qwen3_5::frontend::Tokenizer>(
        qwen3_5::frontend::TokenizerResources{resources.tokenizer_json,
                                             resources.tokenizer_config_json,
                                             resources.generation_config_json});
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !resources.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError("InfiX tokenizer domain must fit the embedding rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    const bool offload = options.experts != ExpertResidency::Device;
    const std::uint64_t h = config.hidden_size;
    TextWeights weights;

    struct Pending {
        artifact::ParameterReference ref;
        bool matrix = false;
    };
    std::vector<Pending> pending;
    std::vector<std::pair<Weight*, int>> matrix_slots;
    std::vector<std::pair<int*, int>> vector_slots;
    const auto matrix = [&](Weight& slot, const std::string& name, std::uint64_t rows,
                            std::uint64_t cols, QType format = QType::BF16) {
        const int index = int(pending.size());
        pending.push_back(
            {binder.parameter(name, {rows, cols}, artifact::Residency::Device, format), true});
        matrix_slots.push_back({&slot, index});
    };
    const auto expert_matrix = [&](Weight& slot, const std::string& name, std::uint64_t rows,
                                   std::uint64_t cols) {
        matrix(slot, name, rows, cols, QType::GGUF_MXFP4);
    };
    const auto vector = [&](int& slot, const std::string& name,
                            std::vector<std::uint64_t> shape) {
        const int index = int(pending.size());
        pending.push_back(
            {binder.parameter(name, std::move(shape), artifact::Residency::Device, QType::FP32),
             false});
        vector_slots.push_back({&slot, index});
    };

    int host_embedding_ref = -1;
    if (options.host_embedding) {
        host_embedding_ref = int(pending.size());
        pending.push_back({binder.parameter("text/token_embedding", {config.vocab_size, h},
                                            artifact::Residency::Host, QType::BF16), true});
    } else {
        matrix(weights.token_embedding, "text/token_embedding", config.vocab_size, h);
    }
    matrix(weights.output_head, "text/output_head", config.vocab_size, h);
    vector(weights.final_norm, "text/final_norm", {h});
    weights.layers.resize(config.num_hidden_layers);

    struct OffloadLayer {
        artifact::ParameterReference gate_up;
        artifact::ParameterReference down;
    };
    std::vector<OffloadLayer> offload_layers;
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        const std::uint64_t heads = config.layer_heads(i);
        const std::uint64_t kv    = config.layer_kv_heads(i);
        const std::uint64_t d     = config.layer_qk_dim(i);
        const std::uint64_t vd    = config.layer_v_dim(i);
        LayerWeights& layer       = weights.layers[i];
        vector(layer.input_norm, p + "input_norm", {h});
        vector(layer.ffn_norm, p + "ffn_norm", {h});
        matrix(layer.attention.query, a + "query", heads * d, h);
        matrix(layer.attention.key, a + "key", kv * d, h);
        matrix(layer.attention.value, a + "value", kv * vd, h);
        matrix(layer.attention.output, a + "output", h, heads * vd);
        vector(layer.attention.query_norm, a + "query_norm", {d});
        vector(layer.attention.key_norm, a + "key_norm", {d});
        vector(layer.attention.sinks, a + "sinks", {heads});
        if (!config.moe(i)) {
            const std::uint64_t w = config.intermediate_size;
            matrix(layer.dense_gate, p + "mlp/gate", w, h);
            matrix(layer.dense_up, p + "mlp/up", w, h);
            matrix(layer.dense_down, p + "mlp/down", h, w);
            continue;
        }
        const std::uint64_t e = config.num_experts;
        const std::uint64_t w = config.moe_intermediate_size;
        const std::uint64_t s = config.shared_intermediate_size;
        const std::string m   = p + "moe/";
        vector(layer.router, m + "router", {e, h});
        vector(layer.router_bias, m + "router_bias", {e});
        matrix(layer.shared_gate, m + "shared_gate", s, h);
        matrix(layer.shared_up, m + "shared_up", s, h);
        matrix(layer.shared_down, m + "shared_down", h, s);
        if (offload) {
            const auto residency = options.experts == ExpertResidency::Host
                                       ? artifact::Residency::PinnedOrFiles
                                       : artifact::Residency::Values;
            layer.delivery_layer = int(i - config.dense_layers);
            auto gu = binder.parameter(m + "gate_up", {e * 2 * w, h}, residency,
                                       QType::GGUF_MXFP4);
            const auto& gu_use = binder.use(m + "gate_up", m + "input");
            if (!gu_use.activation_policy || !gu_use.auxiliaries.empty()) {
                throw artifact::ArtifactError(m + "gate_up: streamed GGUF experts require an "
                                                  "activation policy and no auxiliaries");
            }
            auto dn = binder.parameter(m + "down", {e * h, w}, residency, QType::GGUF_MXFP4);
            const auto& dn_use = binder.use(m + "down", m + "product");
            if (!dn_use.activation_policy || !dn_use.auxiliaries.empty()) {
                throw artifact::ArtifactError(m + "down: streamed GGUF experts require an "
                                                  "activation policy and no auxiliaries");
            }
            offload_layers.push_back({std::move(gu), std::move(dn)});
        } else {
            layer.resident_experts = true;
            expert_matrix(layer.gate_up, m + "gate_up", e * 2 * w, h);
            expert_matrix(layer.down, m + "down", e * h, w);
        }
    }

    auto materialization = std::move(binder).finish();
    auto backing = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes  = options.expert_host_bytes,
         .locked_after_bytes = options.expert_locked_bytes,
         .device_shortage_hint =
             "use --expert-residency host or disk to keep routed experts off the GPU"});

    auto model = std::unique_ptr<Model>(new Model());
    model->resources_ = std::move(resources);
    model->info_.name = reader.directory().metadata.value("name", std::string("InfiX-V1-preview"));
    model->info_.artifact_id = reader.artifact_id();
    model->info_.base_artifact_id = reader.base_artifact_id();
    model->matrices_.resize(pending.size());
    model->vectors_.resize(pending.size(), nullptr);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        const auto& ref = pending[i].ref;
        if (ref.residency != artifact::Residency::Device) { continue; }
        const WeightView view = artifact::bind_view(ref, backing);
        if (pending[i].matrix) {
            model->matrices_[i] = native_weight(view);
        } else {
            std::uint64_t count = 1;
            for (const auto dim : ref.shape) { count *= dim; }
            const Tensor tensor = weight_tensor(view, {static_cast<std::int32_t>(count)});
            model->vectors_[i] = static_cast<const float*>(tensor.data);
        }
    }
    for (const auto& [slot, index] : matrix_slots) { *slot = model->matrices_[index]; }
    for (const auto& [slot, index] : vector_slots) { *slot = index; }
    model->config_          = std::move(config);
    model->weights_         = std::move(weights);
    model->expert_residency_ = options.experts;
    if (offload) {
        // The two banks of each MoE layer as ExpertDelivery blobs: expert e's [gate; up] rows and
        // its down rows, from the pinned block or the artifact's files (expert_banks.cpp's
        // StoredExpertBanks logic specialized for this family's one gate_up bank and MXFP4 rows).
        const auto blob = [&](const artifact::ParameterReference& ref, std::uint64_t begin,
                              std::uint64_t bytes, std::uint64_t zero_tail) {
            ExpertBlob out;
            out.bytes     = bytes;
            out.zero_tail = zero_tail;
            const auto object = ref.binding.parts.at(0).object;
            if (const std::byte* pinned = backing.pinned_bytes(object, begin, bytes)) {
                out.pinned        = pinned;
                out.pinned_device = backing.pinned_device_alias(pinned, std::size_t(bytes));
                out.pinned_region =
                    reinterpret_cast<std::uintptr_t>(backing.pinned_registration(pinned));
                return out;
            }
            const std::uint64_t offset =
                artifact::object_offset(reader.directory().object(object));
            const std::byte* memory = backing.locked_bytes(object, begin, bytes);
            for (const auto& segment : reader.segments(offset + begin, bytes)) {
                out.extents.push_back(
                    {segment.file_index, segment.file_offset, segment.bytes, memory});
                if (memory) { memory += segment.bytes; }
            }
            return out;
        };
        const std::uint64_t e = config.num_experts;
        const std::uint64_t w = config.moe_intermediate_size;
        const std::uint64_t hh = config.hidden_size;
        const std::uint64_t rb_gu   = hh / 32 * 17;
        const std::uint64_t rb_down = w / 32 * 17;
        for (auto& layer : offload_layers) {
            ExpertBanks bank;
            bank.gate_up_type       = QType::GGUF_MXFP4;
            bank.up_type            = QType::GGUF_MXFP4;
            bank.down_type          = QType::GGUF_MXFP4;
            bank.gate_up_row_bytes  = rb_gu;
            bank.up_row_bytes       = rb_gu;
            bank.down_row_bytes     = rb_down;
            bank.split              = false;
            bank.down_tiles         = false;
            bank.delivery.aliases   = {{0, 0}, {0, w * rb_gu}, {0, 0}, {1, 0}};
            bank.delivery.experts.resize(std::size_t(e));
            for (std::uint64_t x = 0; x < e; ++x) {
                bank.delivery.experts[std::size_t(x)].push_back(
                    blob(layer.gate_up, x * 2 * w * rb_gu, 2 * w * rb_gu, 512));
                bank.delivery.experts[std::size_t(x)].push_back(
                    blob(layer.down, x * hh * rb_down, hh * rb_down, 512));
            }
            model->expert_banks_.push_back(std::move(bank));
        }
        if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
            for (const auto& file : reader.directory().files) {
                model->expert_files_.push_back(
                    file.path ? artifact.parent_path() / *file.path : artifact);
            }
        }
    }
    if (options.host_embedding) {
        const auto object = pending[host_embedding_ref].ref.binding.parts.at(0).object;
        const auto bytes  = backing.host_bytes(object);
        if (bytes.size() != std::size_t(config.vocab_size) * h * 2) {
            throw artifact::ArtifactError("token_embedding: host bytes differ from its shape");
        }
        model->host_embedding_ = bytes.data();
    }
    model->artifact_hex_ = hex_id(reader.artifact_id());
    model->backing_      = std::move(backing);
    return model;
}

} // namespace ninfer::models::infix_v1
