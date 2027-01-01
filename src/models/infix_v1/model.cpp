#include "models/infix_v1/model.h"

#include "artifact/binder.h"
#include "artifact/framing.h"
#include "artifact/views.h"
#include "core/qtype.h"
#include "core/weight_view.h"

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
                            std::uint64_t cols) {
        const int index = int(pending.size());
        pending.push_back(
            {binder.parameter(name, {rows, cols}, artifact::Residency::Device, QType::BF16), true});
        matrix_slots.push_back({&slot, index});
    };
    const auto vector = [&](int& slot, const std::string& name, std::uint64_t count) {
        const int index = int(pending.size());
        pending.push_back(
            {binder.parameter(name, {count}, artifact::Residency::Device, QType::FP32), false});
        vector_slots.push_back({&slot, index});
    };

    matrix(weights.token_embedding, "text/token_embedding", config.vocab_size, h);
    matrix(weights.output_head, "text/output_head", config.vocab_size, h);
    vector(weights.final_norm, "text/final_norm", h);
    weights.layers.resize(config.num_hidden_layers);

    std::vector<ExpertBankReferences> expert_references;
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        const std::uint64_t heads = config.layer_heads(i);
        const std::uint64_t kv    = config.layer_kv_heads(i);
        const std::uint64_t d     = config.layer_qk_dim(i);
        const std::uint64_t vd    = config.layer_v_dim(i);
        LayerWeights& layer       = weights.layers[i];
        vector(layer.input_norm, p + "input_norm", h);
        vector(layer.ffn_norm, p + "ffn_norm", h);
        matrix(layer.attention.query, a + "query", heads * d, h);
        matrix(layer.attention.key, a + "key", kv * d, h);
        matrix(layer.attention.value, a + "value", kv * vd, h);
        matrix(layer.attention.output, a + "output", h, heads * vd);
        vector(layer.attention.query_norm, a + "query_norm", d);
        vector(layer.attention.key_norm, a + "key_norm", d);
        vector(layer.attention.sinks, a + "sinks", heads);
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
        vector(layer.router, m + "router", e * h);
        vector(layer.router_bias, m + "router_bias", e);
        matrix(layer.shared_gate, m + "shared_gate", s, h);
        matrix(layer.shared_up, m + "shared_up", s, h);
        matrix(layer.shared_down, m + "shared_down", h, s);
        if (offload) {
            const auto residency = options.experts == ExpertResidency::Host
                                       ? artifact::Residency::PinnedOrFiles
                                       : artifact::Residency::Values;
            layer.delivery_layer = int(i - config.dense_layers);
            expert_references.push_back(expert_bank_references(
                binder, m, m + "input", m + "product", e, w, h, residency));
        } else {
            layer.resident_experts = true;
            matrix(layer.gate_up, m + "gate_up", e * 2 * w, h);
            matrix(layer.down, m + "down", e * h, w);
        }
    }

    auto materialization = std::move(binder).finish();
    std::optional<StoredExpertBanks> stored;
    if (offload) {
        stored.emplace(reader, expert_references,
                       models::ExpertBankShape{.experts = config.num_experts,
                                               .width   = config.moe_intermediate_size,
                                               .input   = config.hidden_size});
    }
    auto backing = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes  = options.expert_host_bytes,
         .locked_after_bytes = options.expert_locked_bytes,
         .device_shortage_hint =
             "use --expert-residency host or disk to keep routed experts off the GPU"});

    auto model = std::unique_ptr<Model>(new Model());
    model->matrices_.resize(pending.size());
    model->vectors_.resize(pending.size(), nullptr);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        const auto& ref = pending[i].ref;
        if (ref.residency != artifact::Residency::Device) { continue; }
        const WeightView view = artifact::bind_view(ref, backing);
        if (pending[i].matrix) {
            model->matrices_[i] = native_weight(view);
        } else {
            const Tensor tensor =
                weight_tensor(view, {static_cast<std::int32_t>(ref.shape.at(0))});
            model->vectors_[i] = static_cast<const float*>(tensor.data);
        }
    }
    for (const auto& [slot, index] : matrix_slots) { *slot = model->matrices_[index]; }
    for (const auto& [slot, index] : vector_slots) { *slot = index; }
    model->config_          = std::move(config);
    model->weights_         = std::move(weights);
    model->expert_residency_ = options.experts;
    if (offload) {
        model->expert_banks_ = std::move(*stored).resolve(reader, backing);
        if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
            for (const auto& file : reader.directory().files) {
                model->expert_files_.push_back(
                    file.path ? artifact.parent_path() / *file.path : artifact);
            }
        }
    }
    model->artifact_hex_ = hex_id(reader.artifact_id());
    model->backing_      = std::move(backing);
    return model;
}

} // namespace ninfer::models::infix_v1
