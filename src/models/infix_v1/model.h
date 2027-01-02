#pragma once

// InfiX-V1-preview (InfixV1ForCausalLM): immutable model loaded from a .ninfer artifact.
// BF16 matrices stay BF16 words, vectors FP32; routed experts stay gguf_mxfp4 rows, resident on the
// GPU or delivered from pinned host memory or the artifact's files through ExpertDelivery.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/expert_banks.h"
#include "models/infix_v1/config.h"
#include "models/qwen3_5/model.h"
#include "ninfer/model_enums.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::infix_v1 {

struct LoadOptions {
    std::filesystem::path artifact;
    ExpertResidency experts = ExpertResidency::Device;
    std::optional<std::uint64_t> expert_host_bytes; // --expert-host-mib
    std::optional<std::uint64_t> expert_locked_bytes;
    std::optional<std::uint64_t> expert_cache_bytes;
    bool host_embedding = false;
};

struct MatrixWeights {
    Weight query{}, key{}, value{}, output{};
    int query_norm = -1, key_norm = -1, sinks = -1;
};

struct LayerWeights {
    int input_norm = -1, ffn_norm = -1;
    MatrixWeights attention;
    // Dense layer 0.
    Weight dense_gate{}, dense_up{}, dense_down{};
    // MoE layers.
    Weight shared_gate{}, shared_up{}, shared_down{};
    int router = -1, router_bias = -1;
    // Device-resident routed experts; host or disk experts live in ExpertBanks.
    Weight gate_up{}, down{};
    bool resident_experts = false;
    int delivery_layer = -1;
};

struct TextWeights {
    Weight token_embedding{}, output_head{};
    int final_norm = -1;
    std::vector<LayerWeights> layers;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const qwen3_5::FrontendResources& resources() const { return resources_; }
    [[nodiscard]] const qwen3_5::InstanceInfo& info() const { return info_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }
    [[nodiscard]] const std::vector<ExpertBanks>& expert_banks() const noexcept {
        return expert_banks_;
    }
    [[nodiscard]] const std::vector<std::filesystem::path>& expert_files() const noexcept {
        return expert_files_;
    }
    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept;
    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept;
    [[nodiscard]] const artifact::MaterializedArtifact& backing() const noexcept { return backing_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }
    [[nodiscard]] const Weight& matrix(int index) const { return matrices_.at(index); }
    [[nodiscard]] const float* vector(int index) const {
        if (index < 0) { return nullptr; }
        return vectors_.at(index);
    }
    [[nodiscard]] std::string artifact_id_hex() const { return artifact_hex_; }
    [[nodiscard]] const void* host_embedding_table() const noexcept { return host_embedding_; }

private:
    friend std::unique_ptr<Model> load_model(const std::filesystem::path&, DeviceContext&,
                                             const LoadOptions&, const StartupObserver*);
    Model() = default;

    TextConfig config_;
    qwen3_5::FrontendResources resources_;
    qwen3_5::InstanceInfo info_;
    TextWeights weights_;
    ExpertResidency expert_residency_ = ExpertResidency::Device;
    std::vector<Weight> matrices_;
    std::vector<const float*> vectors_;
    std::vector<ExpertBanks> expert_banks_;
    std::vector<std::filesystem::path> expert_files_;
    artifact::MaterializedArtifact backing_;
    const void* host_embedding_ = nullptr;
    std::string artifact_hex_;
};

[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& artifact,
                                                DeviceContext& device, const LoadOptions& options,
                                                const StartupObserver* observer = nullptr);

} // namespace ninfer::models::infix_v1
