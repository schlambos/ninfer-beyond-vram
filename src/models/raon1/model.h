#pragma once

// KRAFTON Raon-1 Mini (Raon1MiniForCausalLM): immutable model loaded from a v3 NInfer artifact.
// Supports native GGUF mixed blocks (Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS including Q5_1/Q5_0/IQ4_NL),
// host-mapped token embeddings and Q8_0 DFlash2 selector codebooks, and ExpertDelivery for host/disk
// routed experts.

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/dflash2/config.h"
#include "models/dflash2/drafter.h"
#include "models/expert_banks.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/weights.h"
#include "models/raon1/config.h"
#include "ninfer/ops/weight_input.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::raon1 {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct MhcSiteWeights {
    WeightId fn, base, scale;
};

struct RdaWeights {
    WeightId q, k, v, output;
    WeightId conv_q, conv_k, conv_v;
    WeightId f_a, f_b, dt_bias, ssm_a;
    WeightId beta, rda, g, o_norm;
};

struct MlaWeights {
    WeightId q_a, q_a_norm, q_b;
    WeightId kv_a_mqa, kv_a_norm;
    WeightId k_b, v_b;
    WeightId gate, output;
};

struct MoeWeights {
    WeightId router, router_bias;
    WeightId shared_gate, shared_up, shared_down;
    std::optional<WeightId> gate_up, down;
    std::optional<WeightId> effort_steer;
};

struct LayerWeights {
    MhcSiteWeights hc_attn, hc_ffn;
    WeightId input_norm, ffn_norm;
    std::optional<RdaWeights> rda;
    std::optional<MlaWeights> mla;
    std::optional<WeightId> mlp_gate, mlp_up, mlp_down;
    std::optional<MoeWeights> moe;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::vector<LayerWeights> layers;
};

struct DFlash2LayerIds {
    WeightId input_norm, post_attention_norm, query_norm, key_norm, attention_base, mlp_base;
    WeightId query, key, value, output, gate, up, down, attention_projection, mlp_projection;
};

struct DFlash2Ids {
    WeightId context_norm, final_norm, feature_projection, selector_projection;
    WeightId predecessor_codebook, successor_codebook;
    std::vector<DFlash2LayerIds> layers;
};

struct LoadOptions {
    std::filesystem::path artifact;
    bool dflash2        = false;
    bool host_embedding = true;
    ExpertResidency experts = ExpertResidency::Host;
    std::optional<std::uint64_t> expert_host_bytes;
    std::optional<std::uint64_t> expert_locked_bytes;
    ExpertPinning expert_pinning;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool has_dflash2() const noexcept { return dflash2_config_.has_value(); }
    [[nodiscard]] const dflash2::Config& dflash2_config() const { return *dflash2_config_; }
    [[nodiscard]] dflash2::Operands dflash2_operands() const;

    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }
    [[nodiscard]] std::span<const ExpertBanks> expert_banks() const noexcept { return expert_banks_; }
    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept;
    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept;
    [[nodiscard]] const std::vector<std::filesystem::path>& expert_files() const noexcept {
        return expert_files_;
    }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
    ExpertResidency expert_residency_ = ExpertResidency::Device;
    std::vector<ExpertBanks> expert_banks_;
    std::vector<std::filesystem::path> expert_files_;
    std::optional<dflash2::Config> dflash2_config_;
    std::optional<DFlash2Ids> dflash2_ids_;

    friend std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                             const LoadOptions& options, DeviceContext& device,
                                             const StartupObserver* observer);
};

[[nodiscard]] bool is_raon1(const artifact::Reader& reader);
[[nodiscard]] bool has_dflash2(const artifact::Reader& reader);
[[nodiscard]] bool host_embedding_suits(const artifact::Reader& reader);
[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace ninfer::models::raon1
