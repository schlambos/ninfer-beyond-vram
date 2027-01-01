#pragma once

// XingChen-AGI Xing4.1-Flash (Xing4_1FlashForCausalLM): immutable model loaded from a v4 artifact.
// Adapted from ninfer models/hy4_flash/model.h (854fc8542 / 5cd05f3b7).
// Dense/MLA matrices stay in their stored GGUF blocks (or BF16 where unquantized); vectors and
// routers are FP32. Routed experts may be device-resident, divided over devices (--tensor-parallel),
// or streamed from pinned host memory / files (ExpertDelivery) in mixed-width STQ or GGUF blocks.

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/qwen3_5/auxiliary_replicas.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/weights.h"
#include "models/xing4_1_flash/config.h"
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

namespace ninfer::models::xing4_1_flash {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct AttentionWeights {
    WeightId q_a, q_a_norm, q_b;
    WeightId kv_a_mqa, kv_a_norm;
    // Exact checkpoint layout [heads * (qk_nope + v_dim), kv_lora] (GGUF, BF16, or STQ rows).
    // Optional split k_b/v_b fallback retained for compatibility.
    std::optional<WeightId> kv_b, k_b, v_b;
    std::optional<qwen3_5::RpbhUse> kv_basis;
    WeightId output;
};

struct IndexerWeights {
    WeightId q_b, k, k_norm, k_norm_bias, proj;
};

struct MoeWeights {
    WeightId router;
    std::optional<WeightId> router_bias;
    WeightId shared_gate, shared_up, shared_down;
    std::optional<WeightId> gate_up, down;
    std::optional<WeightId> up; // set if gate/up lie in two banks
    std::vector<WeightId> gate_up_shares, up_shares, down_shares;
    std::optional<qwen3_5::RpbhUse> gate_up_basis, down_basis;
};

struct LayerWeights {
    WeightId input_norm, post_attention_norm;
    AttentionWeights attention;
    std::optional<IndexerWeights> indexer; // present on the 12 "full" layers only
    std::optional<WeightId> mlp_gate, mlp_up, mlp_down;
    std::optional<MoeWeights> moe;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::optional<qwen3_5::RpbhUse> token_basis;
    std::vector<LayerWeights> layers;
};

struct LoadOptions {
    std::filesystem::path artifact;
    std::optional<std::uint32_t> experts_per_token;
    ExpertResidency experts = ExpertResidency::Device;
    std::optional<std::uint64_t> expert_host_bytes;
    std::optional<std::uint64_t> expert_locked_bytes;
    ExpertPinning expert_pinning;
    std::vector<double> expert_split;
    std::vector<std::vector<std::uint64_t>> expert_counts;
    bool host_embedding = false;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }
    [[nodiscard]] bool expert_parallel() const noexcept { return !expert_owners_.empty(); }
    [[nodiscard]] std::span<const std::uint32_t> experts_held(std::size_t block,
                                                              std::size_t rank) const {
        return expert_owners_.at(block).at(rank);
    }
    [[nodiscard]] const ExpertOwners& expert_owners() const noexcept { return expert_owners_; }
    [[nodiscard]] std::span<const ExpertBanks> expert_banks() const noexcept {
        return expert_banks_;
    }
    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept;
    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept;
    [[nodiscard]] const std::vector<std::filesystem::path>& expert_files() const noexcept {
        return expert_files_;
    }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    [[nodiscard]] RpbhInput input_basis(const qwen3_5::RpbhUse& basis, std::size_t rank) const {
        return replicas_.rpbh_input(bound_, basis, rank);
    }
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, const LoadOptions&,
                                             DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    qwen3_5::AuxiliaryReplicas replicas_;
    FrontendResources resources_;
    InstanceInfo info_;
    ExpertResidency expert_residency_ = ExpertResidency::Device;
    ExpertOwners expert_owners_;
    std::vector<ExpertBanks> expert_banks_;
    std::vector<std::filesystem::path> expert_files_;
};

[[nodiscard]] bool is_xing4_1_flash(const artifact::Reader& reader);

[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

[[nodiscard]] std::vector<double> default_expert_split(const artifact::Reader& reader,
                                                       std::span<const std::uint64_t> free_bytes,
                                                       std::span<const double> speed,
                                                       std::optional<std::uint64_t> reserve = {},
                                                       bool host_embedding = false);

} // namespace ninfer::models::xing4_1_flash
