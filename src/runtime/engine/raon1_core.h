#pragma once

// The Engine core of a KRAFTON Raon-1 Mini (Raon1MiniForCausalLM) artifact. The model family
// has its own load and execution (models/raon1) and plugs into SequenceCore<Raon1Instance> for
// scheduling, context-image caching, DFlash2 speculative verification, and causal scoring.
// Adapted from runtime/engine/flint_core.h and runtime/engine/muse_glimmer_core.h.

#include "core/device.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/raon1/executor.h"
#include "models/raon1/model.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/sequence_core.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::runtime {

struct Raon1Instance {
    static constexpr auto family = "raon1";
    using Executor               = models::raon1::Executor;
    using Snapshot               = models::raon1::SequenceSnapshot;
    using Image                  = models::raon1::SequenceImage;
    using Piece                  = models::raon1::PromptPiece;

    // Context-image identity carries the request's reasoning-effort steering alpha (encoded in
    // SequenceImage::lora) so states computed under different effort alphas never collide.
    using ImageHeader = LoraImageHeader<Image>;

    // Part of the context image profile (context_image_profile): a prefix cache file or session slot
    // written under another layout of the same size must not load. "-raon-kvblocks-v1": with
    // --host-cache-sharing an image starts with the MLA rows of its whole 1,024-position blocks,
    // block after block (models/raon1/image_layout.h); earlier builds advertised the shared-page
    // profile but wrote the layer-major planes after the RDA state.
    std::string draft_identity() const {
        std::string identity = executor && executor->draft_tokens() > 0 ? "-dflash2" : "";
        if (executor && executor->options().image_blocks) { identity += "-raon-kvblocks-v1"; }
        return identity;
    }

    // DFlash2 loads through the model binder; its device bytes are already in device_bytes(0).
    std::uint64_t draft_bytes() const { return 0; }

    std::unique_ptr<models::raon1::Model> model;
    std::pair<std::uint32_t, std::uint32_t> costly_drafts{1, 0};
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    std::filesystem::path record_profile;
    // Causal scoring (SequenceCore::score / ninfer-perplexity) runs unsteered (alpha = 0.0),
    // matching KRAFTON's llama-perplexity.
    std::vector<float> default_lora{0.0F};
    std::array<std::uint64_t, 2> default_lora_key{};
};

struct ConstructedRaon1 {
    std::unique_ptr<Raon1Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_raon1_artifact(const std::filesystem::path& path);
[[nodiscard]] bool raon1_host_embedding(const std::filesystem::path& path);
[[nodiscard]] ConstructedRaon1 construct_raon1(const EngineOptions& options, DeviceContext& device);

using Raon1Core = SequenceCore<Raon1Instance>;

} // namespace ninfer::runtime
