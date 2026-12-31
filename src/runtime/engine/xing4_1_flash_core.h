#pragma once

// The Engine core of a XingChen-AGI Xing4.1-Flash (Xing4_1FlashForCausalLM) artifact.
// Ported and adapted from runtime/engine/hy4_flash_core.h and runtime/engine/flint_core.h.

#include "core/device.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/xing4_1_flash/executor.h"
#include "models/xing4_1_flash/model.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "runtime/engine/sequence_core.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace ninfer::runtime {

struct Xing4_1FlashInstance {
    static constexpr auto family        = "xing4-1-flash";
    static constexpr bool kFloat16Cache = true;
    static constexpr std::uint32_t kCopyDrafts = SpeculativeOptions::kNarrowLookupDraftTokens;

    using Executor = models::xing4_1_flash::Executor;
    using Snapshot = models::xing4_1_flash::SequenceSnapshot;
    using Image    = models::xing4_1_flash::SequenceImage;
    using Piece    = models::xing4_1_flash::PromptPiece;

    std::string draft_identity() const {
        return executor && executor->options().image_blocks ? "-xing41-kvblocks-v1" : std::string();
    }

    std::uint64_t draft_bytes() const { return 0; }

    std::unique_ptr<models::xing4_1_flash::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity         = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    std::filesystem::path record_profile;
};

struct ConstructedXing4_1Flash {
    std::unique_ptr<Xing4_1FlashInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_xing4_1_flash_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedXing4_1Flash construct_xing4_1_flash(const EngineOptions& options,
                                                              DeviceContext& device);

using Xing4_1FlashCore = SequenceCore<Xing4_1FlashInstance>;

} // namespace ninfer::runtime
