#pragma once

// Single-slot generation through the same SequenceCore as Xing4.1 and Raon.
#include "models/infix_v1/executor.h"
#include "ninfer/engine_options.h"
#include "runtime/engine/sequence_core.h"

namespace ninfer::runtime {

struct InfixV1Instance {
    static constexpr auto family = "infix_v1";
    using Executor = models::infix_v1::Executor;
    using Snapshot = models::infix_v1::SequenceSnapshot;
    using Image    = Snapshot;
    using Piece    = models::infix_v1::PromptPiece;

    std::string draft_identity() const {
        return executor->draft_tokens() ? "-swa-bf16-v2-dflash2" : "-swa-bf16-v2";
    }
    std::uint64_t draft_bytes() const { return executor->memory().drafter_bytes; }

    std::unique_ptr<models::infix_v1::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<Executor> executor;
    std::uint32_t capacity;
    std::size_t free_after_weights = 0, free_after_startup = 0;
    std::filesystem::path record_profile;
};

struct ConstructedInfixV1 {
    std::unique_ptr<InfixV1Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

bool is_infix_v1_artifact(const std::filesystem::path& path);
ConstructedInfixV1 construct_infix_v1(const EngineOptions& options, DeviceContext& device);
using InfixV1Core = SequenceCore<InfixV1Instance>;

} // namespace ninfer::runtime
