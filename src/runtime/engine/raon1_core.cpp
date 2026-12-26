#include "runtime/engine/raon1_core.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "models/expert_profile.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/weight_values.h"

#include <algorithm>
#include <chrono>
#include <set>
#include <stdexcept>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

} // namespace

bool is_raon1_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    try {
        const artifact::Reader reader(path);
        return models::raon1::is_raon1(reader);
    } catch (const std::exception&) { return false; }
}

bool raon1_host_embedding(const std::filesystem::path& path) {
    const artifact::Reader reader(path);
    return models::raon1::host_embedding_suits(reader);
}

ConstructedRaon1 construct_raon1(const EngineOptions& options, DeviceContext& device) {
    namespace rn     = models::raon1;
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Raon-1 sizes its own prefill steps; "
                                    "--prefill-stall-budget-ms applies to Qwen3.5-family models");
    }
    if (options.enable_vision) { throw std::invalid_argument("Raon-1 Mini is text-only"); }
    if (options.tensor_parallel || device.size() != 1) {
        throw std::invalid_argument("Raon-1 Mini runs on a single GPU");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        options.kv_cache != KvCacheStorage::Float16) {
        throw std::invalid_argument("Raon-1 Mini keeps full 16-bit BF16 compressed MLA KV "
                                    "(--kv-dtype bf16 only)");
    }
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("Raon-1 Mini uses NoPE MLA and takes no RoPE scaling");
    }

    const SpeculativeOptions& speculative = options.speculative;
    const bool dflash2                    = speculative.backend == SpeculativeBackend::DFlash2;
    if (speculative.backend != SpeculativeBackend::None && !dflash2) {
        throw std::invalid_argument("Raon-1 Mini drafts with its official DFlash2 drafter "
                                    "(--spec dflash2) or by context lookup (--lookup-ngram)");
    }
    const std::uint32_t lookup_drafts = runtime::lookup_round_width(
        speculative, 7, SpeculativeOptions::kAutomaticLookupDraftTokens, "Raon-1 Mini");
    if (!dflash2 && speculative.draft_tokens != 0) {
        throw std::invalid_argument("Raon-1 Mini: --draft-tokens sizes DFlash2 rounds; "
                                    "context lookup takes --lookup-draft-tokens");
    }
    if ((speculative.draft_min_p.value_or(0.0F) != 0 && !dflash2) ||
        speculative.mtp_attention_window.value_or(0) != 0 ||
        (speculative.ngram_draft_tokens != 0 && !dflash2) ||
        speculative.ngram_archive_bytes != 0 || speculative.draft_experts ||
        !speculative.draft_model.empty() ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.mtp_policy == MtpDraftPolicy::Adaptive && !dflash2)) {
        throw std::invalid_argument("Raon-1 Mini supports --spec dflash2, --draft-min-p, "
                                    "--adaptive-mtp, and --lookup-ngram");
    }

    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("Raon-1 Mini does not use mapped misses, tail skip, "
                                    "prefill buffers, or legacy adaptive cache flags");
    }
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 || !hybrid.routing_profile.empty() ||
         !hybrid.record_profile.empty())) {
        throw std::invalid_argument("expert DMA shares, CPU threads, and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk)");
    }
    check_expert_route_bias(options);

    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_values(options));
    inspect.complete();
    if (dflash2 && !rn::has_dflash2(reader)) {
        throw std::invalid_argument("--spec dflash2: artifact carries no Raon-1 DFlash2 drafter");
    }
    install_device_route_profile_for(options, device);

    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    rn::LoadOptions load{
        .artifact            = options.artifact_path,
        .dflash2             = dflash2,
        .host_embedding      = options.embedding_residency == EmbeddingResidency::Host,
        .experts             = options.expert_residency,
        .expert_host_bytes   = hybrid.host_bytes,
        .expert_locked_bytes = hybrid.locked_bytes,
        .expert_pinning      = models::expert_pinning(options),
    };
    auto model = rn::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    materialize.complete();

    const std::uint32_t most_drafts =
        dflash2 ? std::min<std::uint32_t>(7U, model->dflash2_config().block_size - 1) : 0U;
    const std::uint32_t draft_tokens =
        speculative.draft_tokens != 0 ? speculative.draft_tokens : most_drafts;
    if (dflash2 && (draft_tokens == 0 || draft_tokens > most_drafts)) {
        throw std::invalid_argument("Raon-1 Mini verifies 1 to " + std::to_string(most_drafts) +
                                    " DFlash2 drafts a round (--draft-tokens)");
    }

    const auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    std::uint64_t drafter_bytes = 0;
    std::set<const void*> counted;
    for (const auto& weight : model->weight_data()) {
        if (!weight.name.starts_with("dflash2/")) { continue; }
        for (const auto& part : weight.view.parts) {
            if (counted.insert(part.parent->data).second) {
                drafter_bytes += part.parent->geometry.bytes;
            }
        }
    }

    const rn::TextConfig text_cfg = model->config();
    const float default_effort_alpha =
        text_cfg.resolve_effort_alpha(std::nullopt, /*enable_thinking=*/true);

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Raon1Instance>(Raon1Instance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(),
            {.chat_template_path   = options.chat_template_path,
             .architecture         = models::Architecture::Raon1,
             .vision_enabled       = false,
             .max_context          = options.max_context,
             .effort_alpha_fn      = [text_cfg](std::optional<ReasoningEffort> effort,
                                           bool thinking) -> float {
                 return text_cfg.resolve_effort_alpha(effort, thinking);
             },
             .effort_default_alpha = default_effort_alpha}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    rn::ExecutorOptions executor;
    executor.image_blocks              = options.context_cache.host_cache_sharing.value();
    executor.max_context               = options.max_context;
    executor.sequences                 = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs               = resolve_cuda_graphs(options, !model->expert_banks().empty());
    executor.draft_tokens              = draft_tokens;
    executor.lookup_tokens             = lookup_drafts;
    executor.dflash2                   = dflash2;
    executor.kv_cache                  = KvCacheStorage::BFloat16;
    executor.kv_page_budget_bytes      = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.expert_cache_bytes        = options.expert_cache_bytes;
    executor.expert_dma_share          = hybrid.dma_share;
    executor.expert_cpu_threads        = hybrid.cpu_threads;
    executor.expert_route_bias         = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.expert_disk               = {hybrid.mirror, hybrid.direct};
    executor.checkpoints =
        options.context_cache.enabled && options.purpose == EnginePurpose::Generation;

    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile = models::expert_profile(
            hybrid.routing_profile, model->info().base_artifact_id, "raon1", widths,
            model->info().expert_counts);
    }

    const std::uint32_t widest =
        options.prefill_chunk != 0 ? std::clamp<std::uint32_t>(options.prefill_chunk, 256, 2048)
                                   : 512U;
    for (std::uint32_t chunk = widest;; chunk = std::max(256U, chunk / 2)) {
        executor.prefill_chunk = chunk;
        try {
            instance->executor = std::make_unique<rn::Executor>(*model, device, executor);
            break;
        } catch (const rn::InsufficientMemory&) {
            if (chunk <= 256) { throw; }
        }
    }
    device.synchronize();
    program.complete();
    {
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        instance->executor->warm_up();
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->free_after_startup = free_bytes();
    instance->record_profile     = hybrid.record_profile;

    const auto memory = instance->executor->memory();
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Raon-1 Mini: %u sequence(s), prompt chunks of %u tokens, BF16 MLA KV %.0f MiB%s, "
        "workspace %.0f MiB%s",
        executor.sequences, executor.prefill_chunk, double(memory.kv_bytes) / 1048576.0,
        memory.kv_grows ? " max (elastic beside expert cache)" : "",
        double(memory.workspace_bytes) / 1048576.0,
        load.host_embedding ? ", token table in mapped host memory" : "");

    if (options.expert_residency != ExpertResidency::Device) {
        const auto& em               = memory.experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Raon-1 Mini: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned sources %.0f MiB, file sources %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk ? "artifact files"
            : model->expert_file_bytes() > 0                 ? "pinned host memory and artifact files"
                                                             : "pinned host memory",
            double(em.cache_bytes) / 1048576.0, em.cache_slots, em.banks,
            double(em.bank_bytes) / 1048576.0, double(em.metadata_bytes) / 1048576.0,
            double(em.pinned_bytes) / 1048576.0, double(model->expert_pinned_bytes()) / 1048576.0,
            double(model->expert_file_bytes()) / 1048576.0, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Raon-1 Mini: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu +
                           (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                              .c_str(),
            executor.expert_profile ? (hybrid.routing_profile.empty() ? "from model profile"
                                                                      : "from --expert-profile")
                                    : "by first requests");
    }
    if (dflash2) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Raon-1 Mini: DFlash2 drafter, up to %u drafts a round%s; weights %.0f MiB, "
            "ring, features and workspace %.0f MiB",
            draft_tokens, lookup_drafts != 0 ? " where no context lookup matches" : "",
            double(drafter_bytes) / 1048576.0, double(memory.drafter_bytes) / 1048576.0);
    }

    ConstructedRaon1 out;
    const auto& stats         = model->storage_stats();
    out.load.architecture     = std::string(models::architecture_name(models::Architecture::Raon1));
    out.load.model_name       = model->info().name;
    out.load.prefill_signature = "raon1";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds          = std::chrono::duration<double>(Clock::now() - start).count();
    out.load.upload_seconds        = stats.upload_seconds;
    out.load.artifact_bytes_read   = stats.read_bytes;
    out.load.host_to_device_bytes  = stats.h2d_bytes;
    out.load.peak_staging_bytes    = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes   = stats.pinned_bytes;
    out.load.device_object_count   = stats.device_object_count;
    out.load.host_object_count     = stats.host_object_count;
    out.load.rope.native_context   = model->config().max_position_embeddings;

    const auto& config                = model->config();
    out.model_metadata.model_id       = out.load.model_name;
    out.model_metadata.vocab_size     = config.vocab_size;
    out.model_metadata.embedding_size = config.hidden_size;
    out.model_metadata.native_context = config.max_position_embeddings;
    std::set<std::string> tensor_formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor == nullptr) { continue; }
        std::uint64_t elements = 1;
        for (const auto dimension : tensor->shape) { elements *= dimension; }
        out.model_metadata.parameters += elements;
        out.model_metadata.weight_bytes += tensor->bytes;
        tensor_formats.emplace(tensor->format);
    }
    for (const auto& format : tensor_formats) {
        if (!out.model_metadata.weights_id.empty()) { out.model_metadata.weights_id += "+"; }
        out.model_metadata.weights_id += format;
    }
    instance->model = std::move(model);
    out.instance    = std::move(instance);
    return out;
}

} // namespace ninfer::runtime
