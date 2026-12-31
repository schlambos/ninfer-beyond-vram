#include "runtime/engine/xing4_1_flash_core.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/prefill_policy.h"
#include "runtime/engine/weight_source.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

} // namespace

bool is_xing4_1_flash_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    std::optional<artifact::Reader> reader;
    try {
        reader.emplace(path);
    } catch (const std::exception&) { return false; }
    return models::xing4_1_flash::is_xing4_1_flash(*reader);
}

ConstructedXing4_1Flash construct_xing4_1_flash(const EngineOptions& options,
                                                DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument(
            "Xing4.1-Flash sizes its own prefill steps; --prefill-stall-budget-ms applies to "
            "Qwen3.5-family models");
    }
    if (options.enable_vision) {
        throw std::invalid_argument("Xing4.1-Flash has no vision tower");
    }
    const SpeculativeOptions& speculative = options.speculative;
    if (speculative.backend != SpeculativeBackend::None) {
        throw std::invalid_argument(
            "Xing4.1-Flash ordinary generation does not enable draft-model backends; use plain "
            "generation or --lookup-ngram");
    }
    const bool lookup_disabled = [] {
        const char* e = std::getenv("NINFER_LOOKUP_DISABLE");
        return e && e[0] &&
               (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                std::strcmp(e, "on") == 0);
    }();
    runtime::LookupWidths lookups =
        runtime::lookup_widths(speculative, 7, Xing4_1FlashInstance::kCopyDrafts, "Xing4.1-Flash");
    if (lookup_disabled) {
        lookups.copies = 0;
        lookups.rows   = 0;
    }
    if (speculative.draft_tokens != 0) {
        throw std::invalid_argument(
            "Xing4.1-Flash: context lookup drafts take --lookup-draft-tokens");
    }
    if (speculative.draft_min_p.value_or(0.0F) != 0 ||
        speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_draft_tokens != 0 ||
        speculative.ngram_archive_bytes != 0 || speculative.proposal_head != ProposalHead::Auto ||
        speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument(
            "Xing4.1-Flash has no --adaptive-mtp, --draft-min-p, n-gram copy proposals or "
            "archive, --mtp-attention-window or proposal head");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        options.kv_cache != KvCacheStorage::Float16) {
        throw std::invalid_argument(
            "Xing4.1-Flash stores its compressed MLA KV latents in F16 (--kv-dtype bf16 or fp16)");
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument(
            "Xing4.1-Flash has no mapped misses, tail skip, prefill buffers or adaptive expert "
            "cache");
    }
    if (hybrid.route_bias != 0.0F || hybrid.route_bias_prompts) {
        throw std::invalid_argument(
            "Xing4.1-Flash preserves faithful routing and does not accept cache-favoring "
            "--expert-route-bias");
    }
    const bool hot = options.expert_placement == ExpertPlacement::Hot;
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 ||
         (!hybrid.routing_profile.empty() && !hot) || !hybrid.record_profile.empty())) {
        throw std::invalid_argument(
            "expert DMA shares, CPU threads and routing profiles require host or disk experts "
            "(--expert-residency host|disk), except a profile for --expert-placement hot");
    }
    const bool offload = options.expert_residency != ExpertResidency::Device;
    if (hot && (!options.tensor_parallel || offload)) {
        throw std::invalid_argument(
            "--expert-placement hot needs --tensor-parallel and the experts on the devices");
    }
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument(
            "Xing4.1-Flash runs on one device, or divides its routed experts over several with "
            "--tensor-parallel");
    }

    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_source(options));
    const auto text_cfg =
        models::xing4_1_flash::parse_text_config(reader.directory().component("text").config);
    inspect.complete();
    install_device_route_profile_for(options, device);

    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    models::xing4_1_flash::LoadOptions load{
        .artifact            = options.artifact_path,
        .experts_per_token   = hybrid.experts_per_token,
        .experts             = options.expert_residency,
        .expert_host_bytes   = options.hybrid_experts.host_bytes,
        .expert_locked_bytes = options.hybrid_experts.locked_bytes,
        .expert_pinning      = models::expert_pinning(options),
        .host_embedding      = options.embedding_residency == EmbeddingResidency::Host};
    if (options.tensor_parallel && !offload) {
        load.expert_split = options.tensor_split;
        if (load.expert_split.empty()) {
            load.expert_split = models::xing4_1_flash::default_expert_split(
                reader, rank_free_bytes(device), rank_copy_bandwidth(device),
                options.first_device_reserve_bytes, load.host_embedding);
        }
        if (hot) {
            const std::vector<std::size_t> widths(text_cfg.moe_layer_count(),
                                                  std::size_t(text_cfg.num_experts));
            load.expert_counts =
                models::placement_profile(hybrid.routing_profile, reader.base_artifact_id(),
                                          "xing4-1-flash", widths, reader.directory().expert_counts);
        }
    }
    auto model = models::xing4_1_flash::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    materialize.complete();

    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Xing4_1FlashInstance>(Xing4_1FlashInstance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path      = options.chat_template_path,
                                 .architecture            = models::Architecture::Xing4_1Flash,
                                 .vision_enabled          = false,
                                 .max_context             = options.max_context,
                                 .thinking_budget_message = options.thinking_budget_message}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::xing4_1_flash::ExecutorOptions executor;
    executor.image_blocks         = options.context_cache.host_cache_sharing.value();
    executor.max_context          = options.max_context;
    executor.sequences            = std::clamp<std::uint32_t>(options.max_concurrency, 1,
                                                              kMaximumConcurrency);
    executor.cuda_graphs          = resolve_cuda_graphs(options);
    executor.lookup_tokens        = lookups.rows;
    executor.shared_rows          = executor.sequences > 1 && lookups.rows != 0 ? 8 : 0;
    executor.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.expert_cache_bytes   = options.expert_cache_bytes;
    executor.expert_dma_share     = hybrid.dma_share;
    if (offload) { executor.expert_split = options.tensor_split; }
    executor.nvfp4_a4           = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads = hybrid.cpu_threads;
    executor.expert_disk        = {hybrid.mirror, hybrid.direct};

    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument(
            "Xing4.1-Flash applies its artifact YaRN scaling directly; omit runtime RoPE flags");
    }
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Xing4.1-Flash: --max-context %u exceeds native %u",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().base_artifact_id,
                                   "xing4-1-flash", widths, model->info().expert_counts);
    }
    executor.checkpoints = (options.context_cache.enabled || options.structured_output) &&
                           options.purpose == EnginePurpose::Generation;
    for (const std::uint32_t chunk : {1024u, 512u, 256u}) {
        executor.prefill_chunk = chunk;
        try {
            instance->executor =
                std::make_unique<models::xing4_1_flash::Executor>(*model, device, executor);
            break;
        } catch (const DeviceMemoryExhausted&) {
            device.activate_rank(0);
            if (chunk == 256) { throw; }
        }
    }
    device.synchronize();
    program.complete();

    {
        const auto planned = instance->executor->memory();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Xing4.1-Flash: pre-warm chunk %u, KV %.0f MiB (backed %.0f MiB), workspace %.0f MiB, "
            "expert cache %.0f MiB, banks %.0f MiB, free %.0f MiB",
            executor.prefill_chunk, double(planned.kv_bytes) / 1048576.0,
            double(planned.kv_backed_bytes) / 1048576.0,
            double(planned.workspace_bytes) / 1048576.0,
            double(planned.experts.cache_bytes) / 1048576.0,
            double(planned.experts.bank_bytes) / 1048576.0, double(free_bytes()) / 1048576.0);
    }
    {
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        instance->executor->warm_up();
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->free_after_startup = free_bytes();
    const std::string spans      = instance->executor->prompt_step() > executor.prefill_chunk
                                       ? " block by block in spans of " +
                                             std::to_string(instance->executor->prompt_step()) +
                                             " tokens"
                                       : std::string();
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Xing4.1-Flash: %u sequence(s), prompt chunks of %u tokens%s, F16 MLA+DSA KV %.0f MiB, "
        "workspace %.0f MiB%s",
        executor.sequences, executor.prefill_chunk, spans.c_str(),
        double(instance->executor->memory().kv_backed_bytes) / 1048576.0,
        double(instance->executor->memory().workspace_bytes) / 1048576.0,
        load.host_embedding ? ", token table in mapped host memory" : "");

    if (options.expert_residency != ExpertResidency::Device) {
        const auto memory            = instance->executor->memory().experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Xing4.1-Flash: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned expert sources %.0f MiB, "
            "expert sources in the files %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk ? "artifact files"
            : model->expert_file_bytes() > 0                  ? "pinned host memory and artifact files"
                                                              : "pinned host memory",
            double(memory.cache_bytes) / 1048576, memory.cache_slots, memory.banks,
            double(memory.bank_bytes) / 1048576, double(memory.metadata_bytes) / 1048576,
            double(memory.pinned_bytes) / 1048576, double(model->expert_pinned_bytes()) / 1048576,
            double(model->expert_file_bytes()) / 1048576, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Xing4.1-Flash: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu +
                           (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                              .c_str(),
            executor.expert_profile ? "from --expert-profile" : "by the first requests");
    }
    instance->record_profile = hybrid.record_profile;

    ConstructedXing4_1Flash out;
    const auto& stats          = model->storage_stats();
    out.load.architecture      = std::string(models::architecture_name(models::Architecture::Xing4_1Flash));
    out.load.model_name        = model->info().name;
    out.load.prefill_signature = "xing4-1-flash";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds             = seconds(start, Clock::now());
    out.load.upload_seconds           = stats.upload_seconds;
    out.load.artifact_bytes_read      = stats.read_bytes;
    out.load.host_to_device_bytes     = stats.h2d_bytes;
    out.load.peak_staging_bytes       = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes      = stats.pinned_bytes;
    out.load.device_object_count      = stats.device_object_count;
    out.load.host_object_count        = stats.host_object_count;
    out.load.rope                     = rope.summary;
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
