#include "runtime/engine/infix_v1_core.h"

#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/contract/lookup_draft.h"

#include <algorithm>
#include <chrono>
#include <set>
#include <stdexcept>
#include <variant>

namespace ninfer::runtime {

bool is_infix_v1_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    try {
        const artifact::Reader reader(path);
        const auto& components = reader.directory().components;
        const auto text = components.find("text");
        return text != components.end() &&
               text->second.config.at("architectures") ==
                   artifact::Json::array({"InfixV1ForCausalLM"});
    } catch (const std::exception&) { return false; }
}

// Adapted from construct_raon1: the artifact owns the frontend resources, and the
// executor owns both the BF16 sequence and the ExpertDelivery cache.
ConstructedInfixV1 construct_infix_v1(const EngineOptions& options, DeviceContext& device) {
    namespace ix = models::infix_v1;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (options.enable_vision || options.tensor_parallel || device.size() != 1) {
        throw std::invalid_argument("InfiX-V1 is text-only and runs on one GPU");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 || options.kv_page_budget_mib ||
        options.rope_yarn || options.rope_yarn_factor > 1 || options.rope_scaling_factor > 1) {
        throw std::invalid_argument("InfiX-V1 requires fixed BF16 KV and native RoPE");
    }
    const auto& spec = options.speculative;
    const bool draft = spec.backend == SpeculativeBackend::DFlash2;
    if ((!draft && (spec.backend != SpeculativeBackend::None || spec.draft_tokens ||
                    !spec.draft_model.empty())) || (draft && spec.draft_model.empty()) ||
        spec.draft_tokens > 7 || spec.ngram_draft_tokens) {
        throw std::invalid_argument("InfiX-V1 supports --lookup-ngram and --spec dflash2 "
                                    "--draft-model PATH with up to 7 drafts");
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.experts_per_token || hybrid.route_bias || hybrid.mapped_misses ||
        hybrid.tail_skip_rank || hybrid.dma_share || hybrid.cpu_threads || hybrid.prefill_buffers ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("InfiX-V1 requires native routing and staged GPU experts");
    }

    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path);
    inspect.complete();
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    ix::LoadOptions load{
        .artifact            = options.artifact_path,
        .experts             = options.expert_residency,
        .expert_host_bytes   = hybrid.host_bytes,
        .expert_locked_bytes = hybrid.locked_bytes,
        .host_embedding      = options.embedding_residency == EmbeddingResidency::Host,
    };
    auto model = ix::load_model(options.artifact_path, device, load, &options.startup_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const auto free_after_weights = free_bytes();
    const auto& config = model->config();
    if (!options.max_context || options.max_context > config.max_position_embeddings) {
        throw std::invalid_argument("InfiX-V1 context must fit the native position range");
    }
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto frontend = models::qwen3_5::make_frontend(
        model->resources(), {.chat_template_path = options.chat_template_path,
                             .architecture = models::Architecture::InfixV1,
                             .vision_enabled = false, .max_context = options.max_context});
    frontend_phase.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    ix::ExecutorOptions exec;
    exec.max_context = options.max_context;
    exec.max_logit_rows = ix::Executor::kMaxLogitRows;
    exec.prefill_chunk = options.prefill_chunk ? options.prefill_chunk : 2048;
    exec.prefill_chunk = std::min(exec.prefill_chunk, exec.max_context);
    exec.cuda_graphs = resolve_cuda_graphs(options);
    exec.lookup_tokens = lookup_widths(spec, 7, SpeculativeOptions::kAutomaticLookupDraftTokens,
                                       "InfiX-V1").copies;
    exec.draft_tokens = draft ? (spec.draft_tokens ? spec.draft_tokens : 7) : 0;
    exec.draft_model = spec.draft_model;
    if (exec.cuda_graphs) { exec.expert_keep_free_bytes = 512ULL << 20; }
    exec.checkpoints = options.context_cache.enabled && options.purpose == EnginePurpose::Generation;
    exec.expert_cache_bytes = options.expert_cache_bytes;
    exec.expert_disk = {hybrid.mirror, hybrid.direct};
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(), config.num_experts);
        exec.expert_profile = models::expert_profile(hybrid.routing_profile,
            model->info().base_artifact_id, "infix_v1", widths, model->info().expert_counts);
    }
    auto executor = std::make_unique<ix::Executor>(*model, device, exec);
    device.synchronize();
    program.complete();
    const auto mem = executor->memory();
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "InfiX-V1: BF16 KV %.0f MiB, prompt chunk %u, expert cache %u slots, "
                       "%u banks, pinned experts %.0f MiB, file experts %.0f MiB, "
                       "DFlash2 %u (%.0f MiB), lookup %u, graphs %s",
                       double(mem.kv_bytes) / 1048576, exec.prefill_chunk, mem.experts.cache_slots,
                       mem.experts.banks, double(model->expert_pinned_bytes()) / 1048576,
                       double(model->expert_file_bytes()) / 1048576, exec.draft_tokens,
                       double(mem.drafter_bytes) / 1048576, exec.lookup_tokens,
                       exec.cuda_graphs ? "on" : "off");

    ConstructedInfixV1 out;
    const auto& stats = model->storage_stats();
    out.load.architecture = models::architecture_name(models::Architecture::InfixV1);
    out.load.model_name = model->info().name;
    out.load.prefill_signature = InfixV1Instance::family;
    out.load.load_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    out.load.upload_seconds = stats.upload_seconds;
    out.load.artifact_bytes_read = stats.read_bytes;
    out.load.host_to_device_bytes = stats.h2d_bytes;
    out.load.peak_staging_bytes = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes = stats.pinned_bytes;
    out.load.device_object_count = stats.device_object_count;
    out.load.host_object_count = stats.host_object_count;
    out.load.rope.native_context = config.max_position_embeddings;
    auto& metadata = out.model_metadata;
    metadata.model_id = out.load.model_name;
    metadata.vocab_size = config.vocab_size;
    metadata.embedding_size = config.hidden_size;
    metadata.native_context = config.max_position_embeddings;
    std::set<std::string> formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (!tensor) { continue; }
        std::uint64_t elements = 1;
        for (auto dimension : tensor->shape) { elements *= dimension; }
        metadata.parameters += elements;
        metadata.weight_bytes += tensor->bytes;
        formats.emplace(tensor->format);
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    for (const auto& format : formats) {
        if (!metadata.weights_id.empty()) { metadata.weights_id += "+"; }
        metadata.weights_id += format;
    }
    out.instance = std::make_unique<InfixV1Instance>(InfixV1Instance{
        .model = std::move(model), .frontend = std::move(frontend),
        .executor = std::move(executor), .capacity = options.max_context,
        .free_after_weights = free_after_weights, .free_after_startup = free_bytes(),
        .record_profile = hybrid.record_profile});
    return out;
}

} // namespace ninfer::runtime
