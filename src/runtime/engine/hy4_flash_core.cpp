#include "runtime/engine/hy4_flash_core.h"
#include "models/hy4_flash/dfly21.h"
#include "models/hy4_flash/dfly21_controller.h"
#include "models/hy4_flash/ready_first_t4_binding.h"
#include "runtime/engine/prefill_policy.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/prompt_steps.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/host_copy.h"
#include "core/pinned_memory.h"
#include "core/route_trace.h"
#include "core/route_trace_step.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/contract/draft_sampling.h"
#include "runtime/contract/mtp_adaptive.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/grammar_masks.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/bad_words_rewind.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/session_slots.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/numerical_failure.h"
#include "runtime/engine/worker_fault.h"
#include "runtime/engine/worker_recovery.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_values.h"
#include "text/structured_output.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

bool request_error(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const RequestError&) { return true; } catch (const std::invalid_argument&) {
        return true;
    } catch (const text::GrammarViolation&) {
        // Raised by the output policy before anything of the round is committed.
        return true;
    } catch (...) {}
    return false;
}

} // namespace

bool is_hy4_flash_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    std::optional<artifact::Reader> reader;
    try {
        reader.emplace(path);
    } catch (const std::exception&) { return false; }
    if (models::hy4_flash::is_engram_table_artifact(*reader)) {
        throw std::invalid_argument(path.string() +
                                    " is a Hy4-Flash Engram table, not a model; pass it with "
                                    "--ngram-table next to the model");
    }
    return models::hy4_flash::is_hy4_flash(*reader);
}

namespace {
// T6: RAII withdrawal of an offered RouteTrace. Until dismissed, destructor withdraws the
// process-global offer and marks the trace aborted so a failed constructor never leaves a
// live global offer or a Complete-looking partial trace behind.
struct TraceOfferGuard {
    std::shared_ptr<RouteTrace> trace;
    bool dismissed = false;
    explicit TraceOfferGuard(std::shared_ptr<RouteTrace> t)
        : trace(std::move(t)) {
        RouteTrace::offer(trace);
    }
    ~TraceOfferGuard() {
        RouteTrace::withdraw_offer();
        if (!dismissed && trace) { trace->abort(); }
    }
    void dismiss() {
        RouteTrace::withdraw_offer();
        dismissed = true;
    }
};
} // namespace

ConstructedHy4Flash construct_hy4_flash(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Hy4-Flash sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    if (options.enable_vision) { throw std::invalid_argument("Hy4-Flash has no vision tower"); }
    const SpeculativeOptions& speculative = options.speculative;
    if (speculative.backend != SpeculativeBackend::None) {
        throw std::invalid_argument("Hy4-Flash drafts by context lookup (--lookup-ngram)");
    }
    // A context lookup's drafts a round: lifted to 23 (Q <= 24) to match exp/v2-kernels decode
    // graph buckets {1..8, 10, 12, 16, 24} and post-DFly verified copy extensions.
    const std::uint32_t lookup_drafts = runtime::lookup_round_width(
        speculative, 23, SpeculativeOptions::kNarrowLookupDraftTokens, "Hy4-Flash");
    std::filesystem::path dfly_model_path;
    std::uint32_t dfly_drafts = 0;
    const bool dfly_chain_en = [] {
        const char* e = std::getenv("NINFER_HY4_DFLY_CHAIN");
        return e && e[0] &&
               (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                std::strcmp(e, "on") == 0);
    }();
    if (const char* env = std::getenv("NINFER_HY4_DFLY_MODEL"); env && env[0]) {
        dfly_model_path = env;
        const std::uint32_t dfly_cap_max = dfly_chain_en ? 14U : 7U;
        dfly_drafts     = speculative.draft_tokens != 0 ? speculative.draft_tokens : dfly_cap_max;
        if (const char* de = std::getenv("NINFER_HY4_DFLY_DRAFT"); de && de[0]) {
            const long v = std::strtol(de, nullptr, 10);
            if (v >= 1 && v <= long(dfly_cap_max)) { dfly_drafts = std::uint32_t(v); }
        }
        if (dfly_drafts > dfly_cap_max) {
            throw std::invalid_argument("Hy4-Flash DFly2.1 supports at most " +
                                        std::to_string(dfly_cap_max) + " draft tokens");
        }
    } else if (speculative.draft_tokens != 0) {
        throw std::invalid_argument("Hy4-Flash has no drafter for --draft-tokens; set "
                                    "NINFER_HY4_DFLY_MODEL or use --lookup-draft-tokens");
    }
    if (speculative.draft_min_p.value_or(0.0F) != 0 ||
        speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_draft_tokens != 0 ||
        speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head != ProposalHead::Auto ||
        speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument("Hy4-Flash has no --adaptive-mtp, --draft-min-p, n-gram copy "
                                    "proposals or archive, --mtp-attention-window or proposal head");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        options.kv_cache != KvCacheStorage::Float16) {
        throw std::invalid_argument("Hy4-Flash stores its compressed MLA KV latents in F16 "
                                    "(--kv-dtype bf16 or fp16 only)");
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.expert_fxs && (options.expert_residency != ExpertResidency::Host ||
            hybrid.lock_cache || hybrid.routing_profile.empty() || options.tensor_parallel)) {
        throw std::invalid_argument("Hy4-Flash FXS requires single-GPU host experts, --expert-profile and no lock");
    }
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("Hy4-Flash has no mapped misses, tail skip, prefill buffers or "
                                    "adaptive expert cache (Qwen3.8-Flash-Next options)");
    }
    const bool hot = options.expert_placement == ExpertPlacement::Hot;
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 ||
         (!hybrid.routing_profile.empty() && !hot) || !hybrid.record_profile.empty())) {
        throw std::invalid_argument("expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk), except "
                                    "a profile for --expert-placement hot");
    }
    if (hot && !options.tensor_parallel) {
        throw std::invalid_argument("--expert-placement needs --tensor-parallel");
    }
    check_expert_route_bias(options);
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Hy4-Flash runs on one device, or divides its routed experts over "
                                    "several with --tensor-parallel");
    }
    const NgramTableOptions& table = options.ngram_table;
    const NgramTableOptions defaults;
    if (table.disabled &&
        (!table.path.empty() || table.residency != defaults.residency || table.io != defaults.io ||
         table.ram_budget_bytes || !table.hot_profile.empty() || table.lock ||
         table.io_depth != defaults.io_depth || table.dedupe != defaults.dedupe ||
         table.read_ahead != defaults.read_ahead)) {
        throw std::invalid_argument("--no-ngram-table excludes the other n-gram table options");
    }
    if (table.residency != NgramResidency::RamHot && !table.hot_profile.empty()) {
        throw std::invalid_argument(
            "--ngram-hot-profile belongs to --ngram-residency ram-hot");
    }
    if (table.residency == NgramResidency::Ram && table.ram_budget_bytes) {
        throw std::invalid_argument("--ngram-ram-mib needs --ngram-residency disk or ram-hot");
    }
    if (table.lock && table.residency == NgramResidency::Disk) {
        throw std::invalid_argument("--ngram-lock needs --ngram-residency ram or ram-hot");
    }
    if (table.io_depth == 0 || table.io_depth > 1024) {
        throw std::invalid_argument("--ngram-io-depth takes 1..1024 reads");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_values(options));
    const auto text_cfg =
        models::hy4_flash::parse_text_config(reader.directory().component("text").config);
    std::optional<models::hy4_flash::EngramTableSource> engram_src;
    std::vector<std::uint32_t> hot_rows;
    if (text_cfg.engram.enabled() && !table.disabled) {
        const bool ram_hot = table.residency == NgramResidency::RamHot;
        engram_src         = models::hy4_flash::engram_table_source(
            reader, options.artifact_path, text_cfg, table.path,
            ram_hot && table.hot_profile.empty());
        if (ram_hot && !table.hot_profile.empty()) {
            hot_rows = models::qwen4_exp::read_ngram_profile(table.hot_profile).rows;
        } else if (ram_hot && engram_src->hot_profile) {
            hot_rows = std::move(engram_src->hot_profile->rows);
        } else if (ram_hot) {
            throw std::invalid_argument("--ngram-residency ram-hot needs a profile in the Engram "
                                        "table artifact or --ngram-hot-profile PATH");
        }
    }
    inspect.complete();
    install_device_route_profile_for(options, device);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    models::hy4_flash::LoadOptions load{.artifact          = options.artifact_path,
                                        .experts_per_token = hybrid.experts_per_token,
                                        .experts           = options.expert_residency,
                                        .expert_host_bytes = options.hybrid_experts.host_bytes,
                                        .expert_pinning = {hybrid.routing_profile, options.expert_cache_bytes},
                                        .load_engram       = !table.disabled,
                                        .engram_table      = table.path};
    if (options.tensor_parallel) {
        load.expert_split = options.tensor_split;
        if (load.expert_split.empty()) {
            load.expert_split = models::hy4_flash::default_expert_split(
                reader, rank_free_bytes(device), rank_copy_bandwidth(device));
        }
        if (hot) {
            const std::vector<std::size_t> widths(text_cfg.moe_layer_count(),
                                                  std::size_t(text_cfg.num_experts));
            load.expert_counts =
                models::placement_profile(hybrid.routing_profile, reader.artifact_id(), "hy4-flash",
                                          widths, reader.directory().expert_counts);
        }
    }
    auto model = models::hy4_flash::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Hy4FlashInstance>(Hy4FlashInstance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path = options.chat_template_path,
                                 .architecture       = models::Architecture::Hy4Flash,
                                 .vision_enabled     = false,
                                 .max_context        = options.max_context}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    // T6: --route-trace. One sequence, one GPU, experts off the GPU: the recorder publishes one
    // route row per (token, expert) pair and CUPTI activity of the whole process.
    std::shared_ptr<RouteTrace> route_trace;
    if (!hybrid.route_trace.empty()) {
        if (options.max_concurrency != 1 || device.size() != 1 || options.tensor_parallel ||
            options.expert_residency == ExpertResidency::Device) {
            throw std::invalid_argument("--route-trace needs one sequence, one GPU and host or "
                                        "disk experts");
        }
        if (text_cfg.top_k_experts == 0 || text_cfg.top_k_experts > route_trace_v3::kMaxRouteIds ||
            text_cfg.num_experts == 0) {
            throw std::invalid_argument("--route-trace: this artifact's routed experts per token "
                                        "are outside what a route record holds (1..16)");
        }
        RouteTrace::Schema schema;
        schema.top_k   = text_cfg.top_k_experts;
        schema.layers  = text_cfg.moe_layer_count();
        schema.experts = text_cfg.num_experts;
        // NINFER_ROUTE_TRACE_ACTIVITY=0 records routes, steps and requests without CUPTI.
        const char* activity = std::getenv("NINFER_ROUTE_TRACE_ACTIVITY");
        schema.activity = !(activity && std::strcmp(activity, "0") == 0);
        route_trace = std::make_shared<RouteTrace>(hybrid.route_trace, schema);
    }
    // Offers route_trace to the expert delivery built inside Executor; withdrawn on every exit.
    std::unique_ptr<TraceOfferGuard> trace_offer;
    if (route_trace) { trace_offer = std::make_unique<TraceOfferGuard>(route_trace); }
    models::hy4_flash::ExecutorOptions executor;
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    executor.max_context               = options.max_context;
    executor.sequences                 = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs               = resolve_cuda_graphs(options, !model->expert_banks().empty());
    executor.dfly_model_path           = dfly_model_path;
    executor.dfly_max_draft =
        (dfly_chain_en && dfly_drafts > 0U && dfly_drafts <= 7U) ? 14U : dfly_drafts;
    const bool post_dfly_ext_en = [] {
        const char* e = std::getenv("NINFER_HY4_POST_DFLY_LOOKUP");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();
    const std::uint32_t max_verify_cap = [&]() -> std::uint32_t {
        if (dfly_drafts == 0 || (!post_dfly_ext_en && !dfly_chain_en)) { return 0U; }
        if (const char* e = std::getenv("NINFER_HY4_MAX_VERIFY_DRAFTS"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 31) { return std::uint32_t(v); }
        }
        return 15U; // Q <= 16 (buckets T=12, T=16; avoids T=24 29 MiB graph & early-reject waste)
    }();
    executor.draft_tokens              = std::max({lookup_drafts, dfly_drafts, max_verify_cap});
    executor.expert_cache_bytes        = options.expert_cache_bytes;
    executor.expert_dma_share          = hybrid.dma_share;
    executor.expert_fxs                = hybrid.expert_fxs;
    executor.lock_primed               = hybrid.lock_cache;
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads        = hybrid.cpu_threads;
    executor.expert_route_bias         = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.expert_disk               = {hybrid.mirror, hybrid.direct};
    executor.expert_disk.cold_direct   = hybrid.expert_direct_io;
    if (engram_src) {
        executor.engram_table  = engram_src->layout;
        executor.engram_format = engram_src->row_format;
        executor.engram_read   = {
              .residency    = table.residency,
              .io           = table.io,
              .budget_bytes = table.ram_budget_bytes.value_or([&]() -> std::uint64_t {
                  if (table.residency == NgramResidency::RamHot) { return std::uint64_t{4} << 30U; }
                  if (const char* e = std::getenv("NINFER_ENGRAM_CACHE_MIB"); e && e[0]) {
                      const unsigned long long mb = std::strtoull(e, nullptr, 10);
                      if (mb > 0 && mb <= 4096) { return std::uint64_t(mb) << 20U; }
                  }
                  return 0;
              }()),
              .hot_rows  = std::move(hot_rows),
              .lock      = table.lock,
              .depth     = table.io_depth,
              .dedupe    = table.dedupe,
              .zero_rows = options.memory_plan};
    }
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("Hy4-Flash takes no runtime rotation scaling");
    }
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Hy4-Flash: --max-context %u is past the %u positions it was trained on",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().artifact_id, "hy4-flash",
                                   widths, model->info().expert_counts);
    }
    executor.checkpoints = (options.context_cache.enabled || options.structured_output) &&
                           options.purpose == EnginePurpose::Generation;
    // Mistral 5's workspace ceiling, retaining Hy4's supported fallback sizes.
    for (const std::uint32_t chunk : {2048u, 1024u, 512u}) {
        if (options.prefill_chunk && chunk > std::max(512u, options.prefill_chunk)) { continue; }
        executor.prefill_chunk = chunk;
        try {
            instance->executor =
                std::make_unique<models::hy4_flash::Executor>(*model, device, executor);
            break;
        } catch (const models::hy4_flash::InsufficientMemory&) {
            if (chunk == 512) { throw; }
        }
    }
    device.synchronize();
    program.complete();
    if (route_trace) {
        trace_offer->dismiss();
        trace_offer.reset();
        if (RouteTrace::adopted() != 1) {
            route_trace->abort();
            throw std::runtime_error("--route-trace: expected exactly one expert delivery to "
                                     "adopt the trace, not zero or more than one");
        }
        instance->route_trace = std::move(route_trace);
    }
    {
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        if (instance->route_trace) {
            // T6: graph capture runs forwards of its own; they are one Warmup step.
            instance->route_trace->step_begin(route_trace_v3::Phase::Warmup, 1, 0);
        }
        instance->executor->warm_up();
        if (instance->route_trace) {
            instance->route_trace->step_end(route_trace_v3::Phase::Warmup, 1, {});
        }
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->free_after_startup = free_bytes();
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "Hy4-Flash: %u sequence(s), prompt chunks of %u tokens, F16 MLA+indexer KV "
                       "%.0f MiB, workspace %.0f MiB, Engram %s",
                       executor.sequences, instance->executor->prompt_step(),
                       double(instance->executor->memory().kv_bytes) / 1048576.0,
                       double(instance->executor->memory().workspace_bytes) / 1048576.0,
                       instance->executor->engram_description().c_str());
    if (model->expert_parallel()) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: expert parallelism, routed experts by device %s%s",
            models::describe_expert_owners(model->expert_owners(), load.expert_counts).c_str(),
            hot ? " a block, the most routed first" : "");
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto memory = instance->executor->memory().experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned expert sources %.0f MiB, "
            "expert sources in the files %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk ? "artifact files"
            : model->expert_file_bytes() > 0                 ? "pinned host memory and artifact files"
                                                             : "pinned host memory",
            double(memory.cache_bytes) / 1048576, memory.cache_slots, memory.banks,
            double(memory.bank_bytes) / 1048576, double(memory.metadata_bytes) / 1048576,
            double(memory.pinned_bytes) / 1048576, double(model->expert_pinned_bytes()) / 1048576,
            double(model->expert_file_bytes()) / 1048576, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Hy4-Flash: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu + (hybrid.dma_share
                               ? " (fixed share)" : " (by measured speeds)")).c_str(),
            executor.expert_profile ? "from --expert-profile" : "by the first requests");
    }
    instance->record_profile = hybrid.record_profile;
    if (lookup_drafts != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4-Flash: context-lookup speculative decoding, %u-token match, up to %u "
                           "drafts a round",
                           speculative.lookup_ngram, lookup_drafts);
    }
    if (instance->executor->has_dfly21()) {
        const auto dcfg = models::hy4_flash::dfly21_adaptive_config_from_env();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Hy4-Flash: DFly2.1 speculative drafter (%s), up to %u drafts/round "
                           "(rule=%s, adaptive=%d, alpha=%.2f, beta=%.2f, conf_thresh=%.2f)",
                           dfly_model_path.filename().c_str(),
                           instance->executor->dfly21_max_draft(),
                           ([] {
                               const char* e = std::getenv("NINFER_DFLY_RULE");
                               return (e && (std::strcmp(e, "legacy") == 0 || std::strcmp(e, "0") == 0))
                                          ? "legacy" : "cost-adapt";
                           })(),
                           int(dcfg.enabled),
                           dcfg.alpha_miss, dcfg.beta, dcfg.conf_thresh);
    }
    ConstructedHy4Flash out;
    const auto& stats              = model->storage_stats();
    out.load.architecture          = std::string(models::architecture_name(models::Architecture::Hy4Flash));
    out.load.model_name            = model->info().name;
    out.load.prefill_signature     = "hy4-flash";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds         = seconds(start, Clock::now());
    out.load.upload_seconds       = stats.upload_seconds;
    out.load.artifact_bytes_read  = stats.read_bytes;
    out.load.host_to_device_bytes = stats.h2d_bytes;
    out.load.peak_staging_bytes   = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes  = stats.pinned_bytes;
    out.load.device_object_count  = stats.device_object_count;
    out.load.host_object_count    = stats.host_object_count;
    out.load.rope                 = rope.summary;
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

struct Hy4FlashCore::Request {
    std::uint64_t id = 0;
    models::qwen3_5::PreparedPrompt prompt;
    std::vector<TokenId> prompt_tokens;
    models::qwen3_5::OutputSession output;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    ResolvedRequestOptions options;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point deadline;
    Clock::time_point submitted;
    std::atomic<bool> cancelled{false};

    std::mutex mutex;
    std::condition_variable cv;
    std::optional<GenerationStart> stream_start;
    std::optional<PromptProgress> stream_progress;
    std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
    bool response_done = false;
    std::exception_ptr error;
    GenerationResult result;
    std::string content, reasoning;
    std::vector<TokenLogprob> content_logprobs;

    std::uint32_t anchor_at = 0;
    bool reusable           = true;
    // CacheRetentionHint::Disposable: no request continues where this one ends (a decision read),
    // so the store keeps no image of its end.
    bool disposable = false;
    // Engine::submit_branches: the prompt is the branches' shared prefix, and once it is in, each
    // branch runs from the snapshot at its end and its first token is read. branch_fed counts the
    // current branch's tokens fed, branch_results the branches read; the first branch's token and
    // record are what the content publishes.
    std::shared_ptr<const std::vector<runtime::ReadBranch>> branches;
    std::uint32_t branch_fed = 0;
    std::vector<BranchResult> branch_results;
    TokenId branch_token = 0;
    runtime::RawTokenLogprob branch_record;
    // With a grammar (structured output): the mask of the token it samples next, started once a
    // token is accepted when the request decodes plainly, else by the plain step that needs it. A
    // decode step runs without waiting for it: when the mask is late, the row's logits are kept
    // (saved_logits) and the token is sampled once the mask is ready. A speculative round fills
    // its own masks, one per column after its drafts.
    bool constrained = false;
    std::shared_ptr<runtime::GrammarMaskJob> mask;
    runtime::GrammarMaskCost mask_cost;
    bool awaiting_sample           = false;
    std::int32_t awaiting_purpose  = 0;
    // The last prompt chunk or accepted token, which the progress watchdog measures from.
    Clock::time_point progress;
    // Prefixes other prompts are expected to share (the end of the leading system messages, of
    // tool declarations, of a declared cache boundary) and the checkpoint of the prompt's last
    // messages, ascending and below anchor_at: a prompt chunk ends at each, and the state there
    // goes to the store for them.
    std::vector<std::uint32_t> shared_at;
    // Last image publication considered before the first prompt step.
    std::uint64_t seen_publication = 0;
    // The checkpoint among them (MessageCheckpoint), 0 for none.
    std::uint32_t checkpoint_at = 0;
    // Where the prompt departs from what a sequence or the store held when it was admitted (0:
    // nowhere past what it reuses), and the state kept at the prompt step's end before it, among
    // shared_at (place_departure; 0: none).
    std::uint32_t departs = 0, departure_at = 0;
    // The checkpoint as MessageCheckpoint::at places it in the last message, before
    // place_checkpoint() moves it to a prompt step's end (0: none), and where the template closes
    // that message.
    std::uint32_t message_checkpoint = 0, closed_at = 0;

    std::uint32_t slot         = 0;
    // T3 integration: nonzero while this request participates in the engine's current prompt
    // bracket. Shared prefill deliberately gives all participants the same bracket ID.
    std::uint64_t prompt_bracket = 0;
    std::uint32_t reused       = 0;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    std::uint32_t prefilled    = 0;
    runtime::LookupIndex lookup_index;
    bool decoding              = false;
    bool penalties             = false;
    bool post_thinking         = false;
    std::uint32_t position     = 0;
    std::vector<TokenId> feed;
    // The tokens its sequence had read before the token that begins a stop string's match, and
    // whether the turn ended at that stop string inside a speculative round that still commits:
    // the sequence goes back to that many tokens after it.
    std::optional<std::size_t> hold_fed;
    bool stop_rewind = false;
    // A speculative round ended the request (its output policy, or a cancellation): it finishes
    // once the round has committed what its sequence keeps, so the session it reports is its
    // slot's.
    std::optional<FinishReason> finish_after_commit;
    // Banned words (bad_words) with rewinds: the tokens its sequence had read before the generated
    // token where a banned word's hold begins, and the purpose of the draw that took that token,
    // whose logits the slot's hold_logits keep. words_rewind: a rewind to that generated token
    // which a speculative round completes once it commits; redrawing: the deferred draw is the
    // rewind's.
    std::optional<std::size_t> words_fed;
    std::int32_t words_purpose = 0;
    std::optional<std::uint32_t> words_rewind;
    bool redrawing = false;
    std::vector<TokenId> generated;
    std::optional<GenerationBudget> budget;
    Clock::time_point admitted, prefill_start, prefill_end, first_token, last_token;
    // The prompt tokens and the prompt time the stats hold so far (count_prefill).
    std::uint32_t prefill_counted = 0;
    Clock::time_point prefill_counted_at;
    SpeculativeStats speculative; // an Engine with --lookup-ngram only
    models::hy4_flash::Dfly21SeqSurvival dfly_survival;
    // T5: survival of each proposal source apart, plus per-request online calibration and growing
    // verified copy width (ported from upstream iamwavecut/ninfer-all ad709b199 / 9a661b228).
    models::hy4_flash::T5SourceSurvival t5_dfly, t5_lookup;
    models::hy4_flash::T5RequestCal t5_cal;
    std::uint32_t copy_width           = 0;
    std::uint32_t ngram_zero_streak    = 0;
    std::uint32_t ngram_geom_accepts   = 0;
    std::uint32_t ngram_geom_stops     = 0;
};

namespace {
// T6: copies the graph-wait and lookahead-byte counters when the expert delivery carries them
// (the handshake and transport owners' integration patches). Dependent on the delivery's type, so
// the branch compiles either way; a delivery without them leaves the report's flags false.
template <class Delivery, class Report>
void publish_t6_counters(const Delivery& delivery, Report& report) {
    if constexpr (requires { delivery.bank_wait_graph_ns; delivery.bank_wait_graph_samples;
                        delivery.bank_wait_graph_lost; }) {
        report.bank_wait_graph_ns      = delivery.bank_wait_graph_ns;
        report.bank_wait_graph_samples = delivery.bank_wait_graph_samples;
        report.bank_wait_graph_lost    = delivery.bank_wait_graph_lost;
        // True only once real device wait stamps were harvested (or lost) — never from eager
        // waits alone, which would otherwise publish device_ns = 0 as a measured value.
        report.graph_wait_measured     =
            (delivery.bank_wait_graph_samples + delivery.bank_wait_graph_lost) != 0;
    }
    if constexpr (requires { delivery.la_gpu_copied_bytes; }) {
        report.la_gpu_copied_bytes      = delivery.la_gpu_copied_bytes;
        report.la_nvme_read_bytes       = delivery.la_nvme_read_bytes;
        report.lookahead_bytes_measured = true;
    }
}

// Type-dependent cross-worktree hooks so exp/v2-drafting compiles cleanly standalone AND wires
// up automatically when integrated with exp/v2-kernels.
template <class Exec>
void maybe_pre_verify_lookahead(Exec& exec, std::span<const std::int32_t> tokens) {
    if constexpr (requires { exec.pre_verify_lookahead(tokens); }) {
        exec.pre_verify_lookahead(tokens);
    } else {
        (void)exec;
        (void)tokens;
    }
}

template <class Exec>
std::int32_t call_dfly21_draft(Exec& exec, std::uint32_t slot, std::int32_t anchor,
                               std::uint32_t max_d, std::int32_t* out_t, float* out_c,
                               std::function<bool(const float*, int)> need_fn,
                               const ops::SamplingConfig* dcfg_ptr, std::int32_t sample_pos) {
    if constexpr (requires {
                      exec.dfly21_draft(slot, anchor, max_d, out_t, out_c, std::move(need_fn),
                                        dcfg_ptr, sample_pos);
                  }) {
        return exec.dfly21_draft(slot, anchor, max_d, out_t, out_c, std::move(need_fn), dcfg_ptr,
                                 sample_pos);
    } else {
        (void)dcfg_ptr;
        (void)sample_pos;
        return exec.dfly21_draft(slot, anchor, max_d, out_t, out_c, std::move(need_fn));
    }
}
} // namespace

struct Hy4FlashCore::Impl {
    struct Slot {
        std::shared_ptr<Request> request;
        std::vector<TokenId> fed;
        std::vector<TokenId> anchor;
        // runtime::lookup_draft's copy source, as its distance from the end of `fed`.
        runtime::LookupCursor lookup_cursor;
        models::hy4_flash::SequenceSnapshot snapshot;
        // What `anchor` is: the prompt's turn closure, or its end where a next turn keeps it
        // (the rewrite checkpoint's response replay).
        PrefixReusePath anchor_path = PrefixReusePath::PrivateTurnClosure;
        std::uint64_t last_used = 0;
        bool disposable         = false; // its last request's
    };

    struct SampleRow {
        const ResolvedSamplingParameters* params = nullptr;
        std::uint32_t position                   = 0;
        std::uint32_t slot                       = 0;
        bool counts                              = false;
        bool exempt_penalties                    = false;
        bool logprobs                            = false;
        const std::uint32_t* mask                = nullptr; // a grammar's next-token mask
        // The typed readout's token ids, on a request's first generated token only.
        const std::vector<TokenId>* readout = nullptr;
        // A token the row cannot take (<think> once an early close was applied).
        std::optional<TokenId> ban_token;
    };

    Hy4FlashInstance& instance;
    std::unique_ptr<hy41_t2::GraphReadyFirstController> ready_first;
    std::unique_ptr<hy41_t2::T43WaveProducerBinding> producer;
    DeviceContext& device;
    const std::uint32_t max_context;
    const KvCacheStorage kv_cache; // --kv-dtype: bf16 or fp16 name the F16 cache
    const std::size_t max_outstanding;
    const std::chrono::milliseconds pending_timeout;
    const std::uint32_t domain;
    const bool structured_output;
    const bool reuse_prefixes;
    const std::uint32_t drafts;           // drafts a round; 0 without speculation
    const std::uint32_t lookup_ngram;     // --lookup-ngram: tokens a context lookup matches; 0 is off
    const std::uint32_t lookup_max_draft; // --lookup-draft-tokens: independent cap on n-gram proposals
    const bool has_dfly21;
    const std::uint32_t dfly_max_draft;
    const bool no_batch_gate;
    models::hy4_flash::Dfly21AdaptiveConfig dfly_adaptive;
    models::hy4_flash::Dfly21VramHitTracker dfly_hit_tracker;
    models::hy4_flash::Dfly21DraftRuleAdapt dfly_cost_rule;
    bool use_dfly_cost_rule = true;
    // Hy4.1 M5 T5 verification-width controller (dfly21_controller.h). Off with
    // NINFER_HY4_T5_WIDTH=0, which restores M4's selection exactly. It decides only for a lone
    // decoding request, the case its per-round cost attribution measures.
    models::hy4_flash::T5WidthController t5_width;
    bool use_t5_width             = true;
    bool use_t5_lookup_trim       = false;
    bool use_t3_spec_commit       = true;
    bool use_lookup_scale         = false;
    std::uint32_t lookup_short_cap = 2;
    std::uint32_t lookup_long_min  = 6;
    std::uint32_t lookup_long_cap  = 6;
    std::uint32_t lookup_min_match = 0;
    float lookup_min_surv          = 0.0F;
    bool lookup_disable            = false;
    bool post_dfly_lookup          = true;
    bool post_dfly_prompt_only     = true;
    std::uint32_t post_dfly_init_w = 11; // Q=12 bucket, grows -> 15 (Q=16) after 1 full hit
    std::uint32_t post_dfly_min_match = 8;
    std::uint32_t post_dfly_min_take  = 7;
    bool snap_verify_buckets       = true;
    bool dfly_chain_enabled        = false;
    float t5_last_probs[models::hy4_flash::kT5MaxDrafts]{};
    int t5_last_probs_n           = 0;
    bool t5_last_greedy           = true;
    models::hy4_flash::T5DemandCounters t5_demand_before;
    std::uint32_t t5_last_rows = 1;

    // M4's cost rule as the T5 controller's fallback (dfly21_controller.h T5FallbackRule).
    static_assert(models::hy4_flash::kT5CostSlots == models::hy4_flash::kDflyRuleMax + 2 &&
                  models::hy4_flash::kT5HistSlots == models::hy4_flash::kDflyRuleMax);
    [[nodiscard]] static models::hy4_flash::T5FallbackRule t5_fallback(
        const models::hy4_flash::Dfly21DraftRule& rule) noexcept {
        models::hy4_flash::T5FallbackRule fb{};
        for (int i = 0; i < models::hy4_flash::kT5CostSlots; ++i) { fb.cost[i] = rule.cost[i]; }
        for (int i = 0; i < models::hy4_flash::kT5HistSlots; ++i) { fb.hist[i] = rule.hist[i]; }
        return fb;
    }
    const DiagnosticObserver diagnostics;

    mutable std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<Request>> pending;
    std::size_t outstanding = 0;
    bool stopping           = false;
    bool failed             = false;
    std::uint64_t next_id   = 1;
    // One engine-owned prompt bracket at a time. Participants are request IDs, so a cancelled or
    // failed request can be removed without ending another request's active shared bracket.
    std::uint64_t next_prompt_bracket     = 1;
    std::uint64_t active_prompt_bracket   = 0;
    std::vector<std::uint64_t> prompt_bracket_requests;

    // T6: the route trace of a --route-trace run (null otherwise).
    RouteTrace* trace = nullptr;
    // Serializes trace steps across the engine loop and out-of-band score() brackets.
    std::mutex trace_step_mutex;
    std::unique_lock<std::mutex> trace_step_lock;
    TraceStepController trace_ctl;
    struct TraceRow {
        std::shared_ptr<Request> request;
        TraceStepController::Row counters;
    };
    std::vector<TraceRow> trace_rows;

    // Whether a step of that many requests, all drafting, runs a round or a plain step.
    runtime::BatchSpeculationGate batch_gate;
    mutable std::mutex stats_mutex;
    RuntimeStats stats;

    std::vector<Slot> slots;
    std::uint64_t use_clock                 = 0;

    // The context cache past the sequences (context_image_store.h): images of the prefixes they
    // give up (the state a turn closed at, and where a sequence ended), of shared prefixes and of
    // the checkpoint of a prompt's last messages. A prompt resumes from the longest stored prefix
    // when no free sequence serves more of it. The host pages are pinned at startup: pinning and
    // unpinning each image would stall every sequence, and the executor's stream orders a page's
    // reuse after the copies before it.
    using Store = ContextImageStore<models::hy4_flash::SequenceImage>;
    Store store;
    // Each sequence\'s host pages that its state still holds (--host-cache-sharing).
    std::vector<Store::Lineage> lineages;
    // The host images' budget bytes that could not be pinned at startup (pin_reserve).
    std::uint64_t host_refused = 0;
    // Session slots (session_slots.h).
    SessionSlots session;
    // --prefix-cache-file: the store written at a clean stop and read at startup.
    std::filesystem::path cache_file;
    std::string cache_identity;
    PrefixCacheSaveControl cache_save;
    // An image holds the sliding rings whatever its length (53 MiB in F16), which copy back in a
    // few milliseconds against about 0.2 ms of prefill per token: the bound is the budget. A
    // conversation's prefixes are many and keep 1024 tokens or more; a shared prefix, which many
    // requests reuse, once its image pays (image_pays).
    static constexpr std::size_t kMinStoredTokens = 1024;
    // Host copies of an image each way, about PCIe 4.0 x16's; and the prefill time per token.
    static constexpr double kImageCopyBytesPerSecond = 12e9;
    static constexpr double kPrefillSecondsPerToken  = 2e-4;
    // The fewest tokens of a prompt step cut to the room a shared prompt pass has left.
    static constexpr std::uint32_t kMinSharedPiece = 64;
    std::uint32_t decode_run                = 0;
    std::uint32_t decode_rounds_per_prefill = 1;

    DeviceBuffer sample_config, sample_position, sample_out, token_counts, score_targets, score_out;
    // A row's logits kept while its grammar mask is late (one per sequence), and those of the rows
    // sampled together afterwards, side by side.
    DeviceBuffer saved_logits, deferred_logits;
    // The logits that drew the token where a banned word's hold begins, one row per sequence.
    DeviceBuffer hold_logits;
    std::size_t vocab_rows = 0; // logits per row
    DeviceBuffer token_mask;
    DeviceBuffer logprob_ids, logprob_values, logprob_lse, logprob_flag;
    DeviceBuffer bf16_neg_mask; // BF16 -8192 (0xC600), the logit of a banned token (ban)
    DeviceBuffer readout_ids, readout_values;
    std::unique_ptr<PinnedHostBuffer> host_readout;
    std::unique_ptr<PinnedHostBuffer> host_mask, host_sample, host_logprobs;
    std::unique_ptr<WorkspaceArena> sample_workspace;
    // A verification round's inputs, which one copy brings (the rows' sampling, their drafts, live
    // draft counts, lengths and first columns), and what one copy returns (the licensed runs, their
    // lengths and the accepted drafts); host_spec holds both in the same order.
    // Ported from upstream iamwavecut/ninfer-all commit e6226b342 (Apache-2.0).
    DeviceBuffer spec_inputs, spec_run, spec_targets, spec_anchors, counts_backup;
    std::unique_ptr<PinnedHostBuffer> host_spec;

    std::thread worker;

    Impl(Hy4FlashInstance& i, DeviceContext& d, const EngineOptions& options)
        : instance(i), device(d), max_context(options.max_context), kv_cache(options.kv_cache),
          max_outstanding(std::size_t(options.max_concurrency) + options.max_pending_requests),
          pending_timeout(options.pending_timeout_ms),
          domain(i.model->resources().public_token_count),
          structured_output(options.structured_output),
          reuse_prefixes(i.executor->options().checkpoints), drafts(i.executor->draft_tokens()),
          lookup_ngram(options.speculative.lookup_ngram),
          lookup_max_draft(runtime::lookup_round_width(
              options.speculative, 23, SpeculativeOptions::kNarrowLookupDraftTokens, "Hy4-Flash")),
          has_dfly21(i.executor->has_dfly21()),
          dfly_max_draft(i.executor->dfly21_max_draft()),
          no_batch_gate(std::getenv("NINFER_HY4_NO_BATCH_GATE") != nullptr),
          dfly_adaptive(models::hy4_flash::dfly21_adaptive_config_from_env()),
          use_dfly_cost_rule([] {
              const char* e = std::getenv("NINFER_DFLY_RULE");
              return !(e && (std::strcmp(e, "legacy") == 0 || std::strcmp(e, "0") == 0));
          }()),
          t5_width(models::hy4_flash::t5_controller_config_from_env()),
          use_t5_width([] {
              const char* e = std::getenv("NINFER_HY4_T5_WIDTH");
              return !(e && e[0] == '0');
          }()),
          use_t5_lookup_trim([] {
              const char* e = std::getenv("NINFER_HY4_T5_LOOKUP_TRIM");
              return e && e[0] &&
                     (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                      std::strcmp(e, "on") == 0);
          }()),
          use_t3_spec_commit([] {
              const char* e = std::getenv("NINFER_T3_SPEC_COMMIT");
              return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                             std::strcmp(e, "off") == 0));
          }()),
          use_lookup_scale([] {
              const char* e = std::getenv("NINFER_LOOKUP_SCALE");
              return e && e[0] &&
                     (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                      std::strcmp(e, "on") == 0);
          }()),
          lookup_short_cap([] {
              const char* e = std::getenv("NINFER_LOOKUP_SHORT_CAP");
              if (!e || !e[0]) { return 2U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 0, 7));
          }()),
          lookup_long_min([] {
              const char* e = std::getenv("NINFER_LOOKUP_LONG_MIN");
              if (!e || !e[0]) { return 6U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 2, 16));
          }()),
          lookup_long_cap([] {
              const char* e = std::getenv("NINFER_LOOKUP_LONG_CAP");
              if (!e || !e[0]) { return 6U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 1, 7));
          }()),
          lookup_min_match([] {
              const char* e = std::getenv("NINFER_LOOKUP_MIN_MATCH");
              if (!e || !e[0]) { return 0U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 0, 1024));
          }()),
          lookup_disable([] {
              const char* e = std::getenv("NINFER_LOOKUP_DISABLE");
              return e && e[0] &&
                     (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                      std::strcmp(e, "on") == 0);
          }()),
          post_dfly_lookup([] {
              const char* e = std::getenv("NINFER_HY4_POST_DFLY_LOOKUP");
              if (!e || !e[0]) { return true; }
              return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                       std::strcmp(e, "off") == 0);
          }()),
          post_dfly_prompt_only([] {
              const char* e = std::getenv("NINFER_HY4_POST_DFLY_PROMPT_ONLY");
              if (!e || !e[0]) { return true; }
              return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                       std::strcmp(e, "off") == 0);
          }()),
          post_dfly_init_w([] {
              const char* e = std::getenv("NINFER_HY4_POST_DFLY_LOOKUP_INIT");
              if (!e || !e[0]) { return 11U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 8, 23));
          }()),
          post_dfly_min_match([] {
              const char* e = std::getenv("NINFER_HY4_POST_DFLY_LOOKUP_MIN");
              if (!e || !e[0]) { return 8U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 4, 32));
          }()),
          post_dfly_min_take([] {
              const char* e = std::getenv("NINFER_HY4_POST_DFLY_LOOKUP_MIN_TAKE");
              if (!e || !e[0]) { return 7U; }
              return std::uint32_t(std::clamp<long>(std::strtol(e, nullptr, 10), 1, 14));
          }()),
          snap_verify_buckets([] {
              const char* e = std::getenv("NINFER_HY4_SNAP_VERIFY_BUCKETS");
              if (!e || !e[0]) { return true; }
              return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                       std::strcmp(e, "off") == 0);
          }()),
          dfly_chain_enabled([] {
              const char* e = std::getenv("NINFER_HY4_DFLY_CHAIN");
              return e && e[0] &&
                     (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                      std::strcmp(e, "on") == 0);
          }()),
          lookup_min_surv([] {
              const char* e = std::getenv("NINFER_LOOKUP_MIN_SURV");
              if (!e || !e[0]) { return 0.0F; }
              char* end = nullptr;
              const float v = std::strtof(e, &end);
              if (end == e || !std::isfinite(v)) { return 0.0F; }
              return std::clamp(v, 0.0F, 1.0F);
          }()),
          diagnostics(options.diagnostic_observer),
          slots(i.executor->options().sequences),
          decode_rounds_per_prefill(
              options.decode_rounds_per_prefill != 0
                  ? options.decode_rounds_per_prefill
                  : std::max<std::uint32_t>(1, i.executor->options().prefill_chunk / 64)) {
        trace = i.route_trace.get();
        trace_ctl.reset_trace(trace);
        if (reuse_prefixes) {
            // The host tier's budget, sized here once the weights are loaded when it is
            // automatic, and pinned now in whole pages.
            const ContextCacheOptions& cache = options.context_cache;
            const ContextCacheOptions sized  = resolve_auto_host_cache_now(cache, 0U, device);
            const std::uint64_t budget =
                sized.host_cache_budget_bytes.value_or(cache.host_kv_capacity_bytes);
            auto* executor            = i.executor.get();
            const std::string profile = context_image_profile(
                "hy4-flash", i.model->info().artifact_id, kv_cache, executor->image_bytes(0),
                executor->image_bytes(1), std::string(), cache.host_cache_sharing.value());
            store.configure(
                context_image_store_options(cache, budget, budget, profile, device,
                                            [executor](std::uint32_t position) {
                                                return executor->image_stable_bytes(position);
                                            }),
                profile,
                [executor](std::uint32_t position) { return executor->image_bytes(position); },
                [executor] { CUDA_CHECK(ninfer::wait_for_stream(executor->head_stream())); });
            lineages.resize(slots.size());
            host_refused   = store.pin_reserve();
            cache_file     = cache.hybrid.persistent_file;
            cache_identity = cache.hybrid.persistent_identity;
            cache_save     = cache.hybrid.persistent_save;
            restore_prefix_cache(store, cache_file, cache_identity, diagnostics);
            stats.host_kv_occupied_bytes = store.host_used();
        }
        const std::size_t rows = slots.size();
        // A sampling call's columns per row: one, or a verification's drafts and bonus.
        const std::size_t width = std::size_t(drafts) + 1;
        if (structured_output) {
            token_mask = DeviceBuffer(rows * width * mask_words() * sizeof(std::uint32_t));
            host_mask  = std::make_unique<PinnedHostBuffer>(rows * width * mask_words() *
                                                            sizeof(std::uint32_t));
        }
        // A prompt pass holds one logits column per request that ends its prompt there, and
        // finish_prompt() finds a request's column by this, with structured output or without.
        vocab_rows = static_cast<std::size_t>(instance.executor->logits(1).ne[0]);
        if (structured_output) {
            saved_logits    = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            deferred_logits = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            hold_logits     = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
        }
        sample_config   = DeviceBuffer(rows * sizeof(ops::SamplingConfig));
        sample_position = DeviceBuffer(rows * sizeof(std::int32_t));
        sample_out      = DeviceBuffer(rows * sizeof(std::int32_t));
        host_sample     = std::make_unique<PinnedHostBuffer>(
            rows * (sizeof(ops::SamplingConfig) + 2 * sizeof(std::int32_t)));
        token_counts  = DeviceBuffer(rows * domain * sizeof(std::int32_t));
        score_targets = DeviceBuffer(models::hy4_flash::Executor::kMaxLogitRows * sizeof(std::int32_t));
        score_out     = DeviceBuffer(models::hy4_flash::Executor::kMaxLogitRows * sizeof(float));
        const std::size_t top = rows * width * kMaximumTokenLogprobs;
        logprob_ids    = DeviceBuffer(top * sizeof(std::int32_t));
        logprob_values = DeviceBuffer(top * sizeof(float));
        logprob_lse    = DeviceBuffer(rows * width * sizeof(float));
        logprob_flag   = DeviceBuffer(sizeof(std::int32_t));
        readout_ids           = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(std::int32_t));
        readout_values        = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(float));
        host_readout = std::make_unique<PinnedHostBuffer>(rows * kMaximumReadoutTokens *
                                                          (sizeof(std::int32_t) + sizeof(float)));
        host_logprobs =
            std::make_unique<PinnedHostBuffer>(top * (sizeof(std::int32_t) + sizeof(float)));
        const std::int32_t enabled = 1;
        CUDA_CHECK(ninfer::copy_and_wait(logprob_flag.p, &enabled, sizeof(enabled),
                                         cudaMemcpyHostToDevice));
        bf16_neg_mask = DeviceBuffer(sizeof(std::uint16_t));
        const std::uint16_t kBf16NegLarge = 0xC600U;
        CUDA_CHECK(ninfer::copy_and_wait(bf16_neg_mask.p, &kBf16NegLarge, sizeof(kBf16NegLarge),
                                         cudaMemcpyHostToDevice));
        std::size_t workspace = std::max<std::size_t>(
            {ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(domain), 1,
                                                    static_cast<std::int32_t>(rows)),
             ops::logprob_topk_workspace_capacity_bytes(static_cast<std::int32_t>(domain),
                                                        static_cast<std::int32_t>(rows * width)),
             std::size_t{256}});
        if (drafts > 0) {
            workspace =
                std::max(workspace, ops::speculative_accept_coupled_drafts_workspace_capacity_bytes(
                                        static_cast<std::int32_t>(domain), 1,
                                        static_cast<std::int32_t>(drafts), 1,
                                        static_cast<std::int32_t>(rows)));
            const auto plane = [&](std::size_t count) {
                return DeviceBuffer(rows * count * sizeof(std::int32_t));
            };
            const std::size_t inputs =
                rows * (sizeof(ops::SamplingConfig) + (drafts + 3) * sizeof(std::int32_t));
            spec_inputs   = DeviceBuffer(inputs);
            spec_run      = plane(width + 2);
            spec_targets  = plane(width);
            spec_anchors  = plane(1);
            counts_backup = DeviceBuffer(rows * domain * sizeof(std::int32_t));
            host_spec     = std::make_unique<PinnedHostBuffer>(inputs + rows * (width + 2) *
                                                                            sizeof(std::int32_t));
        }
        sample_workspace = std::make_unique<WorkspaceArena>(workspace);
        load_sampling_kernels();
        // Adapted from test_ready_first_real.cpp: install after priming; graph keys must
        // never cross the controller lifetime, even if warm-up starts capturing graphs.
        const auto& model = *instance.model;
        const bool enable_t2_rf = [] {
            const char* e = std::getenv("NINFER_T2_READY_FIRST");
            return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                           std::strcmp(e, "off") == 0));
        }();
        auto parse_t2_u32 = [](const char* name, std::uint32_t def, std::uint32_t lo,
                               std::uint32_t hi) {
            const char* e = std::getenv(name);
            if (!e || !e[0]) { return def; }
            char* end = nullptr;
            const unsigned long v = std::strtoul(e, &end, 10);
            if (end == e) { return def; }
            return std::uint32_t(std::clamp<unsigned long>(v, lo, hi));
        };
        if (enable_t2_rf && device.size() == 1 && model.expert_residency() == ExpertResidency::Disk &&
            model.config().num_experts == 512 && model.config().top_k_experts == 16 &&
            !instance.executor->options().expert_fxs &&
            instance.executor->options().expert_dma_share == 1.0F) {
            instance.executor->drain_decode_graphs();
            hy41_t2::GraphReadyFirstController::Config cfg;
            cfg.pairs                  = std::max<std::uint32_t>(8U, drafts + 1U) *
                                         model.config().top_k_experts;
            cfg.experts                = model.config().num_experts;
            cfg.moe_layers             = static_cast<std::uint32_t>(model.expert_banks().size());
            cfg.wave_slots             = parse_t2_u32("NINFER_T2_WAVE_SLOTS", 4, 2, 64);
            cfg.early_experts_per_wave = parse_t2_u32("NINFER_T2_EARLY_EXPERTS", 8, 1, 64);
            cfg.poll_interval_us       = parse_t2_u32("NINFER_T2_POLL_US", 50, 1, 10000);
            ready_first = std::make_unique<hy41_t2::GraphReadyFirstController>(cfg);
            producer = std::make_unique<hy41_t2::T43WaveProducerBinding>(*ready_first);
            std::fprintf(stderr,
                         "Hy4 ready-first enabled (wave_slots=%u early_experts=%u poll_us=%u)\n",
                         cfg.wave_slots, cfg.early_experts_per_wave, cfg.poll_interval_us);
            {
                hy41_t2::ControllerScope scope(ready_first.get());
                instance.executor->precapture_graphs();
            }
        } else if (!enable_t2_rf) {
            std::fprintf(stderr, "Hy4 ready-first disabled (NINFER_T2_READY_FIRST=0)\n");
        }
        std::fprintf(stderr,
                     "Hy4 runtime gates (t2_rf=%d t3_spec_commit=%d t5_width=%d t5_lookup_trim=%d "
                     "lookup_scale=%d short_cap=%u long_min=%u long_cap=%u min_match=%u min_surv=%.2f)\n",
                     int(ready_first != nullptr), int(use_t3_spec_commit), int(use_t5_width),
                     int(use_t5_lookup_trim), int(use_lookup_scale), lookup_short_cap,
                     lookup_long_min, lookup_long_cap, lookup_min_match, lookup_min_surv);
        worker = std::thread([this] {
            const DeviceWaitWatch watched(device, "Hy4-Flash worker");
            device.bind_to_current_thread();
            loop();
        });
    }

    ~Impl() {
        {
            std::lock_guard lock(queue_mutex);
            stopping = true;
        }
        queue_cv.notify_all();
        if (worker.joinable()) { worker.join(); }
        if (ready_first) {
            instance.executor->drain_decode_graphs();
            if (trace) {
                try {
                    const auto p = instance.executor->policy_snapshot();
                    const auto& s = p.tier;
                    std::fprintf(stderr, "Hy4 policy generation=%llu active=%d committed=%llu "
                                 "rejected=%llu stale=%llu incomplete=%llu unjournaled=%llu "
                                 "discarded=%llu\n", (unsigned long long)p.prompt_generation,
                                 int(p.prompt_active), (unsigned long long)s.spec_committed_pairs,
                                 (unsigned long long)s.spec_rejected_pairs,
                                 (unsigned long long)s.spec_rounds_stale,
                                 (unsigned long long)s.spec_rounds_incomplete,
                                 (unsigned long long)s.spec_calls_unjournaled,
                                 (unsigned long long)s.spec_rounds_discarded);
                } catch (...) { std::fprintf(stderr, "Hy4 policy snapshot failed\n"); }
            }
            ready_first->set_enabled(false);
            const bool idle = ready_first->wait_idle(10000);
            std::fprintf(stderr, "Hy4 ready-first idle=%d replay=%llu eager=%llu early=%llu "
                         "early_missing=%llu forwarded=%llu failures=%llu\n", int(idle),
                         (unsigned long long)ready_first->graph_replay_executions(),
                         (unsigned long long)ready_first->eager_executions(),
                         (unsigned long long)ready_first->early_waves(),
                         (unsigned long long)ready_first->early_missing_waves(),
                         (unsigned long long)producer->forwarded_events(),
                         (unsigned long long)ready_first->failures());
        }
    }

    [[nodiscard]] std::size_t mask_words() const noexcept { return (std::size_t(domain) + 31) / 32; }

    // Launches every sampling kernel a step or a speculative round may launch once now, on scratch
    // inputs. CUDA loads a kernel at its first launch, and a load while a decode or verification
    // graph waits on the device for the host experts' service waits for that graph, whose service
    // needs the driver lock the load holds: the first round after startup would never finish.
    void load_sampling_kernels() {
        const cudaStream_t stream = instance.executor->head_stream();
        const ops::SamplingConfig greedy{};
        CUDA_CHECK(ninfer::copy_and_wait(sample_config.p, &greedy, sizeof(greedy),
                                         cudaMemcpyHostToDevice));
        CUDA_CHECK(ninfer::fill_and_wait(sample_position.p, 0, sizeof(std::int32_t)));
        const auto* config  = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const auto vocab    = static_cast<std::int32_t>(domain);
        const Tensor flag(logprob_flag.p, DType::I32, {1});
        const auto gather = [&](const Tensor& logits, std::int32_t columns, const Tensor* drafted) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, 1});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, 1});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, 1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, 1}), config, drafted, vocab, ids,
                              values, lse, flag, *sample_workspace, stream);
        };
        {
            const Tensor logits = instance.executor->logits(1);
            Tensor sampled(sample_out.p, DType::I32, {1});
            const Tensor logical(sample_position.p, DType::I32, {1});
            gather(logits, 1, nullptr);
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, vocab, config, logical, ops::kSamplePurposeDecode,
                        *sample_workspace, stream);
            // The sampled id may be the non-finite marker; the zeroed position is a valid id.
            Tensor counts(token_counts.p, DType::I32, {vocab});
            ops::increment_token_counts(logical, counts, stream);
        }
        if (drafts > 0) {
            // One row's drafts, draft count and length, all zero, then its run (upstream e6226b342).
            CUDA_CHECK(ninfer::fill_and_wait(spec_inputs.p, 0, spec_inputs.bytes));
            CUDA_CHECK(ninfer::fill_and_wait(spec_anchors.p, 0, spec_anchors.bytes));
            auto* const inputs = static_cast<std::int32_t*>(spec_inputs.p);
            auto* const run    = static_cast<std::int32_t*>(spec_run.p);
            // A round's width is its drafts and the bonus column, one draft to all of them.
            for (std::uint32_t k = 1; k <= drafts; ++k) {
                const auto columns  = static_cast<std::int32_t>(k + 1);
                const Tensor logits = instance.executor->logits(k + 1);
                const Tensor drafted(inputs, DType::I32, {static_cast<std::int32_t>(k), 1});
                gather(logits, columns, &drafted);
                Tensor targets(spec_targets.p, DType::I32, {columns});
                ops::argmax(logits, targets, vocab, stream);
                Tensor extents(inputs + drafts, DType::I32, {1});
                Tensor lengths(inputs + drafts + 1, DType::I32, {1});
                Tensor anchors(spec_anchors.p, DType::I32, {1});
                Tensor licensed(run, DType::I32, {columns, 1});
                Tensor counts(run + drafts + 1, DType::I32, {1});
                Tensor accepted(run + drafts + 2, DType::I32, {1});
                auto scope = sample_workspace->scope();
                ops::speculative_accept_coupled_drafts(
                    targets.view({columns, 1}), logits.view({logits.ne[0], columns, 1}), drafted,
                    extents, lengths, anchors, licensed, counts, accepted, vocab, config,
                    *sample_workspace, stream);
            }
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        // Each request clears its own row of the counts; the scratch increment leaves no trace.
        CUDA_CHECK(ninfer::fill_and_wait(token_counts.p, 0, token_counts.bytes));
    }

    // A decoding request that accepts no token for this long fails with an explicit error rather
    // than holding its sequence, so a stall surfaces as errors. A prompt waiting for its chunks is
    // not measured: up to 64 prompts take their steps one at a time between decode rounds.
    static constexpr auto kProgressTimeout = std::chrono::seconds(120);
    Clock::time_point progress_checked{};

    // Starts the mask of a structured-output request's next token, from its grammar's state now.
    void schedule_mask(Request& r) {
        const auto grammar = r.output.grammar_state();
        if (grammar) { allow_rewinds(r); }
        r.mask = grammar ? runtime::GrammarMaskJob::start(*grammar, mask_words()) : nullptr;
    }

    // Banned words: whether the request may take its output back to where a banned word began
    // once its next round has read its positions (OutputSession::allow_bad_words_rewind). Before
    // the prompt, the first token's hold is the prompt's end, which the sequence can return to.
    void allow_rewinds(Request& r) {
        if (r.branches || !r.decoding) {
            r.output.allow_bad_words_rewind(!r.branches);
            return;
        }
        const auto& executor = *instance.executor;
        const std::uint32_t at    = executor.position(r.slot);
        const std::uint32_t ahead = std::max<std::uint32_t>(
            drafts + 1, static_cast<std::uint32_t>(r.feed.size()));
        const auto from =
            r.words_fed ? static_cast<std::uint32_t>(*r.words_fed) : at;
        r.output.allow_bad_words_rewind(from <= at &&
                                        at + ahead - from <= executor.rewind_reach(r.slot, from));
    }

    // After a structured request's accepted tokens: one that decodes plainly starts its next mask
    // now, a step ahead; one that speculates fills its round's columns during the verification.
    // A request whose token waits for a rewind's draw needs that token's mask.
    void next_mask(const std::shared_ptr<Request>& request) {
        Request& r = *request;
        if (r.constrained && active(request) &&
            (r.awaiting_sample || !(drafts > 0 && r.mask_cost.speculates()))) {
            schedule_mask(r);
        } else {
            r.mask.reset();
        }
    }

    [[nodiscard]] static bool mask_ready(const Request& r) { return !r.mask || r.mask->ready(); }

    // After its mask is ready: false (the request failed) when the grammar had no admissible token
    // or took over the budget.
    bool mask_usable(const std::shared_ptr<Request>& request) {
        const auto& job = request->mask;
        if (!job) { return true; }
        request->mask_cost.observe(job->seconds());
        const std::string problem = runtime::grammar_mask_problem(*job);
        if (problem.empty()) { return true; }
        fail(request, std::make_exception_ptr(RequestError(
                          RequestErrorKind::Unavailable, "structured output: " + problem)));
        return false;
    }

    // Fails each decoding request that has made no progress for kProgressTimeout.
    void check_progress() {
        const auto now = Clock::now();
        if (now - progress_checked < std::chrono::seconds(1)) { return; }
        progress_checked = now;
        for (const Slot& slot : slots) {
            const auto request = slot.request;
            if (!request || !request->decoding || now - request->progress < kProgressTimeout) {
                continue;
            }
            fail(request, std::make_exception_ptr(RequestError(
                              RequestErrorKind::Unavailable,
                              "inference request made no progress for " +
                                  std::to_string(kProgressTimeout.count()) + " s")));
        }
    }

    void complete(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        prompt_bracket_leave(request);
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = std::move(error);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    void complete(const std::shared_ptr<Request>& request, GenerationResult result) {
        prompt_bracket_leave(request);
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->result        = std::move(result);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    [[nodiscard]] bool any_active() const {
        return std::any_of(slots.begin(), slots.end(),
                           [](const Slot& slot) { return slot.request != nullptr; });
    }

    // Not a request's own error: the Engine stops serving, and the cause is logged here, where it
    // is the operator's only lead.
    // T6: one trace step around one engine step. Phase and width are resolved by
    // TraceStepController/RouteTrace from the forwards that actually run (after begin_prefill),
    // and trace_end runs a compute-stream catch-up barrier before closing StepEnd so async
    // worker delivery records of this step are written before StepEnd. TraceStepController's
    // step-close barrier and phase rules are shared verbatim with host-only tests.
    std::vector<TraceStepController::Row> trace_counter_rows() const {
        std::vector<TraceStepController::Row> out;
        out.reserve(trace_rows.size());
        for (const TraceRow& row : trace_rows) {
            const Request& r = *row.request;
            out.push_back({r.generated.size(), r.prefilled, r.position,
                          r.output.reasoning_tokens(),
                          std::uint32_t(r.speculative.drafted_tokens),
                          std::uint32_t(r.speculative.accepted_tokens)});
        }
        return out;
    }
    void trace_begin() {
        if (!trace) { return; }
        trace_step_lock = std::unique_lock<std::mutex>(trace_step_mutex);
        trace_rows.clear();
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            trace_rows.push_back({slot.request, {}});
        }
        trace_ctl.begin(route_trace_v3::Phase::Unknown, std::uint32_t(trace_rows.size()),
                        trace_rows.empty() ? 0 : trace_rows.front().request->id,
                        trace_counter_rows());
    }
    void trace_end(bool worked) {
        if (!trace || !trace_step_lock.owns_lock()) { return; }
        const auto after = trace_counter_rows();
        trace_ctl.end_step(worked, after, [&] {
            CUDA_CHECK(ninfer::wait_for_stream(instance.executor->head_stream()));
        });
        trace_rows.clear();
        trace_step_lock.unlock();
    }
    void trace_abort() {
        if (!trace) { return; }
        trace_ctl.abort_step();
        trace_rows.clear();
        if (trace_step_lock.owns_lock()) { trace_step_lock.unlock(); }
    }

    void fail_engine(std::exception_ptr error) {
        trace_abort();
        if (trace) { trace->abort(); } // T6: a failed engine's footer is Aborted, never Complete
        const auto running = std::count_if(
            slots.begin(), slots.end(), [](const Slot& slot) { return slot.request != nullptr; });
        publish_diagnostic(diagnostics, DiagnosticLevel::Error,
                           "worker failure: %s - failing %td running request(s), the Engine "
                           "stops serving",
                           exception_text(error).c_str(), running);
        {
            std::lock_guard lock(queue_mutex);
            failed   = true;
            stopping = true;
        }
        for (auto& slot : slots) {
            if (slot.request) { complete(std::exchange(slot.request, {}), error); }
        }
        queue_cv.notify_all();
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock lock(queue_mutex);
                queue_cv.wait(lock, [&] {
                    return stopping || !pending.empty() || any_active() || session.tasks.pending();
                });
                if (stopping) {
                    session.tasks.close(lock);
                    auto waiting = std::move(pending);
                    pending.clear();
                    lock.unlock();
                    const auto unavailable = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is stopping"));
                    for (auto& item : waiting) { complete(item, unavailable); }
                    for (auto& slot : slots) {
                        if (slot.request) { complete(std::exchange(slot.request, {}), unavailable); }
                    }
                    persist();
                    publish_stats();
                    return;
                }
                session.tasks.run_queued(lock);
            }
            bool worked = true;
            try {
                // An admitted prompt shows as running while its first step computes, which
                // can take as long as the whole prompt.
                if (admit()) { publish_stats(); }
                if (trace) { trace_begin(); }
                try {
                    worked = step();
                } catch (...) {
                    trace_abort();
                    throw;
                }
                if (trace) { trace_end(worked); }
                check_progress();
            } catch (...) { fail_engine(std::current_exception()); }
            publish_stats();
            if (!worked) {
                // Every active request waits for its grammar mask.
                std::unique_lock lock(queue_mutex);
                queue_cv.wait_for(lock, std::chrono::milliseconds(1),
                                  [&] { return stopping || !pending.empty(); });
            }
        }
    }

    void publish_queue() {
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests = static_cast<std::uint32_t>(pending.size());
    }

    void publish_stats() {
        publish_slot_states(*this);
        std::uint32_t running = 0, prefilling = 0, decoding = 0;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            ++running;
            ++(slot.request->decoding ? decoding : prefilling);
        }
        const std::uint64_t kv_tokens = device_kv_tokens(*this);
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests      = static_cast<std::uint32_t>(pending.size());
        stats.running_requests      = running;
        stats.prefilling_requests   = prefilling;
        stats.decode_ready_requests = decoding;
        stats.device_kv_occupied_tokens = kv_tokens;
    }

    // Drops every stored image of a prefix of the request's prompt.
    void drop_stored_prefixes(const Request& r) {
        store.drop_if([&](const Store::Image& image) {
            return image.tokens.size() <= r.prompt_tokens.size() &&
                   std::equal(image.tokens.begin(), image.tokens.end(), r.prompt_tokens.begin());
        });
        std::lock_guard lock(stats_mutex);
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // A clean stop: what the sequences hold goes to the store, the store to the prefix cache file,
    // and what only host pages hold to the disk tier. A failed Engine writes nothing.
    void persist() noexcept {
        if (failed || !store.enabled() || (cache_file.empty() && !store.has_disk_tier())) {
            return;
        }
        try {
            for (std::uint32_t s = 0; s < slots.size(); ++s) { retire(s); }
            if (!cache_file.empty()) {
                save_prefix_cache(store, cache_file, cache_identity, cache_save, diagnostics);
            }
            spill_to_disk_tier(store, diagnostics);
        } catch (...) {}
    }

    // Ends one request whose logits came out non-finite, or whose sampled or licensed token lies
    // outside the vocabulary: thrown where the request's own handler (fail) ends it alone, so the
    // other requests and the Engine go on. Before its first token the request may have computed
    // its prompt wrong or resumed from a wrong prefix, and no later logits have vouched for the
    // images it stored on the way: every stored prefix of its prompt goes, so the same prompt
    // computes again. Later the prompt's logits were finite, and its images stay.
    [[noreturn]] void throw_numerical_failure(const Request& r, TokenId token) {
        if (r.generated.empty()) { drop_stored_prefixes(r); }
        const auto index = r.branch_results.size();
        const bool reading = r.branches && index < r.branches->size();
        const auto prompt = r.prompt_tokens.size() + (reading ? (*r.branches)[index].tokens.size() : 0);
        fail_sample(diagnostics, r.id, token == ops::kSamplerNonFiniteToken, r.generated.size(),
                    numerical_prompt_context(prompt, r.reused, r.reuse_path, reading ? index + 1 : 0));
    }

    // Forget one participant and close the bracket only when it was the last one. All cleanup is
    // idempotent and noexcept: request failure must not replace the primary error.
    void prompt_bracket_forget_id(std::uint64_t id) noexcept {
        for (Slot& slot : slots) {
            if (slot.request && slot.request->id == id) { slot.request->prompt_bracket = 0; }
        }
        auto& ids = prompt_bracket_requests;
        ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
        if (active_prompt_bracket != 0 && ids.empty()) {
            const std::uint64_t owner = active_prompt_bracket;
            active_prompt_bracket = 0;
            try { instance.executor->prompt_phase(false, owner); } catch (...) {}
        }
    }

    void prompt_bracket_leave(const std::shared_ptr<Request>& request) noexcept {
        if (!request || request->prompt_bracket == 0) { return; }
        request->prompt_bracket = 0;
        prompt_bracket_forget_id(request->id);
    }

    // Reap participants whose slot disappeared, which were cancelled, or which already entered
    // decode. This covers cancellation between chunks and prefix/slot reuse even if a caller's
    // exception path did not get to its own cleanup.
    void prompt_bracket_reap() noexcept {
        if (active_prompt_bracket == 0) { return; }
        // In-place reaping avoids allocation in this noexcept cleanup path. forget_id() erases the
        // current ID, so a live entry is the only case that advances the cursor.
        std::size_t at = 0;
        while (at < prompt_bracket_requests.size()) {
            const std::uint64_t id = prompt_bracket_requests[at];
            bool live = false;
            for (const Slot& slot : slots) {
                const auto& request = slot.request;
                if (request && request->id == id &&
                    !request->cancelled.load(std::memory_order_acquire) && !request->decoding) {
                    live = true;
                    break;
                }
            }
            if (live) {
                ++at;
            } else {
                prompt_bracket_forget_id(id);
            }
        }
    }

    void prompt_bracket_join(const std::shared_ptr<Request>& request) {
        prompt_bracket_reap();
        Request& r = *request;
        if (r.prompt_bracket != 0) { return; }
        bool opened = false;
        if (active_prompt_bracket == 0) {
            opened = true;
            std::uint64_t owner = next_prompt_bracket++;
            if (owner == 0) { owner = next_prompt_bracket++; }
            active_prompt_bracket = owner;
            // prompt_bracket_reap() established that no live participant owns the previous
            // bracket, so replacement is authorized; an unapproved owner change still throws.
            try {
                instance.executor->prompt_phase(
                    true, owner, /*replace=*/true, r.reused,
                    static_cast<std::uint32_t>(r.prompt_tokens.size()));
            } catch (...) {
                active_prompt_bracket = 0;
                try { instance.executor->prompt_phase(false, owner); } catch (...) {}
                throw;
            }
        }
        // A live bracket is intentionally shared by the current prefill participants (including a
        // partially completed shared batch). Reap has already removed dead owners; joining a live
        // bracket must not retire it or reset another request's transient ordering.
        r.prompt_bracket = active_prompt_bracket;
        try {
            prompt_bracket_requests.push_back(r.id);
        } catch (...) {
            r.prompt_bracket = 0;
            if (opened) {
                const std::uint64_t owner = active_prompt_bracket;
                active_prompt_bracket = 0;
                try { instance.executor->prompt_phase(false, owner); } catch (...) {}
            }
            throw;
        }
    }

    void prompt_bracket_activate(const std::shared_ptr<Request>& request) {
        prompt_bracket_join(request);
        // Same-owner continuation is a no-op in ExpertDelivery; a new owner starts a fresh
        // transient generation instead of inheriting an abandoned bracket.
        try {
            instance.executor->prompt_phase(
                true, request->prompt_bracket, false, request->reused,
                static_cast<std::uint32_t>(request->prompt_tokens.size()));
        } catch (...) {
            prompt_bracket_leave(request);
            throw;
        }
    }

    struct PromptBracketGuard {
        Impl& engine;
        std::shared_ptr<Request> request;
        bool leave = true;
        int uncaught = std::uncaught_exceptions();
        ~PromptBracketGuard() noexcept {
            // An exceptional exit always releases, even when this chunk would normally retain the
            // bracket for the next one. Normal intermediate chunks set leave=false.
            if (leave || std::uncaught_exceptions() > uncaught) {
                engine.prompt_bracket_leave(request);
            }
        }
    };

    void fail(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        prompt_bracket_leave(request);
        if (!request_error(error)) { std::rethrow_exception(error); }
        if (trace) {
            trace->request(route_trace_v3::RequestEvent::Fail, request->id,
                           std::uint32_t(request->prompt_tokens.size()), request->reused,
                           std::uint32_t(request->generated.size()),
                           request->output.reasoning_tokens(), 0);
            // A failed request's capture is marked Aborted (non-Complete), never a clean trace.
            trace->abort();
        }
        Slot& slot = slots.at(request->slot);
        if (slot.request == request) {
            slot.request       = nullptr;
            slot.fed.clear();
            slot.anchor.clear();
            slot.lookup_cursor = {};
        }
        complete(request, std::move(error));
    }

    // The tokens `held` the prompt starts with.
    static std::uint32_t prefix_reuse(const std::vector<TokenId>& held, const Request& prompt) {
        // A prompt's last token is fed, since its first sample needs the logits there; a
        // branched read's branches bring their own, so it can resume at its prompt's end.
        const auto& tokens     = prompt.prompt_tokens;
        const std::size_t most = prompt.branches ? tokens.size() : tokens.size() - 1;
        if (held.empty() || tokens.empty() || held.size() > most ||
            !std::equal(held.begin(), held.end(), tokens.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(held.size());
    }

    // Where the prompt departs from what a sequence read: their common prefix, at most what
    // prefix_reuse() allows.
    static std::uint32_t departure(const std::vector<TokenId>& held, const Request& prompt) {
        const auto& tokens = prompt.prompt_tokens;
        if (held.empty() || tokens.empty()) { return 0; }
        const std::size_t most =
            std::min(held.size(), prompt.branches ? tokens.size() : tokens.size() - 1);
        return static_cast<std::uint32_t>(
            std::mismatch(held.begin(), held.begin() + std::ptrdiff_t(most), tokens.begin()).first -
            held.begin());
    }

    // The stored image that serves the most of the prompt, and how much.
    [[nodiscard]] std::pair<std::size_t, std::uint32_t> find_stored(const Request& prompt) const {
        return store.best([&](const Store::Image& image) {
            return prefix_reuse(image.tokens, prompt);
        });
    }

    // The message checkpoint at a prompt step's end when the steps copy or read the experts
    // (MessageCheckpoint::on_steps); where they stay on the GPU, as placed.
    [[nodiscard]] std::uint32_t checkpoint_on_steps(std::uint32_t at,
                                                    std::span<const std::uint32_t> frontiers,
                                                    std::span<const ContextMediaMark> media,
                                                    std::uint32_t from) const {
        if (instance.model->expert_residency() == ExpertResidency::Device) { return at; }
        return MessageCheckpoint::on_steps(at, frontiers, media, instance.executor->prompt_step(),
                                           from);
    }

    // Where the prompt departs furthest into what any sequence or stored image read (departure).
    [[nodiscard]] std::uint32_t furthest_departure(const Request& r) const {
        std::uint32_t most = 0;
        for (const Slot& held : slots) {
            if (held.request && !held.request->reusable) { continue; }
            most = std::max(most, departure(held.fed, r));
        }
        for (const auto& image : store.images()) {
            most = std::max(most, departure(image.tokens, r));
        }
        return most;
    }

    // The state before r.departs (on MessageCheckpoint's grain), kept for the next request of the
    // conversation, which likely keeps the prefix up to there and departs after it, where no
    // rewind or checkpoint would serve it (#547): placed where the prompt resumes before that
    // departure. A prompt step ends there, so with the experts off the GPU the prompt passes them
    // once more.
    void place_departure(Request& r, std::uint32_t from) const {
        if (r.departure_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.departure_at));
            r.departure_at = 0;
        }
        const std::uint32_t at = r.departs / MessageCheckpoint::kGrain * MessageCheckpoint::kGrain;
        if (at <= from || at < kMinStoredTokens || at >= r.anchor_at || !image_pays(at)) {
            return;
        }
        for (const std::uint32_t other : kept_states(r)) {
            if (other + MessageCheckpoint::kSeparation > at &&
                at + MessageCheckpoint::kSeparation > other) {
                return;
            }
        }
        r.departure_at = at;
        r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
    }

    // The states a request keeps besides its checkpoint: the shared prefixes, and the anchor when
    // it moved inside the last message's closure.
    [[nodiscard]] static std::vector<std::uint32_t> kept_states(const Request& r) {
        std::vector<std::uint32_t> kept = r.shared_at;
        if (r.checkpoint_at != 0) {
            kept.erase(std::find(kept.begin(), kept.end(), r.checkpoint_at));
        }
        if (r.anchor_at < r.closed_at) {
            kept.insert(std::upper_bound(kept.begin(), kept.end(), r.anchor_at), r.anchor_at);
        }
        return kept;
    }

    // The message checkpoint on the prompt steps that run from `from`: placed when the request is
    // made (from 0) and again where its prompt resumes, whose steps would otherwise end on both
    // sides of a checkpoint placed for steps from 0 and add one.
    void place_checkpoint(Request& r, std::uint32_t from) const {
        const std::vector<std::uint32_t> kept = kept_states(r);
        if (r.checkpoint_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.checkpoint_at));
            r.checkpoint_at = 0;
        }
        if (r.message_checkpoint == 0) { return; }
        if (const std::uint32_t at = checkpoint_on_steps(r.message_checkpoint, kept, {}, from);
            at > from && at >= kMinStoredTokens && at < r.anchor_at && image_pays(at) &&
            !std::binary_search(r.shared_at.begin(), r.shared_at.end(), at)) {
            r.checkpoint_at = at;
            r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
        }
    }

    // Whether a shared prefix or a checkpoint of `tokens` is worth an image: saving it and copying
    // it back take less time than computing its tokens again. The prompt's chunks end where such
    // images lie, so the answer depends on the prefix alone, never on what ran before or beside it:
    // a prompt computes in the same chunks, and to the same values, under any load.
    [[nodiscard]] bool image_pays(std::uint32_t tokens) const {
        const double copy =
            2.0 * double(instance.executor->image_bytes(tokens)) / kImageCopyBytesPerSecond;
        return double(tokens) * kPrefillSecondsPerToken > copy;
    }

    // Keeps the state of sequence `s` up to `tokens` (its live state, or its checkpoint `at`) in
    // the store, unless the store already holds that prefix or it is too short to be worth it.
    void store_image(std::uint32_t s, const std::vector<TokenId>& tokens,
                     const models::hy4_flash::SequenceSnapshot* at, PrefixReusePath path) {
        if (!store.enabled()) { return; }
        const bool frontier = path == PrefixReusePath::SharedStablePrefix ||
                              path == PrefixReusePath::PrivateLongAnchor;
        if (frontier ? !image_pays(static_cast<std::uint32_t>(tokens.size()))
                     : tokens.size() < kMinStoredTokens) {
            return;
        }
        auto& executor      = *instance.executor;
        const auto position = at != nullptr ? at->position : executor.position(s);
        if (position != tokens.size()) { return; } // the state holds other tokens
        store.trim(lineages[s], executor.take_image_floor(s));
        std::optional<std::size_t> bytes;
        try {
            bytes = store.put(
                tokens, std::vector<ContextMediaMark>{}, path, position, lineages[s],
                [&](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
                    return executor.save_image(s, at, pages, page_bytes, first);
                });
        } catch (const HostCopyRefused&) {
            publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                               "Hy4-Flash: prefix save refused by driver; continuing without saving");
            return;
        }
        if (!bytes) { return; }
        std::lock_guard lock(stats_mutex);
        stats.state_d2h_count += 1;
        stats.state_d2h_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // Keeps what sequence `s` holds before its state goes: the prefix its last prompt's turn
    // closed at, and where it ended.
    void retire(std::uint32_t s) {
        Slot& slot          = slots[s];
        const bool anchored = !slot.anchor.empty() && slot.anchor.size() <= slot.fed.size() &&
                              std::equal(slot.anchor.begin(), slot.anchor.end(), slot.fed.begin());
        if (anchored) {
            store_image(s, slot.anchor, &slot.snapshot, slot.anchor_path);
        }
        if (slot.fed != slot.anchor && !slot.disposable) {
            store_image(s, slot.fed, nullptr, PrefixReusePath::PrivateEndpoint);
        }
    }

    // Loads the stored image of `tokens` into sequence `s`; false when the store no longer holds
    // it.
    bool restore_stored(std::uint32_t s, const std::vector<TokenId>& tokens) {
        auto& executor   = *instance.executor;
        std::optional<std::size_t> bytes;
        try {
            bytes = store.load(
                tokens, std::span<const ContextMediaMark>{}, lineages[s],
                [&](const models::hy4_flash::SequenceImage& header, std::span<std::byte* const> pages,
                    std::size_t page_bytes) { executor.load_image(s, header, pages, page_bytes); });
        } catch (const HostCopyRefused&) {
            publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                               "Hy4-Flash: prefix restore refused by driver; recomputing prompt");
            return false;
        }
        if (!bytes) { return false; }
        std::lock_guard lock(stats_mutex);
        stats.state_h2d_count += 1;
        stats.state_h2d_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
        return true;
    }

    // Sequence `s` resumes from the stored image of `tokens`, as a request would; false when the
    // store no longer holds it. Hy4-Flash reads no media.
    bool resume_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                       const std::vector<ContextMediaMark>& media) {
        if (!media.empty() || !restore_stored(s, tokens)) { return false; }
        Slot& slot = slots[s];
        slot.fed   = tokens;
        slot.anchor.clear();
        slot.lookup_cursor = {};
        slot.disposable = false;
        return true;
    }

    // Sequence `s` holds nothing.
    void clear_session(std::uint32_t s) {
        instance.executor->reset(s);
        forget(slots[s]);
    }

    static void forget(Slot& slot) {
        slot.fed.clear();
        slot.anchor.clear();
        slot.lookup_cursor = {};
    }

    // The reuse path of an anchor at the request's anchor_at: its turn closure before the prompt's
    // end, else the end, which the template keeps for a next turn.
    static PrefixReusePath anchor_path(const Request& r) {
        return r.anchor_at < r.prompt_tokens.size() ? PrefixReusePath::PrivateTurnClosure
                                                   : PrefixReusePath::PrivateResponseReplay;
    }

    [[nodiscard]] std::uint32_t reuse(const Slot& slot, const Request& prompt) const {
        if (!reuse_prefixes || !prompt.reusable) { return 0; }
        return std::max(prefix_reuse(slot.fed, prompt), prefix_reuse(slot.anchor, prompt));
    }

    // Moves queued requests into free sequences; returns whether a request left the queue.
    bool admit() {
        bool moved = false;
        for (;;) {
            std::optional<std::uint32_t> best;
            std::shared_ptr<Request> request;
            {
                std::lock_guard lock(queue_mutex);
                if (pending.empty()) { return moved; }
                for (std::uint32_t s = 0; s < slots.size(); ++s) {
                    if (slots[s].request) { continue; }
                    if (!best) {
                        best = s;
                        continue;
                    }
                    const Request& prompt = *pending.front();
                    const auto candidate  = reuse(slots[s], prompt);
                    const auto current   = reuse(slots[*best], prompt);
                    if (candidate > current ||
                        (candidate == current && slots[s].last_used < slots[*best].last_used)) {
                        best = s;
                    }
                }
                if (!best) { return moved; }
                request = std::move(pending.front());
                pending.pop_front();
                moved = true;
            }
            if (Clock::now() > request->deadline) {
                complete(request, std::make_exception_ptr(
                                      RequestError(RequestErrorKind::QueueTimeout,
                                                   "inference request expired in the queue")));
                continue;
            }
            try {
                begin(request, *best);
            } catch (...) { fail(request, std::current_exception()); }
        }
    }

    void begin(const std::shared_ptr<Request>& request, std::uint32_t s) {
        Request& r          = *request;
        Slot& slot          = slots[s];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        r.slot              = s;
        if (prompt_n == 0) { throw std::invalid_argument("prepared prompt is empty"); }
        if (prompt_n > max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prepared prompt exceeds Engine max_context");
        }
        r.admitted           = Clock::now();
        // Resume from the sequence's live state when the prompt continues it, else from its
        // checkpoint at the end of its last prompt when the prompt continues that, else from the
        // longest prefix the store keeps; what the sequence held goes to the store first.
        std::uint32_t reused = 0;
        r.departs            = reuse_prefixes && r.reusable ? furthest_departure(r) : 0;
        if (reuse_prefixes && r.reusable) {
            const std::uint32_t live       = prefix_reuse(slot.fed, r);
            const std::uint32_t anchored   = prefix_reuse(slot.anchor, r);
            const auto [image, from_store] = find_stored(r);
            // A prompt that departs from what the sequence read after its last prompt (a reply the
            // template renders otherwise, a regenerated one) resumes where it departs, the
            // sequence taken back there, when its rings still hold that position's window: the
            // closure of the last prompt, which the anchor at the default boundary would compute
            // again, and the reply's tokens the prompt keeps.
            const std::uint32_t departs = live == 0 ? departure(slot.fed, r) : 0;
            if (departs > std::max(anchored, from_store) &&
                executor.rewind(s, static_cast<std::uint32_t>(slot.fed.size()) - departs)) {
                slot.fed.resize(departs);
                reused       = departs;
                r.reuse_path = PrefixReusePath::PrivateEndpoint;
            } else if (from_store > std::max(live, anchored)) {
                std::vector<TokenId> tokens = store.images()[image].tokens;
                const PrefixReusePath path  = store.images()[image].path;
                // What the sequence held is saved only where the chosen image stays; the save may
                // move it: restore_stored finds it again.
                const auto guard = store.protect(image);
                retire(s);
                if (restore_stored(s, tokens)) {
                    slot.fed = std::move(tokens);
                    slot.anchor.clear();
                    reused       = from_store;
                    r.reuse_path = path;
                }
            } else if (anchored > live) {
                if (slot.fed != slot.anchor && !slot.disposable &&
                    slot.anchor_path != PrefixReusePath::PrivateResponseReplay) {
                    store_image(s, slot.fed, nullptr, PrefixReusePath::PrivateEndpoint);
                }
                executor.restore(s, slot.snapshot);
                slot.fed     = slot.anchor;
                reused       = anchored;
                r.reuse_path = slot.anchor_path;
            } else if (live > 0) {
                reused       = live;
                r.reuse_path = PrefixReusePath::PrivateEndpoint;
            }
        }
        if (reused == 0) {
            if (reuse_prefixes) { retire(s); }
            executor.reset(s);
            slot.fed.clear();
            slot.anchor.clear();
        }
        slot.request    = request;
        slot.last_used  = ++use_clock;
        slot.disposable = r.disposable;
        r.reused = r.prefilled = reused;
        if (trace) {
            trace->request(route_trace_v3::RequestEvent::Begin, r.id, prompt_n, reused, 0, 0, 0);
        }
        r.seen_publication = store.publication();
        place_departure(r, reused);
        if (reused > 0 || r.departure_at != 0) { place_checkpoint(r, reused); }
        if (drafts > 0) {
            r.speculative.enabled      = true;
            r.speculative.backend      = SpeculativeBackend::None;
            r.speculative.draft_window = drafts;
            r.speculative.accepted_per_position.assign(drafts, 0);
        }
        r.prefill_start        = Clock::now();
        r.progress             = r.prefill_start;
        r.constrained          = r.output.grammar_state() != nullptr;
        if (r.constrained) { schedule_mask(r); } // the first token's, while the prompt prefills
        {
            std::lock_guard lock(stats_mutex);
            stats.reused_prompt_tokens += reused;
        }
        if (r.consumer_mode == OutputConsumerMode::Streaming) {
            {
                std::lock_guard lock(r.mutex);
                r.stream_start =
                    GenerationStart{.prompt = r.prompt_summary, .reused_prompt_tokens = reused};
            }
            r.cv.notify_all();
        }
    }

    // The shortest remaining prompt first, so a short or cached request is not held behind a
    // long one; ties go to the earlier request.
    static bool prefills_before(const Request& a, const Request& b) {
        const auto priority = [](const Request& r) {
            return PrefillPriority::prompt(r.prompt_tokens.size(), r.prefilled, r.id);
        };
        return priority(a) < priority(b);
    }

    // One prompt chunk or one decode round; false when there was nothing to run (every active
    // request waits for its grammar mask).
    bool step() {
        std::shared_ptr<Request> prefilling;
        bool decoding = false;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            if (slot.request->decoding) {
                // A request runs a decode step unless its kept logits still wait for their mask.
                decoding = decoding || !slot.request->awaiting_sample || mask_ready(*slot.request);
            } else if (!prefilling || prefills_before(*slot.request, *prefilling)) {
                prefilling = slot.request;
            }
        }
        if (prefilling && (!decoding || decode_run >= decode_rounds_before(*prefilling))) {
            decode_run = 0;
            try {
                // Phase is resolved after begin_prefill (prefix restore, branch eligibility)
                // from the forward passes feed_prompt / branch_step actually run.
                shared_prefill_step(prefilling);
            } catch (...) { fail(prefilling, std::current_exception()); }
            return true;
        }
        if (!decoding) { return false; }
        decode_run += decode_run != UINT32_MAX;
        decode_step();
        return true;
    }

    // The prompt tokens the request's next prefill step computes: with host or disk experts the
    // device cache lacks, a span of several chunks (Executor::prompt_step).
    [[nodiscard]] std::uint32_t prefill_step_tokens(const Request& r) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.branches && r.prefilled == prompt_n) {
            const std::size_t left =
                (*r.branches)[r.branch_results.size()].tokens.size() - r.branch_fed;
            return static_cast<std::uint32_t>(
                std::min<std::size_t>(left, instance.executor->options().prefill_chunk));
        }
        std::uint32_t until = r.prefilled < r.anchor_at ? r.anchor_at : prompt_n;
        for (const std::uint32_t frontier : r.shared_at) {
            if (frontier > r.prefilled) {
                until = std::min(until, frontier);
                break;
            }
        }
        const std::uint32_t remaining = until - r.prefilled;
        const std::uint32_t step      = instance.executor->prompt_step();
        return remaining > step ? balanced_prompt_step(remaining, step, false, 128U) : remaining;
    }

    // Decode rounds that run before a prefill step while other requests generate: the configured
    // rounds per full chunk, proportionally fewer (at least one) before a shorter step, so a short
    // prompt is not held behind a long chunk's worth of decode rounds.
    [[nodiscard]] std::uint32_t decode_rounds_before(const Request& r) const {
        return prefill_delay(decode_rounds_per_prefill, instance.executor->options().prefill_chunk,
                             prefill_step_tokens(r));
    }

    void push_events(Request& r, models::qwen3_5::PublishedOutput published,
                     std::optional<GenerationTimingObservation> timing) {
        const bool streaming               = r.consumer_mode == OutputConsumerMode::Streaming;
        std::vector<TokenLogprob> logprobs = r.output.take_content_logprobs();
        if (published.empty() && !timing && logprobs.empty()) { return; }
        if (streaming && !logprobs.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : published) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content == nullptr) {
                published.push_back(OutputDelta{.channel = OutputChannel::Content});
                content = &published.back();
            }
            content->logprobs = logprobs;
        }
        {
            std::lock_guard lock(r.mutex);
            if (streaming && timing) { r.events.emplace_back(*timing); }
            for (OutputDelta& delta : published) {
                (delta.channel == OutputChannel::Reasoning ? r.reasoning : r.content) += delta.text;
                if (streaming) { r.events.emplace_back(std::move(delta)); }
            }
            r.content_logprobs.insert(r.content_logprobs.end(),
                                      std::make_move_iterator(logprobs.begin()),
                                      std::make_move_iterator(logprobs.end()));
        }
        if (streaming) { r.cv.notify_all(); }
    }


    // Gives `token` the logit -8192 in `count` columns from `column`: the row cannot draw it.
    void ban(const Tensor& logits, std::size_t column, std::size_t count,
             std::optional<TokenId> token, cudaStream_t stream) const {
        if (!token || *token < 0 || static_cast<std::uint32_t>(*token) >= domain) { return; }
        for (std::size_t c = column; c < column + count; ++c) {
            auto* at = static_cast<std::uint16_t*>(logits.data) +
                       c * static_cast<std::size_t>(logits.ne[0]) + static_cast<std::size_t>(*token);
            CUDA_CHECK(cudaMemcpyAsync(at, bf16_neg_mask.p, sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }
    void sample(std::span<const SampleRow> rows, std::int32_t purpose, std::span<TokenId> out,
                std::span<runtime::RawTokenLogprob> logprobs, const Tensor* source = nullptr) {
        const cudaStream_t stream = instance.executor->head_stream();
        const std::size_t n       = rows.size();
        auto* configs             = static_cast<ops::SamplingConfig*>(host_sample->data());
        auto* positions           = reinterpret_cast<std::int32_t*>(configs + slots.size());
        auto* tokens              = positions + slots.size();
        bool masked               = false;
        for (std::size_t b = 0; b < n; ++b) {
            const SampleRow& row = rows[b];
            ops::SamplingConfig config;
            config.temperature       = row.params->temperature;
            config.top_k             = row.params->top_k;
            config.top_p             = row.params->top_p;
            config.min_p             = row.params->min_p;
            config.presence_penalty =
                row.exempt_penalties ? 0.0F : row.params->presence_penalty;
            config.frequency_penalty =
                row.exempt_penalties ? 0.0F : row.params->frequency_penalty;
            config.seed              = row.params->seed;
            config.draw              = row.params->gumbel ? ops::kSampleDrawGumbel
                                                          : ops::kSampleDrawInverseCdf;
            config.token_counts      = row.counts ? static_cast<std::int32_t*>(token_counts.p) +
                                                        std::size_t(row.slot) * domain
                                                  : nullptr;
            if (row.mask != nullptr) {
                auto* words = static_cast<std::uint32_t*>(host_mask->data()) + b * mask_words();
                std::copy_n(row.mask, mask_words(), words);
                config.token_mask =
                    static_cast<const std::uint32_t*>(token_mask.p) + b * mask_words();
                config.token_mask_stride = static_cast<std::int32_t>(mask_words());
                masked                   = true;
            }
            configs[b]   = config;
            positions[b] = static_cast<std::int32_t>(row.position);
        }
        if (masked) {
            CUDA_CHECK(cudaMemcpyAsync(token_mask.p, host_mask->data(),
                                       n * mask_words() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(sample_config.p, configs, n * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sample_position.p, positions, n * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        const auto width = static_cast<std::int32_t>(n);
        Tensor sampled(sample_out.p, DType::I32, {width});
        const Tensor logical(sample_position.p, DType::I32, {width});
        const Tensor logits =
            source != nullptr ? *source : instance.executor->logits(static_cast<std::uint32_t>(n));
        for (std::size_t b = 0; b < n; ++b) { ban(logits, b, 1, rows[b].ban_token, stream); }
        const auto* device_configs = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const bool gather = std::any_of(rows.begin(), rows.end(),
                                        [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = n * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values =
            reinterpret_cast<float*>(host_ids + slots.size() * kMaximumTokenLogprobs);
        if (gather) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, 1, width});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, 1, width});
            Tensor lse(logprob_lse.p, DType::FP32, {1, width});
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            ops::logprob_topk(logits.view({logits.ne[0], 1, width}), device_configs, nullptr,
                              static_cast<std::int32_t>(domain), ids, values, lse, flag,
                              *sample_workspace, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_ids, logprob_ids.p, top * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_values, logprob_values.p, top * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        auto* readout_host_ids = static_cast<std::int32_t*>(host_readout->data());
        auto* readout_host_values =
            reinterpret_cast<float*>(readout_host_ids + slots.size() * kMaximumReadoutTokens);
        const bool read = std::any_of(rows.begin(), rows.end(),
                                      [](const SampleRow& row) { return row.readout != nullptr; });
        if (read) {
            for (std::size_t b = 0; b < n; ++b) {
                if (rows[b].readout == nullptr) { continue; }
                std::copy(rows[b].readout->begin(), rows[b].readout->end(),
                          readout_host_ids + b * kMaximumReadoutTokens);
            }
            CUDA_CHECK(cudaMemcpyAsync(readout_ids.p, readout_host_ids,
                                       n * kMaximumReadoutTokens * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            for (std::size_t b = 0; b < n; ++b) {
                if (rows[b].readout == nullptr) { continue; }
                const auto offset = b * kMaximumReadoutTokens;
                const Tensor ids(static_cast<std::int32_t*>(readout_ids.p) + offset, DType::I32,
                                 {static_cast<std::int32_t>(kMaximumReadoutTokens)});
                Tensor values(static_cast<float*>(readout_values.p) + offset, DType::FP32,
                              {static_cast<std::int32_t>(kMaximumReadoutTokens)});
                ops::readout_logprobs(logits.slice(1, static_cast<std::int32_t>(b), 1), ids,
                                      static_cast<std::int32_t>(rows[b].readout->size()),
                                      static_cast<std::int32_t>(domain), values, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(readout_host_values, readout_values.p,
                                       n * kMaximumReadoutTokens * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        {
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, static_cast<std::int32_t>(domain), device_configs,
                        logical, purpose, *sample_workspace, stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens, sample_out.p, n * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        instance.executor->check_experts();
        for (std::size_t b = 0; b < n; ++b) {
            std::int32_t token = tokens[b];
            if (b == 0 && runtime::consume_armed_numerical_fault(
                              purpose == ops::kSamplePurposePrefill
                                  ? runtime::armed_prefill_numerical_faults
                                  : runtime::armed_decode_numerical_faults)) {
                token = ops::kSamplerNonFiniteToken; // the verification seam of worker_fault.h
            }
            if (token < 0 || std::uint32_t(token) >= domain) {
                // Non-finite logits (the sampler's marker) or an id outside the vocabulary: the
                // row's request ends where it takes the token (throw_numerical_failure).
                // Keep invalid IDs distinct from the sampler's non-finite marker.
                out[b] = token == ops::kSamplerNonFiniteToken ? token : kInvalidSampleId;
                continue;
            }
            out[b] = token;
            if (!rows[b].logprobs) { continue; }
            runtime::RawTokenLogprob& record = logprobs[b];
            record = runtime::RawTokenLogprob{.id = token, .logprob = kLogprobSentinel};
            for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
                const std::size_t slot = b * kMaximumTokenLogprobs + k;
                record.top_ids[k]      = host_ids[slot];
                record.top_values[k]   = host_values[slot];
                if (host_ids[slot] == token) { record.logprob = host_values[slot]; }
            }
            if (rows[b].readout != nullptr) {
                record.readout_count = static_cast<std::uint32_t>(rows[b].readout->size());
                std::copy_n(readout_host_values + b * kMaximumReadoutTokens, record.readout_count,
                            record.readout_values.begin());
            }
        }
    }

    [[nodiscard]] SampleRow sample_row(Request& r) {
        const auto& exec = r.options.execution;
        if (!r.post_thinking && exec.post_thinking_sampling && r.output.reasoning_closed()) {
            r.post_thinking = true;
        }
        return SampleRow{.params = r.post_thinking ? &*exec.post_thinking_sampling : &exec.sampling,
                         .position         = r.position,
                         .slot             = r.slot,
                         .counts           = r.penalties,
                         .exempt_penalties = r.output.in_tool_call(),
                         .logprobs         = exec.logprobs,
                         .mask     = r.mask ? r.mask->masks() : nullptr,
                         .readout  = exec.logprobs && !exec.readout_tokens.empty() &&
                                             r.first_token == Clock::time_point{}
                                         ? &exec.readout_tokens
                                         : nullptr,
                         .ban_token = r.output.banned_token()};
    }

    // --expert-profile-out: every route since warm-up, rewritten at each request boundary.
    void save_expert_profile() {
        if (instance.record_profile.empty()) { return; }
        models::write_expert_profile(instance.record_profile, instance.model->info().artifact_id,
                                     instance.executor->expert_totals());
    }

    void finish(const std::shared_ptr<Request>& request, FinishReason reason) {
        prompt_bracket_leave(request);
        save_expert_profile();
        Request& r = *request;
        GenerationResult result;
        result.prompt              = r.prompt_summary;
        result.generated_token_ids = std::move(r.generated);
        {
            std::lock_guard lock(r.mutex);
            result.content          = std::move(r.content);
            result.reasoning        = std::move(r.reasoning);
            result.content_logprobs = std::move(r.content_logprobs);
        }
        const auto now = Clock::now();
        if (r.first_token == Clock::time_point{}) { r.first_token = r.last_token = now; }
        if (r.prefill_end == Clock::time_point{}) { r.prefill_end = now; }
        result.tool_calls                      = r.output.take_tool_calls();
        result.tool_call_parse                 = r.output.tool_call_parse_diagnostics();
        result.reasoning_tokens                = r.output.reasoning_tokens();
        result.finish_reason                   = reason;
        result.matched_stop_string             = r.output.matched_stop_string();
        result.thinking                        = r.output.thinking_stats();
        result.bad_words                       = r.output.bad_words_stats();
        result.thinking.post_thinking_sampling = r.post_thinking;
        result.reused_prompt_tokens            = r.reused;
        result.prefix_reuse_path               = r.reuse_path;
        result.branches                        = std::move(r.branch_results);
        if (drafts > 0) { result.speculative = r.speculative; }
        result.timings.prepare_seconds         = r.prepare_seconds;
        result.timings.prefill_seconds         = seconds(r.prefill_start, r.prefill_end);
        result.timings.decode_seconds          = seconds(r.prefill_end, r.last_token);
        result.timings.first_token_seconds = r.prepare_seconds + seconds(r.submitted, r.first_token);
        if (r.observation.phase_timings) {
            result.timings.prompt_wall_seconds     = seconds(r.admitted, r.first_token);
            result.timings.generation_wall_seconds = seconds(r.first_token, r.last_token);
        }
        result.timings.total_seconds = r.prepare_seconds + seconds(r.submitted, now);
        Slot& held = slots.at(r.slot);
        if (reuse_prefixes && !r.reusable) { forget(held); }
        held.request = nullptr;
        // The session the sequence keeps, which /slots lists under this slot.
        if (!held.fed.empty()) {
            result.slot           = static_cast<std::int32_t>(r.slot);
            result.session_digest = session_digest(held.fed);
        }
        if (trace) {
            const auto event = reason == FinishReason::Cancelled
                                   ? route_trace_v3::RequestEvent::Cancel
                                   : route_trace_v3::RequestEvent::Finish;
            trace->request(event, r.id, std::uint32_t(r.prompt_tokens.size()), r.reused,
                           std::uint32_t(result.generated_token_ids.size()),
                           result.reasoning_tokens, std::uint32_t(reason));
        }
        complete(request, std::move(result));
    }

    void finish_now(const std::shared_ptr<Request>& request, FinishReason reason) {
        (void)request->output.preview_terminal(reason);
        push_events(*request, request->output.commit_preview(), std::nullopt);
        finish(request, reason);
    }

    // Finishes the request once its sequence holds what its tokens leave: at once when it does
    // (`committed`), else after the speculative round's commit (finish_after_commit).
    void finish_committed(const std::shared_ptr<Request>& request, FinishReason reason,
                          bool committed) {
        if (committed) {
            finish(request, reason);
        } else {
            request->finish_after_commit = reason;
        }
    }

    // Before the first step, take a longer match a peer published since admission.
    // Return no step if the request has ended or has run its branch step.
    std::optional<std::uint32_t> begin_prefill(const std::shared_ptr<Request>& request) {
        prompt_bracket_reap();
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.cancelled.load(std::memory_order_acquire)) {
            finish_now(request, FinishReason::Cancelled);
            return std::nullopt;
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.reused &&
            r.seen_publication != store.publication()) {
            r.seen_publication = store.publication();
            const auto [image, from_store] = find_stored(r);
            if (from_store > r.reused) {
                const auto additional = from_store - r.reused;
                auto tokens = store.images()[image].tokens;
                const auto path = store.images()[image].path;
                if (restore_stored(r.slot, tokens)) {
                    forget(slot);
                    slot.fed     = std::move(tokens);
                    r.reuse_path = path;
                    r.reused = r.prefilled = from_store;
                    place_departure(r, from_store);
                    place_checkpoint(r, from_store);
                    std::lock_guard lock(stats_mutex);
                    stats.reused_prompt_tokens += additional;
                }
            }
        }
        if (r.branches && r.prefilled == prompt_n) {
            branch_step(request);
            return std::nullopt;
        }
        const std::uint32_t n = prefill_step_tokens(r);
        if (n == 0) { throw std::logic_error("hy4-flash: an empty prefill step"); }
        return n;
    }

    void prefill_step(const std::shared_ptr<Request>& request) {
        const std::optional<std::uint32_t> n = begin_prefill(request);
        if (n) { feed_prompt(request, *n); }
    }

    // Runs the request's next `n` prompt tokens alone, then ends the step.
    void feed_prompt(const std::shared_ptr<Request>& request, std::uint32_t n) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        // A branched read's last chunk takes the first branches into its pass when the first fits
        // beside it: the sequence keeps the chunk's rows and the branches run from its end.
        std::vector<TokenId> branch_tokens;
        std::vector<std::uint32_t> lengths;
        if (r.branches && r.prefilled + n == prompt_n && n < executor.options().prefill_chunk) {
            next_branches(r, executor.options().prefill_chunk - n, branch_tokens, lengths);
        }
        prompt_bracket_activate(request);
        PromptBracketGuard bracket{*this, request, true};
        // Instrument every forward_into pass of the call: prompt chunk (n tokens) and each
        // branch (lengths[b] tokens); forward_prompt_branches runs 1 + lengths.size() passes.
        trace_ctl.forward_prompt(r.prefilled, n, prompt_n, lengths);
        if (lengths.empty()) {
            // A chunk before the prompt's end leaves no logits: its last block only writes its
            // keys and values.
            executor.forward(r.slot, chunk, r.prefilled + n < prompt_n ? 0U : 1U);
        } else {
            executor.forward_prompt_branches(r.slot, chunk, branch_tokens, lengths);
        }
        // Intermediate chunks retain the shared bracket. The destructor also covers exceptions;
        // finish_prompt() and fail() are idempotent backstops for every other exit.
        bracket.leave = (r.prefilled + n >= prompt_n);
        end_prefill(request, n, 0, 1, lengths);
    }

    // A prompt without branches, whose step may share a pass with other prompts'.
    [[nodiscard]] static bool plain_prompt(const Request& r) { return !r.branches; }

    // A prompt step of `lead` that also takes the steps of other plain prompts that are prefilling,
    // in prefills_before order, while they fit one prompt chunk (Executor::forward_pieces): their
    // rows go through every layer's products, routers and experts in one call, so a burst of short
    // prompts reads the weights (and copies the missing experts) once instead of once a prompt, and
    // each first token comes after one pass instead of one pass and its decode rounds a prompt. A
    // step that does not end its prompt may take the room left, at least kMinSharedPiece tokens. A
    // prompt that could start from the prefix a packed prompt is about to store waits for it.
    void shared_prefill_step(const std::shared_ptr<Request>& lead) {
        auto& executor = *instance.executor;
        if (!executor.shares_prompt_passes() || !plain_prompt(*lead)) {
            prefill_step(lead);
            return;
        }
        const std::optional<std::uint32_t> lead_n = begin_prefill(lead);
        if (!lead_n) { return; }
        const std::uint32_t chunk = executor.options().prefill_chunk;
        // A span of several chunks runs alone.
        if (*lead_n > chunk) {
            feed_prompt(lead, *lead_n);
            return;
        }
        struct Packed {
            std::shared_ptr<Request> request;
            std::uint32_t tokens = 0;
        };
        std::vector<Packed> packed{{lead, *lead_n}};
        std::uint32_t total = *lead_n;
        std::vector<std::shared_ptr<Request>> candidates;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request != lead && !slot.request->decoding &&
                plain_prompt(*slot.request)) {
                candidates.push_back(slot.request);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return prefills_before(*a, *b); });
        const auto shares_store = [&](const Request& r) {
            if (!reuse_prefixes || !r.reusable) { return false; }
            const auto frontier = store.next_frontier(r.shared_at, r.prefilled, r.reused);
            if (frontier == 0) { return false; }
            return std::any_of(packed.begin(), packed.end(), [&](const Packed& p) {
                const Request& q = *p.request;
                return q.reusable && q.prefilled < frontier &&
                       std::binary_search(q.shared_at.begin(), q.shared_at.end(), frontier) &&
                       std::equal(r.prompt_tokens.begin(), r.prompt_tokens.begin() + frontier,
                                  q.prompt_tokens.begin());
            });
        };
        for (const auto& request : candidates) {
            if (chunk - total < kMinSharedPiece) { break; }
            if (shares_store(*request)) { continue; }
            std::optional<std::uint32_t> n;
            try {
                n = begin_prefill(request);
            } catch (...) {
                fail(request, std::current_exception());
                continue;
            }
            if (!n) { continue; }
            const auto left = static_cast<std::uint32_t>(request->prompt_tokens.size()) -
                              request->prefilled;
            if (*n > chunk - total) {
                // Only a step that does not end its prompt is cut to the room left.
                if (*n == left) { continue; }
                n = chunk - total;
            }
            packed.push_back({request, *n});
            total += *n;
        }
        if (packed.size() == 1) {
            feed_prompt(lead, *lead_n);
            return;
        }
        std::vector<models::hy4_flash::PromptPiece> pieces;
        std::vector<std::uint32_t> columns;
        std::uint32_t rows = 0;
        for (const Packed& p : packed) {
            const Request& r = *p.request;
            const bool ends  = r.prefilled + p.tokens == r.prompt_tokens.size();
            pieces.push_back(
                {.sequence = r.slot,
                 .tokens   = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, p.tokens),
                 .logits   = ends});
            columns.push_back(ends ? rows++ : 0);
        }
        try {
            for (const auto& p : packed) { prompt_bracket_activate(p.request); }
            // Executor::forward_pieces loops forward_into per piece: each piece is one pass
            // of piece.tokens.size() rows, not one pass of `total` rows.
            bool all_tail = true;
            for (const Packed& pk : packed) {
                if (pk.request->prefilled + pk.tokens !=
                    pk.request->prompt_tokens.size()) {
                    all_tail = false;
                    break;
                }
            }
            const route_trace_v3::Phase piece_phase =
                all_tail ? route_trace_v3::Phase::PromptTail : route_trace_v3::Phase::Prefill;
            for (const auto& piece : pieces) {
                trace_ctl.forward_piece(piece_phase, std::uint32_t(piece.tokens.size()));
            }
            executor.forward_pieces(pieces);
        } catch (...) {
            for (const auto& p : packed) { prompt_bracket_leave(p.request); }
            const std::exception_ptr error = std::current_exception();
            for (std::size_t i = 1; i < packed.size(); ++i) { fail(packed[i].request, error); }
            throw;
        }
        {
            std::lock_guard lock(stats_mutex);
            ++stats.shared_prefill_passes;
            stats.shared_prefill_requests += packed.size();
        }
        for (std::size_t i = 0; i < packed.size(); ++i) {
            const Request& r = *packed[i].request;
            if (r.prefilled + packed[i].tokens == r.prompt_tokens.size()) {
                prompt_bracket_leave(packed[i].request);
            }
            try {
                end_prefill(packed[i].request, packed[i].tokens, columns[i], std::max(rows, 1U));
            } catch (...) { fail(packed[i].request, std::current_exception()); }
        }
    }

    // After the request's next `n` prompt tokens ran (their logits, when they end the prompt, in
    // column `column` of `rows`; a branched read's first branches `lengths` beside them): its
    // bookkeeping, a stored prefix or anchor where the step ends at one, and at the prompt's end
    // its first token.
    void end_prefill(const std::shared_ptr<Request>& request, std::uint32_t n,
                     std::uint32_t column, std::uint32_t rows,
                     std::span<const std::uint32_t> lengths = {}) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        slot.fed.insert(slot.fed.end(), chunk.begin(), chunk.end());
        r.prefilled += n;
        r.progress = Clock::now();
        count_prefill(r, r.prefilled - r.reused, r.progress);
        if (reuse_prefixes && r.reusable &&
            std::binary_search(r.shared_at.begin(), r.shared_at.end(), r.prefilled)) {
            store_image(r.slot, slot.fed, nullptr,
                        r.prefilled == r.checkpoint_at || r.prefilled == r.departure_at
                            ? PrefixReusePath::PrivateLongAnchor
                            : PrefixReusePath::SharedStablePrefix);
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.anchor_at) {
            executor.snapshot(r.slot, slot.snapshot);
            slot.anchor_path = anchor_path(r);
            slot.anchor = slot.fed;
        }
        if (r.observation.prompt_progress) {
            CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
            executor.check_experts();
            {
                std::lock_guard lock(r.mutex);
                r.stream_progress =
                    PromptProgress{.total_prompt_tokens     = prompt_n,
                                   .reused_prompt_tokens    = r.reused,
                                   .processed_prompt_tokens = r.prefilled,
                                   .elapsed_ns = elapsed_ns(r.admitted, Clock::now())};
            }
            r.cv.notify_all();
        }
        if (r.prefilled < prompt_n) { return; }
        if (!lengths.empty()) {
            read_branches(request, lengths);
            return;
        }
        if (r.branches) { return; } // the next steps run the branches
        finish_prompt(request, column, rows);
    }

    // One step of a branched read: the current branch's next tokens, from the snapshot at the
    // prompt's end when the branch begins, and once they are in, its first token read. When the
    // last branch is read, the request publishes the first branch's token and finishes.
    void branch_step(const std::shared_ptr<Request>& request) {
        Request& r                        = *request;
        Slot& slot                        = slots[r.slot];
        auto& executor                    = *instance.executor;
        const auto prompt_n               = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const runtime::ReadBranch& branch = (*r.branches)[r.branch_results.size()];
        // Branches that fit a prompt chunk run in shared passes, which leave the sequence at the
        // prompt's end (branch_pass); a longer one runs alone, chunk by chunk, from the snapshot
        // it leaves at the prompt's end.
        const std::size_t room = std::min<std::size_t>(executor.options().prefill_chunk,
                                                       executor.options().max_context - prompt_n);
        if (r.branch_fed == 0 && branch.tokens.size() <= room) {
            if (slot.fed != r.prompt_tokens) {
                if (slot.anchor != r.prompt_tokens) {
                    throw std::logic_error("a branched read lost the state at its prompt's end");
                }
                executor.restore(r.slot, slot.snapshot);
                slot.fed = slot.anchor;
            }
            branch_pass(request);
            return;
        }
        // A branch starts from the state at the prompt's end: the sequence's own at the first
        // branch, kept in its snapshot (the anchor) for the others.
        if (r.branch_fed == 0) {
            if (slot.fed == r.prompt_tokens) {
                if (slot.anchor != slot.fed) {
                    executor.snapshot(r.slot, slot.snapshot);
                    slot.anchor_path = PrefixReusePath::PrivateResponseReplay;
                    slot.anchor = slot.fed;
                }
            } else {
                if (slot.anchor != r.prompt_tokens) {
                    throw std::logic_error("a branched read lost the state at its prompt's end");
                }
                executor.restore(r.slot, slot.snapshot);
                slot.fed = slot.anchor;
            }
        }
        const std::uint32_t n = prefill_step_tokens(r);
        const auto chunk      = std::span<const TokenId>(branch.tokens).subspan(r.branch_fed, n);
        prompt_bracket_activate(request);
        PromptBracketGuard bracket{*this, request, true};
        trace_ctl.forward_branch_chunk(n);
        executor.forward(r.slot, chunk, r.branch_fed + n < branch.tokens.size() ? 0U : 1U);
        slot.fed.insert(slot.fed.end(), chunk.begin(), chunk.end());
        r.branch_fed += n;
        bracket.leave = (r.branch_fed >= branch.tokens.size());
        r.progress = Clock::now();
        if (r.branch_fed < branch.tokens.size()) { return; }
        SampleRow row = sample_row(r);
        row.readout   = branch.readout_tokens.empty() ? nullptr : &branch.readout_tokens;
        TokenId token = 0;
        runtime::RawTokenLogprob record;
        sample(std::span(&row, 1), ops::kSamplePurposePrefill, std::span(&token, 1),
               std::span(&record, 1));
        if (token < 0) { throw_numerical_failure(r, token); }
        if (r.branch_results.empty()) {
            r.branch_token  = token;
            r.branch_record = record;
        }
        r.branch_results.push_back(BranchResult{
            .prompt_tokens = prompt_n + static_cast<std::uint32_t>(branch.tokens.size()),
            .first         = instance.frontend.token_logprob(record)});
        r.branch_fed = 0;
        if (r.branch_results.size() < r.branches->size()) { return; }
        finish_prompt(request);
    }

    // The read's next branches that fit `room` tokens of a pass together; the branches take cache
    // slots one after another past the prompt.
    void next_branches(const Request& r, std::size_t room, std::vector<TokenId>& tokens,
                       std::vector<std::uint32_t>& lengths) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        room = std::min<std::size_t>(room, instance.executor->options().max_context - prompt_n);
        for (std::size_t b = r.branch_results.size();
             b < branches.size() && lengths.size() < models::hy4_flash::Executor::kMaxLogitRows &&
             tokens.size() + branches[b].tokens.size() <= room;
             ++b) {
            tokens.insert(tokens.end(), branches[b].tokens.begin(), branches[b].tokens.end());
            lengths.push_back(static_cast<std::uint32_t>(branches[b].tokens.size()));
        }
    }

    // The next branches of a branched read that fit one prompt chunk together, in one pass from
    // the sequence at the prompt's end (Executor::forward_branches), which leaves it there.
    void branch_pass(const std::shared_ptr<Request>& request) {
        Request& r     = *request;
        auto& executor = *instance.executor;
        std::vector<TokenId> tokens;
        std::vector<std::uint32_t> lengths;
        next_branches(r, executor.options().prefill_chunk, tokens, lengths);
        prompt_bracket_activate(request);
        PromptBracketGuard bracket{*this, request, true};
        const bool last = r.branch_results.size() + lengths.size() >= r.branches->size();
        bracket.leave = last;
        // Executor::forward_branches runs one forward_into pass per branch length.
        trace_ctl.forward_branch_lengths(lengths);
        executor.forward_branches(r.slot, tokens, lengths);
        r.progress = Clock::now();
        read_branches(request, lengths);
    }

    // The first tokens of the branches a pass just ran (`lengths`, the read's next ones), a lane's
    // worth of rows at a time; the request finishes after its last branch.
    void read_branches(const std::shared_ptr<Request>& request,
                       std::span<const std::uint32_t> lengths) {
        Request& r          = *request;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        const std::size_t first                          = r.branch_results.size();
        const Tensor logits =
            instance.executor->logits(static_cast<std::uint32_t>(lengths.size()));
        const std::size_t width = slots.size();
        for (std::size_t at = 0; at < lengths.size(); at += width) {
            const std::size_t n = std::min(width, lengths.size() - at);
            std::vector<SampleRow> rows(n, sample_row(r));
            for (std::size_t k = 0; k < n; ++k) {
                const runtime::ReadBranch& branch = branches[first + at + k];
                rows[k].readout = branch.readout_tokens.empty() ? nullptr : &branch.readout_tokens;
            }
            std::vector<TokenId> sampled(n);
            std::vector<runtime::RawTokenLogprob> records(n);
            const Tensor source =
                logits.slice(1, static_cast<std::int32_t>(at), static_cast<std::int32_t>(n));
            sample(rows, ops::kSamplePurposePrefill, sampled, records, &source);
            for (std::size_t k = 0; k < n; ++k) {
                if (sampled[k] < 0) { throw_numerical_failure(r, sampled[k]); }
                if (r.branch_results.empty()) {
                    r.branch_token  = sampled[k];
                    r.branch_record = records[k];
                }
                const auto own = static_cast<std::uint32_t>(branches[first + at + k].tokens.size());
                r.branch_results.push_back(
                    BranchResult{.prompt_tokens = prompt_n + own,
                                 .first         = instance.frontend.token_logprob(records[k])});
            }
        }
        if (r.branch_results.size() < branches.size()) { return; }
        finish_prompt(request);
    }

    // Adds the prompt tokens the request computed since its last count (`computed` in all) and
    // the time since to the stats, so the throughput line shows a long prompt while it runs.
    void count_prefill(Request& r, std::uint32_t computed, Clock::time_point now) {
        const Clock::time_point from = std::max(r.prefill_start, r.prefill_counted_at);
        std::lock_guard lock(stats_mutex);
        if (computed > r.prefill_counted) {
            stats.computed_prefill_tokens += computed - r.prefill_counted;
            r.prefill_counted = computed;
        }
        if (now > from) { stats.prefill_seconds_total += seconds(from, now); }
        r.prefill_counted_at = now;
    }

    // The prompt is in (and a branched read's branches): the request takes its first token and
    // decodes from there.
    void finish_prompt(const std::shared_ptr<Request>& request, std::uint32_t column = 0,
                       std::uint32_t rows = 1) {
        prompt_bracket_leave(request);
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
        executor.check_experts();
        r.prefill_end = Clock::now();
        count_prefill(r, prompt_n - r.reused, r.prefill_end);
        const auto& exec = r.options.execution;
        const std::uint32_t capacity =
            effective_output_capacity(exec.requested_output_tokens, max_context, prompt_n);
        r.budget.emplace(capacity, exec.requested_output_tokens <= capacity
                                       ? FinishReason::OutputLimit
                                       : FinishReason::ContextCapacity);
        r.penalties = exec.sampling.presence_penalty != 0.0F ||
                      exec.sampling.frequency_penalty != 0.0F ||
                      (exec.post_thinking_sampling &&
                       (exec.post_thinking_sampling->presence_penalty != 0.0F ||
                        exec.post_thinking_sampling->frequency_penalty != 0.0F));
        if (r.penalties) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts.p) +
                                           std::size_t(r.slot) * domain,
                                       0, std::size_t(domain) * sizeof(std::int32_t),
                                       executor.head_stream()));
        }
        r.position = prompt_n;
        r.decoding = true;
        // The first token's mask began with the request; when it is not done yet, the prompt's
        // last logits wait for it instead of the engine thread.
        if (r.branches) {
            accept(request, r.branch_token, &r.branch_record, Draws{});
            return;
        }
        const Tensor logits = executor.logits(rows);
        if (!mask_ready(r)) {
            defer_sample(r, logits, column, ops::kSamplePurposePrefill);
            return;
        }
        if (!mask_usable(request)) { return; }
        const SampleRow row = sample_row(r);
        TokenId token       = 0;
        runtime::RawTokenLogprob logprob;
        const Tensor source(static_cast<std::uint8_t*>(logits.data) +
                                std::size_t(column) * vocab_rows * sizeof(__nv_bfloat16),
                            DType::BF16, {logits.ne[0], 1});
        sample(std::span(&row, 1), ops::kSamplePurposePrefill, std::span(&token, 1),
               std::span(&logprob, 1), &source);
        accept(request, token, row.logprobs ? &logprob : nullptr,
               Draws{.logits = &source, .purpose = ops::kSamplePurposePrefill});
        next_mask(request);
    }

    [[nodiscard]] bool active(const std::shared_ptr<Request>& request) const {
        return slots.at(request->slot).request == request;
    }

    // Where the logits that drew a round's tokens are: token i's in column `column + i` of
    // `logits`, drawn for `purpose`. A banned word's hold keeps its token's.
    struct Draws {
        const Tensor* logits = nullptr;
        std::size_t column   = 0;
        std::int32_t purpose = ops::kSamplePurposeDecode;
    };

    // Applies the output policy to a sampled token: publishes what it accepts, then either
    // finishes the request or queues what its next decode step feeds.
    void accept(const std::shared_ptr<Request>& request, TokenId token,
                const runtime::RawTokenLogprob* logprob, const Draws& draws) {
        if (token < 0) { throw_numerical_failure(*request, token); }
        (void)accept(request, std::span<const TokenId>(&token, 1),
                     logprob != nullptr ? std::span<const runtime::RawTokenLogprob>(logprob, 1)
                                        : std::span<const runtime::RawTokenLogprob>{},
                     true, draws);
        check_capacity(request);
    }

    // Banned words: the round's token `index` begins a hold. The request keeps the logits that
    // drew it and how many tokens its sequence had read before it.
    void keep_words_hold(Request& r, std::uint32_t index, bool committed, const Draws& draws) {
        if (draws.logits == nullptr) {
            throw std::logic_error("a banned word's hold began without the logits of its token");
        }
        const std::size_t bytes  = vocab_rows * sizeof(__nv_bfloat16);
        const std::size_t stride = static_cast<std::size_t>(draws.logits->ne[0]) *
                                   sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(draws.logits->data) + (draws.column + index) * stride,
            bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.words_fed     = slots[r.slot].fed.size() + (committed ? 0 : 1) + index;
        r.words_purpose = draws.purpose;
    }

    // Banned words: takes the request back to the state before generated token `words_rewind`,
    // the hold's, and draws that position again from the hold's logits once the grammar's mask,
    // which bans the dropped token there, is ready (next_mask). A speculative round calls it once
    // it has committed the tokens before the hold.
    void complete_words_rewind(Request& r) {
        const std::uint32_t to = *r.words_rewind;
        r.lookup_index.reset();
        r.words_rewind.reset();
        auto& executor = *instance.executor;
        Slot& slot     = slots[r.slot];
        if (!r.words_fed || to > r.generated.size() || slot.fed.size() < *r.words_fed) {
            throw std::logic_error("banned-word rewind without the hold it returns to");
        }
        const std::size_t back_to = *r.words_fed;
        const std::span<const TokenId> dropped(r.generated.data() + to, r.generated.size() - to);
        if (r.penalties) {
            runtime::uncount_tokens(static_cast<std::int32_t*>(token_counts.p) +
                                        std::size_t(r.slot) * domain,
                                    dropped, executor.head_stream());
        }
        r.budget->release(static_cast<std::uint32_t>(dropped.size()));
        r.generated.resize(to);
        if (r.hold_fed && *r.hold_fed > back_to) { r.hold_fed.reset(); }
        if (slot.fed.size() > back_to) {
            const auto tokens = static_cast<std::uint32_t>(slot.fed.size() - back_to);
            if (!executor.rewind(r.slot, tokens)) {
                throw std::logic_error("Hy4-Flash could not return to a banned word's hold");
            }
            slot.fed.resize(back_to);
            r.position -= tokens;
        }
        r.feed.clear();
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes, bytes,
            cudaMemcpyDeviceToDevice, executor.head_stream()));
        r.awaiting_sample  = true;
        r.awaiting_purpose = r.words_purpose;
        r.redrawing        = true;
        r.mask.reset();
    }

    // A turn that ended at a stop string: the sequence goes back to what it had read before the
    // token that begins the match, the state the visible text continues, when its rings still
    // hold that position's window. Otherwise it keeps its live state, which no later prompt
    // continues.
    void rewind_to_hold(Request& r) {
        r.lookup_index.reset();
        r.stop_rewind = false;
        Slot& slot    = slots[r.slot];
        if (!r.hold_fed || *r.hold_fed >= slot.fed.size()) { return; }
        const auto tokens = static_cast<std::uint32_t>(slot.fed.size() - *r.hold_fed);
        if (instance.executor->rewind(r.slot, tokens)) { slot.fed.resize(*r.hold_fed); }
    }

    // A request whose next feed would pass the context finishes.
    void check_capacity(const std::shared_ptr<Request>& request) {
        if (active(request) && request->position + request->feed.size() > max_context) {
            finish_now(request, FinishReason::ContextCapacity);
        }
    }

    // The same for a run of sampled tokens (a speculative round's licensed tokens), without the
    // capacity check, which the caller makes once the round's position is known: returns how many
    // of them the policy accepted. The next step feeds the last accepted one (the first when none
    // was, as a single sampled token is fed whatever the policy decides).
    // `committed`: the sequence has read what the tokens follow; a speculative round, which has
    // yet to read its anchor, commits after the policy has decided, and a request the policy
    // ends there finishes after that commit.
    std::uint32_t accept(const std::shared_ptr<Request>& request, std::span<const TokenId> tokens,
                         std::span<const runtime::RawTokenLogprob> logprobs, bool committed,
                         const Draws& draws) {
        Request& r                    = *request;
        const OutputDecision decision = r.output.preview_model(tokens, r.budget->remaining(),
                                                               r.budget->limit_reason(), logprobs);
        const auto now = Clock::now();
        if (r.first_token == Clock::time_point{}) { r.first_token = now; }
        r.last_token = now;
        r.progress   = now;
        if (decision.accepted_tokens > tokens.size()) {
            throw std::logic_error("output policy accepted more than the sampled tokens");
        }
        const std::uint32_t accepted = decision.accepted_tokens;
        if (accepted > 0) {
            r.generated.insert(r.generated.end(), tokens.begin(), tokens.begin() + accepted);
            r.budget->commit(accepted);
        }
        std::optional<GenerationTimingObservation> timing;
        if (r.observation.live_timings) {
            timing = GenerationTimingObservation{
                .generated_tokens      = static_cast<std::uint32_t>(r.generated.size()),
                .prompt_elapsed_ns     = elapsed_ns(r.admitted, r.first_token),
                .generation_elapsed_ns = elapsed_ns(r.first_token, now)};
        }
        push_events(r, r.output.commit_preview(), timing);
        {
            std::lock_guard lock(stats_mutex);
            stats.committed_decode_tokens += accepted;
        }
        // The match of a stop string began at accepted token `stop_hold_after`: the sequence had
        // read, or will have once the round commits, this many tokens before it.
        if (accepted > 0 && decision.stop_hold_after && *decision.stop_hold_after < accepted) {
            r.hold_fed = slots[r.slot].fed.size() + (committed ? 0 : 1) + *decision.stop_hold_after;
        }
        if (!decision.bad_words_hold_alive) { r.words_fed.reset(); }
        if (decision.bad_words_hold_after) {
            keep_words_hold(r, *decision.bad_words_hold_after, committed, draws);
        }
        if (decision.bad_words_rewind) {
            // A banned word was completed: the output stands at its hold again.
            r.words_rewind = *decision.bad_words_rewind;
            if (committed) {
                // The draw counted the round's token, which the output did not take.
                if (r.penalties) {
                    runtime::uncount_tokens(static_cast<std::int32_t*>(token_counts.p) +
                                                std::size_t(r.slot) * domain,
                                            tokens.subspan(accepted),
                                            instance.executor->head_stream());
                }
                complete_words_rewind(r);
            }
            return accepted;
        }
        if (decision.finished()) {
            if (decision.stop_cut) {
                if (committed) {
                    rewind_to_hold(r);
                } else {
                    r.stop_rewind = true;
                }
            }
            finish_committed(request, decision.finish_reason, committed);
            return accepted;
        }
        r.feed.assign(1, tokens[accepted > 0 ? accepted - 1 : 0]);
        if (decision.continuation == ContinuationAction::ApplyTargetControl) {
            // A reached thinking budget or the loop guard's conclusion closes the reasoning the
            // model opened: append the control span (<guidance></think>) to the next step's feed.
            const auto pending_control = r.output.pending_control_tokens();
            const std::vector<TokenId> control(pending_control.begin(), pending_control.end());
            const OutputDecision forced = r.output.preview_control(control, r.budget->remaining());
            if (forced.accepted_tokens != control.size() || forced.finished()) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "thinking control preview returned an invalid decision");
            }
            r.generated.insert(r.generated.end(), control.begin(), control.end());
            r.budget->commit(static_cast<std::uint32_t>(control.size()));
            trace_ctl.add_control(std::uint32_t(control.size()));
            push_events(r, r.output.commit_preview(), std::nullopt);
            r.feed.insert(r.feed.end(), control.begin(), control.end());
        }
        if (r.cancelled.load(std::memory_order_acquire)) {
            (void)r.output.preview_terminal(FinishReason::Cancelled);
            push_events(r, r.output.commit_preview(), std::nullopt);
            finish_committed(request, FinishReason::Cancelled, committed);
        }
        return accepted;
    }

    // Whether the request's next step can be a speculative round: an Engine with drafts, room for
    // the round in the context and the output, and no switch of sampling parameters pending (a
    // reasoning block that has not closed yet when the request samples its answer differently).
    [[nodiscard]] bool speculates(const Request& r) const {
        // A structured row speculates while its masks are cheap enough for the round to fill its
        // columns during the verification; otherwise it decodes plainly, a mask ahead.
        return drafts > 0 && (!r.constrained || r.mask_cost.speculates()) && r.feed.size() == 1 &&
               r.position + 2 <= max_context &&
               r.output.model_token_budget_remaining(r.budget->remaining()) > 1 &&
               !(r.options.execution.post_thinking_sampling && !r.post_thinking);
    }

    // The drafts a round takes while `decoding` requests decode at once. Each verified row routes to
    // its own experts, so the rows a round adds cost more as requests join; Gemma 4's measurement of
    // this on an RTX 3090 (two requests gain with one draft each and lose with three, four lose with
    // one) sets the same bounds here.
    [[nodiscard]] std::uint32_t round_drafts(std::size_t decoding) const noexcept {
        return decoding == 1 ? drafts : decoding <= 3 ? 1U : 0U;
    }

    // Context lookup (--lookup-ngram N): when the request's last N tokens, its anchor last, appeared
    // earlier in its sequence, up to `steps` tokens that followed then; verification keeps the
    // output exact. The count proposed, 0 without a match.
    std::uint32_t lookup(Request& r, std::uint32_t steps, TokenId* out) {
        std::vector<TokenId>& ledger = slots[r.slot].fed;
        ledger.push_back(r.feed.front());
        const std::uint32_t found = runtime::lookup_draft(
            ledger, lookup_ngram, steps, out, slots[r.slot].lookup_cursor, &r.lookup_index);
        ledger.pop_back();
        return found;
    }

    // One step of every decoding request. Those whose context lookup proposes a continuation
    // run one speculative round together, the rest one batched decode step.
    void decode_step() {
        hy41_t2::ControllerScope scope(ready_first.get());
        prompt_bracket_reap();
        for (const Slot& slot : slots) {
            if (slot.request && slot.request->decoding) { prompt_bracket_leave(slot.request); }
        }
        std::vector<std::shared_ptr<Request>> alone, batch, speculative;
        std::vector<std::vector<TokenId>> proposals;
        // How many leading drafts of each proposal came from DFly2.1 (0 = pure context lookup;
        // < proposal.size() = DFly2.1 extended by verified context copy, upstream 1868d5516).
        std::vector<std::uint32_t> model_prefix;
        std::size_t decoding = 0;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request->decoding) { ++decoding; }
        }
        const std::uint32_t steps = round_drafts(decoding);
        std::vector<std::shared_ptr<Request>> deferred;
        double dfly_draft_ms = 0.0;
        int dfly_step_kind   = -1;
        // T5 width controller: a lone decoding request (its round time is its own), M4's cost rule
        // on (its fallback values feed the controller), and an executor that drafts.
        const bool t5_active = use_t5_width && use_dfly_cost_rule && decoding == 1;
        int t5_drafts_made   = 0;
        t5_last_probs_n      = 0;
        if (t5_active) {
            const auto es = instance.executor->expert_stats();
            t5_demand_before = {es.ram_miss_count, es.file_miss_count,
                                (es.hits + es.ram_miss_count + es.file_miss_count) > 0};
        }
        for (const Slot& slot : slots) {
            // A copy: finishing or failing the request clears its slot.
            const std::shared_ptr<Request> request = slot.request;
            if (!request || !request->decoding) { continue; }
            if (request->awaiting_sample) {
                // Its logits wait for its grammar mask; a cancellation need not.
                if (mask_ready(*request)) {
                    if (mask_usable(request)) { deferred.push_back(request); }
                } else if (request->cancelled.load(std::memory_order_acquire)) {
                    finish_now(request, FinishReason::Cancelled);
                }
                continue;
            }
            if (request->feed.size() > 1) {
                alone.push_back(request);
                continue;
            }
            if (steps > 0 && speculates(*request)) {
                // T6 matched histories show T=1 and T>=2 use different arithmetic and can
                // flip a non-tied greedy token. Keep the M4 decision at that boundary; T5
                // chooses the multi-row window. Sampled proposals retain the full T5 rule.
                const bool greedy = sample_row(*request).params->temperature == 0.0F;
                const std::uint32_t ctx_room =
                    request->position + 1 < max_context ? (max_context - request->position - 1) : 0U;
                const std::uint32_t step_room = std::min(steps, ctx_room);
                std::vector<TokenId> proposal(step_room);
                const std::uint32_t lsteps =
                    use_lookup_scale ? std::min(step_room, lookup_long_cap)
                                     : std::min(step_room, lookup_max_draft);
                std::uint32_t found =
                    (lookup_ngram != 0 && lsteps != 0 &&
                     !(lookup_disable && use_t5_width && has_dfly21))
                        ? lookup(*request, lsteps, proposal.data())
                        : 0;
                if (found != 0 && use_t5_width && has_dfly21 &&
                    (lookup_min_match > 0 || lookup_min_surv > 0.0F)) {
                    // Gate weak lookup matches so they fall through to CUDA-graphed DFly2.1 (#95).
                    if (lookup_min_surv > 0.0F && request->speculative.ngram_drafted_tokens >= 4) {
                        float lhist[models::hy4_flash::kT5HistSlots]{};
                        request->t5_lookup.hist(lhist);
                        if (lhist[0] < lookup_min_surv) { found = 0; }
                    }
                    if (found != 0 && lookup_min_match > 0) {
                        std::vector<TokenId>& ledger = slots[request->slot].fed;
                        ledger.push_back(request->feed.front());
                        const bool ok = runtime::lookup_copies(
                            ledger, slots[request->slot].lookup_cursor, lookup_min_match);
                        ledger.pop_back();
                        if (!ok) { found = 0; }
                    }
                }
                if (found != 0 && use_lookup_scale) {
                    // Match-length-scaled lookup depth (NINFER_LOOKUP_SCALE=1), reusing
                    // runtime::lookup_copies (lookup_draft.h:258): exact long copy matches
                    // (>= lookup_long_min tokens matching cursor.lag) keep up to lookup_long_cap
                    // drafts; shorter hot re-acquires / short n-grams cap at lookup_short_cap.
                    std::vector<TokenId>& ledger = slots[request->slot].fed;
                    ledger.push_back(request->feed.front());
                    const bool is_long = runtime::lookup_copies(
                        ledger, slots[request->slot].lookup_cursor, lookup_long_min);
                    ledger.pop_back();
                    if (!is_long) {
                        found = std::min(found, lookup_short_cap);
                    }
                }
                if (found != 0 && t5_active && use_t5_lookup_trim) {
                    // Diagnostic opt-in only (NINFER_HY4_T5_LOOKUP_TRIM=1). Default bypasses
                    // choose_lookup() so zero-cost lookup matches always keep all found drafts
                    // (up to --lookup-draft-tokens), fixing edit_t0's 493->381 collapse.
                    if (has_dfly21) {
                        models::hy4_flash::Dfly21DraftRule rule{};
                        dfly_cost_rule.fill(request->dfly_survival, rule);
                        t5_width.begin_round(t5_fallback(rule));
                    }
                    found = std::uint32_t(t5_width.choose_lookup(int(found), request->t5_lookup));
                    if (found == 0) { request->t5_lookup.observe(0, 0); }
                }
                if (found != 0) {
                    proposal.resize(found);
                    proposals.push_back(std::move(proposal));
                    speculative.push_back(request);
                    model_prefix.push_back(0);
                    continue;
                }
                if (has_dfly21) {
                    const auto rem = request->output.model_token_budget_remaining(
                        request->budget->remaining());
                    const std::uint32_t room = std::uint32_t(
                        std::min<std::size_t>({step_room, rem > 1 ? rem - 1 : std::size_t(0)}));
                    const std::uint32_t dfly_limit =
                        dfly_chain_enabled ? std::min<std::uint32_t>(14U, room)
                                           : std::min<std::uint32_t>(dfly_max_draft, room);
                    const std::uint32_t cap = std::min(room, dfly_limit);
                    // Helper: snap Q = 1 + k (> 8) down to exp/v2-kernels pre-captured decode
                    // graph buckets {10, 12, 16, 24} (k in {9, 11, 15, 23}), never below floor_k.
                    const auto snap_bucket = [&](int k, int floor_k) {
                        if (!snap_verify_buckets || k <= 7) { return k; }
                        static constexpr int kBuckets[] = {23, 15, 11, 7};
                        for (const int b : kBuckets) {
                            if (b <= k && b >= floor_k) { return b; }
                        }
                        return k;
                    };
                    // Helper: invoke Executor::dfly21_draft, forwarding keyed Gumbel sampler when
                    // exp/v2-kernels exposes the defaulted 8-arg overload (upstream ab36a6faf).
                    const auto call_dfly = [&](std::uint32_t max_d, TokenId* out_t, float* out_c,
                                               std::function<bool(const float*, int)> need_fn) {
                        const ops::SamplingConfig dcfg =
                            runtime::draft_sampling(*sample_row(*request).params);
                        const ops::SamplingConfig* dcfg_ptr =
                            (dcfg.draw == ops::kSampleDrawGumbel && dcfg.temperature > 0.0F)
                                ? &dcfg
                                : nullptr;
                        return call_dfly21_draft(*instance.executor, request->slot,
                                                 request->feed.front(), max_d, out_t, out_c,
                                                 std::move(need_fn), dcfg_ptr,
                                                 std::int32_t(request->position));
                    };
                    if (cap > 0) {
                        if (t5_active) {
                            models::hy4_flash::Dfly21DraftRule rule{};
                            dfly_cost_rule.fill(request->dfly_survival, rule);
                            t5_width.begin_round(t5_fallback(rule));
                            // Unified skip/keep/choose across greedy & sampled using T5's
                            // deterministic analytical cost curve and per-request calibration.
                            const bool skip =
                                t5_width.skip_drafts(request->t5_dfly, rule.hist, int(cap));
                            if (skip) {
                                request->dfly_survival.observe(0, 0);
                                request->t5_dfly.observe(0, 0);
                                dfly_step_kind = 0;
                            } else {
                                const auto dt0 = Clock::now();
                                float conf[models::hy4_flash::kT5MaxDrafts]{};
                                const std::int32_t made = call_dfly(
                                    cap, proposal.data(), conf, [&](const float* c, int j) {
                                        return t5_width.keep(c, j, rule.hist, greedy,
                                                             &request->t5_cal);
                                    });
                                const double ms = seconds(dt0, Clock::now()) * 1e3;
                                dfly_draft_ms += ms;
                                t5_drafts_made = std::max(0, int(made));
                                const double sunk_ms =
                                    t5_width.config().use_analytical_cost
                                        ? t5_width.predicted_draft_ms(t5_drafts_made)
                                        : ms;
                                int take = t5_width.choose(conf, t5_drafts_made, rule.hist, sunk_ms,
                                                           nullptr, greedy, &request->t5_cal);
                                if (take > 0) {
                                    const int dfly_take = take;
                                    proposal.resize(std::size_t(dfly_take));
                                    // Post-DFly Verified Lookup Extension (ported & adapted from
                                    // upstream iamwavecut/ninfer-all 1868d5516 + 9a661b228):
                                    // Extend high-confidence full DFly proposals via exact suffix
                                    // match over committed history up to growing copy_width (K<=23)
                                    // at 0 ms GPU cost, with zero false fires on edits!
                                    // Require full DFly window (dfly_take == cap, so DFly did NOT
                                    // stop early on a low-confidence branch/digit/JSON value),
                                    // high tip confidence, and no zero-accept streak (a single 0/4
                                    // miss immediately vetoes further lookup on non-copy requests).
                                    if (post_dfly_lookup && request->ngram_zero_streak == 0 &&
                                        dfly_take == int(cap) &&
                                        std::uint32_t(dfly_take) >= post_dfly_min_take &&
                                        room > std::uint32_t(dfly_take) &&
                                        conf[dfly_take - 1] >= 0.85F) {
                                        const std::uint32_t eff_ngram =
                                            lookup_ngram != 0 ? lookup_ngram : 8U;
                                        const std::uint32_t max_cw =
                                            request->speculative.ngram_accepted_tokens >= 4
                                                ? std::max(post_dfly_init_w, request->copy_width)
                                                : post_dfly_init_w;
                                        const std::uint32_t cw_cap =
                                            std::min<std::uint32_t>(room, max_cw);
                                        const std::size_t src_limit =
                                            post_dfly_prompt_only
                                                ? request->prompt_tokens.size()
                                                : ~std::size_t(0);
                                        if (cw_cap > std::uint32_t(dfly_take)) {
                                            runtime::extend_copy(
                                                slots[request->slot].fed, request->feed.front(),
                                                proposal, eff_ngram, cw_cap, post_dfly_min_match,
                                                &slots[request->slot].lookup_cursor, src_limit);
                                            if (proposal.size() > std::size_t(dfly_take)) {
                                                // Boundary-tolerant geometric continuation posterior
                                                // (paired with ngram_zero_streak == 0 shutoff above):
                                                // counts observed accepts vs single boundary stops
                                                // so a 3/4 end-of-block stop stays active (~0.976)
                                                // while non-copies shut off after 1 zero-accept round.
                                                const float g_acc   = float(request->ngram_geom_accepts);
                                                const float g_trial = g_acc + float(request->ngram_geom_stops);
                                                const float copy_p  = std::clamp(
                                                    (39.4F + g_acc) / (40.0F + g_trial), 0.10F,
                                                    0.995F);
                                                const int ext_take = t5_width.choose_extended(
                                                    conf, dfly_take, int(proposal.size()), copy_p,
                                                    rule.hist, sunk_ms, nullptr, greedy,
                                                    &request->t5_cal);
                                                take = std::max(dfly_take,
                                                                snap_bucket(ext_take, dfly_take));
                                                proposal.resize(std::size_t(take));
                                            }
                                        }
                                    } else if (take > 7) {
                                        take = snap_bucket(take, 7);
                                        proposal.resize(std::size_t(take));
                                    }
                                    const int rec_n =
                                        std::min(dfly_take, models::hy4_flash::kT5MaxDrafts);
                                    std::copy_n(conf, rec_n, t5_last_probs);
                                    t5_last_probs_n = rec_n;
                                    t5_last_greedy  = greedy;
                                    dfly_step_kind  = 1 + take;
                                    proposals.push_back(std::move(proposal));
                                    speculative.push_back(request);
                                    model_prefix.push_back(std::uint32_t(dfly_take));
                                    continue;
                                }
                                // Drafts made but none worth a row: the round is a plain step,
                                // and the first draft counts as unverified for the probe.
                                request->t5_dfly.observe(0, 0);
                                dfly_step_kind = 1;
                            }
                        } else if (use_dfly_cost_rule) {
                            models::hy4_flash::Dfly21DraftRule rule{};
                            dfly_cost_rule.fill(request->dfly_survival, rule);
                            if (models::hy4_flash::Dfly21DraftRuleAdapt::skip_drafts(
                                    rule, int(cap) + 1)) {
                                request->dfly_survival.observe(0, 0);
                                dfly_step_kind = 0;
                            } else {
                                const auto dt0 = Clock::now();
                                float conf[models::hy4_flash::kT5MaxDrafts]{};
                                const std::int32_t take = call_dfly(
                                    cap, proposal.data(), conf, [&](const float* c, int j) {
                                        return models::hy4_flash::dfly21_draft_rule_keep(c, j,
                                                                                         rule);
                                    });
                                dfly_draft_ms += seconds(dt0, Clock::now()) * 1e3;
                                if (take > 0) {
                                    dfly_step_kind = 1 + int(take);
                                    proposal.resize(std::size_t(take));
                                    proposals.push_back(std::move(proposal));
                                    speculative.push_back(request);
                                    model_prefix.push_back(std::uint32_t(take));
                                    continue;
                                }
                                dfly_step_kind = 1;
                            }
                        } else {
                            float conf[models::hy4_flash::kT5MaxDrafts]{};
                            const bool need_conf = dfly_adaptive.enabled ||
                                                   dfly_adaptive.conf_thresh > 0.0F ||
                                                   dfly_adaptive.cum_conf_min > 0.0F;
                            const std::int32_t n = call_dfly(
                                cap, proposal.data(), need_conf ? conf : nullptr, {});
                            int take = n;
                            if (take > 0 && need_conf) {
                                float vram_hit = 1.0F;
                                if (dfly_adaptive.enabled) {
                                    const auto es = instance.executor->expert_stats();
                                    static const bool use_tiered = [] {
                                        const char* e = std::getenv("NINFER_DFLY_COST_TRACK");
                                        return e && e[0] && std::strcmp(e, "0") != 0;
                                    }();
                                    if (use_tiered) {
                                        static const float rw = [] {
                                            const char* e = std::getenv("NINFER_DFLY_RAM_WEIGHT");
                                            return (e && e[0]) ? std::strtof(e, nullptr) : 0.28F;
                                        }();
                                        vram_hit = dfly_hit_tracker.update_tiered(
                                            es.hits, es.ram_miss_count, es.file_miss_count, rw,
                                            (es.hits + es.ram_miss_count + es.file_miss_count) > 0);
                                    } else {
                                        vram_hit = dfly_hit_tracker.update(
                                            es.hits, es.misses, (es.hits + es.misses) > 0);
                                    }
                                }
                                take = models::hy4_flash::dfly21_choose_verify_len(
                                    conf, take, dfly_adaptive, vram_hit);
                            }
                            if (take > 0) {
                                proposal.resize(std::size_t(take));
                                proposals.push_back(std::move(proposal));
                                speculative.push_back(request);
                                model_prefix.push_back(std::uint32_t(take));
                                continue;
                            }
                        }
                    }
                }
            }
            batch.push_back(request);
        }
        if (alone.empty() && batch.empty() && speculative.empty() && deferred.empty()) {
            return;
        }
        // The decoding requests alone, every one drafting: a step the batch gate times, plain while
        // plain steps of that many requests commit tokens faster than rounds.
        const bool batch_gated = !no_batch_gate && deferred.empty() && alone.empty() &&
                                 batch.empty() && speculative.size() == decoding;
        if (batch_gated && decoding == 1) { batch_gate.lone(speculative.front()->id); }
        if (batch_gated && !batch_gate.speculates(decoding)) {
            batch.insert(batch.end(), speculative.begin(), speculative.end());
            speculative.clear();
            proposals.clear();
            model_prefix.clear();
        }
        std::vector<std::pair<std::shared_ptr<Request>, std::size_t>> gated_from;
        if (batch_gated) {
            for (const auto* group : {&batch, &speculative}) {
                for (const auto& request : *group) {
                    gated_from.emplace_back(request, request->generated.size());
                }
            }
        }
        const auto start = Clock::now();
        if (!deferred.empty()) { sample_deferred(deferred); }
        for (const auto& request : alone) {
            // The control span that closes the reasoning, after the token before it: one forward
            // of all of them, then the token after.
            Request& r = *request;
            if (r.constrained && !r.mask) { schedule_mask(r); }
            trace_ctl.forward_control(std::uint32_t(r.feed.size()));
            // A decode step, though it goes through Executor::forward (whose execute_body is
            // is_prefill=true): tagging it from is_prefill would make the tier treat the decode
            // control span as a prompt chunk and stop learning from it.
            instance.executor->forward(r.slot, r.feed, 1,
                                       models::hy4_flash::Executor::Phase::Decode);
            Slot& slot = slots[r.slot];
            slot.fed.insert(slot.fed.end(), r.feed.begin(), r.feed.end());
            r.position += static_cast<std::uint32_t>(r.feed.size());
            if (!mask_ready(r)) {
                defer_sample(r, instance.executor->logits(1), 0, ops::kSamplePurposeDecode);
                continue;
            }
            const SampleRow row = sample_row(r);
            TokenId token       = 0;
            runtime::RawTokenLogprob logprob;
            sample(std::span(&row, 1), ops::kSamplePurposeDecode, std::span(&token, 1),
                   std::span(&logprob, 1));
            try {
                if (!mask_usable(request)) { continue; }
                const Tensor logits = instance.executor->logits(1);
                accept(request, token, row.logprobs ? &logprob : nullptr, Draws{.logits = &logits});
                next_mask(request);
            } catch (...) { fail(request, std::current_exception()); }
        }
        if (!batch.empty()) { plain_step(batch); }
        if (!speculative.empty()) { speculative_round(speculative, proposals, model_prefix); }
        const double step_seconds = seconds(start, Clock::now());
        if (t5_active && alone.empty() && deferred.empty() &&
            (batch.size() + speculative.size() == 1)) {
            // The round's verified rows: the anchor and the drafts the round took (budget-capped
            // inside speculative_round; t5_last_rows reports them), 1 for a plain step.
            const int rows = speculative.empty() ? 1 : int(t5_last_rows);
            const auto es  = instance.executor->expert_stats();
            const models::hy4_flash::T5DemandCounters after{
                es.ram_miss_count, es.file_miss_count,
                (es.hits + es.ram_miss_count + es.file_miss_count) > 0};
            t5_width.observe(rows, step_seconds * 1e3, dfly_draft_ms, t5_drafts_made,
                             models::hy4_flash::t5_demand_delta(t5_demand_before, after));
        }
        if (has_dfly21 && use_dfly_cost_rule && dfly_step_kind >= 0 &&
            alone.empty() && deferred.empty() && (batch.size() + speculative.size() == 1)) {
            dfly_cost_rule.observe_ms(dfly_step_kind, dfly_draft_ms + step_seconds * 1e3);
        }
        if (batch_gated) {
            std::size_t tokens = 0;
            for (const auto& [request, before] : gated_from) {
                tokens += request->generated.size() > before ? request->generated.size() - before : 0;
            }
            batch_gate.observe(decoding, static_cast<std::uint32_t>(tokens), step_seconds);
        }
        std::lock_guard lock(stats_mutex);
        stats.decode_rounds += 1;
        stats.decode_row_rounds += alone.size() + batch.size() + speculative.size();
        stats.decode_seconds_total += step_seconds;
    }

    // Keeps logits row `row` of `source` for the request until its grammar mask is ready.
    void defer_sample(Request& r, const Tensor& source, std::size_t row, std::int32_t purpose) {
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
                                   static_cast<const std::uint8_t*>(source.data) + row * bytes, bytes,
                                   cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.awaiting_sample  = true;
        r.awaiting_purpose = purpose;
    }

    // Samples requests whose kept logits now have their masks.
    void sample_deferred(const std::vector<std::shared_ptr<Request>>& ready) {
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        for (const std::int32_t purpose : {ops::kSamplePurposePrefill, ops::kSamplePurposeDecode}) {
            std::vector<std::shared_ptr<Request>> group;
            for (const auto& request : ready) {
                if (request->awaiting_purpose == purpose) { group.push_back(request); }
            }
            if (group.empty()) { continue; }
            std::vector<SampleRow> rows;
            for (std::size_t j = 0; j < group.size(); ++j) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::uint8_t*>(deferred_logits.p) + j * bytes,
                    static_cast<const std::uint8_t*>(saved_logits.p) + std::size_t(group[j]->slot) * bytes,
                    bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
                rows.push_back(sample_row(*group[j]));
            }
            const Tensor source(deferred_logits.p, DType::BF16,
                                {static_cast<std::int32_t>(vocab_rows), static_cast<std::int32_t>(group.size())});
            std::vector<TokenId> sampled(group.size());
            std::vector<runtime::RawTokenLogprob> logprobs(group.size());
            sample(rows, purpose, sampled, logprobs, &source);
            for (std::size_t j = 0; j < group.size(); ++j) {
                group[j]->awaiting_sample = false;
                if (purpose == ops::kSamplePurposeDecode && drafts > 0 && !group[j]->redrawing) {
                    ++group[j]->speculative.fallback_steps;
                }
                group[j]->redrawing = false;
                try {
                    accept(group[j], sampled[j], rows[j].logprobs ? &logprobs[j] : nullptr,
                           Draws{.logits = &source, .column = j, .purpose = purpose});
                    next_mask(group[j]);
                } catch (...) { fail(group[j], std::current_exception()); }
            }
        }
    }

    void plain_step(const std::vector<std::shared_ptr<Request>>& batch) {
        auto& executor = *instance.executor;
        std::vector<std::uint32_t> sequences;
        std::vector<TokenId> tokens;
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            tokens.push_back(request->feed.front());
            // A structured row without its mask yet starts it now, to fill while the step runs.
            if (request->constrained && !request->mask) { schedule_mask(*request); }
        }
        trace_ctl.forward_decode(std::uint32_t(batch.size()));
        executor.decode(sequences, tokens);
        // A grammar row whose mask is still being computed keeps its logits for later; the decode
        // step itself did not wait for the mask.
        const Tensor logits = executor.logits(static_cast<std::uint32_t>(batch.size()));
        std::vector<std::shared_ptr<Request>> now;
        std::vector<std::size_t> columns;
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const auto& request = batch[b];
            slots[request->slot].fed.push_back(request->feed.front());
            request->position += 1;
            if (mask_ready(*request)) {
                now.push_back(request);
                columns.push_back(b);
            } else {
                defer_sample(*request, logits, b, ops::kSamplePurposeDecode);
            }
        }
        std::vector<SampleRow> rows;
        for (const auto& request : now) { rows.push_back(sample_row(*request)); }
        std::optional<Tensor> source;
        if (now.size() != batch.size() && !now.empty()) {
            const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
            for (std::size_t j = 0; j < now.size(); ++j) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(deferred_logits.p) + j * bytes,
                                           static_cast<const std::uint8_t*>(logits.data) + columns[j] * bytes,
                                           bytes, cudaMemcpyDeviceToDevice, executor.head_stream()));
            }
            source.emplace(Tensor(deferred_logits.p, DType::BF16,
                                  {static_cast<std::int32_t>(vocab_rows), static_cast<std::int32_t>(now.size())}));
        }
        std::vector<TokenId> sampled(now.size());
        std::vector<runtime::RawTokenLogprob> logprobs(now.size());
        if (!now.empty()) {
            sample(rows, ops::kSamplePurposeDecode, sampled, logprobs, source ? &*source : nullptr);
        }
        for (std::size_t b = 0; b < now.size(); ++b) {
            if (drafts > 0) { ++now[b]->speculative.fallback_steps; }
            try {
                if (!mask_usable(now[b])) { continue; }
                accept(now[b], sampled[b], rows[b].logprobs ? &logprobs[b] : nullptr,
                       Draws{.logits = source ? &*source : &logits,
                             .column = source ? b : columns[b]});
                next_mask(now[b]);
            } catch (...) { fail(now[b], std::current_exception()); }
        }
    }

    // One round of each request: the target verifies the anchor and its context's proposal at once,
    // the acceptance licenses a run of tokens on the device (the accepted drafts and a correction or
    // bonus, each the target's own keyed draw, so the output is what plain decoding samples), the
    // output policy takes what it accepts of the run, and the executor commits the tokens fed up to
    // the last of them.
    void speculative_round(const std::vector<std::shared_ptr<Request>>& batch,
                           const std::vector<std::vector<TokenId>>& proposals,
                           const std::vector<std::uint32_t>& model_prefix) {
        // Immediate verification after a cancelled/finished prompt must not open its journal
        // before the old bracket has been retired. Other participants keep their shared bracket.
        for (const auto& request : batch) { prompt_bracket_leave(request); }
        auto& executor      = *instance.executor;
        const std::size_t b = batch.size();
        std::vector<std::uint32_t> sequences;
        std::vector<TokenId> anchors;
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            anchors.push_back(request->feed.front());
        }
        std::vector<TokenId> all_drafts(b * drafts);
        std::vector<std::uint32_t> draft_extents(b);
        for (std::size_t j = 0; j < b; ++j) {
            draft_extents[j] = static_cast<std::uint32_t>(proposals[j].size());
            std::copy(proposals[j].begin(), proposals[j].end(),
                      all_drafts.begin() + std::ptrdiff_t(j * drafts));
        }
        // Each row verifies the drafts its output budget leaves room for (the correction takes one
        // more token).
        for (std::size_t j = 0; j < b; ++j) {
            const auto remaining = batch[j]->output.model_token_budget_remaining(
                batch[j]->budget->remaining());
            draft_extents[j] =
                static_cast<std::uint32_t>(std::min<std::size_t>(draft_extents[j], remaining - 1));
        }
        const std::size_t k = std::max<std::size_t>(
            1, *std::max_element(draft_extents.begin(), draft_extents.end()));
        const std::size_t w = k + 1;
        const auto columns  = static_cast<std::int32_t>(w);
        t5_last_rows        = b == 1 ? std::uint32_t(draft_extents[0] + 1) : std::uint32_t(w);
        std::vector<TokenId> proposed;
        proposed.reserve(b * k);
        for (std::size_t j = 0; j < b; ++j) {
            proposed.insert(proposed.end(), all_drafts.begin() + std::ptrdiff_t(j * drafts),
                            all_drafts.begin() + std::ptrdiff_t(j * drafts + k));
        }
        // The rows are packed at their own widths, no row verifying columns it cannot take; a row
        // that gathers logprobs keeps every row at the round's width, the layout their gather reads.
        const bool packed = std::none_of(batch.begin(), batch.end(), [](const auto& request) {
            return request->options.execution.logprobs;
        });
        std::vector<std::uint32_t> widths(b);
        std::vector<std::int32_t> starts(b);
        std::vector<TokenId> tokens;
        for (std::size_t j = 0; j < b; ++j) {
            const std::size_t own = packed ? draft_extents[j] : k;
            starts[j]             = static_cast<std::int32_t>(tokens.size());
            widths[j]             = static_cast<std::uint32_t>(own + 1);
            tokens.push_back(anchors[j]);
            tokens.insert(tokens.end(), proposed.begin() + std::ptrdiff_t(j * k),
                          proposed.begin() + std::ptrdiff_t(j * k + own));
        }
        const auto verified_columns = static_cast<std::int32_t>(tokens.size());
        // A structured row's masks, one per column after its own drafts, fill in parallel while
        // the verification runs.
        std::vector<std::shared_ptr<runtime::GrammarMaskJob>> column_masks(b);
        for (std::size_t j = 0; j < b; ++j) {
            if (!batch[j]->constrained) { continue; }
            const std::size_t own = std::min<std::size_t>(draft_extents[j], k);
            allow_rewinds(*batch[j]);
            column_masks[j] = runtime::GrammarMaskJob::start(
                *batch[j]->output.grammar_state(), mask_words(),
                std::vector<TokenId>(proposed.begin() + std::ptrdiff_t(j * k),
                                     proposed.begin() + std::ptrdiff_t(j * k + own)));
        }
        // Multi-token PRE_DFLY_LA hook (#6a): kick L1+L2 lookahead over ALL [anchor, drafts...]
        // (including post-DFly lookup extensions) when exp/v2-kernels exposes pre_verify_lookahead.
        if (b == 1 && !tokens.empty()) { maybe_pre_verify_lookahead(executor, tokens); }
        trace_ctl.forward_verify(std::uint32_t(tokens.size()));
        executor.verify(sequences, tokens, widths);

        const cudaStream_t stream = executor.head_stream();
        std::vector<SampleRow> rows;
        for (const auto& request : batch) { rows.push_back(sample_row(*request)); }
        // The rows' sampling, each column of a structured row masked as its drafts before it leave
        // the grammar. A row whose grammar cannot serve samples unmasked and fails after the round.
        // Packed into host_spec for 1 single H2D copy + 1 single D2H copy (upstream e6226b342).
        auto* configs = static_cast<ops::SamplingConfig*>(host_spec->data());
        std::vector<std::string> mask_failures(b);
        bool masked = false;
        for (std::size_t j = 0; j < b; ++j) {
            const SampleRow& row = rows[j];
            ops::SamplingConfig config;
            config.temperature       = row.params->temperature;
            config.top_k             = row.params->top_k;
            config.top_p             = row.params->top_p;
            config.min_p             = row.params->min_p;
            config.presence_penalty =
                row.exempt_penalties ? 0.0F : row.params->presence_penalty;
            config.frequency_penalty =
                row.exempt_penalties ? 0.0F : row.params->frequency_penalty;
            config.seed              = row.params->seed;
            config.draw              = row.params->gumbel ? ops::kSampleDrawGumbel
                                                          : ops::kSampleDrawInverseCdf;
            config.token_counts      = row.counts ? static_cast<std::int32_t*>(token_counts.p) +
                                                        std::size_t(row.slot) * domain
                                                  : nullptr;
            if (const auto& job = column_masks[j]) {
                job->wait();
                batch[j]->mask_cost.observe(job->seconds());
                mask_failures[j] = runtime::grammar_mask_problem(*job);
                if (mask_failures[j].empty()) {
                    // Columns past the row's own drafts are never taken; they stay unrestricted.
                    auto* words = static_cast<std::uint32_t*>(host_mask->data()) + j * w * mask_words();
                    std::copy_n(job->masks(), job->columns() * mask_words(), words);
                    std::fill(words + job->columns() * mask_words(), words + w * mask_words(),
                              ~std::uint32_t{0});
                    config.token_mask =
                        static_cast<const std::uint32_t*>(token_mask.p) + j * w * mask_words();
                    config.token_mask_stride = static_cast<std::int32_t>(mask_words());
                    masked                   = true;
                }
            }
            configs[j] = config;
        }
        if (masked) {
            CUDA_CHECK(cudaMemcpyAsync(token_mask.p, host_mask->data(),
                                       b * w * mask_words() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        // The rows' drafts, live draft counts, tokens fed before the round and first columns
        // follow their sampling configs in ONE H2D copy (upstream e6226b342).
        auto* staged = reinterpret_cast<std::int32_t*>(configs + b);
        std::copy(proposed.begin(), proposed.end(), staged);
        for (std::size_t j = 0; j < b; ++j) {
            staged[b * k + j]       = static_cast<std::int32_t>(draft_extents[j]);
            staged[b * (k + 1) + j] = static_cast<std::int32_t>(batch[j]->position);
            staged[b * (k + 2) + j] = starts[j];
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_inputs.p, configs,
                                   b * (sizeof(ops::SamplingConfig) + (k + 3) * 4),
                                   cudaMemcpyHostToDevice, stream));
        const auto rows_n         = static_cast<std::int32_t>(b);
        const Tensor logits       = executor.logits(static_cast<std::uint32_t>(verified_columns));
        for (std::size_t j = 0; j < b; ++j) {
            ban(logits, std::size_t(starts[j]), widths[j], rows[j].ban_token, stream);
        }
        const auto* device_config = static_cast<const ops::SamplingConfig*>(spec_inputs.p);
        auto* const inputs =
            reinterpret_cast<std::int32_t*>(static_cast<ops::SamplingConfig*>(spec_inputs.p) + b);
        auto* const run_words = static_cast<std::int32_t*>(spec_run.p);
        const Tensor drafted(inputs, DType::I32, {static_cast<std::int32_t>(k), rows_n});
        // The tokens' logprob records, from the distributions their columns are drawn from,
        // before the acceptance adds the round's tokens to the penalty counts.
        const bool gather     = std::any_of(rows.begin(), rows.end(),
                                            [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = b * w * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values     = reinterpret_cast<float*>(
            host_ids + slots.size() * (std::size_t(drafts) + 1) * kMaximumTokenLogprobs);
        if (gather) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, rows_n});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, rows_n});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, rows_n});
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, rows_n}), device_config, &drafted,
                              static_cast<std::int32_t>(domain), ids, values, lse, flag,
                              *sample_workspace, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_ids, logprob_ids.p, top * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_values, logprob_values.p, top * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        for (std::size_t j = 0; j < b; ++j) {
            if (!rows[j].counts) { continue; }
            const std::size_t at = std::size_t(rows[j].slot) * domain * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(counts_backup.p) + at,
                                       static_cast<const std::byte*>(token_counts.p) + at,
                                       std::size_t(domain) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        Tensor targets(spec_targets.p, DType::I32, {verified_columns});
        ops::argmax(logits, targets, static_cast<std::int32_t>(domain), stream);
        Tensor extents(inputs + b * k, DType::I32, {rows_n});
        Tensor lengths(inputs + b * (k + 1), DType::I32, {rows_n});
        Tensor round_anchors(spec_anchors.p, DType::I32, {rows_n});
        Tensor licensed(run_words, DType::I32, {columns, rows_n});
        Tensor counts(run_words + b * w, DType::I32, {rows_n});
        Tensor accepted(run_words + b * (w + 1), DType::I32, {rows_n});
        {
            auto scope = sample_workspace->scope();
            const Tensor column_starts(inputs + b * (k + 2), DType::I32, {rows_n});
            ops::speculative_accept_coupled_drafts(
                targets, logits, drafted, extents, lengths, round_anchors, licensed, counts,
                accepted, static_cast<std::int32_t>(domain), device_config, *sample_workspace,
                stream, &column_starts);
        }
        auto* host = staged + b * (k + 3);
        CUDA_CHECK(
            cudaMemcpyAsync(host, run_words, b * (w + 2) * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        instance.executor->check_experts();

        // The output policy takes its part of each licensed run; the executor then keeps the tokens
        // fed up to the last one taken.
        std::vector<std::uint32_t> kept(b, 1);
        std::vector<char> failed(b, 0);
        for (std::size_t j = 0; j < b; ++j) {
            const auto& request           = batch[j];
            Request& r                    = *request;
            const std::int32_t licensed_n = host[b * w + j];
            const std::int32_t drafts_n   = host[b * w + b + j];
            const std::int32_t* run       = host + j * w;
            if (licensed_n < 1 || licensed_n > columns) {
                throw std::runtime_error("Hy4-Flash verification returned an invalid licensed run");
            }
            // Non-finite logits (the sampler's marker) or an id outside the vocabulary in the run:
            // this request ends, the round's other rows commit.
            const auto bad = std::find_if(run, run + licensed_n, [&](std::int32_t token) {
                return token < 0 || std::uint32_t(token) >= domain;
            });
            if (bad != run + licensed_n) {
                try {
                    throw_numerical_failure(r, *bad);
                } catch (...) { fail(request, std::current_exception()); }
                failed[j] = 1;
                continue;
            }
            std::vector<runtime::RawTokenLogprob> records;
            if (rows[j].logprobs) {
                for (std::int32_t i = 0; i < licensed_n; ++i) {
                    runtime::RawTokenLogprob record{.id = run[i], .logprob = kLogprobSentinel};
                    for (std::size_t t = 0; t < kMaximumTokenLogprobs; ++t) {
                        const std::size_t at = (j * w + std::size_t(i)) * kMaximumTokenLogprobs + t;
                        record.top_ids[t]    = host_ids[at];
                        record.top_values[t] = host_values[at];
                        if (host_ids[at] == run[i]) { record.logprob = host_values[at]; }
                    }
                    records.push_back(record);
                }
            }
            r.speculative.rounds += 1;
            r.speculative.drafted_tokens += draft_extents[j];
            r.speculative.accepted_tokens += std::uint32_t(drafts_n);
            const std::uint32_t mp = std::min(model_prefix[j], draft_extents[j]);
            if (mp == 0) {
                ++r.speculative.ngram_rounds;
                r.speculative.ngram_drafted_tokens += draft_extents[j];
                r.speculative.ngram_accepted_tokens += std::uint32_t(drafts_n);
                r.t5_lookup.observe(int(draft_extents[j]), int(drafts_n));
            } else if (has_dfly21) {
                const std::uint32_t dfly_acc = std::min(std::uint32_t(drafts_n), mp);
                r.dfly_survival.observe(int(mp), int(dfly_acc));
                r.t5_dfly.observe(int(mp), int(dfly_acc));
                if (b == 1 && t5_last_probs_n > 0) {
                    t5_width.observe_acceptance(t5_last_probs, int(mp), int(dfly_acc),
                                                t5_last_greedy, &r.t5_cal);
                    t5_last_probs_n = 0;
                }
                if (draft_extents[j] > mp) {
                    // Mixed DFly + Post-DFly verified context copy (upstream 1868d5516 + 9a661b228).
                    const std::uint32_t ext_prop = draft_extents[j] - mp;
                    const std::uint32_t ext_acc =
                        std::uint32_t(drafts_n) > mp ? (std::uint32_t(drafts_n) - mp) : 0U;
                    ++r.speculative.ngram_rounds;
                    r.speculative.ngram_drafted_tokens += ext_prop;
                    r.speculative.ngram_accepted_tokens += ext_acc;
                    if (dfly_acc == mp) {
                        r.t5_lookup.observe(int(ext_prop), int(ext_acc));
                        r.ngram_geom_accepts += ext_acc;
                        if (ext_acc < ext_prop) { ++r.ngram_geom_stops; }
                        if (ext_acc == 0) {
                            ++r.ngram_zero_streak;
                        } else {
                            r.ngram_zero_streak = 0;
                        }
                    }
                    r.copy_width = runtime::copy_width(std::max(post_dfly_init_w, r.copy_width),
                                                       draft_extents[j], std::uint32_t(drafts_n),
                                                       post_dfly_init_w, drafts);
                }
            }
            for (std::int32_t i = 0; i < drafts_n; ++i) {
                ++r.speculative.accepted_per_position[i];
            }
            const std::span<const TokenId> run_tokens(run, std::size_t(licensed_n));
            std::uint32_t taken = 0;
            if (!mask_failures[j].empty()) {
                fail(request, std::make_exception_ptr(RequestError(
                                  RequestErrorKind::Unavailable, "structured output: " + mask_failures[j])));
                failed[j] = 1;
            } else {
                try {
                    taken = accept(request, run_tokens, records, false,
                                   Draws{.logits = &logits, .column = std::size_t(starts[j])});
                } catch (...) {
                    fail(request, std::current_exception());
                    failed[j] = 1;
                }
            }
            // The tokens counted as sampled: those taken, or the first when none was. A rewind to
            // a banned word's hold feeds the tokens taken before it and counts only those.
            const bool rewound = r.words_rewind.has_value();
            kept[j] = rewound ? taken + 1 : std::max<std::uint32_t>(taken, 1);
            const std::uint32_t counted = rewound ? taken : kept[j];
            if (counted < std::uint32_t(licensed_n) && active(request) && rows[j].counts) {
                // The acceptance counted the whole run; the request keeps only its prefix.
                const std::size_t at = std::size_t(r.slot) * domain * sizeof(std::int32_t);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(token_counts.p) + at,
                                           static_cast<const std::byte*>(counts_backup.p) + at,
                                           std::size_t(domain) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, stream));
                if (counted > 0) {
                    const Tensor ids(run_words + j * w, DType::I32,
                                     {static_cast<std::int32_t>(counted)});
                    Tensor row_counts(static_cast<std::int32_t*>(token_counts.p) +
                                          std::size_t(r.slot) * domain,
                                      DType::I32, {static_cast<std::int32_t>(domain)});
                    ops::increment_token_counts(ids, row_counts, stream);
                }
            }
        }
        // Physical commit keeps M4's behavior. Learning is narrower: a row that failed verification,
        // its grammar mask, or acceptance contributes no committed columns, while other rows in the
        // same round still commit and learn their own accepted prefixes.
        std::vector<std::uint32_t> learned(b, 0);
        for (std::size_t j = 0; j < b; ++j) {
            if (!failed[j]) { learned[j] = kept[j]; }
        }
        executor.commit(sequences, kept);
        if (use_t3_spec_commit) { executor.spec_commit(learned); }
        for (std::size_t j = 0; j < b; ++j) {
            Request& r = *batch[j];
            if (failed[j]) { continue; }
            Slot& slot = slots[r.slot];
            // The verification fed the anchor and the drafts; the sequence keeps the first ones.
            slot.fed.insert(slot.fed.end(), tokens.begin() + starts[j],
                            tokens.begin() + starts[j] + std::ptrdiff_t(kept[j]));
            r.position += kept[j];
            if (r.stop_rewind) { rewind_to_hold(r); }
            try {
                // A request the round ended finishes on the session its slot keeps now.
                if (const auto reason = std::exchange(r.finish_after_commit, std::nullopt)) {
                    finish(batch[j], *reason);
                }
                if (r.words_rewind) { complete_words_rewind(r); }
                check_capacity(batch[j]);
            } catch (...) {
                fail(batch[j], std::current_exception());
                continue;
            }
            if (r.constrained) { next_mask(batch[j]); }
        }
    }

    std::vector<float> score(const std::vector<TokenId>& window, std::uint32_t window_target) {
        prompt_bracket_reap();
        auto& executor = *instance.executor;
        if (window.size() < 2 || window_target == 0 || window_target >= window.size() ||
            window.size() > max_context) {
            throw std::invalid_argument("score: invalid token window");
        }
        // Hy4-Flash reads a sequence as it is: its prompts open with no <bos>.
        const std::vector<TokenId>& tokens = window;
        const std::uint32_t first_target   = window_target;
        executor.reset(0);
        slots[0].fed.clear();
        slots[0].anchor.clear();
        slots[0].lookup_cursor = {};
        // T6: score() runs on a caller thread outside loop() and calls executor.forward per
        // chunk; bracket it in its own Prefill trace step (serialized against loop steps) so
        // its delivery sequences map to an explicit step interval. Closes after stream sync.
        if (trace) {
            std::lock_guard<std::mutex> step_lock(trace_step_mutex);
            trace->step_begin(route_trace_v3::Phase::Prefill, 0, 0);
            try {
                std::vector<float> out = score_window(
                    executor, tokens, first_target, static_cast<std::int32_t>(domain),
                    score_targets, score_out);
                CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
                trace->step_end(route_trace_v3::Phase::Prefill, 0, {});
                save_expert_profile();
                return out;
            } catch (...) {
                trace->abort();
                trace->step_end(route_trace_v3::Phase::Prefill, 0, {});
                throw;
            }
        }
        std::vector<float> out = score_window(executor, tokens, first_target,
                                              static_cast<std::int32_t>(domain), score_targets,
                                              score_out);
        save_expert_profile();
        return out;
    }
};

Hy4FlashCore::Submission::Submission(Hy4FlashCore& owner, std::shared_ptr<Request> request,
                                   std::optional<std::uint32_t> budget) noexcept
    : owner_(&owner), request_(std::move(request)), effective_thinking_budget_(budget) {}

Hy4FlashCore::Submission::~Submission() {
    if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
}

Hy4FlashCore::Submission::Submission(Submission&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)),
      effective_thinking_budget_(other.effective_thinking_budget_) {}

Hy4FlashCore::Submission& Hy4FlashCore::Submission::operator=(Submission&& other) noexcept {
    if (this != &other) {
        if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
        owner_                     = std::exchange(other.owner_, nullptr);
        request_                   = std::move(other.request_);
        effective_thinking_budget_ = other.effective_thinking_budget_;
    }
    return *this;
}

GenerationResult Hy4FlashCore::Submission::wait(OutputSink* sink,
                                              const CancellationView& cancellation) {
    if (request_ == nullptr) { throw std::logic_error("submission is empty"); }
    const std::shared_ptr<Request> request = std::move(request_);
    const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
    if (streaming != (sink != nullptr)) {
        request->cancelled.store(true, std::memory_order_release);
        throw std::invalid_argument(
            "GenerationHandle wait sink does not match its submitted consumer mode");
    }
    std::exception_ptr caller_error;
    for (;;) {
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
        bool done = false;
        {
            std::unique_lock lock(request->mutex);
            request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                return request->response_done || request->stream_start.has_value() ||
                       request->stream_progress.has_value() || !request->events.empty();
            });
            start    = std::exchange(request->stream_start, std::nullopt);
            progress = std::exchange(request->stream_progress, std::nullopt);
            events.swap(request->events);
            done = request->response_done;
        }
        if (caller_error == nullptr && sink != nullptr) {
            try {
                if (start) { sink->start(std::move(*start)); }
                if (progress) { sink->progress(std::move(*progress)); }
                for (auto& event : events) {
                    if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                        sink->timing(*timing);
                    } else {
                        sink->publish(std::move(std::get<OutputDelta>(event)));
                    }
                }
            } catch (...) {
                caller_error = std::current_exception();
                request->cancelled.store(true, std::memory_order_release);
            }
        }
        if (caller_error == nullptr) {
            try {
                if (cancellation.requested()) {
                    request->cancelled.store(true, std::memory_order_release);
                }
            } catch (...) {
                caller_error = std::current_exception();
                request->cancelled.store(true, std::memory_order_release);
            }
        }
        if (!done) { continue; }
        if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
        std::lock_guard lock(request->mutex);
        if (request->error != nullptr) { std::rethrow_exception(request->error); }
        return std::move(request->result);
    }
}

Hy4FlashCore::Hy4FlashCore(Hy4FlashInstance& instance, DeviceContext& device,
                       const EngineOptions& options)
    : impl_(std::make_unique<Impl>(instance, device, options)) {
    if (options.max_concurrency == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine core bounds are invalid");
    }
}

Hy4FlashCore::~Hy4FlashCore() = default;

void Hy4FlashCore::stop() noexcept {
    {
        std::lock_guard lock(impl_->queue_mutex);
        impl_->stopping = true;
    }
    impl_->queue_cv.notify_all();
}

SessionSlotRecord Hy4FlashCore::save_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return save_slot_record(*impl_, slot, expected_digest);
    });
}

std::pair<std::uint32_t, std::string> Hy4FlashCore::restore_slot(std::uint32_t slot,
                                                         std::span<const std::uint8_t> record) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return restore_slot_record(*impl_, slot, record);
    });
}

std::uint32_t Hy4FlashCore::erase_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return erase_slot_session(*impl_, slot, expected_digest);
    });
}

void Hy4FlashCore::clear_context_cache() {
    impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv,
                             [&] { runtime::clear_context_cache(*impl_); });
}

std::vector<SlotState> Hy4FlashCore::slot_states() const {
    std::lock_guard lock(impl_->stats_mutex);
    std::vector<SlotState> states = impl_->session.published;
    states.resize(impl_->slots.size());
    return states;
}

std::shared_ptr<Hy4FlashCore::Request>
Hy4FlashCore::make_request(GroupMember& member, std::optional<std::uint32_t>& budget_out) {
    models::qwen3_5::PreparedPrompt& prompt         = member.prompt;
    const PromptSummary& prompt_summary             = member.prompt_summary;
    const double prepare_seconds                    = member.prepare_seconds;
    ResolvedRequestOptions& options                 = member.options;
    const OutputConsumerMode consumer_mode          = member.consumer_mode;
    const GenerationObservationOptions& observation = member.observation;
    Clock::time_point& pending_deadline             = member.pending_deadline;
    const auto submitted                            = Clock::now();
    for (const TokenId id : options.execution.readout_tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->domain) {
            throw std::invalid_argument("readout token is outside the public token domain");
        }
    }
    if (const auto& branches = options.execution.branches) {
        if (branches->empty() || options.execution.grammar ||
            prompt.token_ids().size() + 1 > impl_->max_context) {
            throw std::invalid_argument("a branched read needs branches and a text prompt");
        }
        for (const runtime::ReadBranch& branch : *branches) {
            if (branch.tokens.empty() ||
                prompt.token_ids().size() + branch.tokens.size() > impl_->max_context) {
                throw std::invalid_argument("a branch needs tokens within the context");
            }
            for (const TokenId id : branch.readout_tokens) {
                if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->domain) {
                    throw std::invalid_argument("readout token is outside the public token domain");
                }
            }
        }
    }
    if (options.execution.structured_output.kind != StructuredOutputKind::None &&
        !impl_->structured_output) {
        throw std::invalid_argument(
            "structured output requires an Engine started with structured_output");
    }
    if (!options.execution.bad_words.empty() && !impl_->structured_output) {
        throw std::invalid_argument("bad_words require an Engine started with structured_output");
    }
    if (!options.execution.banned_scripts.empty() && !impl_->structured_output) {
        throw std::invalid_argument(
            "banned_scripts require an Engine started with structured_output");
    }
    if (pending_deadline == Clock::time_point{}) {
        pending_deadline = submitted + impl_->pending_timeout;
    }
    auto request = std::make_shared<Request>();
    request->prompt_tokens =
        std::vector<TokenId>(prompt.token_ids().begin(), prompt.token_ids().end());
    {
        const auto& data     = models::qwen3_5::PreparedPromptAccess::view(prompt);
        const auto& identity = data.identity;
        if (data.has_media()) { throw std::invalid_argument("Hy4-Flash reads text prompts only"); }
        const auto prompt_n  = static_cast<std::uint32_t>(request->prompt_tokens.size());
        request->reusable   = options.execution.allow_prefix_reuse && identity.reusable;
        request->disposable = data.tap_hints.disposable;
        request->anchor_at  = prompt_n;
        if (identity.rewrite_checkpoint &&
            identity.rewrite_checkpoint->kind ==
                models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
            identity.rewrite_checkpoint->frontier > 0 &&
            identity.rewrite_checkpoint->frontier < prompt_n) {
            request->anchor_at = identity.rewrite_checkpoint->frontier;
        }
        // Where the template closes the prompt's last message: the turn closure, or the end.
        const std::uint32_t closed_at = request->anchor_at;
        // The protocol's default boundary (DefaultAutomatic: OpenAI and Anthropic put it where the
        // prompt's last message ends) is where a repeat of the prompt resumes, and the next turn
        // when the template rewrites what follows it. The sequence's anchor moves there: a device
        // snapshot, copied to the host as an image only when another request takes the sequence.
        if (!options.execution.branches) {
            for (const auto& opportunity : data.context_cache.opportunities) {
                const bool only_default =
                    has_shared_candidate_evidence(opportunity.evidence,
                                                  SharedCandidateEvidence::DefaultAutomatic) &&
                    !has_shared_candidate_evidence(
                        opportunity.evidence, SharedCandidateEvidence::ExplicitBoundary |
                                                  SharedCandidateEvidence::RequestedAutomatic |
                                                  SharedCandidateEvidence::EngineStructural);
                if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && only_default &&
                    opportunity.frontier > 0 && opportunity.frontier < request->anchor_at) {
                    request->anchor_at = opportunity.frontier;
                }
            }
        }
        // Shared prefixes worth an image of their own: a declared or structural boundary. The
        // default one at the prompt's end moved the anchor above instead; an image there copied
        // the whole state to the host on every turn.
        for (const auto& opportunity : data.context_cache.opportunities) {
            const auto evidence   = opportunity.evidence;
            const bool structural = has_shared_candidate_evidence(
                evidence, SharedCandidateEvidence::ExplicitBoundary |
                              SharedCandidateEvidence::RequestedAutomatic |
                              SharedCandidateEvidence::EngineStructural);
            const std::uint32_t frontier = opportunity.frontier;
            if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && structural &&
                frontier > 0 && frontier < request->anchor_at && impl_->image_pays(frontier)) {
                request->shared_at.push_back(frontier);
            }
        }
        std::sort(request->shared_at.begin(), request->shared_at.end());
        request->shared_at.erase(std::unique(request->shared_at.begin(), request->shared_at.end()),
                                 request->shared_at.end());
        // The checkpoint lies in the last message as the template closes it: with the anchor
        // moved inside that closure, the message before it would count as the last one (in a
        // long system message, a checkpoint and a prompt step more). The moved anchor is a kept
        // state like the shared ones.
        request->closed_at          = closed_at;
        request->message_checkpoint = MessageCheckpoint::at(
            data.tap_hints.hints, closed_at, Impl::kept_states(*request), {});
        impl_->place_checkpoint(*request, 0);
    }
    request->prompt_summary  = prompt_summary;
    request->prepare_seconds = prepare_seconds;
    request->consumer_mode   = consumer_mode;
    request->observation     = observation;
    request->deadline        = pending_deadline;
    request->submitted       = submitted;
    apply_effective_thinking_budget(
        options.execution.thinking,
        effective_output_capacity(options.execution.requested_output_tokens, impl_->max_context,
                                  prompt_summary.prompt_tokens),
        impl_->instance.frontend.thinking_control_token_count());
    request->output = impl_->instance.frontend.make_output_session(
        prompt, options.stop, options.output, options.execution.thinking,
        options.execution.structured_output, options.execution.bad_words,
        options.execution.banned_scripts);
    // Strict tool arguments bring a grammar without a structured final format.
    if (request->output.grammar_state() && !impl_->structured_output) {
        throw std::invalid_argument(
            "strict tool arguments require an Engine started with structured_output");
    }
    const std::optional<std::uint32_t> budget = request->output.thinking_stats().effective_budget;
    request->prompt                           = std::move(prompt);
    request->options                          = std::move(options);
    request->branches                         = request->options.execution.branches;
    budget_out                                = budget;
    return request;
}

Hy4FlashCore::Submission Hy4FlashCore::submit(models::qwen3_5::PreparedPrompt prompt,
                                          PromptSummary prompt_summary, double prepare_seconds,
                                          ResolvedRequestOptions options,
                                          OutputConsumerMode consumer_mode,
                                          GenerationObservationOptions observation,
                                          Clock::time_point pending_deadline) {
    std::vector<GroupMember> one;
    one.push_back(GroupMember{.prompt           = std::move(prompt),
                              .prompt_summary   = prompt_summary,
                              .prepare_seconds  = prepare_seconds,
                              .options          = std::move(options),
                              .consumer_mode    = consumer_mode,
                              .observation      = observation,
                              .pending_deadline = pending_deadline});
    return std::move(submit_group(std::move(one)).front());
}

std::vector<Hy4FlashCore::Submission> Hy4FlashCore::submit_group(std::vector<GroupMember> group) {
    std::vector<std::shared_ptr<Request>> requests;
    std::vector<std::optional<std::uint32_t>> budgets(group.size());
    requests.reserve(group.size());
    for (std::size_t k = 0; k < group.size(); ++k) {
        requests.push_back(make_request(group[k], budgets[k]));
    }
    if (requests.empty()) { return {}; }
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding + requests.size() > impl_->max_outstanding) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        impl_->outstanding += requests.size();
        for (const auto& request : requests) {
            request->id = impl_->next_id++;
            impl_->pending.push_back(request);
        }
    }
    impl_->queue_cv.notify_one();
    impl_->publish_queue();
    std::vector<Submission> submissions;
    submissions.reserve(requests.size());
    for (std::size_t k = 0; k < requests.size(); ++k) {
        submissions.push_back(Submission(*this, std::move(requests[k]), budgets[k]));
    }
    return submissions;
}

std::vector<float> Hy4FlashCore::score(models::qwen3_5::PreparedPrompt prompt,
                                     std::uint32_t first_target) {
    if (models::qwen3_5::PreparedPromptAccess::view(prompt).has_media()) {
        throw std::invalid_argument("Hy4-Flash scores text prompts only");
    }
    const std::vector<TokenId> tokens(prompt.token_ids().begin(), prompt.token_ids().end());
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding != 0) {
            throw std::logic_error("score requires an idle Hy4-Flash Engine");
        }
        ++impl_->outstanding;
    }
    struct Release {
        Impl& impl;
        ~Release() {
            std::lock_guard lock(impl.queue_mutex);
            --impl.outstanding;
        }
    } release{*impl_};

    const DeviceWaitWatch watched(impl_->device, "Hy4-Flash scoring caller");
    impl_->device.bind_to_current_thread();
    return impl_->score(tokens, first_target);
}

MemorySummary Hy4FlashCore::memory_summary() const {
    const auto& stats = impl_->instance.model->storage_stats();
    const auto memory = impl_->instance.executor->memory();
    const auto arena  = [](std::uint64_t bytes) { return ArenaMemorySummary{bytes, bytes, bytes}; };
    MemorySummary out;
    out.device      = impl_->device.rank(0).device;
    out.max_context = impl_->max_context;
    out.kv_capacity = device_kv_capacity(*impl_);
    out.kv_cache    = impl_->kv_cache;
    out.host_kv_capacity_bytes = impl_->store.host_budget();
    out.host_cache_refused_bytes = impl_->host_refused;
    {
        std::lock_guard lock(impl_->stats_mutex);
        out.host_kv_occupied_bytes = impl_->stats.host_kv_occupied_bytes;
    }
    const std::uint64_t model_weights =
        stats.device_capacity_by_rank.empty() ? 0 : stats.device_capacity_by_rank[0];
    out.weights   = arena(model_weights);
    out.sequence  = arena(memory.kv_bytes);
    out.workspace = arena(memory.workspace_bytes + memory.experts.bank_bytes +
                          memory.experts.metadata_bytes);
    out.kv_payload_bytes          = memory.kv_bytes;
    out.expert_cache_bytes        = memory.experts.cache_bytes;
    out.runtime_reservation_bytes = memory.kv_bytes + memory.workspace_bytes +
        memory.experts.cache_bytes + memory.experts.bank_bytes + memory.experts.metadata_bytes;
    out.available_after_weights_bytes = impl_->instance.free_after_weights;
    out.available_after_startup_bytes = impl_->instance.free_after_startup;
    return out;
}

RuntimeStats Hy4FlashCore::runtime_stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    auto stats = impl_->stats;
    const auto experts = impl_->instance.executor->expert_stats();
    stats.experts.routes = experts.pairs;
    stats.experts.hits = experts.pair_hits;
    stats.experts.cpu_routes = experts.cpu_pairs;
    stats.experts.miss_read_bytes = experts.miss_read_bytes;
    stats.experts.cache_read_bytes = experts.read_bytes - experts.miss_read_bytes;
    stats.experts.ram_miss_count = experts.ram_miss_count;
    stats.experts.file_miss_count = experts.file_miss_count;
    stats.experts.fxs_swaps = experts.fxs_swaps;
    stats.experts.fxs_d2h_bytes = experts.fxs_d2h_bytes;
    stats.experts.tier_cost_ratio = experts.tier_cost_ratio;
    stats.experts.admitted = experts.admissions + experts.lent_admissions;
    const auto memory = impl_->instance.executor->memory().experts;
    stats.experts.slots = memory.cache_slots + memory.lent_slots;
    stats.experts.transferred_bytes = experts.copied_bytes;
    stats.experts.prefetched_layers = experts.prefetched_layers;
    stats.experts.ahead_asked = experts.ahead_asked;
    stats.experts.ahead_same_layer = experts.ahead_same_layer;
    stats.experts.ahead_completed = experts.ahead_completed;
    stats.experts.ahead_empty = experts.ahead_empty;
    stats.experts.ahead_needed = experts.ahead_needed;
    stats.experts.ahead_issued = experts.ahead_issued;
    stats.experts.ahead_landed = experts.ahead_landed;
    stats.experts.bank_wait_ns = experts.bank_wait_ns;
    stats.experts.cpu_promotions          = experts.cpu_promotions;
    stats.experts.serve_ns                = static_cast<std::uint64_t>(experts.serve_seconds * 1e9);
    stats.experts.post_ns                 = static_cast<std::uint64_t>(experts.post_seconds * 1e9);
    stats.experts.split_copy_a_us         = experts.split_copy_a_us;
    stats.experts.split_copy_b_us_per_mb  = experts.split_copy_b_us_per_mb;
    stats.experts.split_cpu_a_us          = experts.split_cpu_a_us;
    stats.experts.split_cpu_b_us_per_mb   = experts.split_cpu_b_us_per_mb;
    stats.experts.split_copy_1exp_us      = experts.split_copy_1exp_us;
    stats.experts.split_cpu_1exp_us       = experts.split_cpu_1exp_us;
    stats.experts.eot_gap_us              = experts.eot_gap_us;
    stats.experts.fxs_bg_nominations      = experts.fxs_bg_nominations;
    stats.experts.fxs_bg_candidates       = experts.fxs_bg_candidates;
    stats.experts.fxs_bg_issued           = experts.fxs_bg_issued;
    stats.experts.fxs_bg_completed        = experts.fxs_bg_completed;
    stats.experts.fxs_bg_cancelled        = experts.fxs_bg_cancelled;
    stats.experts.fxs_bg_copied_bytes     = experts.fxs_bg_copied_bytes;
    stats.experts.fxs_bg_useful_hits      = experts.fxs_bg_useful_hits;
    stats.experts.fxs_bg_useful_fills     = experts.fxs_bg_useful_fills;
    stats.experts.fxs_bg_unused_evictions = experts.fxs_bg_unused_evictions;
    stats.experts.fxs_bg_skip_one_off     = experts.fxs_bg_skip_one_off;
    stats.experts.fxs_bg_skip_resident    = experts.fxs_bg_skip_resident;
    stats.experts.fxs_bg_skip_pending     = experts.fxs_bg_skip_pending;
    stats.experts.fxs_bg_skip_duplicate   = experts.fxs_bg_skip_duplicate;
    stats.experts.fxs_bg_skip_unprofitable = experts.fxs_bg_skip_unprofitable;
    stats.experts.fxs_bg_skip_busy_victim = experts.fxs_bg_skip_busy_victim;
    stats.experts.fxs_bg_skip_rounds_busy = experts.fxs_bg_skip_rounds_busy;
    stats.experts.fxs_bg_skip_no_slack    = experts.fxs_bg_skip_no_slack;
    stats.experts.fxs_bg_skip_budget      = experts.fxs_bg_skip_budget;
    stats.experts.fxs_bg_skip_no_host_slot = experts.fxs_bg_skip_no_host_slot;
    stats.experts.fxs_bg_pending          = memory.fxs_bg_pending;
    // T6: the lookahead and delivery counters an interval subtracts against its own baseline.
    stats.experts.la_gpu_issued           = experts.la_gpu_issued;
    stats.experts.la_gpu_hits             = experts.la_gpu_hits;
    stats.experts.la_nvme_issued          = experts.la_nvme_issued;
    stats.experts.la_nvme_hits            = experts.la_nvme_hits;
    stats.experts.la_nvme_inflight_hits   = experts.la_nvme_inflight_hits;
    stats.experts.misses                  = experts.misses;
    stats.experts.evictions               = experts.evictions;
    stats.experts.bank_reuses             = experts.bank_reuses;
    stats.experts.submitted_read_bytes    = experts.read_bytes;
    stats.experts.promoted_bytes          = experts.promoted_bytes;
    // T6: the counters the delivery publishes once its owners' integration patches are in.
    publish_t6_counters(experts, stats.experts);
    if (impl_->ready_first) {
        // Copy the producer's synchronized accounting snapshot only on stats requests.
        const auto transport = impl_->instance.executor->transport_stats();
        stats.experts.transport_measured = true;
        stats.experts.m5_demand_requested_bytes = transport.demand_requested_bytes;
        stats.experts.m5_demand_submitted_bytes = transport.demand_submitted_bytes;
        stats.experts.m5_demand_accepted_bytes = transport.demand_accepted_bytes;
        stats.experts.m5_demand_accepted_cover_bytes = transport.demand_accepted_cover_bytes;
        stats.experts.m5_demand_returned_bytes = transport.demand_returned_bytes;
        stats.experts.m5_demand_validated_bytes = transport.demand_validated_bytes;
        stats.experts.m5_demand_cancelled_before_issue_bytes = transport.demand_cancelled_before_issue_bytes;
        stats.experts.m5_demand_cancelled_after_issue_bytes = transport.demand_cancelled_after_issue_bytes;
        stats.experts.m5_demand_outstanding_bytes = transport.demand_outstanding_bytes;
        stats.experts.m5_prefetch_accepted_bytes = transport.prefetch_accepted_bytes;
        stats.experts.m5_prefetch_validated_bytes = transport.prefetch_validated_bytes;
        stats.experts.m5_prefetch_join_candidate_bytes = transport.prefetch_join_candidate_bytes;
        stats.experts.m5_prefetch_consumed_bytes = transport.prefetch_consumed_bytes;
        stats.experts.m5_prefetch_join_failed_bytes = transport.prefetch_join_failed_bytes;
        stats.experts.m5_prefetch_unused_bytes = transport.prefetch_unused_bytes;
        stats.experts.m5_prefetch_duplicate_bytes = transport.prefetch_duplicate_bytes;
        stats.experts.m5_prefetch_cancelled_bytes = transport.prefetch_cancelled_bytes;
        stats.experts.m5_prefetch_failed_bytes = transport.prefetch_failed_bytes;
        stats.experts.m5_h2d_demand_bytes = transport.h2d_demand_bytes;
        stats.experts.m5_h2d_prefetch_bytes = transport.h2d_prefetch_bytes;
        stats.experts.m5_d2h_bytes = transport.d2h_bytes;
        stats.experts.m5_d2d_bytes = transport.d2d_bytes;
        stats.experts.m5_projection_host_ready = transport.projection_host_ready;
        stats.experts.m5_projection_device_ready = transport.projection_device_ready;
        stats.experts.m5_queue_time_sum_ns = transport.queue_time_sum_ns;
        stats.experts.m5_service_time_sum_ns = transport.service_time_sum_ns;
        stats.experts.m5_observed_span_ns = transport.observed_span_ns;
        stats.experts.m5_exact_cover_reads = transport.exact_cover_reads;
        stats.experts.m5_padded_cover_reads = transport.padded_cover_reads;
        stats.experts.m5_tail_short_reads = transport.tail_short_reads;
        stats.experts.m5_prefetch_outstanding_bytes = transport.prefetch_outstanding_bytes;
        stats.experts.m5_drive0_accepted_cover_bytes = transport.drive0_accepted_cover_bytes;
        stats.experts.m5_drive0_validated_bytes = transport.drive0_validated_bytes;
        stats.experts.m5_drive0_outstanding_bytes = transport.drive0_outstanding_bytes;
        stats.experts.m5_drive0_failed_bytes = transport.drive0_failed_bytes;
        stats.experts.m5_drive0_retried_bytes = transport.drive0_retried_bytes;
        stats.experts.m5_drive1_accepted_cover_bytes = transport.drive1_accepted_cover_bytes;
        stats.experts.m5_drive1_validated_bytes = transport.drive1_validated_bytes;
        stats.experts.m5_drive1_outstanding_bytes = transport.drive1_outstanding_bytes;
        stats.experts.m5_drive1_failed_bytes = transport.drive1_failed_bytes;
        stats.experts.m5_drive1_retried_bytes = transport.drive1_retried_bytes;
        stats.experts.m5_conservation_ok = transport.conservation_ok;
        stats.experts.m5_early_waves = impl_->ready_first->early_waves();
        stats.experts.m5_early_missing_waves = impl_->ready_first->early_missing_waves();
        stats.experts.m5_graph_replay_executions = impl_->ready_first->graph_replay_executions();
        stats.experts.m5_eager_executions = impl_->ready_first->eager_executions();
        stats.experts.m5_t43_forwarded_events = impl_->producer->forwarded_events();
        stats.experts.m5_wave_failures = impl_->ready_first->failures();
    }
    const auto engram = impl_->instance.executor->engram_stats();
    if (engram) { stats.ngram_table = *engram; }
    return stats;
}

bool Hy4FlashCore::is_available() const {
    std::lock_guard lock(impl_->queue_mutex);
    return !impl_->stopping && !impl_->failed;
}

bool Hy4FlashCore::has_failed() const {
    std::lock_guard lock(impl_->queue_mutex);
    return impl_->failed;
}

} // namespace ninfer::runtime
