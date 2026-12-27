#pragma once

// Memory and resource summaries: arenas, device and host memory, the media cache, host work, the
// n-gram table and expert residency.

#include "ninfer/kv_cache_storage.h"
#include "ninfer/model_enums.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer {

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Logical regions within the one physical workspace allocation. These byte values describe
// layout and live extents and must not be added to workspace.capacity_bytes.
struct VisionWorkspaceMemorySummary {
    std::uint32_t aggregate_prompt_tokens = 0;
    std::uint32_t max_item_tokens         = 0;
    std::size_t general_capacity_bytes    = 0;
    std::size_t encode_peak_bytes         = 0;
    std::size_t handoff_offset_bytes      = 0;
    std::size_t handoff_capacity_bytes    = 0;
    std::size_t handoff_active_bytes      = 0;
    std::size_t handoff_peak_bytes        = 0;
    VisionResidency residency             = VisionResidency::Resident;
    std::size_t window_capacity_bytes     = 0; // overlay: device bytes one window borrows
    std::size_t pinned_weight_bytes       = 0; // overlay: host-pinned tower bytes
    std::size_t mirror_bytes              = 0; // overlay: pinned mirror of the borrowable tail
};

// One device of a pipeline: what its weights, its layers' persistent state, its scratch and its
// expert cache hold there.
struct DeviceMemorySummary {
    int device = 0;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::size_t expert_cache_bytes = 0;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    // Resolved page-aligned Main KV capacity; for an Engine without KV pages (kv_capacity_page_groups
    // 0) max_context times its sequences, each of which keeps a cache of its own.
    std::uint32_t kv_capacity                 = 0;
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::optional<VisionWorkspaceMemorySummary> vision_workspace;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    // Device memory CUDA Graph preparation actually took at startup (free memory before minus
    // after instantiating, uploading and launching every executable); 0 without CUDA Graphs.
    // Empty when the device had no free memory left after preparation (WDDM can hand out more
    // than the card holds), which leaves the difference only a lower bound.
    std::optional<std::size_t> cuda_graph_measured_bytes = 0;
    std::size_t kv_payload_bytes                  = 0;
    // KV host tier: the pinned host memory backing the KV pool's last pages, and how many of the
    // Main pool's pages (and of the MTP pool's) lie there; zero without a tier.
    std::size_t kv_host_tier_bytes   = 0;
    std::uint32_t kv_host_tier_pages = 0;
    std::uint32_t host_state_capacity_slots       = 0;
    std::uint32_t host_state_occupied_slots       = 0;
    std::size_t host_kv_capacity_bytes            = 0;
    std::size_t host_kv_occupied_bytes            = 0;
    // Of the budget asked for an Engine's own host images, the bytes the host refused to pin at
    // startup, which host_kv_capacity_bytes no longer counts; 0 when it pinned them all.
    std::size_t host_cache_refused_bytes = 0;
    // Host retention-tier unit costs. Every Host StateImage slot pins image_bytes regardless of
    // the prefix depth it resumes, and Host KV pins bytes per page group, so the split of a
    // budget between the two is the depth-versus-positions trade made visible.
    std::size_t host_state_image_bytes   = 0;
    std::size_t host_kv_page_group_bytes = 0;
    // Engaged only when the single host RAM budget mode is active.
    std::size_t host_cache_budget_bytes = 0;
    // Host or disk routed experts: persistent device cache bytes, over every device. Native
    // Qwen delivery windows are counted separately in workspace.
    std::size_t expert_cache_bytes = 0;
    // A pipeline over several devices: each device in stage order, the primary one (which the
    // single-device fields above describe) first. Empty on one device.
    std::vector<DeviceMemorySummary> devices;
};

// Worker-owned monotonic nanosecond counters. Top-level Host phases are mutually exclusive;
// device_wait_ns is blocked wall time and is intentionally excluded from their sum. Detail values
// are subsets of a top-level phase and must not be added to Host-active time again.
struct RuntimeHostWorkStats {
    std::uint64_t engine_boundary_ns      = 0;
    std::uint64_t program_submit_ns       = 0;
    std::uint64_t program_post_ns         = 0;
    std::uint64_t engine_commit_output_ns = 0;
    std::uint64_t engine_maintenance_ns   = 0;
    std::uint64_t device_wait_ns          = 0;

    std::uint64_t decode_host_ns         = 0;
    std::uint64_t decode_device_wait_ns  = 0;
    std::uint64_t prefill_host_ns        = 0;
    std::uint64_t prefill_device_wait_ns = 0;
    std::uint64_t control_host_ns        = 0;
    std::uint64_t control_device_wait_ns = 0;
    std::uint64_t prefill_units          = 0;
    std::uint64_t control_units          = 0;

    std::uint64_t admission_policy_ns           = 0;
    std::uint64_t context_progress_ns           = 0;
    std::uint64_t stats_publication_ns          = 0;
    std::uint64_t admission_policy_invocations  = 0;
    std::uint64_t context_progress_invocations  = 0;
    std::uint64_t stats_publication_invocations = 0;

    // CUPTI-free inter-step decode host timers (Impl-3 step-2 design / Basalt-Ada window_clock):
    // separates CUDA graph/eager launch, embedding gather/H2D, sample launch, and accept/output
    // host work, plus device-chained plain step counters.
    std::uint64_t decode_graph_launch_ns    = 0;
    std::uint64_t decode_graph_launch_calls = 0;
    std::uint64_t decode_eager_launch_ns    = 0;
    std::uint64_t decode_eager_launch_calls = 0;
    std::uint64_t decode_embed_gather_ns    = 0;
    std::uint64_t decode_sample_launch_ns   = 0;
    std::uint64_t decode_accept_ns          = 0;
    std::uint64_t decode_chained_steps      = 0;
    std::uint64_t decode_sync_fallback_steps = 0;
    std::uint64_t decode_chained_rewinds    = 0;
};

// Qwen3.8-Flash-Next's n-gram table reads, monotonic. A batch is the rows of one pass; its latency
// runs from the pass's request to its last row, and latency_histogram[b] counts the batches that
// took [2^(b-1), 2^b) microseconds (b = 0: under one). A stall is a pass whose stage waited for
// the rows after the layers before the first PLE layer, and stall_seconds is the device time it
// waited.
struct NgramTableStats {
    static constexpr std::size_t kLatencyBuckets = 24;
    std::uint64_t rows                           = 0; // rows the passes addressed
    std::uint64_t resident_rows                  = 0; // of them, served from RAM
    std::uint64_t batches                        = 0;
    double read_seconds                          = 0.0; // latency summed over the batches
    std::array<std::uint64_t, kLatencyBuckets> latency_histogram{};
    std::uint64_t stalls = 0;
    double stall_seconds = 0.0;
};

// Routed experts with host or disk residency, monotonic. A route is one
// (token, expert) pair a pass took; a hit found its expert in a device slot. transferred_bytes
// counts the expert bytes copied to the devices (misses and cache admissions); cpu_routes the
// pairs computed by the CPU.
struct ExpertResidencyStats {
    std::uint64_t routes            = 0;
    std::uint64_t hits              = 0;
    std::uint64_t cpu_routes        = 0;
    std::uint64_t admitted          = 0;
    std::uint64_t transferred_bytes = 0;
    std::uint32_t slots             = 0;
    // Flash-Next GGUF. Buffered reads in miss service and in the cache/prompt
    // ring are disjoint. Service time includes those misses' reads.
    std::uint64_t miss_requests        = 0;
    std::uint64_t miss_service_ns      = 0;
    std::uint64_t miss_read_bytes      = 0;
    std::uint64_t ram_miss_count = 0, file_miss_count = 0;
    std::uint64_t fxs_swaps = 0, fxs_d2h_bytes = 0;
    float tier_cost_ratio = 1;
    std::uint64_t miss_read_ns         = 0;
    std::uint64_t cache_read_bytes     = 0;
    std::uint64_t cache_grown_bytes    = 0;
    std::uint64_t cache_released_bytes = 0;
    // Wide bank fills: exits per call, batches per planned layer (landed at handoff).
    std::uint64_t ahead_asked = 0, ahead_same_layer = 0, ahead_completed = 0, ahead_empty = 0;
    std::uint64_t ahead_needed = 0, ahead_issued = 0, ahead_landed = 0;
    // Eager await after prior GPU work finishes; graph replay has no host wait.
    std::uint64_t bank_wait_ns = 0;
    std::uint64_t prefetched_layers = 0;
    // Per-call forced promotion (gpu_least) count, delivery serve/post time, live ExpertSplit
    // fitted lines, and asynchronous FXS background promotion observability (AW1 e336bd3ec).
    std::uint64_t cpu_promotions          = 0;
    std::uint64_t serve_ns                = 0;
    std::uint64_t post_ns                 = 0;
    double split_copy_a_us                = 0.0;
    double split_copy_b_us_per_mb         = 0.0;
    double split_cpu_a_us                 = 0.0;
    double split_cpu_b_us_per_mb          = 0.0;
    double split_copy_1exp_us             = 0.0;
    double split_cpu_1exp_us              = 0.0;
    double eot_gap_us                     = 0.0;
    std::uint64_t fxs_bg_nominations      = 0;
    std::uint64_t fxs_bg_candidates       = 0;
    std::uint64_t fxs_bg_issued           = 0;
    std::uint64_t fxs_bg_completed        = 0;
    std::uint64_t fxs_bg_cancelled        = 0;
    std::uint64_t fxs_bg_copied_bytes     = 0;
    std::uint64_t fxs_bg_useful_hits      = 0;
    std::uint64_t fxs_bg_useful_fills     = 0;
    std::uint64_t fxs_bg_unused_evictions = 0;
    std::uint64_t fxs_bg_skip_one_off     = 0;
    std::uint64_t fxs_bg_skip_resident    = 0;
    std::uint64_t fxs_bg_skip_pending     = 0;
    std::uint64_t fxs_bg_skip_duplicate   = 0;
    std::uint64_t fxs_bg_skip_unprofitable = 0;
    std::uint64_t fxs_bg_skip_busy_victim = 0;
    std::uint64_t fxs_bg_skip_rounds_busy = 0;
    std::uint64_t fxs_bg_skip_no_slack    = 0;
    std::uint64_t fxs_bg_skip_budget      = 0;
    std::uint64_t fxs_bg_skip_no_host_slot = 0;
    std::uint32_t fxs_bg_pending          = 0;
    // T6: speculative (lookahead) prefetch, counted apart from the demand counters above, so an
    // interval's demand bytes are never read as its whole traffic. GPU: experts a lookahead
    // prefetch staged on the device, and misses it served. NVMe: experts the lookahead read from
    // the drives, and misses joined to one (ready when the call routed, or still in flight).
    std::uint64_t la_gpu_issued = 0, la_gpu_hits = 0;
    std::uint64_t la_nvme_issued = 0, la_nvme_hits = 0, la_nvme_inflight_hits = 0;
    // Delivery counters the route trace and the interval arithmetic use: distinct experts that
    // missed, evictions, misses a layer bank already held, every drive or host read the delivery
    // submitted (demand and prefetch), and device-to-device promotions.
    std::uint64_t misses = 0, evictions = 0, bank_reuses = 0;
    std::uint64_t submitted_read_bytes = 0;
    std::uint64_t promoted_bytes = 0;
    // T6: the device-side waits of replayed graphs and the speculative prefetch's own bytes. The
    // Hy4 core fills them once the expert delivery publishes them (the integration patches of the
    // handshake and transport owners); until then the flags stay false and the report prints
    // null, so a zero is never read as a measurement.
    std::uint64_t bank_wait_graph_ns = 0, bank_wait_graph_samples = 0, bank_wait_graph_lost = 0;
    std::uint64_t la_gpu_copied_bytes = 0, la_nvme_read_bytes = 0;
    bool graph_wait_measured = false;
    bool lookahead_bytes_measured = false;
    bool transport_measured = false;
    std::uint64_t m5_demand_requested_bytes = {};
    std::uint64_t m5_demand_submitted_bytes = {};
    std::uint64_t m5_demand_accepted_bytes = {};
    std::uint64_t m5_demand_accepted_cover_bytes = {};
    std::uint64_t m5_demand_returned_bytes = {};
    std::uint64_t m5_demand_validated_bytes = {};
    std::uint64_t m5_demand_cancelled_before_issue_bytes = {};
    std::uint64_t m5_demand_cancelled_after_issue_bytes = {};
    std::uint64_t m5_demand_outstanding_bytes = {};
    std::uint64_t m5_prefetch_accepted_bytes = {};
    std::uint64_t m5_prefetch_validated_bytes = {};
    std::uint64_t m5_prefetch_join_candidate_bytes = {};
    std::uint64_t m5_prefetch_consumed_bytes = {};
    std::uint64_t m5_prefetch_join_failed_bytes = {};
    std::uint64_t m5_prefetch_unused_bytes = {};
    std::uint64_t m5_prefetch_duplicate_bytes = {};
    std::uint64_t m5_prefetch_cancelled_bytes = {};
    std::uint64_t m5_prefetch_failed_bytes = {};
    std::uint64_t m5_h2d_demand_bytes = {};
    std::uint64_t m5_h2d_prefetch_bytes = {};
    std::uint64_t m5_d2h_bytes = {};
    std::uint64_t m5_d2d_bytes = {};
    std::uint64_t m5_projection_host_ready = {};
    std::uint64_t m5_projection_device_ready = {};
    std::uint64_t m5_queue_time_sum_ns = {};
    std::uint64_t m5_service_time_sum_ns = {};
    std::uint64_t m5_observed_span_ns = {};
    std::uint64_t m5_exact_cover_reads = {};
    std::uint64_t m5_padded_cover_reads = {};
    std::uint64_t m5_tail_short_reads = {};
    std::uint64_t m5_prefetch_outstanding_bytes = {};
    std::uint64_t m5_drive0_accepted_cover_bytes = {};
    std::uint64_t m5_drive0_validated_bytes = {};
    std::uint64_t m5_drive0_outstanding_bytes = {};
    std::uint64_t m5_drive0_failed_bytes = {};
    std::uint64_t m5_drive0_retried_bytes = {};
    std::uint64_t m5_drive1_accepted_cover_bytes = {};
    std::uint64_t m5_drive1_validated_bytes = {};
    std::uint64_t m5_drive1_outstanding_bytes = {};
    std::uint64_t m5_drive1_failed_bytes = {};
    std::uint64_t m5_drive1_retried_bytes = {};
    bool m5_conservation_ok = {};
    std::uint64_t m5_early_waves = {};
    std::uint64_t m5_early_missing_waves = {};
    std::uint64_t m5_graph_replay_executions = {};
    std::uint64_t m5_eager_executions = {};
    std::uint64_t m5_t43_forwarded_events = {};
    std::uint64_t m5_wave_failures = {};
};

} // namespace ninfer
