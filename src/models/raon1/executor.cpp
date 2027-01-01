#include "models/raon1/executor.h"
#include "core/prompt_steps.h"

#include "core/decode_graph.h"
#include "core/device_wait.h"
#include "core/graph_branch.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/dspine/runtime.h"
#include "models/inkling2/cpu_experts.h"
#include "models/raon1/image_layout.h"
#include "models/raon1/kernels.h"
#include "models/raon1/span_prefetch.h"
#include "models/raon1/short_prompt.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ninfer::models::raon1 {
namespace {

namespace gguf = ops::gguf;

constexpr std::uint64_t kEffortLoraMagic = 0x52414F4E45464654ULL; // "RAONEFFT"
constexpr std::uint32_t kMaxLogitRows    = 64;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("raon1 executor: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

std::size_t align256(std::size_t n) { return (n + 255) & ~std::size_t(255); }

// A runtime switch read once from the environment: unset keeps `fallback`; "0", "off", "false" and "no"
// turn it off, anything else on.
bool env_switch(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') { return fallback; }
    const std::string s(v);
    return !(s == "0" || s == "off" || s == "false" || s == "no");
}

// An integer switch read once from the environment; unset or unparsable keeps `fallback`.
long env_long(const char* name, long fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') { return fallback; }
    char* end    = nullptr;
    const long n = std::strtol(v, &end, 10);
    return end != v ? n : fallback;
}

gguf::GgmlType to_ggml(QType q) {
    switch (q) {
    case QType::GGUF_Q4_0:   return gguf::GgmlType::Q4_0;
    case QType::GGUF_Q4_1:   return gguf::GgmlType::Q4_1;
    case QType::GGUF_Q5_0:   return gguf::GgmlType::Q5_0;
    case QType::GGUF_Q5_1:   return gguf::GgmlType::Q5_1;
    case QType::GGUF_Q8_0:   return gguf::GgmlType::Q8_0;
    case QType::GGUF_Q2_K:   return gguf::GgmlType::Q2_K;
    case QType::GGUF_Q3_K:   return gguf::GgmlType::Q3_K;
    case QType::GGUF_Q4_K:   return gguf::GgmlType::Q4_K;
    case QType::GGUF_Q5_K:   return gguf::GgmlType::Q5_K;
    case QType::GGUF_Q6_K:   return gguf::GgmlType::Q6_K;
    case QType::GGUF_IQ2_XXS: return gguf::GgmlType::IQ2_XXS;
    case QType::GGUF_IQ2_XS:  return gguf::GgmlType::IQ2_XS;
    case QType::GGUF_IQ3_XXS: return gguf::GgmlType::IQ3_XXS;
    case QType::GGUF_IQ1_S:   return gguf::GgmlType::IQ1_S;
    case QType::GGUF_IQ4_NL:  return gguf::GgmlType::IQ4_NL;
    case QType::GGUF_IQ3_S:   return gguf::GgmlType::IQ3_S;
    case QType::GGUF_IQ2_S:   return gguf::GgmlType::IQ2_S;
    case QType::GGUF_IQ4_XS:  return gguf::GgmlType::IQ4_XS;
    case QType::GGUF_IQ1_M:   return gguf::GgmlType::IQ1_M;
    case QType::GGUF_Q1_0:    return gguf::GgmlType::Q1_0;
    default:
        throw std::invalid_argument("raon1 executor: unsupported GGUF QType " +
                                    std::to_string(int(q)));
    }
}

std::int64_t gguf_row_bytes(gguf::GgmlType t, int k) {
    const auto bs = gguf::block_shape(t);
    return std::int64_t(k / bs.elements) * bs.bytes;
}

float decode_effort_alpha(std::array<std::uint64_t, 2> key) noexcept {
    if (key[0] != kEffortLoraMagic) { return 0.0F; }
    return std::bit_cast<float>(static_cast<std::uint32_t>(key[1] & 0xffffffffULL));
}

struct LinearMatrix {
    Weight w{};
    ops::LinearPolicy policy  = ops::LinearPolicy::A16Only;
    gguf::GgmlType ggml       = gguf::GgmlType::Q8_0;
    std::int64_t row_bytes    = 0;
    int rows                  = 0;
    int k                     = 0;
    bool is_bf16              = false;
    const __nv_bfloat16* bf16 = nullptr;

    static LinearMatrix from(const Model& m, WeightId id) {
        const auto& bw = m.weight(id);
        LinearMatrix out;
        out.w    = native_weight(bw.view);
        out.rows = int(out.w.n);
        out.k    = int(out.w.k);
        if (!bw.uses.empty()) { out.policy = bw.uses.front().policy; }
        if (out.w.qtype == QType::BF16) {
            out.is_bf16   = true;
            out.bf16      = static_cast<const __nv_bfloat16*>(out.w.qdata);
            out.row_bytes = std::int64_t(out.k) * 2;
        } else if (is_gguf(out.w.qtype)) {
            out.ggml      = to_ggml(out.w.qtype);
            out.row_bytes = gguf_row_bytes(out.ggml, out.k);
        } else {
            throw std::invalid_argument(bw.name + ": unsupported matrix format in Raon-1");
        }
        return out;
    }
};

template <typename T>
const T* dense_ptr(const Model& m, WeightId id) {
    const auto region = contiguous_weight_region(m.weight(id).view);
    if (!region.parent || !region.parent->data) {
        throw std::invalid_argument(m.weight(id).name + ": requires resident data");
    }
    return reinterpret_cast<const T*>(region.parent->data + region.begin * sizeof(T));
}

struct PreparedLayer {
    bool is_mla   = false;
    bool is_dense = false;
    int rda_idx   = -1;
    int mla_idx   = -1;
    int moe_idx   = -1;

    const __nv_bfloat16* hc_attn_fn    = nullptr;
    const float* hc_attn_base          = nullptr;
    const float* hc_attn_scale         = nullptr;
    const __nv_bfloat16* hc_ffn_fn     = nullptr;
    const float* hc_ffn_base           = nullptr;
    const float* hc_ffn_scale          = nullptr;
    const float* input_norm            = nullptr;
    const float* ffn_norm              = nullptr;

    // RDA
    LinearMatrix rda_q, rda_k, rda_v, rda_output, rda_f_a, rda_f_b, rda_beta, rda_rda, rda_g;
    const float* rda_conv_q  = nullptr;
    const float* rda_conv_k  = nullptr;
    const float* rda_conv_v  = nullptr;
    const float* rda_dt_bias = nullptr;
    const float* rda_ssm_a   = nullptr;
    const float* rda_o_norm  = nullptr;

    // MLA
    LinearMatrix mla_q_a, mla_q_b, mla_kv_a_mqa, mla_k_b, mla_v_b, mla_gate, mla_output;
    const float* mla_q_a_norm  = nullptr;
    const float* mla_kv_a_norm = nullptr;

    // Dense MLP
    LinearMatrix mlp_gate, mlp_up, mlp_down;

    // MoE
    const float* router        = nullptr; // [128, 2560] FP32
    const float* router_bias   = nullptr; // [128] FP32
    LinearMatrix shared_gate, shared_up, shared_down;
    const float* effort_steer  = nullptr; // [2560] FP32 or null
    gguf::GgmlType exp_gu_ggml = gguf::GgmlType::Q6_K;
    gguf::GgmlType exp_dn_ggml = gguf::GgmlType::Q8_0;
    std::int64_t exp_gu_rb     = 0;
    std::int64_t exp_dn_rb     = 0;
    bool exp_gu_aligned16      = false;
    bool exp_dn_aligned16      = false;
    DeviceBuffer exp_tables; // device residency only
};

// Elastic VMM MLA KV cache for one layer across `sequences` (backed on demand in 2 MiB granules).
struct ElasticMlaKv {
    DeviceBuffer owned;
    GrowableRegion region;
    __nv_bfloat16* ptr           = nullptr;
    std::size_t bytes            = 0;
    std::size_t seq_stride_bytes = 0;
    std::size_t pos_bytes        = 0;
    bool grows                   = false;
    std::vector<std::uint32_t> backed;

    ElasticMlaKv() = default;
    ElasticMlaKv(std::size_t sequences, std::uint32_t max_context, std::size_t row_bytes,
                 bool growing, int device)
        : bytes(sequences * std::size_t(max_context) * row_bytes),
          seq_stride_bytes(std::size_t(max_context) * row_bytes), pos_bytes(row_bytes),
          grows(growing), backed(sequences, 0) {
        if (grows) {
            region = GrowableRegion(bytes, {.device = device});
            ptr    = static_cast<__nv_bfloat16*>(region.data());
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            ptr = static_cast<__nv_bfloat16*>(owned.p);
            std::fill(backed.begin(), backed.end(), max_context);
        }
    }

    void ensure(std::uint32_t seq, std::uint32_t positions, ExpertDelivery* delivery,
                cudaStream_t stream) {
        if (!grows || positions <= backed[seq]) { return; }
        const std::size_t off = std::size_t(seq) * seq_stride_bytes;
        const std::size_t len = std::size_t(positions) * pos_bytes;
        while (!region.map(off, len, stream)) {
            if (!delivery) {
                throw InsufficientMemory("raon1 MLA KV: out of device memory");
            }
            const std::size_t need =
                std::max<std::size_t>(region.unmapped_bytes(off, len), std::size_t(64) << 20);
            check_cuda(ninfer::wait_for_stream(stream), "elastic kv shrink sync");
            if (delivery->shrink_cache(need) == 0) {
                throw InsufficientMemory("raon1 MLA KV: out of device memory after shrinking cache");
            }
        }
        backed[seq] = positions;
    }

    void release(std::uint32_t seq) {
        if (!grows || backed[seq] == 0) { return; }
        const std::size_t off = std::size_t(seq) * seq_stride_bytes;
        region.unmap(off, seq_stride_bytes);
        backed[seq] = 0;
    }

    [[nodiscard]] std::uint64_t backed_bytes() const noexcept {
        return grows ? region.mapped_bytes() : bytes;
    }
};

struct SeqState {
    std::uint32_t position           = 0;
    float effort_alpha               = 0.0F;
    std::array<std::uint64_t, 2> lora_key{};
    int rda_live_slot                = 0;
    bool has_pending_verify          = false;
    std::uint32_t verify_w           = 0;
    bool has_ckpt                    = false;
    std::uint32_t ckpt_pos           = 0;
    float ckpt_effort_alpha          = 0.0F;
    std::array<std::uint64_t, 2> ckpt_lora{};
    std::uint32_t pending_mid_ckpt   = 0;
    bool mid_ckpt_ready              = false;
    // Drafter commits left for later (Executor::defer_drafter_commits): the positions
    // [spine_pending_pos, spine_pending_pos + spine_pending) have their taps parked in the
    // runtime's feature columns from Impl::pending_base on.
    std::uint32_t spine_pending      = 0;
    std::uint32_t spine_pending_pos  = 0;
};

struct GraphEntry {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool warmed = false;
    bool failed = false;
};



} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    TextConfig cfg;
    cudaStream_t stream = nullptr;
    int device_ordinal  = 0;

    LinearMatrix token_embedding;
    LinearMatrix output_head;
    const float* final_norm = nullptr;

    // Dense-projection and RDA-chain schedule switches (all bit-exact: the same kernels on the same
    // values, fewer and better-placed launches). Env, read once; default on.
    //   NINFER_RAON_RDA_FUSE   one launch for a layer's q/k/v/g products, one for the three
    //                          convolutions, and the verify path's q/k/v/g/beta written straight
    //                          into their saved slots (no D2D copies)
    //   NINFER_RAON_RDA_BRANCH the f_a -> f_b / beta / rda chain on a GraphBranch beside the products
    //   NINFER_RAON_MLA_BRANCH an MLA layer's gate product and kv_a chain on GraphBranches
    //   NINFER_RAON_HEAD_BF16  the output head writes BF16 logits itself (no FP32 plane)
    const bool rda_fuse   = env_switch("NINFER_RAON_RDA_FUSE", true);
    const bool rda_branch = env_switch("NINFER_RAON_RDA_BRANCH", true);
    const bool mla_branch = env_switch("NINFER_RAON_MLA_BRANCH", true);
    const bool head_bf16  = env_switch("NINFER_RAON_HEAD_BF16", true);
    // Round-economics switches (WP6; all bit-exact on the target: the same kernels on the same
    // values, launched fewer times or later). Env, read once; default on.
    //   NINFER_RAON_COMMIT_GRAPH  the accept's RDA state commit (the partial-accept recurrence
    //                             replay and the three convolution commits of each of 18 layers)
    //                             replayed from a graph captured per (width kept, slot) instead of
    //                             54-72 launches
    //   NINFER_RAON_DEFER_COMMIT  a plain step the policy takes leaves the drafter's commit of its
    //                             position for batched commits before the next draft
    //   NINFER_RAON_DEFER_CHUNK   columns a flush commits at once, 1..64 (default 8). Up to eight the
    //                             drafter's context projections run the vector kernel, which gives
    //                             every column the bits of a commit of it alone (the ring is what
    //                             one commit per step wrote). Wider takes the matrix kernel the
    //                             prompt's own commits take: cheaper per position (test_raon1's
    //                             timings), other low bits in the drafter's context, and so in
    //                             its drafts; never in the target's tokens.
    const bool commit_graph = env_switch("NINFER_RAON_COMMIT_GRAPH", true);
    const bool defer_commit = env_switch("NINFER_RAON_DEFER_COMMIT", true);
    const std::uint32_t flush_chunk =
        std::uint32_t(std::clamp<long>(env_long("NINFER_RAON_DEFER_CHUNK", 8), 1, 64));
    bool deferring = false; // set by Executor::defer_drafter_commits
    // Parked taps live past the columns a pass stores into ([0, max_verify_w)) and the staging
    // columns a flush commits from ([0, flush_chunk)): from column kMaxFlushColumns on.
    static constexpr std::uint32_t kMaxFlushColumns = 64;
    static constexpr std::uint32_t kMaxPending      = 256;
    std::uint32_t pending_base                      = 0;
    std::uint32_t pending_cap                       = 0;

    // Host step timers and round counters (relaxed atomics: /stats reads them off the worker).
    std::atomic<std::uint64_t> stat_graph_launch_ns{0}, stat_graph_launch_calls{0};
    std::atomic<std::uint64_t> stat_eager_launch_ns{0}, stat_eager_launch_calls{0};
    std::atomic<std::uint64_t> stat_embed_gather_ns{0};
    std::atomic<std::uint64_t> stat_graph_captures{0}, stat_graph_capture_ns{0};
    std::atomic<std::uint64_t> stat_graphs_failed{0};
    std::atomic<std::uint64_t> stat_commit_replays{0}, stat_commit_eager{0};
    std::atomic<std::uint64_t> stat_drafter_deferred{0}, stat_drafter_flushes{0};
    std::atomic<std::uint64_t> stat_drafter_flush_columns{0};
    using SteadyClock = std::chrono::steady_clock;
    static std::uint64_t ns_between(SteadyClock::time_point a, SteadyClock::time_point b) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
    }

    std::vector<PreparedLayer> layers;
    std::vector<int> rda_layers;
    std::vector<int> mla_layers;
    std::vector<SeqState> seqs;
    // Per sequence, the lowest position it moved back to since its last saved or loaded image: the
    // host pages an image shares with the sequence stop there (core/image_blocks.h).
    ImageFloors image_floors;

    // RDA recurrent states: [2 * sequences] (slot 0 / slot 1 ping-pong), each [rda_count][40][128][128] FP32
    std::size_t rda_s_elems    = 0;
    std::size_t rda_conv_elems = 0;
    std::vector<DeviceBuffer> rda_s_slots;
    std::vector<DeviceBuffer> rda_conv_live;
    std::vector<DeviceBuffer> rda_s_ckpt;
    std::vector<DeviceBuffer> rda_conv_ckpt;

    // Verify saved RDA inputs for exact partial-accept replay without 45 MiB copy
    std::uint32_t max_verify_w = 1;
    DeviceBuffer d_verify_raw_qkv;   // [rda_count][max_verify_w][3][5120] FP32
    DeviceBuffer d_verify_qkvg;      // [rda_count][max_verify_w][4][5120] FP32
    DeviceBuffer d_verify_beta;      // [rda_count][max_verify_w][40] FP32

    // Elastic 16-bit BF16 MLA KV caches: [mla_count]
    std::vector<ElasticMlaKv> mla_kv;
    std::int64_t mla_kv_seq_stride = 0;

    // Hybrid GPU/CPU MoE delivery + CPU AVX2 workers
    std::unique_ptr<inkling2::CpuExperts> cpu_experts;
    std::unique_ptr<ExpertDelivery> delivery;
    // WP9: prompt-sized calls (9..short_width tokens) run their routed experts on the decode vector
    // kernels with the CPU's share of the misses (short_prompt.h). `short_call` is set only while
    // Executor::forward runs such a call, so verification, decode and the prompt-span paths never see it.
    ShortPromptOptions short_cfg{};
    int short_width  = 0; // 0: the hybrid is off (no CPU experts, or turned off)
    bool short_call  = false;
    struct ShortCallScope {
        bool& flag;
        bool prev;
        ShortCallScope(bool& f, bool on) : flag(f), prev(f) { flag = on; }
        ~ShortCallScope() { flag = prev; }
    };
    ExpertDeliveryStats expert_startup_stats{};
    mutable std::mutex expert_stats_mutex;
    bool kv_grows = false;
    DeviceBuffer d_cpu_input_buf;
    // WP4: scratch of the multi-CTA hc_pre_norm (partials [8][18] FP32, arrival counters [8], zero between
    // launches), the persistent q8_1 activations the fused hc kernel writes (attention input, MoE input
    // when no CPU-expert input buffer exists), and the layer-boundary hc_post left for the next layer's
    // first fused kernel.
    DeviceBuffer d_hc_partials, d_hc_counters, d_attn_q8, d_ffn_q8;
    struct PendingHc {
        bool valid = false;
        kernels::HcPostInputs in;
    } pending_hc;
    kernels::HcFusedWork hc_work() const {
        return {static_cast<float*>(d_hc_partials.p), static_cast<unsigned int*>(d_hc_counters.p), 0};
    }

    // Optional DFlash2 drafter runtime
    std::unique_ptr<dspine::Runtime> spine;
    std::vector<int> spine_tap_after;
    DeviceBuffer d_spine_tap_bf16;
    DeviceBuffer d_head_work_buf;
    std::unique_ptr<WorkspaceArena> head_work;

    // CUDA Graph cache for decode (T=1) & verify (T=2..max_verify_w)
    std::unordered_map<std::uint32_t, GraphEntry> graphs;
    std::unique_ptr<PinnedHostBuffer> h_meta;
    // Lazy pinned host staging for layer-major prompt spans (zero VRAM cost!)
    static constexpr std::uint32_t kPromptSpanTokens = 32768;
    static constexpr int kMlaSubSpan                 = 4096;
    std::unique_ptr<PinnedHostBuffer> h_span_meta;
    std::unique_ptr<PinnedHostBuffer> h_span;
    std::unique_ptr<PinnedHostBuffer> h_span_taps;
    std::unique_ptr<PinnedHostBuffer> h_span_mid_taps;
    std::unique_ptr<PinnedHostBuffer> h_route_ids_pin;
    std::unique_ptr<PinnedHostBuffer> h_route_wt_pin;
    std::unique_ptr<PinnedHostBuffer> h_grp_tok_pin;
    std::unique_ptr<PinnedHostBuffer> h_grp_wt_pin;

    // Dual full-duplex async copy streams (H2D + D2H) & triple-buffer events
    static constexpr int kExpRingSlots     = 4;
    static constexpr int kExpBatch         = 2048;
    static constexpr int kMaxMlaSliceEv    = 8;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t d2h_stream  = nullptr;
    // Layer-ahead expert prefetch for prompt spans (models/raon1/span_prefetch.h): its own H2D stream
    // (ordering against the ring is by events, never by queueing behind it).
    cudaStream_t pf_stream   = nullptr;
    span::Prefetcher pf;
    cudaEvent_t ev_ring_copied[kExpRingSlots]{};
    cudaEvent_t ev_ring_done[kExpRingSlots]{};
    cudaEvent_t ev_h2d_done[kMaxMlaSliceEv]{};
    cudaEvent_t ev_d2h_done[kMaxMlaSliceEv]{};
    cudaEvent_t ev_comp_done[kMaxMlaSliceEv]{};
    bool sm75_fp16_tc       = false;
    bool all_experts_pinned = false;
    DeviceBuffer d_overflow_buf;
    DeviceBuffer d_rda_ovf_buf;
    DeviceBuffer d_ident_idx;
    std::unique_ptr<PinnedHostBuffer> h_overflow_pin;

    // Persistent step buffers + single aliased phase WorkspaceArena
    int max_T              = 0;
    int logits_cap         = 0;
    int max_mla_splits     = 30;
    std::uint64_t ws_bytes = 0;

    DeviceBuffer d_tokens, d_positions, d_sequences, d_effort_alphas;
    DeviceBuffer d_h;              // [max_T][4][H] FP32
    DeviceBuffer d_hc_post;        // [max_T][4] FP32
    DeviceBuffer d_hc_comb;        // [max_T][16] FP32
    DeviceBuffer d_norm_bf16;      // [max_T][H] BF16
    DeviceBuffer d_norm_f32;       // [max_T][H] FP32
    DeviceBuffer d_sub_out;        // [max_T][H] FP32
    DeviceBuffer d_rda_conv_tmp;   // [3][3][5120] FP32
    DeviceBuffer d_gguf_fixup;
    DeviceBuffer d_final_bf16;     // [logits_cap][H] BF16
    DeviceBuffer d_logits_bf16;    // [logits_cap][vocab] BF16 (grows lazily for perplexity score())

    DeviceBuffer phase_buf;
    std::unique_ptr<WorkspaceArena> phase_arena;

    DeviceBuffer alloc_ws(std::size_t bytes) {
        bytes = align256(std::max<std::size_t>(bytes, 256));
        ws_bytes += bytes;
        return DeviceBuffer(bytes);
    }

    float* rda_state_ptr(std::uint32_t seq, int slot, int rda_idx) const {
        return static_cast<float*>(rda_s_slots[std::size_t(slot) * options.sequences + seq].p) +
               std::size_t(rda_idx) * rda_s_elems;
    }

    float* rda_conv_ptr(std::uint32_t seq, int rda_idx, int qkv) const {
        return static_cast<float*>(rda_conv_live[seq].p) +
               (std::size_t(rda_idx) * 3 + std::size_t(qkv)) * 3 * cfg.rda_dim();
    }

    void ensure_logits_cap(int rows) {
        if (rows <= logits_cap) { return; }
        const int want = std::max(rows, int(kMaxLogitRows));
        check_cuda(ninfer::wait_for_stream(stream), "grow logits sync");
        graphs.clear();
        d_final_bf16   = DeviceBuffer(align256(std::size_t(want) * cfg.hidden_size * 2));
        d_logits_bf16  = DeviceBuffer(align256(std::size_t(want) * cfg.vocab_size * 2));
        logits_cap     = want;
    }

    Impl(const Model& m, DeviceContext& dev, ExecutorOptions opts)
        : model(m), device(dev), options(std::move(opts)), cfg(m.config()) {
        device_ordinal = device.rank(0).device;
        stream         = device.rank(0).stream;
        check_cuda(cudaSetDevice(device_ordinal), "cudaSetDevice");
        kernels::init_sm75_kernels();
        {
            int maj = 0, min = 0;
            check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_ordinal), "cc maj");
            check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device_ordinal), "cc min");
            const int cc = maj * 100 + min * 10;
            sm75_fp16_tc = (cc >= 750 && cc < 800);
        }
        check_cuda(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "create copy_stream");
        check_cuda(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking), "create d2h_stream");
        check_cuda(cudaStreamCreateWithFlags(&pf_stream, cudaStreamNonBlocking), "create pf_stream");
        pf.create(stream, pf_stream);
        for (int i = 0; i < kExpRingSlots; ++i) {
            check_cuda(cudaEventCreateWithFlags(&ev_ring_copied[i], cudaEventDisableTiming), "ev_ring_copied");
            check_cuda(cudaEventCreateWithFlags(&ev_ring_done[i], cudaEventDisableTiming), "ev_ring_done");
        }
        for (int i = 0; i < kMaxMlaSliceEv; ++i) {
            check_cuda(cudaEventCreateWithFlags(&ev_h2d_done[i], cudaEventDisableTiming), "ev_h2d_done");
            check_cuda(cudaEventCreateWithFlags(&ev_d2h_done[i], cudaEventDisableTiming), "ev_d2h_done");
            check_cuda(cudaEventCreateWithFlags(&ev_comp_done[i], cudaEventDisableTiming), "ev_comp_done");
        }
        d_overflow_buf = alloc_ws(256);
        d_rda_ovf_buf  = alloc_ws(256);
        h_overflow_pin = std::make_unique<PinnedHostBuffer>(256);
        {
            std::vector<std::int32_t> id_host(kExpBatch);
            for (int i = 0; i < kExpBatch; ++i) { id_host[std::size_t(i)] = i; }
            d_ident_idx = alloc_ws(std::size_t(kExpBatch) * sizeof(std::int32_t));
            d_ident_idx.copy_from_host(id_host.data(), std::size_t(kExpBatch) * sizeof(std::int32_t));
        }

        token_embedding = LinearMatrix::from(model, model.weights().token_embedding);
        output_head     = LinearMatrix::from(model, model.weights().output_head);
        final_norm      = dense_ptr<float>(model, model.weights().final_norm);

        const int H       = int(cfg.hidden_size);
        const int E       = int(cfg.num_experts);
        const int W_moe   = int(cfg.moe_intermediate);
        const int K       = int(cfg.top_k_experts);
        const int rda_d   = int(cfg.rda_dim());
        const int q_lora  = int(cfg.q_lora_rank);
        const int kv_lora = int(cfg.kv_lora_rank);
        const int qk_n    = int(cfg.qk_nope_head_dim);
        const int qk_e    = int(cfg.qk_extra_head_dim);
        const int v_dim   = int(cfg.v_head_dim);
        const int n_h     = int(cfg.num_attention_heads);

        if (options.dflash2 && !model.has_dflash2()) {
            throw std::invalid_argument("raon1 executor: dflash2 requested without loaded drafter");
        }
        if (options.dflash2) {
            const auto max_block_drafts = model.dflash2_config().block_size - 1;
            if (options.draft_tokens == 0 || options.draft_tokens > max_block_drafts) {
                options.draft_tokens = max_block_drafts;
            }
        }
        max_verify_w = std::max<std::uint32_t>(1, std::max(options.draft_tokens, options.lookup_tokens) + 1);
        max_T        = int(std::max<std::uint32_t>(options.prefill_chunk, max_verify_w * options.sequences));
        logits_cap   = int(max_verify_w * options.sequences);

        // Prepare layers
        layers.resize(cfg.num_hidden_layers);
        int r_idx = 0, m_idx = 0, e_idx = 0;
        const bool offload = model.expert_residency() != ExpertResidency::Device;
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            PreparedLayer& pl = layers[i];
            const auto& lw    = model.weights().layers[i];
            pl.is_mla         = cfg.is_mla[i];
            pl.is_dense       = cfg.is_dense(i);
            pl.hc_attn_fn     = dense_ptr<__nv_bfloat16>(model, lw.hc_attn.fn);
            pl.hc_attn_base   = dense_ptr<float>(model, lw.hc_attn.base);
            pl.hc_attn_scale  = dense_ptr<float>(model, lw.hc_attn.scale);
            pl.hc_ffn_fn      = dense_ptr<__nv_bfloat16>(model, lw.hc_ffn.fn);
            pl.hc_ffn_base    = dense_ptr<float>(model, lw.hc_ffn.base);
            pl.hc_ffn_scale   = dense_ptr<float>(model, lw.hc_ffn.scale);
            pl.input_norm     = dense_ptr<float>(model, lw.input_norm);
            pl.ffn_norm       = dense_ptr<float>(model, lw.ffn_norm);

            if (!pl.is_mla) {
                pl.rda_idx = r_idx++;
                rda_layers.push_back(int(i));
                const auto& r  = *lw.rda;
                pl.rda_q       = LinearMatrix::from(model, r.q);
                pl.rda_k       = LinearMatrix::from(model, r.k);
                pl.rda_v       = LinearMatrix::from(model, r.v);
                pl.rda_output  = LinearMatrix::from(model, r.output);
                pl.rda_f_a     = LinearMatrix::from(model, r.f_a);
                pl.rda_f_b     = LinearMatrix::from(model, r.f_b);
                pl.rda_beta    = LinearMatrix::from(model, r.beta);
                pl.rda_rda     = LinearMatrix::from(model, r.rda);
                pl.rda_g       = LinearMatrix::from(model, r.g);
                pl.rda_conv_q  = dense_ptr<float>(model, r.conv_q);
                pl.rda_conv_k  = dense_ptr<float>(model, r.conv_k);
                pl.rda_conv_v  = dense_ptr<float>(model, r.conv_v);
                pl.rda_dt_bias = dense_ptr<float>(model, r.dt_bias);
                pl.rda_ssm_a   = dense_ptr<float>(model, r.ssm_a);
                pl.rda_o_norm  = dense_ptr<float>(model, r.o_norm);
            } else {
                pl.mla_idx = m_idx++;
                mla_layers.push_back(int(i));
                const auto& ml   = *lw.mla;
                pl.mla_q_a       = LinearMatrix::from(model, ml.q_a);
                pl.mla_q_b       = LinearMatrix::from(model, ml.q_b);
                pl.mla_kv_a_mqa  = LinearMatrix::from(model, ml.kv_a_mqa);
                pl.mla_k_b       = LinearMatrix::from(model, ml.k_b);
                pl.mla_v_b       = LinearMatrix::from(model, ml.v_b);
                pl.mla_gate      = LinearMatrix::from(model, ml.gate);
                pl.mla_output    = LinearMatrix::from(model, ml.output);
                pl.mla_q_a_norm  = dense_ptr<float>(model, ml.q_a_norm);
                pl.mla_kv_a_norm = dense_ptr<float>(model, ml.kv_a_norm);
            }

            if (pl.is_dense) {
                pl.mlp_gate = LinearMatrix::from(model, *lw.mlp_gate);
                pl.mlp_up   = LinearMatrix::from(model, *lw.mlp_up);
                pl.mlp_down = LinearMatrix::from(model, *lw.mlp_down);
            } else {
                pl.moe_idx     = e_idx++;
                const auto& mo = *lw.moe;
                pl.router      = dense_ptr<float>(model, mo.router);
                pl.router_bias = dense_ptr<float>(model, mo.router_bias);
                pl.shared_gate = LinearMatrix::from(model, mo.shared_gate);
                pl.shared_up   = LinearMatrix::from(model, mo.shared_up);
                pl.shared_down = LinearMatrix::from(model, mo.shared_down);
                if (mo.effort_steer) {
                    pl.effort_steer = dense_ptr<float>(model, *mo.effort_steer);
                }
                if (offload) {
                    const auto& bank = model.expert_banks()[std::size_t(pl.moe_idx)];
                    pl.exp_gu_ggml   = to_ggml(bank.gate_up_type);
                    pl.exp_dn_ggml   = to_ggml(bank.down_type);
                    pl.exp_gu_rb     = std::int64_t(bank.gate_up_row_bytes);
                    pl.exp_dn_rb     = std::int64_t(bank.down_row_bytes);
                } else {
                    const Weight wgu = native_weight(model.weight(*mo.gate_up).view);
                    const Weight wdn = native_weight(model.weight(*mo.down).view);
                    pl.exp_gu_ggml   = to_ggml(wgu.qtype);
                    pl.exp_dn_ggml   = to_ggml(wdn.qtype);
                    pl.exp_gu_rb     = gguf_row_bytes(pl.exp_gu_ggml, H);
                    pl.exp_dn_rb     = gguf_row_bytes(pl.exp_dn_ggml, W_moe);
                    std::vector<const void*> tbl(std::size_t(4) * E);
                    const auto* gu_base = static_cast<const std::uint8_t*>(wgu.qdata);
                    const auto* dn_base = static_cast<const std::uint8_t*>(wdn.qdata);
                    for (int e = 0; e < E; ++e) {
                        const auto* gptr = gu_base + std::size_t(e) * 2 * W_moe * pl.exp_gu_rb;
                        tbl[0 * E + e]   = gptr;
                        tbl[1 * E + e]   = gptr + std::size_t(W_moe) * pl.exp_gu_rb;
                        tbl[2 * E + e]   = gptr;
                        tbl[3 * E + e]   = dn_base + std::size_t(e) * H * pl.exp_dn_rb;
                    }
                    pl.exp_tables = DeviceBuffer(tbl.size() * sizeof(void*));
                    pl.exp_tables.copy_from_host(tbl.data(), tbl.size() * sizeof(void*));
                    pl.exp_gu_aligned16 = (pl.exp_gu_rb % 16) == 0;
                    pl.exp_dn_aligned16 = (pl.exp_dn_rb % 16) == 0;
                }
            }
        }

        // Sequence states
        seqs.resize(options.sequences);
        image_floors.assign(options.sequences);
        const float def_alpha = cfg.resolve_effort_alpha(std::nullopt, true);
        for (auto& s : seqs) { s.effort_alpha = def_alpha; }

        // Allocate RDA recurrent & conv states
        rda_s_elems             = std::size_t(cfg.rda_num_heads) * 128 * 128;
        rda_conv_elems          = 3 * 3 * std::size_t(rda_d);
        const std::size_t n_rda = rda_layers.size();
        rda_s_slots.reserve(2 * options.sequences);
        for (std::size_t k = 0; k < 2 * options.sequences; ++k) {
            DeviceBuffer buf(n_rda * rda_s_elems * sizeof(float));
            buf.fill(0);
            rda_s_slots.push_back(std::move(buf));
        }
        for (std::size_t s = 0; s < options.sequences; ++s) {
            DeviceBuffer cb(n_rda * rda_conv_elems * sizeof(float));
            cb.fill(0);
            rda_conv_live.push_back(std::move(cb));
            if (options.checkpoints) {
                DeviceBuffer sc(n_rda * rda_s_elems * sizeof(float));
                sc.fill(0);
                rda_s_ckpt.push_back(std::move(sc));
                DeviceBuffer cc(n_rda * rda_conv_elems * sizeof(float));
                cc.fill(0);
                rda_conv_ckpt.push_back(std::move(cc));
            }
        }
        d_verify_raw_qkv = alloc_ws(n_rda * max_verify_w * 3 * rda_d * sizeof(float));
        d_verify_qkvg    = alloc_ws(n_rda * max_verify_w * 4 * rda_d * sizeof(float));
        d_verify_beta    = alloc_ws(n_rda * max_verify_w * cfg.rda_num_heads * sizeof(float));

        // Allocate elastic 16-bit BF16 MLA KV caches (true VMM elastic when expert_cache_bytes is auto!)
        const std::size_t mla_row_bytes = std::size_t(cfg.mla_kv_width()) * sizeof(__nv_bfloat16);
        mla_kv_seq_stride               = std::int64_t(options.max_context) * cfg.mla_kv_width();
        kv_grows = offload && options.kv_grow && !options.expert_cache_bytes &&
                   vmm::granularity(device.rank(0).device) != 0;
        mla_kv.reserve(mla_layers.size());
        for (std::size_t m_i = 0; m_i < mla_layers.size(); ++m_i) {
            mla_kv.emplace_back(options.sequences, options.max_context, mla_row_bytes, kv_grows,
                                device_ordinal);
        }

        // Persistent step buffers (non-aliased, fixed addresses for CUDA Graphs)
        h_meta          = std::make_unique<PinnedHostBuffer>(std::size_t(max_T) * 3 * 4);
        d_tokens        = alloc_ws(std::size_t(max_T) * 4);
        d_positions     = alloc_ws(std::size_t(max_T) * 4);
        d_sequences     = alloc_ws(std::size_t(max_T) * 4);
        d_effort_alphas = alloc_ws(std::size_t(max_T) * 4);
        d_h             = alloc_ws(std::size_t(max_T) * 4 * H * 4);
        d_hc_post       = alloc_ws(std::size_t(max_T) * 4 * 4);
        d_hc_comb       = alloc_ws(std::size_t(max_T) * 16 * 4);
        d_norm_bf16     = alloc_ws(std::size_t(max_T) * H * 2);
        d_norm_f32      = alloc_ws(std::size_t(max_T) * H * 4);
        d_sub_out       = alloc_ws(std::size_t(max_T) * H * 4);
        d_hc_partials   = alloc_ws(std::size_t(kernels::kHcFusedMaxTokens) * 18 * 4);
        d_hc_counters   = alloc_ws(std::size_t(kernels::kHcFusedMaxTokens) * 2 * 4); // hc [0, 8), router [8]
        d_hc_counters.fill(0);
        d_attn_q8       = alloc_ws(gguf::vector_activation_bytes(H, kernels::kHcFusedMaxTokens));
        d_ffn_q8        = alloc_ws(gguf::vector_activation_bytes(H, kernels::kHcFusedMaxTokens));
        d_rda_conv_tmp  = alloc_ws(std::size_t(3) * 3 * rda_d * 4);
        d_gguf_fixup    = alloc_ws(std::max<std::size_t>(gguf::matrix_fixup_capacity_bytes(), 256));
        d_final_bf16    = alloc_ws(std::size_t(logits_cap) * H * 2);
        d_logits_bf16   = alloc_ws(std::size_t(logits_cap) * cfg.vocab_size * 2);

        // Compute exact peak across mutually-exclusive phases for a single aliased WorkspaceArena!
        const int max_pairs  = max_T * K;
        const int max_k      = std::max({H, rda_d, int(cfg.intermediate_size), n_h * v_dim});
        std::size_t max_ops_lin_ws = 0;
        auto track_lin = [&](const LinearMatrix& m) {
            if (!m.is_bf16 && m.rows > 0 && m.k > 0) {
                max_ops_lin_ws = std::max(
                    max_ops_lin_ws,
                    ops::linear_workspace_capacity_bytes(m.w.qtype, m.rows, m.k, m.policy, 1, max_T));
            }
        };
        for (const auto& pl : layers) {
            if (!pl.is_mla) {
                track_lin(pl.rda_q); track_lin(pl.rda_k); track_lin(pl.rda_v);
                track_lin(pl.rda_g); track_lin(pl.rda_output);
            } else {
                track_lin(pl.mla_q_a); track_lin(pl.mla_q_b);
                track_lin(pl.mla_gate); track_lin(pl.mla_output);
            }
            if (pl.is_dense) {
                track_lin(pl.mlp_gate); track_lin(pl.mlp_up); track_lin(pl.mlp_down);
            } else {
                track_lin(pl.shared_gate); track_lin(pl.shared_up); track_lin(pl.shared_down);
            }
        }
        const std::size_t lin_act_b = align256(std::max({
            gguf::vector_activation_bytes(max_k, max_T),
            gguf::matrix_activation_bytes(max_k, max_T),
            max_ops_lin_ws,
        }));
        const std::size_t bf16_f32_b =
            align256((std::size_t(576) * H + std::size_t(max_T) * H + 4096) * 4);
        const std::size_t deq_b = align256(std::size_t(n_h) * kv_lora * qk_n * 2);

        // Phase 1: RDA peak (single reused raw buffer across Q/K/V!)
        const std::size_t rda_peak =
            align256(std::size_t(max_T) * rda_d * 4) * 8 + // raw + q,k,v,g,g2,fb,out
            align256(std::size_t(max_T) * cfg.rda_time_step_rank * 4) +
            align256(std::size_t(max_T) * cfg.rda_time_step_rank * 2) +
            align256(std::size_t(max_T) * cfg.rda_num_heads * 4) * 3 +
            align256(std::size_t(max_T) * rda_d * 2) +
            std::max(lin_act_b, bf16_f32_b) + align256(gguf::vector_activation_bytes(H, max_T)) + 4096;

        // Phase 2: MLA peak (split-K decode/verify + unabsorbed single-seq prefill up to max_T)
        const std::size_t mla_partial_b = align256(
            std::max(kernels::mla_attention_workspace_floats(1, n_h, kv_lora, 30),
                     kernels::mla_attention_workspace_floats(
                         int(max_verify_w * options.sequences), n_h, kv_lora, 12)) *
            4);
        const std::size_t mla_unabs_single_b =
            align256(std::size_t(n_h) * max_T * qk_n * 2) +
            align256(std::size_t(n_h) * max_T * qk_e * 2) +
            align256(std::size_t(n_h) * max_T * v_dim * 4) +
            align256(std::size_t(n_h) * max_T * 4) * 2 +
            align256(std::size_t(n_h) * 512 * qk_n * 2) * 2 +
            align256(std::size_t(512) * kv_lora * 2) +
            align256(std::size_t(512) * qk_e * 2) +
            align256(std::size_t(n_h) * kv_lora * qk_n * 2) * 2 + 8192;
        const std::size_t mla_peak =
            align256(std::size_t(max_T) * q_lora * 4) +
            align256(std::size_t(max_T) * q_lora * 2) +
            align256(std::size_t(max_T) * n_h * (qk_n + qk_e) * 4) +
            align256(std::size_t(max_T) * (kv_lora + qk_e) * 4) +
            align256(std::size_t(max_T) * n_h * qk_n * 2) +
            align256(std::size_t(max_T) * n_h * qk_e * 2) +
            align256(std::size_t(max_T) * n_h * kv_lora * 4) +
            align256(std::size_t(max_T) * n_h * (kv_lora + qk_e) * 2) +
            std::max(mla_partial_b, mla_unabs_single_b) +
            align256(std::size_t(max_T) * n_h * kv_lora * 2) +
            align256(std::size_t(max_T) * n_h * v_dim * 4) * 2 +
            align256(std::size_t(max_T) * n_h * v_dim * 2) +
            std::max({lin_act_b, bf16_f32_b, deq_b}) + 8192;

        // Phase 3: Dense MLP (layer 0)
        const std::size_t mlp_peak =
            align256(std::size_t(max_T) * cfg.intermediate_size * 4) * 2 +
            align256(std::size_t(max_T) * cfg.intermediate_size * 2) + lin_act_b + 4096;

        // Phase 4: MoE (layers 1..24)
        const std::size_t moe_act_b = align256(std::max({
            gguf::vector_activation_bytes(H, max_T),
            gguf::vector_activation_bytes(W_moe, max_pairs),
            gguf::moe_matrix_activation_bytes(H, max_pairs),
            gguf::moe_matrix_activation_bytes(W_moe, max_pairs),
        }));
        const std::size_t moe_peak =
            align256(std::size_t(max_T) * E * 4) +
            align256(std::size_t(max_pairs) * 4) * 2 +
            align256(gguf::moe_routing_bytes(E, max_pairs)) +
            moe_act_b +
            align256(std::size_t(max_pairs) * 2 * W_moe * 4) +
            align256(std::size_t(max_pairs) * H * 4) +
            align256(std::size_t(max_T) * H * 8) * 2 +
            align256(std::size_t(max_T) * cfg.shared_intermediate() * 4) * 2 +
            align256(std::size_t(max_T) * cfg.shared_intermediate() * 2) +
            align256(std::size_t(max_T) * H * 4) +
            lin_act_b + 8192;

        // Phase 5: Head logits FP32 staging (up to 16 rows at a time)
        const std::size_t head_peak =
            align256(std::size_t(16) * cfg.vocab_size * 4) + lin_act_b + 4096;

        const std::size_t arena_bytes =
            align256(std::max({rda_peak, mla_peak, mlp_peak, moe_peak, head_peak}));
        phase_buf   = alloc_ws(arena_bytes);
        phase_arena = std::make_unique<WorkspaceArena>(DeviceSpan{phase_buf.p, phase_buf.bytes});

        // DFlash2 runtime (allocated BEFORE ExpertDelivery computes remaining VRAM!)
        if (options.dflash2) {
            const dflash2::Config& fc = model.dflash2_config();
            const std::size_t head_ws = ops::linear_workspace_capacity_bytes(
                output_head.w.qtype, output_head.w.n, output_head.w.k, output_head.policy, 1,
                int(options.draft_tokens * options.sequences));
            d_head_work_buf = alloc_ws(std::max<std::size_t>(head_ws, 4ULL << 20));
            head_work       = std::make_unique<WorkspaceArena>(
                DeviceSpan{d_head_work_buf.p, d_head_work_buf.bytes});

            dspine::Target target;
            target.hidden = cfg.hidden_size;
            target.vocab  = cfg.vocab_size;
            target.layers = cfg.num_hidden_layers;
            target.domain = int(model.resources().public_token_count);
            target.logits = DType::FP32;
            target.embed  = [this](const Tensor& ids, Tensor& rows_out, cudaStream_t on) {
                const int n = ids.ne[0];
                if (token_embedding.is_bf16) {
                    kernels::gather_bf16_to_f32(token_embedding.bf16,
                                                static_cast<const std::int32_t*>(ids.data), n,
                                                int(cfg.hidden_size), int(cfg.hidden_size),
                                                static_cast<float*>(d_norm_f32.p), on);
                    kernels::f32_to_bf16(static_cast<const float*>(d_norm_f32.p),
                                         static_cast<__nv_bfloat16*>(rows_out.data),
                                         std::int64_t(n) * cfg.hidden_size, on);
                } else {
                    gguf::dequantize_rows(token_embedding.ggml, token_embedding.w.qdata,
                                          token_embedding.row_bytes, int(cfg.hidden_size),
                                          static_cast<const std::int32_t*>(ids.data), n,
                                          static_cast<__nv_bfloat16*>(rows_out.data),
                                          int(cfg.hidden_size), on);
                }
            };
            target.head = [this](const Tensor& x, Tensor& logits_out, WorkspaceArena& work,
                                 cudaStream_t on) {
                ops::linear(x, output_head.w, logits_out, output_head.policy, work, on);
            };

            dspine::RuntimeOptions ropts;
            ropts.sequences       = options.sequences;
            ropts.kept_states     = options.checkpoints ? 1U : 0U;
            ropts.max_context     = options.max_context;
            ropts.draft_tokens    = options.draft_tokens;
            ropts.draft_rows      = options.sequences;
            ropts.commit_rows     = options.sequences;
            ropts.feature_columns = std::uint32_t(max_T);
            ropts.piece_columns   = std::min<std::uint32_t>(512, std::uint32_t(max_T));
            ropts.head_bytes      = head_ws;
            ropts.cuda_graphs     = options.cuda_graphs;
            spine = std::make_unique<dspine::Runtime>(fc, model.dflash2_operands(),
                                                      std::move(target), ropts);
            spine_tap_after.assign(cfg.num_hidden_layers, -1);
            for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
                spine_tap_after[il] = spine->tap_of(il);
            }
            d_spine_tap_bf16 = alloc_ws(std::size_t(max_T) * 4 * H * 2);
            pending_base = std::max<std::uint32_t>(max_verify_w, kMaxFlushColumns);
            pending_cap  = pending_base < ropts.feature_columns
                               ? std::min<std::uint32_t>(kMaxPending,
                                                         ropts.feature_columns - pending_base)
                               : 0;
        }

        // ExpertDelivery + inkling2::CpuExperts (exact SiTU 4/25 CPU/GPU hybrid + AW1 tier/bg-fills)
        if (offload) {
            std::vector<ExpertDeliveryLayer> del_layers;
            std::vector<inkling2::CpuExpertLayer> cpu_layers;
            std::vector<std::vector<float>> empty_scales(model.expert_banks().size());
            del_layers.reserve(model.expert_banks().size());
            cpu_layers.reserve(model.expert_banks().size());
            bool any_cpu = false;
            for (const auto& bank : model.expert_banks()) {
                del_layers.push_back(bank.delivery);
                inkling2::CpuExpertLayer cl{
                    .gate_up           = bank.gate_up_type,
                    .down              = bank.down_type,
                    .gate_up_row_bytes = std::int64_t(bank.gate_up_row_bytes),
                    .down_row_bytes    = std::int64_t(bank.down_row_bytes),
                };
                if (inkling2::CpuExperts::computes(cl, H, W_moe)) { any_cpu = true; }
                cpu_layers.push_back(cl);
            }
            ExpertDeliveryOptions dopts;
            dopts.pair_capacity   = std::uint32_t(max_pairs);
            dopts.top_k           = cfg.top_k_experts;
            dopts.cache_bytes     = options.expert_cache_bytes;
            dopts.keep_free_bytes = 384ULL << 20;
            dopts.banks           = 1;    // 1 whole-layer bank (also lent as 128 decode slots!)
            dopts.lend_banks      = true; // frees +919 MiB for persistent VRAM hot-expert cache
            dopts.disk            = options.expert_disk;
            dopts.elastic         = kv_grows;
            dopts.device_waits    = options.cuda_graphs;
            dopts.residents       = expert_residents(model.storage_stats().device_bytes(0), 0, ws_bytes);
            // The CPU/copy split's prices and the idle poll: NINFER_RAON_SPLIT="key=value,..."
            // (core/expert_split.h); "legacy" is the balanced split and 20 us poll as they were.
            const ExpertSplitPolicy split_policy =
                expert_split_policy_from_env("NINFER_RAON_SPLIT", cfg.top_k_experts);
            dopts.idle = split_policy.idle;
            std::fprintf(stderr, "raon1: expert split policy: %s\n",
                         describe_expert_split_policy(split_policy).c_str());
            if (any_cpu && (!options.expert_dma_share || *options.expert_dma_share < 1.0F)) {
                short_cfg = short_prompt_options_from_env();
                short_width = short_cfg.enabled ? std::min<int>(short_cfg.width, max_T) : 0;
                if (short_width <= 8) { short_width = 0; }
                cpu_experts = std::make_unique<inkling2::CpuExperts>(
                    std::move(cpu_layers), std::move(empty_scales), H, W_moe, K, cfg.situ_beta,
                    cfg.situ_linear_beta,
                    std::max(inkling2::CpuExperts::kMaxTokens, short_width));
                dopts.cpu.products           = cpu_experts.get();
                dopts.cpu.input_bytes        = cpu_experts->input_bytes();
                dopts.cpu.product_bytes      = cpu_experts->product_bytes();
                dopts.cpu.threads            = options.expert_cpu_threads;
                dopts.cpu.promote_misses     = options.expert_promote_misses;
                dopts.cpu.bg_fills_per_token = options.expert_bg_fills_per_token;
                dopts.cpu.pace_rounds        = options.expert_pace_rounds;
                if (!options.expert_cache_bytes &&
                    model.expert_residency() == ExpertResidency::Host && options.sequences == 1) {
                    // Auto mode's expert-cache policy. The AW1 / inkling2 block this replaces (cost-
                    // aware GreedyDual tier, CPU-miss promotion, rounds dripped between layers) is
                    // the NINFER_RAON_TIER=legacy preset: on this host it churned 12.5-14 swaps a
                    // pass for no hits (core/expert_tier.h, ExpertAutoPolicy). The default is the
                    // quiet policy; NINFER_RAON_TIER="key=value,..." overrides it for a sweep.
                    const ExpertAutoPolicy policy = expert_auto_policy_from_env("NINFER_RAON_TIER");
                    dopts.tier                    = policy.tier;
                    dopts.cpu.promote_misses      = policy.promote_misses;
                    dopts.cpu.bg_fills_per_token  = policy.bg_fills_per_token;
                    dopts.cpu.bg_fill_max_bytes   = policy.bg_fill_max_bytes;
                    dopts.cpu.pace_rounds         = policy.pace_rounds;
                    dopts.cpu.eot_only_rounds     = policy.eot_only;
                    dopts.cpu.eot_round_bytes     = policy.eot_round_bytes;
                    dopts.cpu.eot_gap_fraction    = double(policy.eot_gap_fraction);
                    dopts.cpu.round_queue_max     = policy.round_queue_max;
                    std::fprintf(stderr, "raon1: expert cache auto policy: %s\n",
                                 describe_expert_auto_policy(policy).c_str());
                }
                if (options.expert_dma_share) {
                    dopts.cpu.share   = 1.0 - double(*options.expert_dma_share);
                    dopts.cpu.balance = false;
                } else {
                    dopts.cpu.balance = true;
                }
                dopts.cpu.split = split_policy.split;
                d_cpu_input_buf = alloc_ws(std::max(cpu_experts->input_bytes(),
                                                    gguf::vector_activation_bytes(H, max_verify_w * options.sequences)));
            }
            delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                        std::move(del_layers), dopts);
            all_experts_pinned = !model.expert_banks().empty();
            for (const auto& bank : model.expert_banks()) {
                for (const auto& exp_blobs : bank.delivery.experts) {
                    if (exp_blobs.size() < 2 || exp_blobs[0].pinned == nullptr ||
                        exp_blobs[1].pinned == nullptr || exp_blobs[0].stored_bytes != 0 ||
                        exp_blobs[1].stored_bytes != 0 || exp_blobs[0].pal2_bytes != 0 ||
                        exp_blobs[1].pal2_bytes != 0) {
                        all_experts_pinned = false;
                        break;
                    }
                }
                if (!all_experts_pinned) { break; }
            }
            for (auto& pl : layers) {
                if (pl.moe_idx < 0) { continue; }
                const auto l        = std::size_t(pl.moe_idx);
                pl.exp_gu_aligned16 = delivery->alias_aligned(l, 0, 16) &&
                                      delivery->alias_aligned(l, 1, 16) &&
                                      delivery->alias_aligned(l, 2, 16);
                pl.exp_dn_aligned16 = delivery->alias_aligned(l, 3, 16);
            }
        }
    }

    ~Impl() {
        if (copy_stream) {
            (void)cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
        }
        if (d2h_stream) {
            (void)cudaStreamSynchronize(d2h_stream);
            cudaStreamDestroy(d2h_stream);
        }
        if (pf_stream) {
            (void)cudaStreamSynchronize(pf_stream);
            cudaStreamDestroy(pf_stream);
        }
        for (int i = 0; i < kExpRingSlots; ++i) {
            if (ev_ring_copied[i]) { cudaEventDestroy(ev_ring_copied[i]); }
            if (ev_ring_done[i]) { cudaEventDestroy(ev_ring_done[i]); }
        }
        for (int i = 0; i < kMaxMlaSliceEv; ++i) {
            if (ev_h2d_done[i]) { cudaEventDestroy(ev_h2d_done[i]); }
            if (ev_d2h_done[i]) { cudaEventDestroy(ev_d2h_done[i]); }
            if (ev_comp_done[i]) { cudaEventDestroy(ev_comp_done[i]); }
        }
    }

    int* overflow_dev() const { return static_cast<int*>(d_overflow_buf.p); }
    void reset_overflow() {
        check_cuda(cudaMemsetAsync(d_overflow_buf.p, 0, sizeof(int), stream), "reset overflow");
    }
    bool read_overflow() {
        auto* hp = static_cast<int*>(h_overflow_pin->data());
        check_cuda(cudaMemcpyAsync(hp, d_overflow_buf.p, sizeof(int), cudaMemcpyDeviceToHost,
                                   stream), "read overflow");
        check_cuda(ninfer::wait_for_stream(stream), "overflow sync");
        return *hp != 0;
    }

    // Projection using pre-quantized Q8_1 vector activation (avoids redundant quantizations!)
    void project_f32_q8(const LinearMatrix& m, const void* q8_act, int T, float* out) {
        const gguf::VectorOutput vout{.f32 = out, .column_stride = m.rows};
        gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, q8_act, T, vout, stream);
    }

    // Generic linear projection: out[T][m.rows] FP32 = x[T][m.k] BF16 @ W.T
    // On Turing sm_75 (T > 8), avoids slow cuBLAS BF16 software emulation (2.31 TFLOP/s):
    // - BF16 weights: FP16-TC when caller passes a shared `ovf_flag` (0 per-call syncs), else
    //   exact FP32-cast cublasSgemm (5.2 TFLOP/s, 0 syncs, exact FP32).
    // - Non-MMQ GGUF weights (rows % 128 != 0 or k % 512 != 0, e.g. shared_gate/up/down 1088,
    //   mla_q_a 576): FP16-TC (13.41 TFLOP/s) with overflow check.
    void project_f32(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out,
                     int* ovf_flag = nullptr, const void* x_q8 = nullptr) {
        auto sc = phase_arena->scope();
        if (m.is_bf16) {
            if (sm75_fp16_tc && T > 8 && ovf_flag != nullptr &&
                std::size_t(m.rows) * m.k + std::size_t(T) * m.k <=
                    std::size_t(5120) * 512 + std::size_t(max_T) * cfg.hidden_size + 4096) {
                auto* w16 = static_cast<__half*>(
                    phase_arena->alloc_bytes(std::size_t(m.rows) * m.k * 2).data);
                auto* x16 = static_cast<__half*>(
                    phase_arena->alloc_bytes(std::size_t(T) * m.k * 2).data);
                kernels::bf16_to_f16_checked(m.bf16, w16, std::int64_t(m.rows) * m.k, ovf_flag, stream);
                kernels::bf16_to_f16_checked(x, x16, std::int64_t(T) * m.k, ovf_flag, stream);
                kernels::gemm_f16_f32(m.rows, T, m.k, w16, x16, out, stream);
                return;
            }
            const std::size_t scratch_floats = std::size_t(m.rows) * m.k + std::size_t(T) * m.k;
            float* scratch = nullptr;
            if (T > 8 && scratch_floats <= std::size_t(576) * cfg.hidden_size + std::size_t(max_T) * cfg.hidden_size + 4096) {
                scratch = static_cast<float*>(phase_arena->alloc_bytes(scratch_floats * 4).data);
            }
            kernels::gemm_bf16_f32(m.rows, T, m.k, m.bf16, x, out, scratch, scratch_floats, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            // x_q8: the planar q8_1 of x already written by the fused hc kernel (same bytes as below).
            if (x_q8 != nullptr && !gguf::vector_activation_transposed(m.ggml, T)) {
                project_f32_q8(m, x_q8, T, out);
                return;
            }
            void* act = phase_arena->alloc_bytes(gguf::vector_activation_bytes(m.k, T)).data;
            gguf::quantize_vector_activation(x, m.k, T, nullptr, act, stream,
                                             gguf::vector_activation_transposed(m.ggml, T));
            project_f32_q8(m, act, T, out);
            return;
        }
        // On sm_75, non-MMQ GGUF weights (shared_gate/up/down 1088, mla_q_a 576) bypass
        // gguf::dequantized_product's 2.31 TFLOP/s BF16 emulation and run 13.41 TFLOP/s FP16-TC!
        if (sm75_fp16_tc && ((m.rows % 128 != 0) || (m.k % 512 != 0)) &&
            std::size_t(m.rows) * m.k <= std::size_t(2560) * 2560) {
            auto* w16 = static_cast<__half*>(
                phase_arena->alloc_bytes(std::size_t(m.rows) * m.k * 2).data);
            auto* x16 = static_cast<__half*>(
                phase_arena->alloc_bytes(std::size_t(T) * m.k * 2).data);
            gguf::dequantize_rows(m.ggml, m.w.qdata, m.row_bytes, m.k, nullptr, m.rows, w16, m.k,
                                  stream);
            if (ovf_flag == nullptr) { reset_overflow(); }
            int* flg = ovf_flag ? ovf_flag : overflow_dev();
            kernels::bf16_to_f16_checked(x, x16, std::int64_t(T) * m.k, flg, stream);
            kernels::gemm_f16_f32(m.rows, T, m.k, w16, x16, out, stream);
            if (ovf_flag != nullptr || !read_overflow()) { return; }
        }
        Tensor x_t(const_cast<__nv_bfloat16*>(x), DType::BF16, {m.k, T, 1, 1});
        Tensor out_t(out, DType::FP32, {m.rows, T, 1, 1});
        ops::linear(x_t, m.w, out_t, m.policy, *phase_arena, stream);
    }

    struct RdaFp16Weights {
        const __half* w_fa   = nullptr;
        const __half* w_fb   = nullptr;
        const __half* w_beta = nullptr;
        const __half* w_rda  = nullptr;
        int* ovf_flag        = nullptr;
        void* wy_ws          = nullptr;
        float* s_backup      = nullptr;
    };

    // Shared-activation RDA projection helper: quantizes cur_bf16 ONCE for Q/K/V/G on wide steps!
    void run_rda_attention_chunk(const PreparedLayer& pl, std::uint32_t seq, int T,
                                 const __nv_bfloat16* cur_bf16, float* sub_out, bool is_prefill,
                                 bool is_verify, int mid_ckpt_offset = -1,
                                 const RdaFp16Weights* rda_f16 = nullptr,
                                 const void* pre_q8 = nullptr) {
        const int H      = int(cfg.hidden_size);
        const int rda_d  = int(cfg.rda_dim());
        const int rda_h  = int(cfg.rda_num_heads);
        const int rda_hd = int(cfg.rda_head_dim);
        const int live_sl = seqs[seq].rda_live_slot;
        const int dst_sl  = is_verify ? (1 - live_sl) : live_sl;
        const bool wide   = T > 8;

        // The nodes this layer's side chain hangs from (before its own products): the stream's
        // dependencies at entry (empty off a capture).
        const ninfer::CaptureDependencies entry_deps =
            (rda_branch && !wide && ninfer::capturing(stream)) ? ninfer::capture_dependencies(stream)
                                                               : ninfer::CaptureDependencies{};

        auto sc        = phase_arena->scope();
        auto* raw_tmp  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* q_buf    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* k_buf    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* v_buf    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* g_buf    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* g2_buf   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* fb_buf   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* out_buf  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
        auto* fa_buf   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.rda_time_step_rank * 4).data);
        auto* fa_bf16  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.rda_time_step_rank * 2).data);
        auto* beta_raw = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_h * 4).data);
        auto* rda_raw  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_h * 4).data);
        auto* beta_buf = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_h * 4).data);
        auto* gated16  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 2).data);

        // Reuse single Q8_1 (narrow) OR single MMQ matrix activation (wide) across Q/K/V/G!
        void* cur_q8  = nullptr;
        void* cur_mat = nullptr;
        if (!wide && !pl.rda_q.is_bf16 && T <= gguf::vector_columns(pl.rda_q.ggml) &&
            !gguf::vector_activation_transposed(pl.rda_q.ggml, T)) {
            if (pre_q8 != nullptr) {
                cur_q8 = const_cast<void*>(pre_q8); // written by the fused hc_pre_norm kernel
            } else {
                cur_q8 = phase_arena->alloc_bytes(gguf::vector_activation_bytes(H, T)).data;
                gguf::quantize_vector_activation(cur_bf16, H, T, nullptr, cur_q8, stream, false);
            }
        } else if (wide && !pl.rda_q.is_bf16 && gguf::has_matrix_kernel(pl.rda_q.ggml) &&
                   (pl.rda_q.rows % 128 == 0) && (H % 512 == 0)) {
            cur_mat = phase_arena->alloc_bytes(gguf::matrix_activation_bytes(H, T)).data;
            gguf::quantize_matrix_activation(pl.rda_q.ggml, cur_bf16, H, T, nullptr, cur_mat, stream);
        }
        const auto proj_cur = [&](const LinearMatrix& m, float* dst) {
            if (cur_q8 != nullptr && !m.is_bf16 && m.ggml == pl.rda_q.ggml) {
                project_f32_q8(m, cur_q8, T, dst);
            } else if (cur_mat != nullptr && !m.is_bf16 && m.ggml == pl.rda_q.ggml &&
                       (m.rows % 128 == 0)) {
                gguf::matrix_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, H, cur_mat, T, dst,
                                     m.rows, d_gguf_fixup.p, stream, false);
            } else {
                project_f32(m, cur_bf16, T, dst);
            }
        };

        float* cq_live = rda_conv_ptr(seq, pl.rda_idx, 0);
        float* ck_live = rda_conv_ptr(seq, pl.rda_idx, 1);
        float* cv_live = rda_conv_ptr(seq, pl.rda_idx, 2);
        float* cq_out  = is_verify ? static_cast<float*>(d_rda_conv_tmp.p) : cq_live;
        float* ck_out  = is_verify ? (cq_out + 3 * rda_d) : ck_live;
        float* cv_out  = is_verify ? (ck_out + 3 * rda_d) : cv_live;
        float* raw_dst = is_verify
                             ? (static_cast<float*>(d_verify_raw_qkv.p) +
                                std::size_t(pl.rda_idx) * max_verify_w * 3 * rda_d)
                             : nullptr;

        const bool split_ckpt = (!is_verify && mid_ckpt_offset > 0 && mid_ckpt_offset <= T &&
                                 options.checkpoints);
        auto run_conv_maybe_ckpt = [&](const float* src, float* conv_live, const float* conv_w,
                                       float* dst_buf, float* conv_out, int qkv_idx) {
            if (!split_ckpt) {
                kernels::rda_conv_silu(src, conv_live, conv_w, T, rda_d, dst_buf, conv_out, stream);
                return;
            }
            const int n1 = mid_ckpt_offset;
            const int n2 = T - n1;
            kernels::rda_conv_silu(src, conv_live, conv_w, n1, rda_d, dst_buf, conv_live, stream);
            float* ckpt_c = static_cast<float*>(rda_conv_ckpt[seq].p) +
                            (std::size_t(pl.rda_idx) * 3 + std::size_t(qkv_idx)) * 3 * rda_d;
            check_cuda(cudaMemcpyAsync(ckpt_c, conv_live, std::size_t(3) * rda_d * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream),
                       "mid-span rda conv ckpt");
            if (n2 > 0) {
                kernels::rda_conv_silu(src + std::size_t(n1) * rda_d, conv_live, conv_w, n2, rda_d,
                                       dst_buf + std::size_t(n1) * rda_d, conv_live, stream);
            }
        };

        // Verify: the layer's q/k/v/g/beta are written straight into the slots the partial-accept replay
        // reads (the post-prep values the D2D copies below saved), so the five copies go.
        const bool direct_slots = rda_fuse && is_verify;
        if (direct_slots) {
            auto* qkvg = static_cast<float*>(d_verify_qkvg.p) +
                         std::size_t(pl.rda_idx) * max_verify_w * 4 * rda_d;
            q_buf    = qkvg + 0 * std::size_t(max_verify_w) * rda_d;
            k_buf    = qkvg + 1 * std::size_t(max_verify_w) * rda_d;
            v_buf    = qkvg + 2 * std::size_t(max_verify_w) * rda_d;
            g_buf    = qkvg + 3 * std::size_t(max_verify_w) * rda_d;
            beta_buf = static_cast<float*>(d_verify_beta.p) +
                       std::size_t(pl.rda_idx) * max_verify_w * rda_h;
        }

        // The f_a -> f_b / beta / rda chain reads only cur_bf16: it runs beside the products on a
        // GraphBranch (its scratch is allocated above, before the fork, and aliases nothing).
        const bool side_ok = rda_branch && !wide && pl.rda_f_a.is_bf16 && pl.rda_f_b.is_bf16 &&
                             pl.rda_beta.is_bf16 && pl.rda_rda.is_bf16;
        ninfer::GraphBranch side;
        const auto side_chain = [&]() {
            project_f32(pl.rda_f_a, cur_bf16, T, fa_buf);
            kernels::f32_to_bf16(fa_buf, fa_bf16, std::int64_t(T) * cfg.rda_time_step_rank, stream);
            project_f32(pl.rda_f_b, fa_bf16, T, fb_buf);
            project_f32(pl.rda_beta, cur_bf16, T, beta_raw);
            project_f32(pl.rda_rda, cur_bf16, T, rda_raw);
        };

        // q, k, v and g are products of one activation and one K: one launch, and one launch for the
        // three convolutions, when the matrices allow it.
        const auto same_shape = [&](const LinearMatrix& m) {
            return !m.is_bf16 && m.ggml == pl.rda_q.ggml && m.k == pl.rda_q.k &&
                   m.row_bytes == pl.rda_q.row_bytes;
        };
        const bool grouped = rda_fuse && cur_q8 != nullptr && !split_ckpt && same_shape(pl.rda_q) &&
                             same_shape(pl.rda_k) && same_shape(pl.rda_v) && same_shape(pl.rda_g);
        if (side_ok) { side.fork(stream, entry_deps, side_chain); }
        if (grouped) {
            const std::size_t slot = std::size_t(max_verify_w) * rda_d;
            float* raw_q = is_verify ? raw_dst + 0 * slot : raw_tmp;
            float* raw_k = is_verify ? raw_dst + 1 * slot
                                     : static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
            float* raw_v = is_verify ? raw_dst + 2 * slot
                                     : static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * rda_d * 4).data);
            const auto job = [&](const LinearMatrix& m, float* dst) {
                gguf::VectorJob j;
                j.weight     = m.w.qdata;
                j.rows       = m.rows;
                j.activation = cur_q8;
                j.out        = gguf::VectorOutput{.f32 = dst, .column_stride = m.rows};
                return j;
            };
            const std::array<gguf::VectorJob, 4> jobs = {job(pl.rda_q, raw_q), job(pl.rda_k, raw_k),
                                                         job(pl.rda_v, raw_v), job(pl.rda_g, g2_buf)};
            gguf::vector_products(pl.rda_q.ggml, pl.rda_q.row_bytes, pl.rda_q.k, jobs, T, stream);
            kernels::RdaConv3 conv3{};
            const float* raws[3]   = {raw_q, raw_k, raw_v};
            const float* states[3] = {cq_live, ck_live, cv_live};
            const float* ws[3]     = {pl.rda_conv_q, pl.rda_conv_k, pl.rda_conv_v};
            float* outs[3]         = {q_buf, k_buf, v_buf};
            float* state_out[3]    = {cq_out, ck_out, cv_out};
            for (int i = 0; i < 3; ++i) {
                conv3.x_in[i]      = raws[i];
                conv3.state_in[i]  = states[i];
                conv3.conv_w[i]    = ws[i];
                conv3.x_out[i]     = outs[i];
                conv3.state_out[i] = state_out[i];
            }
            kernels::rda_conv_silu3(conv3, T, rda_d, stream);
        } else {
            proj_cur(pl.rda_q, is_verify ? (raw_dst + 0 * std::size_t(max_verify_w) * rda_d) : raw_tmp);
            run_conv_maybe_ckpt(
                is_verify ? (raw_dst + 0 * std::size_t(max_verify_w) * rda_d) : raw_tmp,
                cq_live, pl.rda_conv_q, q_buf, cq_out, 0);
            proj_cur(pl.rda_k, is_verify ? (raw_dst + 1 * std::size_t(max_verify_w) * rda_d) : raw_tmp);
            run_conv_maybe_ckpt(
                is_verify ? (raw_dst + 1 * std::size_t(max_verify_w) * rda_d) : raw_tmp,
                ck_live, pl.rda_conv_k, k_buf, ck_out, 1);
            proj_cur(pl.rda_v, is_verify ? (raw_dst + 2 * std::size_t(max_verify_w) * rda_d) : raw_tmp);
            run_conv_maybe_ckpt(
                is_verify ? (raw_dst + 2 * std::size_t(max_verify_w) * rda_d) : raw_tmp,
                cv_live, pl.rda_conv_v, v_buf, cv_out, 2);
        }
        if (side_ok) {
            // already captured beside the products
        } else if (rda_f16 != nullptr && wide) {
            auto fsc   = phase_arena->scope();
            auto* x16  = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(T) * H * 2).data);
            auto* fa16 = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.rda_time_step_rank * 2).data);
            kernels::bf16_to_f16_checked(cur_bf16, x16, std::int64_t(T) * H, rda_f16->ovf_flag, stream);
            kernels::gemm_f16_f32(int(cfg.rda_time_step_rank), T, H, rda_f16->w_fa, x16, fa_buf, stream);
            kernels::f32_to_bf16(fa_buf, fa_bf16, std::int64_t(T) * cfg.rda_time_step_rank, stream);
            kernels::bf16_to_f16_checked(fa_bf16, fa16, std::int64_t(T) * cfg.rda_time_step_rank, rda_f16->ovf_flag, stream);
            kernels::gemm_f16_f32(rda_d, T, int(cfg.rda_time_step_rank), rda_f16->w_fb, fa16, fb_buf, stream);
            kernels::gemm_f16_f32(rda_h, T, H, rda_f16->w_beta, x16, beta_raw, stream);
            kernels::gemm_f16_f32(rda_h, T, H, rda_f16->w_rda, x16, rda_raw, stream);
        } else {
            side_chain();
        }
        if (!grouped) { proj_cur(pl.rda_g, g2_buf); }
        side.join(stream);
        kernels::rda_prep_gates_and_norm(q_buf, k_buf, v_buf, fb_buf, pl.rda_dt_bias,
                                         pl.rda_ssm_a, beta_raw, rda_raw, T, rda_h, rda_hd,
                                         cfg.rda_gate_lower_bound, g_buf, beta_buf, stream);

        if (is_verify && !direct_slots) {
            auto* qkvg = static_cast<float*>(d_verify_qkvg.p) +
                         std::size_t(pl.rda_idx) * max_verify_w * 4 * rda_d;
            check_cuda(cudaMemcpyAsync(qkvg + 0 * std::size_t(max_verify_w) * rda_d, q_buf,
                                       std::size_t(T) * rda_d * 4, cudaMemcpyDeviceToDevice,
                                       stream), "save verify q");
            check_cuda(cudaMemcpyAsync(qkvg + 1 * std::size_t(max_verify_w) * rda_d, k_buf,
                                       std::size_t(T) * rda_d * 4, cudaMemcpyDeviceToDevice,
                                       stream), "save verify k");
            check_cuda(cudaMemcpyAsync(qkvg + 2 * std::size_t(max_verify_w) * rda_d, v_buf,
                                       std::size_t(T) * rda_d * 4, cudaMemcpyDeviceToDevice,
                                       stream), "save verify v");
            check_cuda(cudaMemcpyAsync(qkvg + 3 * std::size_t(max_verify_w) * rda_d, g_buf,
                                       std::size_t(T) * rda_d * 4, cudaMemcpyDeviceToDevice,
                                       stream), "save verify g");
            auto* bdst = static_cast<float*>(d_verify_beta.p) +
                         std::size_t(pl.rda_idx) * max_verify_w * rda_h;
            check_cuda(cudaMemcpyAsync(bdst, beta_buf, std::size_t(T) * rda_h * 4,
                                       cudaMemcpyDeviceToDevice, stream), "save verify b");
        }

        float* s_live = rda_state_ptr(seq, live_sl, pl.rda_idx);
        float* s_dst  = rda_state_ptr(seq, dst_sl, pl.rda_idx);
        auto run_rec  = [&](const float* qq, const float* kk, const float* vv, const float* gg,
                           const float* bb, const float* s_in, float* oo, float* s_out, int n) {
            if (!is_verify && sm75_fp16_tc && rda_f16 != nullptr && rda_f16->wy_ws != nullptr &&
                n >= 32) {
                kernels::rda_recurrence_chunk16_tc_sm75(
                    qq, kk, vv, gg, bb, s_in, oo, s_out, n, rda_h, rda_f16->wy_ws,
                    rda_f16->s_backup, static_cast<int*>(d_rda_ovf_buf.p), stream);
            } else {
                kernels::rda_recurrence(qq, kk, vv, gg, bb, s_in, oo, s_out, n, rda_h, stream);
            }
        };
        if (!split_ckpt) {
            run_rec(q_buf, k_buf, v_buf, g_buf, beta_buf, s_live, out_buf, s_dst, T);
        } else {
            const int n1 = mid_ckpt_offset;
            const int n2 = T - n1;
            run_rec(q_buf, k_buf, v_buf, g_buf, beta_buf, s_live, out_buf, s_live, n1);
            float* ckpt_s = static_cast<float*>(rda_s_ckpt[seq].p) +
                            std::size_t(pl.rda_idx) * rda_s_elems;
            check_cuda(cudaMemcpyAsync(ckpt_s, s_live, rda_s_elems * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream),
                       "mid-span rda state ckpt");
            if (n2 > 0) {
                run_rec(q_buf + std::size_t(n1) * rda_d, k_buf + std::size_t(n1) * rda_d,
                        v_buf + std::size_t(n1) * rda_d, g_buf + std::size_t(n1) * rda_d,
                        beta_buf + std::size_t(n1) * rda_h, s_live,
                        out_buf + std::size_t(n1) * rda_d, s_live, n2);
            }
        }
        kernels::rda_norm_gate(out_buf, pl.rda_o_norm, g2_buf, T, rda_h, rda_hd,
                               cfg.rms_norm_eps, gated16, stream);
        project_f32(pl.rda_output, gated16, T, sub_out);
    }

    const __nv_bfloat16* head_weights_bf16(const LinearMatrix& m, void* deq_buf) {
        if (m.is_bf16) { return m.bf16; }
        gguf::dequantize_rows(m.ggml, m.w.qdata, m.row_bytes, m.k, nullptr, m.rows,
                              static_cast<__nv_bfloat16*>(deq_buf), m.k, stream);
        return static_cast<const __nv_bfloat16*>(deq_buf);
    }

    void run_experts_gpu(const PreparedLayer& pl, const void* const* tables,
                         const std::int32_t* ids, const float* weights, const __nv_bfloat16* x_bf16,
                         const void* prequant_act, int T, bool is_wide,
                         unsigned long long* fixed_sums, const ExpertDelivery::Call* split) {
        const int H     = int(cfg.hidden_size);
        const int E     = int(cfg.num_experts);
        const int K     = int(cfg.top_k_experts);
        const int W_moe = int(cfg.moe_intermediate);
        const int pairs = T * K;
        const int max_a = std::min(pairs, E);

        gguf::MoeTable t_gu{tables + 2 * E, pl.exp_gu_rb, 2 * W_moe, H, pl.exp_gu_aligned16, false};
        gguf::MoeTable t_dn{tables + 3 * E, pl.exp_dn_rb, H, W_moe, pl.exp_dn_aligned16, false};

        const bool use_mat_gu =
            is_wide && gguf::moe_matrix_supported(pl.exp_gu_ggml, 2 * W_moe, H, true, false);
        const bool use_mat_dn =
            is_wide && gguf::moe_matrix_supported(pl.exp_dn_ggml, H, W_moe, true, false);

        auto sc = phase_arena->scope();
        void* d_moe_route = phase_arena->alloc_bytes(gguf::moe_routing_bytes(E, pairs)).data;
        const std::size_t act_need = std::max({
            use_mat_gu ? gguf::moe_matrix_activation_bytes(H, pairs)
                       : gguf::vector_activation_bytes(H, T),
            use_mat_dn ? gguf::moe_matrix_activation_bytes(W_moe, pairs)
                       : gguf::vector_activation_bytes(W_moe, pairs),
        });
        void* d_moe_act = phase_arena->alloc_bytes(act_need).data;
        auto* d_moe_gu  = static_cast<float*>(
            phase_arena->alloc_bytes(std::size_t(pairs) * 2 * W_moe * 4).data);
        float* d_moe_dn = use_mat_dn ? static_cast<float*>(
                                           phase_arena->alloc_bytes(std::size_t(pairs) * H * 4).data)
                                     : nullptr;

        // Narrow vector path: quantize x_bf16 at most ONCE (or reuse prequant_act from CPU input)!
        const void* gu_act = prequant_act;
        if (!use_mat_gu && gu_act == nullptr) {
            gguf::quantize_vector_activation(x_bf16, H, T, nullptr, d_moe_act, stream,
                                             gguf::vector_activation_transposed(pl.exp_gu_ggml, T));
            gu_act = d_moe_act;
        }
        // In narrow path when reusing d_moe_act for act2, allocate separate act2 if gu_act == d_moe_act.
        void* dn_act = (!use_mat_dn && gu_act == d_moe_act)
                           ? phase_arena->alloc_bytes(gguf::vector_activation_bytes(W_moe, pairs)).data
                           : d_moe_act;

        // moe_weighted_rows overwrites its destination buffer (unlike moe_vector_product's atomicAdd),
        // so when splitting cached + missing experts in wide matrix mode we write missing into
        // fixed_tmp and merge with associative 2^-32 fixed-point addition (gguf::add_fixed_parts).
        unsigned long long* fixed_tmp =
            (split && use_mat_dn)
                ? static_cast<unsigned long long*>(
                      phase_arena->alloc_bytes(std::size_t(T) * H * 8).data)
                : nullptr;

        // WP4 reorder (narrow vector path): zeroing the gate-up buffer of the missing pass does not depend on
        // the host's answer, so it runs before the wait (the GPU is idle then) in a buffer of its own
        // instead of after it. (The missing route sort cannot move: the service rewrites the missing id
        // list, dropping the experts the CPU took, before it publishes `prepared`.)
        const bool pre_zero_missing = split != nullptr && !use_mat_gu && !use_mat_dn && !is_wide &&
                                      kernels::wp4_enabled(kernels::kWp4Reorder);
        float* d_moe_gu2 = pre_zero_missing ? static_cast<float*>(phase_arena->alloc_bytes(
                                                  std::size_t(pairs) * 2 * W_moe * 4).data)
                                            : nullptr;
        const auto project = [&](const std::int32_t* active_ids, unsigned long long* dst_fixed,
                                 float* gu_buf = nullptr, bool gu_zeroed = false) {
            const auto routing = gguf::moe_sort_routes(active_ids, pairs, E, d_moe_route, stream);
            if (gu_buf == nullptr) { gu_buf = d_moe_gu; }
            if (use_mat_gu) {
                const auto plan = gguf::moe_matrix_activation(pl.exp_gu_ggml, H, false);
                gguf::quantize_moe_matrix_activation(plan, x_bf16, routing, pairs, K, d_moe_act,
                                                     stream);
                gguf::moe_matrix_product(pl.exp_gu_ggml, t_gu, routing, max_a, pairs, true,
                                         d_moe_act, d_moe_gu, stream);
            } else {
                if (!gu_zeroed) {
                    check_cuda(cudaMemsetAsync(gu_buf, 0, std::size_t(pairs) * 2 * W_moe * 4, stream),
                               "zero moe_gu");
                }
                gguf::MoeOutput mo;
                mo.f32          = gu_buf;
                const int chunk = T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8));
                gguf::moe_vector_product(pl.exp_gu_ggml, t_gu, routing, max_a, K, K, gu_act, T, mo,
                                         chunk, stream);
            }

            if (use_mat_dn) {
                const auto plan = gguf::moe_matrix_activation(pl.exp_dn_ggml, W_moe, false);
                kernels::situ_matrix(d_moe_gu, pairs, W_moe, cfg.situ_beta, cfg.situ_linear_beta,
                                     plan, routing, d_moe_act, stream);
                gguf::moe_matrix_product(pl.exp_dn_ggml, t_dn, routing, max_a, pairs, true,
                                         d_moe_act, d_moe_dn, stream);
                gguf::moe_weighted_rows(d_moe_dn, active_ids, weights, T, K, H, dst_fixed, stream);
            } else {
                // Fused float4 warp-shuffle SiTU -> BF16 round -> Q8_1 (zero BF16 intermediate!).
                kernels::situ_q8(gu_buf, pairs, W_moe, cfg.situ_beta, cfg.situ_linear_beta,
                                 dn_act, stream);
                gguf::MoeOutput mo;
                mo.weighted     = dst_fixed;
                mo.weights      = weights;
                const int chunk = T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8));
                gguf::moe_vector_product(pl.exp_dn_ggml, t_dn, routing, max_a, 1, K, dn_act, pairs,
                                         mo, chunk, stream);
            }
        };

        if (split) {
            project(split->cached_ids, fixed_sums);
            if (pre_zero_missing) {
                check_cuda(cudaMemsetAsync(d_moe_gu2, 0, std::size_t(pairs) * 2 * W_moe * 4, stream),
                           "zero moe_gu (missing)");
            }
            delivery->await(stream);
            if (use_mat_dn) {
                project(split->missing_ids, fixed_tmp);
                const unsigned long long* part = fixed_tmp;
                gguf::add_fixed_parts(fixed_sums, &part, 1, std::int64_t(T) * H, stream);
            } else if (pre_zero_missing) {
                project(split->missing_ids, fixed_sums, d_moe_gu2, true);
            } else {
                project(split->missing_ids, fixed_sums);
            }
        } else {
            project(ids, fixed_sums);
        }
    }

    // Replays the graph of `key`, capturing it on its second use (the first runs `body` eagerly to
    // warm the kernels and the expert cache); a key whose capture fails steps eagerly for good, and
    // says so once. The host timers split the launches (StepHostTimings).
    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body, bool step = true) {
        const auto eager = [&] {
            const auto t0 = SteadyClock::now();
            body();
            if (step) {
                stat_eager_launch_ns.fetch_add(ns_between(t0, SteadyClock::now()),
                                               std::memory_order_relaxed);
                stat_eager_launch_calls.fetch_add(1, std::memory_order_relaxed);
            } else {
                stat_commit_eager.fetch_add(1, std::memory_order_relaxed);
            }
        };
        if (!options.cuda_graphs) {
            eager();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (entry.failed) {
            eager();
            return;
        }
        if (!entry.warmed) {
            check_cuda(ninfer::wait_for_stream(stream), "graph warm sync");
            eager();
            entry.warmed = true;
            return;
        }
        if (!entry.executable.ready()) {
            const auto t0   = SteadyClock::now();
            auto try_build = [&]() {
                entry.definition.capture(stream, [&] { body(); });
                entry.executable.instantiate(entry.definition);
            };
            try {
                try_build();
            } catch (const std::exception&) {
                (void)cudaGetLastError();
                entry.executable.reset();
                entry.definition.reset();
                bool ok = false;
                if (delivery && delivery->shrink_cache(64ULL << 20)) {
                    try {
                        try_build();
                        ok = true;
                    } catch (const std::exception&) {
                        (void)cudaGetLastError();
                        entry.executable.reset();
                        entry.definition.reset();
                    }
                }
                if (!ok) {
                    entry.failed = true;
                    stat_graphs_failed.fetch_add(1, std::memory_order_relaxed);
                    std::fprintf(stderr,
                                 "raon1: CUDA graph key %#x could not be captured; its step "
                                 "launches kernel by kernel from now on\n",
                                 key);
                    eager();
                    return;
                }
            }
            stat_graph_captures.fetch_add(1, std::memory_order_relaxed);
            stat_graph_capture_ns.fetch_add(ns_between(t0, SteadyClock::now()),
                                            std::memory_order_relaxed);
        }
        const auto t0 = SteadyClock::now();
        entry.executable.launch(stream);
        if (step) {
            stat_graph_launch_ns.fetch_add(ns_between(t0, SteadyClock::now()),
                                           std::memory_order_relaxed);
            stat_graph_launch_calls.fetch_add(1, std::memory_order_relaxed);
        } else {
            stat_commit_replays.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool run_layer_step(std::uint32_t seq, std::uint32_t il, int T, int logit_rows,
                        bool is_prefill, bool is_verify, int splits_override, bool store_tap,
                        int base_pos_hint = -1, bool defer_post = false) {
        const int H        = int(cfg.hidden_size);
        const int n_h      = int(cfg.num_attention_heads);
        const int q_lora   = int(cfg.q_lora_rank);
        const int kv_lora  = int(cfg.kv_lora_rank);
        const int qk_n     = int(cfg.qk_nope_head_dim);
        const int qk_e     = int(cfg.qk_extra_head_dim);
        const int v_dim    = int(cfg.v_head_dim);
        const int E        = int(cfg.num_experts);
        const int K        = int(cfg.top_k_experts);
        const auto* d_pos  = static_cast<const std::int32_t*>(d_positions.p);
        auto* h_ptr        = static_cast<float*>(d_h.p);
        const bool offload = delivery != nullptr;
        const bool wide    = T > 8;
        // WP9: a wide call of a prompt-sized forward() keeps the matrix attention path but runs its
        // routed experts on the decode vector kernels, with the CPU's operands (short_prompt.h).
        const bool moe_hybrid = wide && short_call && short_width != 0 && T <= short_width &&
                                cpu_experts != nullptr && delivery != nullptr;
        const auto& pl     = layers[il];
        // WP4: fused hc_post / MoE tail / multi-CTA hc_pre_norm (+ q8_1) for decode and verify widths.
        const bool hc_fused = !wide && kernels::hc_fused_supported(T, H);
        // The layer-boundary hc_post rides in the next layer's first fused kernel unless something reads h
        // in between (the DFlash2 taps) or this is the last layer.
        const bool can_defer =
            hc_fused && defer_post && kernels::wp4_enabled(kernels::kWp4Defer) &&
            il + 1 < cfg.num_hidden_layers && !(store_tap && spine && spine_tap_after[il] >= 0);
        const bool reorder = kernels::wp4_enabled(kernels::kWp4Reorder);
        kernels::HcPostInputs layer_out; // this layer's sub-block output: given (dense) or the MoE tail


            // A call that does not defer (a prompt-span chunk, the span's last-layer tail) never continues a
            // deferred chain: a step that threw earlier must not leave its layer's tail for it (WP4 review).
            if (!defer_post) { pending_hc.valid = false; }

            // 2a. Attention mHC pre + input_norm (with the previous layer's deferred hc_post / MoE tail
            //     and the q8_1 activation of its output when fused)
            const void* attn_q8 = nullptr;
            if (hc_fused) {
                kernels::hc_pre_norm_fused(pending_hc.valid ? &pending_hc.in : nullptr, h_ptr,
                                           pl.hc_attn_fn, pl.hc_attn_scale, pl.hc_attn_base,
                                           pl.input_norm, T, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                           cfg.mhc_magnitude, static_cast<float*>(d_hc_post.p),
                                           static_cast<float*>(d_hc_comb.p),
                                           static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                           static_cast<float*>(d_norm_f32.p), d_attn_q8.p, hc_work(),
                                           stream);
                attn_q8 = d_attn_q8.p;
            } else {
                if (pending_hc.valid) { throw std::logic_error("raon1: pending hc_post without fused hc kernels"); }
                kernels::hc_pre_norm(h_ptr, pl.hc_attn_fn, pl.hc_attn_scale, pl.hc_attn_base,
                                     pl.input_norm, T, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                     cfg.mhc_magnitude, static_cast<float*>(d_hc_post.p),
                                     static_cast<float*>(d_hc_comb.p),
                                     static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                     static_cast<float*>(d_norm_f32.p), stream);
            }
            pending_hc.valid = false;
            const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
            const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);

            // KRAFTON Layer-24 prefill fast path: only write MLA KV when no logits & no tap needed
            if (il == cfg.num_hidden_layers - 1 && pl.is_mla && logit_rows == 0 &&
                (!spine || spine_tap_after[il] < 0)) {
                auto sc    = phase_arena->scope();
                auto* kva  = static_cast<float*>(
                    phase_arena->alloc_bytes(std::size_t(T) * (kv_lora + qk_e) * 4).data);
                project_f32(pl.mla_kv_a_mqa, cur_bf16, T, kva, nullptr, attn_q8);
                kernels::kv_norm_append_bf16(kva, pl.mla_kv_a_norm, T, kv_lora, qk_e,
                                             cfg.mla_latent_norm_eps, d_pos, nullptr, int(seq),
                                             mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride, stream);
                return false;
            }

            // 2b. Attention: RDA (18 layers) or NoPE Gated MLA (7 layers)
            if (!pl.is_mla) {
                run_rda_attention_chunk(pl, seq, T, cur_bf16, static_cast<float*>(d_sub_out.p),
                                        is_prefill, is_verify, -1, nullptr, attn_q8);
            } else {
                // NoPE Gated MLA
                auto sc        = phase_arena->scope();
                auto* m_qa     = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * q_lora * 4).data);
                auto* m_qa16   = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * q_lora * 2).data);
                auto* m_qb     = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * (qk_n + qk_e) * 4).data);
                auto* m_kva    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * (kv_lora + qk_e) * 4).data);
                auto* m_gate   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * v_dim * 4).data);
                auto* m_g16    = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * v_dim * 2).data);

                // Decode and verify (T <= 8): the KV append chain (kv_a -> norm + append) reads only
                // cur_bf16 and the gate product only the quantized cur_bf16, so they run on
                // GraphBranches beside the q chain and the attention, and join before the kernels
                // that read their results. q_a and the gate share one quantization of cur_bf16.
                const bool kv_side  = mla_branch && !wide && pl.mla_kv_a_mqa.is_bf16;
                const bool gate_side = mla_branch && !wide && !pl.mla_q_a.is_bf16 &&
                                       !pl.mla_gate.is_bf16 && pl.mla_q_a.ggml == pl.mla_gate.ggml &&
                                       pl.mla_q_a.k == H && pl.mla_gate.k == H &&
                                       T <= gguf::vector_columns(pl.mla_q_a.ggml) &&
                                       !gguf::vector_activation_transposed(pl.mla_q_a.ggml, T);
                ninfer::GraphBranch kv_branch, gate_branch;
                const auto append_kv = [&]() {
                    project_f32(pl.mla_kv_a_mqa, cur_bf16, T, m_kva, nullptr, attn_q8);
                    kernels::kv_norm_append_bf16(m_kva, pl.mla_kv_a_norm, T, kv_lora, qk_e,
                                                 cfg.mla_latent_norm_eps, d_pos, nullptr, int(seq),
                                                 mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride, stream);
                };
                // WP4: when the fused hc kernel already wrote the planar Q8_1 of cur_bf16 (attn_q8), q_a and
                // the gate product read it; otherwise the gate side quantizes cur_bf16 once for both.
                void* mla_q8_buf = (gate_side && attn_q8 == nullptr)
                                       ? phase_arena->alloc_bytes(gguf::vector_activation_bytes(H, T)).data
                                       : nullptr;
                const void* mla_q8 = attn_q8 != nullptr ? attn_q8 : static_cast<const void*>(mla_q8_buf);
                if (kv_side) { kv_branch.fork(stream, ninfer::capture_dependencies(stream), append_kv); }
                if (gate_side) {
                    if (mla_q8_buf != nullptr) {
                        gguf::quantize_vector_activation(cur_bf16, H, T, nullptr, mla_q8_buf, stream, false);
                    }
                    gate_branch.fork(stream, ninfer::capture_dependencies(stream),
                                     [&]() { project_f32_q8(pl.mla_gate, mla_q8, T, m_gate); });
                    project_f32_q8(pl.mla_q_a, mla_q8, T, m_qa);
                } else {
                    project_f32(pl.mla_q_a, cur_bf16, T, m_qa, nullptr, attn_q8);
                }
                kernels::rms_rows(m_qa, q_lora, q_lora, T, pl.mla_q_a_norm, cfg.mla_latent_norm_eps,
                                  m_qa16, nullptr, stream);
                project_f32(pl.mla_q_b, m_qa16, T, m_qb);
                if (!kv_side) { append_kv(); }

                bool ran_unabs = false;
                if (is_prefill && sm75_fp16_tc && T >= 64 && base_pos_hint >= 0 &&
                    pl.mla_k_b.is_bf16 && pl.mla_v_b.is_bf16 && n_h == 40 && kv_lora == 512 &&
                    qk_n == 128 && qk_e == 64 && v_dim == 128) {
                    auto usc       = phase_arena->scope();
                    constexpr int kSkv = 512;
                    const int tot_kv   = base_pos_hint + T;
                    auto* qn16  = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(n_h) * T * 128 * 2).data);
                    auto* qe16  = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(n_h) * T * 64 * 2).data);
                    auto* o_hm  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(n_h) * T * 128 * 4).data);
                    auto* m_buf = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(n_h) * T * 4).data);
                    auto* l_buf = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(n_h) * T * 4).data);
                    auto* wkb16 = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(n_h) * 512 * 128 * 2).data);
                    auto* wvb16 = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(n_h) * 128 * 512 * 2).data);
                    auto* ckv16 = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(kSkv) * 512 * 2).data);
                    auto* kex16 = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(kSkv) * 64 * 2).data);
                    auto* kn16  = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(n_h) * kSkv * 128 * 2).data);
                    auto* vm16  = static_cast<__half*>(phase_arena->alloc_bytes(std::size_t(n_h) * kSkv * 128 * 2).data);

                    reset_overflow();
                    int* ovf = overflow_dev();
                    kernels::scatter_q_head_major_f16(m_qb, 0, T, T, n_h, 128, 64, qn16, qe16,
                                                      ovf, stream);
                    kernels::bf16_to_f16_checked(pl.mla_k_b.bf16, wkb16,
                                                 std::int64_t(n_h) * 512 * 128, ovf, stream);
                    kernels::bf16_to_f16_checked(pl.mla_v_b.bf16, wvb16,
                                                 std::int64_t(n_h) * 128 * 512, ovf, stream);
                    const __nv_bfloat16* kv_seq_ptr =
                        mla_kv[pl.mla_idx].ptr + std::int64_t(seq) * mla_kv_seq_stride;
                    const float scale = 1.0F / std::sqrt(float(cfg.qk_head_dim()));
                    for (int kv_b = 0; kv_b < tot_kv; kv_b += kSkv) {
                        const int cur_kv = std::min(kSkv, tot_kv - kv_b);
                        kernels::extract_mla_kv_f16(kv_seq_ptr, kv_b, cur_kv, 512, 64, ckv16,
                                                    kex16, ovf, stream);
                        kernels::mla_expand_kv_f16(n_h, cur_kv, 512, 128, wkb16, wvb16, ckv16,
                                                   kn16, vm16, stream);
                        kernels::check_f16_finite(kn16, std::int64_t(n_h) * cur_kv * 128, ovf,
                                                  stream);
                        kernels::check_f16_finite(vm16, std::int64_t(n_h) * cur_kv * 128, ovf,
                                                  stream);
                        kernels::mla_unabs_prefill_sm75(
                            {qn16, qe16, kn16, kex16, vm16, o_hm, m_buf, l_buf, n_h, T, cur_kv,
                             base_pos_hint, kv_b, scale, kv_b == 0, kv_b + cur_kv >= tot_kv},
                            stream);
                    }
                    if (!read_overflow()) {
                        project_f32(pl.mla_gate, cur_bf16, T, m_gate, nullptr, attn_q8);
                        kernels::mla_gate_mul_head_major(o_hm, 0, T, T, n_h, v_dim, m_gate,
                                                         m_g16, stream);
                        project_f32(pl.mla_output, m_g16, T, static_cast<float*>(d_sub_out.p));
                        ran_unabs = true;
                    }
                }

                if (!ran_unabs) {
                    auto asc       = phase_arena->scope();
                    auto* m_qnope  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * qk_n * 2).data);
                    auto* m_qextra = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * qk_e * 2).data);
                    auto* m_qabs   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * kv_lora * 4).data);
                    auto* m_qpack  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * (kv_lora + qk_e) * 2).data);
                    auto* m_lat    = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * kv_lora * 2).data);
                    auto* m_v      = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * v_dim * 4).data);
                    const int splits = splits_override;
                    float* m_partial =
                        splits > 1
                            ? static_cast<float*>(phase_arena->alloc_bytes(
                                  kernels::mla_attention_workspace_floats(T, n_h, kv_lora, splits) * 4).data)
                            : nullptr;
                    void* deq_buf = (!pl.mla_k_b.is_bf16 || !pl.mla_v_b.is_bf16)
                                        ? phase_arena->alloc_bytes(std::size_t(n_h) * kv_lora * qk_n * 2).data
                                        : nullptr;
                    kernels::split_q_nope_extra(m_qb, T, n_h, qk_n, qk_e, m_qnope, m_qextra, stream);
                    const __nv_bfloat16* kb_bf16 = head_weights_bf16(pl.mla_k_b, deq_buf);
                    kernels::batched_head_gemm_bf16_f32(T, n_h, kv_lora, qk_n, m_qnope, kb_bf16, m_qabs,
                                                        stream);
                    kernels::pack_q_absorbed_bf16(m_qabs, m_qextra, T, n_h, kv_lora, qk_e, m_qpack,
                                                  stream);
                    kv_branch.join(stream);
                    kernels::mla_attention_bf16(
                        {m_qpack, T, n_h, kv_lora, qk_e, d_pos, nullptr, int(seq),
                         mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride,
                         1.0F / std::sqrt(float(cfg.qk_head_dim())), splits, m_partial, m_lat},
                        stream);
                    const __nv_bfloat16* vb_bf16 = head_weights_bf16(pl.mla_v_b, deq_buf);
                    kernels::batched_head_gemm_bf16_f32(T, n_h, v_dim, kv_lora, m_lat, vb_bf16, m_v,
                                                        stream);
                    if (gate_side) {
                        gate_branch.join(stream);
                    } else {
                        project_f32(pl.mla_gate, cur_bf16, T, m_gate, nullptr, attn_q8);
                    }
                    kernels::mla_gate_mul(m_v, m_gate, T, n_h * v_dim, m_g16, stream);
                    project_f32(pl.mla_output, m_g16, T, static_cast<float*>(d_sub_out.p));
                }
            }

            // 2c/2d. Attention mHC post update + FFN mHC pre + ffn_norm. Fused: one kernel that also writes
            //        the q8_1 activation the MoE (CPU experts, shared experts, GPU experts) reads.
            void* ffn_q8 = nullptr;
            if (hc_fused) {
                if (!pl.is_dense && T <= gguf::vector_columns(pl.exp_gu_ggml) &&
                    !gguf::vector_activation_transposed(pl.exp_gu_ggml, T)) {
                    ffn_q8 = d_cpu_input_buf.p ? d_cpu_input_buf.p : d_ffn_q8.p;
                }
                kernels::HcPostInputs attn_out;
                attn_out.sub_out = static_cast<const float*>(d_sub_out.p);
                kernels::hc_pre_norm_fused(&attn_out, h_ptr, pl.hc_ffn_fn, pl.hc_ffn_scale,
                                           pl.hc_ffn_base, pl.ffn_norm, T, H, cfg.mhc_eps,
                                           cfg.rms_norm_eps, cfg.mhc_magnitude,
                                           static_cast<float*>(d_hc_post.p),
                                           static_cast<float*>(d_hc_comb.p),
                                           static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                           static_cast<float*>(d_norm_f32.p), ffn_q8, hc_work(),
                                           stream);
            } else {
                // 2c. Attention mHC post update
                kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                         static_cast<const float*>(d_hc_post.p),
                                         static_cast<const float*>(d_hc_comb.p), T, H, stream);

                // 2d. FFN mHC pre + ffn_norm
                kernels::hc_pre_norm(h_ptr, pl.hc_ffn_fn, pl.hc_ffn_scale, pl.hc_ffn_base,
                                     pl.ffn_norm, T, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                     cfg.mhc_magnitude, static_cast<float*>(d_hc_post.p),
                                     static_cast<float*>(d_hc_comb.p),
                                     static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                     static_cast<float*>(d_norm_f32.p), stream);
            }

            // 2e. Dense SiTU MLP (layer 0) or MoE + Shared + Effort Steering (layers 1..24)
            if (pl.is_dense) {
                auto sc       = phase_arena->scope();
                auto* m_gate  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.intermediate_size * 4).data);
                auto* m_up    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.intermediate_size * 4).data);
                auto* m_mid16 = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.intermediate_size * 2).data);
                project_f32(pl.mlp_gate, cur_bf16, T, m_gate);
                project_f32(pl.mlp_up, cur_bf16, T, m_up);
                kernels::situ_dense(m_gate, m_up, T, int(cfg.intermediate_size), cfg.situ_beta,
                                    cfg.situ_linear_beta, m_mid16, stream);
                project_f32(pl.mlp_down, m_mid16, T, static_cast<float*>(d_sub_out.p));
                layer_out.sub_out = static_cast<const float*>(d_sub_out.p);
            } else {
                auto sc       = phase_arena->scope();
                const int pairs = T * K;
                auto* r_lg    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * E * 4).data);
                auto* e_ids   = static_cast<std::int32_t*>(phase_arena->alloc_bytes(std::size_t(pairs) * 4).data);
                auto* e_wt    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(pairs) * 4).data);
                auto* fixed_s = static_cast<unsigned long long*>(phase_arena->alloc_bytes(std::size_t(T) * H * 8).data);
                auto* sh_gate = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.shared_intermediate() * 4).data);
                auto* sh_up   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.shared_intermediate() * 4).data);
                auto* sh_mid  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * cfg.shared_intermediate() * 2).data);
                auto* sh_out  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * H * 4).data);

                ExpertRouteBias held_bias{};
                if (offload && options.expert_route_bias != 0.0F &&
                    (!is_prefill || options.expert_route_bias_prompts)) {
                    held_bias = delivery->route_bias(std::size_t(pl.moe_idx),
                                                     options.expert_route_bias);
                }
                if (kernels::router_gemv_route_supported(E, T, H, K)) {
                    // router GEMV + route selection in one launch (the same arithmetic as the two below)
                    kernels::router_gemv_route(E, T, H, pl.router, cur_f32, r_lg, pl.router_bias, K,
                                               cfg.routed_scaling_factor, e_ids, e_wt,
                                               static_cast<unsigned int*>(d_hc_counters.p) +
                                                   kernels::kHcFusedMaxTokens,
                                               stream, held_bias);
                } else {
                    kernels::gemm_f32(E, T, H, pl.router, cur_f32, r_lg, stream);
                    kernels::route_sigmoid_bias(r_lg, pl.router_bias, T, E, K,
                                                cfg.routed_scaling_factor, e_ids, e_wt, stream,
                                                held_bias);
                }
                // The zeroing of the fixed-point sums is only needed before the expert kernels, so with
                // WP4 reorder it moves behind the publish (off the pre-publish critical path).
                const auto zero_fixed = [&]() {
                    check_cuda(cudaMemsetAsync(fixed_s, 0, std::size_t(T) * H * 8, stream),
                               "zero moe_fixed");
                };
                if (!reorder) { zero_fixed(); }

                // Quantize cur_bf16 ONCE into fixed d_cpu_input_buf for narrow steps:
                // shared by CPU workers, shared_gate, shared_up, cached_ids, and missing_ids!
                // (With the fused hc kernel the q8_1 is already in place: ffn_q8.)
                void* prequant_act = nullptr;
                const bool use_cpu_q8 =
                    ((!wide && T <= gguf::vector_columns(pl.exp_gu_ggml)) || moe_hybrid) &&
                    !gguf::vector_activation_transposed(pl.exp_gu_ggml, T);
                if (use_cpu_q8 && ffn_q8 != nullptr) {
                    prequant_act = ffn_q8;
                } else if (use_cpu_q8) {
                    void* dst_q8 = d_cpu_input_buf.p
                                       ? d_cpu_input_buf.p
                                       : phase_arena->alloc_bytes(gguf::vector_activation_bytes(H, T)).data;
                    gguf::quantize_vector_activation(cur_bf16, H, T, nullptr, dst_q8, stream, false);
                    prequant_act = dst_q8;
                }

                // The shared experts' dense products take the shared q8_1 only where the vector kernel
                // takes the columns; a wide hybrid call keeps their wide path.
                const void* shared_q8 = T <= gguf::vector_columns(pl.exp_gu_ggml) ? prequant_act : nullptr;
                const auto run_shared = [&]() {
                    if (shared_q8 != nullptr && !pl.shared_gate.is_bf16 &&
                        pl.shared_gate.ggml == pl.exp_gu_ggml) {
                        project_f32_q8(pl.shared_gate, shared_q8, T, sh_gate);
                    } else {
                        project_f32(pl.shared_gate, cur_bf16, T, sh_gate);
                    }
                    if (shared_q8 != nullptr && !pl.shared_up.is_bf16 &&
                        pl.shared_up.ggml == pl.exp_gu_ggml) {
                        project_f32_q8(pl.shared_up, shared_q8, T, sh_up);
                    } else {
                        project_f32(pl.shared_up, cur_bf16, T, sh_up);
                    }
                    kernels::situ_dense(sh_gate, sh_up, T, int(cfg.shared_intermediate()),
                                        cfg.situ_beta, cfg.situ_linear_beta, sh_mid, stream);
                    project_f32(pl.shared_down, sh_mid, T, sh_out);
                };

                if (offload) {
                    std::array<ExpertDelivery::Input, 2> cpu_arr{};
                    std::span<const ExpertDelivery::Input> cpu_in;
                    if (cpu_experts != nullptr && use_cpu_q8 &&
                        T <= cpu_experts->max_tokens() &&
                        cpu_experts->supports(std::size_t(pl.moe_idx))) {
                        cpu_arr[0] = {prequant_act, cpu_experts->activation_bytes(T)};
                        cpu_arr[1] = {e_wt, cpu_experts->weight_bytes(T)};
                        cpu_in     = cpu_arr;
                    }
                    // Publish routes + CPU inputs immediately so H2D + CPU workers overlap shared expert!
                    ExpertDelivery::Call call{};
                    call = delivery->begin(std::size_t(pl.moe_idx), e_ids,
                                           std::uint32_t(pairs), stream, cpu_in);
                    if (reorder) { zero_fixed(); }
                    run_shared();
                    const auto* tables = delivery->tables(std::size_t(pl.moe_idx));
                    run_experts_gpu(pl, tables, e_ids, e_wt, cur_bf16, prequant_act, T,
                                    wide && !moe_hybrid, fixed_s, &call);
                    if (call.products != nullptr) {
                        if (hc_fused) {
                            // folded into the fused tail kernel (add_fixed's statement, same flag)
                            layer_out.products = static_cast<const unsigned long long*>(call.products);
                            layer_out.cpu_flag = call.cpu;
                        } else {
                            kernels::add_fixed(fixed_s, static_cast<const std::int64_t*>(call.products),
                                               call.cpu, std::int64_t(T) * H, stream);
                        }
                    }
                } else {
                    if (reorder) { zero_fixed(); }
                    run_shared();
                    run_experts_gpu(pl, static_cast<const void* const*>(pl.exp_tables.p), e_ids,
                                    e_wt, cur_bf16, prequant_act, T, wide && !moe_hybrid, fixed_s,
                                    nullptr);
                }

                if (hc_fused) {
                    // combine_replace + add_f32 + effort steer + hc_post run inside the next fused kernel
                    layer_out.fixed  = fixed_s;
                    layer_out.shared = sh_out;
                    layer_out.steer  = pl.effort_steer;
                    layer_out.alphas = static_cast<const float*>(d_effort_alphas.p);
                } else {
                    kernels::moe_combine_replace(static_cast<float*>(d_sub_out.p), T, H, fixed_s,
                                                 stream);
                    kernels::add_f32(static_cast<float*>(d_sub_out.p), sh_out, std::int64_t(T) * H,
                                     stream);

                    if (pl.effort_steer != nullptr) {
                        kernels::add_effort_steer(static_cast<float*>(d_sub_out.p), pl.effort_steer,
                                                  static_cast<const float*>(d_effort_alphas.p), T, H,
                                                  stream);
                    }
                }
            }

            // 2f. FFN mHC post update
            if (hc_fused) {
                if (can_defer) {
                    // applied by the next layer's first fused kernel (nothing reads h before it)
                    pending_hc.in    = layer_out;
                    pending_hc.valid = true;
                } else {
                    kernels::hc_post_tail(layer_out, h_ptr, static_cast<const float*>(d_hc_post.p),
                                          static_cast<const float*>(d_hc_comb.p), T, H, stream);
                }
            } else {
                kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                         static_cast<const float*>(d_hc_post.p),
                                         static_cast<const float*>(d_hc_comb.p), T, H, stream);
            }

            // 2g. DFlash2 4-stream tap after layers [1, 6, 11, 16, 21]
            if (store_tap && spine && spine_tap_after[il] >= 0) {
                const std::int64_t elems = std::int64_t(T) * 4 * H;
                kernels::f32_to_bf16(h_ptr, static_cast<__nv_bfloat16*>(d_spine_tap_bf16.p), elems,
                                     stream);
                Tensor tap_rows(d_spine_tap_bf16.p, DType::BF16, {4 * H, T, 1, 1});
                spine->store_tap(std::uint32_t(spine_tap_after[il]), tap_rows, 0, stream);
            }
        
        return true;
    }

    void run_final_head(int T, int logit_rows, int logit_dst_row = 0) {
        if (logit_rows <= 0) { return; }
        const int H         = int(cfg.hidden_size);
        auto* h_ptr         = static_cast<float*>(d_h.p);
        auto sc             = phase_arena->scope();
        const int first     = T - logit_rows;
        const float* h_tail = h_ptr + std::int64_t(first) * 4 * H;
        kernels::hc_final_norm(h_tail, final_norm, logit_rows, H, cfg.rms_norm_eps,
                               static_cast<__nv_bfloat16*>(d_final_bf16.p), stream);
        const int V    = int(cfg.vocab_size);
        const int step = std::min(logit_rows, 16);
        // The head product writes the BF16 logits itself where the vector kernel takes the columns
        // (vec_store rounds the FP32 sum with __float2bfloat16, as f32_to_bf16 does: the same bits,
        // without the FP32 plane's write, read and launch).
        const bool direct = head_bf16 && !output_head.is_bf16 &&
                            step <= gguf::vector_columns(output_head.ggml) &&
                            !gguf::vector_activation_transposed(output_head.ggml, step) &&
                            output_head.rows == V;
        float* lg_f32 = direct ? nullptr
                               : static_cast<float*>(
                                     phase_arena->alloc_bytes(std::size_t(step) * V * 4).data);
        for (int off = 0; off < logit_rows; off += step) {
            const int n = std::min(step, logit_rows - off);
            auto* const dst = static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                              std::int64_t(logit_dst_row + off) * V;
            const auto* const x = static_cast<const __nv_bfloat16*>(d_final_bf16.p) +
                                  std::int64_t(off) * H;
            if (direct) {
                auto hsc  = phase_arena->scope();
                void* act = phase_arena->alloc_bytes(gguf::vector_activation_bytes(output_head.k, n)).data;
                gguf::quantize_vector_activation(x, output_head.k, n, nullptr, act, stream, false);
                const gguf::VectorOutput vout{.bf16 = dst, .column_stride = V};
                gguf::vector_product(output_head.ggml, output_head.w.qdata, output_head.row_bytes,
                                     output_head.rows, output_head.k, act, n, vout, stream);
                continue;
            }
            project_f32(output_head, x, n, lg_f32);
            kernels::f32_to_bf16(lg_f32, dst, std::int64_t(n) * V, stream);
        }
    }

    // Legacy layer-major prompt span fallback (disk experts, non-sm_75, or tiny bank).
    void run_prompt_span_legacy(std::uint32_t seq, std::span<const std::int32_t> tokens,
                                std::uint32_t logit_rows, std::uint32_t state_at) {
        const int total    = int(tokens.size());
        const int chunk    = int(options.prefill_chunk);
        const int H        = int(cfg.hidden_size);
        const auto& st     = seqs[seq];
        const std::uint32_t base_pos = st.position;
        const std::size_t row_bytes  = std::size_t(4) * H * sizeof(float);
        const std::size_t span_bytes = std::size_t(total) * row_bytes;
        if (!h_span || h_span->size() < span_bytes) {
            h_span = std::make_unique<PinnedHostBuffer>(
                std::max<std::size_t>(span_bytes, std::size_t(kPromptSpanTokens) * row_bytes));
        }
        auto* h_host = static_cast<std::uint8_t*>(h_span->data());

        // Determine trailing slice needing DFlash2 taps (only last SWA=2048 tokens before state_at!)
        const std::int64_t end_pos =
            state_at == 0 ? std::int64_t(base_pos) + total : std::int64_t(state_at);
        const int tap_from = spine
            ? int(std::clamp<std::int64_t>(
                  end_pos - std::int64_t(spine->window()) - std::int64_t(base_pos), 0, total))
            : total;
        const int tap_len      = total - tap_from;
        const int n_taps       = spine ? int(model.dflash2_config().target_layer_ids.size()) : 0;
        const std::size_t tap_row_b = std::size_t(4) * H * sizeof(__nv_bfloat16);
        std::uint8_t* taps_host     = nullptr;
        if (spine && tap_len > 0) {
            const std::size_t need_taps = std::size_t(n_taps) * std::size_t(tap_len) * tap_row_b;
            if (!h_span_taps || h_span_taps->size() < need_taps) {
                h_span_taps = std::make_unique<PinnedHostBuffer>(
                    std::max<std::size_t>(need_taps,
                                          std::size_t(n_taps) * spine->window() * tap_row_b));
            }
            taps_host = static_cast<std::uint8_t*>(h_span_taps->data());
        }

        // Precompute chunk boundaries and populate pinned h_span_meta ONCE (race-free async H2D!).
        check_cuda(ninfer::wait_for_stream(stream), "span entry sync");
        const std::size_t span_cap = std::max<std::size_t>(std::size_t(total), kPromptSpanTokens);
        const std::size_t meta_need = span_cap * 3 * sizeof(std::int32_t);
        if (!h_span_meta || h_span_meta->size() < meta_need) {
            h_span_meta = std::make_unique<PinnedHostBuffer>(meta_need);
        }
        auto* h_span_tok = static_cast<std::int32_t*>(h_span_meta->data());
        auto* h_span_pos = h_span_tok + span_cap;
        auto* h_span_alp = reinterpret_cast<float*>(h_span_pos + span_cap);
        std::memcpy(h_span_tok, tokens.data(), std::size_t(total) * 4);
        for (int i = 0; i < total; ++i) {
            h_span_pos[i] = int(base_pos) + i;
            h_span_alp[i] = st.effort_alpha;
        }
        auto upload_span_chunk = [&](int off, int len) {
            check_cuda(cudaMemcpyAsync(d_tokens.p, h_span_tok + off, std::size_t(len) * 4,
                                       cudaMemcpyHostToDevice, stream), "span upload tokens");
            check_cuda(cudaMemcpyAsync(d_positions.p, h_span_pos + off, std::size_t(len) * 4,
                                       cudaMemcpyHostToDevice, stream), "span upload positions");
            check_cuda(cudaMemcpyAsync(d_effort_alphas.p, h_span_alp + off, std::size_t(len) * 4,
                                       cudaMemcpyHostToDevice, stream), "span upload alphas");
        };

        struct SpanChunk { int off; int len; };
        std::vector<SpanChunk> chunks;
        for (int off = 0; off < total; off += chunk) {
            chunks.push_back({off, std::min(chunk, total - off)});
        }

        // Step 1: Embed each chunk into h_host
        for (const auto& ck : chunks) {
            upload_span_chunk(ck.off, ck.len);
            auto* h_ptr = static_cast<float*>(d_h.p);
            if (token_embedding.is_bf16) {
                kernels::gather_bf16_to_f32(token_embedding.bf16,
                                            static_cast<const std::int32_t*>(d_tokens.p), ck.len, H,
                                            std::int64_t(4) * H, h_ptr, stream);
            } else {
                gguf::dequantize_rows(token_embedding.ggml, token_embedding.w.qdata,
                                      token_embedding.row_bytes, H,
                                      static_cast<const std::int32_t*>(d_tokens.p), ck.len, h_ptr,
                                      std::int64_t(4) * H, stream);
            }
            kernels::expand_streams(h_ptr, ck.len, 4, H, stream);
            check_cuda(cudaMemcpyAsync(h_host + std::size_t(ck.off) * row_bytes, d_h.p,
                                       std::size_t(ck.len) * row_bytes, cudaMemcpyDeviceToHost,
                                       stream), "span embed D2H");
        }

        // Step 2: Layer-major pass over all 25 layers (layer bank reused across ALL chunks!)
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            const bool is_last_layer = (il == cfg.num_hidden_layers - 1);
            const int tap_idx        = (spine && tap_len > 0) ? spine_tap_after[il] : -1;
            for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
                const auto& ck     = chunks[ci];
                const bool last_ck = (ci + 1 == chunks.size());
                const int ck_lrows = (is_last_layer && last_ck) ? int(logit_rows) : 0;
                upload_span_chunk(ck.off, ck.len);
                check_cuda(cudaMemcpyAsync(d_h.p, h_host + std::size_t(ck.off) * row_bytes,
                                           std::size_t(ck.len) * row_bytes, cudaMemcpyHostToDevice,
                                           stream), "span h H2D");
                const auto [splits, _] = mla_splits_for(base_pos + std::uint32_t(ck.off), ck.len);
                const bool ran_full =
                    run_layer_step(seq, il, ck.len, ck_lrows, true, false, splits, /*store_tap=*/false,
                                   int(base_pos + std::uint32_t(ck.off)));
                if (!is_last_layer && ran_full) {
                    check_cuda(cudaMemcpyAsync(h_host + std::size_t(ck.off) * row_bytes, d_h.p,
                                               std::size_t(ck.len) * row_bytes,
                                               cudaMemcpyDeviceToHost, stream), "span h D2H");
                }
                if (tap_idx >= 0 && ck.off + ck.len > tap_from) {
                    const int s0 = std::max(0, tap_from - ck.off);
                    const int sn = ck.len - s0;
                    const float* src_h = static_cast<const float*>(d_h.p) + std::int64_t(s0) * 4 * H;
                    kernels::f32_to_bf16(src_h, static_cast<__nv_bfloat16*>(d_spine_tap_bf16.p),
                                         std::int64_t(sn) * 4 * H, stream);
                    const std::size_t dst_off =
                        (std::size_t(tap_idx) * std::size_t(tap_len) +
                         std::size_t(ck.off + s0 - tap_from)) * tap_row_b;
                    check_cuda(cudaMemcpyAsync(taps_host + dst_off, d_spine_tap_bf16.p,
                                               std::size_t(sn) * tap_row_b, cudaMemcpyDeviceToHost,
                                               stream), "span tap D2H");
                }
                if (is_last_layer && last_ck && logit_rows > 0) {
                    run_final_head(ck.len, int(logit_rows), 0);
                }
            }
        }

        // Step 3: Commit trailing <=2048 DFlash2 taps to spine in prefill_chunk slices (zero VRAM!)
        if (spine && tap_len > 0) {
            for (int off = 0; off < tap_len; off += chunk) {
                const int n = std::min(chunk, tap_len - off);
                for (int ti = 0; ti < n_taps; ++ti) {
                    const std::size_t src_off =
                        (std::size_t(ti) * std::size_t(tap_len) + std::size_t(off)) * tap_row_b;
                    check_cuda(cudaMemcpyAsync(d_spine_tap_bf16.p, taps_host + src_off,
                                               std::size_t(n) * tap_row_b, cudaMemcpyHostToDevice,
                                               stream), "span tap H2D");
                    Tensor tap_rows(d_spine_tap_bf16.p, DType::BF16, {4 * H, n, 1, 1});
                    spine->store_tap(std::uint32_t(ti), tap_rows, 0, stream);
                }
                spine->commit(spine->lane(seq, 0), base_pos + std::uint32_t(tap_from + off), 0,
                              std::uint32_t(n), stream);
            }
        }
    }

    // Streaming span-grouped prompt prefill (adapted from KurrynDev13/Basalt-Ada prompt_moe.cpp +
    // krafton-ai/llama.cpp build_attn_mla_expand + NInfer sm_75 Flash-MLA):
    // Borrows bank 0 (leaving the persistent hot-expert VRAM cache untouched), runs 16K-token
    // spans with fused Layer 0, fused Pass C[il-1]+Pass A[il] double-buffered async h_span
    // H2D/D2H, full-span unabsorbed sm_75 Flash-MLA (DKQ=192, DV=128), 4-slot async streaming
    // expert-grouped MoE ring (skipping VRAM-resident experts), Layer 24 final-logit fast path,
    // and inline mid-span RDA+DFlash2 checkpoint capture.
    void run_prompt_span(std::uint32_t seq, std::span<const std::int32_t> tokens,
                         std::uint32_t logit_rows, std::uint32_t state_at) {
        const int total    = int(tokens.size());
        const int chunk    = int(options.prefill_chunk);
        const int H        = int(cfg.hidden_size);
        const int E        = int(cfg.num_experts);
        const int K        = int(cfg.top_k_experts);
        const int W_moe    = int(cfg.moe_intermediate);
        const int n_h      = int(cfg.num_attention_heads);
        const int q_lora   = int(cfg.q_lora_rank);
        const int kv_lora  = int(cfg.kv_lora_rank);
        const int qk_n     = int(cfg.qk_nope_head_dim);
        const int qk_e     = int(cfg.qk_extra_head_dim);
        const int v_dim    = int(cfg.v_head_dim);
        const bool ok_geom = (delivery != nullptr && all_experts_pinned && sm75_fp16_tc &&
                              n_h == 40 && kv_lora == 512 && qk_n == 128 && qk_e == 64 &&
                              v_dim == 128 && cfg.num_hidden_layers >= 2 &&
                              layers[0].is_dense && !layers[0].is_mla);
        if (!ok_geom) {
            run_prompt_span_legacy(seq, tokens, logit_rows, state_at);
            return;
        }

        // Compute dynamic span capacity inside bank 0 so every region is strictly disjoint.
        struct BankLoanGuard {
            ExpertDelivery* d       = nullptr;
            cudaStream_t pf_copies  = nullptr;
            void release() {
                // Speculative copies into the bank must have landed before the loan ends.
                if (pf_copies) { (void)ninfer::wait_for_stream(pf_copies); pf_copies = nullptr; }
                if (d) { d->release_prompt_bank(); d = nullptr; }
            }
            ~BankLoanGuard() { release(); }
        };
        check_cuda(ninfer::wait_for_stream(stream), "span borrow sync");
        const auto loan = delivery->borrow_prompt_bank();
        BankLoanGuard loan_guard{loan.data ? delivery.get() : nullptr, pf_stream};
        if (!loan.data || loan.bytes < (256ULL << 20)) {
            loan_guard.release();
            run_prompt_span_legacy(seq, tokens, logit_rows, state_at);
            return;
        }

        const std::size_t row_bytes  = std::size_t(4) * H * sizeof(float);
        const std::size_t h_one_b    = align256(std::size_t(chunk) * row_bytes);
        const std::size_t h_stage_b  = 2 * h_one_b; // stage1 + stage2 (paired with d_h.p -> triple buffer!)
        constexpr int kSpanSkv       = 2048;
        // Per-expert blob byte sizes (uniform across MoE layers in Raon-1).
        std::size_t max_gu_bytes = 0, max_dn_bytes = 0;
        for (const auto& pl : layers) {
            if (pl.moe_idx < 0) { continue; }
            max_gu_bytes = std::max(max_gu_bytes, std::size_t(2) * W_moe * std::size_t(pl.exp_gu_rb));
            max_dn_bytes = std::max(max_dn_bytes, std::size_t(H) * std::size_t(pl.exp_dn_rb));
        }
        const std::size_t gu_pad = align256(max_gu_bytes + 512);
        const std::size_t dn_pad = align256(max_dn_bytes + 512);
        const std::size_t ring_b = std::size_t(kExpRingSlots) * (gu_pad + dn_pad);
        const std::size_t act_mmq_b =
            align256(std::max(gguf::moe_matrix_activation_bytes(H, kExpBatch),
                              gguf::moe_matrix_activation_bytes(W_moe, kExpBatch)));
        const std::size_t exp_scr_b =
            align256(std::size_t(2) * W_moe * H * 2) +
            align256(std::size_t(H) * W_moe * 2) +
            align256(std::size_t(kExpBatch) * H * 2) +
            align256(std::size_t(kExpBatch) * 2 * W_moe * 4) +
            align256(std::size_t(kExpBatch) * W_moe * 2) +
            align256(std::size_t(kExpBatch) * H * 4) +
            act_mmq_b + 4096;

        const std::size_t avail = loan.bytes > h_stage_b + 8192 ? (loan.bytes - h_stage_b - 8192) : 0;
        // Region A holds all S span tokens for MoE (484 MiB at S=32768); MLA overlays strictly
        // ABOVE Region A in slices of Q_sub <= kMlaSubSpan (4096) INCLUDING exact FP32 d_mla_h
        // (160 MiB) kept in VRAM across Sub-passes 1->3 (halving MLA PCIe h_span traffic!).
        auto layout_fits = [&](int s_cand) -> bool {
            if (s_cand <= 0) { return false; }
            const std::size_t s  = std::size_t(s_cand);
            const std::size_t qs = std::size_t(std::min(s_cand, kMlaSubSpan));
            const std::size_t reg_a = align256(s * H * 4) + align256(s * 4 * 4) +
                                      align256(s * 16 * 4) + align256(s * H * 2) +
                                      align256(s * K * 4) * 2;
            const std::size_t mla_overlay =
                align256(qs * row_bytes) +
                align256(qs * H * 2) + align256(qs * 4 * 4) + align256(qs * 16 * 4) +
                align256(std::size_t(n_h) * qs * v_dim * 4) +
                align256(std::size_t(n_h) * qs * qk_n * 2) +
                align256(std::size_t(n_h) * qs * qk_e * 2) +
                align256(std::size_t(n_h) * qs * 4) * 2 +
                align256(std::size_t(n_h) * kv_lora * qk_n * 2) * 2 +
                align256(std::size_t(kSpanSkv) * kv_lora * 2) +
                align256(std::size_t(kSpanSkv) * qk_e * 2) +
                align256(std::size_t(n_h) * kSpanSkv * qk_n * 2) * 2 +
                align256(std::size_t(q_lora) * H * 2) +
                align256(std::size_t(kv_lora + qk_e) * H * 2) + 4096;
            const std::size_t pass_b_end =
                reg_a + ring_b + align256(s * K * 4) * 2 + exp_scr_b;
            return (reg_a + mla_overlay) <= avail && pass_b_end <= avail;
        };

        int S_cap = std::min<int>(total, int(kPromptSpanTokens));
        while (S_cap >= chunk && !layout_fits(S_cap)) { S_cap -= chunk; }
        if (!layout_fits(S_cap)) {
            loan_guard.release();
            run_prompt_span_legacy(seq, tokens, logit_rows, state_at);
            return;
        }

        // If total > S_cap, process sequentially in sub-spans of <= S_cap; on G7 S_cap = 32768.
        if (total > S_cap) {
            loan_guard.release();
            const std::uint32_t saved_pos = seqs[seq].position;
            for (int off = 0; off < total; off += S_cap) {
                const int sub_n = std::min(S_cap, total - off);
                const bool last = (off + sub_n == total);
                seqs[seq].position = saved_pos + std::uint32_t(off);
                run_prompt_span(seq, tokens.subspan(std::size_t(off), std::size_t(sub_n)),
                                last ? logit_rows : 0U, state_at);
            }
            seqs[seq].position = saved_pos;
            return;
        }

        const int S                  = total;
        const int Q_sub              = std::min(S, kMlaSubSpan);
        auto& st                     = seqs[seq];
        const std::uint32_t base_pos = st.position;
        const std::uint32_t mid_ckpt_pos =
            (options.checkpoints && st.pending_mid_ckpt > base_pos &&
             st.pending_mid_ckpt < base_pos + std::uint32_t(S))
                ? st.pending_mid_ckpt
                : 0U;
        const int mid_ckpt_rel = mid_ckpt_pos != 0 ? int(mid_ckpt_pos - base_pos) : 0;

        // Carve strictly disjoint regions inside borrowed bank 0!
        //
        // Layout modes (models/raon1/span_prefetch.h; knobs NINFER_RAON_SPAN_*):
        //   legacy    : exactly the layout this function always used.
        //   streamed + prefetch : legacy layout plus a pool of expert slots in the idle space above the
        //               overlays, filled with the next layer's experts while Pass A computes.
        //   resident h: (S <= 8192) the span's FP32 hidden state [S][4][H] stays in the bank (no per-layer PCIe round
        //               trip, the MLA d_mla_h slice aliases it, the two h staging buffers disappear).
        const auto& tun                = span::tuning();
        auto* bank_base                = static_cast<std::uint8_t*>(loan.data);
        const std::size_t slot_b       = gu_pad + dn_pad;
        float* d_moe_y                 = nullptr;
        float* d_ffn_post              = nullptr;
        float* d_ffn_comb              = nullptr;
        __nv_bfloat16* d_moe_x         = nullptr;
        std::int32_t* d_route_ids      = nullptr;
        float* d_route_wt              = nullptr;
        std::int32_t* d_span_tok       = nullptr; // whole-span token / position / alpha copies (device)
        std::int32_t* d_span_pos       = nullptr;
        float* d_span_alp              = nullptr;
        float* d_h_res                 = nullptr; // resident hidden state, null when streamed
        float* d_mla_h                 = nullptr;
        __nv_bfloat16* d_mla_cur       = nullptr;
        float* d_mla_post              = nullptr;
        float* d_mla_comb              = nullptr;
        float* d_mla_o                 = nullptr;
        __half* d_mla_qnope            = nullptr;
        __half* d_mla_qex              = nullptr;
        float* d_mla_m                 = nullptr;
        float* d_mla_l                 = nullptr;
        __half* d_w_kb16               = nullptr;
        __half* d_w_vb16               = nullptr;
        __half* d_ckv16                = nullptr;
        __half* d_kex16                = nullptr;
        __half* d_knope16              = nullptr;
        __half* d_v16                  = nullptr;
        __half* d_w_qa16               = nullptr;
        __half* d_w_kva16              = nullptr;
        __half* d_rda_w_fa             = nullptr;
        __half* d_rda_w_fb             = nullptr;
        __half* d_rda_w_beta           = nullptr;
        __half* d_rda_w_rda            = nullptr;
        void* d_rda_wy_ws              = nullptr;
        float* d_rda_s_bak             = nullptr;
        void* ring_gu[kExpRingSlots]{};
        void* ring_dn[kExpRingSlots]{};
        std::int32_t* d_grp_tok        = nullptr;
        float* d_grp_wt                = nullptr;
        __half* d_w_gu16               = nullptr;
        __half* d_w_dn16               = nullptr;
        __half* d_x_exp16              = nullptr;
        float* d_gu_f32                = nullptr;
        __half* d_mid_f16              = nullptr;
        float* d_dn_f32                = nullptr;
        void* d_act_mmq                = nullptr;
        void* d_h_stage1               = nullptr;
        void* d_h_stage2               = nullptr;
        float* d_h_buf[3]              = {static_cast<float*>(d_h.p), nullptr, nullptr};

        struct Carve {
            bool ok          = false;
            bool resident    = false;
            bool meta        = false;
            int pool_slots   = 0;
            std::size_t pool_off = 0;
            std::vector<span::Region> regions;
        };
        auto carve = [&](bool resident, bool meta) -> Carve {
            Carve cv;
            cv.resident = resident;
            cv.meta     = meta;
            std::size_t cur_off = 0;
            auto bump = [&](std::size_t bytes) -> void* {
                void* p = bank_base + cur_off;
                cur_off += align256(bytes);
                return p;
            };
            // Region A: MoE persistent across Pass A -> B -> C (484 MiB at S=32768)
            d_moe_y     = static_cast<float*>(bump(std::size_t(S) * H * 4));
            d_ffn_post  = static_cast<float*>(bump(std::size_t(S) * 4 * 4));
            d_ffn_comb  = static_cast<float*>(bump(std::size_t(S) * 16 * 4));
            d_moe_x     = static_cast<__nv_bfloat16*>(bump(std::size_t(S) * H * 2));
            d_route_ids = static_cast<std::int32_t*>(bump(std::size_t(S) * K * 4));
            d_route_wt  = static_cast<float*>(bump(std::size_t(S) * K * 4));
            d_span_tok = nullptr; d_span_pos = nullptr; d_span_alp = nullptr; d_h_res = nullptr;
            if (meta) {
                d_span_tok = static_cast<std::int32_t*>(bump(std::size_t(S) * 4));
                d_span_pos = static_cast<std::int32_t*>(bump(std::size_t(S) * 4));
                d_span_alp = static_cast<float*>(bump(std::size_t(S) * 4));
            }
            if (resident) { d_h_res = static_cast<float*>(bump(std::size_t(S) * row_bytes)); }
            const std::size_t reg_a_end = cur_off; // everything above overlays (strictly)
            cv.regions.push_back({"region_a", 0, reg_a_end, span::kPhaseAll});

            // MLA Overlay (strictly above Region A, sized for Q_sub <= 4096 + exact FP32 d_mla_h -> 379 MiB;
            // with the resident hidden state d_mla_h is the slice of d_h_res instead)
            d_mla_h     = resident ? nullptr : static_cast<float*>(bump(std::size_t(Q_sub) * row_bytes));
            d_mla_cur   = static_cast<__nv_bfloat16*>(bump(std::size_t(Q_sub) * H * 2));
            d_mla_post  = static_cast<float*>(bump(std::size_t(Q_sub) * 4 * 4));
            d_mla_comb  = static_cast<float*>(bump(std::size_t(Q_sub) * 16 * 4));
            d_mla_o     = static_cast<float*>(bump(std::size_t(n_h) * Q_sub * v_dim * 4));
            d_mla_qnope = static_cast<__half*>(bump(std::size_t(n_h) * Q_sub * qk_n * 2));
            d_mla_qex   = static_cast<__half*>(bump(std::size_t(n_h) * Q_sub * qk_e * 2));
            d_mla_m     = static_cast<float*>(bump(std::size_t(n_h) * Q_sub * 4));
            d_mla_l     = static_cast<float*>(bump(std::size_t(n_h) * Q_sub * 4));
            d_w_kb16    = static_cast<__half*>(bump(std::size_t(n_h) * kv_lora * qk_n * 2));
            d_w_vb16    = static_cast<__half*>(bump(std::size_t(n_h) * v_dim * kv_lora * 2));
            d_ckv16     = static_cast<__half*>(bump(std::size_t(kSpanSkv) * kv_lora * 2));
            d_kex16     = static_cast<__half*>(bump(std::size_t(kSpanSkv) * qk_e * 2));
            d_knope16   = static_cast<__half*>(bump(std::size_t(n_h) * kSpanSkv * qk_n * 2));
            d_v16       = static_cast<__half*>(bump(std::size_t(n_h) * kSpanSkv * v_dim * 2));
            d_w_qa16    = static_cast<__half*>(bump(std::size_t(q_lora) * H * 2));
            d_w_kva16   = static_cast<__half*>(bump(std::size_t(kv_lora + qk_e) * H * 2));
            const std::size_t mla_end = cur_off;
            cv.regions.push_back({"mla_overlay", reg_a_end, mla_end,
                                  span::kPhaseMlaA | span::kPhaseFinal});

            // RDA layer-once FP16 BF16-weight staging + chunked WY KDA workspace (26 MiB total,
            // overlays dead MLA region during RDA Pass A -> zero extra VRAM!).
            std::size_t rda_off = reg_a_end;
            auto bump_rda = [&](std::size_t bytes) -> void* {
                void* p = bank_base + rda_off;
                rda_off += align256(bytes);
                return p;
            };
            d_rda_w_fa   = static_cast<__half*>(bump_rda(std::size_t(cfg.rda_time_step_rank) * H * 2));
            d_rda_w_fb   = static_cast<__half*>(bump_rda(std::size_t(cfg.rda_dim()) * cfg.rda_time_step_rank * 2));
            d_rda_w_beta = static_cast<__half*>(bump_rda(std::size_t(cfg.rda_num_heads) * H * 2));
            d_rda_w_rda  = static_cast<__half*>(bump_rda(std::size_t(cfg.rda_num_heads) * H * 2));
            d_rda_wy_ws  = bump_rda(
                kernels::rda_recurrence_chunk16_tc_workspace_bytes(chunk, int(cfg.rda_num_heads)));
            d_rda_s_bak  = static_cast<float*>(bump_rda(rda_s_elems * sizeof(float)));
            cv.regions.push_back({"rda_overlay", reg_a_end, rda_off, span::kPhaseRdaA});

            // Pass B MoE streaming ring + batch scratch (overlays dead MLA/RDA region from reg_a_end)
            std::size_t pb_off = reg_a_end;
            auto bump_pb = [&](std::size_t bytes) -> void* {
                void* p = bank_base + pb_off;
                pb_off += align256(bytes);
                return p;
            };
            for (int s = 0; s < kExpRingSlots; ++s) {
                ring_gu[s] = bump_pb(gu_pad);
                ring_dn[s] = bump_pb(dn_pad);
            }
            d_grp_tok  = static_cast<std::int32_t*>(bump_pb(std::size_t(S) * K * 4));
            d_grp_wt   = static_cast<float*>(bump_pb(std::size_t(S) * K * 4));
            d_w_gu16   = static_cast<__half*>(bump_pb(std::size_t(2) * W_moe * H * 2));
            d_w_dn16   = static_cast<__half*>(bump_pb(std::size_t(H) * W_moe * 2));
            d_x_exp16  = static_cast<__half*>(bump_pb(std::size_t(kExpBatch) * H * 2));
            d_gu_f32   = static_cast<float*>(bump_pb(std::size_t(kExpBatch) * 2 * W_moe * 4));
            d_mid_f16  = static_cast<__half*>(bump_pb(std::size_t(kExpBatch) * W_moe * 2));
            d_dn_f32   = static_cast<float*>(bump_pb(std::size_t(kExpBatch) * H * 4));
            d_act_mmq  = bump_pb(act_mmq_b);
            cv.regions.push_back({"pass_b", reg_a_end, pb_off, span::kPhaseB});

            // Region E (top of bank 0): 2 extra h staging buffers paired with d_h.p -> 3-buffer ring
            // so Compute (buf[i%3]), D2H (buf[(i-1)%3]), and H2D (buf[(i+1)%3]) run simultaneously!
            // Not needed when the hidden state is resident.
            std::size_t top = loan.bytes & ~std::size_t(255);
            d_h_stage1 = nullptr;
            d_h_stage2 = nullptr;
            d_h_buf[1] = nullptr;
            d_h_buf[2] = nullptr;
            if (!resident) {
                const std::size_t stage_top = (loan.bytes - h_stage_b) & ~std::size_t(255);
                d_h_stage1 = bank_base + stage_top;
                d_h_stage2 = bank_base + stage_top + h_one_b;
                d_h_buf[1] = static_cast<float*>(d_h_stage1);
                d_h_buf[2] = static_cast<float*>(d_h_stage2);
                cv.regions.push_back({"h_stage", stage_top, stage_top + h_stage_b, span::kPhaseAll});
                top = stage_top;
            }

            // Idle space above every overlay: the expert prefetch pool (slots are never overlaid).
            const std::size_t used_end = std::max({mla_end, rda_off, pb_off});
            cv.ok = used_end + 8192 <= top;
            if (cv.ok && meta) {
                cv.pool_off   = align256(used_end);
                cv.pool_slots = cv.pool_off + 8192 <= top ? int((top - 8192 - cv.pool_off) / slot_b) : 0;
                cv.pool_slots = std::min(cv.pool_slots, span::Prefetcher::kMaxSlots);
                if (tun.max_slots > 0) { cv.pool_slots = std::min(cv.pool_slots, tun.max_slots); }
                cv.regions.push_back({"pf_pool", cv.pool_off,
                                      cv.pool_off + std::size_t(cv.pool_slots) * slot_b,
                                      span::kPhaseRdaA | span::kPhaseMlaA | span::kPhaseB});
            }
            if (cv.ok && (resident || meta)) {
                const auto why = span::check_regions(cv.regions, loan.bytes);
                if (!why.empty()) {
                    std::fprintf(stderr, "raon1 span: layout rejected (%s); using the legacy layout\n",
                                 why.c_str());
                    cv.ok = false;
                }
            }
            return cv;
        };

        // Pick the richest layout that fits: resident h + prefetch, streamed h + prefetch, resident h
        // alone, then the legacy layout (which always fits: S_cap was chosen against it).
        const bool want_res = tun.h_resident && std::uint32_t(S) <= tun.h_resident_max;
        const bool want_pf  = tun.prefetch && std::uint32_t(S) <= tun.pf_max_s;
        Carve cv;
        {
            struct Try { bool res; bool meta; };
            std::vector<Try> tries;
            if (want_res && want_pf) { tries.push_back({true, true}); }
            if (want_pf) { tries.push_back({false, true}); }
            if (want_res) { tries.push_back({true, false}); }
            tries.push_back({false, false});
            for (const auto& t : tries) {
                Carve c = carve(t.res, t.meta);
                if (!c.ok) { continue; }
                if (t.meta && c.pool_slots < tun.min_slots) { continue; }
                cv = std::move(c);
                break;
            }
            if (!cv.ok) {
                // Re-carve the legacy layout to see whether it fits at all.
                cv = carve(false, false);
            }
            if (!cv.ok) {
                loan_guard.release();
                run_prompt_span_legacy(seq, tokens, logit_rows, state_at);
                return;
            }
            // carve() leaves the pointers of the LAST attempt; settle on the chosen one.
            cv = carve(cv.resident, cv.meta);
        }
        const bool h_res = cv.resident;
        const bool pf_on = cv.meta && cv.pool_slots >= tun.min_slots;
        span::PoolGeometry pool_geo{};
        if (pf_on) {
            pool_geo = {bank_base + cv.pool_off, gu_pad, dn_pad, cv.pool_slots};
        }

        // Zero the 512-byte safety tails of all 4 expert ring slots once (and of every pool slot).
        for (int s = 0; s < kExpRingSlots; ++s) {
            check_cuda(cudaMemsetAsync(static_cast<std::uint8_t*>(ring_gu[s]) + max_gu_bytes, 0,
                                       gu_pad - max_gu_bytes, stream), "zero ring_gu tail");
            check_cuda(cudaMemsetAsync(static_cast<std::uint8_t*>(ring_dn[s]) + max_dn_bytes, 0,
                                       dn_pad - max_dn_bytes, stream), "zero ring_dn tail");
        }
        if (pf_on) {
            check_cuda(cudaMemset2DAsync(pool_geo.base + max_gu_bytes, slot_b, 0, gu_pad - max_gu_bytes,
                                         std::size_t(pool_geo.slots), stream), "zero pool gu tails");
            check_cuda(cudaMemset2DAsync(pool_geo.base + gu_pad + max_dn_bytes, slot_b, 0,
                                         dn_pad - max_dn_bytes, std::size_t(pool_geo.slots), stream),
                       "zero pool dn tails");
            pf.configure(pool_geo, E, tun.max_slots);
        }

        // Lazy pinned host staging buffers (grow lazily from 4K up to 32K; zero VRAM cost).
        const std::size_t span_tier =
            (S <= 4096) ? 4096 : ((S <= 8192) ? 8192 : std::size_t(kPromptSpanTokens));
        const std::size_t span_bytes = std::size_t(S) * row_bytes;
        if (h_res) {
            // The hidden state never leaves the device: the host buffer only receives the trailing
            // logit rows of the last MoE layer (at most one chunk).
            const std::size_t tail_bytes = std::size_t(chunk) * row_bytes;
            if (!h_span || h_span->size() < tail_bytes) {
                h_span = std::make_unique<PinnedHostBuffer>(tail_bytes);
            }
        } else if (!h_span || h_span->size() < span_bytes) {
            h_span = std::make_unique<PinnedHostBuffer>(
                std::max<std::size_t>(span_bytes, span_tier * row_bytes));
        }
        auto* h_host = static_cast<std::uint8_t*>(h_span->data());

        const std::size_t pair_bytes = std::size_t(S) * K * sizeof(std::int32_t);
        const std::size_t pair_cap   = std::max<std::size_t>(
            pair_bytes, span_tier * K * sizeof(std::int32_t));
        if (!h_route_ids_pin || h_route_ids_pin->size() < pair_bytes) {
            h_route_ids_pin = std::make_unique<PinnedHostBuffer>(pair_cap);
            h_route_wt_pin  = std::make_unique<PinnedHostBuffer>(pair_cap);
            h_grp_tok_pin   = std::make_unique<PinnedHostBuffer>(pair_cap);
            h_grp_wt_pin    = std::make_unique<PinnedHostBuffer>(pair_cap);
        }

        // DFlash2 trailing tap windows (end-of-span + optional mid-span checkpoint).
        const int n_taps            = spine ? int(model.dflash2_config().target_layer_ids.size()) : 0;
        const std::size_t tap_row_b = std::size_t(4) * H * sizeof(__nv_bfloat16);
        const std::int64_t end_pos =
            state_at == 0 ? std::int64_t(base_pos) + S : std::int64_t(state_at);
        const int tap_from = spine
            ? int(std::clamp<std::int64_t>(
                  end_pos - std::int64_t(spine->window()) - std::int64_t(base_pos), 0, S))
            : S;
        const int tap_len = S - tap_from;
        std::uint8_t* taps_host = nullptr;
        if (spine && tap_len > 0) {
            const std::size_t need = std::size_t(n_taps) * std::size_t(tap_len) * tap_row_b;
            if (!h_span_taps || h_span_taps->size() < need) {
                h_span_taps = std::make_unique<PinnedHostBuffer>(
                    std::max<std::size_t>(need, std::size_t(n_taps) * spine->window() * tap_row_b));
            }
            taps_host = static_cast<std::uint8_t*>(h_span_taps->data());
        }
        const int mid_tap_from = (spine && mid_ckpt_pos != 0)
            ? std::max(0, mid_ckpt_rel - int(spine->window()))
            : mid_ckpt_rel;
        const int mid_tap_len = (spine && mid_ckpt_pos != 0) ? (mid_ckpt_rel - mid_tap_from) : 0;
        std::uint8_t* mid_taps_host = nullptr;
        if (spine && mid_tap_len > 0) {
            const std::size_t need = std::size_t(n_taps) * std::size_t(mid_tap_len) * tap_row_b;
            if (!h_span_mid_taps || h_span_mid_taps->size() < need) {
                h_span_mid_taps = std::make_unique<PinnedHostBuffer>(
                    std::max<std::size_t>(need, std::size_t(n_taps) * spine->window() * tap_row_b));
            }
            mid_taps_host = static_cast<std::uint8_t*>(h_span_mid_taps->data());
        }

        // Populate pinned token/position/alpha metadata once.
        const std::size_t span_cap  = std::max<std::size_t>(std::size_t(S), kPromptSpanTokens);
        const std::size_t meta_need = span_cap * 3 * sizeof(std::int32_t);
        if (!h_span_meta || h_span_meta->size() < meta_need) {
            h_span_meta = std::make_unique<PinnedHostBuffer>(meta_need);
        }
        auto* h_span_tok = static_cast<std::int32_t*>(h_span_meta->data());
        auto* h_span_pos = h_span_tok + span_cap;
        auto* h_span_alp = reinterpret_cast<float*>(h_span_pos + span_cap);
        std::memcpy(h_span_tok, tokens.data(), std::size_t(S) * 4);
        for (int i = 0; i < S; ++i) {
            h_span_pos[i] = int(base_pos) + i;
            h_span_alp[i] = st.effort_alpha;
        }
        // With the prefetch on, every host-to-device copy of the process waits in ONE copy-engine FIFO behind
        // the speculative expert copies (measured: a 6 KB upload queued behind 64 experts lands after them).
        // So the span's tokens / positions / alphas go up once, before the first speculative copy, and the
        // chunks take theirs by device-to-device copies, which do not queue behind them.
        if (d_span_tok != nullptr) {
            check_cuda(cudaMemcpyAsync(d_span_tok, h_span_tok, std::size_t(S) * 4,
                                       cudaMemcpyHostToDevice, stream), "span meta tokens");
            check_cuda(cudaMemcpyAsync(d_span_pos, h_span_pos, std::size_t(S) * 4,
                                       cudaMemcpyHostToDevice, stream), "span meta positions");
            check_cuda(cudaMemcpyAsync(d_span_alp, h_span_alp, std::size_t(S) * 4,
                                       cudaMemcpyHostToDevice, stream), "span meta alphas");
        }
        auto upload_span_chunk = [&](int off, int len, bool from_host = false) {
            if (d_span_tok != nullptr && !from_host) {
                check_cuda(cudaMemcpyAsync(d_tokens.p, d_span_tok + off, std::size_t(len) * 4,
                                           cudaMemcpyDeviceToDevice, stream), "span chunk tokens");
                check_cuda(cudaMemcpyAsync(d_positions.p, d_span_pos + off, std::size_t(len) * 4,
                                           cudaMemcpyDeviceToDevice, stream), "span chunk positions");
                check_cuda(cudaMemcpyAsync(d_effort_alphas.p, d_span_alp + off, std::size_t(len) * 4,
                                           cudaMemcpyDeviceToDevice, stream), "span chunk alphas");
                return;
            }
            check_cuda(cudaMemcpyAsync(d_tokens.p, h_span_tok + off, std::size_t(len) * 4,
                                       cudaMemcpyHostToDevice, stream), "span upload tokens");
            check_cuda(cudaMemcpyAsync(d_positions.p, h_span_pos + off, std::size_t(len) * 4,
                                       cudaMemcpyHostToDevice, stream), "span upload positions");
            check_cuda(cudaMemcpyAsync(d_effort_alphas.p, h_span_alp + off, std::size_t(len) * 4,
                                       cudaMemcpyHostToDevice, stream), "span upload alphas");
        };

        // Prefetch helpers (see models/raon1/span_prefetch.h).  begin: the next MoE layer's experts that
        // are not in the persistent cache, ascending; pump: release the next batch once the compute work
        // enqueued so far has finished (a batch per Pass-A chunk keeps the copy FIFO shallow).
        std::vector<const void*> pf_res_gu(std::size_t(E), nullptr);
        std::vector<const void*> pf_res_dn(std::size_t(E), nullptr);
        auto pf_begin = [&](std::uint32_t il_t) {
            if (!pf_on) { return; }
            const auto& plt = layers[il_t];
            delivery->resident_expert_ptrs(std::size_t(plt.moe_idx), pf_res_gu, pf_res_dn);
            auto cand = span::select_candidates(E, pf.slots(), [&](int e) {
                return pf_res_gu[std::size_t(e)] != nullptr && pf_res_dn[std::size_t(e)] != nullptr;
            });
            const auto* bank_p = &model.expert_banks()[std::size_t(plt.moe_idx)];
            pf.begin_layer(int(il_t), std::move(cand), [bank_p](int e) {
                const auto& bls = bank_p->delivery.experts[std::size_t(e)];
                return span::ExpertSrc{bls[0].pinned, std::size_t(bls[0].bytes), bls[1].pinned,
                                       std::size_t(bls[1].bytes)};
            });
        };
        auto pf_pump = [&](bool mla_layer) {
            if (!pf_on) { return; }
            pf.pump(mla_layer ? tun.batch_mla : (h_res ? tun.batch_resident : tun.batch_stream));
        };

        int step_c = chunk;
        if (mid_ckpt_pos == 0 && S > chunk) {
            const int bc = int(balanced_prompt_step(std::uint32_t(S), std::uint32_t(chunk), true, 64U));
            const int last_len = S - ((S - 1) / bc) * bc;
            if (std::uint32_t(last_len) >= logit_rows) { step_c = bc; }
        }
        struct SpanChunk { int off; int len; };
        std::vector<SpanChunk> chunks;
        for (int off = 0; off < S; off += step_c) {
            chunks.push_back({off, std::min(step_c, S - off)});
        }
        const int n_chunks = int(chunks.size());

        // Helper: synchronize copy_stream + d2h_stream with compute stream.
        auto sync_copy_to_compute = [&]() {
            check_cuda(cudaEventRecord(ev_h2d_done[0], copy_stream), "rec h2d barrier");
            check_cuda(cudaStreamWaitEvent(stream, ev_h2d_done[0], 0), "wait h2d barrier");
            check_cuda(cudaEventRecord(ev_d2h_done[0], d2h_stream), "rec d2h barrier");
            check_cuda(cudaStreamWaitEvent(stream, ev_d2h_done[0], 0), "wait d2h barrier");
        };
        auto sync_compute_to_copy = [&]() {
            check_cuda(cudaEventRecord(ev_comp_done[0], stream), "rec compute barrier");
            check_cuda(cudaStreamWaitEvent(copy_stream, ev_comp_done[0], 0), "wait compute h2d");
            check_cuda(cudaStreamWaitEvent(d2h_stream, ev_comp_done[0], 0), "wait compute d2h");
        };

        // Helper: capture DFlash2 taps for layer `il_tap` from `h_ptr` of chunk `ck`.
        auto capture_taps = [&](std::uint32_t il_tap, const SpanChunk& ck, const float* h_ptr) {
            if (!spine) { return; }
            const int tap_idx = spine_tap_after[il_tap];
            if (tap_idx < 0) { return; }
            if (tap_len > 0 && ck.off + ck.len > tap_from) {
                const int s0       = std::max(0, tap_from - ck.off);
                const int sn       = ck.len - s0;
                const float* src_h = h_ptr + std::int64_t(s0) * 4 * H;
                kernels::f32_to_bf16(src_h, static_cast<__nv_bfloat16*>(d_spine_tap_bf16.p),
                                     std::int64_t(sn) * 4 * H, stream);
                const std::size_t dst_off =
                    (std::size_t(tap_idx) * std::size_t(tap_len) +
                     std::size_t(ck.off + s0 - tap_from)) * tap_row_b;
                check_cuda(cudaMemcpyAsync(taps_host + dst_off, d_spine_tap_bf16.p,
                                           std::size_t(sn) * tap_row_b, cudaMemcpyDeviceToHost,
                                           stream), "span tap D2H");
            }
            if (mid_tap_len > 0 && ck.off < mid_ckpt_rel && ck.off + ck.len > mid_tap_from) {
                const int ms0      = std::max(0, mid_tap_from - ck.off);
                const int ms1      = std::min(ck.len, mid_ckpt_rel - ck.off);
                const int msn      = ms1 - ms0;
                const float* src_h = h_ptr + std::int64_t(ms0) * 4 * H;
                kernels::f32_to_bf16(src_h, static_cast<__nv_bfloat16*>(d_spine_tap_bf16.p),
                                     std::int64_t(msn) * 4 * H, stream);
                const std::size_t dst_off =
                    (std::size_t(tap_idx) * std::size_t(mid_tap_len) +
                     std::size_t(ck.off + ms0 - mid_tap_from)) * tap_row_b;
                check_cuda(cudaMemcpyAsync(mid_taps_host + dst_off, d_spine_tap_bf16.p,
                                           std::size_t(msn) * tap_row_b, cudaMemcpyDeviceToHost,
                                           stream), "span mid tap D2H");
            }
        };

        // Helper: apply Pass C of previous MoE layer (il-1) onto `h_ptr` of chunk `ck`.
        auto apply_prev_moe_post = [&](std::uint32_t prev_il, const SpanChunk& ck, float* h_ptr) {
            const auto& prev_pl = layers[prev_il];
            float* moe_y_ck     = d_moe_y + std::int64_t(ck.off) * H;
            if (prev_pl.effort_steer != nullptr) {
                kernels::add_effort_steer(moe_y_ck, prev_pl.effort_steer,
                                          static_cast<const float*>(d_effort_alphas.p), ck.len, H,
                                          stream);
            }
            kernels::hc_post_inplace(h_ptr, moe_y_ck,
                                     d_ffn_post + std::int64_t(ck.off) * 4,
                                     d_ffn_comb + std::int64_t(ck.off) * 16, ck.len, H, stream);
            capture_taps(prev_il, ck, h_ptr);
        };

        // Helper: FFN pre-norm + router (shared expert runs span-batched once per layer at Pass B!).
        auto run_moe_prep_router = [&](const PreparedLayer& pl, const SpanChunk& ck,
                                       const float* h_ptr, bool d2h_h_after_pre, int buf_idx) {
            float* post_ck = d_ffn_post + std::int64_t(ck.off) * 4;
            float* comb_ck = d_ffn_comb + std::int64_t(ck.off) * 16;
            auto* x_ck     = d_moe_x + std::int64_t(ck.off) * H;
            auto* ids_ck   = d_route_ids + std::int64_t(ck.off) * K;
            auto* wt_ck    = d_route_wt + std::int64_t(ck.off) * K;

            kernels::hc_pre_norm(h_ptr, pl.hc_ffn_fn, pl.hc_ffn_scale, pl.hc_ffn_base,
                                 pl.ffn_norm, ck.len, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                 cfg.mhc_magnitude, post_ck, comb_ck, x_ck,
                                 static_cast<float*>(d_norm_f32.p), stream);
            if (d2h_h_after_pre && !h_res) {
                check_cuda(cudaEventRecord(ev_comp_done[buf_idx], stream), "rec comp done");
                check_cuda(cudaStreamWaitEvent(d2h_stream, ev_comp_done[buf_idx], 0), "d2h wait");
                check_cuda(cudaMemcpyAsync(h_host + std::size_t(ck.off) * row_bytes, h_ptr,
                                           std::size_t(ck.len) * row_bytes,
                                           cudaMemcpyDeviceToHost, d2h_stream), "span h D2H");
                check_cuda(cudaEventRecord(ev_d2h_done[buf_idx], d2h_stream), "rec d2h done");
            }
            auto sc    = phase_arena->scope();
            auto* r_lg = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * E * 4).data);
            kernels::gemm_f32(E, ck.len, H, pl.router,
                              static_cast<const float*>(d_norm_f32.p), r_lg, stream);
            ExpertRouteBias held_bias{};
            if (options.expert_route_bias != 0.0F && options.expert_route_bias_prompts) {
                held_bias = delivery->route_bias(std::size_t(pl.moe_idx),
                                                 options.expert_route_bias);
            }
            kernels::route_sigmoid_bias(r_lg, pl.router_bias, ck.len, E, K,
                                        cfg.routed_scaling_factor, ids_ck, wt_ck, stream,
                                        held_bias);
        };

        // Helper: triple-buffered, dual-DMA full-duplex chunk pass over chunks[c_begin .. c_end).
        // Compute (buf[i%3]), D2H on d2h_stream (buf[(i-1)%3]), and H2D on copy_stream (buf[(i+1)%3])
        // run 100% simultaneously (~11 GB/s bidirectional PCIe Gen3 x8)!
        auto run_chunked_h_range = [&](int c_begin, int c_end, bool need_d2h, auto&& body_fn) {
            const int cnt = c_end - c_begin;
            if (cnt <= 0) { return; }
            if (h_res) {
                // The hidden state lives in the bank: each chunk is processed in place, no PCIe.
                for (int ci = c_begin; ci < c_end; ++ci) {
                    (void)body_fn(ci, chunks[ci],
                                  d_h_res + std::int64_t(chunks[ci].off) * 4 * H, 0);
                }
                return;
            }
            sync_compute_to_copy();
            for (int pre = 0; pre < std::min(3, cnt); ++pre) {
                const auto& pck = chunks[c_begin + pre];
                check_cuda(cudaMemcpyAsync(d_h_buf[pre],
                                           h_host + std::size_t(pck.off) * row_bytes,
                                           std::size_t(pck.len) * row_bytes,
                                           cudaMemcpyHostToDevice, copy_stream), "span h H2D pre");
                check_cuda(cudaEventRecord(ev_h2d_done[pre], copy_stream), "rec h2d pre");
            }
            for (int i = 0; i < cnt; ++i) {
                const int ci = c_begin + i;
                const int b  = i % 3;
                check_cuda(cudaStreamWaitEvent(stream, ev_h2d_done[b], 0), "wait h2d");
                const bool d2h_issued_inside = body_fn(ci, chunks[ci], d_h_buf[b], b);
                if (!d2h_issued_inside) {
                    check_cuda(cudaEventRecord(ev_comp_done[b], stream), "rec comp");
                    if (need_d2h) {
                        check_cuda(cudaStreamWaitEvent(d2h_stream, ev_comp_done[b], 0), "d2h wait");
                        check_cuda(cudaMemcpyAsync(h_host + std::size_t(chunks[ci].off) * row_bytes,
                                                   d_h_buf[b],
                                                   std::size_t(chunks[ci].len) * row_bytes,
                                                   cudaMemcpyDeviceToHost, d2h_stream), "span h D2H");
                        check_cuda(cudaEventRecord(ev_d2h_done[b], d2h_stream), "rec d2h");
                    }
                }
                if (i + 3 < cnt) {
                    const auto& nck = chunks[ci + 3];
                    check_cuda(cudaStreamWaitEvent(copy_stream,
                                                   need_d2h ? ev_d2h_done[b] : ev_comp_done[b], 0),
                               "h2d wait buf free");
                    check_cuda(cudaMemcpyAsync(d_h_buf[b],
                                               h_host + std::size_t(nck.off) * row_bytes,
                                               std::size_t(nck.len) * row_bytes,
                                               cudaMemcpyHostToDevice, copy_stream), "span h H2D");
                    check_cuda(cudaEventRecord(ev_h2d_done[b], copy_stream), "rec h2d");
                }
            }
            sync_copy_to_compute();
        };
        auto run_chunked_h_pass = [&](bool need_d2h, auto&& body_fn) {
            run_chunked_h_range(0, n_chunks, need_d2h, body_fn);
        };

        // Helper: Pass B streaming span-grouped MoE with 4-slot async H2D ring!
        std::vector<const void*> res_gu(std::size_t(E), nullptr);
        std::vector<const void*> res_dn(std::size_t(E), nullptr);
        std::vector<int> exp_cnt(std::size_t(E), 0);
        std::vector<int> exp_off(std::size_t(E + 1), 0);
        std::vector<int> exp_cur(std::size_t(E), 0);
        std::vector<int> res_list;
        std::vector<int> miss_list;
        res_list.reserve(std::size_t(E));
        miss_list.reserve(std::size_t(E));

        auto run_moe_pass_b = [&](const PreparedLayer& pl, std::uint32_t il_b) {
            const int pairs = S * K;
            auto* h_ids     = static_cast<std::int32_t*>(h_route_ids_pin->data());
            auto* h_wt      = static_cast<float*>(h_route_wt_pin->data());
            auto* h_gtok    = static_cast<std::int32_t*>(h_grp_tok_pin->data());
            auto* h_gwt     = static_cast<float*>(h_grp_wt_pin->data());

            check_cuda(cudaMemcpyAsync(h_ids, d_route_ids, std::size_t(pairs) * 4,
                                       cudaMemcpyDeviceToHost, stream), "route ids D2H");
            check_cuda(cudaMemcpyAsync(h_wt, d_route_wt, std::size_t(pairs) * 4,
                                       cudaMemcpyDeviceToHost, stream), "route wt D2H");
            check_cuda(ninfer::wait_for_stream(stream), "route D2H sync");

            std::fill(exp_cnt.begin(), exp_cnt.end(), 0);
            for (int p = 0; p < pairs; ++p) {
                const int e = h_ids[p];
                if (e >= 0 && e < E) { exp_cnt[std::size_t(e)]++; }
            }
            if (delivery) { delivery->record_prompt_hits(std::size_t(pl.moe_idx), exp_cnt); }
            exp_off[0] = 0;
            for (int e = 0; e < E; ++e) {
                exp_off[std::size_t(e + 1)] = exp_off[std::size_t(e)] + exp_cnt[std::size_t(e)];
                exp_cur[std::size_t(e)]     = exp_off[std::size_t(e)];
            }
            for (int t = 0; t < S; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int p = t * K + k;
                    const int e = h_ids[p];
                    if (e >= 0 && e < E) {
                        const int pos = exp_cur[std::size_t(e)]++;
                        h_gtok[pos]   = t;
                        h_gwt[pos]    = h_wt[p];
                    }
                }
            }
            check_cuda(cudaMemcpyAsync(d_grp_tok, h_gtok, std::size_t(pairs) * 4,
                                       cudaMemcpyHostToDevice, stream), "grp tok H2D");
            check_cuda(cudaMemcpyAsync(d_grp_wt, h_gwt, std::size_t(pairs) * 4,
                                       cudaMemcpyHostToDevice, stream), "grp wt H2D");

            delivery->resident_expert_ptrs(std::size_t(pl.moe_idx), res_gu, res_dn);
            const auto& bank = model.expert_banks()[std::size_t(pl.moe_idx)];
            res_list.clear();
            miss_list.clear();
            for (int e = 0; e < E; ++e) {
                if (exp_cnt[std::size_t(e)] == 0) { continue; }
                if (res_gu[std::size_t(e)] != nullptr && res_dn[std::size_t(e)] != nullptr) {
                    res_list.push_back(e);
                } else {
                    miss_list.push_back(e);
                }
            }

            // Experts this layer's Pass A already copied into the prefetch pool.  They are a PREFIX of
            // miss_list (candidates are the lowest non-resident expert ids), so consuming them first and
            // the ring after keeps the legacy order: shared, resident ascending, misses ascending.
            const bool pf_here = pf_on && pf.layer() == int(il_b);
            const int pf_lead  = pf_here ? pf.leading(miss_list) : 0;

            const bool can_mmq_gu = gguf::has_matrix_kernel(pl.exp_gu_ggml) &&
                                    ((2 * W_moe) % 128 == 0) && (H % 512 == 0);
            const bool use_mmq    = can_mmq_gu;
            const auto plan_gu    = can_mmq_gu
                                        ? gguf::moe_matrix_activation(pl.exp_gu_ggml, H, false)
                                        : gguf::MoeMatrixActivation{};

            // Span-batched FP16-TC shared expert: initializes d_moe_y[0..S) in 16 batches (for 32K)
            // with 1x weight dequantization per layer and ZERO per-chunk GPU syncs, while
            // overlapping with copy_stream prefetching the first 4 missing ring experts!
            const int W_sh = int(cfg.shared_intermediate());
            const bool can_sh_f16 = (!pl.shared_gate.is_bf16 && !pl.shared_up.is_bf16 &&
                                     !pl.shared_down.is_bf16 && W_sh <= W_moe);
            auto run_shared_span_exact = [&]() {
                for (const auto& ck : chunks) {
                    auto sc       = phase_arena->scope();
                    auto* sh_gate = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * W_sh * 4).data);
                    auto* sh_up   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * W_sh * 4).data);
                    auto* sh_mid  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * W_sh * 2).data);
                    const auto* x_ck = d_moe_x + std::int64_t(ck.off) * H;
                    project_f32(pl.shared_gate, x_ck, ck.len, sh_gate);
                    project_f32(pl.shared_up, x_ck, ck.len, sh_up);
                    kernels::situ_dense(sh_gate, sh_up, ck.len, W_sh, cfg.situ_beta,
                                        cfg.situ_linear_beta, sh_mid, stream);
                    project_f32(pl.shared_down, sh_mid, ck.len, d_moe_y + std::int64_t(ck.off) * H);
                }
            };
            auto run_shared_span_f16 = [&](int* ovf) {
                if (!can_sh_f16) {
                    run_shared_span_exact();
                    return;
                }
                __half* w_sh_g = d_w_gu16;
                __half* w_sh_u = d_w_gu16 + std::size_t(W_sh) * H;
                __half* w_sh_d = d_w_dn16;
                gguf::dequantize_rows(pl.shared_gate.ggml, pl.shared_gate.w.qdata,
                                      pl.shared_gate.row_bytes, H, nullptr, W_sh, w_sh_g, H,
                                      stream);
                gguf::dequantize_rows(pl.shared_up.ggml, pl.shared_up.w.qdata,
                                      pl.shared_up.row_bytes, H, nullptr, W_sh, w_sh_u, H,
                                      stream);
                gguf::dequantize_rows(pl.shared_down.ggml, pl.shared_down.w.qdata,
                                      pl.shared_down.row_bytes, W_sh, nullptr, H, w_sh_d, W_sh,
                                      stream);
                for (int bo = 0; bo < S; bo += kExpBatch) {
                    const int cur_n = std::min(kExpBatch, S - bo);
                    kernels::bf16_to_f16_checked(d_moe_x + std::int64_t(bo) * H, d_x_exp16,
                                                 std::int64_t(cur_n) * H, ovf, stream);
                    float* sh_g = d_gu_f32;
                    float* sh_u = d_gu_f32 + std::size_t(cur_n) * W_sh;
                    kernels::gemm_f16_f32(W_sh, cur_n, H, w_sh_g, d_x_exp16, sh_g, stream);
                    kernels::gemm_f16_f32(W_sh, cur_n, H, w_sh_u, d_x_exp16, sh_u, stream);
                    kernels::situ_dense_f16(sh_g, sh_u, cur_n, W_sh, cfg.situ_beta,
                                            cfg.situ_linear_beta, d_mid_f16, stream);
                    kernels::gemm_f16_f32(H, cur_n, W_sh, w_sh_d, d_mid_f16,
                                          d_moe_y + std::int64_t(bo) * H, stream);
                }
            };

            // Hybrid MMQ Q6_K gate_up (k=2560, 0 dequant, IMMA) + FP16-TC Q8_0 down (k=1088, exact!)
            auto compute_expert = [&](const void* gu_ptr, const void* dn_ptr, int off, int cnt,
                                      bool force_mmq, int* ovf) {
                if (force_mmq) {
                    gguf::dequantize_rows(pl.exp_dn_ggml, dn_ptr, pl.exp_dn_rb, W_moe, nullptr, H,
                                          d_w_dn16, W_moe, stream);
                    for (int bo = 0; bo < cnt; bo += kExpBatch) {
                        const int cur_n = std::min(kExpBatch, cnt - bo);
                        gguf::MoeRouting gu_routing{};
                        gu_routing.sorted = d_grp_tok + off + bo;
                        gguf::quantize_moe_matrix_activation(plan_gu, d_moe_x, gu_routing, cur_n, 1,
                                                             d_act_mmq, stream);
                        gguf::matrix_product(pl.exp_gu_ggml, gu_ptr, pl.exp_gu_rb, 2 * W_moe, H,
                                             d_act_mmq, cur_n, d_gu_f32, 2 * W_moe,
                                             d_gguf_fixup.p, stream, false);
                        kernels::situ_interleaved_f16(d_gu_f32, cur_n, W_moe, cfg.situ_beta,
                                                      cfg.situ_linear_beta, d_mid_f16, stream);
                        kernels::gemm_f16_f32(H, cur_n, W_moe, d_w_dn16, d_mid_f16, d_dn_f32,
                                              stream);
                        kernels::scatter_add_weighted_f32(d_moe_y, d_dn_f32, d_grp_tok + off + bo,
                                                          d_grp_wt + off + bo, cur_n, H, stream);
                    }
                    return;
                }
                gguf::dequantize_rows(pl.exp_gu_ggml, gu_ptr, pl.exp_gu_rb, H, nullptr, 2 * W_moe,
                                      d_w_gu16, H, stream);
                gguf::dequantize_rows(pl.exp_dn_ggml, dn_ptr, pl.exp_dn_rb, W_moe, nullptr, H,
                                      d_w_dn16, W_moe, stream);
                for (int bo = 0; bo < cnt; bo += kExpBatch) {
                    const int cur_n = std::min(kExpBatch, cnt - bo);
                    kernels::gather_rows_bf16_to_f16(d_moe_x, d_grp_tok + off + bo, cur_n, H,
                                                     d_x_exp16, ovf, stream);
                    kernels::gemm_f16_f32(2 * W_moe, cur_n, H, d_w_gu16, d_x_exp16, d_gu_f32,
                                          stream);
                    kernels::situ_interleaved_f16(d_gu_f32, cur_n, W_moe, cfg.situ_beta,
                                                  cfg.situ_linear_beta, d_mid_f16, stream);
                    kernels::gemm_f16_f32(H, cur_n, W_moe, d_w_dn16, d_mid_f16, d_dn_f32, stream);
                    kernels::scatter_add_weighted_f32(d_moe_y, d_dn_f32, d_grp_tok + off + bo,
                                                      d_grp_wt + off + bo, cur_n, H, stream);
                }
            };

            auto run_ring = [&](bool force_mmq, bool run_shared_f16_inside, int* ovf, bool use_pf) {
                const int n_pf = (use_pf && pf_here) ? pf_lead : 0;
                const int M    = int(miss_list.size()) - n_pf;
                auto ring_expert = [&](int mi) { return miss_list[std::size_t(n_pf + mi)]; };
                // Ensure zero-tail memsets / prior stream work complete before copy_stream writes ring.
                sync_compute_to_copy();
                // Prefill up to kExpRingSlots on copy_stream while GPU runs shared + resident experts!
                for (int mi = 0; mi < std::min(kExpRingSlots, M); ++mi) {
                    const int e     = ring_expert(mi);
                    const auto& bls = bank.delivery.experts[std::size_t(e)];
                    check_cuda(cudaMemcpyAsync(ring_gu[mi], bls[0].pinned, bls[0].bytes,
                                               cudaMemcpyHostToDevice, copy_stream), "ring gu pre");
                    check_cuda(cudaMemcpyAsync(ring_dn[mi], bls[1].pinned, bls[1].bytes,
                                               cudaMemcpyHostToDevice, copy_stream), "ring dn pre");
                    check_cuda(cudaEventRecord(ev_ring_copied[mi], copy_stream), "rec ring pre");
                }
                if (run_shared_f16_inside) { run_shared_span_f16(ovf); }

                // Compute persistent VRAM cache experts FIRST (overlaps initial 4-slot H2D!).
                if (!res_list.empty()) {
                    for (const int e : res_list) {
                        compute_expert(res_gu[std::size_t(e)], res_dn[std::size_t(e)],
                                       exp_off[std::size_t(e)], exp_cnt[std::size_t(e)],
                                       force_mmq, ovf);
                    }
                }

                // Experts prefetched during Pass A: landed (or landing) in the pool, consumed in miss order.
                for (int k = 0; k < n_pf; ++k) {
                    const int e    = miss_list[std::size_t(k)];
                    const int slot = pf.slot_of(e);
                    pf.wait_ready(slot);
                    compute_expert(pf.gu(slot), pf.dn(slot), exp_off[std::size_t(e)],
                                   exp_cnt[std::size_t(e)], force_mmq, ovf);
                }
                if (n_pf > 0) { pf.note_used(n_pf); }

                // Stream non-resident experts through 4-slot async ring!
                if (M > 0) {
                    for (int mi = 0; mi < M; ++mi) {
                        const int slot = mi % kExpRingSlots;
                        const int e    = ring_expert(mi);
                        check_cuda(cudaStreamWaitEvent(stream, ev_ring_copied[slot], 0),
                                   "wait ring copied");
                        compute_expert(ring_gu[slot], ring_dn[slot],
                                       exp_off[std::size_t(e)], exp_cnt[std::size_t(e)],
                                       force_mmq, ovf);
                        check_cuda(cudaEventRecord(ev_ring_done[slot], stream), "rec ring done");
                        if (mi + kExpRingSlots < M) {
                            const int next_e = ring_expert(mi + kExpRingSlots);
                            const auto& bls  = bank.delivery.experts[std::size_t(next_e)];
                            check_cuda(cudaStreamWaitEvent(copy_stream, ev_ring_done[slot], 0),
                                       "copy wait ring done");
                            check_cuda(cudaMemcpyAsync(ring_gu[slot], bls[0].pinned,
                                                       bls[0].bytes, cudaMemcpyHostToDevice,
                                                       copy_stream), "ring gu H2D");
                            check_cuda(cudaMemcpyAsync(ring_dn[slot], bls[1].pinned,
                                                       bls[1].bytes, cudaMemcpyHostToDevice,
                                                       copy_stream), "ring dn H2D");
                            check_cuda(cudaEventRecord(ev_ring_copied[slot], copy_stream),
                                       "rec ring copied");
                        }
                    }
                }
                // Every prefetch copy of this layer (consumed or not) lands before later compute work, so the
                // next layer's Pass A may overlay the pool-adjacent regions and refill the slots; the host
                // sync that follows (read_overflow) then covers them too.
                if (use_pf && pf_here) { pf.end_layer(); }
                sync_copy_to_compute();
            };

            reset_overflow();
            run_ring(use_mmq, /*run_shared_f16_inside=*/true, overflow_dev(), /*use_pf=*/true);
            if (read_overflow() && can_mmq_gu) {
                // Rare FP16 activation overflow (> 65504): replay shared in exact BF16 + MMQ gate_up.
                // The prefetched slots may already be refilled for the next layer: the replay streams
                // every miss through the ring, exactly as before.
                run_shared_span_exact();
                run_ring(/*force_mmq=*/true, /*run_shared_f16_inside=*/false, nullptr, /*use_pf=*/false);
            }
        };

        // Helper: pre-convert an RDA layer's 4 tiny BF16 weights to FP16 ONCE per layer (2.27 MiB).
        auto prep_rda_fp16 = [&](const PreparedLayer& pl, RdaFp16Weights& out) -> bool {
            if (!pl.rda_f_a.is_bf16 || !pl.rda_f_b.is_bf16 || !pl.rda_beta.is_bf16 ||
                !pl.rda_rda.is_bf16) {
                return false;
            }
            reset_overflow();
            int* ovf = overflow_dev();
            kernels::bf16_to_f16_checked(pl.rda_f_a.bf16, d_rda_w_fa,
                                         std::int64_t(cfg.rda_time_step_rank) * H, ovf, stream);
            kernels::bf16_to_f16_checked(pl.rda_f_b.bf16, d_rda_w_fb,
                                         std::int64_t(cfg.rda_dim()) * cfg.rda_time_step_rank, ovf,
                                         stream);
            kernels::bf16_to_f16_checked(pl.rda_beta.bf16, d_rda_w_beta,
                                         std::int64_t(cfg.rda_num_heads) * H, ovf, stream);
            kernels::bf16_to_f16_checked(pl.rda_rda.bf16, d_rda_w_rda,
                                         std::int64_t(cfg.rda_num_heads) * H, ovf, stream);
            out = {d_rda_w_fa, d_rda_w_fb, d_rda_w_beta, d_rda_w_rda, ovf, d_rda_wy_ws, d_rda_s_bak};
            return true;
        };

        // =====================================================================
        // Step 1: Fused Embed + Layer 0 (RDA + Dense MLP) -> async D2H to h_host
        // =====================================================================
        {
            const auto& pl0 = layers[0];
            RdaFp16Weights rda0_f16{};
            const RdaFp16Weights* rda0_ptr = prep_rda_fp16(pl0, rda0_f16) ? &rda0_f16 : nullptr;
            // Layer 1's experts start flowing while layer 0 computes.
            pf_begin(1);
            for (int ci = 0; ci < n_chunks; ++ci) {
                const auto& ck = chunks[ci];
                const int b    = ci % 3;
                if (!h_res && ci >= 3) {
                    check_cuda(cudaStreamWaitEvent(stream, ev_d2h_done[b], 0), "l0 wait d2h");
                }
                pf_pump(false);
                upload_span_chunk(ck.off, ck.len);
                float* h_ptr = h_res ? d_h_res + std::int64_t(ck.off) * 4 * H : d_h_buf[b];
                if (token_embedding.is_bf16) {
                    kernels::gather_bf16_to_f32(token_embedding.bf16,
                                                static_cast<const std::int32_t*>(d_tokens.p),
                                                ck.len, H, std::int64_t(4) * H, h_ptr, stream);
                } else {
                    gguf::dequantize_rows(token_embedding.ggml, token_embedding.w.qdata,
                                          token_embedding.row_bytes, H,
                                          static_cast<const std::int32_t*>(d_tokens.p), ck.len,
                                          h_ptr, std::int64_t(4) * H, stream);
                }
                kernels::expand_streams(h_ptr, ck.len, 4, H, stream);
                kernels::hc_pre_norm(h_ptr, pl0.hc_attn_fn, pl0.hc_attn_scale, pl0.hc_attn_base,
                                     pl0.input_norm, ck.len, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                     cfg.mhc_magnitude, static_cast<float*>(d_hc_post.p),
                                     static_cast<float*>(d_hc_comb.p),
                                     static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                     static_cast<float*>(d_norm_f32.p), stream);
                const int mid_off = (mid_ckpt_pos != 0 && ck.off < mid_ckpt_rel &&
                                     mid_ckpt_rel <= ck.off + ck.len)
                                        ? (mid_ckpt_rel - ck.off)
                                        : -1;
                run_rda_attention_chunk(pl0, seq, ck.len,
                                        static_cast<const __nv_bfloat16*>(d_norm_bf16.p),
                                        static_cast<float*>(d_sub_out.p), true, false, mid_off,
                                        rda0_ptr);
                kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                         static_cast<const float*>(d_hc_post.p),
                                         static_cast<const float*>(d_hc_comb.p), ck.len, H,
                                         stream);
                kernels::hc_pre_norm(h_ptr, pl0.hc_ffn_fn, pl0.hc_ffn_scale, pl0.hc_ffn_base,
                                     pl0.ffn_norm, ck.len, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                     cfg.mhc_magnitude, static_cast<float*>(d_hc_post.p),
                                     static_cast<float*>(d_hc_comb.p),
                                     static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                     static_cast<float*>(d_norm_f32.p), stream);
                {
                    auto sc       = phase_arena->scope();
                    auto* m_gate  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * cfg.intermediate_size * 4).data);
                    auto* m_up    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * cfg.intermediate_size * 4).data);
                    auto* m_mid16 = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * cfg.intermediate_size * 2).data);
                    project_f32(pl0.mlp_gate, static_cast<const __nv_bfloat16*>(d_norm_bf16.p),
                                ck.len, m_gate);
                    project_f32(pl0.mlp_up, static_cast<const __nv_bfloat16*>(d_norm_bf16.p),
                                ck.len, m_up);
                    kernels::situ_dense(m_gate, m_up, ck.len, int(cfg.intermediate_size),
                                        cfg.situ_beta, cfg.situ_linear_beta, m_mid16, stream);
                    project_f32(pl0.mlp_down, m_mid16, ck.len, static_cast<float*>(d_sub_out.p));
                }
                kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                         static_cast<const float*>(d_hc_post.p),
                                         static_cast<const float*>(d_hc_comb.p), ck.len, H,
                                         stream);
                capture_taps(0, ck, h_ptr);
                if (h_res) { continue; }
                check_cuda(cudaEventRecord(ev_comp_done[b], stream), "l0 rec comp");
                check_cuda(cudaStreamWaitEvent(d2h_stream, ev_comp_done[b], 0), "l0 d2h wait");
                check_cuda(cudaMemcpyAsync(h_host + std::size_t(ck.off) * row_bytes, h_ptr,
                                           std::size_t(ck.len) * row_bytes,
                                           cudaMemcpyDeviceToHost, d2h_stream), "l0 h D2H");
                check_cuda(cudaEventRecord(ev_d2h_done[b], d2h_stream), "l0 rec d2h");
            }
            if (!h_res) { sync_copy_to_compute(); }
        }

        // =====================================================================
        // Step 2: MoE Layers 1 .. 23 (fused Pass C[il-1] + Pass A[il] -> Pass B)
        // =====================================================================
        for (std::uint32_t il = 1; il + 1 < cfg.num_hidden_layers; ++il) {
            const auto& pl    = layers[il];
            const bool has_pc = (il > 1);
            if (il > 1) { pf_begin(il); } // layer 1 began during Step 1
            if (!pl.is_mla) {
                RdaFp16Weights rda_f16{};
                const RdaFp16Weights* rda_ptr = prep_rda_fp16(pl, rda_f16) ? &rda_f16 : nullptr;
                // Fused Pass C[il-1] + RDA Attention + FFN Pre + Router (triple-buffered dual-DMA!)
                run_chunked_h_pass(/*need_d2h=*/true, [&](int, const SpanChunk& ck, float* h_ptr,
                                                          int b) -> bool {
                    pf_pump(false);
                    upload_span_chunk(ck.off, ck.len);
                    if (has_pc) { apply_prev_moe_post(il - 1, ck, h_ptr); }
                    kernels::hc_pre_norm(h_ptr, pl.hc_attn_fn, pl.hc_attn_scale,
                                         pl.hc_attn_base, pl.input_norm, ck.len, H, cfg.mhc_eps,
                                         cfg.rms_norm_eps, cfg.mhc_magnitude,
                                         static_cast<float*>(d_hc_post.p),
                                         static_cast<float*>(d_hc_comb.p),
                                         static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                         static_cast<float*>(d_norm_f32.p), stream);
                    const int mid_off = (mid_ckpt_pos != 0 && ck.off < mid_ckpt_rel &&
                                         mid_ckpt_rel <= ck.off + ck.len)
                                            ? (mid_ckpt_rel - ck.off)
                                            : -1;
                    run_rda_attention_chunk(pl, seq, ck.len,
                                            static_cast<const __nv_bfloat16*>(d_norm_bf16.p),
                                            static_cast<float*>(d_sub_out.p), true, false, mid_off,
                                            rda_ptr);
                    kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                             static_cast<const float*>(d_hc_post.p),
                                             static_cast<const float*>(d_hc_comb.p), ck.len, H,
                                             stream);
                    run_moe_prep_router(pl, ck, h_ptr, /*d2h_h_after_pre=*/true, b);
                    return true;
                });
                run_moe_pass_b(pl, il);
            } else {
                // MLA layers: convert W_kb, W_vb, mla_q_a, mla_kv_a_mqa ONCE per layer, then
                // process in slices of <= kMlaSubSpan (4096) keeping exact FP32 d_mla_h in VRAM
                // across Sub-pass 1 -> 2 -> 3 (cutting MLA h_span PCIe traffic in HALF!).
                const int sub_chunks_per_slice = std::max(1, kMlaSubSpan / chunk);
                const bool qa_is_gguf          = !pl.mla_q_a.is_bf16;
                if (qa_is_gguf) {
                    gguf::dequantize_rows(pl.mla_q_a.ggml, pl.mla_q_a.w.qdata, pl.mla_q_a.row_bytes,
                                          H, nullptr, q_lora, d_w_qa16, H, stream);
                }
                reset_overflow();
                int* ovf      = overflow_dev();
                bool kv_w_ok  = pl.mla_k_b.is_bf16 && pl.mla_v_b.is_bf16;
                bool kva_w_ok = pl.mla_kv_a_mqa.is_bf16;
                if (kv_w_ok) {
                    kernels::bf16_to_f16_checked(pl.mla_k_b.bf16, d_w_kb16,
                                                 std::int64_t(n_h) * kv_lora * qk_n, ovf, stream);
                    kernels::bf16_to_f16_checked(pl.mla_v_b.bf16, d_w_vb16,
                                                 std::int64_t(n_h) * v_dim * kv_lora, ovf, stream);
                }
                if (kva_w_ok) {
                    kernels::bf16_to_f16_checked(pl.mla_kv_a_mqa.bf16, d_w_kva16,
                                                 std::int64_t(kv_lora + qk_e) * H, ovf, stream);
                }
                if ((kv_w_ok || kva_w_ok) && read_overflow()) {
                    kv_w_ok  = false;
                    kva_w_ok = false;
                }

                // A complete KV block expands to the same K/V in every Q slice of this layer, so its
                // non-finite scan (check_f16_finite, two 42 MB reads per block) runs once: in the
                // first slice that covers it. `scanned_upto` is the end of the KV blocks a slice
                // without any overflow has scanned; the first slice that overflows (for any reason)
                // clears `scan_trusted` and every later slice scans again, exactly as before.
                int scanned_upto = 0;
                bool scan_trusted = true;

                for (int c_beg = 0; c_beg < n_chunks; c_beg += sub_chunks_per_slice) {
                    const int c_end  = std::min(n_chunks, c_beg + sub_chunks_per_slice);
                    const int q_base = chunks[c_beg].off;
                    const int q_len  = (chunks[c_end - 1].off + chunks[c_end - 1].len) - q_base;
                    reset_overflow();

                    // MLA Sub-pass 1: pre-queue ALL <= 8 async H2D chunks on copy_stream upfront
                    // so PCIe streams continuously while GPU runs Pass C[il-1] + Q/KV proj!
                    // (With the resident hidden state the slice is already in place: d_mla_h aliases it.)
                    float* const mla_h_base =
                        h_res ? d_h_res + std::int64_t(q_base) * 4 * H : d_mla_h;
                    if (!h_res) { sync_compute_to_copy(); }
                    const int scnt = c_end - c_beg;
                    for (int i = 0; i < scnt && !h_res; ++i) {
                        const auto& ck    = chunks[c_beg + i];
                        const int loc_off = ck.off - q_base;
                        float* h_dst      = mla_h_base + std::int64_t(loc_off) * 4 * H;
                        check_cuda(cudaMemcpyAsync(h_dst, h_host + std::size_t(ck.off) * row_bytes,
                                                   std::size_t(ck.len) * row_bytes,
                                                   cudaMemcpyHostToDevice, copy_stream),
                                   "mla s1 H2D");
                        check_cuda(cudaEventRecord(ev_h2d_done[i % kMaxMlaSliceEv], copy_stream),
                                   "mla s1 rec");
                    }
                    for (int i = 0; i < scnt; ++i) {
                        const auto& ck    = chunks[c_beg + i];
                        const int loc_off = ck.off - q_base;
                        float* h_dst      = mla_h_base + std::int64_t(loc_off) * 4 * H;
                        if (!h_res) {
                            check_cuda(cudaStreamWaitEvent(stream, ev_h2d_done[i % kMaxMlaSliceEv], 0),
                                       "mla s1 wait");
                        }
                        pf_pump(true);
                        upload_span_chunk(ck.off, ck.len);
                        if (has_pc) { apply_prev_moe_post(il - 1, ck, h_dst); }
                        auto* cur_ck  = d_mla_cur + std::int64_t(loc_off) * H;
                        auto* post_ck = d_mla_post + std::int64_t(loc_off) * 4;
                        auto* comb_ck = d_mla_comb + std::int64_t(loc_off) * 16;
                        kernels::hc_pre_norm(h_dst, pl.hc_attn_fn, pl.hc_attn_scale,
                                             pl.hc_attn_base, pl.input_norm, ck.len, H,
                                             cfg.mhc_eps, cfg.rms_norm_eps, cfg.mhc_magnitude,
                                             post_ck, comb_ck, cur_ck,
                                             static_cast<float*>(d_norm_f32.p), stream);
                        auto sc      = phase_arena->scope();
                        auto* m_qa   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * q_lora * 4).data);
                        auto* m_qa16 = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * q_lora * 2).data);
                        auto* m_qb   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * (qk_n + qk_e) * 4).data);
                        auto* m_kva  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * (kv_lora + qk_e) * 4).data);
                        __half* x16  = nullptr;
                        if (qa_is_gguf || kva_w_ok) {
                            x16 = static_cast<__half*>(
                                phase_arena->alloc_bytes(std::size_t(ck.len) * H * 2).data);
                            kernels::bf16_to_f16_checked(cur_ck, x16, std::int64_t(ck.len) * H,
                                                         ovf, stream);
                        }
                        if (qa_is_gguf) {
                            kernels::gemm_f16_f32(q_lora, ck.len, H, d_w_qa16, x16, m_qa, stream);
                        } else {
                            project_f32(pl.mla_q_a, cur_ck, ck.len, m_qa, ovf);
                        }
                        kernels::rms_rows(m_qa, q_lora, q_lora, ck.len, pl.mla_q_a_norm,
                                          cfg.mla_latent_norm_eps, m_qa16, nullptr, stream);
                        project_f32(pl.mla_q_b, m_qa16, ck.len, m_qb);
                        kernels::scatter_q_head_major_f16(m_qb, loc_off, ck.len, q_len, n_h,
                                                          qk_n, qk_e, d_mla_qnope, d_mla_qex,
                                                          ovf, stream);
                        if (kva_w_ok) {
                            kernels::gemm_f16_f32(kv_lora + qk_e, ck.len, H, d_w_kva16, x16,
                                                  m_kva, stream);
                        } else {
                            project_f32(pl.mla_kv_a_mqa, cur_ck, ck.len, m_kva);
                        }
                        kernels::kv_norm_append_bf16(
                            m_kva, pl.mla_kv_a_norm, ck.len, kv_lora, qk_e,
                            cfg.mla_latent_norm_eps,
                            static_cast<const std::int32_t*>(d_positions.p), nullptr, int(seq),
                            mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride, stream);
                    }
                    if (!h_res) { sync_copy_to_compute(); }

                    // MLA Sub-pass 2: Unabsorbed sm_75 Flash-MLA for slice [q_base, q_base + q_len)
                    bool mla_ovf = false;
                    const int tot_kv_slice = int(base_pos) + q_base + q_len;
                    if (kv_w_ok) {
                        const __nv_bfloat16* kv_seq_ptr =
                            mla_kv[pl.mla_idx].ptr + std::int64_t(seq) * mla_kv_seq_stride;
                        const int tot_kv  = tot_kv_slice;
                        const float scale = 1.0F / std::sqrt(float(cfg.qk_head_dim()));
                        for (int kv_b = 0; kv_b < tot_kv; kv_b += kSpanSkv) {
                            const int cur_kv = std::min(kSpanSkv, tot_kv - kv_b);
                            kernels::extract_mla_kv_f16(kv_seq_ptr, kv_b, cur_kv, kv_lora, qk_e,
                                                        d_ckv16, d_kex16, ovf, stream);
                            kernels::mla_expand_kv_f16(n_h, cur_kv, kv_lora, qk_n, d_w_kb16,
                                                       d_w_vb16, d_ckv16, d_knope16, d_v16,
                                                       stream);
                            if (!(scan_trusted && kv_b + cur_kv <= scanned_upto)) {
                                kernels::check_f16_finite(d_knope16,
                                                          std::int64_t(n_h) * cur_kv * qk_n, ovf,
                                                          stream);
                                kernels::check_f16_finite(d_v16,
                                                          std::int64_t(n_h) * cur_kv * v_dim, ovf,
                                                          stream);
                            }
                            kernels::mla_unabs_prefill_sm75(
                                {d_mla_qnope, d_mla_qex, d_knope16, d_kex16, d_v16, d_mla_o,
                                 d_mla_m, d_mla_l, n_h, q_len, cur_kv, int(base_pos) + q_base,
                                 kv_b, scale, kv_b == 0, kv_b + cur_kv >= tot_kv},
                                stream);
                        }
                        mla_ovf = read_overflow();
                    } else {
                        mla_ovf = true;
                    }
                    if (mla_ovf) {
                        scan_trusted = false;
                    } else {
                        scanned_upto = std::max(scanned_upto, (tot_kv_slice / kSpanSkv) * kSpanSkv);
                    }

                    // MLA Sub-pass 3: reads d_mla_h DIRECTLY from VRAM (ZERO H2D!), applies MLA
                    // hc_post + FFN pre + router, and overlaps async D2H -> h_host on d2h_stream!
                    for (int i = 0; i < scnt; ++i) {
                        const auto& ck      = chunks[c_beg + i];
                        const int loc_off   = ck.off - q_base;
                        float* h_ptr        = mla_h_base + std::int64_t(loc_off) * 4 * H;
                        const auto* cur_ck  = d_mla_cur + std::int64_t(loc_off) * H;
                        const auto* post_ck = d_mla_post + std::int64_t(loc_off) * 4;
                        const auto* comb_ck = d_mla_comb + std::int64_t(loc_off) * 16;
                        pf_pump(true);
                        upload_span_chunk(ck.off, ck.len);
                        if (!mla_ovf) {
                            auto sc      = phase_arena->scope();
                            auto* m_gate = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * v_dim * 4).data);
                            auto* m_g16  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * v_dim * 2).data);
                            project_f32(pl.mla_gate, cur_ck, ck.len, m_gate);
                            kernels::mla_gate_mul_head_major(d_mla_o, loc_off, ck.len, q_len,
                                                             n_h, v_dim, m_gate, m_g16, stream);
                            project_f32(pl.mla_output, m_g16, ck.len,
                                        static_cast<float*>(d_sub_out.p));
                        } else {
                            // Exact BF16 absorbed fallback (also re-writes exact KV if kva_w_ok overflowed).
                            auto sc       = phase_arena->scope();
                            auto* m_qa    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * q_lora * 4).data);
                            auto* m_qa16  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * q_lora * 2).data);
                            auto* m_qb    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * (qk_n + qk_e) * 4).data);
                            auto* m_kva   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * (kv_lora + qk_e) * 4).data);
                            auto* m_qnope = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * qk_n * 2).data);
                            auto* m_qex   = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * qk_e * 2).data);
                            auto* m_qabs  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * kv_lora * 4).data);
                            auto* m_qpack = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * (kv_lora + qk_e) * 2).data);
                            auto* m_lat   = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * kv_lora * 2).data);
                            auto* m_v     = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * v_dim * 4).data);
                            auto* m_gate  = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * v_dim * 4).data);
                            auto* m_g16   = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(ck.len) * n_h * v_dim * 2).data);
                            void* deq_buf = (!pl.mla_k_b.is_bf16 || !pl.mla_v_b.is_bf16)
                                                ? phase_arena->alloc_bytes(std::size_t(n_h) * kv_lora * qk_n * 2).data
                                                : nullptr;
                            project_f32(pl.mla_kv_a_mqa, cur_ck, ck.len, m_kva);
                            kernels::kv_norm_append_bf16(
                                m_kva, pl.mla_kv_a_norm, ck.len, kv_lora, qk_e,
                                cfg.mla_latent_norm_eps,
                                static_cast<const std::int32_t*>(d_positions.p), nullptr, int(seq),
                                mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride, stream);
                            project_f32(pl.mla_q_a, cur_ck, ck.len, m_qa);
                            kernels::rms_rows(m_qa, q_lora, q_lora, ck.len, pl.mla_q_a_norm,
                                              cfg.mla_latent_norm_eps, m_qa16, nullptr, stream);
                            project_f32(pl.mla_q_b, m_qa16, ck.len, m_qb);
                            kernels::split_q_nope_extra(m_qb, ck.len, n_h, qk_n, qk_e, m_qnope,
                                                        m_qex, stream);
                            const __nv_bfloat16* kb_bf16 = head_weights_bf16(pl.mla_k_b, deq_buf);
                            kernels::batched_head_gemm_bf16_f32(ck.len, n_h, kv_lora, qk_n, m_qnope,
                                                                kb_bf16, m_qabs, stream);
                            kernels::pack_q_absorbed_bf16(m_qabs, m_qex, ck.len, n_h, kv_lora, qk_e,
                                                          m_qpack, stream);
                            kernels::mla_attention_bf16(
                                {m_qpack, ck.len, n_h, kv_lora, qk_e,
                                 static_cast<const std::int32_t*>(d_positions.p), nullptr, int(seq),
                                 mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride,
                                 1.0F / std::sqrt(float(cfg.qk_head_dim())), 1, nullptr, m_lat},
                                stream);
                            const __nv_bfloat16* vb_bf16 = head_weights_bf16(pl.mla_v_b, deq_buf);
                            kernels::batched_head_gemm_bf16_f32(ck.len, n_h, v_dim, kv_lora, m_lat,
                                                                vb_bf16, m_v, stream);
                            project_f32(pl.mla_gate, cur_ck, ck.len, m_gate);
                            kernels::mla_gate_mul(m_v, m_gate, ck.len, n_h * v_dim, m_g16, stream);
                            project_f32(pl.mla_output, m_g16, ck.len,
                                        static_cast<float*>(d_sub_out.p));
                        }
                        kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                                 post_ck, comb_ck, ck.len, H, stream);
                        run_moe_prep_router(pl, ck, h_ptr, /*d2h_h_after_pre=*/true, i % 3);
                    }
                    if (!h_res) { sync_copy_to_compute(); }
                }
                run_moe_pass_b(pl, il);
            }
        }

        // =====================================================================
        // Step 3: Final Layer (Layer 24) fast path: Pass C[23] + KV append for all S tokens;
        // full Layer 24 MLA + MoE + head ONLY for the trailing `logit_rows` (usually 0 or 1)!
        // =====================================================================
        {
            const std::uint32_t last_il = cfg.num_hidden_layers - 1;
            const auto& pl_last         = layers[last_il];
            const int lrows             = int(logit_rows);
            const int logit_start       = S - lrows;
            bool last_kva_f16           = pl_last.is_mla && pl_last.mla_kv_a_mqa.is_bf16;
            if (last_kva_f16) {
                reset_overflow();
                kernels::bf16_to_f16_checked(pl_last.mla_kv_a_mqa.bf16, d_w_kva16,
                                             std::int64_t(kv_lora + qk_e) * H, overflow_dev(),
                                             stream);
                if (read_overflow()) { last_kva_f16 = false; }
            }
            // `redo_pc`: apply Pass C[last_il - 1] to h.  A streamed span re-reads h from the host on a replay,
            // so it applies it again; a resident span updated h in place the first time and must not.
            auto run_last_kv = [&](bool use_f16, bool redo_pc) {
                if (use_f16) { reset_overflow(); }
                run_chunked_h_pass(/*need_d2h=*/false, [&](int, const SpanChunk& ck, float* h_ptr,
                                                           int) -> bool {
                    upload_span_chunk(ck.off, ck.len);
                    if (last_il > 1 && redo_pc) { apply_prev_moe_post(last_il - 1, ck, h_ptr); }
                    if (lrows > 0 && ck.off + ck.len > logit_start) {
                        const int s0       = std::max(0, logit_start - ck.off);
                        const int sn       = ck.len - s0;
                        const float* src_h = h_ptr + std::int64_t(s0) * 4 * H;
                        check_cuda(cudaMemcpyAsync(
                                       h_host + std::size_t(ck.off + s0 - logit_start) * row_bytes,
                                       src_h, std::size_t(sn) * row_bytes, cudaMemcpyDeviceToHost,
                                       stream), "final layer h tail D2H");
                    }
                    if (pl_last.is_mla) {
                        kernels::hc_pre_norm(h_ptr, pl_last.hc_attn_fn, pl_last.hc_attn_scale,
                                             pl_last.hc_attn_base, pl_last.input_norm, ck.len,
                                             H, cfg.mhc_eps, cfg.rms_norm_eps,
                                             cfg.mhc_magnitude,
                                             static_cast<float*>(d_hc_post.p),
                                             static_cast<float*>(d_hc_comb.p),
                                             static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                             static_cast<float*>(d_norm_f32.p), stream);
                        auto sc   = phase_arena->scope();
                        auto* kva = static_cast<float*>(
                            phase_arena->alloc_bytes(std::size_t(ck.len) * (kv_lora + qk_e) * 4)
                                .data);
                        if (use_f16) {
                            auto* x16 = static_cast<__half*>(
                                phase_arena->alloc_bytes(std::size_t(ck.len) * H * 2).data);
                            kernels::bf16_to_f16_checked(
                                static_cast<const __nv_bfloat16*>(d_norm_bf16.p), x16,
                                std::int64_t(ck.len) * H, overflow_dev(), stream);
                            kernels::gemm_f16_f32(kv_lora + qk_e, ck.len, H, d_w_kva16, x16,
                                                  kva, stream);
                        } else {
                            project_f32(pl_last.mla_kv_a_mqa,
                                        static_cast<const __nv_bfloat16*>(d_norm_bf16.p),
                                        ck.len, kva);
                        }
                        kernels::kv_norm_append_bf16(
                            kva, pl_last.mla_kv_a_norm, ck.len, kv_lora, qk_e,
                            cfg.mla_latent_norm_eps,
                            static_cast<const std::int32_t*>(d_positions.p), nullptr, int(seq),
                            mla_kv[pl_last.mla_idx].ptr, mla_kv_seq_stride, stream);
                    }
                    return false;
                });
            };
            run_last_kv(last_kva_f16, true);
            if (last_kva_f16 && read_overflow()) { run_last_kv(false, !h_res); }

            // Return bank 0 to ExpertDelivery before running narrow Layer 24 tail (uses persistent cache!).
            check_cuda(ninfer::wait_for_stream(stream), "span release bank sync");
            loan_guard.release();

            if (lrows > 0) {
                upload_span_chunk(logit_start, lrows, /*from_host=*/true); // the bank is no longer ours
                check_cuda(cudaMemcpyAsync(d_h.p, h_host, std::size_t(lrows) * row_bytes,
                                           cudaMemcpyHostToDevice, stream), "final layer h tail H2D");
                const auto [splits, _] = mla_splits_for(base_pos + std::uint32_t(logit_start), lrows);
                (void)run_layer_step(seq, last_il, lrows, lrows, lrows > 8, false, splits,
                                     /*store_tap=*/false, int(base_pos + std::uint32_t(logit_start)));
                run_final_head(lrows, lrows, 0);
            }
        }

        if (tun.stats) {
            const auto& ps = pf.stats();
            std::fprintf(stderr,
                         "raon1 span: S=%d h=%s prefetch=%s pool=%d slots (%.1f MiB each) experts issued %llu "
                         "used %llu over %llu layers\n",
                         S, h_res ? "resident" : "streamed", pf_on ? "on" : "off",
                         pf_on ? pool_geo.slots : 0, double(slot_b) / 1048576.0,
                         static_cast<unsigned long long>(pf_on ? ps.issued : 0),
                         static_cast<unsigned long long>(pf_on ? ps.used : 0),
                         static_cast<unsigned long long>(pf_on ? ps.layers : 0));
        }

        // =====================================================================
        // Step 4: Commit DFlash2 taps (mid-span checkpoint into lane 1 first, then lane 0!)
        // =====================================================================
        if (mid_ckpt_pos != 0) {
            if (spine) {
                // Preserve pre-span [base_pos - 2048, base_pos) cyclic history in lane 1 before
                // committing mid-span taps ending at mid_ckpt_pos!
                spine->copy_lane(spine->lane(seq, 0), spine->lane(seq, 1), stream);
                for (int off = 0; off < mid_tap_len; off += chunk) {
                    const int n = std::min(chunk, mid_tap_len - off);
                    for (int ti = 0; ti < n_taps; ++ti) {
                        const std::size_t src_off =
                            (std::size_t(ti) * std::size_t(mid_tap_len) + std::size_t(off)) *
                            tap_row_b;
                        check_cuda(cudaMemcpyAsync(d_spine_tap_bf16.p, mid_taps_host + src_off,
                                                   std::size_t(n) * tap_row_b,
                                                   cudaMemcpyHostToDevice, stream),
                                   "span mid tap H2D");
                        Tensor tap_rows(d_spine_tap_bf16.p, DType::BF16, {4 * H, n, 1, 1});
                        spine->store_tap(std::uint32_t(ti), tap_rows, 0, stream);
                    }
                    spine->commit(spine->lane(seq, 1),
                                  base_pos + std::uint32_t(mid_tap_from + off), 0,
                                  std::uint32_t(n), stream);
                }
            }
            st.ckpt_pos          = mid_ckpt_pos;
            st.ckpt_effort_alpha = st.effort_alpha;
            st.ckpt_lora         = st.lora_key;
            st.has_ckpt          = true;
            st.mid_ckpt_ready    = true;
            st.pending_mid_ckpt  = 0;
        }
        if (spine && tap_len > 0) {
            for (int off = 0; off < tap_len; off += chunk) {
                const int n = std::min(chunk, tap_len - off);
                for (int ti = 0; ti < n_taps; ++ti) {
                    const std::size_t src_off =
                        (std::size_t(ti) * std::size_t(tap_len) + std::size_t(off)) *
                        tap_row_b;
                    check_cuda(cudaMemcpyAsync(d_spine_tap_bf16.p, taps_host + src_off,
                                               std::size_t(n) * tap_row_b,
                                               cudaMemcpyHostToDevice, stream),
                               "span tap H2D");
                    Tensor tap_rows(d_spine_tap_bf16.p, DType::BF16, {4 * H, n, 1, 1});
                    spine->store_tap(std::uint32_t(ti), tap_rows, 0, stream);
                }
                spine->commit(spine->lane(seq, 0), base_pos + std::uint32_t(tap_from + off), 0,
                              std::uint32_t(n), stream);
            }
        }
    }

    // Core single-sequence forward body (prefill, decode, or speculative verify).
    void run_single_seq(std::uint32_t seq, int T, int logit_rows, bool is_prefill, bool is_verify,
                        int splits_override, int logit_dst_row = 0) {
        const int H        = int(cfg.hidden_size);
        const int base_pos = is_prefill ? int(seqs[seq].position) : -1;
        auto* h_ptr        = static_cast<float*>(d_h.p);
        if (token_embedding.is_bf16) {
            kernels::gather_bf16_to_f32(token_embedding.bf16,
                                        static_cast<const std::int32_t*>(d_tokens.p), T, H,
                                        std::int64_t(4) * H, h_ptr, stream);
        } else {
            gguf::dequantize_rows(token_embedding.ggml, token_embedding.w.qdata,
                                  token_embedding.row_bytes, H,
                                  static_cast<const std::int32_t*>(d_tokens.p), T, h_ptr,
                                  std::int64_t(4) * H, stream);
        }
        kernels::expand_streams(h_ptr, T, 4, H, stream);
        pending_hc.valid = false; // a step that threw leaves nothing for this one
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            if (!run_layer_step(seq, il, T, logit_rows, is_prefill, is_verify, splits_override,
                                /*store_tap=*/true, base_pos, /*defer_post=*/true)) {
                break;
            }
        }
        if (pending_hc.valid) { // not reachable for the last layer; kept so h is never left half-updated
            kernels::hc_post_tail(pending_hc.in, h_ptr, static_cast<const float*>(d_hc_post.p),
                                  static_cast<const float*>(d_hc_comb.p), T, H, stream);
            pending_hc.valid = false;
        }
        run_final_head(T, logit_rows, logit_dst_row);
    }

    void upload_step_meta(const std::int32_t* toks, const std::int32_t* pos, const float* alphas,
                          int T) {
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + max_T;
        auto* h_alp = reinterpret_cast<float*>(h_pos + max_T);
        std::memcpy(h_tok, toks, std::size_t(T) * 4);
        std::memcpy(h_pos, pos, std::size_t(T) * 4);
        std::memcpy(h_alp, alphas, std::size_t(T) * 4);
        check_cuda(cudaMemcpyAsync(d_tokens.p, h_tok, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream), "upload tokens");
        check_cuda(cudaMemcpyAsync(d_positions.p, h_pos, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream), "upload positions");
        check_cuda(cudaMemcpyAsync(d_effort_alphas.p, h_alp, std::size_t(T) * 4,
                                   cudaMemcpyHostToDevice, stream), "upload effort alphas");
    }

    void ensure_mla_kv(std::uint32_t seq, std::uint32_t positions) {
        for (auto& kv : mla_kv) { kv.ensure(seq, positions, delivery.get(), stream); }
    }

    // The drafter commits a plain step left for later (Executor::defer_drafter_commits), made now:
    // the parked taps come back flush_chunk columns at a time to the columns a commit graph reads
    // and go in as commit(.., flush_chunk). A commit of up to eight columns takes the vector
    // kernels, which give every column the bits of a commit of that column alone (the verify
    // path's own premise; test_q8_0_vector_columns_alone), so at the default the ring holds what
    // one commit per step would have written. Call before the pass whose taps sit in columns
    // [0, max_verify_w): the staging columns are those.
    void flush_drafter_commits(std::uint32_t seq) {
        SeqState& st = seqs[seq];
        if (st.spine_pending == 0 || !spine) { return; }
        const std::uint32_t lane = spine->lane(seq, 0);
        for (std::uint32_t off = 0; off < st.spine_pending; off += flush_chunk) {
            const std::uint32_t n = std::min(flush_chunk, st.spine_pending - off);
            spine->move_features(pending_base + off, 0, n, stream);
            spine->commit(lane, st.spine_pending_pos + off, 0, n, stream);
        }
        stat_drafter_flushes.fetch_add(1, std::memory_order_relaxed);
        stat_drafter_flush_columns.fetch_add(st.spine_pending, std::memory_order_relaxed);
        st.spine_pending = 0;
    }

    // The tap column a decode pass left in column 0 kept for a later commit of `position`.
    void park_drafter_commit(SeqState& st) {
        if (st.spine_pending != 0 && st.spine_pending_pos + st.spine_pending != st.position) {
            // Parked positions are always the run just before this one (any other call that moves
            // a sequence commits them first); a break would leave a hole in the drafter's context,
            // which costs drafts their quality and no output its exactness. Start the run again.
            std::fprintf(stderr, "raon1: parked drafter commits %u+%u do not meet position %u; dropped\n",
                         st.spine_pending_pos, st.spine_pending, st.position);
            st.spine_pending = 0;
        }
        spine->move_features(0, pending_base + st.spine_pending, 1, stream);
        if (st.spine_pending == 0) { st.spine_pending_pos = st.position; }
        ++st.spine_pending;
        stat_drafter_deferred.fetch_add(1, std::memory_order_relaxed);
    }

    [[nodiscard]] ImageShape image_shape() const {
        return ImageShape{
            .mla_layers      = std::uint32_t(mla_layers.size()),
            .mla_row_bytes   = std::uint64_t(cfg.mla_kv_width()) * sizeof(__nv_bfloat16),
            .rda_state_bytes = rda_layers.size() * rda_s_elems * sizeof(float),
            .rda_conv_bytes  = rda_layers.size() * rda_conv_elems * sizeof(float),
        };
    }

    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const {
        return image_shape().context_bytes(positions);
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        return image_shape().state_bytes() + context_bytes(position) +
               (spine ? spine->image_bytes(position) : 0);
    }

    // Copies a sequence's state, or its checkpoint's, between the device and the host pages of an
    // image (save: device to host), in the order of image_layout.h: with --host-cache-sharing the
    // MLA rows of the whole blocks come first, block after block, so an image's leading pages are
    // those of every other image of the same sequence state; pages before `first_page` are the
    // store's shared ones, held already, and are neither read nor written.
    // Ported/adapted from iamwavecut/ninfer-all@4dd9a2934 src/models/inkling2/executor.cpp copy_image
    // (Apache-2.0).
    void copy_image(std::uint32_t sequence, std::uint32_t position, bool checkpoint, bool save,
                    std::span<std::byte* const> pages, std::size_t page_bytes,
                    std::size_t first_page = 0) {
        if (page_bytes == 0 || position > options.max_context ||
            pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("raon1: invalid context image");
        }
        std::size_t at = 0;
        const auto transfer = [&](void* pointer, std::size_t bytes) {
            auto* device = static_cast<std::byte*>(pointer);
            while (bytes > 0) {
                const std::size_t page   = at / page_bytes;
                const std::size_t within = at % page_bytes;
                const std::size_t take   = std::min(bytes, page_bytes - within);
                if (page >= first_page) {
                    std::byte* host = pages[page] + within;
                    if (save) {
                        check_cuda(cudaMemcpyAsync(host, device, take, cudaMemcpyDeviceToHost, stream),
                                   "save_image D2H");
                    } else {
                        check_cuda(cudaMemcpyAsync(device, host, take, cudaMemcpyHostToDevice, stream),
                                   "load_image H2D");
                    }
                }
                device += take;
                at += take;
                bytes -= take;
            }
        };
        const auto& st       = seqs.at(sequence);
        const auto live_slot = std::size_t(st.rda_live_slot) * options.sequences + sequence;
        walk_image(image_shape(), position, options.image_blocks, [&](const ImageRun& run) {
            switch (run.part) {
            case ImagePart::MlaRows: {
                auto& kv = mla_kv.at(run.layer);
                transfer(reinterpret_cast<std::byte*>(kv.ptr) +
                             std::size_t(sequence) * kv.seq_stride_bytes + run.offset,
                         run.bytes);
                break;
            }
            case ImagePart::RdaState:
                transfer(checkpoint ? rda_s_ckpt[sequence].p : rda_s_slots[live_slot].p, run.bytes);
                break;
            case ImagePart::RdaConv:
                transfer(checkpoint ? rda_conv_ckpt[sequence].p : rda_conv_live[sequence].p,
                         run.bytes);
                break;
            }
        });
        if (spine) {
            spine->copy_image(spine->lane(sequence, checkpoint ? 1 : 0), position, transfer);
        }
    }

    // WP9: whether a forward() call of `T` tokens takes the short-prompt hybrid path.
    [[nodiscard]] bool short_prompt_applies(int T) const noexcept {
        return short_width != 0 && cpu_experts != nullptr && delivery != nullptr && T > 8 &&
               T <= std::max(short_cfg.max_tokens, short_width);
    }

    // WP9: a prompt-sized call (9..short_cfg.max_tokens tokens) as one hybrid call, or as equal pieces of at
    // most short_width tokens: the matrix attention path with the routed experts on the vector kernels
    // and the CPU's share of the misses (moe_hybrid in run_layer_step). The caller has checked the
    // context limit, grown the logits buffer and the KV caches for the whole call, and handled a mid-call
    // checkpoint. The DFlash2 taps commit per piece on the whole call's window, as one call commits them.
    void run_short_prompt(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::uint32_t logit_rows, std::uint32_t state_at) {
        auto& st         = seqs.at(sequence);
        const int T      = int(tokens.size());
        const auto parts = plan_short_prompt(T, int(logit_rows), short_width);
        const std::int64_t end =
            state_at == 0 ? std::int64_t(st.position) + T : std::int64_t(state_at);
        const ShortCallScope scope(short_call, true);
        bool first = true;
        for (const auto& part : parts) {
            // upload_step_meta reuses one pinned staging buffer: the previous piece must have read it.
            if (!first) { check_cuda(ninfer::wait_for_stream(stream), "short prompt piece sync"); }
            first = false;
            std::vector<std::int32_t> pos(std::size_t(part.count));
            std::vector<float> alphas(std::size_t(part.count), st.effort_alpha);
            for (int i = 0; i < part.count; ++i) { pos[std::size_t(i)] = int(st.position) + i; }
            upload_step_meta(tokens.data() + part.first, pos.data(), alphas.data(), part.count);
            const auto [splits, unused] = mla_splits_for(st.position, part.count);
            (void)unused;
            run_single_seq(sequence, part.count, part.logit_rows, true, false, splits,
                           part.logit_dst);
            if (spine) {
                const int from = int(std::clamp<std::int64_t>(
                    end - std::int64_t(spine->window()) - std::int64_t(st.position), 0, part.count));
                if (from < part.count) {
                    spine->commit(spine->lane(sequence, 0), st.position + std::uint32_t(from),
                                  std::uint32_t(from), std::uint32_t(part.count - from), stream);
                }
            }
            st.position += std::uint32_t(part.count);
        }
    }

    static std::pair<int, std::uint32_t> mla_splits_for(std::uint32_t, int T) noexcept {
        // 1 CTA = (token-tile, split) across all 40 heads: on Turing sm_75 (30 SMs),
        // T=1 uses MT3 Bc=32 with 30 splits (1 CTA/SM) and T=2..8 uses Bc=16 with 12 splits; the rows
        // of a verify call are cut into 16/32/64-row CTAs by the schedule in kernels.cu
        // (mla_verify_schedule: wave filling, bit-exact for any tiling), never by changing the split
        // count, which would reorder the FP32 merge.
        // Splits depends ONLY on T (zero position buckets -> no CUDA graph duplication).
        if (T <= 1) { return {30, 0U}; }
        if (T <= 8) { return {12, 0U}; }
        return {1, 0U};
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, std::move(options))) {}

Executor::~Executor() {
    if (impl_ && impl_->delivery) {
        try {
            check_cuda(ninfer::wait_for_stream(impl_->stream), "dtor sync");
        } catch (...) {}
        impl_->graphs.clear();
    }
}

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    ExecutorMemory out;
    out.kv_grows = impl_->kv_grows;
    for (const auto& kv : impl_->mla_kv) {
        out.kv_bytes += kv.bytes;
        out.kv_backed_bytes += kv.backed_bytes();
    }
    for (const auto& b : impl_->rda_s_slots) { out.kv_bytes += b.bytes; out.kv_backed_bytes += b.bytes; }
    for (const auto& b : impl_->rda_conv_live) { out.kv_bytes += b.bytes; out.kv_backed_bytes += b.bytes; }
    for (const auto& b : impl_->rda_s_ckpt) { out.kv_bytes += b.bytes; out.kv_backed_bytes += b.bytes; }
    for (const auto& b : impl_->rda_conv_ckpt) { out.kv_bytes += b.bytes; out.kv_backed_bytes += b.bytes; }
    out.workspace_bytes = impl_->ws_bytes;
    if (impl_->spine) { out.drafter_bytes = impl_->spine->device_bytes(); }
    if (impl_->delivery) { out.experts = impl_->delivery->memory(); }
    return out;
}

ExecutorMemory Executor::rank_memory(std::size_t rank) const {
    if (rank != 0) { throw std::out_of_range("raon1 executor: single rank"); }
    return memory();
}

void Executor::reset(std::uint32_t sequence, bool) {
    auto& st = impl_->seqs.at(sequence);
    impl_->image_floors.lower(sequence, 0);
    st.position           = 0;
    st.effort_alpha       = 0.0F;
    st.lora_key           = {};
    st.has_pending_verify = false;
    st.verify_w           = 0;
    st.has_ckpt           = false;
    st.pending_mid_ckpt   = 0;
    st.mid_ckpt_ready     = false;
    st.rda_live_slot      = 0;
    st.spine_pending      = 0;
    const std::size_t s_bytes = impl_->rda_layers.size() * impl_->rda_s_elems * sizeof(float);
    check_cuda(cudaMemsetAsync(impl_->rda_s_slots[sequence].p, 0, s_bytes, impl_->stream),
               "reset rda state");
    check_cuda(cudaMemsetAsync(impl_->rda_conv_live[sequence].p, 0,
                               impl_->rda_conv_live[sequence].bytes, impl_->stream),
               "reset rda conv");
    if (impl_->kv_grows) {
        check_cuda(ninfer::wait_for_stream(impl_->stream), "reset unmap sync");
    }
    for (auto& kv : impl_->mla_kv) { kv.release(sequence); }
    if (impl_->kv_grows && impl_->delivery) { (void)impl_->delivery->grow_cache(); }
}

void Executor::set_effort_alpha(std::uint32_t sequence, float alpha) {
    impl_->seqs.at(sequence).effort_alpha = alpha;
}

float Executor::effort_alpha(std::uint32_t sequence) const {
    return impl_->seqs.at(sequence).effort_alpha;
}

void Executor::set_lora(std::uint32_t sequence, std::span<const float> scales,
                        std::array<std::uint64_t, 2> key) {
    auto& st        = impl_->seqs.at(sequence);
    st.lora_key     = key;
    st.effort_alpha = scales.empty() ? decode_effort_alpha(key) : scales[0];
}

std::array<std::uint64_t, 2> Executor::lora_key(std::uint32_t sequence) const {
    return impl_->seqs.at(sequence).lora_key;
}

void Executor::idle_rebalance() {
    if (impl_->delivery) { (void)impl_->delivery->idle_rebalance(); }
}

void Executor::prompt_phase(bool active, std::uint32_t reused, std::uint32_t total) {
    if (impl_->delivery) { impl_->delivery->prompt_phase(active, reused, total); }
}

std::uint64_t Executor::context_bytes(std::uint32_t positions) const {
    return impl_->context_bytes(positions);
}

std::uint32_t Executor::backed_positions(std::uint32_t sequence) const {
    return impl_->mla_kv.empty() ? 0 : impl_->mla_kv.front().backed.at(sequence);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->seqs.at(sequence).position;
}

void Executor::warm_up() {
    if (impl_->delivery) {
        impl_->delivery->drain();
        impl_->delivery->prime(impl_->options.expert_profile ? &*impl_->options.expert_profile
                                                             : nullptr);
        std::lock_guard lock(impl_->expert_stats_mutex);
        impl_->expert_startup_stats = impl_->delivery->stats();
    }
    if (impl_->spine) { impl_->spine->prepare(impl_->stream); }
    check_cuda(ninfer::wait_for_stream(impl_->stream), "warm_up sync");
}

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
}

ExpertDeliveryStats Executor::expert_stats() const {
    if (!impl_->delivery) { return {}; }
    std::lock_guard lock(impl_->expert_stats_mutex);
    return impl_->delivery->stats() - impl_->expert_startup_stats;
}

ExpertRouteCounts Executor::expert_totals() const {
    return impl_->delivery ? impl_->delivery->totals() : ExpertRouteCounts{};
}

std::string Executor::expert_cpu_description() const {
    if (!impl_->delivery) { return std::string(); }
    std::string out = impl_->delivery->cpu_description();
    // WP9: said once in the startup line, so a run shows whether the short-prompt hybrid is on.
    if (!out.empty() && impl_->short_width != 0) {
        out += ", prompts of 9 to " +
               std::to_string(std::max(impl_->short_cfg.max_tokens, impl_->short_width)) +
               " tokens on the vector kernels (NINFER_RAON_SHORT_HYBRID=0 turns that off)";
    }
    return out;
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->delivery ? std::max(impl_->options.prefill_chunk, Impl::kPromptSpanTokens)
                           : impl_->options.prefill_chunk;
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::uint32_t state_at) {
    const int T = int(tokens.size());
    if (T <= 0) { return; }
    auto& st = impl_->seqs.at(sequence);
    if (st.position + std::uint32_t(T) > impl_->options.max_context) {
        throw std::invalid_argument("raon1 forward: context overflow");
    }
    impl_->flush_drafter_commits(sequence);
    impl_->ensure_logits_cap(int(logit_rows));
    impl_->ensure_mla_kv(sequence, st.position + std::uint32_t(T));
    if (T > int(impl_->options.prefill_chunk)) {
        if (logit_rows > std::uint32_t(T % int(impl_->options.prefill_chunk) == 0
                                           ? int(impl_->options.prefill_chunk)
                                           : T % int(impl_->options.prefill_chunk))) {
            throw std::invalid_argument("raon1 forward span: logit_rows exceeds final chunk");
        }
        impl_->run_prompt_span(sequence, tokens, logit_rows, state_at);
        st.position += std::uint32_t(T);
        return;
    }
    if (impl_->options.checkpoints && st.pending_mid_ckpt > st.position &&
        st.pending_mid_ckpt < st.position + std::uint32_t(T)) {
        const std::uint32_t mid_pos = st.pending_mid_ckpt;
        const std::size_t n1        = std::size_t(mid_pos - st.position);
        st.pending_mid_ckpt         = 0;
        forward(sequence, tokens.subspan(0, n1), 0U, mid_pos);
        SequenceSnapshot snap{};
        snapshot(sequence, snap);
        st.mid_ckpt_ready = true;
        forward(sequence, tokens.subspan(n1), logit_rows, state_at);
        return;
    }
    if (impl_->short_prompt_applies(T)) {
        impl_->run_short_prompt(sequence, tokens, logit_rows, state_at);
        return;
    }
    std::vector<std::int32_t> pos(T);
    std::vector<float> alphas(T, st.effort_alpha);
    for (int i = 0; i < T; ++i) { pos[i] = int(st.position) + i; }
    impl_->upload_step_meta(tokens.data(), pos.data(), alphas.data(), T);
    const auto [splits, _] = Impl::mla_splits_for(st.position, T);
    impl_->run_single_seq(sequence, T, int(logit_rows), true, false, splits);
    if (impl_->spine) {
        const std::int64_t end = state_at == 0 ? std::int64_t(st.position) + T
                                               : std::int64_t(state_at);
        const int from = int(std::clamp<std::int64_t>(
            end - std::int64_t(impl_->spine->window()) - std::int64_t(st.position), 0, T));
        if (from < T) {
            impl_->spine->commit(impl_->spine->lane(sequence, 0),
                                 st.position + std::uint32_t(from), std::uint32_t(from),
                                 std::uint32_t(T - from), impl_->stream);
        }
    }
    st.position += std::uint32_t(T);
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    const std::size_t chunk = std::min<std::size_t>(impl_->options.prefill_chunk, kMaxLogitRows);
    score_chunks(tokens, chunk, {&take, first_row, 0},
                 [&](std::span<const std::int32_t> part, std::uint32_t rows) {
                     forward(sequence, part, rows);
                     return rows != 0 ? logits(rows) : Tensor{};
                 });
}

void Executor::forward_branches(std::uint32_t, std::span<const std::int32_t>,
                                std::span<const std::uint32_t>) {
    throw std::runtime_error("raon1 executor: forward_branches not used");
}

void Executor::forward_prompt_branches(std::uint32_t, std::span<const std::int32_t>,
                                       std::span<const std::int32_t>,
                                       std::span<const std::uint32_t>) {
    throw std::runtime_error("raon1 executor: forward_prompt_branches not used");
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    int out_row = 0;
    bool first_pc = true;
    for (const auto& pc : pieces) {
        const int T = int(pc.tokens.size());
        if (T <= 0) { continue; }
        if (!first_pc) { check_cuda(ninfer::wait_for_stream(impl_->stream), "forward_pieces sync"); }
        first_pc = false;
        auto& st = impl_->seqs.at(pc.sequence);
        impl_->flush_drafter_commits(pc.sequence);
        impl_->ensure_mla_kv(pc.sequence, st.position + std::uint32_t(T));
        std::vector<std::int32_t> pos(T);
        std::vector<float> alphas(T, st.effort_alpha);
        for (int i = 0; i < T; ++i) { pos[i] = int(st.position) + i; }
        impl_->upload_step_meta(pc.tokens.data(), pos.data(), alphas.data(), T);
        const auto [splits, _] = Impl::mla_splits_for(st.position, T);
        impl_->run_single_seq(pc.sequence, T, pc.logits ? 1 : 0, true, false, splits, out_row);
        if (impl_->spine) {
            impl_->spine->commit(impl_->spine->lane(pc.sequence, 0), st.position, 0,
                                 std::uint32_t(T), impl_->stream);
        }
        st.position += std::uint32_t(T);
        if (pc.logits) { ++out_row; }
    }
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    if (sequences.size() != tokens.size()) {
        throw std::invalid_argument("raon1 decode: sequences/tokens size mismatch");
    }
    // One sequence, plain-regime step: the drafter's commit of this position waits (see
    // defer_drafter_commits). Anything else commits as the step ends, after the commits left.
    const bool defer = impl_->spine && impl_->deferring && impl_->defer_commit &&
                       sequences.size() == 1 && impl_->pending_cap > 0;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        if (i > 0) { check_cuda(ninfer::wait_for_stream(impl_->stream), "decode multi-seq sync"); }
        const std::uint32_t seq = sequences[i];
        auto& st                = impl_->seqs.at(seq);
        if (st.position + 1 > impl_->options.max_context) {
            throw std::invalid_argument("raon1 decode: context overflow");
        }
        if (impl_->spine && (!defer || st.spine_pending >= impl_->pending_cap)) {
            impl_->flush_drafter_commits(seq);
        }
        impl_->ensure_mla_kv(seq, st.position + 1);
        const std::int32_t pos = int(st.position);
        const auto t_meta      = Impl::SteadyClock::now();
        impl_->upload_step_meta(&tokens[i], &pos, &st.effort_alpha, 1);
        impl_->stat_embed_gather_ns.fetch_add(
            Impl::ns_between(t_meta, Impl::SteadyClock::now()), std::memory_order_relaxed);
        const auto [splits, sb] = Impl::mla_splits_for(st.position, 1);
        if (i == 0 && sequences.size() == 1 && impl_->options.cuda_graphs) {
            const std::uint32_t key =
                (0U) | (1U << 1) | (std::uint32_t(st.rda_live_slot) << 5) | (sb << 6) | (seq << 8);
            impl_->run_graph(key, [&] {
                impl_->run_single_seq(seq, 1, 1, false, false, splits, 0);
            });
        } else {
            impl_->run_single_seq(seq, 1, 1, false, false, splits, int(i));
        }
        if (impl_->spine) {
            if (defer) {
                impl_->park_drafter_commit(st);
            } else {
                impl_->spine->commit(impl_->spine->lane(seq, 0), st.position, 0, 1, impl_->stream);
            }
        }
        st.position += 1;
    }
}

StepHostTimings Executor::step_host_timings() const noexcept {
    return StepHostTimings{
        .graph_launch_ns    = impl_->stat_graph_launch_ns.load(std::memory_order_relaxed),
        .graph_launch_calls = impl_->stat_graph_launch_calls.load(std::memory_order_relaxed),
        .eager_launch_ns    = impl_->stat_eager_launch_ns.load(std::memory_order_relaxed),
        .eager_launch_calls = impl_->stat_eager_launch_calls.load(std::memory_order_relaxed),
        .embed_gather_ns    = impl_->stat_embed_gather_ns.load(std::memory_order_relaxed),
    };
}

RoundCounters Executor::round_counters() const noexcept {
    return RoundCounters{
        .graph_captures         = impl_->stat_graph_captures.load(std::memory_order_relaxed),
        .graph_capture_ns       = impl_->stat_graph_capture_ns.load(std::memory_order_relaxed),
        .graphs_failed          = impl_->stat_graphs_failed.load(std::memory_order_relaxed),
        .commit_replays         = impl_->stat_commit_replays.load(std::memory_order_relaxed),
        .commit_eager           = impl_->stat_commit_eager.load(std::memory_order_relaxed),
        .drafter_deferred       = impl_->stat_drafter_deferred.load(std::memory_order_relaxed),
        .drafter_flushes        = impl_->stat_drafter_flushes.load(std::memory_order_relaxed),
        .drafter_flush_columns  = impl_->stat_drafter_flush_columns.load(std::memory_order_relaxed),
    };
}

// The parked taps live in columns shared by every sequence (pending_base + index), so deferral is for a
// single-sequence executor only (WP6 review S3; the live service is --max-concurrency 1).
void Executor::defer_drafter_commits(bool on) noexcept {
    impl_->deferring = on && impl_->options.sequences == 1;
}

Tensor Executor::logits(std::uint32_t rows) const {
    return Tensor(impl_->d_logits_bf16.p, DType::BF16,
                  {int(impl_->cfg.vocab_size), int(rows), 1, 1});
}

std::uint32_t Executor::draft_tokens() const noexcept {
    return impl_->spine ? impl_->options.draft_tokens : 0;
}

std::uint32_t Executor::verify_tokens() const noexcept {
    return std::max(draft_tokens(), impl_->options.lookup_tokens);
}

std::uint32_t Executor::block_drafts() const noexcept { return draft_tokens(); }

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    if (sequences.size() != 1) {
        throw std::invalid_argument("raon1 verify: currently supports concurrency 1");
    }
    const std::uint32_t seq = sequences.front();
    const std::uint32_t w   = widths.empty() ? std::uint32_t(tokens.size()) : widths.front();
    auto& st                = impl_->seqs.at(seq);
    if (w == 0 || w > impl_->max_verify_w || st.position + w > impl_->options.max_context) {
        throw std::invalid_argument("raon1 verify: invalid verify width or context overflow");
    }
    // The commits a plain step left for later come before this pass's taps take their columns.
    impl_->flush_drafter_commits(seq);
    impl_->ensure_mla_kv(seq, st.position + w);
    std::array<std::int32_t, 16> pos{};
    std::array<float, 16> alphas{};
    for (std::uint32_t i = 0; i < w; ++i) {
        pos[i]    = int(st.position + i);
        alphas[i] = st.effort_alpha;
    }
    const auto t_meta = Impl::SteadyClock::now();
    impl_->upload_step_meta(tokens.data(), pos.data(), alphas.data(), int(w));
    impl_->stat_embed_gather_ns.fetch_add(Impl::ns_between(t_meta, Impl::SteadyClock::now()),
                                          std::memory_order_relaxed);
    const auto [splits, sb] = Impl::mla_splits_for(st.position, int(w));
    if (impl_->options.cuda_graphs) {
        const std::uint32_t key =
            (1U) | (w << 1) | (std::uint32_t(st.rda_live_slot) << 5) | (sb << 6) | (seq << 8);
        impl_->run_graph(key, [&] {
            impl_->run_single_seq(seq, int(w), int(w), false, true, splits, 0);
        });
    } else {
        impl_->run_single_seq(seq, int(w), int(w), false, true, splits, 0);
    }
    st.has_pending_verify = true;
    st.verify_w           = w;
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> kept) {
    if (sequences.size() != 1 || kept.size() != 1) {
        throw std::invalid_argument("raon1 commit: expected 1 sequence");
    }
    const std::uint32_t seq = sequences.front();
    const std::uint32_t k   = kept.front();
    auto& st                = impl_->seqs.at(seq);
    if (!st.has_pending_verify || k > st.verify_w) {
        throw std::invalid_argument("raon1 commit: invalid kept count or no pending verify");
    }
    const int rda_d   = int(impl_->cfg.rda_dim());
    const int rda_h   = int(impl_->cfg.rda_num_heads);
    const int n_rda   = int(impl_->rda_layers.size());
    const int live_sl = st.rda_live_slot;
    const bool full   = k == st.verify_w;

    if (full) { st.rda_live_slot = 1 - live_sl; }
    if (k > 0) {
        // The RDA state's part of the commit: on a partial accept the recurrence replays the k
        // kept tokens from the state the verification left untouched (slot live_sl, updated in
        // place), and every accept advances the three convolution states by the kept inputs.
        const auto rda_commit = [&] {
            if (!full) {
                for (int r = 0; r < n_rda; ++r) {
                    const auto* qkvg = static_cast<const float*>(impl_->d_verify_qkvg.p) +
                                       std::size_t(r) * impl_->max_verify_w * 4 * rda_d;
                    const auto* bsrc = static_cast<const float*>(impl_->d_verify_beta.p) +
                                       std::size_t(r) * impl_->max_verify_w * rda_h;
                    float* s_ptr = impl_->rda_state_ptr(seq, live_sl, r);
                    kernels::rda_recurrence(qkvg + 0 * std::size_t(impl_->max_verify_w) * rda_d,
                                            qkvg + 1 * std::size_t(impl_->max_verify_w) * rda_d,
                                            qkvg + 2 * std::size_t(impl_->max_verify_w) * rda_d,
                                            qkvg + 3 * std::size_t(impl_->max_verify_w) * rda_d,
                                            bsrc, s_ptr, nullptr, s_ptr, int(k), rda_h,
                                            impl_->stream);
                }
            }
            if (impl_->commit_graph) {
                // One launch for the 3 x n_rda states: set (layer * 3 + qkv) is the conv state
                // rda_conv_ptr(seq, layer, qkv) with its raw inputs `max_verify_w * rda_d` apart.
                kernels::rda_conv_commit_sets(
                    impl_->rda_conv_ptr(seq, 0, 0),
                    static_cast<const float*>(impl_->d_verify_raw_qkv.p), int(k), rda_d,
                    std::int64_t(impl_->max_verify_w) * rda_d, 3 * n_rda, impl_->stream);
            } else {
                for (int r = 0; r < n_rda; ++r) {
                    const auto* raw = static_cast<const float*>(impl_->d_verify_raw_qkv.p) +
                                      std::size_t(r) * impl_->max_verify_w * 3 * rda_d;
                    for (int qkv = 0; qkv < 3; ++qkv) {
                        kernels::rda_conv_commit(
                            impl_->rda_conv_ptr(seq, r, qkv),
                            raw + std::size_t(qkv) * impl_->max_verify_w * rda_d, int(k), rda_d,
                            impl_->stream);
                    }
                }
            }
        };
        if (impl_->commit_graph && impl_->options.cuda_graphs) {
            // One graph per (partial, slot, k, sequence): the pointers and k are baked in.
            const std::uint32_t key = (1U << 30) | (full ? 0U : (1U << 29) | (std::uint32_t(live_sl) << 5)) |
                                      (k << 1) | (seq << 8);
            impl_->run_graph(key, rda_commit, /*step=*/false);
        } else {
            rda_commit();
            impl_->stat_commit_eager.fetch_add(1, std::memory_order_relaxed);
        }
        if (impl_->spine) {
            impl_->spine->commit(impl_->spine->lane(seq, 0), st.position, 0, k, impl_->stream);
        }
        st.position += k;
    }
    st.has_pending_verify = false;
    st.verify_w           = 0;
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::uint32_t k,
                     std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> configs,
                     std::span<const std::int32_t>) {
    if (!impl_->spine) { throw std::logic_error("raon1 draft: DFlash2 not enabled"); }
    std::vector<std::uint32_t> lanes(sequences.size());
    std::vector<std::uint32_t> positions(sequences.size());
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        // The proposal reads the context the plain steps since the last one left uncommitted.
        impl_->flush_drafter_commits(sequences[i]);
        lanes[i]     = impl_->spine->lane(sequences[i], 0);
        positions[i] = impl_->seqs.at(sequences[i]).position;
    }
    impl_->spine->draft(lanes, anchors, positions, k, drafts, confidence, impl_->stream, configs);
}

Executor::ProposalPlanes Executor::proposal_planes() const noexcept {
    if (!impl_->spine) { return {}; }
    const auto planes = impl_->spine->proposal_planes(0);
    return {.ids = planes.ids, .q = planes.q, .steps = planes.steps, .serial = planes.serial};
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    auto& st = impl_->seqs.at(sequence);
    if (!impl_->options.checkpoints) {
        throw std::logic_error("raon1 snapshot: checkpoints disabled");
    }
    impl_->flush_drafter_commits(sequence);
    const std::size_t s_bytes = impl_->rda_layers.size() * impl_->rda_s_elems * sizeof(float);
    check_cuda(cudaMemcpyAsync(impl_->rda_s_ckpt[sequence].p,
                               impl_->rda_s_slots[std::size_t(st.rda_live_slot) *
                                                      impl_->options.sequences +
                                                  sequence].p,
                               s_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
               "snapshot rda state");
    check_cuda(cudaMemcpyAsync(impl_->rda_conv_ckpt[sequence].p, impl_->rda_conv_live[sequence].p,
                               impl_->rda_conv_live[sequence].bytes, cudaMemcpyDeviceToDevice,
                               impl_->stream),
               "snapshot rda conv");
    if (impl_->spine) {
        impl_->spine->copy_lane(impl_->spine->lane(sequence, 0), impl_->spine->lane(sequence, 1),
                                impl_->stream);
    }
    st.ckpt_pos          = st.position;
    st.ckpt_effort_alpha = st.effort_alpha;
    st.ckpt_lora         = st.lora_key;
    st.has_ckpt          = true;
    out.position         = st.position;
    out.effort_alpha     = st.effort_alpha;
    out.lora             = st.lora_key;
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    auto& st = impl_->seqs.at(sequence);
    if (!st.has_ckpt || from.position != st.ckpt_pos) {
        throw std::invalid_argument("raon1 restore: snapshot mismatch");
    }
    const std::size_t s_bytes = impl_->rda_layers.size() * impl_->rda_s_elems * sizeof(float);
    check_cuda(cudaMemcpyAsync(impl_->rda_s_slots[std::size_t(st.rda_live_slot) *
                                                      impl_->options.sequences +
                                                  sequence].p,
                               impl_->rda_s_ckpt[sequence].p, s_bytes, cudaMemcpyDeviceToDevice,
                               impl_->stream),
               "restore rda state");
    check_cuda(cudaMemcpyAsync(impl_->rda_conv_live[sequence].p, impl_->rda_conv_ckpt[sequence].p,
                               impl_->rda_conv_live[sequence].bytes, cudaMemcpyDeviceToDevice,
                               impl_->stream),
               "restore rda conv");
    if (impl_->spine) {
        impl_->spine->copy_lane(impl_->spine->lane(sequence, 1), impl_->spine->lane(sequence, 0),
                                impl_->stream);
    }
    st.position           = st.ckpt_pos;
    impl_->image_floors.lower(sequence, st.position);
    st.effort_alpha       = st.ckpt_effort_alpha;
    st.lora_key           = st.ckpt_lora;
    st.has_pending_verify = false;
    st.pending_mid_ckpt   = 0;
    st.mid_ckpt_ready     = false;
    st.spine_pending      = 0; // the lane just came back from the checkpoint's
}

void Executor::set_mid_span_checkpoint(std::uint32_t sequence, std::uint32_t position) {
    auto& st            = impl_->seqs.at(sequence);
    st.pending_mid_ckpt = position;
    st.mid_ckpt_ready   = false;
}

std::optional<SequenceSnapshot> Executor::take_mid_span_checkpoint(std::uint32_t sequence) {
    auto& st = impl_->seqs.at(sequence);
    if (!st.mid_ckpt_ready || !st.has_ckpt) { return std::nullopt; }
    st.mid_ckpt_ready = false;
    SequenceSnapshot out;
    out.position     = st.ckpt_pos;
    out.effort_alpha = st.ckpt_effort_alpha;
    out.lora         = st.ckpt_lora;
    return out;
}

bool Executor::rewind(std::uint32_t, std::uint32_t tokens) { return tokens == 0; }
std::uint32_t Executor::rewind_reach(std::uint32_t, std::uint32_t) const { return 0; }

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    return impl_->image_bytes(position);
}

// The stable bytes at the start of an image at `position` (the MLA rows of its whole blocks, which
// every later image of the same sequence state repeats at the same place), so that the context cache
// shares their host pages between a sequence's checkpoint, anchor and endpoint images
// (--host-cache-sharing, ExecutorOptions::image_blocks; none without it).
std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return stable_image_bytes(impl_->image_shape(), position, impl_->options.image_blocks);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    impl_->flush_drafter_commits(sequence);
    const auto& st          = impl_->seqs.at(sequence);
    const bool use_ckpt     = at != nullptr;
    const std::uint32_t pos = use_ckpt ? at->position : st.position;
    const float alpha       = use_ckpt ? at->effort_alpha : st.effort_alpha;
    impl_->copy_image(sequence, pos, use_ckpt, /*save=*/true, pages, page_bytes, first_page);
    check_cuda(ninfer::wait_for_stream(impl_->stream), "save_image sync");
    SequenceImage img;
    img.position     = pos;
    img.effort_alpha = alpha;
    img.lora         = use_ckpt ? at->lora : st.lora_key;
    return img;
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    auto& st                = impl_->seqs.at(sequence);
    const std::uint32_t pos = image.position;
    if (pos > impl_->options.max_context) {
        throw std::invalid_argument("raon1: context image exceeds the loaded context");
    }
    impl_->ensure_mla_kv(sequence, pos);
    impl_->copy_image(sequence, pos, /*checkpoint=*/false, /*save=*/false, pages, page_bytes);
    impl_->image_floors.loaded(sequence);
    st.position           = pos;
    st.lora_key           = image.lora;
    st.effort_alpha       = decode_effort_alpha(image.lora);
    st.has_pending_verify = false;
    st.spine_pending      = 0; // the image replaced the ring
    st.has_ckpt           = false;
    st.pending_mid_ckpt   = 0;
    st.mid_ckpt_ready     = false;
}

} // namespace ninfer::models::raon1
