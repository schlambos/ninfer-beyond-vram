#include "models/hy4_flash/executor.h"

#ifdef NINFER_HY41_T2_READY_FIRST
#include "models/hy4_flash/ready_first_controller.h"
#endif

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/growable_region.h"
#include "core/vmm.h"
#include "core/expert_parallel.h"
#include "core/host_copy.h"
#include "core/image_blocks.h"
#include "core/pinned_memory.h"
#include "core/prompt_span_budget.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "models/hy4_flash/cpu_experts.h"
#include "models/hy4_flash/dfly21.h"
#include "models/hy4_flash/kernels.h"
#include "models/hy4_flash/prefill_opt.h"
#include "models/hy4_flash/t6_layer_dump.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/linear_policy.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::hy4_flash {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;
constexpr int kMaxDecodeGraphT = 24;

// Elastic context-sized KV plane: fixed virtual address via CUDA VMM (GrowableRegion) so
// captured CUDA graphs and DFly2.1 KV taps stay valid across on-demand grow/trim, while
// short conversations back only a small floor and leave the rest of VRAM to ExpertDelivery.
// Adapted from NInfer src/models/gemma4/executor.cpp (KvArea) and Basalt-Ada elastic_kv.hpp.
struct KvArea {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    std::vector<std::uint32_t> backed;

    KvArea() = default;
    KvArea(std::size_t owners, std::size_t row, std::size_t pos_bytes, bool growing, int device_id)
        : bytes(owners * row), row_bytes(row), position_bytes(pos_bytes), backed(owners, 0) {
        if (growing) {
            region = GrowableRegion(bytes, {.device = device_id});
            p = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            p = owned.p;
        }
    }
    [[nodiscard]] std::uint64_t backing_bytes() const noexcept {
        return region ? region.mapped_bytes() : bytes;
    }
};

std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

const float* fp32_ptr(const Model& model, WeightId id, std::int64_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {std::int32_t(count)});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

struct LinearMatrix {
    bool is_bf16 = false;
    Weight w;
    const __nv_bfloat16* bf16 = nullptr;
    int rows = 0, k = 0;
    std::int64_t row_bytes = 0;
    gguf::GgmlType ggml{};
};

LinearMatrix bind_linear(const Model& model, WeightId id, bool has_use = true) {
    LinearMatrix m;
    if (is_requant_weight_id(id)) {
        const auto& rq = model.requant_matrix(id);
        m.w.qtype      = rq.qtype;
        m.w.n          = rq.rows;
        m.w.k          = rq.cols;
        m.w.qdata      = rq.device_ptr;
        m.rows         = rq.rows;
        m.k            = rq.cols;
        m.ggml         = ops::detail::gguf_type(rq.qtype);
        m.row_bytes    = rq.row_bytes;
        return m;
    }
    const auto& bw = model.weight(id);
    if (has_use) {
        m.w = ops::prepare_linear_weight(model.input(id)).weight;
    } else {
        const auto region = contiguous_weight_region(bw.view);
        const auto& g     = region.parent->geometry;
        m.w.qtype         = g.format;
        m.w.n             = static_cast<std::int32_t>(bw.view.shape[0]);
        m.w.k             = static_cast<std::int32_t>(bw.view.shape[1]);
        m.w.qdata         = region.parent->data;
        if (is_gguf(g.format)) {
            const auto blk = gguf_block_shape(g.format);
            m.w.qdata = region.parent->data + (region.begin / blk.elements) * blk.bytes;
        } else if (g.format == QType::BF16) {
            m.w.qdata = region.parent->data + region.begin * 2;
        }
    }
    m.rows = m.w.n;
    m.k    = m.w.k;
    if (m.w.qtype == QType::BF16) {
        m.is_bf16 = true;
        m.bf16    = reinterpret_cast<const __nv_bfloat16*>(m.w.qdata);
    } else if (is_gguf(m.w.qtype)) {
        m.ggml      = ops::detail::gguf_type(m.w.qtype);
        const auto b = gguf_block_shape(m.w.qtype);
        m.row_bytes = std::int64_t(m.k / b.elements) * b.bytes;
    } else {
        throw std::invalid_argument(bw.name + ": Hy4-Flash supports GGUF block or BF16 matrices");
    }
    return m;
}

std::vector<float> rope_freq(int dim, float base) {
    std::vector<float> f(std::size_t(dim) / 2);
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = 1.0F / std::pow(base, float(2 * i) / float(dim));
    }
    return f;
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash executor: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

struct PreparedIhc {
    const float* fn    = nullptr;
    const float* base  = nullptr;
    const float* scale = nullptr;
};

struct PreparedLayer {
    bool is_swa    = false;
    bool is_dense  = false;
    int heads      = 0;
    int sparse_idx = -1;
    int swa_idx    = -1;
    int engram_idx = -1;
    int moe_idx    = -1;
    int dfly_idx   = -1;

    PreparedIhc hc_attn, hc_ffn;
    const float* input_norm          = nullptr;
    const float* post_attention_norm = nullptr;
    const float* ffn_norm            = nullptr;
    const float* post_ffw_norm       = nullptr;

    LinearMatrix q_a, q_b, kv_a_mqa, k_b, v_b, gate, output;
    const float* q_a_norm  = nullptr;
    const float* kv_a_norm = nullptr;
    const float* sinks     = nullptr;

    // Sparse indexer
    LinearMatrix idx_q_b, idx_k;
    const float* idx_k_norm     = nullptr;
    const float* idx_proj       = nullptr;
    const float* idx_comp_value = nullptr;
    const float* idx_comp_gate  = nullptr;
    const float* idx_comp_ape   = nullptr;
    const float* idx_comp_norm  = nullptr;

    // Engram
    LinearMatrix eng_kv;
    const float* eng_kv_b        = nullptr;
    const float* eng_gate        = nullptr;
    const float* eng_lookup_norm = nullptr;
    const float* eng_pre_gamma   = nullptr;
    const float* eng_hc_scale    = nullptr;

    // Dense MLP
    LinearMatrix mlp_gate, mlp_up, mlp_down;

    // Latent MoE
    const float* router               = nullptr;
    const __nv_bfloat16* router_bf16  = nullptr;
    const float* router_bias          = nullptr;
    LinearMatrix routed_down, routed_up;
    LinearMatrix shared_gate, shared_up, shared_down;
    gguf::GgmlType exp_gu_ggml{}, exp_dn_ggml{};
    std::int64_t exp_gu_rb = 0, exp_dn_rb = 0;
    DeviceBuffer exp_tables; // device-resident single GPU: [4 * E] (gate, up, gate_up, down)
    // Expert-parallel per rank tables and held masks
    std::vector<DeviceBuffer> rank_tables;
    std::vector<DeviceBuffer> rank_held;
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    TextConfig cfg;
    cudaStream_t stream = nullptr;

    LinearMatrix token_embedding, output_head;
    Bf16E4Head bf16e4_head;
    const float* final_norm    = nullptr;
    const float* hc_head_fn    = nullptr;
    const float* hc_head_base  = nullptr;
    const float* hc_head_scale = nullptr;
    std::vector<PreparedLayer> layers;

    DeviceBuffer freq_sparse, freq_swa;

    // Per-layer KV & Indexer caches (across all sequences)
    int swa_ring   = 0;
    int tail_ring  = 0;
    int max_pools  = 0;
    int lat_dim    = 0;
    std::vector<DeviceBuffer> swa_caches;       // [swa_layers] of [S][swa_ring][lat_dim] F16
    std::vector<std::vector<std::byte>> swa_checkpoints; // Host pageable checkpoints (+53 MiB VRAM)
    std::vector<KvArea> sparse_caches;          // [sparse_layers] of [S][max_ctx][lat_dim] F16
    std::vector<KvArea> pool_caches;            // [sparse_layers] of [S][max_pools][idx_dim] F16
    bool growing_kv = false;
    std::uint32_t base_kv_tokens = 0;
    std::uint64_t kv_fixed_bytes = 0;
    std::uint64_t delivery_keep_free = 280ULL << 20;
    std::vector<std::uint32_t> kv_backed_pos;
    std::vector<DeviceBuffer> tail_iv, tail_ig; // [sparse_layers] of [S][tail_ring][idx_dim] F32
    std::vector<std::vector<std::byte>> cp_tail_iv, cp_tail_ig;

    // Sequence states
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> rewind_floors;
    ImageFloors image_floors;
    std::vector<EngramHasher::History> histories;
    std::vector<std::vector<std::int32_t>> compressed_ledger;
    std::vector<std::uint32_t> verify_widths;
    std::vector<std::uint32_t> verify_seqs;
    std::vector<std::int32_t> verify_tokens;
    std::vector<EngramHasher::History> verify_histories;

    // Engram
    std::unique_ptr<EngramHasher> hasher;
    std::unique_ptr<qwen4_exp::NgramTableReader> engram_reader;
    std::uint32_t engram_row_bytes = 0;
    std::unique_ptr<PinnedHostBuffer> h_engram_raw;
    std::unique_ptr<PinnedHostBuffer> h_engram_valid;
    DeviceBuffer d_engram_raw;
    DeviceBuffer d_engram_valid;
    std::vector<std::uint64_t> h_engram_ids, cache_tags, fetch_ids;
    std::unique_ptr<PinnedHostBuffer> h_slots;
    DeviceBuffer d_slots_map, d_cache_data, d_fetch;
    std::uint64_t cache_hits = 0, cache_misses = 0;
    // Draft-time early Engram reads (adapted from Basalt-Ada session_engram.cpp, 7b1d1064f, MIT):
    // overlaps anchor + draft IQ4_NL io_uring reads with DFly2.1 GPU execution.
    struct EarlyEngramRow {
        std::uint32_t seq = 0;
        std::uint32_t pos = 0;
        std::int32_t token = 0;
        EngramHasher::History hist_before{};
        std::uint8_t valid = 0;
        std::vector<std::uint64_t> ids;
        std::vector<std::uint8_t> raw;
        bool ready = false;
    };
    std::vector<EarlyEngramRow> early_engram;
    bool early_engram_inflight = false;
    std::size_t early_engram_inflight_idx = 0;
    std::size_t early_engram_inflight_count = 0;
    std::vector<std::uint64_t> early_engram_batch_ids;
    std::vector<std::uint8_t> early_engram_batch_raw;
    std::uint64_t early_engram_hits = 0;
    std::uint64_t early_engram_submits = 0;

    // Native DFly2.1 block drafter + per-sequence target capture state
    std::unique_ptr<Dfly21Drafter> dfly21;
    std::vector<int> dfly_sparse_idx;
    DeviceBuffer d_dfly_h_cand;                        // [kMaxLogitRows][H] F32
    DeviceBuffer d_dfly_seq_h;                         // [S][H] F32
    std::vector<DeviceBuffer> d_dfly_vis_pos;          // [n_dfly] of [kMaxDecodeGraphT][topk] I32
    std::vector<DeviceBuffer> d_dfly_vis_count;        // [n_dfly] of [kMaxDecodeGraphT] I32
    std::vector<DeviceBuffer> d_dfly_seq_vis_pos;      // [n_dfly] of [S][topk] I32
    std::vector<DeviceBuffer> d_dfly_seq_vis_count;    // [n_dfly] of [S] I32
    std::vector<std::uint32_t> dfly_state_pos;         // [S], UINT32_MAX when invalid

    // Host/Disk ExpertDelivery + CPU experts
    std::unique_ptr<CpuExperts> cpu_experts;
    FxsHostPool fxs_pool;
    std::unique_ptr<ExpertDelivery> delivery;
    DeviceBuffer d_cpu_input_buf;

    // Workspace buffers (sized for max_T = prefill_chunk)
    int max_t = 0;
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots;
    DeviceBuffer d_h;           // [max_t][hc][H] F32
    DeviceBuffer d_hc_scratch;  // ihc_mix_scratch
    DeviceBuffer d_pre, d_post; // [max_t][hc] F32
    DeviceBuffer d_norm_bf16;   // [max_t][H] BF16
    DeviceBuffer d_norm_f32;    // [max_t][H] F32
    struct ScratchView {
        void* p = nullptr;
        std::size_t bytes = 0;
    };
    DeviceBuffer d_phase_scratch;
    GrowableRegion g_phase_scratch;
    std::size_t dec_phase_bytes = 0, wide_phase_bytes = 0;
    bool phase_elastic = false, phase_wide_mapped = false;
    int phase_max_k = 0;
    DeviceBuffer d_dec_sh_gate;
    // Tiny decode-only scratch for hidden-state lookahead routing (< 1.5 MiB)
    DeviceBuffer d_la_h, d_la_scr, d_la_pre, d_la_post, d_la_nf, d_la_nb, d_la_rlg, d_la_ids, d_la_wt, d_moe_x_q8;
    // Tiny decode-only scratch for caching Q8_1 quantized activations across sibling Q8_0
    // projections (cur_bf16 -> q_a/kv_a/idx_k/gate and routed_down/shared_gate/shared_up;
    // q_a_bf16 -> q_b/idx_q_b). < 0.05 MiB total; 100% bit-exact.
    DeviceBuffer d_act_cur_q8, d_act_qa_q8;
    bool cache_q8_act_enabled    = true;
    bool direct_head_q8_enabled  = true;
    bool fuse_q8_vec_enabled     = true;
    bool overlap_dequant_enabled = true;
    bool fuse_router_enabled     = false;
    bool warp_route_enabled      = true;
    bool la_pre2_enabled         = true;
    bool la_pre3_enabled         = true;
    bool la_shared_res_enabled   = true;
    bool l2_prefetch_enabled     = true;
    bool split_moe_enabled       = true;
    bool spec_dfly_l41_enabled   = false;
    bool spec_dfly_pending       = false;
    bool pre_verify_la_pending   = false;
    std::size_t l2_prefetch_budget = 0;
    cudaStream_t spec_dfly_stream  = nullptr;
    cudaEvent_t spec_dfly_fork     = nullptr;
    cudaEvent_t spec_dfly_ready    = nullptr;
    DeviceBuffer d_l41_h_hat;
    DeviceBuffer d_l41_h_tmp;
    DeviceBuffer d_l41_hc_scr;
    // Dedicated stream overlapping slice_dequantize_kernel<Q8_0, bf16> for k_b / v_b with main-
    // stream Q/attention work using the existing d_dequant buffer (0 extra VRAM, bit-exact).
    cudaStream_t deq_stream = nullptr;
    cudaEvent_t deq_fork    = nullptr;
    cudaEvent_t deq_done    = nullptr;
    // Single-uint32 completion counters for fused gemv_f32_route (main stream vs la_stream).
    DeviceBuffer d_router_counter;
    DeviceBuffer d_la_router_counter;
    // Dedicated 2-slot ping-pong host staging + 1-row device buffer for Pre-DFly Layer-0 LA so
    // Executor::dfly21_draft() never stalls on impl_->staged->synchronize() (bit-exact).
    std::unique_ptr<PinnedHostBuffer> h_la_emb_raw[2];
    std::unique_ptr<PinnedHostBuffer> h_la_tok[2];
    DeviceBuffer d_la_emb_raw;
    cudaEvent_t la_h2d_done[2]{};
    bool la_h2d_used[2] = {false, false};
    int la_h2d_slot     = 0;
    // Dedicated low-priority non-blocking stream overlapping lookahead projection/routing with
    // main-stream attention/norms and MoE compute. Adapted from schlambos/ninfer-nemochonk-3090
    // aw2-qwen4-max-throughput (8a4361b40) src/models/qwen4_exp/executor.cpp commit_stream
    // (Apache-2.0). Gated by NINFER_HY4_LA_STREAM (default 1).
    cudaStream_t la_stream = nullptr;
    cudaEvent_t la_fork    = nullptr;
    cudaEvent_t la_done    = nullptr;
    bool la_stream_enabled = true;
    bool la_l0_enabled     = true;
    bool pre_dfly_la_en    = true;
    DeviceBuffer d_dec_sh_up;
    DeviceBuffer d_dec_sh_mid;

    DeviceBuffer d_guard_scale; // [max_t] F32
    DeviceBuffer d_ones;        // [max_t] F32 filled with 1.0f once for unguarded CPU experts
    DeviceBuffer d_mat_act;     // GGUF vector/matrix activation scratch
    DeviceBuffer d_mat_fixup;   // GGUF MMQ stream-k fixup
    DeviceBuffer d_dequant;     // BF16 dequant scratch (also used for k_b / v_b)
    DeviceBuffer d_attn_partial;
    DeviceBuffer d_sub_out;     // [max_t][H] F32

    // Phase-aliased views into d_phase_scratch:
    ScratchView d_guard_bf16;
    ScratchView d_q_a;
    ScratchView d_q_a_bf16;
    ScratchView d_q_b;
    ScratchView d_q_nope_bf16;
    ScratchView d_q_pe;
    ScratchView d_q_abs;
    ScratchView d_q_packed;
    ScratchView d_kv_pe;
    ScratchView d_attn_lat;
    ScratchView d_attn_v;
    ScratchView d_attn_gate;
    ScratchView d_attn_gated;
    ScratchView d_idx_q;
    ScratchView d_idx_k;
    ScratchView d_idx_iv;
    ScratchView d_idx_ig;
    ScratchView d_idx_w;
    ScratchView d_idx_scores;
    ScratchView d_vis_pos;
    ScratchView d_vis_count;
    ScratchView d_eng_rows;
    ScratchView d_eng_kv;
    ScratchView d_mlp_gate;
    ScratchView d_mlp_up;
    ScratchView d_mlp_mid;
    ScratchView d_sh_wide_gate;
    ScratchView d_sh_wide_up;
    ScratchView d_sh_wide_mid;
    ScratchView d_router_lg;
    ScratchView d_exp_ids;
    ScratchView d_exp_wt;
    ScratchView d_routed_in;
    ScratchView d_routed_bf16;
    ScratchView d_moe_route;
    ScratchView d_moe_gu_out;
    ScratchView d_moe_mid_bf16;
    ScratchView d_moe_dn_out;
    ScratchView d_moe_fixed;
    ScratchView d_moe_lat_f32;
    ScratchView d_moe_lat_bf16;
    ScratchView d_moe_up_f32;
    ScratchView d_shared_f32;
    // Expert-parallel scratch on all ranks (rank_ids[0] holds filtered rank-0 ids; rank_fixed_recv
    // lives on rank 0 so non-P2P cards still sum cleanly without peer memory reads)
    std::vector<DeviceBuffer> rank_ids, rank_wt, rank_x, rank_guard;
    std::vector<DeviceBuffer> rank_act, rank_route, rank_gu, rank_mid, rank_dn, rank_fixed;
    std::vector<DeviceBuffer> rank_fixed_recv;
    DeviceBuffer d_ep_parts_ptrs;
    // Output logits (compact initial allocation for decode/verify; grows lazily for score())
    static constexpr int kLogitTmpChunk = 32;
    int logit_rows_cap = 0;
    DeviceBuffer rest_head, rest_logits; // keep the original decode buffers across a scoring loan
    DeviceBuffer d_head_in;     // [logit_rows_cap][H] BF16
    DeviceBuffer d_logits_bf16; // [logit_rows_cap][vocab] BF16
    DeviceBuffer d_logits_tmp;  // [kLogitTmpChunk][vocab] F32 (only for wide non-BF16 output_head)
    // File-backed mmap token_embedding staging (0 MiB VRAM weight, 0 MiB pinned table)
    bool use_mmap_embed = false;
    std::unique_ptr<PinnedHostBuffer> h_emb_raw;
    DeviceBuffer d_emb_raw;
    // Async Engram overlap state for non-graphed prefill
    bool engram_async_pending = false;
    std::size_t engram_async_bytes = 0;
    // Double-buffered mini-bank & layer-major single-sweep prefill state
    std::uint32_t sweep_max_tokens = 0;
    std::uint32_t sweep_min_tokens = 0;
    bool sweep_bf16_enabled        = true;
    bool short_prompt_cpu_enabled  = false;
    // The device's physical allocation unit: every sweep buffer costs whole units (0: unknown).
    std::size_t alloc_granule = 0;
    // Whether the elastic expert cache lent memory to this prompt call (a wide scratch, logit
    // rows, a sweep's buffers) that it has not been given back yet. Cleared by give_back_cache().
    bool span_lent = false;
    DeviceBuffer d_sweep_mask[2]; // [E] int32 active-subset mask per ping-pong bank
    std::unique_ptr<PinnedHostBuffer> h_sweep_mask[2]; // pinned mask staging (zero sync stall)
    DeviceBuffer d_sweep_fids;    // [max_t * top_k] int32 filtered ids per tile
    cudaEvent_t sweep_bank_done[2]{};
    // Pinned host staging for async token/position/sequence copies (3 * max_t * i32)
    std::unique_ptr<PinnedHostBuffer> h_meta;
    // Recorded after a call's copies out of h_meta and the Engram buffers: the next call rewrites
    // them only once those copies have run (a prompt chunk that keeps no logits is not
    // synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;

    // CUDA graphs for single-GPU device-resident decode. The phase is part of the key because
    // capture bakes the delivery flags and mapped-ID copy behavior into the graph.
    struct GraphEntry {
        DecodeGraphExecutable exec;
    };
    std::map<ExecutorGraphKey, GraphEntry> decode_graphs;
    std::map<ExecutorGraphKey, bool> graph_oom_t;
    std::uint64_t graph_replays = 0; // diagnostic: actual replay launches, not captures

    std::uint64_t kv_bytes_total        = 0;
    std::uint64_t workspace_bytes_total = 0;

    Impl(const Model& m, DeviceContext& dev, ExecutorOptions opts)
        : model(m), device(dev), options(std::move(opts)), cfg(m.config()) {
        device.activate_rank(0);
        stream = device.rank(0).stream;
        kernels::initialize_zero_census(stream);
        if (options.sequences == 0 || options.sequences > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("Hy4-Flash sequences must be in 1..64");
        }
        if (const char* env = std::getenv("NINFER_HY4_PREFILL_CHUNK"); env && env[0]) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 64 && v <= 4096) { options.prefill_chunk = std::uint32_t(v); }
        }
        if (options.max_context == 0 || options.prefill_chunk == 0) {
            throw std::invalid_argument("Hy4-Flash max_context and prefill_chunk must be positive");
        }
        max_t     = static_cast<int>(std::max<std::uint32_t>(options.prefill_chunk,
                                                             options.sequences));
        lat_dim   = static_cast<int>(cfg.kv_latent_dim());
        swa_ring  = static_cast<int>(cfg.sliding_window +
                                     std::max<std::uint32_t>(options.prefill_chunk,
                                                             options.draft_tokens + 16));
        tail_ring = static_cast<int>(
            std::max<std::uint32_t>({32U, cfg.index_kpool * 4,
                                     cfg.index_kpool + options.draft_tokens + 16U}));
        max_pools = static_cast<int>((options.max_context + cfg.index_kpool - 1) / cfg.index_kpool);

        // Bind global weights
        if (model.mmap_embedding().valid()) {
            use_mmap_embed            = true;
            const auto& me            = model.mmap_embedding();
            token_embedding.is_bf16   = (me.qtype == QType::BF16);
            token_embedding.rows      = me.rows;
            token_embedding.k         = me.k;
            token_embedding.row_bytes = me.row_bytes;
            if (!token_embedding.is_bf16) {
                token_embedding.ggml = ops::detail::gguf_type(me.qtype);
            }
        } else {
            token_embedding = bind_linear(model, model.weights().token_embedding, false);
        }
        if (model.bf16e4_head_source().valid()) {
            bf16e4_head = Bf16E4Head::pack_from_source(model.bf16e4_head_source(), stream);
            output_head.is_bf16 = true;
            output_head.rows    = bf16e4_head.rows();
            output_head.k       = bf16e4_head.cols();
        } else {
            output_head = bind_linear(model, model.weights().output_head, true);
        }
        final_norm      = fp32_ptr(model, model.weights().final_norm, cfg.hidden_size);
        hc_head_fn      = fp32_ptr(model, model.weights().hc_head_fn,
                                   std::int64_t(cfg.hc_mult) * cfg.hc_mult * cfg.hidden_size);
        hc_head_base    = fp32_ptr(model, model.weights().hc_head_base, cfg.hc_mult);
        hc_head_scale   = fp32_ptr(model, model.weights().hc_head_scale, 1);

        // RoPE frequency tables
        auto fs = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta);
        auto fw = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta_swa);
        freq_sparse = DeviceBuffer(fs.size() * 4);
        freq_swa    = DeviceBuffer(fw.size() * 4);
        freq_sparse.copy_from_host(fs.data(), fs.size() * 4);
        freq_swa.copy_from_host(fw.data(), fw.size() * 4);

        // Bind per-layer weights
        layers.resize(cfg.num_hidden_layers);
        int swa_count = 0, sparse_count = 0, moe_count = 0;
        const bool offload = model.expert_residency() != ExpertResidency::Device;
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const auto& lw = model.weights().layers[i];
            auto& pl       = layers[i];
            pl.is_swa      = cfg.is_swa(i);
            pl.is_dense    = cfg.is_dense(i);
            pl.heads       = int(cfg.heads(i));
            pl.swa_idx     = pl.is_swa ? swa_count++ : -1;
            pl.sparse_idx  = !pl.is_swa ? sparse_count++ : -1;
            pl.engram_idx  = cfg.engram.index(i);
            pl.moe_idx     = pl.is_dense ? -1 : moe_count++;

            const std::int64_t hc_k = std::int64_t(cfg.hc_mult) * cfg.hidden_size;
            pl.hc_attn = {fp32_ptr(model, lw.hc_attn.fn, 2 * cfg.hc_mult * hc_k),
                          fp32_ptr(model, lw.hc_attn.base, 2 * cfg.hc_mult),
                          fp32_ptr(model, lw.hc_attn.scale, 2)};
            pl.hc_ffn  = {fp32_ptr(model, lw.hc_ffn.fn, 2 * cfg.hc_mult * hc_k),
                          fp32_ptr(model, lw.hc_ffn.base, 2 * cfg.hc_mult),
                          fp32_ptr(model, lw.hc_ffn.scale, 2)};
            pl.input_norm          = fp32_ptr(model, lw.input_norm, cfg.hidden_size);
            pl.post_attention_norm = fp32_ptr(model, lw.post_attention_norm, cfg.hidden_size);
            pl.ffn_norm            = fp32_ptr(model, lw.ffn_norm, cfg.hidden_size);
            pl.post_ffw_norm       = fp32_ptr(model, lw.post_ffw_norm, cfg.hidden_size);

            pl.q_a       = bind_linear(model, lw.attention.q_a);
            pl.q_a_norm  = fp32_ptr(model, lw.attention.q_a_norm, cfg.q_lora_rank);
            pl.q_b       = bind_linear(model, lw.attention.q_b);
            pl.kv_a_mqa  = bind_linear(model, lw.attention.kv_a_mqa);
            pl.kv_a_norm = fp32_ptr(model, lw.attention.kv_a_norm, cfg.kv_lora_rank);
            pl.k_b       = bind_linear(model, lw.attention.k_b, false);
            pl.v_b       = bind_linear(model, lw.attention.v_b, false);
            pl.gate      = bind_linear(model, lw.attention.gate);
            pl.output    = bind_linear(model, lw.attention.output);
            pl.sinks     = fp32_ptr(model, lw.attention.sinks, pl.heads);

            if (lw.indexer) {
                pl.idx_q_b        = bind_linear(model, lw.indexer->q_b);
                pl.idx_k          = bind_linear(model, lw.indexer->k);
                pl.idx_k_norm     = fp32_ptr(model, lw.indexer->k_norm, cfg.index_dim);
                pl.idx_proj       = fp32_ptr(model, lw.indexer->proj,
                                             std::int64_t(cfg.index_heads) * cfg.hidden_size);
                pl.idx_comp_value = fp32_ptr(model, lw.indexer->comp_value,
                                             std::int64_t(cfg.index_dim) * cfg.index_dim);
                pl.idx_comp_gate  = fp32_ptr(model, lw.indexer->comp_gate,
                                             std::int64_t(cfg.index_dim) * cfg.index_dim);
                pl.idx_comp_ape   = fp32_ptr(model, lw.indexer->comp_ape,
                                             std::int64_t(cfg.index_kpool) * cfg.index_dim);
                pl.idx_comp_norm  = fp32_ptr(model, lw.indexer->comp_norm, cfg.index_dim);
            }
            if (lw.engram) {
                pl.eng_kv          = bind_linear(model, lw.engram->kv);
                pl.eng_kv_b        = fp32_ptr(model, lw.engram->kv_b,
                                              std::int64_t(cfg.hc_mult + 1) * cfg.hidden_size);
                pl.eng_gate        = fp32_ptr(model, lw.engram->gate,
                                              std::int64_t(cfg.hc_mult) * cfg.hidden_size);
                pl.eng_lookup_norm = fp32_ptr(model, lw.engram->lookup_norm,
                                              std::int64_t(cfg.engram.columns()) * cfg.engram.head_dim);
                pl.eng_pre_gamma   = fp32_ptr(model, lw.engram->pre_gamma, cfg.hidden_size);
                pl.eng_hc_scale    = fp32_ptr(model, lw.engram->hc_scale,
                                              std::int64_t(cfg.hc_mult) * cfg.hidden_size);
            }
            if (pl.is_dense) {
                pl.mlp_gate = bind_linear(model, *lw.mlp_gate);
                pl.mlp_up   = bind_linear(model, *lw.mlp_up);
                pl.mlp_down = bind_linear(model, *lw.mlp_down);
            } else {
                const auto& mw  = *lw.moe;
                pl.router_bf16  = model.router_bf16(std::size_t(pl.moe_idx));
                if (mw.router) {
                    pl.router = fp32_ptr(model, *mw.router,
                                         std::int64_t(cfg.num_experts) * cfg.hidden_size);
                }
                if (mw.router_bias) {
                    pl.router_bias = fp32_ptr(model, *mw.router_bias, cfg.num_experts);
                }
                pl.routed_down = bind_linear(model, mw.routed_down);
                pl.routed_up   = bind_linear(model, mw.routed_up);
                pl.shared_gate = bind_linear(model, mw.shared_gate);
                pl.shared_up   = bind_linear(model, mw.shared_up);
                pl.shared_down = bind_linear(model, mw.shared_down);
                if (offload) {
                    const auto& bank = model.expert_banks()[std::size_t(pl.moe_idx)];
                    pl.exp_gu_ggml   = ops::detail::gguf_type(bank.gate_up_type);
                    pl.exp_dn_ggml   = ops::detail::gguf_type(bank.down_type);
                    pl.exp_gu_rb     = std::int64_t(bank.gate_up_row_bytes);
                    pl.exp_dn_rb     = std::int64_t(bank.down_row_bytes);
                } else if (model.expert_parallel()) {
                    const std::size_t nr = device.size();
                    pl.rank_tables.resize(nr);
                    pl.rank_held.resize(nr);
                    for (std::size_t r = 0; r < nr; ++r) {
                        device.activate_rank(r);
                        const auto gu   = bind_linear(model, mw.gate_up_shares[r]);
                        const auto dn   = bind_linear(model, mw.down_shares[r]);
                        pl.exp_gu_ggml  = gu.ggml;
                        pl.exp_dn_ggml  = dn.ggml;
                        pl.exp_gu_rb    = gu.row_bytes;
                        pl.exp_dn_rb    = dn.row_bytes;
                        const auto held = model.experts_held(std::size_t(pl.moe_idx), r);
                        std::vector<std::int32_t> mask(cfg.num_experts, 0);
                        std::vector<const void*> ptrs(std::size_t(4) * cfg.num_experts, nullptr);
                        const std::size_t E   = cfg.num_experts;
                        const std::size_t w   = cfg.moe_intermediate;
                        const std::size_t lat = cfg.expert_latent_size;
                        const auto* gu_base   = static_cast<const std::byte*>(gu.w.qdata);
                        const auto* dn_base   = static_cast<const std::byte*>(dn.w.qdata);
                        for (std::size_t idx = 0; idx < held.size(); ++idx) {
                            const std::uint32_t e = held[idx];
                            mask[e]               = 1;
                            const auto* gptr      = gu_base + idx * 2 * w * std::size_t(gu.row_bytes);
                            const auto* uptr      = gptr + w * std::size_t(gu.row_bytes);
                            const auto* dptr      = dn_base + idx * lat * std::size_t(dn.row_bytes);
                            ptrs[0 * E + e]       = gptr;
                            ptrs[1 * E + e]       = uptr;
                            ptrs[2 * E + e]       = gptr;
                            ptrs[3 * E + e]       = dptr;
                        }
                        pl.rank_tables[r] = DeviceBuffer(ptrs.size() * sizeof(void*));
                        pl.rank_tables[r].copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
                        pl.rank_held[r] = DeviceBuffer(mask.size() * sizeof(std::int32_t));
                        pl.rank_held[r].copy_from_host(mask.data(), mask.size() * sizeof(std::int32_t));
                    }
                    device.activate_rank(0);
                } else {
                    const auto gu   = bind_linear(model, *mw.gate_up);
                    const auto dn   = bind_linear(model, *mw.down);
                    pl.exp_gu_ggml  = gu.ggml;
                    pl.exp_dn_ggml  = dn.ggml;
                    pl.exp_gu_rb    = gu.row_bytes;
                    pl.exp_dn_rb    = dn.row_bytes;
                    const std::size_t E   = cfg.num_experts;
                    const std::size_t w   = cfg.moe_intermediate;
                    const std::size_t lat = cfg.expert_latent_size;
                    std::vector<const void*> ptrs(4 * E);
                    const auto* gu_base = static_cast<const std::byte*>(gu.w.qdata);
                    const auto* dn_base = static_cast<const std::byte*>(dn.w.qdata);
                    for (std::size_t e = 0; e < E; ++e) {
                        const auto* gptr = gu_base + e * 2 * w * std::size_t(gu.row_bytes);
                        const auto* uptr = gptr + w * std::size_t(gu.row_bytes);
                        const auto* dptr = dn_base + e * lat * std::size_t(dn.row_bytes);
                        ptrs[0 * E + e]  = gptr;
                        ptrs[1 * E + e]  = uptr;
                        ptrs[2 * E + e]  = gptr;
                        ptrs[3 * E + e]  = dptr;
                    }
                    pl.exp_tables = DeviceBuffer(ptrs.size() * sizeof(void*));
                    pl.exp_tables.copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
                }
            }
        }

        // Allocate KV & Indexer caches
        const std::size_t S = options.sequences;
        swa_caches.resize(std::size_t(swa_count));
        if (options.checkpoints) { swa_checkpoints.resize(std::size_t(swa_count)); }
        for (int i = 0; i < swa_count; ++i) {
            const std::size_t bytes = S * std::size_t(swa_ring) * lat_dim * sizeof(__half);
            swa_caches[i]           = DeviceBuffer(bytes);
            kv_bytes_total += bytes;
            if (options.checkpoints) {
                swa_checkpoints[i].assign(bytes, std::byte{0});
            }
        }
        const int device_id = device.rank(0).device;
        const bool force_static_kv = [] {
            const char* e = std::getenv("NINFER_HY4_STATIC_KV");
            return e && e[0] == '1';
        }();
        growing_kv = !force_static_kv && !model.expert_banks().empty() &&
                     !options.expert_cache_bytes && vmm::granularity(device_id) != 0;
        base_kv_tokens = std::min<std::uint32_t>(options.max_context, 1820U);
        kv_fixed_bytes = kv_bytes_total;
        sparse_caches.resize(std::size_t(sparse_count));
        pool_caches.resize(std::size_t(sparse_count));
        tail_iv.resize(std::size_t(sparse_count));
        tail_ig.resize(std::size_t(sparse_count));
        kv_backed_pos.assign(S, growing_kv ? base_kv_tokens : options.max_context);
        if (options.checkpoints) {
            cp_tail_iv.resize(std::size_t(sparse_count));
            cp_tail_ig.resize(std::size_t(sparse_count));
        }
        for (int i = 0; i < sparse_count; ++i) {
            const std::size_t kv_row_b   = std::size_t(options.max_context) * lat_dim * sizeof(__half);
            const std::size_t pool_row_b = std::size_t(max_pools) * cfg.index_dim * sizeof(__half);
            const std::size_t tail_b     = S * std::size_t(tail_ring) * cfg.index_dim * sizeof(float);
            sparse_caches[i] = KvArea(S, kv_row_b, std::size_t(lat_dim) * sizeof(__half),
                                      growing_kv, device_id);
            pool_caches[i]   = KvArea(S, pool_row_b, std::size_t(cfg.index_dim) * sizeof(__half),
                                      growing_kv, device_id);
            if (growing_kv && base_kv_tokens > 0) {
                const std::uint32_t bp = std::min<std::uint32_t>(
                    std::uint32_t(max_pools), (base_kv_tokens + cfg.index_kpool - 1) / cfg.index_kpool);
                for (std::size_t s_i = 0; s_i < S; ++s_i) {
                    if (!sparse_caches[i].region.map(s_i * kv_row_b,
                                                     std::size_t(base_kv_tokens) * sparse_caches[i].position_bytes,
                                                     stream) ||
                        !pool_caches[i].region.map(s_i * pool_row_b,
                                                   std::size_t(bp) * pool_caches[i].position_bytes,
                                                   stream)) {
                        throw InsufficientMemory("Hy4-Flash: cannot back base elastic KV floor");
                    }
                    sparse_caches[i].backed[s_i] = base_kv_tokens;
                    pool_caches[i].backed[s_i]   = bp;
                }
            }
            tail_iv[i] = DeviceBuffer(tail_b);
            tail_ig[i] = DeviceBuffer(tail_b);
            kv_fixed_bytes += 2 * tail_b;
            if (options.checkpoints) {
                cp_tail_iv[i].assign(tail_b, std::byte{0});
                cp_tail_ig[i].assign(tail_b, std::byte{0});
            }
        }
        kv_bytes_total = kv_fixed_bytes;
        for (int i = 0; i < sparse_count; ++i) {
            kv_bytes_total += sparse_caches[i].backing_bytes() + pool_caches[i].backing_bytes();
        }

        positions.assign(S, 0);
        rewind_floors.assign(S, 0);
        image_floors.assign(S);
        histories.resize(S);
        compressed_ledger.resize(S);

        // Engram reader
        if (cfg.engram.enabled() && options.engram_table) {
            hasher = std::make_unique<EngramHasher>(cfg.engram, model.engram_token_map());
            engram_reader =
                std::make_unique<qwen4_exp::NgramTableReader>(*options.engram_table, options.engram_read);
            engram_row_bytes = options.engram_table->row_bytes;
            const std::size_t max_rows = std::size_t(max_t) * hasher->rows_per_token();
            h_engram_ids.resize(max_rows);
            if (const auto* enabled = std::getenv("NINFER_HY4_VRAM_ROWS");
                enabled && std::strcmp(enabled, "1") == 0) {
                const auto count = hasher->rows_per_token();
                cache_tags.assign(1u << 18, UINT64_MAX);
                h_slots = std::make_unique<PinnedHostBuffer>(count * sizeof(int2));
                d_slots_map = DeviceBuffer(count * sizeof(int2));
                d_cache_data = DeviceBuffer(cache_tags.size() * engram_row_bytes);
                d_fetch = DeviceBuffer(count * engram_row_bytes);
                fetch_ids.reserve(count);
            }
            h_engram_raw   = std::make_unique<PinnedHostBuffer>(max_rows * engram_row_bytes);
            h_engram_valid = std::make_unique<PinnedHostBuffer>(std::size_t(max_t));
            d_engram_raw   = DeviceBuffer(max_rows * engram_row_bytes);
            d_engram_valid = DeviceBuffer(std::size_t(max_t));
        }

        // Workspace allocation
        auto alloc = [&](std::size_t bytes) {
            const std::size_t aligned = round_up(std::max<std::size_t>(bytes, 256), kAlign);
            workspace_bytes_total += aligned;
            return DeviceBuffer(aligned);
        };
        const int H      = int(cfg.hidden_size);
        const int max_nh = int(cfg.max_attention_heads());
        const int qk_dim = int(cfg.qk_head_dim());
        const int v_dim  = int(cfg.v_head_dim);
        const int kv_l   = int(cfg.kv_lora_rank);
        const int qk_r   = int(cfg.qk_rope_head_dim);
        const int qk_n   = int(cfg.qk_nope_head_dim);
        const int max_ff = int(std::max(cfg.intermediate_size, cfg.shared_intermediate()));
        const int max_pairs = max_t * int(cfg.top_k_experts);

        d_tokens      = alloc(std::size_t(max_t) * 4);
        d_positions   = alloc(std::size_t(max_t) * 4);
        d_sequences   = alloc(std::size_t(max_t) * 4);
        d_slots       = alloc(std::size_t(max_t) * 4);
        d_h           = alloc(std::size_t(max_t) * cfg.hc_mult * H * 4);
        d_hc_scratch  = alloc(kernels::ihc_mix_scratch_floats(max_t, int(cfg.hc_mult)) * 4);
        d_pre         = alloc(std::size_t(max_t) * cfg.hc_mult * 4);
        d_post        = alloc(std::size_t(max_t) * cfg.hc_mult * 4);
        d_norm_bf16   = alloc(std::size_t(max_t) * H * 2);
        d_norm_f32    = alloc(std::size_t(max_t) * H * 4);
        d_guard_scale = alloc(std::size_t(max_t) * 4);
        d_ones        = alloc(std::size_t(max_t) * 4);
        {
            std::vector<float> ones(std::size_t(max_t), 1.0F);
            d_ones.copy_from_host(ones.data(), ones.size() * sizeof(float));
        }

        const int max_k = std::max({H, max_nh * v_dim, max_ff, int(cfg.expert_latent_size),
                                    int(cfg.moe_intermediate)});
        const std::size_t act_b = std::max({
            gguf::matrix_activation_bytes(gguf::matrix_padded_k(max_k), max_t),
            gguf::moe_matrix_activation_bytes(int(std::max(cfg.expert_latent_size, cfg.moe_intermediate)),
                                              max_pairs),
            gguf::vector_activation_bytes(max_k, max_t),
        });
        d_mat_act      = alloc(act_b);
        d_act_cur_q8   = alloc(gguf::vector_activation_bytes(H, kMaxDecodeGraphT));
        d_act_qa_q8    = alloc(gguf::vector_activation_bytes(int(cfg.q_lora_rank), kMaxDecodeGraphT));
        d_mat_fixup    = alloc(gguf::matrix_fixup_capacity_bytes());
        cache_q8_act_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_CACHE_Q8");
            return !(e && e[0] == '0');
        }();
        direct_head_q8_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_DIRECT_HEAD_Q8");
            return !(e && e[0] == '0');
        }();
        la_shared_res_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_LA_SHARED_RES");
            return !(e && e[0] == '0');
        }();
        l2_prefetch_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_L2_PREFETCH");
            return !(e && e[0] == '0');
        }();
        split_moe_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_SPLIT_MOE");
            return !(e && e[0] == '0');
        }();
        spec_dfly_l41_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_SPEC_DFLY_L41");
            return e && e[0] == '1';
        }();
        {
            int l2_sz = 0;
            if (cudaDeviceGetAttribute(&l2_sz, cudaDevAttrL2CacheSize, device.rank(0).device) ==
                    cudaSuccess &&
                l2_sz > 0) {
                l2_prefetch_budget = std::size_t(l2_sz) * 7ULL / 8ULL;
            }
        }
        fuse_q8_vec_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_FUSE_Q8_VEC");
            return !(e && e[0] == '0');
        }();
        overlap_dequant_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_OVERLAP_DEQUANT");
            return !(e && e[0] == '0');
        }();
        fuse_router_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_FUSE_ROUTER");
            return e && e[0] == '1';
        }();
        warp_route_enabled = []() {
            const char* e_ser = std::getenv("NINFER_HY4_T5_ROUTER");
            if (e_ser && e_ser[0] == '0') { return false; }
            const char* e = std::getenv("NINFER_HY4_WARP_ROUTE");
            return !(e && e[0] == '0');
        }();
        la_pre2_enabled = []() {
            const char* e = std::getenv("NINFER_LA_NVME_PRE2");
            return !(e && e[0] == '0');
        }();
        la_pre3_enabled = []() {
            const char* e = std::getenv("NINFER_LA_NVME_PRE3");
            return !(e && e[0] == '0');
        }();
        sweep_bf16_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_SWEEP_BF16");
            return !(e && e[0] == '0');
        }();
        short_prompt_cpu_enabled = []() {
            const char* e = std::getenv("NINFER_HY4_SHORT_PROMPT_CPU");
            return e && e[0] == '1';
        }();
        if (overlap_dequant_enabled) {
            check_cuda(cudaStreamCreateWithFlags(&deq_stream, cudaStreamNonBlocking),
                       "create deq_stream");
            check_cuda(cudaEventCreateWithFlags(&deq_fork, cudaEventDisableTiming), "deq_fork");
            check_cuda(cudaEventCreateWithFlags(&deq_done, cudaEventDisableTiming), "deq_done");
        }
        if (fuse_router_enabled || warp_route_enabled) {
            d_router_counter    = alloc(256);
            d_la_router_counter = alloc(256);
            d_router_counter.fill(0);
            d_la_router_counter.fill(0);
        }
        const std::size_t max_head_w =
            std::size_t(max_nh) * std::max<std::size_t>(std::size_t(kv_l) * qk_n, std::size_t(v_dim) * kv_l) * 2;
        d_dequant      = alloc(std::max<std::size_t>(max_head_w, std::size_t(16) << 20));
        d_attn_partial = alloc(kernels::mla_attention_workspace_floats(8, max_nh, kv_l, 8) * 4);
        d_sub_out      = alloc(std::size_t(max_t) * H * 4);

        const int sh_inter = int(cfg.shared_intermediate());
        d_dec_sh_gate = alloc(std::size_t(kMaxDecodeGraphT) * sh_inter * 4);
        d_dec_sh_up   = alloc(std::size_t(kMaxDecodeGraphT) * sh_inter * 4);
        d_dec_sh_mid  = alloc(std::size_t(kMaxDecodeGraphT) * sh_inter * 2);
        d_moe_x_q8    = alloc(gguf::vector_activation_bytes(int(cfg.expert_latent_size),
                                                            kMaxDecodeGraphT));
        if (offload) {
            d_la_h    = alloc(std::size_t(kMaxDecodeGraphT) * cfg.hc_mult * H * 4);
            d_la_scr  = alloc(kernels::ihc_mix_scratch_floats(kMaxDecodeGraphT, int(cfg.hc_mult)) * 4);
            d_la_pre  = alloc(std::size_t(kMaxDecodeGraphT) * cfg.hc_mult * 4);
            d_la_post = alloc(std::size_t(kMaxDecodeGraphT) * cfg.hc_mult * 4);
            d_la_nf   = alloc(std::size_t(kMaxDecodeGraphT) * H * 4);
            d_la_nb   = alloc(std::size_t(kMaxDecodeGraphT) * H * 2);
            d_la_rlg  = alloc(std::size_t(kMaxDecodeGraphT) * cfg.num_experts * 4);
            d_la_ids  = alloc(std::size_t(kMaxDecodeGraphT) * 24 * 4);
            d_la_wt   = alloc(std::size_t(kMaxDecodeGraphT) * 24 * 4);
            la_stream_enabled = []() {
                const char* e = std::getenv("NINFER_HY4_LA_STREAM");
                return !(e && e[0] == '0');
            }();
            la_l0_enabled = []() {
                const char* e = std::getenv("NINFER_HY4_LA_L0");
                return !(e && e[0] == '0');
            }();
            pre_dfly_la_en = []() {
                const char* e = std::getenv("NINFER_HY4_PRE_DFLY_LA");
                return !(e && e[0] == '0');
            }();
            if (la_stream_enabled) {
                int low_prio = 0, high_prio = 0;
                if (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess) {
                    check_cuda(cudaStreamCreateWithPriority(&la_stream, cudaStreamNonBlocking,
                                                            low_prio),
                               "create la_stream");
                } else {
                    (void)cudaGetLastError();
                    check_cuda(cudaStreamCreateWithFlags(&la_stream, cudaStreamNonBlocking),
                               "create la_stream");
                }
                check_cuda(cudaEventCreateWithFlags(&la_fork, cudaEventDisableTiming), "la_fork");
                check_cuda(cudaEventCreateWithFlags(&la_done, cudaEventDisableTiming), "la_done");
            }
        }
        // Opt Split-KV Tensor-Core decode MLA kernels into dynamic SMEM outside graph capture.
        if (cfg.kv_lora_rank == 512 && cfg.qk_rope_head_dim == 64) {
            kernels::prepare_decode_mla_mma();
        }

        phase_max_k = max_k;
        const std::size_t dec_peak  = layout_phase_scratch(kMaxDecodeGraphT, nullptr);
        const std::size_t wide_peak = layout_phase_scratch(max_t, nullptr);
        const bool want_elastic_phase = [] {
            const char* e = std::getenv("NINFER_HY4_ELASTIC_WORKSPACE");
            return !(e && e[0] == '0');
        }();
        const std::uint64_t gran = vmm::granularity(device.rank(0).device);
        alloc_granule            = std::size_t(gran);
        if (want_elastic_phase && growing_kv && offload && gran > 0 && wide_peak > dec_peak + (8ULL << 20)) {
            dec_phase_bytes  = round_up(dec_peak, gran);
            wide_phase_bytes = round_up(wide_peak, gran);
            g_phase_scratch  = GrowableRegion(wide_phase_bytes, {.device = device.rank(0).device});
            if (g_phase_scratch.map(0, dec_phase_bytes)) {
                phase_elastic     = true;
                phase_wide_mapped = false;
                workspace_bytes_total += dec_phase_bytes;
                (void)layout_phase_scratch(kMaxDecodeGraphT, static_cast<std::byte*>(g_phase_scratch.data()));
                std::fprintf(stderr,
                             "hy4_flash: elastic wide workspace enabled (decode=%.1f MiB, wide=%.1f MiB, lent=%.1f MiB)\n",
                             double(dec_phase_bytes) / 1048576.0, double(wide_phase_bytes) / 1048576.0,
                             double(wide_phase_bytes - dec_phase_bytes) / 1048576.0);
            } else {
                g_phase_scratch = {};
            }
        }
        if (!phase_elastic) {
            d_phase_scratch = alloc(wide_peak);
            (void)layout_phase_scratch(max_t, static_cast<std::byte*>(d_phase_scratch.p));
        }

        logit_rows_cap = std::max<int>(kMaxDecodeGraphT, int(options.sequences));
        d_head_in      = alloc(std::size_t(logit_rows_cap) * H * 2);
        d_logits_bf16  = alloc(std::size_t(logit_rows_cap) * cfg.vocab_size * 2);
        if (!output_head.is_bf16) {
            d_logits_tmp = alloc(std::size_t(kLogitTmpChunk) * cfg.vocab_size * 4);
        }
        if (use_mmap_embed) {
            const std::size_t eb = std::size_t(max_t) * std::size_t(token_embedding.row_bytes);
            h_emb_raw = std::make_unique<PinnedHostBuffer>(eb);
            d_emb_raw = alloc(eb);
        }
        h_meta = std::make_unique<PinnedHostBuffer>(std::size_t(max_t) * 3 * sizeof(std::int32_t));
        staged = std::make_unique<CudaCompletionEvent>(device);
        if (offload && pre_dfly_la_en) {
            if (use_mmap_embed) {
                const std::size_t rb = std::size_t(token_embedding.row_bytes) * kMaxDecodeGraphT;
                for (int s = 0; s < 2; ++s) {
                    h_la_emb_raw[s] = std::make_unique<PinnedHostBuffer>(rb);
                }
                d_la_emb_raw = alloc(rb);
            } else {
                const std::size_t tb = sizeof(std::int32_t) * kMaxDecodeGraphT;
                for (int s = 0; s < 2; ++s) {
                    h_la_tok[s] = std::make_unique<PinnedHostBuffer>(tb);
                }
                d_la_emb_raw = alloc(tb);
            }
            for (int s = 0; s < 2; ++s) {
                check_cuda(cudaEventCreateWithFlags(&la_h2d_done[s], cudaEventDisableTiming),
                           "la_h2d_done");
            }
        }

        // Expert-parallel per-rank scratch (zero dynamic allocations during execution)
        if (model.expert_parallel()) {
            const std::size_t nr = device.size();
            rank_ids.resize(nr);
            rank_wt.resize(nr);
            rank_x.resize(nr);
            rank_guard.resize(nr);
            rank_act.resize(nr);
            rank_route.resize(nr);
            rank_gu.resize(nr);
            rank_mid.resize(nr);
            rank_dn.resize(nr);
            rank_fixed.resize(nr);
            rank_fixed_recv.resize(nr);
            rank_ids[0] = alloc(std::size_t(max_pairs) * 4);
            std::vector<const unsigned long long*> part_ptrs;
            for (std::size_t r = 1; r < nr; ++r) {
                rank_fixed_recv[r] = alloc(std::size_t(max_t) * cfg.expert_latent_size * 8);
                part_ptrs.push_back(static_cast<const unsigned long long*>(rank_fixed_recv[r].p));
                device.activate_rank(r);
                rank_ids[r]   = DeviceBuffer(std::size_t(max_pairs) * 4);
                rank_wt[r]    = DeviceBuffer(std::size_t(max_pairs) * 4);
                rank_x[r]     = DeviceBuffer(std::size_t(max_t) * cfg.expert_latent_size * 2);
                rank_guard[r] = DeviceBuffer(std::size_t(max_t) * 4);
                rank_act[r]   = DeviceBuffer(act_b);
                rank_route[r] = DeviceBuffer(gguf::moe_split_routing_bytes(int(cfg.num_experts), max_pairs));
                rank_gu[r]    = DeviceBuffer(std::size_t(max_pairs) * 2 * cfg.moe_intermediate * 4);
                rank_mid[r]   = DeviceBuffer(std::size_t(max_pairs) * cfg.moe_intermediate * 2);
                rank_dn[r]    = DeviceBuffer(std::size_t(max_pairs) * cfg.expert_latent_size * 4);
                rank_fixed[r] = DeviceBuffer(std::size_t(max_t) * cfg.expert_latent_size * 8);
            }
            device.activate_rank(0);
            d_ep_parts_ptrs = DeviceBuffer(part_ptrs.size() * sizeof(void*));
            d_ep_parts_ptrs.copy_from_host(part_ptrs.data(), part_ptrs.size() * sizeof(void*));
        }

        // Native DFly2.1 drafter (allocated before ExpertDelivery so cache reserves remaining VRAM)
        if (!options.dfly_model_path.empty()) {
            dfly21 = std::make_unique<Dfly21Drafter>(options.dfly_model_path, stream);
            if (const char* st = std::getenv("NINFER_DFLY_SELFTEST");
                st && st[0] && std::strcmp(st, "0") != 0) {
                dfly21->run_selftest(stream);
            }
            const auto& dhp = dfly21->hparams();
            const std::size_t nl = dhp.target_kv_layers.size();
            dfly_sparse_idx.resize(nl, -1);
            for (std::size_t dl = 0; dl < nl; ++dl) {
                const int il = dhp.target_kv_layers[dl];
                if (il < 0 || il >= int(cfg.num_hidden_layers) || layers[il].is_swa ||
                    layers[il].sparse_idx < 0) {
                    throw std::runtime_error("dfly21: target_kv_layer " + std::to_string(il) +
                                             " is not a sparse target layer");
                }
                layers[il].dfly_idx = int(dl);
                dfly_sparse_idx[dl] = layers[il].sparse_idx;
            }
            d_dfly_h_cand = alloc(std::size_t(kMaxDecodeGraphT) * H * 4);
            d_dfly_seq_h  = alloc(S * H * 4);
            d_dfly_vis_pos.resize(nl);
            d_dfly_vis_count.resize(nl);
            d_dfly_seq_vis_pos.resize(nl);
            d_dfly_seq_vis_count.resize(nl);
            for (std::size_t dl = 0; dl < nl; ++dl) {
                d_dfly_vis_pos[dl]       = alloc(std::size_t(kMaxDecodeGraphT) * cfg.index_topk * 4);
                d_dfly_vis_count[dl]     = alloc(std::size_t(kMaxDecodeGraphT) * 4);
                d_dfly_seq_vis_pos[dl]   = alloc(S * cfg.index_topk * 4);
                d_dfly_seq_vis_count[dl] = alloc(S * 4);
            }
            dfly_state_pos.assign(S, UINT32_MAX);
            if (spec_dfly_l41_enabled) {
                check_cuda(cudaStreamCreateWithFlags(&spec_dfly_stream, cudaStreamNonBlocking),
                           "spec_dfly_stream");
                check_cuda(cudaEventCreateWithFlags(&spec_dfly_fork, cudaEventDisableTiming),
                           "spec_dfly_fork");
                check_cuda(cudaEventCreateWithFlags(&spec_dfly_ready, cudaEventDisableTiming),
                           "spec_dfly_ready");
                d_l41_h_hat  = alloc(std::size_t(H) * 4);
                d_l41_h_tmp  = alloc(std::size_t(cfg.hc_mult) * H * 4);
                d_l41_hc_scr = alloc(kernels::ihc_mix_scratch_floats(1, int(cfg.hc_mult)) * 4);
            }
        }

        // Host / Disk ExpertDelivery + CPU experts
        if (offload) {
            std::vector<ExpertDeliveryLayer> del_layers;
            std::vector<CpuExpertLayer> cpu_layers;
            for (const auto& bank : model.expert_banks()) {
                del_layers.push_back(bank.delivery);
                cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                      std::int64_t(bank.gate_up_row_bytes),
                                      std::int64_t(bank.down_row_bytes)});
            }
            bool any_cpu = false;
            for (const auto& cl : cpu_layers) {
                if (CpuExperts::computes(cl, int(cfg.expert_latent_size), int(cfg.moe_intermediate))) {
                    any_cpu = true;
                }
            }
            ExpertDeliveryOptions dopts;
            dopts.pair_capacity = static_cast<std::uint32_t>(max_pairs);
            dopts.top_k         = cfg.top_k_experts;
            dopts.cache_bytes   = options.expert_cache_bytes;
            dopts.disk          = options.expert_disk;
            dopts.device_waits  = options.cuda_graphs;
            dopts.lock_primed   = options.lock_primed;
            // Mistral5 cost-aware tier (7aa706fe6). Hidden for the isolation control.
            dopts.tier.cost_aware = std::getenv("NINFER_COST_TIER") != nullptr;
            dopts.elastic = growing_kv;
            std::uint32_t mini_bank = options.expert_fxs ? 0U : 64U;
            if (const char* env = std::getenv("NINFER_HY4_MINI_BANK"); env && env[0]) {
                const long v = std::strtol(env, nullptr, 10);
                if (v == 0) { mini_bank = 0U; }
                else if (v >= 32 && v <= 256) { mini_bank = std::uint32_t(v); }
            }
            if (mini_bank > 0) {
                dopts.banks      = 2;
                dopts.bank_slots = mini_bank;
            }
            const bool m2_tier_control = [] {
                const char* e = std::getenv("NINFER_M2_TIER");
                return e && e[0] == '1';
            }();
            if (!m2_tier_control && !options.expert_fxs && mini_bank > 0) {
                // M3 Basalt-Ada + DDR4-aware offline-replay-validated tier defaults:
                // fast per-pass decay + Basalt-Ada LRU stamp tie-break + demand-only zero-extra-H2D
                // admission + non-evicting decode scratch + DDR4-balanced D2H churn + full-duplex reserve.
                dopts.decode_scratch_bank = true;
                dopts.demote_reserve      = 24U;
                dopts.tier.every          = 1U;
                dopts.tier.swaps          = 0U;
                dopts.tier.decay          = 0.95F;
                dopts.tier.gain_ratio     = 1.20F;
                dopts.tier.min_gain       = 1.50F;
                dopts.tier.min_count      = 1.0F;
                dopts.tier.seed_scale     = 0.05F;
                dopts.tier.prompt_scale   = 0.35F;
                dopts.tier.lru_ties       = true;
                // T3: a prompt neither counts nor evicts (iamwavecut/ninfer-all PR #1453), and a
                // victim routed in the last eight decode passes keeps a small lead (jesdga95/basalt
                // PR #4823). ExpertDelivery applies the same defaults; stating them here makes the
                // choice visible at the integration site.
                dopts.tier.prompt_policy         = ExpertTierOptions::PromptPolicy::Isolate;
                dopts.tier.recent_protect_passes = 8U;
                dopts.tier.recent_protect_bonus  = 1.0F;
            }
            auto env_f = [](const char* k, float def, float lo, float hi) {
                const char* e = std::getenv(k);
                if (!e || !e[0]) { return def; }
                char* end = nullptr;
                const float v = std::strtof(e, &end);
                return (end != e && std::isfinite(v)) ? std::max(lo, std::min(hi, v)) : def;
            };
            auto env_u = [](const char* k, std::uint32_t def, std::uint32_t lo, std::uint32_t hi) {
                const char* e = std::getenv(k);
                if (!e || !e[0]) { return def; }
                const long v = std::strtol(e, nullptr, 10);
                return (v >= long(lo) && v <= long(hi)) ? std::uint32_t(v) : def;
            };
            dopts.tier.every        = env_u("NINFER_TIER_EVERY", dopts.tier.every, 0U, 64U);
            dopts.tier.swaps        = env_u("NINFER_TIER_SWAPS", dopts.tier.swaps, 0U, 512U);
            dopts.tier.decay        = env_f("NINFER_TIER_DECAY", dopts.tier.decay, 0.50F, 0.999F);
            dopts.tier.gain_ratio   = env_f("NINFER_TIER_GAIN_RATIO", dopts.tier.gain_ratio, 1.0F, 4.0F);
            dopts.tier.min_gain     = env_f("NINFER_TIER_MIN_GAIN", dopts.tier.min_gain, 0.0F, 16.0F);
            dopts.tier.seed_scale   = env_f("NINFER_TIER_SEED_SCALE", dopts.tier.seed_scale, 0.0F, 2.0F);
            dopts.tier.prompt_scale = env_f("NINFER_TIER_PROMPT_SCALE", dopts.tier.prompt_scale, 0.0F, 2.0F);
            dopts.tier.recent_protect_passes =
                env_u("NINFER_TIER_RECENT_PROTECT", dopts.tier.recent_protect_passes, 0U, 64U);
            dopts.tier.recent_protect_bonus =
                env_f("NINFER_TIER_RECENT_BONUS", dopts.tier.recent_protect_bonus, 0.0F, 8.0F);
            dopts.demote_reserve    = env_u("NINFER_DEMOTE_RESERVE", dopts.demote_reserve, 0U, 128U);
            if (const char* env = std::getenv("NINFER_DECODE_SCRATCH"); env && env[0]) {
                dopts.decode_scratch_bank = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_HY4_BANKS"); env && env[0]) {
                const long b = std::strtol(env, nullptr, 10);
                if (b == 1 || b == 2) {
                    if (mini_bank == 0 || b == 2) { dopts.banks = std::uint32_t(b); }
                }
            }
            if (const char* env = std::getenv("NINFER_HY4_KEEP_FREE_MIB"); env && env[0]) {
                const unsigned long long mib = std::strtoull(env, nullptr, 10);
                if (mib >= 64 && mib <= 4096) { dopts.keep_free_bytes = std::uint64_t(mib) << 20; }
            } else {
                dopts.keep_free_bytes = 160ULL << 20;
            }
            delivery_keep_free = dopts.keep_free_bytes;
            if (options.expert_fxs) {
                if (!options.expert_profile || options.lock_primed) {
                    throw std::invalid_argument("Hy4 FXS requires an unlocked routing profile");
                }
                // d80fe3067, mistral5/pal2_experts.cpp: existing pinned regions
                // become exchange slots in place. Raw GGUF uses exact capacities,
                // with the two down formats sharing the normal free list.
                auto* fxs = &fxs_pool;
                for (const auto& bank : del_layers) {
                    for (const auto& blobs : bank.experts) {
                        if (blobs.size() != 2 || blobs[0].bytes > UINT32_MAX ||
                            blobs[1].bytes > UINT32_MAX || blobs[0].bytes <= blobs[1].bytes) {
                            throw std::invalid_argument("Hy4 FXS requires two raw GGUF blobs");
                        }
                        fxs->normal_bytes = std::max(fxs->normal_bytes, std::uint32_t(blobs[1].bytes));
                        fxs->large_bytes = std::max(fxs->large_bytes, std::uint32_t(blobs[0].bytes));
                    }
                }
                for (std::uint32_t l = 0; l < del_layers.size(); ++l) {
                    auto& exps = del_layers[l].experts;
                    for (std::uint32_t e = 0; e < exps.size(); ++e) {
                        // The pin cutoff may split an expert between the two blobs.
                        // FXS swaps whole experts, so leave all such experts on disk.
                        bool complete = exps[e].size() == 2;
                        for (const auto& blob : exps[e]) { complete &= blob.pinned != nullptr; }
                        if (!complete) { continue; }
                        for (std::uint8_t b = 0; b < exps[e].size(); ++b) {
                            auto& blob = exps[e][b];
                            if (blob.origin.empty() || blob.stored_bytes || blob.pal2_bytes) {
                                throw std::invalid_argument("Hy4 FXS requires raw file origins");
                            }
                            auto* at = const_cast<std::byte*>(static_cast<const std::byte*>(blob.pinned));
                            fxs->slots.push_back(FxsHostSlot{at, blob.pinned_device, blob.pinned_region,
                                std::uint32_t(blob.bytes), std::uint8_t(blob.bytes > fxs->normal_bytes),
                                std::int32_t(l), std::int32_t(e), std::int8_t(b)});
                        }
                    }
                }
                if (fxs->slots.empty()) { throw std::invalid_argument("Hy4 FXS needs pinned memory"); }
                dopts.fxs = true;
                dopts.fxs_host = fxs;
            }
            if (any_cpu && ((!options.expert_dma_share || *options.expert_dma_share < 1.0F) ||
                            short_prompt_cpu_enabled)) {
                cpu_experts = std::make_unique<CpuExperts>(
                    std::move(cpu_layers), int(cfg.expert_latent_size), int(cfg.moe_intermediate),
                    int(cfg.top_k_experts), cfg.swiglu_limit);
                dopts.cpu.products      = cpu_experts.get();
                dopts.cpu.input_bytes   = cpu_experts->input_bytes();
                dopts.cpu.product_bytes = cpu_experts->product_bytes();
                dopts.cpu.threads       = options.expert_cpu_threads;
                if (options.expert_dma_share && *options.expert_dma_share < 1.0F) {
                    dopts.cpu.share   = 1.0 - double(*options.expert_dma_share);
                    dopts.cpu.balance = false;
                } else {
                    dopts.cpu.balance = true;
                }
                d_cpu_input_buf = alloc(cpu_experts->input_bytes());
            }
            dopts.residents = expert_residents(model.storage_stats().device_bytes(0));
            delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                        std::move(del_layers), dopts);
        }
        if (delivery && delivery->mini_bank_slots() > 0) {
            sweep_max_tokens = std::min<std::uint32_t>(options.max_context, 10240U);
            if (const char* env = std::getenv("NINFER_HY4_SWEEP_MAX"); env && env[0]) {
                const unsigned long v = std::strtoul(env, nullptr, 10);
                if (v >= options.prefill_chunk && v <= options.max_context) {
                    sweep_max_tokens = std::uint32_t(v);
                }
            }
            sweep_min_tokens = options.prefill_chunk + 1;
            if (const char* env = std::getenv("NINFER_HY4_SWEEP_MIN"); env && env[0]) {
                const unsigned long v = std::strtoul(env, nullptr, 10);
                if (v >= 16 && v <= sweep_max_tokens) { sweep_min_tokens = std::uint32_t(v); }
            }
            for (int b = 0; b < 2; ++b) {
                d_sweep_mask[b] = DeviceBuffer(round_up(std::size_t(cfg.num_experts) * 4, kAlign));
                h_sweep_mask[b] = std::make_unique<PinnedHostBuffer>(std::size_t(cfg.num_experts) * 4);
                check_cuda(cudaEventCreateWithFlags(&sweep_bank_done[b], cudaEventDisableTiming),
                           "sweep_bank_done");
            }
            d_sweep_fids = DeviceBuffer(round_up(std::size_t(max_t) * cfg.top_k_experts * 4, kAlign));
            std::fprintf(stderr,
                         "hy4_flash: mini-bank streaming enabled (2x%u slots, sweep_max=%u, tile=%u)\n",
                         delivery->mini_bank_slots(), sweep_max_tokens, options.prefill_chunk);
        }
        // Last, when the host experts have their memory. Disk experts keep the page cache.
        if (engram_reader && model.expert_residency() != ExpertResidency::Disk) {
            (void)engram_reader->warm(qwen4_exp::NgramTableReader::kWarmReserve);
        }
    }

    ~Impl() {
        clear_early_engram();
        if (early_engram_submits > 0) {
            std::fprintf(stderr, "Hy4 early Engram: submits=%llu hits=%llu\n",
                         static_cast<unsigned long long>(early_engram_submits),
                         static_cast<unsigned long long>(early_engram_hits));
        }
        for (int b = 0; b < 2; ++b) {
            if (sweep_bank_done[b]) { (void)cudaEventDestroy(sweep_bank_done[b]); }
        }
        decode_graphs.clear();
        if (deq_stream) { (void)cudaStreamSynchronize(deq_stream); }
        if (deq_done) { (void)cudaEventDestroy(deq_done); }
        if (deq_fork) { (void)cudaEventDestroy(deq_fork); }
        if (deq_stream) { (void)cudaStreamDestroy(deq_stream); }
        if (la_stream) { (void)cudaStreamSynchronize(la_stream); }
        for (int s = 0; s < 2; ++s) {
            if (la_h2d_done[s]) { (void)cudaEventDestroy(la_h2d_done[s]); }
        }
        if (la_done) { (void)cudaEventDestroy(la_done); }
        if (la_fork) { (void)cudaEventDestroy(la_fork); }
        if (la_stream) { (void)cudaStreamDestroy(la_stream); }
        drain_spec_dfly();
        if (spec_dfly_stream) { (void)cudaStreamSynchronize(spec_dfly_stream); }
        if (spec_dfly_ready) { (void)cudaEventDestroy(spec_dfly_ready); }
        if (spec_dfly_fork) { (void)cudaEventDestroy(spec_dfly_fork); }
        if (spec_dfly_stream) { (void)cudaStreamDestroy(spec_dfly_stream); }
        kernels::dump_zero_census(stream);
    }

    void recount_kv_bytes() noexcept {
        std::uint64_t total = kv_fixed_bytes;
        for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
            total += sparse_caches[i].backing_bytes() + pool_caches[i].backing_bytes();
        }
        kv_bytes_total = total;
    }

    // Ensures sparse_caches and pool_caches for `sequence` are physically backed through
    // `end_pos` tokens, shrinking the elastic expert cache on demand while keeping launch
    // headroom for prefill_sweep temporary buffers and CUDA graphs.
    void ensure_kv_backed(std::uint32_t sequence, std::uint32_t end_pos) {
        if (!growing_kv || end_pos <= kv_backed_pos.at(sequence)) { return; }
        const std::uint32_t target = std::min<std::uint32_t>(
            options.max_context, std::uint32_t(round_up(end_pos, 256)));
        const std::uint32_t target_pools = std::min<std::uint32_t>(
            std::uint32_t(max_pools), (target + cfg.index_kpool - 1) / cfg.index_kpool);
        auto unmapped_need = [&]() -> std::size_t {
            std::size_t need = 0;
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                need += sparse_caches[i].region.unmapped_bytes(
                    std::size_t(sequence) * sparse_caches[i].row_bytes,
                    std::size_t(target) * sparse_caches[i].position_bytes);
                need += pool_caches[i].region.unmapped_bytes(
                    std::size_t(sequence) * pool_caches[i].row_bytes,
                    std::size_t(target_pools) * pool_caches[i].position_bytes);
            }
            return need;
        };
        auto apply_map = [&]() -> bool {
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                if (!sparse_caches[i].region.map(
                        std::size_t(sequence) * sparse_caches[i].row_bytes,
                        std::size_t(target) * sparse_caches[i].position_bytes, stream)) {
                    return false;
                }
                sparse_caches[i].backed[sequence] = std::max(sparse_caches[i].backed[sequence], target);
                if (!pool_caches[i].region.map(
                        std::size_t(sequence) * pool_caches[i].row_bytes,
                        std::size_t(target_pools) * pool_caches[i].position_bytes, stream)) {
                    return false;
                }
                pool_caches[i].backed[sequence] =
                    std::max(pool_caches[i].backed[sequence], target_pools);
            }
            return true;
        };
        const std::size_t need = unmapped_need();
        if (need == 0) {
            kv_backed_pos[sequence] = target;
            return;
        }
        const std::uint64_t reserve = std::max<std::uint64_t>(delivery_keep_free, 300ULL << 20);
        std::size_t free_b = 0, total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), "elastic kv mem info");
        if (delivery && free_b < need + reserve) {
            (void)delivery->shrink_cache(need + reserve - free_b);
        }
        while (!apply_map()) {
            if (!delivery || delivery->shrink_cache(std::max<std::size_t>(need, 64ULL << 20)) == 0) {
                recount_kv_bytes();
                throw InsufficientMemory(
                    "Hy4-Flash: insufficient device memory to grow elastic KV to " +
                    std::to_string(target) + " tokens");
            }
        }
        kv_backed_pos[sequence] = target;
        recount_kv_bytes();
    }

    // Releases KV granules beyond the short-conversation floor on sequence reset and restores
    // freed VRAM immediately back to the elastic expert cache.
    void release_kv(std::uint32_t sequence) {
        if (!growing_kv || kv_backed_pos.at(sequence) <= base_kv_tokens) { return; }
        check_cuda(ninfer::wait_for_stream(stream), "elastic kv release sync");
        const std::uint32_t base_pools = std::min<std::uint32_t>(
            std::uint32_t(max_pools), (base_kv_tokens + cfg.index_kpool - 1) / cfg.index_kpool);
        for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
            const std::size_t row_off = std::size_t(sequence) * sparse_caches[i].row_bytes;
            const std::size_t keep_b  = std::size_t(base_kv_tokens) * sparse_caches[i].position_bytes;
            if (sparse_caches[i].row_bytes > keep_b) {
                sparse_caches[i].region.unmap(row_off + keep_b, sparse_caches[i].row_bytes - keep_b);
            }
            sparse_caches[i].backed[sequence] = base_kv_tokens;

            const std::size_t prow_off = std::size_t(sequence) * pool_caches[i].row_bytes;
            const std::size_t pkeep_b  = std::size_t(base_pools) * pool_caches[i].position_bytes;
            if (pool_caches[i].row_bytes > pkeep_b) {
                pool_caches[i].region.unmap(prow_off + pkeep_b, pool_caches[i].row_bytes - pkeep_b);
            }
            pool_caches[i].backed[sequence] = base_pools;
        }
        kv_backed_pos[sequence] = base_kv_tokens;
        recount_kv_bytes();
        if (delivery) { (void)delivery->grow_cache(); }
    }

    void settle_early_engram() {
        if (!early_engram_inflight) { return; }
        early_engram_inflight = false;
        if (engram_reader) { engram_reader->wait(); }
        const std::size_t cnt = early_engram_inflight_count;
        early_engram_inflight_count = 0;
        if (cnt <= 1) {
            if (early_engram_inflight_idx < early_engram.size()) {
                early_engram[early_engram_inflight_idx].ready = true;
            }
            return;
        }
        const std::size_t row_bytes_per_tok =
            cfg.engram.layers.size() * cfg.engram.columns() * engram_row_bytes;
        for (std::size_t k = 0; k < cnt; ++k) {
            const std::size_t idx = early_engram_inflight_idx + k;
            if (idx >= early_engram.size()) { break; }
            std::memcpy(early_engram[idx].raw.data(),
                        early_engram_batch_raw.data() + k * row_bytes_per_tok,
                        row_bytes_per_tok);
            early_engram[idx].ready = true;
        }
    }

    void clear_early_engram() {
        settle_early_engram();
        early_engram.clear();
    }

    void submit_early_engram_row(std::uint32_t seq, std::uint32_t pos, std::int32_t tok,
                                 const EngramHasher::History& hist_before) {
        if (engram_reader == nullptr || hasher == nullptr || engram_async_pending) { return; }
        settle_early_engram();
        const std::size_t n_e = cfg.engram.layers.size();
        const std::size_t n_cols = cfg.engram.columns();
        const std::size_t rows_n = n_e * n_cols;
        if (rows_n == 0) { return; }
        EarlyEngramRow er;
        er.seq = seq;
        er.pos = pos;
        er.token = tok;
        er.hist_before = hist_before;
        er.ids.resize(rows_n);
        er.raw.resize(rows_n * engram_row_bytes);
        EngramHasher::History hcopy = hist_before;
        std::int32_t t1[1] = {tok};
        hasher->rows(hcopy, t1, er.ids.data(), &er.valid, /*advance=*/false);
        if (early_engram.capacity() < 32) { early_engram.reserve(32); }
        early_engram.push_back(std::move(er));
        early_engram_inflight_idx   = early_engram.size() - 1;
        early_engram_inflight_count = 1;
        auto& slot = early_engram[early_engram_inflight_idx];
        engram_reader->submit(slot.ids, slot.raw);
        early_engram_inflight = true;
        ++early_engram_submits;
    }

    void submit_early_engram_batch(std::uint32_t seq, std::uint32_t pos0,
                                   std::span<const std::int32_t> toks,
                                   EngramHasher::History hist_before) {
        if (engram_reader == nullptr || hasher == nullptr || engram_async_pending || toks.empty()) {
            return;
        }
        if (toks.size() == 1) {
            submit_early_engram_row(seq, pos0, toks[0], hist_before);
            return;
        }
        settle_early_engram();
        const std::size_t n_e    = cfg.engram.layers.size();
        const std::size_t n_cols = cfg.engram.columns();
        const std::size_t rows_n = n_e * n_cols;
        if (rows_n == 0) { return; }
        const std::size_t cnt       = toks.size();
        const std::size_t first_idx = early_engram.size();
        if (early_engram.capacity() < first_idx + cnt) { early_engram.reserve(first_idx + cnt); }
        early_engram_batch_ids.resize(cnt * rows_n);
        early_engram_batch_raw.resize(cnt * rows_n * engram_row_bytes);
        const std::uint32_t keep = cfg.engram.ngram_size - 1;
        for (std::size_t k = 0; k < cnt; ++k) {
            EarlyEngramRow er;
            er.seq         = seq;
            er.pos         = pos0 + std::uint32_t(k);
            er.token       = toks[k];
            er.hist_before = hist_before;
            er.ids.resize(rows_n);
            er.raw.resize(rows_n * engram_row_bytes);
            EngramHasher::History hcopy = hist_before;
            std::int32_t t1[1]          = {toks[k]};
            hasher->rows(hcopy, t1, er.ids.data(), &er.valid, /*advance=*/false);
            std::memcpy(early_engram_batch_ids.data() + k * rows_n, er.ids.data(),
                        rows_n * sizeof(std::uint64_t));
            early_engram.push_back(std::move(er));
            hist_before.push(hasher->compressed(toks[k]), keep);
        }
        early_engram_inflight_idx   = first_idx;
        early_engram_inflight_count = cnt;
        engram_reader->submit(early_engram_batch_ids, early_engram_batch_raw);
        early_engram_inflight = true;
        early_engram_submits += cnt;
    }

    void join_pre_verify_la() {
        if (pre_verify_la_pending) {
            if (la_done != nullptr) {
                check_cuda(cudaStreamWaitEvent(stream, la_done, 0), "pre-verify la join");
            }
            pre_verify_la_pending = false;
        }
    }

    void drain_spec_dfly() {
        if (!spec_dfly_pending || !dfly21) { return; }
        [&](auto& drafter) {
            if constexpr (requires {
                              drafter.try_consume_speculative(
                                  std::int32_t(0), std::int32_t(0), std::int32_t(0),
                                  static_cast<std::int32_t*>(nullptr),
                                  static_cast<float*>(nullptr),
                                  std::function<bool(const float*, int)>{}, stream);
                          }) {
                (void)drafter.try_consume_speculative(-1, -1, 0, nullptr, nullptr, {}, stream);
            }
        }(*dfly21);
        spec_dfly_pending = false;
    }

    bool wants_la_pre2() const noexcept {
        if (!delivery) { return false; }
        return la_pre2_enabled || delivery->lookahead_wants_pre2();
    }

    bool wants_la_pre3() const noexcept {
        if (!delivery || !la_pre3_enabled) { return false; }
        bool wants = true;
        [&](const auto& d) {
            if constexpr (requires { d.lookahead_wants_pre3(); }) {
                wants = d.lookahead_wants_pre3();
            }
        }(*delivery);
        return wants;
    }

    void kick_delivery_lookahead() {
        if (!delivery) { return; }
        [&](auto& d) {
            if constexpr (requires { d.kick_lookahead(); }) { d.kick_lookahead(); }
        }(*delivery);
    }

    bool can_fuse_q8_for(const LinearMatrix& ref, int T, int k, bool& out_trans) const noexcept {
        out_trans = false;
        if (!cache_q8_act_enabled || ref.is_bf16 ||
            (ref.w.qtype != QType::GGUF_Q8_0 && ref.w.qtype != QType::GGUF_Q6_K) ||
            T < 1 || T > kMaxDecodeGraphT || T > gguf::vector_columns(ref.ggml) ||
            gguf::vector_activation_f16_sums(ref.ggml) || (k & 31) != 0) {
            return false;
        }
        out_trans = gguf::vector_activation_transposed(ref.ggml, T);
        return !out_trans || (k & 127) == 0;
    }

    // Generic linear product: out[T][m.rows] (FP32) = x[T][m.k] (BF16) @ W.T
    // When cached_q8 != nullptr, reuses the pre-quantized Q8_1 activation buffer for Q8_0
    // sibling projections (bit-exact; eliminates redundant quantize_vector_kernel launches).
    void project_f32(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out,
                     const void* cached_q8 = nullptr) {
        if (m.is_bf16) {
            kernels::gemm_bf16_f32(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool guard = gguf::vector_activation_f16_sums(m.ggml);
            const void* act_p = d_mat_act.p;
            if (cached_q8 != nullptr && !guard &&
                (m.w.qtype == QType::GGUF_Q8_0 || m.w.qtype == QType::GGUF_Q6_K)) {
                act_p = cached_q8;
            } else {
                const __nv_bfloat16* xin = x;
                if (guard) {
                    check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(T) * m.k * 2,
                                               cudaMemcpyDeviceToDevice, stream),
                               "guard copy");
                    kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, T,
                                           static_cast<float*>(d_guard_scale.p), stream);
                    xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
                }
                const bool trans = gguf::vector_activation_transposed(m.ggml, T);
                gguf::quantize_vector_activation(xin, m.k, T, nullptr, d_mat_act.p, stream, trans);
            }
            gguf::VectorOutput vo;
            vo.f32           = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, act_p, T, vo,
                                 stream);
            if (guard) {
                kernels::unscale_columns(out, m.rows, m.rows, T,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
            return;
        }
        const int pk = gguf::matrix_padded_k(m.k);
        if (gguf::has_matrix_kernel(m.ggml) && m.rows % 128 == 0 && pk % 512 == 0 &&
            (pk == m.k || m.k % 32 == 0)) {
            const bool tail  = pk != m.k;
            const bool guard = gguf::matrix_activation_f16_sums(m.ggml);
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(T) * m.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "guard copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, T,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            if (tail) {
                gguf::quantize_matrix_activation_padded(m.ggml, xin, m.k, T, nullptr, d_mat_act.p,
                                                        stream);
            } else {
                gguf::quantize_matrix_activation(m.ggml, xin, m.k, T, nullptr, d_mat_act.p, stream);
            }
            gguf::matrix_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, pk, d_mat_act.p, T, out,
                                 m.rows, d_mat_fixup.p, stream, tail);
            if (guard) {
                kernels::unscale_columns(out, m.rows, m.rows, T,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
            return;
        }
        gguf::dequantized_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, x, T, out, m.rows,
                                  d_dequant.p, d_dequant.bytes, stream);
    }

    // Prefill-only sibling matrix activation quantization cache (bit-exact with project_f32;
    // eliminates redundant quantize_matrix_activation launches for q_a/idx_k/gate, q_b/idx_q_b,
    // mlp_gate/mlp_up, and shared_gate/shared_up).
    const void* prepare_mat_act(const LinearMatrix& m, const __nv_bfloat16* x, int T, void* dst) {
        if (dst == nullptr || m.is_bf16 || T <= gguf::vector_columns(m.ggml)) { return nullptr; }
        const int pk = gguf::matrix_padded_k(m.k);
        if (!gguf::has_matrix_kernel(m.ggml) || m.rows % 128 != 0 || pk != m.k ||
            pk % 512 != 0 || gguf::matrix_activation_f16_sums(m.ggml)) {
            return nullptr;
        }
        gguf::quantize_matrix_activation(m.ggml, x, m.k, T, nullptr, dst, stream);
        return dst;
    }

    void project_f32_mat_cached(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out,
                                const void* cached_mat_act, int cached_k, gguf::GgmlType cached_ggml) {
        if (cached_mat_act != nullptr && !m.is_bf16 && m.k == cached_k &&
            m.ggml == cached_ggml && T > gguf::vector_columns(m.ggml) &&
            gguf::has_matrix_kernel(m.ggml) && m.rows % 128 == 0 &&
            gguf::matrix_padded_k(m.k) == m.k && m.k % 512 == 0 &&
            !gguf::matrix_activation_f16_sums(m.ggml)) {
            gguf::matrix_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, cached_mat_act, T,
                                 out, m.rows, d_mat_fixup.p, stream, false);
            return;
        }
        project_f32(m, x, T, out);
    }

    // Ported/adapted from iamwavecut/ninfer-all 71ba39884 (src/models/hy4_flash/executor.cpp):
    // decides whether a call of T tokens runs block `pl`'s routed experts on the vector kernels
    // with a CPU share of cache misses (9..64 tok short prompts & wide decode/verify).
    [[nodiscard]] bool vector_call(const PreparedLayer& pl, int T, bool prompt) const {
        if (T <= gguf::kMaxVectorColumns) { return true; }
        if (T > CpuExperts::kMaxTokens || !delivery || !cpu_experts) { return false; }
        if (!cpu_experts->supports(std::size_t(pl.moe_idx))) { return false; }
        const auto memory = delivery->memory();
        std::size_t total_experts = 0;
        for (const auto& lyr : layers) {
            if (!lyr.is_dense) { total_experts += cfg.num_experts; }
        }
        if (std::size_t(memory.cache_slots) >= total_experts) { return false; }
        if (model.expert_residency() == ExpertResidency::Host) { return true; }
        // On Disk residency with HostTier RAM cache, opt-in NINFER_HY4_SHORT_PROMPT_CPU=1
        // lets Ryzen CPU compute RAM-hit misses on short prompts (9..64) & wide verify.
        if (short_prompt_cpu_enabled && (prompt || T > kMaxDecodeGraphT)) { return true; }
        if (!prompt && (!options.expert_dma_share || *options.expert_dma_share < 1.0F)) {
            return true;
        }
        return false;
    }

    std::size_t layout_phase_scratch(int lt, std::byte* base) {
        const int H       = int(cfg.hidden_size);
        const int max_nh  = int(cfg.max_attention_heads());
        const int qk_dim  = int(cfg.qk_head_dim());
        const int v_dim   = int(cfg.v_head_dim);
        const int kv_l    = int(cfg.kv_lora_rank);
        const int qk_r    = int(cfg.qk_rope_head_dim);
        const int qk_n    = int(cfg.qk_nope_head_dim);
        const int max_ff  = int(std::max(cfg.intermediate_size, cfg.shared_intermediate()));
        const int sh_int  = int(cfg.shared_intermediate());
        const int mpairs  = lt * int(cfg.top_k_experts);
        const bool bind   = (base != nullptr);
        std::size_t peak  = 0;
        auto bump = [&](std::size_t& cur, ScratchView& view, std::size_t bytes) {
            const std::size_t sz = round_up(std::max<std::size_t>(bytes, 256), kAlign);
            if (bind) { view = {base + cur, sz}; }
            cur += sz;
        };
        const std::size_t guard_sz = round_up(std::size_t(lt) * std::size_t(phase_max_k) * 2, kAlign);
        if (bind) { d_guard_bf16 = {base, guard_sz}; }
        {
            std::size_t c = guard_sz;
            if (cfg.engram.enabled()) {
                bump(c, d_eng_rows, std::size_t(lt) * cfg.engram.columns() * cfg.engram.head_dim * 2);
                bump(c, d_eng_kv, std::size_t(lt) * (cfg.hc_mult + 1) * H * 4);
            }
            peak = std::max(peak, c);
        }
        {
            std::size_t c = guard_sz;
            bump(c, d_attn_lat, std::size_t(lt) * max_nh * kv_l * 2);
            bump(c, d_attn_gate, std::size_t(lt) * max_nh * v_dim * 4);
            const std::size_t after_lat = c;
            bump(c, d_q_a, std::size_t(lt) * cfg.q_lora_rank * 4);
            bump(c, d_q_a_bf16, std::size_t(lt) * cfg.q_lora_rank * 2);
            bump(c, d_q_b, std::size_t(lt) * max_nh * qk_dim * 4);
            bump(c, d_q_nope_bf16, std::size_t(lt) * max_nh * qk_n * 2);
            bump(c, d_q_pe, std::size_t(lt) * max_nh * qk_r * 4);
            bump(c, d_q_abs, std::size_t(lt) * max_nh * kv_l * 4);
            bump(c, d_q_packed, std::size_t(lt) * max_nh * lat_dim * 2);
            bump(c, d_kv_pe, std::size_t(lt) * lat_dim * 4);
            bump(c, d_idx_q, std::size_t(lt) * cfg.index_heads * cfg.index_dim * 4);
            bump(c, d_idx_k, std::size_t(lt) * cfg.index_dim * 4);
            bump(c, d_idx_iv, std::size_t(lt) * cfg.index_dim * 4);
            bump(c, d_idx_ig, std::size_t(lt) * cfg.index_dim * 4);
            bump(c, d_idx_w, std::size_t(lt) * cfg.index_heads * 4);
            bump(c, d_idx_scores, std::size_t(lt) * std::max(max_pools, 1) * 4);
            bump(c, d_vis_pos, std::size_t(lt) * cfg.index_topk * 4);
            bump(c, d_vis_count, std::size_t(lt) * 4);
            peak = std::max(peak, c);
            std::size_t c2 = after_lat;
            bump(c2, d_attn_v, std::size_t(lt) * max_nh * v_dim * 4);
            bump(c2, d_attn_gated, std::size_t(lt) * max_nh * v_dim * 2);
            peak = std::max(peak, c2);
        }
        {
            std::size_t c = guard_sz;
            bump(c, d_mlp_gate, std::size_t(lt) * max_ff * 4);
            bump(c, d_mlp_up, std::size_t(lt) * max_ff * 4);
            bump(c, d_mlp_mid, std::size_t(lt) * max_ff * 2);
            peak = std::max(peak, c);
        }
        {
            std::size_t c = guard_sz;
            bump(c, d_moe_up_f32, std::size_t(lt) * H * 4);
            bump(c, d_shared_f32, std::size_t(lt) * H * 4);
            const std::size_t after_out = c;
            bump(c, d_router_lg, std::size_t(lt) * cfg.num_experts * 4);
            bump(c, d_exp_ids, std::size_t(mpairs) * 4);
            bump(c, d_exp_wt, std::size_t(mpairs) * 4);
            bump(c, d_routed_in, std::size_t(lt) * cfg.expert_latent_size * 4);
            bump(c, d_routed_bf16, std::size_t(lt) * cfg.expert_latent_size * 2);
            bump(c, d_moe_route, gguf::moe_split_routing_bytes(int(cfg.num_experts), mpairs));
            bump(c, d_moe_gu_out, std::size_t(mpairs) * 2 * cfg.moe_intermediate * 4);
            bump(c, d_moe_mid_bf16, std::size_t(mpairs) * cfg.moe_intermediate * 2);
            bump(c, d_moe_dn_out, std::size_t(mpairs) * cfg.expert_latent_size * 4);
            bump(c, d_moe_fixed, std::size_t(lt) * cfg.expert_latent_size * 8);
            bump(c, d_moe_lat_f32, std::size_t(lt) * cfg.expert_latent_size * 4);
            bump(c, d_moe_lat_bf16, std::size_t(lt) * cfg.expert_latent_size * 2);
            peak = std::max(peak, c);
            std::size_t c2 = after_out;
            bump(c2, d_sh_wide_gate, std::size_t(lt) * sh_int * 4);
            bump(c2, d_sh_wide_up, std::size_t(lt) * sh_int * 4);
            bump(c2, d_sh_wide_mid, std::size_t(lt) * sh_int * 2);
            peak = std::max(peak, c2);
        }
        return peak;
    }

    // The one place a prompt-only allocation asks the elastic expert cache for memory. It returns
    // the bytes the cache actually freed, which may be less than asked: every caller reads
    // cudaMemGetInfo again before it relies on them. span_lent says the cache is short until
    // give_back_cache() runs, which every exit of forward_into guarantees (SpanScope).
    std::uint64_t lend_from_cache(std::uint64_t bytes) {
        if (!delivery || !growing_kv || bytes == 0) { return 0; }
        span_lent = true;
        return delivery->shrink_cache(bytes);
    }

    std::uint64_t free_device_bytes(const char* what) {
        std::size_t free_b = 0, total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), what);
        return free_b;
    }

    // Gives the cache the memory it lent. Idempotent and safe with nothing lent: grow_cache takes
    // only free memory beyond keep_free_bytes, so memory that is still allocated cannot be taken.
    void give_back_cache() {
        if (delivery && growing_kv) { (void)delivery->grow_cache(); }
        span_lent = false;
    }

    // The wide phase's extra scratch (decode keeps its own 6 MiB). Maps it, borrowing the shortfall
    // from the cache; unmaps it and gives the cache the memory back. A failed map gives back what
    // was lent before it throws, so a refusal strands nothing.
    void ensure_wide_phase_scratch(bool want_wide) {
        if (!phase_elastic || want_wide == phase_wide_mapped) { return; }
        check_cuda(ninfer::wait_for_stream(stream), "wide phase scratch sync");
        if (want_wide) {
            const std::uint64_t need = wide_phase_bytes - dec_phase_bytes;
            // Lend first, so the map finds the scratch AND the reserve free; then map. A cache that
            // gave less than asked is asked once more for what is still missing, never in a loop.
            bool ok = false;
            for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
                if (delivery) {
                    const std::uint64_t free_b = free_device_bytes("wide phase meminfo");
                    if (free_b < need + delivery_keep_free) {
                        (void)lend_from_cache(need + delivery_keep_free - free_b);
                    }
                }
                ok = g_phase_scratch.map(dec_phase_bytes, need);
                if (!delivery) { break; }
            }
            if (!ok) {
                try { give_back_cache(); } catch (...) {}
                throw std::runtime_error("hy4_flash: failed to map elastic wide workspace");
            }
            phase_wide_mapped = true;
            (void)layout_phase_scratch(max_t, static_cast<std::byte*>(g_phase_scratch.data()));
        } else {
            g_phase_scratch.unmap(dec_phase_bytes, wide_phase_bytes - dec_phase_bytes);
            phase_wide_mapped = false;
            (void)layout_phase_scratch(kMaxDecodeGraphT, static_cast<std::byte*>(g_phase_scratch.data()));
            if (delivery) {
                (void)delivery->grow_cache(); // takes every free byte beyond the reserve
                span_lent = false;
            }
        }
    }

    // Owns the wide scratch only if this guard mapped it. A guard nested in another's span (a
    // prompt call whose pieces run inside it) finds it mapped and leaves it alone, so an inner
    // exit can never unmap the workspace an outer sweep is still using.
    struct WideScratchGuard {
        Impl& impl;
        bool owns = false;
        WideScratchGuard(Impl& i, bool need) : impl(i) {
            if (need && i.phase_elastic && !i.phase_wide_mapped) {
                impl.ensure_wide_phase_scratch(true);
                owns = true;
            }
        }
        WideScratchGuard(const WideScratchGuard&)            = delete;
        WideScratchGuard& operator=(const WideScratchGuard&) = delete;
        // The ordinary exit, whose failure the caller sees.
        void release() {
            if (owns) {
                owns = false;
                impl.ensure_wide_phase_scratch(false);
            }
        }
        ~WideScratchGuard() {
            if (owns) {
                try { impl.ensure_wide_phase_scratch(false); } catch (...) {}
            }
        }
    };

    // A sweep's hold on the delivery's sweep state: sweep_prepare to sweep_finish. finish() ends it
    // on the normal path; an exception ends it from the destructor, so the second mini-bank never
    // stays mapped (and charged twice by the next sweep's accounting) after a failed sweep.
    struct SweepScope {
        Impl& impl;
        bool open = true;
        explicit SweepScope(Impl& i) : impl(i) {}
        SweepScope(const SweepScope&)            = delete;
        SweepScope& operator=(const SweepScope&) = delete;
        void finish() {
            if (open) {
                open = false;
                impl.delivery->sweep_finish(impl.stream);
            }
        }
        ~SweepScope() {
            if (open) {
                try { impl.delivery->sweep_finish(impl.stream); } catch (...) {}
            }
        }
    };

    // One prompt call's hold on cache memory it lent. The normal exits of forward_into give the
    // memory back themselves, where the call's logits are known to have landed; if the call ends
    // in an exception after a lend, this returns it while the stack unwinds, once every buffer of
    // the failed call is freed (the guard is declared before them).
    struct SpanScope {
        Impl& impl;
        int exceptions;
        explicit SpanScope(Impl& i) : impl(i), exceptions(std::uncaught_exceptions()) {}
        SpanScope(const SpanScope&)            = delete;
        SpanScope& operator=(const SpanScope&) = delete;
        ~SpanScope() {
            if (std::uncaught_exceptions() > exceptions && impl.span_lent) {
                try { impl.give_back_cache(); } catch (...) {} // under the error that ends the call
            }
        }
    };

    void project_bf16(const LinearMatrix& m, const __nv_bfloat16* x, int T, __nv_bfloat16* out) {
        if (m.is_bf16 && m.bf16 == nullptr && bf16e4_head.valid()) {
            if (T <= 32) {
                bf16e4_head.gemv_bf16(x, T, out, stream);
                return;
            }
            // Wide T > 8 (e.g., ninfer-perplexity): bit-exact unpack tile-by-tile into d_dequant
            // and invoke cuBLAS with ldc = full vocab rows -> 0.000e+00 match with raw BF16!
            const int tile_rows = std::max(1, int(d_dequant.bytes / (std::size_t(m.k) * 2)));
            auto* tmp_w = static_cast<__nv_bfloat16*>(d_dequant.p);
            for (int r0 = 0; r0 < m.rows; r0 += tile_rows) {
                const int rc = std::min(tile_rows, m.rows - r0);
                bf16e4_head.unpack_rows(r0, rc, tmp_w, stream);
                kernels::gemm_bf16_bf16(rc, T, m.k, tmp_w, x, out + r0, stream, m.rows);
            }
            return;
        }
        if (m.is_bf16) {
            kernels::gemm_bf16_bf16(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool trans = gguf::vector_activation_transposed(m.ggml, T);
            gguf::quantize_vector_activation(x, m.k, T, nullptr, d_mat_act.p, stream, trans);
            gguf::VectorOutput vo;
            vo.bf16          = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, d_mat_act.p, T, vo,
                                 stream);
            return;
        }
        // Chunked FP32 -> BF16 via preallocated d_logits_tmp (no dynamic GPU allocations).
        for (int off = 0; off < T; off += kLogitTmpChunk) {
            const int n = std::min(kLogitTmpChunk, T - off);
            project_f32(m, x + std::int64_t(off) * m.k, n, static_cast<float*>(d_logits_tmp.p));
            kernels::f32_to_bf16(static_cast<const float*>(d_logits_tmp.p),
                                 out + std::int64_t(off) * m.rows, std::int64_t(n) * m.rows, stream);
        }
    }

    void project_router(const PreparedLayer& pl, const __nv_bfloat16* x_bf16, const float* x_f32,
                        int T, float* out, cudaStream_t st) const {
        if (pl.router_bf16 != nullptr) {
            kernels::gemv_bf16_f32_router(int(cfg.num_experts), T, int(cfg.hidden_size),
                                          pl.router_bf16, x_bf16, out, st);
        } else {
            kernels::gemm_f32(int(cfg.num_experts), T, int(cfg.hidden_size), pl.router, x_f32, out,
                              st);
        }
    }

    // Dequantize head matrix [heads * rows_per_head, k] to BF16 (or direct pointer if BF16).
    const __nv_bfloat16* head_weights_bf16(const LinearMatrix& m) {
        if (m.is_bf16) { return m.bf16; }
        gguf::dequantize_rows(m.ggml, m.w.qdata, m.row_bytes, m.k, nullptr, m.rows,
                              static_cast<__nv_bfloat16*>(d_dequant.p), m.k, stream);
        return static_cast<const __nv_bfloat16*>(d_dequant.p);
    }

    // Batched per-head linear projection [T][heads][k] (BF16) @ m[heads][n][k].T -> [T][heads][n]
    // (FP32). For decode T=1..8 with Q8_0 weights, reads Q8_0 directly (no BF16 dequant roundtrip).
    void project_head_f32(const LinearMatrix& m, int T, int heads, int n, int k,
                          const __nv_bfloat16* a, int a_head_stride, int a_token_stride,
                          float* out, int out_head_stride, int out_token_stride,
                          bool pre_dequantized = false) {
        if (direct_head_q8_enabled && !m.is_bf16 && m.w.qtype == QType::GGUF_Q8_0 && T >= 1 &&
            T <= kMaxDecodeGraphT && (k & 31) == 0 && k <= 1024) {
            kernels::batched_head_gemv_q8_0_bf16(T, heads, n, k, a, a_head_stride, a_token_stride,
                                                 static_cast<const std::uint8_t*>(m.w.qdata),
                                                 m.row_bytes, out, out_head_stride,
                                                 out_token_stride, stream);
            return;
        }
        const __nv_bfloat16* w_bf16 =
            pre_dequantized ? static_cast<const __nv_bfloat16*>(d_dequant.p) : head_weights_bf16(m);
        kernels::batched_head_gemm_bf16_f32(T, heads, n, k, a, a_head_stride, a_token_stride,
                                            w_bf16, out, out_head_stride, out_token_stride, stream);
    }

    // Batch up to kMaxVectorJobs sibling Q8_0 decode projections sharing the same K, row_bytes,
    // and pre-quantized Q8_1 activation into one gguf::vector_products() launch (100% bit-exact:
    // executes the exact same vec_rows per product; zero new CUDA kernels).
    struct BatchLinearOut {
        const LinearMatrix* m = nullptr;
        float* out            = nullptr;
    };
    void project_f32_batch(std::span<const BatchLinearOut> items, const __nv_bfloat16* x, int T,
                           const void* cached_q8) {
        if (items.empty()) { return; }
        bool can_batch = fuse_q8_vec_enabled && cached_q8 != nullptr && items.size() >= 2 &&
                         items.size() <= std::size_t(gguf::kMaxVectorJobs);
        if (can_batch) {
            const LinearMatrix& m0 = *items[0].m;
            if (m0.is_bf16 ||
                (m0.w.qtype != QType::GGUF_Q8_0 && m0.w.qtype != QType::GGUF_Q6_K) ||
                T < 1 || T > gguf::vector_columns(m0.ggml) ||
                gguf::vector_activation_f16_sums(m0.ggml)) {
                can_batch = false;
            } else {
                for (std::size_t i = 1; i < items.size(); ++i) {
                    const LinearMatrix& mi = *items[i].m;
                    if (mi.is_bf16 || mi.ggml != m0.ggml || mi.row_bytes != m0.row_bytes ||
                        mi.k != m0.k) {
                        can_batch = false;
                        break;
                    }
                }
            }
        }
        if (can_batch) {
            const LinearMatrix& m0 = *items[0].m;
            std::array<gguf::VectorJob, gguf::kMaxVectorJobs> jobs{};
            for (std::size_t i = 0; i < items.size(); ++i) {
                gguf::VectorOutput vo;
                vo.f32           = items[i].out;
                vo.column_stride = items[i].m->rows;
                jobs[i]          = {items[i].m->w.qdata, items[i].m->rows, cached_q8, vo};
            }
            gguf::vector_products(m0.ggml, m0.row_bytes, m0.k,
                                  std::span<const gguf::VectorJob>(jobs.data(), items.size()), T,
                                  stream);
            return;
        }
        for (const auto& it : items) { project_f32(*it.m, x, T, it.out, cached_q8); }
    }

    // Helper: quantize a Q8_1 activation buffer once for sibling Q8_0 decode projections.
    const void* maybe_cache_q8(const LinearMatrix& ref, const __nv_bfloat16* x, int T,
                               DeviceBuffer& dst) {
        if (!cache_q8_act_enabled || ref.is_bf16 ||
            (ref.w.qtype != QType::GGUF_Q8_0 && ref.w.qtype != QType::GGUF_Q6_K) ||
            T < 1 || T > kMaxDecodeGraphT || T > gguf::vector_columns(ref.ggml) ||
            gguf::vector_activation_f16_sums(ref.ggml) || dst.p == nullptr) {
            return nullptr;
        }
        const bool trans = gguf::vector_activation_transposed(ref.ggml, T);
        gguf::quantize_vector_activation(x, ref.k, T, nullptr, dst.p, stream, trans);
        return dst.p;
    }

    enum class ExpertSubsetStage { Full, GateUp, Down };

    // Run routed experts on one GPU (ids [T * top_k], weights [T * top_k], tables [4 * E])
    // accumulating weighted latent outputs into `fixed_sums` [T][exp_lat] (2^-32 fixed-point).
    void run_experts_gpu(const PreparedLayer& pl, const void* const* tables,
                         const std::int32_t* ids, const float* weights, const __nv_bfloat16* x_bf16,
                         const float* x_guard, int T, bool is_wide, void* route_buf_p,
                         void* act_buf_p, void* gu_buf_p, void* mid_buf_p,
                         void* dn_buf_p, unsigned long long* fixed_sums, cudaStream_t st,
                         const ExpertDelivery::Call* split = nullptr,
                         const std::function<void()>& before_await = {}) {
        const int E     = int(cfg.num_experts);
        const int K     = int(cfg.top_k_experts);
        const int lat   = int(cfg.expert_latent_size);
        const int width = int(cfg.moe_intermediate);
        const int pairs = T * K;
        const int max_a = std::min(pairs, E);

        gguf::MoeTable t_gu{tables + 2 * E, pl.exp_gu_rb, 2 * width, lat, true, options.nvfp4_a4};
        gguf::MoeTable t_dn{tables + 3 * E, pl.exp_dn_rb, lat, width, true, options.nvfp4_a4};

        const bool use_mat_gu =
            is_wide && gguf::moe_matrix_supported(pl.exp_gu_ggml, 2 * width, lat, true,
                                                  options.nvfp4_a4);
        const bool use_mat_dn =
            is_wide &&
            gguf::moe_matrix_supported(pl.exp_dn_ggml, lat, width, true, options.nvfp4_a4);

        // Hybrid split vector/matrix MoE for T=9..24 (reuses in-tree gguf::moe_sort_routes_split,
        // adapted from src/ops/moe_experts/moe_latent_gguf.cu): 1..3-pair experts stay on
        // moe_vector_product while >=4-pair experts run INT8 TC moe_matrix_product.
        const bool divided = split_moe_enabled && (use_mat_gu || use_mat_dn) && T > 8 &&
                             T <= kMaxDecodeGraphT && (split == nullptr || split->products == nullptr);
        const bool cache_x_q8 =
            d_moe_x_q8.p != nullptr && T <= kMaxDecodeGraphT &&
            ((split != nullptr && !use_mat_gu) || divided);
        if (cache_x_q8) {
            gguf::quantize_vector_activation(x_bf16, lat, T, nullptr, d_moe_x_q8.p, st,
                                             gguf::vector_activation_transposed(pl.exp_gu_ggml, T));
        }
        const auto project = [&](const std::int32_t* active_ids,
                                 ExpertSubsetStage stage = ExpertSubsetStage::Full) {
            gguf::MoeSplitRouting sr{};
            if (divided) {
                sr = gguf::moe_sort_routes_split(active_ids, pairs, E, /*vector_pairs=*/3,
                                                 route_buf_p, st);
            } else {
                sr.all    = gguf::moe_sort_routes(active_ids, pairs, E, route_buf_p, st);
                sr.vector = sr.all;
                sr.matrix = sr.all;
            }
            const int vec_chunk = divided ? 4 : (T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8)));
            if (stage != ExpertSubsetStage::Down) {
                if (use_mat_gu) {
                    const auto plan =
                        gguf::moe_matrix_activation(pl.exp_gu_ggml, lat, options.nvfp4_a4);
                    gguf::quantize_moe_matrix_activation(plan, x_bf16, sr.all, pairs, K, act_buf_p,
                                                         st);
                    gguf::moe_matrix_product(pl.exp_gu_ggml, t_gu, sr.matrix, max_a, pairs, true,
                                             act_buf_p, static_cast<float*>(gu_buf_p), st);
                }
                if (!use_mat_gu || divided) {
                    void* gu_act = cache_x_q8 ? d_moe_x_q8.p : act_buf_p;
                    if (!cache_x_q8) {
                        gguf::quantize_vector_activation(
                            x_bf16, lat, T, nullptr, act_buf_p, st,
                            gguf::vector_activation_transposed(pl.exp_gu_ggml, T));
                    }
                    gguf::MoeOutput mo;
                    mo.f32 = static_cast<float*>(gu_buf_p);
                    gguf::moe_vector_product(pl.exp_gu_ggml, t_gu, sr.vector, max_a, K, K, gu_act, T,
                                             mo, vec_chunk, st);
                }
            }
            // GateUp-only leaves its complete product in gu_buf (d_moe_gu_out). T2's
            // one-expert/one-outstanding scratch guard prevents overwrite before Down.
            if (stage == ExpertSubsetStage::GateUp) { return; }

            const bool trans_dn = gguf::vector_activation_transposed(pl.exp_dn_ggml, pairs);
            const bool can_fuse_q8_dn = (width & 31) == 0 && (!trans_dn || (width & 127) == 0);
            if (use_mat_dn) {
                const auto plan = gguf::moe_matrix_activation(pl.exp_dn_ggml, width, options.nvfp4_a4);
                kernels::clamped_swiglu_matrix(static_cast<const float*>(gu_buf_p), pairs, width,
                                               cfg.swiglu_limit, x_guard, K, plan, sr.all, act_buf_p,
                                               st, pl.moe_idx);
                gguf::moe_matrix_product(pl.exp_dn_ggml, t_dn, sr.matrix, max_a, pairs, true,
                                         act_buf_p, static_cast<float*>(dn_buf_p), st);
                if (divided) {
                    if (can_fuse_q8_dn) {
                        kernels::clamped_swiglu_q8_1(static_cast<const float*>(gu_buf_p),
                                                     std::int64_t(2) * width, pairs, width,
                                                     cfg.swiglu_limit, x_guard, K, act_buf_p,
                                                     trans_dn, st, pl.moe_idx);
                    } else {
                        kernels::clamped_swiglu(static_cast<const float*>(gu_buf_p),
                                                std::int64_t(2) * width, pairs, width,
                                                cfg.swiglu_limit, x_guard, K,
                                                static_cast<__nv_bfloat16*>(mid_buf_p), width, st,
                                                pl.moe_idx);
                        gguf::quantize_vector_activation(
                            static_cast<const __nv_bfloat16*>(mid_buf_p), width, pairs, nullptr,
                            act_buf_p, st, trans_dn);
                    }
                    gguf::MoeOutput mo;
                    mo.f32 = static_cast<float*>(dn_buf_p);
                    gguf::moe_vector_product(pl.exp_dn_ggml, t_dn, sr.vector, max_a, 1, K, act_buf_p,
                                             pairs, mo, vec_chunk, st);
                }
            } else {
                if (can_fuse_q8_dn) {
                    kernels::clamped_swiglu_q8_1(static_cast<const float*>(gu_buf_p),
                                                 std::int64_t(2) * width, pairs, width,
                                                 cfg.swiglu_limit, x_guard, K, act_buf_p, trans_dn,
                                                 st, pl.moe_idx);
                } else {
                    kernels::clamped_swiglu(static_cast<const float*>(gu_buf_p),
                                            std::int64_t(2) * width, pairs, width, cfg.swiglu_limit,
                                            x_guard, K, static_cast<__nv_bfloat16*>(mid_buf_p),
                                            width, st, pl.moe_idx);
                    gguf::quantize_vector_activation(
                        static_cast<const __nv_bfloat16*>(mid_buf_p), width, pairs, nullptr,
                        act_buf_p, st, trans_dn);
                }
                gguf::MoeOutput mo;
                mo.weighted = fixed_sums;
                mo.weights  = weights;
                gguf::moe_vector_product(pl.exp_dn_ggml, t_dn, sr.vector, max_a, 1, K, act_buf_p,
                                         pairs, mo, vec_chunk, st);
            }
        };
#ifdef NINFER_HY41_T2_READY_FIRST
        // T2 controller-driven ready-first execution (eager early AND fixed-topology graph
        // capture; replay executes the captured wave kernels). Narrow non-CPU-share calls only.
        // Unsupported wide/matrix or CPU-share calls fall through WITHOUT cancelling or
        // mutating controller state, so they cannot poison later eligible calls.
        if (split != nullptr) {
            auto* controller = ::ninfer::hy41_t2::current_controller();
            if (controller != nullptr) { controller->bind_delivery(delivery.get()); }
            if (controller != nullptr &&
                (controller->active() || controller->deferred_binding()) &&
                controller->supports_layer(std::size_t(pl.moe_idx)) && !is_wide &&
                split->products == nullptr && split->cpu == nullptr && controller->can_execute(st)) {
                ::ninfer::hy41_t2::ReadyFirstController::Callbacks callbacks;
                callbacks.pairs = std::uint32_t(pairs);
                callbacks.full = [&](const ::ninfer::hy41_t2::Work&,
                                     const std::int32_t* wave_ids)
                    -> ::ninfer::hy41_t2::ReadyFirstController::StageCompletion {
                    project(wave_ids, ExpertSubsetStage::Full);
                    return {};
                };
                callbacks.gate_up = [&](const ::ninfer::hy41_t2::Work&,
                                        const std::int32_t* wave_ids)
                    -> ::ninfer::hy41_t2::ReadyFirstController::StageCompletion {
                    project(wave_ids, ExpertSubsetStage::GateUp);
                    return {gu_buf_p,
                            std::size_t(pairs) * 2 * std::size_t(width) * sizeof(float), 0};
                };
                callbacks.down = [&](const ::ninfer::hy41_t2::Work&,
                                     const std::int32_t* wave_ids)
                    -> ::ninfer::hy41_t2::ReadyFirstController::StageCompletion {
                    project(wave_ids, ExpertSubsetStage::Down);
                    return {};
                };
                const bool deferred = controller->deferred_binding();
                try {
                    if (deferred) {
                        // Correctness adapter only: real delivery barrier before bind.
                        delivery->await(st);
                        controller->bind_after_barrier(std::size_t(pl.moe_idx), ids,
                                                       std::uint32_t(pairs),
                                                       std::uint32_t(cfg.top_k_experts), *split, st);
                        controller->execute_layer(std::size_t(pl.moe_idx), callbacks, ids, st,
                                                  before_await);
                    } else {
                        // Early eager waves and captured fixed wave topology. Final delivery
                        // barrier still runs on compute stream after waves to join worker,
                        // check latched delivery errors and order next layer's split_routes.
                        controller->execute_layer(std::size_t(pl.moe_idx), callbacks, ids, st,
                                                  before_await);
                        delivery->await(st);
                    }
                } catch (...) {
                    const auto error = std::current_exception();
                    try { controller->cancel(); } catch (...) {}
                    // Join delivery before unwinding so in-flight reads/copies drain.
                    try { delivery->await(st); } catch (...) {}
                    std::rethrow_exception(error);
                }
                return;
            }
        }
#endif
        if (split) {
            project(split->cached_ids);
            if (before_await) { before_await(); }
            delivery->await(st);
            project(split->missing_ids);
        } else {
            project(ids);
        }
        if (use_mat_dn) {
            gguf::moe_weighted_rows(static_cast<const float*>(dn_buf_p), ids, weights, T, K, lat,
                                    fixed_sums, st);
        }
    }

    void run_experts_subset_gpu(const PreparedLayer& pl, const void* const* tables,
                                const std::int32_t* active_ids, const float* weights,
                                const __nv_bfloat16* x_bf16, const float* x_guard, int T,
                                bool is_wide, unsigned long long* fixed_sums, cudaStream_t st,
                                ExpertSubsetStage stage = ExpertSubsetStage::Full) {
        const int E     = int(cfg.num_experts);
        const int K     = int(cfg.top_k_experts);
        const int lat   = int(cfg.expert_latent_size);
        const int width = int(cfg.moe_intermediate);
        const int pairs = T * K;
        const int max_a = std::min(pairs, E);

        gguf::MoeTable t_gu{tables + 2 * E, pl.exp_gu_rb, 2 * width, lat, true, options.nvfp4_a4};
        gguf::MoeTable t_dn{tables + 3 * E, pl.exp_dn_rb, lat, width, true, options.nvfp4_a4};

        const bool use_mat_gu =
            is_wide && gguf::moe_matrix_supported(pl.exp_gu_ggml, 2 * width, lat, true,
                                                  options.nvfp4_a4);
        const bool use_mat_dn =
            is_wide &&
            gguf::moe_matrix_supported(pl.exp_dn_ggml, lat, width, true, options.nvfp4_a4);

        const auto routing = gguf::moe_sort_routes(active_ids, pairs, E, d_moe_route.p, st);
        if (stage != ExpertSubsetStage::Down) {
            if (use_mat_gu) {
                const auto plan = gguf::moe_matrix_activation(pl.exp_gu_ggml, lat, options.nvfp4_a4);
                gguf::quantize_moe_matrix_activation(plan, x_bf16, routing, pairs, K, d_mat_act.p, st);
                gguf::moe_matrix_product(pl.exp_gu_ggml, t_gu, routing, max_a, pairs, true,
                                         d_mat_act.p, static_cast<float*>(d_moe_gu_out.p), st);
            } else {
                gguf::quantize_vector_activation(
                    x_bf16, lat, T, nullptr, d_mat_act.p, st,
                    gguf::vector_activation_transposed(pl.exp_gu_ggml, T));
                gguf::MoeOutput mo;
                mo.f32 = static_cast<float*>(d_moe_gu_out.p);
                const int chunk = T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8));
                gguf::moe_vector_product(pl.exp_gu_ggml, t_gu, routing, max_a, K, K, d_mat_act.p,
                                         T, mo, chunk, st);
            }
        }
        // GateUp-only leaves its complete product in d_moe_gu_out.  T2's
        // scheduler permits no other MoE stage until the matching Down callback
        // has acknowledged it, so this guarded scratch cannot be overwritten.
        if (stage == ExpertSubsetStage::GateUp) { return; }

        if (use_mat_dn) {
            const auto plan = gguf::moe_matrix_activation(pl.exp_dn_ggml, width, options.nvfp4_a4);
            kernels::clamped_swiglu_matrix(static_cast<const float*>(d_moe_gu_out.p), pairs, width,
                                           cfg.swiglu_limit, x_guard, K, plan, routing, d_mat_act.p,
                                           st, pl.moe_idx);
            gguf::moe_matrix_product(pl.exp_dn_ggml, t_dn, routing, max_a, pairs, true, d_mat_act.p,
                                     static_cast<float*>(d_moe_dn_out.p), st);
            kernels::moe_weighted_rows_add(static_cast<const float*>(d_moe_dn_out.p), active_ids,
                                           weights, T, K, lat, fixed_sums, st);
        } else {
            kernels::clamped_swiglu(static_cast<const float*>(d_moe_gu_out.p),
                                    std::int64_t(2) * width, pairs, width, cfg.swiglu_limit, x_guard,
                                    K, static_cast<__nv_bfloat16*>(d_moe_mid_bf16.p), width, st,
                                    pl.moe_idx);
            gguf::quantize_vector_activation(
                static_cast<const __nv_bfloat16*>(d_moe_mid_bf16.p), width, pairs, nullptr,
                d_mat_act.p, st, gguf::vector_activation_transposed(pl.exp_dn_ggml, pairs));
            gguf::MoeOutput mo;
            mo.weighted = fixed_sums;
            mo.weights  = weights;
            const int chunk = T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8));
            gguf::moe_vector_product(pl.exp_dn_ggml, t_dn, routing, max_a, 1, K, d_mat_act.p, pairs,
                                     mo, chunk, st);
        }
    }

    void run_experts_mini_bank(const PreparedLayer& pl, const std::int32_t* ids_dev,
                               const float* wt_dev, const __nv_bfloat16* x_dev,
                               const float* guard_dev, unsigned long long* fixed_dev,
                               int N_total, int tile_size, bool admit_host,
                               Phase phase = Phase::Prefill) {
        const int E   = int(cfg.num_experts);
        const int K   = int(cfg.top_k_experts);
        const int lat = int(cfg.expert_latent_size);
        const std::size_t total_pairs = std::size_t(N_total) * std::size_t(K);

        std::vector<std::int32_t> h_ids(total_pairs);
        check_cuda(cudaMemcpyAsync(h_ids.data(), ids_dev, total_pairs * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "sweep ids D2H");
        check_cuda(ninfer::wait_for_stream(stream), "sweep ids sync");

        std::vector<std::int32_t> resident_mask;
        std::vector<std::vector<std::int32_t>> chunks;
        delivery->sweep_plan_layer(std::size_t(pl.moe_idx), h_ids.data(), total_pairs,
                                   resident_mask, chunks,
                                   phase == Phase::Speculative
                                       ? ExpertDelivery::Phase::Speculative
                                       : phase == Phase::Decode
                                             ? ExpertDelivery::Phase::Decode
                                             : ExpertDelivery::Phase::Prefill);

        const auto run_subset_all_tiles = [&](const void* const* tables, const std::int32_t* d_mask) {
            for (int t0 = 0; t0 < N_total; t0 += tile_size) {
                const int tn = std::min(tile_size, N_total - t0);
                const int tp = tn * K;
                gguf::moe_keep_experts(ids_dev + std::size_t(t0) * K, tp, d_mask,
                                       static_cast<std::int32_t*>(d_sweep_fids.p), stream);
                run_experts_subset_gpu(pl, tables, static_cast<const std::int32_t*>(d_sweep_fids.p),
                                       wt_dev + std::size_t(t0) * K,
                                       x_dev + std::size_t(t0) * lat,
                                       guard_dev ? (guard_dev + t0) : nullptr,
                                       tn, tn > 8, fixed_dev + std::size_t(t0) * lat, stream);
            }
        };

        bool any_res = false;
        for (const auto v : resident_mask) { if (v) { any_res = true; break; } }
        if (any_res) {
            std::memcpy(h_sweep_mask[0]->data(), resident_mask.data(), std::size_t(E) * 4);
            check_cuda(cudaMemcpyAsync(d_sweep_mask[0].p, h_sweep_mask[0]->data(),
                                       std::size_t(E) * 4, cudaMemcpyHostToDevice, stream),
                       "sweep resident mask H2D");
            run_subset_all_tiles(delivery->tables(std::size_t(pl.moe_idx)),
                                 static_cast<const std::int32_t*>(d_sweep_mask[0].p));
            check_cuda(cudaEventRecord(sweep_bank_done[0], stream), "sweep res done");
        }
        if (chunks.empty()) { return; }

        cudaEvent_t ready[2]{nullptr, nullptr};
        const void* const* tbls[2]{nullptr, nullptr};
        bool done_recorded[2]{any_res, false};
        tbls[0] = delivery->sweep_load_chunk(std::size_t(pl.moe_idx), 0, chunks[0],
                                             nullptr, ready[0], admit_host);

        for (std::size_t c = 0; c < chunks.size(); ++c) {
            const int b = int(c & 1U);
            if (done_recorded[b]) {
                check_cuda(ninfer::wait_for_event(sweep_bank_done[b]), "sweep wait host mask");
            }
            auto* hmask = static_cast<std::int32_t*>(h_sweep_mask[b]->data());
            std::memset(hmask, 0, std::size_t(E) * 4);
            for (const auto e : chunks[c]) { hmask[std::size_t(e)] = 1; }
            check_cuda(cudaStreamWaitEvent(stream, ready[b], 0), "sweep wait bank ready");
            check_cuda(cudaMemcpyAsync(d_sweep_mask[b].p, hmask,
                                       std::size_t(E) * 4, cudaMemcpyHostToDevice, stream),
                       "sweep chunk mask H2D");
            run_subset_all_tiles(tbls[b], static_cast<const std::int32_t*>(d_sweep_mask[b].p));
            check_cuda(cudaEventRecord(sweep_bank_done[b], stream), "sweep record bank done");
            done_recorded[b] = true;

            if (c + 1 < chunks.size()) {
                const int nb = b ^ 1;
                tbls[nb] = delivery->sweep_load_chunk(
                    std::size_t(pl.moe_idx), nb, chunks[c + 1],
                    done_recorded[nb] ? sweep_bank_done[nb] : nullptr, ready[nb], admit_host);
            }
        }
    }

    // Compacted single-pass dense MoE over N_total tokens for layer-major prefill_sweep:
    // Groups all active (token, expert) pairs by mini-bank bucket ONCE on CPU, uploads one
    // contiguous pair table, and executes dense Matrix MoE batches (M ~ 60-110 tokens/expert)
    // with 6x fewer weight reads, zero pageable stalls, and bit-exact 2^-32 fixed-point scatter.
    void run_experts_compacted(const PreparedLayer& pl, const std::int32_t* ids_dev,
                               const float* wt_dev, const __nv_bfloat16* x_dev,
                               const float* guard_dev, unsigned long long* fixed_dev,
                               int N_tok, int tok_offset, bool admit_host, Phase phase,
                               DeviceBuffer& d_layer_pairs, PinnedHostBuffer& h_layer_pairs,
                               DeviceBuffer& d_comp_ids, DeviceBuffer& d_comp_wt,
                               DeviceBuffer& d_comp_x, DeviceBuffer& d_comp_guard,
                               DeviceBuffer& d_comp_tok, double* out_io_s = nullptr,
                               double* out_gpu_s = nullptr,
                               PinnedHostBuffer* h_ids_pin = nullptr,
                               bool h_ids_already_copied = false,
                               cudaEvent_t h_ids_ready_ev = nullptr,
                               std::vector<int>* exp_bucket_buf = nullptr,
                               std::vector<std::size_t>* bcount_buf = nullptr,
                               std::vector<std::size_t>* boff_buf = nullptr,
                               std::vector<std::size_t>* bcur_buf = nullptr) {
        const int E     = int(cfg.num_experts);
        const int K     = int(cfg.top_k_experts);
        const int lat   = int(cfg.expert_latent_size);
        const int width = int(cfg.moe_intermediate);
        const int batch_cap = max_t * K;
        const std::size_t total_pairs = std::size_t(N_tok) * std::size_t(K);

        std::vector<std::int32_t> h_ids_fallback;
        const std::int32_t* h_ids_ptr = nullptr;
        if (h_ids_pin != nullptr && h_ids_already_copied && h_ids_ready_ev != nullptr) {
            check_cuda(ninfer::wait_for_event(h_ids_ready_ev), "comp ids event sync");
            h_ids_ptr = static_cast<const std::int32_t*>(h_ids_pin->data()) +
                        std::size_t(tok_offset) * std::size_t(K);
        } else if (h_ids_pin != nullptr) {
            auto* dst = static_cast<std::int32_t*>(h_ids_pin->data()) +
                        std::size_t(tok_offset) * std::size_t(K);
            check_cuda(cudaMemcpyAsync(dst, ids_dev + std::size_t(tok_offset) * K,
                                       total_pairs * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                       stream),
                       "comp ids pin D2H");
            check_cuda(ninfer::wait_for_stream(stream), "comp ids pin sync");
            h_ids_ptr = dst;
        } else {
            h_ids_fallback.resize(total_pairs);
            check_cuda(cudaMemcpyAsync(h_ids_fallback.data(), ids_dev + std::size_t(tok_offset) * K,
                                       total_pairs * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                       stream),
                       "comp ids D2H");
            check_cuda(ninfer::wait_for_stream(stream), "comp ids sync");
            h_ids_ptr = h_ids_fallback.data();
        }

        std::vector<std::int32_t> resident_mask;
        std::vector<std::vector<std::int32_t>> chunks;
        delivery->sweep_plan_layer(std::size_t(pl.moe_idx), h_ids_ptr, total_pairs,
                                   resident_mask, chunks,
                                   phase == Phase::Speculative
                                       ? ExpertDelivery::Phase::Speculative
                                       : phase == Phase::Decode
                                             ? ExpertDelivery::Phase::Decode
                                             : ExpertDelivery::Phase::Prefill);

        // Map each expert e -> bucket (0 = resident, 1..chunks.size() = chunk c, -1 = unused).
        const std::size_t n_buckets = 1 + chunks.size();
        std::vector<int> exp_bucket_local;
        auto& exp_bucket = exp_bucket_buf ? *exp_bucket_buf : exp_bucket_local;
        exp_bucket.assign(static_cast<std::size_t>(E), -1);
        for (int e = 0; e < E; ++e) {
            if (resident_mask[std::size_t(e)]) { exp_bucket[std::size_t(e)] = 0; }
        }
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            for (const auto e : chunks[c]) { exp_bucket[std::size_t(e)] = int(c + 1); }
        }
        std::vector<std::size_t> bcount_local, boff_local, bcur_local;
        auto& bcount = bcount_buf ? *bcount_buf : bcount_local;
        auto& boff   = boff_buf ? *boff_buf : boff_local;
        auto& bcur   = bcur_buf ? *bcur_buf : bcur_local;
        bcount.assign(n_buckets, 0);
        for (std::size_t i = 0; i < total_pairs; ++i) {
            const int e = h_ids_ptr[i];
            if (e >= 0 && e < E) {
                const int b = exp_bucket[std::size_t(e)];
                if (b >= 0) { ++bcount[std::size_t(b)]; }
            }
        }
        boff.assign(n_buckets + 1, 0);
        for (std::size_t b = 0; b < n_buckets; ++b) { boff[b + 1] = boff[b] + bcount[b]; }
        bcur = boff;
        auto* hpairs = static_cast<std::int32_t*>(h_layer_pairs.data());
        const std::int32_t pair_base = std::int32_t(tok_offset * K);
        for (std::size_t i = 0; i < total_pairs; ++i) {
            const int e = h_ids_ptr[i];
            if (e >= 0 && e < E) {
                const int b = exp_bucket[std::size_t(e)];
                if (b >= 0) { hpairs[bcur[std::size_t(b)]++] = pair_base + std::int32_t(i); }
            }
        }
        const std::size_t active_total = boff[n_buckets];
        if (active_total == 0) { return; }
        check_cuda(cudaMemcpyAsync(d_layer_pairs.p, hpairs, active_total * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "comp pairs H2D");

        const bool use_mat_gu =
            gguf::moe_matrix_supported(pl.exp_gu_ggml, 2 * width, lat, true, options.nvfp4_a4);
        const bool use_mat_dn =
            gguf::moe_matrix_supported(pl.exp_dn_ggml, lat, width, true, options.nvfp4_a4);

        const auto run_bucket = [&](const void* const* tables, std::size_t begin_idx,
                                    std::size_t count) {
            if (count == 0) { return; }
            gguf::MoeTable t_gu{tables + 2 * E, pl.exp_gu_rb, 2 * width, lat, true, options.nvfp4_a4};
            gguf::MoeTable t_dn{tables + 3 * E, pl.exp_dn_rb, lat, width, true, options.nvfp4_a4};
            for (std::size_t off = 0; off < count; off += std::size_t(batch_cap)) {
                const int M = int(std::min<std::size_t>(std::size_t(batch_cap), count - off));
                const auto* bp = static_cast<const std::int32_t*>(d_layer_pairs.p) + begin_idx + off;
                kernels::gather_compact_pairs(
                    ids_dev, wt_dev, x_dev, guard_dev, bp, M, K, lat,
                    static_cast<std::int32_t*>(d_comp_ids.p), static_cast<float*>(d_comp_wt.p),
                    static_cast<__nv_bfloat16*>(d_comp_x.p),
                    guard_dev ? static_cast<float*>(d_comp_guard.p) : nullptr,
                    static_cast<std::int32_t*>(d_comp_tok.p), stream);
                const int max_a = std::min(M, E);
                const auto routing = gguf::moe_sort_routes(
                    static_cast<const std::int32_t*>(d_comp_ids.p), M, E, d_moe_route.p, stream);
                if (use_mat_gu) {
                    const auto plan = gguf::moe_matrix_activation(pl.exp_gu_ggml, lat, options.nvfp4_a4);
                    gguf::quantize_moe_matrix_activation(
                        plan, static_cast<const __nv_bfloat16*>(d_comp_x.p), routing, M, 1,
                        d_mat_act.p, stream);
                    gguf::moe_matrix_product(pl.exp_gu_ggml, t_gu, routing, max_a, M, true,
                                             d_mat_act.p, static_cast<float*>(d_moe_gu_out.p),
                                             stream);
                } else {
                    gguf::quantize_vector_activation(
                        static_cast<const __nv_bfloat16*>(d_comp_x.p), lat, M, nullptr, d_mat_act.p,
                        stream, gguf::vector_activation_transposed(pl.exp_gu_ggml, M));
                    gguf::MoeOutput mo;
                    mo.f32 = static_cast<float*>(d_moe_gu_out.p);
                    gguf::moe_vector_product(pl.exp_gu_ggml, t_gu, routing, max_a, 1, 1,
                                             d_mat_act.p, M, mo, std::min(M, 8), stream);
                }
                if (use_mat_dn) {
                    const auto plan = gguf::moe_matrix_activation(pl.exp_dn_ggml, width, options.nvfp4_a4);
                    kernels::clamped_swiglu_matrix(
                        static_cast<const float*>(d_moe_gu_out.p), M, width, cfg.swiglu_limit,
                        guard_dev ? static_cast<const float*>(d_comp_guard.p) : nullptr, 1, plan,
                        routing, d_mat_act.p, stream, pl.moe_idx, N_tok);
                    gguf::moe_matrix_product(pl.exp_dn_ggml, t_dn, routing, max_a, M, true,
                                             d_mat_act.p, static_cast<float*>(d_moe_dn_out.p),
                                             stream);
                } else {
                    kernels::clamped_swiglu(
                        static_cast<const float*>(d_moe_gu_out.p), std::int64_t(2) * width, M,
                        width, cfg.swiglu_limit,
                        guard_dev ? static_cast<const float*>(d_comp_guard.p) : nullptr, 1,
                        static_cast<__nv_bfloat16*>(d_moe_mid_bf16.p), width, stream, pl.moe_idx,
                        N_tok);
                    gguf::quantize_vector_activation(
                        static_cast<const __nv_bfloat16*>(d_moe_mid_bf16.p), width, M, nullptr,
                        d_mat_act.p, stream, gguf::vector_activation_transposed(pl.exp_dn_ggml, M));
                    gguf::MoeOutput mo;
                    mo.f32 = static_cast<float*>(d_moe_dn_out.p);
                    gguf::moe_vector_product(pl.exp_dn_ggml, t_dn, routing, max_a, 1, 1,
                                             d_mat_act.p, M, mo, std::min(M, 8), stream);
                }
                kernels::scatter_weighted_rows_add(
                    static_cast<const float*>(d_moe_dn_out.p),
                    static_cast<const std::int32_t*>(d_comp_tok.p),
                    static_cast<const float*>(d_comp_wt.p), M, lat, fixed_dev, stream);
            }
        };

        // 1. Launch resident permanent-VRAM experts on GPU asynchronously FIRST.
        if (bcount[0] > 0) {
            run_bucket(delivery->tables(std::size_t(pl.moe_idx)), boff[0], bcount[0]);
        }
        if (chunks.empty()) { return; }

        // 2. Preload chunk 0 into Mini-Bank 0 WHILE GPU runs resident experts!
        cudaEvent_t ready[2]{nullptr, nullptr};
        const void* const* tbls[2]{nullptr, nullptr};
        bool done_recorded[2]{false, false};
        const auto t_io0 = std::chrono::steady_clock::now();
        tbls[0] = delivery->sweep_load_chunk(std::size_t(pl.moe_idx), 0, chunks[0],
                                             nullptr, ready[0], admit_host);
        if (out_io_s) {
            *out_io_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();
        }

        // 3. Zero-stall ping-pong loop: GPU computes chunk c while CPU+copies loads chunk c+1!
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            const int b = int(c & 1U);
            check_cuda(cudaStreamWaitEvent(stream, ready[b], 0), "comp wait bank ready");
            run_bucket(tbls[b], boff[c + 1], bcount[c + 1]);
            check_cuda(cudaEventRecord(sweep_bank_done[b], stream), "comp record bank done");
            done_recorded[b] = true;

            if (c + 1 < chunks.size()) {
                const int nb = b ^ 1;
                const auto t_i = std::chrono::steady_clock::now();
                tbls[nb] = delivery->sweep_load_chunk(
                    std::size_t(pl.moe_idx), nb, chunks[c + 1],
                    done_recorded[nb] ? sweep_bank_done[nb] : nullptr, ready[nb], admit_host);
                if (out_io_s) {
                    *out_io_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_i).count();
                }
            }
        }
        if (out_gpu_s) {
            const auto t_g = std::chrono::steady_clock::now();
            check_cuda(ninfer::wait_for_stream(stream), "comp profile sync");
            *out_gpu_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_g).count();
        }
    }

    void run_layer_attention(const PreparedLayer& pl, float* h_ptr, const std::int32_t* d_pos,
                             const std::int32_t* d_seq, int T, int single_seq,
                             const std::int32_t* slots_override, bool is_prefill,
                             bool capture_dfly_prefill_vis, int prefill_pos0 = -1,
                             const __nv_bfloat16* kb_pre = nullptr,
                             const __nv_bfloat16* vb_pre = nullptr,
                             const __nv_bfloat16* kva_pre = nullptr,
                             void* cur_mat_act_buf = nullptr) {
        const int H     = int(cfg.hidden_size);
        const int S     = int(cfg.hc_mult);
        const int kv_l  = int(cfg.kv_lora_rank);
        const int qk_r  = int(cfg.qk_rope_head_dim);
        const int qk_n  = int(cfg.qk_nope_head_dim);
        const int v_dim = int(cfg.v_head_dim);
        const int idx_h = int(cfg.index_heads);
        const int idx_d = int(cfg.index_dim);
        const int kpool = int(cfg.index_kpool);

        kernels::ihc_mix_split(
            {h_ptr, pl.hc_attn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H,
             pl.hc_attn.scale, pl.hc_attn.base, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
             static_cast<float*>(d_pre.p), static_cast<float*>(d_post.p)},
            stream);
        kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.input_norm, T, S, H,
                              cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                              static_cast<float*>(d_norm_f32.p), stream);

        const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
        const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);
        const float* freq    = static_cast<const float*>(pl.is_swa ? freq_swa.p : freq_sparse.p);

        const void* cur_mat_act = prepare_mat_act(pl.q_a, cur_bf16, T, cur_mat_act_buf);
        project_f32_mat_cached(pl.q_a, cur_bf16, T, static_cast<float*>(d_q_a.p), cur_mat_act,
                               pl.q_a.k, pl.q_a.ggml);
        kernels::rms_rows(static_cast<const float*>(d_q_a.p), cfg.q_lora_rank,
                          int(cfg.q_lora_rank), T, pl.q_a_norm, cfg.rms_norm_eps,
                          static_cast<__nv_bfloat16*>(d_q_a_bf16.p), nullptr, stream);
        const auto* qa_bf16    = static_cast<const __nv_bfloat16*>(d_q_a_bf16.p);
        const void* qa_mat_act = !pl.is_swa ? prepare_mat_act(pl.q_b, qa_bf16, T, d_mat_act.p)
                                            : nullptr;
        project_f32_mat_cached(pl.q_b, qa_bf16, T, static_cast<float*>(d_q_b.p), qa_mat_act,
                               pl.q_b.k, pl.q_b.ggml);
        if (!pl.is_swa) {
            project_f32_mat_cached(pl.idx_q_b, qa_bf16, T, static_cast<float*>(d_idx_q.p),
                                   qa_mat_act, pl.q_b.k, pl.q_b.ggml);
        }
        kernels::split_rotate_q(static_cast<const float*>(d_q_b.p), T, pl.heads, qk_n, qk_r,
                                d_pos, freq, static_cast<__nv_bfloat16*>(d_q_nope_bf16.p),
                                static_cast<float*>(d_q_pe.p), stream);

        const __nv_bfloat16* kb_bf16 = kb_pre ? kb_pre : head_weights_bf16(pl.k_b);
        kernels::batched_head_gemm_bf16_f32(
            T, pl.heads, kv_l, qk_n, static_cast<const __nv_bfloat16*>(d_q_nope_bf16.p), qk_n,
            pl.heads * qk_n, kb_bf16, static_cast<float*>(d_q_abs.p), kv_l, pl.heads * kv_l,
            stream);
        kernels::pack_absorbed_q(static_cast<const float*>(d_q_abs.p),
                                 static_cast<const float*>(d_q_pe.p), T, pl.heads, kv_l, qk_r,
                                 static_cast<__half*>(d_q_packed.p), stream);

        if (kva_pre != nullptr) {
            kernels::gemm_bf16_f32(pl.kv_a_mqa.rows, T, pl.kv_a_mqa.k, kva_pre, cur_bf16,
                                   static_cast<float*>(d_kv_pe.p), stream);
        } else {
            project_f32(pl.kv_a_mqa, cur_bf16, T, static_cast<float*>(d_kv_pe.p));
        }
        __half* kv_cache = static_cast<__half*>(
            pl.is_swa ? swa_caches[pl.swa_idx].p : sparse_caches[pl.sparse_idx].p);
        const std::int64_t kv_seq_stride =
            std::int64_t(pl.is_swa ? swa_ring : int(options.max_context)) * lat_dim;
        kernels::mla_kv_post(
            {static_cast<const float*>(d_kv_pe.p), T, kv_l, qk_r, pl.kv_a_norm,
             cfg.rms_norm_eps, d_pos, slots_override, freq, kv_cache, kv_seq_stride, d_seq,
             single_seq, pl.is_swa ? swa_ring : 0},
            stream);

        if (!pl.is_swa) {
            const int si = pl.sparse_idx;
            kernels::rotate_heads_f32(static_cast<float*>(d_idx_q.p), T, idx_h, idx_d, qk_r,
                                      d_pos, freq, stream);
            project_f32_mat_cached(pl.idx_k, cur_bf16, T, static_cast<float*>(d_idx_k.p),
                                   cur_mat_act, pl.q_a.k, pl.q_a.ggml);
            kernels::rms_rows(static_cast<const float*>(d_idx_k.p), idx_d, idx_d, T,
                              pl.idx_k_norm, cfg.rms_norm_eps, nullptr,
                              static_cast<float*>(d_idx_k.p), stream);
            kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_value,
                              static_cast<const float*>(d_idx_k.p),
                              static_cast<float*>(d_idx_iv.p), stream);
            kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_gate,
                              static_cast<const float*>(d_idx_k.p),
                              static_cast<float*>(d_idx_ig.p), stream);
            kernels::indexer_pool_update(
                {static_cast<const float*>(d_idx_iv.p), static_cast<const float*>(d_idx_ig.p),
                 T, idx_d, qk_r, kpool, tail_ring, d_pos, d_seq, single_seq, pl.idx_comp_ape,
                 pl.idx_comp_norm, cfg.rms_norm_eps, freq,
                 static_cast<float*>(tail_iv[si].p), static_cast<float*>(tail_ig[si].p),
                 std::int64_t(tail_ring) * idx_d, static_cast<__half*>(pool_caches[si].p),
                 std::int64_t(max_pools) * idx_d},
                stream);
            kernels::gemm_f32(idx_h, T, H, pl.idx_proj, cur_f32, static_cast<float*>(d_idx_w.p),
                              stream);
            const float w_scale = 1.0F / std::sqrt(float(idx_d * idx_h));
            const kernels::IndexerScoreArgs idx_args{
                static_cast<const float*>(d_idx_q.p), static_cast<const float*>(d_idx_w.p),
                w_scale, T, idx_h, idx_d, kpool, max_pools, d_pos, d_seq, single_seq,
                static_cast<const __half*>(pool_caches[si].p),
                std::int64_t(max_pools) * idx_d, static_cast<float*>(d_idx_scores.p)};
            const int max_pos_hint =
                (prefill_pos0 >= 0) ? (prefill_pos0 + T - 1) : int(options.max_context);
            if (!prefill_opt::indexer_scores_prefill_tc(idx_args, max_pos_hint, stream)) {
                kernels::indexer_scores(idx_args, stream);
            }
            kernels::indexer_select_pools(
                static_cast<const float*>(d_idx_scores.p), max_pools, T, d_pos, kpool,
                int(cfg.index_topk), cfg.index_select_tail,
                static_cast<std::int32_t*>(d_vis_pos.p),
                static_cast<std::int32_t*>(d_vis_count.p), stream);
            if (dfly21 && pl.dfly_idx >= 0) {
                const int dl = pl.dfly_idx;
                if (!is_prefill && T <= kMaxDecodeGraphT) {
                    check_cuda(cudaMemcpyAsync(d_dfly_vis_pos[dl].p, d_vis_pos.p,
                                               std::size_t(T) * cfg.index_topk * 4,
                                               cudaMemcpyDeviceToDevice, stream),
                               "dfly vis_pos");
                    check_cuda(cudaMemcpyAsync(d_dfly_vis_count[dl].p, d_vis_count.p,
                                               std::size_t(T) * 4, cudaMemcpyDeviceToDevice,
                                               stream),
                               "dfly vis_count");
                } else if (capture_dfly_prefill_vis && T > 0) {
                    check_cuda(cudaMemcpyAsync(
                                   static_cast<std::int32_t*>(d_dfly_seq_vis_pos[dl].p) +
                                       std::size_t(single_seq) * cfg.index_topk,
                                   static_cast<const std::int32_t*>(d_vis_pos.p) +
                                       std::size_t(T - 1) * cfg.index_topk,
                                   std::size_t(cfg.index_topk) * 4, cudaMemcpyDeviceToDevice,
                                   stream),
                               "dfly prefill vis_pos");
                    check_cuda(cudaMemcpyAsync(
                                   static_cast<std::int32_t*>(d_dfly_seq_vis_count[dl].p) +
                                       single_seq,
                                   static_cast<const std::int32_t*>(d_vis_count.p) + (T - 1),
                                   4, cudaMemcpyDeviceToDevice, stream),
                               "dfly prefill vis_count");
                }
            }
        }

        const int splits = (T <= 8) ? 4 : 1;
        const int tc_pos0 =
            (is_prefill && d_seq == nullptr && prefill_pos0 >= 0 &&
             (pl.is_swa || cfg.index_select_tail || prefill_pos0 + T <= int(cfg.index_topk) ||
              prefill_pos0 >= int(cfg.index_topk) + kpool))
                ? prefill_pos0
                : -1;
        const std::size_t tc_scratch_bytes =
            (tc_pos0 >= 0 && d_q_packed.p > d_q_a.p)
                ? std::size_t(static_cast<const char*>(d_q_packed.p) -
                              static_cast<const char*>(d_q_a.p))
                : 0ULL;
        kernels::mla_attention(
            {static_cast<const __half*>(d_q_packed.p), T, pl.heads, kv_l, qk_r, d_pos, d_seq,
             single_seq, kv_cache, kv_seq_stride, pl.is_swa ? swa_ring : 0,
             pl.is_swa ? int(cfg.sliding_window) : 0,
             pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_pos.p),
             pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_count.p),
             int(cfg.index_topk), pl.sinks, 1.0F / std::sqrt(float(cfg.qk_head_dim())), splits,
             static_cast<float*>(d_attn_partial.p), static_cast<__nv_bfloat16*>(d_attn_lat.p),
             tc_pos0, tc_pos0 >= 0 ? d_q_a.p : nullptr, tc_scratch_bytes},
            stream);

        const __nv_bfloat16* vb_bf16 = vb_pre ? vb_pre : head_weights_bf16(pl.v_b);
        kernels::batched_head_gemm_bf16_f32(
            T, pl.heads, v_dim, kv_l, static_cast<const __nv_bfloat16*>(d_attn_lat.p), kv_l,
            pl.heads * kv_l, vb_bf16, static_cast<float*>(d_attn_v.p), v_dim, pl.heads * v_dim,
            stream);

        project_f32_mat_cached(pl.gate, cur_bf16, T, static_cast<float*>(d_attn_gate.p),
                               cur_mat_act, pl.q_a.k, pl.q_a.ggml);
        kernels::mla_gate_mul(static_cast<const float*>(d_attn_v.p),
                              static_cast<const float*>(d_attn_gate.p), T, pl.heads * v_dim,
                              static_cast<__nv_bfloat16*>(d_attn_gated.p), stream);
        project_f32(pl.output, static_cast<const __nv_bfloat16*>(d_attn_gated.p), T,
                    static_cast<float*>(d_sub_out.p));
        kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_sub_out.p), nullptr,
                                    pl.post_attention_norm, static_cast<const float*>(d_post.p),
                                    T, S, H, cfg.rms_norm_eps, stream);
    }

    // The logit rows a call needs, in whole steps of the growth below. Prompt-only memory: beside
    // an elastic expert cache it borrows what the device lacks, so a wide score() on a full device
    // does not fail on a plain allocation. Both new buffers exist before either old one is
    // dropped, so a refusal leaves the old ones in place; the borrowed memory is given back before
    // this returns unless a prompt call that borrowed already owns the give-back. Captured decode
    // graphs hold the old buffers' addresses, so they are dropped and recaptured on next use.
    void ensure_logits_cap(int need_rows) {
        if (need_rows <= logit_rows_cap) { return; }
        const int target = std::min<int>(int(Executor::kMaxLogitRows), std::max(need_rows, logit_rows_cap * 2));
        check_cuda(ninfer::wait_for_stream(stream), "grow logits sync");
        const std::size_t head_bytes  = round_up(std::size_t(target) * cfg.hidden_size * 2, kAlign);
        const std::size_t logit_bytes = round_up(std::size_t(target) * cfg.vocab_size * 2, kAlign);
        const bool owns_lend          = !span_lent;
        try {
            if (delivery && growing_kv) {
                const std::uint64_t need = hy4_span::round_to(head_bytes, alloc_granule) +
                                           hy4_span::round_to(logit_bytes, alloc_granule);
                const std::uint64_t free_b = free_device_bytes("logits meminfo");
                if (free_b < need + delivery_keep_free) {
                    (void)lend_from_cache(need + delivery_keep_free - free_b);
                }
            }
            DeviceBuffer head(head_bytes);
            DeviceBuffer logits(logit_bytes);
            if (options.sequences == 1 && logit_rows_cap == kMaxDecodeGraphT) {
                rest_head   = std::move(d_head_in);
                rest_logits = std::move(d_logits_bf16);
            }
            d_head_in     = std::move(head);
            d_logits_bf16 = std::move(logits);
        } catch (...) {
            if (owns_lend && span_lent) {
                try { give_back_cache(); } catch (...) {}
            }
            throw;
        }
        logit_rows_cap = target;
        decode_graphs.clear();
        if (owns_lend && span_lent) { give_back_cache(); }
    }

    void stage_embed_rows(std::span<const std::int32_t> tokens) {
        if (!use_mmap_embed || tokens.empty()) { return; }
        const auto& me        = model.mmap_embedding();
        const std::size_t rb  = static_cast<std::size_t>(me.row_bytes);
        auto* dst             = static_cast<std::uint8_t*>(h_emb_raw->data());
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const int tid = std::max(0, std::min(me.rows - 1, tokens[i]));
            std::memcpy(dst + i * rb, me.data + std::size_t(tid) * rb, rb);
        }
        check_cuda(cudaMemcpyAsync(d_emb_raw.p, dst, tokens.size() * rb, cudaMemcpyHostToDevice, stream),
                   "mmap embed H2D");
    }

    void finish_async_engram() {
        if (!engram_async_pending) { return; }
        engram_reader->wait();
        check_cuda(cudaMemcpyAsync(d_engram_raw.p, h_engram_raw->data(), engram_async_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "engram async raw H2D");
        engram_async_pending = false;
    }

    // Core forward body (runs on already-uploaded d_tokens, d_positions, d_sequences, d_engram_*)
    void execute_body(int T, int single_seq, bool multi_seq, int logit_rows,
                      const std::int32_t* slots_override, bool is_prefill, int logit_dst_row = 0,
                      int prefill_pos0 = -1, Phase phase = Phase::Prefill) {
        const int H       = int(cfg.hidden_size);
        const int S       = int(cfg.hc_mult);
        const int kv_l    = int(cfg.kv_lora_rank);
        const int qk_r    = int(cfg.qk_rope_head_dim);
        const int qk_n    = int(cfg.qk_nope_head_dim);
        const int v_dim   = int(cfg.v_head_dim);
        const int idx_h   = int(cfg.index_heads);
        const int idx_d   = int(cfg.index_dim);
        const int kpool   = int(cfg.index_kpool);
        const int lat     = int(cfg.expert_latent_size);
        const int top_k   = int(cfg.top_k_experts);
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        const auto* d_seq = multi_seq ? static_cast<const std::int32_t*>(d_sequences.p) : nullptr;
        auto* h_ptr       = static_cast<float*>(d_h.p);

        // 1. Token embeddings -> stream 0, then replicate across S streams
        if (use_mmap_embed) {
            gguf::dequantize_rows(token_embedding.ggml, d_emb_raw.p, token_embedding.row_bytes, H,
                                  nullptr, T, h_ptr, std::int64_t(S) * H, stream);
        } else if (token_embedding.is_bf16) {
            kernels::gather_bf16_to_f32(token_embedding.bf16,
                                        static_cast<const std::int32_t*>(d_tokens.p), T, H,
                                        std::int64_t(S) * H, h_ptr, stream);
        } else {
            gguf::dequantize_rows(token_embedding.ggml, token_embedding.w.qdata,
                                  token_embedding.row_bytes, H,
                                  static_cast<const std::int32_t*>(d_tokens.p), T, h_ptr,
                                  std::int64_t(S) * H, stream);
        }
        kernels::expand_streams(h_ptr, T, S, H, stream);

        // 2. Layers
        const bool offload = delivery != nullptr;
        const bool mini_bank_wide =
            offload && (T > (is_prefill ? 8 : kMaxDecodeGraphT)) && (delivery->mini_bank_slots() > 0);
        const bool la_active = offload && !is_prefill && T <= kMaxDecodeGraphT &&
                               delivery->lookahead_enabled();
        const bool use_la_stream = la_active && la_stream != nullptr;
        bool la_pending          = false;
        auto join_la = [&]() {
            if (la_pending) {
                check_cuda(cudaStreamWaitEvent(stream, la_done, 0), "la join");
                la_pending = false;
            }
        };
        struct LaJoinGuard {
            bool& pending;
            cudaStream_t st;
            cudaEvent_t done;
            ~LaJoinGuard() {
                if (pending && st != nullptr && done != nullptr) {
                    (void)cudaStreamWaitEvent(st, done, 0);
                    pending = false;
                }
            }
        } la_join_guard{la_pending, stream, la_done};
        const bool overlap_deq_active = overlap_dequant_enabled && !is_prefill &&
                                        T <= kMaxDecodeGraphT && deq_stream != nullptr;
        bool deq_pending = false;
        auto join_deq = [&]() {
            if (deq_pending) {
                check_cuda(cudaStreamWaitEvent(stream, deq_done, 0), "deq join");
                deq_pending = false;
            }
        };
        struct DeqJoinGuard {
            bool& pending;
            cudaStream_t st;
            cudaEvent_t done;
            ~DeqJoinGuard() {
                if (pending && st != nullptr && done != nullptr) {
                    (void)cudaStreamWaitEvent(st, done, 0);
                    pending = false;
                }
            }
        } deq_join_guard{deq_pending, stream, deq_done};
        auto run_lookahead_on = [&](const PreparedLayer& tgt, std::uint32_t kind,
                                    cudaStream_t ls, bool copy_h) {
            if (copy_h) {
                check_cuda(cudaMemcpyAsync(d_la_h.p, h_ptr, std::size_t(T) * S * H * 4,
                                           cudaMemcpyDeviceToDevice, ls),
                           "la h copy");
            }
            // Fused iHC mix + pre-norm + fast 1-warp/row fused FP32 router (5 -> 3 kernels/hop).
            const bool use_fused_rtr =
                (warp_route_enabled || fuse_router_enabled) && tgt.router != nullptr &&
                tgt.router_bf16 == nullptr && T <= kMaxDecodeGraphT &&
                d_la_router_counter.p != nullptr && d_router_counter.p != nullptr;
            kernels::ihc_mix_pre_norm(
                {static_cast<float*>(d_la_h.p), tgt.hc_ffn.fn, static_cast<float*>(d_la_scr.p), T,
                 S, H, tgt.hc_ffn.scale, tgt.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps,
                 cfg.hc_magnitude, static_cast<float*>(d_la_pre.p),
                 static_cast<float*>(d_la_post.p)},
                tgt.ffn_norm, cfg.rms_norm_eps,
                use_fused_rtr ? nullptr : static_cast<__nv_bfloat16*>(d_la_nb.p),
                static_cast<float*>(d_la_nf.p), ls);
            if (use_fused_rtr) {
                auto* r_cnt = static_cast<unsigned int*>(
                    (ls == la_stream) ? d_la_router_counter.p : d_router_counter.p);
                kernels::gemv_f32_route(int(cfg.num_experts), T, H, tgt.router,
                                        static_cast<const float*>(d_la_nf.p),
                                        static_cast<float*>(d_la_rlg.p), tgt.router_bias, 24,
                                        cfg.routed_scaling_factor,
                                        static_cast<std::int32_t*>(d_la_ids.p),
                                        static_cast<float*>(d_la_wt.p), r_cnt, ls, {});
            } else {
                project_router(tgt, static_cast<const __nv_bfloat16*>(d_la_nb.p),
                               static_cast<const float*>(d_la_nf.p), T,
                               static_cast<float*>(d_la_rlg.p), ls);
                kernels::route_sigmoid_bias(static_cast<const float*>(d_la_rlg.p), tgt.router_bias, T,
                                            int(cfg.num_experts), 24, cfg.routed_scaling_factor,
                                            static_cast<std::int32_t*>(d_la_ids.p),
                                            static_cast<float*>(d_la_wt.p), ls, {});
            }
            kernels::publish_expert_lookahead(static_cast<const std::int32_t*>(d_la_ids.p), T, 24,
                                              std::uint32_t(tgt.moe_idx), kind,
                                              delivery->lookahead_seq_device(),
                                              delivery->lookahead_ring_device(), ls,
                                              static_cast<const float*>(d_la_wt.p));
        };
        // Multi-hop (up to L+1, L+2, L+3) residual-stream lookahead emitter on la_stream.
        // Snapshots h_ptr -> d_la_h on `stream` before forking la_stream so la_stream NEVER
        // aliases h_ptr (100% CUDA Graph capture safe, 0 extra VRAM, 0 ms critical-path cost).
        auto emit_lookahead_multi = [&](const PreparedLayer* tgt1, std::uint32_t kind1,
                                        const PreparedLayer* tgt2           = nullptr,
                                        std::uint32_t kind2                 = 0,
                                        const PreparedLayer* tgt3           = nullptr,
                                        std::uint32_t kind3                 = 0,
                                        const PreparedLayer* res_layer      = nullptr,
                                        const kernels::L2PrefetchArgs* l2_pf = nullptr) {
            const bool any_tgt = (tgt1 != nullptr || tgt2 != nullptr || tgt3 != nullptr);
            const bool want_pf = (l2_pf != nullptr && l2_pf->count > 0);
            if (!any_tgt && !want_pf) { return; }
            const bool add_shared_res =
                (res_layer != nullptr && la_shared_res_enabled && any_tgt);
            if (use_la_stream) {
                join_la();
                if (any_tgt) {
                    check_cuda(cudaMemcpyAsync(d_la_h.p, h_ptr, std::size_t(T) * S * H * 4,
                                               cudaMemcpyDeviceToDevice, stream),
                               "la h copy");
                }
                if (add_shared_res) {
                    check_cuda(cudaMemcpyAsync(d_la_post.p, d_post.p, std::size_t(T) * S * 4,
                                               cudaMemcpyDeviceToDevice, stream),
                               "la post copy");
                }
                check_cuda(cudaEventRecord(la_fork, stream), "la fork");
                check_cuda(cudaStreamWaitEvent(la_stream, la_fork, 0), "la wait fork");
                if (add_shared_res) {
                    // Shared-expert residual lookahead (ported from basalt @ 1c08137f5):
                    // apply current layer's shared expert delta into d_la_h using snapshotted
                    // d_la_post (zero cross-stream race with next layer's d_post write).
                    kernels::moe_post_ihc_fused(static_cast<float*>(d_la_h.p),
                                                static_cast<const float*>(d_shared_f32.p), nullptr,
                                                res_layer->post_ffw_norm,
                                                static_cast<const float*>(d_la_post.p), T, S, H,
                                                cfg.rms_norm_eps, la_stream,
                                                static_cast<float*>(d_la_scr.p));
                }
                if (tgt1) { run_lookahead_on(*tgt1, kind1, la_stream, false); }
                if (tgt2) { run_lookahead_on(*tgt2, kind2, la_stream, false); }
                if (tgt3) { run_lookahead_on(*tgt3, kind3, la_stream, false); }
                if (want_pf) { kernels::prefetch_l2_ranges(*l2_pf, la_stream); }
                check_cuda(cudaEventRecord(la_done, la_stream), "la done");
                la_pending = true;
            } else {
                if (any_tgt) {
                    check_cuda(cudaMemcpyAsync(d_la_h.p, h_ptr, std::size_t(T) * S * H * 4,
                                               cudaMemcpyDeviceToDevice, stream),
                               "la h copy");
                }
                if (add_shared_res) {
                    kernels::moe_post_ihc_fused(static_cast<float*>(d_la_h.p),
                                                static_cast<const float*>(d_shared_f32.p), nullptr,
                                                res_layer->post_ffw_norm,
                                                static_cast<const float*>(d_post.p), T, S, H,
                                                cfg.rms_norm_eps, stream,
                                                static_cast<float*>(d_la_scr.p));
                }
                if (tgt1) { run_lookahead_on(*tgt1, kind1, stream, false); }
                if (tgt2) { run_lookahead_on(*tgt2, kind2, stream, false); }
                if (tgt3) { run_lookahead_on(*tgt3, kind3, stream, false); }
                if (want_pf) { kernels::prefetch_l2_ranges(*l2_pf, stream); }
            }
        };
        const bool la_want_pre2 = la_active && wants_la_pre2();
        const bool la_want_pre3 = la_active && wants_la_pre3();
        if (mini_bank_wide) { delivery->sweep_prepare(stream, /*need_full_banks=*/T > 256); }
        // Emit Layer 1 (+ L2 + L3) lookahead right after expand_streams so it overlaps
        // all of dense layer 0 (Engram + Attention + dense MLP). Gated by NINFER_HY4_LA_L0.
        if (la_active && la_l0_enabled && cfg.num_hidden_layers > 1 && !layers[1].is_dense) {
            const PreparedLayer* t2 =
                (la_want_pre2 && cfg.num_hidden_layers > 2 && !layers[2].is_dense) ? &layers[2]
                                                                                   : nullptr;
            const PreparedLayer* t3 =
                (la_want_pre3 && cfg.num_hidden_layers > 3 && !layers[3].is_dense) ? &layers[3]
                                                                                   : nullptr;
            emit_lookahead_multi(&layers[1], kLookaheadPreL1, t2, kLookaheadPreL2, t3,
                                 kLookaheadPreL3);
        }
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            const auto& pl = layers[il];

            // 2a. Engram (wait for async submit started before Layer 0 on non-graphed prefill)
            if (pl.engram_idx >= 0 && engram_reader != nullptr) {
                if (engram_async_pending) { finish_async_engram(); }
                const int n_cols = int(cfg.engram.columns());
                const int hd     = int(cfg.engram.head_dim);
                const std::size_t blk_stride =
                    std::size_t(cfg.engram.layers.size()) * n_cols * engram_row_bytes;
                // Extract this block's rows from [T][n_e][n_cols] -> contiguous [T][n_cols]
                // Note: for multi-engram layers, pack layer-major in prepare_engram()!
                const std::uint8_t* raw_layer =
                    static_cast<const std::uint8_t*>(d_engram_raw.p) +
                    std::size_t(pl.engram_idx) * T * n_cols * engram_row_bytes;
                (void)blk_stride;
                kernels::engram_decode_norm(
                    options.engram_format, raw_layer, int(engram_row_bytes), T, n_cols, hd,
                    pl.eng_lookup_norm, static_cast<const std::uint8_t*>(d_engram_valid.p),
                    static_cast<__nv_bfloat16*>(d_eng_rows.p), stream);
                project_f32(pl.eng_kv, static_cast<const __nv_bfloat16*>(d_eng_rows.p), T,
                            static_cast<float*>(d_eng_kv.p));
                kernels::engram_apply(
                    {h_ptr, static_cast<const float*>(d_eng_kv.p), pl.eng_kv_b, pl.eng_gate,
                     pl.eng_pre_gamma, pl.eng_hc_scale,
                     static_cast<const std::uint8_t*>(d_engram_valid.p), T, S, H},
                    stream);
            }

            // 2b. Attention iHC pre + input_norm (+ bit-exact fused Q8_1 write into d_act_cur_q8)
            bool cur_q8_trans = false;
            const bool fuse_attn_q8 =
                d_act_cur_q8.p != nullptr && S <= 4 && (H & 255) == 0 &&
                can_fuse_q8_for(pl.q_a, T, H, cur_q8_trans);
            kernels::ihc_mix_pre_norm(
                {h_ptr, pl.hc_attn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H,
                 pl.hc_attn.scale, pl.hc_attn.base, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
                 static_cast<float*>(d_pre.p), static_cast<float*>(d_post.p)},
                pl.input_norm, cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                static_cast<float*>(d_norm_f32.p), stream, nullptr,
                fuse_attn_q8 ? d_act_cur_q8.p : nullptr, cur_q8_trans);

            // 2c. Gated MLA + Sinks (SWA or Sparse)
            const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
            const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);
            const float* freq    = static_cast<const float*>(pl.is_swa ? freq_swa.p : freq_sparse.p);

            const auto safe_no_deq = [&](const LinearMatrix& m) {
                return m.is_bf16 || T <= gguf::vector_columns(m.ggml);
            };
            const bool direct_kb =
                direct_head_q8_enabled && !pl.k_b.is_bf16 && pl.k_b.w.qtype == QType::GGUF_Q8_0 &&
                T >= 1 && T <= kMaxDecodeGraphT && (qk_n & 31) == 0 && qk_n <= 1024;
            const bool direct_vb =
                direct_head_q8_enabled && !pl.v_b.is_bf16 && pl.v_b.w.qtype == QType::GGUF_Q8_0 &&
                T >= 1 && T <= kMaxDecodeGraphT && (kv_l & 31) == 0 && kv_l <= 1024;
            const bool want_deq_kb =
                overlap_deq_active && !pl.k_b.is_bf16 && !direct_kb &&
                safe_no_deq(pl.q_a) && safe_no_deq(pl.kv_a_mqa) && safe_no_deq(pl.q_b) &&
                safe_no_deq(pl.gate) &&
                (pl.is_swa || (safe_no_deq(pl.idx_k) && safe_no_deq(pl.idx_q_b)));
            const bool want_deq_vb = overlap_deq_active && !pl.v_b.is_bf16 && !direct_vb;
            if (want_deq_kb) {
                check_cuda(cudaEventRecord(deq_fork, stream), "deq kb fork");
                check_cuda(cudaStreamWaitEvent(deq_stream, deq_fork, 0), "deq kb wait fork");
                gguf::dequantize_rows(pl.k_b.ggml, pl.k_b.w.qdata, pl.k_b.row_bytes, pl.k_b.k,
                                      nullptr, pl.k_b.rows,
                                      static_cast<__nv_bfloat16*>(d_dequant.p), pl.k_b.k,
                                      deq_stream);
                check_cuda(cudaEventRecord(deq_done, deq_stream), "deq kb done");
                deq_pending = true;
            }
            const void* cur_q8 =
                fuse_attn_q8 ? d_act_cur_q8.p : maybe_cache_q8(pl.q_a, cur_bf16, T, d_act_cur_q8);
            // Batch all disjoint projections on cur_bf16 (d_q_a, d_kv_pe, d_attn_gate, [d_idx_k])
            // into ONE vector_products launch (d_attn_gate is non-aliasing in layout_phase_scratch).
            if (!pl.is_swa) {
                const BatchLinearOut attn_in[4] = {
                    {&pl.q_a, static_cast<float*>(d_q_a.p)},
                    {&pl.kv_a_mqa, static_cast<float*>(d_kv_pe.p)},
                    {&pl.gate, static_cast<float*>(d_attn_gate.p)},
                    {&pl.idx_k, static_cast<float*>(d_idx_k.p)},
                };
                project_f32_batch(attn_in, cur_bf16, T, cur_q8);
            } else {
                const BatchLinearOut attn_in[3] = {
                    {&pl.q_a, static_cast<float*>(d_q_a.p)},
                    {&pl.kv_a_mqa, static_cast<float*>(d_kv_pe.p)},
                    {&pl.gate, static_cast<float*>(d_attn_gate.p)},
                };
                project_f32_batch(attn_in, cur_bf16, T, cur_q8);
            }
            bool qa_q8_trans = false;
            const bool fuse_qa_q8 =
                d_act_qa_q8.p != nullptr &&
                can_fuse_q8_for(pl.q_b, T, int(cfg.q_lora_rank), qa_q8_trans);
            if (fuse_qa_q8) {
                kernels::rms_rows_q8_1(static_cast<const float*>(d_q_a.p), cfg.q_lora_rank,
                                       int(cfg.q_lora_rank), T, pl.q_a_norm, cfg.rms_norm_eps,
                                       static_cast<__nv_bfloat16*>(d_q_a_bf16.p), nullptr,
                                       d_act_qa_q8.p, qa_q8_trans, stream);
            } else {
                kernels::rms_rows(static_cast<const float*>(d_q_a.p), cfg.q_lora_rank,
                                  int(cfg.q_lora_rank), T, pl.q_a_norm, cfg.rms_norm_eps,
                                  static_cast<__nv_bfloat16*>(d_q_a_bf16.p), nullptr, stream);
            }
            const auto* qa_bf16 = static_cast<const __nv_bfloat16*>(d_q_a_bf16.p);
            const void* qa_q8 =
                fuse_qa_q8 ? d_act_qa_q8.p : maybe_cache_q8(pl.q_b, qa_bf16, T, d_act_qa_q8);
            if (!pl.is_swa) {
                const BatchLinearOut qa_out[2] = {
                    {&pl.q_b, static_cast<float*>(d_q_b.p)},
                    {&pl.idx_q_b, static_cast<float*>(d_idx_q.p)},
                };
                project_f32_batch(qa_out, qa_bf16, T, qa_q8);
            } else {
                project_f32(pl.q_b, qa_bf16, T, static_cast<float*>(d_q_b.p), qa_q8);
            }
            kernels::split_rotate_q(static_cast<const float*>(d_q_b.p), T, pl.heads, qk_n, qk_r,
                                    d_pos, freq, static_cast<__nv_bfloat16*>(d_q_nope_bf16.p),
                                    static_cast<float*>(d_q_pe.p), stream);

            // Absorbed q_nope: [T][heads][qk_n] @ k_b[heads][kv_l][qk_n].T -> [T][heads][kv_l]
            // When direct Q8_0 dp4a is active, fuse pack_absorbed_q directly into d_q_packed.
            const bool kb_pre = deq_pending;
            join_deq();
            if (direct_kb) {
                kernels::batched_head_gemv_q8_0_bf16(
                    T, pl.heads, kv_l, qk_n,
                    static_cast<const __nv_bfloat16*>(d_q_nope_bf16.p), qk_n, pl.heads * qk_n,
                    static_cast<const std::uint8_t*>(pl.k_b.w.qdata), pl.k_b.row_bytes, nullptr,
                    kv_l, pl.heads * kv_l, stream, static_cast<__half*>(d_q_packed.p),
                    static_cast<const float*>(d_q_pe.p), qk_r);
            } else {
                project_head_f32(pl.k_b, T, pl.heads, kv_l, qk_n,
                                 static_cast<const __nv_bfloat16*>(d_q_nope_bf16.p), qk_n,
                                 pl.heads * qk_n, static_cast<float*>(d_q_abs.p), kv_l,
                                 pl.heads * kv_l, kb_pre);
            }
            if (want_deq_vb) {
                check_cuda(cudaEventRecord(deq_fork, stream), "deq vb fork");
                check_cuda(cudaStreamWaitEvent(deq_stream, deq_fork, 0), "deq vb wait fork");
                gguf::dequantize_rows(pl.v_b.ggml, pl.v_b.w.qdata, pl.v_b.row_bytes, pl.v_b.k,
                                      nullptr, pl.v_b.rows,
                                      static_cast<__nv_bfloat16*>(d_dequant.p), pl.v_b.k,
                                      deq_stream);
                check_cuda(cudaEventRecord(deq_done, deq_stream), "deq vb done");
                deq_pending = true;
            }
            if (!direct_kb) {
                kernels::pack_absorbed_q(static_cast<const float*>(d_q_abs.p),
                                         static_cast<const float*>(d_q_pe.p), T, pl.heads, kv_l, qk_r,
                                         static_cast<__half*>(d_q_packed.p), stream);
            }

            // KV latent -> cache (pl.kv_a_mqa already written above by project_f32_batch)
            __half* kv_cache = static_cast<__half*>(
                pl.is_swa ? swa_caches[pl.swa_idx].p : sparse_caches[pl.sparse_idx].p);
            const std::int64_t kv_seq_stride =
                std::int64_t(pl.is_swa ? swa_ring : int(options.max_context)) * lat_dim;
            kernels::mla_kv_post(
                {static_cast<const float*>(d_kv_pe.p), T, kv_l, qk_r, pl.kv_a_norm,
                 cfg.rms_norm_eps, d_pos, slots_override, freq, kv_cache, kv_seq_stride, d_seq,
                 single_seq, pl.is_swa ? swa_ring : 0},
                stream);

            // Sparse indexer (pl.idx_q_b and pl.idx_k already written above by project_f32_batch)
            if (!pl.is_swa) {
                const int si = pl.sparse_idx;
                kernels::rotate_heads_f32(static_cast<float*>(d_idx_q.p), T, idx_h, idx_d, qk_r,
                                          d_pos, freq, stream);
                kernels::rms_rows(static_cast<const float*>(d_idx_k.p), idx_d, idx_d, T,
                                  pl.idx_k_norm, cfg.rms_norm_eps, nullptr,
                                  static_cast<float*>(d_idx_k.p), stream);
                kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_value,
                                  static_cast<const float*>(d_idx_k.p),
                                  static_cast<float*>(d_idx_iv.p), stream);
                kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_gate,
                                  static_cast<const float*>(d_idx_k.p),
                                  static_cast<float*>(d_idx_ig.p), stream);
                kernels::indexer_pool_update(
                    {static_cast<const float*>(d_idx_iv.p), static_cast<const float*>(d_idx_ig.p),
                     T, idx_d, qk_r, kpool, tail_ring, d_pos, d_seq, single_seq, pl.idx_comp_ape,
                     pl.idx_comp_norm, cfg.rms_norm_eps, freq,
                     static_cast<float*>(tail_iv[si].p), static_cast<float*>(tail_ig[si].p),
                     std::int64_t(tail_ring) * idx_d, static_cast<__half*>(pool_caches[si].p),
                     std::int64_t(max_pools) * idx_d},
                    stream);
                kernels::gemm_f32(idx_h, T, H, pl.idx_proj, cur_f32, static_cast<float*>(d_idx_w.p),
                                  stream);
                const float w_scale = 1.0F / std::sqrt(float(idx_d * idx_h));
                kernels::indexer_scores(
                    {static_cast<const float*>(d_idx_q.p), static_cast<const float*>(d_idx_w.p),
                     w_scale, T, idx_h, idx_d, kpool, max_pools, d_pos, d_seq, single_seq,
                     static_cast<const __half*>(pool_caches[si].p),
                     std::int64_t(max_pools) * idx_d, static_cast<float*>(d_idx_scores.p)},
                    stream);
                kernels::indexer_select_pools(
                    static_cast<const float*>(d_idx_scores.p), max_pools, T, d_pos, kpool,
                    int(cfg.index_topk), cfg.index_select_tail,
                    static_cast<std::int32_t*>(d_vis_pos.p),
                    static_cast<std::int32_t*>(d_vis_count.p), stream);
                if (dfly21 && pl.dfly_idx >= 0) {
                    const int dl = pl.dfly_idx;
                    if (!is_prefill && T <= kMaxDecodeGraphT) {
                        check_cuda(cudaMemcpyAsync(d_dfly_vis_pos[dl].p, d_vis_pos.p,
                                                   std::size_t(T) * cfg.index_topk * 4,
                                                   cudaMemcpyDeviceToDevice, stream),
                                   "dfly vis_pos");
                        check_cuda(cudaMemcpyAsync(d_dfly_vis_count[dl].p, d_vis_count.p,
                                                   std::size_t(T) * 4, cudaMemcpyDeviceToDevice,
                                                   stream),
                                   "dfly vis_count");
                    } else if (is_prefill && T > 0) {
                        check_cuda(cudaMemcpyAsync(
                                       static_cast<std::int32_t*>(d_dfly_seq_vis_pos[dl].p) +
                                           std::size_t(single_seq) * cfg.index_topk,
                                       static_cast<const std::int32_t*>(d_vis_pos.p) +
                                           std::size_t(T - 1) * cfg.index_topk,
                                       std::size_t(cfg.index_topk) * 4, cudaMemcpyDeviceToDevice,
                                       stream),
                                   "dfly prefill vis_pos");
                        check_cuda(cudaMemcpyAsync(
                                       static_cast<std::int32_t*>(d_dfly_seq_vis_count[dl].p) +
                                           single_seq,
                                       static_cast<const std::int32_t*>(d_vis_count.p) + (T - 1),
                                       4, cudaMemcpyDeviceToDevice, stream),
                                   "dfly prefill vis_count");
                    }
                }
            }

            // Absorbed MLA attention
            const int splits = (T <= 8) ? 4 : 1;
            const int tc_pos0 =
                (is_prefill && !multi_seq && prefill_pos0 >= 0 &&
                 (pl.is_swa || cfg.index_select_tail || prefill_pos0 + T <= int(cfg.index_topk) ||
                  prefill_pos0 >= int(cfg.index_topk) + kpool))
                    ? prefill_pos0
                    : -1;
            const std::size_t tc_scratch_bytes =
                (tc_pos0 >= 0 && d_q_packed.p > d_q_a.p)
                    ? std::size_t(static_cast<const char*>(d_q_packed.p) -
                                  static_cast<const char*>(d_q_a.p))
                    : 0ULL;
            kernels::mla_attention(
                {static_cast<const __half*>(d_q_packed.p), T, pl.heads, kv_l, qk_r, d_pos, d_seq,
                 single_seq, kv_cache, kv_seq_stride, pl.is_swa ? swa_ring : 0,
                 pl.is_swa ? int(cfg.sliding_window) : 0,
                 pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_pos.p),
                 pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_count.p),
                 int(cfg.index_topk), pl.sinks, 1.0F / std::sqrt(float(cfg.qk_head_dim())), splits,
                 static_cast<float*>(d_attn_partial.p), static_cast<__nv_bfloat16*>(d_attn_lat.p),
                 tc_pos0, tc_pos0 >= 0 ? d_q_a.p : nullptr, tc_scratch_bytes},
                stream);

            // Project latent value output: [T][heads][kv_l] @ v_b[heads][v_dim][kv_l].T -> [T][heads][v_dim]
            const bool vb_pre = deq_pending;
            join_deq();
            project_head_f32(pl.v_b, T, pl.heads, v_dim, kv_l,
                             static_cast<const __nv_bfloat16*>(d_attn_lat.p), kv_l,
                             pl.heads * kv_l, static_cast<float*>(d_attn_v.p), v_dim,
                             pl.heads * v_dim, vb_pre);

            // Output gate (computed above in attn_in batch) + projection + post_attention_norm
            {
                const int o_w = pl.heads * v_dim;
                const bool fuse_out_q8 =
                    !pl.output.is_bf16 &&
                    (pl.output.w.qtype == QType::GGUF_Q8_0 ||
                     pl.output.w.qtype == QType::GGUF_Q6_K) &&
                    T <= gguf::vector_columns(pl.output.ggml) &&
                    !gguf::vector_activation_f16_sums(pl.output.ggml) && (o_w & 31) == 0;
                const bool out_trans =
                    fuse_out_q8 ? gguf::vector_activation_transposed(pl.output.ggml, T) : false;
                if (fuse_out_q8 && (!out_trans || (o_w & 127) == 0)) {
                    kernels::mla_gate_mul_q8_1(static_cast<const float*>(d_attn_v.p),
                                               static_cast<const float*>(d_attn_gate.p), T, o_w,
                                               d_mat_act.p, out_trans, stream);
                    project_f32(pl.output, static_cast<const __nv_bfloat16*>(d_attn_gated.p), T,
                                static_cast<float*>(d_sub_out.p), d_mat_act.p);
                } else {
                    kernels::mla_gate_mul(static_cast<const float*>(d_attn_v.p),
                                          static_cast<const float*>(d_attn_gate.p), T, o_w,
                                          static_cast<__nv_bfloat16*>(d_attn_gated.p), stream);
                    project_f32(pl.output, static_cast<const __nv_bfloat16*>(d_attn_gated.p), T,
                                static_cast<float*>(d_sub_out.p));
                }
            }
            kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_sub_out.p), nullptr,
                                        pl.post_attention_norm, static_cast<const float*>(d_post.p),
                                        T, S, H, cfg.rms_norm_eps, stream,
                                        static_cast<float*>(d_hc_scratch.p));

            // 2d. FFN iHC pre + ffn_norm (+ bit-exact fused Q8_1 write into d_act_cur_q8)
            const LinearMatrix& ffn_q8_ref = pl.is_dense ? pl.mlp_gate : pl.routed_down;
            bool ffn_q8_trans              = false;
            const bool fuse_ffn_q8 =
                d_act_cur_q8.p != nullptr && S <= 4 && (H & 255) == 0 &&
                can_fuse_q8_for(ffn_q8_ref, T, H, ffn_q8_trans);
            kernels::ihc_mix_pre_norm(
                {h_ptr, pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H, pl.hc_ffn.scale,
                 pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
                 static_cast<float*>(d_pre.p), static_cast<float*>(d_post.p)},
                pl.ffn_norm, cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                static_cast<float*>(d_norm_f32.p), stream, nullptr,
                fuse_ffn_q8 ? d_act_cur_q8.p : nullptr, ffn_q8_trans);

            // 2e. Dense MLP (layer 0) or Latent MoE (layers 1..N-1)
            if (pl.is_dense) {
                const void* ffn_q8 =
                    fuse_ffn_q8 ? d_act_cur_q8.p : maybe_cache_q8(pl.mlp_gate, cur_bf16, T, d_act_cur_q8);
                const BatchLinearOut dense_gu[2] = {
                    {&pl.mlp_gate, static_cast<float*>(d_mlp_gate.p)},
                    {&pl.mlp_up, static_cast<float*>(d_mlp_up.p)},
                };
                project_f32_batch(dense_gu, cur_bf16, T, ffn_q8);
                const int mlp_w = int(cfg.intermediate_size);
                const bool fuse_mlp_q8 =
                    !pl.mlp_down.is_bf16 &&
                    (pl.mlp_down.w.qtype == QType::GGUF_Q8_0 ||
                     pl.mlp_down.w.qtype == QType::GGUF_Q6_K) &&
                    T <= gguf::vector_columns(pl.mlp_down.ggml) &&
                    !gguf::vector_activation_f16_sums(pl.mlp_down.ggml) && (mlp_w & 31) == 0;
                const bool mlp_trans =
                    fuse_mlp_q8 ? gguf::vector_activation_transposed(pl.mlp_down.ggml, T) : false;
                if (fuse_mlp_q8 && (!mlp_trans || (mlp_w & 127) == 0)) {
                    kernels::swiglu_q8_1(static_cast<const float*>(d_mlp_gate.p),
                                         static_cast<const float*>(d_mlp_up.p), T, mlp_w,
                                         d_mat_act.p, mlp_trans, stream);
                    project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_mlp_mid.p), T,
                                static_cast<float*>(d_sub_out.p), d_mat_act.p);
                } else {
                    kernels::swiglu(static_cast<const float*>(d_mlp_gate.p),
                                    static_cast<const float*>(d_mlp_up.p), T, mlp_w,
                                    static_cast<__nv_bfloat16*>(d_mlp_mid.p), stream);
                    project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_mlp_mid.p), T,
                                static_cast<float*>(d_sub_out.p));
                }
            } else {
                // Router (FP32) + sigmoid + bias + top-16
                ExpertRouteBias held_bias{};
                if (offload && options.expert_route_bias != 0.0F &&
                    (!is_prefill || options.expert_route_bias_prompts)) {
                    held_bias = delivery->route_bias(std::size_t(pl.moe_idx),
                                                     options.expert_route_bias);
                }
                if ((warp_route_enabled || fuse_router_enabled) && pl.router != nullptr &&
                    pl.router_bf16 == nullptr && T <= kMaxDecodeGraphT &&
                    d_router_counter.p != nullptr) {
                    kernels::gemv_f32_route(
                        int(cfg.num_experts), T, H, pl.router, cur_f32,
                        static_cast<float*>(d_router_lg.p), pl.router_bias, top_k,
                        cfg.routed_scaling_factor, static_cast<std::int32_t*>(d_exp_ids.p),
                        static_cast<float*>(d_exp_wt.p),
                        static_cast<unsigned int*>(d_router_counter.p), stream, held_bias);
                } else {
                    project_router(pl, cur_bf16, cur_f32, T, static_cast<float*>(d_router_lg.p),
                                   stream);
                    kernels::route_sigmoid_bias(
                        static_cast<const float*>(d_router_lg.p), pl.router_bias, T,
                        int(cfg.num_experts), top_k, cfg.routed_scaling_factor,
                        static_cast<std::int32_t*>(d_exp_ids.p), static_cast<float*>(d_exp_wt.p),
                        stream, held_bias);
                }
                // T6: the routed ids and their weights, before any expert runs.
                t6::dump("exp_ids", std::uint32_t(pl.moe_idx), d_exp_ids.p, std::uint32_t(T),
                         std::uint32_t(top_k), 1, stream);
                t6::dump("exp_wt", std::uint32_t(pl.moe_idx), d_exp_wt.p, std::uint32_t(T),
                         std::uint32_t(top_k), 0, stream);

                const bool wide  = !vector_call(pl, T, is_prefill);
                const bool layer_mini_bank_wide = mini_bank_wide && wide;
                const bool decode_cpu_on =
                    !options.expert_dma_share || *options.expert_dma_share < 1.0F;
                const bool cpu_for_call =
                    cpu_experts != nullptr && cpu_experts->supports(std::size_t(pl.moe_idx)) &&
                    T <= CpuExperts::kMaxTokens && !wide &&
                    (T <= gguf::kMaxVectorColumns ? decode_cpu_on : true);
                const int pairs  = T * top_k;
                const bool early_delivery = offload && !layer_mini_bank_wide && !cpu_for_call;
                std::optional<ExpertDelivery::Call> early_call;
                if (early_delivery) {
                    // Kick off split_routes + CPU NVMe/HostTier delivery immediately after router,
                    // overlapping routed_down GEMM, BF16 cast, guard, and memset with NVMe dispatch!
                    early_call = delivery->begin(std::size_t(pl.moe_idx),
                                                 static_cast<const std::int32_t*>(d_exp_ids.p),
                                                 std::uint32_t(pairs), stream, {},
                                                 phase == Phase::Speculative
                                                     ? ExpertDelivery::Phase::Speculative
                                                     : phase == Phase::Decode
                                                           ? ExpertDelivery::Phase::Decode
                                                           : ExpertDelivery::Phase::Prefill);
                }

                // Latent down projection: [T][H] -> [T][exp_lat] BF16 (guarded if needed)
                const void* ffn_q8 =
                    fuse_ffn_q8 ? d_act_cur_q8.p
                                : maybe_cache_q8(pl.routed_down, cur_bf16, T, d_act_cur_q8);
                project_f32(pl.routed_down, cur_bf16, T, static_cast<float*>(d_routed_in.p), ffn_q8);
                const bool need_guard = gguf::vector_activation_f16_sums(pl.exp_gu_ggml) ||
                                        gguf::matrix_activation_f16_sums(pl.exp_gu_ggml);
                float* exp_guard = nullptr;
                if (need_guard) {
                    kernels::f32_to_bf16_guard(static_cast<const float*>(d_routed_in.p),
                                               static_cast<__nv_bfloat16*>(d_routed_bf16.p), lat,
                                               T, static_cast<float*>(d_guard_scale.p), stream);
                    exp_guard = static_cast<float*>(d_guard_scale.p);
                } else {
                    kernels::f32_to_bf16(static_cast<const float*>(d_routed_in.p),
                                         static_cast<__nv_bfloat16*>(d_routed_bf16.p),
                                         std::int64_t(T) * lat, stream);
                }

                // Zero fixed-point sums
                check_cuda(cudaMemsetAsync(d_moe_fixed.p, 0, std::size_t(T) * lat * 8, stream),
                           "zero moe_fixed");
                auto* fixed_sums = static_cast<unsigned long long*>(d_moe_fixed.p);

                if (layer_mini_bank_wide) {
                    run_experts_mini_bank(pl, static_cast<const std::int32_t*>(d_exp_ids.p),
                                          static_cast<const float*>(d_exp_wt.p),
                                          static_cast<const __nv_bfloat16*>(d_routed_bf16.p),
                                          exp_guard, fixed_sums, T, T, /*admit_host=*/T <= 256,
                                          phase);
                } else if (offload) {
                    std::vector<ExpertDelivery::Input> cpu_in;
                    if (!early_delivery) {
                        gguf::quantize_vector_activation(
                            static_cast<const __nv_bfloat16*>(d_routed_bf16.p), lat, T, nullptr,
                            d_cpu_input_buf.p, stream,
                            gguf::vector_activation_transposed(pl.exp_gu_ggml, T));
                        cpu_in.push_back({d_cpu_input_buf.p, cpu_experts->activation_bytes(T)});
                        cpu_in.push_back({d_exp_wt.p, cpu_experts->weight_bytes(T)});
                        cpu_in.push_back({exp_guard ? static_cast<void*>(exp_guard) : d_ones.p,
                                          CpuExperts::scale_bytes(T)});
                    }
                    auto call = early_delivery
                                    ? *early_call
                                    : delivery->begin(std::size_t(pl.moe_idx),
                                                      static_cast<const std::int32_t*>(d_exp_ids.p),
                                                      std::uint32_t(pairs), stream, cpu_in,
                                                      phase == Phase::Speculative
                                                          ? ExpertDelivery::Phase::Speculative
                                                          : phase == Phase::Decode
                                                                ? ExpertDelivery::Phase::Decode
                                                                : ExpertDelivery::Phase::Prefill);
                    const auto* tables = delivery->tables(std::size_t(pl.moe_idx));
                    const bool overlap_shared = (!layer_mini_bank_wide && T <= kMaxDecodeGraphT);
                    std::function<void()> run_shared_overlapped;
                    if (overlap_shared) {
                        run_shared_overlapped = [&]() {
                            const BatchLinearOut sh_gu[2] = {
                                {&pl.shared_gate, static_cast<float*>(d_dec_sh_gate.p)},
                                {&pl.shared_up, static_cast<float*>(d_dec_sh_up.p)},
                            };
                            project_f32_batch(sh_gu, cur_bf16, T, ffn_q8);
                            const int sh_w = int(cfg.shared_intermediate());
                            const bool fuse_sh_q8 =
                                !pl.shared_down.is_bf16 &&
                                (pl.shared_down.w.qtype == QType::GGUF_Q8_0 ||
                                 pl.shared_down.w.qtype == QType::GGUF_Q6_K) &&
                                T <= gguf::vector_columns(pl.shared_down.ggml) &&
                                !gguf::vector_activation_f16_sums(pl.shared_down.ggml) && (sh_w & 31) == 0;
                            const bool sh_trans =
                                fuse_sh_q8 ? gguf::vector_activation_transposed(pl.shared_down.ggml, T)
                                           : false;
                            if (fuse_sh_q8 && (!sh_trans || (sh_w & 127) == 0)) {
                                kernels::swiglu_q8_1(static_cast<const float*>(d_dec_sh_gate.p),
                                                     static_cast<const float*>(d_dec_sh_up.p), T,
                                                     sh_w, d_mat_act.p, sh_trans, stream);
                                project_f32(pl.shared_down,
                                            static_cast<const __nv_bfloat16*>(d_dec_sh_mid.p), T,
                                            static_cast<float*>(d_shared_f32.p), d_mat_act.p);
                            } else {
                                kernels::swiglu(static_cast<const float*>(d_dec_sh_gate.p),
                                                static_cast<const float*>(d_dec_sh_up.p), T, sh_w,
                                                static_cast<__nv_bfloat16*>(d_dec_sh_mid.p), stream);
                                project_f32(pl.shared_down,
                                            static_cast<const __nv_bfloat16*>(d_dec_sh_mid.p), T,
                                            static_cast<float*>(d_shared_f32.p));
                            }
                            // Layer-41 SPEC_DFLY_L41 producer (opt-in NINFER_HY4_SPEC_DFLY_L41=1):
                            // estimate h_hat for the last verify token (pre-MoE h + shared_out ->
                            // ihc_head_norm) and signal spec_dfly_ready BEFORE L41 wait_phase so
                            // spec_dfly_stream runs DFly2.1 in parallel with L41 NVMe stall!
                            if (spec_dfly_l41_enabled && dfly21 != nullptr &&
                                il + 1 == cfg.num_hidden_layers &&
                                phase == Phase::Speculative && !is_prefill &&
                                T <= kMaxDecodeGraphT && d_l41_h_hat.p != nullptr &&
                                d_l41_h_tmp.p != nullptr && d_l41_hc_scr.p != nullptr &&
                                spec_dfly_ready != nullptr) {
                                check_cuda(cudaMemcpyAsync(d_l41_h_tmp.p,
                                                           h_ptr + std::int64_t(T - 1) * S * H,
                                                           std::size_t(S) * H * 4,
                                                           cudaMemcpyDeviceToDevice, stream),
                                           "l41 spec h copy");
                                kernels::moe_post_ihc_fused(
                                    static_cast<float*>(d_l41_h_tmp.p),
                                    static_cast<const float*>(d_shared_f32.p) +
                                        std::int64_t(T - 1) * H,
                                    nullptr, pl.post_ffw_norm,
                                    static_cast<const float*>(d_post.p) + std::int64_t(T - 1) * S,
                                    1, S, H, cfg.rms_norm_eps, stream,
                                    static_cast<float*>(d_l41_hc_scr.p));
                                kernels::ihc_head_norm(
                                    static_cast<const float*>(d_l41_h_tmp.p), hc_head_fn,
                                    hc_head_scale, hc_head_base, final_norm,
                                    static_cast<float*>(d_l41_hc_scr.p), 1, S, H,
                                    cfg.rms_norm_eps, cfg.hc_eps, nullptr,
                                    static_cast<float*>(d_l41_h_hat.p), stream);
                                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                                const unsigned int ev_flags =
                                    (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                     cap_st == cudaStreamCaptureStatusActive)
                                        ? cudaEventRecordExternal
                                        : cudaEventRecordDefault;
                                check_cuda(
                                    cudaEventRecordWithFlags(spec_dfly_ready, stream, ev_flags),
                                    "spec dfly l41 ready");
                            }
                            kernels::L2PrefetchArgs l2_pf{};
                            if (l2_prefetch_enabled && l2_prefetch_budget > 0) {
                                const void* ru_ptr = pl.routed_up.is_bf16
                                                         ? static_cast<const void*>(pl.routed_up.bf16)
                                                         : pl.routed_up.w.qdata;
                                const std::size_t ru_bytes =
                                    std::min(l2_prefetch_budget,
                                             std::size_t(pl.routed_up.rows) *
                                                 std::size_t(pl.routed_up.row_bytes));
                                if (ru_ptr != nullptr && ru_bytes > 0) {
                                    l2_pf.ptr[0]   = ru_ptr;
                                    l2_pf.bytes[0] = ru_bytes;
                                    l2_pf.count    = 1;
                                }
                            }
                            if (la_active) {
                                const PreparedLayer* t1 =
                                    (il + 1 < cfg.num_hidden_layers && !layers[il + 1].is_dense)
                                        ? &layers[il + 1]
                                        : nullptr;
                                const PreparedLayer* t2 =
                                    (la_want_pre2 && il + 2 < cfg.num_hidden_layers &&
                                     !layers[il + 2].is_dense)
                                        ? &layers[il + 2]
                                        : nullptr;
                                const PreparedLayer* t3 =
                                    (la_want_pre3 && il + 3 < cfg.num_hidden_layers &&
                                     !layers[il + 3].is_dense)
                                        ? &layers[il + 3]
                                        : nullptr;
                                emit_lookahead_multi(t1, kLookaheadPreL1, t2, kLookaheadPreL2, t3,
                                                     kLookaheadPreL3, &pl, &l2_pf);
                            } else if (l2_pf.count > 0) {
                                kernels::prefetch_l2_ranges(l2_pf, stream);
                            }
                        };
                    }
                    run_experts_gpu(pl, tables, static_cast<const std::int32_t*>(d_exp_ids.p),
                                    static_cast<const float*>(d_exp_wt.p),
                                    static_cast<const __nv_bfloat16*>(d_routed_bf16.p), exp_guard,
                                    T, wide, d_moe_route.p, d_mat_act.p, d_moe_gu_out.p, d_moe_mid_bf16.p,
                                    d_moe_dn_out.p, fixed_sums, stream, &call, run_shared_overlapped);
                    if (call.products != nullptr) {
                        kernels::add_fixed(fixed_sums, call.products, call.cpu,
                                           std::int64_t(T) * lat, stream);
                    }
                } else if (model.expert_parallel()) {
                    const std::size_t nr = device.size();
                    const int pairs      = T * top_k;
                    // Sync rank 0 once so peer ranks read ready d_exp_ids / d_exp_wt / d_routed_bf16
                    check_cuda(cudaStreamSynchronize(stream), "ep sync rank0");
                    const int dev0 = device.rank(0).device;
                    for (std::size_t r = 1; r < nr; ++r) {
                        device.activate_rank(r);
                        const int devr   = device.rank(r).device;
                        cudaStream_t rst = device.rank(r).stream;
                        check_cuda(cudaMemcpyPeerAsync(rank_ids[r].p, devr, d_exp_ids.p, dev0,
                                                       std::size_t(pairs) * 4, rst),
                                   "ep ids");
                        check_cuda(cudaMemcpyPeerAsync(rank_wt[r].p, devr, d_exp_wt.p, dev0,
                                                       std::size_t(pairs) * 4, rst),
                                   "ep wt");
                        check_cuda(cudaMemcpyPeerAsync(rank_x[r].p, devr, d_routed_bf16.p, dev0,
                                                       std::size_t(T) * lat * 2, rst),
                                   "ep x");
                        if (exp_guard != nullptr) {
                            check_cuda(cudaMemcpyPeerAsync(rank_guard[r].p, devr, exp_guard, dev0,
                                                           std::size_t(T) * 4, rst),
                                       "ep guard");
                        }
                        check_cuda(cudaMemsetAsync(rank_fixed[r].p, 0,
                                                   std::size_t(T) * lat * 8, rst),
                                   "ep zero");
                        gguf::moe_keep_experts(
                            static_cast<const std::int32_t*>(rank_ids[r].p), pairs,
                            static_cast<const std::int32_t*>(pl.rank_held[r].p),
                            static_cast<std::int32_t*>(rank_ids[r].p), rst);
                        run_experts_gpu(
                            pl, static_cast<const void* const*>(pl.rank_tables[r].p),
                            static_cast<const std::int32_t*>(rank_ids[r].p),
                            static_cast<const float*>(rank_wt[r].p),
                            static_cast<const __nv_bfloat16*>(rank_x[r].p),
                            exp_guard != nullptr ? static_cast<const float*>(rank_guard[r].p)
                                                 : nullptr,
                            T, wide, rank_route[r].p, rank_act[r].p, rank_gu[r].p, rank_mid[r].p,
                            rank_dn[r].p, static_cast<unsigned long long*>(rank_fixed[r].p), rst);
                        check_cuda(cudaMemcpyPeerAsync(rank_fixed_recv[r].p, dev0, rank_fixed[r].p,
                                                       devr, std::size_t(T) * lat * 8, rst),
                                   "ep recv");
                    }
                    // Run rank 0 concurrently with peers using filtered rank_ids[0]
                    device.activate_rank(0);
                    gguf::moe_keep_experts(
                        static_cast<const std::int32_t*>(d_exp_ids.p), pairs,
                        static_cast<const std::int32_t*>(pl.rank_held[0].p),
                        static_cast<std::int32_t*>(rank_ids[0].p), stream);
                    run_experts_gpu(
                        pl, static_cast<const void* const*>(pl.rank_tables[0].p),
                        static_cast<const std::int32_t*>(rank_ids[0].p),
                        static_cast<const float*>(d_exp_wt.p),
                        static_cast<const __nv_bfloat16*>(d_routed_bf16.p), exp_guard, T, wide,
                        d_moe_route.p, d_mat_act.p, d_moe_gu_out.p, d_moe_mid_bf16.p, d_moe_dn_out.p,
                        fixed_sums, stream);
                    for (std::size_t r = 1; r < nr; ++r) {
                        check_cuda(cudaStreamSynchronize(device.rank(r).stream), "ep peer sync");
                    }
                    gguf::add_fixed_parts(
                        fixed_sums,
                        static_cast<const unsigned long long* const*>(d_ep_parts_ptrs.p),
                        int(nr - 1), std::int64_t(T) * lat, stream);
                } else {
                    run_experts_gpu(pl, static_cast<const void* const*>(pl.exp_tables.p),
                                    static_cast<const std::int32_t*>(d_exp_ids.p),
                                    static_cast<const float*>(d_exp_wt.p),
                                    static_cast<const __nv_bfloat16*>(d_routed_bf16.p), exp_guard,
                                    T, wide, d_moe_route.p, d_mat_act.p, d_moe_gu_out.p, d_moe_mid_bf16.p,
                                    d_moe_dn_out.p, fixed_sums, stream);
                }

                // Convert fixed sums -> FP32 (+ bit-exact fused Q8_1 write) -> routed_up
                bool ru_q8_trans = false;
                const bool fuse_ru_q8 =
                    d_mat_act.p != nullptr && can_fuse_q8_for(pl.routed_up, T, lat, ru_q8_trans);
                if (fuse_ru_q8) {
                    kernels::moe_combine_replace_q8_1(
                        static_cast<float*>(d_moe_lat_f32.p), T, lat, nullptr, nullptr, top_k,
                        fixed_sums, d_mat_act.p, ru_q8_trans, stream, nullptr);
                    // T6: the MoE latent this layer's fixed sums produced.
                    t6::dump("moe_lat", std::uint32_t(pl.moe_idx), d_moe_lat_f32.p,
                             std::uint32_t(T), std::uint32_t(lat), 0, stream);
                    project_f32(pl.routed_up, static_cast<const __nv_bfloat16*>(d_moe_lat_bf16.p),
                                T, static_cast<float*>(d_moe_up_f32.p), d_mat_act.p);
                } else {
                    kernels::moe_combine_replace(static_cast<float*>(d_moe_lat_f32.p), T, lat,
                                                 nullptr, nullptr, top_k, fixed_sums, stream,
                                                 static_cast<__nv_bfloat16*>(d_moe_lat_bf16.p));
                    // T6: the MoE latent this layer's fixed sums produced.
                    t6::dump("moe_lat", std::uint32_t(pl.moe_idx), d_moe_lat_f32.p,
                             std::uint32_t(T), std::uint32_t(lat), 0, stream);
                    project_f32(pl.routed_up, static_cast<const __nv_bfloat16*>(d_moe_lat_bf16.p),
                                T, static_cast<float*>(d_moe_up_f32.p));
                }

                if (!(offload && !layer_mini_bank_wide && T <= kMaxDecodeGraphT)) {
                    project_f32(pl.shared_gate, cur_bf16, T, static_cast<float*>(d_sh_wide_gate.p));
                    project_f32(pl.shared_up, cur_bf16, T, static_cast<float*>(d_sh_wide_up.p));
                    kernels::swiglu(static_cast<const float*>(d_sh_wide_gate.p),
                                    static_cast<const float*>(d_sh_wide_up.p), T,
                                    int(cfg.shared_intermediate()),
                                    static_cast<__nv_bfloat16*>(d_sh_wide_mid.p), stream);
                    project_f32(pl.shared_down, static_cast<const __nv_bfloat16*>(d_sh_wide_mid.p), T,
                                static_cast<float*>(d_shared_f32.p));
                }

                kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_moe_up_f32.p),
                                            static_cast<const float*>(d_shared_f32.p),
                                            pl.post_ffw_norm, static_cast<const float*>(d_post.p),
                                            T, S, H, cfg.rms_norm_eps, stream,
                                            static_cast<float*>(d_hc_scratch.p));
                // T6: the layer's hidden state after its MoE block.
                t6::dump("hidden", std::uint32_t(il), h_ptr, std::uint32_t(T),
                         std::uint32_t(S * H), 0, stream);
                if (la_active && il + 1 < cfg.num_hidden_layers && !layers[il + 1].is_dense) {
                    const PreparedLayer* t2 =
                        (la_want_pre2 && il + 2 < cfg.num_hidden_layers &&
                         !layers[il + 2].is_dense)
                            ? &layers[il + 2]
                            : nullptr;
                    emit_lookahead_multi(&layers[il + 1], kLookaheadPostL1, t2, kLookaheadPreL2);
                }
            }
            if (pl.is_dense) {
                kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_sub_out.p), nullptr,
                                            pl.post_ffw_norm, static_cast<const float*>(d_post.p),
                                            T, S, H, cfg.rms_norm_eps, stream,
                                            static_cast<float*>(d_hc_scratch.p));
                if (la_active) {
                    const PreparedLayer* t1 =
                        (il + 1 < cfg.num_hidden_layers && !layers[il + 1].is_dense)
                            ? &layers[il + 1]
                            : nullptr;
                    const PreparedLayer* t2 =
                        (la_want_pre2 && il + 2 < cfg.num_hidden_layers &&
                         !layers[il + 2].is_dense)
                            ? &layers[il + 2]
                            : nullptr;
                    const PreparedLayer* t3 =
                        (la_want_pre3 && il + 3 < cfg.num_hidden_layers &&
                         !layers[il + 3].is_dense)
                            ? &layers[il + 3]
                            : nullptr;
                    emit_lookahead_multi(t1, kLookaheadPostL1, t2, kLookaheadPreL2, t3,
                                         kLookaheadPreL3);
                }
            }
        }
        join_la();
        if (mini_bank_wide) { delivery->sweep_finish(stream); }

        // 3. Output iHC collapse + final norm + output head for the last `logit_rows` tokens
        if (logit_rows > 0) {
            const int first_row = T - logit_rows;
            const float* h_tail = h_ptr + std::int64_t(first_row) * S * H;
            float* head_f32 = (dfly21 && logit_rows <= kMaxDecodeGraphT) ? static_cast<float*>(d_dfly_h_cand.p) : nullptr;
            kernels::ihc_head_norm(h_tail, hc_head_fn, hc_head_scale, hc_head_base, final_norm,
                                   static_cast<float*>(d_hc_scratch.p), logit_rows, S, H,
                                   cfg.rms_norm_eps, cfg.hc_eps,
                                   static_cast<__nv_bfloat16*>(d_head_in.p), head_f32, stream);
            project_bf16(output_head, static_cast<const __nv_bfloat16*>(d_head_in.p), logit_rows,
                         static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                             std::int64_t(logit_dst_row) * cfg.vocab_size);
        }
    }

    // Prepare Engram rows in layer-major [n_e][T][n_cols] layout on device.
    // Reuses any matching draft-time early Engram reads (Basalt-Ada session_engram.cpp).
    void prepare_engram(std::span<const std::uint32_t> seqs, std::span<const std::int32_t> toks,
                        bool advance, bool async_submit = false,
                        const std::int32_t* row_positions = nullptr) {
        if (engram_reader == nullptr || hasher == nullptr) { return; }
        settle_early_engram();
        const std::size_t T      = toks.size();
        const std::size_t n_e    = cfg.engram.layers.size();
        const std::size_t n_cols = cfg.engram.columns();
        std::vector<std::uint64_t> tmp_ids(n_e * n_cols);
        std::vector<int> early_match(T, -1);
        std::size_t matched_cnt = 0;
        auto* valid_dst = static_cast<std::uint8_t*>(h_engram_valid->data());
        for (std::size_t t = 0; t < T; ++t) {
            const std::uint32_t s = seqs.size() == 1 ? seqs[0] : seqs[t];
            if (!early_engram.empty() && row_positions != nullptr && !async_submit) {
                const std::uint32_t rpos = std::uint32_t(row_positions[t]);
                const auto& cur_h = histories[s];
                for (std::size_t k = 0; k < early_engram.size(); ++k) {
                    const auto& er = early_engram[k];
                    if (er.ready && er.seq == s && er.pos == rpos && er.token == toks[t] &&
                        er.hist_before.count == cur_h.count &&
                        std::memcmp(er.hist_before.ids, cur_h.ids,
                                    cur_h.count * sizeof(std::int32_t)) == 0) {
                        early_match[t] = int(k);
                        ++matched_cnt;
                        ++early_engram_hits;
                        break;
                    }
                }
            }
            hasher->rows(histories[s], toks.subspan(t, 1), tmp_ids.data(), valid_dst + t, advance);
            if (advance) { compressed_ledger[s].push_back(hasher->compressed(toks[t])); }
            for (std::size_t e = 0; e < n_e; ++e) {
                std::memcpy(h_engram_ids.data() + (e * T + t) * n_cols, tmp_ids.data() + e * n_cols,
                            n_cols * sizeof(std::uint64_t));
            }
        }
        const std::size_t total_rows = n_e * T * n_cols;
        if (matched_cnt > 0 && !async_submit && !(T == 1 && h_slots)) {
            auto* dst_base = static_cast<std::uint8_t*>(h_engram_raw->data());
            const std::size_t slice_b = n_cols * engram_row_bytes;
            for (std::size_t t = 0; t < T; ++t) {
                if (early_match[t] < 0) { continue; }
                const auto& er = early_engram[std::size_t(early_match[t])];
                for (std::size_t e = 0; e < n_e; ++e) {
                    std::memcpy(dst_base + (e * T + t) * slice_b,
                                er.raw.data() + e * slice_b, slice_b);
                }
            }
            if (matched_cnt < T) {
                std::vector<std::uint64_t> miss_ids;
                std::vector<std::size_t> miss_dst;
                miss_ids.reserve((T - matched_cnt) * n_e * n_cols);
                miss_dst.reserve((T - matched_cnt) * n_e * n_cols);
                for (std::size_t e = 0; e < n_e; ++e) {
                    for (std::size_t t = 0; t < T; ++t) {
                        if (early_match[t] >= 0) { continue; }
                        for (std::size_t c = 0; c < n_cols; ++c) {
                            const std::size_t idx = (e * T + t) * n_cols + c;
                            miss_ids.push_back(h_engram_ids[idx]);
                            miss_dst.push_back(idx);
                        }
                    }
                }
                std::vector<std::uint8_t> tmp_raw(miss_ids.size() * engram_row_bytes);
                engram_reader->read_rows(miss_ids, tmp_raw);
                for (std::size_t i = 0; i < miss_dst.size(); ++i) {
                    std::memcpy(dst_base + miss_dst[i] * engram_row_bytes,
                                tmp_raw.data() + i * engram_row_bytes, engram_row_bytes);
                }
            }
            early_engram.clear();
            check_cuda(cudaMemcpyAsync(d_engram_raw.p, h_engram_raw->data(),
                                       total_rows * engram_row_bytes, cudaMemcpyHostToDevice, stream),
                       "engram early raw H2D");
            check_cuda(cudaMemcpyAsync(d_engram_valid.p, h_engram_valid->data(), T,
                                       cudaMemcpyHostToDevice, stream),
                       "engram valid H2D");
            return;
        }
        early_engram.clear();
        if (T == 1 && h_slots) {
            auto* map = static_cast<int2*>(h_slots->data());
            fetch_ids.clear();
            for (std::size_t i = 0; i < total_rows; ++i) {
                const auto row = h_engram_ids[i];
                const std::uint32_t h = std::uint32_t(row) * 2654435761U;
                const int at = int((std::uint64_t(h) * cache_tags.size()) >> 32);
                bool collision = false;
                for (std::size_t j = 0; j < i; ++j) { collision |= map[j].x == at; }
                if (!collision && cache_tags[at] == row) {
                    map[i] = {at, -1};
                    ++cache_hits;
                } else {
                    map[i] = {collision ? -1 : at, int(fetch_ids.size())};
                    fetch_ids.push_back(row);
                    ++cache_misses;
                }
            }
            const auto bytes = fetch_ids.size() * engram_row_bytes;
            if (bytes) {
                engram_reader->read_rows(fetch_ids,
                    {static_cast<std::uint8_t*>(h_engram_raw->data()), bytes});
                check_cuda(cudaMemcpyAsync(d_fetch.p, h_engram_raw->data(), bytes,
                           cudaMemcpyHostToDevice, stream), "Engram cache fill");
            }
            check_cuda(cudaMemcpyAsync(d_slots_map.p, map, total_rows * sizeof(int2),
                       cudaMemcpyHostToDevice, stream), "Engram cache slots");
            kernels::engram_gather(static_cast<const int2*>(d_slots_map.p),
                static_cast<const std::uint8_t*>(d_fetch.p),
                static_cast<std::uint8_t*>(d_cache_data.p),
                static_cast<std::uint8_t*>(d_engram_raw.p),
                int(total_rows), int(engram_row_bytes), stream);
            for (std::size_t i = 0; i < total_rows; ++i) {
                if (map[i].x >= 0) { cache_tags[map[i].x] = h_engram_ids[i]; }
            }
        } else if (async_submit) {
            engram_async_bytes = total_rows * engram_row_bytes;
            engram_reader->submit(std::span<const std::uint64_t>(h_engram_ids.data(), total_rows),
                                  std::span<std::uint8_t>(static_cast<std::uint8_t*>(h_engram_raw->data()),
                                                          engram_async_bytes));
            engram_async_pending = true;
        } else {
            engram_reader->read_rows(std::span<const std::uint64_t>(h_engram_ids.data(), total_rows),
                                     std::span<std::uint8_t>(static_cast<std::uint8_t*>(h_engram_raw->data()),
                                                             total_rows * engram_row_bytes));
            check_cuda(cudaMemcpyAsync(d_engram_raw.p, h_engram_raw->data(),
                                       total_rows * engram_row_bytes, cudaMemcpyHostToDevice, stream),
                       "engram raw H2D");
        }
        check_cuda(cudaMemcpyAsync(d_engram_valid.p, h_engram_valid->data(), T,
                                   cudaMemcpyHostToDevice, stream),
                   "engram valid H2D");
    }

    // One layer-major sweep of `tokens` (at most sweep_max_tokens), whose last `logit_rows` tokens
    // keep their logits in rows [logit_dst_row, logit_dst_row + logit_rows). Only the sweep: how a
    // prompt call is cut into sweeps, what each may borrow and who gives it back are forward_wide's
    // (core/prompt_span_budget.h), so this never plans, splits or recurses.
    void prefill_sweep(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, int logit_dst_row,
                       Phase phase = Phase::Prefill) {
        device.activate_rank(0);
        const bool prof = std::getenv("NINFER_HY4_SWEEP_PROFILE") != nullptr;
        const auto t_all0 = std::chrono::steady_clock::now();
        double t_emb = 0, t_dense = 0, t_fused_ac = 0, t_b_io = 0, t_b_gpu = 0, t_head = 0;

        const int N     = int(tokens.size());
        const int tile  = int(options.prefill_chunk);
        const int H     = int(cfg.hidden_size);
        const int S     = int(cfg.hc_mult);
        const int lat   = int(cfg.expert_latent_size);
        const int top_k = int(cfg.top_k_experts);
        const int batch_cap = max_t * top_k;
        const std::uint32_t pos0 = positions.at(sequence);
        if (N <= 0 || pos0 + std::uint32_t(N) > options.max_context) {
            throw std::invalid_argument("Hy4-Flash prefill_sweep: context exceeded");
        }
        // The tail rows go through the tile-sized pinned staging buffer below.
        if (logit_rows > std::uint32_t(tile)) {
            throw std::logic_error("Hy4-Flash prefill_sweep: more logit rows than a tile holds");
        }
        // The logit rows must already exist: growing them here would drop the rows an earlier
        // piece of the same call wrote.
        if (logit_rows > std::uint32_t(N) || logit_dst_row < 0 ||
            int(logit_dst_row) + int(logit_rows) > logit_rows_cap) {
            throw std::logic_error("Hy4-Flash prefill_sweep: logit rows outside the head buffers");
        }
        ensure_kv_backed(sequence, pos0 + std::uint32_t(N));
        staged->synchronize();

        const std::size_t n_e    = cfg.engram.layers.size();
        const std::size_t n_cols = cfg.engram.columns();
        std::vector<std::vector<std::uint64_t>> sweep_eng_ids;
        std::vector<std::uint8_t> sweep_eng_valid;
        if (engram_reader != nullptr && hasher != nullptr && n_e > 0) {
            sweep_eng_ids.resize(n_e);
            for (std::size_t e = 0; e < n_e; ++e) { sweep_eng_ids[e].resize(std::size_t(N) * n_cols); }
            sweep_eng_valid.resize(std::size_t(N), 0);
            std::vector<std::uint64_t> tmp_ids(n_e * n_cols);
            for (int t = 0; t < N; ++t) {
                hasher->rows(histories[sequence], tokens.subspan(std::size_t(t), 1),
                             tmp_ids.data(), &sweep_eng_valid[std::size_t(t)], /*advance=*/true);
                compressed_ledger[sequence].push_back(hasher->compressed(tokens[std::size_t(t)]));
                for (std::size_t e = 0; e < n_e; ++e) {
                    std::memcpy(sweep_eng_ids[e].data() + std::size_t(t) * n_cols,
                                tmp_ids.data() + e * n_cols, n_cols * sizeof(std::uint64_t));
                }
            }
        }

        // Temporary sweep buffers (freed on return -> 0 permanent VRAM/pinned cost during decode!).
        PinnedHostBuffer h_layer_pairs(std::size_t(N) * std::size_t(top_k) * sizeof(std::int32_t));
        PinnedHostBuffer h_sweep_ids_pin(std::size_t(N) * std::size_t(top_k) * sizeof(std::int32_t));
        std::vector<int> sweep_exp_bucket;
        std::vector<std::size_t> sweep_bcount, sweep_boff, sweep_bcur;
        DeviceBuffer d_sweep_pos(round_up(std::size_t(N) * 4, kAlign));
        {
            std::vector<std::int32_t> h_pos(static_cast<std::size_t>(N));
            for (int t = 0; t < N; ++t) { h_pos[std::size_t(t)] = std::int32_t(pos0) + t; }
            check_cuda(cudaMemcpyAsync(d_sweep_pos.p, h_pos.data(), std::size_t(N) * 4,
                                       cudaMemcpyHostToDevice, stream),
                       "sweep pos H2D");
            check_cuda(ninfer::wait_for_stream(stream), "sweep pos sync");
        }
        DeviceBuffer d_sweep_ids(round_up(std::size_t(N) * std::size_t(top_k) * 4, kAlign));
        DeviceBuffer d_sweep_wt(round_up(std::size_t(N) * std::size_t(top_k) * 4, kAlign));
        DeviceBuffer d_sweep_x(round_up(std::size_t(N) * std::size_t(lat) * 2, kAlign));
        DeviceBuffer d_sweep_guard(round_up(std::size_t(N) * 4, kAlign));
        DeviceBuffer d_sweep_fixed(round_up(std::size_t(N) * std::size_t(lat) * 8, kAlign));
        DeviceBuffer d_layer_pairs(round_up(std::size_t(N) * std::size_t(top_k) * 4, kAlign));
        DeviceBuffer d_comp_ids(round_up(std::size_t(batch_cap) * 4, kAlign));
        DeviceBuffer d_comp_wt(round_up(std::size_t(batch_cap) * 4, kAlign));
        DeviceBuffer d_comp_x(round_up(std::size_t(batch_cap) * std::size_t(lat) * 2, kAlign));
        DeviceBuffer d_comp_guard(round_up(std::size_t(batch_cap) * 4, kAlign));
        DeviceBuffer d_comp_tok(round_up(std::size_t(batch_cap) * 4, kAlign));

        // Map the second mini-bank FIRST (before SweepTilePipe & hoisted layer weights) so
        // temporary sweep allocations never dip below keep_free_bytes and cause BankOutcome::Short.
        // From here a failure must still unmap the second bank and regrow the cache: sweep_finish
        // is safe after a sweep_prepare that failed part way, and with nothing mapped.
        SweepScope sweep_scope(*this);
        delivery->sweep_prepare(stream, /*need_full_banks=*/N > 256);

        // Double-buffered async BF16/FP32 hidden tile pipe (eliminates 1,512 GPU drains + saves
        // 240 MiB host RAM at N=10K in BF16 mode; falls back to sync if VRAM is tight).
        prefill_opt::SweepTilePipe tile_pipe(N, tile, S * H, sweep_bf16_enabled,
                                             /*allow_async_gpu_stage=*/N > tile);

        struct SweepIdsEventsGuard {
            cudaStream_t xfer_st   = nullptr;
            cudaEvent_t tile_ready = nullptr;
            cudaEvent_t d2h_done   = nullptr;
            ~SweepIdsEventsGuard() {
                if (xfer_st != nullptr) { (void)cudaStreamSynchronize(xfer_st); }
                if (tile_ready != nullptr) { (void)cudaEventDestroy(tile_ready); }
                if (d2h_done != nullptr) { (void)cudaEventDestroy(d2h_done); }
            }
        } ids_ev_guard{tile_pipe.xfer_stream(), nullptr, nullptr};
        if (tile_pipe.is_async()) {
            check_cuda(cudaEventCreateWithFlags(&ids_ev_guard.tile_ready, cudaEventDisableTiming),
                       "ids_tile_ready");
            check_cuda(cudaEventCreateWithFlags(&ids_ev_guard.d2h_done, cudaEventDisableTiming),
                       "ids_d2h_done");
        }

        // Sweep-scoped hoisted layer weight buffers (k_b, v_b, kv_a_mqa dequantized ONCE per layer
        // instead of 36x per layer -> 42x total vs 1,512x, plus sibling cur_bf16 mat_act cache).
        // Guarded by free VRAM check -> 0 permanent VRAM, OOM-safe at 128K context!
        DeviceBuffer d_sweep_kb, d_sweep_vb, d_sweep_kva, d_sweep_cur_q8_mat;
        if (N > tile) {
            std::size_t max_kb_b = 0, max_vb_b = 0, max_kva_b = 0;
            for (const auto& lyr : layers) {
                if (!lyr.k_b.is_bf16) {
                    max_kb_b = std::max(max_kb_b, std::size_t(lyr.k_b.rows) * lyr.k_b.k * 2);
                }
                if (!lyr.v_b.is_bf16) {
                    max_vb_b = std::max(max_vb_b, std::size_t(lyr.v_b.rows) * lyr.v_b.k * 2);
                }
                if (!lyr.kv_a_mqa.is_bf16) {
                    max_kva_b = std::max(max_kva_b,
                                         std::size_t(lyr.kv_a_mqa.rows) * lyr.kv_a_mqa.k * 2);
                }
            }
            const std::size_t cur_mat_b =
                gguf::matrix_activation_bytes(gguf::matrix_padded_k(H), tile);
            const std::size_t hoist_need = round_up(max_kb_b, kAlign) + round_up(max_vb_b, kAlign) +
                                           round_up(max_kva_b, kAlign) +
                                           round_up(cur_mat_b, kAlign);
            if (hoist_need > 0 &&
                free_device_bytes("sweep hoist meminfo") >= hoist_need + (64ULL << 20)) {
                try {
                    if (max_kb_b > 0) { d_sweep_kb = DeviceBuffer(round_up(max_kb_b, kAlign)); }
                    if (max_vb_b > 0) { d_sweep_vb = DeviceBuffer(round_up(max_vb_b, kAlign)); }
                    if (max_kva_b > 0) { d_sweep_kva = DeviceBuffer(round_up(max_kva_b, kAlign)); }
                    if (cur_mat_b > 0) {
                        d_sweep_cur_q8_mat = DeviceBuffer(round_up(cur_mat_b, kAlign));
                    }
                } catch (...) {
                    d_sweep_kb         = {};
                    d_sweep_vb         = {};
                    d_sweep_kva        = {};
                    d_sweep_cur_q8_mat = {};
                }
            }
        }
        const auto hoist_layer_weights = [&](const PreparedLayer& pl,
                                             const __nv_bfloat16*& kb_pre,
                                             const __nv_bfloat16*& vb_pre,
                                             const __nv_bfloat16*& kva_pre) {
            kb_pre  = nullptr;
            vb_pre  = nullptr;
            kva_pre = nullptr;
            if (!pl.k_b.is_bf16 && d_sweep_kb.p != nullptr) {
                gguf::dequantize_rows(pl.k_b.ggml, pl.k_b.w.qdata, pl.k_b.row_bytes, pl.k_b.k,
                                      nullptr, pl.k_b.rows,
                                      static_cast<__nv_bfloat16*>(d_sweep_kb.p), pl.k_b.k, stream);
                kb_pre = static_cast<const __nv_bfloat16*>(d_sweep_kb.p);
            }
            if (!pl.v_b.is_bf16 && d_sweep_vb.p != nullptr) {
                gguf::dequantize_rows(pl.v_b.ggml, pl.v_b.w.qdata, pl.v_b.row_bytes, pl.v_b.k,
                                      nullptr, pl.v_b.rows,
                                      static_cast<__nv_bfloat16*>(d_sweep_vb.p), pl.v_b.k, stream);
                vb_pre = static_cast<const __nv_bfloat16*>(d_sweep_vb.p);
            }
            if (!pl.kv_a_mqa.is_bf16 && d_sweep_kva.p != nullptr) {
                const int pk = gguf::matrix_padded_k(pl.kv_a_mqa.k);
                const bool has_mat =
                    gguf::has_matrix_kernel(pl.kv_a_mqa.ggml) && pl.kv_a_mqa.rows % 128 == 0 &&
                    pk % 512 == 0 && (pk == pl.kv_a_mqa.k || pl.kv_a_mqa.k % 32 == 0);
                if (!has_mat) {
                    gguf::dequantize_rows(pl.kv_a_mqa.ggml, pl.kv_a_mqa.w.qdata,
                                          pl.kv_a_mqa.row_bytes, pl.kv_a_mqa.k, nullptr,
                                          pl.kv_a_mqa.rows,
                                          static_cast<__nv_bfloat16*>(d_sweep_kva.p), pl.kv_a_mqa.k,
                                          stream);
                    kva_pre = static_cast<const __nv_bfloat16*>(d_sweep_kva.p);
                }
            }
        };

        // Whole-layer early-kick pinned Engram staging (ported/adapted from KurrynDev13/Basalt-Ada
        // 5f7d23665 + 61aacb282, MIT): submits ALL N * n_cols rows for the upcoming Engram layer
        // into one pinned buffer during the preceding zero-NVMe compute pass (Dense L0 before L1,
        // and fused_AC of L10/L20/L30 before L11/L21/L31), enabling cross-tile deduplication and
        // 4-lane parallel io_uring with zero per-tile wait/memcpy/staged->synchronize().
        std::unique_ptr<PinnedHostBuffer> h_sweep_eng_raw;
        std::unique_ptr<PinnedHostBuffer> h_sweep_eng_valid;
        const bool sweep_has_engram =
            engram_reader != nullptr && !sweep_eng_ids.empty() && n_cols > 0 && N > 0;
        if (sweep_has_engram) {
            h_sweep_eng_raw = std::make_unique<PinnedHostBuffer>(
                std::size_t(N) * n_cols * engram_row_bytes);
            h_sweep_eng_valid = std::make_unique<PinnedHostBuffer>(std::size_t(N));
            std::memcpy(h_sweep_eng_valid->data(), sweep_eng_valid.data(), std::size_t(N));
        }
        struct SweepEngramGuard {
            qwen4_exp::NgramTableReader* reader = nullptr;
            bool inflight                       = false;
            int inflight_idx                    = -1;
            bool h2d_pending                    = false;
            cudaEvent_t h2d_done                = nullptr;
            ~SweepEngramGuard() {
                if (inflight && reader != nullptr) {
                    try { reader->wait(); } catch (...) {}
                    inflight = false;
                }
                if (h2d_pending && h2d_done != nullptr) {
                    (void)ninfer::wait_for_event(h2d_done);
                    h2d_pending = false;
                }
                if (h2d_done != nullptr) { (void)cudaEventDestroy(h2d_done); }
            }
        } eng_guard{engram_reader.get(), false, -1, false, nullptr};
        if (sweep_has_engram) {
            check_cuda(cudaEventCreateWithFlags(&eng_guard.h2d_done, cudaEventDisableTiming),
                       "sweep eng_h2d_done");
        }
        const auto kick_engram_layer = [&](int eidx) {
            if (!sweep_has_engram || eidx < 0) { return; }
            if (eng_guard.inflight) {
                engram_reader->wait();
                eng_guard.inflight = false;
            }
            if (eng_guard.h2d_pending) {
                check_cuda(ninfer::wait_for_event(eng_guard.h2d_done), "sweep eng h2d wait");
                eng_guard.h2d_pending = false;
            }
            clear_early_engram();
            const std::size_t rcnt = std::size_t(N) * n_cols;
            engram_reader->submit(
                std::span<const std::uint64_t>(sweep_eng_ids[std::size_t(eidx)].data(), rcnt),
                std::span<std::uint8_t>(static_cast<std::uint8_t*>(h_sweep_eng_raw->data()),
                                        rcnt * engram_row_bytes));
            eng_guard.inflight     = true;
            eng_guard.inflight_idx = eidx;
        };

        auto* h_ptr = static_cast<float*>(d_h.p);
        const auto* d_pos_all = static_cast<const std::int32_t*>(d_sweep_pos.p);
        const bool admit_host = (N <= 256);

        // Step 1: Fused Embeddings + Dense Layer 0 in ONE tile pass (zero extra h_H_all roundtrip!).
        // Overlap Layer 1's whole-layer Engram NVMe lookup with Dense L0's zero-NVMe compute!
        {
            const auto t0_clk = std::chrono::steady_clock::now();
            const bool has_dense0 = (cfg.num_hidden_layers > 0 && layers[0].is_dense);
            if (has_dense0 && cfg.num_hidden_layers > 1 && layers[1].engram_idx >= 0) {
                kick_engram_layer(layers[1].engram_idx);
            }
            const __nv_bfloat16 *kb_pre = nullptr, *vb_pre = nullptr, *kva_pre = nullptr;
            if (has_dense0) { hoist_layer_weights(layers[0], kb_pre, vb_pre, kva_pre); }
            for (int t0 = 0; t0 < N; t0 += tile) {
                const int tn = std::min(tile, N - t0);
                const auto tspan = tokens.subspan(std::size_t(t0), std::size_t(tn));
                staged->synchronize();
                if (use_mmap_embed) {
                    stage_embed_rows(tspan);
                    gguf::dequantize_rows(token_embedding.ggml, d_emb_raw.p,
                                          token_embedding.row_bytes, H, nullptr, tn, h_ptr,
                                          std::int64_t(S) * H, stream);
                } else {
                    auto* meta = static_cast<std::int32_t*>(h_meta->data());
                    std::memcpy(meta, tspan.data(), std::size_t(tn) * 4);
                    check_cuda(cudaMemcpyAsync(d_tokens.p, meta, std::size_t(tn) * 4,
                                               cudaMemcpyHostToDevice, stream),
                               "sweep tok H2D");
                    if (token_embedding.is_bf16) {
                        kernels::gather_bf16_to_f32(token_embedding.bf16,
                                                    static_cast<const std::int32_t*>(d_tokens.p),
                                                    tn, H, std::int64_t(S) * H, h_ptr, stream);
                    } else {
                        gguf::dequantize_rows(token_embedding.ggml, token_embedding.w.qdata,
                                              token_embedding.row_bytes, H,
                                              static_cast<const std::int32_t*>(d_tokens.p), tn,
                                              h_ptr, std::int64_t(S) * H, stream);
                    }
                }
                kernels::expand_streams(h_ptr, tn, S, H, stream);
                staged->record(stream);
                if (has_dense0) {
                    const auto& pl = layers[0];
                    run_layer_attention(pl, h_ptr, d_pos_all + t0, nullptr, tn, int(sequence),
                                        nullptr, true, t0 + tn == N, int(pos0) + t0, kb_pre,
                                        vb_pre, kva_pre, d_sweep_cur_q8_mat.p);
                    kernels::ihc_mix_split(
                        {h_ptr, pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), tn, S, H,
                         pl.hc_ffn.scale, pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps,
                         cfg.hc_magnitude, static_cast<float*>(d_pre.p),
                         static_cast<float*>(d_post.p)},
                        stream);
                    kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.ffn_norm, tn,
                                          S, H, cfg.rms_norm_eps,
                                          static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                          static_cast<float*>(d_norm_f32.p), stream);
                    const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
                    const void* mlp_act =
                        prepare_mat_act(pl.mlp_gate, cur_bf16, tn, d_mat_act.p);
                    project_f32_mat_cached(pl.mlp_gate, cur_bf16, tn,
                                           static_cast<float*>(d_mlp_gate.p), mlp_act,
                                           pl.mlp_gate.k, pl.mlp_gate.ggml);
                    project_f32_mat_cached(pl.mlp_up, cur_bf16, tn, static_cast<float*>(d_mlp_up.p),
                                           mlp_act, pl.mlp_gate.k, pl.mlp_gate.ggml);
                    kernels::swiglu(static_cast<const float*>(d_mlp_gate.p),
                                    static_cast<const float*>(d_mlp_up.p), tn,
                                    int(cfg.intermediate_size),
                                    static_cast<__nv_bfloat16*>(d_mlp_mid.p), stream);
                    project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_mlp_mid.p), tn,
                                static_cast<float*>(d_sub_out.p));
                    kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_sub_out.p),
                                                nullptr, pl.post_ffw_norm,
                                                static_cast<const float*>(d_post.p), tn, S, H,
                                                cfg.rms_norm_eps, stream);
                }
                tile_pipe.launch_store(t0, tn, h_ptr, stream);
            }
            tile_pipe.flush_stores();
            t_dense = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_clk).count();
        }

        // Helper: run Phase C (post-MoE routed_up + shared_mlp + moe_post_ihc_fused) for layer `prev_il` on d_h
        const auto run_phase_c_tile = [&](const PreparedLayer& prev_pl, int t0, int tn) {
            kernels::ihc_mix_split(
                {h_ptr, prev_pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), tn, S, H,
                 prev_pl.hc_ffn.scale, prev_pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps,
                 cfg.hc_magnitude, static_cast<float*>(d_pre.p),
                 static_cast<float*>(d_post.p)},
                stream);
            kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), prev_pl.ffn_norm, tn, S,
                                  H, cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                  static_cast<float*>(d_norm_f32.p), stream);
            const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
            kernels::moe_combine_replace(
                static_cast<float*>(d_moe_lat_f32.p), tn, lat, nullptr, nullptr, top_k,
                static_cast<const unsigned long long*>(d_sweep_fixed.p) + std::size_t(t0) * lat,
                stream, static_cast<__nv_bfloat16*>(d_moe_lat_bf16.p));
            project_f32(prev_pl.routed_up, static_cast<const __nv_bfloat16*>(d_moe_lat_bf16.p), tn,
                        static_cast<float*>(d_moe_up_f32.p));
            const void* sh_act = prepare_mat_act(prev_pl.shared_gate, cur_bf16, tn, d_mat_act.p);
            project_f32_mat_cached(prev_pl.shared_gate, cur_bf16, tn,
                                   static_cast<float*>(d_sh_wide_gate.p), sh_act,
                                   prev_pl.shared_gate.k, prev_pl.shared_gate.ggml);
            project_f32_mat_cached(prev_pl.shared_up, cur_bf16, tn,
                                   static_cast<float*>(d_sh_wide_up.p), sh_act,
                                   prev_pl.shared_gate.k, prev_pl.shared_gate.ggml);
            kernels::swiglu(static_cast<const float*>(d_sh_wide_gate.p),
                            static_cast<const float*>(d_sh_wide_up.p), tn,
                            int(cfg.shared_intermediate()),
                            static_cast<__nv_bfloat16*>(d_sh_wide_mid.p), stream);
            project_f32(prev_pl.shared_down, static_cast<const __nv_bfloat16*>(d_sh_wide_mid.p), tn,
                        static_cast<float*>(d_shared_f32.p));
            kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_moe_up_f32.p),
                                        static_cast<const float*>(d_shared_f32.p),
                                        prev_pl.post_ffw_norm,
                                        static_cast<const float*>(d_post.p), tn, S, H,
                                        cfg.rms_norm_eps, stream);
        };

        // Step 2: MoE layers with FUSED Phase C(il-1) + Phase A(il) (2x less h_H_all traffic!)
        // and compacted dense Phase B (each uncached expert loaded ONCE, M ~ 60-110 tokens/expert).
        bool prev_was_moe = false;
        std::uint32_t prev_moe_il = 0;
        const std::uint32_t start_il = (cfg.num_hidden_layers > 0 && layers[0].is_dense) ? 1U : 0U;

        for (std::uint32_t il = start_il; il < cfg.num_hidden_layers; ++il) {
            const auto& pl = layers[il];
            const bool is_last_layer = (il + 1 == cfg.num_hidden_layers);
            const bool need_guard = !pl.is_dense &&
                                    (gguf::vector_activation_f16_sums(pl.exp_gu_ggml) ||
                                     gguf::matrix_activation_f16_sums(pl.exp_gu_ggml));
            const int b_tok_off = is_last_layer ? (N - int(logit_rows)) / tile * tile : 0;
            bool ids_async_copied = false;

            // Fused Phase C(prev_moe_il) + Phase A(il) over tiles
            {
                const auto tac0 = std::chrono::steady_clock::now();
                const bool has_eng = pl.engram_idx >= 0 && sweep_has_engram;
                if (has_eng) {
                    if (!eng_guard.inflight || eng_guard.inflight_idx != pl.engram_idx) {
                        kick_engram_layer(pl.engram_idx);
                    }
                    engram_reader->wait();
                    eng_guard.inflight = false;
                } else if (sweep_has_engram && (il + 1 < cfg.num_hidden_layers) &&
                           layers[il + 1].engram_idx >= 0) {
                    // Kick next layer's whole-layer Engram lookup right before this layer's
                    // zero-NVMe fused_AC pass (overlaps 100% with GPU compute, zero contention
                    // with Phase B NVMe expert reads!).
                    kick_engram_layer(layers[il + 1].engram_idx);
                }

                const __nv_bfloat16 *kb_pre = nullptr, *vb_pre = nullptr, *kva_pre = nullptr;
                hoist_layer_weights(pl, kb_pre, vb_pre, kva_pre);
                tile_pipe.begin_read_pass(0, N);

                for (int t0 = 0; t0 < N; t0 += tile) {
                    const int tn = std::min(tile, N - t0);
                    tile_pipe.acquire_load(t0, tn, N, h_ptr, stream);
                    if (prev_was_moe) {
                        run_phase_c_tile(layers[prev_moe_il], t0, tn);
                    }
                    if (has_eng) {
                        const std::size_t rcnt   = std::size_t(tn) * n_cols;
                        const std::size_t rbytes = rcnt * engram_row_bytes;
                        const auto* raw_src =
                            static_cast<const std::uint8_t*>(h_sweep_eng_raw->data()) +
                            std::size_t(t0) * n_cols * engram_row_bytes;
                        const auto* val_src =
                            static_cast<const std::uint8_t*>(h_sweep_eng_valid->data()) + t0;
                        check_cuda(cudaMemcpyAsync(d_engram_raw.p, raw_src, rbytes,
                                                   cudaMemcpyHostToDevice, stream),
                                   "sweep engram raw H2D");
                        check_cuda(cudaMemcpyAsync(d_engram_valid.p, val_src, std::size_t(tn),
                                                   cudaMemcpyHostToDevice, stream),
                                   "sweep engram valid H2D");
                        kernels::engram_decode_norm(
                            options.engram_format, static_cast<const std::uint8_t*>(d_engram_raw.p),
                            int(engram_row_bytes), tn, int(n_cols), int(cfg.engram.head_dim),
                            pl.eng_lookup_norm, static_cast<const std::uint8_t*>(d_engram_valid.p),
                            static_cast<__nv_bfloat16*>(d_eng_rows.p), stream);
                        project_f32(pl.eng_kv, static_cast<const __nv_bfloat16*>(d_eng_rows.p), tn,
                                    static_cast<float*>(d_eng_kv.p));
                        kernels::engram_apply(
                            {h_ptr, static_cast<const float*>(d_eng_kv.p), pl.eng_kv_b, pl.eng_gate,
                             pl.eng_pre_gamma, pl.eng_hc_scale,
                             static_cast<const std::uint8_t*>(d_engram_valid.p), tn, S, H},
                            stream);
                    }
                    run_layer_attention(pl, h_ptr, d_pos_all + t0, nullptr, tn, int(sequence),
                                        nullptr, true, t0 + tn == N, int(pos0) + t0, kb_pre,
                                        vb_pre, kva_pre, d_sweep_cur_q8_mat.p);
                    if (is_last_layer && logit_rows == 0) {
                        // KV-only final layer: no FFN or logits needed.
                        continue;
                    }
                    if (!pl.is_dense && (!is_last_layer || (t0 + tn > N - int(logit_rows)))) {
                        tile_pipe.launch_store(t0, tn, h_ptr, stream);
                    }
                    if (pl.is_dense) {
                        kernels::ihc_mix_split(
                            {h_ptr, pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), tn, S, H,
                             pl.hc_ffn.scale, pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps,
                             cfg.hc_magnitude, static_cast<float*>(d_pre.p),
                             static_cast<float*>(d_post.p)},
                            stream);
                        kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.ffn_norm,
                                              tn, S, H, cfg.rms_norm_eps,
                                              static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                              static_cast<float*>(d_norm_f32.p), stream);
                        const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
                        const void* mlp_act =
                            prepare_mat_act(pl.mlp_gate, cur_bf16, tn, d_mat_act.p);
                        project_f32_mat_cached(pl.mlp_gate, cur_bf16, tn,
                                               static_cast<float*>(d_mlp_gate.p), mlp_act,
                                               pl.mlp_gate.k, pl.mlp_gate.ggml);
                        project_f32_mat_cached(pl.mlp_up, cur_bf16, tn,
                                               static_cast<float*>(d_mlp_up.p), mlp_act,
                                               pl.mlp_gate.k, pl.mlp_gate.ggml);
                        kernels::swiglu(static_cast<const float*>(d_mlp_gate.p),
                                        static_cast<const float*>(d_mlp_up.p), tn,
                                        int(cfg.intermediate_size),
                                        static_cast<__nv_bfloat16*>(d_mlp_mid.p), stream);
                        project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_mlp_mid.p), tn,
                                    static_cast<float*>(d_sub_out.p));
                        kernels::moe_post_ihc_fused(h_ptr, static_cast<const float*>(d_sub_out.p),
                                                    nullptr, pl.post_ffw_norm,
                                                    static_cast<const float*>(d_post.p), tn, S, H,
                                                    cfg.rms_norm_eps, stream);
                        if (!is_last_layer || (t0 + tn > N - int(logit_rows))) {
                            tile_pipe.launch_store(t0, tn, h_ptr, stream);
                        }
                    } else if (!is_last_layer || (t0 + tn > N - int(logit_rows))) {
                        kernels::ihc_mix_split(
                            {h_ptr, pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), tn, S, H,
                             pl.hc_ffn.scale, pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps,
                             cfg.hc_magnitude, static_cast<float*>(d_pre.p),
                             static_cast<float*>(d_post.p)},
                            stream);
                        kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.ffn_norm,
                                              tn, S, H, cfg.rms_norm_eps,
                                              static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                              static_cast<float*>(d_norm_f32.p), stream);
                        const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
                        const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);
                        project_router(pl, cur_bf16, cur_f32, tn,
                                       static_cast<float*>(d_router_lg.p), stream);
                        ExpertRouteBias held_bias{};
                        if (options.expert_route_bias != 0.0F && options.expert_route_bias_prompts) {
                            held_bias = delivery->route_bias(std::size_t(pl.moe_idx),
                                                             options.expert_route_bias);
                        }
                        kernels::route_sigmoid_bias(
                            static_cast<const float*>(d_router_lg.p), pl.router_bias, tn,
                            int(cfg.num_experts), top_k, cfg.routed_scaling_factor,
                            static_cast<std::int32_t*>(d_sweep_ids.p) + std::size_t(t0) * top_k,
                            static_cast<float*>(d_sweep_wt.p) + std::size_t(t0) * top_k, stream,
                            held_bias);
                        if (tile_pipe.is_async() && (t0 + tn > b_tok_off)) {
                            check_cuda(cudaEventRecord(ids_ev_guard.tile_ready, stream),
                                       "ids tile ready");
                            check_cuda(cudaStreamWaitEvent(tile_pipe.xfer_stream(),
                                                           ids_ev_guard.tile_ready, 0),
                                       "xfer wait ids");
                            check_cuda(
                                cudaMemcpyAsync(
                                    static_cast<std::int32_t*>(h_sweep_ids_pin.data()) +
                                        std::size_t(t0) * top_k,
                                    static_cast<const std::int32_t*>(d_sweep_ids.p) +
                                        std::size_t(t0) * top_k,
                                    std::size_t(tn) * std::size_t(top_k) * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost, tile_pipe.xfer_stream()),
                                "sweep ids async D2H");
                            ids_async_copied = true;
                        }
                        project_f32(pl.routed_down, cur_bf16, tn,
                                    static_cast<float*>(d_routed_in.p));
                        auto* dst_x = static_cast<__nv_bfloat16*>(d_sweep_x.p) + std::size_t(t0) * lat;
                        if (need_guard) {
                            kernels::f32_to_bf16_guard(static_cast<const float*>(d_routed_in.p),
                                                       dst_x, lat, tn,
                                                       static_cast<float*>(d_sweep_guard.p) + t0,
                                                       stream);
                        } else {
                            kernels::f32_to_bf16(static_cast<const float*>(d_routed_in.p), dst_x,
                                                 std::int64_t(tn) * lat, stream);
                        }
                    }
                }
                if (has_eng) {
                    check_cuda(cudaEventRecord(eng_guard.h2d_done, stream), "record eng_h2d_done");
                    eng_guard.h2d_pending = true;
                }
                if (ids_async_copied) {
                    check_cuda(cudaEventRecord(ids_ev_guard.d2h_done, tile_pipe.xfer_stream()),
                               "record ids_d2h_done");
                }
                tile_pipe.flush_loads();
                t_fused_ac += std::chrono::duration<double>(std::chrono::steady_clock::now() - tac0).count();
            }

            if (pl.is_dense) {
                tile_pipe.flush_stores();
                prev_was_moe = false;
                continue;
            }
            if (is_last_layer && logit_rows == 0) {
                tile_pipe.flush_stores();
                prev_was_moe = false;
                break;
            }

            // Keep full output tiles. Phase C must project at the same width as forward_chunk
            // even if only one row of the tile will be consumed by the head.
            const int b_tok_cnt = N - b_tok_off;
            check_cuda(cudaMemsetAsync(
                           static_cast<unsigned long long*>(d_sweep_fixed.p) +
                               std::size_t(b_tok_off) * lat,
                           0, std::size_t(b_tok_cnt) * std::size_t(lat) * 8, stream),
                       "sweep zero fixed");
            run_experts_compacted(
                pl, static_cast<const std::int32_t*>(d_sweep_ids.p),
                static_cast<const float*>(d_sweep_wt.p),
                static_cast<const __nv_bfloat16*>(d_sweep_x.p),
                need_guard ? static_cast<const float*>(d_sweep_guard.p) : nullptr,
                static_cast<unsigned long long*>(d_sweep_fixed.p), b_tok_cnt, b_tok_off, admit_host,
                phase, d_layer_pairs, h_layer_pairs, d_comp_ids, d_comp_wt, d_comp_x, d_comp_guard,
                d_comp_tok, prof ? &t_b_io : nullptr, prof ? &t_b_gpu : nullptr, &h_sweep_ids_pin,
                ids_async_copied, ids_ev_guard.d2h_done, &sweep_exp_bucket, &sweep_bcount,
                &sweep_boff, &sweep_bcur);
            // Final 2 tiles' D2H overlapped with Phase B; complete host memcpy before next layer.
            tile_pipe.flush_stores();
            prev_was_moe = true;
            prev_moe_il  = il;
        }

        // Step 3: Final layer Phase C (ONLY the last `logit_rows` tokens!) + output head!
        {
            const auto th0 = std::chrono::steady_clock::now();
            const int head_t0 = (N - int(logit_rows)) / tile * tile;
            if (logit_rows > 0) { tile_pipe.begin_read_pass(head_t0, N); }
            for (int t0 = head_t0; logit_rows && t0 < N; t0 += tile) {
                const int tn = std::min(tile, N - t0);
                const auto piece = hy4_span::piece_of(t0, tn, N, {logit_rows, logit_dst_row});
                const int lr = int(piece.rows);
                tile_pipe.acquire_load(t0, tn, N, h_ptr, stream);
                if (prev_was_moe) { run_phase_c_tile(layers[prev_moe_il], t0, tn); }
                const float* h_tail = h_ptr + std::int64_t(tn - lr) * S * H;
                float* head_f32 = (dfly21 && lr <= kMaxDecodeGraphT)
                                      ? static_cast<float*>(d_dfly_h_cand.p)
                                      : nullptr;
                kernels::ihc_head_norm(h_tail, hc_head_fn, hc_head_scale, hc_head_base, final_norm,
                                       static_cast<float*>(d_hc_scratch.p), lr, S, H,
                                       cfg.rms_norm_eps, cfg.hc_eps,
                                       static_cast<__nv_bfloat16*>(d_head_in.p), head_f32, stream);
                project_bf16(output_head, static_cast<const __nv_bfloat16*>(d_head_in.p), lr,
                             static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                                 std::int64_t(piece.dst) * cfg.vocab_size);
            }
            tile_pipe.flush_loads();
            sweep_scope.finish();
            check_cuda(ninfer::wait_for_stream(stream), "sweep end sync");
            t_head = std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
        }

        if (prof) {
            const double tot = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_all0).count();
            std::fprintf(stderr,
                         "hy4_flash prefill_sweep(N=%d, tile=%d): total=%.2fs (%.1f tok/s) "
                         "[dense0=%.2fs fused_AC=%.2fs B_io=%.2fs B_gpu_tail=%.2fs head=%.2fs]\n",
                         N, tile, tot, double(N) / std::max(1e-6, tot),
                         t_dense, t_fused_ac, t_b_io, t_b_gpu, t_head);
        }
        (void)t_emb;

        positions[sequence]     = pos0 + std::uint32_t(N);
        rewind_floors[sequence] = positions[sequence];
        if (dfly21) {
            if (logit_rows > 0 && int(logit_rows) <= kMaxDecodeGraphT) {
                check_cuda(cudaMemcpyAsync(
                               static_cast<float*>(d_dfly_seq_h.p) + std::size_t(sequence) * H,
                               static_cast<const float*>(d_dfly_h_cand.p) +
                                   std::size_t(logit_rows - 1) * H,
                               std::size_t(H) * 4, cudaMemcpyDeviceToDevice, stream),
                           "dfly sweep h_prev");
                dfly_state_pos[sequence] = positions[sequence];
            } else {
                dfly_state_pos[sequence] = UINT32_MAX;
            }
        }
    }

    // A prompt call of `tokens` (at most sweep_max_tokens) whose last `logit_rows` tokens keep their
    // logits in rows [logit_dst_row, logit_dst_row + logit_rows). A call the layer-major sweep
    // takes is cut into pieces by core/prompt_span_budget.h's SpanRunner, which reads the memory
    // the device really has before every piece, asks the elastic expert cache for the shortfall at
    // most once a piece, and falls back to the chunk path when it cannot be had. Tokens run once, in
    // order, as pieces of whole chunks (the last piece is what is left); each piece writes the logit
    // rows that fall inside it.
    void forward_wide(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, int logit_dst_row, Phase phase) {
        device.activate_rank(0);
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Hy4-Flash prefill_sweep: context exceeded");
        }
        // Declared before everything it protects, so it runs last: an exception that leaves any
        // part of the call gives the cache back what it lent.
        SpanScope scope(*this);
        WideScratchGuard wsg(*this, true);
        // The head buffers grow once, here, for the whole call: a piece that grew them would drop
        // the rows an earlier piece wrote. KV is backed for the whole call before the first plan
        // reads free memory, so the plan never counts memory the KV is about to take.
        if (logit_rows > 0) { ensure_logits_cap(logit_dst_row + int(logit_rows)); }
        try {
            ensure_kv_backed(sequence, pos0 + std::uint32_t(tokens.size()));
        } catch (...) {
            // KV growth shrinks the cache on this call's behalf before it can refuse; a refusal
            // leaves that memory free, so mark the call as a lender and let SpanScope regrow it.
            span_lent = true;
            throw;
        }

        struct Env {
            Impl& impl;
            std::uint32_t sequence;
            std::span<const std::int32_t> tokens;
            Phase phase;
            std::uint64_t free_bytes() { return impl.free_device_bytes("sweep meminfo"); }
            // What shrink_cache() may give: the compressed tier (dropped whole first) and the
            // cache's unlocked slots (trimmed in whole granules, the least routed first). Primed
            // slots locked against eviction (--lock-cache) are not lent. shrink_cache drains the
            // delivery's streams before it unmaps, so no kernel reads what it takes.
            std::uint64_t lendable_bytes() {
                if (!impl.delivery || !impl.growing_kv) { return 0; }
                const auto memory = impl.delivery->memory();
                const std::uint64_t held = memory.cache_bytes + memory.compressed_bytes;
                return held > memory.locked_bytes ? held - memory.locked_bytes : 0;
            }
            std::uint64_t reclaim(std::uint64_t bytes) { return impl.lend_from_cache(bytes); }
            void sweep(std::size_t off, std::size_t n, std::uint32_t rows, int dst) {
                // A narrow trailing tile uses vector activations in execute_body. Keep its
                // exact dispatch instead of folding it into the matrix compaction pass.
                const auto tail = n % impl.options.prefill_chunk;
                if (tail && tail <= kMaxDecodeGraphT) {
                    const auto first = hy4_span::piece_of(0, n - tail, n, {rows, dst});
                    const auto last = hy4_span::piece_of(n - tail, tail, n, {rows, dst});
                    if (first.size) {
                        impl.prefill_sweep(sequence, tokens.subspan(off, first.size),
                                           first.rows, first.dst, phase);
                    }
                    chunk(off + last.off, last.size, last.rows, last.dst);
                    return;
                }
                impl.prefill_sweep(sequence, tokens.subspan(off, n), rows, dst, phase);
            }
            void chunk(std::size_t off, std::size_t n, std::uint32_t rows, int dst) {
                impl.forward_chunk(sequence, tokens.subspan(off, n), rows, dst, phase);
            }
        } env{*this, sequence, tokens, phase};
        const hy4_span::SweepShape shape{.latent    = std::size_t(cfg.expert_latent_size),
                                         .top_k     = std::size_t(cfg.top_k_experts),
                                         .batch_cap = std::size_t(max_t) * cfg.top_k_experts,
                                         .granule   = alloc_granule};
        hy4_span::SpanRunner<Env> runner(shape, options.prefill_chunk, sweep_min_tokens,
                                         delivery_keep_free, tokens.size(),
                                         {.rows = logit_rows, .dst = logit_dst_row}, env);
        runner.run();
        // A call of more rows than a decode step takes leaves no drafter state, however it was cut.
        if (dfly21 && logit_rows > std::uint32_t(kMaxDecodeGraphT)) {
            dfly_state_pos[sequence] = UINT32_MAX;
        }
        // Success paths report their own give-back failures; the destructors only cover throws.
        wsg.release();
        if (span_lent) { give_back_cache(); }
    }

    void forward_into(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, int logit_dst_row,
                      Phase phase = Phase::Prefill) {
        if (tokens.empty()) { return; }
        drain_spec_dfly();
        const std::uint32_t max_step =
            sweep_max_tokens > 0 ? sweep_max_tokens : options.prefill_chunk;
        if (tokens.size() > max_step || logit_rows > Executor::kMaxLogitRows ||
            logit_rows > tokens.size()) {
            throw std::invalid_argument("Hy4-Flash forward: invalid token or logit_rows count");
        }
        if (delivery && delivery->mini_bank_slots() > 0 && tokens.size() >= sweep_min_tokens) {
            forward_wide(sequence, tokens, logit_rows, logit_dst_row, phase);
            return;
        }
        forward_chunk(sequence, tokens, logit_rows, logit_dst_row, phase);
    }

    // The ordinary path: one call of at most prefill_chunk tokens through execute_body.
    void forward_chunk(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, int logit_dst_row, Phase phase) {
        if (tokens.empty()) { return; }
        WideScratchGuard wsg(*this, int(tokens.size()) > kMaxDecodeGraphT);
        device.activate_rank(0);
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Hy4-Flash forward exceeds max_context");
        }
        ensure_kv_backed(sequence, pos0 + std::uint32_t(tokens.size()));
        clear_early_engram();
        const int T = int(tokens.size());
        if (logit_rows > 0) { ensure_logits_cap(int(logit_dst_row) + int(logit_rows)); }
        staged->synchronize();
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + max_t;
        std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
        for (int i = 0; i < T; ++i) { h_pos[i] = int(pos0) + i; }
        check_cuda(cudaMemcpyAsync(d_tokens.p, h_tok, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "forward tokens");
        check_cuda(cudaMemcpyAsync(d_positions.p, h_pos, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "forward pos");
        stage_embed_rows(tokens);
        std::uint32_t seq_arr[1] = {sequence};
        prepare_engram(seq_arr, tokens, true, /*async_submit=*/true);
        execute_body(T, int(sequence), false, int(logit_rows), nullptr, true, logit_dst_row,
                     int(pos0), phase);
        staged->record(stream);
        positions[sequence]     = pos0 + std::uint32_t(T);
        rewind_floors[sequence] = positions[sequence];
        if (dfly21) {
            if (logit_rows > 0 && int(logit_rows) <= kMaxDecodeGraphT) {
                const std::size_t H = cfg.hidden_size;
                check_cuda(cudaMemcpyAsync(
                               static_cast<float*>(d_dfly_seq_h.p) + std::size_t(sequence) * H,
                               static_cast<const float*>(d_dfly_h_cand.p) +
                                   std::size_t(logit_rows - 1) * H,
                               H * 4, cudaMemcpyDeviceToDevice, stream),
                           "dfly prefill h_prev");
                dfly_state_pos[sequence] = positions[sequence];
            } else {
                dfly_state_pos[sequence] = UINT32_MAX;
            }
        }
    }

    void capture_dfly_seq_row(std::uint32_t seq, int row) {
        if (!dfly21) { return; }
        const std::size_t H = cfg.hidden_size;
        check_cuda(cudaMemcpyAsync(
                       static_cast<float*>(d_dfly_seq_h.p) + std::size_t(seq) * H,
                       static_cast<const float*>(d_dfly_h_cand.p) + std::size_t(row) * H, H * 4,
                       cudaMemcpyDeviceToDevice, stream),
                   "dfly capture h_prev");
        const std::size_t nl = d_dfly_vis_pos.size();
        for (std::size_t dl = 0; dl < nl; ++dl) {
            check_cuda(cudaMemcpyAsync(
                           static_cast<std::int32_t*>(d_dfly_seq_vis_pos[dl].p) +
                               std::size_t(seq) * cfg.index_topk,
                           static_cast<const std::int32_t*>(d_dfly_vis_pos[dl].p) +
                               std::size_t(row) * cfg.index_topk,
                           std::size_t(cfg.index_topk) * 4, cudaMemcpyDeviceToDevice, stream),
                       "dfly capture vis_pos");
            check_cuda(cudaMemcpyAsync(
                           static_cast<std::int32_t*>(d_dfly_seq_vis_count[dl].p) + seq,
                           static_cast<const std::int32_t*>(d_dfly_vis_count[dl].p) + row, 4,
                           cudaMemcpyDeviceToDevice, stream),
                       "dfly capture vis_count");
        }
        dfly_state_pos[seq] = positions[seq];
    }

    // The blocks an image at `position` starts with: none where a block would end inside a pool.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks && kImageBlockTokens % cfg.index_kpool == 0
                   ? whole_image_blocks(position)
                   : 0;
    }

    // The sparse layers' latent and pool rows of `tokens` positions.
    [[nodiscard]] std::uint64_t sparse_row_bytes(std::uint32_t tokens) const {
        return std::uint64_t(sparse_caches.size()) *
               (std::uint64_t(tokens) * lat_dim * sizeof(__half) +
                std::uint64_t(tokens / cfg.index_kpool) * cfg.index_dim * sizeof(__half));
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, the windowed layers' rings, then each sparse layer's rows past the blocks below
    // `position` and its tails (rings and tails from its checkpoint with `checkpoint`).
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool checkpoint, std::size_t first_page = 0) {
        std::size_t at  = 0;
        const auto copy = [&](const auto& buffer, std::size_t offset, std::size_t bytes) {
            auto* state = static_cast<std::byte*>(buffer.p) + offset;
            while (bytes > 0) {
                const std::size_t piece = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host         = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else {
                    copy_image_run(state, host, piece, save, stream);
                }
                state += piece;
                at += piece;
                bytes -= piece;
            }
        };
        const std::size_t row_b  = lat_dim * sizeof(__half);
        const std::size_t pool_b = cfg.index_dim * sizeof(__half);
        // Sparse layer i's latent and pool rows of positions [begin, end).
        const auto rows = [&](std::size_t i, std::size_t begin, std::size_t end) {
            copy(sparse_caches[i], (sequence * std::size_t(options.max_context) + begin) * row_b,
                 (end - begin) * row_b);
            const std::size_t first = begin / cfg.index_kpool;
            copy(pool_caches[i], (sequence * std::size_t(max_pools) + first) * pool_b,
                 (end / cfg.index_kpool - first) * pool_b);
        };
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                rows(i, begin, begin + kImageBlockTokens);
            }
        }
        const auto copy_host = [&](std::vector<std::byte>& buf, std::size_t offset, std::size_t bytes) {
            std::byte* state = buf.data() + offset;
            while (bytes > 0) {
                const std::size_t piece = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host         = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes >= first_page) {
                    if (save) { std::memcpy(host, state, piece); }
                    else { std::memcpy(state, host, piece); }
                }
                state += piece;
                at += piece;
                bytes -= piece;
            }
        };
        const std::size_t swa_b  = std::size_t(swa_ring) * row_b;
        const std::size_t tail_b = std::size_t(tail_ring) * cfg.index_dim * 4;
        if (checkpoint) {
            check_cuda(ninfer::wait_for_stream(stream), "copy_image host checkpoint sync");
            for (auto& ring : swa_checkpoints) { copy_host(ring, sequence * swa_b, swa_b); }
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                rows(i, whole, position);
                copy_host(cp_tail_iv[i], sequence * tail_b, tail_b);
                copy_host(cp_tail_ig[i], sequence * tail_b, tail_b);
            }
        } else {
            for (const auto& ring : swa_caches) { copy(ring, sequence * swa_b, swa_b); }
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                rows(i, whole, position);
                copy(tail_iv[i], sequence * tail_b, tail_b);
                copy(tail_ig[i], sequence * tail_b, tail_b);
            }
        }
    }

    // Check (and for hot T<=8, reclaim from unlocked cache) VRAM headroom before lazy capture.
    // T2 ready-first graphs cost ~29 MiB each; non-T2 graphs cost ~6-8 MiB each, so right-sizing
    // the non-T2 guard saves +20..30 GPU expert slots and unblocks T=12/16 verify graph capture.
    bool ensure_lazy_graph_room(int T) {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { return false; }
        bool t2_on = false;
#ifdef NINFER_HY41_T2_READY_FIRST
        if (auto* ctrl = ::ninfer::hy41_t2::current_controller();
            ctrl != nullptr && (ctrl->active() || ctrl->deferred_binding())) {
            t2_on = true;
        }
#endif
        if (T > 8) {
            return free_b >= (t2_on ? (192ULL << 20) : (112ULL << 20));
        }
        const std::size_t guard =
            t2_on ? std::max<std::size_t>(std::size_t(delivery_keep_free), 144ULL << 20)
                  : std::min<std::size_t>(std::size_t(delivery_keep_free), 128ULL << 20);
        const std::size_t margin = t2_on ? (36ULL << 20) : (12ULL << 20);
        if (free_b < guard && delivery && growing_kv) {
            const std::size_t need = (guard + margin) - free_b;
            (void)delivery->shrink_cache(need);
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { return false; }
        }
        return free_b >= (t2_on ? (96ULL << 20) : (80ULL << 20));
    }

    // Opt-in pre-capture (NINFER_HY4_PRECAPTURE=1) for decode T=1 and bucketed verify graphs.
    // Enforces free_b >= delivery_keep_free before every capture and after completion so
    // cuBLAS / mini-bank allocations never OOM.
    void precapture_graphs() {
        const char* no_pre = std::getenv("NINFER_NO_PRECAPTURE");
        const char* pre_ev = std::getenv("NINFER_HY4_PRECAPTURE");
        const bool want_pre = (pre_ev && pre_ev[0] == '1');
        if (!want_pre || !options.cuda_graphs || std::getenv("NINFER_NO_GRAPH") ||
            model.expert_parallel() || (no_pre && no_pre[0] && no_pre[0] != '0')) {
            return;
        }
        device.activate_rank(0);
        const int max_w = std::min(max_t, kMaxDecodeGraphT);
        if (max_w < 1) { return; }
        std::vector<std::pair<int, Executor::Phase>> targets;
        targets.emplace_back(1, Executor::Phase::Decode);
        if (!std::getenv("NINFER_NO_VERIFY_GRAPH")) {
            if (dfly21 != nullptr || options.draft_tokens >= 2) {
                const int vmax = (dfly21 != nullptr || options.draft_tokens >= 8)
                                     ? max_w
                                     : std::min(max_w, int(options.draft_tokens) + 1);
                constexpr int kBuckets[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
                for (int w : kBuckets) {
                    if (w <= vmax) { targets.emplace_back(w, Executor::Phase::Speculative); }
                }
            } else if (options.draft_tokens == 1) {
                targets.emplace_back(1, Executor::Phase::Speculative);
            }
        }
        if (targets.empty()) { return; }
        ensure_logits_cap(max_w);
        const std::uint64_t shrink_b =
            std::min<std::uint64_t>(std::uint64_t(targets.size()) * (34ULL << 20), 400ULL << 20);
        if (delivery && growing_kv) { (void)delivery->shrink_cache(shrink_b); }
        const std::size_t keep_b = std::size_t(delivery_keep_free);
        std::size_t captured     = 0;
        for (const auto& [w, ph] : targets) {
            const auto key = make_executor_graph_key(w, ph);
            if (decode_graphs.find(key) != decode_graphs.end() || graph_oom_t[key]) { continue; }
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
                free_b < keep_b + (48ULL << 20)) {
                break;
            }
            try {
                DecodeGraphDefinition def;
                def.capture(stream, [&]() {
                    execute_body(w, 0, true, w, nullptr, false, 0, -1, ph);
                });
                auto& entry = decode_graphs[key];
                entry.exec.instantiate(def);
                ++captured;
            } catch (const std::exception& e) {
                decode_graphs.erase(key);
                graph_oom_t[key] = true;
                (void)cudaGetLastError();
                std::fprintf(stderr, "Hy4 precapture T=%d phase=%d skipped (%s)\n", w, int(ph),
                             e.what());
                break;
            }
        }
        if (delivery && growing_kv) {
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                if (free_b < keep_b) {
                    (void)delivery->shrink_cache(keep_b - free_b);
                } else {
                    (void)delivery->grow_cache();
                }
            }
        }
        if (captured > 0) {
            std::fprintf(stderr, "Hy4 precaptured %zu graphs (kMaxDecodeGraphT=%d)\n", captured,
                         kMaxDecodeGraphT);
        }
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, std::move(options))) {}

Executor::~Executor() {
    if (impl_->h_slots) {
        std::fprintf(stderr, "Hy4 Engram VRAM hits=%llu misses=%llu\n",
            (unsigned long long)impl_->cache_hits, (unsigned long long)impl_->cache_misses);
    }
}

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    ExecutorMemory m;
    m.kv_bytes              = impl_->kv_bytes_total;
    m.workspace_bytes       = impl_->workspace_bytes_total;
    m.engram_resident_bytes = impl_->engram_reader ? impl_->engram_reader->resident_bytes() : 0;
    if (impl_->delivery) { m.experts = impl_->delivery->memory(); }
    return m;
}

void Executor::reset(std::uint32_t sequence) {
    impl_->drain_spec_dfly();
    impl_->join_pre_verify_la();
    impl_->clear_early_engram();
    impl_->positions.at(sequence)     = 0;
    impl_->rewind_floors.at(sequence) = 0;
    impl_->image_floors.lower(sequence, 0);
    impl_->histories.at(sequence)     = {};
    impl_->compressed_ledger.at(sequence).clear();
    if (impl_->dfly21) { impl_->dfly_state_pos.at(sequence) = UINT32_MAX; }
    if (impl_->rest_logits.p) {
        check_cuda(ninfer::wait_for_stream(impl_->stream), "return prompt logits");
        impl_->decode_graphs.clear();
        impl_->d_head_in = std::move(impl_->rest_head);
        impl_->d_logits_bf16 = std::move(impl_->rest_logits);
        impl_->logit_rows_cap = kMaxDecodeGraphT;
        if (impl_->growing_kv && impl_->delivery) { impl_->give_back_cache(); }
    }
    impl_->release_kv(sequence);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::precapture_graphs() { impl_->precapture_graphs(); }

void Executor::warm_up() {
    bool t2_will_drain = false;
#ifdef NINFER_HY41_T2_READY_FIRST
    {
        const char* e = std::getenv("NINFER_T2_READY_FIRST");
        const bool enable_t2_rf =
            !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                    std::strcmp(e, "off") == 0));
        t2_will_drain = enable_t2_rf && impl_->device.size() == 1 &&
                        impl_->model.expert_residency() == ExpertResidency::Disk &&
                        impl_->cfg.num_experts == 512 && impl_->cfg.top_k_experts == 16 &&
                        !impl_->options.expert_fxs &&
                        impl_->options.expert_dma_share == 1.0F &&
                        ::ninfer::hy41_t2::current_controller() == nullptr;
    }
#endif
    if (!t2_will_drain) { impl_->precapture_graphs(); }
    if (impl_->delivery) {
        impl_->delivery->prime(impl_->options.expert_profile ? &(*impl_->options.expert_profile)
                                                             : nullptr);
    }
}

void Executor::drain_decode_graphs() noexcept {
    try { impl_->drain_spec_dfly(); } catch (...) {}
    if (impl_->pre_verify_la_pending && impl_->la_stream != nullptr) {
        (void)cudaStreamSynchronize(impl_->la_stream);
        impl_->pre_verify_la_pending = false;
    }
    const auto status = cudaStreamSynchronize(impl_->stream);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Hy4 graph drain: %s\n", cudaGetErrorString(status));
    }
    impl_->decode_graphs.clear();
    impl_->graph_oom_t.clear();
}

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
#ifdef NINFER_HY41_T2_READY_FIRST
    // T2 wave failure/abort latch (one-shot, consumed on throw) so aborted/failed ready-first
    // rounds never commit sampled tokens on any engine path that calls check_experts().
    if (::ninfer::hy41_t2::consume_controller_error_token() != 0) {
        throw std::runtime_error(
            "Hy4-Flash ready-first: wave failure or cancellation before output commit");
    }
#endif
}

ExpertDeliveryTransportStats Executor::transport_stats() const {
    return impl_->delivery ? impl_->delivery->transport_stats() : ExpertDeliveryTransportStats{};
}

ExpertDeliveryStats Executor::expert_stats() const {
    return impl_->delivery ? impl_->delivery->stats() : ExpertDeliveryStats{};
}

ExpertRouteCounts Executor::expert_totals() const {
    if (impl_->delivery) { return impl_->delivery->totals(); }
    return {};
}

std::optional<NgramTableStats> Executor::engram_stats() const {
    if (!impl_->engram_reader) { return std::nullopt; }
    return impl_->engram_reader->counters();
}

std::string Executor::engram_description() const {
    if (!impl_->engram_reader) { return "disabled"; }
    return std::string(impl_->engram_reader->io_backend());
}

std::string Executor::expert_cpu_description() const {
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string{};
}

void Executor::prompt_phase(bool active, std::uint64_t owner, bool replace) {
    if (impl_->delivery) { impl_->delivery->prompt_phase(active, owner, replace); }
}

void Executor::spec_commit(std::span<const std::uint32_t> committed) {
    if (impl_->delivery) { impl_->delivery->spec_commit(committed); }
}

ExpertPolicySnapshot Executor::policy_snapshot() const {
    return impl_->delivery ? impl_->delivery->policy_snapshot() : ExpertPolicySnapshot{};
}

std::size_t Executor::graph_cache_size() const noexcept { return impl_->decode_graphs.size(); }

std::uint64_t Executor::graph_replay_count() const noexcept { return impl_->graph_replays; }

bool Executor::graph_cached(int width, Phase phase) const noexcept {
    return impl_->decode_graphs.find(make_executor_graph_key(width, phase)) !=
           impl_->decode_graphs.end();
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->sweep_max_tokens > 0 ? impl_->sweep_max_tokens : impl_->options.prefill_chunk;
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    score_chunks(tokens, std::min(prompt_step(), kMaxLogitRows),
                 ScoreRows{.take = &take, .first = first_row},
                 [&](std::span<const std::int32_t> part, std::uint32_t logit_rows) {
                     forward(sequence, part, logit_rows);
                     return logits(std::uint32_t(part.size()));
                 });
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, Phase phase) {
    impl_->forward_into(sequence, tokens, logit_rows, 0, phase);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths, Phase phase) {
    if (lengths.empty() || lengths.size() > kMaxLogitRows) {
        throw std::invalid_argument("Hy4-Flash forward_branches: invalid branch count");
    }
    const auto snap = snapshot(sequence);
    std::size_t off = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        restore(sequence, snap);
        impl_->forward_into(sequence, tokens.subspan(off, lengths[b]), 1, int(b), phase);
        off += lengths[b];
    }
    restore(sequence, snap);
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    if (!prompt.empty()) { forward(sequence, prompt, 0, Phase::Prefill); }
    forward_branches(sequence, tokens, lengths, Phase::Prefill);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    if (pieces.empty()) { return; }
    int out_i = 0;
    for (const auto& p : pieces) {
        impl_->forward_into(p.sequence, p.tokens, p.logits ? 1U : 0U, p.logits ? out_i++ : 0);
    }
}

bool Executor::shares_prompt_passes() const noexcept { return true; }

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    if (sequences.empty() || sequences.size() != tokens.size()) {
        throw std::invalid_argument("Hy4-Flash decode: mismatched sequences/tokens");
    }
    impl_->device.activate_rank(0);
    impl_->drain_spec_dfly();
    const int T = int(sequences.size());
    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    for (int i = 0; i < T; ++i) {
        const std::uint32_t s = sequences[i];
        const std::uint32_t p = impl_->positions.at(s);
        if (p >= impl_->options.max_context) {
            throw std::invalid_argument("Hy4-Flash decode exceeds max_context");
        }
        impl_->ensure_kv_backed(s, p + 1);
        h_pos[i] = int(p);
        h_seq[i] = int(s);
    }
    check_cuda(cudaMemcpyAsync(impl_->d_tokens.p, h_tok, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode tokens");
    check_cuda(cudaMemcpyAsync(impl_->d_positions.p, h_pos, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode pos");
    check_cuda(cudaMemcpyAsync(impl_->d_sequences.p, h_seq, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode seqs");
    impl_->ensure_logits_cap(T);
    impl_->stage_embed_rows(tokens);
    impl_->prepare_engram(sequences, tokens, true, false, h_pos);
    impl_->staged->record(impl_->stream);
    impl_->join_pre_verify_la();

    const auto graph_key = make_executor_graph_key(T, Phase::Decode);
    const bool can_graph = impl_->options.cuda_graphs && !std::getenv("NINFER_NO_GRAPH") &&
                           !impl_->model.expert_parallel() && T <= kMaxDecodeGraphT &&
                           !impl_->graph_oom_t[graph_key];
    if (can_graph) {
        auto it = impl_->decode_graphs.find(graph_key);
        if (it == impl_->decode_graphs.end()) {
            const bool room = impl_->ensure_lazy_graph_room(T);
            bool ok         = false;
            if (room) {
                try {
                    DecodeGraphDefinition def;
                    def.capture(impl_->stream, [&]() {
                        impl_->execute_body(T, 0, true, T, nullptr, false, 0, -1, Phase::Decode);
                    });
                    auto& entry = impl_->decode_graphs[graph_key];
                    entry.exec.instantiate(def);
                    std::fprintf(stderr, "Hy4 graph captured T=%d delivery=%d\n", T,
                                 int(bool(impl_->delivery)));
                    entry.exec.launch(impl_->stream);
                    ok = true;
                } catch (const std::exception& e) {
                    impl_->decode_graphs.erase(graph_key);
                    impl_->graph_oom_t[graph_key] = true;
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "Hy4 graph capture T=%d skipped (%s); eager fallback\n",
                                 T, e.what());
                }
            } else {
                impl_->graph_oom_t[graph_key] = true;
            }
            if (!ok) { impl_->execute_body(T, 0, true, T, nullptr, false, 0, -1, Phase::Decode); }
        } else {
            it->second.exec.launch(impl_->stream);
            ++impl_->graph_replays;
        }
    } else {
        impl_->execute_body(T, 0, true, T, nullptr, false, 0, -1, Phase::Decode);
    }
    for (int i = 0; i < T; ++i) {
        const std::uint32_t s = sequences[i];
        ++impl_->positions[s];
        if (impl_->dfly21) {
            if (T <= kMaxDecodeGraphT) {
                impl_->capture_dfly_seq_row(s, i);
            } else {
                impl_->dfly_state_pos[s] = UINT32_MAX;
            }
        }
    }
}

Tensor Executor::logits(std::uint32_t rows) const {
    return Tensor{impl_->d_logits_bf16.p, DType::BF16,
                  {std::int32_t(impl_->cfg.vocab_size), std::int32_t(rows)}};
}

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

bool Executor::has_dfly21() const noexcept { return impl_->dfly21 != nullptr; }

std::uint32_t Executor::dfly21_max_draft() const noexcept {
    if (!impl_->dfly21) { return 0; }
    const std::uint32_t dm = impl_->dfly21->max_draft_tokens();
    return impl_->options.dfly_max_draft > 0 ? std::min(dm, impl_->options.dfly_max_draft) : dm;
}

std::int32_t Executor::dfly21_draft(std::uint32_t sequence, std::int32_t anchor_token,
                                    std::uint32_t max_draft, std::int32_t* out_tokens,
                                    float* out_conf,
                                    std::function<bool(const float*, int)> need,
                                    const ops::SamplingConfig* sampler,
                                    std::int32_t sample_length) {
    if (!impl_->dfly21 || max_draft == 0 || !out_tokens) { return 0; }
    const std::uint32_t pos = impl_->positions.at(sequence);
    if (pos < 1 || impl_->dfly_state_pos.at(sequence) != pos) { return 0; }
    impl_->device.activate_rank(0);
    impl_->join_pre_verify_la();
    const std::size_t nl = impl_->dfly_sparse_idx.size();
    std::vector<const __half*> hist(nl);
    std::vector<const std::int32_t*> vpos(nl);
    std::vector<const std::int32_t*> vcnt(nl);
    const std::size_t seq_kv_off =
        std::size_t(sequence) * impl_->options.max_context * impl_->lat_dim;
    for (std::size_t dl = 0; dl < nl; ++dl) {
        const int si = impl_->dfly_sparse_idx[dl];
        hist[dl]     = static_cast<const __half*>(impl_->sparse_caches[si].p) + seq_kv_off;
        vpos[dl]     = static_cast<const std::int32_t*>(impl_->d_dfly_seq_vis_pos[dl].p) +
                       std::size_t(sequence) * impl_->cfg.index_topk;
        vcnt[dl]     = static_cast<const std::int32_t*>(impl_->d_dfly_seq_vis_count[dl].p) + sequence;
    }
    auto make_ref = [](const LinearMatrix& m, const std::uint8_t* hdata = nullptr) {
        return Dfly21TargetMatrix{
            .is_bf16   = m.is_bf16,
            .ggml      = m.ggml,
            .data      = m.is_bf16 ? static_cast<const void*>(m.bf16) : static_cast<const void*>(m.w.qdata),
            .host_data = hdata,
            .rows      = m.rows,
            .k         = m.k,
            .row_bytes = m.row_bytes,
        };
    };
    const std::uint8_t* mmap_emb_ptr =
        impl_->use_mmap_embed ? impl_->model.mmap_embedding().data : nullptr;
    Dfly21DraftRequest req{
        .token_embedding = make_ref(impl_->token_embedding, mmap_emb_ptr),
        .output_head     = [&] {
            auto r = make_ref(impl_->output_head);
            if (impl_->bf16e4_head.valid()) { r.bf16e4 = &impl_->bf16e4_head; }
            return r;
        }(),
        .freq_sparse     = static_cast<const float*>(impl_->freq_sparse.p),
        .hist_caches     = hist,
        .vis_pos         = vpos,
        .vis_count       = vcnt,
        .d_h_prev        = static_cast<const float*>(impl_->d_dfly_seq_h.p) +
                           std::size_t(sequence) * impl_->cfg.hidden_size,
        .anchor_token    = anchor_token,
        .anchor_pos      = std::int32_t(pos),
        .max_draft       = std::int32_t(std::min(max_draft, dfly21_max_draft())),
        .out_tokens      = out_tokens,
        .out_conf        = out_conf,
        .stream          = impl_->stream,
        .need            = std::move(need),
    };
    [&](auto& r) {
        if constexpr (requires { r.shared_kvb_scratch; }) {
            r.shared_kvb_scratch = impl_->d_dequant.p;
        }
        if constexpr (requires { r.shared_kvb_bytes; }) {
            r.shared_kvb_bytes = impl_->d_dequant.bytes;
        }
        if constexpr (requires { r.deq_stream; }) { r.deq_stream = impl_->deq_stream; }
        if constexpr (requires { r.sampler; }) { r.sampler = sampler; }
        if constexpr (requires { r.sample_length; }) { r.sample_length = sample_length; }
    }(req);
    (void)sampler;
    (void)sample_length;
    const bool enable_early_eng =
        impl_->engram_reader != nullptr && impl_->hasher != nullptr &&
        !(std::getenv("NINFER_NO_EARLY_ENGRAM") && std::getenv("NINFER_NO_EARLY_ENGRAM")[0] == '1');
    EngramHasher::History early_hist{};
    std::uint32_t early_keep = 0;
    if (enable_early_eng) {
        impl_->clear_early_engram();
        early_hist = impl_->histories.at(sequence);
        early_keep = impl_->cfg.engram.ngram_size - 1;
        impl_->submit_early_engram_row(sequence, pos, anchor_token, early_hist);
        early_hist.push(impl_->hasher->compressed(anchor_token), early_keep);
        [&](auto& r) {
            if constexpr (requires {
                              r.on_batch = std::function<void(std::span<const std::int32_t>)>{};
                          }) {
                r.on_batch = [&](std::span<const std::int32_t> batch_toks) {
                    impl_->submit_early_engram_batch(sequence, pos + 1U, batch_toks, early_hist);
                    for (std::int32_t dt : batch_toks) {
                        early_hist.push(impl_->hasher->compressed(dt), early_keep);
                    }
                };
            } else {
                r.on_row = [&](int j, std::int32_t draft_tok) {
                    impl_->submit_early_engram_row(sequence, pos + std::uint32_t(j), draft_tok,
                                                   early_hist);
                    early_hist.push(impl_->hasher->compressed(draft_tok), early_keep);
                };
            }
        }(req);
    }
    // Emit Pre-DFly Layer-0 MoE (layers[1], moe_idx=0) lookahead right before DFly2.1 drafting
    // so cold NVMe reads start ~2.5-3.5 ms earlier (while NVMe is otherwise completely idle).
    bool pre_dfly_la_pending = false;
    const bool run_pre_dfly_la =
        impl_->pre_dfly_la_en && impl_->delivery && impl_->delivery->lookahead_enabled() &&
        impl_->cfg.num_hidden_layers > 1 && !impl_->layers[1].is_dense &&
        impl_->d_la_h.p != nullptr && impl_->d_la_emb_raw.p != nullptr;
    struct PreDflyLaGuard {
        bool& pending;
        cudaStream_t st;
        cudaEvent_t done;
        ~PreDflyLaGuard() {
            if (pending && st != nullptr && done != nullptr) {
                (void)cudaStreamWaitEvent(st, done, 0);
                pending = false;
            }
        }
    } pre_dfly_la_guard{pre_dfly_la_pending, impl_->stream, impl_->la_done};
    if (run_pre_dfly_la) {
        const auto& tgt       = impl_->layers[1];
        const int H           = int(impl_->cfg.hidden_size);
        const int S           = int(impl_->cfg.hc_mult);
        const bool use_ls     = impl_->la_stream != nullptr;
        const cudaStream_t ls = use_ls ? impl_->la_stream : impl_->stream;
        const int hslot       = impl_->la_h2d_slot;
        // Wait only on the 2-slot-ago H2D copy (zero stall against preceding verify()!).
        if (impl_->la_h2d_used[hslot] && impl_->la_h2d_done[hslot] != nullptr) {
            check_cuda(cudaEventSynchronize(impl_->la_h2d_done[hslot]), "pre-dfly la h2d sync");
        }
        if (use_ls) {
            // Order ls after prior stream work (so verify()'s la_done finished) without stalling
            // CPU or waiting on dfly21->draft() queued after this fork.
            check_cuda(cudaEventRecord(impl_->la_fork, impl_->stream), "pre-dfly la fork");
            check_cuda(cudaStreamWaitEvent(ls, impl_->la_fork, 0), "pre-dfly la wait fork");
        }
        if (impl_->use_mmap_embed) {
            const auto& me       = impl_->model.mmap_embedding();
            const std::size_t rb = static_cast<std::size_t>(me.row_bytes);
            const int tid        = std::max(0, std::min(me.rows - 1, anchor_token));
            std::memcpy(impl_->h_la_emb_raw[hslot]->data(), me.data + std::size_t(tid) * rb, rb);
            check_cuda(cudaMemcpyAsync(impl_->d_la_emb_raw.p, impl_->h_la_emb_raw[hslot]->data(),
                                       rb, cudaMemcpyHostToDevice, ls),
                       "pre-dfly la embed H2D");
        } else {
            auto* h_tok = static_cast<std::int32_t*>(impl_->h_la_tok[hslot]->data());
            h_tok[0]    = anchor_token;
            check_cuda(cudaMemcpyAsync(impl_->d_la_emb_raw.p, h_tok, sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, ls),
                       "pre-dfly la tok H2D");
        }
        if (impl_->la_h2d_done[hslot] != nullptr) {
            check_cuda(cudaEventRecord(impl_->la_h2d_done[hslot], ls), "pre-dfly la h2d done");
            impl_->la_h2d_used[hslot] = true;
            impl_->la_h2d_slot        = hslot ^ 1;
        }
        if (impl_->use_mmap_embed) {
            gguf::dequantize_rows(impl_->token_embedding.ggml, impl_->d_la_emb_raw.p,
                                  impl_->token_embedding.row_bytes, H, nullptr, 1,
                                  static_cast<float*>(impl_->d_la_h.p), std::int64_t(S) * H, ls);
        } else if (impl_->token_embedding.is_bf16) {
            kernels::gather_bf16_to_f32(impl_->token_embedding.bf16,
                                        static_cast<const std::int32_t*>(impl_->d_la_emb_raw.p), 1,
                                        H, std::int64_t(S) * H,
                                        static_cast<float*>(impl_->d_la_h.p), ls);
        } else {
            gguf::dequantize_rows(impl_->token_embedding.ggml, impl_->token_embedding.w.qdata,
                                  impl_->token_embedding.row_bytes, H,
                                  static_cast<const std::int32_t*>(impl_->d_la_emb_raw.p), 1,
                                  static_cast<float*>(impl_->d_la_h.p), std::int64_t(S) * H, ls);
        }
        kernels::expand_streams(static_cast<float*>(impl_->d_la_h.p), 1, S, H, ls);
        auto emit_pre_dfly = [&](const auto& layer_tgt, std::uint32_t kind) {
            const bool use_fused =
                (impl_->warp_route_enabled || impl_->fuse_router_enabled) &&
                layer_tgt.router != nullptr && layer_tgt.router_bf16 == nullptr &&
                impl_->d_la_router_counter.p != nullptr && impl_->d_router_counter.p != nullptr;
            kernels::ihc_mix_pre_norm(
                {static_cast<float*>(impl_->d_la_h.p), layer_tgt.hc_ffn.fn,
                 static_cast<float*>(impl_->d_la_scr.p), 1, S, H, layer_tgt.hc_ffn.scale,
                 layer_tgt.hc_ffn.base, impl_->cfg.rms_norm_eps, impl_->cfg.hc_eps,
                 impl_->cfg.hc_magnitude, static_cast<float*>(impl_->d_la_pre.p),
                 static_cast<float*>(impl_->d_la_post.p)},
                layer_tgt.ffn_norm, impl_->cfg.rms_norm_eps,
                use_fused ? nullptr : static_cast<__nv_bfloat16*>(impl_->d_la_nb.p),
                static_cast<float*>(impl_->d_la_nf.p), ls);
            if (use_fused) {
                auto* r_cnt = static_cast<unsigned int*>(
                    (ls == impl_->la_stream) ? impl_->d_la_router_counter.p
                                             : impl_->d_router_counter.p);
                kernels::gemv_f32_route(int(impl_->cfg.num_experts), 1, H, layer_tgt.router,
                                        static_cast<const float*>(impl_->d_la_nf.p),
                                        static_cast<float*>(impl_->d_la_rlg.p),
                                        layer_tgt.router_bias, 24,
                                        impl_->cfg.routed_scaling_factor,
                                        static_cast<std::int32_t*>(impl_->d_la_ids.p),
                                        static_cast<float*>(impl_->d_la_wt.p), r_cnt, ls, {});
            } else {
                impl_->project_router(layer_tgt, static_cast<const __nv_bfloat16*>(impl_->d_la_nb.p),
                                      static_cast<const float*>(impl_->d_la_nf.p), 1,
                                      static_cast<float*>(impl_->d_la_rlg.p), ls);
                kernels::route_sigmoid_bias(static_cast<const float*>(impl_->d_la_rlg.p),
                                            layer_tgt.router_bias, 1, int(impl_->cfg.num_experts),
                                            24, impl_->cfg.routed_scaling_factor,
                                            static_cast<std::int32_t*>(impl_->d_la_ids.p),
                                            static_cast<float*>(impl_->d_la_wt.p), ls, {});
            }
            kernels::publish_expert_lookahead(static_cast<const std::int32_t*>(impl_->d_la_ids.p),
                                              1, 24, std::uint32_t(layer_tgt.moe_idx), kind,
                                              impl_->delivery->lookahead_seq_device(),
                                              impl_->delivery->lookahead_ring_device(), ls,
                                              static_cast<const float*>(impl_->d_la_wt.p));
        };
        emit_pre_dfly(tgt, kLookaheadPreL1);
        if (impl_->wants_la_pre2() && impl_->cfg.num_hidden_layers > 2 &&
            !impl_->layers[2].is_dense) {
            emit_pre_dfly(impl_->layers[2], kLookaheadPreL2);
        }
        if (impl_->wants_la_pre3() && impl_->cfg.num_hidden_layers > 3 &&
            !impl_->layers[3].is_dense) {
            emit_pre_dfly(impl_->layers[3], kLookaheadPreL3);
        }
        if (use_ls) {
            check_cuda(cudaEventRecord(impl_->la_done, ls), "pre-dfly la done");
            pre_dfly_la_pending = true;
        }
        impl_->kick_delivery_lookahead();
    }
    std::int32_t drafted = 0;
    [&](auto& drafter, auto& r) {
        if constexpr (requires {
                          drafter.try_consume_speculative(r.anchor_pos, r.anchor_token,
                                                          r.max_draft, r.out_tokens, r.out_conf,
                                                          r.need, r.stream);
                      }) {
            if (impl_->spec_dfly_l41_enabled && sampler == nullptr) {
                drafted = drafter.try_consume_speculative(r.anchor_pos, r.anchor_token,
                                                          r.max_draft, r.out_tokens, r.out_conf,
                                                          r.need, r.stream);
                impl_->spec_dfly_pending = false;
            }
        }
    }(*impl_->dfly21, req);
    if (drafted > 0) {
        if (enable_early_eng) {
            [&](auto& r) {
                if constexpr (requires {
                                  r.on_batch(std::span<const std::int32_t>{});
                              }) {
                    if (r.on_batch) {
                        r.on_batch(std::span<const std::int32_t>(out_tokens, std::size_t(drafted)));
                    }
                } else if (r.on_row) {
                    for (int j = 0; j < drafted; ++j) { r.on_row(j + 1, out_tokens[j]); }
                }
            }(req);
        }
    } else {
        impl_->drain_spec_dfly();
        drafted = impl_->dfly21->draft(req);
    }
    if (pre_dfly_la_pending) {
        check_cuda(cudaStreamWaitEvent(impl_->stream, impl_->la_done, 0), "pre-dfly la join");
        pre_dfly_la_pending = false;
    }
    return drafted;
}

void Executor::pre_verify_lookahead(std::span<const std::int32_t> tokens) {
    if (tokens.empty() || !impl_->pre_dfly_la_en || !impl_->delivery ||
        !impl_->delivery->lookahead_enabled() || impl_->cfg.num_hidden_layers <= 1 ||
        impl_->layers[1].is_dense || impl_->d_la_h.p == nullptr ||
        impl_->d_la_emb_raw.p == nullptr) {
        return;
    }
    impl_->device.activate_rank(0);
    impl_->join_pre_verify_la();
    const int nt          = std::min<int>(int(tokens.size()), kMaxDecodeGraphT);
    const int H           = int(impl_->cfg.hidden_size);
    const int S           = int(impl_->cfg.hc_mult);
    const bool use_ls     = impl_->la_stream != nullptr;
    const cudaStream_t ls = use_ls ? impl_->la_stream : impl_->stream;
    const int hslot       = impl_->la_h2d_slot;
    if (impl_->la_h2d_used[hslot] && impl_->la_h2d_done[hslot] != nullptr) {
        check_cuda(cudaEventSynchronize(impl_->la_h2d_done[hslot]), "pre-verify la h2d sync");
    }
    if (use_ls) {
        check_cuda(cudaEventRecord(impl_->la_fork, impl_->stream), "pre-verify la fork");
        check_cuda(cudaStreamWaitEvent(ls, impl_->la_fork, 0), "pre-verify la wait fork");
    }
    if (impl_->use_mmap_embed) {
        const auto& me       = impl_->model.mmap_embedding();
        const std::size_t rb = static_cast<std::size_t>(me.row_bytes);
        auto* dst            = static_cast<std::uint8_t*>(impl_->h_la_emb_raw[hslot]->data());
        for (int i = 0; i < nt; ++i) {
            const int tid = std::max(0, std::min(me.rows - 1, tokens[std::size_t(i)]));
            std::memcpy(dst + std::size_t(i) * rb, me.data + std::size_t(tid) * rb, rb);
        }
        check_cuda(cudaMemcpyAsync(impl_->d_la_emb_raw.p, dst, std::size_t(nt) * rb,
                                   cudaMemcpyHostToDevice, ls),
                   "pre-verify la embed H2D");
    } else {
        auto* h_tok = static_cast<std::int32_t*>(impl_->h_la_tok[hslot]->data());
        std::memcpy(h_tok, tokens.data(), std::size_t(nt) * sizeof(std::int32_t));
        check_cuda(cudaMemcpyAsync(impl_->d_la_emb_raw.p, h_tok,
                                   std::size_t(nt) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, ls),
                   "pre-verify la tok H2D");
    }
    if (impl_->la_h2d_done[hslot] != nullptr) {
        check_cuda(cudaEventRecord(impl_->la_h2d_done[hslot], ls), "pre-verify la h2d done");
        impl_->la_h2d_used[hslot] = true;
        impl_->la_h2d_slot        = hslot ^ 1;
    }
    if (impl_->use_mmap_embed) {
        gguf::dequantize_rows(impl_->token_embedding.ggml, impl_->d_la_emb_raw.p,
                              impl_->token_embedding.row_bytes, H, nullptr, nt,
                              static_cast<float*>(impl_->d_la_h.p), std::int64_t(S) * H, ls);
    } else if (impl_->token_embedding.is_bf16) {
        kernels::gather_bf16_to_f32(impl_->token_embedding.bf16,
                                    static_cast<const std::int32_t*>(impl_->d_la_emb_raw.p), nt,
                                    H, std::int64_t(S) * H,
                                    static_cast<float*>(impl_->d_la_h.p), ls);
    } else {
        gguf::dequantize_rows(impl_->token_embedding.ggml, impl_->token_embedding.w.qdata,
                              impl_->token_embedding.row_bytes, H,
                              static_cast<const std::int32_t*>(impl_->d_la_emb_raw.p), nt,
                              static_cast<float*>(impl_->d_la_h.p), std::int64_t(S) * H, ls);
    }
    kernels::expand_streams(static_cast<float*>(impl_->d_la_h.p), nt, S, H, ls);
    auto emit_layer = [&](const auto& tgt, std::uint32_t kind) {
        const bool use_fused =
            (impl_->warp_route_enabled || impl_->fuse_router_enabled) && tgt.router != nullptr &&
            tgt.router_bf16 == nullptr && impl_->d_la_router_counter.p != nullptr &&
            impl_->d_router_counter.p != nullptr;
        kernels::ihc_mix_pre_norm(
            {static_cast<float*>(impl_->d_la_h.p), tgt.hc_ffn.fn,
             static_cast<float*>(impl_->d_la_scr.p), nt, S, H, tgt.hc_ffn.scale, tgt.hc_ffn.base,
             impl_->cfg.rms_norm_eps, impl_->cfg.hc_eps, impl_->cfg.hc_magnitude,
             static_cast<float*>(impl_->d_la_pre.p), static_cast<float*>(impl_->d_la_post.p)},
            tgt.ffn_norm, impl_->cfg.rms_norm_eps,
            use_fused ? nullptr : static_cast<__nv_bfloat16*>(impl_->d_la_nb.p),
            static_cast<float*>(impl_->d_la_nf.p), ls);
        if (use_fused) {
            auto* r_cnt = static_cast<unsigned int*>(
                (ls == impl_->la_stream) ? impl_->d_la_router_counter.p
                                         : impl_->d_router_counter.p);
            kernels::gemv_f32_route(int(impl_->cfg.num_experts), nt, H, tgt.router,
                                    static_cast<const float*>(impl_->d_la_nf.p),
                                    static_cast<float*>(impl_->d_la_rlg.p), tgt.router_bias, 24,
                                    impl_->cfg.routed_scaling_factor,
                                    static_cast<std::int32_t*>(impl_->d_la_ids.p),
                                    static_cast<float*>(impl_->d_la_wt.p), r_cnt, ls, {});
        } else {
            impl_->project_router(tgt, static_cast<const __nv_bfloat16*>(impl_->d_la_nb.p),
                                  static_cast<const float*>(impl_->d_la_nf.p), nt,
                                  static_cast<float*>(impl_->d_la_rlg.p), ls);
            kernels::route_sigmoid_bias(static_cast<const float*>(impl_->d_la_rlg.p),
                                        tgt.router_bias, nt, int(impl_->cfg.num_experts), 24,
                                        impl_->cfg.routed_scaling_factor,
                                        static_cast<std::int32_t*>(impl_->d_la_ids.p),
                                        static_cast<float*>(impl_->d_la_wt.p), ls, {});
        }
        kernels::publish_expert_lookahead(static_cast<const std::int32_t*>(impl_->d_la_ids.p),
                                          nt, 24, std::uint32_t(tgt.moe_idx), kind,
                                          impl_->delivery->lookahead_seq_device(),
                                          impl_->delivery->lookahead_ring_device(), ls,
                                          static_cast<const float*>(impl_->d_la_wt.p));
    };
    emit_layer(impl_->layers[1], kLookaheadPreL1);
    if (impl_->wants_la_pre2() && impl_->cfg.num_hidden_layers > 2 && !impl_->layers[2].is_dense) {
        emit_layer(impl_->layers[2], kLookaheadPreL2);
    }
    if (impl_->wants_la_pre3() && impl_->cfg.num_hidden_layers > 3 && !impl_->layers[3].is_dense) {
        emit_layer(impl_->layers[3], kLookaheadPreL3);
    }
    if (use_ls) {
        check_cuda(cudaEventRecord(impl_->la_done, ls), "pre-verify la done");
        impl_->pre_verify_la_pending = true;
    }
    impl_->kick_delivery_lookahead();
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens,
                      std::span<const std::uint32_t> widths) {
    if (sequences.empty() || tokens.empty()) {
        throw std::invalid_argument("Hy4-Flash verify: empty input");
    }
    impl_->device.activate_rank(0);
    const int T = int(tokens.size());
    std::vector<std::uint32_t> w(sequences.size());
    if (widths.empty()) {
        const std::uint32_t each = std::uint32_t(T / sequences.size());
        std::fill(w.begin(), w.end(), each);
    } else {
        w.assign(widths.begin(), widths.end());
    }
    std::uint64_t verified_columns = 0;
    for (const std::uint32_t width : w) {
        if (width == 0) { throw std::invalid_argument("Hy4-Flash verify: zero-width row"); }
        verified_columns += width;
    }
    if (w.size() != sequences.size() || verified_columns != std::uint64_t(T)) {
        throw std::invalid_argument("Hy4-Flash verify: widths do not tile the input tokens");
    }
    impl_->verify_seqs.assign(sequences.begin(), sequences.end());
    impl_->verify_widths = w;
    // The round's routes are journaled, not learned, until spec_commit() reports the columns each
    // row committed. w[j] is row j's width, so the rows tile the round's columns in order.
    if (impl_->delivery) {
        const bool journal = impl_->delivery->speculative_journal_enabled();
        if (journal && (impl_->model.expert_parallel() || impl_->options.expert_fxs ||
                        impl_->cfg.top_k_experts == 0)) {
            throw std::logic_error(
                "Hy4-Flash speculative journal requires single-rank, non-FXS, nonzero top_k");
        }
        std::vector<ExpertTier::SpecRow> rows;
        std::uint32_t at = 0;
        for (const std::uint32_t width : w) {
            rows.push_back({at, width});
            at += width;
        }
        if (journal && !impl_->delivery->spec_begin(rows, impl_->cfg.top_k_experts)) {
            throw std::runtime_error("Hy4-Flash speculative route journal rejected the round");
        }
    }
    impl_->verify_tokens.assign(tokens.begin(), tokens.end());
    impl_->verify_histories.clear();
    for (std::uint32_t s : sequences) { impl_->verify_histories.push_back(impl_->histories.at(s)); }

    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    std::vector<std::uint32_t> seqs_u32(static_cast<std::size_t>(T));
    int row = 0;
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        const std::uint32_t s  = sequences[j];
        const std::uint32_t p0 = impl_->positions.at(s);
        impl_->ensure_kv_backed(s, p0 + w[j]);
        for (std::uint32_t k = 0; k < w[j]; ++k) {
            h_pos[row]    = int(p0 + k);
            h_seq[row]    = int(s);
            seqs_u32[row] = s;
            ++row;
        }
    }
    check_cuda(cudaMemcpyAsync(impl_->d_tokens.p, h_tok, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify tokens");
    check_cuda(cudaMemcpyAsync(impl_->d_positions.p, h_pos, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify pos");
    check_cuda(cudaMemcpyAsync(impl_->d_sequences.p, h_seq, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify seqs");
    impl_->ensure_logits_cap(T);
    impl_->stage_embed_rows(tokens);
    // Advance temporary histories for the verify rows without mutating compressed_ledger;
    // commit() restores and advances only accepted.
    std::vector<std::size_t> ledger_sizes(sequences.size());
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        ledger_sizes[j] = impl_->compressed_ledger[sequences[j]].size();
    }
    impl_->drain_spec_dfly();
    impl_->prepare_engram(seqs_u32, tokens, true, false, h_pos);
    impl_->staged->record(impl_->stream);
    impl_->join_pre_verify_la();
    const auto graph_key = make_executor_graph_key(T, Phase::Speculative);
    const bool can_graph = impl_->options.cuda_graphs && !std::getenv("NINFER_NO_GRAPH") &&
                           !std::getenv("NINFER_NO_VERIFY_GRAPH") &&
                           !impl_->model.expert_parallel() && T <= kMaxDecodeGraphT &&
                           !impl_->graph_oom_t[graph_key];
    if (can_graph) {
        auto it = impl_->decode_graphs.find(graph_key);
        if (it == impl_->decode_graphs.end()) {
            const bool room = impl_->ensure_lazy_graph_room(T);
            bool ok         = false;
            if (room) {
                try {
                    DecodeGraphDefinition def;
                    def.capture(impl_->stream, [&]() {
                        impl_->execute_body(T, 0, true, T, nullptr, false, 0, -1,
                                            Phase::Speculative);
                    });
                    auto& entry = impl_->decode_graphs[graph_key];
                    entry.exec.instantiate(def);
                    std::fprintf(stderr, "Hy4 graph captured T=%d delivery=%d (verify)\n", T,
                                 int(bool(impl_->delivery)));
                    entry.exec.launch(impl_->stream);
                    ok = true;
                } catch (const std::exception& e) {
                    impl_->decode_graphs.erase(graph_key);
                    impl_->graph_oom_t[graph_key] = true;
                    (void)cudaGetLastError();
                    std::fprintf(stderr,
                                 "Hy4 graph capture T=%d skipped (%s); falling back to eager\n",
                                 T, e.what());
                }
            } else {
                impl_->graph_oom_t[graph_key] = true;
            }
            if (!ok) {
                impl_->execute_body(T, 0, true, T, nullptr, false, 0, -1, Phase::Speculative);
            }
        } else {
            it->second.exec.launch(impl_->stream);
            ++impl_->graph_replays;
        }
    } else {
        impl_->execute_body(T, 0, true, T, nullptr, false, 0, -1, Phase::Speculative);
    }
    // Launch asynchronous Layer-41 speculative DFly2.1 on spec_dfly_stream (waits on
    // spec_dfly_ready recorded right before L41 wait_phase, zero blocking of verify()).
    if (impl_->spec_dfly_l41_enabled && impl_->dfly21 != nullptr && impl_->delivery != nullptr &&
        sequences.size() == 1 && T >= 1 && T <= kMaxDecodeGraphT &&
        impl_->spec_dfly_stream != nullptr && impl_->spec_dfly_ready != nullptr &&
        impl_->d_l41_h_hat.p != nullptr) {
        const std::uint32_t s0       = sequences[0];
        const std::uint32_t spec_pos = impl_->positions.at(s0) + std::uint32_t(T);
        if (spec_pos >= 1 && spec_pos < impl_->options.max_context) {
            const std::size_t nl = impl_->dfly_sparse_idx.size();
            std::vector<const __half*> hist(nl);
            std::vector<const std::int32_t*> vpos(nl);
            std::vector<const std::int32_t*> vcnt(nl);
            const std::size_t seq_kv_off =
                std::size_t(s0) * impl_->options.max_context * impl_->lat_dim;
            for (std::size_t dl = 0; dl < nl; ++dl) {
                const int sp = impl_->dfly_sparse_idx[dl];
                hist[dl] = static_cast<const __half*>(impl_->sparse_caches[sp].p) + seq_kv_off;
                vpos[dl] = static_cast<const std::int32_t*>(impl_->d_dfly_vis_pos[dl].p) +
                           std::size_t(T - 1) * impl_->cfg.index_topk;
                vcnt[dl] = static_cast<const std::int32_t*>(impl_->d_dfly_vis_count[dl].p) +
                           std::size_t(T - 1);
            }
            auto make_ref = [](const LinearMatrix& m, const std::uint8_t* hdata = nullptr) {
                return Dfly21TargetMatrix{
                    .is_bf16   = m.is_bf16,
                    .ggml      = m.ggml,
                    .data      = m.is_bf16 ? static_cast<const void*>(m.bf16)
                                           : static_cast<const void*>(m.w.qdata),
                    .host_data = hdata,
                    .rows      = m.rows,
                    .k         = m.k,
                    .row_bytes = m.row_bytes,
                };
            };
            const std::uint8_t* mmap_emb_ptr =
                impl_->use_mmap_embed ? impl_->model.mmap_embedding().data : nullptr;
            Dfly21DraftRequest spec_req{
                .token_embedding = make_ref(impl_->token_embedding, mmap_emb_ptr),
                .output_head     = [&] {
                    auto r = make_ref(impl_->output_head);
                    if (impl_->bf16e4_head.valid()) { r.bf16e4 = &impl_->bf16e4_head; }
                    return r;
                }(),
                .freq_sparse     = static_cast<const float*>(impl_->freq_sparse.p),
                .hist_caches     = hist,
                .vis_pos         = vpos,
                .vis_count       = vcnt,
                .d_h_prev        = static_cast<const float*>(impl_->d_l41_h_hat.p),
                .anchor_token    = -1,
                .anchor_pos      = std::int32_t(spec_pos),
                .max_draft       = std::int32_t(impl_->dfly21->max_draft_tokens()),
                .out_tokens      = nullptr,
                .out_conf        = nullptr,
                .stream          = impl_->spec_dfly_stream,
            };
            [&](auto& drafter, auto& r) {
                if constexpr (requires {
                                  drafter.launch_speculative_async(r, impl_->spec_dfly_stream,
                                                                   impl_->spec_dfly_ready);
                              }) {
                    drafter.launch_speculative_async(r, impl_->spec_dfly_stream,
                                                     impl_->spec_dfly_ready);
                    impl_->spec_dfly_pending = true;
                }
            }(*impl_->dfly21, spec_req);
        }
    }
    // Restore histories & ledgers to pre-verify; commit() will finalize.
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        impl_->histories[sequences[j]] = impl_->verify_histories[j];
        impl_->compressed_ledger[sequences[j]].resize(ledger_sizes[j]);
    }
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> accepted) {
    if (sequences.size() != accepted.size()) {
        throw std::invalid_argument("Hy4-Flash commit: size mismatch");
    }
    std::size_t off = 0;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        const std::uint32_t seq = sequences[i];
        impl_->positions.at(seq) += accepted[i];
        if (impl_->hasher != nullptr && i < impl_->verify_widths.size()) {
            const std::uint32_t keep = impl_->cfg.engram.ngram_size - 1;
            for (std::uint32_t k = 0; k < accepted[i] && off + k < impl_->verify_tokens.size(); ++k) {
                const std::int32_t cid = impl_->hasher->compressed(impl_->verify_tokens[off + k]);
                impl_->histories.at(seq).push(cid, keep);
                impl_->compressed_ledger.at(seq).push_back(cid);
            }
        }
        if (impl_->dfly21) {
            if (accepted[i] > 0 && i < impl_->verify_widths.size() &&
                int(off + accepted[i] - 1) < kMaxDecodeGraphT) {
                impl_->capture_dfly_seq_row(seq, int(off + accepted[i] - 1));
            } else {
                impl_->dfly_state_pos.at(seq) = UINT32_MAX;
            }
        }
        if (i < impl_->verify_widths.size()) { off += impl_->verify_widths[i]; }
    }
}

SequenceSnapshot Executor::snapshot(std::uint32_t sequence) {
    SequenceSnapshot out;
    snapshot(sequence, out);
    return out;
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Hy4-Flash checkpoints are disabled");
    }
    impl_->device.activate_rank(0);
    const std::size_t swa_bytes  = std::size_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::size_t tail_bytes = std::size_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    for (std::size_t i = 0; i < impl_->swa_caches.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       impl_->swa_checkpoints[i].data() + sequence * swa_bytes,
                       static_cast<const std::byte*>(impl_->swa_caches[i].p) + sequence * swa_bytes,
                       swa_bytes, cudaMemcpyDeviceToHost, impl_->stream),
                   "snapshot swa host");
    }
    for (std::size_t i = 0; i < impl_->tail_iv.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       impl_->cp_tail_iv[i].data() + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->tail_iv[i].p) + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToHost, impl_->stream),
                   "snapshot tail_iv host");
        check_cuda(cudaMemcpyAsync(
                       impl_->cp_tail_ig[i].data() + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->tail_ig[i].p) + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToHost, impl_->stream),
                   "snapshot tail_ig host");
    }
    check_cuda(ninfer::wait_for_stream(impl_->stream), "snapshot host sync");
    out = {impl_->positions.at(sequence), impl_->histories.at(sequence)};
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& snap) {
    impl_->clear_early_engram();
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Hy4-Flash checkpoints are disabled");
    }
    impl_->device.activate_rank(0);
    const std::size_t swa_bytes  = std::size_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::size_t tail_bytes = std::size_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    for (std::size_t i = 0; i < impl_->swa_caches.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->swa_caches[i].p) + sequence * swa_bytes,
                       impl_->swa_checkpoints[i].data() + sequence * swa_bytes,
                       swa_bytes, cudaMemcpyHostToDevice, impl_->stream),
                   "restore swa host");
    }
    for (std::size_t i = 0; i < impl_->tail_iv.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->tail_iv[i].p) + sequence * tail_bytes,
                       impl_->cp_tail_iv[i].data() + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyHostToDevice, impl_->stream),
                   "restore tail_iv host");
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->tail_ig[i].p) + sequence * tail_bytes,
                       impl_->cp_tail_ig[i].data() + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyHostToDevice, impl_->stream),
                   "restore tail_ig host");
    }
    check_cuda(ninfer::wait_for_stream(impl_->stream), "restore host sync");
    impl_->positions.at(sequence)     = snap.position;
    impl_->rewind_floors.at(sequence) = snap.position;
    impl_->image_floors.lower(sequence, snap.position);
    impl_->histories.at(sequence)     = snap.history;
    if (impl_->compressed_ledger[sequence].size() > snap.position) {
        impl_->compressed_ledger[sequence].resize(snap.position);
    }
    if (impl_->dfly21) { impl_->dfly_state_pos.at(sequence) = UINT32_MAX; }
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    if (position < impl_->rewind_floors.at(sequence) || position > impl_->positions.at(sequence)) {
        return 0;
    }
    const std::uint32_t swa_slack =
        std::uint32_t(impl_->swa_ring) > impl_->cfg.sliding_window + impl_->options.draft_tokens
            ? std::uint32_t(impl_->swa_ring) - impl_->cfg.sliding_window -
                  impl_->options.draft_tokens
            : 0;
    const std::uint32_t tail_slack =
        std::uint32_t(impl_->tail_ring) > impl_->cfg.index_kpool + impl_->options.draft_tokens
            ? std::uint32_t(impl_->tail_ring) - impl_->cfg.index_kpool - impl_->options.draft_tokens
            : 0;
    return std::min(swa_slack, tail_slack);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    const std::uint32_t pos = impl_->positions.at(sequence);
    if (tokens == 0) { return true; }
    if (tokens > pos) { return false; }
    const std::uint32_t target = pos - tokens;
    if (tokens > rewind_reach(sequence, target)) { return false; }
    if (impl_->hasher != nullptr) {
        auto& ledger = impl_->compressed_ledger.at(sequence);
        if (ledger.size() < target) { return false; }
        ledger.resize(target);
        EngramHasher::History h{};
        const std::uint32_t keep = impl_->cfg.engram.ngram_size - 1;
        const std::size_t start  = ledger.size() > keep ? ledger.size() - keep : 0;
        for (std::size_t i = start; i < ledger.size(); ++i) { h.push(ledger[i], keep); }
        impl_->histories.at(sequence) = h;
    }
    impl_->clear_early_engram();
    impl_->positions.at(sequence) = target;
    impl_->image_floors.lower(sequence, target);
    if (impl_->dfly21) { impl_->dfly_state_pos.at(sequence) = UINT32_MAX; }
    return true;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    const std::uint64_t swa_b  = std::uint64_t(impl_->swa_caches.size()) *
                                 std::uint64_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::uint64_t tail_b = std::uint64_t(impl_->sparse_caches.size()) * 2 *
                                 std::uint64_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    return swa_b + tail_b + impl_->sparse_row_bytes(position);
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->sparse_row_bytes(impl_->image_blocks(position) * kImageBlockTokens);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    const std::uint32_t pos = at != nullptr ? at->position : impl_->positions.at(sequence);
    if (page_bytes == 0 || std::uint64_t(pages.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Hy4-Flash save_image: insufficient page storage");
    }
    impl_->device.activate_rank(0);
    impl_->copy_image(sequence, pos, pages, page_bytes, true, at != nullptr, first_page);
    return {pos, at != nullptr ? at->history : impl_->histories.at(sequence)};
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    const std::uint32_t pos = image.position;
    if (page_bytes == 0 || std::uint64_t(pages.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Hy4-Flash load_image: truncated page storage");
    }
    impl_->device.activate_rank(0);
    impl_->clear_early_engram();
    impl_->ensure_kv_backed(sequence, pos);
    impl_->copy_image(sequence, pos, pages, page_bytes, false, false);
    impl_->positions.at(sequence)     = pos;
    impl_->rewind_floors.at(sequence) = pos;
    impl_->image_floors.loaded(sequence);
    impl_->histories.at(sequence) = image.history;
    impl_->compressed_ledger.at(sequence).clear();
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

} // namespace ninfer::models::hy4_flash
