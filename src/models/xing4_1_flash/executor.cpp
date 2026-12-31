#include "models/xing4_1_flash/executor.h"

#include "core/cpu_spin_pool.h"
#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/host_copy.h"
#include "core/image_blocks.h"
#include "core/pinned_memory.h"
#include "core/prompt_span.h"
#include "core/qtype.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/expert_bank_formats.h"
#include "models/kv_page_pool.h"
#include "models/score_rows.h"
#include "models/xing4_1_flash/cpu_experts.h"
#include "models/xing4_1_flash/kernels.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/linear_policy.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/stq/orbit_rows.h"
#include "ops/moe_experts/dense_rows.h"
#include "ops/moe_experts/stq_decode.h"
#include "ops/moe_experts/stq_rows.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::xing4_1_flash {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign        = 256;
constexpr int kMaxDecodeGraphT      = 8;
constexpr int kSplitTokens          = 8;
constexpr int kAttnTile             = 256;
constexpr int kDenseTile            = 512;
constexpr int kLogitTmpChunk        = 16;
constexpr std::uint32_t kSpanChunks = 8;

constexpr int attention_splits() { return 16; }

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
    bool is_stq  = false;
    Weight w;
    const __nv_bfloat16* bf16 = nullptr;
    int rows = 0, k = 0;
    std::int64_t row_bytes = 0;
    gguf::GgmlType ggml{};
};

LinearMatrix bind_linear(const Model& model, WeightId id, bool has_use = true) {
    LinearMatrix m;
    const auto& bw = model.weight(id);
    m.w = has_use ? ops::prepare_linear_weight(model.input(id)).weight : native_weight(bw.view);
    m.rows = m.w.n;
    m.k    = m.w.k;
    if (m.w.qtype == QType::BF16) {
        m.is_bf16   = true;
        m.row_bytes = std::int64_t(m.k) * 2;
        m.bf16      = reinterpret_cast<const __nv_bfloat16*>(m.w.qdata);
    } else if (is_gguf(m.w.qtype)) {
        m.ggml       = ops::detail::gguf_type(m.w.qtype);
        const auto b = gguf_block_shape(m.w.qtype);
        m.row_bytes  = std::int64_t(m.k / b.elements) * b.bytes;
    } else if (is_stq(m.w.qtype)) {
        m.is_stq = true;
    } else {
        throw std::invalid_argument(bw.name +
                                    ": Xing4.1-Flash supports GGUF block, STQ or BF16 matrices");
    }
    return m;
}

LinearMatrix bind_rows(const Model& model, WeightId id,
                       const std::optional<qwen3_5::RpbhUse>& basis) {
    LinearMatrix m = bind_linear(model, id, false);
    if (m.is_stq != basis.has_value()) {
        throw std::invalid_argument(
            model.weight(id).name +
            ": STQ rows, and no others, need the RPBH tables of their basis");
    }
    if (basis) { m.w.rpbh = model.input_basis(*basis, 0); }
    return m;
}

struct Region {
    void* p           = nullptr;
    std::size_t bytes = 0;

    Region() = default;
    Region(const DeviceBuffer& whole) : p(whole.p), bytes(whole.bytes) {}
};

// Lifetime-packed scratch arena (ported from models/hy4_flash/executor.cpp).
class RegionPlan {
public:
    void add(Region& region, std::size_t bytes, int first, int last) {
        const std::size_t sized = round_up(std::max<std::size_t>(bytes, 256), kAlign);
        region.bytes            = sized;
        items_.push_back({&region, first, last, 0, sized});
    }

    [[nodiscard]] std::size_t pack() {
        for (Item& item : items_) { item.offset = 0; }
        std::ranges::stable_sort(items_, std::ranges::greater{},
                                 [](const Item& item) { return item.bytes; });
        std::size_t total = 0;
        for (std::size_t i = 0; i < items_.size(); ++i) {
            Item& item = items_[i];
            for (bool moved = true; moved;) {
                moved = false;
                for (std::size_t j = 0; j < i; ++j) {
                    const Item& other = items_[j];
                    if (other.first <= item.last && item.first <= other.last &&
                        other.offset < item.offset + item.bytes &&
                        item.offset < other.offset + other.bytes) {
                        item.offset = other.offset + other.bytes;
                        moved       = true;
                    }
                }
            }
            total = std::max(total, item.offset + item.bytes);
        }
        return total;
    }

    void bind(void* base) const {
        for (const Item& item : items_) {
            item.region->p     = static_cast<std::byte*>(base) + item.offset;
            item.region->bytes = item.bytes;
        }
    }

private:
    struct Item {
        Region* region;
        int first, last;
        std::size_t offset;
        std::size_t bytes;
    };

    std::vector<Item> items_;
};

// YaRN RoPE inverse frequencies (ported from models/deepseek_v41/executor.cpp:160-179, matching
// Xing4_1FlashRotaryEmbedding and vLLM DeepseekScalingRotaryEmbedding).
std::vector<float> rope_freq(int dim, float base, std::uint32_t original, float factor,
                             float beta_fast, float beta_slow) {
    std::vector<float> f(std::size_t(dim) / 2);
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = 1.0F / std::pow(base, float(2 * i) / float(dim));
    }
    if (original == 0 || factor <= 1.0F) { return f; }
    const auto corrected = [&](double rotations) {
        return dim * std::log(double(original) / (rotations * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(double(base)));
    };
    const double low  = std::max(std::floor(corrected(beta_fast)), 0.0);
    const double high = std::min(std::ceil(corrected(beta_slow)), double(dim - 1));
    const float span  = float(std::max(high - low, 1e-3));
    for (std::size_t i = 0; i < f.size(); ++i) {
        const float ramp   = std::clamp((float(i) - float(low)) / span, 0.0F, 1.0F);
        const float smooth = 1.0F - ramp;
        f[i]               = f[i] / factor * (1.0F - smooth) + f[i] * smooth;
    }
    return f;
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("xing4_1_flash executor: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

struct PreparedLayer {
    bool is_dense        = false;
    bool is_full_indexer = false;
    int full_idx         = -1; // 0..11 for full indexer layers, -1 for shared
    int moe_idx          = -1; // 0..41 for MoE layers, -1 for dense

    const float* input_norm          = nullptr;
    const float* post_attention_norm = nullptr;

    LinearMatrix q_a, q_b, kv_a_mqa, output;
    LinearMatrix kv_b, k_b, v_b;
    const float* q_a_norm  = nullptr;
    const float* kv_a_norm = nullptr;

    // 1:1 DSA Lightning Indexer (present on the 12 "full" layers only).
    LinearMatrix idx_q_b, idx_k;
    const float* idx_k_norm      = nullptr;
    const float* idx_k_norm_bias = nullptr;
    const float* idx_proj        = nullptr;

    // Dense MLP (layers 0..2).
    LinearMatrix mlp_gate, mlp_up, mlp_down;

    // MoE (layers 3..44).
    const float* router      = nullptr;
    const float* router_bias = nullptr;
    LinearMatrix shared_gate, shared_up, shared_down;
    models::ExpertBankFormats exp;
    std::vector<RpbhInput> gate_up_basis, down_basis;
    struct StqWidths {
        ops::StqExpertWidths gate_up, down;
    };
    std::vector<StqWidths> stq_widths;
    DeviceBuffer exp_tables;
    std::vector<DeviceBuffer> rank_tables;
    std::vector<DeviceBuffer> rank_held;
};

struct KvPlane {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p           = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    std::vector<std::uint32_t> backed;

    KvPlane() = default;
    KvPlane(std::size_t bytes, const KvPagePool* pool) : bytes(bytes) {
        if (pool != nullptr) {
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            p     = owned.p;
        }
    }
    KvPlane(std::size_t owners, std::size_t row, std::size_t pos_bytes, bool growing,
            int device_id)
        : bytes(owners * row), row_bytes(row), position_bytes(pos_bytes), backed(owners, 0) {
        if (growing) {
            region = GrowableRegion(bytes, {.device = device_id});
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            p     = owned.p;
        }
    }
    [[nodiscard]] std::uint64_t backing_bytes() const noexcept {
        return region ? region.mapped_bytes() : bytes;
    }
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    TextConfig cfg;
    cudaStream_t stream = nullptr;

    LinearMatrix token_embedding, output_head;
    const float* final_norm = nullptr;
    std::vector<PreparedLayer> layers;

    int max_t           = 0;
    int max_pairs       = 0;
    int lat_dim         = 0;
    float attn_scale    = 0.13086080F;
    float cos_sin_scale = 1.0F;
    float idx_scale     = 1.0F;

    DeviceBuffer d_freq;
    DeviceBuffer d_ones;

    // Persistent per-sequence caches:
    // - kv_caches[45]:    [S][max_ctx][kv_lora + qk_rope] F16 (per-layer MLA KV latents)
    // - idx_k_caches[12]: [S][max_ctx][index_dim] F16 (full indexer layers ONLY)
    std::unique_ptr<KvPagePool> pages;
    std::vector<KvPlane> kv_caches;
    std::vector<KvPlane> idx_k_caches;

    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> rewind_floors;
    ImageFloors image_floors;
    std::vector<std::uint32_t> verify_widths;
    std::vector<std::uint32_t> verify_seqs;

    // Expert delivery (host / disk) and CPU expert fallback.
    std::unique_ptr<CpuExperts> cpu_experts;
    std::unique_ptr<ExpertDelivery> delivery;
    DeviceBuffer d_cpu_input_buf;
    DeviceBuffer d_sweep_ids;
    DeviceBuffer d_sweep_mask[2];
    std::unique_ptr<PinnedHostBuffer> h_sweep_mask[2];
    cudaEvent_t sweep_bank_done[2]{nullptr, nullptr};
    ExpertDeliveryStats startup_stats{};

    // Prompt spans (block-by-block prefill across multiple chunks with 1-sweep mini-bank reuse).
    std::uint32_t span_capacity = 0, span_tokens = 0;
    bool span_borrow = false;
    DeviceBuffer span_rows;

    // Permanent small workspace buffers.
    DeviceBuffer d_tokens, d_positions, d_sequences;
    DeviceBuffer d_head_in, d_logits_bf16, d_logits_tmp;
    DeviceBuffer d_dequant;
    DeviceBuffer d_guard_bf16, d_guard_scale, d_mat_fixup;
    DeviceBuffer d_moe_x_q8, d_moe_stq_x;

    // Phase-packed elastic workspace (decode footprint vs wide prefill footprint).
    RegionPlan decode_regions, wide_regions;
    DeviceBuffer d_phase_scratch;
    GrowableRegion g_phase_scratch;
    std::size_t dec_phase_bytes = 0, wide_phase_bytes = 0;
    bool phase_elastic = false, phase_wide_mapped = false;

    // Persistent across layers within one call (add_always).
    Region d_h;
    Region d_vis_pos, d_vis_count; // IndexShare carrier (written on full layers, read on shared)
    Region d_norm_bf16, d_norm_f32;
    Region d_moe_guard_scale;
    Region d_router_lg, d_exp_ids, d_exp_wt, d_moe_route, d_mat_act;

    // Attention & Indexer phase regions.
    Region d_q_a, d_q_a_bf16, d_kv_pe;
    Region d_idx_q, d_idx_k, d_idx_w, d_idx_scores, d_idx_ws;
    Region d_q_b, d_q_nope, d_q_pe, d_q_abs, d_q_pack;
    Region d_mla_prompt_ws, d_attn_partial, d_attn_o, d_attn_v, d_attn_bf16, d_attn_out;

    // Dense MLP phase regions.
    Region d_dense_gate, d_dense_up, d_dense_mid, d_dense_out;

    // MoE phase regions.
    Region d_shared_gate, d_shared_up, d_shared_mid, d_shared_f32;
    Region d_moe_gu_out, d_moe_mid_bf16, d_moe_dn_out, d_moe_fixed, d_moe_out_f32;

    // Decode router lookahead scratch (side stream, never affects real routing).
    DeviceBuffer d_la_h, d_la_nf, d_la_rlg, d_la_ids, d_la_wt;
    cudaStream_t la_stream = nullptr;
    cudaEvent_t la_fork    = nullptr;
    cudaEvent_t la_done    = nullptr;
    bool la_stream_en      = true;
    bool la_pending        = false;

    bool use_stream_experts = true;

    // Multi-GPU expert parallelism (if --tensor-parallel).
    std::unique_ptr<ExpertParallelExchange> expert_exchange;
    DeviceBuffer expert_pack, own_ids;
    std::vector<DeviceBuffer> rank_act, rank_route, rank_gu, rank_mid, rank_dn;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> expert_ranges;
    struct ExpertPeer {
        std::unique_ptr<CpuExperts> cpu;
        std::unique_ptr<ExpertDelivery> delivery;
        DeviceBuffer cpu_input;
    };
    std::vector<ExpertPeer> expert_peers;

    // Pinned host staging & sync.
    std::unique_ptr<PinnedHostBuffer> h_meta;
    std::unique_ptr<CudaCompletionEvent> staged;

    // CUDA graphs for decode and verification (T <= 8).
    struct GraphEntry {
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
        bool warmed = false;
    };
    std::map<int, GraphEntry> decode_graphs;
    bool graph_waits = false;

    // Memory accounting & elastic KV floor.
    std::uint64_t kv_bytes_total        = 0;
    std::uint64_t kv_virtual_bytes      = 0;
    std::uint64_t kv_fixed_bytes        = 0;
    bool growing_kv                     = false;
    std::uint32_t base_kv_tokens        = 0;
    std::vector<std::uint32_t> kv_backed_pos;
    std::uint64_t delivery_keep_free    = 160ULL << 20;
    std::uint64_t workspace_bytes_total = 0;

    static constexpr std::size_t kKeepFree      = std::size_t(512) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;

    [[nodiscard]] std::uint32_t verify_drafts() const noexcept { return options.lookup_tokens; }

    struct ExpertInput {
        std::size_t ids = 0, weights = 0, guard = 0, bytes = 0;
    };

    [[nodiscard]] ExpertInput expert_input(int tokens) const {
        const std::size_t pairs = std::size_t(tokens) * cfg.top_k_experts;
        ExpertInput at;
        at.ids     = round_up(std::size_t(tokens) * cfg.hidden_size * 2, kAlign);
        at.weights = at.ids + round_up(pairs * 4, kAlign);
        at.guard   = at.weights + round_up(pairs * 4, kAlign);
        at.bytes   = at.guard + round_up(std::size_t(tokens) * 4, kAlign);
        return at;
    }

    Impl(const Model& m, DeviceContext& dev, ExecutorOptions opts)
        : model(m), device(dev), options(std::move(opts)), cfg(m.config()),
          stream(dev.rank(0).stream) {
        device.activate_rank(0);
        if (options.max_context == 0 || options.prefill_chunk == 0 || options.sequences == 0) {
            throw std::invalid_argument("Xing4.1-Flash executor: invalid options");
        }
        const int max_decode_t =
            std::max<int>(int(options.sequences),
                          std::max<int>(int(options.shared_rows), int(verify_drafts()) + 1));
        max_t         = std::max<int>(int(options.prefill_chunk), std::max(max_decode_t, 8));
        max_pairs     = max_t * int(cfg.top_k_experts);
        lat_dim       = int(cfg.kv_latent_dim());
        attn_scale    = cfg.attention_scale();
        cos_sin_scale = cfg.rope_cos_sin_scale();
        idx_scale     = (1.0F / std::sqrt(float(cfg.index_heads))) *
                        (1.0F / std::sqrt(float(cfg.index_dim)));

        const bool offload = model.expert_residency() != ExpertResidency::Device;
        span_capacity = offload && options.prefill_chunk < options.max_context
                            ? std::min(options.max_context, options.prefill_chunk * kSpanChunks)
                            : 0;

        const auto& tw  = model.weights();
        token_embedding = bind_rows(model, tw.token_embedding, tw.token_basis);
        output_head     = bind_linear(model, tw.output_head);
        final_norm      = fp32_ptr(model, tw.final_norm, cfg.hidden_size);

        layers.resize(cfg.num_hidden_layers);
        int full_count = 0, moe_count = 0;
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const auto& lw       = tw.layers[i];
            auto& pl             = layers[i];
            pl.is_dense          = cfg.is_dense(i);
            pl.is_full_indexer   = cfg.is_full_indexer(i);
            pl.full_idx          = pl.is_full_indexer ? full_count++ : -1;
            pl.moe_idx           = pl.is_dense ? -1 : moe_count++;
            pl.input_norm        = fp32_ptr(model, lw.input_norm, cfg.hidden_size);
            pl.post_attention_norm = fp32_ptr(model, lw.post_attention_norm, cfg.hidden_size);

            pl.q_a       = bind_linear(model, lw.attention.q_a);
            pl.q_a_norm  = fp32_ptr(model, lw.attention.q_a_norm, cfg.q_lora_rank);
            pl.q_b       = bind_linear(model, lw.attention.q_b);
            pl.kv_a_mqa  = bind_linear(model, lw.attention.kv_a_mqa);
            pl.kv_a_norm = fp32_ptr(model, lw.attention.kv_a_norm, cfg.kv_lora_rank);
            if (lw.attention.kv_b) {
                pl.kv_b = bind_rows(model, *lw.attention.kv_b, lw.attention.kv_basis);
            } else {
                pl.k_b = bind_linear(model, *lw.attention.k_b, false);
                pl.v_b = bind_linear(model, *lw.attention.v_b, false);
            }
            pl.output = bind_linear(model, lw.attention.output);

            if (lw.indexer) {
                pl.idx_q_b         = bind_linear(model, lw.indexer->q_b);
                pl.idx_k           = bind_linear(model, lw.indexer->k);
                pl.idx_k_norm      = fp32_ptr(model, lw.indexer->k_norm, cfg.index_dim);
                pl.idx_k_norm_bias = fp32_ptr(model, lw.indexer->k_norm_bias, cfg.index_dim);
                pl.idx_proj        = fp32_ptr(model, lw.indexer->proj,
                                              std::int64_t(cfg.index_heads) * cfg.hidden_size);
            }

            if (pl.is_dense) {
                pl.mlp_gate = bind_linear(model, *lw.mlp_gate);
                pl.mlp_up   = bind_linear(model, *lw.mlp_up);
                pl.mlp_down = bind_linear(model, *lw.mlp_down);
            } else {
                const auto& mw = *lw.moe;
                pl.router      = fp32_ptr(model, mw.router,
                                          std::int64_t(cfg.num_experts) * cfg.hidden_size);
                if (mw.router_bias) {
                    pl.router_bias = fp32_ptr(model, *mw.router_bias, cfg.num_experts);
                }
                pl.shared_gate = bind_linear(model, mw.shared_gate);
                pl.shared_up   = bind_linear(model, mw.shared_up);
                pl.shared_down = bind_linear(model, mw.shared_down);
                if (mw.gate_up_basis) {
                    for (std::size_t r = 0; r < device.size(); ++r) {
                        pl.gate_up_basis.push_back(model.input_basis(*mw.gate_up_basis, r));
                    }
                }
                if (mw.down_basis) {
                    for (std::size_t r = 0; r < device.size(); ++r) {
                        pl.down_basis.push_back(model.input_basis(*mw.down_basis, r));
                    }
                }
                const auto keep_widths = [&] { keep_stq_widths(pl, 0, cfg.num_experts); };
                const auto bank_table  = [&](WeightId gate_up, std::optional<WeightId> up,
                                            WeightId down, std::span<const std::uint32_t> held) {
                    const int e = int(cfg.num_experts), w = int(cfg.moe_intermediate),
                              h = int(cfg.hidden_size);
                    std::vector<const void*> ptrs;
                    if (const auto& bank = model.weight(gate_up).view; models::is_stq_bank(bank)) {
                        ptrs = models::stq_expert_table(pl.exp, bank, model.weight(down).view, e, w,
                                                        h, held);
                        pl.exp.split = up.has_value();
                        keep_widths();
                    } else {
                        const Weight gu = bind_linear(model, gate_up).w,
                                     dn = bind_linear(model, down).w;
                        const auto apart =
                            up ? std::optional(bind_linear(model, *up).w) : std::nullopt;
                        pl.exp.set_banks(gu, apart ? &*apart : nullptr, dn);
                        ptrs = models::expert_table(pl.exp, gu.qdata, apart ? apart->qdata : nullptr,
                                                    dn.qdata, e, w, h, held);
                    }
                    DeviceBuffer table(ptrs.size() * sizeof(void*));
                    table.copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
                    return table;
                };
                if (offload) {
                    const auto& bank = model.expert_banks()[std::size_t(pl.moe_idx)];
                    pl.exp.set_banks(bank);
                } else if (model.expert_parallel()) {
                    const std::size_t nr = device.size();
                    pl.rank_tables.resize(nr);
                    pl.rank_held.resize(nr);
                    for (std::size_t r = 0; r < nr; ++r) {
                        device.activate_rank(r);
                        const auto held = model.experts_held(std::size_t(pl.moe_idx), r);
                        std::vector<std::int32_t> mask(cfg.num_experts, 0);
                        for (const std::uint32_t e : held) { mask[e] = 1; }
                        pl.rank_tables[r] = bank_table(
                            mw.gate_up_shares[r],
                            mw.up_shares.empty() ? std::nullopt : std::optional(mw.up_shares[r]),
                            mw.down_shares[r], held);
                        pl.rank_held[r] = DeviceBuffer(mask.size() * sizeof(std::int32_t));
                        pl.rank_held[r].copy_from_host(mask.data(),
                                                       mask.size() * sizeof(std::int32_t));
                    }
                    device.activate_rank(0);
                } else {
                    std::vector<std::uint32_t> all(cfg.num_experts, 0U);
                    std::iota(all.begin(), all.end(), 0U);
                    pl.exp_tables = bank_table(*mw.gate_up, mw.up, *mw.down, all);
                }
            }
        }

        // Allocate KV caches (45 layers) & Indexer K caches (12 full layers only).
        const std::size_t S = options.sequences;
        const int device_id = device.rank(0).device;
        if (options.kv_page_budget_bytes != 0) {
            pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes, device_id,
                                                 options.sequences, 256);
        }
        const bool force_static_kv = [] {
            const char* e = std::getenv("NINFER_XING_STATIC_KV");
            return e && e[0] == '1';
        }();
        growing_kv = !force_static_kv && !pages && !model.expert_banks().empty() &&
                     !options.expert_cache_bytes && vmm::granularity(device_id) != 0;
        base_kv_tokens = std::min<std::uint32_t>(options.max_context, 1820U);

        const std::size_t kv_pos_b  = std::size_t(lat_dim) * sizeof(__half);
        const std::size_t idx_pos_b = std::size_t(cfg.index_dim) * sizeof(__half);
        const std::size_t kv_row_b  = std::size_t(options.max_context) * kv_pos_b;
        const std::size_t idx_row_b = std::size_t(options.max_context) * idx_pos_b;

        kv_caches.resize(cfg.num_hidden_layers);
        idx_k_caches.resize(std::size_t(full_count));
        if (!growing_kv) {
            for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
                kv_caches[i] = KvPlane(S * kv_row_b, pages.get());
                if (!pages) { kv_bytes_total += S * kv_row_b; }
            }
            for (int i = 0; i < full_count; ++i) {
                idx_k_caches[i] = KvPlane(S * idx_row_b, pages.get());
                if (!pages) { kv_bytes_total += S * idx_row_b; }
            }
            if (pages) {
                for (std::uint32_t o = 0; o < options.sequences; ++o) {
                    for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
                        pages->add(o, kv_caches[i].region, std::size_t(o) * kv_row_b, 1, 0,
                                   kv_pos_b, options.max_context);
                    }
                    for (int i = 0; i < full_count; ++i) {
                        pages->add(o, idx_k_caches[i].region, std::size_t(o) * idx_row_b, 1, 0,
                                   idx_pos_b, options.max_context);
                    }
                }
                pages->require_sequence("Xing4.1-Flash");
                kv_bytes_total += std::uint64_t(pages->pages()) * pages->page_bytes();
            }
            kv_virtual_bytes = kv_bytes_total;
        } else {
            kv_fixed_bytes   = 0;
            kv_virtual_bytes = 0;
            kv_backed_pos.assign(S, base_kv_tokens);
            for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
                kv_caches[i] = KvPlane(S, kv_row_b, kv_pos_b, true, device_id);
                for (std::size_t s = 0; s < S; ++s) {
                    if (!kv_caches[i].region.map(s * kv_row_b,
                                                 std::size_t(base_kv_tokens) * kv_pos_b, stream)) {
                        throw InsufficientMemory(
                            "Xing4.1-Flash: cannot back base elastic MLA KV floor");
                    }
                    kv_caches[i].backed[s] = base_kv_tokens;
                }
                kv_virtual_bytes += S * kv_row_b;
            }
            for (int i = 0; i < full_count; ++i) {
                idx_k_caches[i] = KvPlane(S, idx_row_b, idx_pos_b, true, device_id);
                for (std::size_t s = 0; s < S; ++s) {
                    if (!idx_k_caches[i].region.map(
                            s * idx_row_b, std::size_t(base_kv_tokens) * idx_pos_b, stream)) {
                        throw InsufficientMemory(
                            "Xing4.1-Flash: cannot back base elastic indexer K floor");
                    }
                    idx_k_caches[i].backed[s] = base_kv_tokens;
                }
                kv_virtual_bytes += S * idx_row_b;
            }
            recount_kv_bytes();
        }
        positions.assign(S, 0);
        rewind_floors.assign(S, 0);
        image_floors.assign(S);

        // Upload YaRN RoPE inverse frequencies and constant ones vector.
        const auto rf = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta,
                                  cfg.rope_original_max_position, cfg.rope_factor,
                                  cfg.rope_beta_fast, cfg.rope_beta_slow);
        d_freq = DeviceBuffer(rf.size() * sizeof(float));
        d_freq.copy_from_host(rf.data(), rf.size() * sizeof(float));
        const std::vector<float> ones(std::size_t(max_t), 1.0F);
        d_ones = DeviceBuffer(ones.size() * sizeof(float));
        d_ones.copy_from_host(ones.data(), ones.size() * sizeof(float));

        auto alloc = [&](std::size_t bytes) {
            const std::size_t b = round_up(std::max<std::size_t>(bytes, 256), kAlign);
            workspace_bytes_total += b;
            return DeviceBuffer(b);
        };

        const std::size_t H     = cfg.hidden_size;
        const std::size_t nh    = cfg.num_attention_heads;
        const std::size_t qk_n  = cfg.qk_nope_head_dim;
        const std::size_t qk_r  = cfg.qk_rope_head_dim;
        const std::size_t qk_d  = cfg.qk_head_dim();
        const std::size_t kv_l  = cfg.kv_lora_rank;
        const std::size_t vd    = cfg.v_head_dim;
        const std::size_t q_l   = cfg.q_lora_rank;
        const std::size_t idx_h = cfg.index_heads;
        const std::size_t idx_d = cfg.index_dim;
        const std::size_t top_k = cfg.index_topk;
        const std::size_t width = cfg.moe_intermediate;
        const std::size_t K     = cfg.top_k_experts;

        d_tokens    = alloc(std::size_t(max_t) * 4);
        d_positions = alloc(std::size_t(max_t) * 4);
        d_sequences = alloc(std::size_t(max_t) * 4);

        // d_dequant holds dequantized BF16 kv_b [nh*(qk_n+vd), kv_l] (32 MiB) or wide fallback GEMM.
        const std::size_t kv_b_bf16 = nh * (qk_n + vd) * kv_l * sizeof(__nv_bfloat16);
        d_dequant                   = alloc(std::max<std::size_t>(kv_b_bf16, std::size_t(32) << 20));

        // Guard and matrix fixup scratch (exact max across all tiled & full-chunk projections).
        const std::size_t max_k       = std::max<std::size_t>({H, nh * vd, cfg.intermediate_size, q_l});
        const std::size_t guard_elems = std::max<std::size_t>({
            std::size_t(max_t) * H,
            std::size_t(max_t) * q_l,
            std::size_t(std::min(max_t, kAttnTile)) * (nh * vd),
            std::size_t(std::min(max_t, kDenseTile)) * cfg.intermediate_size,
        });
        d_guard_bf16  = alloc(guard_elems * 2);
        d_guard_scale = alloc(std::size_t(max_t) * 4);

        std::size_t fixup_b = 0;
        const auto scan_fixup = [&](const LinearMatrix& lm, int max_n) {
            if (lm.is_bf16 || lm.is_stq || lm.rows == 0) { return; }
            const int pk = gguf::matrix_padded_k(lm.k);
            if (gguf::has_matrix_kernel(lm.ggml) && lm.rows % 128 == 0 && pk % 512 == 0) {
                fixup_b = std::max(fixup_b, gguf::matrix_fixup_bytes(lm.ggml, lm.rows, max_n, pk));
            }
        };
        scan_fixup(output_head, kLogitTmpChunk);
        for (const auto& pl : layers) {
            scan_fixup(pl.q_a, max_t);
            scan_fixup(pl.q_b, std::min(max_t, kAttnTile));
            scan_fixup(pl.kv_a_mqa, max_t);
            scan_fixup(pl.output, std::min(max_t, kAttnTile));
            if (pl.is_full_indexer) {
                scan_fixup(pl.idx_q_b, max_t);
                scan_fixup(pl.idx_k, max_t);
            }
            if (pl.is_dense) {
                scan_fixup(pl.mlp_gate, std::min(max_t, kDenseTile));
                scan_fixup(pl.mlp_up, std::min(max_t, kDenseTile));
                scan_fixup(pl.mlp_down, std::min(max_t, kDenseTile));
            } else {
                scan_fixup(pl.shared_gate, max_t);
                scan_fixup(pl.shared_up, max_t);
                scan_fixup(pl.shared_down, max_t);
            }
        }
        d_mat_fixup = alloc(fixup_b);

        // Compute activation scratch requirements for decode vs wide calls.
        const auto calc_act_bytes = [&](int t_lim) {
            std::size_t b = gguf::vector_activation_bytes(int(max_k), t_lim);
            const int p_lim = t_lim * int(K);
            b = std::max(b, gguf::vector_activation_bytes(int(width), p_lim));
            const auto add_mat = [&](const LinearMatrix& lm, int n_lim) {
                if (lm.is_bf16 || lm.is_stq || lm.rows == 0) { return; }
                const int pk = gguf::matrix_padded_k(lm.k);
                if (gguf::has_matrix_kernel(lm.ggml) && lm.rows % 128 == 0 && pk % 512 == 0) {
                    b = std::max(b, gguf::matrix_activation_bytes(pk, n_lim));
                }
            };
            add_mat(output_head, std::min(t_lim, kLogitTmpChunk));
            for (const auto& pl : layers) {
                add_mat(pl.q_a, t_lim);
                add_mat(pl.q_b, std::min(t_lim, kAttnTile));
                add_mat(pl.kv_a_mqa, t_lim);
                add_mat(pl.output, std::min(t_lim, kAttnTile));
                if (pl.is_full_indexer) {
                    add_mat(pl.idx_q_b, t_lim);
                    add_mat(pl.idx_k, t_lim);
                }
                if (pl.is_dense) {
                    add_mat(pl.mlp_gate, std::min(t_lim, kDenseTile));
                    add_mat(pl.mlp_up, std::min(t_lim, kDenseTile));
                    add_mat(pl.mlp_down, std::min(t_lim, kDenseTile));
                } else {
                    add_mat(pl.shared_gate, t_lim);
                    add_mat(pl.shared_up, t_lim);
                    add_mat(pl.shared_down, t_lim);
                    if (pl.exp.any_stq()) {
                        std::size_t need = 0;
                        if (pl.exp.gu_is_stq() && !pl.gate_up_basis.empty()) {
                            need += ops::stq_expert_input_bytes(t_lim, int(H), pl.gate_up_basis[0]);
                        }
                        if (pl.exp.dn_is_stq() && !pl.down_basis.empty()) {
                            need += ops::stq_expert_input_bytes(p_lim, int(width), pl.down_basis[0]);
                        }
                        b = std::max(b, need);
                    }
                    if (!pl.exp.gu_is_stq() && pl.exp.gate_up_format != QType::BF16 &&
                        gguf::moe_matrix_supported(pl.exp.gate_up_type,
                                                   int(pl.exp.split ? width : 2 * width), int(H),
                                                   true, options.nvfp4_a4)) {
                        b = std::max(b, gguf::moe_matrix_activation_bytes(int(H), p_lim));
                    }
                    if (!pl.exp.dn_is_stq() && pl.exp.down_format != QType::BF16 &&
                        gguf::moe_matrix_supported(pl.exp.down_type, int(H), int(width), true,
                                                   options.nvfp4_a4)) {
                        b = std::max(b, gguf::moe_matrix_activation_bytes(int(width), p_lim));
                    }
                }
            }
            return b;
        };

        const int decode_t          = std::min(max_t, kMaxDecodeGraphT);
        const int decode_pairs      = decode_t * int(K);
        const int attn_t_wide       = std::min(max_t, kAttnTile);
        const int attn_t_dec        = std::min(decode_t, kAttnTile);
        const int dense_t_wide      = std::min(max_t, kDenseTile);
        const int dense_t_dec       = std::min(decode_t, kDenseTile);
        const int idx_score_t_wide  = std::min(max_t, kernels::kIndexerPromptBatch);
        const int idx_score_t_dec   = std::min(decode_t, kernels::kIndexerPromptBatch);
        const std::size_t act_wide  = calc_act_bytes(max_t);
        const std::size_t act_dec   = calc_act_bytes(decode_t);

        const auto add_always = [&](Region& r, std::size_t wide_b, std::size_t dec_b) {
            wide_regions.add(r, wide_b, 0, 39);
            decode_regions.add(r, dec_b, 0, 39);
        };
        const auto add_phase = [&](Region& r, std::size_t wide_b, std::size_t dec_b, int first,
                                   int last) {
            wide_regions.add(r, wide_b, first, last);
            decode_regions.add(r, dec_b, first, last);
        };

        // Persistent across all 45 layers within a single call.
        add_always(d_h, std::size_t(max_t) * H * 4, std::size_t(decode_t) * H * 4);
        add_always(d_vis_pos, std::size_t(max_t) * top_k * 4, std::size_t(decode_t) * top_k * 4);
        add_always(d_vis_count, std::size_t(max_t) * 4, std::size_t(decode_t) * 4);
        add_always(d_norm_bf16, std::size_t(max_t) * H * 2, std::size_t(decode_t) * H * 2);
        add_always(d_norm_f32, std::size_t(max_t) * H * 4, std::size_t(decode_t) * H * 4);
        add_always(d_moe_guard_scale, std::size_t(max_t) * 4, std::size_t(decode_t) * 4);
        add_always(d_router_lg, std::size_t(max_t) * cfg.num_experts * 4,
                   std::size_t(decode_t) * cfg.num_experts * 4);
        add_always(d_exp_ids, std::size_t(max_pairs) * 4, std::size_t(decode_pairs) * 4);
        add_always(d_exp_wt, std::size_t(max_pairs) * 4, std::size_t(decode_pairs) * 4);
        add_always(d_moe_route, gguf::moe_routing_bytes(int(cfg.num_experts), max_pairs),
                   gguf::moe_routing_bytes(int(cfg.num_experts), decode_pairs));
        add_always(d_mat_act, act_wide, act_dec);

        // Attention + Indexer phases (0..14).
        add_phase(d_q_a, std::size_t(max_t) * q_l * 4, std::size_t(decode_t) * q_l * 4, 0, 2);
        add_phase(d_q_a_bf16, std::size_t(max_t) * q_l * 2, std::size_t(decode_t) * q_l * 2, 1, 13);
        add_phase(d_kv_pe, std::size_t(max_t) * lat_dim * 4, std::size_t(decode_t) * lat_dim * 4,
                  1, 2);
        add_phase(d_idx_q, std::size_t(max_t) * idx_h * idx_d * 4,
                  std::size_t(decode_t) * idx_h * idx_d * 4, 2, 4);
        add_phase(d_idx_k, std::size_t(max_t) * idx_d * 4, std::size_t(decode_t) * idx_d * 4, 2, 3);
        add_phase(d_idx_w, std::size_t(max_t) * idx_h * 4, std::size_t(decode_t) * idx_h * 4, 2, 4);
        add_phase(d_idx_scores, std::size_t(idx_score_t_wide) * options.max_context * 4,
                  std::size_t(idx_score_t_dec) * options.max_context * 4, 3, 4);
        add_phase(d_idx_ws,
                  max_t > kSplitTokens ? kernels::indexer_prompt_scores_bytes(int(idx_h), int(idx_d))
                                       : 256,
                  256, 3, 4);

        add_phase(d_q_b, std::size_t(attn_t_wide) * nh * qk_d * 4,
                  std::size_t(attn_t_dec) * nh * qk_d * 4, 5, 6);
        add_phase(d_q_nope, std::size_t(attn_t_wide) * nh * qk_n * 2,
                  std::size_t(attn_t_dec) * nh * qk_n * 2, 6, 8);
        add_phase(d_q_pe, std::size_t(attn_t_wide) * nh * qk_r * 4,
                  std::size_t(attn_t_dec) * nh * qk_r * 4, 6, 8);
        add_phase(d_q_abs, std::size_t(attn_t_wide) * nh * kv_l * 4,
                  std::size_t(attn_t_dec) * nh * kv_l * 4, 7, 8);
        add_phase(d_q_pack, std::size_t(attn_t_wide) * nh * lat_dim * 2,
                  std::size_t(attn_t_dec) * nh * lat_dim * 2, 8, 10);
        add_phase(d_mla_prompt_ws,
                  max_t > kSplitTokens
                      ? kernels::mla_prompt_attention_bytes(int(nh), int(kv_l), int(qk_r),
                                                            int(top_k))
                      : 256,
                  256, 9, 10);
        add_phase(d_attn_partial,
                  kernels::mla_attention_workspace_floats(kSplitTokens, int(nh), int(kv_l),
                                                          attention_splits()) *
                      4,
                  kernels::mla_attention_workspace_floats(kSplitTokens, int(nh), int(kv_l),
                                                          attention_splits()) *
                      4,
                  9, 10);
        add_phase(d_attn_o, std::size_t(attn_t_wide) * nh * kv_l * 2,
                  std::size_t(attn_t_dec) * nh * kv_l * 2, 9, 11);
        add_phase(d_attn_v, std::size_t(attn_t_wide) * nh * vd * 4,
                  std::size_t(attn_t_dec) * nh * vd * 4, 11, 12);
        add_phase(d_attn_bf16, std::size_t(attn_t_wide) * nh * vd * 2,
                  std::size_t(attn_t_dec) * nh * vd * 2, 12, 13);
        add_phase(d_attn_out, std::size_t(attn_t_wide) * H * 4, std::size_t(attn_t_dec) * H * 4,
                  13, 14);

        // Dense MLP phase (20..23).
        const std::size_t dense = cfg.intermediate_size, shared = cfg.shared_intermediate();
        add_phase(d_dense_gate, std::size_t(dense_t_wide) * dense * 4,
                  std::size_t(dense_t_dec) * dense * 4, 20, 21);
        add_phase(d_dense_up, std::size_t(dense_t_wide) * dense * 4,
                  std::size_t(dense_t_dec) * dense * 4, 20, 21);
        add_phase(d_dense_mid, std::size_t(dense_t_wide) * dense * 2,
                  std::size_t(dense_t_dec) * dense * 2, 21, 22);
        add_phase(d_dense_out, std::size_t(dense_t_wide) * H * 4, std::size_t(dense_t_dec) * H * 4,
                  22, 23);

        // MoE phase (30..38).
        const std::size_t stq_dec_state =
            ops::detail::stq_decode_state_bytes(int(H), int(width), decode_t, int(K));
        add_phase(d_shared_gate, std::size_t(max_t) * shared * 4,
                  std::size_t(decode_t) * shared * 4, 30, 38);
        add_phase(d_shared_up, std::size_t(max_t) * shared * 4, std::size_t(decode_t) * shared * 4,
                  30, 38);
        add_phase(d_shared_mid, std::size_t(max_t) * shared * 2, std::size_t(decode_t) * shared * 2,
                  30, 38);
        add_phase(d_shared_f32, std::size_t(max_t) * H * 4, std::size_t(decode_t) * H * 4, 30, 38);
        add_phase(d_moe_gu_out,
                  std::max(std::size_t(max_pairs) * 2 * width * 4, stq_dec_state),
                  std::max(std::size_t(decode_pairs) * 2 * width * 4, stq_dec_state), 31, 34);
        add_phase(d_moe_mid_bf16, std::size_t(max_pairs) * width * 2,
                  std::size_t(decode_pairs) * width * 2, 31, 34);
        add_phase(d_moe_dn_out, std::size_t(max_pairs) * H * 4, std::size_t(decode_pairs) * H * 4,
                  31, 34);
        add_phase(d_moe_fixed, std::size_t(max_t) * H * 8, std::size_t(decode_t) * H * 8, 31, 35);
        add_phase(d_moe_out_f32, std::size_t(max_t) * H * 4, std::size_t(decode_t) * H * 4, 35, 38);

        const std::size_t wide_peak = wide_regions.pack();
        const std::size_t dec_peak  = decode_regions.pack();
        const bool want_elastic_phase = [] {
            const char* e = std::getenv("NINFER_XING_ELASTIC_WORKSPACE");
            return !(e && e[0] == '0');
        }();
        const std::size_t gran = vmm::granularity(device_id);
        if (want_elastic_phase && growing_kv && offload && gran > 0 &&
            wide_peak > dec_peak + (8ULL << 20)) {
            dec_phase_bytes  = round_up(dec_peak, gran);
            wide_phase_bytes = round_up(wide_peak, gran);
            g_phase_scratch  = GrowableRegion(wide_phase_bytes, {.device = device_id});
            if (g_phase_scratch.map(0, dec_phase_bytes)) {
                phase_elastic     = true;
                phase_wide_mapped = false;
                workspace_bytes_total += dec_phase_bytes;
                decode_regions.bind(g_phase_scratch.data());
                std::fprintf(stderr,
                             "xing4_1_flash: elastic wide workspace enabled (decode=%.1f MiB, "
                             "wide=%.1f MiB, lent=%.1f MiB)\n",
                             double(dec_phase_bytes) / 1048576.0,
                             double(wide_phase_bytes) / 1048576.0,
                             double(wide_phase_bytes - dec_phase_bytes) / 1048576.0);
            } else {
                g_phase_scratch = {};
            }
        }
        if (!phase_elastic) {
            d_phase_scratch = alloc(wide_peak);
            wide_regions.bind(d_phase_scratch.p);
        }

        d_head_in     = alloc(std::size_t(kMaxLogitRows) * H * 2);
        d_logits_bf16 = alloc(std::size_t(kMaxLogitRows) * cfg.vocab_size * 2);
        if (!output_head.is_bf16 && !output_head.is_stq) {
            d_logits_tmp = alloc(std::size_t(kLogitTmpChunk) * cfg.vocab_size * 4);
        }
        d_moe_x_q8 = alloc(gguf::vector_activation_bytes(int(H), ops::detail::kStqDecodeTokens));
        {
            std::size_t stq_dec_in = 0;
            for (const PreparedLayer& pl : layers) {
                if (pl.exp.gu_is_stq() && !pl.gate_up_basis.empty()) {
                    stq_dec_in = std::max(
                        stq_dec_in, ops::stq_expert_input_bytes(ops::detail::kStqDecodeTokens,
                                                                int(H), pl.gate_up_basis[0]));
                }
            }
            if (stq_dec_in > 0) { d_moe_stq_x = alloc(stq_dec_in); }
        }
        {
            const char* e_st   = std::getenv("NINFER_XING_STREAM_EXPERTS");
            use_stream_experts = !(e_st && e_st[0] == '0');
            std::fprintf(stderr, "xing4_1_flash: ampere-native decode (stream_experts=%d)\n",
                         int(use_stream_experts));
        }

        h_meta = std::make_unique<PinnedHostBuffer>(std::size_t(staging_tokens()) * 3 *
                                                    sizeof(std::int32_t));
        staged = std::make_unique<CudaCompletionEvent>(device);

        if (device.size() > 1) {
            const std::size_t nr      = device.size();
            expert_pack               = alloc(expert_input(max_t).bytes);
            own_ids                   = alloc(std::size_t(max_pairs) * 4);
            const bool waits_in_graph = options.cuda_graphs && offload;
            expert_exchange           = std::make_unique<ExpertParallelExchange>(
                device, expert_input(max_t).bytes, std::size_t(max_t) * H * 8, false,
                waits_in_graph);
            workspace_bytes_total += expert_exchange->device_bytes(0);
            rank_act.resize(nr);
            rank_route.resize(nr);
            rank_gu.resize(nr);
            rank_mid.resize(nr);
            rank_dn.resize(nr);
            for (std::size_t r = 1; r < nr; ++r) {
                device.activate_rank(r);
                rank_act[r]   = DeviceBuffer(act_wide);
                rank_route[r] = DeviceBuffer(gguf::moe_routing_bytes(int(cfg.num_experts), max_pairs));
                rank_gu[r]    = DeviceBuffer(
                    std::max(std::size_t(max_pairs) * 2 * width * 4, stq_dec_state));
                rank_mid[r]   = DeviceBuffer(std::size_t(max_pairs) * width * 2);
                rank_dn[r]    = DeviceBuffer(std::size_t(max_pairs) * H * 4);
            }
            device.activate_rank(0);
        }
        if (!offload) { require_launch_reserve(); }
        if (offload) {
            try {
                plan_delivery();
            } catch (...) {
                release_expert_peers();
                throw;
            }
        }
        if (delivery && delivery->mini_bank_slots() > 0) {
            d_sweep_ids = alloc(std::size_t(max_pairs) * 4);
            for (std::size_t k = 0; k < 2; ++k) {
                d_sweep_mask[k] = alloc(std::size_t(cfg.num_experts) * 4);
                h_sweep_mask[k] =
                    std::make_unique<PinnedHostBuffer>(std::size_t(cfg.num_experts) * 4);
                std::memset(h_sweep_mask[k]->data(), 0, std::size_t(cfg.num_experts) * 4);
                check_cuda(cudaEventCreateWithFlags(&sweep_bank_done[k], cudaEventDisableTiming),
                           "sweep event");
            }
        }
    }

    ~Impl() {
        if (la_stream) { (void)cudaStreamSynchronize(la_stream); }
        if (la_fork) { (void)cudaEventDestroy(la_fork); }
        if (la_done) { (void)cudaEventDestroy(la_done); }
        if (la_stream) { (void)cudaStreamDestroy(la_stream); }
        for (auto& ev : sweep_bank_done) {
            if (ev) { (void)cudaEventDestroy(ev); }
        }
        decode_graphs.clear();
        release_expert_peers();
        delivery.reset();
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void release_expert_peers() noexcept {
        for (std::size_t r = 1; r < expert_peers.size(); ++r) {
            RankBinding bind(device, r);
            (void)cudaStreamSynchronize(device.rank(r).stream);
            expert_peers[r].delivery.reset();
            expert_peers[r].cpu.reset();
            expert_peers[r].cpu_input = DeviceBuffer();
        }
        expert_peers.clear();
    }

    static void keep_stq_widths(PreparedLayer& pl, std::uint32_t first, std::uint32_t last) {
        if (!pl.exp.any_stq()) { return; }
        if (pl.exp.gu_is_stq() && (pl.exp.split || pl.gate_up_basis.empty())) {
            throw std::invalid_argument(
                "Xing4.1-Flash STQ gate_up experts need joined gate+up rows and RPBH tables");
        }
        if (pl.exp.dn_is_stq() && pl.down_basis.empty()) {
            throw std::invalid_argument("Xing4.1-Flash STQ down experts need down RPBH tables");
        }
        const auto of = [&](const std::vector<QType>& formats) {
            if (formats.empty()) { return ops::StqExpertWidths{}; }
            return ops::StqExpertWidths(std::span(formats).subspan(first, last - first));
        };
        pl.stq_widths.push_back({of(pl.exp.stq_gate_up), of(pl.exp.stq_down)});
    }

    [[nodiscard]] std::vector<ExpertDeliveryLayer> delivery_sources(std::uint32_t first,
                                                                    std::uint32_t last) const {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.expert_banks()) {
            const auto& all = bank.delivery.experts;
            sources.push_back({{all.begin() + first, all.begin() + last}, bank.delivery.aliases});
        }
        return sources;
    }

    [[nodiscard]] static std::uint64_t slot_bytes(std::span<const ExpertDeliveryLayer> blocks) {
        std::uint64_t bytes = 0;
        for (const auto& block : blocks) {
            for (const auto& expert : block.experts) {
                for (const auto& blob : expert) {
                    bytes += round_up(std::size_t(blob.bytes + blob.zero_tail), kAlign);
                }
            }
        }
        return bytes;
    }

    void size_expert_ranges() {
        std::vector<double> shares = options.expert_split;
        if (shares.empty()) {
            std::vector<double> room;
            for (const std::uint64_t free : rank_free_bytes(device)) {
                room.push_back(options.expert_cache_bytes ? double(*options.expert_cache_bytes)
                               : free > kKeepFree         ? double(free - kKeepFree)
                                                          : 0.0);
            }
            shares = rank_delivery_shares(device, room,
                                          double(slot_bytes(delivery_sources(0, cfg.num_experts))));
        }
        if (shares.size() != device.size()) {
            throw std::invalid_argument("expert parallelism needs one share per device rank");
        }
        auto ends = split_experts(cfg.num_experts, shares);
        for (std::size_t r = 1; r < device.size(); ++r) {
            ends[r] = std::max<std::uint64_t>(ends[r], r);
        }
        for (std::size_t r = 0; r < device.size(); ++r) {
            expert_ranges.emplace_back(std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]));
        }
    }

    void plan_delivery() {
        std::vector<CpuExpertLayer> cpu_layers;
        std::vector<std::pair<RpbhInput, std::shared_ptr<const ops::StqCpuBasis>>> cpu_bases;
        const int H = int(cfg.hidden_size), width = int(cfg.moe_intermediate);
        for (const auto& bank : model.expert_banks()) {
            cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                  std::int64_t(bank.gate_up_row_bytes),
                                  std::int64_t(bank.down_row_bytes), bank.split, bank.up_type,
                                  std::int64_t(bank.up_row_bytes)});
            if (!is_stq(bank.gate_up_type)) { continue; }
            const PreparedLayer& pl = layers[cfg.dense_layers + cpu_layers.size() - 1];
            const RpbhInput& basis  = pl.down_basis.front();
            if (!ops::stq_cpu_supported(bank.down_type, width, basis)) { continue; }
            auto found = std::ranges::find(cpu_bases, basis, [](const auto& b) { return b.first; });
            if (found == cpu_bases.end()) {
                cpu_bases.emplace_back(basis, std::make_shared<ops::StqCpuBasis>(basis, width));
                found = cpu_bases.end() - 1;
            }
            CpuExpertLayer& cpu = cpu_layers.back();
            cpu.down_basis      = found->second;
            for (std::size_t e = 0; e < bank.down_formats.size(); ++e) {
                const QType up = bank.gate_up_formats[e], down = bank.down_formats[e];
                cpu.stq_gate_up.push_back(
                    {up, ops::stq_expert_factor(up, H, pl.gate_up_basis.front())});
                cpu.stq_down.push_back({down, ops::stq_expert_factor(down, width, basis)});
            }
        }
        const std::size_t ranks = device.size();
        if (ranks > 1) { size_expert_ranges(); }
        for (std::size_t r = 0; r < ranks; ++r) {
            RankBinding bind(device, r);
            const auto [first, last] = expert_range(r);
            for (PreparedLayer& pl : layers) {
                if (!pl.is_dense) { keep_stq_widths(pl, first, last); }
            }
        }
        const bool cpu_share = (!options.expert_dma_share || *options.expert_dma_share < 1.0F) &&
                               std::ranges::any_of(cpu_layers, [&](const CpuExpertLayer& layer) {
                                   return CpuExperts::computes(layer, H, width);
                               });
        const std::vector<std::uint32_t> threads =
            ranks > 1 ? shared_pool_threads(std::uint32_t(ranks), options.expert_cpu_threads)
                      : std::vector<std::uint32_t>{options.expert_cpu_threads};
        const auto give_cpu = [&](std::size_t r, ExpertCpuOptions& to,
                                  std::unique_ptr<CpuExperts>& cpu, DeviceBuffer& input) {
            if (!cpu_share || (ranks > 1 && threads[r] == 0)) { return; }
            const auto [first, last]        = expert_range(r);
            std::vector<CpuExpertLayer> own = cpu_layers;
            for (CpuExpertLayer& layer : own) {
                for (auto* rows : {&layer.stq_gate_up, &layer.stq_down}) {
                    if (rows->empty()) { continue; }
                    *rows = {rows->begin() + first, rows->begin() + last};
                }
            }
            cpu              = std::make_unique<CpuExperts>(std::move(own), H, width,
                                                            int(cfg.top_k_experts));
            to.products      = cpu.get();
            to.input_bytes   = cpu->input_bytes();
            to.product_bytes = cpu->product_bytes();
            to.threads       = threads[r];
            to.first_core =
                std::accumulate(threads.begin(), threads.begin() + std::ptrdiff_t(r), 0U);
            to.balance = !options.expert_dma_share;
            if (options.expert_dma_share) { to.share = 1.0 - double(*options.expert_dma_share); }
            input = DeviceBuffer(round_up(cpu->input_bytes(), kAlign));
            if (r == 0) { workspace_bytes_total += input.bytes; }
        };

        std::uint32_t mini_bank = ranks == 1 ? 64 : 0;
        if (const char* env = std::getenv("NINFER_XING_MINI_BANK"); env && env[0]) {
            const long value = std::strtol(env, nullptr, 10);
            if (value != 0 && (value < 16 || value > 256)) {
                throw std::invalid_argument("NINFER_XING_MINI_BANK takes 0 or 16..256 slots");
            }
            mini_bank = std::uint32_t(value);
        }
        if (mini_bank != 0 && ranks != 1) {
            throw std::invalid_argument("NINFER_XING_MINI_BANK requires one device");
        }
        ExpertDeliveryOptions common;
        common.pair_capacity       = std::uint32_t(max_t) * cfg.top_k_experts;
        common.top_k               = cfg.top_k_experts;
        common.bank_slots          = mini_bank;
        common.decode_scratch_bank = mini_bank != 0;
        if (const char* env = std::getenv("NINFER_DECODE_SCRATCH"); env && env[0]) {
            common.decode_scratch_bank = env[0] != '0';
        }
        if (common.decode_scratch_bank) {
            common.tier.every            = 1U;
            common.tier.swaps            = 0U;
            common.tier.decay            = 0.95F;
            common.tier.gain_ratio       = 1.20F;
            common.tier.min_gain         = 1.50F;
            common.tier.min_count        = 1.0F;
            common.tier.seed_scale       = 0.05F;
            common.tier.decay_only_score = true;
        }
        {
            const auto env_u = [](const char* name, std::uint32_t def, std::uint32_t lo,
                                  std::uint32_t hi) {
                if (const char* e = std::getenv(name); e && e[0]) {
                    char* end             = nullptr;
                    const unsigned long v = std::strtoul(e, &end, 10);
                    if (end != e) { return std::uint32_t(std::clamp<unsigned long>(v, lo, hi)); }
                }
                return def;
            };
            const auto env_f = [](const char* name, float def, float lo, float hi) {
                if (const char* e = std::getenv(name); e && e[0]) {
                    char* end     = nullptr;
                    const float v = std::strtof(e, &end);
                    if (end != e && std::isfinite(v)) { return std::clamp(v, lo, hi); }
                }
                return def;
            };
            common.tier.every      = env_u("NINFER_TIER_EVERY", common.tier.every, 0U, 64U);
            common.tier.swaps      = env_u("NINFER_TIER_SWAPS", common.tier.swaps, 0U, 512U);
            common.tier.decay      = env_f("NINFER_TIER_DECAY", common.tier.decay, 0.50F, 0.999F);
            common.tier.gain_ratio = env_f("NINFER_TIER_GAIN_RATIO", common.tier.gain_ratio, 1.0F, 4.0F);
            common.tier.min_gain   = env_f("NINFER_TIER_MIN_GAIN", common.tier.min_gain, 0.0F, 16.0F);
            common.tier.seed_scale = env_f("NINFER_TIER_SEED_SCALE", common.tier.seed_scale, 0.0F, 2.0F);
        }
        common.cache_bytes     = options.expert_cache_bytes;
        common.disk            = options.expert_disk;
        common.keep_free_bytes = 160ULL << 20;
        if (const char* env = std::getenv("NINFER_XING_KEEP_FREE_MIB"); env && env[0]) {
            const unsigned long long mib = std::strtoull(env, nullptr, 10);
            if (mib >= 64 && mib <= 4096) { common.keep_free_bytes = std::uint64_t(mib) << 20; }
        }
        delivery_keep_free  = common.keep_free_bytes;
        common.device_waits = options.cuda_graphs;

        for (std::size_t r = 1; r < ranks; ++r) {
            RankBinding bind(device, r);
            if (expert_peers.empty()) { expert_peers.resize(ranks); }
            ExpertPeer& peer          = expert_peers[r];
            ExpertDeliveryOptions own = common;
            const auto [first, last]  = expert_range(r);
            give_cpu(r, own.cpu, peer.cpu, peer.cpu_input);
            own.residents = expert_residents(model.storage_stats().device_bytes(r));
            peer.delivery = std::make_unique<ExpertDelivery>(device.rank(r), model.expert_files(),
                                                             delivery_sources(first, last), own);
        }

        const auto [first, last] = expert_range(0);
        auto sources             = delivery_sources(first, last);
        common.elastic = (growing_kv || span_capacity != 0) && !options.expert_cache_bytes &&
                         vmm::granularity(device.rank(0).device) != 0;
        give_cpu(0, common.cpu, cpu_experts, d_cpu_input_buf);
        common.residents = expert_residents(model.storage_stats().device_bytes(0));
        span_tokens      = plan_span(common.elastic, sources);
        span_borrow      = common.elastic && span_tokens != 0;
        if (span_tokens != 0 && !span_borrow) {
            span_rows = DeviceBuffer(round_up(span_layout(span_tokens).bytes, kAlign));
            workspace_bytes_total += span_rows.bytes;
        }
        delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                    std::move(sources), common);

        if (delivery && delivery->lookahead_enabled()) {
            auto alloc = [&](std::size_t bytes) {
                const std::size_t b = round_up(bytes, kAlign);
                workspace_bytes_total += b;
                return DeviceBuffer(b);
            };
            const std::size_t la_t = std::size_t(kMaxDecodeGraphT);
            const std::size_t la_H = cfg.hidden_size;
            d_la_h                 = alloc(la_t * la_H * 4);
            d_la_nf                = alloc(la_t * la_H * 4);
            d_la_rlg               = alloc(la_t * cfg.num_experts * 4);
            d_la_ids               = alloc(la_t * 24 * 4);
            d_la_wt                = alloc(la_t * 24 * 4);
            if (const char* e = std::getenv("NINFER_XING_LA_STREAM")) { la_stream_en = (e[0] != '0'); }
            if (la_stream_en) {
                int least_prio = 0, greatest_prio = 0;
                if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess &&
                    least_prio != greatest_prio) {
                    check_cuda(cudaStreamCreateWithPriority(&la_stream, cudaStreamNonBlocking,
                                                            least_prio),
                               "create la_stream");
                } else {
                    check_cuda(cudaStreamCreateWithFlags(&la_stream, cudaStreamNonBlocking),
                               "create la_stream");
                }
                check_cuda(cudaEventCreateWithFlags(&la_fork, cudaEventDisableTiming), "la_fork");
                check_cuda(cudaEventCreateWithFlags(&la_done, cudaEventDisableTiming), "la_done");
            }
        }
    }

    std::uint64_t free_device_bytes(const char* what) {
        std::size_t free_b = 0, total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), what);
        return free_b;
    }

    std::uint64_t lend_from_cache(std::uint64_t bytes) {
        if (!delivery || !growing_kv || bytes == 0) { return 0; }
        return delivery->shrink_cache(bytes);
    }

    void give_back_cache() {
        if (delivery && growing_kv) { (void)delivery->grow_cache(); }
    }

    void ensure_wide_phase_scratch(bool want_wide) {
        if (!phase_elastic || want_wide == phase_wide_mapped) { return; }
        check_cuda(ninfer::wait_for_stream(stream), "wide phase scratch sync");
        if (want_wide) {
            const std::uint64_t need = wide_phase_bytes - dec_phase_bytes;
            bool ok                  = false;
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
                throw std::runtime_error("xing4_1_flash: failed to map elastic wide workspace");
            }
            phase_wide_mapped = true;
            wide_regions.bind(g_phase_scratch.data());
        } else {
            g_phase_scratch.unmap(dec_phase_bytes, wide_phase_bytes - dec_phase_bytes);
            phase_wide_mapped = false;
            decode_regions.bind(g_phase_scratch.data());
            if (delivery) { (void)delivery->grow_cache(); }
        }
    }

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

    struct SweepScope {
        Impl& impl;
        bool open;
        SweepScope(Impl& i, bool active) : impl(i), open(active) {}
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

    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> expert_range(std::size_t r) const {
        return expert_ranges.empty() ? std::pair<std::uint32_t, std::uint32_t>{0, cfg.num_experts}
                                     : expert_ranges[r];
    }

    template <class Visit>
    void for_deliveries(Visit&& visit) const {
        if (!delivery) { return; }
        for (std::size_t r = 0; r < std::max<std::size_t>(expert_peers.size(), 1); ++r) {
            const auto [first, last] = expert_range(r);
            visit(r, r == 0 ? *delivery : *expert_peers[r].delivery, first, last);
        }
    }

    [[nodiscard]] std::uint32_t staging_tokens() const {
        return std::max(std::uint32_t(max_t), span_capacity);
    }

    // Span buffer layout: carries hidden states, tokens, positions, bit-exact IndexShare
    // selections (span_vis_pos/span_vis_count), and 1-sweep MoE capture arrays across chunks.
    struct SpanLayout {
        std::size_t tokens = 0, positions = 0;
        std::size_t vis_pos = 0, vis_count = 0;
        std::size_t moe_ids = 0, moe_wt = 0, moe_in = 0, moe_guard = 0, moe_fixed = 0;
        std::size_t shared_f32 = 0;
        std::size_t bytes      = 0;
    };

    [[nodiscard]] SpanLayout span_layout(std::size_t n) const {
        SpanLayout at;
        at.tokens    = round_up(n * cfg.hidden_size * sizeof(float), kAlign);
        at.positions = at.tokens + round_up(n * sizeof(std::int32_t), kAlign);
        at.vis_pos   = at.positions + round_up(n * sizeof(std::int32_t), kAlign);
        at.vis_count = at.vis_pos + round_up(n * cfg.index_topk * sizeof(std::int32_t), kAlign);
        std::size_t end = at.vis_count + round_up(n * sizeof(std::int32_t), kAlign);
        if (device.size() == 1 && model.expert_residency() != ExpertResidency::Device) {
            const std::size_t pairs = n * cfg.top_k_experts;
            at.moe_ids              = round_up(end, kAlign);
            at.moe_wt               = at.moe_ids + round_up(pairs * sizeof(std::int32_t), kAlign);
            at.moe_in               = at.moe_wt + round_up(pairs * sizeof(float), kAlign);
            at.moe_guard            = at.moe_in + round_up(n * cfg.hidden_size * 2, kAlign);
            at.moe_fixed            = at.moe_guard + round_up(n * sizeof(float), kAlign);
            at.shared_f32           = at.moe_fixed + round_up(n * cfg.hidden_size * 8, kAlign);
            end                     = at.shared_f32 + round_up(n * cfg.hidden_size * 4, kAlign);
        }
        at.bytes = end;
        return at;
    }

    [[nodiscard]] std::uint32_t plan_span(bool elastic,
                                          std::span<const ExpertDeliveryLayer> served) const {
        if (span_capacity == 0) { return 0; }
        std::size_t free = 0, total = 0;
        check_cuda(cudaMemGetInfo(&free, &total), "free memory");
        std::uint64_t bank = 0;
        struct Bank {
            const ExpertDeliveryLayer& delivery;
        };
        std::vector<Bank> banks;
        for (const auto& block : served) {
            banks.push_back({block});
            bank = std::max(bank, all_expert_bytes(std::span(&banks.back(), 1)));
        }
        const std::uint64_t fixed = kKeepFree + 2 * bank + options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return 0; }
        const PromptSpanMemory memory =
            span_memory(elastic, options.expert_cache_bytes, free - fixed, all_expert_bytes(banks));
        const std::uint32_t max_chunks =
            std::max<std::uint32_t>(kSpanChunks, span_capacity / options.prefill_chunk);
        for (std::uint32_t chunks = max_chunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(span_capacity, chunks * options.prefill_chunk);
            if (tokens <= options.prefill_chunk) { continue; }
            if (span_pays(memory, span_layout(tokens).bytes,
                          (tokens - 1) / options.prefill_chunk)) {
                return tokens;
            }
        }
        return 0;
    }

    void recount_kv_bytes() noexcept {
        std::uint64_t physical = kv_fixed_bytes;
        for (const auto& p : kv_caches) { physical += p.backing_bytes(); }
        for (const auto& p : idx_k_caches) { physical += p.backing_bytes(); }
        kv_bytes_total = physical;
    }

    void ensure_kv_backed(std::uint32_t sequence, std::uint32_t end_pos) {
        if (!growing_kv) { return; }
        const std::uint32_t target = std::min(options.max_context, end_pos);
        if (target <= kv_backed_pos.at(sequence)) { return; }
        auto unmapped_need = [&]() {
            std::size_t need = 0;
            for (const auto& p : kv_caches) {
                need += p.region.unmapped_bytes(std::size_t(sequence) * p.row_bytes,
                                                std::size_t(target) * p.position_bytes);
            }
            for (const auto& p : idx_k_caches) {
                need += p.region.unmapped_bytes(std::size_t(sequence) * p.row_bytes,
                                                std::size_t(target) * p.position_bytes);
            }
            return need;
        };
        auto apply_map = [&]() -> bool {
            for (auto& p : kv_caches) {
                if (!p.region.map(std::size_t(sequence) * p.row_bytes,
                                  std::size_t(target) * p.position_bytes, stream)) {
                    return false;
                }
                p.backed[sequence] = std::max(p.backed[sequence], target);
            }
            for (auto& p : idx_k_caches) {
                if (!p.region.map(std::size_t(sequence) * p.row_bytes,
                                  std::size_t(target) * p.position_bytes, stream)) {
                    return false;
                }
                p.backed[sequence] = std::max(p.backed[sequence], target);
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
            if (!delivery ||
                delivery->shrink_cache(std::max<std::size_t>(need, 64ULL << 20)) == 0) {
                recount_kv_bytes();
                throw InsufficientMemory(
                    "Xing4.1-Flash: insufficient device memory to grow elastic KV to " +
                    std::to_string(target) + " tokens");
            }
        }
        kv_backed_pos[sequence] = target;
        recount_kv_bytes();
    }

    void release_kv(std::uint32_t sequence) {
        if (!growing_kv || kv_backed_pos.at(sequence) <= base_kv_tokens) { return; }
        check_cuda(ninfer::wait_for_stream(stream), "elastic kv release sync");
        auto unmap_plane = [&](KvPlane& p) {
            const std::size_t row_off = std::size_t(sequence) * p.row_bytes;
            const std::size_t keep_b  = std::size_t(base_kv_tokens) * p.position_bytes;
            if (p.row_bytes > keep_b) { p.region.unmap(row_off + keep_b, p.row_bytes - keep_b); }
            p.backed[sequence] = base_kv_tokens;
        };
        for (auto& p : kv_caches) { unmap_plane(p); }
        for (auto& p : idx_k_caches) { unmap_plane(p); }
        kv_backed_pos[sequence] = base_kv_tokens;
        recount_kv_bytes();
        if (delivery) { (void)delivery->grow_cache(); }
    }

    void require_launch_reserve() const {
        const std::size_t reserve = std::size_t(options.cuda_graphs ? 320 : 256) << 20;
        std::size_t free = 0, total = 0;
        check_cuda(cudaMemGetInfo(&free, &total), "free memory");
        if (free >= reserve) { return; }
        throw InsufficientMemory(
            "Xing4.1-Flash: caches and workspace of " +
            std::to_string(workspace_bytes_total >> 20) + " MiB for prompt chunks of " +
            std::to_string(options.prefill_chunk) + " tokens leave " + std::to_string(free >> 20) +
            " MiB free (< " + std::to_string(reserve >> 20) + " MiB reserve)");
    }

    // ---- Linear & Head Projections ---------------------------------------------------------------

    struct Projection {
        const LinearMatrix* matrix = nullptr;
        float* out                 = nullptr;
    };

    void orbit_project(std::span<const ops::detail::OrbitProduct> products, const __nv_bfloat16* x,
                       int T) {
        WorkspaceArena workspace(DeviceSpan{d_mat_act.p, d_mat_act.bytes});
        const Tensor input(const_cast<__nv_bfloat16*>(x), DType::BF16,
                           {products[0].weight->k, T});
        ops::detail::orbit_project(input, products, workspace, stream);
    }

    void project_shared(std::initializer_list<Projection> products, const __nv_bfloat16* x, int T) {
        bool all_stq = true;
        for (const Projection& p : products) {
            if (!p.matrix->is_stq) { all_stq = false; }
        }
        if (all_stq && products.size() > 1) {
            std::vector<ops::detail::OrbitProduct> batch;
            batch.reserve(products.size());
            for (const Projection& p : products) {
                ops::detail::OrbitProduct op{&p.matrix->w, {}};
                op.out.f32           = p.out;
                op.out.column_stride = p.matrix->rows;
                batch.push_back(op);
            }
            orbit_project(batch, x, T);
            return;
        }
        for (const Projection& p : products) { project_f32(*p.matrix, x, T, p.out); }
    }

    [[nodiscard]] bool uses_dequant_product(const LinearMatrix& m, int T) const noexcept {
        if (m.is_stq || m.is_bf16) { return false; }
        if (T <= gguf::vector_columns(m.ggml)) { return false; }
        const int pk = gguf::matrix_padded_k(m.k);
        if (gguf::has_matrix_kernel(m.ggml) && m.rows % 128 == 0 && pk % 512 == 0 &&
            (pk == m.k || m.k % 32 == 0)) {
            return false;
        }
        return true;
    }

    void project_f32(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out) {
        if (m.is_stq) {
            ops::detail::OrbitProduct op{&m.w, {}};
            op.out.f32           = out;
            op.out.column_stride = m.rows;
            orbit_project({&op, 1}, x, T);
            return;
        }
        if (m.is_bf16) {
            kernels::gemm_bf16_f32(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool guard         = gguf::vector_activation_f16_sums(m.ggml);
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
            gguf::VectorOutput vo;
            vo.f32           = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, d_mat_act.p, T, vo,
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
            const bool tail          = pk != m.k;
            const bool guard         = gguf::matrix_activation_f16_sums(m.ggml);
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

    void project_bf16(const LinearMatrix& m, const __nv_bfloat16* x, int T, __nv_bfloat16* out) {
        if (m.is_bf16) {
            kernels::gemm_bf16_bf16(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (m.is_stq) {
            ops::detail::OrbitProduct product{&m.w, {}};
            product.out.bf16          = out;
            product.out.column_stride = m.rows;
            orbit_project({&product, 1}, x, T);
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
        for (int off = 0; off < T; off += kLogitTmpChunk) {
            const int n = std::min(kLogitTmpChunk, T - off);
            project_f32(m, x + std::int64_t(off) * m.k, n, static_cast<float*>(d_logits_tmp.p));
            kernels::f32_to_bf16(static_cast<const float*>(d_logits_tmp.p),
                                 out + std::int64_t(off) * m.rows, std::int64_t(n) * m.rows,
                                 stream);
        }
    }

    const __nv_bfloat16* fused_head_weights(const LinearMatrix& kv_b, bool values) {
        const int keys = int(cfg.qk_nope_head_dim), rows = int(cfg.v_head_dim);
        auto* out = static_cast<__nv_bfloat16*>(d_dequant.p);
        ops::detail::orbit_decode_rows(kv_b.w, keys + rows, values ? keys : 0, values ? rows : keys,
                                       out, stream);
        return out;
    }

    const __nv_bfloat16* head_weights_bf16(const LinearMatrix& m) {
        if (m.is_bf16) { return m.bf16; }
        gguf::dequantize_rows(m.ggml, m.w.qdata, m.row_bytes, m.k, nullptr, m.rows,
                              static_cast<__nv_bfloat16*>(d_dequant.p), m.k, stream);
        return static_cast<const __nv_bfloat16*>(d_dequant.p);
    }

    // ---- MoE Execution (STQ Streaming + Mixed + GGUF/BF16 + Mini-Bank Sweeps) --------------------

    struct ExpertScratch {
        Region route, act, gate_up, mid, down;
    };

    struct ExpertSource {
        const void* const* tables        = nullptr;
        int count                        = 0;
        std::size_t rank                 = 0;
        ExpertDelivery* delivery         = nullptr;
        const ExpertDelivery::Call* call = nullptr;
        bool accumulate                  = false;
        std::function<void()> before_await;
    };

    static ops::StqExpertInput stq_input(const PreparedLayer& pl, std::size_t rank,
                                         const __nv_bfloat16* x_bf16, int T, int H,
                                         const Region& act_buf, cudaStream_t st) {
        return ops::stq_expert_input(x_bf16, T, H, pl.gate_up_basis[rank], act_buf.p, st);
    }

    static bool is_capturing(cudaStream_t st) noexcept {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        return cudaStreamIsCapturing(st, &status) == cudaSuccess &&
               status != cudaStreamCaptureStatusNone;
    }

    void run_stq_experts(const PreparedLayer& pl, const ExpertSource& from, const std::int32_t* ids,
                         const float* weights, const ops::StqExpertInput& input, int T,
                         bool is_wide, const ExpertScratch& scratch, unsigned long long* fixed_sums,
                         cudaStream_t st) {
        const auto& [route_buf, act_buf, gu_buf, mid_buf, dn_buf] = scratch;
        const std::size_t rank                                    = from.rank;
        const void* const* tables                                 = from.tables;
        const ExpertDelivery::Call* split                         = from.call;
        const int E = from.count, K = int(cfg.top_k_experts);
        const int H = int(cfg.hidden_size), width = int(cfg.moe_intermediate);
        const int pairs = T * K, max_a = std::min(pairs, E);
        const RpbhInput& up_basis   = pl.gate_up_basis[rank];
        const RpbhInput& down_basis = pl.down_basis[rank];
        auto* gate_up               = static_cast<float*>(gu_buf.p);
        auto* middle                = static_cast<__nv_bfloat16*>(mid_buf.p);
        auto* const middle_space =
            static_cast<std::byte*>(act_buf.p) + ops::stq_expert_input_bytes(T, H, up_basis);

        const auto route = [&](const std::int32_t* active_ids) {
            return gguf::moe_sort_routes(active_ids, pairs, E, route_buf.p, st);
        };
        const auto& widths = pl.stq_widths[rank];

        // Ampere sm_86 fused STQ decode & GPU-signaled VRAM-streaming consumer with unclamped
        // SwiGLU (swiglu_limit = 0.0f -> StqActivation::Kind::Swiglu in stq_decode.cu).
        if (!is_wide && T > 0 && T <= ops::detail::kStqDecodeTokens &&
            K <= ops::detail::kStqDecodeTop && widths.gate_up.own_code() &&
            widths.down.own_code()) {
            const std::size_t need = ops::detail::stq_decode_state_bytes(H, width, T, K);
            ops::StqMoeWeights stq_w;
            stq_w.gate_up       = &widths.gate_up;
            stq_w.down          = &widths.down;
            stq_w.gate_up_norms = tables;
            stq_w.down_norms    = tables + E;
            stq_w.input         = up_basis;
            stq_w.middle        = down_basis;
            ops::GgufMoeWeights banks;
            banks.gate.experts = tables + 2 * E;
            banks.down.experts = tables + 3 * E;
            banks.top          = K;
            banks.stq          = &stq_w;
            if (gu_buf.bytes >= need && ops::detail::stq_decode_supported(banks, width, T)) {
                ops::GgufMoeDecode dec;
                dec.tokens           = T;
                dec.hidden           = H;
                dec.width            = width;
                dec.top              = K;
                dec.stq              = gu_buf.p;
                const bool streaming = split != nullptr && split->stream_ctrl != nullptr;
                if (split == nullptr) {
                    ops::detail::stq_decode_up(dec, ids, banks, false, false, st, true, input.codes,
                                               input.scales, /*norm_offsets=*/false);
                } else if (streaming) {
                    ops::detail::stq_decode_up(dec, split->cached_ids, banks, false, false, st,
                                               true, input.codes, input.scales,
                                               /*norm_offsets=*/false);
                    if (from.before_await) { from.before_await(); }
                    if (!is_capturing(st)) { from.delivery->await(st); }
                    ops::detail::StqStreamSync sync{split->stream_ctrl, split->stream_retire,
                                                    split->stream_seq, split->missing_experts,
                                                    int(split->stream_layer)};
                    ops::detail::stq_decode_up_streaming(dec, split->missing_ids, banks, sync, st,
                                                         true, input.codes, input.scales,
                                                         /*norm_offsets=*/false);
                    ops::detail::StqDecodeSum sum;
                    sum.ids          = split->cached_ids;
                    sum.missing_ids  = split->missing_ids;
                    sum.weights      = weights;
                    sum.fixed        = fixed_sums;
                    sum.swiglu_limit = 0.0F; // unclamped SwiGLU
                    sum.gated        = true;
                    ops::detail::stq_decode_down_streaming(dec, banks, sum, sync, st);
                    return;
                } else {
                    ops::detail::stq_decode_up(dec, split->cached_ids, banks, false, false, st,
                                               true, input.codes, input.scales,
                                               /*norm_offsets=*/false);
                    if (from.before_await) { from.before_await(); }
                    from.delivery->await(st);
                    ops::detail::stq_decode_up(dec, split->missing_ids, banks, false, true, st, true,
                                               input.codes, input.scales, /*norm_offsets=*/false);
                }
                ops::detail::StqDecodeSum sum;
                sum.ids          = split ? split->cached_ids : ids;
                sum.missing_ids  = split ? split->missing_ids : nullptr;
                sum.weights      = weights;
                sum.fixed        = fixed_sums;
                sum.swiglu_limit = 0.0F; // unclamped SwiGLU
                sum.gated        = true;
                ops::detail::stq_decode_down(dec, banks, sum, st);
                return;
            }
        }

        const ops::StqExpertBank gate_up_bank{tables + 2 * E, tables, &widths.gate_up};
        const ops::StqExpertBank down_bank{tables + 3 * E, tables + E, &widths.down};
        const auto multiply_gate_up = [&](const gguf::MoeRouting& routing) {
            ops::stq_expert_rows(gate_up_bank, 2 * width, H, up_basis, routing, max_a, pairs, input,
                                 K, gate_up, ops::StqRowsOut::Fp32, st);
        };
        const auto multiply_down = [&](const gguf::MoeRouting& routing) {
            kernels::unclamped_swiglu(gate_up, 2 * width, pairs, width, nullptr, K, middle, width,
                                      st);
            const auto rotated =
                ops::stq_expert_input(middle, pairs, width, down_basis, middle_space, st);
            ops::stq_expert_rows(down_bank, H, width, down_basis, routing, max_a, pairs, rotated, 1,
                                 dn_buf.p, ops::StqRowsOut::Fp32, st);
        };
        if (split == nullptr) {
            const auto routing = route(ids);
            multiply_gate_up(routing);
            multiply_down(routing);
        } else if (is_wide) {
            multiply_gate_up(route(split->cached_ids));
            from.delivery->await(st);
            multiply_gate_up(route(split->missing_ids));
            multiply_down(route(ids));
        } else {
            if (split->products != nullptr) {
                check_cuda(cudaMemsetAsync(dn_buf.p, 0, std::size_t(pairs) * H * 4, st),
                           "zero CPU rows");
            }
            const auto cached = route(split->cached_ids);
            multiply_gate_up(cached);
            multiply_down(cached);
            if (from.before_await) { from.before_await(); }
            from.delivery->await(st);
            const auto missing = route(split->missing_ids);
            multiply_gate_up(missing);
            multiply_down(missing);
        }
        if (from.accumulate) {
            kernels::moe_weighted_rows_add(static_cast<const float*>(dn_buf.p), ids, weights, T, K,
                                           H, fixed_sums, st);
        } else {
            gguf::moe_weighted_rows(static_cast<const float*>(dn_buf.p), ids, weights, T, K, H,
                                    fixed_sums, st);
        }
    }

    void run_experts_gpu(const PreparedLayer& pl, const ExpertSource& from, const std::int32_t* ids,
                         const float* weights, const __nv_bfloat16* x_bf16, const float* x_guard,
                         int T, bool is_wide, const ExpertScratch& scratch,
                         unsigned long long* fixed_sums, cudaStream_t st) {
        const auto& [route_buf, act_buf, gu_buf, mid_buf, dn_buf] = scratch;
        if (pl.exp.stq_experts()) {
            const auto input =
                stq_input(pl, from.rank, x_bf16, T, int(cfg.hidden_size), act_buf, st);
            run_stq_experts(pl, from, ids, weights, input, T, is_wide, scratch, fixed_sums, st);
            return;
        }
        if (pl.exp.mixed_stq()) {
            throw std::invalid_argument(
                "Xing4.1-Flash: mixed STQ+GGUF gate_up/down projections are unsupported (use pure "
                "mixed-width STQ or pure GGUF/BF16 expert banks)");
        }
        const void* const* tables         = from.tables;
        const ExpertDelivery::Call* split = from.call;
        const int E = from.count, K = int(cfg.top_k_experts);
        const int H = int(cfg.hidden_size), width = int(cfg.moe_intermediate);
        const int pairs = T * K, max_a = std::min(pairs, E);

        gguf::MoeTable t_dn{tables + 3 * E, pl.exp.down_row_bytes, H, width, true,
                            options.nvfp4_a4};
        const bool bf16_dn = pl.exp.down_format == QType::BF16;
        const bool use_mat_dn =
            !bf16_dn && is_wide &&
            gguf::moe_matrix_supported(pl.exp.down_type, H, width, true, options.nvfp4_a4);

        const auto project = [&](const std::int32_t* active_ids) {
            const auto routing = gguf::moe_sort_routes(active_ids, pairs, E, route_buf.p, st);
            struct Bank {
                QType format;
                gguf::GgmlType type;
                std::int64_t row_bytes;
                int rows;
                std::size_t table_offset, offset;
            };
            std::vector<Bank> banks;
            if (pl.exp.split) {
                banks.push_back({pl.exp.gate_up_format, pl.exp.gate_up_type,
                                 pl.exp.gate_up_row_bytes, width, 0, 0});
                banks.push_back({pl.exp.up_format, pl.exp.up_type, pl.exp.up_row_bytes, width,
                                 std::size_t(E), std::size_t(pairs) * width});
            } else {
                banks.push_back({pl.exp.gate_up_format, pl.exp.gate_up_type,
                                 pl.exp.gate_up_row_bytes, 2 * width, 2 * std::size_t(E), 0});
            }
            const void* quantized = nullptr;
            for (const Bank& bank : banks) {
                const void* const* experts = tables + bank.table_offset;
                float* const rows          = static_cast<float*>(gu_buf.p) + bank.offset;
                const gguf::MoeTable table{experts, bank.row_bytes, bank.rows, H, true,
                                           options.nvfp4_a4};
                if (bank.format == QType::BF16) {
                    ops::bf16_expert_rows(experts, bank.rows, H, routing.bounds, routing.sorted,
                                          routing.active, routing.active_count, max_a, pairs,
                                          x_bf16, K, rows, st);
                } else if (is_wide && gguf::moe_matrix_supported(bank.type, bank.rows, H, true,
                                                                 options.nvfp4_a4)) {
                    const auto plan =
                        gguf::moe_matrix_activation(bank.type, H, options.nvfp4_a4);
                    gguf::quantize_moe_matrix_activation(plan, x_bf16, routing, pairs, K, act_buf.p,
                                                         st);
                    gguf::moe_matrix_product(bank.type, table, routing, max_a, pairs, true,
                                             act_buf.p, rows, st);
                    quantized = nullptr;
                } else {
                    const bool transposed = gguf::vector_activation_transposed(bank.type, T);
                    if (quantized == nullptr || transposed) {
                        gguf::quantize_vector_activation(x_bf16, H, T, nullptr, act_buf.p, st,
                                                         transposed);
                    }
                    quantized = transposed ? nullptr : act_buf.p;
                    gguf::MoeOutput mo;
                    mo.f32          = rows;
                    const int chunk = gguf::moe_columns(T);
                    gguf::moe_vector_product(bank.type, table, routing, max_a, K, K, act_buf.p, T,
                                             mo, chunk, st);
                }
            }
            if (use_mat_dn) {
                const auto plan =
                    gguf::moe_matrix_activation(pl.exp.down_type, width, options.nvfp4_a4);
                kernels::unclamped_swiglu_matrix(static_cast<const float*>(gu_buf.p), pairs, width,
                                                 x_guard, K, plan, routing, act_buf.p, st,
                                                 pl.exp.split);
                gguf::moe_matrix_product(pl.exp.down_type, t_dn, routing, max_a, pairs, true,
                                         act_buf.p, static_cast<float*>(dn_buf.p), st);
            } else {
                kernels::unclamped_swiglu(static_cast<const float*>(gu_buf.p),
                                          pl.exp.gate_up_stride(width), pairs, width, x_guard, K,
                                          static_cast<__nv_bfloat16*>(mid_buf.p), width, st,
                                          pl.exp.split);
                if (bf16_dn) {
                    ops::bf16_expert_rows(tables + 3 * E, H, width, routing.bounds, routing.sorted,
                                          routing.active, routing.active_count, max_a, pairs,
                                          static_cast<const __nv_bfloat16*>(mid_buf.p), 1,
                                          static_cast<float*>(dn_buf.p), st);
                    return;
                }
                gguf::quantize_vector_activation(
                    static_cast<const __nv_bfloat16*>(mid_buf.p), width, pairs, nullptr, act_buf.p,
                    st, gguf::vector_activation_transposed(pl.exp.down_type, pairs));
                gguf::MoeOutput mo;
                mo.weighted     = fixed_sums;
                mo.weights      = weights;
                const int chunk = gguf::moe_columns(T);
                gguf::moe_vector_product(pl.exp.down_type, t_dn, routing, max_a, 1, K, act_buf.p,
                                         pairs, mo, chunk, st);
            }
        };
        if (split) {
            project(split->cached_ids);
            if (from.before_await) { from.before_await(); }
            from.delivery->await(st);
            project(split->missing_ids);
        } else {
            project(ids);
        }
        if (use_mat_dn || bf16_dn) {
            if (from.accumulate) {
                kernels::moe_weighted_rows_add(static_cast<const float*>(dn_buf.p), ids, weights, T,
                                               K, H, fixed_sums, st);
            } else {
                gguf::moe_weighted_rows(static_cast<const float*>(dn_buf.p), ids, weights, T, K, H,
                                        fixed_sums, st);
            }
        }
    }

    void run_delivered(const PreparedLayer& pl, std::size_t rank, const std::int32_t* ids,
                       const float* weights, const __nv_bfloat16* x_bf16, const float* x_guard,
                       const float* scales, int T, bool is_wide, const ExpertScratch& scratch,
                       unsigned long long* fixed_sums, cudaStream_t st,
                       std::function<void()> before_await = {}) {
        ExpertDelivery& from   = rank == 0 ? *delivery : *expert_peers[rank].delivery;
        const CpuExperts* cpu  = rank == 0 ? cpu_experts.get() : expert_peers[rank].cpu.get();
        void* const cpu_buffer = rank == 0 ? d_cpu_input_buf.p : expert_peers[rank].cpu_input.p;
        const auto block       = std::size_t(pl.moe_idx);
        const int H = int(cfg.hidden_size), width = int(cfg.moe_intermediate);
        const int K             = int(cfg.top_k_experts);
        const bool stq          = pl.exp.stq_experts();
        const bool gu_stq       = pl.exp.gu_is_stq();
        const Region stq_region =
            (rank == 0 && T <= ops::detail::kStqDecodeTokens && d_moe_stq_x.p != nullptr)
                ? Region(d_moe_stq_x)
                : scratch.act;
        const ops::StqExpertInput stq_x =
            gu_stq ? stq_input(pl, rank, x_bf16, T, H, stq_region, st) : ops::StqExpertInput{};

        std::vector<ExpertDelivery::Input> cpu_in;
        if (cpu != nullptr && !pl.exp.bf16_experts() && !pl.exp.mixed_stq() && !is_wide &&
            T <= CpuExperts::kMaxTokens && cpu->supports(block)) {
            if (stq) {
                cpu_in.push_back({stq_x.codes, std::size_t(T) * H});
                cpu_in.push_back({stq_x.scales, std::size_t(T) * sizeof(float)});
            } else {
                gguf::quantize_vector_activation(
                    x_bf16, H, T, nullptr, cpu_buffer, st,
                    gguf::vector_activation_transposed(pl.exp.gate_up_type, T));
                cpu_in.push_back({cpu_buffer, cpu->activation_bytes(block, T)});
            }
            cpu_in.push_back({weights, cpu->weight_bytes(T)});
            if (!stq) { cpu_in.push_back({scales, CpuExperts::scale_bytes(T)}); }
        }
        const auto [first, last] = expert_range(rank);
        const int E              = int(last - first);

        // Exact 1:1 check: begin_streaming() is invoked ONLY when the downstream consumer is
        // guaranteed to stamp stream_retire->h_retired_epoch[block] = seq.
        bool can_stream = false;
        if (use_stream_experts && rank == 0 && from.streaming_ready() && !is_wide && T > 0 &&
            T <= ops::detail::kStqDecodeTokens && K <= ops::detail::kStqDecodeTop &&
            cpu_in.empty() && stq) {
            const auto& w = pl.stq_widths[rank];
            if (!pl.exp.split && w.gate_up.own_code() && w.down.own_code() &&
                scratch.gate_up.bytes >= ops::detail::stq_decode_state_bytes(H, width, T, K)) {
                ops::StqMoeWeights stq_w;
                stq_w.gate_up       = &w.gate_up;
                stq_w.down          = &w.down;
                stq_w.gate_up_norms = from.tables(block);
                stq_w.down_norms    = from.tables(block) + E;
                stq_w.input         = pl.gate_up_basis[rank];
                stq_w.middle        = pl.down_basis[rank];
                ops::GgufMoeWeights banks;
                banks.gate.experts = from.tables(block) + 2 * E;
                banks.down.experts = from.tables(block) + 3 * E;
                banks.top          = K;
                banks.stq          = &stq_w;
                can_stream         = ops::detail::stq_decode_supported(banks, width, T);
            }
        }
        const auto call =
            can_stream ? from.begin_streaming(block, ids, std::uint32_t(T * K), st, cpu_in)
                       : from.begin(block, ids, std::uint32_t(T * K), st, cpu_in);
        ExpertSource source{from.tables(block), E, rank, &from, &call, false,
                            std::move(before_await)};
        if (stq) {
            run_stq_experts(pl, source, ids, weights, stq_x, T, is_wide, scratch, fixed_sums, st);
        } else {
            run_experts_gpu(pl, source, ids, weights, x_bf16, x_guard, T, is_wide, scratch,
                            fixed_sums, st);
        }
        if (call.products != nullptr) {
            kernels::add_fixed(fixed_sums, call.products, call.cpu, std::int64_t(T) * H, st);
        }
    }

    void run_delivered_mini_bank(const PreparedLayer& pl, const std::int32_t* ids,
                                 const float* weights, const __nv_bfloat16* x_bf16,
                                 const float* x_guard, int T, const ExpertScratch& scratch,
                                 unsigned long long* fixed_sums, cudaStream_t st) {
        const int E = int(cfg.num_experts), K = int(cfg.top_k_experts);
        const int H = int(cfg.hidden_size), pairs = T * K;
        const auto block                = std::size_t(pl.moe_idx);
        const bool stq                  = pl.exp.stq_experts();
        const bool gu_stq               = pl.exp.gu_is_stq();
        const ops::StqExpertInput stq_x =
            gu_stq ? stq_input(pl, 0, x_bf16, T, H, scratch.act, st) : ops::StqExpertInput{};

        std::vector<std::int32_t> h_ids(static_cast<std::size_t>(pairs));
        check_cuda(cudaMemcpyAsync(h_ids.data(), ids, std::size_t(pairs) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, st),
                   "sweep ids D2H");
        check_cuda(ninfer::wait_for_stream(st), "sweep ids sync");
        std::vector<std::int32_t> resident_mask;
        std::vector<std::vector<std::int32_t>> chunks;
        delivery->sweep_plan_layer(block, h_ids.data(), h_ids.size(), resident_mask, chunks);

        const auto run_subset = [&](const void* const* tables, const std::int32_t* mask) {
            auto* filtered = static_cast<std::int32_t*>(d_sweep_ids.p);
            gguf::moe_keep_experts(ids, pairs, mask, filtered, st);
            ExpertSource source{};
            source.tables     = tables;
            source.count      = E;
            source.rank       = 0;
            source.delivery   = delivery.get();
            source.accumulate = true;
            if (stq) {
                run_stq_experts(pl, source, filtered, weights, stq_x, T, true, scratch, fixed_sums,
                                st);
            } else {
                run_experts_gpu(pl, source, filtered, weights, x_bf16, x_guard, T, true, scratch,
                                fixed_sums, st);
            }
        };

        bool any_resident = false;
        for (const auto v : resident_mask) {
            if (v) { any_resident = true; break; }
        }
        if (any_resident) {
            std::memcpy(h_sweep_mask[0]->data(), resident_mask.data(), std::size_t(E) * 4);
            check_cuda(cudaMemcpyAsync(d_sweep_mask[0].p, h_sweep_mask[0]->data(),
                                       std::size_t(E) * 4, cudaMemcpyHostToDevice, st),
                       "sweep resident mask H2D");
            run_subset(delivery->tables(block),
                       static_cast<const std::int32_t*>(d_sweep_mask[0].p));
            check_cuda(cudaEventRecord(sweep_bank_done[0], st), "sweep resident done");
        }
        if (chunks.empty()) { return; }

        const bool admit_host = T <= 256;
        cudaEvent_t ready[2]{nullptr, nullptr};
        const void* const* tables[2]{nullptr, nullptr};
        bool done_recorded[2]{any_resident, false};
        tables[0] = delivery->sweep_load_chunk(block, 0, chunks[0], nullptr, ready[0], admit_host);
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            const int b = int(c & 1U);
            if (done_recorded[b]) {
                check_cuda(ninfer::wait_for_event(sweep_bank_done[b]), "sweep wait bank done");
            }
            auto* hmask = static_cast<std::int32_t*>(h_sweep_mask[b]->data());
            std::memset(hmask, 0, std::size_t(E) * 4);
            for (const auto e : chunks[c]) { hmask[std::size_t(e)] = 1; }
            check_cuda(cudaStreamWaitEvent(st, ready[b], 0), "sweep wait bank ready");
            check_cuda(cudaMemcpyAsync(d_sweep_mask[b].p, hmask, std::size_t(E) * 4,
                                       cudaMemcpyHostToDevice, st),
                       "sweep chunk mask H2D");
            run_subset(tables[b], static_cast<const std::int32_t*>(d_sweep_mask[b].p));
            check_cuda(cudaEventRecord(sweep_bank_done[b], st), "sweep record bank done");
            done_recorded[b] = true;
            if (c + 1 < chunks.size()) {
                const int nb = b ^ 1;
                tables[nb]   = delivery->sweep_load_chunk(
                    block, nb, chunks[c + 1], done_recorded[nb] ? sweep_bank_done[nb] : nullptr,
                    ready[nb], admit_host);
            }
        }
    }

    // One compact-bank sweep per MoE layer across all `n` tokens of a prompt span.
    void run_delivered_mini_bank_span(const PreparedLayer& pl, int n, int tile,
                                      const std::int32_t* span_ids, const float* span_wt,
                                      const __nv_bfloat16* span_in, const float* span_guard,
                                      const ExpertScratch& scratch, unsigned long long* span_fixed,
                                      cudaStream_t st) {
        const int E = int(cfg.num_experts), K = int(cfg.top_k_experts);
        const int H      = int(cfg.hidden_size);
        const auto block = std::size_t(pl.moe_idx);
        const bool stq   = pl.exp.stq_experts();
        const bool gu_stq = pl.exp.gu_is_stq();

        check_cuda(cudaMemsetAsync(span_fixed, 0, std::size_t(n) * std::size_t(H) * 8, st),
                   "zero span moe_fixed");

        const std::size_t total_pairs = std::size_t(n) * std::size_t(K);
        std::vector<std::int32_t> h_ids(total_pairs);
        check_cuda(cudaMemcpyAsync(h_ids.data(), span_ids, total_pairs * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, st),
                   "span sweep ids D2H");
        check_cuda(ninfer::wait_for_stream(st), "span sweep ids sync");

        std::vector<std::int32_t> resident_mask;
        std::vector<std::vector<std::int32_t>> chunks;
        delivery->sweep_plan_layer(block, h_ids.data(), h_ids.size(), resident_mask, chunks);

        const auto run_subset_tiles = [&](const void* const* tables, const std::int32_t* d_mask,
                                          const std::vector<std::uint8_t>& active) {
            auto* filtered = static_cast<std::int32_t*>(d_sweep_ids.p);
            ExpertSource source{};
            source.tables     = tables;
            source.count      = E;
            source.rank       = 0;
            source.delivery   = delivery.get();
            source.accumulate = true;
            for (int row = 0; row < n; row += tile) {
                const int t          = std::min(tile, n - row);
                const std::size_t p0 = std::size_t(row) * std::size_t(K);
                const std::size_t p1 = p0 + std::size_t(t) * std::size_t(K);
                bool any             = false;
                for (std::size_t p = p0; p < p1; ++p) {
                    const std::int32_t e = h_ids[p];
                    if (e >= 0 && e < E && active[std::size_t(e)]) {
                        any = true;
                        break;
                    }
                }
                if (!any) { continue; }
                const int pairs = t * K;
                gguf::moe_keep_experts(span_ids + p0, pairs, d_mask, filtered, st);
                const __nv_bfloat16* x_tile = span_in + std::size_t(row) * std::size_t(H);
                const float* g_tile         = span_guard ? (span_guard + row) : nullptr;
                const float* w_tile         = span_wt + p0;
                unsigned long long* f_tile  = span_fixed + std::size_t(row) * std::size_t(H);
                const ops::StqExpertInput stq_x =
                    gu_stq ? stq_input(pl, 0, x_tile, t, H, scratch.act, st)
                           : ops::StqExpertInput{};
                if (stq) {
                    run_stq_experts(pl, source, filtered, w_tile, stq_x, t, true, scratch, f_tile,
                                    st);
                } else {
                    run_experts_gpu(pl, source, filtered, w_tile, x_tile, g_tile, t, true, scratch,
                                    f_tile, st);
                }
            }
        };

        bool any_resident = false;
        std::vector<std::uint8_t> active(std::size_t(E), 0);
        for (int e = 0; e < E; ++e) {
            if (resident_mask[std::size_t(e)]) {
                active[std::size_t(e)] = 1;
                any_resident           = true;
            }
        }
        cudaEvent_t ready[2]{nullptr, nullptr};
        const void* const* tables[2]{nullptr, nullptr};
        bool done_recorded[2]{false, false};
        if (!chunks.empty()) {
            tables[0] =
                delivery->sweep_load_chunk(block, 0, chunks[0], nullptr, ready[0], false);
        }
        if (any_resident) {
            std::memcpy(h_sweep_mask[0]->data(), resident_mask.data(), std::size_t(E) * 4);
            check_cuda(cudaMemcpyAsync(d_sweep_mask[0].p, h_sweep_mask[0]->data(),
                                       std::size_t(E) * 4, cudaMemcpyHostToDevice, st),
                       "span sweep resident mask H2D");
            run_subset_tiles(delivery->tables(block),
                             static_cast<const std::int32_t*>(d_sweep_mask[0].p), active);
            check_cuda(cudaEventRecord(sweep_bank_done[0], st), "span sweep resident done");
            done_recorded[0] = true;
        }
        if (chunks.empty()) { return; }

        for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
            const int b = int(ci & 1U);
            if (done_recorded[b]) {
                check_cuda(ninfer::wait_for_event(sweep_bank_done[b]), "span sweep wait bank done");
            }
            auto* hmask = static_cast<std::int32_t*>(h_sweep_mask[b]->data());
            std::memset(hmask, 0, std::size_t(E) * 4);
            std::fill(active.begin(), active.end(), 0);
            for (const auto e : chunks[ci]) {
                if (e >= 0 && e < E) {
                    hmask[std::size_t(e)]  = 1;
                    active[std::size_t(e)] = 1;
                }
            }
            check_cuda(cudaStreamWaitEvent(st, ready[b], 0), "span sweep wait bank ready");
            check_cuda(cudaMemcpyAsync(d_sweep_mask[b].p, hmask, std::size_t(E) * 4,
                                       cudaMemcpyHostToDevice, st),
                       "span sweep chunk mask H2D");
            run_subset_tiles(tables[b], static_cast<const std::int32_t*>(d_sweep_mask[b].p),
                             active);
            check_cuda(cudaEventRecord(sweep_bank_done[b], st), "span sweep record bank done");
            done_recorded[b] = true;
            if (ci + 1 < chunks.size()) {
                const int nb = b ^ 1;
                tables[nb]   = delivery->sweep_load_chunk(
                    block, nb, chunks[ci + 1], done_recorded[nb] ? sweep_bank_done[nb] : nullptr,
                    ready[nb], false);
            }
        }
    }

    [[nodiscard]] bool vector_call(const PreparedLayer& pl, int T, bool prompt) const {
        if (T <= gguf::kMaxVectorColumns) { return true; }
        if (T > CpuExperts::kMaxTokens || !delivery || !cpu_experts || pl.exp.bf16_experts()) {
            return false;
        }
        if (prompt && model.expert_residency() != ExpertResidency::Host) { return false; }
        const auto memory = delivery->memory();
        return memory.cache_slots < memory.experts &&
               cpu_experts->supports(std::size_t(pl.moe_idx));
    }

    void expert_part(const PreparedLayer& pl, std::size_t rank, const std::int32_t* ids,
                     std::int32_t* own, const float* weights, const __nv_bfloat16* x_bf16,
                     const float* x_guard, const float* scales, int T, bool is_wide,
                     const ExpertScratch& scratch, unsigned long long* fixed_sums,
                     cudaStream_t st) {
        const int pairs = T * int(cfg.top_k_experts);
        if (delivery) {
            const auto [first, last] = expert_range(rank);
            gguf::moe_local_experts(ids, pairs, int(first), int(last), own, st);
            run_delivered(pl, rank, own, weights, x_bf16, x_guard, scales, T, is_wide, scratch,
                          fixed_sums, st);
            return;
        }
        gguf::moe_keep_experts(ids, pairs, static_cast<const std::int32_t*>(pl.rank_held[rank].p),
                               own, st);
        run_experts_gpu(
            pl, {static_cast<const void* const*>(pl.rank_tables[rank].p), int(cfg.num_experts),
                 rank},
            own, weights, x_bf16, x_guard, T, is_wide, scratch, fixed_sums, st);
    }

    // ---- Lookahead Prefetch (Side Stream, Zero Effect on Real Routing) ---------------------------

    void join_lookahead() {
        if (la_pending && la_done != nullptr) {
            check_cuda(cudaStreamWaitEvent(stream, la_done, 0), "la join");
            la_pending = false;
        }
    }

    void emit_lookahead_multi(const float* h_ptr, int T, const PreparedLayer* t1, std::uint32_t k1,
                              const PreparedLayer* t2 = nullptr, std::uint32_t k2 = 0,
                              const PreparedLayer* t3 = nullptr, std::uint32_t k3 = 0) {
        if (!delivery || !delivery->lookahead_enabled() || T <= 0 || T > kMaxDecodeGraphT ||
            d_la_h.p == nullptr || (!t1 && !t2 && !t3)) {
            return;
        }
        const int H = int(cfg.hidden_size);
        join_lookahead();
        const bool use_ls     = (la_stream != nullptr);
        const cudaStream_t ls = use_ls ? la_stream : stream;
        if (use_ls) {
            check_cuda(cudaMemcpyAsync(d_la_h.p, h_ptr, std::size_t(T) * H * 4,
                                       cudaMemcpyDeviceToDevice, stream),
                       "la h snapshot");
            check_cuda(cudaEventRecord(la_fork, stream), "la fork");
            check_cuda(cudaStreamWaitEvent(ls, la_fork, 0), "la wait fork");
        } else {
            check_cuda(cudaMemcpyAsync(d_la_h.p, h_ptr, std::size_t(T) * H * 4,
                                       cudaMemcpyDeviceToDevice, ls),
                       "la h snapshot");
        }
        auto run_one = [&](const PreparedLayer& tgt, std::uint32_t kind) {
            if (tgt.router == nullptr || tgt.is_dense) { return; }
            const int la_k = std::min<int>(24, int(cfg.num_experts));
            kernels::rms_rows(static_cast<const float*>(d_la_h.p), H, H, T,
                              tgt.post_attention_norm, cfg.rms_norm_eps, nullptr,
                              static_cast<float*>(d_la_nf.p), ls);
            kernels::gemm_f32(int(cfg.num_experts), T, H, tgt.router,
                              static_cast<const float*>(d_la_nf.p),
                              static_cast<float*>(d_la_rlg.p), ls);
            kernels::route_sigmoid_bias(static_cast<const float*>(d_la_rlg.p), tgt.router_bias, T,
                                        int(cfg.num_experts), la_k, cfg.routed_scaling_factor,
                                        cfg.norm_topk_prob, static_cast<std::int32_t*>(d_la_ids.p),
                                        static_cast<float*>(d_la_wt.p), ls);
            kernels::publish_expert_lookahead(static_cast<const std::int32_t*>(d_la_ids.p), T, la_k,
                                              std::uint32_t(tgt.moe_idx), kind,
                                              delivery->lookahead_seq_device(),
                                              delivery->lookahead_ring_device(), ls,
                                              static_cast<const float*>(d_la_wt.p));
        };
        if (t1) { run_one(*t1, k1); }
        if (t2) { run_one(*t2, k2); }
        if (t3) { run_one(*t3, k3); }
        if (use_ls) {
            check_cuda(cudaEventRecord(la_done, ls), "la done");
            la_pending = true;
        }
    }

    // ---- Core Transformer Forward Pass -----------------------------------------------------------

    void embed(const std::int32_t* tokens, int T, float* h) {
        const int H = int(cfg.hidden_size);
        if (token_embedding.is_stq) {
            ops::detail::orbit_table_rows(token_embedding.w, tokens, T, h, H, stream);
        } else {
            ops::detail::table_rows(token_embedding.w, tokens, T, h, H, stream);
        }
    }

    void head(const float* h, int T, int logit_rows, int logit_dst_row) {
        const int H = int(cfg.hidden_size);
        kernels::rms_rows(h + std::int64_t(T - logit_rows) * H, H, H, logit_rows, final_norm,
                          cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_head_in.p), nullptr,
                          stream);
        project_bf16(output_head, static_cast<const __nv_bfloat16*>(d_head_in.p), logit_rows,
                     static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                         std::int64_t(logit_dst_row) * cfg.vocab_size);
    }

    struct SpanMoECapture {
        std::int32_t* ids   = nullptr;
        float* weights      = nullptr;
        __nv_bfloat16* x_in = nullptr;
        float* guard        = nullptr;
        float* shared_f32   = nullptr;
        bool need_guard     = false;
    };

    struct BlockRows {
        int tokens                   = 0;
        float* h                     = nullptr;
        const std::int32_t* positions = nullptr;
        const std::int32_t* sequences = nullptr;
        int sequence                 = 0;
        int first_position           = -1;
        bool prompt                  = false;
        std::int32_t* vis_pos        = nullptr;
        std::int32_t* vis_count      = nullptr;
        SpanMoECapture* span_moe     = nullptr;
    };

    void run_block(std::uint32_t il, const BlockRows& rows) {
        const int T         = rows.tokens;
        const int H         = int(cfg.hidden_size);
        const int nh        = int(cfg.num_attention_heads);
        const int kv_l      = int(cfg.kv_lora_rank);
        const int qk_r      = int(cfg.qk_rope_head_dim);
        const int qk_n      = int(cfg.qk_nope_head_dim);
        const int vd        = int(cfg.v_head_dim);
        const int idx_h     = int(cfg.index_heads);
        const int idx_d     = int(cfg.index_dim);
        const int top_k_idx = int(cfg.index_topk);
        const int top_k_moe = int(cfg.top_k_experts);
        const auto* d_pos   = rows.positions;
        const auto* d_seq   = rows.sequences;
        const int single_s  = rows.sequence;
        const int first_pos = rows.first_position;
        auto* h_ptr         = rows.h;
        auto* vis_pos       = rows.vis_pos ? rows.vis_pos
                                           : static_cast<std::int32_t*>(d_vis_pos.p);
        auto* vis_count     = rows.vis_count ? rows.vis_count
                                             : static_cast<std::int32_t*>(d_vis_count.p);
        const bool prompt_run = T > kSplitTokens && first_pos >= 0;
        const bool offload    = delivery != nullptr;
        const auto& pl        = layers[il];
        const auto* freq      = static_cast<const float*>(d_freq.p);

        // 1. Pre-attention RMSNorm (single stream, eps = rms_norm_eps = 1e-5).
        kernels::rms_rows(h_ptr, H, H, T, pl.input_norm, cfg.rms_norm_eps,
                          static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                          static_cast<float*>(d_norm_f32.p), stream);
        const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
        const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);

        // 2. MLA Q_a + Q_a_norm (lora_norm_eps) & KV_a + KV_a_norm + RoPE -> kv_caches[il].
        // Run kv_a_mqa BEFORE kv_b dequantization so dequantized_product never clobbers d_dequant.
        project_f32(pl.q_a, cur_bf16, T, static_cast<float*>(d_q_a.p));
        kernels::rms_rows(static_cast<const float*>(d_q_a.p), cfg.q_lora_rank, int(cfg.q_lora_rank),
                          T, pl.q_a_norm, cfg.lora_norm_eps,
                          static_cast<__nv_bfloat16*>(d_q_a_bf16.p), nullptr, stream);

        project_f32(pl.kv_a_mqa, cur_bf16, T, static_cast<float*>(d_kv_pe.p));
        kernels::MlaKvPostArgs kv_args;
        kv_args.kv_pe         = static_cast<const float*>(d_kv_pe.p);
        kv_args.tokens        = T;
        kv_args.kv_lora       = kv_l;
        kv_args.qk_rope       = qk_r;
        kv_args.kv_norm       = pl.kv_a_norm;
        kv_args.rms_eps       = cfg.lora_norm_eps;
        kv_args.positions     = d_pos;
        kv_args.freq          = freq;
        kv_args.cos_sin_scale = cos_sin_scale;
        kv_args.cache         = static_cast<__half*>(kv_caches[il].p);
        kv_args.seq_stride    = std::int64_t(options.max_context) * lat_dim;
        kv_args.sequences     = d_seq;
        kv_args.sequence      = single_s;
        kv_args.basis         = pl.kv_b.w.rpbh;
        kernels::mla_kv_post(kv_args, stream);

        // 3. 1:1 Token-level DSA Lightning Indexer (full layers ONLY; shared layers reuse
        //    vis_pos / vis_count directly from the preceding full layer — IndexShare!).
        if (pl.is_full_indexer) {
            const std::int64_t idx_stride = std::int64_t(options.max_context) * idx_d;
            auto* idx_cache               = static_cast<__half*>(idx_k_caches[pl.full_idx].p);

            project_f32(pl.idx_q_b, static_cast<const __nv_bfloat16*>(d_q_a_bf16.p), T,
                        static_cast<float*>(d_idx_q.p));
            // Leading half-split (NeoX) query-only RoPE on [0..63].
            kernels::rotate_neox_leading_f32(static_cast<float*>(d_idx_q.p), T, idx_h, idx_d, qk_r,
                                             d_pos, freq, cos_sin_scale, stream);

            project_f32(pl.idx_k, cur_bf16, T, static_cast<float*>(d_idx_k.p));
            kernels::IndexerKPostArgs kp;
            kp.k_raw         = static_cast<const float*>(d_idx_k.p);
            kp.tokens        = T;
            kp.index_dim     = idx_d;
            kp.rope_dim      = qk_r;
            kp.k_norm        = pl.idx_k_norm;
            kp.k_norm_bias   = pl.idx_k_norm_bias;
            kp.eps           = cfg.indexer_norm_eps;
            kp.positions     = d_pos;
            kp.freq          = freq;
            kp.cos_sin_scale = cos_sin_scale;
            kp.cache         = idx_cache;
            kp.seq_stride    = idx_stride;
            kp.sequences     = d_seq;
            kp.sequence      = single_s;
            kernels::indexer_k_post(kp, stream);

            // FP32 weights_proj on normalized attn input (matches modeling_xing4_1_flash.py:245).
            kernels::gemm_f32(idx_h, T, H, pl.idx_proj, cur_f32, static_cast<float*>(d_idx_w.p),
                              stream);

            // Score & select in micro-batches of <= 32 tokens to keep d_idx_scores tiny (4 MiB @ 32K).
            const int score_width = int(options.max_context);
            for (int t0 = 0; t0 < T; t0 += kernels::kIndexerPromptBatch) {
                const int b = std::min(kernels::kIndexerPromptBatch, T - t0);
                kernels::IndexerScoreArgs sc;
                sc.iq           = static_cast<const float*>(d_idx_q.p) +
                                  std::int64_t(t0) * idx_h * idx_d;
                sc.weights      = static_cast<const float*>(d_idx_w.p) + std::int64_t(t0) * idx_h;
                sc.score_scale  = idx_scale;
                sc.tokens       = b;
                sc.index_heads  = idx_h;
                sc.index_dim    = idx_d;
                sc.top_k        = top_k_idx;
                sc.width        = score_width;
                sc.positions    = d_pos + t0;
                sc.sequences    = d_seq ? (d_seq + t0) : nullptr;
                sc.sequence     = single_s;
                sc.k_cache      = idx_cache;
                sc.k_seq_stride = idx_stride;
                sc.scores       = static_cast<float*>(d_idx_scores.p);
                if (prompt_run) {
                    kernels::indexer_prompt_scores(sc, first_pos + t0, d_idx_ws.p, d_idx_ws.bytes,
                                                   stream);
                } else {
                    kernels::indexer_scores(sc, stream);
                }
                kernels::indexer_select_tokens(static_cast<const float*>(d_idx_scores.p),
                                               score_width, b, d_pos + t0, top_k_idx,
                                               vis_pos + std::int64_t(t0) * top_k_idx,
                                               vis_count + t0, stream);
            }
        }

        // 4. Absorbed MLA attention (tiled by kAttnTile=256 to bound peak VRAM for 128 heads;
        //    zero loop overhead for T <= 256).
        const bool fused_kvb          = pl.kv_b.rows > 0;
        const bool stq_kvb            = fused_kvb && pl.kv_b.is_stq;
        const std::int64_t kvb_stride = std::int64_t(qk_n + vd) * kv_l;
        const int first_tile          = std::min(T, kAttnTile);
        const bool tile_clobbers_deq =
            uses_dequant_product(pl.q_b, first_tile) || uses_dequant_product(pl.output, first_tile);
        const __nv_bfloat16* kv_b_ptr = (fused_kvb && pl.kv_b.is_bf16) ? pl.kv_b.bf16 : nullptr;

        for (int t0 = 0; t0 < T; t0 += kAttnTile) {
            const int cnt = std::min(kAttnTile, T - t0);
            project_f32(
                pl.q_b,
                static_cast<const __nv_bfloat16*>(d_q_a_bf16.p) + std::int64_t(t0) * cfg.q_lora_rank,
                cnt, static_cast<float*>(d_q_b.p));
            kernels::split_rotate_q(static_cast<const float*>(d_q_b.p), cnt, nh, qk_n, qk_r,
                                    d_pos + t0, freq, cos_sin_scale,
                                    static_cast<__nv_bfloat16*>(d_q_nope.p),
                                    static_cast<float*>(d_q_pe.p), stream);

            // Populate dequantized kv_b AFTER project_f32(q_b) so d_dequant cannot be clobbered
            // by a dequantized_product fallback on q_b; reuse across tiles unless q_b/output uses it.
            if (fused_kvb && !stq_kvb && !pl.kv_b.is_bf16 &&
                (kv_b_ptr == nullptr || tile_clobbers_deq || uses_dequant_product(pl.q_b, cnt))) {
                kv_b_ptr = head_weights_bf16(pl.kv_b);
            }

            // Absorb K_nope: q_abs[t][h][512] = q_nope[t][h][128] @ W_UK[h][128, 512].
            const __nv_bfloat16* kb_w =
                fused_kvb ? (stq_kvb ? fused_head_weights(pl.kv_b, false) : kv_b_ptr)
                          : head_weights_bf16(pl.k_b);
            kernels::batched_head_gemm_bf16_f32(
                cnt, nh, kv_l, qk_n, static_cast<const __nv_bfloat16*>(d_q_nope.p), qk_n, nh * qk_n,
                kb_w, static_cast<float*>(d_q_abs.p), kv_l, nh * kv_l, stream,
                /*b_by_input=*/fused_kvb, fused_kvb && !stq_kvb ? kvb_stride : 0);

            kernels::pack_absorbed_q(static_cast<const float*>(d_q_abs.p),
                                     static_cast<const float*>(d_q_pe.p), cnt, nh, kv_l, qk_r,
                                     static_cast<__half*>(d_q_pack.p), stream);

            // Sparse/Dense absorbed MLA attention (NO sinks, YaRN scale 0.13086080).
            if (prompt_run) {
                kernels::MlaPromptArgs pa;
                pa.q              = static_cast<const __half*>(d_q_pack.p);
                pa.tokens         = cnt;
                pa.heads          = nh;
                pa.kv_lora        = kv_l;
                pa.qk_rope        = qk_r;
                pa.first_position = first_pos + t0;
                pa.cache          = static_cast<const __half*>(kv_caches[il].p) +
                                    std::int64_t(single_s) * options.max_context * lat_dim;
                pa.dense_below    = top_k_idx;
                pa.vis_pos        = vis_pos + std::int64_t(t0) * top_k_idx;
                pa.vis_count      = vis_count + t0;
                pa.top_k          = top_k_idx;
                pa.scale          = attn_scale;
                pa.out            = static_cast<__nv_bfloat16*>(d_attn_o.p);
                kernels::mla_prompt_attention(pa, d_mla_prompt_ws.p, d_mla_prompt_ws.bytes, stream);
            } else {
                kernels::MlaAttentionArgs aa;
                aa.q                = static_cast<const __half*>(d_q_pack.p);
                aa.tokens           = cnt;
                aa.heads            = nh;
                aa.kv_lora          = kv_l;
                aa.qk_rope          = qk_r;
                aa.positions        = d_pos + t0;
                aa.sequences        = d_seq ? (d_seq + t0) : nullptr;
                aa.sequence         = single_s;
                aa.cache            = static_cast<const __half*>(kv_caches[il].p);
                aa.cache_seq_stride = std::int64_t(options.max_context) * lat_dim;
                aa.vis_pos          = vis_pos + std::int64_t(t0) * top_k_idx;
                aa.vis_count        = vis_count + t0;
                aa.top_k            = top_k_idx;
                aa.scale            = attn_scale;
                aa.splits           = cnt <= kSplitTokens ? attention_splits() : 1;
                aa.partial          = static_cast<float*>(d_attn_partial.p);
                aa.out              = static_cast<__nv_bfloat16*>(d_attn_o.p);
                kernels::mla_attention(aa, stream);
            }

            // Unabsorb V: attn_v[t][h][128] = attn_o[t][h][512] @ W_UV[h][128, 512].T.
            const __nv_bfloat16* vb_w =
                fused_kvb ? (stq_kvb ? fused_head_weights(pl.kv_b, true)
                                     : (kv_b_ptr + std::int64_t(qk_n) * kv_l))
                          : head_weights_bf16(pl.v_b);
            kernels::batched_head_gemm_bf16_f32(
                cnt, nh, vd, kv_l, static_cast<const __nv_bfloat16*>(d_attn_o.p), kv_l, nh * kv_l,
                vb_w, static_cast<float*>(d_attn_v.p), vd, nh * vd, stream,
                /*b_by_input=*/false, fused_kvb && !stq_kvb ? kvb_stride : 0);

            kernels::f32_to_bf16(static_cast<const float*>(d_attn_v.p),
                                 static_cast<__nv_bfloat16*>(d_attn_bf16.p),
                                 std::int64_t(cnt) * nh * vd, stream);
            project_f32(pl.output, static_cast<const __nv_bfloat16*>(d_attn_bf16.p), cnt,
                        static_cast<float*>(d_attn_out.p));
            kernels::add_f32(h_ptr + std::int64_t(t0) * H,
                             static_cast<const float*>(d_attn_out.p), std::int64_t(cnt) * H,
                             stream);
        }

        // 5. Pre-FFN RMSNorm (post_attention_layernorm, eps = rms_norm_eps = 1e-5).
        kernels::rms_rows(h_ptr, H, H, T, pl.post_attention_norm, cfg.rms_norm_eps,
                          static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                          static_cast<float*>(d_norm_f32.p), stream);
        const auto* ffn_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
        const auto* ffn_f32  = static_cast<const float*>(d_norm_f32.p);

        // 6a. Dense MLP (layers 0..2, unclamped SwiGLU, I=18432).
        if (pl.is_dense) {
            for (int t0 = 0; t0 < T; t0 += kDenseTile) {
                const int cnt = std::min(kDenseTile, T - t0);
                project_shared({{&pl.mlp_gate, static_cast<float*>(d_dense_gate.p)},
                                {&pl.mlp_up, static_cast<float*>(d_dense_up.p)}},
                               ffn_bf16 + std::int64_t(t0) * H, cnt);
                kernels::swiglu(static_cast<const float*>(d_dense_gate.p),
                                static_cast<const float*>(d_dense_up.p), cnt,
                                int(cfg.intermediate_size),
                                static_cast<__nv_bfloat16*>(d_dense_mid.p), stream);
                project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_dense_mid.p), cnt,
                            static_cast<float*>(d_dense_out.p));
                kernels::add_f32(h_ptr + std::int64_t(t0) * H,
                                 static_cast<const float*>(d_dense_out.p), std::int64_t(cnt) * H,
                                 stream);
            }
            // Seed decode router lookahead right after the last dense layer for layers 3, 4, 5.
            if (!rows.prompt && il + 1 == cfg.dense_layers && il + 1 < cfg.num_hidden_layers) {
                const PreparedLayer* t1 = &layers[il + 1];
                const PreparedLayer* t2 =
                    (il + 2 < cfg.num_hidden_layers && !layers[il + 2].is_dense) ? &layers[il + 2]
                                                                                 : nullptr;
                const PreparedLayer* t3 =
                    (il + 3 < cfg.num_hidden_layers && !layers[il + 3].is_dense) ? &layers[il + 3]
                                                                                 : nullptr;
                emit_lookahead_multi(h_ptr, T, t1, kLookaheadPostL1, t2, kLookaheadPreL2, t3,
                                     kLookaheadPreL3);
            }
            return;
        }

        // 6b. Fine-grained MoE (layers 3..44):
        //     256 routed experts (top-8, I=2048) + 1 shared expert (I=2048), unclamped SwiGLU.
        //     Pure FP32 sigmoid + e_score_correction_bias routing (NO cache-favoring route bias!).
        kernels::gemm_f32(int(cfg.num_experts), T, H, pl.router, ffn_f32,
                          static_cast<float*>(d_router_lg.p), stream);
        kernels::route_sigmoid_bias(static_cast<const float*>(d_router_lg.p), pl.router_bias, T,
                                    int(cfg.num_experts), top_k_moe, cfg.routed_scaling_factor,
                                    cfg.norm_topk_prob, static_cast<std::int32_t*>(d_exp_ids.p),
                                    static_cast<float*>(d_exp_wt.p), stream);

        // Emit pre-MoE lookahead for upcoming layers L+1, L+2, L+3 during decode/verify.
        if (!rows.prompt && T <= kMaxDecodeGraphT && il + 1 < cfg.num_hidden_layers) {
            const PreparedLayer* t1 = &layers[il + 1];
            const PreparedLayer* t2 =
                (il + 2 < cfg.num_hidden_layers) ? &layers[il + 2] : nullptr;
            const PreparedLayer* t3 =
                (il + 3 < cfg.num_hidden_layers) ? &layers[il + 3] : nullptr;
            emit_lookahead_multi(h_ptr, T, t1, kLookaheadPreL1, t2, kLookaheadPreL2, t3,
                                 kLookaheadPreL3);
        }

        const bool wide       = !vector_call(pl, T, rows.prompt);
        const bool need_guard = !pl.exp.gu_is_stq() && pl.exp.gate_up_format != QType::BF16 &&
                                (wide ? gguf::matrix_activation_f16_sums(pl.exp.gate_up_type)
                                      : gguf::vector_activation_f16_sums(pl.exp.gate_up_type));
        const __nv_bfloat16* moe_in_bf16 = ffn_bf16;
        const float* exp_guard           = nullptr;
        if (need_guard) {
            check_cuda(cudaMemcpyAsync(d_guard_bf16.p, ffn_bf16, std::size_t(T) * H * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "moe guard copy");
            kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), H, T,
                                   static_cast<float*>(d_moe_guard_scale.p), stream);
            moe_in_bf16 = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            exp_guard   = static_cast<const float*>(d_moe_guard_scale.p);
        }

        const auto run_shared_expert = [&](float* shared_dst) {
            project_shared({{&pl.shared_gate, static_cast<float*>(d_shared_gate.p)},
                            {&pl.shared_up, static_cast<float*>(d_shared_up.p)}},
                           ffn_bf16, T);
            kernels::swiglu(static_cast<const float*>(d_shared_gate.p),
                            static_cast<const float*>(d_shared_up.p), T,
                            int(cfg.shared_intermediate()),
                            static_cast<__nv_bfloat16*>(d_shared_mid.p), stream);
            project_f32(pl.shared_down, static_cast<const __nv_bfloat16*>(d_shared_mid.p), T,
                        shared_dst);
        };

        // In 1-sweep prompt spans, stash routing, input, and shared expert output for Pass 2.
        if (rows.span_moe != nullptr) {
            run_shared_expert(rows.span_moe->shared_f32);
            const std::size_t pairs = std::size_t(T) * std::size_t(top_k_moe);
            check_cuda(cudaMemcpyAsync(rows.span_moe->ids, d_exp_ids.p,
                                       pairs * sizeof(std::int32_t), cudaMemcpyDeviceToDevice,
                                       stream),
                       "span stash ids");
            check_cuda(cudaMemcpyAsync(rows.span_moe->weights, d_exp_wt.p, pairs * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream),
                       "span stash weights");
            check_cuda(cudaMemcpyAsync(rows.span_moe->x_in, moe_in_bf16,
                                       std::size_t(T) * std::size_t(H) * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "span stash moe input");
            if (need_guard) {
                check_cuda(cudaMemcpyAsync(rows.span_moe->guard, d_moe_guard_scale.p,
                                           std::size_t(T) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream),
                           "span stash guard");
            }
            rows.span_moe->need_guard = need_guard;
            return;
        }

        check_cuda(cudaMemsetAsync(d_moe_fixed.p, 0, std::size_t(T) * H * 8, stream),
                   "zero moe_fixed");
        auto* fixed_sums = static_cast<unsigned long long*>(d_moe_fixed.p);
        const bool mini_bank_wide =
            offload && delivery->mini_bank_slots() > 0 &&
            T > (rows.prompt ? 8 : kMaxDecodeGraphT);

        const ExpertScratch scratch{d_moe_route, d_mat_act, d_moe_gu_out, d_moe_mid_bf16,
                                    d_moe_dn_out};
        const auto* ids    = static_cast<const std::int32_t*>(d_exp_ids.p);
        const auto* wt     = static_cast<const float*>(d_exp_wt.p);
        const auto* scales = exp_guard != nullptr ? exp_guard : static_cast<const float*>(d_ones.p);

        bool shared_done = false;
        auto run_shared_once = [&]() {
            if (!shared_done) {
                run_shared_expert(static_cast<float*>(d_shared_f32.p));
                shared_done = true;
            }
        };

        if (device.size() > 1) {
            const int pairs         = T * top_k_moe;
            const ExpertInput input = expert_input(T);
            auto* pack              = static_cast<std::byte*>(expert_pack.p);
            const auto put          = [&](std::size_t at, const void* from, std::size_t bytes) {
                check_cuda(
                    cudaMemcpyAsync(pack + at, from, bytes, cudaMemcpyDeviceToDevice, stream),
                    "expert input");
            };
            put(0, moe_in_bf16, std::size_t(T) * H * 2);
            put(input.ids, ids, std::size_t(pairs) * 4);
            put(input.weights, wt, std::size_t(pairs) * 4);
            if (exp_guard != nullptr || offload) { put(input.guard, scales, std::size_t(T) * 4); }
            const std::size_t part = std::size_t(T) * H * 8;
            const std::size_t slot = expert_exchange->send(pack, input.bytes, stream);
            for (std::size_t r = 1; r < device.size(); ++r) {
                RankBinding bind(device, r);
                cudaStream_t rst = device.rank(r).stream;
                auto* in =
                    static_cast<std::byte*>(expert_exchange->receive(r, input.bytes, slot, rst));
                auto* own         = reinterpret_cast<std::int32_t*>(in + input.ids);
                const auto* scale = reinterpret_cast<const float*>(in + input.guard);
                auto* fixed       = static_cast<unsigned long long*>(expert_exchange->part(r));
                check_cuda(cudaMemsetAsync(fixed, 0, part, rst), "zero peer sums");
                expert_part(pl, r, own, own, reinterpret_cast<const float*>(in + input.weights),
                            reinterpret_cast<const __nv_bfloat16*>(in),
                            exp_guard != nullptr ? scale : nullptr, scale, T, wide,
                            {rank_route[r], rank_act[r], rank_gu[r], rank_mid[r], rank_dn[r]},
                            fixed, rst);
                expert_exchange->reply(r, part, slot, rst);
            }
            expert_part(pl, 0, ids, static_cast<std::int32_t*>(own_ids.p), wt, moe_in_bf16,
                        exp_guard, scales, T, wide, scratch, fixed_sums, stream);
            std::vector<const unsigned long long*> parts;
            for (void* received : expert_exchange->collect(stream)) {
                parts.push_back(static_cast<const unsigned long long*>(received));
            }
            gguf::add_fixed_parts(fixed_sums, parts.data(), int(parts.size()),
                                  std::int64_t(T) * H, stream);
        } else if (mini_bank_wide) {
            run_shared_once();
            run_delivered_mini_bank(pl, ids, wt, moe_in_bf16, exp_guard, T, scratch, fixed_sums,
                                    stream);
        } else if (offload) {
            // Overlap shared expert computation inside before_await ONLY for narrow decode/verify
            // where routed STQ input lives in dedicated d_moe_stq_x (never aliases d_mat_act).
            std::function<void()> overlap;
            if (!wide && !need_guard && T <= ops::detail::kStqDecodeTokens &&
                (!pl.exp.gu_is_stq() || d_moe_stq_x.p != nullptr)) {
                overlap = run_shared_once;
            }
            run_delivered(pl, 0, ids, wt, moe_in_bf16, exp_guard, scales, T, wide, scratch,
                          fixed_sums, stream, std::move(overlap));
        } else {
            run_experts_gpu(
                pl, {static_cast<const void* const*>(pl.exp_tables.p), int(cfg.num_experts), 0},
                ids, wt, moe_in_bf16, exp_guard, T, wide, scratch, fixed_sums, stream);
        }

        run_shared_once();
        run_block_post_moe(il, T, h_ptr, fixed_sums, static_cast<const float*>(d_shared_f32.p),
                           !rows.prompt);
    }

    void run_block_post_moe(std::uint32_t il, int T, float* h_ptr,
                            const unsigned long long* fixed_sums, const float* shared_f32,
                            bool emit_post_la) {
        const int H = int(cfg.hidden_size);
        kernels::moe_combine_replace(static_cast<float*>(d_moe_out_f32.p), T, H, nullptr, nullptr,
                                     int(cfg.top_k_experts), fixed_sums, stream);
        kernels::add_two_f32(h_ptr, static_cast<const float*>(d_moe_out_f32.p), shared_f32,
                             std::int64_t(T) * H, stream);
        if (emit_post_la && T <= kMaxDecodeGraphT && il + 1 < cfg.num_hidden_layers &&
            !layers[il + 1].is_dense) {
            emit_lookahead_multi(h_ptr, T, &layers[il + 1], kLookaheadPostL1);
        }
    }

    void execute_body(int T, int single_seq, bool multi_seq, int logit_rows,
                      const std::int32_t* d_pos_override, bool prompt, int logit_dst_row = 0,
                      int first_position = -1) {
        const auto* d_pos =
            d_pos_override ? d_pos_override : static_cast<const std::int32_t*>(d_positions.p);
        const auto* d_seq = multi_seq ? static_cast<const std::int32_t*>(d_sequences.p) : nullptr;
        auto* h_ptr       = static_cast<float*>(d_h.p);

        embed(static_cast<const std::int32_t*>(d_tokens.p), T, h_ptr);

        const bool mini_bank_wide =
            delivery && delivery->mini_bank_slots() > 0 && T > (prompt ? 8 : kMaxDecodeGraphT);
        SweepScope sweep_scope(*this, mini_bank_wide);
        if (mini_bank_wide) { delivery->sweep_prepare(stream, T > 256); }

        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            run_block(il, {.tokens         = T,
                           .h              = h_ptr,
                           .positions      = d_pos,
                           .sequences      = d_seq,
                           .sequence       = single_seq,
                           .first_position = first_position,
                           .prompt         = prompt});
        }
        join_lookahead();
        if (mini_bank_wide) { sweep_scope.finish(); }
        if (logit_rows > 0) { head(h_ptr, T, logit_rows, logit_dst_row); }
    }

    void settle_graph() {
        if (!graph_waits) { return; }
        for_deliveries([&](std::size_t rank, ExpertDelivery& from, auto, auto) {
            RankBinding bind(device, rank);
            from.settle();
        });
        graph_waits = false;
    }

    void run_rows(int T) {
        if (!options.cuda_graphs || T > kMaxDecodeGraphT) {
            WideScratchGuard wsg(*this, T > kMaxDecodeGraphT);
            settle_graph();
            execute_body(T, 0, true, T, nullptr, false);
            return;
        }
        auto& entry = decode_graphs[T];
        if (!entry.warmed) {
            settle_graph();
            if (phase_elastic && phase_wide_mapped) { ensure_wide_phase_scratch(false); }
            execute_body(T, 0, true, T, nullptr, false);
            entry.warmed = true;
            return;
        }
        if (!entry.exec.ready()) {
            settle_graph();
            if (phase_elastic && phase_wide_mapped) { ensure_wide_phase_scratch(false); }
            entry.def.capture(stream, [&] { execute_body(T, 0, true, T, nullptr, false); });
            entry.exec.instantiate(entry.def);
        }
        entry.exec.launch(stream);
        graph_waits = delivery != nullptr;
    }

    void back(std::uint32_t sequence, std::uint32_t end) {
        if (pages) {
            if (!pages->reserve(sequence, end, stream)) {
                throw DeviceMemoryExhausted("Xing4.1-Flash: KV page pool exhausted for " +
                                            std::to_string(end) + " positions of sequence " +
                                            std::to_string(sequence));
            }
        } else if (growing_kv) {
            ensure_kv_backed(sequence, end);
        }
    }

    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (pages) {
            check_cuda(cudaStreamSynchronize(stream), "trim_pages");
            pages->trim(sequence, std::max(tokens, positions.at(sequence)));
        } else if (growing_kv && tokens == 0) {
            release_kv(sequence);
        }
    }

    void forward_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, const ScoreRows& score = {}) {
        const int n      = int(tokens.size());
        const int c      = int(score.chunk(options.prefill_chunk, Executor::kMaxLogitRows));
        const int last_t = n - (n - 1) / c * c;
        if (std::uint32_t(n) > span_tokens ||
            logit_rows > std::min(std::uint32_t(last_t), Executor::kMaxLogitRows)) {
            throw std::invalid_argument("Xing4.1-Flash forward: invalid prompt span");
        }
        WideScratchGuard wsg(*this, n > kMaxDecodeGraphT);
        device.activate_rank(0);
        settle_graph();
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Xing4.1-Flash forward exceeds max_context");
        }
        const SpanLayout layout = span_layout(std::size_t(n));
        GrowableRegion borrowed;
        const SpanGuard guard{delivery.get(), borrowed, stream};
        if (span_borrow) {
            borrowed = borrow_span(*delivery, layout.bytes, kKernelReserve);
            if (!borrowed) {
                const std::size_t half = half_span(std::size_t(n), std::size_t(c));
                if (score.take != nullptr) {
                    if (half == 0) {
                        score_chunk_rows(sequence, tokens, score);
                        return;
                    }
                    forward_span(sequence, tokens.first(half), 0, score);
                    forward_span(sequence, tokens.subspan(half), 0, score.from(half));
                    return;
                }
                forward_into(sequence, tokens.first(half), 0, 0);
                forward_into(sequence, tokens.subspan(half), logit_rows, 0);
                return;
            }
        }
        back(sequence, pos0 + std::uint32_t(n));
        auto* base           = static_cast<std::byte*>(span_borrow ? borrowed.data() : span_rows.p);
        auto* h              = reinterpret_cast<float*>(base);
        auto* d_tok          = reinterpret_cast<std::int32_t*>(base + layout.tokens);
        auto* d_pos          = reinterpret_cast<std::int32_t*>(base + layout.positions);
        auto* span_vis_pos   = reinterpret_cast<std::int32_t*>(base + layout.vis_pos);
        auto* span_vis_count = reinterpret_cast<std::int32_t*>(base + layout.vis_count);

        staged->synchronize();
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + n;
        std::memcpy(h_tok, tokens.data(), std::size_t(n) * 4);
        for (int i = 0; i < n; ++i) { h_pos[i] = int(pos0) + i; }
        check_cuda(cudaMemcpyAsync(d_tok, h_tok, std::size_t(n) * 4, cudaMemcpyHostToDevice, stream),
                   "span tokens H2D");
        check_cuda(cudaMemcpyAsync(d_pos, h_pos, std::size_t(n) * 4, cudaMemcpyHostToDevice, stream),
                   "span pos H2D");
        embed(d_tok, n, h);

        const int widest_chunk    = std::min(c, n);
        const bool mini_bank_wide = delivery && delivery->mini_bank_slots() > 0 && widest_chunk > 8;
        const bool span_one_sweep = mini_bank_wide && n > c && device.size() == 1;
        SweepScope sweep_scope(*this, mini_bank_wide);
        if (mini_bank_wide) {
            delivery->sweep_prepare(stream, span_one_sweep || widest_chunk > 256);
        }

        auto* span_ids        = reinterpret_cast<std::int32_t*>(base + layout.moe_ids);
        auto* span_wt         = reinterpret_cast<float*>(base + layout.moe_wt);
        auto* span_in         = reinterpret_cast<__nv_bfloat16*>(base + layout.moe_in);
        auto* span_guard      = reinterpret_cast<float*>(base + layout.moe_guard);
        auto* span_fixed      = reinterpret_cast<unsigned long long*>(base + layout.moe_fixed);
        auto* span_shared_f32 = reinterpret_cast<float*>(base + layout.shared_f32);
        const std::size_t H     = cfg.hidden_size;
        const std::size_t top_k = cfg.top_k_experts;
        const std::size_t idx_k = cfg.index_topk;
        const ExpertScratch span_scratch{d_moe_route, d_mat_act, d_moe_gu_out, d_moe_mid_bf16,
                                         d_moe_dn_out};

        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            if (span_one_sweep && !layers[il].is_dense) {
                bool layer_need_guard = false;
                for (int row = 0; row < n; row += c) {
                    const int t = std::min(c, n - row);
                    SpanMoECapture cap{};
                    cap.ids        = span_ids + std::size_t(row) * top_k;
                    cap.weights    = span_wt + std::size_t(row) * top_k;
                    cap.x_in       = span_in + std::size_t(row) * H;
                    cap.guard      = span_guard + std::size_t(row);
                    cap.shared_f32 = span_shared_f32 + std::size_t(row) * H;
                    run_block(il, {.tokens         = t,
                                   .h              = h + std::size_t(row) * H,
                                   .positions      = d_pos + row,
                                   .sequence       = int(sequence),
                                   .first_position = int(pos0) + row,
                                   .prompt         = true,
                                   .vis_pos        = span_vis_pos + std::size_t(row) * idx_k,
                                   .vis_count      = span_vis_count + row,
                                   .span_moe       = &cap});
                    layer_need_guard = cap.need_guard;
                }
                run_delivered_mini_bank_span(layers[il], n, c, span_ids, span_wt, span_in,
                                             layer_need_guard ? span_guard : nullptr, span_scratch,
                                             span_fixed, stream);
                for (int row = 0; row < n; row += c) {
                    const int t = std::min(c, n - row);
                    run_block_post_moe(il, t, h + std::size_t(row) * H,
                                       span_fixed + std::size_t(row) * H,
                                       span_shared_f32 + std::size_t(row) * H, false);
                }
            } else {
                for (int row = 0; row < n; row += c) {
                    const int t = std::min(c, n - row);
                    run_block(il, {.tokens         = t,
                                   .h              = h + std::size_t(row) * H,
                                   .positions      = d_pos + row,
                                   .sequence       = int(sequence),
                                   .first_position = int(pos0) + row,
                                   .prompt         = true,
                                   .vis_pos        = span_vis_pos + std::size_t(row) * idx_k,
                                   .vis_count      = span_vis_count + row});
                }
            }
        }
        join_lookahead();
        if (mini_bank_wide) { sweep_scope.finish(); }
        staged->record(stream);
        if (logit_rows > 0) { head(h, n, int(logit_rows), 0); }
        for (int row = 0; row < n; row += c) {
            const int t = std::min(c, n - row);
            if (!score.before(std::size_t(row + t))) { continue; }
            head(h + std::size_t(row) * H, t, t, 0);
            score.hand(std::size_t(row), row_logits(std::size_t(t)));
        }
        if (span_borrow) { return_span(*delivery, borrowed, stream); }
        positions[sequence]     = pos0 + std::uint32_t(n);
        rewind_floors[sequence] = 0;
    }

    [[nodiscard]] Tensor row_logits(std::size_t rows) const {
        return Tensor(d_logits_bf16.p, DType::BF16,
                      {std::int32_t(cfg.vocab_size), std::int32_t(rows)});
    }

    void score_chunk_rows(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          const ScoreRows& rows) {
        score_chunks(tokens, std::min(options.prefill_chunk, Executor::kMaxLogitRows), rows,
                     [&](std::span<const std::int32_t> part, std::uint32_t logit_rows) {
                         forward_into(sequence, part, logit_rows, 0);
                         return row_logits(part.size());
                     });
    }

    void forward_into(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, int logit_dst_row) {
        if (tokens.empty()) { return; }
        WideScratchGuard wsg(*this, int(tokens.size()) > kMaxDecodeGraphT);
        if (tokens.size() > options.prefill_chunk && tokens.size() <= span_tokens &&
            logit_dst_row == 0) {
            forward_span(sequence, tokens, logit_rows);
            return;
        }
        if (tokens.size() > options.prefill_chunk || logit_rows > Executor::kMaxLogitRows ||
            logit_rows > tokens.size()) {
            throw std::invalid_argument(
                "Xing4.1-Flash forward: invalid token or logit_rows count");
        }
        device.activate_rank(0);
        settle_graph();
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Xing4.1-Flash forward exceeds max_context");
        }
        back(sequence, pos0 + std::uint32_t(tokens.size()));
        const int T = int(tokens.size());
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
        staged->record(stream);
        execute_body(T, int(sequence), false, int(logit_rows), nullptr, true, logit_dst_row,
                     int(pos0));
        positions[sequence]     = pos0 + std::uint32_t(T);
        rewind_floors[sequence] = 0;
    }

    // ---- Context Image Save/Load (Pure Append-Only KV + Indexer K) -------------------------------

    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    [[nodiscard]] std::uint64_t row_bytes_for(std::uint32_t tokens) const noexcept {
        return std::uint64_t(tokens) *
               (std::uint64_t(kv_caches.size()) * std::uint64_t(lat_dim) * sizeof(__half) +
                std::uint64_t(idx_k_caches.size()) * std::uint64_t(cfg.index_dim) * sizeof(__half));
    }

    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages_span, std::size_t page_bytes, bool save,
                    std::size_t first_page = 0) {
        std::size_t at  = 0;
        const auto copy = [&](const KvPlane& plane, std::size_t offset, std::size_t bytes) {
            auto* state = static_cast<std::byte*>(plane.p) + offset;
            while (bytes > 0) {
                const std::size_t piece = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host         = pages_span[at / page_bytes] + at % page_bytes;
                if (at / page_bytes >= first_page) {
                    copy_image_run(state, host, piece, save, stream);
                }
                state += piece;
                at += piece;
                bytes -= piece;
            }
        };
        const std::size_t kv_b  = std::size_t(lat_dim) * sizeof(__half);
        const std::size_t idx_b = std::size_t(cfg.index_dim) * sizeof(__half);
        const auto copy_range   = [&](std::size_t begin, std::size_t end) {
            for (const auto& p : kv_caches) {
                copy(p, (std::size_t(sequence) * options.max_context + begin) * kv_b,
                     (end - begin) * kv_b);
            }
            for (const auto& p : idx_k_caches) {
                copy(p, (std::size_t(sequence) * options.max_context + begin) * idx_b,
                     (end - begin) * idx_b);
            }
        };
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            copy_range(begin, begin + kImageBlockTokens);
        }
        if (whole < position) { copy_range(whole, position); }
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, std::move(options))) {}

Executor::~Executor() = default;

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    ExecutorMemory m = rank_memory(0);
    for (std::size_t r = 1; r < impl_->device.size(); ++r) {
        const ExecutorMemory own = rank_memory(r);
        m.workspace_bytes += own.workspace_bytes;
        m.experts.cache_bytes += own.experts.cache_bytes;
        m.experts.bank_bytes += own.experts.bank_bytes;
        m.experts.metadata_bytes += own.experts.metadata_bytes;
        m.experts.pinned_bytes += own.experts.pinned_bytes;
        m.experts.cache_slots += own.experts.cache_slots;
        m.experts.banks += own.experts.banks;
        m.experts.lent_slots += own.experts.lent_slots;
        m.experts.experts += own.experts.experts;
    }
    return m;
}

ExecutorMemory Executor::rank_memory(std::size_t rank) const noexcept {
    ExecutorMemory m;
    if (rank == 0) {
        m.kv_bytes        = impl_->kv_virtual_bytes;
        m.kv_backed_bytes = impl_->kv_bytes_total;
        m.workspace_bytes = impl_->workspace_bytes_total;
        if (impl_->pages) {
            m.kv_pages          = impl_->pages->pages();
            m.kv_page_bytes     = impl_->pages->page_bytes();
            m.kv_page_positions = impl_->pages->positions(0);
        }
    } else {
        if (impl_->expert_exchange) {
            m.workspace_bytes = impl_->expert_exchange->device_bytes(rank);
        }
        for (const auto* scratch : {&impl_->rank_act, &impl_->rank_route, &impl_->rank_gu,
                                    &impl_->rank_mid, &impl_->rank_dn}) {
            if (rank < scratch->size()) { m.workspace_bytes += (*scratch)[rank].bytes; }
        }
        if (rank < impl_->expert_peers.size()) {
            m.workspace_bytes += impl_->expert_peers[rank].cpu_input.bytes;
        }
    }
    impl_->for_deliveries([&](std::size_t r, const ExpertDelivery& from, auto, auto) {
        if (r == rank) { m.experts = from.memory(); }
    });
    return m;
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    impl_->positions.at(sequence)     = 0;
    impl_->rewind_floors.at(sequence) = 0;
    impl_->image_floors.lower(sequence, 0);
    if (!keep_pages) { impl_->trim_pages(sequence, 0); }
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return impl_->pages ? impl_->pages->pages() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->pages->reserve(sequence, tokens, impl_->stream);
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    impl_->trim_pages(sequence, tokens);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::warm_up() {
    warm_up_calls();
    const auto& profile = impl_->options.expert_profile;
    impl_->for_deliveries(
        [&](std::size_t rank, ExpertDelivery& from, std::uint32_t first, std::uint32_t last) {
            RankBinding bind(impl_->device, rank);
            ExpertRouteCounts own;
            if (profile) {
                for (const auto& block : *profile) {
                    own.emplace_back(block.begin() + first, block.begin() + last);
                }
            }
            from.drain();
            from.prime(profile ? &own : nullptr);
        });
    impl_->for_deliveries([&](std::size_t rank, ExpertDelivery& from, auto, auto) {
        RankBinding bind(impl_->device, rank);
        std::size_t free_bytes = 0, total_bytes = 0;
        check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory after warm-up");
        from.set_keep_free_bytes(std::min<std::uint64_t>(impl_->delivery_keep_free, free_bytes));
    });
    impl_->startup_stats = {};
    impl_->startup_stats = expert_stats();
}

void Executor::warm_up_calls() {
    constexpr std::int32_t token = 1;
    const auto& options          = impl_->options;
    const auto graph_rows        = std::uint32_t(kMaxDecodeGraphT);
    const auto prompt_tokens =
        std::min({16U, options.prefill_chunk, (options.max_context + 1) / 2});
    std::vector<std::uint32_t> sequences;
    const auto back_to_prompt = [&] {
        for (const std::uint32_t s : sequences) {
            impl_->positions[s] = s == 0 ? prompt_tokens : 1;
        }
    };
    for (std::uint32_t s = 0; s < std::min(options.sequences, graph_rows); ++s) {
        if (paged_kv() && !reserve_pages(s, prompt_tokens + graph_rows)) { break; }
        const std::vector<std::int32_t> prompt(s == 0 ? prompt_tokens : 1, token);
        forward(s, prompt, 1);
        sequences.push_back(s);
        const std::vector<std::int32_t> next(sequences.size(), token);
        for (int pass = 0; pass < 2; ++pass) {
            decode(sequences, next);
            back_to_prompt();
        }
    }
    const auto widest = std::min(verify_tokens() + 1, graph_rows);
    for (auto rows = std::uint32_t(sequences.size()) + 1; !sequences.empty() && rows <= widest;
         ++rows) {
        if (prompt_tokens + rows > options.max_context) { break; }
        const std::vector<std::int32_t> row(rows, token);
        for (int pass = 0; pass < 2; ++pass) {
            const std::uint32_t one = 1;
            verify({&sequences[0], 1}, row);
            commit({&sequences[0], 1}, {&one, 1});
            back_to_prompt();
        }
    }
    impl_->settle_graph();
    for (const std::uint32_t s : sequences) { reset(s); }
}

void Executor::check_experts() const {
    impl_->for_deliveries([](auto, const ExpertDelivery& from, auto, auto) { from.check(); });
}

void Executor::recover() {
    impl_->device.synchronize();
    impl_->for_deliveries([&](std::size_t rank, ExpertDelivery& from, auto, auto) {
        RankBinding bind(impl_->device, rank);
        from.recover();
    });
}

ExpertDeliveryStats Executor::expert_stats() const {
    ExpertDeliveryStats sum;
    impl_->for_deliveries(
        [&](auto, const ExpertDelivery& from, auto, auto) { sum = sum + from.stats(); });
    return sum - impl_->startup_stats;
}

ExpertRouteCounts Executor::expert_totals() const {
    ExpertRouteCounts all;
    impl_->for_deliveries([&](auto, const ExpertDelivery& from, auto, auto) {
        const auto own = from.totals();
        all.resize(own.size());
        for (std::size_t block = 0; block < own.size(); ++block) {
            all[block].insert(all[block].end(), own[block].begin(), own[block].end());
        }
    });
    return all;
}

std::string Executor::expert_cpu_description() const {
    std::string all;
    impl_->for_deliveries([&](auto, const ExpertDelivery& from, auto, auto) {
        const std::string own = from.cpu_description();
        if (!own.empty()) { all += (all.empty() ? "" : " and ") + own; }
    });
    return all;
}

std::vector<std::uint32_t> Executor::expert_ends() const {
    std::vector<std::uint32_t> ends;
    for (const auto& range : impl_->expert_ranges) { ends.push_back(range.second); }
    return ends;
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->span_tokens != 0 ? impl_->span_tokens : impl_->options.prefill_chunk;
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    const ScoreRows rows{.take = &take, .first = first_row};
    const std::size_t step = impl_->span_tokens != 0 ? impl_->span_tokens : tokens.size();
    for (std::size_t at = 0; at < tokens.size(); at += step) {
        const auto part = tokens.subspan(at, std::min(step, tokens.size() - at));
        if (impl_->span_tokens != 0) {
            impl_->forward_span(sequence, part, 0, rows.from(at));
        } else {
            impl_->score_chunk_rows(sequence, part, rows.from(at));
        }
    }
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows) {
    impl_->forward_into(sequence, tokens, logit_rows, 0);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    if (lengths.empty() || lengths.size() > kMaxLogitRows) {
        throw std::invalid_argument("Xing4.1-Flash forward_branches: invalid branch count");
    }
    const std::uint32_t pos0 = impl_->positions.at(sequence);
    std::size_t off          = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        impl_->forward_into(sequence, tokens.subspan(off, lengths[b]), 1, int(b));
        impl_->positions.at(sequence) = pos0;
        impl_->image_floors.lower(sequence, pos0);
        off += lengths[b];
    }
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    if (!prompt.empty()) { forward(sequence, prompt, 0); }
    forward_branches(sequence, tokens, lengths);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    if (pieces.empty()) { return; }
    int out_i = 0;
    for (const auto& p : pieces) {
        impl_->forward_into(p.sequence, p.tokens, p.logits ? 1U : 0U, p.logits ? out_i++ : 0);
    }
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    if (sequences.empty() || sequences.size() != tokens.size()) {
        throw std::invalid_argument("Xing4.1-Flash decode: mismatched sequences/tokens");
    }
    impl_->device.activate_rank(0);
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
            throw std::invalid_argument("Xing4.1-Flash decode exceeds max_context");
        }
        impl_->back(s, p + 1);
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
    impl_->staged->record(impl_->stream);
    impl_->run_rows(T);
    for (int i = 0; i < T; ++i) { ++impl_->positions[sequences[i]]; }
}

Tensor Executor::logits(std::uint32_t rows) const {
    return Tensor{impl_->d_logits_bf16.p, DType::BF16,
                  {std::int32_t(impl_->cfg.vocab_size), std::int32_t(rows)}};
}

std::uint32_t Executor::draft_tokens() const noexcept { return 0; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts(); }

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens,
                      std::span<const std::uint32_t> widths) {
    if (sequences.empty() || tokens.empty()) {
        throw std::invalid_argument("Xing4.1-Flash verify: empty input");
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
    impl_->verify_seqs.assign(sequences.begin(), sequences.end());
    impl_->verify_widths = w;

    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    int row = 0;
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        const std::uint32_t s  = sequences[j];
        const std::uint32_t p0 = impl_->positions.at(s);
        if (p0 + w[j] > impl_->options.max_context) {
            throw std::invalid_argument("Xing4.1-Flash verify exceeds max_context");
        }
        impl_->back(s, p0 + w[j]);
        for (std::uint32_t k = 0; k < w[j]; ++k) {
            h_pos[row] = int(p0 + k);
            h_seq[row] = int(s);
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
    impl_->staged->record(impl_->stream);
    impl_->run_rows(T);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> accepted) {
    if (sequences.size() != accepted.size()) {
        throw std::invalid_argument("Xing4.1-Flash commit: size mismatch");
    }
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        impl_->positions.at(sequences[i]) += accepted[i];
    }
}

SequenceSnapshot Executor::snapshot(std::uint32_t sequence) {
    SequenceSnapshot out;
    snapshot(sequence, out);
    return out;
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Xing4.1-Flash checkpoints are disabled");
    }
    out = {impl_->positions.at(sequence)};
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& snap) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Xing4.1-Flash checkpoints are disabled");
    }
    impl_->positions.at(sequence)     = snap.position;
    impl_->rewind_floors.at(sequence) = 0;
    impl_->image_floors.lower(sequence, snap.position);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    const std::uint32_t cur = impl_->positions.at(sequence);
    if (position < impl_->rewind_floors.at(sequence) || position > cur) { return 0; }
    return cur - impl_->rewind_floors.at(sequence);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    const std::uint32_t pos = impl_->positions.at(sequence);
    if (tokens == 0) { return true; }
    if (tokens > pos) { return false; }
    const std::uint32_t target = pos - tokens;
    impl_->positions.at(sequence) = target;
    impl_->image_floors.lower(sequence, target);
    return true;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    return impl_->row_bytes_for(position);
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->row_bytes_for(impl_->image_blocks(position) * kImageBlockTokens);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages_span, std::size_t page_bytes,
                                   std::size_t first_page) {
    const std::uint32_t pos = at != nullptr ? at->position : impl_->positions.at(sequence);
    if (page_bytes == 0 || std::uint64_t(pages_span.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Xing4.1-Flash save_image: insufficient page storage");
    }
    impl_->device.activate_rank(0);
    impl_->copy_image(sequence, pos, pages_span, page_bytes, true, first_page);
    return {pos};
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages_span, std::size_t page_bytes) {
    const std::uint32_t pos = image.position;
    if (page_bytes == 0 || std::uint64_t(pages_span.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Xing4.1-Flash load_image: truncated page storage");
    }
    impl_->device.activate_rank(0);
    impl_->back(sequence, pos);
    impl_->copy_image(sequence, pos, pages_span, page_bytes, false);
    impl_->positions.at(sequence)     = pos;
    impl_->rewind_floors.at(sequence) = 0;
    impl_->image_floors.loaded(sequence);
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

} // namespace ninfer::models::xing4_1_flash
