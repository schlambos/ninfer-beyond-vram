#include "models/raon1/executor.h"

#include "core/decode_graph.h"
#include "core/device_wait.h"
#include "core/growable_region.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/dspine/runtime.h"
#include "models/inkling2/cpu_experts.h"
#include "models/raon1/kernels.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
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

    std::vector<PreparedLayer> layers;
    std::vector<int> rda_layers;
    std::vector<int> mla_layers;
    std::vector<SeqState> seqs;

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
    ExpertDeliveryStats expert_startup_stats{};
    mutable std::mutex expert_stats_mutex;
    bool kv_grows = false;
    DeviceBuffer d_cpu_input_buf;

    // Optional DFlash2 drafter runtime
    std::unique_ptr<dspine::Runtime> spine;
    std::vector<int> spine_tap_after;
    DeviceBuffer d_spine_tap_bf16;
    DeviceBuffer d_head_work_buf;
    std::unique_ptr<WorkspaceArena> head_work;

    // CUDA Graph cache for decode (T=1) & verify (T=2..max_verify_w)
    std::unordered_map<std::uint32_t, GraphEntry> graphs;
    std::unique_ptr<PinnedHostBuffer> h_meta;
    // Lazy pinned host staging for layer-major prompt spans (zero VRAM cost, 1x layer bank copy per 4096 tokens!)
    static constexpr std::uint32_t kPromptSpanTokens = 8192;
    std::unique_ptr<PinnedHostBuffer> h_span_meta;
    std::unique_ptr<PinnedHostBuffer> h_span;
    std::unique_ptr<PinnedHostBuffer> h_span_taps;

    // Persistent step buffers + single aliased phase WorkspaceArena
    int max_T              = 0;
    int logits_cap         = 0;
    int max_mla_splits     = 16;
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

        // Phase 2: MLA peak
        const std::size_t mla_partial_b = align256(
            kernels::mla_attention_workspace_floats(int(max_verify_w * options.sequences), n_h,
                                                    kv_lora, max_mla_splits) * 4);
        const std::size_t mla_peak =
            align256(std::size_t(max_T) * q_lora * 4) +
            align256(std::size_t(max_T) * q_lora * 2) +
            align256(std::size_t(max_T) * n_h * (qk_n + qk_e) * 4) +
            align256(std::size_t(max_T) * (kv_lora + qk_e) * 4) +
            align256(std::size_t(max_T) * n_h * qk_n * 2) +
            align256(std::size_t(max_T) * n_h * qk_e * 2) +
            align256(std::size_t(max_T) * n_h * kv_lora * 4) +
            align256(std::size_t(max_T) * n_h * (kv_lora + qk_e) * 2) +
            mla_partial_b +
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
            if (any_cpu && (!options.expert_dma_share || *options.expert_dma_share < 1.0F)) {
                cpu_experts = std::make_unique<inkling2::CpuExperts>(
                    std::move(cpu_layers), std::move(empty_scales), H, W_moe, K, cfg.situ_beta,
                    cfg.situ_linear_beta);
                dopts.cpu.products           = cpu_experts.get();
                dopts.cpu.input_bytes        = cpu_experts->input_bytes();
                dopts.cpu.product_bytes      = cpu_experts->product_bytes();
                dopts.cpu.threads            = options.expert_cpu_threads;
                dopts.cpu.promote_misses     = options.expert_promote_misses;
                dopts.cpu.bg_fills_per_token = options.expert_bg_fills_per_token;
                dopts.cpu.pace_rounds        = options.expert_pace_rounds;
                if (!options.expert_cache_bytes &&
                    model.expert_residency() == ExpertResidency::Host && options.sequences == 1) {
                    // Ported from AW1 / inkling2 host-expert tier & cost-aware async promotion defaults.
                    if (dopts.cpu.promote_misses == 0) { dopts.cpu.promote_misses = 2; }
                    if (dopts.cpu.bg_fills_per_token == 0) { dopts.cpu.bg_fills_per_token = 1; }
                    dopts.cpu.bg_fill_max_bytes = 16ULL << 20;
                    dopts.cpu.pace_rounds       = true;
                    dopts.tier.cost_aware       = true;
                    dopts.tier.decay            = 0.95F;
                    dopts.tier.gain_ratio       = 1.5F;
                    dopts.tier.min_gain         = 2.0F;
                }
                if (options.expert_dma_share) {
                    dopts.cpu.share   = 1.0 - double(*options.expert_dma_share);
                    dopts.cpu.balance = false;
                } else {
                    dopts.cpu.balance = true;
                }
                d_cpu_input_buf = alloc_ws(std::max(cpu_experts->input_bytes(),
                                                    gguf::vector_activation_bytes(H, max_verify_w * options.sequences)));
            }
            delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                        std::move(del_layers), dopts);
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

    // Projection using pre-quantized Q8_1 vector activation (avoids redundant quantizations!)
    void project_f32_q8(const LinearMatrix& m, const void* q8_act, int T, float* out) {
        const gguf::VectorOutput vout{.f32 = out, .column_stride = m.rows};
        gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, q8_act, T, vout, stream);
    }

    // Generic linear projection: out[T][m.rows] FP32 = x[T][m.k] BF16 @ W.T
    void project_f32(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out) {
        auto sc = phase_arena->scope();
        if (m.is_bf16) {
            const std::size_t scratch_floats = std::size_t(m.rows) * m.k + std::size_t(T) * m.k;
            float* scratch = nullptr;
            if (T > 8 && scratch_floats <= std::size_t(576) * cfg.hidden_size + std::size_t(max_T) * cfg.hidden_size + 4096) {
                scratch = static_cast<float*>(phase_arena->alloc_bytes(scratch_floats * 4).data);
            }
            kernels::gemm_bf16_f32(m.rows, T, m.k, m.bf16, x, out, scratch, scratch_floats, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            void* act = phase_arena->alloc_bytes(gguf::vector_activation_bytes(m.k, T)).data;
            gguf::quantize_vector_activation(x, m.k, T, nullptr, act, stream,
                                             gguf::vector_activation_transposed(m.ggml, T));
            project_f32_q8(m, act, T, out);
            return;
        }
        // Reuse NInfer's ops::linear for all wide quantized shapes: automatically dispatches
        // MMQ (with tail for k%256!=0 like shared_down/mlp_down) and dequant+cuBLAS GEMM for
        // non-128 row shapes (shared_gate/up 1088, mla_q_a 576)!
        Tensor x_t(const_cast<__nv_bfloat16*>(x), DType::BF16, {m.k, T, 1, 1});
        Tensor out_t(out, DType::FP32, {m.rows, T, 1, 1});
        ops::linear(x_t, m.w, out_t, m.policy, *phase_arena, stream);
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

        const auto project = [&](const std::int32_t* active_ids, unsigned long long* dst_fixed) {
            const auto routing = gguf::moe_sort_routes(active_ids, pairs, E, d_moe_route, stream);
            if (use_mat_gu) {
                const auto plan = gguf::moe_matrix_activation(pl.exp_gu_ggml, H, false);
                gguf::quantize_moe_matrix_activation(plan, x_bf16, routing, pairs, K, d_moe_act,
                                                     stream);
                gguf::moe_matrix_product(pl.exp_gu_ggml, t_gu, routing, max_a, pairs, true,
                                         d_moe_act, d_moe_gu, stream);
            } else {
                check_cuda(cudaMemsetAsync(d_moe_gu, 0, std::size_t(pairs) * 2 * W_moe * 4, stream),
                           "zero moe_gu");
                gguf::MoeOutput mo;
                mo.f32          = d_moe_gu;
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
                kernels::situ_q8(d_moe_gu, pairs, W_moe, cfg.situ_beta, cfg.situ_linear_beta,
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
            delivery->await(stream);
            if (use_mat_dn) {
                project(split->missing_ids, fixed_tmp);
                const unsigned long long* part = fixed_tmp;
                gguf::add_fixed_parts(fixed_sums, &part, 1, std::int64_t(T) * H, stream);
            } else {
                project(split->missing_ids, fixed_sums);
            }
        } else {
            project(ids, fixed_sums);
        }
    }

    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body) {
        if (!options.cuda_graphs) {
            body();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (entry.failed) {
            body();
            return;
        }
        if (!entry.warmed) {
            check_cuda(ninfer::wait_for_stream(stream), "graph warm sync");
            body();
            entry.warmed = true;
            return;
        }
        if (!entry.executable.ready()) {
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
                    body();
                    return;
                }
            }
        }
        entry.executable.launch(stream);
    }

    bool run_layer_step(std::uint32_t seq, std::uint32_t il, int T, int logit_rows,
                        bool is_prefill, bool is_verify, int splits_override, bool store_tap) {
        const int H        = int(cfg.hidden_size);
        const int rda_d    = int(cfg.rda_dim());
        const int rda_h    = int(cfg.rda_num_heads);
        const int rda_hd   = int(cfg.rda_head_dim);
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
        const int live_sl  = seqs[seq].rda_live_slot;
        const int dst_sl   = is_verify ? (1 - live_sl) : live_sl;
        const bool offload = delivery != nullptr;
        const bool wide    = T > 8;
        const auto& pl     = layers[il];


            // 2a. Attention mHC pre + input_norm
            kernels::hc_pre_norm(h_ptr, pl.hc_attn_fn, pl.hc_attn_scale, pl.hc_attn_base,
                                 pl.input_norm, T, H, cfg.mhc_eps, cfg.rms_norm_eps,
                                 cfg.mhc_magnitude, static_cast<float*>(d_hc_post.p),
                                 static_cast<float*>(d_hc_comb.p),
                                 static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                 static_cast<float*>(d_norm_f32.p), stream);
            const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
            const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);

            // KRAFTON Layer-24 prefill fast path: only write MLA KV when no logits & no tap needed
            if (il == cfg.num_hidden_layers - 1 && pl.is_mla && logit_rows == 0 &&
                (!spine || spine_tap_after[il] < 0)) {
                auto sc    = phase_arena->scope();
                auto* kva  = static_cast<float*>(
                    phase_arena->alloc_bytes(std::size_t(T) * (kv_lora + qk_e) * 4).data);
                project_f32(pl.mla_kv_a_mqa, cur_bf16, T, kva);
                kernels::kv_norm_append_bf16(kva, pl.mla_kv_a_norm, T, kv_lora, qk_e,
                                             cfg.mla_latent_norm_eps, d_pos, nullptr, int(seq),
                                             mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride, stream);
                return false;
            }

            // 2b. Attention: RDA (18 layers) or NoPE Gated MLA (7 layers)
            if (!pl.is_mla) {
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

                // Reuse single Q8_1 quantization across rda_q, rda_k, rda_v, rda_g when narrow & quantized!
                void* cur_q8 = nullptr;
                if (!wide && !pl.rda_q.is_bf16 && T <= gguf::vector_columns(pl.rda_q.ggml) &&
                    !gguf::vector_activation_transposed(pl.rda_q.ggml, T)) {
                    cur_q8 = phase_arena->alloc_bytes(gguf::vector_activation_bytes(H, T)).data;
                    gguf::quantize_vector_activation(cur_bf16, H, T, nullptr, cur_q8, stream, false);
                }
                const auto proj_cur = [&](const LinearMatrix& m, float* dst) {
                    if (cur_q8 != nullptr && !m.is_bf16 && m.ggml == pl.rda_q.ggml) {
                        project_f32_q8(m, cur_q8, T, dst);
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

                // Sequential single raw_tmp reuse across Q -> conv, K -> conv, V -> conv!
                proj_cur(pl.rda_q, is_verify ? (raw_dst + 0 * std::size_t(max_verify_w) * rda_d) : raw_tmp);
                kernels::rda_conv_silu(is_verify ? (raw_dst + 0 * std::size_t(max_verify_w) * rda_d) : raw_tmp,
                                       cq_live, pl.rda_conv_q, T, rda_d, q_buf, cq_out, stream);

                proj_cur(pl.rda_k, is_verify ? (raw_dst + 1 * std::size_t(max_verify_w) * rda_d) : raw_tmp);
                kernels::rda_conv_silu(is_verify ? (raw_dst + 1 * std::size_t(max_verify_w) * rda_d) : raw_tmp,
                                       ck_live, pl.rda_conv_k, T, rda_d, k_buf, ck_out, stream);

                proj_cur(pl.rda_v, is_verify ? (raw_dst + 2 * std::size_t(max_verify_w) * rda_d) : raw_tmp);
                kernels::rda_conv_silu(is_verify ? (raw_dst + 2 * std::size_t(max_verify_w) * rda_d) : raw_tmp,
                                       cv_live, pl.rda_conv_v, T, rda_d, v_buf, cv_out, stream);

                project_f32(pl.rda_f_a, cur_bf16, T, fa_buf);
                kernels::f32_to_bf16(fa_buf, fa_bf16, std::int64_t(T) * cfg.rda_time_step_rank, stream);
                project_f32(pl.rda_f_b, fa_bf16, T, fb_buf);
                project_f32(pl.rda_beta, cur_bf16, T, beta_raw);
                project_f32(pl.rda_rda, cur_bf16, T, rda_raw);
                proj_cur(pl.rda_g, g2_buf);

                kernels::rda_prep_gates_and_norm(q_buf, k_buf, v_buf, fb_buf, pl.rda_dt_bias,
                                                 pl.rda_ssm_a, beta_raw, rda_raw, T, rda_h, rda_hd,
                                                 cfg.rda_gate_lower_bound, g_buf, beta_buf, stream);

                if (is_verify) {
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

                kernels::rda_recurrence(q_buf, k_buf, v_buf, g_buf, beta_buf,
                                        rda_state_ptr(seq, live_sl, pl.rda_idx), out_buf,
                                        rda_state_ptr(seq, dst_sl, pl.rda_idx), T, rda_h, stream);
                kernels::rda_norm_gate(out_buf, pl.rda_o_norm, g2_buf, T, rda_h, rda_hd,
                                       cfg.rms_norm_eps, gated16, stream);
                project_f32(pl.rda_output, gated16, T, static_cast<float*>(d_sub_out.p));
            } else {
                // NoPE Gated MLA
                auto sc        = phase_arena->scope();
                auto* m_qa     = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * q_lora * 4).data);
                auto* m_qa16   = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * q_lora * 2).data);
                auto* m_qb     = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * (qk_n + qk_e) * 4).data);
                auto* m_kva    = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * (kv_lora + qk_e) * 4).data);
                auto* m_qnope  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * qk_n * 2).data);
                auto* m_qextra = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * qk_e * 2).data);
                auto* m_qabs   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * kv_lora * 4).data);
                auto* m_qpack  = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * (kv_lora + qk_e) * 2).data);
                auto* m_lat    = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * kv_lora * 2).data);
                auto* m_v      = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * v_dim * 4).data);
                auto* m_gate   = static_cast<float*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * v_dim * 4).data);
                auto* m_g16    = static_cast<__nv_bfloat16*>(phase_arena->alloc_bytes(std::size_t(T) * n_h * v_dim * 2).data);
                const int splits = splits_override;
                float* m_partial =
                    splits > 1
                        ? static_cast<float*>(phase_arena->alloc_bytes(
                              kernels::mla_attention_workspace_floats(T, n_h, kv_lora, splits) * 4).data)
                        : nullptr;
                void* deq_buf = (!pl.mla_k_b.is_bf16 || !pl.mla_v_b.is_bf16)
                                    ? phase_arena->alloc_bytes(std::size_t(n_h) * kv_lora * qk_n * 2).data
                                    : nullptr;

                project_f32(pl.mla_q_a, cur_bf16, T, m_qa);
                kernels::rms_rows(m_qa, q_lora, q_lora, T, pl.mla_q_a_norm, cfg.mla_latent_norm_eps,
                                  m_qa16, nullptr, stream);
                project_f32(pl.mla_q_b, m_qa16, T, m_qb);
                project_f32(pl.mla_kv_a_mqa, cur_bf16, T, m_kva);
                kernels::kv_norm_append_bf16(m_kva, pl.mla_kv_a_norm, T, kv_lora, qk_e,
                                             cfg.mla_latent_norm_eps, d_pos, nullptr, int(seq),
                                             mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride, stream);

                kernels::split_q_nope_extra(m_qb, T, n_h, qk_n, qk_e, m_qnope, m_qextra, stream);
                const __nv_bfloat16* kb_bf16 = head_weights_bf16(pl.mla_k_b, deq_buf);
                kernels::batched_head_gemm_bf16_f32(T, n_h, kv_lora, qk_n, m_qnope, kb_bf16, m_qabs,
                                                    stream);
                kernels::pack_q_absorbed_bf16(m_qabs, m_qextra, T, n_h, kv_lora, qk_e, m_qpack,
                                              stream);

                kernels::mla_attention_bf16(
                    {m_qpack, T, n_h, kv_lora, qk_e, d_pos, nullptr, int(seq),
                     mla_kv[pl.mla_idx].ptr, mla_kv_seq_stride,
                     1.0F / std::sqrt(float(cfg.qk_head_dim())), splits, m_partial, m_lat},
                    stream);

                const __nv_bfloat16* vb_bf16 = head_weights_bf16(pl.mla_v_b, deq_buf);
                kernels::batched_head_gemm_bf16_f32(T, n_h, v_dim, kv_lora, m_lat, vb_bf16, m_v,
                                                    stream);
                project_f32(pl.mla_gate, cur_bf16, T, m_gate);
                kernels::mla_gate_mul(m_v, m_gate, T, n_h * v_dim, m_g16, stream);
                project_f32(pl.mla_output, m_g16, T, static_cast<float*>(d_sub_out.p));
            }

            // 2c. Attention mHC post update
            kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                     static_cast<const float*>(d_hc_post.p),
                                     static_cast<const float*>(d_hc_comb.p), T, H, stream);

            // 2d. FFN mHC pre + ffn_norm
            kernels::hc_pre_norm(h_ptr, pl.hc_ffn_fn, pl.hc_ffn_scale, pl.hc_ffn_base, pl.ffn_norm,
                                 T, H, cfg.mhc_eps, cfg.rms_norm_eps, cfg.mhc_magnitude,
                                 static_cast<float*>(d_hc_post.p), static_cast<float*>(d_hc_comb.p),
                                 static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                 static_cast<float*>(d_norm_f32.p), stream);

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

                kernels::gemm_f32(E, T, H, pl.router, cur_f32, r_lg, stream);
                ExpertRouteBias held_bias{};
                if (offload && options.expert_route_bias != 0.0F &&
                    (!is_prefill || options.expert_route_bias_prompts)) {
                    held_bias = delivery->route_bias(std::size_t(pl.moe_idx),
                                                     options.expert_route_bias);
                }
                kernels::route_sigmoid_bias(r_lg, pl.router_bias, T, E, K,
                                            cfg.routed_scaling_factor, e_ids, e_wt, stream,
                                            held_bias);
                check_cuda(cudaMemsetAsync(fixed_s, 0, std::size_t(T) * H * 8, stream),
                           "zero moe_fixed");

                // Quantize cur_bf16 ONCE into fixed d_cpu_input_buf for narrow steps:
                // shared by CPU workers, shared_gate, shared_up, cached_ids, and missing_ids!
                void* prequant_act = nullptr;
                const bool use_cpu_q8 =
                    !wide && T <= gguf::vector_columns(pl.exp_gu_ggml) &&
                    !gguf::vector_activation_transposed(pl.exp_gu_ggml, T);
                if (use_cpu_q8) {
                    void* dst_q8 = d_cpu_input_buf.p
                                       ? d_cpu_input_buf.p
                                       : phase_arena->alloc_bytes(gguf::vector_activation_bytes(H, T)).data;
                    gguf::quantize_vector_activation(cur_bf16, H, T, nullptr, dst_q8, stream, false);
                    prequant_act = dst_q8;
                }

                const auto run_shared = [&]() {
                    if (prequant_act != nullptr && !pl.shared_gate.is_bf16 &&
                        pl.shared_gate.ggml == pl.exp_gu_ggml) {
                        project_f32_q8(pl.shared_gate, prequant_act, T, sh_gate);
                    } else {
                        project_f32(pl.shared_gate, cur_bf16, T, sh_gate);
                    }
                    if (prequant_act != nullptr && !pl.shared_up.is_bf16 &&
                        pl.shared_up.ggml == pl.exp_gu_ggml) {
                        project_f32_q8(pl.shared_up, prequant_act, T, sh_up);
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
                        T <= inkling2::CpuExperts::kMaxTokens &&
                        cpu_experts->supports(std::size_t(pl.moe_idx))) {
                        cpu_arr[0] = {prequant_act, cpu_experts->activation_bytes(T)};
                        cpu_arr[1] = {e_wt, cpu_experts->weight_bytes(T)};
                        cpu_in     = cpu_arr;
                    }
                    // Publish routes + CPU inputs immediately so H2D + CPU workers overlap shared expert!
                    auto call = delivery->begin(std::size_t(pl.moe_idx), e_ids,
                                                std::uint32_t(pairs), stream, cpu_in);
                    run_shared();
                    const auto* tables = delivery->tables(std::size_t(pl.moe_idx));
                    run_experts_gpu(pl, tables, e_ids, e_wt, cur_bf16, prequant_act, T, wide,
                                    fixed_s, &call);
                    if (call.products != nullptr) {
                        kernels::add_fixed(fixed_s, static_cast<const std::int64_t*>(call.products),
                                           call.cpu, std::int64_t(T) * H, stream);
                    }
                } else {
                    run_shared();
                    run_experts_gpu(pl, static_cast<const void* const*>(pl.exp_tables.p), e_ids,
                                    e_wt, cur_bf16, prequant_act, T, wide, fixed_s, nullptr);
                }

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

            // 2f. FFN mHC post update
            kernels::hc_post_inplace(h_ptr, static_cast<const float*>(d_sub_out.p),
                                     static_cast<const float*>(d_hc_post.p),
                                     static_cast<const float*>(d_hc_comb.p), T, H, stream);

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
        auto* lg_f32   = static_cast<float*>(
            phase_arena->alloc_bytes(std::size_t(step) * V * 4).data);
        for (int off = 0; off < logit_rows; off += step) {
            const int n = std::min(step, logit_rows - off);
            project_f32(output_head,
                        static_cast<const __nv_bfloat16*>(d_final_bf16.p) +
                            std::int64_t(off) * H,
                        n, lg_f32);
            kernels::f32_to_bf16(lg_f32,
                                 static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                                     std::int64_t(logit_dst_row + off) * V,
                                 std::int64_t(n) * V, stream);
        }
    }

    // Layer-major prompt span: runs chunks of `prefill_chunk` through each layer before moving to
    // the next layer so each MoE layer's 128 experts load into the layer bank ONCE per span!
    // Keeps h_span in pinned host RAM (zero VRAM cost, leaving the persistent expert cache intact).
    void run_prompt_span(std::uint32_t seq, std::span<const std::int32_t> tokens,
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
                    run_layer_step(seq, il, ck.len, ck_lrows, true, false, splits, /*store_tap=*/false);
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

    // Core single-sequence forward body (prefill, decode, or speculative verify).
    void run_single_seq(std::uint32_t seq, int T, int logit_rows, bool is_prefill, bool is_verify,
                        int splits_override, int logit_dst_row = 0) {
        const int H = int(cfg.hidden_size);
        auto* h_ptr = static_cast<float*>(d_h.p);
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
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            if (!run_layer_step(seq, il, T, logit_rows, is_prefill, is_verify, splits_override,
                                /*store_tap=*/true)) {
                break;
            }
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

    static std::pair<int, std::uint32_t> mla_splits_for(std::uint32_t, int T) noexcept {
        // 1 CTA = (token, split) across all 16 heads. Splits depends ONLY on T (zero position
        // buckets -> no CUDA graph duplication): T=1 -> 16 CTAs, T=2..8 -> 16..64 CTAs, T>8 -> T CTAs.
        if (T <= 1) { return {16, 0U}; }
        if (T <= 8) { return {8, 0U}; }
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
    st.position           = 0;
    st.effort_alpha       = 0.0F;
    st.lora_key           = {};
    st.has_pending_verify = false;
    st.verify_w           = 0;
    st.has_ckpt           = false;
    st.rda_live_slot      = 0;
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

void Executor::prompt_phase(bool active) {
    if (impl_->delivery) { impl_->delivery->prompt_phase(active); }
}

std::uint64_t Executor::context_bytes(std::uint32_t positions) const {
    return std::uint64_t(positions) * impl_->mla_layers.size() * impl_->cfg.mla_kv_width() *
           sizeof(__nv_bfloat16);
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
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string();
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
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        if (i > 0) { check_cuda(ninfer::wait_for_stream(impl_->stream), "decode multi-seq sync"); }
        const std::uint32_t seq = sequences[i];
        auto& st                = impl_->seqs.at(seq);
        if (st.position + 1 > impl_->options.max_context) {
            throw std::invalid_argument("raon1 decode: context overflow");
        }
        impl_->ensure_mla_kv(seq, st.position + 1);
        const std::int32_t pos = int(st.position);
        impl_->upload_step_meta(&tokens[i], &pos, &st.effort_alpha, 1);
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
            impl_->spine->commit(impl_->spine->lane(seq, 0), st.position, 0, 1, impl_->stream);
        }
        st.position += 1;
    }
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
    impl_->ensure_mla_kv(seq, st.position + w);
    std::array<std::int32_t, 16> pos{};
    std::array<float, 16> alphas{};
    for (std::uint32_t i = 0; i < w; ++i) {
        pos[i]    = int(st.position + i);
        alphas[i] = st.effort_alpha;
    }
    impl_->upload_step_meta(tokens.data(), pos.data(), alphas.data(), int(w));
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

    if (k == st.verify_w) {
        st.rda_live_slot = 1 - live_sl;
    } else if (k > 0) {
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
                                    bsrc, s_ptr, nullptr, s_ptr, int(k), rda_h, impl_->stream);
        }
    }
    if (k > 0) {
        for (int r = 0; r < n_rda; ++r) {
            const auto* raw = static_cast<const float*>(impl_->d_verify_raw_qkv.p) +
                              std::size_t(r) * impl_->max_verify_w * 3 * rda_d;
            for (int qkv = 0; qkv < 3; ++qkv) {
                kernels::rda_conv_commit(impl_->rda_conv_ptr(seq, r, qkv),
                                         raw + std::size_t(qkv) * impl_->max_verify_w * rda_d,
                                         int(k), rda_d, impl_->stream);
            }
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
        lanes[i]     = impl_->spine->lane(sequences[i], 0);
        positions[i] = impl_->seqs.at(sequences[i]).position;
    }
    impl_->spine->draft(lanes, anchors, positions, k, drafts, confidence, impl_->stream, configs);
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    auto& st = impl_->seqs.at(sequence);
    if (!impl_->options.checkpoints) {
        throw std::logic_error("raon1 snapshot: checkpoints disabled");
    }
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
    st.effort_alpha       = st.ckpt_effort_alpha;
    st.lora_key           = st.ckpt_lora;
    st.has_pending_verify = false;
}

bool Executor::rewind(std::uint32_t, std::uint32_t tokens) { return tokens == 0; }
std::uint32_t Executor::rewind_reach(std::uint32_t, std::uint32_t) const { return 0; }

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    const std::uint64_t rda_s = impl_->rda_layers.size() * impl_->rda_s_elems * sizeof(float);
    const std::uint64_t rda_c = impl_->rda_layers.size() * impl_->rda_conv_elems * sizeof(float);
    const std::uint64_t mla   = context_bytes(position);
    const std::uint64_t dft   = impl_->spine ? impl_->spine->image_bytes(position) : 0;
    return rda_s + rda_c + mla + dft;
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t) const { return 0; }
std::uint32_t Executor::take_image_floor(std::uint32_t) { return 0; }

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    const auto& st          = impl_->seqs.at(sequence);
    const bool use_ckpt     = at != nullptr;
    const std::uint32_t pos = use_ckpt ? at->position : st.position;
    const float alpha       = use_ckpt ? at->effort_alpha : st.effort_alpha;
    std::size_t page_idx    = first_page;
    std::size_t page_off    = 0;

    auto write_dev = [&](const void* dev_ptr, std::size_t n) {
        const auto* src = static_cast<const std::uint8_t*>(dev_ptr);
        while (n > 0) {
            const std::size_t take = std::min(n, page_bytes - page_off);
            check_cuda(cudaMemcpyAsync(pages[page_idx] + page_off, src, take,
                                       cudaMemcpyDeviceToHost, impl_->stream),
                       "save_image D2H");
            src += take;
            page_off += take;
            n -= take;
            if (page_off == page_bytes) { ++page_idx; page_off = 0; }
        }
    };

    const void* rda_s_ptr =
        use_ckpt
            ? impl_->rda_s_ckpt[sequence].p
            : impl_->rda_s_slots[std::size_t(st.rda_live_slot) * impl_->options.sequences + sequence].p;
    const void* rda_c_ptr =
        use_ckpt ? impl_->rda_conv_ckpt[sequence].p : impl_->rda_conv_live[sequence].p;
    write_dev(rda_s_ptr, impl_->rda_layers.size() * impl_->rda_s_elems * sizeof(float));
    write_dev(rda_c_ptr, impl_->rda_layers.size() * impl_->rda_conv_elems * sizeof(float));

    const std::size_t mla_bytes =
        std::size_t(pos) * impl_->cfg.mla_kv_width() * sizeof(__nv_bfloat16);
    if (mla_bytes > 0) {
        for (const auto& kv : impl_->mla_kv) {
            const auto* base = reinterpret_cast<const std::uint8_t*>(kv.ptr) +
                               std::size_t(sequence) * kv.seq_stride_bytes;
            write_dev(base, mla_bytes);
        }
    }
    if (impl_->spine) {
        const std::uint32_t lane = impl_->spine->lane(sequence, use_ckpt ? 1 : 0);
        impl_->spine->copy_image(lane, pos, [&](const void* d, std::size_t b) { write_dev(d, b); });
    }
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
    impl_->ensure_mla_kv(sequence, pos);
    std::size_t page_idx = 0;
    std::size_t page_off = 0;

    auto read_dev = [&](void* dev_ptr, std::size_t n) {
        auto* dst = static_cast<std::uint8_t*>(dev_ptr);
        while (n > 0) {
            const std::size_t take = std::min(n, page_bytes - page_off);
            check_cuda(cudaMemcpyAsync(dst, pages[page_idx] + page_off, take,
                                       cudaMemcpyHostToDevice, impl_->stream),
                       "load_image H2D");
            dst += take;
            page_off += take;
            n -= take;
            if (page_off == page_bytes) { ++page_idx; page_off = 0; }
        }
    };

    void* rda_s_ptr =
        impl_->rda_s_slots[std::size_t(st.rda_live_slot) * impl_->options.sequences + sequence].p;
    read_dev(rda_s_ptr, impl_->rda_layers.size() * impl_->rda_s_elems * sizeof(float));
    read_dev(impl_->rda_conv_live[sequence].p,
             impl_->rda_layers.size() * impl_->rda_conv_elems * sizeof(float));

    const std::size_t mla_bytes =
        std::size_t(pos) * impl_->cfg.mla_kv_width() * sizeof(__nv_bfloat16);
    if (mla_bytes > 0) {
        for (auto& kv : impl_->mla_kv) {
            auto* base = reinterpret_cast<std::uint8_t*>(kv.ptr) +
                         std::size_t(sequence) * kv.seq_stride_bytes;
            read_dev(base, mla_bytes);
        }
    }
    if (impl_->spine) {
        const std::uint32_t lane = impl_->spine->lane(sequence, 0);
        impl_->spine->copy_image(lane, pos, [&](void* d, std::size_t b) { read_dev(d, b); });
    }
    st.position           = pos;
    st.lora_key           = image.lora;
    st.effort_alpha       = decode_effort_alpha(image.lora);
    st.has_pending_verify = false;
    st.has_ckpt           = false;
}

} // namespace ninfer::models::raon1
