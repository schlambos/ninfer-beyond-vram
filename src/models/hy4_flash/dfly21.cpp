// Native CUDA DFly2.1 speculative block drafter for Tencent Hy4-Flash.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/dfly21.{h,cpp}, MIT).

#include "models/hy4_flash/dfly21.h"

#include "core/arena.h"
#include "core/device_wait.h"
#include "core/tensor.h"
#include "models/hy4_flash/kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace ninfer::models::hy4_flash {
namespace {

namespace gguf = ops::gguf;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash dfly21: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

struct GgufTensorDesc {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type   = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

struct DevMatrix {
    DeviceBuffer buf;
    gguf::GgmlType ggml    = gguf::GgmlType::Q4_K;
    int rows               = 0;
    int k                  = 0;
    std::int64_t row_bytes = 0;
    bool valid             = false;
};

struct DevVecF32 {
    DeviceBuffer buf;
    std::size_t count = 0;
    [[nodiscard]] const float* ptr() const noexcept {
        return static_cast<const float*>(buf.p);
    }
};

struct DflyLayer {
    DevVecF32 attn_norm, q_a_norm, kv_a_norm, sinks, post_attn_norm, ffn_norm;
    DevMatrix q_a, q_b, kv_a_mqa, attn_gate, attn_output;
    DevMatrix ffn_gate, ffn_up, ffn_down;
    DevMatrix kv_b_raw;    // quantized attn_kv_b [heads*(qk_nope+v_dim)][kv_lora] (4.12 MiB/layer)
    DeviceBuffer k_b_bf16; // populated only when NINFER_DFLY_QUANT_KVB=0
    DeviceBuffer v_b_bf16; // populated only when NINFER_DFLY_QUANT_KVB=0
};

struct SlotOut {
    std::int32_t tok      = 0;
    std::int32_t top1_tok = 0;
    float conf            = 1.0F;
    float p1              = -1.0F;
};

// C++20 type-dependent probes so exp/v2-drafting compiles cleanly standalone AND automatically
// activates exp/v2-kernels enhancements (upstream ab36a6faf strided batched_head_gemm_bf16_f32
// and Dfly21MlaArgs::draft_k_offset for Chained 2-Block DFly2.1) upon integration.
template <class StreamT>
constexpr bool kHasStridedHeadGemmT = requires(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                               float* out, StreamT s) {
    kernels::batched_head_gemm_bf16_f32(1, 1, 1, 1, a, 1, 1, b, out, 1, 1, s, true,
                                        std::int64_t{0});
};
constexpr bool kHasStridedHeadGemm = kHasStridedHeadGemmT<cudaStream_t>;

template <class Args>
constexpr bool kHasDraftKOffsetT = requires(Args a) { a.draft_k_offset = 0; };
constexpr bool kHasDraftKOffset  = kHasDraftKOffsetT<kernels::Dfly21MlaArgs>;

template <class Args>
void set_draft_k_offset(Args& a, int off) noexcept {
    if constexpr (kHasDraftKOffsetT<Args>) {
        a.draft_k_offset = off;
    } else {
        (void)a;
        (void)off;
    }
}

template <class StreamT>
void run_batched_head_gemm_strided(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                   int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                   float* out, int out_head_stride, int out_token_stride,
                                   StreamT stream, bool b_by_input,
                                   std::int64_t b_head_stride) {
    if constexpr (kHasStridedHeadGemmT<StreamT>) {
        kernels::batched_head_gemm_bf16_f32(tokens, heads, n, k, a, a_head_stride, a_token_stride,
                                            b, out, out_head_stride, out_token_stride, stream,
                                            b_by_input, b_head_stride);
    } else {
        (void)b_by_input;
        (void)b_head_stride;
        kernels::batched_head_gemm_bf16_f32(tokens, heads, n, k, a, a_head_stride, a_token_stride,
                                            b, out, out_head_stride, out_token_stride, stream);
    }
}

std::uint64_t gguf_tensor_bytes(const std::vector<std::uint64_t>& dims, std::uint32_t type) {
    if (dims.empty()) { return 0; }
    std::uint64_t ne0   = dims[0];
    std::uint64_t nrows = 1;
    for (std::size_t i = 1; i < dims.size(); ++i) { nrows *= dims[i]; }
    if (type == 0) { return ne0 * nrows * 4ULL; } // F32
    if (type == 1 || type == 30) { return ne0 * nrows * 2ULL; } // F16 / BF16
    const auto bs = gguf::block_shape(static_cast<gguf::GgmlType>(type));
    if (bs.elements <= 0 || ne0 % std::uint64_t(bs.elements) != 0) {
        throw std::runtime_error("dfly21 gguf: unsupported tensor type " + std::to_string(type) +
                                 " or misaligned ne0=" + std::to_string(ne0));
    }
    return (ne0 / std::uint64_t(bs.elements)) * std::uint64_t(bs.bytes) * nrows;
}

class GgufReader {
public:
    explicit GgufReader(const std::filesystem::path& path) : file_(path, std::ios::binary) {
        if (!file_) {
            throw std::runtime_error("dfly21: cannot open GGUF file " + path.string());
        }
        char magic[4]{};
        read_exact(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("dfly21: invalid GGUF magic in " + path.string());
        }
        const auto version   = read_pod<std::uint32_t>();
        const auto n_tensors = read_pod<std::uint64_t>();
        const auto n_kv      = read_pod<std::uint64_t>();
        if (version != 2 && version != 3) {
            throw std::runtime_error("dfly21: unsupported GGUF version " + std::to_string(version));
        }

        for (std::uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str();
            const auto vtype      = read_pod<std::uint32_t>();
            parse_kv(key, vtype);
        }

        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorDesc desc;
            desc.name         = read_str();
            const auto n_dims = read_pod<std::uint32_t>();
            desc.dims.resize(n_dims);
            for (std::uint32_t d = 0; d < n_dims; ++d) { desc.dims[d] = read_pod<std::uint64_t>(); }
            desc.type   = read_pod<std::uint32_t>();
            desc.offset = read_pod<std::uint64_t>();
            desc.bytes  = gguf_tensor_bytes(desc.dims, desc.type);
            tensors_.emplace(desc.name, std::move(desc));
        }
        const std::uint64_t cur = static_cast<std::uint64_t>(file_.tellg());
        data_offset_            = ((cur + alignment_ - 1) / alignment_) * alignment_;
    }

    Dfly21Hparams hparams;

    [[nodiscard]] const GgufTensorDesc* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    void read_tensor(const GgufTensorDesc& desc, std::vector<std::byte>& out) {
        out.resize(std::size_t(desc.bytes));
        file_.seekg(static_cast<std::streamoff>(data_offset_ + desc.offset), std::ios::beg);
        if (!file_) {
            throw std::runtime_error("dfly21: seek failed for tensor " + desc.name);
        }
        read_exact(out.data(), std::size_t(desc.bytes));
    }

private:
    std::ifstream file_;
    std::uint64_t alignment_   = 32;
    std::uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GgufTensorDesc> tensors_;

    void read_exact(void* dst, std::size_t bytes) {
        if (bytes == 0) { return; }
        file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!file_) { throw std::runtime_error("dfly21: unexpected EOF reading GGUF"); }
    }

    template <class T>
    T read_pod() {
        T v{};
        read_exact(&v, sizeof(T));
        return v;
    }

    std::string read_str() {
        const auto len = read_pod<std::uint64_t>();
        std::string s(std::size_t(len), char(0));
        read_exact(s.data(), std::size_t(len));
        return s;
    }

    void skip_scalar(std::uint32_t t) {
        switch (t) {
        case 0: case 1: case 7: (void)read_pod<std::uint8_t>(); break;
        case 2: case 3: (void)read_pod<std::uint16_t>(); break;
        case 4: case 5: case 6: (void)read_pod<std::uint32_t>(); break;
        case 8: (void)read_str(); break;
        case 10: case 11: case 12: (void)read_pod<std::uint64_t>(); break;
        case 9: {
            const auto et  = read_pod<std::uint32_t>();
            const auto cnt = read_pod<std::uint64_t>();
            for (std::uint64_t j = 0; j < cnt; ++j) { skip_scalar(et); }
            break;
        }
        default:
            throw std::runtime_error("dfly21: unknown GGUF KV type " + std::to_string(t));
        }
    }

    std::int64_t read_int_scalar(std::uint32_t t) {
        switch (t) {
        case 0: return read_pod<std::uint8_t>();
        case 1: return read_pod<std::int8_t>();
        case 2: return read_pod<std::uint16_t>();
        case 3: return read_pod<std::int16_t>();
        case 4: return read_pod<std::uint32_t>();
        case 5: return read_pod<std::int32_t>();
        case 10: return static_cast<std::int64_t>(read_pod<std::uint64_t>());
        case 11: return read_pod<std::int64_t>();
        default:
            throw std::runtime_error("dfly21: expected int KV type, got " + std::to_string(t));
        }
    }

    void parse_kv(const std::string& key, std::uint32_t t) {
        if (key == "general.alignment") {
            alignment_ = static_cast<std::uint64_t>(read_int_scalar(t));
            return;
        }
        if (key == "hy_v4_flash_dfly.embedding_length") { hparams.n_embd = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.block_count") { hparams.n_layer = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.feed_forward_length") { hparams.n_ff = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.head_count") { hparams.n_head = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.head_count_kv") { hparams.n_head_kv = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.q_lora_rank") { hparams.q_lora_rank = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.kv_lora_rank") { hparams.kv_lora_rank = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.key_length_mla") { hparams.qk_head_dim = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.value_length_mla") { hparams.v_head_dim = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.rope.dimension_count") { hparams.rope_dim = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.vocab_size") { hparams.vocab_size = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.layer_norm_rms_epsilon") {
            hparams.rms_norm_eps = (t == 6) ? read_pod<float>() : float(read_pod<double>());
            return;
        }
        if (key == "dfly2.block_size") { hparams.block_size = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.mask_token_id") { hparams.mask_token_id = std::int32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.target_index_topk") { hparams.target_index_topk = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.mtp_fusion" && t == 8) { hparams.mtp_fusion = read_str(); return; }
        if (key == "dfly2.sample_from_anchor" && t == 7) { hparams.sample_from_anchor = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.attn_post_proj_norm" && t == 7) { hparams.attn_post_proj_norm = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.attn_causal" && t == 7) { hparams.attn_causal = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.gated_mla" && t == 7) { hparams.gated_mla = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.learnable_sink" && t == 7) { hparams.learnable_sink = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.enable_logit_correction" && t == 7) { hparams.enable_logit_correction = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.logit_correction_rank") { hparams.lc_rank = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.logit_correction_intermediate_size") { hparams.lc_intermediate = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.logit_correction_num_slots") { hparams.lc_num_slots = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.enable_confidence_head" && t == 7) { hparams.enable_confidence_head = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.confidence_head_with_lc" && t == 7) { hparams.confidence_head_with_lc = read_pod<std::uint8_t>() != 0; return; }
        if ((key == "dfly2.target_kv_layers" || key == "dfly2.target_index_layers") && t == 9) {
            const auto et  = read_pod<std::uint32_t>();
            const auto cnt = read_pod<std::uint64_t>();
            std::vector<std::int32_t> vals(static_cast<std::size_t>(cnt));
            for (std::uint64_t j = 0; j < cnt; ++j) {
                vals[std::size_t(j)] = std::int32_t(read_int_scalar(et));
            }
            if (key == "dfly2.target_kv_layers") { hparams.target_kv_layers = std::move(vals); }
            else { hparams.target_index_layers = std::move(vals); }
            return;
        }
        skip_scalar(t);
    }
};

void rmsnorm_ref(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) { ss += double(x[i]) * double(x[i]); }
    const double inv = 1.0 / std::sqrt(ss / double(n) + double(eps));
    for (int i = 0; i < n; ++i) { out[i] = float(double(x[i]) * inv * double(w[i])); }
}

} // namespace

struct Dfly21Drafter::Impl {
    Dfly21Hparams hp;
    std::uint32_t max_draft = 7;
    std::uint64_t vram_bytes = 0;

    DevVecF32 output_norm;
    DevVecF32 mtp_enorm, mtp_hnorm, mtp_gate, mtp_gate1, mtp_gate2;
    DevMatrix mtp_eh_proj;

    DevVecF32 lc_hidden_norm, lc_embed_norm, lc_slot_scale;
    DevMatrix lc_gate, lc_up, lc_down, lc_out;

    DevVecF32 conf_proj, conf_proj_b;
    std::vector<DflyLayer> layers;

    int max_q = 8;
    DeviceBuffer d_slots;
    // Batched contiguous pinned+device staging for tokens, positions, Gumbel sampler config/pos,
    // and mmapped emb_raw rows (replaces separate H2D copies with 1).
    std::size_t tok_off     = 0;
    std::size_t pos_off     = 0;
    std::size_t sampler_off = 0;
    std::size_t spos_off    = 0;
    std::size_t emb_off     = 0;
    std::size_t stage_cap   = 0;
    std::unique_ptr<PinnedHostBuffer> h_stage;
    DeviceBuffer d_stage;
    DeviceBuffer d_h_prev_in; // fixed device copy of req.d_h_prev so 1 graph per Q serves all seqs
    DeviceBuffer d_raw_emb, d_h, d_norm_bf16;
    DeviceBuffer d_cat_2d_f32, d_fused_f32;
    DeviceBuffer d_q_a, d_q_a_bf16, d_q_b, d_q_nope_bf16, d_q_pe, d_q_abs, d_q_packed;
    DeviceBuffer d_kv_pe, d_draft_k;
    // Chained 2-block DFly2.1 K storage: [n_layer][2 * max_q][lat_dim] F16 (~80 KiB total).
    DeviceBuffer d_chain_k;
    std::size_t chain_layer_elems = 0;
    // On-the-fly Q4_K attn_kv_b dequantization (-49.4 MiB VRAM when shared_kvb_scratch provided,
    // -37.4 MiB standalone).
    bool quant_kvb               = true;
    std::size_t kvb_scratch_need = 0;
    DeviceBuffer d_kvb_scratch;  // lazily allocated ONLY if caller provides no shared_kvb_scratch
    DeviceBuffer d_kb_row_idx;   // [heads * qk_nope] I32 (24 KiB, fallback without strided GEMM)
    DeviceBuffer d_vb_row_idx;   // [heads * v_dim]   I32 (32 KiB, fallback without strided GEMM)
    cudaEvent_t kvb_deq_fork     = nullptr;
    cudaEvent_t kvb_deq_done[2]{};
    cudaEvent_t kvb_use_done[2]{};
    DeviceBuffer d_attn_lat, d_attn_v, d_attn_gate, d_attn_gated, d_sub_out;
    DeviceBuffer d_ffn_gate, d_ffn_up, d_ffn_mid;
    DeviceBuffer d_out_h_f32, d_out_h_bf16, d_base_logits;
    DeviceBuffer d_e_prev, d_lc_gate, d_lc_up, d_lc_mid, d_lc_low;
    DeviceBuffer d_guard_bf16, d_guard_scale, d_vec_act;
    DeviceBuffer d_argmax_val, d_argmax_idx, d_argmax_dummy;
    // Packed contiguous SlotOut[max_q] (16 bytes/slot: {tok, top1_tok, conf, p1}) + 2*max_q
    // floats host scratch for exact Gumbel p(sampled_tok) readout when sampled != top1.
    DeviceBuffer d_slot_out;
    std::unique_ptr<PinnedHostBuffer> h_slot_out;
    // Zero-copy read-only mmap token_embedding registration (NINFER_DFLY_MMAP_ZERO_COPY=1):
    // maps host-mmapped embeddings to a GPU device pointer so Path A (lc_all_graphs, 1 fused
    // CUDA graph for all 7 LC slots with 0 CPU round-trips) activates on schllm.
    bool mmap_zc_enabled      = true;
    bool mmap_zc_attempted    = false;
    bool mmap_zc_ok           = false;
    const void* mmap_reg_host = nullptr;
    void* mmap_reg_base       = nullptr;
    const void* mmap_dev_ptr  = nullptr;
    // Optional keyed Gumbel sampling workspace (ported from upstream ab36a6faf).
    std::unique_ptr<WorkspaceArena> sample_ws;
    // Speculative Layer-41 wait_phase next-round DFly2.1 async state.
    int device_id                = 0;
    cudaEvent_t spec_done        = nullptr;
    cudaEvent_t spec_bhat_ready  = nullptr;
    DeviceBuffer d_spec_h_bf16;
    DeviceBuffer d_spec_bhat;
    std::unique_ptr<PinnedHostBuffer> h_spec_bhat;
    std::mutex spec_mu;
    std::condition_variable spec_cv;
    std::thread spec_worker;
    bool spec_stop               = false;
    bool spec_job_pending        = false;
    bool spec_inflight           = false;
    bool spec_valid              = false;
    bool spec_used_gumbel        = false;
    std::int32_t spec_anchor_pos = -1;
    std::int32_t spec_anchor_tok = -1;
    std::int32_t spec_made       = 0;
    std::array<std::int32_t, 16> spec_tokens{};
    std::array<float, 16> spec_conf{};
    struct SpecJob {
        Dfly21DraftRequest req;
        std::vector<const __half*> hist_caches;
        std::vector<const std::int32_t*> vis_pos;
        std::vector<const std::int32_t*> vis_count;
        ops::SamplingConfig sampler_copy{};
        bool has_sampler         = false;
        cudaStream_t spec_stream = nullptr;
        bool need_bhat_read      = false;
    } spec_job;

    // CUDA Graph capture/replay per query count Q (ported/adapted from M5 src/core/decode_graph.cpp
    // and src/models/hy4_flash/executor.cpp, Apache-2.0). Captures dequant+MTP+5-layer+head;
    // updates the 5 dfly21_mla_attention_kernel nodes in-place via cudaGraphExecKernelNodeSetParams
    // for dynamic (anchor_pos, hist_cache, vis_pos, vis_count) with zero stale device params.
    static constexpr int kMaxGraphQ = 16;
    struct GraphKey {
        int Q                    = 0;
        bool emb_from_host       = false;
        bool emb_is_bf16         = false;
        int emb_ggml             = 0;
        const void* emb_data     = nullptr;
        const void* head_bf16e4  = nullptr;
        bool head_is_bf16        = false;
        int head_ggml            = 0;
        const void* head_data    = nullptr;
        const float* freq_sparse = nullptr;
        const void* kvb_scratch  = nullptr;
        bool kvb_double_buf      = false;
        cudaStream_t deq_stream  = nullptr;
        bool chain_store         = false;
        bool operator==(const GraphKey& o) const noexcept {
            return Q == o.Q && emb_from_host == o.emb_from_host && emb_is_bf16 == o.emb_is_bf16 &&
                   emb_ggml == o.emb_ggml && emb_data == o.emb_data &&
                   head_bf16e4 == o.head_bf16e4 && head_is_bf16 == o.head_is_bf16 &&
                   head_ggml == o.head_ggml && head_data == o.head_data &&
                   freq_sparse == o.freq_sparse && kvb_scratch == o.kvb_scratch &&
                   kvb_double_buf == o.kvb_double_buf && deq_stream == o.deq_stream &&
                   chain_store == o.chain_store;
        }
    };
    struct GraphEntry {
        GraphKey key{};
        cudaGraph_t graph     = nullptr;
        cudaGraphExec_t exec  = nullptr;
        bool disabled         = false;
        std::vector<cudaGraphNode_t> mla_nodes;
        std::vector<cudaKernelNodeParams> node_params;
        std::vector<kernels::Dfly21MlaArgs> last_args;
    };
    bool graph_enabled          = true;
    bool lc_graph_enabled       = true;
    bool lc_fuse_enabled        = true;
    bool chain_default          = false;
    float chain_default_min_p   = 0.85F;
    float chain_default_min_cum = 0.60F;
    bool fuse_q8_vec            = true;
    std::size_t graph_min_free  = 24ULL << 20;
    GraphEntry graphs[kMaxGraphQ]{};

    // Per-slot CUDA graph for LC + argmax/Gumbel + confidence (+ 12-byte D2H).
    struct LcGraphKey {
        int s                = -1;
        bool emb_from_host   = false;
        bool emb_is_bf16     = false;
        int emb_ggml         = 0;
        const void* emb_data = nullptr;
        bool want_conf       = false;
        bool streaming_d2h   = false;
        bool sampled_gumbel  = false;
        bool operator==(const LcGraphKey& o) const noexcept {
            return s == o.s && emb_from_host == o.emb_from_host && emb_is_bf16 == o.emb_is_bf16 &&
                   emb_ggml == o.emb_ggml && emb_data == o.emb_data && want_conf == o.want_conf &&
                   streaming_d2h == o.streaming_d2h && sampled_gumbel == o.sampled_gumbel;
        }
    };
    struct LcGraphEntry {
        LcGraphKey key{};
        cudaGraph_t graph    = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool disabled        = false;
    };
    LcGraphEntry lc_graphs[kMaxGraphQ]{};
    // Fused all-slots LC CUDA graph (1 launch + 1 contiguous D2H + 1 sync when !emb_from_host).
    LcGraphEntry lc_all_graphs[kMaxGraphQ]{};

    static std::size_t align256(std::size_t n) noexcept {
        return ((std::max<std::size_t>(n, 256) + 255) / 256) * 256;
    }

    std::int32_t* d_tokens_ptr() const noexcept {
        return reinterpret_cast<std::int32_t*>(static_cast<std::uint8_t*>(d_stage.p) + tok_off);
    }
    std::int32_t* d_pos_ptr() const noexcept {
        return reinterpret_cast<std::int32_t*>(static_cast<std::uint8_t*>(d_stage.p) + pos_off);
    }
    ops::SamplingConfig* d_sampler_ptr() const noexcept {
        return reinterpret_cast<ops::SamplingConfig*>(static_cast<std::uint8_t*>(d_stage.p) +
                                                      sampler_off);
    }
    std::int32_t* d_spos_ptr() const noexcept {
        return reinterpret_cast<std::int32_t*>(static_cast<std::uint8_t*>(d_stage.p) + spos_off);
    }
    std::uint8_t* d_emb_raw_ptr() const noexcept {
        return static_cast<std::uint8_t*>(d_stage.p) + emb_off;
    }
    SlotOut* d_slot_out_ptr() const noexcept { return static_cast<SlotOut*>(d_slot_out.p); }
    SlotOut* h_slot_out_ptr() const noexcept { return static_cast<SlotOut*>(h_slot_out->data()); }
    float* h_gumbel_z_ptr() const noexcept {
        return reinterpret_cast<float*>(static_cast<std::uint8_t*>(h_slot_out->data()) +
                                        std::size_t(max_q) * sizeof(SlotOut));
    }

    bool ensure_mmap_zero_copy(const Dfly21TargetMatrix& emb) noexcept {
        if (!mmap_zc_enabled || emb.host_data == nullptr || emb.rows <= 0 || emb.row_bytes <= 0) {
            return false;
        }
        if (mmap_zc_attempted) {
            return mmap_zc_ok && (emb.host_data == mmap_reg_host) && (mmap_dev_ptr != nullptr);
        }
        const std::size_t table_b =
            static_cast<std::size_t>(emb.rows) * static_cast<std::size_t>(emb.row_bytes);
        if (table_b < (std::size_t(1) << 20)) { return false; }
        mmap_zc_attempted = true;
        mmap_zc_ok        = false;
#ifdef _WIN32
        return false;
#else
        const long pg_raw         = ::sysconf(_SC_PAGESIZE);
        const std::size_t page_sz = (pg_raw > 0) ? static_cast<std::size_t>(pg_raw) : 4096U;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(emb.host_data);
        const std::uintptr_t base = addr & ~(page_sz - 1U);
        const std::size_t delta   = static_cast<std::size_t>(addr - base);
        const std::size_t reg_len = ((delta + table_b + page_sz - 1U) / page_sz) * page_sz;
        void* reg_ptr             = reinterpret_cast<void*>(base);
        const cudaError_t reg_err = cudaHostRegister(
            reg_ptr, reg_len, cudaHostRegisterReadOnly | cudaHostRegisterMapped);
        if (reg_err != cudaSuccess && reg_err != cudaErrorHostMemoryAlreadyRegistered) {
            (void)cudaGetLastError();
            std::fprintf(stderr,
                         "hy4_flash dfly21: mmap zero-copy unavailable (%s); using host Path B\n",
                         cudaGetErrorString(reg_err));
            return false;
        }
        void* dev_base            = nullptr;
        const cudaError_t ptr_err = cudaHostGetDevicePointer(&dev_base, reg_ptr, 0);
        if (ptr_err != cudaSuccess || dev_base == nullptr) {
            if (reg_err == cudaSuccess) { (void)cudaHostUnregister(reg_ptr); }
            (void)cudaGetLastError();
            std::fprintf(stderr,
                         "hy4_flash dfly21: mmap zero-copy devptr failed (%s); using host Path B\n",
                         cudaGetErrorString(ptr_err));
            return false;
        }
        mmap_reg_host = emb.host_data;
        mmap_reg_base = (reg_err == cudaSuccess) ? reg_ptr : nullptr;
        mmap_dev_ptr  = static_cast<const std::uint8_t*>(dev_base) + delta;
        mmap_zc_ok    = true;
        std::fprintf(stderr,
                     "hy4_flash dfly21: mmap token_embedding zero-copy registered (%.1f MiB, "
                     "lc_all_graphs unlocked)\n",
                     double(reg_len) / 1048576.0);
        return true;
#endif
    }

    void destroy_graph_entry(GraphEntry& e) noexcept {
        if (e.exec != nullptr) {
            const cudaError_t err = cudaGraphExecDestroy(e.exec);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "hy4_flash dfly21: cudaGraphExecDestroy failed: %s\n",
                             cudaGetErrorString(err));
            }
            e.exec = nullptr;
        }
        if (e.graph != nullptr) {
            const cudaError_t err = cudaGraphDestroy(e.graph);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "hy4_flash dfly21: cudaGraphDestroy failed: %s\n",
                             cudaGetErrorString(err));
            }
            e.graph = nullptr;
        }
        e.mla_nodes.clear();
        e.node_params.clear();
        e.last_args.clear();
        e.key = {};
    }

    void destroy_lc_graph_entry(LcGraphEntry& e) noexcept {
        if (e.exec != nullptr) {
            const cudaError_t err = cudaGraphExecDestroy(e.exec);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "hy4_flash dfly21: lc cudaGraphExecDestroy failed: %s\n",
                             cudaGetErrorString(err));
            }
            e.exec = nullptr;
        }
        if (e.graph != nullptr) {
            const cudaError_t err = cudaGraphDestroy(e.graph);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "hy4_flash dfly21: lc cudaGraphDestroy failed: %s\n",
                             cudaGetErrorString(err));
            }
            e.graph = nullptr;
        }
        e.key = {};
    }

    void clear_graphs() noexcept {
        for (auto& g : graphs) { destroy_graph_entry(g); }
        for (auto& lg : lc_graphs) { destroy_lc_graph_entry(lg); }
        for (auto& ag : lc_all_graphs) { destroy_lc_graph_entry(ag); }
    }

    void stop_spec_worker() noexcept {
        {
            std::lock_guard<std::mutex> lk(spec_mu);
            spec_stop = true;
        }
        spec_cv.notify_all();
        if (spec_worker.joinable()) { spec_worker.join(); }
    }

    void drain_speculative(cudaStream_t main_stream) {
        {
            std::unique_lock<std::mutex> lk(spec_mu);
            spec_cv.wait(lk, [&] { return !spec_job_pending; });
        }
        if (spec_inflight) {
            if (spec_done != nullptr) {
                if (main_stream != nullptr) {
                    check_cuda(cudaStreamWaitEvent(main_stream, spec_done, 0),
                               "dfly spec wait event");
                } else {
                    check_cuda(cudaEventSynchronize(spec_done), "dfly spec event sync");
                }
            }
            spec_inflight = false;
        }
    }

    ~Impl() {
        stop_spec_worker();
        clear_graphs();
        if (mmap_reg_base != nullptr) {
            (void)cudaHostUnregister(mmap_reg_base);
            mmap_reg_base = nullptr;
        }
        if (kvb_deq_fork != nullptr) { (void)cudaEventDestroy(kvb_deq_fork); }
        for (auto& ev : kvb_deq_done) {
            if (ev != nullptr) { (void)cudaEventDestroy(ev); }
        }
        for (auto& ev : kvb_use_done) {
            if (ev != nullptr) { (void)cudaEventDestroy(ev); }
        }
        if (spec_done != nullptr) { (void)cudaEventDestroy(spec_done); }
        if (spec_bhat_ready != nullptr) { (void)cudaEventDestroy(spec_bhat_ready); }
    }

    DeviceBuffer alloc(std::size_t bytes) {
        const std::size_t sz = ((std::max<std::size_t>(bytes, 256) + 255) / 256) * 256;
        vram_bytes += sz;
        return DeviceBuffer(sz);
    }

    DevVecF32 load_f32(GgufReader& r, const std::string& name, std::vector<std::byte>& tmp,
                       bool required = true) {
        const auto* d = r.find(name);
        if (!d) {
            if (required) { throw std::runtime_error("dfly21: missing tensor " + name); }
            return {};
        }
        if (d->type != 0) {
            throw std::runtime_error("dfly21: expected F32 for " + name);
        }
        r.read_tensor(*d, tmp);
        DevVecF32 v;
        v.count = std::size_t(d->bytes / 4);
        v.buf   = alloc(std::size_t(d->bytes));
        v.buf.copy_from_host(tmp.data(), std::size_t(d->bytes));
        return v;
    }

    DevMatrix load_mat(GgufReader& r, const std::string& name, std::vector<std::byte>& tmp,
                       bool required = true) {
        const auto* d = r.find(name);
        if (!d) {
            if (required) { throw std::runtime_error("dfly21: missing matrix " + name); }
            return {};
        }
        if (d->dims.size() != 2) {
            throw std::runtime_error("dfly21: expected 2D tensor for " + name);
        }
        r.read_tensor(*d, tmp);
        DevMatrix m;
        m.ggml = static_cast<gguf::GgmlType>(d->type);
        m.k    = int(d->dims[0]);
        m.rows = int(d->dims[1]);
        const auto bs = gguf::block_shape(m.ggml);
        m.row_bytes = std::int64_t(m.k / bs.elements) * bs.bytes;
        m.buf       = alloc(std::size_t(d->bytes));
        m.buf.copy_from_host(tmp.data(), std::size_t(d->bytes));
        m.valid     = true;
        return m;
    }

    struct ActCache {
        const __nv_bfloat16* src = nullptr;
        int k                    = 0;
        int cols                 = 0;
        bool guard               = false;
        bool trans               = false;
    };

    void project_bf16_to_f32(const DevMatrix& m, const __nv_bfloat16* x, int cols, float* out,
                             cudaStream_t stream, ActCache* cache = nullptr) {
        const bool guard = gguf::vector_activation_f16_sums(m.ggml);
        const bool trans = gguf::vector_activation_transposed(m.ggml, cols);
        const bool hit   = (cache != nullptr && cache->src == x && cache->k == m.k &&
                            cache->cols == cols && cache->guard == guard && cache->trans == trans);
        if (!hit) {
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(cols) * m.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "dfly guard copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, cols,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            gguf::quantize_vector_activation(xin, m.k, cols, nullptr, d_vec_act.p, stream, trans);
            if (cache != nullptr) {
                *cache = ActCache{.src = x, .k = m.k, .cols = cols, .guard = guard, .trans = trans};
            }
        }
        gguf::VectorOutput vo;
        vo.f32           = out;
        vo.column_stride = m.rows;
        gguf::vector_product(m.ggml, m.buf.p, m.row_bytes, m.rows, m.k, d_vec_act.p, cols, vo,
                             stream);
        if (guard) {
            kernels::unscale_columns(out, m.rows, m.rows, cols,
                                     static_cast<const float*>(d_guard_scale.p), stream);
        }
    }

    struct BatchJob {
        const DevMatrix* m = nullptr;
        float* out         = nullptr;
    };

    // Reuse gguf::vector_products (ggml_bridge.h:119-121, kMaxVectorJobs=4) to fuse sibling
    // projections sharing the same input activation, block type, row_bytes, and k into 1 launch
    // (100% bit-exact, zero extra VRAM, CUDA-graph safe). Handles guard/unscale cleanly if needed.
    void project_bf16_batch(std::span<const BatchJob> items, const __nv_bfloat16* x, int cols,
                            cudaStream_t stream, ActCache* cache = nullptr) {
        if (items.empty()) { return; }
        bool can_batch = fuse_q8_vec && items.size() >= 2 &&
                         items.size() <= std::size_t(gguf::kMaxVectorJobs) &&
                         items[0].m != nullptr && items[0].m->valid && items[0].out != nullptr;
        if (can_batch) {
            const DevMatrix& m0 = *items[0].m;
            if (cols < 1 || cols > gguf::vector_columns(m0.ggml)) {
                can_batch = false;
            } else {
                for (std::size_t i = 1; i < items.size(); ++i) {
                    if (items[i].m == nullptr || !items[i].m->valid || items[i].out == nullptr) {
                        can_batch = false;
                        break;
                    }
                    const DevMatrix& mi = *items[i].m;
                    if (mi.ggml != m0.ggml || mi.row_bytes != m0.row_bytes || mi.k != m0.k) {
                        can_batch = false;
                        break;
                    }
                }
            }
        }
        if (!can_batch) {
            for (const auto& it : items) {
                if (it.m != nullptr && it.m->valid && it.out != nullptr) {
                    project_bf16_to_f32(*it.m, x, cols, it.out, stream, cache);
                }
            }
            return;
        }
        const DevMatrix& m0 = *items[0].m;
        const bool guard    = gguf::vector_activation_f16_sums(m0.ggml);
        const bool trans    = gguf::vector_activation_transposed(m0.ggml, cols);
        const bool hit      = (cache != nullptr && cache->src == x && cache->k == m0.k &&
                               cache->cols == cols && cache->guard == guard &&
                               cache->trans == trans);
        if (!hit) {
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(cols) * m0.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "dfly guard batch copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m0.k, cols,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            gguf::quantize_vector_activation(xin, m0.k, cols, nullptr, d_vec_act.p, stream, trans);
            if (cache != nullptr) {
                *cache = ActCache{.src = x, .k = m0.k, .cols = cols, .guard = guard, .trans = trans};
            }
        }
        std::array<gguf::VectorJob, gguf::kMaxVectorJobs> jobs{};
        for (std::size_t i = 0; i < items.size(); ++i) {
            gguf::VectorOutput vo;
            vo.f32           = items[i].out;
            vo.column_stride = items[i].m->rows;
            jobs[i]          = {items[i].m->buf.p, items[i].m->rows, d_vec_act.p, vo};
        }
        gguf::vector_products(m0.ggml, m0.row_bytes, m0.k,
                              std::span<const gguf::VectorJob>(jobs.data(), items.size()), cols,
                              stream);
        if (guard) {
            for (const auto& it : items) {
                kernels::unscale_columns(it.out, it.m->rows, it.m->rows, cols,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
        }
    }

    void project_f32_quantized_pair(const DevMatrix& a, float* out_a, const DevMatrix& b,
                                    float* out_b, const void* quantized_act, int cols,
                                    gguf::Epilogue epilogue, cudaStream_t stream) {
        if (fuse_q8_vec && a.valid && b.valid && a.ggml == b.ggml && a.row_bytes == b.row_bytes &&
            a.k == b.k && cols >= 1 && cols <= gguf::vector_columns(a.ggml)) {
            gguf::VectorOutput va;
            va.f32           = out_a;
            va.column_stride = a.rows;
            va.epilogue      = epilogue;
            gguf::VectorOutput vb;
            vb.f32           = out_b;
            vb.column_stride = b.rows;
            vb.epilogue      = epilogue;
            const gguf::VectorJob jobs[2] = {
                {a.buf.p, a.rows, quantized_act, va},
                {b.buf.p, b.rows, quantized_act, vb},
            };
            gguf::vector_products(a.ggml, a.row_bytes, a.k, jobs, cols, stream);
            return;
        }
        project_f32_quantized(a, quantized_act, cols, out_a, epilogue, stream);
        project_f32_quantized(b, quantized_act, cols, out_b, epilogue, stream);
    }

    void project_f32_quantized(const DevMatrix& m, const void* quantized_act, int cols, float* out,
                               gguf::Epilogue epilogue, cudaStream_t stream) {
        gguf::VectorOutput vo;
        vo.f32           = out;
        vo.column_stride = m.rows;
        vo.epilogue      = epilogue;
        gguf::vector_product(m.ggml, m.buf.p, m.row_bytes, m.rows, m.k, quantized_act, cols, vo,
                             stream);
    }

    void project_target_f32(const Dfly21TargetMatrix& m, const __nv_bfloat16* x, int cols,
                            float* out, cudaStream_t stream) {
        if (m.bf16e4 != nullptr && m.bf16e4->valid()) {
            m.bf16e4->gemv_f32(x, cols, out, stream);
            return;
        }
        if (m.is_bf16) {
            kernels::gemm_bf16_f32(m.rows, cols, m.k, static_cast<const __nv_bfloat16*>(m.data), x,
                                   out, stream);
            return;
        }
        const bool guard         = gguf::vector_activation_f16_sums(m.ggml);
        const __nv_bfloat16* xin = x;
        if (guard) {
            check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(cols) * m.k * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "dfly target guard copy");
            kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, cols,
                                   static_cast<float*>(d_guard_scale.p), stream);
            xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
        }
        const bool trans = gguf::vector_activation_transposed(m.ggml, cols);
        gguf::quantize_vector_activation(xin, m.k, cols, nullptr, d_vec_act.p, stream, trans);
        gguf::VectorOutput vo;
        vo.f32           = out;
        vo.column_stride = m.rows;
        gguf::vector_product(m.ggml, m.data, m.row_bytes, m.rows, m.k, d_vec_act.p, cols, vo,
                             stream);
        if (guard) {
            kernels::unscale_columns(out, m.rows, m.rows, cols,
                                     static_cast<const float*>(d_guard_scale.p), stream);
        }
    }

    std::int32_t run_single_block(const Dfly21DraftRequest& req, std::int32_t block_anchor_tok,
                                  std::int32_t block_anchor_pos, const float* block_d_h_prev,
                                  int n_draft, int sample_len_base, int draft_k_offset,
                                  bool store_chain_k, std::int32_t* out_toks_dst,
                                  float* out_conf_dst, float* conf_history, int conf_base_idx,
                                  bool allow_graph, bool gpu_anchor_in_bhat);
};

Dfly21Drafter::Dfly21Drafter(const std::filesystem::path& gguf_path, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
    GgufReader reader(gguf_path);
    auto& p = *impl_;
    p.hp    = reader.hparams;
    if (p.hp.target_index_layers.empty()) { p.hp.target_index_layers = p.hp.target_kv_layers; }
    if (p.hp.block_size < 2 || p.hp.target_kv_layers.size() != p.hp.n_layer) {
        throw std::runtime_error("dfly21: invalid hparams in " + gguf_path.string());
    }
    const std::uint32_t bs_max = p.hp.block_size - 1;
    p.max_draft = p.hp.enable_logit_correction ? std::min(bs_max, p.hp.lc_num_slots) : bs_max;
    p.max_q     = int(p.hp.sample_from_anchor ? p.max_draft : p.max_draft + 1);

    std::vector<std::byte> tmp;
    p.output_norm = p.load_f32(reader, "output_norm.weight", tmp);
    p.mtp_enorm   = p.load_f32(reader, "dfly2.mtp_enorm.weight", tmp);
    p.mtp_hnorm   = p.load_f32(reader, "dfly2.mtp_hnorm.weight", tmp);
    p.mtp_eh_proj = p.load_mat(reader, "dfly2.mtp_eh_proj.weight", tmp);
    p.mtp_gate    = p.load_f32(reader, "dfly2.mtp_gate.weight", tmp);
    const bool f012 = (p.hp.mtp_fusion == "fuse012");
    p.mtp_gate1   = p.load_f32(reader, "dfly2.mtp_gate1.weight", tmp, f012);
    p.mtp_gate2   = p.load_f32(reader, "dfly2.mtp_gate2.weight", tmp, f012);

    if (p.hp.enable_logit_correction) {
        p.lc_hidden_norm = p.load_f32(reader, "dfly2.lc_hidden_norm.weight", tmp);
        p.lc_embed_norm  = p.load_f32(reader, "dfly2.lc_embed_norm.weight", tmp);
        p.lc_gate        = p.load_mat(reader, "dfly2.lc_gate.weight", tmp);
        p.lc_up          = p.load_mat(reader, "dfly2.lc_up.weight", tmp);
        p.lc_down        = p.load_mat(reader, "dfly2.lc_down.weight", tmp);
        p.lc_out         = p.load_mat(reader, "dfly2.lc_out.weight", tmp);
        p.lc_slot_scale  = p.load_f32(reader, "dfly2.lc_slot_scale.weight", tmp);
    }
    if (p.hp.enable_confidence_head) {
        p.conf_proj   = p.load_f32(reader, "dfly2.conf_proj.weight", tmp);
        p.conf_proj_b = p.load_f32(reader, "dfly2.conf_proj.bias", tmp, false);
    }

    const int heads    = int(p.hp.n_head);
    const int kv_lora  = int(p.hp.kv_lora_rank);
    const int qk_nope  = int(p.hp.qk_head_dim - p.hp.rope_dim);
    const int v_dim    = int(p.hp.v_head_dim);
    const int kvb_rows = heads * (qk_nope + v_dim);

    (void)cudaGetDevice(&p.device_id);
    p.quant_kvb = [] {
        const char* e = std::getenv("NINFER_DFLY_QUANT_KVB");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();
    const std::size_t kb_bf16_bytes  = std::size_t(heads) * kv_lora * qk_nope * sizeof(__nv_bfloat16);
    const std::size_t vb_bf16_bytes  = std::size_t(heads) * v_dim * kv_lora * sizeof(__nv_bfloat16);
    const std::size_t kvb_bf16_bytes = std::size_t(kvb_rows) * kv_lora * sizeof(__nv_bfloat16);
    p.kvb_scratch_need = kHasStridedHeadGemm ? kvb_bf16_bytes
                                             : std::max(2 * kb_bf16_bytes, vb_bf16_bytes);

    p.layers.resize(p.hp.n_layer);
    {
        DeviceBuffer tmp_kv_b_bf16(p.quant_kvb ? std::size_t{256} : kvb_bf16_bytes);
        for (std::uint32_t il = 0; il < p.hp.n_layer; ++il) {
            const std::string pre = "blk." + std::to_string(il) + ".";
            auto& L               = p.layers[il];
            L.attn_norm           = p.load_f32(reader, pre + "attn_norm.weight", tmp);
            L.q_a                 = p.load_mat(reader, pre + "attn_q_a.weight", tmp);
            L.q_a_norm            = p.load_f32(reader, pre + "attn_q_a_norm.weight", tmp);
            L.q_b                 = p.load_mat(reader, pre + "attn_q_b.weight", tmp);
            L.kv_a_mqa            = p.load_mat(reader, pre + "attn_kv_a_mqa.weight", tmp);
            L.kv_a_norm           = p.load_f32(reader, pre + "attn_kv_a_norm.weight", tmp);
            if (p.hp.learnable_sink) {
                L.sinks = p.load_f32(reader, pre + "attn_sinks.weight", tmp);
            }
            if (p.hp.gated_mla) {
                L.attn_gate = p.load_mat(reader, pre + "attn_gate.weight", tmp);
            }
            L.attn_output = p.load_mat(reader, pre + "attn_output.weight", tmp);
            if (p.hp.attn_post_proj_norm) {
                L.post_attn_norm = p.load_f32(reader, pre + "post_attention_norm.weight", tmp);
            }
            L.ffn_norm = p.load_f32(reader, pre + "ffn_norm.weight", tmp);
            L.ffn_gate = p.load_mat(reader, pre + "ffn_gate.weight", tmp);
            L.ffn_up   = p.load_mat(reader, pre + "ffn_up.weight", tmp);
            L.ffn_down = p.load_mat(reader, pre + "ffn_down.weight", tmp);

            if (p.quant_kvb) {
                // Keep attn_kv_b quantized on GPU (~4.12 MiB/layer = 20.6 MiB vs 70.0 MiB BF16,
                // reclaiming ~49.4 MiB VRAM into ExpertDelivery before cache sizing!).
                L.kv_b_raw = p.load_mat(reader, pre + "attn_kv_b.weight", tmp);
            } else {
                const auto* kvb_desc = reader.find(pre + "attn_kv_b.weight");
                if (!kvb_desc) {
                    throw std::runtime_error("dfly21: missing " + pre + "attn_kv_b.weight");
                }
                reader.read_tensor(*kvb_desc, tmp);
                DeviceBuffer tmp_raw(std::size_t(kvb_desc->bytes));
                tmp_raw.copy_from_host(tmp.data(), std::size_t(kvb_desc->bytes));
                const auto kvb_type   = static_cast<gguf::GgmlType>(kvb_desc->type);
                const auto bs         = gguf::block_shape(kvb_type);
                const std::int64_t rb = std::int64_t(kv_lora / bs.elements) * bs.bytes;
                gguf::dequantize_rows(kvb_type, tmp_raw.p, rb, kv_lora, nullptr, kvb_rows,
                                      static_cast<__nv_bfloat16*>(tmp_kv_b_bf16.p), kv_lora,
                                      stream);
                L.k_b_bf16 = p.alloc(kb_bf16_bytes);
                L.v_b_bf16 = p.alloc(vb_bf16_bytes);
                kernels::dfly21_split_kv_b_bf16(
                    static_cast<const __nv_bfloat16*>(tmp_kv_b_bf16.p), heads, qk_nope, v_dim,
                    kv_lora, static_cast<__nv_bfloat16*>(L.k_b_bf16.p),
                    static_cast<__nv_bfloat16*>(L.v_b_bf16.p), stream);
                check_cuda(cudaStreamSynchronize(stream), "dfly21 split kv_b sync");
            }
        }
    }
    if (p.quant_kvb && !kHasStridedHeadGemm) {
        std::vector<std::int32_t> kb_idx(std::size_t(heads) * qk_nope);
        std::vector<std::int32_t> vb_idx(std::size_t(heads) * v_dim);
        for (int h = 0; h < heads; ++h) {
            const int base = h * (qk_nope + v_dim);
            for (int r = 0; r < qk_nope; ++r) { kb_idx[std::size_t(h) * qk_nope + r] = base + r; }
            for (int r = 0; r < v_dim; ++r) {
                vb_idx[std::size_t(h) * v_dim + r] = base + qk_nope + r;
            }
        }
        p.d_kb_row_idx = p.alloc(kb_idx.size() * 4);
        p.d_vb_row_idx = p.alloc(vb_idx.size() * 4);
        p.d_kb_row_idx.copy_from_host(kb_idx.data(), kb_idx.size() * 4);
        p.d_vb_row_idx.copy_from_host(vb_idx.data(), vb_idx.size() * 4);
    }
    if (p.quant_kvb) {
        check_cuda(cudaEventCreateWithFlags(&p.kvb_deq_fork, cudaEventDisableTiming),
                   "dfly kvb_deq_fork");
        for (auto& ev : p.kvb_deq_done) {
            check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "dfly kvb_deq_done");
        }
        for (auto& ev : p.kvb_use_done) {
            check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "dfly kvb_use_done");
        }
    }

    const int Q       = p.max_q;
    const int H       = int(p.hp.n_embd);
    const int q_lora  = int(p.hp.q_lora_rank);
    const int qk_rope = int(p.hp.rope_dim);
    const int lat_dim = kv_lora + qk_rope;
    const int n_ff    = int(p.hp.n_ff);
    const int max_k   = std::max({2 * H, heads * v_dim, n_ff, int(p.hp.lc_intermediate)});

    p.tok_off     = 0;
    p.pos_off     = Impl::align256(std::size_t(Q) * 4);
    p.sampler_off = Impl::align256(p.pos_off + std::size_t(Q) * 4);
    p.spos_off    = Impl::align256(p.sampler_off + sizeof(ops::SamplingConfig));
    p.emb_off     = Impl::align256(p.spos_off + std::size_t(Q) * 4);
    p.stage_cap   = p.emb_off;
    p.h_stage     = std::make_unique<PinnedHostBuffer>(p.stage_cap);
    p.d_stage     = p.alloc(p.stage_cap);
    p.d_h_prev_in = p.alloc(std::size_t(H) * 4);
    p.d_slots     = p.alloc(std::size_t(Q) * 4);
    {
        std::vector<std::int32_t> slots(static_cast<std::size_t>(Q));
        for (int i = 0; i < Q; ++i) { slots[std::size_t(i)] = i; }
        p.d_slots.copy_from_host(slots.data(), std::size_t(Q) * 4);
    }
    p.d_raw_emb     = p.alloc(std::size_t(Q) * H * 4);
    p.d_h           = p.alloc(std::size_t(Q) * H * 4);
    p.d_norm_bf16   = p.alloc(std::size_t(Q) * H * 2);
    p.d_cat_2d_f32  = p.alloc(std::size_t(2 * H) * 4);
    p.d_fused_f32   = p.alloc(std::size_t(H) * 4);
    p.d_q_a         = p.alloc(std::size_t(Q) * q_lora * 4);
    p.d_q_a_bf16    = p.alloc(std::size_t(Q) * q_lora * 2);
    p.d_q_b         = p.alloc(std::size_t(Q) * heads * (qk_nope + qk_rope) * 4);
    p.d_q_nope_bf16 = p.alloc(std::size_t(Q) * heads * qk_nope * 2);
    p.d_q_pe        = p.alloc(std::size_t(Q) * heads * qk_rope * 4);
    p.d_q_abs       = p.alloc(std::size_t(Q) * heads * kv_lora * 4);
    p.d_q_packed    = p.alloc(std::size_t(Q) * heads * lat_dim * 2);
    p.d_kv_pe       = p.alloc(std::size_t(Q) * lat_dim * 4);
    p.d_draft_k     = p.alloc(std::size_t(Q) * lat_dim * 2);
    p.chain_layer_elems = std::size_t(2 * Q) * lat_dim;
    p.d_chain_k     = p.alloc(std::size_t(p.hp.n_layer) * p.chain_layer_elems * sizeof(__half));
    p.d_attn_lat    = p.alloc(std::size_t(Q) * heads * kv_lora * 2);
    p.d_attn_v      = p.alloc(std::size_t(Q) * heads * v_dim * 4);
    p.d_attn_gate   = p.alloc(std::size_t(Q) * heads * v_dim * 4);
    p.d_attn_gated  = p.alloc(std::size_t(Q) * heads * v_dim * 2);
    p.d_sub_out     = p.alloc(std::size_t(Q) * H * 4);
    p.d_ffn_gate    = p.alloc(std::size_t(Q) * n_ff * 4);
    p.d_ffn_up      = p.alloc(std::size_t(Q) * n_ff * 4);
    p.d_ffn_mid     = p.alloc(std::size_t(Q) * n_ff * 2);
    p.d_out_h_f32   = p.alloc(std::size_t(Q) * H * 4);
    p.d_out_h_bf16  = p.alloc(std::size_t(Q) * H * 2);
    p.d_base_logits = p.alloc(std::size_t(Q) * p.hp.vocab_size * 4);
    p.d_e_prev      = p.alloc(std::size_t(H) * 4);
    p.d_lc_gate     = p.alloc(std::size_t(p.hp.lc_intermediate) * 4);
    p.d_lc_up       = p.alloc(std::size_t(p.hp.lc_intermediate) * 4);
    p.d_lc_mid      = p.alloc(std::size_t(p.hp.lc_intermediate) * 2);
    p.d_lc_low      = p.alloc(std::size_t(p.hp.lc_rank) * 4);
    p.d_guard_bf16  = p.alloc(std::size_t(Q) * max_k * 2);
    p.d_guard_scale = p.alloc(std::size_t(Q) * 4);
    p.d_vec_act     = p.alloc(gguf::vector_activation_bytes(max_k, Q));
    p.d_argmax_val  = p.alloc(192 * 4);
    p.d_argmax_idx  = p.alloc(64 * 4);
    p.d_argmax_dummy = p.alloc(256);
    p.d_slot_out    = p.alloc(std::size_t(Q) * sizeof(SlotOut));
    p.h_slot_out    = std::make_unique<PinnedHostBuffer>(
        std::size_t(Q) * (sizeof(SlotOut) + 2 * sizeof(float)));
    const std::size_t sws =
        std::max<std::size_t>(256, ops::sampling_workspace_capacity_bytes(
                                       static_cast<std::int32_t>(p.hp.vocab_size), 1, 1));
    p.sample_ws     = std::make_unique<WorkspaceArena>(sws);
    p.vram_bytes += sws;
    p.graph_enabled = [] {
        const char* e = std::getenv("NINFER_DFLY_GRAPH");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();
    p.lc_graph_enabled = p.graph_enabled && [] {
        const char* e = std::getenv("NINFER_DFLY_LC_GRAPH");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();
    p.lc_fuse_enabled = [] {
        const char* e = std::getenv("NINFER_DFLY_LC_FUSE");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();
    p.chain_default = [] {
        const char* e = std::getenv("NINFER_HY4_DFLY_CHAIN");
        return e && e[0] &&
               (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                std::strcmp(e, "on") == 0);
    }();
    p.chain_default_min_p = [] {
        const char* e = std::getenv("NINFER_HY4_DFLY_CHAIN_MIN_P");
        if (!e || !e[0]) { return 0.85F; }
        char* end     = nullptr;
        const float v = std::strtof(e, &end);
        return (end == e || !std::isfinite(v)) ? 0.85F : std::clamp(v, 0.0F, 1.0F);
    }();
    p.chain_default_min_cum = [] {
        const char* e = std::getenv("NINFER_HY4_DFLY_CHAIN_MIN_CUM");
        if (!e || !e[0]) { return 0.60F; }
        char* end     = nullptr;
        const float v = std::strtof(e, &end);
        return (end == e || !std::isfinite(v)) ? 0.60F : std::clamp(v, 0.0F, 1.0F);
    }();
    p.graph_min_free = [] {
        const char* e = std::getenv("NINFER_DFLY_GRAPH_MIN_FREE_MIB");
        if (!e || !e[0]) { return std::size_t(24) << 20; }
        const long v = std::strtol(e, nullptr, 10);
        return std::size_t(std::clamp<long>(v, 0, 1024)) << 20;
    }();
    p.fuse_q8_vec = [] {
        const char* e = std::getenv("NINFER_DFLY_FUSE_Q8_VEC");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();
    p.mmap_zc_enabled = [] {
        const char* e = std::getenv("NINFER_DFLY_MMAP_ZERO_COPY");
        if (!e || !e[0]) { return true; }
        return !(std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
                 std::strcmp(e, "off") == 0);
    }();

    std::fprintf(stderr,
                 "hy4_flash dfly21: loaded %s (%u layers, block=%u, max_draft=%u, lc=%d, conf=%d, "
                 "graph=%d, lc_graph=%d, lc_fuse=%d, mmap_zc=%d, quant_kvb=%d, strided_hg=%d, "
                 "fuse_vec=%d, min_free=%zu MiB, VRAM=%.1f MiB)\n",
                 gguf_path.c_str(), p.hp.n_layer, p.hp.block_size, p.max_draft,
                 int(p.hp.enable_logit_correction), int(p.hp.enable_confidence_head),
                 int(p.graph_enabled), int(p.lc_graph_enabled), int(p.lc_fuse_enabled),
                 int(p.mmap_zc_enabled), int(p.quant_kvb), int(kHasStridedHeadGemm),
                 int(p.fuse_q8_vec), p.graph_min_free >> 20, double(p.vram_bytes) / 1048576.0);
}

Dfly21Drafter::~Dfly21Drafter() = default;

const Dfly21Hparams& Dfly21Drafter::hparams() const noexcept { return impl_->hp; }
std::uint32_t Dfly21Drafter::max_draft_tokens() const noexcept {
    return (impl_->chain_default && kHasDraftKOffset) ? (2U * impl_->max_draft) : impl_->max_draft;
}
std::uint64_t Dfly21Drafter::vram_bytes() const noexcept { return impl_->vram_bytes; }

void Dfly21Drafter::run_selftest(cudaStream_t stream) const {
    const auto& p   = *impl_;
    const int d     = int(p.hp.n_embd);
    const int rk    = int(p.hp.lc_rank);
    const float eps = p.hp.rms_norm_eps;

    std::vector<float> a(d), wa(d), b(d), wb(d), cat_ref(2 * d), cat_gpu(2 * d);
    for (int i = 0; i < d; ++i) {
        a[i]  = std::sin(0.013F * float(i + 1));
        wa[i] = 0.8F + 0.2F * std::cos(0.007F * float(i));
        b[i]  = std::cos(0.017F * float(i + 3));
        wb[i] = 1.1F - 0.15F * std::sin(0.011F * float(i));
    }
    rmsnorm_ref(a.data(), wa.data(), cat_ref.data(), d, eps);
    rmsnorm_ref(b.data(), wb.data(), cat_ref.data() + d, d, eps);

    DeviceBuffer da(d * 4), dwa(d * 4), db(d * 4), dwb(d * 4), dcat(2 * d * 4);
    da.copy_from_host(a.data(), d * 4);
    dwa.copy_from_host(wa.data(), d * 4);
    db.copy_from_host(b.data(), d * 4);
    dwb.copy_from_host(wb.data(), d * 4);
    kernels::dfly21_rmsnorm_concat_f32(static_cast<const float*>(da.p),
                                       static_cast<const float*>(dwa.p),
                                       static_cast<const float*>(db.p),
                                       static_cast<const float*>(dwb.p), d, eps,
                                       static_cast<float*>(dcat.p), stream);
    check_cuda(cudaMemcpyAsync(cat_gpu.data(), dcat.p, 2 * d * 4, cudaMemcpyDeviceToHost, stream),
               "selftest cat D2H");
    check_cuda(cudaStreamSynchronize(stream), "selftest sync 1");
    float max_err = 0.0F;
    for (int i = 0; i < 2 * d; ++i) {
        max_err = std::max(max_err, std::fabs(cat_ref[i] - cat_gpu[i]));
    }
    if (!std::isfinite(max_err) || max_err > 1e-4F) {
        throw std::runtime_error("dfly21 selftest rmsnorm_concat failed, err=" +
                                 std::to_string(max_err));
    }

    if (p.hp.enable_confidence_head) {
        std::vector<float> lc(rk);
        for (int i = 0; i < rk; ++i) { lc[i] = 0.25F * std::sin(0.03F * float(i + 1)); }
        std::vector<float> cw(p.conf_proj.count);
        check_cuda(cudaMemcpy(cw.data(), p.conf_proj.ptr(), cw.size() * 4, cudaMemcpyDeviceToHost),
                   "selftest cw");
        float cb = 0.0F;
        if (p.conf_proj_b.count > 0) {
            check_cuda(cudaMemcpy(&cb, p.conf_proj_b.ptr(), 4, cudaMemcpyDeviceToHost),
                       "selftest cb");
        }
        double acc = cb;
        for (int i = 0; i < d; ++i) { acc += double(a[i]) * double(cw[i]); }
        if (p.hp.confidence_head_with_lc) {
            for (int i = 0; i < rk; ++i) { acc += double(lc[i]) * double(cw[d + i]); }
        }
        const float prob_ref = float(1.0 / (1.0 + std::exp(-acc)));

        DeviceBuffer dlc(rk * 4), dp(4);
        dlc.copy_from_host(lc.data(), rk * 4);
        kernels::dfly21_confidence_head(
            static_cast<const float*>(da.p), static_cast<const float*>(dlc.p), p.conf_proj.ptr(),
            p.conf_proj_b.count > 0 ? p.conf_proj_b.ptr() : nullptr, d, rk,
            p.hp.confidence_head_with_lc, static_cast<float*>(dp.p), stream);
        float prob_gpu = 0.0F;
        check_cuda(cudaMemcpyAsync(&prob_gpu, dp.p, 4, cudaMemcpyDeviceToHost, stream),
                   "selftest prob D2H");
        check_cuda(cudaStreamSynchronize(stream), "selftest sync 2");
        if (!std::isfinite(prob_gpu) || std::fabs(prob_ref - prob_gpu) > 1e-5F) {
            throw std::runtime_error("dfly21 selftest conf_head failed");
        }
    }

    std::vector<__nv_bfloat16> probe_k(64), probe_v(64);
    if (p.quant_kvb) {
        const int heads    = int(p.hp.n_head);
        const int kv_lora  = int(p.hp.kv_lora_rank);
        const int qk_nope  = int(p.hp.qk_head_dim - p.hp.rope_dim);
        const int v_dim    = int(p.hp.v_head_dim);
        const int kvb_rows = heads * (qk_nope + v_dim);
        const auto& raw    = p.layers[0].kv_b_raw;
        DeviceBuffer tmp_bf16(std::size_t(kvb_rows) * kv_lora * sizeof(__nv_bfloat16));
        gguf::dequantize_rows(raw.ggml, raw.buf.p, raw.row_bytes, kv_lora, nullptr, kvb_rows,
                              static_cast<__nv_bfloat16*>(tmp_bf16.p), kv_lora, stream);
        check_cuda(cudaMemcpyAsync(probe_k.data(), tmp_bf16.p, 64 * 2, cudaMemcpyDeviceToHost,
                                   stream),
                   "selftest kb quant");
        check_cuda(cudaMemcpyAsync(probe_v.data(),
                                   static_cast<const __nv_bfloat16*>(tmp_bf16.p) +
                                       std::size_t(qk_nope) * kv_lora,
                                   64 * 2, cudaMemcpyDeviceToHost, stream),
                   "selftest vb quant");
        check_cuda(cudaStreamSynchronize(stream), "selftest kvb sync");
    } else {
        check_cuda(cudaMemcpy(probe_k.data(), p.layers[0].k_b_bf16.p, 64 * 2,
                              cudaMemcpyDeviceToHost),
                   "selftest kb");
        check_cuda(cudaMemcpy(probe_v.data(), p.layers[0].v_b_bf16.p, 64 * 2,
                              cudaMemcpyDeviceToHost),
                   "selftest vb");
    }
    float sum_abs = 0.0F;
    for (int i = 0; i < 64; ++i) {
        const float fk = __bfloat162float(probe_k[i]);
        const float fv = __bfloat162float(probe_v[i]);
        if (!std::isfinite(fk) || !std::isfinite(fv)) {
            throw std::runtime_error("dfly21 selftest: non-finite k_b/v_b");
        }
        sum_abs += std::fabs(fk) + std::fabs(fv);
    }
    if (sum_abs <= 0.0F) {
        throw std::runtime_error("dfly21 selftest: all-zero k_b/v_b");
    }
    std::fprintf(stderr, "hy4_flash dfly21: selftest PASSED (max_err=%.2e, kvb_sum=%.3f)\n",
                 max_err, sum_abs);
}

// Single-block execution helper (supports Block 1 at draft_k_offset=0 with CUDA graph capture and
// optional Chained Block 2 at draft_k_offset=Q1, fused 1-graph LC when !emb_from_host, deferred
// batched Engram callbacks, on-the-fly Q4_K attn_kv_b dequantization, and keyed Gumbel draws).
std::int32_t Dfly21Drafter::Impl::run_single_block(
    const Dfly21DraftRequest& req, std::int32_t block_anchor_tok, std::int32_t block_anchor_pos,
    const float* block_d_h_prev, int n_draft, int sample_len_base, int draft_k_offset,
    bool store_chain_k, std::int32_t* out_toks_dst, float* out_conf_dst, float* conf_history,
    int conf_base_idx, bool allow_graph, bool gpu_anchor_in_bhat) {
    auto& p = *this;
    if (n_draft <= 0) { return 0; }
    const int req_q = p.hp.sample_from_anchor ? n_draft : (n_draft + 1);
    // Reuse already-captured Q=max_q body graph on causal tail rounds near max_tokens to avoid
    // capturing 5-6 redundant 223-node CUDA graphs (~25-40 MiB VRAM saved!).
    const int Q = (allow_graph && p.graph_enabled && p.hp.attn_causal && draft_k_offset == 0 &&
                   req_q < p.max_q && p.graphs[p.max_q].exec != nullptr)
                      ? p.max_q
                      : req_q;
    const int slot_off     = p.hp.sample_from_anchor ? 0 : 1;
    const int H            = int(p.hp.n_embd);
    const int heads        = int(p.hp.n_head);
    const int q_lora       = int(p.hp.q_lora_rank);
    const int kv_lora      = int(p.hp.kv_lora_rank);
    const int qk_rope      = int(p.hp.rope_dim);
    const int qk_nope      = int(p.hp.qk_head_dim - p.hp.rope_dim);
    const int v_dim        = int(p.hp.v_head_dim);
    const int lat_dim      = kv_lora + qk_rope;
    const int kvb_rows     = heads * (qk_nope + v_dim);
    const int n_ff         = int(p.hp.n_ff);
    const int vocab        = int(p.hp.vocab_size);
    const float eps        = p.hp.rms_norm_eps;
    const float attn_scale = 1.0F / std::sqrt(float(p.hp.qk_head_dim));
    cudaStream_t st        = req.stream;

    const bool use_gumbel = req.sampler != nullptr &&
                            req.sampler->draw == ops::kSampleDrawGumbel &&
                            req.sampler->temperature > 0.0F;
    const bool raw_emb_host  = (req.token_embedding.host_data != nullptr);
    const bool use_mmap_zc   = raw_emb_host && p.ensure_mmap_zero_copy(req.token_embedding);
    const bool emb_from_host = raw_emb_host && !use_mmap_zc;
    const void* gpu_emb_data = use_mmap_zc ? p.mmap_dev_ptr : req.token_embedding.data;

    // Resolve BF16 scratch for on-the-fly Q4_K attn_kv_b dequantization (-49.4 MiB when
    // shared_kvb_scratch >= kvb_scratch_need is supplied by Executor::d_dequant!).
    void* kvb_scratch_ptr   = nullptr;
    bool kvb_double_buf     = false;
    cudaStream_t kvb_deq_st = nullptr;
    if (p.quant_kvb) {
        if (req.shared_kvb_scratch != nullptr && req.shared_kvb_bytes >= p.kvb_scratch_need) {
            kvb_scratch_ptr = req.shared_kvb_scratch;
            if (kHasStridedHeadGemm && req.deq_stream != nullptr && req.deq_stream != st &&
                req.shared_kvb_bytes >= 2 * p.kvb_scratch_need) {
                kvb_double_buf = true;
                kvb_deq_st     = req.deq_stream;
            }
        } else {
            if (p.d_kvb_scratch.p == nullptr) {
                p.d_kvb_scratch = p.alloc(p.kvb_scratch_need);
            }
            kvb_scratch_ptr = p.d_kvb_scratch.p;
        }
    }

    // Batched contiguous pinned H2D: tokens + positions + Gumbel config/pos (+ mmapped emb rows).
    std::size_t stage_bytes = p.spos_off + std::size_t(Q) * 4;
    if (emb_from_host) {
        const std::size_t rb   = static_cast<std::size_t>(req.token_embedding.row_bytes);
        const std::size_t need = p.emb_off + std::size_t(p.max_q) * rb;
        if (p.stage_cap < need) {
            check_cuda(ninfer::wait_for_stream(st), "dfly stage grow sync");
            p.clear_graphs();
            const std::size_t new_cap = Dfly21Drafter::Impl::align256(need);
            p.vram_bytes += (new_cap > p.stage_cap) ? (new_cap - p.stage_cap) : 0;
            p.h_stage   = std::make_unique<PinnedHostBuffer>(new_cap);
            p.d_stage   = DeviceBuffer(new_cap);
            p.stage_cap = new_cap;
        }
        stage_bytes = p.emb_off + std::size_t(Q) * rb;
    }

    auto* h_base    = static_cast<std::uint8_t*>(p.h_stage->data());
    auto* h_tok     = reinterpret_cast<std::int32_t*>(h_base + p.tok_off);
    auto* h_pos     = reinterpret_cast<std::int32_t*>(h_base + p.pos_off);
    auto* h_sampler = reinterpret_cast<ops::SamplingConfig*>(h_base + p.sampler_off);
    auto* h_spos    = reinterpret_cast<std::int32_t*>(h_base + p.spos_off);
    h_tok[0]        = block_anchor_tok;
    for (int i = 1; i < Q; ++i) { h_tok[i] = p.hp.mask_token_id; }
    // Padding slots i >= req_q (when reusing captured Q=max_q causal graph on tail rounds near
    // max_context) use block_anchor_pos so RoPE never reads past freq_sparse[max_context].
    for (int i = 0; i < Q; ++i) { h_pos[i] = (i < req_q) ? (block_anchor_pos + i) : block_anchor_pos; }
    if (use_gumbel) {
        *h_sampler = *req.sampler;
        for (int i = 0; i < Q; ++i) { h_spos[i] = sample_len_base + i + 1; }
    } else {
        *h_sampler = ops::SamplingConfig{};
        for (int i = 0; i < Q; ++i) { h_spos[i] = 0; }
    }
    if (emb_from_host) {
        const std::size_t rb = static_cast<std::size_t>(req.token_embedding.row_bytes);
        auto* dst            = h_base + p.emb_off;
        for (int i = 0; i < Q; ++i) {
            const int tid = std::max(0, std::min(req.token_embedding.rows - 1, h_tok[i]));
            std::memcpy(dst + std::size_t(i) * rb,
                        req.token_embedding.host_data + std::size_t(tid) * rb, rb);
        }
    }
    check_cuda(cudaMemcpyAsync(p.d_stage.p, h_base, stage_bytes, cudaMemcpyHostToDevice, st),
               "dfly batched stage H2D");
    if (gpu_anchor_in_bhat && !emb_from_host) {
        // Speculative L41 GPU-resident path: overwrite d_tokens_ptr[0] with GPU-predicted b_hat.
        check_cuda(cudaMemcpyAsync(p.d_tokens_ptr(), p.d_spec_bhat.p, sizeof(std::int32_t),
                                   cudaMemcpyDeviceToDevice, st),
                   "dfly spec bhat->tok0 D2D");
    }
    check_cuda(cudaMemcpyAsync(p.d_h_prev_in.p, block_d_h_prev, std::size_t(H) * 4,
                               cudaMemcpyDeviceToDevice, st),
               "dfly h_prev D2D");

    auto* d_raw_emb         = static_cast<float*>(p.d_raw_emb.p);
    auto* d_h               = static_cast<float*>(p.d_h.p);
    auto* d_out_h_f32       = static_cast<float*>(p.d_out_h_f32.p);
    auto* d_out_h_bf16      = static_cast<__nv_bfloat16*>(p.d_out_h_bf16.p);
    auto* d_base_logits     = static_cast<float*>(p.d_base_logits.p);
    const auto* d_tok_ptr   = p.d_tokens_ptr();
    const auto* d_pos_ptr   = p.d_pos_ptr();
    const auto* d_emb_ptr   = p.d_emb_raw_ptr();
    const auto* d_slots_ptr = static_cast<const std::int32_t*>(p.d_slots.p);
    const auto* d_h_prev_p  = static_cast<const float*>(p.d_h_prev_in.p);
    const bool f012         = (p.hp.mtp_fusion == "fuse012");
    const bool use_chain_buf = store_chain_k || (draft_k_offset > 0);
    auto layer_draft_k = [&](std::uint32_t il) -> __half* {
        if (use_chain_buf) {
            return static_cast<__half*>(p.d_chain_k.p) + std::size_t(il) * p.chain_layer_elems;
        }
        return static_cast<__half*>(p.d_draft_k.p);
    };

    auto run_body = [&]() {
        if (emb_from_host) {
            if (req.token_embedding.is_bf16) {
                kernels::gather_bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(d_emb_ptr),
                                            nullptr, Q, H, H, d_raw_emb, st);
            } else {
                gguf::dequantize_rows(req.token_embedding.ggml, d_emb_ptr,
                                      req.token_embedding.row_bytes, H, nullptr, Q, d_raw_emb, H,
                                      st);
            }
        } else if (req.token_embedding.is_bf16) {
            kernels::gather_bf16_to_f32(static_cast<const __nv_bfloat16*>(gpu_emb_data),
                                        d_tok_ptr, Q, H, H, d_raw_emb, st);
        } else {
            gguf::dequantize_rows(req.token_embedding.ggml, gpu_emb_data,
                                  req.token_embedding.row_bytes, H, d_tok_ptr, Q, d_raw_emb, H, st);
        }
        check_cuda(
            cudaMemcpyAsync(d_h, d_raw_emb, std::size_t(Q) * H * 4, cudaMemcpyDeviceToDevice, st),
            "dfly raw_emb->h");

        kernels::dfly21_rmsnorm_concat_f32(d_raw_emb, p.mtp_enorm.ptr(), d_h_prev_p,
                                           p.mtp_hnorm.ptr(), H, eps,
                                           static_cast<float*>(p.d_cat_2d_f32.p), st);
        gguf::quantize_vector_activation_f32(static_cast<const float*>(p.d_cat_2d_f32.p), 2 * H, 1,
                                             nullptr, nullptr, p.d_vec_act.p, st);
        p.project_f32_quantized(p.mtp_eh_proj, p.d_vec_act.p, 1,
                                static_cast<float*>(p.d_fused_f32.p), gguf::Epilogue::Store, st);
        kernels::dfly21_mtp_add_gates(
            d_h, static_cast<const float*>(p.d_fused_f32.p), p.mtp_gate.ptr(),
            f012 && p.mtp_gate1.count > 0 ? p.mtp_gate1.ptr() : nullptr,
            f012 && p.mtp_gate2.count > 0 ? p.mtp_gate2.ptr() : nullptr, Q, H, st);

        const std::size_t kvb_elems = std::size_t(kvb_rows) * kv_lora;
        const std::size_t kb_elems  = std::size_t(heads) * kv_lora * qk_nope;
        const std::int64_t kvb_head_stride = std::int64_t(qk_nope + v_dim) * kv_lora;

        if (p.quant_kvb && kvb_double_buf && p.hp.n_layer > 0) {
            check_cuda(cudaEventRecord(p.kvb_deq_fork, st), "dfly kvb fork0");
            check_cuda(cudaStreamWaitEvent(kvb_deq_st, p.kvb_deq_fork, 0), "dfly kvb wait0");
            const auto& L0 = p.layers[0];
            gguf::dequantize_rows(L0.kv_b_raw.ggml, L0.kv_b_raw.buf.p, L0.kv_b_raw.row_bytes,
                                  kv_lora, nullptr, kvb_rows,
                                  static_cast<__nv_bfloat16*>(kvb_scratch_ptr), kv_lora,
                                  kvb_deq_st);
            check_cuda(cudaEventRecord(p.kvb_deq_done[0], kvb_deq_st), "dfly kvb done0");
        }

        for (std::uint32_t il = 0; il < p.hp.n_layer; ++il) {
            const auto& L = p.layers[il];

            kernels::rms_rows(d_h, H, H, Q, L.attn_norm.ptr(), eps,
                              static_cast<__nv_bfloat16*>(p.d_norm_bf16.p), nullptr, st);
            const auto* u_bf16 = static_cast<const __nv_bfloat16*>(p.d_norm_bf16.p);

            Dfly21Drafter::Impl::ActCache attn_cache{};
            if (L.attn_gate.valid) {
                const Dfly21Drafter::Impl::BatchJob attn_jobs[3] = {
                    {&L.q_a, static_cast<float*>(p.d_q_a.p)},
                    {&L.kv_a_mqa, static_cast<float*>(p.d_kv_pe.p)},
                    {&L.attn_gate, static_cast<float*>(p.d_attn_gate.p)},
                };
                p.project_bf16_batch(attn_jobs, u_bf16, Q, st, &attn_cache);
            } else {
                const Dfly21Drafter::Impl::BatchJob attn_jobs[2] = {
                    {&L.q_a, static_cast<float*>(p.d_q_a.p)},
                    {&L.kv_a_mqa, static_cast<float*>(p.d_kv_pe.p)},
                };
                p.project_bf16_batch(attn_jobs, u_bf16, Q, st, &attn_cache);
            }

            kernels::rms_rows(static_cast<const float*>(p.d_q_a.p), q_lora, q_lora, Q,
                              L.q_a_norm.ptr(), eps, static_cast<__nv_bfloat16*>(p.d_q_a_bf16.p),
                              nullptr, st);
            p.project_bf16_to_f32(L.q_b, static_cast<const __nv_bfloat16*>(p.d_q_a_bf16.p), Q,
                                  static_cast<float*>(p.d_q_b.p), st);
            kernels::split_rotate_q(static_cast<const float*>(p.d_q_b.p), Q, heads, qk_nope,
                                    qk_rope, d_pos_ptr, req.freq_sparse,
                                    static_cast<__nv_bfloat16*>(p.d_q_nope_bf16.p),
                                    static_cast<float*>(p.d_q_pe.p), st);

            __nv_bfloat16* kvb_cur = nullptr;
            if (!p.quant_kvb) {
                kernels::batched_head_gemm_bf16_f32(
                    Q, heads, kv_lora, qk_nope, static_cast<const __nv_bfloat16*>(p.d_q_nope_bf16.p),
                    qk_nope, heads * qk_nope, static_cast<const __nv_bfloat16*>(L.k_b_bf16.p),
                    static_cast<float*>(p.d_q_abs.p), kv_lora, heads * kv_lora, st);
            } else if constexpr (kHasStridedHeadGemm) {
                if (kvb_double_buf) {
                    const int cur_s = int(il & 1U);
                    kvb_cur = static_cast<__nv_bfloat16*>(kvb_scratch_ptr) + cur_s * kvb_elems;
                    check_cuda(cudaStreamWaitEvent(st, p.kvb_deq_done[cur_s], 0),
                               "dfly kvb wait cur");
                    if (il + 1 < p.hp.n_layer) {
                        const int nxt_s = int((il + 1) & 1U);
                        if (il >= 1) {
                            // Wait until main stream finishes reading nxt_s from layer il-1 v_b.
                            check_cuda(cudaStreamWaitEvent(kvb_deq_st, p.kvb_use_done[nxt_s], 0),
                                       "dfly kvb wait use");
                        }
                        auto* kvb_nxt   = static_cast<__nv_bfloat16*>(kvb_scratch_ptr) +
                                          nxt_s * kvb_elems;
                        const auto& Ln  = p.layers[il + 1];
                        gguf::dequantize_rows(Ln.kv_b_raw.ggml, Ln.kv_b_raw.buf.p,
                                              Ln.kv_b_raw.row_bytes, kv_lora, nullptr, kvb_rows,
                                              kvb_nxt, kv_lora, kvb_deq_st);
                        check_cuda(cudaEventRecord(p.kvb_deq_done[nxt_s], kvb_deq_st),
                                   "dfly kvb done nxt");
                    }
                } else {
                    kvb_cur = static_cast<__nv_bfloat16*>(kvb_scratch_ptr);
                    gguf::dequantize_rows(L.kv_b_raw.ggml, L.kv_b_raw.buf.p, L.kv_b_raw.row_bytes,
                                          kv_lora, nullptr, kvb_rows, kvb_cur, kv_lora, st);
                }
                run_batched_head_gemm_strided(
                    Q, heads, kv_lora, qk_nope, static_cast<const __nv_bfloat16*>(p.d_q_nope_bf16.p),
                    qk_nope, heads * qk_nope, kvb_cur, static_cast<float*>(p.d_q_abs.p), kv_lora,
                    heads * kv_lora, st, /*b_by_input=*/true, kvb_head_stride);
            } else {
                // Standalone fallback without strided GEMM: 12 MiB peak scratch (6 MiB raw k_b +
                // 6 MiB transposed k_b), then v_b dequants directly into [0..8 MiB) after MLA.
                auto* kb_raw = static_cast<__nv_bfloat16*>(kvb_scratch_ptr);
                auto* kb_t   = kb_raw + kb_elems;
                gguf::dequantize_rows(L.kv_b_raw.ggml, L.kv_b_raw.buf.p, L.kv_b_raw.row_bytes,
                                      kv_lora, static_cast<const std::int32_t*>(p.d_kb_row_idx.p),
                                      heads * qk_nope, kb_raw, kv_lora, st);
                kernels::dfly21_split_kv_b_bf16(kb_raw, heads, qk_nope, 0, kv_lora, kb_t, kb_t, st);
                kernels::batched_head_gemm_bf16_f32(
                    Q, heads, kv_lora, qk_nope, static_cast<const __nv_bfloat16*>(p.d_q_nope_bf16.p),
                    qk_nope, heads * qk_nope, kb_t, static_cast<float*>(p.d_q_abs.p), kv_lora,
                    heads * kv_lora, st);
            }

            kernels::pack_absorbed_q(static_cast<const float*>(p.d_q_abs.p),
                                     static_cast<const float*>(p.d_q_pe.p), Q, heads, kv_lora,
                                     qk_rope, static_cast<__half*>(p.d_q_packed.p), st);

            __half* dk_base = layer_draft_k(il);
            __half* dk_dst  = dk_base + std::size_t(draft_k_offset) * lat_dim;
            kernels::mla_kv_post({static_cast<const float*>(p.d_kv_pe.p), Q, kv_lora, qk_rope,
                                  L.kv_a_norm.ptr(), eps, d_pos_ptr, d_slots_ptr, req.freq_sparse,
                                  dk_dst, 0, nullptr, 0, 0},
                                 st);

            kernels::Dfly21MlaArgs mla_args{
                static_cast<const __half*>(p.d_q_packed.p), Q, heads, kv_lora, qk_rope,
                req.hist_caches[il], block_anchor_pos - draft_k_offset, req.vis_pos[il],
                req.vis_count[il], dk_base, p.hp.attn_causal,
                L.sinks.count > 0 ? L.sinks.ptr() : nullptr, attn_scale,
                static_cast<__nv_bfloat16*>(p.d_attn_lat.p)};
            set_draft_k_offset(mla_args, draft_k_offset);
            kernels::dfly21_mla_attention(mla_args, st);

            if (!p.quant_kvb) {
                kernels::batched_head_gemm_bf16_f32(
                    Q, heads, v_dim, kv_lora, static_cast<const __nv_bfloat16*>(p.d_attn_lat.p),
                    kv_lora, heads * kv_lora, static_cast<const __nv_bfloat16*>(L.v_b_bf16.p),
                    static_cast<float*>(p.d_attn_v.p), v_dim, heads * v_dim, st);
            } else if constexpr (kHasStridedHeadGemm) {
                run_batched_head_gemm_strided(
                    Q, heads, v_dim, kv_lora, static_cast<const __nv_bfloat16*>(p.d_attn_lat.p),
                    kv_lora, heads * kv_lora, kvb_cur + std::int64_t(qk_nope) * kv_lora,
                    static_cast<float*>(p.d_attn_v.p), v_dim, heads * v_dim, st,
                    /*b_by_input=*/false, kvb_head_stride);
                if (kvb_double_buf) {
                    check_cuda(cudaEventRecord(p.kvb_use_done[int(il & 1U)], st),
                               "dfly kvb use done");
                }
            } else {
                auto* vb_buf = static_cast<__nv_bfloat16*>(kvb_scratch_ptr);
                gguf::dequantize_rows(L.kv_b_raw.ggml, L.kv_b_raw.buf.p, L.kv_b_raw.row_bytes,
                                      kv_lora, static_cast<const std::int32_t*>(p.d_vb_row_idx.p),
                                      heads * v_dim, vb_buf, kv_lora, st);
                kernels::batched_head_gemm_bf16_f32(
                    Q, heads, v_dim, kv_lora, static_cast<const __nv_bfloat16*>(p.d_attn_lat.p),
                    kv_lora, heads * kv_lora, vb_buf, static_cast<float*>(p.d_attn_v.p), v_dim,
                    heads * v_dim, st);
            }

            if (L.attn_gate.valid) {
                kernels::mla_gate_mul(static_cast<const float*>(p.d_attn_v.p),
                                      static_cast<const float*>(p.d_attn_gate.p), Q, heads * v_dim,
                                      static_cast<__nv_bfloat16*>(p.d_attn_gated.p), st);
            } else {
                kernels::f32_to_bf16(static_cast<const float*>(p.d_attn_v.p),
                                     static_cast<__nv_bfloat16*>(p.d_attn_gated.p),
                                     std::int64_t(Q) * heads * v_dim, st);
            }
            p.project_bf16_to_f32(L.attn_output,
                                  static_cast<const __nv_bfloat16*>(p.d_attn_gated.p), Q,
                                  static_cast<float*>(p.d_sub_out.p), st);
            kernels::dfly21_residual_norm_add(
                d_h, static_cast<const float*>(p.d_sub_out.p),
                L.post_attn_norm.count > 0 ? L.post_attn_norm.ptr() : nullptr, Q, H, eps, st);

            kernels::rms_rows(d_h, H, H, Q, L.ffn_norm.ptr(), eps,
                              static_cast<__nv_bfloat16*>(p.d_norm_bf16.p), nullptr, st);
            Dfly21Drafter::Impl::ActCache ffn_cache{};
            const Dfly21Drafter::Impl::BatchJob ffn_jobs[2] = {
                {&L.ffn_gate, static_cast<float*>(p.d_ffn_gate.p)},
                {&L.ffn_up, static_cast<float*>(p.d_ffn_up.p)},
            };
            p.project_bf16_batch(ffn_jobs, u_bf16, Q, st, &ffn_cache);
            kernels::swiglu(static_cast<const float*>(p.d_ffn_gate.p),
                            static_cast<const float*>(p.d_ffn_up.p), Q, n_ff,
                            static_cast<__nv_bfloat16*>(p.d_ffn_mid.p), st);
            p.project_bf16_to_f32(L.ffn_down, static_cast<const __nv_bfloat16*>(p.d_ffn_mid.p), Q,
                                  static_cast<float*>(p.d_sub_out.p), st);
            kernels::dfly21_residual_norm_add(d_h, static_cast<const float*>(p.d_sub_out.p), nullptr,
                                              Q, H, eps, st);
        }

        kernels::rms_rows(d_h, H, H, Q, p.output_norm.ptr(), eps, d_out_h_bf16, d_out_h_f32, st);
        p.project_target_f32(req.output_head, d_out_h_bf16, Q, d_base_logits, st);
    };

    bool ran_graph = false;
    if (allow_graph && draft_k_offset == 0 && p.graph_enabled && Q >= 1 &&
        Q < Dfly21Drafter::Impl::kMaxGraphQ) {
        auto& entry = p.graphs[Q];
        const Dfly21Drafter::Impl::GraphKey key{
            .Q             = Q,
            .emb_from_host = emb_from_host,
            .emb_is_bf16   = req.token_embedding.is_bf16,
            .emb_ggml      = static_cast<int>(req.token_embedding.ggml),
            .emb_data      = emb_from_host ? nullptr : gpu_emb_data,
            .head_bf16e4   = (req.output_head.bf16e4 != nullptr && req.output_head.bf16e4->valid())
                                 ? static_cast<const void*>(req.output_head.bf16e4)
                                 : nullptr,
            .head_is_bf16  = req.output_head.is_bf16,
            .head_ggml     = static_cast<int>(req.output_head.ggml),
            .head_data     = req.output_head.data,
            .freq_sparse   = req.freq_sparse,
            .kvb_scratch   = kvb_scratch_ptr,
            .kvb_double_buf = kvb_double_buf,
            .deq_stream    = kvb_deq_st,
            .chain_store   = use_chain_buf,
        };
        if (entry.exec != nullptr && !(entry.key == key)) {
            check_cuda(ninfer::wait_for_stream(st), "dfly graph key swap sync");
            p.destroy_graph_entry(entry);
            entry.disabled = false;
        }
        if (!entry.disabled && entry.exec == nullptr) {
            std::size_t free_b = 0, total_b = 0;
            if (p.graph_min_free > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                free_b < p.graph_min_free) {
                entry.disabled = true;
                std::fprintf(stderr,
                             "hy4_flash dfly21: skipping graph Q=%d (free=%.1f MiB < %zu MiB); using eager\n",
                             Q, double(free_b) / 1048576.0, p.graph_min_free >> 20);
            }
        }
        if (!entry.disabled && entry.exec == nullptr) {
            cudaError_t err = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                entry.disabled = true;
                std::fprintf(stderr, "hy4_flash dfly21: graph capture begin failed Q=%d (%s); using eager\n",
                             Q, cudaGetErrorString(err));
            } else {
                bool body_ok = true;
                try {
                    run_body();
                } catch (const std::exception& ex) {
                    body_ok = false;
                    std::fprintf(stderr, "hy4_flash dfly21: graph capture body failed Q=%d (%s); using eager\n",
                                 Q, ex.what());
                }
                cudaGraph_t g             = nullptr;
                const cudaError_t end_err = cudaStreamEndCapture(st, &g);
                if (!body_ok || end_err != cudaSuccess || g == nullptr) {
                    if (g != nullptr) { (void)cudaGraphDestroy(g); }
                    (void)cudaGetLastError();
                    entry.disabled = true;
                    if (body_ok) {
                        std::fprintf(stderr, "hy4_flash dfly21: graph capture end failed Q=%d (%s); using eager\n",
                                     Q, cudaGetErrorString(end_err));
                    }
                } else {
                    std::size_t num_nodes = 0;
                    const cudaError_t cnt_err = cudaGraphGetNodes(g, nullptr, &num_nodes);
                    std::vector<cudaGraphNode_t> nodes(cnt_err == cudaSuccess ? num_nodes : 0);
                    const bool got_nodes =
                        (cnt_err == cudaSuccess) && (num_nodes > 0) &&
                        (cudaGraphGetNodes(g, nodes.data(), &num_nodes) == cudaSuccess);
                    if (!got_nodes) { (void)cudaGetLastError(); }

                    std::vector<bool> matched(p.hp.n_layer, false);
                    entry.mla_nodes.assign(p.hp.n_layer, nullptr);
                    entry.node_params.assign(p.hp.n_layer, {});
                    entry.last_args.assign(p.hp.n_layer, {});
                    std::size_t found_mla = 0;

                    if (got_nodes) {
                        const auto* exp_q   = static_cast<const __half*>(p.d_q_packed.p);
                        const auto* exp_out = static_cast<const __nv_bfloat16*>(p.d_attn_lat.p);
                        for (std::size_t ni = 0; ni < num_nodes; ++ni) {
                            cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
                            if (cudaGraphNodeGetType(nodes[ni], &ntype) != cudaSuccess ||
                                ntype != cudaGraphNodeTypeKernel) {
                                (void)cudaGetLastError();
                                continue;
                            }
                            cudaKernelNodeParams kp{};
                            if (cudaGraphKernelNodeGetParams(nodes[ni], &kp) != cudaSuccess) {
                                (void)cudaGetLastError();
                                continue;
                            }
                            // Match BOTH scalar dfly21_mla_attention_kernel (grid=(Q*heads, 1))
                            // and exp/v2-kernels Tensor-Core attend_dfly21_mma_kernel
                            // (grid=(heads/16, Q), 256 threads, 61.6 KiB dynamic SMEM).
                            const bool grid_ok =
                                (kp.gridDim.x == static_cast<unsigned>(Q * heads) &&
                                 kp.gridDim.y == 1U) ||
                                (kp.gridDim.x >= 1U &&
                                 kp.gridDim.x <= static_cast<unsigned>(heads) &&
                                 kp.gridDim.y == static_cast<unsigned>(Q));
                            if (!grid_ok || kp.gridDim.z != 1U || kp.blockDim.z != 1U ||
                                kp.extra != nullptr || kp.kernelParams == nullptr ||
                                kp.kernelParams[0] == nullptr) {
                                continue;
                            }
                            const void* first_ptr = nullptr;
                            std::memcpy(&first_ptr, kp.kernelParams[0], sizeof(void*));
                            if (first_ptr != exp_q) { continue; }
                            kernels::Dfly21MlaArgs a{};
                            std::memcpy(&a, kp.kernelParams[0], sizeof(a));
                            if (a.K != Q || a.heads != heads || a.kv_lora != kv_lora ||
                                a.qk_rope != qk_rope || a.out != exp_out ||
                                a.causal != p.hp.attn_causal ||
                                a.anchor_pos != block_anchor_pos || a.scale != attn_scale) {
                                continue;
                            }
                            for (std::size_t il = 0; il < p.hp.n_layer; ++il) {
                                if (matched[il]) { continue; }
                                const auto* exp_dk    = layer_draft_k(std::uint32_t(il));
                                const auto* exp_sinks =
                                    p.layers[il].sinks.count > 0 ? p.layers[il].sinks.ptr()
                                                                 : nullptr;
                                if (a.draft_k == exp_dk && a.hist_cache == req.hist_caches[il] &&
                                    a.vis_pos == req.vis_pos[il] &&
                                    a.vis_count == req.vis_count[il] && a.sinks == exp_sinks) {
                                    matched[il]           = true;
                                    entry.mla_nodes[il]   = nodes[ni];
                                    kp.kernelParams       = nullptr;
                                    entry.node_params[il] = kp;
                                    entry.last_args[il]   = a;
                                    ++found_mla;
                                    break;
                                }
                            }
                        }
                    }

                    cudaGraphExec_t ex = nullptr;
                    if (found_mla != p.hp.n_layer) {
                        (void)cudaGraphDestroy(g);
                        (void)cudaGetLastError();
                        entry.mla_nodes.clear();
                        entry.node_params.clear();
                        entry.last_args.clear();
                        entry.disabled = true;
                        std::fprintf(stderr,
                                     "hy4_flash dfly21: graph MLA node match %zu/%u Q=%d; using eager\n",
                                     found_mla, p.hp.n_layer, Q);
                    } else if (const cudaError_t inst_err = cudaGraphInstantiate(&ex, g, 0);
                               inst_err != cudaSuccess) {
                        if (ex != nullptr) { (void)cudaGraphExecDestroy(ex); }
                        (void)cudaGraphDestroy(g);
                        (void)cudaGetLastError();
                        entry.mla_nodes.clear();
                        entry.node_params.clear();
                        entry.last_args.clear();
                        entry.disabled = true;
                        std::fprintf(stderr,
                                     "hy4_flash dfly21: graph instantiate failed Q=%d (%s); using eager\n",
                                     Q, cudaGetErrorString(inst_err));
                    } else {
                        entry.key   = key;
                        entry.graph = g;
                        entry.exec  = ex;
                        (void)cudaGetLastError();
                        std::fprintf(stderr,
                                     "hy4_flash dfly21: captured graph Q=%d (%zu nodes, %zu mla)\n",
                                     Q, num_nodes, found_mla);
                    }
                }
            }
        }
        if (!entry.disabled && entry.exec != nullptr) {
            bool patch_ok = true;
            for (std::size_t il = 0; il < p.hp.n_layer; ++il) {
                auto& la = entry.last_args[il];
                if (la.anchor_pos != block_anchor_pos || la.hist_cache != req.hist_caches[il] ||
                    la.vis_pos != req.vis_pos[il] || la.vis_count != req.vis_count[il]) {
                    la.anchor_pos = block_anchor_pos;
                    la.hist_cache = req.hist_caches[il];
                    la.vis_pos    = req.vis_pos[il];
                    la.vis_count  = req.vis_count[il];
                    void* param_ptrs[1]     = {&la};
                    cudaKernelNodeParams kp = entry.node_params[il];
                    kp.kernelParams         = param_ptrs;
                    kp.extra                = nullptr;
                    const cudaError_t uerr =
                        cudaGraphExecKernelNodeSetParams(entry.exec, entry.mla_nodes[il], &kp);
                    if (uerr != cudaSuccess) {
                        std::fprintf(stderr,
                                     "hy4_flash dfly21: graph MLA node update failed Q=%d il=%zu (%s); using eager\n",
                                     Q, il, cudaGetErrorString(uerr));
                        (void)cudaGetLastError();
                        patch_ok = false;
                        break;
                    }
                }
            }
            if (patch_ok) {
                check_cuda(ninfer::launch_graph(entry.exec, st), "dfly graph launch");
                ran_graph = true;
            } else {
                p.destroy_graph_entry(entry);
                entry.disabled = true;
            }
        }
    }
    if (!ran_graph) { run_body(); }

    SlotOut* const d_slots_out = p.d_slot_out_ptr();
    SlotOut* const h_slots_out = p.h_slot_out_ptr();
    const bool want_conf =
        ((out_conf_dst != nullptr || static_cast<bool>(req.need)) && p.hp.enable_confidence_head);

    auto run_lc_slot = [&](int s, bool copy_slot_d2h) {
        const int col    = s + slot_off;
        const float* h_s = d_out_h_f32 + std::int64_t(col) * H;
        float* logits_s  = d_base_logits + std::int64_t(col) * vocab;
        const float* lc_lo = nullptr;
        if (p.hp.enable_logit_correction) {
            const float* e_prev = d_raw_emb;
            if (s > 0) {
                auto* ep = static_cast<float*>(p.d_e_prev.p);
                if (emb_from_host) {
                    if (req.token_embedding.is_bf16) {
                        kernels::gather_bf16_to_f32(
                            reinterpret_cast<const __nv_bfloat16*>(d_emb_ptr), nullptr, 1, H, H,
                            ep, st);
                    } else {
                        gguf::dequantize_rows(req.token_embedding.ggml, d_emb_ptr,
                                              req.token_embedding.row_bytes, H, nullptr, 1, ep, H,
                                              st);
                    }
                } else if (req.token_embedding.is_bf16) {
                    kernels::gather_bf16_to_f32(
                        static_cast<const __nv_bfloat16*>(gpu_emb_data),
                        &d_slots_out[s - 1].tok, 1, H, H, ep, st);
                } else {
                    gguf::dequantize_rows(req.token_embedding.ggml, gpu_emb_data,
                                          req.token_embedding.row_bytes, H,
                                          &d_slots_out[s - 1].tok, 1, ep, H, st);
                }
                e_prev = ep;
            }
            kernels::dfly21_rmsnorm_concat_f32(h_s, p.lc_hidden_norm.ptr(), e_prev,
                                               p.lc_embed_norm.ptr(), H, eps,
                                               static_cast<float*>(p.d_cat_2d_f32.p), st);
            gguf::quantize_vector_activation_f32(static_cast<const float*>(p.d_cat_2d_f32.p),
                                                 2 * H, 1, nullptr, nullptr, p.d_vec_act.p, st);
            p.project_f32_quantized_pair(p.lc_gate, static_cast<float*>(p.d_lc_gate.p), p.lc_up,
                                         static_cast<float*>(p.d_lc_up.p), p.d_vec_act.p, 1,
                                         gguf::Epilogue::Store, st);
            kernels::swiglu(static_cast<const float*>(p.d_lc_gate.p),
                            static_cast<const float*>(p.d_lc_up.p), 1, int(p.hp.lc_intermediate),
                            static_cast<__nv_bfloat16*>(p.d_lc_mid.p), st);
            p.project_bf16_to_f32(p.lc_down, static_cast<const __nv_bfloat16*>(p.d_lc_mid.p), 1,
                                  static_cast<float*>(p.d_lc_low.p), st);
            kernels::dfly21_scale_f32(static_cast<float*>(p.d_lc_low.p), int(p.hp.lc_rank),
                                      p.lc_slot_scale.ptr() + s, st);
            gguf::quantize_vector_activation_f32(static_cast<const float*>(p.d_lc_low.p),
                                                 int(p.hp.lc_rank), 1, nullptr, nullptr,
                                                 p.d_vec_act.p, st);
            p.project_f32_quantized(p.lc_out, p.d_vec_act.p, 1, logits_s,
                                    gguf::Epilogue::Accumulate, st);
            lc_lo = static_cast<const float*>(p.d_lc_low.p);
        }

        if (use_gumbel) {
            if (want_conf) {
                kernels::dfly21_argmax_f32(logits_s, vocab, static_cast<float*>(p.d_argmax_val.p),
                                           static_cast<std::int32_t*>(p.d_argmax_idx.p),
                                           &d_slots_out[s].top1_tok, st,
                                           &d_slots_out[s].p1, nullptr);
            }
            const Tensor l_view(logits_s, DType::FP32, {vocab, 1});
            Tensor out_view(&d_slots_out[s].tok, DType::I32, {1});
            const Tensor pos_view(p.d_spos_ptr() + s, DType::I32, {1});
            auto scope = p.sample_ws->scope();
            ops::sample(l_view, out_view, vocab, p.d_sampler_ptr(), pos_view,
                        ops::kSamplePurposeDecode, *p.sample_ws, st);
        } else {
            kernels::dfly21_argmax_f32(logits_s, vocab, static_cast<float*>(p.d_argmax_val.p),
                                       static_cast<std::int32_t*>(p.d_argmax_idx.p),
                                       &d_slots_out[s].tok, st,
                                       want_conf ? &d_slots_out[s].p1 : nullptr, nullptr);
        }

        if (want_conf) {
            kernels::dfly21_confidence_head(
                h_s, lc_lo, p.conf_proj.ptr(),
                p.conf_proj_b.count > 0 ? p.conf_proj_b.ptr() : nullptr, H, int(p.hp.lc_rank),
                p.hp.confidence_head_with_lc, &d_slots_out[s].conf, st);
        }

        if (copy_slot_d2h) {
            check_cuda(cudaMemcpyAsync(h_slots_out + s, d_slots_out + s, sizeof(SlotOut),
                                       cudaMemcpyDeviceToHost, st),
                       "dfly slot packed D2H");
        }
    };

    // Fast Path A: Fuse ALL n_draft LC slots + 1 single contiguous D2H into ONE CUDA graph
    // whenever token embeddings are device-resident (!emb_from_host) and NINFER_DFLY_LC_FUSE=1.
    // Eliminates 6x GPU-CPU syncs and 6x serial Engram waits completely!
    if (p.lc_fuse_enabled && !emb_from_host) {
        auto run_all_slots = [&]() {
            for (int s = 0; s < n_draft; ++s) { run_lc_slot(s, /*copy_slot_d2h=*/false); }
            check_cuda(cudaMemcpyAsync(h_slots_out, d_slots_out,
                                       std::size_t(n_draft) * sizeof(SlotOut),
                                       cudaMemcpyDeviceToHost, st),
                       "dfly fused lc D2H");
        };
        bool ran_fused_graph = false;
        if (allow_graph && p.lc_graph_enabled && n_draft >= 1 &&
            n_draft < Dfly21Drafter::Impl::kMaxGraphQ) {
            auto& ag = p.lc_all_graphs[n_draft];
            const Dfly21Drafter::Impl::LcGraphKey akey{
                .s              = n_draft,
                .emb_from_host  = false,
                .emb_is_bf16    = req.token_embedding.is_bf16,
                .emb_ggml       = static_cast<int>(req.token_embedding.ggml),
                .emb_data       = gpu_emb_data,
                .want_conf      = want_conf,
                .streaming_d2h  = true,
                .sampled_gumbel = use_gumbel,
            };
            if (ag.exec != nullptr && !(ag.key == akey)) {
                check_cuda(ninfer::wait_for_stream(st), "dfly lc_all key swap sync");
                p.destroy_lc_graph_entry(ag);
                ag.disabled = false;
            }
            if (!ag.disabled && ag.exec == nullptr) {
                std::size_t free_b = 0, total_b = 0;
                if (p.graph_min_free > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    free_b < p.graph_min_free) {
                    ag.disabled = true;
                }
            }
            if (!ag.disabled && ag.exec == nullptr) {
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ag.disabled = true;
                } else {
                    bool ok = true;
                    try {
                        run_all_slots();
                    } catch (const std::exception& ex) {
                        ok = false;
                        std::fprintf(stderr,
                                     "hy4_flash dfly21: lc_all graph capture failed n=%d (%s)\n",
                                     n_draft, ex.what());
                    }
                    cudaGraph_t g             = nullptr;
                    const cudaError_t end_err = cudaStreamEndCapture(st, &g);
                    cudaGraphExec_t ex        = nullptr;
                    if (!ok || end_err != cudaSuccess || g == nullptr) {
                        if (g != nullptr) { (void)cudaGraphDestroy(g); }
                        (void)cudaGetLastError();
                        ag.disabled = true;
                    } else if (cudaGraphInstantiate(&ex, g, 0) != cudaSuccess) {
                        if (ex != nullptr) { (void)cudaGraphExecDestroy(ex); }
                        (void)cudaGraphDestroy(g);
                        (void)cudaGetLastError();
                        ag.disabled = true;
                    } else {
                        (void)cudaGraphDestroy(g);
                        ag.key   = akey;
                        ag.graph = nullptr;
                        ag.exec  = ex;
                        (void)cudaGetLastError();
                    }
                }
            }
            if (!ag.disabled && ag.exec != nullptr) {
                check_cuda(ninfer::launch_graph(ag.exec, st), "dfly lc_all graph launch");
                ran_fused_graph = true;
            }
        }
        if (!ran_fused_graph) { run_all_slots(); }
        check_cuda(ninfer::wait_for_stream(st), "dfly fused lc wait");
        float* const h_gz = p.h_gumbel_z_ptr();
        if (use_gumbel && want_conf) {
            bool need_gz_sync = false;
            for (int s = 0; s < n_draft; ++s) {
                const int tok  = h_slots_out[s].tok;
                const int top1 = h_slots_out[s].top1_tok;
                if (tok != top1 && tok >= 0 && tok < vocab && top1 >= 0 && top1 < vocab) {
                    const float* logits_s = d_base_logits + std::int64_t(s + slot_off) * vocab;
                    check_cuda(cudaMemcpyAsync(h_gz + 2 * s, logits_s + top1, sizeof(float),
                                               cudaMemcpyDeviceToHost, st),
                               "dfly gumbel z_top1 D2H");
                    check_cuda(cudaMemcpyAsync(h_gz + 2 * s + 1, logits_s + tok, sizeof(float),
                                               cudaMemcpyDeviceToHost, st),
                               "dfly gumbel z_tok D2H");
                    need_gz_sync = true;
                }
            }
            if (need_gz_sync) { check_cuda(ninfer::wait_for_stream(st), "dfly gumbel z wait"); }
        }
        int made = 0;
        for (int s = 0; s < n_draft; ++s) {
            const float c_raw = want_conf ? h_slots_out[s].conf : 1.0F;
            float p1_s        = want_conf ? h_slots_out[s].p1 : -1.0F;
            if (use_gumbel && want_conf && p1_s > 0.0F && std::isfinite(p1_s)) {
                const int tok  = h_slots_out[s].tok;
                const int top1 = h_slots_out[s].top1_tok;
                if (tok != top1 && tok >= 0 && tok < vocab && top1 >= 0 && top1 < vocab) {
                    const float dz = h_gz[2 * s + 1] - h_gz[2 * s];
                    if (std::isfinite(dz)) {
                        p1_s = std::clamp(p1_s * std::exp(std::min(0.0F, dz)), 1e-4F, p1_s);
                    }
                }
            }
            const float c_cal = want_conf ? dfly21_calibrate_joint(c_raw, p1_s) : 1.0F;
            if (conf_history != nullptr && conf_base_idx + s < kDflyRuleMax) {
                conf_history[conf_base_idx + s] = c_cal;
            }
            if (req.need && !req.need(conf_history, conf_base_idx + s)) { break; }
            out_toks_dst[s] = h_slots_out[s].tok;
            if (out_conf_dst != nullptr) { out_conf_dst[s] = c_cal; }
            ++made;
        }
        return made;
    }

    // Path B (host-mmapped embedding OR NINFER_DFLY_LC_FUSE=0):
    // Runs per-slot LC graphs with 1 single 12-byte packed D2H per slot and NEVER fires
    // blocking Engram callbacks (`req.on_row` / `req.on_batch`) inside the GPU loop!
    int made = 0;
    for (int s = 0; s < n_draft; ++s) {
        if (p.hp.enable_logit_correction && s > 0 && emb_from_host) {
            const int prev_tok   = h_slots_out[s - 1].tok;
            const std::size_t rb = static_cast<std::size_t>(req.token_embedding.row_bytes);
            const int tid        = std::max(0, std::min(req.token_embedding.rows - 1, prev_tok));
            auto* dst            = h_base + p.emb_off;
            std::memcpy(dst, req.token_embedding.host_data + std::size_t(tid) * rb, rb);
            check_cuda(cudaMemcpyAsync(p.d_emb_raw_ptr(), dst, rb, cudaMemcpyHostToDevice, st),
                       "dfly e_prev emb H2D");
        }

        const bool need_slot_sync =
            emb_from_host || static_cast<bool>(req.need) || !p.lc_fuse_enabled;
        bool ran_lc_graph = false;
        if (allow_graph && p.lc_graph_enabled && s >= 0 &&
            s < Dfly21Drafter::Impl::kMaxGraphQ) {
            auto& lg = p.lc_graphs[s];
            const Dfly21Drafter::Impl::LcGraphKey lkey{
                .s              = s,
                .emb_from_host  = (s > 0) && emb_from_host,
                .emb_is_bf16    = req.token_embedding.is_bf16,
                .emb_ggml       = static_cast<int>(req.token_embedding.ggml),
                .emb_data       = ((s > 0) && !emb_from_host) ? gpu_emb_data : nullptr,
                .want_conf      = want_conf,
                .streaming_d2h  = need_slot_sync,
                .sampled_gumbel = use_gumbel,
            };
            if (lg.exec != nullptr && !(lg.key == lkey)) {
                check_cuda(ninfer::wait_for_stream(st), "dfly lc graph key swap sync");
                p.destroy_lc_graph_entry(lg);
                lg.disabled = false;
            }
            if (!lg.disabled && lg.exec == nullptr) {
                std::size_t free_b = 0, total_b = 0;
                if (p.graph_min_free > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    free_b < p.graph_min_free) {
                    lg.disabled = true;
                }
            }
            if (!lg.disabled && lg.exec == nullptr) {
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    (void)cudaGetLastError();
                    lg.disabled = true;
                } else {
                    bool ok = true;
                    try {
                        run_lc_slot(s, need_slot_sync);
                    } catch (const std::exception& ex) {
                        ok = false;
                        std::fprintf(stderr,
                                     "hy4_flash dfly21: lc graph capture body failed s=%d (%s)\n",
                                     s, ex.what());
                    }
                    cudaGraph_t g             = nullptr;
                    const cudaError_t end_err = cudaStreamEndCapture(st, &g);
                    cudaGraphExec_t ex        = nullptr;
                    if (!ok || end_err != cudaSuccess || g == nullptr) {
                        if (g != nullptr) { (void)cudaGraphDestroy(g); }
                        (void)cudaGetLastError();
                        lg.disabled = true;
                    } else if (cudaGraphInstantiate(&ex, g, 0) != cudaSuccess) {
                        if (ex != nullptr) { (void)cudaGraphExecDestroy(ex); }
                        (void)cudaGraphDestroy(g);
                        (void)cudaGetLastError();
                        lg.disabled = true;
                    } else {
                        (void)cudaGraphDestroy(g);
                        lg.key   = lkey;
                        lg.graph = nullptr;
                        lg.exec  = ex;
                        (void)cudaGetLastError();
                    }
                }
            }
            if (!lg.disabled && lg.exec != nullptr) {
                check_cuda(ninfer::launch_graph(lg.exec, st), "dfly lc graph launch");
                ran_lc_graph = true;
            }
        }
        if (!ran_lc_graph) { run_lc_slot(s, need_slot_sync); }

        if (need_slot_sync) {
            check_cuda(ninfer::wait_for_stream(st), "dfly slot wait");
            const float c_raw = want_conf ? h_slots_out[s].conf : 1.0F;
            float p1_s        = want_conf ? h_slots_out[s].p1 : -1.0F;
            if (use_gumbel && want_conf && p1_s > 0.0F && std::isfinite(p1_s)) {
                const int tok  = h_slots_out[s].tok;
                const int top1 = h_slots_out[s].top1_tok;
                if (tok != top1 && tok >= 0 && tok < vocab && top1 >= 0 && top1 < vocab) {
                    float* const h_gz     = p.h_gumbel_z_ptr();
                    const float* logits_s = d_base_logits + std::int64_t(s + slot_off) * vocab;
                    check_cuda(cudaMemcpyAsync(h_gz, logits_s + top1, sizeof(float),
                                               cudaMemcpyDeviceToHost, st),
                               "dfly gumbel z_top1 D2H");
                    check_cuda(cudaMemcpyAsync(h_gz + 1, logits_s + tok, sizeof(float),
                                               cudaMemcpyDeviceToHost, st),
                               "dfly gumbel z_tok D2H");
                    check_cuda(ninfer::wait_for_stream(st), "dfly gumbel z wait");
                    const float dz = h_gz[1] - h_gz[0];
                    if (std::isfinite(dz)) {
                        p1_s = std::clamp(p1_s * std::exp(std::min(0.0F, dz)), 1e-4F, p1_s);
                    }
                }
            }
            const float c_cal = want_conf ? dfly21_calibrate_joint(c_raw, p1_s) : 1.0F;
            if (conf_history != nullptr && conf_base_idx + s < kDflyRuleMax) {
                conf_history[conf_base_idx + s] = c_cal;
            }
            if (req.need && !req.need(conf_history, conf_base_idx + s)) { break; }
            out_toks_dst[s] = h_slots_out[s].tok;
            if (out_conf_dst != nullptr) { out_conf_dst[s] = c_cal; }
            ++made;
        }
    }

    if (!emb_from_host && !static_cast<bool>(req.need) && p.lc_fuse_enabled) {
        check_cuda(cudaMemcpyAsync(h_slots_out, d_slots_out,
                                   std::size_t(n_draft) * sizeof(SlotOut),
                                   cudaMemcpyDeviceToHost, st),
                   "dfly batch D2H");
        check_cuda(ninfer::wait_for_stream(st), "dfly wait");
        for (int s = 0; s < n_draft; ++s) {
            const float c_raw = want_conf ? h_slots_out[s].conf : 1.0F;
            const float p1_s  = want_conf ? h_slots_out[s].p1 : -1.0F;
            const float c_cal = want_conf ? dfly21_calibrate_joint(c_raw, p1_s) : 1.0F;
            out_toks_dst[s]   = h_slots_out[s].tok;
            if (out_conf_dst != nullptr) { out_conf_dst[s] = c_cal; }
        }
        made = n_draft;
    }
    return made;
}

std::int32_t Dfly21Drafter::draft(const Dfly21DraftRequest& req) {
    auto& p = *impl_;
    if (!req.out_tokens || req.max_draft <= 0 || req.anchor_pos < 1 || !req.d_h_prev) {
        return 0;
    }
    if (req.hist_caches.size() != p.hp.n_layer || req.vis_pos.size() != p.hp.n_layer ||
        req.vis_count.size() != p.hp.n_layer) {
        return 0;
    }
    // Ensure any unconsumed speculative L41 draft finishes before touching drafter buffers.
    p.drain_speculative(req.stream);
    p.spec_valid = false;

    const int n_draft1    = std::min<int>(req.max_draft, int(p.max_draft));
    const bool want_chain = kHasDraftKOffset && (req.chain_second_block || p.chain_default) &&
                            req.max_draft > n_draft1 && p.hp.enable_confidence_head;
    const float c_min_p   = req.chain_second_block ? req.chain_min_conf : p.chain_default_min_p;
    const float c_min_cum = req.chain_second_block ? req.chain_min_cum : p.chain_default_min_cum;
    float conf_hist[kDflyRuleMax]{};
    const int made1 = p.run_single_block(
        req, req.anchor_token, req.anchor_pos, req.d_h_prev, n_draft1, req.sample_length,
        /*draft_k_offset=*/0, /*store_chain_k=*/want_chain, req.out_tokens, req.out_conf,
        conf_hist, 0, /*allow_graph=*/true, /*gpu_anchor_in_bhat=*/false);

    int total_made = made1;
    // Opt-in Chained 2-Block DFly2.1 (K=7 -> up to 14): when Block 1 fills all 7 slots with high
    // confidence, run Block 2 at anchor_pos + 7 using d_6, Block 1's output_norm hidden state,
    // and Block 1's saved 5-layer draft_k (via Dfly21MlaArgs::draft_k_offset when available).
    if (want_chain && made1 == n_draft1) {
        float min_p = 1.0F;
        float cum_p = 1.0F;
        for (int s = 0; s < made1; ++s) {
            min_p = std::min(min_p, conf_hist[s]);
            cum_p *= conf_hist[s];
        }
        if (min_p >= c_min_p && cum_p >= c_min_cum) {
            const int n_draft2 = std::min<int>(req.max_draft - made1, int(p.max_draft));
            const int slot_off = p.hp.sample_from_anchor ? 0 : 1;
            const int H        = int(p.hp.n_embd);
            // Block 1's normalized output hidden state of its last draft token d_{made1-1}:
            const float* h_block1_last =
                static_cast<const float*>(p.d_out_h_f32.p) +
                std::int64_t(made1 - 1 + slot_off) * H;
            // draft_k_offset = made1 overwrites any trailing MASK slot when !sample_from_anchor
            // and preserves exact mla_args.anchor_pos == (req.anchor_pos + made1) - made1.
            const int made2 = p.run_single_block(
                req, req.out_tokens[made1 - 1], req.anchor_pos + made1, h_block1_last,
                n_draft2, req.sample_length + made1, /*draft_k_offset=*/made1,
                /*store_chain_k=*/false, req.out_tokens + made1,
                req.out_conf != nullptr ? (req.out_conf + made1) : nullptr, conf_hist, made1,
                /*allow_graph=*/false, /*gpu_anchor_in_bhat=*/false);
            total_made += made2;
        }
    }

    // Fire batched Engram callback ONCE after all GPU LC work finishes (zero inter-slot stalls!).
    if (total_made > 0) {
        if (req.on_batch) {
            req.on_batch(std::span<const std::int32_t>(req.out_tokens, std::size_t(total_made)));
        } else if (req.on_row) {
            for (int j = 0; j < total_made; ++j) { req.on_row(j + 1, req.out_tokens[j]); }
        }
    }
    return total_made;
}

void Dfly21Drafter::launch_speculative_async(const Dfly21DraftRequest& req,
                                             cudaStream_t spec_stream,
                                             cudaEvent_t ready_event) {
    auto& p = *impl_;
    if (spec_stream == nullptr || req.d_h_prev == nullptr || req.max_draft <= 0 ||
        req.anchor_pos < 1 || req.hist_caches.size() != p.hp.n_layer ||
        req.vis_pos.size() != p.hp.n_layer || req.vis_count.size() != p.hp.n_layer) {
        return;
    }
    p.drain_speculative(spec_stream);
    p.spec_valid = false;
    if (p.spec_done == nullptr) {
        check_cuda(cudaEventCreateWithFlags(&p.spec_done, cudaEventDisableTiming), "dfly spec_done");
    }
    if (p.spec_bhat_ready == nullptr) {
        check_cuda(cudaEventCreateWithFlags(&p.spec_bhat_ready, cudaEventDisableTiming),
                   "dfly spec_bhat_ready");
    }
    const int H     = int(p.hp.n_embd);
    const int vocab = int(p.hp.vocab_size);
    (void)p.ensure_mmap_zero_copy(req.token_embedding);
    if (p.quant_kvb && p.d_kvb_scratch.p == nullptr) {
        p.d_kvb_scratch = p.alloc(p.kvb_scratch_need);
    }
    if (p.d_spec_h_bf16.p == nullptr) {
        p.d_spec_h_bf16 = p.alloc(std::size_t(H) * sizeof(__nv_bfloat16));
        p.d_spec_bhat   = p.alloc(256);
        p.h_spec_bhat   = std::make_unique<PinnedHostBuffer>(256);
    }

    if (ready_event != nullptr) {
        check_cuda(cudaStreamWaitEvent(spec_stream, ready_event, 0), "dfly spec wait ready");
    }

    const bool need_bhat = (req.anchor_token < 0);
    if (need_bhat) {
        // Predict next-round anchor b_hat = argmax(output_head @ bf16(d_l41_h_hat)) on spec_stream.
        kernels::f32_to_bf16(req.d_h_prev, static_cast<__nv_bfloat16*>(p.d_spec_h_bf16.p), H,
                             spec_stream);
        p.project_target_f32(req.output_head,
                             static_cast<const __nv_bfloat16*>(p.d_spec_h_bf16.p), 1,
                             static_cast<float*>(p.d_base_logits.p), spec_stream);
        kernels::dfly21_argmax_f32(static_cast<const float*>(p.d_base_logits.p), vocab,
                                   static_cast<float*>(p.d_argmax_val.p),
                                   static_cast<std::int32_t*>(p.d_argmax_idx.p),
                                   static_cast<std::int32_t*>(p.d_spec_bhat.p), spec_stream,
                                   nullptr, nullptr);
        check_cuda(cudaMemcpyAsync(p.h_spec_bhat->data(), p.d_spec_bhat.p, sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, spec_stream),
                   "dfly spec bhat D2H");
        check_cuda(cudaEventRecord(p.spec_bhat_ready, spec_stream), "dfly spec bhat ready");
    } else {
        *static_cast<std::int32_t*>(p.h_spec_bhat->data()) = req.anchor_token;
    }

    // Spawn lightweight worker lazily so speculative L41 drafting works for BOTH GPU-resident and
    // host-mmapped embeddings without blocking verify() on the main engine thread.
    if (!p.spec_worker.joinable()) {
        p.spec_stop   = false;
        p.spec_worker = std::thread([&p] {
            (void)cudaSetDevice(p.device_id);
            for (;;) {
                Dfly21Drafter::Impl::SpecJob job;
                {
                    std::unique_lock<std::mutex> lk(p.spec_mu);
                    p.spec_cv.wait(lk, [&] { return p.spec_stop || p.spec_job_pending; });
                    if (p.spec_stop) { return; }
                    job = std::move(p.spec_job);
                }
                try {
                    std::int32_t anchor_tok = job.req.anchor_token;
                    if (job.need_bhat_read) {
                        check_cuda(cudaEventSynchronize(p.spec_bhat_ready), "dfly spec bhat wait");
                        anchor_tok = *static_cast<const std::int32_t*>(p.h_spec_bhat->data());
                    }
                    const int nd = std::min<int>(job.req.max_draft, int(p.max_draft));
                    job.req.stream             = job.spec_stream;
                    job.req.hist_caches        = job.hist_caches;
                    job.req.vis_pos            = job.vis_pos;
                    job.req.vis_count          = job.vis_count;
                    job.req.sampler            = job.has_sampler ? &job.sampler_copy : nullptr;
                    job.req.need               = {};
                    job.req.on_row             = {};
                    job.req.on_batch           = {};
                    // Keep speculative side stream completely isolated from Executor::d_dequant.
                    job.req.shared_kvb_scratch = nullptr;
                    job.req.shared_kvb_bytes   = 0;
                    job.req.deq_stream         = nullptr;
                    float conf_buf[kDflyRuleMax]{};
                    const int made = p.run_single_block(
                        job.req, anchor_tok, job.req.anchor_pos, job.req.d_h_prev, nd,
                        job.req.sample_length, /*draft_k_offset=*/0, /*store_chain_k=*/false,
                        p.spec_tokens.data(), p.spec_conf.data(), conf_buf, 0,
                        /*allow_graph=*/false, /*gpu_anchor_in_bhat=*/false);
                    check_cuda(cudaEventRecord(p.spec_done, job.spec_stream), "dfly spec done");
                    p.spec_anchor_pos  = job.req.anchor_pos;
                    p.spec_anchor_tok  = anchor_tok;
                    p.spec_used_gumbel = job.has_sampler &&
                                         job.sampler_copy.draw == ops::kSampleDrawGumbel &&
                                         job.sampler_copy.temperature > 0.0F;
                    p.spec_made        = made;
                    p.spec_valid       = (made > 0);
                } catch (...) {
                    if (job.spec_stream != nullptr && p.spec_done != nullptr) {
                        (void)cudaEventRecord(p.spec_done, job.spec_stream);
                    }
                    p.spec_valid = false;
                }
                {
                    std::lock_guard<std::mutex> lk(p.spec_mu);
                    p.spec_job_pending = false;
                }
                p.spec_cv.notify_all();
            }
        });
    }

    {
        std::lock_guard<std::mutex> lk(p.spec_mu);
        p.spec_job.req = req;
        p.spec_job.hist_caches.assign(req.hist_caches.begin(), req.hist_caches.end());
        p.spec_job.vis_pos.assign(req.vis_pos.begin(), req.vis_pos.end());
        p.spec_job.vis_count.assign(req.vis_count.begin(), req.vis_count.end());
        p.spec_job.has_sampler = (req.sampler != nullptr);
        if (req.sampler != nullptr) { p.spec_job.sampler_copy = *req.sampler; }
        p.spec_job.spec_stream    = spec_stream;
        p.spec_job.need_bhat_read = need_bhat;
        p.spec_job_pending        = true;
        p.spec_inflight           = true;
    }
    p.spec_cv.notify_one();
}

std::int32_t Dfly21Drafter::try_consume_speculative(
    std::int32_t anchor_pos, std::int32_t anchor_token, std::int32_t max_draft,
    std::int32_t* out_tokens, float* out_conf, const std::function<bool(const float*, int)>& need,
    cudaStream_t main_stream) {
    auto& p = *impl_;
    if (!p.spec_inflight && !p.spec_valid) { return 0; }
    p.drain_speculative(main_stream);
    if (!p.spec_valid || p.spec_anchor_pos != anchor_pos || p.spec_anchor_tok != anchor_token ||
        out_tokens == nullptr || max_draft <= 0) {
        p.spec_valid = false;
        return 0;
    }
    const int n = std::min<int>({p.spec_made, max_draft, int(p.spec_tokens.size())});
    int kept    = 0;
    for (int s = 0; s < n; ++s) {
        if (need && !need(p.spec_conf.data(), s)) { break; }
        out_tokens[s] = p.spec_tokens[std::size_t(s)];
        if (out_conf != nullptr) { out_conf[s] = p.spec_conf[std::size_t(s)]; }
        ++kept;
    }
    p.spec_valid = false;
    return kept;
}

} // namespace ninfer::models::hy4_flash
