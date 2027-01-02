#include "models/infix_v1/executor.h"

#include "models/infix_v1/kernels.h"
#include "models/hy4_flash/kernels.h"
#include "core/host_copy.h"
#include "core/vmm.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::infix_v1 {
namespace {

void cuda_check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("InfiX: ") + what + ": " + cudaGetErrorString(error));
    }
}

std::size_t round_up(std::size_t value, std::size_t to) {
    return (value + to - 1) / to * to;
}

std::size_t align256(std::size_t value) { return round_up(value, 256); }

} // namespace

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : model_(model), device_(device), options_(options), stream_(device.stream) {
    const TextConfig& c = model.config();
    if (options_.max_context == 0 || options_.prefill_chunk == 0 || options_.sequences == 0 ||
        options_.max_logit_rows == 0) {
        throw std::invalid_argument("InfiX executor: invalid options");
    }
    if (c.top_k_experts > 32) { throw std::invalid_argument("InfiX executor: top_k > 32"); }
    if (verify_tokens() > 7 || verify_tokens() >= options_.prefill_chunk ||
        verify_tokens() >= options_.max_logit_rows || (verify_tokens() && options_.sequences != 1)) {
        throw std::invalid_argument("InfiX verification needs one slot and the full block");
    }
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS) {
        cublas_ = handle;
    }
    positions_.assign(options_.sequences, 0);
    max_rows_ = int(std::max(options_.prefill_chunk, options_.sequences));
    cache_.resize(c.num_hidden_layers);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        LayerCache& lc = cache_[i];
        lc.kv_heads    = int(c.layer_kv_heads(i));
        lc.qk_dim      = int(c.layer_qk_dim(i));
        lc.v_dim       = int(c.layer_v_dim(i));
        // Preserve the last window throughout a prompt append and speculative rollback.
        if (!c.sliding(i)) {
            lc.slots  = int(options_.max_context + 1);
            lc.ring   = 0;
            lc.window = c.sliding(i) ? int(c.sliding_window) : 0;
        } else {
            lc.ring   = int(round_up(std::size_t(c.sliding_window) + options_.prefill_chunk + 8, 64));
            lc.slots  = lc.ring;
            lc.window = int(c.sliding_window);
        }
        lc.k_head_stride = std::int64_t(lc.slots) * lc.qk_dim;
        lc.k_seq_stride  = lc.k_head_stride * lc.kv_heads;
        lc.v_head_stride = std::int64_t(lc.slots) * lc.v_dim;
        lc.v_seq_stride  = lc.v_head_stride * lc.kv_heads;
        const std::size_t kb = std::size_t(lc.k_seq_stride) * options_.sequences * 2;
        const std::size_t vb = std::size_t(lc.v_seq_stride) * options_.sequences * 2;
        lc.k = DeviceBuffer(kb);
        lc.v = DeviceBuffer(vb);
        lc.k.fill(0);
        lc.v.fill(0);
        kv_bytes_ += kb + vb;
        if (lc.ring && options_.checkpoints) {
            lc.saved_k = DeviceBuffer(kb);
            lc.saved_v = DeviceBuffer(vb);
            kv_bytes_ += kb + vb;
        }
    }
    const std::size_t logit_bytes =
        std::size_t(options_.max_logit_rows) * c.vocab_size * sizeof(__nv_bfloat16);
    logits_ = DeviceBuffer(logit_bytes);
    // Workspace: worst-case per-chunk activations. Computed from the largest layer geometry.
    const std::size_t t = options_.prefill_chunk;
    const std::size_t h = c.hidden_size;
    std::size_t max_q = 0, max_k = 0, max_v = 0, max_attn = 0;
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        max_q    = std::max<std::size_t>(max_q, std::size_t(c.layer_heads(i)) * c.layer_qk_dim(i));
        max_k    = std::max<std::size_t>(max_k, std::size_t(c.layer_kv_heads(i)) * c.layer_qk_dim(i));
        max_v    = std::max<std::size_t>(max_v, std::size_t(c.layer_kv_heads(i)) * c.layer_v_dim(i));
        max_attn = std::max<std::size_t>(max_attn, std::size_t(c.layer_heads(i)) * c.layer_v_dim(i));
    }
    const std::size_t max_width = std::max<std::size_t>(c.intermediate_size,
                                                        c.shared_intermediate_size);
    const std::size_t pairs = t * c.top_k_experts;
    std::size_t need = 0;
    need += align256(t * h * 2);            // h
    need += align256(t * h * 2);            // x
    need += align256(t * max_q * 2);        // q
    need += align256(t * max_k * 2);        // k
    need += align256(t * max_v * 2);        // v
    need += align256(t * max_attn * 2);     // attention output
    need += align256(t * h * 2);            // projection output
    need += align256(t * max_width * 2);    // gate
    need += align256(t * max_width * 2);    // up
    need += align256(t * max_width * 2);    // middle
    // FP32 expert scratch lives in the elastic product plane below.
    need += align256(t * h * 2);            // moe BF16
    need += align256(t * h * 2);            // shared/temp
    need += std::size_t(8) << 20;           // headroom
    workspace_bytes_ = need;
    workspace_       = std::make_unique<WorkspaceArena>(workspace_bytes_);
    d_tokens_        = DeviceBuffer(std::size_t(t) * 4);
    d_positions_     = DeviceBuffer(std::size_t(t) * 4);
    d_sequences_     = DeviceBuffer(std::size_t(t) * 4);
    counts_          = DeviceBuffer(std::size_t(c.num_experts) * 4);
    starts_          = DeviceBuffer(std::size_t(c.num_experts) * 4);
    sorted_pairs_    = DeviceBuffer(pairs * 4);
    ids_             = DeviceBuffer(pairs * 4);
    weights_f_       = DeviceBuffer(pairs * 4);
    // Adapt Inkling's workspace loan to the fixed-sum pair products. Keep the graph
    // address and its first eight rows resident; return the wide tail after prefill.
    const auto product_bytes = (c.moe_intermediate_size + h) * c.top_k_experts * 4;
    const int gpu = device_.rank(0).device;
    if (t > 8 && model.expert_residency() != ExpertResidency::Device &&
        c.num_experts > 32 && c.top_k_experts * 8 < c.num_experts / 2 && vmm::supported(gpu)) {
        elastic_products_ = GrowableRegion(t * product_bytes, {.device = gpu});
        if (!elastic_products_.map(0, 8 * product_bytes)) {
            throw DeviceMemoryExhausted("InfiX: cannot back decode products");
        }
        decode_bytes_ = elastic_products_.mapped_bytes();
    } else {
        products_ = DeviceBuffer(t * product_bytes);
    }
    probabilities_   = DeviceBuffer(t * c.num_experts * 4);
    subset_counts_   = DeviceBuffer((c.num_experts + 1) * 4);
    if (options_.draft_tokens) { load_drafter(); }
    resident_tables_.resize(c.num_hidden_layers);
    if (model.expert_residency() == ExpertResidency::Device) {
        for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
            if (!c.moe(i)) { continue; }
            const std::uint64_t e = c.num_experts;
            const std::uint64_t w = c.moe_intermediate_size;
            const std::int64_t rb_gu   = std::int64_t(h) / 32 * 17;
            const std::int64_t rb_down = std::int64_t(w) / 32 * 17;
            const auto& lw   = model.weights().layers[i];
            const auto* gate_base = static_cast<const std::byte*>(lw.gate_up.qdata);
            const auto* down_base = static_cast<const std::byte*>(lw.down.qdata);
            if (gate_base == nullptr || down_base == nullptr) {
                throw std::runtime_error("InfiX: resident expert bank lacks a device pointer");
            }
            std::vector<const void*> table(std::size_t(4 * e));
            for (std::uint64_t x = 0; x < e; ++x) {
                const std::byte* gate = gate_base + std::int64_t(x * 2 * w) * rb_gu;
                table[std::size_t(x)]          = gate;
                table[std::size_t(e + x)]      = gate + std::int64_t(w) * rb_gu;
                table[std::size_t(2 * e + x)]  = gate;
                table[std::size_t(3 * e + x)]  = down_base + std::int64_t(x * h) * rb_down;
            }
            resident_tables_[i] = DeviceBuffer(table.size() * sizeof(void*));
            resident_tables_[i].copy_from_host(table.data(), table.size() * sizeof(void*));
        }
    } else {
        std::vector<ExpertDeliveryLayer> layers;
        for (const auto& bank : model.expert_banks()) { layers.push_back(bank.delivery); }
        ExpertDeliveryOptions options;
        options.pair_capacity    = std::uint32_t(std::size_t(options_.prefill_chunk) *
                                                 c.top_k_experts);
        options.top_k            = c.top_k_experts;
        options.cache_bytes      = options_.expert_cache_bytes;
        options.keep_free_bytes  = options_.expert_keep_free_bytes;
        options.device_waits     = options_.cuda_graphs;
        options.elastic          = bool(elastic_products_);
        options.copy_kernel      = false; // Linux copy engine and persistent O_DIRECT worker
        if (c.num_experts > 32 && c.top_k_experts * 8 < c.num_experts / 2) {
            options.bank_slots = 32;
            options.decode_scratch_bank = true;
        }
        options.disk             = options_.expert_disk;
        delivery_ = std::make_unique<ExpertDelivery>(device_.rank(0), model.expert_files(),
                                                     std::move(layers), options);
        delivery_->prime(options_.expert_profile ? &*options_.expert_profile : nullptr);
        startup_stats_ = delivery_->stats();
        for (auto& event : bank_done_) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
    }
}

Executor::~Executor() {
    if (delivery_) {
        try { delivery_->drain(); } catch (...) {}
    }
    graphs_.clear();
    spine_.reset();
    delivery_.reset();
    for (auto event : bank_done_) { if (event) { cudaEventDestroy(event); } }
    if (cublas_ != nullptr) { cublasDestroy(static_cast<cublasHandle_t>(cublas_)); }
    if (workspace_) { workspace_.reset(); }
}

void* Executor::alloc(std::size_t bytes) { return workspace_->alloc_bytes(bytes).data; }

const ExecutorOptions& Executor::options() const noexcept { return options_; }

ExecutorMemory Executor::memory() const noexcept {
    ExecutorMemory out;
    out.kv_bytes        = kv_bytes_;
    out.kv_backed_bytes = kv_bytes_;
    if (spine_) {
        out.drafter_bytes = spine_->device_bytes() + draft_embedding_.bytes;
        for (const auto& weight : draft_weights_) { out.drafter_bytes += weight.bytes; }
    }
    out.workspace_bytes = workspace_bytes_ + logits_.bytes + counts_.bytes + starts_.bytes +
                          sorted_pairs_.bytes + ids_.bytes + weights_f_.bytes + products_.bytes +
                          decode_bytes_ + d_tokens_.bytes + d_positions_.bytes +
                          d_sequences_.bytes + probabilities_.bytes + subset_counts_.bytes;
    out.logits_bytes    = logits_.bytes;
    out.weights_bytes   = model_.storage_stats().device_bytes(0);
    out.experts         = delivery_ ? delivery_->memory() : ExpertDeliveryMemory{};
    return out;
}

void Executor::reset(std::uint32_t sequence, bool) {
    if (sequence >= options_.sequences) { throw std::out_of_range("InfixX sequence"); }
    positions_[sequence] = 0;
    verifying_ = 0;
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return positions_.at(sequence);
}

void Executor::synchronize() const { cuda_check(cudaStreamSynchronize(stream_), "sync"); }

void Executor::check_experts() const {
    if (delivery_) { delivery_->check(); }
}

ExpertDeliveryStats Executor::expert_stats() const {
    if (!delivery_) { return {}; }
    return delivery_->stats() - startup_stats_;
}

ExpertDeliveryMemory Executor::expert_memory() const noexcept {
    return delivery_ ? delivery_->memory() : ExpertDeliveryMemory{};
}

std::string Executor::expert_description() const {
    if (!delivery_) { return "routed experts resident on the GPU"; }
    return "routed experts delivered through ExpertDelivery (" +
           (model_.expert_residency() == ExpertResidency::Disk ? std::string("disk files")
                                                               : std::string("pinned host memory and files")) +
           ")"; 
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows) {
    if (sequence >= options_.sequences) { throw std::out_of_range("InfiX sequence"); }
    if (tokens.empty()) { throw std::invalid_argument("InfiX forward: empty tokens"); }
    if (tokens.size() > options_.max_context - positions_[sequence]) {
        throw std::out_of_range("InfiX forward exceeds the sequence capacity");
    }
    if (logit_rows > options_.max_logit_rows) {
        throw std::invalid_argument("InfiX forward: more logit rows than allocated");
    }
    std::size_t at = 0;
    logit_rows_    = 0;
    while (at < tokens.size()) {
        const std::size_t n = std::min<std::size_t>(options_.prefill_chunk, tokens.size() - at);
        const bool last     = at + n == tokens.size();
        const std::uint32_t want = last ? logit_rows : 0;
        if (want > n) {
            throw std::invalid_argument("InfiX forward: logit_rows exceeds the last chunk");
        }
        process_chunk(sequence, tokens.subspan(at, n), positions_[sequence], want);
        if (spine_) { spine_->commit(0, positions_[sequence], 0, std::uint32_t(n), stream_); }
        positions_[sequence] += std::uint32_t(n);
        at += n;
    }
}

void Executor::process_chunk(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos, std::uint32_t logit_rows) {
    const TextConfig& c = model_.config();
    const int t           = int(tokens.size());
    const std::int64_t h  = c.hidden_size;
    const int hidden      = int(h);
    const int experts     = int(c.num_experts);
    const int top_k       = int(c.top_k_experts);
    const int pairs       = t * top_k;
    const int moe_width   = int(c.moe_intermediate_size);
    const int shared_width = int(c.shared_intermediate_size);
    const int dense_width = int(c.intermediate_size);
    const float eps       = c.rms_norm_eps;
    // Stage tokens, positions and sequences.
    std::vector<std::int32_t> h_pos(t), h_seq(t, std::int32_t(sequence));
    for (int i = 0; i < t; ++i) {
        if (std::uint32_t(tokens[std::size_t(i)]) >= c.vocab_size) {
            throw std::out_of_range("InfiX token id outside the vocabulary");
        }
        h_pos[i]    = std::int32_t(start_pos) + i;
    }
    // The engine stream is nonblocking. Order these uploads with the previous chunk's
    // consumers and the next layer's reads on that same stream.
    cuda_check(cudaMemcpyAsync(d_tokens_.p, tokens.data(), tokens.size_bytes(),
                               cudaMemcpyHostToDevice, stream_), "tokens copy");
    cuda_check(cudaMemcpyAsync(d_positions_.p, h_pos.data(), tokens.size_bytes(),
                               cudaMemcpyHostToDevice, stream_), "positions copy");
    cuda_check(cudaMemcpyAsync(d_sequences_.p, h_seq.data(), tokens.size_bytes(),
                               cudaMemcpyHostToDevice, stream_), "sequences copy");
    workspace_->reset();
    auto* hbuf     = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * h * 2));
    auto* x        = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * h * 2));
    std::size_t max_q = 0, max_k = 0, max_v = 0, max_attn = 0;
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        max_q    = std::max<std::size_t>(max_q, std::size_t(c.layer_heads(i)) * c.layer_qk_dim(i));
        max_k    = std::max<std::size_t>(max_k, std::size_t(c.layer_kv_heads(i)) * c.layer_qk_dim(i));
        max_v    = std::max<std::size_t>(max_v, std::size_t(c.layer_kv_heads(i)) * c.layer_v_dim(i));
        max_attn = std::max<std::size_t>(max_attn, std::size_t(c.layer_heads(i)) * c.layer_v_dim(i));
    }
    auto* qbuf     = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_q * 2));
    auto* kbuf     = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_k * 2));
    auto* vbuf     = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_v * 2));
    auto* attn_out = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_attn * 2));
    auto* proj_out = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * h * 2));
    const std::size_t max_width = std::max<std::size_t>(dense_width, shared_width);
    auto* gate     = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_width * 2));
    auto* up       = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_width * 2));
    auto* middle   = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * max_width * 2));
    auto* moe_bf16 = static_cast<__nv_bfloat16*>(alloc(std::size_t(t) * h * 2));
    auto* expert_middle = static_cast<float*>(elastic_products_ ? elastic_products_.data()
                                                               : products_.p);
    auto* expert_out = expert_middle + std::size_t(pairs) * moe_width;
    auto* ids           = static_cast<std::int32_t*>(ids_.p);
    auto* route_w       = static_cast<float*>(weights_f_.p);
    auto* counts        = static_cast<std::int32_t*>(counts_.p);
    auto* starts        = static_cast<std::int32_t*>(starts_.p);
    auto* sorted        = static_cast<std::int32_t*>(sorted_pairs_.p);
    const auto* d_tok   = static_cast<const std::int32_t*>(d_tokens_.p);
    const auto* d_pos   = static_cast<const std::int32_t*>(d_positions_.p);
    const auto* d_seq   = static_cast<const std::int32_t*>(d_sequences_.p);
    const std::int64_t row_bytes_gu   = std::int64_t(hidden) / 32 * 17;
    const std::int64_t row_bytes_down = std::int64_t(moe_width) / 32 * 17;
    const std::uint64_t table_stride  = std::uint64_t(experts);
    if (const void* host_embedding = model_.host_embedding_table()) {
        std::vector<__nv_bfloat16> host_h(std::size_t(t) * std::size_t(h));
        const auto* table = static_cast<const __nv_bfloat16*>(host_embedding);
        for (int i = 0; i < t; ++i) {
            const std::int32_t id = tokens[std::size_t(i)];
            std::memcpy(host_h.data() + std::size_t(i) * h,
                        table + std::size_t(id) * h, std::size_t(h) * 2);
        }
        cuda_check(cudaMemcpyAsync(hbuf, host_h.data(), host_h.size() * 2,
                                   cudaMemcpyHostToDevice, stream_), "embedding copy");
        synchronize(); // host_h is local to this chunk
    } else {
        synchronize();
        kernels::embed(static_cast<const __nv_bfloat16*>(model_.weights().token_embedding.qdata),
                       d_tok, t, hidden, hbuf, stream_);
    }
    const bool sweep = delivery_ && delivery_->mini_bank_slots() && t > 8;
    const auto body = [&] {
    const auto W = [&](const Weight& w) {
        return static_cast<const __nv_bfloat16*>(w.qdata);
    };
    for (std::uint32_t li = 0; li < c.num_hidden_layers; ++li) {
        if (spine_) {
            const int tap = spine_->tap_of(li);
            if (tap >= 0) {
                spine_->store_tap(tap, Tensor(hbuf, DType::BF16, {hidden, t}), 0, stream_);
            }
        }
        const LayerWeights& lw = model_.weights().layers[li];
        LayerCache& lc         = cache_[li];
        const int heads        = int(c.layer_heads(li));
        const int kv_heads     = int(c.layer_kv_heads(li));
        const int qk_dim       = int(c.layer_qk_dim(li));
        const int v_dim        = int(c.layer_v_dim(li));
        const int rotary_dim   = int(c.layer_rotary_dim(li));
        if (delivery_ && !sweep && c.moe(li) && delivery_->lookahead_enabled()) {
            // HY4's post-residual lookahead. These scores are hints for the delivery
            // worker only; reroute from the actual post-attention state below.
            kernels::rmsnorm_bf16(hbuf, model_.vector(lw.ffn_norm), hidden, t, eps, x, stream_);
            kernels::router_topk(x, model_.vector(lw.router), model_.vector(lw.router_bias),
                                 t, hidden, experts, top_k, c.routed_scaling_factor, ids, route_w,
                                 static_cast<float*>(probabilities_.p), stream_);
            hy4_flash::kernels::publish_expert_lookahead(
                ids, t, top_k, lw.delivery_layer, kLookaheadPostL1,
                delivery_->lookahead_seq_device(), delivery_->lookahead_ring_device(),
                stream_, route_w);
        }
        kernels::rmsnorm_bf16(hbuf, model_.vector(lw.input_norm), hidden, t, eps, x, stream_);
        kernels::linear_bf16(x, W(lw.attention.query), qbuf, t, heads * qk_dim, hidden, cublas_,
                             stream_);
        kernels::linear_bf16(x, W(lw.attention.key), kbuf, t, kv_heads * qk_dim, hidden, cublas_,
                             stream_);
        kernels::linear_bf16(x, W(lw.attention.value), vbuf, t, kv_heads * v_dim, hidden, cublas_,
                             stream_);
        kernels::QkvPostArgs qa;
        qa.q_in          = qbuf;
        qa.k_in          = kbuf;
        qa.v_in          = vbuf;
        qa.q_norm        = model_.vector(lw.attention.query_norm);
        qa.k_norm        = model_.vector(lw.attention.key_norm);
        qa.q_out         = qbuf;
        qa.k_cache       = static_cast<__nv_bfloat16*>(lc.k.p);
        qa.v_cache       = static_cast<__nv_bfloat16*>(lc.v.p);
        qa.sequences     = d_seq;
        qa.positions     = d_pos;
        qa.tokens        = t;
        qa.query_heads   = heads;
        qa.kv_heads      = kv_heads;
        qa.qk_dim        = qk_dim;
        qa.v_dim         = v_dim;
        qa.rotary_dim    = rotary_dim;
        qa.rope_theta    = c.layer_rope_theta(li);
        qa.eps           = eps;
        qa.k_head_stride = lc.k_head_stride;
        qa.k_seq_stride  = lc.k_seq_stride;
        qa.v_head_stride = lc.v_head_stride;
        qa.v_seq_stride  = lc.v_seq_stride;
        qa.slots         = lc.slots;
        qa.ring          = lc.ring;
        kernels::qkv_post(qa, stream_);
        kernels::AttentionArgs aa;
        aa.q             = qbuf;
        aa.out           = attn_out;
        aa.k_cache       = static_cast<const __nv_bfloat16*>(lc.k.p);
        aa.v_cache       = static_cast<const __nv_bfloat16*>(lc.v.p);
        aa.sequences     = d_seq;
        aa.positions     = d_pos;
        aa.sinks         = model_.vector(lw.attention.sinks);
        aa.rows          = t;
        aa.query_heads   = heads;
        aa.kv_heads      = kv_heads;
        aa.qk_dim        = qk_dim;
        aa.v_dim         = v_dim;
        aa.k_head_stride = lc.k_head_stride;
        aa.k_seq_stride  = lc.k_seq_stride;
        aa.v_head_stride = lc.v_head_stride;
        aa.v_seq_stride  = lc.v_seq_stride;
        aa.slots         = lc.slots;
        aa.ring          = lc.ring;
        aa.window        = lc.window;
        aa.scale         = 1.0f / std::sqrt(float(qk_dim));
        kernels::attention(aa, stream_);
        kernels::linear_bf16(attn_out, W(lw.attention.output), proj_out, t, hidden, heads * v_dim,
                             cublas_, stream_);
        kernels::add_bf16(hbuf, proj_out, std::int64_t(t) * h, stream_);
        kernels::rmsnorm_bf16(hbuf, model_.vector(lw.ffn_norm), hidden, t, eps, x, stream_);
        if (!c.moe(li)) {
            kernels::linear_bf16(x, W(lw.dense_gate), gate, t, dense_width, hidden, cublas_,
                                 stream_);
            kernels::linear_bf16(x, W(lw.dense_up), up, t, dense_width, hidden, cublas_, stream_);
            kernels::clamped_swiglu_bf16(gate, up, dense_width, t, c.swiglu_limit_shared, middle,
                                         stream_);
            kernels::linear_bf16(middle, W(lw.dense_down), proj_out, t, hidden, dense_width,
                                 cublas_, stream_);
            kernels::add_bf16(hbuf, proj_out, std::int64_t(t) * h, stream_);
            continue;
        }
        // Publish routing before the shared MLP. As in HY4, narrow calls compute the
        // resident pairs while the delivery worker fetches the misses.
        kernels::router_topk(x, model_.vector(lw.router), model_.vector(lw.router_bias), t, hidden,
                             experts, top_k, c.routed_scaling_factor, ids, route_w,
                             static_cast<float*>(probabilities_.p), stream_);
        const auto layer = std::size_t(lw.delivery_layer);
        ExpertDelivery::Call call;
        if (delivery_ && !sweep) {
            call = delivery_->begin(layer, ids, std::uint32_t(pairs), stream_);
        }
        kernels::route_group(ids, pairs, experts, counts, starts, sorted, stream_);
        std::vector<int> host_ids;
        if (sweep) {
            host_ids.resize(pairs);
            CUDA_CHECK(cudaMemcpyAsync(host_ids.data(), ids, pairs * 4, cudaMemcpyDeviceToHost,
                                       stream_));
            synchronize();
        }
        // Shared expert.
        kernels::linear_bf16(x, W(lw.shared_gate), gate, t, shared_width, hidden, cublas_, stream_);
        kernels::linear_bf16(x, W(lw.shared_up), up, t, shared_width, hidden, cublas_, stream_);
        kernels::clamped_swiglu_bf16(gate, up, shared_width, t, c.swiglu_limit_shared, middle,
                                     stream_);
        kernels::linear_bf16(middle, W(lw.shared_down), proj_out, t, hidden, shared_width, cublas_,
                             stream_);
        const auto run = [&](const void* const* tables, const int* subset, int extent) {
            kernels::moe_gate_up(x, t, hidden, moe_width, top_k, c.swiglu_limit, tables,
                                 tables + table_stride, row_bytes_gu, extent, counts, starts,
                                 sorted, expert_middle, stream_, subset);
            kernels::moe_down(tables + 3 * table_stride, row_bytes_down, extent, hidden, moe_width,
                              top_k, counts, starts, sorted, expert_middle, route_w, expert_out,
                              stream_, subset);
        };
        if (sweep) {
            // Compact alternating banks: each chunk owns disjoint output pairs and its
            // completion event fences only the next transfer into the same bank.
            std::vector<int> resident;
            std::vector<std::vector<int>> chunks;
            delivery_->sweep_plan_layer(layer, host_ids.data(), host_ids.size(), resident, chunks);
            const auto submit = [&](const void* const* tables, std::vector<int>& list) {
                if (list.empty()) { return; }
                const int count = int(list.size());
                list.insert(list.begin(), count);
                CUDA_CHECK(cudaMemcpyAsync(subset_counts_.p, list.data(), list.size() * 4,
                                           cudaMemcpyHostToDevice, stream_));
                run(tables, static_cast<const int*>(subset_counts_.p), count);
            };
            std::vector<int> hits;
            for (int i = 0; i < experts; ++i) { if (resident[i]) { hits.push_back(i); } }
            submit(delivery_->tables(layer), hits);
            for (std::size_t j = 0; j < chunks.size(); ++j) {
                const int b = j % 2;
                cudaEvent_t ready{};
                auto tables = delivery_->sweep_load_chunk(layer, b, chunks[j],
                    j >= 2 ? bank_done_[b] : nullptr, ready, true);
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ready, 0));
                submit(tables, chunks[j]);
                CUDA_CHECK(cudaEventRecord(bank_done_[b], stream_));
            }
            synchronize();
        } else if (delivery_) {
            const auto tables = delivery_->tables(layer);
            run(tables, call.cached_experts, std::min(experts, pairs));
            delivery_->await(stream_);
            run(tables, call.missing_experts, std::min(experts, pairs));
        } else {
            run(static_cast<const void* const*>(resident_tables_[li].p), nullptr, experts);
        }
        kernels::sum_routes(expert_out, t, top_k, hidden, moe_bf16, stream_);
        kernels::add_bf16(moe_bf16, proj_out, std::int64_t(t) * h, stream_);
        kernels::add_bf16(hbuf, moe_bf16, std::int64_t(t) * h, stream_);
    }
    kernels::rmsnorm_bf16(hbuf, model_.vector(model_.weights().final_norm), hidden, t, eps, x,
                          stream_);
    if (logit_rows > 0) {
        const int rows = int(logit_rows);
        const auto* head_x = x + std::int64_t(t - rows) * h;
        kernels::linear_bf16(head_x, W(model_.weights().output_head),
                             static_cast<__nv_bfloat16*>(logits_.p), rows, int(c.vocab_size), hidden,
                             cublas_, stream_);
    }
    };
    if (sweep) {
        const auto release = [&] {
            if (!elastic_products_ || elastic_products_.mapped_bytes() <= decode_bytes_) { return; }
            synchronize();
            elastic_products_.unmap(decode_bytes_, elastic_products_.mapped_bytes() - decode_bytes_);
            delivery_->grow_cache();
        };
        if (elastic_products_) {
            const auto need = std::size_t(pairs) * (moe_width + h) * 4;
            delivery_->give_way(elastic_products_.unmapped_bytes(0, need));
            if (!elastic_products_.map(0, need)) {
                throw DeviceMemoryExhausted("InfiX: cannot back wide products");
            }
        }
        try {
            delivery_->sweep_prepare(stream_, true);
            body();
        } catch (...) {
            delivery_->sweep_finish(stream_);
            release();
            throw;
        }
        delivery_->sweep_finish(stream_);
        release();
    } else if (options_.cuda_graphs && t <= 8 && logit_rows == unsigned(t)) {
        auto& graph = graphs_[t];
        if (delivery_) { delivery_->settle(); }
        if (!graph.ready()) {
            DecodeGraphDefinition def;
            def.capture(stream_, body);
            graph.instantiate(def);
        }
        graph.launch(stream_);
    } else {
        body();
    }
    logit_rows_ = logit_rows;
}

// SequenceCore's single-slot path, adapted from the Xing4.1 and Raon executors.
Tensor Executor::logits(std::uint32_t rows) const {
    if (rows > options_.max_logit_rows) { throw std::out_of_range("InfiX logits"); }
    return Tensor{logits_.p, DType::BF16, {std::int32_t(vocab()), std::int32_t(rows)}};
}

ExpertRouteCounts Executor::expert_totals() const {
    return delivery_ ? delivery_->totals() : ExpertRouteCounts{};
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    if (sequences.size() != 1 || tokens.size() != 1) {
        throw std::invalid_argument("InfiX decode requires one slot");
    }
    forward(sequences.front(), tokens, 1);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    if (pieces.size() != 1) { throw std::invalid_argument("InfiX serves one slot"); }
    const auto& piece = pieces.front();
    forward(piece.sequence, piece.tokens, piece.logits ? 1 : 0);
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    score_chunks(tokens, std::min(options_.prefill_chunk, options_.max_logit_rows),
                 {&take, first_row}, [&](auto part, auto rows) {
                     forward(sequence, part, rows);
                     return logits(rows);
                 });
}

void Executor::forward_branches(std::uint32_t, std::span<const std::int32_t>,
                                std::span<const std::uint32_t>) {
    throw std::logic_error("InfiX does not support branched reads");
}

void Executor::verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                      std::span<const std::uint32_t> widths) {
    if (sequences.size() != 1 || sequences[0] != 0 || widths.size() != 1 ||
        widths[0] != tokens.size() || !widths[0] || widths[0] > verify_tokens() + 1 ||
        widths[0] > options_.max_context - position(0)) {
        throw std::invalid_argument("invalid InfiX verification block");
    }
    process_chunk(0, tokens, position(0), widths[0]);
    verifying_ = widths[0];
}

void Executor::commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
    if (sequences.size() != 1 || sequences[0] != 0 || kept.size() != 1 ||
        !verifying_ || kept[0] > verifying_) {
        throw std::invalid_argument("invalid InfiX accepted prefix");
    }
    if (spine_) { spine_->commit(0, position(0), 0, kept[0], stream_); }
    positions_[0] += kept[0];
    verifying_ = 0;
}

void Executor::copy_rings(bool save) {
    for (auto& layer : cache_) {
        if (!layer.ring) { continue; }
        const auto copy = [&](DeviceBuffer& plane, DeviceBuffer& saved) {
            CUDA_CHECK(cudaMemcpyAsync(save ? saved.p : plane.p, save ? plane.p : saved.p,
                                       plane.bytes, cudaMemcpyDeviceToDevice, stream_));
        };
        copy(layer.k, layer.saved_k);
        copy(layer.v, layer.saved_v);
    }
    if (spine_) { spine_->copy_lane(save ? 0 : 1, save ? 1 : 0, stream_); }
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    if (!options_.checkpoints) { throw std::logic_error("InfiX checkpoints disabled"); }
    copy_rings(true);
    out = {position(sequence)};
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& snap) {
    if (!options_.checkpoints || snap.position > options_.max_context) {
        throw std::invalid_argument("invalid InfiX checkpoint");
    }
    positions_.at(sequence) = snap.position;
    copy_rings(false);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t from) const {
    const auto pos = position(sequence);
    if (!options_.checkpoints || from > pos || (spine_ && pos > spine_->window())) { return 0; }
    // Once a ring wraps, a rewind may expose slots consumed by later appends.
    for (const auto& l : cache_) {
        if (l.ring && pos + verify_tokens() >= unsigned(l.ring)) { return 0; }
    }
    return pos;
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    if (tokens > rewind_reach(sequence, 0)) { return false; }
    positions_.at(sequence) -= tokens;
    return true;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    std::uint64_t total = spine_ ? spine_->image_bytes(position) : 0;
    for (const auto& layer : cache_) {
        total += std::uint64_t(std::min(position, unsigned(layer.slots))) *
                 layer.kv_heads * (layer.qk_dim + layer.v_dim) * sizeof(__nv_bfloat16);
    }
    return total;
}

// Layer-major, then K/V, then head. No shared prefix pages: head strides depend on position.
void Executor::copy_image(std::uint32_t sequence, std::uint32_t pos,
                          std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                          bool snapshot) {
    if (!options_.checkpoints || sequence >= options_.sequences || pos > options_.max_context ||
        !page_bytes || pages.size() * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("invalid InfiX context image");
    }
    std::size_t at = 0;
    const auto transfer = [&](void* ptr, std::size_t bytes) {
        auto* state = static_cast<std::byte*>(ptr);
        while (bytes > 0) {
            const auto piece = std::min(bytes, page_bytes - at % page_bytes);
            auto* host = pages[at / page_bytes] + at % page_bytes;
            copy_image_run(state, host, piece, save, stream_);
            state += piece;
            at += piece;
            bytes -= piece;
        }
    };
    if (spine_) { spine_->copy_image(snapshot ? 1 : 0, pos, transfer); }
    for (const auto& layer : cache_) {
        const auto copy = [&](const DeviceBuffer& plane, std::size_t dim) {
            const auto row = dim * sizeof(__nv_bfloat16);
            for (int h = 0; h < layer.kv_heads; ++h) {
                const auto head = std::size_t(sequence) * layer.kv_heads + h;
                auto* state = static_cast<std::byte*>(plane.p) + head * layer.slots * row;
                transfer(state, std::min(pos, unsigned(layer.slots)) * row);
            }
        };
        copy(snapshot && layer.ring ? layer.saved_k : layer.k, layer.qk_dim);
        copy(snapshot && layer.ring ? layer.saved_v : layer.v, layer.v_dim);
    }
}

SequenceSnapshot Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                      std::span<std::byte* const> pages, std::size_t page_bytes,
                                      std::size_t first_page) {
    if (first_page) { throw std::invalid_argument("InfiX images require complete pages"); }
    const auto pos = at ? at->position : position(sequence);
    copy_image(sequence, pos, pages, page_bytes, true, at != nullptr);
    return {pos};
}

void Executor::load_image(std::uint32_t sequence, const SequenceSnapshot& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    copy_image(sequence, image.position, pages, page_bytes, false);
    positions_.at(sequence) = image.position;
}

} // namespace ninfer::models::infix_v1
