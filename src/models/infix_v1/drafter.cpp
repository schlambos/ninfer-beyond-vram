// Adapted from the Raon-1 DFlash2 operands/runtime, the Mistral5 safetensors graft
// reader and Muse Glimmer's component mapping. The official InfiX sidecar stays
// separate so attaching the drafter never requires copying the target artifact.
#include "models/infix_v1/executor.h"
#include "models/infix_v1/kernels.h"
#include "core/qtype.h"

#include <fstream>
#include <stdexcept>

namespace ninfer::models::infix_v1 {
using BF = __nv_bfloat16;

void Executor::load_drafter() {
    using artifact::Json;
    const auto& path = options_.draft_model;
    std::ifstream cfg(path.parent_path() / "config.json");
    const auto c = Json::parse(cfg);
    const auto& d = c.at("dflash_config");
    auto& f = draft_config_;
    f.hidden_size = c.at("hidden_size");
    f.vocab_size = c.at("vocab_size");
    f.num_target_layers = c.at("num_target_layers");
    f.num_hidden_layers = c.at("num_hidden_layers");
    f.intermediate_size = c.at("intermediate_size");
    f.head_dim = c.at("head_dim");
    f.num_attention_heads = c.at("num_attention_heads");
    f.num_key_value_heads = c.at("num_key_value_heads");
    f.sliding_window = c.at("sliding_window");
    f.block_size = c.at("block_size");
    f.rms_norm_eps = c.at("rms_norm_eps");
    f.rope_theta = c.at("rope_theta");
    f.target_layer_ids = d.at("target_layer_ids").get<std::vector<std::uint32_t>>();
    f.conv_group_size = d.at("conv_group_size");
    f.conv_kernel_size = d.at("conv_kernel_size");
    f.selector_rank = d.at("selector_rank");
    f.selector_top_k = d.at("selector_top_k");
    f.mask_token_id = d.at("mask_token_id");
    dflash2::check_target(f, model_.config().hidden_size, vocab(),
                          model_.config().num_hidden_layers, "InfiX-V1");
    if (f.hidden_size != 4096 || f.vocab_size != 129280 || f.num_target_layers != 42 ||
        f.num_hidden_layers != 5 || f.intermediate_size != 15488 || f.head_dim != 128 ||
        f.num_attention_heads != 64 || f.num_key_value_heads != 8 || f.sliding_window != 1024 ||
        f.conv_group_size != 16 || f.conv_kernel_size != 2 || f.block_size != 8 ||
        f.selector_rank != 512 || f.selector_top_k != 16 || f.mask_token_id != 128799 ||
        f.target_layer_ids != std::vector<std::uint32_t>{1, 10, 20, 30, 39} ||
        d.at("attention_sink_bias") != true || d.at("attention_value_scale") != 1.0 ||
        c.at("is_causal") != false || f.rope_theta != 50000 || f.rms_norm_eps != 1e-6f) {
        throw std::invalid_argument("InfiX requires the official DFlash2 sidecar and config");
    }
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    std::uint64_t n = 0;
    file.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!n || n > (16U << 20)) { throw std::invalid_argument("invalid DFlash2 header length"); }
    std::string header(n, '\0');
    file.read(header.data(), n);
    const auto index = Json::parse(header);
    const auto bytes = std::filesystem::file_size(path);
    const auto load = [&](const std::string& name, std::initializer_list<int> shape) {
        const auto& entry = index.at(name);
        const auto offsets = entry.at("data_offsets").get<std::vector<std::uint64_t>>();
        std::size_t size = sizeof(BF);
        for (int dim : shape) { size *= dim; }
        if (entry.at("dtype") != "BF16" || entry.at("shape") != std::vector<int>(shape) ||
            offsets.size() != 2 || offsets[1] > bytes - 8 - n || offsets[0] > offsets[1] ||
            offsets[1] - offsets[0] != size) {
            throw std::invalid_argument("invalid InfiX drafter tensor: " + name);
        }
        auto& buf = draft_weights_.emplace_back(size);
        file.seekg(8 + n + offsets[0]);
        std::vector<char> chunk(std::min<std::size_t>(size, 16 << 20));
        for (std::size_t i = 0; i < size; i += chunk.size()) {
            const auto part = std::min(size - i, chunk.size());
            file.read(chunk.data(), part);
            CUDA_CHECK(cudaMemcpy(static_cast<char*>(buf.p) + i, chunk.data(), part,
                                  cudaMemcpyHostToDevice));
        }
        return buf.p;
    };
    const auto matrix = [&](const std::string& name, int rows, int cols) {
        ops::SingleProjectionWeight result{};
        auto& w = result.weight;
        w.payload = w.qdata = load(name + ".weight", {rows, cols});
        w.payload_bytes = std::uint64_t(rows) * cols * 2;
        w.qtype = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.ndim = 2;
        w.n = w.shape[0] = w.padded_shape[0] = rows;
        w.k = w.shape[1] = w.padded_shape[1] = cols;
        return result;
    };
    const auto norm = [&](const std::string& name, int width) {
        return Tensor(load(name + ".weight", {width}), DType::BF16, {width});
    };
    constexpr int h = 4096, v = 129280, rank = 512, inner = 15488;
    dflash2::Operands operands;
    operands.context_norm = norm("hidden_norm", h);
    operands.final_norm = norm("norm", h);
    operands.feature_projection = matrix("fc", h, 5 * h);
    operands.selector_projection = matrix("candidate_selector.hidden_projection", rank, h);
    operands.predecessor_codebook = Tensor(load("candidate_selector.predecessor_codebook", {v, rank}),
                                           DType::BF16, {rank, v});
    operands.successor_codebook = Tensor(load("candidate_selector.successor_codebook", {v, rank}),
                                         DType::BF16, {rank, v});
    for (unsigned i = 0; i < f.num_hidden_layers; ++i) {
        auto& l = operands.layers.emplace_back();
        const auto p = "layers." + std::to_string(i) + ".";
        const auto a = p + "self_attn.";
        l.input_norm = norm(p + "input_layernorm", h);
        l.post_attention_norm = norm(p + "post_attention_layernorm", h);
        l.query_norm = norm(a + "q_norm", 128);
        l.key_norm = norm(a + "k_norm", 128);
        l.query = matrix(a + "q_proj", 8192, h);
        l.key = matrix(a + "k_proj", 1024, h);
        l.value = matrix(a + "v_proj", 1024, h);
        l.output = matrix(a + "o_proj", h, 8192);
        l.gate = matrix(p + "mlp.gate_proj", inner, h);
        l.up = matrix(p + "mlp.up_proj", inner, h);
        l.down = matrix(p + "mlp.down_proj", h, inner);
        l.attention_projection = matrix(p + "attention_conv.kernel_projection", 1024, h);
        l.mlp_projection = matrix(p + "mlp_conv.kernel_projection", 1024, h);
        l.attention_base = Tensor(load(p + "attention_conv.base_kernel", {2, 2, h}),
                                  DType::BF16, {h, 2, 2});
        l.mlp_base = Tensor(load(p + "mlp_conv.base_kernel", {2, 2, h}),
                            DType::BF16, {h, 2, 2});
        const auto* sinks = static_cast<const BF*>(load(a + "attention_sink_bias", {64}));
        l.sink_attention = [sinks](const Tensor& q, const Tensor& k, const Tensor& value,
                                   const Tensor& positions, const Tensor& valid, const Tensor& lanes,
                                   const CyclicKVCacheLayerView& ring, Tensor& out, cudaStream_t st) {
            kernels::AttentionArgs args;
            args.q = static_cast<const BF*>(q.data);
            args.out = static_cast<BF*>(out.data);
            args.k_cache = static_cast<const BF*>(ring.k.data);
            args.v_cache = static_cast<const BF*>(ring.v.data);
            args.sequences = static_cast<const int*>(lanes.data);
            args.positions = static_cast<const int*>(positions.data);
            args.block_k = static_cast<const BF*>(k.data);
            args.block_v = static_cast<const BF*>(value.data);
            args.block_sinks = sinks;
            args.valid_columns = static_cast<const int*>(valid.data);
            args.rows = q.ne[2];
            args.query_heads = 64;
            args.kv_heads = 8;
            args.qk_dim = args.v_dim = 128;
            args.k_head_stride = args.v_head_stride = ring.padded_capacity * 128;
            args.k_seq_stride = args.v_seq_stride = args.k_head_stride * 8;
            args.slots = args.ring = args.window = ring.capacity;
            args.scale = 1.f / std::sqrt(128.f);
            kernels::attention(args, st);
        };
    }
    dspine::Target target;
    target.hidden = h;
    target.vocab = v;
    target.layers = model_.config().num_hidden_layers;
    target.domain = int(model_.resources().public_token_count);
    target.logits = DType::BF16;
    // With a host embedding, only the anchor ever changes. Keep the seven masks on device.
    if (const auto* table = static_cast<const BF*>(model_.host_embedding_table())) {
        draft_embedding_ = DeviceBuffer(f.block_size * h * 2);
        for (unsigned i = 1; i < f.block_size; ++i) {
            CUDA_CHECK(cudaMemcpy(static_cast<BF*>(draft_embedding_.p) + i * h,
                                  table + f.mask_token_id * h, h * 2, cudaMemcpyHostToDevice));
        }
    }
    target.embed = [this](const Tensor& ids, Tensor& out, cudaStream_t st) {
        if (draft_embedding_.p) {
            CUDA_CHECK(cudaMemcpyAsync(out.data, draft_embedding_.p, ids.ne[0] * h * 2,
                                       cudaMemcpyDeviceToDevice, st));
        } else {
            kernels::embed(static_cast<const BF*>(model_.weights().token_embedding.qdata),
                           static_cast<const int*>(ids.data), ids.ne[0], h, static_cast<BF*>(out.data), st);
        }
    };
    target.head = [this](const Tensor& x, Tensor& out, WorkspaceArena&, cudaStream_t st) {
        kernels::linear_bf16(static_cast<const BF*>(x.data),
                             static_cast<const BF*>(model_.weights().output_head.qdata),
                             static_cast<BF*>(out.data), x.ne[1], v, h, cublas_, st);
    };
    dspine::RuntimeOptions opts;
    opts.kept_states = options_.checkpoints ? 1 : 0;
    opts.max_context = options_.max_context;
    opts.draft_tokens = draft_tokens();
    opts.feature_columns = options_.prefill_chunk;
    opts.piece_columns = std::min(512U, opts.feature_columns);
    opts.cuda_graphs = options_.cuda_graphs;
    spine_ = std::make_unique<dspine::Runtime>(f, std::move(operands), std::move(target), opts);
    spine_->prepare(stream_);
}

void Executor::draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
                     std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> configs) {
    if (!spine_ || sequences.size() != 1 || sequences[0] != 0 || anchors.size() != 1 ||
        std::uint32_t(anchors[0]) >= vocab()) {
        throw std::invalid_argument("invalid InfiX DFlash2 proposal");
    }
    if (const auto* table = static_cast<const BF*>(model_.host_embedding_table())) {
        const auto h = draft_config_.hidden_size;
        CUDA_CHECK(cudaMemcpyAsync(draft_embedding_.p, table + anchors[0] * h, h * 2,
                                   cudaMemcpyHostToDevice, stream_));
    }
    spine_->draft(sequences, anchors, positions_, k, drafts, confidence, stream_, configs);
}
} // namespace ninfer::models::infix_v1
