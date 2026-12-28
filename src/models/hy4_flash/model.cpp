#include "models/expert_routing.h"
#include "models/hy4_flash/model.h"
#include "models/hy4_flash/kernels.h"

#include "artifact/binder.h"
#include "core/device_wait.h"
#include <fstream>
#include "artifact/reader.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/load/bindings.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ninfer::models::hy4_flash {

MmapEmbedding::~MmapEmbedding() {
#if defined(__linux__)
    if (map_base && map_base != MAP_FAILED) { ::munmap(map_base, map_bytes); }
    if (fd >= 0) { ::close(fd); }
#endif
    map_base = nullptr;
    map_bytes = 0;
    data = nullptr;
    fd = -1;
}

MmapEmbedding::MmapEmbedding(MmapEmbedding&& o) noexcept
    : map_base(std::exchange(o.map_base, nullptr)),
      map_bytes(std::exchange(o.map_bytes, 0)),
      data(std::exchange(o.data, nullptr)),
      qtype(o.qtype), rows(o.rows), k(o.k), row_bytes(o.row_bytes),
      fd(std::exchange(o.fd, -1)) {}

MmapEmbedding& MmapEmbedding::operator=(MmapEmbedding&& o) noexcept {
    if (this != &o) {
        this->~MmapEmbedding();
        new (this) MmapEmbedding(std::move(o));
    }
    return *this;
}

namespace {

using qwen3_5::loading::Bindings;

constexpr std::uint64_t kRowTail = 512;

FrontendResources bind_resources(artifact::Binder& binder, const TextConfig& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    out.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            out.tokenizer_json, out.tokenizer_config_json, out.generation_config_json});
    const auto count = out.tokenizer->vocab_size();
    if (!count || count > config.vocab_size || !out.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "Hy4-Flash tokenizer must expose a contiguous public domain within embedding rows");
    }
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

void tail(Bindings& b, WeightId id) {
    if (is_requant_weight_id(id)) { return; }
    for (const auto& part : b.at(id).reference.binding.parts) {
        if (is_gguf(b.binder.geometry(part.object).format)) {
            b.binder.device_tail(part.object, kRowTail);
        }
    }
}

} // namespace

Model::Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
             FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), weights_(std::move(weights)),
      bound_(std::move(bound)), resources_(std::move(resources)), info_(std::move(info)) {}

Model::~Model() = default;

std::uint64_t Model::expert_pinned_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

std::uint64_t Model::expert_file_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& bank : expert_banks_) {
        for (const auto& expert : bank.delivery.experts) {
            for (const auto& blob : expert) {
                if (!blob.pinned) { bytes += blob.bytes; }
            }
        }
    }
    return bytes;
}

ops::WeightInput Model::input(WeightId id) const {
    const auto& parameter = weight(id);
    if (parameter.uses.size() != 1) {
        throw std::invalid_argument(parameter.name + ": a weight input needs exactly one use");
    }
    const auto& use = parameter.uses.front();
    return ops::WeightInput{parameter.view, use.policy, use.activation_input_divisor};
}

std::vector<double> default_expert_split(const artifact::Reader& reader,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed) {
    return models::default_expert_split(
        reader, [](std::string_view name) { return name.starts_with("text/"); },
        [](std::string_view name) {
            return name.ends_with("/moe/gate_up") || name.ends_with("/moe/down");
        },
        free_bytes, speed);
}

bool is_hy4_flash(const artifact::Reader& reader) {
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "HYV4FlashForCausalLM";
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, const LoadOptions& options,
                                  DeviceContext& device, const StartupObserver* observer) {
    if (!is_hy4_flash(reader)) {
        throw artifact::ArtifactError("the artifact's text component is not HYV4FlashForCausalLM");
    }
    TextConfig config = parse_text_config(reader.directory().component("text").config);
    override_experts_per_token(config.top_k_experts, config.num_experts,
                               options.experts_per_token);
    std::optional<EngramTableSource> engram_src;
    std::vector<std::int32_t> tok_map;
    if (config.engram.enabled() && options.load_engram) {
        engram_src = engram_table_source(reader, options.artifact, config, options.engram_table);
        tok_map    = engram_token_map(reader, config);
    }

    artifact::Binder binder(reader);
    FrontendResources resources = bind_resources(binder, config);
    Bindings b(binder);
    const bool offload = options.experts != ExpertResidency::Device;
    ExpertOwners owners;
    if (!options.expert_split.empty()) {
        if (offload) {
            throw std::invalid_argument(
                "--tensor-parallel divides Hy4-Flash's experts over devices: requires "
                "--expert-residency device");
        }
        if (options.expert_split.size() != device.size() || device.size() < 2) {
            throw std::invalid_argument("expert parallelism needs one share per device rank");
        }
        owners = place_experts(config.num_experts, config.moe_layer_count(),
                               split_shares(config.num_experts,
                                            unit_positions(config.num_experts, 1),
                                            options.expert_split),
                               options.expert_counts);
    } else if (!options.expert_counts.empty()) {
        throw std::invalid_argument("Hy4-Flash: expert placement requires --tensor-parallel");
    } else if (device.size() != 1) {
        throw std::invalid_argument(
            "Hy4-Flash runs on one device, or divides its experts over several with "
            "--tensor-parallel");
    }

    struct Bf16RouterSource {
        std::size_t moe_idx = 0;
        std::filesystem::path file_path;
        std::uint64_t file_offset = 0;
        std::uint64_t total_bytes = 0;
    };
    std::vector<Bf16RouterSource> bf16_router_sources;
    std::vector<ExpertBankReferences> expert_references;
    const std::uint64_t h       = config.hidden_size;
    const std::uint64_t hc      = config.hc_mult;
    const std::uint64_t q_lora  = config.q_lora_rank;
    const std::uint64_t kv_lora = config.kv_lora_rank;
    const std::uint64_t qk_nope = config.qk_nope_head_dim;
    const std::uint64_t qk_rope = config.qk_rope_head_dim;
    const std::uint64_t qk_dim  = config.qk_head_dim();
    const std::uint64_t v_dim   = config.v_head_dim;

    TextWeights weights;
    bool use_mmap_embed = false;
#if defined(__linux__)
    {
        const char* env = std::getenv("NINFER_HY4_MMAP_EMBED");
        const bool opt_in = !(env && env[0] == '0');
        use_mmap_embed = offload && opt_in;
    }
#endif
    std::optional<artifact::ParameterReference> mmap_emb_ref;
    if (use_mmap_embed) {
        mmap_emb_ref = binder.parameter("text/token_embedding", {config.vocab_size, h},
                                        artifact::Residency::Values);
        // Only single-part contiguous single-segment file tensors can be mmapped directly.
        if (mmap_emb_ref->binding.parts.size() != 1) {
            use_mmap_embed = false;
        } else {
            const auto& part = mmap_emb_ref->binding.parts.front();
            const auto& geo  = reader.geometry(part.object);
            std::uint64_t rb = 0;
            if (geo.format == QType::BF16) {
                rb = h * 2;
            } else if (is_gguf(geo.format)) {
                const auto blk = gguf_block_shape(geo.format);
                if (h % blk.elements == 0) { rb = (h / blk.elements) * blk.bytes; }
            }
            const std::uint64_t total_b = config.vocab_size * rb;
            const std::uint64_t obj_off = artifact::object_offset(reader.directory().object(part.object));
            const std::uint64_t byte_off = (part.begin / h) * rb;
            if (!is_gguf(geo.format) || rb == 0) {
                use_mmap_embed = false;
            } else {
                const auto segs = reader.segments(obj_off + byte_off, total_b);
                if (segs.size() != 1 || segs[0].bytes != total_b) { use_mmap_embed = false; }
            }
            if (false) {
                use_mmap_embed = false;
            }
        }
    }
    if (!use_mmap_embed) {
        weights.token_embedding = b.parameter("text/token_embedding", {config.vocab_size, h});
    }
    const int dq_level          = dense_q6k_level();
    const HeadQuantMode hq_mode = head_quant_mode();
    std::vector<RequantSource> requant_sources;
    auto try_defer_requant = [&](const std::string& name,
                                 std::initializer_list<std::uint64_t> dims,
                                 QType dst_qtype) -> std::optional<WeightId> {
        if (dims.size() != 2) { return std::nullopt; }
        const auto it      = dims.begin();
        const auto rows    = *it;
        const auto cols    = *(it + 1);
        const auto dst_blk = gguf_block_shape(dst_qtype);
        if (dst_blk.elements == 0 || (cols % dst_blk.elements) != 0) { return std::nullopt; }
        const auto ref = binder.parameter(name, dims, artifact::Residency::Values);
        if (ref.binding.parts.size() != 1) { return std::nullopt; }
        const auto& part = ref.binding.parts.front();
        if ((part.begin % cols) != 0) { return std::nullopt; }
        const auto& geo = reader.geometry(part.object);
        if (geo.format != QType::GGUF_Q8_0 && geo.format != QType::BF16) { return std::nullopt; }
        const std::uint64_t src_rb =
            geo.format == QType::BF16
                ? cols * 2ULL
                : (cols / gguf_block_shape(geo.format).elements) *
                      gguf_block_shape(geo.format).bytes;
        const std::uint64_t total_b  = rows * src_rb;
        const std::uint64_t obj_off  = artifact::object_offset(reader.directory().object(part.object));
        const std::uint64_t byte_off = (part.begin / cols) * src_rb;
        const auto segs              = reader.segments(obj_off + byte_off, total_b);
        if (segs.size() != 1 || segs[0].bytes != total_b) { return std::nullopt; }
        const auto& fe = reader.directory().files.at(segs[0].file_index);
        RequantSource src;
        src.name        = name;
        src.file_path   = fe.path ? options.artifact.parent_path() / *fe.path : options.artifact;
        src.file_offset = segs[0].file_offset;
        src.src_bytes   = total_b;
        src.src_qtype   = geo.format;
        src.dst_qtype   = dst_qtype;
        src.rows        = static_cast<std::int32_t>(rows);
        src.cols        = static_cast<std::int32_t>(cols);
        const std::size_t idx = requant_sources.size();
        requant_sources.push_back(std::move(src));
        return make_requant_weight_id(idx);
    };
    auto param_dense = [&](const std::string& name, std::initializer_list<std::uint64_t> dims,
                           std::vector<std::string> uses, int min_level) -> WeightId {
        if (dq_level >= min_level) {
            if (auto rq = try_defer_requant(name, dims, QType::GGUF_Q6_K)) { return *rq; }
        }
        return b.parameter(name, dims, std::move(uses));
    };
    bool use_requant_head = false;
    if (hq_mode != HeadQuantMode::None) {
        if (auto rq = try_defer_requant("text/output_head", {config.vocab_size, h},
                                        head_quant_qtype(hq_mode))) {
            weights.output_head = *rq;
            use_requant_head    = true;
        }
    }
    bool use_bf16e4_head = false;
    std::optional<artifact::ParameterReference> head_ref;
    Bf16E4HeadSource head_src;
    if (!use_requant_head) {
        const char* env = std::getenv("NINFER_NO_BF16E4_HEAD");
        const bool opt_in = !(env && env[0] == '1');
        if (offload && opt_in && (h % 256 == 0)) {
            head_ref = binder.parameter("text/output_head", {config.vocab_size, h},
                                        artifact::Residency::Values);
            if (head_ref->binding.parts.size() == 1) {
                const auto& part = head_ref->binding.parts.front();
                const auto& geo  = reader.geometry(part.object);
                if (geo.format == QType::BF16) {
                    const std::uint64_t total_b  = config.vocab_size * h * 2ULL;
                    const std::uint64_t obj_off  = artifact::object_offset(reader.directory().object(part.object));
                    const std::uint64_t byte_off = (part.begin / h) * (h * 2ULL);
                    const auto segs              = reader.segments(obj_off + byte_off, total_b);
                    if (segs.size() == 1 && segs[0].bytes == total_b) {
                        const auto& fe = reader.directory().files.at(segs[0].file_index);
                        head_src.file_path   = fe.path ? options.artifact.parent_path() / *fe.path : options.artifact;
                        head_src.file_offset = segs[0].file_offset;
                        head_src.total_bytes = total_b;
                        head_src.rows        = static_cast<int>(config.vocab_size);
                        head_src.cols        = static_cast<int>(h);
                        use_bf16e4_head      = true;
                    }
                }
            }
        }
    }
    if (!use_requant_head && !use_bf16e4_head) {
        weights.output_head = b.parameter("text/output_head", {config.vocab_size, h},
                                          {"text/final_hidden"});
    }
    weights.final_norm      = b.direct("text/final_norm", {h}, QType::FP32);
    weights.hc_head_fn      = b.direct("text/hc_head_fn", {hc, hc * h}, QType::FP32);
    weights.hc_head_base    = b.direct("text/hc_head_base", {hc}, QType::FP32);
    weights.hc_head_scale   = b.direct("text/hc_head_scale", {1}, QType::FP32);
    if (!use_bf16e4_head) { tail(b, weights.output_head); }

    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const std::string p  = "text/layers/" + std::to_string(i) + "/";
        const std::string a  = p + "attention/";
        const std::uint64_t nh = config.heads(i);
        LayerWeights layer;
        layer.hc_attn.fn    = b.direct(p + "hc_attn/fn", {2 * hc, hc * h}, QType::FP32);
        layer.hc_attn.base  = b.direct(p + "hc_attn/base", {2 * hc}, QType::FP32);
        layer.hc_attn.scale = b.direct(p + "hc_attn/scale", {2}, QType::FP32);
        layer.hc_ffn.fn     = b.direct(p + "hc_ffn/fn", {2 * hc, hc * h}, QType::FP32);
        layer.hc_ffn.base   = b.direct(p + "hc_ffn/base", {2 * hc}, QType::FP32);
        layer.hc_ffn.scale  = b.direct(p + "hc_ffn/scale", {2}, QType::FP32);

        layer.input_norm          = b.direct(p + "input_norm", {h}, QType::FP32);
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h}, QType::FP32);
        layer.ffn_norm            = b.direct(p + "ffn_norm", {h}, QType::FP32);
        layer.post_ffw_norm       = b.direct(p + "post_ffw_norm", {h}, QType::FP32);

        layer.attention.q_a       = b.parameter(a + "q_a", {q_lora, h}, {p + "attn_input"});
        layer.attention.q_a_norm  = b.direct(a + "q_a_norm", {q_lora}, QType::FP32);
        layer.attention.q_b       = param_dense(a + "q_b", {nh * qk_dim, q_lora}, {a + "q_a_out"}, 2);
        layer.attention.kv_a_mqa  = b.parameter(a + "kv_a_mqa", {kv_lora + qk_rope, h}, {p + "attn_input"});
        layer.attention.kv_a_norm = b.direct(a + "kv_a_norm", {kv_lora}, QType::FP32);
        layer.attention.k_b       = b.parameter(a + "k_b", {nh * kv_lora, qk_nope});
        layer.attention.v_b       = b.parameter(a + "v_b", {nh * v_dim, kv_lora});
        layer.attention.gate      = param_dense(a + "gate", {nh * v_dim, h}, {p + "attn_input"}, 1);
        layer.attention.output    = param_dense(a + "output", {h, nh * v_dim}, {a + "gated_out"}, 1);
        layer.attention.sinks     = b.direct(a + "sinks", {nh}, QType::FP32);
        tail(b, layer.attention.q_a);
        tail(b, layer.attention.q_b);
        tail(b, layer.attention.kv_a_mqa);
        tail(b, layer.attention.k_b);
        tail(b, layer.attention.v_b);
        tail(b, layer.attention.gate);
        tail(b, layer.attention.output);

        if (!config.is_swa(i)) {
            const std::string ix    = p + "indexer/";
            const std::uint64_t nih = config.index_heads;
            const std::uint64_t nid = config.index_dim;
            IndexerWeights idx;
            idx.q_b        = b.parameter(ix + "q_b", {nih * nid, q_lora}, {a + "q_a_out"});
            idx.k          = b.parameter(ix + "k", {nid, h}, {p + "attn_input"});
            idx.k_norm     = b.direct(ix + "k_norm", {nid}, QType::FP32);
            idx.proj       = b.direct(ix + "proj", {nih, h}, QType::FP32);
            idx.comp_value = b.direct(ix + "comp_value", {nid, nid}, QType::FP32);
            idx.comp_gate  = b.direct(ix + "comp_gate", {nid, nid}, QType::FP32);
            idx.comp_ape   = b.direct(ix + "comp_ape", {config.index_kpool, nid}, QType::FP32);
            idx.comp_norm  = b.direct(ix + "comp_norm", {nid}, QType::FP32);
            tail(b, idx.q_b);
            tail(b, idx.k);
            layer.indexer = idx;
        }

        if (config.engram.index(i) >= 0) {
            const std::string en       = p + "engram/";
            const std::uint64_t n_cols = config.engram.columns();
            const std::uint64_t hd     = config.engram.head_dim;
            EngramWeights eng;
            eng.kv          = b.parameter(en + "kv", {(hc + 1) * h, n_cols * hd}, {en + "rows"});
            eng.kv_b        = b.direct(en + "kv_b", {hc + 1, h}, QType::FP32);
            eng.gate        = b.direct(en + "gate", {hc, h}, QType::FP32);
            eng.lookup_norm = b.direct(en + "lookup_norm", {n_cols, hd}, QType::FP32);
            eng.pre_gamma   = b.direct(en + "pre_gamma", {h}, QType::FP32);
            eng.hc_scale    = b.direct(en + "hc_scale", {hc, h}, QType::FP32);
            tail(b, eng.kv);
            layer.engram = eng;
        }

        if (config.is_dense(i)) {
            const std::uint64_t w = config.intermediate_size;
            layer.mlp_gate = param_dense(p + "mlp/gate", {w, h}, {p + "mlp_input"}, 1);
            layer.mlp_up   = param_dense(p + "mlp/up", {w, h}, {p + "mlp_input"}, 1);
            layer.mlp_down = param_dense(p + "mlp/down", {h, w}, {p + "mlp_product"}, 1);
            tail(b, *layer.mlp_gate);
            tail(b, *layer.mlp_up);
            tail(b, *layer.mlp_down);
        } else {
            const std::uint64_t e   = config.num_experts;
            const std::uint64_t w   = config.moe_intermediate;
            const std::uint64_t lat = config.expert_latent_size;
            const std::uint64_t s   = config.shared_intermediate();
            const std::string m     = p + "moe/";
            MoeWeights moe;
            const bool want_bf16_router = []() {
                const char* env = std::getenv("NINFER_HY4_BF16_ROUTER");
                return !(env && env[0] == '0');
            }();
            bool router_queued_bf16 = false;
            if (want_bf16_router && !options.artifact.empty()) {
                auto rref = binder.parameter(m + "router", {e, h}, artifact::Residency::Values,
                                             QType::FP32);
                if (rref.binding.parts.size() == 1) {
                    const auto& part = rref.binding.parts.front();
                    const auto& geo  = reader.geometry(part.object);
                    if (geo.format == QType::FP32) {
                        const std::uint64_t total_b  = e * h * 4ULL;
                        const std::uint64_t obj_off  = artifact::object_offset(reader.directory().object(part.object));
                        const std::uint64_t byte_off = part.begin * 4ULL;
                        const auto segs              = reader.segments(obj_off + byte_off, total_b);
                        if (segs.size() == 1 && segs[0].bytes == total_b) {
                            const auto& fe = reader.directory().files.at(segs[0].file_index);
                            bf16_router_sources.push_back(
                                {std::size_t(i - config.dense_layers),
                                 fe.path ? options.artifact.parent_path() / *fe.path : options.artifact,
                                 segs[0].file_offset, total_b});
                            router_queued_bf16 = true;
                        }
                    }
                }
            }
            if (!router_queued_bf16) {
                moe.router = b.direct(m + "router", {e, h}, QType::FP32);
            }
            if (reader.directory().bindings.contains(m + "router_bias")) {
                moe.router_bias = b.direct(m + "router_bias", {e}, QType::FP32);
            }
            moe.routed_down = param_dense(m + "routed_down", {lat, h}, {m + "input"}, 2);
            moe.routed_up   = param_dense(m + "routed_up", {h, lat}, {m + "routed_out"}, 2);
            moe.shared_gate = param_dense(m + "shared_gate", {s, h}, {m + "input"}, 1);
            moe.shared_up   = param_dense(m + "shared_up", {s, h}, {m + "input"}, 1);
            moe.shared_down = param_dense(m + "shared_down", {h, s}, {m + "shared_product"}, 1);
            tail(b, moe.routed_down);
            tail(b, moe.routed_up);
            tail(b, moe.shared_gate);
            tail(b, moe.shared_up);
            tail(b, moe.shared_down);
            if (offload) {
                const auto residency = options.experts == ExpertResidency::Host
                                           ? artifact::Residency::PinnedOrFiles
                                           : artifact::Residency::Values;
                expert_references.push_back({
                    binder.parameter(m + "gate_up", {e * 2 * w, lat}, residency),
                    binder.parameter(m + "down", {e * lat, w}, residency)});
                for (const auto& use : {std::pair{m + "gate_up", m + "routed_in"},
                                        std::pair{m + "down", m + "product"}}) {
                    const auto& contract = binder.use(use.first, use.second);
                    if (!contract.activation_policy || !contract.auxiliaries.empty()) {
                        throw artifact::ArtifactError(
                            use.first +
                            ": streamed GGUF experts require an activation policy and no auxiliaries");
                    }
                }
            } else if (!owners.empty()) {
                for (std::size_t r = 0; r < device.size(); ++r) {
                    const auto held    = owners[i - config.dense_layers][r];
                    const auto gate_up = qwen3_5::loading::expert_rows(held, 2 * w);
                    const auto down    = qwen3_5::loading::expert_rows(held, lat);
                    moe.gate_up_shares.push_back(
                        b.piece(m + "gate_up", {e * 2 * w, lat}, {m + "routed_in"}, {}, r, gate_up));
                    moe.down_shares.push_back(
                        b.piece(m + "down", {e * lat, w}, {m + "product"}, {}, r, down));
                    tail(b, moe.gate_up_shares.back());
                    tail(b, moe.down_shares.back());
                }
            } else {
                moe.gate_up = b.parameter(m + "gate_up", {e * 2 * w, lat}, {m + "routed_in"});
                moe.down    = b.parameter(m + "down", {e * lat, w}, {m + "product"});
                tail(b, *moe.gate_up);
                tail(b, *moe.down);
            }
            layer.moe = std::move(moe);
        }
        weights.layers.push_back(std::move(layer));
    }

    InstanceInfo info;
    info.name            = reader.directory().metadata.value("name", std::string("Hy4-Flash"));
    info.metadata_json   = reader.directory().metadata.dump();
    info.provenance_json = reader.directory().provenance.dump();
    info.artifact_id     = reader.artifact_id();
    info.expert_counts   = reader.directory().expert_counts;
    auto pending         = std::move(b.weights);
    auto materialization = std::move(binder).finish();
    StoredExpertBanks stored_experts(
        reader, expert_references,
        {.experts = config.num_experts,
         .width   = config.moe_intermediate,
         .input   = config.expert_latent_size});
    if (options.experts == ExpertResidency::Host) {
        order_pinned_experts(materialization, device, reader, "hy4-flash", stored_experts.pieces(),
                             options.expert_pinning);
    }
    auto backing         = artifact::materialize(
        reader, std::move(materialization), device, observer, nullptr,
        {.files_after_bytes    = options.expert_host_bytes,
         .device_shortage_hint = qwen3_5::loading::device_experts_hint(options.experts, true)});
    auto bound = qwen3_5::loading::resolve_weights(std::move(pending), backing);


    auto model = std::unique_ptr<Model>(new Model(std::move(config), std::move(weights),
                                                  std::move(bound), std::move(resources),
                                                  std::move(info), std::move(backing)));
    model->expert_residency_ = options.experts;
    model->expert_owners_    = std::move(owners);
    model->expert_banks_     = std::move(stored_experts).resolve(reader, model->backing_);
    model->engram_token_map_ = std::move(tok_map);
    model->engram_table_     = std::move(engram_src);
    if (use_bf16e4_head) { model->bf16e4_head_source_ = std::move(head_src); }
    if (!bf16_router_sources.empty()) {
        const auto& mcfg = model->config();
        const std::size_t n_total_moe =
            (mcfg.num_hidden_layers > mcfg.dense_layers)
                ? std::size_t(mcfg.num_hidden_layers - mcfg.dense_layers)
                : 0;
        const std::size_t elems = std::size_t(mcfg.num_experts) * std::size_t(mcfg.hidden_size);
        const std::size_t f32_b = elems * sizeof(float);
        const std::size_t bf16_tot = n_total_moe * elems * sizeof(__nv_bfloat16);
        device.activate_rank(0);
        cudaStream_t st = device.rank(0).stream;
        DeviceBuffer bf16_buf(bf16_tot);
        DeviceBuffer tmp_f32(f32_b);
        std::vector<char> host_f32(f32_b);
        std::vector<std::uint8_t> present(n_total_moe, 0);
        std::filesystem::path cur_path;
        std::ifstream ifs;
        for (const auto& src : bf16_router_sources) {
            if (src.moe_idx >= n_total_moe) { continue; }
            if (src.file_path != cur_path || !ifs.is_open()) {
                ifs.close();
                ifs.open(src.file_path, std::ios::binary);
                if (!ifs) {
                    throw std::runtime_error("hy4_flash: failed opening router source " +
                                             src.file_path.string());
                }
                cur_path = src.file_path;
            }
            ifs.seekg(static_cast<std::streamoff>(src.file_offset), std::ios::beg);
            ifs.read(host_f32.data(), static_cast<std::streamsize>(f32_b));
            if (!ifs) {
                throw std::runtime_error("hy4_flash: failed reading router weights for layer " +
                                         std::to_string(src.moe_idx));
            }
            if (cudaMemcpyAsync(tmp_f32.p, host_f32.data(), f32_b, cudaMemcpyHostToDevice, st) !=
                cudaSuccess) {
                throw std::runtime_error("hy4_flash: router H2D failed");
            }
            auto* dst = static_cast<__nv_bfloat16*>(bf16_buf.p) + src.moe_idx * elems;
            kernels::f32_to_bf16(static_cast<const float*>(tmp_f32.p), dst,
                                 static_cast<std::int64_t>(elems), st);
            if (ninfer::wait_for_stream(st) != cudaSuccess) {
                throw std::runtime_error("hy4_flash: router f32_to_bf16 sync failed");
            }
            present[src.moe_idx] = 1;
        }
        model->bf16_routers_        = std::move(bf16_buf);
        model->bf16_router_present_ = std::move(present);
        model->bf16_router_stride_  = elems;
        const std::size_t packed_n  = bf16_router_sources.size();
        const double saved_mib =
            (double(packed_n) * double(f32_b) - double(bf16_tot)) / 1048576.0;
        std::fprintf(stderr,
                     "hy4_flash: packed %zu/%zu MoE routers FP32->BF16 (%.1f MiB VRAM, saved %.1f MiB)\n",
                     packed_n, n_total_moe, double(bf16_tot) / 1048576.0, saved_mib);
    }
    if (!requant_sources.empty()) {
        model->dense_requant_ = DenseRequantPool::pack_all(requant_sources);
    }
#if defined(__linux__)
    if (use_mmap_embed && mmap_emb_ref) {
        const auto& part = mmap_emb_ref->binding.parts.front();
        const auto& geo  = reader.geometry(part.object);
        const std::uint64_t rb =
            geo.format == QType::BF16 ? h * 2
                                      : (h / gguf_block_shape(geo.format).elements) *
                                            gguf_block_shape(geo.format).bytes;
        const std::uint64_t total_b  = config.vocab_size * rb;
        const std::uint64_t obj_off  = artifact::object_offset(reader.directory().object(part.object));
        const std::uint64_t byte_off = (part.begin / h) * rb;
        const auto segs              = reader.segments(obj_off + byte_off, total_b);
        const auto& file_entry       = reader.directory().files.at(segs[0].file_index);
        const auto fpath             = file_entry.path ? options.artifact.parent_path() / *file_entry.path
                                                       : options.artifact;
        const int fd = ::open(fpath.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("hy4_flash: cannot open embedding file " + fpath.string());
        }
        const std::uint64_t pg       = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
        const std::uint64_t map_off  = segs[0].file_offset & ~(pg - 1);
        const std::uint64_t delta    = segs[0].file_offset - map_off;
        const std::size_t map_len    = static_cast<std::size_t>(delta + total_b);
        void* base = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(map_off));
        if (base == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("hy4_flash: mmap token_embedding failed");
        }
        (void)::madvise(base, map_len, MADV_RANDOM);
        model->mmap_embedding_.map_base  = base;
        model->mmap_embedding_.map_bytes = map_len;
        model->mmap_embedding_.data      = static_cast<const std::uint8_t*>(base) + delta;
        model->mmap_embedding_.qtype     = geo.format;
        model->mmap_embedding_.rows      = static_cast<int>(config.vocab_size);
        model->mmap_embedding_.k         = static_cast<int>(h);
        model->mmap_embedding_.row_bytes = static_cast<std::int64_t>(rb);
        model->mmap_embedding_.fd        = fd;
        std::fprintf(stderr, "hy4_flash: mmap token_embedding %.1f MiB (0 MiB VRAM, 0 MiB pinned RAM)\n",
                     double(total_b) / 1048576.0);
    }
#endif
    if (options.experts == ExpertResidency::Disk || model->expert_file_bytes() > 0) {
        for (const auto& file : reader.directory().files) {
            model->expert_files_.push_back(file.path ? options.artifact.parent_path() / *file.path
                                                     : options.artifact);
        }
    }
    return model;
}

} // namespace ninfer::models::hy4_flash
