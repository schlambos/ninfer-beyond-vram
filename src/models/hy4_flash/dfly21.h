#pragma once

// Native CUDA DFly2.1 speculative block drafter for Tencent Hy4-Flash.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/dfly21.{h,cpp},
// dfly21-adaptive.h, MIT / llama.cpp-derived) into NInfer native CUDA kernels
// and ops::gguf::vector_product with zero persistent draft KV cache and zero
// CPU-GPU index gather round-trips.

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "models/hy4_flash/bf16e4_head.h"
#include "models/hy4_flash/dfly21_rule.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::hy4_flash {

struct Dfly21Hparams {
    std::uint32_t n_embd             = 3072;
    std::uint32_t n_layer            = 5;
    std::uint32_t n_ff               = 9216;
    std::uint32_t n_head             = 32;
    std::uint32_t n_head_kv          = 1;
    std::uint32_t q_lora_rank        = 1024;
    std::uint32_t kv_lora_rank       = 512;
    std::uint32_t qk_head_dim        = 256; // qk_nope + qk_rope
    std::uint32_t v_head_dim         = 256;
    std::uint32_t rope_dim           = 64;
    std::uint32_t vocab_size         = 120832;
    float rms_norm_eps               = 1e-5F;

    std::uint32_t block_size         = 8;
    std::int32_t mask_token_id       = 120009;
    std::vector<std::int32_t> target_kv_layers;
    std::vector<std::int32_t> target_index_layers;
    std::uint32_t target_index_topk  = 2048;
    std::string mtp_fusion           = "fuse012";
    bool sample_from_anchor          = true;
    bool attn_post_proj_norm         = true;
    bool attn_causal                 = true;
    bool gated_mla                   = true;
    bool learnable_sink              = true;
    bool enable_logit_correction     = true;
    std::uint32_t lc_rank            = 128;
    std::uint32_t lc_intermediate    = 3072;
    std::uint32_t lc_num_slots       = 7;
    bool enable_confidence_head      = true;
    bool confidence_head_with_lc     = true;
};

struct Dfly21TargetMatrix {
    bool is_bf16                  = false;
    const Bf16E4Head* bf16e4      = nullptr;
    ops::gguf::GgmlType ggml      = ops::gguf::GgmlType::Q4_K;
    const void* data              = nullptr;
    const std::uint8_t* host_data = nullptr;
    int rows                      = 0;
    int k                         = 0;
    std::int64_t row_bytes        = 0;
};

struct Dfly21DraftRequest {
    Dfly21TargetMatrix token_embedding;
    Dfly21TargetMatrix output_head;
    const float* freq_sparse = nullptr;
    std::span<const __half* const> hist_caches;
    std::span<const std::int32_t* const> vis_pos;
    std::span<const std::int32_t* const> vis_count;
    const float* d_h_prev      = nullptr;
    std::int32_t anchor_token  = 0;
    std::int32_t anchor_pos    = 0;
    std::int32_t max_draft     = 7;
    std::int32_t* out_tokens   = nullptr;
    float* out_conf            = nullptr;
    cudaStream_t stream        = nullptr;
    // Optional Basalt-Ada streaming callbacks (adapted from Basalt-Ada 7b1d1064f dfly.cpp):
    // need(conf_so_far, s): return false to stop drafting before keeping slot s;
    // on_row(j, tok): fired as draft s = j - 1 lands on host so early Engram reads overlap GPU.
    std::function<bool(const float*, int)> need;
    std::function<void(int, std::int32_t)> on_row;
};

class Dfly21Drafter {
public:
    explicit Dfly21Drafter(const std::filesystem::path& gguf_path, cudaStream_t stream);
    ~Dfly21Drafter();
    Dfly21Drafter(const Dfly21Drafter&)            = delete;
    Dfly21Drafter& operator=(const Dfly21Drafter&) = delete;

    [[nodiscard]] const Dfly21Hparams& hparams() const noexcept;
    [[nodiscard]] std::uint32_t max_draft_tokens() const noexcept;
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept;

    void run_selftest(cudaStream_t stream) const;

    std::int32_t draft(const Dfly21DraftRequest& req);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::hy4_flash
