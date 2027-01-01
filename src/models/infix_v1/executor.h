#pragma once

// The forward pass of InfiX-V1-preview over a loaded Model: one sequence per slot, prompt chunks
// and single-token decode steps. BF16 residual rows match the reference's rounding boundaries;
// keys and values live in BF16 caches (a sliding window ring for SWA blocks, a linear cache for
// full-attention blocks). Routed MXFP4 experts run through ExpertDelivery's pointer tables when
// the model keeps them off the GPU.

#include "core/device.h"
#include <cuda_bf16.h>
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/tensor.h"
#include "models/infix_v1/model.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::infix_v1 {

struct ExecutorOptions {
    std::uint32_t max_context   = 4096;
    std::uint32_t prefill_chunk = 256;
    std::uint32_t sequences     = 1;
    std::uint32_t max_logit_rows = 4;
    std::optional<std::uint64_t> expert_cache_bytes;
    std::uint64_t expert_keep_free_bytes = 256ULL << 20;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes         = 0;
    std::uint64_t workspace_bytes  = 0;
    std::uint64_t logits_bytes     = 0;
    std::uint64_t weights_bytes    = 0;
    ExpertDeliveryMemory experts{};
};

class Executor {
public:
    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    [[nodiscard]] const Model& model() const noexcept { return model_; }

    void reset(std::uint32_t sequence);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;

    // Runs up to prefill_chunk tokens (longer spans in chunks) at the sequence's next positions and
    // leaves the logits of the last `logit_rows` tokens in logits_data() (BF16 [logit_rows][vocab]).
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows);

    [[nodiscard]] const __nv_bfloat16* logits_data() const noexcept {
        return static_cast<const __nv_bfloat16*>(logits_.p);
    }
    [[nodiscard]] std::uint32_t logit_rows() const noexcept { return logit_rows_; }
    [[nodiscard]] std::uint32_t vocab() const noexcept { return int(model_.config().vocab_size); }

    void synchronize() const;
    void check_experts() const;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertDeliveryMemory expert_memory() const noexcept;
    [[nodiscard]] std::string expert_description() const;
    [[nodiscard]] const ExpertDelivery* delivery() const noexcept { return delivery_.get(); }

private:
    struct LayerCache {
        DeviceBuffer k, v;
        int slots = 0, ring = 0, window = 0;
        int kv_heads = 0, qk_dim = 0, v_dim = 0;
        std::int64_t k_head_stride = 0, k_seq_stride = 0, v_head_stride = 0, v_seq_stride = 0;
        DeviceBuffer tables; // [4][experts] pointers (device-resident experts only)
    };

    void process_chunk(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t start_pos, std::uint32_t logit_rows);
    void* alloc(std::size_t bytes);

    const Model& model_;
    DeviceContext& device_;
    ExecutorOptions options_;
    cudaStream_t stream_ = nullptr;
    void* cublas_        = nullptr;
    std::vector<std::uint32_t> positions_;
    std::vector<LayerCache> cache_;
    std::unique_ptr<WorkspaceArena> workspace_;
    std::size_t workspace_bytes_ = 0;
    std::uint64_t kv_bytes_      = 0;
    DeviceBuffer logits_;
    std::uint32_t logit_rows_    = 0;
    int max_rows_                = 0;
    DeviceBuffer d_tokens_, d_positions_, d_sequences_;
    DeviceBuffer counts_, starts_, sorted_pairs_, ids_, weights_f_;
    DeviceBuffer expert_middle_, expert_out_f32_;
    std::unique_ptr<ExpertDelivery> delivery_;
    ExpertDeliveryStats startup_stats_{};
    std::vector<DeviceBuffer> resident_tables_;
};

} // namespace ninfer::models::infix_v1
