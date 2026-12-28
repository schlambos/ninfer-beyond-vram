#pragma once

// Hy4.1-Flash Prefill Acceleration Suite:
//  1. SweepTilePipe: double-buffered async xfer_stream + 4-thread parallel CPU memcpy +
//     BF16 h_H_all storage (NINFER_HY4_SWEEP_BF16=1, halves sweep RAM 480->240 MiB and
//     eliminates 1,512 synchronous GPU pipeline drains).
//  2. FP16 Tensor-Core Dense/SWA MLA P@V (cublasGemmEx, zero V_f32 cast; NINFER_HY4_MLA_TC_PV_F16=1).
//  3. Fused 8-warp mma.sync.m16n8k16 Sparse FlashMLA prefill (adapted from jesdga95/basalt
//     431587ab0 src/models/hy4flash/kernels/mla.cu + in-tree mla_mma_decode.cuh, MIT;
//     NINFER_HY4_MLA_SPARSE_FLASH=1) with FP16 TC batched fallback.
//  4. Fused 8-warp mma.sync.m16n8k16 FP16 Tensor-Core Indexer Scores prefill (adapted from
//     KurrynDev13/Basalt-Ada 2f75e527a, MIT; NINFER_HY4_INDEXER_TC=1).

#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "core/read_pool.h"
#include "models/hy4_flash/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::hy4_flash::prefill_opt {

// Vectorized 128-bit FP32 <-> BF16 conversion kernels for sweep tile staging.
void f32_to_bf16_vec(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void bf16_to_f32_vec(const __nv_bfloat16* src, float* dst, std::size_t count, cudaStream_t stream);

// FP16 Tensor-Core MLA prefill entry point (dense/SWA FP16 TC P@V + fused 8-warp sparse FlashMLA
// + FP16 TC sparse fallback). Returns true if handled, false to fall back to existing paths.
bool mla_attention_prefill_v2(const kernels::MlaAttentionArgs& args, cudaStream_t stream);

// Fused 8-warp FP16 Tensor-Core indexer scores for prefill (index_heads == 16, index_dim == 128).
// `max_pos` is the maximum token position in this prefill tile (e.g. prefill_pos0 + tokens - 1).
// Returns true if handled, false to fall back to scalar indexer_scores.
bool indexer_scores_prefill_tc(const kernels::IndexerScoreArgs& args, int max_pos,
                               cudaStream_t stream);

// Parallel multi-threaded memcpy using a sweep-scoped ReadPool (4 threads).
void parallel_memcpy(ReadPool* pool, void* dst, const void* src, std::size_t bytes);

// Double-buffered asynchronous host<->device hidden-state tile pipeline for prefill_sweep.
// Overlaps H2D(tile k+1) and D2H(tile k-1) + parallel CPU memcpy on a dedicated non-blocking
// copy stream with GPU compute on `compute_stream`, eliminating all per-tile GPU drains.
class SweepTilePipe {
public:
    SweepTilePipe(int total_tokens, int tile_tokens, int row_floats, bool use_bf16,
                  bool allow_async_gpu_stage);
    ~SweepTilePipe();

    SweepTilePipe(const SweepTilePipe&)            = delete;
    SweepTilePipe& operator=(const SweepTilePipe&) = delete;

    [[nodiscard]] bool is_bf16() const noexcept { return bf16_; }
    [[nodiscard]] bool is_async() const noexcept { return async_; }
    [[nodiscard]] cudaStream_t xfer_stream() const noexcept { return xfer_stream_; }
    [[nodiscard]] ReadPool* copy_pool() const noexcept { return copy_pool_.get(); }

    // Begin a new tile pass that reads h_H_all: kicks H2D for tile 0 immediately.
    void begin_read_pass(int start_t0, int end_t0);

    // Wait (GPU-side only) for tile [t0, t0+tn) H2D, load/cast into `d_h_f32`, and kick
    // async H2D for the next tile (t0 + tile_tokens) if < end_t0.
    void acquire_load(int t0, int tn, int end_t0, float* d_h_f32, cudaStream_t compute_stream);

    // Launch async store of `d_h_f32` for tile [t0, t0+tn) -> h_H_all without draining
    // `compute_stream`. Reaps the previous tile sharing the same double-buffer slot if needed.
    void launch_store(int t0, int tn, const float* d_h_f32, cudaStream_t compute_stream);

    // Complete all outstanding D2H stores into h_H_all before the next layer reads h_H_all.
    void flush_stores();

    // Wait for any in-flight H2D loads before reusing or tearing down buffers.
    void flush_loads();

private:
    void kick_h2d_slot(int slot, int t0, int tn);
    void reap_d2h_slot(int slot);

    int total_tokens_ = 0;
    int tile_tokens_  = 0;
    std::size_t row_elems_  = 0;
    std::size_t elem_bytes_ = 4;
    bool bf16_  = false;
    bool async_ = false;

    // Backing host buffer for all N tokens: N * row_elems_ * elem_bytes_ (240 MiB @ 10K BF16).
    std::vector<std::uint8_t> h_all_;

    // Double-buffered pinned host staging + GPU stage buffers (0 permanent VRAM; freed on return).
    std::unique_ptr<PinnedHostBuffer> h_in_pin_[2];
    std::unique_ptr<PinnedHostBuffer> h_out_pin_[2];
    DeviceBuffer d_in_stage_[2];
    DeviceBuffer d_out_stage_[2];

    cudaStream_t xfer_stream_ = nullptr;
    cudaEvent_t h2d_done_[2]{nullptr, nullptr};
    cudaEvent_t comp_in_done_[2]{nullptr, nullptr};
    cudaEvent_t comp_out_ready_[2]{nullptr, nullptr};
    cudaEvent_t d2h_done_[2]{nullptr, nullptr};

    bool in_slot_inflight_[2]{false, false};
    bool in_slot_comp_used_[2]{false, false};
    int in_slot_t0_[2]{-1, -1};

    bool out_slot_inflight_[2]{false, false};
    int out_slot_t0_[2]{-1, -1};
    int out_slot_tn_[2]{0, 0};

    std::unique_ptr<ReadPool> copy_pool_;
};

} // namespace ninfer::models::hy4_flash::prefill_opt
