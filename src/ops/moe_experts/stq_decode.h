#pragma once

// The MoE of a decode or verification call over OrbitQuant's STQ experts in few launches: the STQ
// side of the decode form in ninfer/ops/moe_experts.h, whose arithmetic is that of the separate
// kernels (stq_rows.h) bit for bit.
//
//   open    the tokens' inputs in the experts' bases, INT8 (beside the caller's routing)
//   up      silu(gate) * up of every routed pair and of the shared expert: a launch for the rows,
//           which also lists the experts of the call, no sort
//   down    the middles, activated, rotated and quantized in one launch, then the down rows of
//           every pair, weighted and summed where they are computed, with the shared expert and y
//
// A block of the down kernel computes 16 rows of y for the whole call.

#include "core/arena.h"
#include "core/streaming_expert_sync.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kStqDecodeTokens = 8;
inline constexpr std::int32_t kStqDecodeTop    = 16;

// Whether the kernels take these experts: widths with decoders of their own and middles in a basis
// without an activation codebook.
[[nodiscard]] bool stq_decode_supported(const GgufMoeWeights& banks, std::int32_t width,
                                        std::int32_t tokens);
// Down-only support check for native mixed (GGUF gate_up, STQ down) layers.
[[nodiscard]] bool stq_decode_down_supported(const GgufMoeWeights& banks, std::int32_t width,
                                             std::int32_t tokens);
// Pointer to the FP32 [pairs][2*width] gate_up plane inside state.stq.
[[nodiscard]] float* stq_decode_plane(const GgufMoeDecode& state);
// Whether they also take the shared expert of banks.stq.
[[nodiscard]] bool stq_decode_shared_supported(const GgufMoeWeights& banks, std::int32_t width);

// Bytes of the call's state, which lies in the caller's workspace from open to down.
[[nodiscard]] std::size_t stq_decode_state_bytes(std::int32_t hidden, std::int32_t width,
                                                 std::int32_t tokens, std::int32_t top);

// state.stq holds the call's memory from here on.
void stq_decode_open(GgufMoeDecode& state, const Tensor& m, const GgufMoeWeights& banks,
                     WorkspaceArena& workspace, cudaStream_t stream);
void stq_decode_open_bf16(const GgufMoeDecode& state, const void* x_bf16,
                          const GgufMoeWeights& banks, cudaStream_t stream);
// The rows of the pairs with an id, through `banks`; `shared`: and the shared expert's. `missing`:
// a second stage, whose slots without an id keep what the first one listed.
void stq_decode_up(const GgufMoeDecode& state, const std::int32_t* ids, const GgufMoeWeights& banks,
                   bool shared, bool missing, cudaStream_t stream, bool gated = true,
                   const std::int8_t* pre_codes = nullptr, const float* pre_scales = nullptr,
                   bool norm_offsets = true, float* out_override = nullptr);

struct StqStreamSync {
    ninfer::streaming::StreamLayerCtrl* ctrl    = nullptr;
    ninfer::streaming::StreamHostRetire* retire = nullptr;
    const std::uint32_t* d_sequence             = nullptr;
    const std::int32_t* missing_experts         = nullptr; // [1 + M]
    int layer_idx                               = 0;
};

// GPU-driven VRAM-signaled persistent 82-CTA STQ gate_up consumer (Direction 1 & 4):
// polls d_tables_ready and d_gu_ready[e] == seq with __ldcs streaming weight loads.
// When out_override != nullptr (mixed STQ gate_up + GGUF down), writes FP32 [pairs][2*width]
// directly to out_override without touching STQ records/down tables.
void stq_decode_up_streaming(const GgufMoeDecode& state, const std::int32_t* ids,
                             const GgufMoeWeights& banks, const StqStreamSync& sync,
                             cudaStream_t stream, bool gated = true,
                             const std::int8_t* pre_codes = nullptr,
                             const float* pre_scales = nullptr, bool norm_offsets = true,
                             float* out_override = nullptr);

struct StqDecodeSum {
    const std::int32_t* ids         = nullptr; // of the first stage and of a second one
    const std::int32_t* missing_ids = nullptr;
    const float* weights            = nullptr; // [tokens][top]
    const float* shared             = nullptr; // [tokens], with the shared expert
    // Rows computed elsewhere, FP32 [count][hidden], with their pairs.
    const float* products             = nullptr;
    const std::int32_t* product_pairs = nullptr;
    const std::int32_t* product_count = nullptr;
    // One of the three: FP32 y, 2^-32 fixed-point sum, or BF16 per-pair rows [pairs][hidden].
    float* y                  = nullptr;
    unsigned long long* fixed = nullptr;
    void* products_bf16       = nullptr;
    // Optional Hy4.1 clamped SwiGLU limit (0 = unclamped) and non-gated ClampedReLU2 (Mistral 5).
    float swiglu_limit = 0.0F;
    bool gated         = true;
};

void stq_decode_down(const GgufMoeDecode& state, const GgufMoeWeights& banks,
                     const StqDecodeSum& sum, cudaStream_t stream);

// GPU-driven VRAM-signaled STQ down consumer: processes cached experts first, then dynamically
// consumes missing experts as d_dn_ready[e] == seq arrives (with __ldcs streaming loads), and
// posts single 4B st_release_sys_u32(&sync.retire->h_retired_epoch[layer_idx], seq) on finish.
void stq_decode_down_streaming(const GgufMoeDecode& state, const GgufMoeWeights& banks,
                               const StqDecodeSum& sum, const StqStreamSync& sync,
                               cudaStream_t stream);

// Native mixed (GGUF gate_up, STQ down) fast narrow path: populates STQ records from
// sum.ids (cached) and sum.missing_ids (missing) after GGUF gate_up filled stq_decode_plane(state),
// then runs stq_decode_middle + stq_decode_down (or stq_decode_down_streaming if sync != nullptr).
void stq_decode_down_from_plane(const GgufMoeDecode& state, const GgufMoeWeights& banks,
                                const StqDecodeSum& sum, const StqStreamSync* sync,
                                bool norm_offsets, cudaStream_t stream);

} // namespace ninfer::ops::detail
