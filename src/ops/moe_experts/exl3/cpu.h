// Minimal host/device constants of ExLlamaV3\x27s EXL3 mul1 format used by the ported kernels.
// Trellis layout, mul1 codebook and tile order: ExLlamaV3 (commit bd1f519172406a9560bd5c90e61000691bb69a07,
// MIT, Copyright (c) 2025 Turboderp); kernels adapted from Basalt-4090 (MIT, gdwrd), see THIRD_PARTY notices.
#pragma once
#include <cstddef>
#include <cstdint>
namespace ninfer::ops::exl3_kernels::cpu {
inline constexpr int kExl3TypeBase = 160;
inline constexpr int kExl3Had = 128;
inline constexpr int kExl3MaxN = 8192;
inline constexpr int kExl3MaxTokens = 8;
inline constexpr uint32_t kExl3Mul1 = 0x83DCD12Du;
inline constexpr float kExl3KInv = 0.00676727294921875f;
inline constexpr float kExl3KBias = -10.3828125f;
inline constexpr float kExl3Offset = -0.0018157958984375f;
inline constexpr float kExl3MinAmax = 0x1p-100f;
inline bool exl3_supported(int type) noexcept {
    if (type < kExl3TypeBase + 2 || type > kExl3TypeBase + 16) return false;
    const int k2 = type - kExl3TypeBase;
    return k2 % 2 == 0 || k2 <= 7;
}
inline int exl3_k2(int type) noexcept { return exl3_supported(type) ? type - kExl3TypeBase : 0; }
inline size_t exl3_matrix_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    return (size_t) (n_in * n_out * exl3_k2(type) / 16);
}
inline size_t exl3_vec_bytes(int64_t n_embd, int64_t n_ff) noexcept {
    return (size_t) (4 * (n_embd + n_ff));
}
}
