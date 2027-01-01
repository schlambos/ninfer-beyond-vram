// AVX-VNNI + 32 KiB uint8 codebook LUT integer sums for STQ3/4/5 (15-bit window, 1 weight/window).
// Bit-for-bit identical to sums_scalar and sums_avx2:
//   sum_j code(W)[r][j] * x[j] = sum_j (code(W)[r][j] + 128) * x[j] - 128 * sum_j x[j]
// using vpdpbusd (32 uint8 x int8 MACs per instruction) on int8 activations.
#include "ops/moe_experts/stq_expert_cpu.h"

#include <orbitquant/stq.h>
#include <orbitquant/stq_format.h>

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>

namespace ninfer::ops::stq_cpu_detail {
namespace {

namespace orbit = orbitquant::stq;

#if defined(_MSC_VER)
#    define NINFER_STQ_VNNI_INLINE __forceinline
#else
#    define NINFER_STQ_VNNI_INLINE [[gnu::always_inline]] inline
#endif

constexpr int kSteps   = 16;
constexpr int kOutputs = 8;
constexpr int kColumns = 4;

struct Windows {
    alignas(32) std::uint8_t pair[32]{};
    alignas(32) std::uint8_t third[32]{};
    alignas(32) std::uint16_t shift[16]{};
};

constexpr Windows make_windows(const orbit::Format& format, int first) {
    Windows out;
    const auto byte = [&](int at) { return static_cast<std::uint8_t>((first + at) ^ 3); };
    for (int step = 0; step < kSteps; ++step) {
        const int start = format.end(step), at = start / 8, shift = start % 8;
        out.pair[2 * step]      = byte(at + 1);
        out.pair[2 * step + 1]  = byte(at);
        out.third[2 * step]     = 0x80;
        out.third[2 * step + 1] = shift == 0 ? std::uint8_t(0x80) : byte(at + 2);
        out.shift[step]         = static_cast<std::uint16_t>(1 << shift);
    }
    return out;
}

NINFER_STQ_VNNI_INLINE __m256i windows_of(__m256i bytes, const Windows& at) {
    const __m256i shift = _mm256_load_si256(reinterpret_cast<const __m256i*>(at.shift));
    const __m256i pair =
        _mm256_shuffle_epi8(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(at.pair)));
    const __m256i third =
        _mm256_shuffle_epi8(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(at.third)));
    return _mm256_or_si256(_mm256_mullo_epi16(pair, shift), _mm256_mulhi_epu16(third, shift));
}

NINFER_STQ_VNNI_INLINE __m128i first_bytes(const std::uint8_t* tile, int tile_bytes) {
    return _mm_alignr_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + tile_bytes - 16)), 12);
}

struct Load {
    int from = 0;
    Windows windows{};
};

template <int kBits>
struct Tile {
    static constexpr orbit::Format kFormat = orbit::format(kBits);
    static constexpr int kGroupBytes       = kFormat.end(kSteps - 1) / 8;
    static constexpr int kGroups           = kFormat.steps() / kSteps;

    static constexpr std::array<Load, kGroups> kLoads = [] {
        std::array<Load, kGroups> out{};
        for (int group = 0; group < kGroups; ++group) {
            const int begin = group * kGroupBytes - 2;
            const int from  = std::min(begin / 4 * 4, kFormat.tile_bytes() - 16);
            out[std::size_t(group)] = group == 0 ? Load{0, make_windows(kFormat, 2)}
                                                 : Load{from, make_windows(kFormat, begin - from)};
        }
        return out;
    }();

    NINFER_STQ_VNNI_INLINE static __m256i group_windows(const std::uint8_t* tile, int group) {
        const Load& load = kLoads[std::size_t(group)];
        const __m128i bytes =
            group == 0 ? first_bytes(tile, kFormat.tile_bytes())
                       : _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + load.from));
        const __m256i w = windows_of(_mm256_broadcastsi128_si256(bytes), load.windows);
        return _mm256_and_si256(w, _mm256_set1_epi16(0x7FFF));
    }

    static constexpr int tile_bytes() { return kFormat.tile_bytes(); }
};

NINFER_STQ_VNNI_INLINE __m256i gather8_u8(const int* lut, __m256i idx32) {
    return _mm256_and_si256(_mm256_i32gather_epi32(lut, idx32, 1), _mm256_set1_epi32(0xFF));
}

template <int kTokens, int kBits>
void sums_vnni(const std::uint8_t* tiles, const StqCpuActivation& x, int t, std::int32_t* out,
               const std::uint8_t* lut_u8) {
    const int count = x.k() / orbit::kTile;
    const int* lut  = reinterpret_cast<const int*>(lut_u8);
    const std::int8_t* inputs[kTokens];
    for (int i = 0; i < kTokens; ++i) { inputs[i] = x.codes_i8(t + i); }

    constexpr int kAtChunk = 64;
    __m256i acc[kOutputs][kTokens];
    for (int o = 0; o < kOutputs; ++o) {
        for (int i = 0; i < kTokens; ++i) { acc[o][i] = _mm256_setzero_si256(); }
    }
    for (int at0 = 0; at0 < count; at0 += kAtChunk) {
        const int at1 = std::min(at0 + kAtChunk, count);
        for (int o = 0; o < kOutputs; ++o) {
            __m256i sum[kTokens];
            for (int i = 0; i < kTokens; ++i) { sum[i] = acc[o][i]; }
            const std::uint8_t* tile = tiles + std::size_t(at0) * Tile<kBits>::tile_bytes();
            for (int at = at0; at < at1; ++at, tile += Tile<kBits>::tile_bytes()) {
                const __m256i w0 = Tile<kBits>::group_windows(tile, 2 * o);
                const __m256i w1 = Tile<kBits>::group_windows(tile, 2 * o + 1);
                const __m256i g0 = gather8_u8(lut, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(w0)));
                const __m256i g1 = gather8_u8(lut, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(w0, 1)));
                const __m256i g2 = gather8_u8(lut, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(w1)));
                const __m256i g3 = gather8_u8(lut, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(w1, 1)));
                const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(g0, g1), 0xD8);
                const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(g2, g3), 0xD8);
                const __m256i u8w = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
                for (int i = 0; i < kTokens; ++i) {
                    const __m256i xv =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inputs[i] + 32 * at));
                    sum[i] = _mm256_dpbusd_avx_epi32(sum[i], u8w, xv);
                }
            }
            for (int i = 0; i < kTokens; ++i) { acc[o][i] = sum[i]; }
        }
    }
    for (int o = 0; o < kOutputs; ++o) {
        for (int i = 0; i < kTokens; ++i) {
            // Lanes 0,2,4,6 belong to output o; lanes 1,3,5,7 belong to output o + 8.
            const __m128i four =
                _mm_add_epi32(_mm256_castsi256_si128(acc[o][i]), _mm256_extracti128_si256(acc[o][i], 1));
            const __m128i two = _mm_add_epi32(four, _mm_srli_si128(four, 8));
            out[(t + i) * orbit::kTile + o]     = _mm_cvtsi128_si32(two) - x.bias_lo(t + i);
            out[(t + i) * orbit::kTile + o + 8] = _mm_extract_epi32(two, 1) - x.bias_hi(t + i);
        }
    }
}

template <int kBits>
void run_vnni(int width, const std::uint8_t* tiles, const StqCpuActivation& x, std::int32_t* out) {
    const std::uint8_t* lut = window_u8_lut(width);
    int t                   = 0;
    for (; t + 8 <= x.tokens(); t += 8) { sums_vnni<8, kBits>(tiles, x, t, out, lut); }
    for (; t + kColumns <= x.tokens(); t += kColumns) {
        sums_vnni<kColumns, kBits>(tiles, x, t, out, lut);
    }
    for (; t + 2 <= x.tokens(); t += 2) { sums_vnni<2, kBits>(tiles, x, t, out, lut); }
    if (t < x.tokens()) { sums_vnni<1, kBits>(tiles, x, t, out, lut); }
}

} // namespace

Sums sums_avx_vnni(int width) {
    switch (width) {
    case 3: return run_vnni<3>;
    case 4: return run_vnni<4>;
    case 5: return run_vnni<5>;
    default: return sums_avx2(width);
    }
}

} // namespace ninfer::ops::stq_cpu_detail
