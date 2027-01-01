#include "models/mistral5/cpu_rows_x86.h"
#include "models/mistral5/weights.h"

#include <algorithm>
#include <bit>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

// The high bytes of the IEEE halves of a block's 16 codes, times the power of two of its E8M0
// scale; the low bytes are zero. Every product of the scales kExactFirst .. kExactLast is a normal
// half. Outside them the codes stay unscaled.
constexpr int kExactFirst = 114, kExactLast = 140;

struct ScaledCodes {
    alignas(16) std::uint8_t bytes[256][16] = {};

    constexpr ScaledCodes() {
        constexpr std::uint8_t magnitudes[8] = {0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46};
        for (int scale = 0; scale < 256; ++scale) {
            const bool exact = scale >= kExactFirst && scale <= kExactLast;
            for (int code = 0; code < 8; ++code) {
                const int value        = magnitudes[code] + (exact && code ? 4 * (scale - 127) : 0);
                bytes[scale][code]     = static_cast<std::uint8_t>(value);
                bytes[scale][code + 8] = static_cast<std::uint8_t>(value | 0x80);
            }
        }
    }
};

constexpr ScaledCodes kScaledCodes;

// For one input, decode both signs with a byte shuffle before widening. F16C widens the scaled
// codes; a scale outside the exact range multiplies them in FP32. Processes two rows per pass
// to reuse the loaded activation block across both rows (bit-exact with single-row order).
void single(const CpuRowsCall& call) {
    const __m128i mask        = _mm_set1_epi8(15);
    const __m128i zero        = _mm_setzero_si128();
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    const float* const x0     = call.x[0];
    int r                     = call.begin;
    for (; r + 1 < call.end; r += 2) {
        const std::uint8_t* w0 = call.weights + std::int64_t(r) * stride;
        const std::uint8_t* w1 = w0 + stride;
        __m256 acc0[4] = {}, acc1[4] = {};
        for (int at = 0; at < call.k; at += 32, w0 += kMxfp4Block, w1 += kMxfp4Block) {
            const __m256 xv0 = _mm256_loadu_ps(x0 + at);
            const __m256 xv1 = _mm256_loadu_ps(x0 + at + 8);
            const __m256 xv2 = _mm256_loadu_ps(x0 + at + 16);
            const __m256 xv3 = _mm256_loadu_ps(x0 + at + 24);
            const auto accum = [&](const std::uint8_t* w, __m256 (&acc)[4]) {
                const __m128i values =
                    _mm_load_si128(reinterpret_cast<const __m128i*>(kScaledCodes.bytes[w[0]]));
                const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
                const __m128i lo    = _mm_shuffle_epi8(values, _mm_and_si128(codes, mask));
                const __m128i hi =
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
                const auto add = [&](const auto& scaled) {
                    acc[0] = _mm256_fmadd_ps(
                        scaled(_mm256_cvtph_ps(_mm_unpacklo_epi8(zero, lo))), xv0, acc[0]);
                    acc[2] = _mm256_fmadd_ps(
                        scaled(_mm256_cvtph_ps(_mm_unpacklo_epi8(zero, hi))), xv2, acc[2]);
                    acc[1] = _mm256_fmadd_ps(
                        scaled(_mm256_cvtph_ps(_mm_unpackhi_epi8(zero, lo))), xv1, acc[1]);
                    acc[3] = _mm256_fmadd_ps(
                        scaled(_mm256_cvtph_ps(_mm_unpackhi_epi8(zero, hi))), xv3, acc[3]);
                };
                if (w[0] >= kExactFirst && w[0] <= kExactLast) [[likely]] {
                    add([](__m256 value) { return value; });
                } else {
                    const __m256 scale = _mm256_set1_ps(block_scale(w[0]));
                    add([&](__m256 value) { return _mm256_mul_ps(value, scale); });
                }
            };
            accum(w0, acc0);
            accum(w1, acc1);
        }
        call.out[0][r]     = tree(_mm256_add_ps(acc0[0], acc0[2]), _mm256_add_ps(acc0[1], acc0[3]));
        call.out[0][r + 1] = tree(_mm256_add_ps(acc1[0], acc1[2]), _mm256_add_ps(acc1[1], acc1[3]));
    }
    for (; r < call.end; ++r) {
        const std::uint8_t* w = call.weights + std::int64_t(r) * stride;
        __m256 acc[4]         = {};
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m128i values =
                _mm_load_si128(reinterpret_cast<const __m128i*>(kScaledCodes.bytes[w[0]]));
            const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo    = _mm_shuffle_epi8(values, _mm_and_si128(codes, mask));
            const __m128i hi =
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
            const auto add = [&](const auto& scaled) {
                for (int h = 0; h < 2; ++h) {
                    const auto expand = [&](const __m128i bytes) {
                        return scaled(_mm256_cvtph_ps(h ? _mm_unpackhi_epi8(zero, bytes)
                                                        : _mm_unpacklo_epi8(zero, bytes)));
                    };
                    const float* x = x0 + at + 8 * h;
                    acc[h]         = _mm256_fmadd_ps(expand(lo), _mm256_loadu_ps(x), acc[h]);
                    acc[2 + h]     = _mm256_fmadd_ps(expand(hi), _mm256_loadu_ps(x + 16), acc[2 + h]);
                }
            };
            if (w[0] >= kExactFirst && w[0] <= kExactLast) [[likely]] {
                add([](__m256 value) { return value; });
            } else {
                const __m256 scale = _mm256_set1_ps(block_scale(w[0]));
                add([&](__m256 value) { return _mm256_mul_ps(value, scale); });
            }
        }
        call.out[0][r] = tree(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
    }
    for (int i = call.begin; i < call.end; i += 8) {
        __m256 x = _mm256_loadu_ps(call.out[0] + i);
        if (call.activate) { x = clamped_relu2(x); }
        _mm256_storeu_ps(call.out[0] + i, to_bf16(x));
    }
}

template <int C>
void run(const CpuRowsCall& call) {
    const __m128i mask = _mm_set1_epi8(15);
    const __m128i zero = _mm_setzero_si128();
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[C][4];
        for (auto& lanes : acc) {
            for (auto& lane : lanes) { lane = _mm256_setzero_ps(); }
        }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m128i values =
                _mm_load_si128(reinterpret_cast<const __m128i*>(kScaledCodes.bytes[w[0]]));
            const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo    = _mm_shuffle_epi8(values, _mm_and_si128(codes, mask));
            const __m128i hi =
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
            const auto add = [&](const auto& scaled) {
                for (int h = 0; h < 2; ++h) {
                    const __m256 wlo = scaled(_mm256_cvtph_ps(
                        h ? _mm_unpackhi_epi8(zero, lo) : _mm_unpacklo_epi8(zero, lo)));
                    const __m256 whi = scaled(_mm256_cvtph_ps(
                        h ? _mm_unpackhi_epi8(zero, hi) : _mm_unpacklo_epi8(zero, hi)));
                    for (int c = 0; c < C; ++c) {
                        const float* x = call.x[c] + at + 8 * h;
                        acc[c][h]      = _mm256_fmadd_ps(wlo, _mm256_loadu_ps(x), acc[c][h]);
                        acc[c][2 + h]  = _mm256_fmadd_ps(whi, _mm256_loadu_ps(x + 16), acc[c][2 + h]);
                    }
                }
            };
            if (w[0] >= kExactFirst && w[0] <= kExactLast) [[likely]] {
                add([](__m256 value) { return value; });
            } else {
                const __m256 scale = _mm256_set1_ps(block_scale(w[0]));
                add([&](__m256 value) { return _mm256_mul_ps(value, scale); });
            }
        }
        for (int c = 0; c < C; ++c) {
            sums[c] =
                tree(_mm256_add_ps(acc[c][0], acc[c][2]), _mm256_add_ps(acc[c][1], acc[c][3]));
        }
    });
}

} // namespace

// cpu_rows_scalar's sums by column: lane j of the 32 takes column j of every block, for all the
// rows of a tile at once.
void cpu_tiles_avx2(const CpuRowsCall& call) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, -128, -72, -68, -66, -64, -62, -60, -58));
    const __m256i mask   = _mm256_set1_epi8(15), none = _mm256_setzero_si256();
    // Spans of eight rows; the blocks a tile's reads are prefetched ahead.
    constexpr int kSpans = kDownTile / 8, kReach = 6, kTileBlock = kDownTile * kMxfp4Block;
    const int blocks     = call.k / 32;
    alignas(32) float acc[32][kDownTile];
    alignas(32) float scales[kDownTile];
    if (call.columns == 2 && blocks <= 256) {
        // Single-sweep fused NT==2 sparse down-projection: reads each shared active w2 block
        // from DDR5 once for both tokens (bit-exact with sequential per-column accumulation).
        std::uint32_t act0[256], act1[256], act_or[256];
        const float* x0 = call.x[0];
        const float* x1 = call.x[1];
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t b0 = 0, b1 = 0;
            for (int i = 0; i < 4; ++i) {
                b0 |= std::uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(
                          _mm256_loadu_ps(x0 + 32 * b + 8 * i), _mm256_setzero_ps(), _CMP_NEQ_UQ)))
                      << (8 * i);
                b1 |= std::uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(
                          _mm256_loadu_ps(x1 + 32 * b + 8 * i), _mm256_setzero_ps(), _CMP_NEQ_UQ)))
                      << (8 * i);
            }
            act0[b]   = b0;
            act1[b]   = b1;
            act_or[b] = b0 | b1;
        }
        alignas(32) float acc0[32][kDownTile];
        alignas(32) float acc1[32][kDownTile];
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
            for (auto& lane : acc0) { std::fill_n(lane, kDownTile, 0.F); }
            for (auto& lane : acc1) { std::fill_n(lane, kDownTile, 0.F); }
            for (int b = 0; b < blocks; ++b) {
                if (b + kReach < blocks || first + kDownTile < call.end) {
                    const auto* next = tile + std::int64_t(b + kReach) * kTileBlock;
                    _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                    for (std::uint32_t m = act_or[(b + kReach) % blocks]; m; m &= m - 1) {
                        const auto* codes =
                            next + kDownTile + std::countr_zero(m) * (kDownTile / 2);
                        _mm_prefetch(reinterpret_cast<const char*>(codes), _MM_HINT_T0);
                    }
                }
                const std::uint32_t m_all = act_or[b];
                if (!m_all) { continue; }
                const std::uint8_t* block = tile + std::int64_t(b) * kTileBlock;
                for (int s = 0; s < kSpans; ++s) {
                    const __m256i e = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block + 8 * s)));
                    const __m256i zero = _mm256_and_si256(_mm256_cmpeq_epi32(e, none),
                                                          _mm256_set1_epi32(0x00400000));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(scales + 8 * s),
                                       _mm256_or_si256(_mm256_slli_epi32(e, 23), zero));
                }
                const std::uint32_t m0 = act0[b], m1 = act1[b];
                for (std::uint32_t m = m_all; m; m &= m - 1) {
                    const int j      = std::countr_zero(m);
                    const bool do0   = (m0 & (1U << j)) != 0;
                    const bool do1   = (m1 & (1U << j)) != 0;
                    const __m256 in0 = do0 ? _mm256_set1_ps(x0[32 * b + j]) : _mm256_setzero_ps();
                    const __m256 in1 = do1 ? _mm256_set1_ps(x1[32 * b + j]) : _mm256_setzero_ps();
                    float* sum0      = acc0[j];
                    float* sum1      = acc1[j];
                    const __m256i w  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                        block + kDownTile + j * (kDownTile / 2)));
                    const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(w, mask));
                    const __m256i hi = _mm256_shuffle_epi8(
                        values, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask));
                    const auto add = [&](__m128i halves, int span) {
                        const __m256 v = _mm256_mul_ps(_mm256_cvtph_ps(halves),
                                                       _mm256_load_ps(scales + 8 * span));
                        if (do0) {
                            _mm256_store_ps(sum0 + 8 * span,
                                            _mm256_fmadd_ps(v, in0, _mm256_load_ps(sum0 + 8 * span)));
                        }
                        if (do1) {
                            _mm256_store_ps(sum1 + 8 * span,
                                            _mm256_fmadd_ps(v, in1, _mm256_load_ps(sum1 + 8 * span)));
                        }
                    };
                    const __m256i spans[2] = {_mm256_unpacklo_epi32(lo, hi),
                                              _mm256_unpackhi_epi32(lo, hi)};
                    for (int i = 0; i < 2; ++i) {
                        const __m256i even = _mm256_unpacklo_epi8(none, spans[i]);
                        const __m256i odd  = _mm256_unpackhi_epi8(none, spans[i]);
                        add(_mm256_castsi256_si128(even), 2 * i);
                        add(_mm256_castsi256_si128(odd), 2 * i + 1);
                        add(_mm256_extracti128_si256(even, 1), 4 + 2 * i);
                        add(_mm256_extracti128_si256(odd, 1), 5 + 2 * i);
                    }
                }
            }
            for (int s = 0; s < kSpans; ++s) {
                __m256 l0[32], l1[32];
                for (int j = 0; j < 32; ++j) {
                    l0[j] = _mm256_load_ps(acc0[j] + 8 * s);
                    l1[j] = _mm256_load_ps(acc1[j] + 8 * s);
                }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        l0[j] = n == 16 ? _mm256_add_ps(l0[j], l0[j + 16])
                                        : _mm256_add_ps(l0[2 * j], l0[2 * j + 1]);
                        l1[j] = n == 16 ? _mm256_add_ps(l1[j], l1[j + 16])
                                        : _mm256_add_ps(l1[2 * j], l1[2 * j + 1]);
                    }
                }
                _mm256_storeu_ps(call.out[0] + first + 8 * s, to_bf16(l0[0]));
                _mm256_storeu_ps(call.out[1] + first + 8 * s, to_bf16(l1[0]));
            }
        }
        return;
    }
    std::uint32_t active_stack[256];
    std::vector<std::uint32_t> active_heap;
    std::uint32_t* active = active_stack;
    if (blocks > 256) {
        active_heap.resize(static_cast<std::size_t>(blocks));
        active = active_heap.data();
    }
    for (int c = 0; c < call.columns; ++c) {
        const float* x = call.x[c];
        for (int b = 0; b < blocks; ++b) {
            std::uint32_t bits = 0;
            for (int i = 0; i < 4; ++i) {
                bits |= std::uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(
                            _mm256_loadu_ps(x + 32 * b + 8 * i), _mm256_setzero_ps(), _CMP_NEQ_UQ)))
                        << (8 * i);
            }
            active[b] = bits;
        }
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
            for (auto& lane : acc) { std::fill_n(lane, kDownTile, 0.F); }
            for (int b = 0; b < blocks; ++b) {
                if (b + kReach < blocks || first + kDownTile < call.end) { // the next tile follows
                    const auto* next = tile + std::int64_t(b + kReach) * kTileBlock;
                    _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                    for (std::uint32_t m = active[(b + kReach) % blocks]; m; m &= m - 1) {
                        const auto* codes =
                            next + kDownTile + std::countr_zero(m) * (kDownTile / 2);
                        _mm_prefetch(reinterpret_cast<const char*>(codes), _MM_HINT_T0);
                    }
                }
                if (!active[b]) { continue; }
                const std::uint8_t* block = tile + std::int64_t(b) * kTileBlock;
                for (int s = 0; s < kSpans; ++s) {
                    const __m256i e = _mm256_cvtepu8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block + 8 * s)));
                    // The power of two of an exponent byte; byte 0 is the subnormal 2^-127.
                    const __m256i zero = _mm256_and_si256(_mm256_cmpeq_epi32(e, none),
                                                          _mm256_set1_epi32(0x00400000));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(scales + 8 * s),
                                       _mm256_or_si256(_mm256_slli_epi32(e, 23), zero));
                }
                for (std::uint32_t m = active[b]; m; m &= m - 1) {
                    const int j      = std::countr_zero(m);
                    const __m256 in  = _mm256_set1_ps(x[32 * b + j]);
                    float* sum       = acc[j];
                    const __m256i w  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                        block + kDownTile + j * (kDownTile / 2)));
                    const __m256i lo = _mm256_shuffle_epi8(values, _mm256_and_si256(w, mask));
                    const __m256i hi = _mm256_shuffle_epi8(
                        values, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask));
                    const auto add = [&](__m128i halves, int span) {
                        const __m256 v = _mm256_mul_ps(_mm256_cvtph_ps(halves),
                                                       _mm256_load_ps(scales + 8 * span));
                        _mm256_store_ps(sum + 8 * span,
                                        _mm256_fmadd_ps(v, in, _mm256_load_ps(sum + 8 * span)));
                    };
                    const __m256i spans[2] = {_mm256_unpacklo_epi32(lo, hi),
                                              _mm256_unpackhi_epi32(lo, hi)};
                    for (int i = 0; i < 2; ++i) {
                        const __m256i even = _mm256_unpacklo_epi8(none, spans[i]);
                        const __m256i odd  = _mm256_unpackhi_epi8(none, spans[i]);
                        add(_mm256_castsi256_si128(even), 2 * i);
                        add(_mm256_castsi256_si128(odd), 2 * i + 1);
                        add(_mm256_extracti128_si256(even, 1), 4 + 2 * i);
                        add(_mm256_extracti128_si256(odd, 1), 5 + 2 * i);
                    }
                }
            }
            for (int s = 0; s < kSpans; ++s) { // cpu_rows_scalar's tree, eight rows at a time
                __m256 lane[32];
                for (int j = 0; j < 32; ++j) { lane[j] = _mm256_load_ps(acc[j] + 8 * s); }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? _mm256_add_ps(lane[j], lane[j + 16])
                                          : _mm256_add_ps(lane[2 * j], lane[2 * j + 1]);
                    }
                }
                _mm256_storeu_ps(call.out[c] + first + 8 * s, to_bf16(lane[0]));
            }
        }
    }
}

void cpu_rows_avx2(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return single(call);
    case 2:
        return run<2>(call);
    case 3:
        return run<3>(call);
    default:
        return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
