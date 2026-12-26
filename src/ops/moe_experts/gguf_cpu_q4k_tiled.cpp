// AW1 Glimmer: tiled Q4_K CPU rows (gguf_cpu_q4k_tiled.h). Built with AVX2, FMA, F16C and
// AVX-VNNI, and without floating-point contraction: every floating-point step below is the one
// gguf_expert_cpu_x86_rows.h's k_rows<GGUF_Q4_K> and rows_in_lane_order take, in their order.
#include "ops/moe_experts/gguf_cpu_q4k_tiled.h"

#include <immintrin.h>

#include <cstring>

namespace ninfer::ops {
namespace {

constexpr int kBlockBytes = 144;
constexpr int kHeader     = 16; // d, dmin, twelve bytes of 6-bit scales and minimums
#ifndef NINFER_Q4K_ROWS
#    define NINFER_Q4K_ROWS 6
#endif
#ifndef NINFER_Q4K_TOKENS
#    define NINFER_Q4K_TOKENS 3
#endif
constexpr int kRowTile    = NINFER_Q4K_ROWS;   // rows a register tile holds
constexpr int kTokenTile  = NINFER_Q4K_TOKENS; // tokens a register tile holds

inline std::uint32_t load32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float half_at(const std::uint8_t* p) {
    std::uint16_t bits;
    std::memcpy(&bits, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

inline __m256i dpbusd(__m256i sums, __m256i codes, __m256i a) {
    return _mm256_dpbusd_avx_epi32(sums, codes, a);
}

// The block's slice factors as k_rows decodes them: d * float(scale), dmin * float(minimum).
inline void factors(const std::uint8_t* block, __m256& f0, __m256& f1) {
    const std::uint32_t u0 = load32(block + 4), u1 = load32(block + 8), u2 = load32(block + 12);
    const std::uint32_t low6 = 0x3F3F3F3FU, nib = 0x0F0F0F0FU, top2 = 0x03030303U;
    const std::uint32_t sc_lo = u0 & low6, sc_hi = (u2 & nib) | (((u0 >> 6) & top2) << 4);
    const std::uint32_t m_lo = u1 & low6, m_hi = ((u2 >> 4) & nib) | (((u1 >> 6) & top2) << 4);
    const auto widen = [](std::uint32_t lo, std::uint32_t hi) {
        return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
            _mm_set_epi32(0, 0, static_cast<int>(hi), static_cast<int>(lo))));
    };
    f0 = _mm256_mul_ps(_mm256_set1_ps(half_at(block)), widen(sc_lo, sc_hi));
    f1 = _mm256_mul_ps(_mm256_set1_ps(half_at(block + 2)), widen(m_lo, m_hi));
}

// The warp butterfly over 32 lanes (four vectors of eight), as butterfly8.
inline float butterfly8(const float* lanes) {
    const __m256 l0 = _mm256_loadu_ps(lanes), l1 = _mm256_loadu_ps(lanes + 8);
    const __m256 l2 = _mm256_loadu_ps(lanes + 16), l3 = _mm256_loadu_ps(lanes + 24);
    const __m256 c  = _mm256_add_ps(_mm256_add_ps(l0, l2), _mm256_add_ps(l1, l3));
    const __m128 d  = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
    const __m128 e  = _mm_add_ps(d, _mm_movehl_ps(d, d));
    return _mm_cvtss_f32(_mm_add_ss(e, _mm_shuffle_ps(e, e, 1)));
}

// One block's slice products of `rows` rows (r0.. with stride `row_bytes`) and `tokens` tokens
// (activation vectors `a`, 256 bytes a token for this block) added into the lanes: lanes[(r *
// tokens + t) * 32 + 8 (g mod 4) + s] for slice s of block g. R rows by T tokens.
template <int R, int T>
inline void tile(const std::uint8_t* const* blocks, const __m256* f0s, const __m256* f1s,
                 const std::int8_t* const* a, const float* scale, const float* sums, int group,
                 float* const* lanes) {
    __m256i dot[R][T];
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) { dot[r][t] = _mm256_setzero_si256(); }
    }
    const __m256i low = _mm256_set1_epi8(0x0F);
    for (int j = 0; j < 4; ++j) {
        __m256i a_lo[T], a_hi[T];
        for (int t = 0; t < T; ++t) {
            a_lo[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t] + 64 * j));
            a_hi[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[t] + 64 * j + 32));
        }
        for (int r = 0; r < R; ++r) {
            const __m256i bytes =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blocks[r] + kHeader + 32 * j));
            const __m256i lo = _mm256_and_si256(bytes, low);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), low);
            for (int t = 0; t < T; ++t) {
                dot[r][t] = dpbusd(dot[r][t], lo, a_lo[t]);
                dot[r][t] = dpbusd(dot[r][t], hi, a_hi[t]);
            }
        }
    }
    const int lane = 8 * (group & 3);
    for (int r = 0; r < R; ++r) {
        const __m256 f0 = f0s[r], f1 = f1s[r];
        for (int t = 0; t < T; ++t) {
            const __m256 at      = _mm256_loadu_ps(scale + std::size_t(t) * 8);
            const __m256 vs      = _mm256_loadu_ps(sums + std::size_t(t) * 8);
            const __m256 product = _mm256_mul_ps(_mm256_mul_ps(f0, at), _mm256_cvtepi32_ps(dot[r][t]));
            const __m256 term    = _mm256_sub_ps(product, _mm256_mul_ps(f1, vs));
            float* l             = lanes[r * T + t] + lane;
            _mm256_storeu_ps(l, _mm256_add_ps(_mm256_loadu_ps(l), term));
        }
    }
}

template <int R, int T>
inline void rows_of(int rows, const std::uint8_t* const* b, const __m256* f0, const __m256* f1,
                    const std::int8_t* const* a, const float* sc, const float* vs, int g,
                    float* const* l, int n) {
    if constexpr (R > 0) {
        if (rows == R) {
            float* lr[R * T];
            for (int r = 0; r < R; ++r) {
                for (int t = 0; t < T; ++t) { lr[r * T + t] = l[r * n + t]; }
            }
            tile<R, T>(b, f0, f1, a, sc, vs, g, lr);
            return;
        }
        rows_of<R - 1, T>(rows, b, f0, f1, a, sc, vs, g, l, n);
    }
}

template <int T>
inline void tokens_of(int rows, int n, const std::uint8_t* const* b, const __m256* f0,
                      const __m256* f1, const std::int8_t* const* a, const float* sc,
                      const float* vs, int g, float* const* l) {
    if constexpr (T > 0) {
        if (n == T) { return rows_of<kRowTile, T>(rows, b, f0, f1, a, sc, vs, g, l, n); }
        tokens_of<T - 1>(rows, n, b, f0, f1, a, sc, vs, g, l);
    }
}

inline void dispatch(int rows, int n, const std::uint8_t* const* b, const __m256* f0,
                     const __m256* f1, const std::int8_t* const* a, const float* sc,
                     const float* vs, int g, float* const* l) {
    tokens_of<kTokenTile>(rows, n, b, f0, f1, a, sc, vs, g, l);
}

} // namespace

bool q4k_tiled_available() noexcept {
#if defined(__GNUC__) || defined(__clang__)
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                           __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avxvnni");
    return ok;
#else
    return false;
#endif
}

void q4k_tiled_repack(const std::uint8_t* src, std::uint8_t* dst, std::size_t blocks) noexcept {
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* in = src + b * kBlockBytes;
        std::uint8_t* out      = dst + b * kBlockBytes;
        std::memcpy(out, in, kHeader);
        const std::uint8_t* qs = in + kHeader;
        // Slice s value v: nibble (s & 1) of byte 32 (s / 2) + v.
        const auto value = [&](int s, int v) -> std::uint8_t {
            return std::uint8_t((qs[32 * (s / 2) + v] >> (4 * (s & 1))) & 15U);
        };
        // Byte vector j, lane s, byte i: low nibble value 8 j + i, high nibble 8 j + 4 + i.
        for (int j = 0; j < 4; ++j) {
            for (int s = 0; s < 8; ++s) {
                for (int i = 0; i < 4; ++i) {
                    out[kHeader + 32 * j + 4 * s + i] =
                        std::uint8_t(value(s, 8 * j + i) | (value(s, 8 * j + 4 + i) << 4));
                }
            }
        }
    }
}

void q4k_tiled_interleave(const GgufCpuActivation& x, std::int8_t* out) noexcept {
    const int k = x.k(), blocks = k / 256;
    for (int t = 0; t < x.tokens(); ++t) {
        const std::int8_t* in = x.codes(t);
        std::int8_t* o        = out + std::size_t(t) * k;
        for (int b = 0; b < blocks; ++b) {
            // Vector 2 j (low) and 2 j + 1 (high), lane s: values 8 j + i and 8 j + 4 + i of slice s.
            for (int j = 0; j < 4; ++j) {
                for (int s = 0; s < 8; ++s) {
                    std::memcpy(o + 256 * b + 64 * j + 4 * s, in + 256 * b + 32 * s + 8 * j, 4);
                    std::memcpy(o + 256 * b + 64 * j + 32 + 4 * s, in + 256 * b + 32 * s + 8 * j + 4,
                                4);
                }
            }
        }
    }
}

std::size_t q4k_tiled_scratch_floats(int tokens) noexcept {
    return std::size_t(kRowTile) * std::size_t(tokens) * 32 + 16;
}

void q4k_tiled_rows(const GgufCpuMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch) noexcept {
    const int tokens = x.tokens();
    const int k = w.k, blocks = k / 256;
    float* lanes = scratch;
    for (int r0 = row_begin; r0 < row_end; r0 += kRowTile) {
        const int rows = row_end - r0 < kRowTile ? row_end - r0 : kRowTile;
        std::memset(lanes, 0, sizeof(float) * std::size_t(rows) * std::size_t(tokens) * 32);
        for (int g = 0; g < blocks; ++g) {
            const std::uint8_t* b[kRowTile];
            __m256 f0[kRowTile], f1[kRowTile];
            for (int r = 0; r < rows; ++r) {
                b[r] = w.data + std::size_t(r0 + r) * std::size_t(w.row_bytes) +
                       std::size_t(g) * kBlockBytes;
                factors(b[r], f0[r], f1[r]);
            }
            for (int t0 = 0; t0 < tokens; t0 += kTokenTile) {
                const int n = tokens - t0 < kTokenTile ? tokens - t0 : kTokenTile;
                const std::int8_t* a[kTokenTile];
                float sc[kTokenTile * 8], vs[kTokenTile * 8];
                for (int t = 0; t < n; ++t) {
                    a[t] = codes + std::size_t(t0 + t) * k + 256 * g;
                    std::memcpy(sc + 8 * t, x.scales(t0 + t) + 8 * g, 32);
                    std::memcpy(vs + 8 * t, x.value_sums(t0 + t) + 8 * g, 32);
                }
                float* l[kRowTile * kTokenTile];
                for (int r = 0; r < rows; ++r) {
                    for (int t = 0; t < n; ++t) {
                        l[r * n + t] = lanes + (std::size_t(r) * tokens + std::size_t(t0 + t)) * 32;
                    }
                }
                dispatch(rows, n, b, f0, f1, a, sc, vs, g, l);
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int t = 0; t < tokens; ++t) {
                y[std::size_t(t) * y_stride + std::size_t(r0 + r)] =
                    butterfly8(lanes + (std::size_t(r) * tokens + std::size_t(t)) * 32);
            }
        }
    }
}

} // namespace ninfer::ops
