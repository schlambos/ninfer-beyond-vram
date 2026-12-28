// AW1 Glimmer M3: the tiled Q4_K CPU rows over a lossless compact execution view
// (gguf_cpu_q4k_tiled.h). Built with AVX2, FMA, F16C and AVX-VNNI, and without floating-point
// contraction: every floating-point step below is the one gguf_expert_cpu_x86_rows.h's
// k_rows<GGUF_Q4_K> and rows_in_lane_order take, in their order.
#include "ops/moe_experts/gguf_cpu_q4k_tiled.h"

#include <immintrin.h>

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr int kBlockBytes = 144;
constexpr int kHeader     = 16; // d, dmin, twelve bytes of 6-bit scales and minimums
constexpr int kCodes      = 128;
#ifndef NINFER_Q4K_ROWS
#    define NINFER_Q4K_ROWS 6
#endif
#ifndef NINFER_Q4K_TOKENS
#    define NINFER_Q4K_TOKENS 3
#endif
constexpr int kRowTile   = NINFER_Q4K_ROWS;   // rows a register tile holds
constexpr int kTokenTile = NINFER_Q4K_TOKENS; // tokens a register tile holds
constexpr int kPanel     = Q4KTiledMatrix::panel;

inline std::uint32_t load32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline std::uint16_t load16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float half_at(const std::uint8_t* p) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(load16(p)))));
}

inline __m256i dpbusd(__m256i sums, __m256i codes, __m256i a) {
    return _mm256_dpbusd_avx_epi32(sums, codes, a);
}

// The eight unpacked 6-bit scales and minimums of a stored header.
inline void unpack_scales(const std::uint8_t* block, int sc[8], int m[8]) noexcept {
    const std::uint32_t u0 = load32(block + 4), u1 = load32(block + 8), u2 = load32(block + 12);
    const std::uint32_t low6 = 0x3F3F3F3FU, nib = 0x0F0F0F0FU, top2 = 0x03030303U;
    const std::uint32_t sc_lo = u0 & low6, sc_hi = (u2 & nib) | (((u0 >> 6) & top2) << 4);
    const std::uint32_t m_lo = u1 & low6, m_hi = ((u2 >> 4) & nib) | (((u1 >> 6) & top2) << 4);
    for (int i = 0; i < 4; ++i) {
        sc[i]     = int((sc_lo >> (8 * i)) & 0xFFU);
        sc[i + 4] = int((sc_hi >> (8 * i)) & 0xFFU);
        m[i]      = int((m_lo >> (8 * i)) & 0xFFU);
        m[i + 4]  = int((m_hi >> (8 * i)) & 0xFFU);
    }
}

inline bool uniform(const std::uint8_t* block, int& sc, int& m) noexcept {
    int s[8], mm[8];
    unpack_scales(block, s, mm);
    for (int i = 1; i < 8; ++i) {
        if (s[i] != s[0] || mm[i] != mm[0]) { return false; }
    }
    sc = s[0];
    m  = mm[0];
    return true;
}

// The stored twelve packed bytes of a uniform block's (sc, m): bytes 4..7 and 8..11 hold each
// value's low six bits and the top two bits of the value four places on, bytes 12..15 the low
// nibbles of the scale and of the minimum four places on.
inline void pack_uniform(std::uint8_t* header, int sc, int m) noexcept {
    const std::uint32_t s = std::uint32_t(sc) & 0x3FU, mm = std::uint32_t(m) & 0x3FU;
    const std::uint32_t u0 = (s | ((s >> 4) << 6)) * 0x01010101U;
    const std::uint32_t u1 = (mm | ((mm >> 4) << 6)) * 0x01010101U;
    const std::uint32_t u2 = ((s & 0x0FU) | ((mm & 0x0FU) << 4)) * 0x01010101U;
    std::memcpy(header + 4, &u0, 4);
    std::memcpy(header + 8, &u1, 4);
    std::memcpy(header + 12, &u2, 4);
}

// The block's slice factors as k_rows decodes them: d * float(scale), dmin * float(minimum).
inline void factors_stored(const std::uint8_t* header, __m256& f0, __m256& f1) noexcept {
    const std::uint32_t u0 = load32(header + 4), u1 = load32(header + 8), u2 = load32(header + 12);
    const std::uint32_t low6 = 0x3F3F3F3FU, nib = 0x0F0F0F0FU, top2 = 0x03030303U;
    const std::uint32_t sc_lo = u0 & low6, sc_hi = (u2 & nib) | (((u0 >> 6) & top2) << 4);
    const std::uint32_t m_lo = u1 & low6, m_hi = ((u2 >> 4) & nib) | (((u1 >> 6) & top2) << 4);
    const auto widen = [](std::uint32_t lo, std::uint32_t hi) {
        return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
            _mm_set_epi32(0, 0, static_cast<int>(hi), static_cast<int>(lo))));
    };
    f0 = _mm256_mul_ps(_mm256_set1_ps(half_at(header)), widen(sc_lo, sc_hi));
    f1 = _mm256_mul_ps(_mm256_set1_ps(half_at(header + 2)), widen(m_lo, m_hi));
}

// A uniform block's factors: the broadcast of what factors_stored's eight lanes hold.
inline void factors_uniform(float d, float dmin, int sc, int m, __m256& f0, __m256& f1) noexcept {
    f0 = _mm256_set1_ps(d * float(sc));
    f1 = _mm256_set1_ps(dmin * float(m));
}

inline void factors(const Q4KTiledMatrix& w, const std::uint8_t* meta, __m256& f0,
                    __m256& f1) noexcept {
    switch (w.layout) {
    case Q4KTiledLayout::Interleaved144:
    case Q4KTiledLayout::Split144:
        factors_stored(meta, f0, f1);
        return;
    case Q4KTiledLayout::Split136: {
        float a, b;
        std::memcpy(&a, meta, 4);
        std::memcpy(&b, meta + 4, 4);
        f0 = _mm256_set1_ps(a);
        f1 = _mm256_set1_ps(b);
        return;
    }
    case Q4KTiledLayout::Split134:
        factors_uniform(half_at(meta), half_at(meta + 2), int(meta[4]), int(meta[5]), f0, f1);
        return;
    case Q4KTiledLayout::Split132: {
        const std::uint32_t tuple = w.table[load16(meta + 2)];
        const std::uint8_t d_bits[2] = {meta[0], std::uint8_t(tuple >> 24)};
        const std::uint8_t m_bits[2] = {meta[1], std::uint8_t(tuple >> 16)};
        factors_uniform(half_at(d_bits), half_at(m_bits), int((tuple >> 8) & 0xFFU),
                        int(tuple & 0xFFU), f0, f1);
        return;
    }
    }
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

// Specialize the existing tile for a verification call. Like Sluice's fixed-M
// cpu_iq4_worker and NInfer's rows_in_lane_order, hold the dots for an entire
// call in registers. The 6x3 generic tile needs 18 dots before its inputs,
// more than AVX-VNNI's 16 registers, and unpacks a block twice at width six.
// Traverse a small panel of adjacent rows at each g so the activations stay
// hot. Each output still accumulates in the same four groups of eight lanes.
template <int T, Q4KTiledLayout Layout>
void verify_rows(const Q4KTiledMatrix& w, const std::int8_t* __restrict__ codes,
                 const GgufCpuActivation& x, int row_begin, int row_end,
                 float* __restrict__ y, std::size_t y_stride, float* __restrict__ lanes,
                 bool block_major, int column = 0) {
    constexpr int stride = Layout == Q4KTiledLayout::Split134 ? 6 : 8;
    const int blocks = w.blocks;
    const auto low = _mm256_set1_epi8(0x0F);
    const auto t_stride = std::size_t(block_major ? 1 : blocks) * 8;
    const auto g_stride = std::size_t(block_major ? x.tokens() : 1) * 8;
    const auto* sc = x.scales(0) + column * t_stride;
    const auto* vs = x.value_sums(0) + column * t_stride;
    for (int r0 = row_begin; r0 < row_end;) {
        const int rows = std::min(w.panelled ? kPanel - r0 % kPanel : kRowTile, row_end - r0);
        const std::size_t begin = w.index(r0, 0);
        const std::size_t row_step = w.panelled ? 1 : blocks;
        const std::size_t block_step = w.panelled ? kPanel : 1;
        std::memset(lanes, 0, sizeof(float) * std::size_t(rows) * T * 32);
        for (int g = 0; g < blocks; ++g) {
            const auto* a = codes + (std::size_t(g) * x.tokens() + column) * 256;
            for (int r = 0; r < rows; ++r) {
                const std::size_t at = begin + r * row_step + g * block_step;
                const auto* b = w.codes + at * kCodes;
                if (g + 1 < blocks) {
                    const auto* next_b = w.codes + (at + block_step) * kCodes;
                    _mm_prefetch(reinterpret_cast<const char*>(next_b), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(next_b + 64), _MM_HINT_T0);
                }
                __m256i dot[T] = {};
                for (int j = 0; j < 4; ++j) {
                    const __m256i bytes =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32 * j));
                    const __m256i lo = _mm256_and_si256(bytes, low);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), low);
                    for (int t = 0; t < T; ++t) {
                        const auto* p = a + 256 * t + 64 * j;
                        dot[t] = dpbusd(dot[t], lo, _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(p)));
                        dot[t] = dpbusd(dot[t], hi, _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(p + 32)));
                    }
                }
                const auto* meta = w.meta + at * stride;
                __m256 f0, f1;
                if constexpr (Layout == Q4KTiledLayout::Split134) {
                    factors_uniform(half_at(meta), half_at(meta + 2), meta[4], meta[5], f0, f1);
                } else {
                    float d, m;
                    std::memcpy(&d, meta, 4);
                    std::memcpy(&m, meta + 4, 4);
                    f0 = _mm256_set1_ps(d);
                    f1 = _mm256_set1_ps(m);
                }
                for (int t = 0; t < T; ++t) {
                    const std::size_t i = t * t_stride + g * g_stride;
                    const __m256 at = _mm256_loadu_ps(sc + i);
                    const __m256 sum = _mm256_loadu_ps(vs + i);
                    const __m256 product =
                        _mm256_mul_ps(_mm256_mul_ps(f0, at), _mm256_cvtepi32_ps(dot[t]));
                    const __m256 term = _mm256_sub_ps(product, _mm256_mul_ps(f1, sum));
                    float* l = lanes + (r * T + t) * 32 + 8 * (g & 3);
                    _mm256_storeu_ps(l, _mm256_add_ps(_mm256_loadu_ps(l), term));
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int t = 0; t < T; ++t) {
                y[std::size_t(t + column) * y_stride + std::size_t(r0 + r)] =
                    butterfly8(lanes + (r * T + t) * 32);
            }
        }
        r0 += rows;
    }
}

// One block's slice products of `rows` rows and `tokens` tokens (activation vectors `a`, 256 bytes
// a token for this block) added into the lanes: lanes[(r * tokens + t) * 32 + 8 (g mod 4) + s] for
// slice s of block g. R rows by T tokens.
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
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blocks[r] + 32 * j));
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

// Slice s value v of a stored block: nibble (s & 1) of byte 32 (s / 2) + v.
inline std::uint8_t stored_value(const std::uint8_t* qs, int s, int v) noexcept {
    return std::uint8_t((qs[32 * (s / 2) + v] >> (4 * (s & 1))) & 15U);
}

// The 128 code bytes of a stored block in the tiled order: byte vector j, lane s, byte i holds
// the low nibble value 8 j + i and the high nibble value 8 j + 4 + i.
inline void tiled_codes(const std::uint8_t* qs, std::uint8_t* out) noexcept {
    for (int j = 0; j < 4; ++j) {
        for (int s = 0; s < 8; ++s) {
            for (int i = 0; i < 4; ++i) {
                out[32 * j + 4 * s + i] =
                    std::uint8_t(stored_value(qs, s, 8 * j + i) | (stored_value(qs, s, 8 * j + 4 + i) << 4));
            }
        }
    }
}

// The inverse of tiled_codes: the stored 128 code bytes from the tiled order.
inline void stored_codes(const std::uint8_t* tiled, std::uint8_t* qs) noexcept {
    std::memset(qs, 0, kCodes);
    for (int s = 0; s < 8; ++s) {
        for (int v = 0; v < 32; ++v) {
            const int j = v / 8, i = v % 8;
            const std::uint8_t byte = tiled[32 * j + 4 * s + (i < 4 ? i : i - 4)];
            const int nib           = i < 4 ? byte & 15 : byte >> 4;
            qs[32 * (s / 2) + v] = std::uint8_t((qs[32 * (s / 2) + v] & ~(15U << (4 * (s & 1)))) |
                                                (std::uint32_t(nib) << (4 * (s & 1))));
        }
    }
}

// The same call split into two column groups in one pass over the weights: a block's code
// vectors are read once and both groups multiply them against their own columns. A single group
// of eleven to sixteen columns needs more dot accumulators than AVX-VNNI has registers, and two
// separate passes read the matrix twice. Every dot, scale and lane order is verify_rows'.
template <int A, int B, Q4KTiledLayout Layout>
void verify_rows_pair(const Q4KTiledMatrix& w, const std::int8_t* __restrict__ codes,
                      const GgufCpuActivation& x, int row_begin, int row_end,
                      float* __restrict__ y, std::size_t y_stride, float* __restrict__ lanes,
                      bool block_major, int column = 0) {
    constexpr int stride = Layout == Q4KTiledLayout::Split134 ? 6 : 8;
    constexpr int T      = A + B;
    const int blocks     = w.blocks;
    const auto low       = _mm256_set1_epi8(0x0F);
    const auto t_stride  = std::size_t(block_major ? 1 : blocks) * 8;
    const auto g_stride  = std::size_t(block_major ? x.tokens() : 1) * 8;
    const auto* sc       = x.scales(0) + column * t_stride;
    const auto* vs       = x.value_sums(0) + column * t_stride;
    for (int r0 = row_begin; r0 < row_end;) {
        const int rows = std::min(w.panelled ? kPanel - r0 % kPanel : kRowTile, row_end - r0);
        const std::size_t begin      = w.index(r0, 0);
        const std::size_t row_step   = w.panelled ? 1 : blocks;
        const std::size_t block_step = w.panelled ? kPanel : 1;
        std::memset(lanes, 0, sizeof(float) * std::size_t(rows) * T * 32);
        for (int g = 0; g < blocks; ++g) {
            const auto* a = codes + (std::size_t(g) * x.tokens() + column) * 256;
            for (int r = 0; r < rows; ++r) {
                const std::size_t at = begin + r * row_step + g * block_step;
                const auto* b        = w.codes + at * kCodes;
                if (g + 1 < blocks) {
                    const auto* next_b = w.codes + (at + block_step) * kCodes;
                    _mm_prefetch(reinterpret_cast<const char*>(next_b), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(next_b + 64), _MM_HINT_T0);
                }
                const auto* meta = w.meta + at * stride;
                __m256 f0, f1;
                if constexpr (Layout == Q4KTiledLayout::Split134) {
                    factors_uniform(half_at(meta), half_at(meta + 2), meta[4], meta[5], f0, f1);
                } else {
                    float d, m;
                    std::memcpy(&d, meta, 4);
                    std::memcpy(&m, meta + 4, 4);
                    f0 = _mm256_set1_ps(d);
                    f1 = _mm256_set1_ps(m);
                }
                const auto group = [&]<int N, int C0>() {
                    __m256i dot[N] = {};
                    for (int j = 0; j < 4; ++j) {
                        const __m256i bj =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32 * j));
                        const __m256i lo = _mm256_and_si256(bj, low);
                        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bj, 4), low);
                        for (int t = 0; t < N; ++t) {
                            const auto* p = a + 256 * (C0 + t) + 64 * j;
                            dot[t]        = dpbusd(dot[t], lo, _mm256_loadu_si256(
                                              reinterpret_cast<const __m256i*>(p)));
                            dot[t]        = dpbusd(dot[t], hi, _mm256_loadu_si256(
                                              reinterpret_cast<const __m256i*>(p + 32)));
                        }
                    }
                    for (int t = 0; t < N; ++t) {
                        const std::size_t i = std::size_t(C0 + t) * t_stride + g * g_stride;
                        const __m256 at    = _mm256_loadu_ps(sc + i);
                        const __m256 sum   = _mm256_loadu_ps(vs + i);
                        const __m256 product =
                            _mm256_mul_ps(_mm256_mul_ps(f0, at), _mm256_cvtepi32_ps(dot[t]));
                        const __m256 term = _mm256_sub_ps(product, _mm256_mul_ps(f1, sum));
                        float* l = lanes + (std::size_t(r) * T + C0 + t) * 32 + 8 * (g & 3);
                        _mm256_storeu_ps(l, _mm256_add_ps(_mm256_loadu_ps(l), term));
                    }
                };
                group.template operator()<A, 0>();
                group.template operator()<B, A>();
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int t = 0; t < T; ++t) {
                y[std::size_t(t + column) * y_stride + std::size_t(r0 + r)] =
                    butterfly8(lanes + (std::size_t(r) * T + t) * 32);
            }
        }
        r0 += rows;
    }
}

// The distinct (d_hi, dmin_hi, sc, m) tuples of a matrix's uniform blocks, ascending, so a range
// of blocks can find its index by a binary search while several threads repack.
struct TupleTable {
    std::vector<std::uint32_t> sorted;
    std::uint64_t nonuniform = 0;
};

void build_tuples(const std::uint8_t* src, std::size_t blocks, std::uint32_t* table,
                  std::size_t capacity, TupleTable& out) {
    std::vector<std::uint32_t> seen;
    seen.reserve(1024);
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* in = src + b * kBlockBytes;
        int sc = 0, m = 0;
        if (!uniform(in, sc, m)) { ++out.nonuniform; continue; }
        seen.push_back(std::uint32_t(in[1]) << 24 | std::uint32_t(in[3]) << 16 |
                       std::uint32_t(sc) << 8 | std::uint32_t(m));
    }
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    out.sorted = std::move(seen);
    if (table != nullptr) {
        for (std::size_t i = 0; i < out.sorted.size() && i < capacity; ++i) { table[i] = out.sorted[i]; }
    }
}

} // namespace

Q4KTiledLayoutInfo q4k_tiled_layout_info(Q4KTiledLayout layout) noexcept {
    switch (layout) {
    case Q4KTiledLayout::Interleaved144: return {144, 144, 16, true, false};
    case Q4KTiledLayout::Split144:       return {128, 16, 0, true, false};
    case Q4KTiledLayout::Split136:       return {128, 8, 0, false, false};
    case Q4KTiledLayout::Split134:       return {128, 6, 0, true, true};
    case Q4KTiledLayout::Split132:       return {128, 4, 0, true, true};
    }
    return {144, 144, 16, true, false};
}

int q4k_tiled_block_bytes(Q4KTiledLayout layout) noexcept {
    const Q4KTiledLayoutInfo info = q4k_tiled_layout_info(layout);
    return layout == Q4KTiledLayout::Interleaved144 ? info.code_stride
                                                    : info.code_stride + info.meta_stride;
}

Q4KTiledRepack q4k_tiled_repack_checked(const std::uint8_t* src, std::size_t src_bytes,
                                        std::uint8_t* codes, std::size_t codes_bytes,
                                        std::uint8_t* meta, std::size_t meta_bytes,
                                        std::uint32_t* table, std::size_t table_capacity,
                                        std::size_t blocks, Q4KTiledLayout layout) noexcept {
    Q4KTiledRepack out;
    const Q4KTiledLayoutInfo info = q4k_tiled_layout_info(layout);
    if (src == nullptr || codes == nullptr || (layout != Q4KTiledLayout::Interleaved144 && meta == nullptr)) {
        out.fits = false;
        out.error = Q4KTiledError::InvalidArgument;
        return out;
    }
    if (blocks > src_bytes / kBlockBytes) {
        out.fits = false;
        out.error = Q4KTiledError::TruncatedSource;
        return out;
    }
    const std::size_t code_need = blocks * std::size_t(info.code_stride);
    const std::size_t meta_need = layout == Q4KTiledLayout::Interleaved144
                                      ? 0
                                      : blocks * std::size_t(info.meta_stride);
    if (codes_bytes < code_need || meta_bytes < meta_need) {
        out.fits = false;
        out.error = Q4KTiledError::DestinationTooSmall;
        out.code_bytes = code_need;
        out.meta_bytes = meta_need;
        return out;
    }
    if (info.needs_uniform) {
        std::uint64_t nonuniform = 0;
        const std::size_t tuples = q4k_tiled_tuple_table(src, blocks, nullptr, 0, &nonuniform);
        out.nonuniform = nonuniform;
        out.table_entries = tuples;
        if (nonuniform != 0) {
            out.fits = false;
            out.error = Q4KTiledError::NonUniform;
            return out;
        }
        if (layout == Q4KTiledLayout::Split132 && table == nullptr) {
            out.fits = false;
            out.error = Q4KTiledError::InvalidArgument;
            return out;
        }
        if (layout == Q4KTiledLayout::Split132 &&
            (tuples > table_capacity || tuples > 0x10000U)) {
            out.fits = false;
            out.error = Q4KTiledError::TooManyTuples;
            return out;
        }
    }
    out = q4k_tiled_repack_layout(src, codes, meta, table, table_capacity, blocks, layout);
    if (!out.fits && out.error == Q4KTiledError::None) {
        out.error = out.nonuniform != 0 ? Q4KTiledError::NonUniform
                                        : Q4KTiledError::TooManyTuples;
    }
    return out;
}

bool q4k_tiled_restore_block(const Q4KTiledMatrix& w, int row, int block,
                             std::uint8_t* out, std::size_t out_bytes) noexcept {
    if (out == nullptr || out_bytes < kBlockBytes || row < 0 || block < 0 || row >= w.rows ||
        block >= w.blocks || w.codes == nullptr || w.meta == nullptr ||
        w.layout == Q4KTiledLayout::Split136 ||
        (w.layout == Q4KTiledLayout::Split132 && w.table == nullptr)) {
        return false;
    }
    q4k_tiled_header(w, row, block, out);
    const std::size_t at = w.index(row, block);
    stored_codes(w.codes + at * std::size_t(w.code_stride), out + kHeader);
    return true;
}

Q4KTiledMatrix q4k_tiled_view(const std::uint8_t* repacked, int rows, int k) noexcept {
    Q4KTiledMatrix w;
    w.codes       = repacked + kHeader;
    w.meta        = repacked;
    w.rows        = rows;
    w.k           = k;
    w.blocks      = k / 256;
    w.code_stride = 144;
    w.meta_stride = 144;
    w.layout      = Q4KTiledLayout::Interleaved144;
    return w;
}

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
        tiled_codes(in + kHeader, out + kHeader);
    }
}

std::size_t q4k_tiled_tuple_table(const std::uint8_t* src, std::size_t blocks,
                                  std::uint32_t* table, std::size_t capacity,
                                  std::uint64_t* nonuniform) noexcept {
    TupleTable built;
    build_tuples(src, blocks, table, capacity, built);
    if (nonuniform != nullptr) { *nonuniform = built.nonuniform; }
    return built.sorted.size();
}

Q4KTiledRepack q4k_tiled_repack_range(const std::uint8_t* src, std::uint8_t* codes,
                                      std::uint8_t* meta, const std::uint32_t* table,
                                      std::size_t table_entries, std::size_t blocks,
                                      Q4KTiledLayout layout, int panel_blocks) noexcept {
    const Q4KTiledLayoutInfo info = q4k_tiled_layout_info(layout);
    Q4KTiledRepack out;
    if (panel_blocks < 0 || (panel_blocks && (blocks % (std::size_t(panel_blocks) * kPanel) ||
                                               layout == Q4KTiledLayout::Interleaved144))) {
        out.fits = false;
        out.error = Q4KTiledError::InvalidArgument;
        return out;
    }
    out.code_bytes = blocks * std::size_t(info.code_stride);
    out.meta_bytes = blocks * std::size_t(info.meta_stride);
    out.table_entries = table_entries;
    if (layout == Q4KTiledLayout::Interleaved144) {
        out.meta_bytes = 0; // the header and codes share one 144-byte stream
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::uint8_t* in = src + b * kBlockBytes;
            std::uint8_t* dst      = codes + b * kBlockBytes;
            std::memcpy(dst, in, kHeader);
            tiled_codes(in + kHeader, dst + kHeader);
        }
        return out;
    }
    if (layout == Q4KTiledLayout::Split132 && (table == nullptr || table_entries > 0x10000U)) {
        out.fits = false;
        return out;
    }
    // Adapted from ik_llama.cpp fa3ca5b6, iqk_quantize.cpp repack_q4_k
    // (MIT notice below). Group eight rows by block, retaining NInfer's
    // original order of the eight scale lanes inside each block.
    for (std::size_t b = 0; b < blocks; ++b) {
        auto from = b;
        if (panel_blocks) {
            const auto ibl = b / kPanel % panel_blocks;
            from = b - ibl * kPanel - b % kPanel + (b % kPanel) * panel_blocks + ibl;
        }
        const std::uint8_t* in = src + from * kBlockBytes;
        std::uint8_t* c        = codes + b * kCodes;
        std::uint8_t* m        = meta + b * std::size_t(info.meta_stride);
        tiled_codes(in + kHeader, c);
        switch (layout) {
        case Q4KTiledLayout::Split144:
            std::memcpy(m, in, kHeader);
            break;
        case Q4KTiledLayout::Split136: {
            int sc[8], mm[8];
            unpack_scales(in, sc, mm);
            const float f0 = half_at(in) * float(sc[0]);
            const float f1 = half_at(in + 2) * float(mm[0]);
            std::memcpy(m, &f0, 4);
            std::memcpy(m + 4, &f1, 4);
            break;
        }
        case Q4KTiledLayout::Split134: {
            int sc = 0, mm = 0;
            if (!uniform(in, sc, mm)) {
                ++out.nonuniform;
                std::memset(m, 0, 6);
                break;
            }
            std::memcpy(m, in, 4);
            m[4] = std::uint8_t(sc);
            m[5] = std::uint8_t(mm);
            break;
        }
        case Q4KTiledLayout::Split132: {
            int sc = 0, mm = 0;
            if (!uniform(in, sc, mm)) {
                ++out.nonuniform;
                std::memset(m, 0, 4);
                break;
            }
            const std::uint32_t tuple = std::uint32_t(in[1]) << 24 | std::uint32_t(in[3]) << 16 |
                                        std::uint32_t(sc) << 8 | std::uint32_t(mm);
            const std::uint32_t* at   = std::lower_bound(table, table + table_entries, tuple);
            if (at == table + table_entries || *at != tuple) { out.fits = false; return out; }
            m[0] = in[0];
            m[1] = in[2];
            const std::uint16_t index = std::uint16_t(at - table);
            std::memcpy(m + 2, &index, 2);
            break;
        }
        case Q4KTiledLayout::Interleaved144:
            break;
        }
    }
    if (info.needs_uniform && out.nonuniform != 0) { out.fits = false; }
    return out;
}

Q4KTiledRepack q4k_tiled_repack_layout(const std::uint8_t* src, std::uint8_t* codes,
                                       std::uint8_t* meta, std::uint32_t* table,
                                       std::size_t table_capacity, std::size_t blocks,
                                       Q4KTiledLayout layout) noexcept {
    if (layout != Q4KTiledLayout::Split132) {
        return q4k_tiled_repack_range(src, codes, meta, nullptr, 0, blocks, layout);
    }
    TupleTable built;
    build_tuples(src, blocks, table, table_capacity, built);
    if (table == nullptr || built.sorted.size() > table_capacity ||
        built.sorted.size() > 0x10000U) {
        Q4KTiledRepack out;
        out.code_bytes    = blocks * 128;
        out.meta_bytes    = blocks * 4;
        out.table_entries = built.sorted.size();
        out.nonuniform    = built.nonuniform;
        out.fits          = false;
        return out;
    }
    Q4KTiledRepack out =
        q4k_tiled_repack_range(src, codes, meta, table, built.sorted.size(), blocks, layout);
    out.nonuniform += built.nonuniform;
    if (built.nonuniform != 0) { out.fits = false; }
    return out;
}

void q4k_tiled_header(const Q4KTiledMatrix& w, int row, int block, std::uint8_t* out) noexcept {
    const std::size_t at = w.index(row, block);
    const std::uint8_t* meta = w.meta + at * std::size_t(w.meta_stride);
    switch (w.layout) {
    case Q4KTiledLayout::Interleaved144:
    case Q4KTiledLayout::Split144:
        std::memcpy(out, meta, kHeader);
        return;
    case Q4KTiledLayout::Split134:
        std::memcpy(out, meta, 4);
        pack_uniform(out, int(meta[4]), int(meta[5]));
        return;
    case Q4KTiledLayout::Split132: {
        const std::uint32_t tuple = w.table[load16(meta + 2)];
        out[0] = meta[0];
        out[1] = std::uint8_t(tuple >> 24);
        out[2] = meta[1];
        out[3] = std::uint8_t(tuple >> 16);
        pack_uniform(out, int((tuple >> 8) & 0xFFU), int(tuple & 0xFFU));
        return;
    }
    case Q4KTiledLayout::Split136:
        // An execution view only: the stored header is not recoverable from two FP32 factors.
        std::memset(out, 0, kHeader);
        return;
    }
}

// Adapted from ik_llama.cpp fa3ca5b6, ggml/src/iqk/iqk_gemm_nt.cpp,
// transpose_8x8_xor128. Q8_1 stays signed and uses adjacent 32-byte vectors.
// MIT License
// Copyright (c) 2023-2024 The ggml authors (https://github.com/ggml-org/ggml/blob/master/AUTHORS)
// Copyright (c) 2023-2024 The llama.cpp authors (https://github.com/ggml-org/llama.cpp/blob/master/AUTHORS)
// Copyright (c) 2024-2025 The ik_llama.cpp authors (https://github.com/ikawrakow/ik_llama.cpp/blob/main/AUTHORS)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
static inline void interleave_block(const std::int8_t* in, std::int8_t* out) noexcept {
    __m256i t[8], u[8];
    for (int k = 0; k < 4; ++k) {
        const auto* r = reinterpret_cast<const __m256i*>(in + 64 * k);
        const __m256i a = _mm256_loadu_si256(r), b = _mm256_loadu_si256(r + 1);
        t[2*k]     = _mm256_unpacklo_epi32(a, b);
        t[2*k + 1] = _mm256_unpackhi_epi32(a, b);
    }
    for (int k = 0; k < 2; ++k) {
        u[4*k]     = _mm256_unpacklo_epi64(t[4*k], t[4*k + 2]);
        u[4*k + 1] = _mm256_unpackhi_epi64(t[4*k], t[4*k + 2]);
        u[4*k + 2] = _mm256_unpacklo_epi64(t[4*k + 1], t[4*k + 3]);
        u[4*k + 3] = _mm256_unpackhi_epi64(t[4*k + 1], t[4*k + 3]);
    }
    auto* v = reinterpret_cast<__m256i*>(out);
    for (int m = 0; m < 4; ++m) {
        _mm256_storeu_si256(v + m, _mm256_permute2x128_si256(u[m], u[m + 4], 0x20));
        _mm256_storeu_si256(v + m + 4, _mm256_permute2x128_si256(u[m], u[m + 4], 0x31));
    }
}

void q4k_tiled_interleave(const GgufCpuActivation& x, std::int8_t* out) noexcept {
    for (int b = 0; b < x.k() / 256; ++b) {
        for (int t = 0; t < x.tokens(); ++t, out += 256) {
            interleave_block(x.codes(t) + 256 * b, out);
        }
    }
}

// load_q8_1 without the intermediate column copy or the two integer sums
// only Q2 consumes. As in gguf_expert_cpu_x86_rows.h, convert the exact
// half factors eight at a time and undo the lane-local shuffle.
void GgufCpuActivation::load_q4k_tiles(const std::int8_t* codes, const std::uint16_t* ds,
                                       int tokens, std::int8_t* tiled) {
    reset(QType::GGUF_Q4_K, tokens);
    for (int b = 0; b < k_ / 256; ++b) {
        for (int t = 0; t < tokens; ++t, tiled += 256) {
            const auto g = std::size_t(t) * groups_ + 8 * b;
            interleave_block(codes + 32 * g, tiled);
            const auto* pair = reinterpret_cast<const __m128i*>(ds + g * 2);
            const __m256 a = _mm256_cvtph_ps(_mm_loadu_si128(pair));
            const __m256 c = _mm256_cvtph_ps(_mm_loadu_si128(pair + 1));
            const auto ordered = [](__m256 v) {
                return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v),
                                                               _MM_SHUFFLE(3, 1, 2, 0)));
            };
            const auto at = (std::size_t(b) * tokens + t) * 8;
            _mm256_storeu_ps(scales_.data() + at,
                             ordered(_mm256_shuffle_ps(a, c, _MM_SHUFFLE(2, 0, 2, 0))));
            _mm256_storeu_ps(value_sums_.data() + at,
                             ordered(_mm256_shuffle_ps(a, c, _MM_SHUFFLE(3, 1, 3, 1))));
        }
    }
}

std::size_t q4k_tiled_scratch_floats(int tokens) noexcept {
    return std::size_t(std::max(kRowTile, kPanel)) * std::size_t(tokens) * 32 + 16;
}

void q4k_tiled_rows(const Q4KTiledMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch, bool block_major) noexcept {
    const int tokens = x.tokens();
    const int blocks = w.blocks;
    const auto fixed = [&]<int T>(int column = 0) {
        if (w.layout == Q4KTiledLayout::Split134) {
            return verify_rows<T, Q4KTiledLayout::Split134>(w, codes, x, row_begin, row_end, y,
                                                            y_stride, scratch, block_major, column);
        }
        return verify_rows<T, Q4KTiledLayout::Split136>(w, codes, x, row_begin, row_end, y,
                                                        y_stride, scratch, block_major, column);
    };
    const auto pair = [&]<int A, int B>() {
        if (w.layout == Q4KTiledLayout::Split134) {
            return verify_rows_pair<A, B, Q4KTiledLayout::Split134>(w, codes, x, row_begin, row_end,
                                                                    y, y_stride, scratch, block_major);
        }
        return verify_rows_pair<A, B, Q4KTiledLayout::Split136>(w, codes, x, row_begin, row_end, y,
                                                                y_stride, scratch, block_major);
    };
    static const bool paired = [] {
        const char* v = std::getenv("NINFER_Q4K_PAIR");
        return !(v != nullptr && v[0] == '0');
    }();
    if (paired && (w.layout == Q4KTiledLayout::Split134 || w.layout == Q4KTiledLayout::Split136)) {
        switch (tokens) {
        case 11: return pair.template operator()<6, 5>();
        case 12: return pair.template operator()<6, 6>();
        case 13: return pair.template operator()<7, 6>();
        case 14: return pair.template operator()<7, 7>();
        case 15: return pair.template operator()<8, 7>();
        case 16: return pair.template operator()<8, 8>();
        default: break;
        }
    }
    if (w.layout == Q4KTiledLayout::Split134 || w.layout == Q4KTiledLayout::Split136) {
        switch (tokens) {
        case 1: return fixed.template operator()<1>();
        case 2: return fixed.template operator()<2>();
        case 3: return fixed.template operator()<3>();
        case 4: return fixed.template operator()<4>();
        case 5: return fixed.template operator()<5>();
        case 6: return fixed.template operator()<6>();
        case 7: return fixed.template operator()<7>();
        case 8: return fixed.template operator()<8>();
        case 9: return fixed.template operator()<9>();
        case 10: return fixed.template operator()<10>();
        case 12: return fixed.template operator()<12>();
        case 16:
            fixed.template operator()<8>();
            return fixed.template operator()<8>(8);
        }
    }
    float* lanes = scratch;
    for (int r0 = row_begin; r0 < row_end; r0 += kRowTile) {
        const int rows = row_end - r0 < kRowTile ? row_end - r0 : kRowTile;
        std::memset(lanes, 0, sizeof(float) * std::size_t(rows) * std::size_t(tokens) * 32);
        for (int g = 0; g < blocks; ++g) {
            const std::uint8_t* b[kRowTile];
            __m256 f0[kRowTile], f1[kRowTile];
            for (int r = 0; r < rows; ++r) {
                const std::size_t at = w.index(r0 + r, g);
                b[r] = w.codes + at * std::size_t(w.code_stride);
                factors(w, w.meta + at * std::size_t(w.meta_stride), f0[r], f1[r]);
            }
            for (int t0 = 0; t0 < tokens; t0 += kTokenTile) {
                const int n = tokens - t0 < kTokenTile ? tokens - t0 : kTokenTile;
                const std::int8_t* a[kTokenTile];
                float sc[kTokenTile * 8], vs[kTokenTile * 8];
                for (int t = 0; t < n; ++t) {
                    a[t] = codes + (std::size_t(g) * tokens + t0 + t) * 256;
                    const auto at = block_major ? (std::size_t(g) * tokens + t0 + t) * 8
                                                : (std::size_t(t0 + t) * blocks + g) * 8;
                    std::memcpy(sc + 8 * t, x.scales(0) + at, 32);
                    std::memcpy(vs + 8 * t, x.value_sums(0) + at, 32);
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

void q4k_tiled_rows(const GgufCpuMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch) noexcept {
    q4k_tiled_rows(q4k_tiled_view(w.data, w.rows, w.k), codes, x, row_begin, row_end, y, y_stride,
                   scratch);
}

} // namespace ninfer::ops
