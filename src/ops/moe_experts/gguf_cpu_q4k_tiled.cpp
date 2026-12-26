// AW1 Glimmer M3: the tiled Q4_K CPU rows over a lossless compact execution view
// (gguf_cpu_q4k_tiled.h). Built with AVX2, FMA, F16C and AVX-VNNI, and without floating-point
// contraction: every floating-point step below is the one gguf_expert_cpu_x86_rows.h's
// k_rows<GGUF_Q4_K> and rows_in_lane_order take, in their order.
#include "ops/moe_experts/gguf_cpu_q4k_tiled.h"

#include <immintrin.h>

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
    const std::size_t at = std::size_t(row) * std::size_t(w.blocks) + std::size_t(block);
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
                                      Q4KTiledLayout layout) noexcept {
    const Q4KTiledLayoutInfo info = q4k_tiled_layout_info(layout);
    Q4KTiledRepack out;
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
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* in = src + b * kBlockBytes;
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
    const std::size_t at = std::size_t(row) * std::size_t(w.blocks) + std::size_t(block);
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

void q4k_tiled_rows(const Q4KTiledMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch) noexcept {
    const int tokens = x.tokens();
    const int k = w.k, blocks = w.blocks;
    float* lanes = scratch;
    for (int r0 = row_begin; r0 < row_end; r0 += kRowTile) {
        const int rows = row_end - r0 < kRowTile ? row_end - r0 : kRowTile;
        std::memset(lanes, 0, sizeof(float) * std::size_t(rows) * std::size_t(tokens) * 32);
        for (int g = 0; g < blocks; ++g) {
            const std::uint8_t* b[kRowTile];
            __m256 f0[kRowTile], f1[kRowTile];
            for (int r = 0; r < rows; ++r) {
                const std::size_t at = std::size_t(r0 + r) * std::size_t(blocks) + std::size_t(g);
                b[r] = w.codes + at * std::size_t(w.code_stride);
                factors(w, w.meta + at * std::size_t(w.meta_stride), f0[r], f1[r]);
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

void q4k_tiled_rows(const GgufCpuMatrix& w, const std::int8_t* codes, const GgufCpuActivation& x,
                    int row_begin, int row_end, float* y, std::size_t y_stride,
                    float* scratch) noexcept {
    q4k_tiled_rows(q4k_tiled_view(w.data, w.rows, w.k), codes, x, row_begin, row_end, y, y_stride,
                   scratch);
}

} // namespace ninfer::ops
