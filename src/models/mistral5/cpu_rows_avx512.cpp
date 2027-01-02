#include "models/mistral5/cpu_rows_x86.h"
#include "models/mistral5/weights.h"

#include <algorithm>
#include <bit>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

// Exact IEEE-754 FP32 powers of two for every E8M0 exponent byte (byte 0 = 2^-127).
struct BlockScales {
    alignas(64) float values[256] = {};
    constexpr BlockScales() {
        values[0] = 0x1p-127F;
        for (int e = 1; e < 256; ++e) {
            values[e] = std::bit_cast<float>(std::uint32_t(e) << 23);
        }
    }
};

constexpr BlockScales kBlockScales;

// BF16's nearest value, ties to even, as FP32 (16 lanes, bit-exact with to_bf16).
inline __m512 to_bf16_512(__m512 x) {
    const __m512i bits = _mm512_castps_si512(x);
    const __m512i odd  = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    const __m512i sum  = _mm512_add_epi32(bits, _mm512_add_epi32(odd, _mm512_set1_epi32(0x7FFF)));
    return _mm512_castsi512_ps(_mm512_and_si512(sum, _mm512_set1_epi32(int(0xFFFF0000U))));
}

inline float reduce_512(__m512 a0, __m512 a1) {
    const __m512 t = _mm512_add_ps(a0, a1);
    return tree(_mm512_castps512_ps256(t),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1)));
}

// Processes four rows per pass for one input to reuse loaded activations across four rows
// and hide FMA latency (bit-exact with single-row order).
void single(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    const float* const x0     = call.x[0];
    int r                     = call.begin;
    const auto accum_row = [&](const std::uint8_t* w, __m512 xv0, __m512 xv1, __m512 (&acc)[2]) {
        const __m512 table = _mm512_mul_ps(values, _mm512_set1_ps(kBlockScales.values[w[0]]));
        const __m512i codes =
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)));
        const __m512 low  = _mm512_permutexvar_ps(codes, table);
        const __m512 high = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table);
        acc[0]            = _mm512_fmadd_ps(low, xv0, acc[0]);
        acc[1]            = _mm512_fmadd_ps(high, xv1, acc[1]);
    };
    for (; r + 3 < call.end; r += 4) {
        const std::uint8_t* w0 = call.weights + std::int64_t(r) * stride;
        const std::uint8_t* w1 = w0 + stride;
        const std::uint8_t* w2 = w1 + stride;
        const std::uint8_t* w3 = w2 + stride;
        __m512 acc0[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        __m512 acc1[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        __m512 acc2[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        __m512 acc3[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int at = 0; at < call.k;
             at += 32, w0 += kMxfp4Block, w1 += kMxfp4Block, w2 += kMxfp4Block, w3 += kMxfp4Block) {
            const __m512 xv0 = _mm512_loadu_ps(x0 + at);
            const __m512 xv1 = _mm512_loadu_ps(x0 + at + 16);
            accum_row(w0, xv0, xv1, acc0);
            accum_row(w1, xv0, xv1, acc1);
            accum_row(w2, xv0, xv1, acc2);
            accum_row(w3, xv0, xv1, acc3);
        }
        call.out[0][r]     = reduce_512(acc0[0], acc0[1]);
        call.out[0][r + 1] = reduce_512(acc1[0], acc1[1]);
        call.out[0][r + 2] = reduce_512(acc2[0], acc2[1]);
        call.out[0][r + 3] = reduce_512(acc3[0], acc3[1]);
    }
    for (; r < call.end; ++r) {
        const std::uint8_t* w = call.weights + std::int64_t(r) * stride;
        __m512 acc[2]         = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            accum_row(w, _mm512_loadu_ps(x0 + at), _mm512_loadu_ps(x0 + at + 16), acc);
        }
        call.out[0][r] = reduce_512(acc[0], acc[1]);
    }
    for (int i = call.begin; i < call.end; i += 8) {
        __m256 x = _mm256_loadu_ps(call.out[0] + i);
        if (call.activate) { x = clamped_relu2(x); }
        _mm256_storeu_ps(call.out[0] + i, to_bf16(x));
    }
}

// Processes two rows per pass for C = 2..4 columns so loaded activation vectors are reused
// across both rows within the 32 AVX-512 ZMM registers (bit-exact with single-row order).
template <int C>
void run(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    int r                     = call.begin;
    for (; r + 1 < call.end; r += 2) {
        const std::uint8_t* w0 = call.weights + std::int64_t(r) * stride;
        const std::uint8_t* w1 = w0 + stride;
        __m512 acc0[C][2], acc1[C][2];
        for (int c = 0; c < C; ++c) {
            acc0[c][0] = acc0[c][1] = _mm512_setzero_ps();
            acc1[c][0] = acc1[c][1] = _mm512_setzero_ps();
        }
        for (int at = 0; at < call.k; at += 32, w0 += kMxfp4Block, w1 += kMxfp4Block) {
            __m512 xv0[C], xv1[C];
            for (int c = 0; c < C; ++c) {
                xv0[c] = _mm512_loadu_ps(call.x[c] + at);
                xv1[c] = _mm512_loadu_ps(call.x[c] + at + 16);
            }
            const auto accum_multi = [&](const std::uint8_t* w, __m512 (&acc)[C][2]) {
                const __m512 table =
                    _mm512_mul_ps(values, _mm512_set1_ps(kBlockScales.values[w[0]]));
                const __m512i codes =
                    _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)));
                const __m512 low  = _mm512_permutexvar_ps(codes, table);
                const __m512 high = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table);
                for (int c = 0; c < C; ++c) {
                    acc[c][0] = _mm512_fmadd_ps(low, xv0[c], acc[c][0]);
                    acc[c][1] = _mm512_fmadd_ps(high, xv1[c], acc[c][1]);
                }
            };
            accum_multi(w0, acc0);
            accum_multi(w1, acc1);
        }
        for (int c = 0; c < C; ++c) {
            call.out[c][r]     = reduce_512(acc0[c][0], acc0[c][1]);
            call.out[c][r + 1] = reduce_512(acc1[c][0], acc1[c][1]);
        }
    }
    for (; r < call.end; ++r) {
        const std::uint8_t* w = call.weights + std::int64_t(r) * stride;
        __m512 acc[C][2];
        for (int c = 0; c < C; ++c) { acc[c][0] = acc[c][1] = _mm512_setzero_ps(); }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m512 table = _mm512_mul_ps(values, _mm512_set1_ps(kBlockScales.values[w[0]]));
            const __m512i codes =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)));
            const __m512 low  = _mm512_permutexvar_ps(codes, table);
            const __m512 high = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table);
            for (int c = 0; c < C; ++c) {
                acc[c][0] = _mm512_fmadd_ps(low, _mm512_loadu_ps(call.x[c] + at), acc[c][0]);
                acc[c][1] = _mm512_fmadd_ps(high, _mm512_loadu_ps(call.x[c] + at + 16), acc[c][1]);
            }
        }
        for (int c = 0; c < C; ++c) { call.out[c][r] = reduce_512(acc[c][0], acc[c][1]); }
    }
    for (int c = 0; c < C; ++c) {
        for (int i = call.begin; i < call.end; i += 8) {
            __m256 x = _mm256_loadu_ps(call.out[c] + i);
            if (call.activate) { x = clamped_relu2(x); }
            _mm256_storeu_ps(call.out[c] + i, to_bf16(x));
        }
    }
}

// Single-sweep fused multi-column sparse down-projection for C = 2..4 tokens:
// reads and decodes each shared active w2 column from RAM once across all C tokens
// (bit-exact with sequential per-column accumulation).
template <int C>
void tiles_fused(const CpuRowsCall& call, __m512 values) {
    constexpr int kSpans = kDownTile / 16, kReach = 6, kTileBlock = kDownTile * kMxfp4Block;
    static_assert(kSpans == 4);
    const __m256i mask256 = _mm256_set1_epi8(15);
    const int blocks      = call.k / 32;
    std::uint32_t act[C][256];
    std::uint32_t act_or[256];
    for (int b = 0; b < blocks; ++b) {
        std::uint32_t combined = 0;
        for (int c = 0; c < C; ++c) {
            const float* x = call.x[c];
            const std::uint32_t b0 =
                std::uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(x + 32 * b),
                                                 _mm512_setzero_ps(), _CMP_NEQ_UQ));
            const std::uint32_t b1 =
                std::uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(x + 32 * b + 16),
                                                 _mm512_setzero_ps(), _CMP_NEQ_UQ));
            act[c][b] = b0 | (b1 << 16);
            combined |= act[c][b];
        }
        act_or[b] = combined;
    }
    alignas(64) __m512 acc[C][32][kSpans];
    for (int first = call.begin; first < call.end; first += kDownTile) {
        const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < 32; ++j) {
                for (int s = 0; s < kSpans; ++s) { acc[c][j][s] = _mm512_setzero_ps(); }
            }
        }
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
            __m512 scale[kSpans];
            for (int s = 0; s < kSpans; ++s) {
                const __m512i e = _mm512_cvtepu8_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * s)));
                scale[s] = _mm512_castsi512_ps(_mm512_mask_mov_epi32(
                    _mm512_slli_epi32(e, 23), _mm512_testn_epi32_mask(e, e),
                    _mm512_set1_epi32(0x00400000)));
            }
            for (std::uint32_t m = m_all; m; m &= m - 1) {
                const int j             = std::countr_zero(m);
                const std::uint32_t bit = 1U << j;
                const auto* columns     = block + kDownTile + j * (kDownTile / 2);
                const __m256i w256  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns));
                const __m256i lo256 = _mm256_and_si256(w256, mask256);
                const __m256i hi256 = _mm256_and_si256(_mm256_srli_epi16(w256, 4), mask256);
                const __m256i u_lo  = _mm256_unpacklo_epi32(lo256, hi256);
                const __m256i u_hi  = _mm256_unpackhi_epi32(lo256, hi256);
                const __m512 v0     = _mm512_mul_ps(
                    _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(u_lo)),
                                          values),
                    scale[0]);
                const __m512 v1 = _mm512_mul_ps(
                    _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(u_hi)),
                                          values),
                    scale[1]);
                const __m512 v2 = _mm512_mul_ps(
                    _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(u_lo, 1)),
                                          values),
                    scale[2]);
                const __m512 v3 = _mm512_mul_ps(
                    _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(u_hi, 1)),
                                          values),
                    scale[3]);
                for (int c = 0; c < C; ++c) {
                    if ((act[c][b] & bit) == 0) { continue; }
                    const __m512 in = _mm512_set1_ps(call.x[c][32 * b + j]);
                    acc[c][j][0]    = _mm512_fmadd_ps(v0, in, acc[c][j][0]);
                    acc[c][j][1]    = _mm512_fmadd_ps(v1, in, acc[c][j][1]);
                    acc[c][j][2]    = _mm512_fmadd_ps(v2, in, acc[c][j][2]);
                    acc[c][j][3]    = _mm512_fmadd_ps(v3, in, acc[c][j][3]);
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            for (int s = 0; s < kSpans; ++s) { // cpu_rows_scalar's tree, sixteen rows at a time
                __m512 lane[32];
                for (int j = 0; j < 32; ++j) { lane[j] = acc[c][j][s]; }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? _mm512_add_ps(lane[j], lane[j + 16])
                                          : _mm512_add_ps(lane[2 * j], lane[2 * j + 1]);
                    }
                }
                _mm512_storeu_ps(call.out[c] + first + 16 * s, to_bf16_512(lane[0]));
            }
        }
    }
}

} // namespace

// cpu_tiles_avx2's sums, sixteen rows of a tile at a time.
void cpu_tiles_avx512(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    const int blocks    = call.k / 32;
    if (blocks <= 256) {
        if (call.columns == 2) { return tiles_fused<2>(call, values); }
        if (call.columns == 3) { return tiles_fused<3>(call, values); }
        if (call.columns == 4) { return tiles_fused<4>(call, values); }
    }
    const __m256i mask256 = _mm256_set1_epi8(15);
    // The blocks a tile's reads are prefetched ahead.
    constexpr int kSpans = kDownTile / 16, kReach = 6, kTileBlock = kDownTile * kMxfp4Block;
    static_assert(kSpans == 4);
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
            const auto bits = [&](int at) {
                return std::uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(x + at),
                                                        _mm512_setzero_ps(), _CMP_NEQ_UQ));
            };
            active[b] = bits(32 * b) | bits(32 * b + 16) << 16;
        }
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
            alignas(64) __m512 acc[32][kSpans];
            for (auto& lane : acc) {
                for (__m512& sum : lane) { sum = _mm512_setzero_ps(); }
            }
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
                __m512 scale[kSpans];
                for (int s = 0; s < kSpans; ++s) {
                    const __m512i e = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * s)));
                    // The power of two of an exponent byte; byte 0 is the subnormal 2^-127.
                    scale[s] = _mm512_castsi512_ps(_mm512_mask_mov_epi32(
                        _mm512_slli_epi32(e, 23), _mm512_testn_epi32_mask(e, e),
                        _mm512_set1_epi32(0x00400000)));
                }
                for (std::uint32_t m = active[b]; m; m &= m - 1) {
                    const int j         = std::countr_zero(m);
                    const __m512 in     = _mm512_set1_ps(x[32 * b + j]);
                    const auto* columns = block + kDownTile + j * (kDownTile / 2);
                    const __m256i w256 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns));
                    const __m256i lo256 = _mm256_and_si256(w256, mask256);
                    const __m256i hi256 = _mm256_and_si256(_mm256_srli_epi16(w256, 4), mask256);
                    const __m256i u_lo  = _mm256_unpacklo_epi32(lo256, hi256);
                    const __m256i u_hi  = _mm256_unpackhi_epi32(lo256, hi256);
                    acc[j][0]           = _mm512_fmadd_ps(
                        _mm512_mul_ps(_mm512_permutexvar_ps(
                                          _mm512_cvtepu8_epi32(_mm256_castsi256_si128(u_lo)),
                                          values),
                                      scale[0]),
                        in, acc[j][0]);
                    acc[j][1] = _mm512_fmadd_ps(
                        _mm512_mul_ps(_mm512_permutexvar_ps(
                                          _mm512_cvtepu8_epi32(_mm256_castsi256_si128(u_hi)),
                                          values),
                                      scale[1]),
                        in, acc[j][1]);
                    acc[j][2] = _mm512_fmadd_ps(
                        _mm512_mul_ps(_mm512_permutexvar_ps(
                                          _mm512_cvtepu8_epi32(_mm256_extracti128_si256(u_lo, 1)),
                                          values),
                                      scale[2]),
                        in, acc[j][2]);
                    acc[j][3] = _mm512_fmadd_ps(
                        _mm512_mul_ps(_mm512_permutexvar_ps(
                                          _mm512_cvtepu8_epi32(_mm256_extracti128_si256(u_hi, 1)),
                                          values),
                                      scale[3]),
                        in, acc[j][3]);
                }
            }
            for (int s = 0; s < kSpans; ++s) { // cpu_rows_scalar's tree, sixteen rows at a time
                __m512 lane[32];
                for (int j = 0; j < 32; ++j) { lane[j] = acc[j][s]; }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? _mm512_add_ps(lane[j], lane[j + 16])
                                          : _mm512_add_ps(lane[2 * j], lane[2 * j + 1]);
                    }
                }
                _mm512_storeu_ps(call.out[c] + first + 16 * s, to_bf16_512(lane[0]));
            }
        }
    }
}

void cpu_rows_avx512(const CpuRowsCall& call) {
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
