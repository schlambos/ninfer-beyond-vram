#include "ops/common/silu.h"
#include "ops/moe_experts/gguf_expert_cpu_x86_rows.h"

namespace ninfer::ops::gguf_cpu_detail {
namespace {

// silu.h's e^v, eight values at a time: the same operations in the same order, so the same bits.
inline __m256 exp_ps(__m256 v) {
    const __m256 one = _mm256_set1_ps(1.0F);
    const __m256 n   = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504F)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125F), v);
    r        = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.42860677e-6F), r);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4F), r, _mm256_set1_ps(1.3981999507e-3F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1F));
    p        = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1F));
    p        = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r);
    p        = _mm256_add_ps(p, one);
    // n is -126 .. 128 where the polynomial's value is kept; 2^128 is 2^127 times 2.
    const __m256i k = _mm256_cvttps_epi32(n);
    const __m256i clamped =
        _mm256_min_epi32(_mm256_max_epi32(k, _mm256_set1_epi32(-126)), _mm256_set1_epi32(127));
    const __m256 power = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(clamped, _mm256_set1_epi32(127)), 23));
    const __m256 beyond = _mm256_castsi256_ps(_mm256_cmpgt_epi32(k, _mm256_set1_epi32(127)));
    __m256 e = _mm256_mul_ps(_mm256_mul_ps(p, power), _mm256_blendv_ps(one, _mm256_set1_ps(2.0F), beyond));
    e = _mm256_blendv_ps(e, _mm256_setzero_ps(),
                         _mm256_cmp_ps(v, _mm256_set1_ps(-87.3365479F), _CMP_LT_OQ));
    e = _mm256_blendv_ps(e, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000)),
                         _mm256_cmp_ps(v, _mm256_set1_ps(88.7228394F), _CMP_GE_OQ));
    return _mm256_blendv_ps(e, v, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
}

inline __m256 negated(__m256 x) { return _mm256_xor_ps(x, _mm256_set1_ps(-0.0F)); }

// models/inkling2/situ.h's portable_tanh eight values at a time, the same operations in the same
// order: Cephes' odd polynomial for |x| < 0.625, else 1 - 2 / (e^(2|x|) + 1) with the sign of x
// restored, and a NaN comes back as it came. Both forms are computed and the lanes pick one, so no
// lane's value depends on another's; each step is a correctly rounded multiply, add, divide or
// fused multiply-add, which std::fma, the scalar's, is as well.
inline __m256 tanh_ps(__m256 x) {
    const __m256 one      = _mm256_set1_ps(1.0F);
    const __m256 negative = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    const __m256 a        = _mm256_blendv_ps(x, negated(x), negative);
    const __m256 z        = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(-5.70498872745e-3F), z, _mm256_set1_ps(2.06390887954e-2F));
    p        = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2F));
    p        = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1F));
    p        = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1F));
    const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
    const __m256 e     = exp_ps(_mm256_mul_ps(_mm256_set1_ps(2.0F), a));
    const __m256 y     = _mm256_add_ps(
        one, negated(_mm256_div_ps(_mm256_set1_ps(2.0F), _mm256_add_ps(e, one))));
    const __m256 large = _mm256_blendv_ps(y, negated(y), negative);
    const __m256 value = _mm256_blendv_ps(large, small, _mm256_cmp_ps(a, _mm256_set1_ps(0.625F), _CMP_LT_OQ));
    return _mm256_blendv_ps(value, x, _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

// float_to_bf16 of eight values: the nearest even word of the upper half (a NaN keeps its payload's
// upper half with the quiet bit set), as 32-bit lanes.
inline __m256i bf16_words(__m256 v) {
    const __m256i bits = _mm256_castps_si256(v);
    const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i near = _mm256_srli_epi32(
        _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7FFF)), odd), 16);
    const __m256i nan  = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40));
    return _mm256_blendv_epi8(near, nan, _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

} // namespace

void rows_avx2(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
               float* y, std::size_t y_stride) {
    rows_x86(w, x, row_begin, row_end, y, y_stride);
}

// silu.h eight values at a time: the same operations in the same order, so the same bits.
void swiglu_avx2(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    const __m256 one = _mm256_set1_ps(1.0F);
    std::size_t i    = 0;
    alignas(32) float products[8];
    for (; i + 8 <= count; i += 8) {
        const __m256 x    = _mm256_loadu_ps(gate + i);
        const __m256 silu = _mm256_div_ps(x, _mm256_add_ps(one, exp_ps(negated(x))));
        _mm256_store_ps(products, _mm256_mul_ps(silu, _mm256_loadu_ps(up + i)));
        for (int j = 0; j < 8; ++j) { out[i + j] = float_to_bf16(products[j]); }
    }
    for (; i < count; ++i) { out[i] = float_to_bf16(ops::portable_silu(gate[i]) * up[i]); }
}

// silu.h's gelu_tanh eight values at a time.
void geglu_avx2(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    const __m256 one = _mm256_set1_ps(1.0F);
    std::size_t i    = 0;
    alignas(32) float products[8];
    for (; i + 8 <= count; i += 8) {
        const __m256 x     = _mm256_loadu_ps(gate + i);
        const __m256 cube  = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.044715F), x), x), x);
        const __m256 twice = _mm256_mul_ps(_mm256_set1_ps(1.5957691216057308F), _mm256_add_ps(x, cube));
        const __m256 gelu  = _mm256_div_ps(x, _mm256_add_ps(one, exp_ps(negated(twice))));
        _mm256_store_ps(products, _mm256_mul_ps(gelu, _mm256_loadu_ps(up + i)));
        for (int j = 0; j < 8; ++j) { out[i + j] = float_to_bf16(products[j]); }
    }
    for (; i < count; ++i) { out[i] = float_to_bf16(ops::gelu_tanh(gate[i]) * up[i]); }
}

// The clamped middle (clamped_swiglu_scalar) eight values at a time: BF16 rounding of the inputs to
// nearest even by the word's carry where `bf16_inputs`, min and max of finite values, silu.h's SiLU.
void clamped_swiglu_avx2(const float* gate, const float* up, std::size_t count, float scale,
                         float limit, bool bf16_inputs, std::uint16_t* out) {
    const __m256 one = _mm256_set1_ps(1.0F), s = _mm256_set1_ps(scale);
    const __m256 high = _mm256_set1_ps(limit), low = _mm256_set1_ps(-limit);
    const auto bf16r = [](__m256 v) {
        const __m256i bits = _mm256_castps_si256(v);
        const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        const __m256i up16 = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7FFF)), odd);
        return _mm256_castsi256_ps(_mm256_and_si256(up16, _mm256_set1_epi32(static_cast<int>(0xFFFF0000U))));
    };
    const auto in = [&](__m256 v) { return bf16_inputs ? bf16r(v) : v; };
    std::size_t i = 0;
    alignas(32) float products[8];
    for (; i + 8 <= count; i += 8) {
        const __m256 g    = _mm256_min_ps(in(_mm256_mul_ps(_mm256_loadu_ps(gate + i), s)), high);
        const __m256 u    = _mm256_min_ps(_mm256_max_ps(in(_mm256_mul_ps(_mm256_loadu_ps(up + i), s)), low), high);
        const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, exp_ps(negated(g))));
        _mm256_store_ps(products, _mm256_mul_ps(silu, u));
        for (int j = 0; j < 8; ++j) { out[i + j] = float_to_bf16(products[j]); }
    }
    clamped_swiglu_scalar(gate + i, up + i, count - i, scale, limit, bf16_inputs, out + i);
}

// fixed_point.cuh's fixed_product(row[i], weight), the 2^-32 fixed-point value round(row[i] weight
// 2^32) to the nearest int64 (ties to even), added to sum[i] modulo 2^64, for the leading blocks of
// four values whose scaled products stay below 2^50 in magnitude (so they are finite and far from
// the clamp), and the count done. The FP64 product of two FP32 values is exact, so is its scaling
// by 2^32, and round-to-nearest-even of it is the integer form's rounding; adding 1.5 * 2^52 then
// takes a rounded value of at most 2^50 to its int64 exactly. The first block with a larger or
// non-finite product ends the run: the caller adds that block with fixed_product itself.
std::size_t fixed_accumulate_avx2(std::uint64_t* sum, const float* row, std::size_t count, float weight) {
    const __m256d scaled  = _mm256_set1_pd(double(weight) * 4294967296.0);
    const __m256d limit   = _mm256_set1_pd(0x1p50);
    const __m256d magic   = _mm256_set1_pd(0x1.8p52);
    const __m256d no_sign = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
    const __m256i magic_bits = _mm256_castpd_si256(magic);
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        const __m256d product = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i)), scaled);
        // A NaN product compares false, so it ends the run too.
        if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_and_pd(product, no_sign), limit, _CMP_LT_OQ)) != 15) {
            break;
        }
        const __m256d rounded = _mm256_round_pd(product, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i value   = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(rounded, magic)), magic_bits);
        __m256i* at = reinterpret_cast<__m256i*>(sum + i);
        _mm256_storeu_si256(at, _mm256_add_epi64(_mm256_loadu_si256(at), value));
    }
    return i;
}

// out[i] = BF16(situ(gate[i] * scale, up[i] * scale, gate_cap, up_cap)) of models/inkling2/situ.h,
// eight values at a time: a tanh(g / a) sigmoid(g) times b tanh(u / b), every operation situ.h's
// and in its order (tanh_ps, exp_ps), so the same bits as the scalar form.
void situ_bf16_avx2(const float* gate, const float* up, std::size_t count, float scale,
                    float gate_cap, float up_cap, std::uint16_t* out) {
    const __m256 one = _mm256_set1_ps(1.0F), s = _mm256_set1_ps(scale);
    const __m256 ga = _mm256_set1_ps(gate_cap), ua = _mm256_set1_ps(up_cap);
    const auto eight = [&](__m256 gv, __m256 uv) {
        const __m256 g       = _mm256_mul_ps(gv, s);
        const __m256 u       = _mm256_mul_ps(uv, s);
        const __m256 sigmoid = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(negated(g))));
        const __m256 left    = _mm256_mul_ps(_mm256_mul_ps(ga, tanh_ps(_mm256_div_ps(g, ga))), sigmoid);
        const __m256 right   = _mm256_mul_ps(ua, tanh_ps(_mm256_div_ps(u, ua)));
        return bf16_words(_mm256_mul_ps(left, right));
    };
    // The 32-bit words (below 65536) packed to eight 16-bit ones, in order.
    const auto packed = [](__m256i words) {
        return _mm256_castsi256_si128(
            _mm256_permute4x64_epi64(_mm256_packus_epi32(words, words), _MM_SHUFFLE(3, 3, 2, 0)));
    };
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256i words = eight(_mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), packed(words));
    }
    if (i < count) {
        // The last values: lanes are independent, so zeros stand in for those past the end.
        alignas(16) std::uint16_t tail[8];
        const __m256i live = live_mask(int(count - i));
        const __m256i words = eight(_mm256_maskload_ps(gate + i, live), _mm256_maskload_ps(up + i, live));
        _mm_store_si128(reinterpret_cast<__m128i*>(tail), packed(words));
        for (std::size_t j = 0; i + j < count; ++j) { out[i + j] = tail[j]; }
    }
}

} // namespace ninfer::ops::gguf_cpu_detail
