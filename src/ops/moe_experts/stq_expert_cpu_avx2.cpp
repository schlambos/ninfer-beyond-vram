// The integer sums of stq_expert_cpu.h with AVX2, FMA's level without its use, and F16C.
//
// A tile's stream is a circle of bits read from the most significant bit of 32-bit words. Sixteen
// steps at a time, a step's window is the 16 bits that end with its fresh ones (the low 15 of them
// where a window makes one weight), its hash window * multiplier mod 2^32 holds two binary16
// numbers under the codebook's masks, two more after a rotation where a window makes two weights
// (from 1.5 to less than 3 bits), and the INT8 code is their binary16 sum times 4096 * int8_factor,
// rounded to nearest even (orbitquant/stq_format.h).
#include "ops/moe_experts/stq_expert_cpu.h"

#include <orbitquant/stq.h>
#include <orbitquant/stq_format.h>

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace ninfer::ops::stq_cpu_detail {
namespace {

namespace orbit = orbitquant::stq;

// GCC otherwise leaves some of the decoders' shared parts as calls that take a width's constants at
// run time: 1.5 to 2.5 bits took 25 % more time (Ryzen 9 5950X).
#if defined(_MSC_VER)
#    define NINFER_STQ_INLINE __forceinline
#else
#    define NINFER_STQ_INLINE [[gnu::always_inline]] inline
#endif

constexpr int kSteps   = 16; // of a group: one 256-bit register of 16-bit windows
constexpr int kOutputs = 8;  // pairs of outputs o, o + 8 of a tile, 32 slots each
constexpr int kColumns = 4;  // multiplied with one decoding

// How the bytes of a 16-byte load make a group's windows: (high two bytes << shift) | (third byte
// >> (8 - shift)), whose bytes `pair` and `third` move into every 16-bit lane.
struct Windows {
    alignas(32) std::uint8_t pair[32]{};
    alignas(32) std::uint8_t third[32]{};
    alignas(32) std::uint16_t shift[16]{};
};

// The group's stream starts 16 bits after byte `first` of the load. The ends of its steps repeat
// from group to group.
constexpr Windows windows(const orbit::Format& format, int first) {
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

// The codes of eight steps from the two binary16 numbers of each. The binary32 sum is exact;
// x * 8193 - (x * 8193 - x) rounds it to the 11 bits of binary16, to nearest even for every window.
// Where every sum is exact in binary16 no code depends on that rounding.
template <bool kExact>
NINFER_STQ_INLINE __m256i window_codes(__m128i low, __m128i high, __m256 factor) {
    __m256 x = _mm256_add_ps(_mm256_cvtph_ps(low), _mm256_cvtph_ps(high));
    if constexpr (!kExact) {
        const __m256 wide = _mm256_mul_ps(x, _mm256_set1_ps(8193.0F));
        x                 = _mm256_sub_ps(wide, _mm256_sub_ps(wide, x));
    }
    return _mm256_cvtps_epi32(_mm256_mul_ps(x, factor));
}

// Codes or hashes of sixteen steps: of eight steps each, or the low and the high halves of all.
struct Codes {
    __m256i first, second;
};

struct Hashes {
    __m256i low, high;
};

NINFER_STQ_INLINE __m256i windows_of(__m256i bytes, const Windows& at) {
    const __m256i shift = _mm256_load_si256(reinterpret_cast<const __m256i*>(at.shift));
    const __m256i pair =
        _mm256_shuffle_epi8(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(at.pair)));
    const __m256i third =
        _mm256_shuffle_epi8(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(at.third)));
    return _mm256_or_si256(_mm256_mullo_epi16(pair, shift), _mm256_mulhi_epu16(third, shift));
}

NINFER_STQ_INLINE __m256i low_half(std::uint32_t word) {
    return _mm256_set1_epi16(static_cast<short>(word & 0xFFFFU));
}

NINFER_STQ_INLINE __m256i high_half(std::uint32_t word) {
    return _mm256_set1_epi16(static_cast<short>(word >> 16));
}

NINFER_STQ_INLINE Hashes hashes(__m256i window, std::uint32_t multiplier) {
    const __m256i m0 = low_half(multiplier), m1 = high_half(multiplier);
    return {_mm256_mullo_epi16(window, m0),
            _mm256_add_epi16(_mm256_mulhi_epu16(window, m0), _mm256_mullo_epi16(window, m1))};
}

template <bool kExact>
NINFER_STQ_INLINE Codes codes(const Hashes& hash, std::uint32_t mask, __m256 factor) {
    const __m256i low  = _mm256_and_si256(hash.low, low_half(mask));
    const __m256i high = _mm256_and_si256(hash.high, high_half(mask));
    return {window_codes<kExact>(_mm256_castsi256_si128(low), _mm256_castsi256_si128(high), factor),
            window_codes<kExact>(_mm256_extracti128_si256(low, 1),
                                 _mm256_extracti128_si256(high, 1), factor)};
}

// The hashes rotated left by 3 or by 19 bits: the two differ by their halves' places.
NINFER_STQ_INLINE Hashes turned(const Hashes& hash, int turn) {
    const auto half = [](__m256i top, __m256i bottom) {
        return _mm256_or_si256(_mm256_slli_epi16(top, 3), _mm256_srli_epi16(bottom, 13));
    };
    const __m256i low = half(hash.low, hash.high), high = half(hash.high, hash.low);
    return turn == 3 ? Hashes{low, high} : Hashes{high, low};
}

// The 32 slots of a pair of outputs as 16-bit codes, from the windows of the tile's groups.
template <bool kTwo, bool kExact, class GroupWindows>
NINFER_STQ_INLINE Codes output_slots(const orbit::Codebook& codebook, int o, __m256 factor,
                                     GroupWindows&& windows) {
    if constexpr (kTwo) {
        const Hashes hash = hashes(windows(o), codebook.multiplier);
        const Codes even  = codes<kExact>(hash, codebook.masks[0], factor);
        const Codes odd   = codes<kExact>(turned(hash, codebook.turn), codebook.masks[1], factor);
        const auto join   = [](__m256i a, __m256i b) {
            return _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xAA);
        };
        return {join(even.first, odd.first), join(even.second, odd.second)};
    } else {
        const auto half = [&](int group) {
            const Codes c = codes<kExact>(hashes(windows(group), codebook.multiplier),
                                          codebook.masks[0], factor);
            return _mm256_permute4x64_epi64(_mm256_packs_epi32(c.first, c.second), 0xD8);
        };
        const __m256i first = half(2 * o);
        return {first, half(2 * o + 1)};
    }
}

// The first 16 bytes of a tile after its last word, where the first windows of its stream begin.
NINFER_STQ_INLINE __m128i first_bytes(const std::uint8_t* tile, int tile_bytes) {
    return _mm_alignr_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + tile_bytes - 16)), 12);
}

// The sums of `kTokens` columns from token `t` on. A decoder gives a tile's codes output by output.
template <int kTokens, class Decoder>
void sums(const Decoder& decoder, const std::uint8_t* tiles, const StqCpuActivation& x, int t,
          std::int32_t* out) {
    const int count      = x.k() / orbit::kTile;
    const int tbytes     = decoder.tile_bytes();
    const __m256 factor  = _mm256_set1_ps(decoder.factor());
    if constexpr (kTokens == 1) {
        // Single sequential pass over all tiles and input codes: 8 YMM accumulators in registers.
        __m256i sum[kOutputs];
        for (int o = 0; o < kOutputs; ++o) { sum[o] = _mm256_setzero_si256(); }
        const std::int16_t* input = x.codes(t);
        const std::uint8_t* tile  = tiles;
        for (int at = 0; at < count; ++at, tile += tbytes) {
            if (at + 4 < count) {
                _mm_prefetch(reinterpret_cast<const char*>(tile + 4 * tbytes), _MM_HINT_T0);
            }
            const auto* in    = reinterpret_cast<const __m256i*>(input + 32 * at);
            const __m256i in0 = _mm256_loadu_si256(in);
            const __m256i in1 = _mm256_loadu_si256(in + 1);
            for (int o = 0; o < kOutputs; ++o) {
                const Codes c = decoder.slots(tile, o, factor);
                sum[o]        = _mm256_add_epi32(
                    sum[o], _mm256_add_epi32(_mm256_madd_epi16(c.first, in0),
                                             _mm256_madd_epi16(c.second, in1)));
            }
        }
        for (int o = 0; o < kOutputs; ++o) {
            const __m128i four =
                _mm_add_epi32(_mm256_castsi256_si128(sum[o]), _mm256_extracti128_si256(sum[o], 1));
            const __m128i two             = _mm_hadd_epi32(four, four);
            out[t * orbit::kTile + o]     = _mm_cvtsi128_si32(two);
            out[t * orbit::kTile + o + 8] = _mm_extract_epi32(two, 1);
        }
        return;
    }
    if constexpr (kTokens == 2) {
        // Two passes of 4 outputs each (8 YMM accumulators per pass): 4x fewer tile passes.
        const std::int16_t* in_a = x.codes(t);
        const std::int16_t* in_b = x.codes(t + 1);
        for (int o0 = 0; o0 < kOutputs; o0 += 4) {
            __m256i sa[4], sb[4];
            for (int k = 0; k < 4; ++k) {
                sa[k] = _mm256_setzero_si256();
                sb[k] = _mm256_setzero_si256();
            }
            const std::uint8_t* tile = tiles;
            for (int at = 0; at < count; ++at, tile += tbytes) {
                if (at + 4 < count) {
                    _mm_prefetch(reinterpret_cast<const char*>(tile + 4 * tbytes), _MM_HINT_T0);
                }
                const auto* pa    = reinterpret_cast<const __m256i*>(in_a + 32 * at);
                const auto* pb    = reinterpret_cast<const __m256i*>(in_b + 32 * at);
                const __m256i a0  = _mm256_loadu_si256(pa);
                const __m256i a1  = _mm256_loadu_si256(pa + 1);
                const __m256i b0  = _mm256_loadu_si256(pb);
                const __m256i b1  = _mm256_loadu_si256(pb + 1);
                for (int k = 0; k < 4; ++k) {
                    const Codes c = decoder.slots(tile, o0 + k, factor);
                    sa[k]         = _mm256_add_epi32(
                        sa[k], _mm256_add_epi32(_mm256_madd_epi16(c.first, a0),
                                                _mm256_madd_epi16(c.second, a1)));
                    sb[k]         = _mm256_add_epi32(
                        sb[k], _mm256_add_epi32(_mm256_madd_epi16(c.first, b0),
                                                _mm256_madd_epi16(c.second, b1)));
                }
            }
            for (int k = 0; k < 4; ++k) {
                const int o = o0 + k;
                const __m128i fa =
                    _mm_add_epi32(_mm256_castsi256_si128(sa[k]), _mm256_extracti128_si256(sa[k], 1));
                const __m128i ta              = _mm_hadd_epi32(fa, fa);
                out[t * orbit::kTile + o]     = _mm_cvtsi128_si32(ta);
                out[t * orbit::kTile + o + 8] = _mm_extract_epi32(ta, 1);
                const __m128i fb =
                    _mm_add_epi32(_mm256_castsi256_si128(sb[k]), _mm256_extracti128_si256(sb[k], 1));
                const __m128i tb                    = _mm_hadd_epi32(fb, fb);
                out[(t + 1) * orbit::kTile + o]     = _mm_cvtsi128_si32(tb);
                out[(t + 1) * orbit::kTile + o + 8] = _mm_extract_epi32(tb, 1);
            }
        }
        return;
    }
    const std::int16_t* inputs[kTokens];
    for (int i = 0; i < kTokens; ++i) { inputs[i] = x.codes(t + i); }
    // L1-cache blocking over K tiles (64 tiles = ~6 KB STQ3 + ~32 KB inputs) so the 8 output
    // passes reuse each tile from L1d instead of streaming 120 KB from DRAM/L2 eight times.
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
            const std::uint8_t* tile = tiles + std::size_t(at0) * decoder.tile_bytes();
            for (int at = at0; at < at1; ++at, tile += decoder.tile_bytes()) {
                const Codes c = decoder.slots(tile, o, factor);
                for (int i = 0; i < kTokens; ++i) {
                    const auto* in = reinterpret_cast<const __m256i*>(inputs[i] + 32 * at);
                    sum[i]         = _mm256_add_epi32(
                        sum[i],
                        _mm256_add_epi32(_mm256_madd_epi16(c.first, _mm256_loadu_si256(in)),
                                         _mm256_madd_epi16(c.second, _mm256_loadu_si256(in + 1))));
                }
            }
            for (int i = 0; i < kTokens; ++i) { acc[o][i] = sum[i]; }
        }
    }
    for (int o = 0; o < kOutputs; ++o) {
        for (int i = 0; i < kTokens; ++i) {
            // Of every four sums two are output o's and two are o + 8's.
            const __m128i four =
                _mm_add_epi32(_mm256_castsi256_si128(acc[o][i]), _mm256_extracti128_si256(acc[o][i], 1));
            const __m128i two                   = _mm_hadd_epi32(four, four);
            out[(t + i) * orbit::kTile + o]     = _mm_cvtsi128_si32(two);
            out[(t + i) * orbit::kTile + o + 8] = _mm_extract_epi32(two, 1);
        }
    }
}

template <class Decoder>
void run(const Decoder& decoder, const std::uint8_t* tiles, const StqCpuActivation& x,
         std::int32_t* out) {
    int t = 0;
    for (; t + 8 <= x.tokens(); t += 8) { sums<8>(decoder, tiles, x, t, out); }
    for (; t + kColumns <= x.tokens(); t += kColumns) { sums<kColumns>(decoder, tiles, x, t, out); }
    for (; t + 2 <= x.tokens(); t += 2) { sums<2>(decoder, tiles, x, t, out); }
    if (t < x.tokens()) { sums<1>(decoder, tiles, x, t, out); }
}

// The 16 bytes of whole words, from byte `from` of the tile on, that hold a group's windows.
struct Load {
    int from = 0;
    Windows windows{};
};

template <int kBits>
struct Tile {
    static constexpr orbit::Format kFormat     = orbit::format(kBits);
    static constexpr orbit::Codebook kCodebook = orbit::codebook_constants(kBits);
    static constexpr bool kTwo                 = kFormat.values_per_window == 2;
    static constexpr int kGroupBytes           = kFormat.end(kSteps - 1) / 8;
    static constexpr int kGroups               = kFormat.steps() / kSteps;

    // The load of each group. The first group's windows begin two bytes before the tile does, in the
    // tile's last word.
    static constexpr std::array<Load, kGroups> kLoads = [] {
        std::array<Load, kGroups> out{};
        for (int group = 0; group < kGroups; ++group) {
            const int begin = group * kGroupBytes - 2;
            const int from  = std::min(begin / 4 * 4, kFormat.tile_bytes() - 16);
            out[std::size_t(group)] = group == 0 ? Load{0, windows(kFormat, 2)}
                                                 : Load{from, windows(kFormat, begin - from)};
        }
        return out;
    }();

    // The sixteen windows of a group, whose first one starts two bytes before the group.
    static __m256i group_windows(const std::uint8_t* tile, int group) {
        const Load& load = kLoads[std::size_t(group)];
        const __m128i bytes =
            group == 0 ? first_bytes(tile, kFormat.tile_bytes())
                       : _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + load.from));
        const __m256i window = windows_of(_mm256_broadcastsi128_si256(bytes), load.windows);
        return kFormat.window_bits == 16 ? window
                                         : _mm256_and_si256(window, _mm256_set1_epi16(0x7FFF));
    }

    static constexpr int tile_bytes() { return kFormat.tile_bytes(); }

    static constexpr float factor() { return 4096.0F * orbit::int8_factor(kBits); }

    static Codes slots(const std::uint8_t* tile, int o, __m256 factor) {
        return output_slots<kTwo, orbit::exact_sums(kBits)>(
            kCodebook, o, factor, [&](int group) { return group_windows(tile, group); });
    }
};

// The other widths. A group of sixteen steps may begin at any bit, so each half of it, eight
// windows within 11 bytes, has a load of its own, and the places come from tables made once a
// width.
struct AnyLoads {
    struct Group {
        int from[2]{}; // -4: first_bytes
        Windows windows{};
    };

    orbit::Format format;
    orbit::Codebook codebook;
    float factor;
    std::array<Group, 256 / kSteps> groups{};

    explicit AnyLoads(int width)
        : format(orbit::format(width)), codebook(orbit::codebook_constants(width)),
          factor(4096.0F * orbit::int8_factor(width)) {
        for (int step = 0; step < format.steps(); ++step) {
            Group& group   = groups[std::size_t(step / kSteps)];
            const int half = step % kSteps / 8, lane = step % kSteps;
            if (lane % 8 == 0) {
                const int begin = format.end(step) - 16;
                group.from[half] =
                    begin < 0 ? -4 : std::min(begin / 32 * 4, format.tile_bytes() - 16);
            }
            const int start = format.end(step) - 16 - 8 * group.from[half];
            const int at = start / 8, shift = start % 8;
            const auto byte = [](int place) { return static_cast<std::uint8_t>(place ^ 3); };
            group.windows.pair[2 * lane]      = byte(at + 1);
            group.windows.pair[2 * lane + 1]  = byte(at);
            group.windows.third[2 * lane]     = 0x80;
            group.windows.third[2 * lane + 1] = shift == 0 ? std::uint8_t(0x80) : byte(at + 2);
            group.windows.shift[lane]         = static_cast<std::uint16_t>(1 << shift);
        }
    }

    static const AnyLoads& of(int width) {
        static const auto widths = [] {
            std::vector<AnyLoads> all;
            for (int rate = kStqMinRate; rate <= kStqMaxRate; rate += 2) { all.emplace_back(rate); }
            return all;
        }();
        return widths[std::size_t(orbit::format(width).rate() - kStqMinRate) / 2];
    }
};

template <bool kTwo, bool kExact>
struct AnyTile {
    const AnyLoads& loads;

    int tile_bytes() const { return loads.format.tile_bytes(); }

    float factor() const { return loads.factor; }

    Codes slots(const std::uint8_t* tile, int o, __m256 factor) const {
        return output_slots<kTwo, kExact>(loads.codebook, o, factor, [&](int group) {
            const AnyLoads::Group& at = loads.groups[std::size_t(group)];
            const __m128i lo =
                (group == 0 && at.from[0] < 0)
                    ? first_bytes(tile, tile_bytes())
                    : _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + at.from[0]));
            const __m128i hi =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + at.from[1]));
            const __m256i window = windows_of(_mm256_set_m128i(hi, lo), at.windows);
            return kTwo ? window : _mm256_and_si256(window, _mm256_set1_epi16(0x7FFF));
        });
    }
};

template <int kBits>
void own_width(int, const std::uint8_t* tiles, const StqCpuActivation& x, std::int32_t* out) {
    run(Tile<kBits>{}, tiles, x, out);
}

void any_width(int width, const std::uint8_t* tiles, const StqCpuActivation& x, std::int32_t* out) {
    const AnyLoads& loads = AnyLoads::of(width);
    const bool exact      = orbit::exact_sums(width);
    if (loads.format.values_per_window == 2) {
        if (exact) { run(AnyTile<true, true>{loads}, tiles, x, out); }
        else { run(AnyTile<true, false>{loads}, tiles, x, out); }
    } else {
        if (exact) { run(AnyTile<false, true>{loads}, tiles, x, out); }
        else { run(AnyTile<false, false>{loads}, tiles, x, out); }
    }
}

} // namespace

Sums sums_avx2(int width) {
    switch (width) {
    case 24:
        return own_width<24>;
    case 28:
        return own_width<28>;
    case 2:
        return own_width<2>;
    case 40:
        return own_width<40>;
    case 3:
        return own_width<3>;
    case 56:
        return own_width<56>;
    case 4:
        return own_width<4>;
    case 72:
        return own_width<72>;
    case 5:
        return own_width<5>;
    case 6:
        return own_width<6>;
    default:
        return any_width;
    }
}

void fwht_normalize_avx2(float* values, int dim, int block, float normalization) {
    // Stages width=1, 2, 4 in registers (8 floats per YMM), bit-for-bit identical to scalar FWHT.
    if (block >= 8) {
        for (int first = 0; first < dim; first += 8) {
            __m256 v = _mm256_loadu_ps(values + first);
            // width = 1: pairs (0,1), (2,3), (4,5), (6,7)
            {
                const __m256 even = _mm256_moveldup_ps(v);
                const __m256 odd  = _mm256_movehdup_ps(v);
                const __m256 sum  = _mm256_add_ps(even, odd);
                const __m256 diff = _mm256_sub_ps(even, odd);
                v                 = _mm256_blend_ps(sum, diff, 0xAA);
            }
            // width = 2: pairs (0,2),(1,3) and (4,6),(5,7)
            {
                const __m256 lo   = _mm256_shuffle_ps(v, v, 0x44); // [0,1,0,1 | 4,5,4,5]
                const __m256 hi   = _mm256_shuffle_ps(v, v, 0xEE); // [2,3,2,3 | 6,7,6,7]
                const __m256 sum  = _mm256_add_ps(lo, hi);
                const __m256 diff = _mm256_sub_ps(lo, hi);
                v                 = _mm256_blend_ps(sum, diff, 0xCC);
            }
            // width = 4: pairs (0..3, 4..7)
            {
                const __m256 lo   = _mm256_permute2f128_ps(v, v, 0x00);
                const __m256 hi   = _mm256_permute2f128_ps(v, v, 0x11);
                const __m256 sum  = _mm256_add_ps(lo, hi);
                const __m256 diff = _mm256_sub_ps(lo, hi);
                v                 = _mm256_blend_ps(sum, diff, 0xF0);
            }
            _mm256_storeu_ps(values + first, v);
        }
        for (int width = 8; width < block; width *= 2) {
            for (int first = 0; first < dim; first += 2 * width) {
                for (int i = first; i < first + width; i += 8) {
                    const __m256 l = _mm256_loadu_ps(values + i);
                    const __m256 r = _mm256_loadu_ps(values + i + width);
                    _mm256_storeu_ps(values + i, _mm256_add_ps(l, r));
                    _mm256_storeu_ps(values + i + width, _mm256_sub_ps(l, r));
                }
            }
        }
    } else {
        for (int width = 1; width < block; width *= 2) {
            for (int first = 0; first < dim; first += 2 * width) {
                for (int i = first; i < first + width; ++i) {
                    const float l = values[i], r = values[i + width];
                    values[i]         = l + r;
                    values[i + width] = l - r;
                }
            }
        }
    }
    const __m256 norm = _mm256_set1_ps(normalization);
    for (int i = 0; i < dim; i += 8) {
        _mm256_storeu_ps(values + i, _mm256_mul_ps(_mm256_loadu_ps(values + i), norm));
    }
}

float quantize_i8_avx2(const float* values, int dim, std::int8_t* codes) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0F);
    __m256 vpeak           = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        const __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(values + i));
        vpeak          = _mm256_max_ps(vpeak, v);
    }
    const __m128 hi4 = _mm256_extractf128_ps(vpeak, 1);
    __m128 m4        = _mm_max_ps(_mm256_castps256_ps128(vpeak), hi4);
    m4               = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4               = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float peak = _mm_cvtss_f32(m4);
    const float scale = std::max(peak, 1e-12F) / 127.0F;
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vlo    = _mm256_set1_ps(-127.0F);
    const __m256 vhi    = _mm256_set1_ps(127.0F);
    alignas(32) std::int32_t tmp[8];
    for (int i = 0; i < dim; i += 8) {
        const __m256 q = _mm256_div_ps(_mm256_loadu_ps(values + i), vscale);
        const __m256 r = _mm256_round_ps(q, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 c = _mm256_min_ps(_mm256_max_ps(r, vlo), vhi);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), _mm256_cvttps_epi32(c));
        for (int j = 0; j < 8; ++j) { codes[i + j] = static_cast<std::int8_t>(tmp[j]); }
    }
    return scale;
}

} // namespace ninfer::ops::stq_cpu_detail
