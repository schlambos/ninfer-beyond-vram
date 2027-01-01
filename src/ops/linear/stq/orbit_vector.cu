#include "ops/linear/stq/orbit_vector.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "core/qtype.h"
#include "ninfer/ops/moe_expert_prefetch.h"
#include "ops/common/device_tier.h"
#include "ops/linear/stq/narrow_tiles.cuh"

#include <orbitquant/stq.h>
// The header also defines two kernels that are no templates: the library's unit has them.
#define interleave_kernel       orbit_vector_interleave_kernel
#define volta_interleave_kernel orbit_vector_volta_interleave_kernel
#include <orbitquant/stq_product.cuh>
#undef interleave_kernel
#undef volta_interleave_kernel

#include <algorithm>
#include <array>
#include <mutex>

namespace ninfer::ops::detail {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kGroup = orbit::cuda::kGroupTiles;

// The library's OneRow and FewRows with this unit's launch bounds, two blocks of 512 threads or
// three of 256 beside others of any kernel, and with a place that moves by whole groups of tiles.
template <int kBands>
struct Bounds {
    static constexpr int kBlocks = kBands == 1 ? 2 : 3, kThreads = kBands == 1 ? 512 : 256;
};

struct OneRow : orbit::cuda::OneRow {
    const std::uint32_t* at;

    __device__ __forceinline__ OneRow(const void* x, const orbit::cuda::Tiles& tiles, int rows,
                                      int lane, int group)
        : orbit::cuda::OneRow(x, tiles, 0, rows, lane), at(words + group * kGroup * 4) {}

    __device__ __forceinline__ void load() {
#pragma unroll
        for (int i = 0; i < kGroup; ++i) { values[i] = make_uint2(at[4 * i], at[4 * i + 2]); }
    }

    __device__ __forceinline__ void move(int groups) { at += groups * kGroup * 4; }

    // The group of the row's end, some of whose tiles are not there.
    __device__ __forceinline__ void load_end(int group) { orbit::cuda::OneRow::load(group); }
};

struct FewRows : orbit::cuda::FewRows {
    const std::uint32_t* at;

    __device__ __forceinline__ FewRows(const void* x, const orbit::cuda::Tiles& tiles, int rows,
                                       int lane, int group)
        : orbit::cuda::FewRows(x, tiles, 0, rows, lane), at(words + (group * kGroup + quad) * 4) {}

    __device__ __forceinline__ void load() {
        const uint4 v     = *reinterpret_cast<const uint4*>(at);
        std::uint32_t w[] = {__byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                             __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632)};
        swap_words(w[0], w[2], w[1], w[3], 2);
        swap_words(w[0], w[1], w[2], w[3], 1);
        values = make_uint4(w[0], w[1], w[2], w[3]);
    }

    __device__ __forceinline__ void move(int groups) { at += groups * kGroup * 4; }

    __device__ __forceinline__ void load_end(int group) { orbit::cuda::FewRows::load(group); }
};

constexpr int kTogether  = 6;   // matrices of a launch
constexpr int kShortRows = 256; // tiles

struct Matrix {
    const std::uint32_t* tiles = nullptr;
    const void* norms          = nullptr;
    void* out                  = nullptr;
    int bands                  = 0;
    int first                  = 0; // of its blocks
    int stride                 = 0; // values between two columns of out
    bool bf16                  = false;
};

struct Call {
    Matrix matrix[kTogether];
    const float* scales = nullptr;
    int count = 0, across = 0, columns = 0;
    float factor = 0;
};

// Compile-time 6-bit STQ decoder (rate 96, tile_words 48, lane_bits 48, window_bits 15).
// Each lane's 8 windows span 57 bits starting at (lane * 48 - 9 + 1536) % 1536:
// 3 words for even lanes (off=23) and 2 words for odd lanes (off=7), never 4.
// Bit-exact with orbit::cuda::AnyWindow(lane, AnyWidth(6)), separating loads from decode
// and eliminating the AnyWidth runtime struct so both OneRow and FewRows (columns 1..8) run fast.
struct SixWindow {
    static constexpr int kTileWords = orbit::format(6).tile_words(); // 48
    int w0, w1, w2, off;
    std::uint32_t even, odd; // FP16 Tensor Core operand B (WarpWindow<6>)

    __device__ __forceinline__ explicit SixWindow(int lane) {
        const int start = (lane * 48 - 9 + 1536) % 1536;
        w0              = start / 32;
        w1              = w0 + 1 < kTileWords ? w0 + 1 : 0;
        w2              = w1 + 1 < kTileWords ? w1 + 1 : 0;
        off             = start & 31;
        // exact_sums(6) is false -> kScaleLater = true (1.0f16 in mma, then fma.rn.f16x2).
        constexpr std::uint32_t kOnes = 0x3C003C00U;
        const int column = lane / 4, first = (lane % 4) * 2;
        even = column == first ? kOnes : 0U;
        odd  = column == first + 1 ? kOnes : 0U;
    }

    __device__ __forceinline__ static std::uint32_t hash_slot(std::uint32_t window) {
        constexpr auto kCodebook = orbit::codebook_constants(6);
        return (window * kCodebook.multiplier) & kCodebook.masks[0];
    }

    __device__ __forceinline__ std::uint32_t four_codes(std::uint32_t h0, std::uint32_t h1,
                                                        std::uint32_t h2, std::uint32_t h3) const {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
        constexpr std::uint32_t kFactor2 = 0x10001U * orbit::cuda::code_factor(6);
        constexpr std::uint32_t kRound2  = 0x5E005E00U;
        std::uint32_t first, second;
        constexpr std::uint32_t kZero = 0U;
        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, "
            "{%6, %7}, {%8, %8};"
            : "=r"(first), "=r"(second)
            : "r"(h0), "r"(h2), "r"(h1), "r"(h3), "r"(even), "r"(odd), "r"(kZero));
        asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(first) : "r"(kFactor2), "r"(kRound2));
        asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(second) : "r"(kFactor2), "r"(kRound2));
        return __byte_perm(first, second, 0x6420);
#else
        return __byte_perm(orbit::cuda::two_codes<6>(h0, h1), orbit::cuda::two_codes<6>(h2, h3),
                           0x6420);
#endif
    }

    __device__ __forceinline__ uint2 codes(uint3 words) const {
        const std::uint32_t hi  = __funnelshift_l(words.y, words.x, off);
        const std::uint32_t lo  = __funnelshift_l(words.z, words.y, off);
        const std::uint32_t mid = __funnelshift_l(lo, hi, 18);

        const std::uint32_t h0 = hash_slot(hi >> 17);
        const std::uint32_t h1 = hash_slot((hi << 6) >> 17);
        const std::uint32_t h2 = hash_slot((hi << 12) >> 17);
        const std::uint32_t h3 = hash_slot(mid >> 17);
        const std::uint32_t h4 = hash_slot((mid << 6) >> 17);
        const std::uint32_t h5 = hash_slot((mid << 12) >> 17);
        const std::uint32_t h6 = hash_slot((lo << 4) >> 17);
        const std::uint32_t h7 = hash_slot((lo << 10) >> 17);

        return make_uint2(four_codes(h0, h1, h2, h3), four_codes(h4, h5, h6, h7));
    }
};

struct SixCursor {
    static constexpr int kWords = orbit::format(6).tile_words();
    const std::uint32_t* tile;
    __device__ SixCursor() = default;
    __device__ __forceinline__ SixCursor(const SixWindow&, const std::uint32_t* base) : tile(base) {}
    __device__ __forceinline__ uint3 words_at(const SixWindow& w, int at) const {
        const std::uint32_t* t = tile + at;
        return make_uint3(__ldcs(t + w.w0), __ldcs(t + w.w1), __ldcs(t + w.w2));
    }
    __device__ __forceinline__ uint3 words(const SixWindow& w, int ahead) const {
        return words_at(w, ahead * kWords);
    }
    __device__ __forceinline__ void move(int tiles) { tile += std::ptrdiff_t(tiles) * kWords; }
};

// The library's tiles_kernel over the bands of several matrices: a block takes kBands of the one
// whose blocks hold it, its warps share out the groups of tiles.
template <int kBits, int kBands, class Inputs>
__global__ void __launch_bounds__(Bounds<kBands>::kThreads, Bounds<kBands>::kBlocks)
    matrices_kernel(const void* __restrict__ x, Call c) {
    constexpr int kSums = Inputs::kSums, kLanes = Inputs::kLanes;
    constexpr int kWords = orbit::format(kBits).tile_words(), kCount = kBands * kSums * kLanes;
    ninfer::pdl::arch_enter();
    __shared__ int total[kBands * kSums][kLanes];
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int warps = int(blockDim.x) / 32, block = int(blockIdx.x);
    int at = 0;
    for (int i = 1; i < c.count; ++i) { at = block >= c.matrix[i].first ? i : at; }
    const Matrix own = c.matrix[at];
    const int first  = (block - own.first) * kBands;
    for (int i = thread; i < kCount; i += int(blockDim.x)) { total[i / kLanes][i % kLanes] = 0; }
    __syncthreads();

    using Window = std::conditional_t<kBits == 6, SixWindow, NarrowWindow<kBits, Inputs::warp_window(kBits)>>;
    const Window window(lane);
    const orbit::cuda::Tiles tiles{own.tiles, std::int64_t(c.across) * kWords, kWords, own.bands,
                                   c.across};
    const int groups = (c.across + kGroup - 1) / kGroup, whole = c.across / kGroup;
    Inputs inputs(x, tiles, c.columns, lane, warp);
    std::conditional_t<kBits == 6, SixCursor, TileCursor<kBits, Window>> cursors[kBands];
#pragma unroll
    for (int b = 0; b < kBands; ++b) {
        cursors[b] = {window, tiles.at(min(first + b, own.bands - 1), 0) +
                                  std::int64_t(warp) * kGroup * kWords};
    }
    int sums[kBands][kSums] = {};
    // The words of a group's tiles, decoded into uint2 codes for multiply().
    using Raw = std::conditional_t<kBits == 6, uint3, uint2>;
    Raw raw[kBands][kGroup];
    const auto multiply = [&] {
#pragma unroll
        for (int b = 0; b < kBands; ++b) {
            uint2 decoded[kGroup];
#pragma unroll
            for (int i = 0; i < kGroup; ++i) { decoded[i] = window.codes(raw[b][i]); }
            inputs.multiply(sums[b], decoded);
        }
    };
    int g = warp;
    for (; g < whole; g += warps) {
#pragma unroll
        for (int i = 0; i < kGroup; ++i) {
#pragma unroll
            for (int b = 0; b < kBands; ++b) { raw[b][i] = cursors[b].words(window, i); }
        }
        inputs.load();
#pragma unroll
        for (int b = 0; b < kBands; ++b) { cursors[b].move(warps * kGroup); }
        inputs.move(warps);
        multiply();
    }
    if (g < groups) { // the inputs past the last tile are zero
#pragma unroll
        for (int i = 0; i < kGroup; ++i) {
            const int column = min(i, c.across - 1 - g * kGroup) * kWords;
#pragma unroll
            for (int b = 0; b < kBands; ++b) { raw[b][i] = cursors[b].words_at(window, column); }
        }
        inputs.load_end(g);
        multiply();
    }
#pragma unroll
    for (int i = 0; i < kBands * kSums; ++i) {
        int sum = sums[i / kSums][i % kSums];
#pragma unroll
        for (int step = 1; step < 32 / kLanes; step *= 2) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, step);
        }
        if (lane % (32 / kLanes) == 0) { atomicAdd(&total[i][lane * kLanes / 32], sum); }
    }
    __syncthreads();
    const orbit::cuda::Epilogue epilogue{own.out,
                                         c.scales,
                                         own.norms,
                                         nullptr,
                                         own.bf16 ? orbit::ValueType::kBfloat16
                                                  : orbit::ValueType::kFloat32,
                                         orbit::ValueType::kBfloat16,
                                         c.factor,
                                         c.columns,
                                         own.stride};
    for (int i = thread; i < kCount; i += int(blockDim.x)) {
        const int row = i / kLanes, band = first + row / kSums;
        if (band < own.bands) {
            Inputs::finish(epilogue, 0, band, row % kSums, i % kLanes, total[row][i % kLanes]);
        }
    }
}

struct Card {
    int processors      = 0;
    int capability      = 0; // 75 for sm_75
    std::int64_t cached = 0; // bytes that weight_read_ahead brings into the L2 cache, 0 without it
};

Card current_card() {
    static std::mutex mutex;
    static std::array<Card, 64> known{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= int(known.size())) { return {}; }
    const std::lock_guard lock(mutex);
    Card& card = known[std::size_t(device)];
    if (card.processors == 0) {
        int major = 0, minor = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        card.capability = major * 10 + minor;
        card.cached     = weight_read_ahead_budget(device) / 2;
        CUDA_CHECK(
            cudaDeviceGetAttribute(&card.processors, cudaDevAttrMultiProcessorCount, device));
    }
    return card;
}

// Whether a block takes two bands of a call of `bands`, as measured in turns with one (1 and 8
// columns, RTX 2080 Ti, 3090, 4090, 5090): two share the reads of the input, one leaves fewer
// multiprocessors idle at the end and reads faster from device memory (RTX 4090, 6,656 inputs,
// 133 MB of 4 bits: 924 GB/s against 875).
template <int kBits>
bool takes_pairs(const Card& card, std::int64_t bands, const Call& c) {
    if (bands <= 3 * card.processors || card.capability >= 90) { return false; }
    if (card.cached > 0) {
        const std::int64_t bytes = bands * c.across * orbit::format(kBits).tile_words() * 4;
        return c.across <= kShortRows && bytes <= card.cached;
    }
    return kBits <= 3 || (kBits == 4 ? card.capability >= 80 : c.columns > 1);
}

template <int kBits, class Rows>
void launch(Call& c, const void* x, const Card& card, cudaStream_t stream) {
    std::int64_t bands = 0;
    for (int i = 0; i < c.count; ++i) { bands += c.matrix[i].bands; }
    // Sixteen warps up to a band a multiprocessor, else eight: two blocks stay side by side.
    const bool pairs = takes_pairs<kBits>(card, bands, c);
    const int each = pairs ? 2 : 1, warps = bands <= card.processors ? 16 : 8;
    int blocks = 0;
    for (int i = 0; i < c.count; ++i) {
        c.matrix[i].first = blocks;
        blocks += (c.matrix[i].bands + each - 1) / each;
    }
    pdl::launch_arch(dim3(unsigned(blocks)), unsigned(warps * 32), 0, stream,
                     pairs ? matrices_kernel<kBits, 2, Rows> : matrices_kernel<kBits, 1, Rows>, x,
                     c);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool orbit_vector_products(std::span<const OrbitVectorProduct> products, const std::int8_t* codes,
                           const float* scales, std::int32_t columns, cudaStream_t stream) {
    if (products.empty() || columns > kOrbitVectorColumns) { return false; }
    const Weight& front = *products.front().weight;
    const int bits      = stq_width(front.qtype);
    if (bits < 2 || bits > 6) { return false; }
    if (current_device_tier() < DeviceTier::Turing) { return false; } // no INT8 tensor cores
    const Card card = current_card();
    for (std::size_t first = 0; first < products.size(); first += kTogether) {
        Call c;
        c.scales  = scales;
        c.across  = front.k / orbit::kTile;
        c.columns = columns;
        c.factor  = orbit_factor(front.qtype, front.k, front.rpbh.code_scale);
        for (std::size_t i = first; i < std::min(products.size(), first + kTogether); ++i) {
            const OrbitVectorProduct& p = products[i];
            c.matrix[c.count++]         = {static_cast<const std::uint32_t*>(p.weight->qdata),
                                           p.weight->scales,
                                           p.out,
                                           p.weight->n / orbit::kTile,
                                           0,
                                           p.stride,
                                           p.bf16};
        }
        const auto run = [&]<int kBits>() {
            if (columns == 1) {
                launch<kBits, OneRow>(c, codes, card, stream);
            } else {
                launch<kBits, FewRows>(c, codes, card, stream);
            }
        };
        switch (bits) {
        case 2:
            run.template operator()<2>();
            break;
        case 3:
            run.template operator()<3>();
            break;
        case 4:
            run.template operator()<4>();
            break;
        case 6:
            run.template operator()<6>();
            break;
        default:
            run.template operator()<5>();
            break;
        }
    }
    return true;
}

} // namespace ninfer::ops::detail
