// AW1 Glimmer M3: synthetic reversibility, fallback, bounds and product checks for the compact
// Q4_K execution views. No model file is needed.
#include "ops/moe_experts/gguf_cpu_q4k_tiled.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ninfer;

namespace {
int failures = 0, checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

void make_block(std::uint8_t* b, std::uint16_t d, std::uint16_t dmin, const int sc[8],
                const int m[8], int seed) {
    std::memset(b, 0, 144);
    std::memcpy(b, &d, 2);
    std::memcpy(b + 2, &dmin, 2);
    for (int i = 0; i < 4; ++i) {
        b[4 + i] = std::uint8_t((sc[i] & 0x3F) | (((sc[i + 4] >> 4) & 3) << 6));
        b[8 + i] = std::uint8_t((m[i] & 0x3F) | (((m[i + 4] >> 4) & 3) << 6));
        b[12 + i] = std::uint8_t((sc[i + 4] & 0x0F) | ((m[i + 4] & 0x0F) << 4));
    }
    for (int i = 0; i < 128; ++i) { b[16 + i] = std::uint8_t(i * 37 + seed * 11); }
}

ops::Q4KTiledMatrix view_for(const ops::Q4KTiledLayout layout, std::vector<std::uint8_t>& codes,
                             std::vector<std::uint8_t>& meta, std::vector<std::uint32_t>& table,
                             int blocks) {
    const auto info = ops::q4k_tiled_layout_info(layout);
    ops::Q4KTiledMatrix w;
    w.rows = 1;
    w.k = blocks * 256;
    w.blocks = blocks;
    w.code_stride = info.code_stride;
    w.meta_stride = info.meta_stride;
    w.layout = layout;
    if (layout == ops::Q4KTiledLayout::Interleaved144) {
        return ops::q4k_tiled_view(codes.data(), 1, w.k);
    }
    w.codes = codes.data();
    w.meta = meta.data();
    w.table = table.empty() ? nullptr : table.data();
    return w;
}
} // namespace

int main() {
    std::vector<std::uint8_t> source(3 * 144), original;
    const int uniform_a[8] = {37, 37, 37, 37, 37, 37, 37, 37};
    const int uniform_b[8] = {21, 21, 21, 21, 21, 21, 21, 21};
    const int other_sc[8] = {5, 5, 5, 5, 5, 5, 5, 5};
    const int other_m[8] = {63, 63, 63, 63, 63, 63, 63, 63};
    int nonuniform_sc[8], nonuniform_m[8];
    for (int i = 0; i < 8; ++i) { nonuniform_sc[i] = i + 1; nonuniform_m[i] = 63 - i; }
    make_block(source.data(), 0x3C00, 0x3800, uniform_a, uniform_b, 1);
    make_block(source.data() + 144, 0x3A00, 0x3400, other_sc, other_m, 2);
    make_block(source.data() + 288, 0x3800, 0x3000, nonuniform_sc, nonuniform_m, 3);
    original = source;

    const ops::Q4KTiledLayout layouts[] = {
        ops::Q4KTiledLayout::Interleaved144, ops::Q4KTiledLayout::Split144,
        ops::Q4KTiledLayout::Split136, ops::Q4KTiledLayout::Split134,
        ops::Q4KTiledLayout::Split132,
    };
    for (const auto layout : layouts) {
        const auto info = ops::q4k_tiled_layout_info(layout);
        std::vector<std::uint8_t> codes(2 * std::size_t(info.code_stride) + 64, 0xA5);
        std::vector<std::uint8_t> meta(2 * std::size_t(info.meta_stride) + 64, 0x5A);
        std::vector<std::uint32_t> table(65536, 0);
        auto result = ops::q4k_tiled_repack_checked(
            source.data(), 2 * 144, codes.data(), codes.size(),
            layout == ops::Q4KTiledLayout::Interleaved144 ? nullptr : meta.data(), meta.size(),
            table.data(), table.size(), 2, layout);
        check(result.fits && result.error == ops::Q4KTiledError::None, "uniform checked repack fits");
        check(result.nonuniform == 0, "uniform repack has no exceptions");
        auto view = view_for(layout, codes, meta, table, 2);
        for (int block = 0; block < 2; ++block) {
            std::uint8_t restored[144];
            std::memset(restored, 0, sizeof(restored));
            const bool ok = ops::q4k_tiled_restore_block(view, 0, block, restored, sizeof(restored));
            if (layout == ops::Q4KTiledLayout::Split136) {
                check(!ok, "split136 is explicitly not reversible");
            } else {
                check(ok && std::memcmp(restored, source.data() + block * 144, 144) == 0,
                      "complete 144-byte block restored");
            }
        }
        check(std::memcmp(source.data(), original.data(), source.size()) == 0,
              "repack never modifies source bytes");
    }

    for (const auto layout : {ops::Q4KTiledLayout::Split134, ops::Q4KTiledLayout::Split132}) {
        const auto info = ops::q4k_tiled_layout_info(layout);
        std::vector<std::uint8_t> codes(128, 0xA5), meta(16, 0x5A);
        std::vector<std::uint32_t> table(65536, 0);
        auto result = ops::q4k_tiled_repack_checked(
            source.data() + 288, 144, codes.data(), codes.size(), meta.data(), meta.size(),
            table.data(), table.size(), 1, layout);
        check(!result.fits && result.error == ops::Q4KTiledError::NonUniform && result.nonuniform == 1,
              "non-uniform compact block refuses the compact layout");
        check(codes[0] == 0xA5 && meta[0] == 0x5A, "failed compact repack leaves destinations untouched");
    }
    {
        std::vector<std::uint8_t> codes(144, 0), meta(1, 0), restored(144, 0);
        std::vector<std::uint32_t> table(1, 0);
        auto view = ops::q4k_tiled_view(codes.data(), 1, 256);
        auto result = ops::q4k_tiled_repack_checked(source.data() + 288, 144, codes.data(), codes.size(),
                                                    nullptr, 0, nullptr, 0, 1,
                                                    ops::Q4KTiledLayout::Interleaved144);
        check(result.fits, "raw fallback accepts a non-uniform block");
        view = ops::q4k_tiled_view(codes.data(), 1, 256);
        check(ops::q4k_tiled_restore_block(view, 0, 0, restored.data(), restored.size()) &&
                  std::memcmp(restored.data(), source.data() + 288, 144) == 0,
              "raw fallback restores the non-uniform block exactly");
        const auto before = codes;
        result = ops::q4k_tiled_repack_checked(source.data(), 143, codes.data(), codes.size(), nullptr,
                                               0, nullptr, 0, 1, ops::Q4KTiledLayout::Interleaved144);
        check(!result.fits && result.error == ops::Q4KTiledError::TruncatedSource && codes == before,
              "truncated source is rejected before writing");
        result = ops::q4k_tiled_repack_checked(source.data(), 144, codes.data(), 127, nullptr, 0,
                                               nullptr, 0, 1, ops::Q4KTiledLayout::Interleaved144);
        check(!result.fits && result.error == ops::Q4KTiledError::DestinationTooSmall,
              "short destination is rejected");
        result = ops::q4k_tiled_repack_checked(nullptr, 144, codes.data(), codes.size(), nullptr, 0,
                                               nullptr, 0, 1, ops::Q4KTiledLayout::Interleaved144);
        check(!result.fits && result.error == ops::Q4KTiledError::InvalidArgument,
              "null source is rejected");
    }

    // Bitwise products on the two uniform blocks in every layout, and on all three blocks through
    // the raw fallback. The activation and reduction order are the existing CPU oracle's.
    for (const auto layout : layouts) {
        const std::size_t blocks = layout == ops::Q4KTiledLayout::Interleaved144 ? 3 : 2;
        const auto info = ops::q4k_tiled_layout_info(layout);
        std::vector<std::uint8_t> codes(blocks * std::size_t(info.code_stride) + 64, 0);
        std::vector<std::uint8_t> meta(blocks * std::size_t(info.meta_stride) + 64, 0);
        std::vector<std::uint32_t> table(65536, 0);
        auto repack = ops::q4k_tiled_repack_checked(
            source.data(), blocks * 144, codes.data(), codes.size(),
            layout == ops::Q4KTiledLayout::Interleaved144 ? nullptr : meta.data(), meta.size(),
            table.data(), table.size(), blocks, layout);
        check(repack.fits, "product repack fits");
        auto view = view_for(layout, codes, meta, table, int(blocks));
        ops::GgufCpuMatrix stored{QType::GGUF_Q4_K, source.data(),
                                  std::int64_t(blocks) * 144, 1, int(blocks) * 256};
        std::vector<std::uint16_t> x(std::size_t(blocks) * 256 * 2);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const float f = float(int(i % 17) - 8) * 0.25F;
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            x[i] = std::uint16_t(bits >> 16);
        }
        ops::GgufCpuActivation activation(2, int(blocks) * 256);
        activation.prepare_bf16(QType::GGUF_Q4_K, x.data(), std::size_t(blocks) * 256, 2);
        std::vector<std::int8_t> interleaved(std::size_t(blocks) * 256 * 2);
        ops::q4k_tiled_interleave(activation, interleaved.data());
        std::vector<float> want(2), got(2, 0.0F), scratch(ops::q4k_tiled_scratch_floats(2));
        ops::gguf_cpu_rows(stored, activation, 0, 1, want.data(), 1,
                           ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic));
        ops::q4k_tiled_rows(view, interleaved.data(), activation, 0, 1, got.data(), 1, scratch.data());
        check(std::memcmp(want.data(), got.data(), want.size() * 4) == 0,
              "synthetic product is bitwise identical");
    }
    std::printf("synthetic restore/fallback/product: %d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
