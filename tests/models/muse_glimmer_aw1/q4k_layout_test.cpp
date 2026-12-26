// AW1 Glimmer M3 gate (track A): the lossless compact Q4_K execution layouts against
// gguf_cpu_rows (the GPU vector kernels' bits) on real Muse Glimmer Q4_K matrices, memcmp, widths
// 1..32, odd row ranges; the byte recovery of every reversible layout; then the speed of each.
// Usage: ninfer_aw1_q4k_layout_test <gguf> [layer] [threads]
#include "core/cpu_spin_pool.h"
#include "ops/moe_experts/gguf_cpu_q4k_tiled.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

namespace {
struct T_ {
    std::uint64_t offset = 0;
    std::vector<std::uint64_t> dims;
    std::uint32_t type = 0;
};
template <class T>
T rd(const std::uint8_t*& p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    p += sizeof v;
    return v;
}
std::string rs(const std::uint8_t*& p) {
    const auto n = rd<std::uint64_t>(p);
    std::string s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
}
void skip(const std::uint8_t*& p, std::uint32_t t) {
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { rs(p); return; }
    if (t == 9) {
        const auto et = rd<std::uint32_t>(p);
        const auto n  = rd<std::uint64_t>(p);
        for (std::uint64_t i = 0; i < n; ++i) { skip(p, et); }
        return;
    }
    p += size[t];
}

struct Mat {
    ops::GgufCpuMatrix stored;
    int rows = 0, k = 0, blocks = 0;
    std::int64_t row_bytes = 0;
    const std::uint8_t* source = nullptr;
};

struct Layout {
    ops::Q4KTiledLayout layout;
    const char* name;
};

constexpr Layout kLayouts[] = {
    {ops::Q4KTiledLayout::Interleaved144, "interleaved144"},
    {ops::Q4KTiledLayout::Split144, "split144"},
    {ops::Q4KTiledLayout::Split136, "split136"},
    {ops::Q4KTiledLayout::Split134, "split134"},
    {ops::Q4KTiledLayout::Split132, "split132"},
};

struct Repacked {
    std::vector<std::uint8_t> codes, meta;
    std::vector<std::uint32_t> table;
    ops::Q4KTiledMatrix view;
    ops::Q4KTiledRepack info;
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { return 2; }
    const int layer            = argc > 2 ? std::atoi(argv[2]) : 30;
    const std::uint32_t threads = argc > 3 ? std::uint32_t(std::atoi(argv[3])) : 16;
    if (!ops::q4k_tiled_available()) {
        std::printf("tiled Q4_K rows unavailable on this CPU\n");
        return 77;
    }
    const int fd = open(argv[1], O_RDONLY);
    struct stat st{};
    fstat(fd, &st);
    const auto* base = static_cast<const std::uint8_t*>(
        mmap(nullptr, std::size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0));
    const std::uint8_t* p = base + 4;
    rd<std::uint32_t>(p);
    const auto nt = rd<std::uint64_t>(p), nkv = rd<std::uint64_t>(p);
    std::uint32_t align = 32;
    for (std::uint64_t i = 0; i < nkv; ++i) {
        const auto key = rs(p);
        const auto t   = rd<std::uint32_t>(p);
        if (key == "general.alignment") {
            const std::uint8_t* q = p;
            align                 = rd<std::uint32_t>(q);
        }
        skip(p, t);
    }
    std::map<std::string, T_> tensors;
    for (std::uint64_t i = 0; i < nt; ++i) {
        T_ t;
        const auto name = rs(p);
        const auto nd   = rd<std::uint32_t>(p);
        for (std::uint32_t d = 0; d < nd; ++d) { t.dims.push_back(rd<std::uint64_t>(p)); }
        t.type        = rd<std::uint32_t>(p);
        t.offset      = rd<std::uint64_t>(p);
        tensors[name] = t;
    }
    const std::uint64_t data  = (std::uint64_t(p - base) + align - 1) / align * align;
    const auto backend        = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);

    std::vector<Mat> mats;
    std::size_t stored_bytes = 0;
    for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate",
                          "ffn_up", "ffn_down"}) {
        const T_& t = tensors.at("blk." + std::to_string(layer) + "." + n + ".weight");
        Mat m;
        m.k         = int(t.dims[0]);
        m.rows      = int(t.dims[1]);
        m.blocks    = m.k / 256;
        m.row_bytes = std::int64_t(m.blocks) * 144;
        m.source    = base + data + t.offset;
        m.stored    = {QType::GGUF_Q4_K, m.source, m.row_bytes, m.rows, m.k};
        stored_bytes += std::size_t(m.row_bytes) * m.rows;
        mats.push_back(m);
    }

    // Every layout of every matrix.
    std::vector<std::vector<Repacked>> all(std::size(kLayouts));
    for (std::size_t li = 0; li < std::size(kLayouts); ++li) {
        for (const Mat& m : mats) {
            Repacked r;
            const auto info = ops::q4k_tiled_layout_info(kLayouts[li].layout);
            const std::size_t blocks = std::size_t(m.rows) * std::size_t(m.blocks);
            r.codes.assign(blocks * std::size_t(info.code_stride) + 64, 0);
            // 64-byte align the code stream.
            std::uint8_t* codes = r.codes.data();
            const auto skew     = std::size_t(64 - (reinterpret_cast<std::uintptr_t>(codes) & 63)) & 63;
            codes += skew;
            r.meta.assign(blocks * std::size_t(info.meta_stride) + 64, 0);
            r.table.assign(65536, 0);
            if (kLayouts[li].layout == ops::Q4KTiledLayout::Interleaved144) {
                r.info = ops::q4k_tiled_repack_layout(m.source, codes, nullptr, nullptr, 0, blocks,
                                                       kLayouts[li].layout);
                r.view = ops::q4k_tiled_view(codes, m.rows, m.k);
            } else {
                r.info = ops::q4k_tiled_repack_layout(m.source, codes, r.meta.data(),
                                                      r.table.data(), r.table.size(), blocks,
                                                      kLayouts[li].layout);
                r.view.codes       = codes;
                r.view.meta        = r.meta.data();
                r.view.table       = r.table.data();
                r.view.rows        = m.rows;
                r.view.k           = m.k;
                r.view.blocks      = m.blocks;
                r.view.code_stride = info.code_stride;
                r.view.meta_stride = info.meta_stride;
                r.view.layout      = kLayouts[li].layout;
            }
            if (!r.info.fits) {
                std::printf("layout %s: matrix %d x %d does not fit (%llu non-uniform blocks)\n",
                            kLayouts[li].name, m.rows, m.k,
                            static_cast<unsigned long long>(r.info.nonuniform));
            }
            all[li].push_back(std::move(r));
        }
    }
    std::printf("layer %d: %zu MiB stored\n", layer, stored_bytes >> 20);
    for (std::size_t li = 0; li < std::size(kLayouts); ++li) {
        std::size_t bytes = 0, table = 0;
        std::uint64_t bad = 0;
        for (const Repacked& r : all[li]) {
            bytes += r.info.code_bytes + r.info.meta_bytes;
            table += r.info.table_entries * 4;
            bad += r.info.nonuniform;
        }
        std::printf("  %-16s %9.2f MiB (%5.2f%% of stored)  tables %7zu B  non-uniform %llu\n",
                    kLayouts[li].name, double(bytes + table) / 1048576.0,
                    100.0 * double(bytes + table) / double(stored_bytes), table,
                    static_cast<unsigned long long>(bad));
    }

    // Byte recovery of every reversible layout, over every block of every matrix.
    int recovery_checks = 0, recovery_failures = 0;
    for (std::size_t li = 0; li < std::size(kLayouts); ++li) {
        if (!ops::q4k_tiled_layout_info(kLayouts[li].layout).reversible) { continue; }
        for (std::size_t mi = 0; mi < mats.size(); ++mi) {
            const Mat& m        = mats[mi];
            const Repacked& r   = all[li][mi];
            if (!r.info.fits) { continue; }
            std::uint8_t header[16];
            for (int row = 0; row < m.rows; ++row) {
                for (int g = 0; g < m.blocks; ++g) {
                    ops::q4k_tiled_header(r.view, row, g, header);
                    const std::uint8_t* want =
                        m.source + std::size_t(row) * std::size_t(m.row_bytes) + std::size_t(g) * 144;
                    ++recovery_checks;
                    if (std::memcmp(header, want, 16) != 0) {
                        if (++recovery_failures <= 4) {
                            std::printf("HEADER RECOVERY MISMATCH %s row %d block %d\n  want:",
                                        kLayouts[li].name, row, g);
                            for (int i = 0; i < 16; ++i) { std::printf(" %02x", want[i]); }
                            std::printf("\n  got: ");
                            for (int i = 0; i < 16; ++i) { std::printf(" %02x", header[i]); }
                            std::printf("\n  meta: ");
                            for (int i = 0; i < 6; ++i) {
                                std::printf(" %02x", r.view.meta[(std::size_t(row) * m.blocks + g) *
                                                                  r.view.meta_stride + i]);
                            }
                            std::printf("\n");
                        }
                    }
                }
            }
        }
    }
    std::printf("header recovery: %d of %d blocks identical\n", recovery_checks - recovery_failures,
                recovery_checks);

    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int failures = 0, checks = 0;
    std::vector<float> scratch(ops::q4k_tiled_scratch_floats(64));
    for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32}) {
        for (std::size_t mi = 0; mi < mats.size(); ++mi) {
            const Mat& m = mats[mi];
            const int k  = m.k;
            std::vector<std::uint16_t> x(std::size_t(k) * tokens);
            for (auto& v : x) {
                const float f = normal(rng) * (1.0f + float(rng() % 7));
                std::uint32_t b;
                std::memcpy(&b, &f, 4);
                v = std::uint16_t(b >> 16);
            }
            ops::GgufCpuActivation a(tokens, k);
            a.prepare_bf16(QType::GGUF_Q4_K, x.data(), std::size_t(k), tokens);
            std::vector<std::int8_t> codes(std::size_t(k) * tokens);
            ops::q4k_tiled_interleave(a, codes.data());
            for (const auto& range : {std::pair<int, int>{3, std::min(m.rows, 3 + 70)},
                                      std::pair<int, int>{0, m.rows}}) {
                std::vector<float> want(std::size_t(m.rows) * tokens, 0.0f);
                ops::gguf_cpu_rows(m.stored, a, range.first, range.second, want.data(),
                                   std::size_t(m.rows), backend);
                for (std::size_t li = 0; li < std::size(kLayouts); ++li) {
                    const Repacked& r = all[li][mi];
                    if (!r.info.fits) { continue; }
                    std::vector<float> got(want.size(), 0.0f);
                    ops::q4k_tiled_rows(r.view, codes.data(), a, range.first, range.second,
                                        got.data(), std::size_t(m.rows), scratch.data());
                    ++checks;
                    if (std::memcmp(want.data(), got.data(), want.size() * 4) != 0) {
                        ++failures;
                        std::size_t d = 0;
                        for (std::size_t i = 0; i < want.size(); ++i) { d += want[i] != got[i]; }
                        std::printf("MISMATCH %s rows %d x %d t=%d range %d..%d: %zu differ\n",
                                    kLayouts[li].name, m.rows, k, tokens, range.first, range.second,
                                    d);
                        if (failures > 8) { return 1; }
                    }
                }
            }
        }
    }
    std::printf("product exactness: %d of %d memcmp checks equal\n", checks - failures, checks);

    // Speed on a pool, P-cores first, as HostRows runs it.
    CpuSpinPool pool(threads, true);
    pool.spin(true);
    std::vector<RowPart> parts;
    for (const Mat& m : mats) { parts.push_back({m.rows, double(m.k)}); }
    const auto tasks = row_tasks(parts, pool.threads(), 32, 6);
    for (const int tokens : {1, 2, 4, 6, 8, 12, 16, 24, 32}) {
        std::map<int, ops::GgufCpuActivation> acts;
        std::map<int, std::vector<std::int8_t>> codes;
        for (const Mat& m : mats) {
            const int k = m.k;
            if (acts.contains(k)) { continue; }
            std::vector<std::uint16_t> x(std::size_t(k) * tokens, 0x3f80);
            for (auto& v : x) {
                const float f = normal(rng);
                std::uint32_t b;
                std::memcpy(&b, &f, 4);
                v = std::uint16_t(b >> 16);
            }
            ops::GgufCpuActivation a(tokens, k);
            a.prepare_bf16(QType::GGUF_Q4_K, x.data(), std::size_t(k), tokens);
            codes[k].resize(std::size_t(k) * tokens);
            ops::q4k_tiled_interleave(a, codes[k].data());
            acts.emplace(k, std::move(a));
        }
        std::vector<std::vector<float>> outs(mats.size());
        for (std::size_t i = 0; i < mats.size(); ++i) {
            outs[i].resize(std::size_t(mats[i].rows) * tokens);
        }
        thread_local std::vector<float> local;
        const auto run = [&](int which) {   // -1: the stored rows, else a layout
            pool.run(tasks.size(), [&](std::size_t i) {
                const RowTask& t = tasks[i];
                const Mat& m     = mats[t.part];
                if (which < 0) {
                    ops::gguf_cpu_rows(m.stored, acts.at(m.k), t.begin, t.end,
                                       outs[t.part].data(), std::size_t(m.rows), backend);
                    return;
                }
                if (local.size() < ops::q4k_tiled_scratch_floats(tokens)) {
                    local.resize(ops::q4k_tiled_scratch_floats(tokens));
                }
                ops::q4k_tiled_rows(all[std::size_t(which)][t.part].view, codes[m.k].data(),
                                    acts.at(m.k), t.begin, t.end, outs[t.part].data(),
                                    std::size_t(m.rows), local.data());
            });
        };
        std::printf("tokens %2d:", tokens);
        double base_ms = 0;
        for (int w = -1; w < int(std::size(kLayouts)); ++w) {
            double best = 1e9;
            run(w);
            for (int rep = 0; rep < 4; ++rep) {
                const auto a = std::chrono::steady_clock::now();
                run(w);
                best = std::min(best, std::chrono::duration<double>(
                                          std::chrono::steady_clock::now() - a)
                                          .count());
            }
            if (w < 0) { base_ms = best * 1e3; }
            std::printf("  %s %6.2f ms %5.1f GB/s", w < 0 ? "stored" : kLayouts[w].name, best * 1e3,
                        double(stored_bytes) / best / 1e9);
        }
        std::printf("  (stored %.2f ms)\n", base_ms);
    }
    pool.spin(false);
    return failures == 0 && recovery_failures == 0 ? 0 : 1;
}
