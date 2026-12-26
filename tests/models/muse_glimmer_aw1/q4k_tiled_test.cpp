// AW1 Glimmer gate: q4k_tiled_rows against gguf_cpu_rows (the GPU vector kernels' bits) on real
// Muse Glimmer Q4_K matrices, memcmp, widths 1..32, odd row ranges; then the speed of both.
// Usage: ninfer_aw1_q4k_tiled_test <gguf> [layer] [threads]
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
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { return 2; }
    const int layer = argc > 2 ? std::atoi(argv[2]) : 30;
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
    const std::uint64_t data = (std::uint64_t(p - base) + align - 1) / align * align;
    const auto backend = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);

    struct Mat {
        ops::GgufCpuMatrix stored, tiled;
        std::vector<std::uint8_t> repacked;
    };
    std::vector<Mat> mats;
    std::size_t bytes = 0;
    for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate",
                          "ffn_up", "ffn_down"}) {
        const T_& t = tensors.at("blk." + std::to_string(layer) + "." + n + ".weight");
        const int k = int(t.dims[0]), rows = int(t.dims[1]);
        const std::int64_t rb = std::int64_t(k / 256) * 144;
        Mat m;
        m.stored = {QType::GGUF_Q4_K, base + data + t.offset, rb, rows, k};
        m.repacked.resize(std::size_t(rb) * rows);
        ops::q4k_tiled_repack(m.stored.data, m.repacked.data(), std::size_t(rows) * (k / 256));
        m.tiled = m.stored;
        m.tiled.data = m.repacked.data();
        bytes += std::size_t(rb) * rows;
        mats.push_back(std::move(m));
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int failures = 0, checks = 0;
    std::vector<float> scratch(ops::q4k_tiled_scratch_floats(64));
    for (const int tokens : {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 32}) {
        for (const Mat& m : mats) {
            const int k = m.stored.k;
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
            // A range of rows that is not a whole number of tiles, and the whole matrix.
            for (const auto& range : {std::pair<int, int>{3, std::min(m.stored.rows, 3 + 70)},
                                      std::pair<int, int>{0, m.stored.rows}}) {
                std::vector<float> want(std::size_t(m.stored.rows) * tokens, 0.0f), got(want);
                ops::gguf_cpu_rows(m.stored, a, range.first, range.second, want.data(),
                                   std::size_t(m.stored.rows), backend);
                ops::q4k_tiled_rows(m.tiled, codes.data(), a, range.first, range.second, got.data(),
                                    std::size_t(m.stored.rows), scratch.data());
                ++checks;
                if (std::memcmp(want.data(), got.data(), want.size() * 4) != 0) {
                    ++failures;
                    std::size_t d = 0;
                    for (std::size_t i = 0; i < want.size(); ++i) { d += want[i] != got[i]; }
                    std::printf("MISMATCH rows %d x %d t=%d range %d..%d: %zu differ\n",
                                m.stored.rows, k, tokens, range.first, range.second, d);
                    if (failures > 6) { return 1; }
                }
            }
        }
    }
    std::printf("q4k tiled exact: %d of %d memcmp checks equal\n", checks - failures, checks);

    // Speed on a pool, P-cores first, as HostRows runs it.
    CpuSpinPool pool(threads, true);
    pool.spin(true);
    std::vector<RowPart> parts;
    for (const Mat& m : mats) { parts.push_back({m.stored.rows, double(m.stored.k)}); }
    const auto tasks = row_tasks(parts, pool.threads(), 32, 6);
    std::vector<std::vector<float>> scratches(pool.threads() + 1);
    for (const int tokens : {1, 2, 4, 8, 12, 16, 24, 32}) {
        std::map<int, ops::GgufCpuActivation> acts;
        std::map<int, std::vector<std::int8_t>> codes;
        for (const Mat& m : mats) {
            const int k = m.stored.k;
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
            outs[i].resize(std::size_t(mats[i].stored.rows) * tokens);
        }
        thread_local std::vector<float> local;
        const auto run = [&](bool tiled) {
            pool.run(tasks.size(), [&](std::size_t i) {
                const RowTask& t = tasks[i];
                const Mat& m     = mats[t.part];
                if (tiled) {
                    if (local.size() < ops::q4k_tiled_scratch_floats(tokens)) {
                        local.resize(ops::q4k_tiled_scratch_floats(tokens));
                    }
                    ops::q4k_tiled_rows(m.tiled, codes[m.stored.k].data(), acts.at(m.stored.k),
                                        t.begin, t.end, outs[t.part].data(),
                                        std::size_t(m.stored.rows), local.data());
                } else {
                    ops::gguf_cpu_rows(m.stored, acts.at(m.stored.k), t.begin, t.end,
                                       outs[t.part].data(), std::size_t(m.stored.rows), backend);
                }
            });
        };
        double best[2] = {1e9, 1e9};
        for (int v = 0; v < 2; ++v) {
            run(v == 1);
            for (int rep = 0; rep < 4; ++rep) {
                const auto a = std::chrono::steady_clock::now();
                run(v == 1);
                best[v] = std::min(best[v], std::chrono::duration<double>(
                                                std::chrono::steady_clock::now() - a)
                                                .count());
            }
        }
        std::printf("tokens %2d: stored %7.2f ms (%5.1f GB/s)  tiled %7.2f ms (%5.1f GB/s)  x%.2f\n",
                    tokens, best[0] * 1e3, double(bytes) / best[0] / 1e9, best[1] * 1e3,
                    double(bytes) / best[1] / 1e9, best[0] / best[1]);
    }
    pool.spin(false);
    return failures == 0 ? 0 : 1;
}
