// AW1 Glimmer: CPU dense GGUF row products on real Muse Glimmer Q4_K tensors at decode and
// verification widths. Reuses ops::gguf_cpu_rows (the GPU vector kernels' bits), GgufCpuActivation
// scratch reused across calls, CpuSpinPool (performance cores first) and row_tasks(per_thread).
// Prints GB/s of stored weight bytes read per call.
// Usage: ninfer_aw1_dense_cpu_bench <gguf> [threads] [per_thread] [first_layer] [layers]
#include "core/cpu_spin_pool.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

struct Tensor {
    std::uint64_t offset = 0;
    std::vector<std::uint64_t> dims;
    std::uint32_t type = 0;
};

struct Gguf {
    const std::uint8_t* base = nullptr;
    std::size_t size         = 0;
    std::uint64_t data       = 0;
    std::map<std::string, Tensor> tensors;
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

void skip_value(const std::uint8_t*& p, std::uint32_t t) {
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) {
        rs(p);
        return;
    }
    if (t == 9) {
        const auto et = rd<std::uint32_t>(p);
        const auto n  = rd<std::uint64_t>(p);
        for (std::uint64_t i = 0; i < n; ++i) { skip_value(p, et); }
        return;
    }
    p += size[t];
}

Gguf open_gguf(const char* path) {
    Gguf g;
    const int fd = open(path, O_RDONLY);
    struct stat st{};
    fstat(fd, &st);
    g.size = std::size_t(st.st_size);
    g.base = static_cast<const std::uint8_t*>(mmap(nullptr, g.size, PROT_READ, MAP_SHARED, fd, 0));
    const std::uint8_t* p = g.base + 4;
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
        skip_value(p, t);
    }
    for (std::uint64_t i = 0; i < nt; ++i) {
        Tensor t;
        const auto name = rs(p);
        const auto nd   = rd<std::uint32_t>(p);
        for (std::uint32_t d = 0; d < nd; ++d) { t.dims.push_back(rd<std::uint64_t>(p)); }
        t.type          = rd<std::uint32_t>(p);
        t.offset        = rd<std::uint64_t>(p);
        g.tensors[name] = t;
    }
    g.data = (std::uint64_t(p - g.base) + align - 1) / align * align;
    return g;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [threads] [per_thread] [first] [layers]\n", argv[0]);
        return 2;
    }
    const Gguf g                  = open_gguf(argv[1]);
    const std::uint32_t threads   = argc > 2 ? std::uint32_t(std::atoi(argv[2])) : 16;
    const std::uint32_t per_thread = argc > 3 ? std::uint32_t(std::atoi(argv[3])) : 6;
    const int first               = argc > 4 ? std::atoi(argv[4]) : 30;
    const int layers              = argc > 5 ? std::atoi(argv[5]) : 4;
    const char* names[] = {"attn_q", "attn_k",   "attn_v", "attn_gate",
                           "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
    std::vector<ops::GgufCpuMatrix> ms;
    std::size_t bytes = 0;
    for (int l = first; l < first + layers; ++l) {
        for (const char* n : names) {
            const Tensor& t = g.tensors.at("blk." + std::to_string(l) + "." + n + ".weight");
            if (t.type != 12) {
                std::fprintf(stderr, "blk.%d.%s is not Q4_K\n", l, n);
                return 1;
            }
            const int k             = int(t.dims[0]);
            const int rows          = int(t.dims[1]);
            const std::int64_t rb   = std::int64_t(k / 256) * 144;
            ms.push_back({QType::GGUF_Q4_K, g.base + g.data + t.offset, rb, rows, k});
            bytes += std::size_t(rb) * std::size_t(rows);
        }
    }
    // Touch every page once so the measurement reads RAM, as a pinned host block would.
    unsigned sink = 0;
    for (const auto& m : ms) {
        for (std::size_t o = 0; o < std::size_t(m.row_bytes) * std::size_t(m.rows); o += 4096) {
            sink += m.data[o];
        }
    }
    CpuSpinPool pool(threads, true);
    pool.spin(true);
    const auto backend = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);
    std::printf("backend %s threads %u per_thread %u layers %d..%d weights %.1f MiB\n",
                ops::gguf_cpu_backend_name(backend), pool.threads(), per_thread, first,
                first + layers - 1, double(bytes) / 1048576.0);
    std::srand(7);
    for (const int tokens : {1, 2, 4, 8, 12, 16, 24, 32}) {
        // Scratch allocated once per width and reused by every call: one activation per input
        // width, one output per matrix.
        std::map<int, ops::GgufCpuActivation> acts;
        std::vector<std::vector<float>> outs(ms.size());
        for (std::size_t i = 0; i < ms.size(); ++i) {
            const int k = ms[i].k;
            if (acts.count(k) == 0) {
                std::vector<std::uint16_t> x(std::size_t(k) * std::size_t(tokens));
                for (auto& v : x) {
                    const float f = (float(std::rand()) / float(RAND_MAX) - 0.5f) * 2.0f;
                    std::uint32_t b;
                    std::memcpy(&b, &f, 4);
                    v = std::uint16_t(b >> 16);
                }
                ops::GgufCpuActivation a(tokens, k);
                a.prepare_bf16(QType::GGUF_Q4_K, x.data(), std::size_t(k), tokens);
                acts.emplace(k, std::move(a));
            }
            outs[i].resize(std::size_t(ms[i].rows) * std::size_t(tokens));
        }
        std::vector<RowPart> parts;
        for (const auto& m : ms) { parts.push_back({m.rows, double(m.k)}); }
        const auto tasks = row_tasks(parts, pool.threads(), 32, per_thread);
        const auto once  = [&] {
            pool.run(tasks.size(), [&](std::size_t i) {
                const RowTask& t           = tasks[i];
                const ops::GgufCpuMatrix& m = ms[t.part];
                ops::gguf_cpu_rows(m, acts.at(m.k), t.begin, t.end, outs[t.part].data(),
                                   std::size_t(m.rows), backend);
            });
        };
        once();
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            const auto a = std::chrono::steady_clock::now();
            once();
            best = std::min(best,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::printf("tokens %2d: %8.2f ms/call  %6.1f GB/s weights  %7.2f ms/layer\n", tokens,
                    best * 1e3, double(bytes) / best / 1e9, best * 1e3 / layers);
    }
    pool.spin(false);
    return sink == 0xFFFFFFFFu ? 1 : 0;
}
