// AW1 Glimmer gate: HostRows (CPU rows over the handshake, as the executor runs a host layer's
// projections) against the GPU's GGUF vector product of the same stored bytes (gguf_project with
// GgufColumnsAlone, the exact verification route), memcmp on the FP32 outputs, at decode and
// verification widths 1..16 and in a captured CUDA graph. Real Muse Glimmer UD-Q4_K_XL tensors.
// Usage: ninfer_aw1_host_rows_exact <gguf> [layer]
#include "models/muse_glimmer/host_rows.h"

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "core/arena.h"

#include <cuda_bf16.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

struct Tensor_ {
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
void skip_value(const std::uint8_t*& p, std::uint32_t t) {
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { rs(p); return; }
    if (t == 9) {
        const auto et = rd<std::uint32_t>(p);
        const auto n  = rd<std::uint64_t>(p);
        for (std::uint64_t i = 0; i < n; ++i) { skip_value(p, et); }
        return;
    }
    p += size[t];
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [layer]\n", argv[0]);
        return 2;
    }
    const int layer = argc > 2 ? std::atoi(argv[2]) : 40;
    const int fd    = open(argv[1], O_RDONLY);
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
        skip_value(p, t);
    }
    std::map<std::string, Tensor_> tensors;
    for (std::uint64_t i = 0; i < nt; ++i) {
        Tensor_ t;
        const auto name = rs(p);
        const auto nd   = rd<std::uint32_t>(p);
        for (std::uint32_t d = 0; d < nd; ++d) { t.dims.push_back(rd<std::uint64_t>(p)); }
        t.type        = rd<std::uint32_t>(p);
        t.offset      = rd<std::uint64_t>(p);
        tensors[name] = t;
    }
    const std::uint64_t data = (std::uint64_t(p - base) + align - 1) / align * align;

    DeviceContext device(0);
    cudaStream_t stream = device.stream;

    // The projections a host layer runs: [Q; K; V; gate] of one input, O, [gate; up], down.
    const std::vector<std::vector<std::string>> projections = {
        {"attn_q", "attn_k", "attn_v", "attn_gate"}, {"attn_output"}, {"ffn_gate", "ffn_up"},
        {"ffn_down"}};
    struct Built {
        std::vector<Weight> host;   // mapped pinned host bytes, as --host-layers-from binds them
        std::vector<Weight> dev;    // device copies, the GPU reference
        std::vector<DeviceBuffer> dev_bytes;
        int rows = 0, k = 0;
    };
    std::vector<Built> built;
    std::vector<std::unique_ptr<PinnedHostBuffer>> pinned;
    int max_k = 0, max_rows = 0;
    for (const auto& names : projections) {
        Built b;
        for (const auto& n : names) {
            const Tensor_& t = tensors.at("blk." + std::to_string(layer) + "." + n + ".weight");
            if (t.type != 12) {
                std::fprintf(stderr, "%s is not Q4_K\n", n.c_str());
                return 1;
            }
            const int k = int(t.dims[0]), rows = int(t.dims[1]);
            const std::size_t bytes = std::size_t(k / 256) * 144 * std::size_t(rows);
            pinned.push_back(std::make_unique<PinnedHostBuffer>(bytes));
            std::memcpy(pinned.back()->data(), base + data + t.offset, bytes);
            Weight w;
            w.qtype  = QType::GGUF_Q4_K;
            w.layout = QuantLayout::GgufBlocks;
            w.n      = rows;
            w.k      = k;
            w.qdata  = pinned.back()->data();
            w.payload       = w.qdata;
            w.payload_bytes = bytes;
            b.host.push_back(w);
            b.dev_bytes.emplace_back(bytes);
            b.dev_bytes.back().copy_from_host(pinned.back()->data(), bytes);
            Weight d = w;
            d.qdata  = b.dev_bytes.back().p;
            d.payload = d.qdata;
            b.dev.push_back(d);
            b.rows += rows;
            b.k = k;
        }
        max_k    = std::max(max_k, b.k);
        max_rows = std::max(max_rows, b.rows);
        built.push_back(std::move(b));
    }

    models::muse_glimmer::HostRowsOptions o;
    o.max_tokens = 64;
    models::muse_glimmer::HostRows host(device.rank(0), o, max_k, max_rows);
    std::vector<int> tags;
    for (const Built& b : built) {
        std::vector<const Weight*> parts;
        for (const Weight& w : b.host) { parts.push_back(&w); }
        tags.push_back(host.add(parts));
    }

    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    WorkspaceArena workspace(std::size_t(256) << 20);
    int failures = 0, checks = 0;
    const ops::detail::GgufColumnsAlone alone(true);
    for (const int t : {1, 2, 3, 4, 5, 7, 8, 9, 12, 16}) {
        for (std::size_t j = 0; j < built.size(); ++j) {
            const Built& b = built[j];
            std::vector<__nv_bfloat16> x(std::size_t(b.k) * t);
            for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
            DeviceBuffer dx(x.size() * 2), dcpu(std::size_t(b.rows) * t * 4),
                dgpu(std::size_t(b.rows) * t * 4);
            dx.copy_from_host(x.data(), x.size() * 2);
            // The GPU's exact verification route.
            const Tensor in(dx.p, DType::BF16, {b.k, t});
            std::vector<ops::detail::GgufProduct> products(b.dev.size());
            std::int32_t row = 0;
            for (std::size_t i = 0; i < b.dev.size(); ++i) {
                products[i].weight   = &b.dev[i];
                products[i].row      = row;
                products[i].f32      = static_cast<float*>(dgpu.p);
                products[i].f32_rows = b.rows;
                row += b.dev[i].n;
            }
            ops::detail::gguf_project(in, products, workspace, stream);
            host.project(tags[j], static_cast<const __nv_bfloat16*>(dx.p), t,
                         static_cast<float*>(dcpu.p), stream);
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            host.check();
            std::vector<float> a(std::size_t(b.rows) * t), g(a.size());
            dcpu.copy_to_host(a.data(), a.size() * 4);
            dgpu.copy_to_host(g.data(), g.size() * 4);
            const bool same = std::memcmp(a.data(), g.data(), a.size() * 4) == 0;
            std::size_t differ = 0;
            for (std::size_t i = 0; i < a.size(); ++i) { differ += a[i] != g[i]; }
            ++checks;
            if (!same) {
                ++failures;
                std::printf("MISMATCH projection %zu t=%d: %zu of %zu values differ\n", j, t,
                            differ, a.size());
            }
        }
    }
    // AW1 M3 elastic residency: whole matrices on the device, then released back to the normal
    // CPU+GPU row split. Both directions must reproduce the all-device product bit for bit.
    {
        const std::size_t j = 2; // [ffn_gate; ffn_up], the paired FFN projection
        const Built& b = built[j];
        for (std::size_t i = 0; i < b.host.size(); ++i) {
            host.set_share(tags[j], i, b.host[i].n);
            host.set_resident(tags[j], i, b.host[i].n, b.dev[i].qdata);
        }
        for (const int t : {1, 2, 6, 16}) {
            std::vector<__nv_bfloat16> x(std::size_t(b.k) * t);
            for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
            DeviceBuffer dx(x.size() * 2), dcpu(std::size_t(b.rows) * t * 4),
                dgpu(std::size_t(b.rows) * t * 4);
            dx.copy_from_host(x.data(), x.size() * 2);
            const Tensor in(dx.p, DType::BF16, {b.k, t});
            std::vector<ops::detail::GgufProduct> products(b.dev.size());
            std::int32_t row = 0;
            for (std::size_t i = 0; i < b.dev.size(); ++i) {
                products[i].weight = &b.dev[i];
                products[i].row = row;
                products[i].f32 = static_cast<float*>(dgpu.p);
                products[i].f32_rows = b.rows;
                row += b.dev[i].n;
            }
            ops::detail::gguf_project(in, products, workspace, stream);
            host.project(tags[j], static_cast<const __nv_bfloat16*>(dx.p), t,
                         static_cast<float*>(dcpu.p), stream, &workspace);
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            host.check();
            std::vector<float> a(std::size_t(b.rows) * t), g(a.size());
            dcpu.copy_to_host(a.data(), a.size() * 4);
            dgpu.copy_to_host(g.data(), g.size() * 4);
            ++checks;
            if (std::memcmp(a.data(), g.data(), a.size() * 4) != 0) {
                ++failures;
                std::printf("MISMATCH resident projection %zu t=%d\n", j, t);
            }
        }
        host.release_resident();
        for (std::size_t i = 0; i < b.host.size(); ++i) {
            ++checks;
            if (host.share(tags[j], i) != int(b.host[i].n * 0.08) / 32 * 32) {
                ++failures;
                std::printf("MISMATCH restored share part %zu\n", i);
            }
        }
        for (const int t : {2, 6}) {
            std::vector<__nv_bfloat16> x(std::size_t(b.k) * t);
            for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
            DeviceBuffer dx(x.size() * 2), dcpu(std::size_t(b.rows) * t * 4),
                dgpu(std::size_t(b.rows) * t * 4);
            dx.copy_from_host(x.data(), x.size() * 2);
            const Tensor in(dx.p, DType::BF16, {b.k, t});
            std::vector<ops::detail::GgufProduct> products(b.dev.size());
            std::int32_t row = 0;
            for (std::size_t i = 0; i < b.dev.size(); ++i) {
                products[i].weight = &b.dev[i];
                products[i].row = row;
                products[i].f32 = static_cast<float*>(dgpu.p);
                products[i].f32_rows = b.rows;
                row += b.dev[i].n;
            }
            ops::detail::gguf_project(in, products, workspace, stream);
            host.project(tags[j], static_cast<const __nv_bfloat16*>(dx.p), t,
                         static_cast<float*>(dcpu.p), stream, &workspace);
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            host.check();
            std::vector<float> a(std::size_t(b.rows) * t), g(a.size());
            dcpu.copy_to_host(a.data(), a.size() * 4);
            dgpu.copy_to_host(g.data(), g.size() * 4);
            ++checks;
            if (std::memcmp(a.data(), g.data(), a.size() * 4) != 0) {
                ++failures;
                std::printf("MISMATCH released projection %zu t=%d\n", j, t);
            }
        }
    }

    // The same in a captured graph: the stream waits for the CPU on the device.
    {
        const Built& b = built[0];
        const int t    = 4;
        std::vector<__nv_bfloat16> x(std::size_t(b.k) * t);
        for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
        DeviceBuffer dx(x.size() * 2), dcpu(std::size_t(b.rows) * t * 4);
        dx.copy_from_host(x.data(), x.size() * 2);
        host.project(tags[0], static_cast<const __nv_bfloat16*>(dx.p), t,
                     static_cast<float*>(dcpu.p), stream);
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::vector<float> eager(std::size_t(b.rows) * t), replay(eager.size());
        dcpu.copy_to_host(eager.data(), eager.size() * 4);
        CUDA_CHECK(cudaMemsetAsync(dcpu.p, 0, eager.size() * 4, stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        host.project(tags[0], static_cast<const __nv_bfloat16*>(dx.p), t,
                     static_cast<float*>(dcpu.p), stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 3; ++i) { CUDA_CHECK(cudaGraphLaunch(exec, stream)); }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        host.check();
        dcpu.copy_to_host(replay.data(), replay.size() * 4);
        ++checks;
        if (std::memcmp(eager.data(), replay.data(), eager.size() * 4) != 0) {
            ++failures;
            std::printf("MISMATCH graph replay\n");
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    // AW1 M2 mixed projection: [Q; K; V; gate] with Q and gate on the device and K and V on the
    // host (a job of the host parts only, its rows staged and placed as the executor's routed()
    // does), the device parts issued through project()'s `beside` hook while the CPU computes.
    // Against the all-device product: memcmp at decode and verification widths.
    {
        const Built& b = built[0];
        std::vector<const Weight*> host_parts = {&b.host[1], &b.host[2]};
        const int host_n = b.host[1].n + b.host[2].n;
        models::muse_glimmer::HostRows mixed(device.rank(0), o, max_k, host_n);
        const int tag = mixed.add(host_parts);
        for (const int t : {1, 2, 5, 6, 8, 16}) {
            std::vector<__nv_bfloat16> x(std::size_t(b.k) * t);
            for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
            DeviceBuffer dx(x.size() * 2), dmix(std::size_t(b.rows) * t * 4),
                dgpu(std::size_t(b.rows) * t * 4), staged(std::size_t(host_n) * t * 4);
            dx.copy_from_host(x.data(), x.size() * 2);
            const Tensor in(dx.p, DType::BF16, {b.k, t});
            const auto products_into = [&](float* out, bool device_only) {
                std::vector<ops::detail::GgufProduct> products;
                std::int32_t row = 0;
                for (std::size_t i = 0; i < b.dev.size(); ++i) {
                    if (!device_only || i == 0 || i == 3) {
                        ops::detail::GgufProduct pr;
                        pr.weight   = &b.dev[i];
                        pr.row      = row;
                        pr.f32      = out;
                        pr.f32_rows = b.rows;
                        products.push_back(pr);
                    }
                    row += b.dev[i].n;
                }
                ops::detail::gguf_project(in, products, workspace, stream);
            };
            products_into(static_cast<float*>(dgpu.p), false);
            const std::function<void()> beside = [&] {
                products_into(static_cast<float*>(dmix.p), true);
            };
            mixed.project(tag, static_cast<const __nv_bfloat16*>(dx.p), t,
                          static_cast<float*>(staged.p), stream, &workspace, &beside);
            int row = b.dev[0].n, at = 0;
            for (int i = 1; i <= 2; ++i) {
                CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float*>(dmix.p) + row,
                                             std::size_t(b.rows) * 4,
                                             static_cast<float*>(staged.p) + at,
                                             std::size_t(host_n) * 4, std::size_t(b.dev[i].n) * 4,
                                             std::size_t(t), cudaMemcpyDeviceToDevice, stream));
                row += b.dev[i].n;
                at += b.dev[i].n;
            }
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            mixed.check();
            std::vector<float> a(std::size_t(b.rows) * t), g(a.size());
            dmix.copy_to_host(a.data(), a.size() * 4);
            dgpu.copy_to_host(g.data(), g.size() * 4);
            ++checks;
            if (std::memcmp(a.data(), g.data(), a.size() * 4) != 0) {
                ++failures;
                std::printf("MISMATCH mixed qkvg t=%d\n", t);
            }
        }
    }
    // AW1 M2 streaming: a wide pass's product of a ring copy (the host bytes copied to another
    // device buffer, as stream_ring holds them) against the resident device matrix, matrix route.
    {
        const ops::detail::GgufColumnsAlone matrix(false);
        for (std::size_t j = 0; j < built.size(); ++j) {
            const Built& b = built[j];
            std::vector<DeviceBuffer> ring;
            std::vector<Weight> copies;
            for (std::size_t i = 0; i < b.host.size(); ++i) {
                ring.emplace_back(std::size_t(b.host[i].payload_bytes));
                CUDA_CHECK(cudaMemcpyAsync(ring.back().p, b.host[i].qdata, b.host[i].payload_bytes,
                                           cudaMemcpyHostToDevice, stream));
                Weight w  = b.dev[i];
                w.qdata   = ring.back().p;
                w.payload = w.qdata;
                copies.push_back(w);
            }
            for (const int t : {9, 64, 255, 256, 257, 512}) {
                std::vector<__nv_bfloat16> x(std::size_t(b.k) * t);
                for (auto& v : x) { v = __float2bfloat16(normal(rng)); }
                DeviceBuffer dx(x.size() * 2), d1(std::size_t(b.rows) * t * 4),
                    d2(std::size_t(b.rows) * t * 4);
                dx.copy_from_host(x.data(), x.size() * 2);
                const Tensor in(dx.p, DType::BF16, {b.k, t});
                for (int pass = 0; pass < 2; ++pass) {
                    const auto& ws = pass == 0 ? b.dev : copies;
                    std::vector<ops::detail::GgufProduct> products(ws.size());
                    std::int32_t row = 0;
                    for (std::size_t i = 0; i < ws.size(); ++i) {
                        products[i].weight   = &ws[i];
                        products[i].row      = row;
                        products[i].f32      = static_cast<float*>(pass == 0 ? d1.p : d2.p);
                        products[i].f32_rows = b.rows;
                        row += ws[i].n;
                    }
                    ops::detail::gguf_project(in, products, workspace, stream);
                }
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                std::vector<float> a(std::size_t(b.rows) * t), g(a.size());
                d1.copy_to_host(a.data(), a.size() * 4);
                d2.copy_to_host(g.data(), g.size() * 4);
                ++checks;
                if (std::memcmp(a.data(), g.data(), a.size() * 4) != 0) {
                    ++failures;
                    std::printf("MISMATCH streamed projection %zu t=%d\n", j, t);
                }
            }
        }
    }
    const auto s = host.stats();
    std::printf("host rows exact gate, layer %d: %d of %d memcmp checks equal (%llu calls, %.2f "
                "GiB read on the CPU)\n",
                layer, checks - failures, checks, static_cast<unsigned long long>(s.calls),
                double(s.cpu_bytes) / double(1ULL << 30));
    return failures == 0 ? 0 : 1;
}
