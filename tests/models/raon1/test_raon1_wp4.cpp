// WP4 (per-layer latency kernels) unit tests: every fused / re-scheduled kernel is compared bit for bit
// (memcmp) with the kernels it replaces, on production shapes (hidden 2560, 128 experts, top-6) and
// on adversarial inputs (exact ties, NaN, +-inf, fewer candidates than top_k, the held-expert bonus).
#include "core/device_buffer.h"
#include "models/raon1/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace ninfer;
namespace rn = ninfer::models::raon1;

#define WCHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)
#define WCUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA FAIL at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

template <class T> DeviceBuffer upload(const std::vector<T>& h) {
    DeviceBuffer d(std::max<std::size_t>(h.size() * sizeof(T), 16));
    WCUDA(cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> download(const DeviceBuffer& d, std::size_t n) {
    std::vector<T> h(n);
    WCUDA(cudaMemcpy(h.data(), d.p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// ------------------------------------------------------------------------------------------------
// Router: warp-per-token vs the reference one-thread-per-token kernel.
// ------------------------------------------------------------------------------------------------
struct RouteCase {
    int tokens, experts, top_k;
    int mode;       // 0 gaussian, 1 heavy ties, 2 NaN/inf sprinkled, 3 mostly NaN (fewer than top_k candidates)
    bool with_bias; // router bias vector
    bool held;      // expert-held bonus
};

void run_route_case(const RouteCase& c, std::mt19937& rng, cudaStream_t stream) {
    const int T = c.tokens, E = c.experts, K = c.top_k;
    std::normal_distribution<float> nd(0.0F, 2.0F);
    std::uniform_int_distribution<int> pick(0, 7);
    std::vector<float> logits(std::size_t(T) * E), bias(E);
    for (auto& x : logits) {
        switch (c.mode) {
        case 1: x = float(pick(rng)) * 0.5F - 2.0F; break; // 8 distinct values -> many exact ties
        default: x = nd(rng); break;
        }
    }
    if (c.mode == 2 || c.mode == 3) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        std::uniform_real_distribution<float> u(0.0F, 1.0F);
        for (auto& x : logits) {
            const float r = u(rng);
            if (c.mode == 3) {
                if (r < 0.97F) x = nan;
                else if (r < 0.985F) x = inf;
            } else {
                if (r < 0.03F) x = nan;
                else if (r < 0.05F) x = inf;
                else if (r < 0.07F) x = -inf;
                else if (r < 0.09F) x = 120.0F;  // sigmoid saturates to exactly 1 -> ties after bias
                else if (r < 0.11F) x = -120.0F; // sigmoid underflows to 0
            }
        }
    }
    for (auto& x : bias) x = c.mode == 1 ? float(pick(rng)) * 0.25F : nd(rng) * 0.05F;
    // the held-expert bonus: tables[e] lies in [low, high) for a third of the experts, in a lent range for some
    std::vector<std::uintptr_t> table(E), ranges = {0x2000000, 0x2000100, 0x3000000, 0x3000100};
    const std::uintptr_t low = 0x1000000, high = 0x1000000 + 0x10000;
    for (int e = 0; e < E; ++e) {
        const int r = pick(rng);
        table[e] = r < 2 ? low + 16 * std::uintptr_t(e) : (r == 2 ? 0x2000010 : 0x5000000 + std::uintptr_t(e));
    }
    DeviceBuffer d_lg = upload(logits), d_bias = upload(bias), d_table = upload(table), d_ranges = upload(ranges);
    ExpertRouteBias held{};
    if (c.held) {
        held.tables = static_cast<const void* const*>(d_table.p);
        held.low = low; held.high = high;
        held.ranges = static_cast<const std::uintptr_t*>(d_ranges.p);
        held.count = 2;
        held.bias = 0.375F;
    }
    DeviceBuffer ids_a(std::size_t(T) * K * 4), ids_b(std::size_t(T) * K * 4);
    DeviceBuffer w_a(std::size_t(T) * K * 4), w_b(std::size_t(T) * K * 4);
    WCUDA(cudaMemset(ids_a.p, 0xAB, std::size_t(T) * K * 4));
    WCUDA(cudaMemset(ids_b.p, 0xCD, std::size_t(T) * K * 4));
    WCUDA(cudaMemset(w_a.p, 0xAB, std::size_t(T) * K * 4));
    WCUDA(cudaMemset(w_b.p, 0xCD, std::size_t(T) * K * 4));
    const float scale = 2.5F;
    const float* bptr = c.with_bias ? static_cast<const float*>(d_bias.p) : nullptr;
    rn::kernels::route_sigmoid_bias_reference(static_cast<const float*>(d_lg.p), bptr, T, E, K, scale,
                                              static_cast<std::int32_t*>(ids_a.p),
                                              static_cast<float*>(w_a.p), stream, held);
    rn::kernels::route_sigmoid_bias(static_cast<const float*>(d_lg.p), bptr, T, E, K, scale,
                                    static_cast<std::int32_t*>(ids_b.p), static_cast<float*>(w_b.p),
                                    stream, held);
    WCUDA(cudaStreamSynchronize(stream));
    const auto ia = download<std::int32_t>(ids_a, std::size_t(T) * K), ib = download<std::int32_t>(ids_b, std::size_t(T) * K);
    const auto wa = download<std::uint32_t>(w_a, std::size_t(T) * K), wb = download<std::uint32_t>(w_b, std::size_t(T) * K);
    for (std::size_t i = 0; i < ia.size(); ++i) {
        if (ia[i] != ib[i] || wa[i] != wb[i]) {
            std::fprintf(stderr, "route mismatch T=%d E=%d K=%d mode=%d bias=%d held=%d at token %zu rank %zu: id %d vs %d, w %08x vs %08x\n",
                         T, E, K, c.mode, int(c.with_bias), int(c.held), i / K, i % K, ia[i], ib[i], wa[i], wb[i]);
            std::exit(1);
        }
    }
}

void test_route_warp_bit_exact(cudaStream_t stream) {
    std::mt19937 rng(20261228);
    int cases = 0;
    const int shapes[][3] = {{1, 128, 6}, {2, 128, 6}, {3, 128, 6}, {8, 128, 6}, {9, 128, 6}, {64, 128, 6}, {777, 128, 6},
                             {5, 64, 8}, {5, 256, 10}, {5, 512, 16}, {5, 100, 6}, {5, 33, 6}, {5, 128, 1}, {5, 128, 16},
                             {5, 4, 6}, {5, 40, 16}, {4, 300, 6}};
    for (const auto& sh : shapes) {
        for (int mode = 0; mode < 4; ++mode) {
            for (int bias = 0; bias < 2; ++bias) {
                for (int held = 0; held < 2; ++held) {
                    // several random draws for the small production shapes
                    const int reps = (sh[0] <= 9 && sh[1] == 128 && sh[2] == 6) ? 40 : 3;
                    for (int rep = 0; rep < reps; ++rep) {
                        run_route_case({sh[0], sh[1], sh[2], mode, bias != 0, held != 0}, rng, stream);
                        ++cases;
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_route_warp_bit_exact (%d cases; ids and weight bits identical to the one-thread router)\n", cases);
}

} // namespace

void run_raon1_wp4_tests(cudaStream_t stream) {
    test_route_warp_bit_exact(stream);
}
