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


// ------------------------------------------------------------------------------------------------
// Fused hc_post / MoE tail / multi-CTA hc_pre_norm / Q8_1 epilogue vs the kernels they replace.
// ------------------------------------------------------------------------------------------------
constexpr int kH = 2560;

struct HcFixture {
    int T;
    std::vector<float> h, scale, base, norm_w, sub, shared, steer, alphas, post, comb;
    std::vector<__nv_bfloat16> fn;
    std::vector<std::uint64_t> fixed, products;
    std::int32_t flag = 1;
};

HcFixture make_hc_fixture(int T, std::mt19937& rng, float h_scale) {
    HcFixture f;
    f.T = T;
    std::normal_distribution<float> nd(0.0F, 1.0F);
    f.h.resize(std::size_t(T) * 4 * kH);
    for (auto& x : f.h) x = nd(rng) * h_scale;
    f.scale = {0.5F + 0.1F * nd(rng), 0.5F + 0.1F * nd(rng), 0.5F + 0.1F * nd(rng), 0.3F + 0.1F * nd(rng)};
    f.base.resize(17);
    for (auto& x : f.base) x = nd(rng) * 0.1F;
    f.norm_w.resize(kH);
    for (auto& x : f.norm_w) x = 1.0F + 0.1F * nd(rng);
    f.fn.resize(std::size_t(17) * 4 * kH);
    for (auto& x : f.fn) x = __float2bfloat16(nd(rng) * 0.02F);
    f.sub.resize(std::size_t(T) * kH);
    for (auto& x : f.sub) x = nd(rng);
    f.shared.resize(std::size_t(T) * kH);
    for (auto& x : f.shared) x = nd(rng) * 0.5F;
    f.steer.resize(kH);
    for (auto& x : f.steer) x = nd(rng) * 0.1F;
    f.alphas.resize(8);
    for (int t = 0; t < 8; ++t) f.alphas[t] = (t % 3 == 1) ? 0.0F : 0.2F + 0.1F * float(t);
    f.post.resize(std::size_t(T) * 4);
    for (auto& x : f.post) x = 1.0F + 0.5F * nd(rng);
    f.comb.resize(std::size_t(T) * 16);
    for (auto& x : f.comb) x = nd(rng) * 0.7F;
    std::uniform_int_distribution<int> sh(0, 40);
    std::uniform_int_distribution<std::int64_t> big(std::numeric_limits<std::int64_t>::min() / 2,
                                                    std::numeric_limits<std::int64_t>::max() / 2);
    f.fixed.resize(std::size_t(T) * kH);
    f.products.resize(std::size_t(T) * kH);
    for (auto& x : f.fixed) x = std::uint64_t(big(rng) >> sh(rng));
    for (auto& x : f.products) x = std::uint64_t(big(rng) >> sh(rng));
    return f;
}

struct HcOut {
    std::vector<float> h, post, comb, norm_f32;
    std::vector<__nv_bfloat16> norm_bf16;
    std::vector<std::uint8_t> q8;
};

// kind: 0 none, 1 sub_out, 2 tail (use_products/use_steer select its terms)
HcOut run_hc_old(const HcFixture& f, int kind, bool use_products, bool use_steer, bool do_norm, cudaStream_t stream) {
    namespace K = rn::kernels;
    const int T = f.T;
    DeviceBuffer d_h = upload(f.h), d_fn = upload(f.fn), d_scale = upload(f.scale), d_base = upload(f.base),
                 d_nw = upload(f.norm_w), d_post = upload(f.post), d_comb = upload(f.comb), d_sub = upload(f.sub),
                 d_shared = upload(f.shared), d_steer = upload(f.steer), d_alpha = upload(f.alphas),
                 d_fixed = upload(f.fixed), d_prod = upload(f.products), d_flag = upload(std::vector<std::int32_t>{f.flag});
    DeviceBuffer d_nb(std::size_t(T) * kH * 2), d_nf(std::size_t(T) * kH * 4);
    const std::size_t q8_bytes = ninfer::ops::gguf::vector_activation_bytes(kH, T);
    DeviceBuffer d_q8(q8_bytes), d_y(std::size_t(T) * kH * 4);
    WCUDA(cudaMemset(d_q8.p, 0, q8_bytes));
    WCUDA(cudaMemset(d_nb.p, 0, std::size_t(T) * kH * 2));
    WCUDA(cudaMemset(d_nf.p, 0, std::size_t(T) * kH * 4));
    const float* sub = static_cast<const float*>(d_sub.p);
    if (kind == 2) {
        auto* fx = static_cast<unsigned long long*>(d_fixed.p);
        if (use_products) K::add_fixed(fx, d_prod.p, static_cast<const std::int32_t*>(d_flag.p), std::int64_t(T) * kH, stream);
        K::moe_combine_replace(static_cast<float*>(d_y.p), T, kH, fx, stream);
        K::add_f32(static_cast<float*>(d_y.p), static_cast<const float*>(d_shared.p), std::int64_t(T) * kH, stream);
        if (use_steer) K::add_effort_steer(static_cast<float*>(d_y.p), static_cast<const float*>(d_steer.p), static_cast<const float*>(d_alpha.p), T, kH, stream);
        sub = static_cast<const float*>(d_y.p);
    }
    if (kind != 0) K::hc_post_inplace(static_cast<float*>(d_h.p), sub, static_cast<const float*>(d_post.p), static_cast<const float*>(d_comb.p), T, kH, stream);
    if (do_norm) {
        K::hc_pre_norm(static_cast<const float*>(d_h.p), static_cast<const __nv_bfloat16*>(d_fn.p), static_cast<const float*>(d_scale.p),
                       static_cast<const float*>(d_base.p), static_cast<const float*>(d_nw.p), T, kH, 1e-6F, 1e-6F, 2.0F,
                       static_cast<float*>(d_post.p), static_cast<float*>(d_comb.p), static_cast<__nv_bfloat16*>(d_nb.p),
                       static_cast<float*>(d_nf.p), stream);
        ninfer::ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_nb.p), kH, T, nullptr, d_q8.p, stream, false);
    }
    WCUDA(cudaStreamSynchronize(stream));
    HcOut o;
    o.h = download<float>(d_h, f.h.size()); o.post = download<float>(d_post, f.post.size()); o.comb = download<float>(d_comb, f.comb.size());
    o.norm_f32 = download<float>(d_nf, std::size_t(T) * kH); o.norm_bf16 = download<__nv_bfloat16>(d_nb, std::size_t(T) * kH);
    o.q8 = download<std::uint8_t>(d_q8, q8_bytes);
    return o;
}

HcOut run_hc_new(const HcFixture& f, int kind, bool use_products, bool use_steer, bool do_norm, int rows, int repeat,
                 cudaStream_t stream) {
    namespace K = rn::kernels;
    const int T = f.T;
    DeviceBuffer d_h = upload(f.h), d_fn = upload(f.fn), d_scale = upload(f.scale), d_base = upload(f.base),
                 d_nw = upload(f.norm_w), d_post = upload(f.post), d_comb = upload(f.comb), d_sub = upload(f.sub),
                 d_shared = upload(f.shared), d_steer = upload(f.steer), d_alpha = upload(f.alphas),
                 d_fixed = upload(f.fixed), d_prod = upload(f.products), d_flag = upload(std::vector<std::int32_t>{f.flag});
    DeviceBuffer d_nb(std::size_t(T) * kH * 2), d_nf(std::size_t(T) * kH * 4);
    const std::size_t q8_bytes = ninfer::ops::gguf::vector_activation_bytes(kH, T);
    DeviceBuffer d_q8(q8_bytes);
    DeviceBuffer d_part(8 * 18 * 4), d_cnt(8 * 4);
    WCUDA(cudaMemset(d_q8.p, 0, q8_bytes));
    WCUDA(cudaMemset(d_nb.p, 0, std::size_t(T) * kH * 2));
    WCUDA(cudaMemset(d_nf.p, 0, std::size_t(T) * kH * 4));
    WCUDA(cudaMemset(d_part.p, 0xFF, 8 * 18 * 4)); // NaN garbage: every partial must be written before use
    WCUDA(cudaMemset(d_cnt.p, 0, 8 * 4));
    K::HcPostInputs pin;
    if (kind == 1) pin.sub_out = static_cast<const float*>(d_sub.p);
    if (kind == 2) {
        pin.fixed = static_cast<const unsigned long long*>(d_fixed.p);
        if (use_products) { pin.products = static_cast<const unsigned long long*>(d_prod.p); pin.cpu_flag = static_cast<const std::int32_t*>(d_flag.p); }
        pin.shared = static_cast<const float*>(d_shared.p);
        if (use_steer) { pin.steer = static_cast<const float*>(d_steer.p); pin.alphas = static_cast<const float*>(d_alpha.p); }
    }
    K::HcFusedWork work{static_cast<float*>(d_part.p), static_cast<unsigned int*>(d_cnt.p), rows};
    for (int rep = 0; rep < repeat; ++rep) {
        if (rep > 0) { // rerun from the original h/post/comb to prove the counters self-reset
            WCUDA(cudaMemcpy(d_h.p, f.h.data(), f.h.size() * 4, cudaMemcpyHostToDevice));
            WCUDA(cudaMemcpy(d_post.p, f.post.data(), f.post.size() * 4, cudaMemcpyHostToDevice));
            WCUDA(cudaMemcpy(d_comb.p, f.comb.data(), f.comb.size() * 4, cudaMemcpyHostToDevice));
            WCUDA(cudaMemset(d_q8.p, 0, q8_bytes));
        }
        if (do_norm) {
            K::hc_pre_norm_fused(kind == 0 ? nullptr : &pin, static_cast<float*>(d_h.p), static_cast<const __nv_bfloat16*>(d_fn.p),
                                 static_cast<const float*>(d_scale.p), static_cast<const float*>(d_base.p), static_cast<const float*>(d_nw.p),
                                 T, kH, 1e-6F, 1e-6F, 2.0F, static_cast<float*>(d_post.p), static_cast<float*>(d_comb.p),
                                 static_cast<__nv_bfloat16*>(d_nb.p), static_cast<float*>(d_nf.p), d_q8.p, work, stream);
        } else {
            K::hc_post_tail(pin, static_cast<float*>(d_h.p), static_cast<const float*>(d_post.p), static_cast<const float*>(d_comb.p), T, kH, stream);
        }
    }
    WCUDA(cudaStreamSynchronize(stream));
    HcOut o;
    o.h = download<float>(d_h, f.h.size()); o.post = download<float>(d_post, f.post.size()); o.comb = download<float>(d_comb, f.comb.size());
    o.norm_f32 = download<float>(d_nf, std::size_t(T) * kH); o.norm_bf16 = download<__nv_bfloat16>(d_nb, std::size_t(T) * kH);
    o.q8 = download<std::uint8_t>(d_q8, q8_bytes);
    const auto cnt = download<unsigned int>(d_cnt, 8);
    for (int i = 0; i < 8; ++i) WCHECK(cnt[i] == 0U);
    return o;
}

template <class V> bool same_bytes(const V& a, const V& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(typename V::value_type)) == 0;
}

void compare_hc(const HcOut& o, const HcOut& n, bool do_norm, const char* what, int T, int rows) {
    const bool ok = same_bytes(o.h, n.h) && (!do_norm || (same_bytes(o.post, n.post) && same_bytes(o.comb, n.comb) &&
                    same_bytes(o.norm_f32, n.norm_f32) && same_bytes(o.norm_bf16, n.norm_bf16) && same_bytes(o.q8, n.q8)));
    if (!ok) {
        std::fprintf(stderr, "hc mismatch (%s) T=%d rows=%d: h=%d post=%d comb=%d nf32=%d nbf16=%d q8=%d\n", what, T, rows,
                     int(same_bytes(o.h, n.h)), int(same_bytes(o.post, n.post)), int(same_bytes(o.comb, n.comb)),
                     int(same_bytes(o.norm_f32, n.norm_f32)), int(same_bytes(o.norm_bf16, n.norm_bf16)), int(same_bytes(o.q8, n.q8)));
        for (std::size_t i = 0; i < o.h.size(); ++i) if (std::memcmp(&o.h[i], &n.h[i], 4) != 0) { std::fprintf(stderr, "  first h diff at %zu: %a vs %a\n", i, o.h[i], n.h[i]); break; }
        for (std::size_t i = 0; i < o.norm_f32.size(); ++i) if (std::memcmp(&o.norm_f32[i], &n.norm_f32[i], 4) != 0) { std::fprintf(stderr, "  first nf32 diff at %zu: %a vs %a\n", i, o.norm_f32[i], n.norm_f32[i]); break; }
        std::exit(1);
    }
}

void test_hc_fused_bit_exact(cudaStream_t stream) {
    std::mt19937 rng(20261229);
    int cases = 0;
    for (int T = 1; T <= 8; ++T) {
        for (float h_scale : {0.05F, 2.0F, 60.0F}) {
            HcFixture f = make_hc_fixture(T, rng, h_scale);
            // (kind, products, steer, norm)
            struct Cfg { int kind; bool prod, steer, norm; const char* name; };
            const Cfg cfgs[] = {{0, false, false, true, "norm"},   {1, false, false, true, "post+norm"},
                                {2, false, false, true, "tail+norm"}, {2, true, false, true, "tail(cpu)+norm"},
                                {2, true, true, true, "tail(cpu,steer)+norm"}, {2, false, true, true, "tail(steer)+norm"},
                                {2, true, true, false, "tail(cpu,steer) post only"}, {1, false, false, false, "post only"}};
            for (const auto& c : cfgs) {
                if (!c.norm && c.kind == 0) continue;
                const HcOut ref = run_hc_old(f, c.kind, c.prod, c.steer, c.norm, stream);
                const int row_cases[] = {0, 1, 2, 3};
                for (int rows : row_cases) {
                    if (!c.norm && rows != 0) continue;
                    const HcOut got = run_hc_new(f, c.kind, c.prod, c.steer, c.norm, rows, rows == 0 || rows == 3 ? 2 : 1, stream);
                    compare_hc(ref, got, c.norm, c.name, T, rows);
                    ++cases;
                }
            }
            // flag == 0: the CPU products are not added
            f.flag = 0;
            const HcOut ref0 = run_hc_old(f, 2, true, true, true, stream);
            (void)ref0; // the reference add_fixed kernel returns early on flag 0, so it equals the no-products run
            const HcOut ref_np = run_hc_old(f, 2, false, true, true, stream);
            const HcOut got0 = run_hc_new(f, 2, true, true, true, 0, 1, stream);
            compare_hc(ref_np, got0, true, "tail with cpu flag 0", T, 0);
            ++cases;
        }
    }
    std::printf("[PASS] test_hc_fused_bit_exact (%d cases: hc_post / MoE tail / multi-CTA hc_pre_norm / Q8_1 identical to the separate kernels)\n", cases);
}


// ------------------------------------------------------------------------------------------------
// Router GEMV + route in one launch vs gemm_f32 followed by the reference route.
// ------------------------------------------------------------------------------------------------
void test_router_gemv_route_bit_exact(cudaStream_t stream) {
    namespace K = rn::kernels;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    int cases = 0;
    DeviceBuffer d_counter(16);
    WCUDA(cudaMemset(d_counter.p, 0, 16));
    for (int T = 1; T <= 8; ++T) {
        for (int E : {128, 64, 256}) {
            for (int rep = 0; rep < 8; ++rep) {
                const int H = 2560, Kk = 6;
                std::vector<float> w(std::size_t(E) * H), x(std::size_t(T) * H), bias(E);
                const float wscale = rep % 2 == 0 ? 0.02F : 0.3F;
                for (auto& v : w) v = nd(rng) * wscale;
                for (auto& v : x) v = nd(rng) * (rep % 3 == 0 ? 1.0F : 5.0F);
                for (auto& v : bias) v = nd(rng) * 0.05F;
                if (rep == 5) { for (int e = 0; e < E; e += 3) for (int c = 0; c < H; ++c) w[std::size_t(e) * H + c] = w[std::size_t(E / 2) * H + c]; } // tied logits
                DeviceBuffer d_w = upload(w), d_x = upload(x), d_bias = upload(bias);
                DeviceBuffer lg_a(std::size_t(T) * E * 4), lg_b(std::size_t(T) * E * 4), ids_a(std::size_t(T) * Kk * 4), ids_b(std::size_t(T) * Kk * 4),
                             w_a(std::size_t(T) * Kk * 4), w_b(std::size_t(T) * Kk * 4);
                K::gemm_f32(E, T, H, static_cast<const float*>(d_w.p), static_cast<const float*>(d_x.p), static_cast<float*>(lg_a.p), stream);
                K::route_sigmoid_bias_reference(static_cast<const float*>(lg_a.p), static_cast<const float*>(d_bias.p), T, E, Kk, 2.5F,
                                                static_cast<std::int32_t*>(ids_a.p), static_cast<float*>(w_a.p), stream);
                WCHECK(K::router_gemv_route_supported(E, T, H, Kk));
                for (int run = 0; run < 2; ++run) { // twice: the counter must self-reset
                    K::router_gemv_route(E, T, H, static_cast<const float*>(d_w.p), static_cast<const float*>(d_x.p), static_cast<float*>(lg_b.p),
                                         static_cast<const float*>(d_bias.p), Kk, 2.5F, static_cast<std::int32_t*>(ids_b.p),
                                         static_cast<float*>(w_b.p), static_cast<unsigned int*>(d_counter.p), stream);
                }
                WCUDA(cudaStreamSynchronize(stream));
                WCHECK(download<std::uint32_t>(lg_a, std::size_t(T) * E) == download<std::uint32_t>(lg_b, std::size_t(T) * E));
                WCHECK(download<std::int32_t>(ids_a, std::size_t(T) * Kk) == download<std::int32_t>(ids_b, std::size_t(T) * Kk));
                WCHECK(download<std::uint32_t>(w_a, std::size_t(T) * Kk) == download<std::uint32_t>(w_b, std::size_t(T) * Kk));
                WCHECK(download<std::uint32_t>(d_counter, 1)[0] == 0U);
                ++cases;
            }
        }
    }
    std::printf("[PASS] test_router_gemv_route_bit_exact (%d cases: logits, ids and weights identical to gemm_f32 + route)\n", cases);
}

} // namespace

void run_raon1_wp4_tests(cudaStream_t stream) {
    test_route_warp_bit_exact(stream);
    test_hc_fused_bit_exact(stream);
    test_router_gemv_route_bit_exact(stream);
}
