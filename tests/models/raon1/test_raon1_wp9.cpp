// WP9 (short-prompt hybrid MoE path) unit tests.
//
//  1. plan_short_prompt: the cut of a prompt-sized call into hybrid pieces covers every token once, keeps
//     the pieces within the width and equal to within one token, and hands every requested logits row to
//     exactly one piece at the row a single call would store it.
//  2. The routed experts of a prompt-sized call on the decode vector kernels at Raon-1's real shapes
//     ([gate;up] Q6_K 2176 x 2560, down Q8_0 2560 x 1088, top-6): for calls of 9 to 300 tokens
//       a. the vector path is independent of the column grouping (chunk 8 vs 4, bit for bit);
//       b. THE HYBRID'S CLAIM: for any split of the routed experts between the GPU and the CPU
//          (ik::CpuExperts, widened to the call's tokens), GPU sums + CPU sums equal the GPU's
//          sums of all the experts, bit for bit (2^-32 fixed point, modulo 2^64);
//       c. against the matrix path that T > 8 calls took before: how far the float sums differ
//          (printed; the difference is the rounding of the integer dots' float reduction).
#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "models/inkling2/cpu_experts.h"
#include "models/raon1/kernels.h"
#include "models/raon1/short_prompt.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace ninfer;
namespace rn   = ninfer::models::raon1;
namespace gguf = ninfer::ops::gguf;
namespace ik   = ninfer::models::inkling2;

#define WP9_CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)
#define WP9_CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA FAIL at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

// ------------------------------------------------------------------------------------------------
// 1. The cut of a prompt-sized call.
// ------------------------------------------------------------------------------------------------
void test_plan_short_prompt() {
    int cases = 0;
    for (const int width : {9, 16, 64, 100, 256, 512}) {
        for (int tokens = 1; tokens <= 1100; tokens += (tokens < 80 ? 1 : 13)) {
            for (const int want : {0, 1, 2, 7, 64, 300, 100000}) {
                const int rows   = std::min(want, tokens);
                const auto parts = rn::plan_short_prompt(tokens, want, width);
                WP9_CHECK(!parts.empty());
                if (tokens <= width) { WP9_CHECK(parts.size() == 1); }
                int next = 0, got_rows = 0, smallest = 1 << 30, largest = 0, dst = 0;
                for (const auto& p : parts) {
                    WP9_CHECK(p.first == next);
                    WP9_CHECK(p.count >= 1 && p.count <= std::max(width, 1));
                    WP9_CHECK(p.logit_rows >= 0 && p.logit_rows <= p.count);
                    smallest = std::min(smallest, p.count);
                    largest  = std::max(largest, p.count);
                    if (p.logit_rows != 0) {
                        // the rows are the piece's last ones, stored where one call would store them
                        WP9_CHECK(p.logit_dst == dst);
                        WP9_CHECK(p.first + p.count - p.logit_rows >= tokens - rows);
                        dst += p.logit_rows;
                    }
                    got_rows += p.logit_rows;
                    next += p.count;
                }
                WP9_CHECK(next == tokens);
                WP9_CHECK(got_rows == rows);
                WP9_CHECK(largest - smallest <= 1);
                // the window [tokens - rows, tokens) is covered exactly by the pieces' last rows
                int covered = 0;
                bool first_covered = true;
                for (const auto& p : parts) {
                    if (p.logit_rows != 0) {
                        // only the piece the window starts in may be covered in part
                        WP9_CHECK(first_covered || p.logit_rows == p.count);
                        first_covered = false;
                        covered += p.logit_rows;
                    }
                }
                WP9_CHECK(covered == rows);
                ++cases;
            }
        }
    }
    WP9_CHECK(rn::plan_short_prompt(0, 0, 64).empty());
    std::printf("  plan_short_prompt: %d cases\n", cases);
}

// ------------------------------------------------------------------------------------------------
// 2. Routed experts of a prompt-sized call on the vector kernels, with and without the CPU.
// ------------------------------------------------------------------------------------------------
constexpr int kHidden = 2560, kWidth = 1088, kTopK = 6;
constexpr std::int64_t kGuRow = 10 * 210, kDnRow = 34 * 34; // Q6_K k=2560, Q8_0 k=1088
constexpr std::size_t kGuBytes = std::size_t(2 * kWidth) * kGuRow, kDnBytes = std::size_t(kHidden) * kDnRow;

std::uint16_t half_bits(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const int e              = int((x >> 23) & 0xFF) - 127 + 15;
    const std::uint32_t m    = (x >> 13) & 0x3FFu;
    if (e <= 0) { return std::uint16_t(sign); }
    if (e >= 31) { return std::uint16_t(sign | 0x7BFFu); }
    return std::uint16_t(sign | (std::uint32_t(e) << 10) | m);
}

struct Weights {
    std::vector<std::uint8_t> gu, dn; // host copies, [expert] concatenated
    DeviceBuffer d_gu, d_dn, d_table;
    int experts = 0;
    std::uint8_t* host_gu(int e) { return gu.data() + std::size_t(e) * kGuBytes; }
    std::uint8_t* host_dn(int e) { return dn.data() + std::size_t(e) * kDnBytes; }
};

void make_weights(Weights& w, int experts, std::mt19937& rng) {
    w.experts = experts;
    w.gu.resize(kGuBytes * std::size_t(experts));
    w.dn.resize(kDnBytes * std::size_t(experts));
    for (std::size_t r = 0; r < std::size_t(2 * kWidth) * std::size_t(experts); ++r) {
        for (int b = 0; b < 10; ++b) {
            std::uint8_t* blk = w.gu.data() + r * kGuRow + std::size_t(b) * 210;
            for (int i = 0; i < 192; ++i) { blk[i] = std::uint8_t(rng()); }
            for (int i = 0; i < 16; ++i) { blk[192 + i] = std::uint8_t(std::int8_t(int(rng() % 41) - 20)); }
            const std::uint16_t d = half_bits(0.0012F * (1.0F + float(rng() % 8) / 8.0F));
            std::memcpy(blk + 208, &d, 2);
        }
    }
    for (std::size_t r = 0; r < std::size_t(kHidden) * std::size_t(experts); ++r) {
        for (int b = 0; b < 34; ++b) {
            std::uint8_t* blk     = w.dn.data() + r * kDnRow + std::size_t(b) * 34;
            const std::uint16_t d = half_bits(0.002F * (1.0F + float(rng() % 8) / 8.0F));
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) { blk[2 + i] = std::uint8_t(std::int8_t(int(rng() % 255) - 127)); }
        }
    }
    // device banks with 4 KiB of zeros after the last expert (the matrix kernel reads past a row's end)
    w.d_gu = DeviceBuffer(w.gu.size() + 4096);
    w.d_dn = DeviceBuffer(w.dn.size() + 4096);
    WP9_CUDA(cudaMemset(w.d_gu.p, 0, w.gu.size() + 4096));
    WP9_CUDA(cudaMemset(w.d_dn.p, 0, w.dn.size() + 4096));
    WP9_CUDA(cudaMemcpy(w.d_gu.p, w.gu.data(), w.gu.size(), cudaMemcpyHostToDevice));
    WP9_CUDA(cudaMemcpy(w.d_dn.p, w.dn.data(), w.dn.size(), cudaMemcpyHostToDevice));
    std::vector<const void*> table(std::size_t(4) * experts);
    for (int e = 0; e < experts; ++e) {
        auto* gu                          = static_cast<std::uint8_t*>(w.d_gu.p) + std::size_t(e) * kGuBytes;
        auto* dn                          = static_cast<std::uint8_t*>(w.d_dn.p) + std::size_t(e) * kDnBytes;
        table[std::size_t(e)]             = gu;
        table[std::size_t(experts + e)]   = gu + kGuBytes / 2;
        table[std::size_t(2 * experts + e)] = gu;
        table[std::size_t(3 * experts + e)] = dn;
    }
    w.d_table = DeviceBuffer(table.size() * sizeof(void*));
    WP9_CUDA(cudaMemcpy(w.d_table.p, table.data(), table.size() * sizeof(void*), cudaMemcpyHostToDevice));
}

struct Call {
    int tokens = 0, pairs = 0;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    DeviceBuffer d_x, d_ids, d_w;
};

// `same`: every token routes the same top-6 experts (a prompt of one repeated token): an expert then has as
// many pairs as the call has tokens.
Call make_call(int tokens, int experts, std::mt19937& rng, bool same = false) {
    Call c;
    c.tokens = tokens;
    c.pairs  = tokens * kTopK;
    c.ids.resize(std::size_t(c.pairs));
    c.weights.resize(std::size_t(c.pairs));
    std::vector<std::uint16_t> x(std::size_t(tokens) * kHidden);
    for (auto& v : x) {
        const float f = (float(int(rng() % 2001)) - 1000.0F) / 700.0F;
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        v = std::uint16_t(u >> 16);
    }
    std::vector<int> fixed_pick(static_cast<std::size_t>(experts));
    std::iota(fixed_pick.begin(), fixed_pick.end(), 0);
    std::shuffle(fixed_pick.begin(), fixed_pick.end(), rng);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> pick(static_cast<std::size_t>(experts));
        std::iota(pick.begin(), pick.end(), 0);
        std::shuffle(pick.begin(), pick.end(), rng);
        if (same) { pick = fixed_pick; }
        for (int j = 0; j < kTopK; ++j) {
            c.ids[std::size_t(t) * kTopK + j]     = pick[std::size_t(j)];
            c.weights[std::size_t(t) * kTopK + j] = 0.05F + float(rng() % 100) / 800.0F;
        }
    }
    c.d_x   = DeviceBuffer(x.size() * 2);
    c.d_ids = DeviceBuffer(std::size_t(c.pairs) * 4);
    c.d_w   = DeviceBuffer(std::size_t(c.pairs) * 4);
    WP9_CUDA(cudaMemcpy(c.d_x.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    WP9_CUDA(cudaMemcpy(c.d_ids.p, c.ids.data(), std::size_t(c.pairs) * 4, cudaMemcpyHostToDevice));
    WP9_CUDA(cudaMemcpy(c.d_w.p, c.weights.data(), std::size_t(c.pairs) * 4, cudaMemcpyHostToDevice));
    return c;
}

// The routed experts of `ids` on the vector kernels (run_experts_gpu's narrow branch). `act` is the
// call's q8_1 activation (written here).
std::vector<std::uint64_t> vector_path(Weights& w, const Call& c, const std::vector<std::int32_t>& ids_host,
                                       int chunk, DeviceBuffer& act, cudaStream_t stream) {
    const int T = c.tokens, pairs = c.pairs, E = w.experts;
    gguf::MoeTable t_gu{static_cast<const void* const*>(w.d_table.p) + 2 * E, kGuRow, 2 * kWidth, kHidden, true, false};
    gguf::MoeTable t_dn{static_cast<const void* const*>(w.d_table.p) + 3 * E, kDnRow, kHidden, kWidth, true, false};
    DeviceBuffer d_ids(std::size_t(pairs) * 4);
    WP9_CUDA(cudaMemcpy(d_ids.p, ids_host.data(), std::size_t(pairs) * 4, cudaMemcpyHostToDevice));
    DeviceBuffer route(gguf::moe_routing_bytes(E, pairs));
    act = DeviceBuffer(std::max(gguf::vector_activation_bytes(kHidden, T), gguf::vector_activation_bytes(kWidth, pairs)));
    DeviceBuffer act2(act.bytes);
    DeviceBuffer gu_out(std::size_t(pairs) * 2 * kWidth * 4);
    DeviceBuffer fixed(std::size_t(T) * kHidden * 8);
    const auto routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p), pairs, E, route.p, stream);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(c.d_x.p), kHidden, T, nullptr, act.p, stream, false);
    WP9_CUDA(cudaMemsetAsync(gu_out.p, 0, gu_out.bytes, stream));
    gguf::MoeOutput mo;
    mo.f32 = static_cast<float*>(gu_out.p);
    gguf::moe_vector_product(gguf::GgmlType::Q6_K, t_gu, routing, std::min(pairs, E), kTopK, kTopK, act.p, T, mo, chunk, stream);
    rn::kernels::situ_q8(static_cast<const float*>(gu_out.p), pairs, kWidth, 4.0F, 25.0F, act2.p, stream);
    WP9_CUDA(cudaMemsetAsync(fixed.p, 0, fixed.bytes, stream));
    gguf::MoeOutput mo2;
    mo2.weighted = static_cast<unsigned long long*>(fixed.p);
    mo2.weights  = static_cast<const float*>(c.d_w.p);
    gguf::moe_vector_product(gguf::GgmlType::Q8_0, t_dn, routing, std::min(pairs, E), 1, kTopK, act2.p, pairs, mo2, chunk, stream);
    WP9_CUDA(cudaStreamSynchronize(stream));
    std::vector<std::uint64_t> out(std::size_t(T) * kHidden);
    WP9_CUDA(cudaMemcpy(out.data(), fixed.p, out.size() * 8, cudaMemcpyDeviceToHost));
    return out;
}

// The matrix path T > 8 calls took before this change (run_experts_gpu's wide branch, no split).
std::vector<std::uint64_t> matrix_path(Weights& w, const Call& c, cudaStream_t stream) {
    const int T = c.tokens, pairs = c.pairs, E = w.experts;
    gguf::MoeTable t_gu{static_cast<const void* const*>(w.d_table.p) + 2 * E, kGuRow, 2 * kWidth, kHidden, true, false};
    gguf::MoeTable t_dn{static_cast<const void* const*>(w.d_table.p) + 3 * E, kDnRow, kHidden, kWidth, true, false};
    DeviceBuffer route(gguf::moe_routing_bytes(E, pairs));
    const std::size_t act_bytes = std::max(gguf::moe_matrix_activation_bytes(kHidden, pairs), gguf::moe_matrix_activation_bytes(kWidth, pairs));
    DeviceBuffer act(act_bytes), act2(act_bytes);
    DeviceBuffer gu_out(std::size_t(pairs) * 2 * kWidth * 4), dn_out(std::size_t(pairs) * kHidden * 4);
    DeviceBuffer fixed(std::size_t(T) * kHidden * 8);
    const auto routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(c.d_ids.p), pairs, E, route.p, stream);
    const auto plan1   = gguf::moe_matrix_activation(gguf::GgmlType::Q6_K, kHidden, false);
    gguf::quantize_moe_matrix_activation(plan1, static_cast<const __nv_bfloat16*>(c.d_x.p), routing, pairs, kTopK, act.p, stream);
    gguf::moe_matrix_product(gguf::GgmlType::Q6_K, t_gu, routing, std::min(pairs, E), pairs, true, act.p, static_cast<float*>(gu_out.p), stream);
    const auto plan2 = gguf::moe_matrix_activation(gguf::GgmlType::Q8_0, kWidth, false);
    rn::kernels::situ_matrix(static_cast<const float*>(gu_out.p), pairs, kWidth, 4.0F, 25.0F, plan2, routing, act2.p, stream);
    gguf::moe_matrix_product(gguf::GgmlType::Q8_0, t_dn, routing, std::min(pairs, E), pairs, true, act2.p, static_cast<float*>(dn_out.p), stream);
    WP9_CUDA(cudaMemsetAsync(fixed.p, 0, fixed.bytes, stream));
    gguf::moe_weighted_rows(static_cast<const float*>(dn_out.p), static_cast<const std::int32_t*>(c.d_ids.p),
                            static_cast<const float*>(c.d_w.p), T, kTopK, kHidden, static_cast<unsigned long long*>(fixed.p), stream);
    WP9_CUDA(cudaStreamSynchronize(stream));
    std::vector<std::uint64_t> out(std::size_t(T) * kHidden);
    WP9_CUDA(cudaMemcpy(out.data(), fixed.p, out.size() * 8, cudaMemcpyDeviceToHost));
    return out;
}

double fixed_value(std::uint64_t v) { return double(std::int64_t(v)) / 4294967296.0; }

void hybrid_case(Weights& w, int tokens, std::mt19937& rng, cudaStream_t stream, ik::CpuExperts& cpu,
                 CpuSpinPool& pool, bool same = false) {
    const int E = w.experts;
    Call c      = make_call(tokens, E, rng, same);
    if (same) { std::printf("    (every token routes the same six experts: %d pairs on each)\n", tokens); }
    DeviceBuffer act;
    const auto all = vector_path(w, c, c.ids, 8, act, stream);

    // (a) independent of the column grouping
    DeviceBuffer act_b;
    const auto chunk4 = vector_path(w, c, c.ids, 4, act_b, stream);
    WP9_CHECK(std::memcmp(all.data(), chunk4.data(), all.size() * 8) == 0);

    // The call's CPU inputs: the activation exactly as begin() copies it, then the route weights.
    std::vector<std::uint8_t> inputs(cpu.activation_bytes(tokens) + cpu.weight_bytes(tokens));
    WP9_CUDA(cudaMemcpy(inputs.data(), act.p, cpu.activation_bytes(tokens), cudaMemcpyDeviceToHost));
    std::memcpy(inputs.data() + cpu.activation_bytes(tokens), c.weights.data(), cpu.weight_bytes(tokens));

    std::vector<int> count(std::size_t(E), 0);
    for (auto e : c.ids) { ++count[std::size_t(e)]; }
    std::vector<int> routed;
    for (int e = 0; e < E; ++e) { if (count[std::size_t(e)] != 0) { routed.push_back(e); } }

    // (b) three different splits of the routed experts: ~30%, ~65% and all of them on the CPU
    for (const double share : {0.30, 0.65, 1.0}) {
        std::vector<int> order = routed;
        std::shuffle(order.begin(), order.end(), rng);
        const std::size_t take = std::max<std::size_t>(1, std::size_t(std::lround(share * double(order.size()))));
        std::vector<std::int32_t> cpu_set(order.begin(), order.begin() + std::ptrdiff_t(take));
        std::sort(cpu_set.begin(), cpu_set.end());
        std::vector<char> on_cpu(std::size_t(E), 0);
        for (auto e : cpu_set) { on_cpu[std::size_t(e)] = 1; }
        std::vector<std::int32_t> gpu_ids(c.ids);
        for (auto& e : gpu_ids) { if (on_cpu[std::size_t(e)]) { e = -1; } }
        DeviceBuffer act_g;
        const auto gpu_part = vector_path(w, c, gpu_ids, 8, act_g, stream);

        std::vector<std::vector<const std::byte*>> blobs(cpu_set.size());
        for (std::size_t i = 0; i < cpu_set.size(); ++i) {
            blobs[i] = {reinterpret_cast<const std::byte*>(w.host_gu(cpu_set[i])), reinterpret_cast<const std::byte*>(w.host_dn(cpu_set[i]))};
        }
        std::vector<std::uint8_t> products(cpu.product_bytes() + 64, 0xAB); // the products' garbage must not matter
        ExpertCpuProducts::Work work;
        work.layer    = 0;
        work.experts  = cpu_set;
        work.blobs    = blobs;
        work.ids      = c.ids;
        work.inputs   = reinterpret_cast<const std::byte*>(inputs.data());
        work.products = reinterpret_cast<std::byte*>(products.data());
        work.pool     = &pool;
        const auto done = cpu.compute(work);
        WP9_CHECK(done.bytes == std::size_t(tokens) * kHidden * 8);
        const auto* cpu_sums = reinterpret_cast<const std::uint64_t*>(products.data());
        std::size_t differ = 0;
        for (std::size_t i = 0; i < all.size(); ++i) { differ += (gpu_part[i] + cpu_sums[i]) != all[i]; }
        std::printf("    T=%3d routed=%3zu cpu share %.2f (%3zu experts): %zu of %zu sums differ from the GPU's all-expert call\n",
                    tokens, routed.size(), share, cpu_set.size(), differ, all.size());
        WP9_CHECK(differ == 0);
    }

    // (c) against the matrix path of the call's old life
    const auto mat = matrix_path(w, c, stream);
    double max_ref = 0, max_diff = 0, sum_sq_ref = 0, sum_sq_diff = 0;
    std::size_t differing = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const double a = fixed_value(all[i]), b = fixed_value(mat[i]);
        max_ref        = std::max(max_ref, std::abs(b));
        max_diff       = std::max(max_diff, std::abs(a - b));
        sum_sq_ref += b * b;
        sum_sq_diff += (a - b) * (a - b);
        differing += all[i] != mat[i];
    }
    const double rms_ref = std::sqrt(sum_sq_ref / double(all.size()));
    std::printf("    T=%3d vector vs matrix path: %zu of %zu sums differ, max|diff|=%.3e (max|ref|=%.3e, rms ref %.3e, rms diff %.3e, rms rel %.2e)\n",
                tokens, differing, all.size(), max_diff, max_ref, rms_ref, std::sqrt(sum_sq_diff / double(all.size())),
                std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-300)));
    // a gross error (a wrong layout, a lost expert) would be orders of magnitude above float rounding
    WP9_CHECK(std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-300)) < 5e-3);
}

void test_hybrid_vector_moe(cudaStream_t stream) {
    constexpr int kExperts = 48; // Raon-1's shapes, a smaller layer: the kernels do not depend on the count
    std::mt19937 rng(20261228);
    Weights w;
    make_weights(w, kExperts, rng);
    std::vector<ik::CpuExpertLayer> layers(1);
    layers[0] = {QType::GGUF_Q6_K, QType::GGUF_Q8_0, kGuRow, kDnRow};
    ik::CpuExperts cpu(layers, std::vector<std::vector<float>>(1), kHidden, kWidth, kTopK, 4.0F, 25.0F, 512);
    WP9_CHECK(cpu.max_tokens() == 512);
    WP9_CHECK(cpu.supports(0));
    CpuSpinPool pool(4, false);
    for (const int tokens : {9, 16, 33, 64, 65, 100, 192, 300}) { hybrid_case(w, tokens, rng, stream, cpu, pool); }
    // one expert with a pair from every token of a wide call
    for (const int tokens : {40, 200, 512}) { hybrid_case(w, tokens, rng, stream, cpu, pool, true); }
    // the CPU experts refuse a call wider than their limit instead of overrunning their buffers
    ik::CpuExperts narrow(layers, std::vector<std::vector<float>>(1), kHidden, kWidth, kTopK, 4.0F, 25.0F);
    WP9_CHECK(narrow.max_tokens() == ik::CpuExperts::kMaxTokens);
    WP9_CHECK(narrow.input_bytes() < cpu.input_bytes());
}

} // namespace

void run_raon1_wp9_tests(cudaStream_t stream) {
    std::printf("[wp9] short-prompt hybrid MoE\n");
    test_plan_short_prompt();
    test_hybrid_vector_moe(stream);
    std::printf("[wp9] OK\n");
}
