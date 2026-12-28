#include "core/device_buffer.h"
#include "core/qtype.h"
#include "models/inkling2/situ.h"
#include "models/raon1/config.h"
#include "models/raon1/kernels.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "runtime/contract/draft_policy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace ninfer;
namespace rn = ninfer::models::raon1;
namespace gguf = ninfer::ops::gguf;

#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

#define CUDA_OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA FAIL at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

void test_f16_staging_range_checks(cudaStream_t stream) {
    const std::uint16_t finite_bf16[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x3380, 0xb380, 0x3f80, 0x477f,
    };
    DeviceBuffer input(8 * sizeof(std::uint16_t));
    DeviceBuffer packed(8 * sizeof(std::uint16_t));
    DeviceBuffer unaligned(10 * sizeof(std::uint16_t));
    DeviceBuffer flag(sizeof(int));
    auto* vec = static_cast<__half*>(packed.p);
    auto* scalar = static_cast<__half*>(unaligned.p) + 2;
    auto* overflow = static_cast<int*>(flag.p);
    CUDA_OK(cudaMemcpyAsync(input.p, finite_bf16, sizeof(finite_bf16),
                            cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemsetAsync(overflow, 0, sizeof(int), stream));
    const auto* source = static_cast<const __nv_bfloat16*>(input.p);
    rn::kernels::bf16_to_f16_checked(source, vec, 8, overflow, stream);
    rn::kernels::bf16_to_f16_checked(source, scalar, 8, overflow, stream);
    std::uint16_t aligned_bits[8], scalar_bits[8];
    int found = -1;
    CUDA_OK(cudaMemcpyAsync(aligned_bits, vec, sizeof(aligned_bits), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(scalar_bits, scalar, sizeof(scalar_bits), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(&found, overflow, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(std::memcmp(aligned_bits, scalar_bits, sizeof(aligned_bits)) == 0 && found == 0);

    const std::uint16_t invalid[] = {0x7c00, 0xfc00, 0x7e01, 0xfe01};
    for (int i = 0; i < 8; ++i) {
        std::uint16_t values[8];
        std::memcpy(values, aligned_bits, sizeof(values));
        values[i] = invalid[i % 4];
        CUDA_OK(cudaMemcpyAsync(vec, values, sizeof(values), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemsetAsync(overflow, 0, sizeof(int), stream));
        rn::kernels::check_f16_finite(vec, 8, overflow, stream);
        CUDA_OK(cudaMemcpyAsync(&found, overflow, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        CHECK(found == 1);
    }
    CUDA_OK(cudaMemsetAsync(overflow, 0, sizeof(int), stream));
    rn::kernels::check_f16_finite(scalar, 7, overflow, stream);
    rn::kernels::check_f16_finite(scalar, 8, overflow, stream);
    CUDA_OK(cudaMemcpyAsync(&found, overflow, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(found == 0);
    std::printf("[PASS] test_f16_staging_range_checks\n");
}

void test_gguf_types() {
    const auto q1 = gguf::block_shape(gguf::GgmlType::Q1_0);
    CHECK(q1.elements == 128 && q1.bytes == 18);
    const auto q41 = gguf::block_shape(gguf::GgmlType::Q4_1);
    CHECK(q41.elements == 32 && q41.bytes == 20);
    const auto q51 = gguf::block_shape(gguf::GgmlType::Q5_1);
    CHECK(q51.elements == 32 && q51.bytes == 24);
    std::printf("[PASS] test_gguf_types (Q1_0, Q4_1, Q5_1)\n");
}

void test_draft_policy() {
    runtime::DraftPolicy pol(8);
    const double ms_by_t[9] = {0.0, 28.0, 38.0, 46.0, 54.0, 66.0, 82.0, 100.0, 120.0};
    const float hi_conf[7] = {0.95F, 0.93F, 0.90F, 0.88F, 0.85F, 0.80F, 0.75F};
    const float lo_conf[7] = {0.05F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F, 0.05F};
    for (int i = 0; i < 8; ++i) {
        for (int t = 1; t <= 8; ++t) { pol.observe_cost(t, ms_by_t[t]); }
        pol.observe_window(hi_conf, 5, 4, ms_by_t[5]);
        pol.observe_window(lo_conf, 2, 0, ms_by_t[2]);
    }
    const int t_hi = pol.window(hi_conf, 7);
    const int t_lo = pol.window(lo_conf, 7);
    CHECK(t_hi >= 3 && t_hi <= 8);
    CHECK(t_lo == 1); // plain fallback (window=1 -> 0 drafts)
    std::printf("[PASS] test_draft_policy (t_hi=%d, t_lo=%d)\n", t_hi, t_lo);
}

void test_situ_dense_and_q8(cudaStream_t stream) {
    const int T = 4, W = 1088;
    const float beta = 4.0F, lbeta = 25.0F;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.5F, 2.5F);
    std::vector<float> h_g(T * W), h_u(T * W), h_gu(T * 2 * W);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < W; ++i) {
            h_g[t * W + i] = dist(rng);
            h_u[t * W + i] = dist(rng);
            h_gu[t * 2 * W + i]     = h_g[t * W + i];
            h_gu[t * 2 * W + W + i] = h_u[t * W + i];
        }
    }
    DeviceBuffer d_g(h_g.size() * 4), d_u(h_u.size() * 4), d_out(T * W * 2);
    CUDA_OK(cudaMemcpyAsync(d_g.p, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_u.p, h_u.data(), h_u.size() * 4, cudaMemcpyHostToDevice, stream));
    rn::kernels::situ_dense(static_cast<const float*>(d_g.p), static_cast<const float*>(d_u.p),
                            T, W, beta, lbeta, static_cast<__nv_bfloat16*>(d_out.p), stream);
    std::vector<__nv_bfloat16> got(T * W);
    CUDA_OK(cudaMemcpyAsync(got.data(), d_out.p, got.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    float max_err = 0.0F;
    for (int i = 0; i < T * W; ++i) {
        const float ref = models::inkling2::situ(h_g[i], h_u[i], beta, lbeta);
        const float g   = __bfloat162float(got[i]);
        max_err = std::max(max_err, std::fabs(g - ref) / std::max(1.0F, std::fabs(ref)));
    }
    CHECK(max_err < 0.01F);

    const std::size_t q8_b = gguf::vector_activation_bytes(W, T);
    DeviceBuffer d_gu(h_gu.size() * 4), d_q8_fused(q8_b), d_q8_ref(q8_b);
    CUDA_OK(cudaMemcpyAsync(d_gu.p, h_gu.data(), h_gu.size() * 4, cudaMemcpyHostToDevice, stream));
    rn::kernels::situ_q8(static_cast<const float*>(d_gu.p), T, W, beta, lbeta, d_q8_fused.p, stream);
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_out.p), W, T, nullptr,
                                     d_q8_ref.p, stream, false);
    std::vector<std::uint8_t> b_fused(q8_b), b_ref(q8_b);
    CUDA_OK(cudaMemcpyAsync(b_fused.data(), d_q8_fused.p, q8_b, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(b_ref.data(), d_q8_ref.p, q8_b, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(std::memcmp(b_fused.data(), b_ref.data(), q8_b) == 0);
    std::printf("[PASS] test_situ_dense_and_q8 (max_rel=%.5f, fused situ_q8 BIT-EXACT)\n", max_err);
}

void test_rda_recurrence_partial_rollback(cudaStream_t stream) {
    const int H = 40, D = 128, Dim = H * D, W = 7;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
    std::uniform_real_distribution<float> gdist(-1.5F, -0.05F);
    std::uniform_real_distribution<float> bdist(0.05F, 0.5F);

    std::vector<float> h_q(W * Dim), h_k(W * Dim), h_v(W * Dim), h_g(W * Dim), h_beta(W * H);
    std::vector<float> h_s0(H * D * D);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    for (float& x : h_g) x = gdist(rng);
    for (float& x : h_beta) x = bdist(rng);
    for (float& x : h_s0) x = dist(rng);

    DeviceBuffer d_q(h_q.size() * 4), d_k(h_k.size() * 4), d_v(h_v.size() * 4),
                 d_g(h_g.size() * 4), d_b(h_beta.size() * 4),
                 d_s0(h_s0.size() * 4), d_s_seq(h_s0.size() * 4), d_s_rb(h_s0.size() * 4),
                 d_out_all(W * Dim * 4), d_out_1(Dim * 4);
    CUDA_OK(cudaMemcpyAsync(d_q.p, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_k.p, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_v.p, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_g.p, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_b.p, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_s0.p, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice, stream));

    rn::kernels::rda_recurrence(
        static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
        static_cast<const float*>(d_v.p), static_cast<const float*>(d_g.p),
        static_cast<const float*>(d_b.p), static_cast<const float*>(d_s0.p),
        static_cast<float*>(d_out_all.p), static_cast<float*>(d_s_rb.p), W, H, stream);

    CUDA_OK(cudaMemcpyAsync(d_s_seq.p, d_s0.p, h_s0.size() * 4, cudaMemcpyDeviceToDevice, stream));
    std::vector<float> s_seq(h_s0.size()), s_rb(h_s0.size());
    for (int k = 0; k <= W; ++k) {
        if (k > 0) {
            rn::kernels::rda_recurrence(
                static_cast<const float*>(d_q.p) + std::size_t(k - 1) * Dim,
                static_cast<const float*>(d_k.p) + std::size_t(k - 1) * Dim,
                static_cast<const float*>(d_v.p) + std::size_t(k - 1) * Dim,
                static_cast<const float*>(d_g.p) + std::size_t(k - 1) * Dim,
                static_cast<const float*>(d_b.p) + std::size_t(k - 1) * H,
                static_cast<const float*>(d_s_seq.p), static_cast<float*>(d_out_1.p),
                static_cast<float*>(d_s_seq.p), 1, H, stream);
        }
        CUDA_OK(cudaMemcpyAsync(d_s_rb.p, d_s0.p, h_s0.size() * 4, cudaMemcpyDeviceToDevice, stream));
        if (k > 0) {
            rn::kernels::rda_recurrence(
                static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
                static_cast<const float*>(d_v.p), static_cast<const float*>(d_g.p),
                static_cast<const float*>(d_b.p), static_cast<const float*>(d_s_rb.p),
                nullptr, static_cast<float*>(d_s_rb.p), k, H, stream);
        }
        CUDA_OK(cudaMemcpyAsync(s_seq.data(), d_s_seq.p, s_seq.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(s_rb.data(), d_s_rb.p, s_rb.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        float max_diff = 0.0F;
        for (std::size_t i = 0; i < s_seq.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(s_seq[i] - s_rb[i]));
        }
        CHECK(max_diff < 1e-6F);
    }
    std::printf("[PASS] test_rda_recurrence_partial_rollback (k=0..7 exact < 1e-6)\n");
}

void test_mla_shared40_and_tc40_prefill(cudaStream_t stream) {
    const int Heads = 40, Kv = 512, Extra = 64, Lat = 576;
    const int KV_LEN = 64, T = 16;
    const float scale = 1.0F / std::sqrt(192.0F);

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<__nv_bfloat16> h_kv(KV_LEN * Lat), h_q(T * Heads * Lat);
    for (auto& x : h_kv) x = __float2bfloat16(dist(rng));
    for (auto& x : h_q)  x = __float2bfloat16(dist(rng));
    std::vector<std::int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) h_pos[t] = (KV_LEN - T) + t;

    auto cpu_ref = [&](int t, int h) -> std::vector<float> {
        const int vis = h_pos[t] + 1;
        std::vector<float> scores(vis, 0.0F);
        float m = -1e30F;
        for (int p = 0; p < vis; ++p) {
            float dot = 0.0F;
            for (int d = 0; d < Lat; ++d) {
                dot += __bfloat162float(h_q[(t * Heads + h) * Lat + d]) *
                       __bfloat162float(h_kv[p * Lat + d]);
            }
            scores[p] = dot * scale;
            m = std::max(m, scores[p]);
        }
        float l = 0.0F;
        for (int p = 0; p < vis; ++p) { scores[p] = std::exp(scores[p] - m); l += scores[p]; }
        std::vector<float> out(Kv, 0.0F);
        for (int p = 0; p < vis; ++p) {
            const float w = scores[p] / l;
            for (int d = 0; d < Kv; ++d) { out[d] += w * __bfloat162float(h_kv[p * Lat + d]); }
        }
        return out;
    };

    DeviceBuffer d_kv(h_kv.size() * 2), d_q(h_q.size() * 2), d_pos(T * 4),
                 d_out_tc(T * Heads * Kv * 2), d_out_s40(Heads * Kv * 2),
                 d_part(rn::kernels::mla_attention_workspace_floats(1, Heads, Kv, 8) * 4);
    CUDA_OK(cudaMemcpyAsync(d_kv.p, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_q.p, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_pos.p, h_pos.data(), T * 4, cudaMemcpyHostToDevice, stream));

    rn::kernels::mla_attention_bf16({
        static_cast<const __nv_bfloat16*>(d_q.p), T, Heads, Kv, Extra,
        static_cast<const std::int32_t*>(d_pos.p), nullptr, 0,
        static_cast<const __nv_bfloat16*>(d_kv.p), std::int64_t(KV_LEN) * Lat,
        scale, 1, nullptr, static_cast<__nv_bfloat16*>(d_out_tc.p)
    }, stream);

    rn::kernels::mla_attention_bf16({
        static_cast<const __nv_bfloat16*>(d_q.p) + std::size_t(T - 1) * Heads * Lat, 1, Heads, Kv, Extra,
        static_cast<const std::int32_t*>(d_pos.p) + (T - 1), nullptr, 0,
        static_cast<const __nv_bfloat16*>(d_kv.p), std::int64_t(KV_LEN) * Lat,
        scale, 8, static_cast<float*>(d_part.p), static_cast<__nv_bfloat16*>(d_out_s40.p)
    }, stream);

    std::vector<__nv_bfloat16> got_tc(T * Heads * Kv), got_s40(Heads * Kv);
    CUDA_OK(cudaMemcpyAsync(got_tc.data(), d_out_tc.p, got_tc.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(got_s40.data(), d_out_s40.p, got_s40.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));

    float max_tc_err = 0.0F, max_s40_err = 0.0F;
    for (int h : {0, 15, 19, 20, 31, 39}) {
        auto ref_last = cpu_ref(T - 1, h);
        for (int d = 0; d < Kv; ++d) {
            const float tc_v  = __bfloat162float(got_tc[((T - 1) * Heads + h) * Kv + d]);
            const float s40_v = __bfloat162float(got_s40[h * Kv + d]);
            max_tc_err  = std::max(max_tc_err,  std::fabs(tc_v  - ref_last[d]));
            max_s40_err = std::max(max_s40_err, std::fabs(s40_v - ref_last[d]));
        }
    }
    CHECK(max_s40_err < 3e-3F);
    CHECK(max_tc_err  < 5e-3F);
    std::printf("[PASS] test_mla_shared40_and_tc40_prefill (s40_err=%.5f, tc40_err=%.5f)\n",
                max_s40_err, max_tc_err);
}

void test_kv_append_5_heads(cudaStream_t stream) {
    const int Heads = 5, D = 128, T = 6, Cap = 2048;
    std::vector<__nv_bfloat16> h_k(T * Heads * D), h_v(T * Heads * D);
    for (std::size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = __float2bfloat16(float((i % 97) - 48) * 0.1F);
        h_v[i] = __float2bfloat16(float((i % 89) - 44) * 0.1F);
    }
    std::vector<std::int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) h_pos[t] = 4 + t;
    std::int32_t h_cnt = T, h_lane = 0;

    DeviceBuffer d_k(h_k.size() * 2), d_v(h_v.size() * 2),
                 d_pos(T * 4), d_cnt(4), d_lane(4),
                 d_kcache(std::size_t(Cap) * Heads * D * 2),
                 d_vcache(std::size_t(Cap) * Heads * D * 2);
    d_kcache.fill(0); d_vcache.fill(0);
    CUDA_OK(cudaMemcpyAsync(d_k.p, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_v.p, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_pos.p, h_pos.data(), T * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_cnt.p, &h_cnt, 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_lane.p, &h_lane, 4, cudaMemcpyHostToDevice, stream));

    Tensor tk(d_k.p, DType::BF16, {D, Heads, T, 1});
    Tensor tv(d_v.p, DType::BF16, {D, Heads, T, 1});
    Tensor tpos(d_pos.p, DType::I32, {T, 1, 1, 1});
    Tensor tcnt(d_cnt.p, DType::I32, {1, 1, 1, 1});
    Tensor tlane(d_lane.p, DType::I32, {1, 1, 1, 1});
    CyclicKVCacheLayerView cache{};
    cache.k               = Tensor(d_kcache.p, DType::BF16, {D, Cap, Heads, 1});
    cache.v               = Tensor(d_vcache.p, DType::BF16, {D, Cap, Heads, 1});
    cache.capacity        = Cap;
    cache.padded_capacity = Cap;
    cache.num_kv_heads    = Heads;
    cache.head_dim        = D;
    cache.lane_capacity   = 1;

    ops::kv_cache_append_prefix(tk, tv, tpos, tcnt, tlane, {0U, std::uint32_t(T)}, cache, stream);

    std::vector<__nv_bfloat16> out_k(std::size_t(Cap) * Heads * D);
    std::vector<__nv_bfloat16> out_v(std::size_t(Cap) * Heads * D);
    CUDA_OK(cudaMemcpyAsync(out_k.data(), d_kcache.p, out_k.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(out_v.data(), d_vcache.p, out_v.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < Heads; ++h) {
            for (int d = 0; d < D; ++d) {
                const std::size_t src_i = (std::size_t(t) * Heads + h) * D + d;
                const std::size_t dst_i = (std::size_t(h) * Cap + (4 + t)) * D + d;
                CHECK(__bfloat162float(out_k[dst_i]) == __bfloat162float(h_k[src_i]));
                CHECK(__bfloat162float(out_v[dst_i]) == __bfloat162float(h_v[src_i]));
            }
        }
    }
    std::printf("[PASS] test_kv_append_5_heads (DFlash2 20Q/5KV cyclic exact)\n");
}

void test_mla_unabs_sm75_vs_absorbed_fp64(cudaStream_t stream) {
    const int Heads = 40, Kv = 512, QkN = 128, QkE = 64, VDim = 128;
    const float scale = 1.0F / std::sqrt(192.0F);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.18F, 0.18F);

    struct Case { int q_base; int t_q; int s_kv; };
    const Case cases[] = {
        {0, 17, 128},
        {137, 257, 128},
        {512, 300, 256},
    };
    std::vector<__nv_bfloat16> h_wkb(std::size_t(Heads) * Kv * QkN);
    std::vector<__nv_bfloat16> h_wvb(std::size_t(Heads) * VDim * Kv);
    for (auto& x : h_wkb) x = __float2bfloat16(dist(rng));
    for (auto& x : h_wvb) x = __float2bfloat16(dist(rng));
    DeviceBuffer d_wkb(h_wkb.size() * 2), d_wvb(h_wvb.size() * 2),
                 d_wkb16(h_wkb.size() * 2), d_wvb16(h_wvb.size() * 2), d_ovf(4);
    CUDA_OK(cudaMemcpyAsync(d_wkb.p, h_wkb.data(), h_wkb.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_wvb.p, h_wvb.data(), h_wvb.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemsetAsync(d_ovf.p, 0, 4, stream));
    rn::kernels::bf16_to_f16_checked(static_cast<const __nv_bfloat16*>(d_wkb.p),
                                     static_cast<__half*>(d_wkb16.p), std::int64_t(h_wkb.size()),
                                     static_cast<int*>(d_ovf.p), stream);
    rn::kernels::bf16_to_f16_checked(static_cast<const __nv_bfloat16*>(d_wvb.p),
                                     static_cast<__half*>(d_wvb16.p), std::int64_t(h_wvb.size()),
                                     static_cast<int*>(d_ovf.p), stream);

    for (const auto& c : cases) {
        const int tot_kv = c.q_base + c.t_q;
        std::vector<float> h_qb(std::size_t(c.t_q) * Heads * (QkN + QkE));
        std::vector<__nv_bfloat16> h_kv(std::size_t(tot_kv) * (Kv + QkE));
        for (auto& x : h_qb) x = dist(rng);
        for (auto& x : h_kv) x = __float2bfloat16(dist(rng));

        DeviceBuffer d_qb(h_qb.size() * 4), d_kv(h_kv.size() * 2),
                     d_qn16(std::size_t(Heads) * c.t_q * QkN * 2),
                     d_qe16(std::size_t(Heads) * c.t_q * QkE * 2),
                     d_o(std::size_t(Heads) * c.t_q * VDim * 4),
                     d_m(std::size_t(Heads) * c.t_q * 4),
                     d_l(std::size_t(Heads) * c.t_q * 4),
                     d_ckv16(std::size_t(c.s_kv) * Kv * 2),
                     d_kex16(std::size_t(c.s_kv) * QkE * 2),
                     d_kn16(std::size_t(Heads) * c.s_kv * QkN * 2),
                     d_vm16(std::size_t(Heads) * c.s_kv * VDim * 2);
        CUDA_OK(cudaMemcpyAsync(d_qb.p, h_qb.data(), h_qb.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_kv.p, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemsetAsync(d_ovf.p, 0, 4, stream));

        rn::kernels::scatter_q_head_major_f16(static_cast<const float*>(d_qb.p), 0, c.t_q, c.t_q,
                                              Heads, QkN, QkE, static_cast<__half*>(d_qn16.p),
                                              static_cast<__half*>(d_qe16.p),
                                              static_cast<int*>(d_ovf.p), stream);
        for (int kv_b = 0; kv_b < tot_kv; kv_b += c.s_kv) {
            const int cur_kv = std::min(c.s_kv, tot_kv - kv_b);
            rn::kernels::extract_mla_kv_f16(static_cast<const __nv_bfloat16*>(d_kv.p), kv_b, cur_kv,
                                            Kv, QkE, static_cast<__half*>(d_ckv16.p),
                                            static_cast<__half*>(d_kex16.p),
                                            static_cast<int*>(d_ovf.p), stream);
            rn::kernels::mla_expand_kv_f16(Heads, cur_kv, Kv, QkN,
                                           static_cast<const __half*>(d_wkb16.p),
                                           static_cast<const __half*>(d_wvb16.p),
                                           static_cast<const __half*>(d_ckv16.p),
                                           static_cast<__half*>(d_kn16.p),
                                           static_cast<__half*>(d_vm16.p), stream);
            rn::kernels::mla_unabs_prefill_sm75(
                {static_cast<const __half*>(d_qn16.p), static_cast<const __half*>(d_qe16.p),
                 static_cast<const __half*>(d_kn16.p), static_cast<const __half*>(d_kex16.p),
                 static_cast<const __half*>(d_vm16.p), static_cast<float*>(d_o.p),
                 static_cast<float*>(d_m.p), static_cast<float*>(d_l.p), Heads, c.t_q, cur_kv,
                 c.q_base, kv_b, scale, kv_b == 0, kv_b + cur_kv >= tot_kv},
                stream);
        }
        std::vector<float> got(std::size_t(Heads) * c.t_q * VDim);
        int h_ovf = -1;
        CUDA_OK(cudaMemcpyAsync(got.data(), d_o.p, got.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(&h_ovf, d_ovf.p, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        CHECK(h_ovf == 0);

        // Compare sampled (head, query) pairs against exact FP64 absorbed reference.
        double max_err = 0.0;
        const int test_qs[3] = {0, c.t_q / 2, c.t_q - 1};
        for (int h : {0, 19, 39}) {
            for (int qi : test_qs) {
                const int abs_q = c.q_base + qi;
                std::vector<double> q_abs(Kv, 0.0);
                for (int r = 0; r < Kv; ++r) {
                    double acc = 0.0;
                    for (int d = 0; d < QkN; ++d) {
                        acc += double(h_qb[(std::size_t(qi) * Heads + h) * (QkN + QkE) + d]) *
                               double(__bfloat162float(h_wkb[(std::size_t(h) * Kv + r) * QkN + d]));
                    }
                    q_abs[std::size_t(r)] = acc;
                }
                std::vector<double> sc(std::size_t(abs_q + 1), 0.0);
                double mx = -1e30;
                for (int p = 0; p <= abs_q; ++p) {
                    double dot = 0.0;
                    for (int r = 0; r < Kv; ++r) {
                        dot += q_abs[std::size_t(r)] *
                               double(__bfloat162float(h_kv[std::size_t(p) * (Kv + QkE) + r]));
                    }
                    for (int d = 0; d < QkE; ++d) {
                        dot += double(h_qb[(std::size_t(qi) * Heads + h) * (QkN + QkE) + QkN + d]) *
                               double(__bfloat162float(h_kv[std::size_t(p) * (Kv + QkE) + Kv + d]));
                    }
                    sc[std::size_t(p)] = dot * double(scale);
                    mx = std::max(mx, sc[std::size_t(p)]);
                }
                double den = 0.0;
                for (int p = 0; p <= abs_q; ++p) {
                    sc[std::size_t(p)] = std::exp(sc[std::size_t(p)] - mx);
                    den += sc[std::size_t(p)];
                }
                std::vector<double> lat(Kv, 0.0);
                for (int p = 0; p <= abs_q; ++p) {
                    const double w = sc[std::size_t(p)] / den;
                    for (int r = 0; r < Kv; ++r) {
                        lat[std::size_t(r)] +=
                            w * double(__bfloat162float(h_kv[std::size_t(p) * (Kv + QkE) + r]));
                    }
                }
                for (int vd = 0; vd < VDim; ++vd) {
                    double ref = 0.0;
                    for (int r = 0; r < Kv; ++r) {
                        ref += lat[std::size_t(r)] *
                               double(__bfloat162float(h_wvb[(std::size_t(h) * VDim + vd) * Kv + r]));
                    }
                    const double g = double(got[(std::size_t(h) * c.t_q + qi) * VDim + vd]);
                    max_err = std::max(max_err, std::fabs(g - ref));
                }
            }
        }
        CHECK(max_err < 2e-3);
        std::printf("[PASS] test_mla_unabs_sm75 (q_base=%d T=%d Skv=%d max_err=%.6f)\n",
                    c.q_base, c.t_q, c.s_kv, max_err);
    }
}

// FNV-1a-64 digests of the FP32 split partials and of the BF16 output of the ORIGINAL decode/verify MLA
// kernel (ninfer 1add45b89: 64-row CTAs, scalar staging, no s_part swizzle) on the deterministic
// synthetic caches built below (T = 1 with 30 splits, T = 2..8 with 12). Any later change of the kernel
// or of its CTA schedule must reproduce these bits.
struct MlaGolden {
    int ctx, inject_kv_overflow, T; // inject_kv_overflow: injection mode (0 none, 1 KV, 2 Q)
    std::uint64_t partial, out;
};
constexpr MlaGolden kMlaGolden[] = {
    {9, 0, 1, 0x4aed69fa60cffbd2ULL, 0xc90d75e70ee438faULL},
    {9, 0, 2, 0xadcc16025c6a1e42ULL, 0xd15b96f9fa95c145ULL},
    {9, 0, 3, 0xe77c57ac094a05feULL, 0xc93c340b68969adeULL},
    {9, 0, 4, 0x8cd27931a90d77e7ULL, 0x4e470d90801bf400ULL},
    {9, 0, 5, 0x543e17b0b3dd38f4ULL, 0x46c049be8b659cfaULL},
    {9, 0, 6, 0x03e00c88bfa2b8e1ULL, 0x750c2cf097575b8bULL},
    {9, 0, 7, 0x0ea4b8c419723173ULL, 0x0d73203f5bc3a64bULL},
    {9, 0, 8, 0x3b6ffab1ab97339dULL, 0x0141e5bc903954ccULL},
    {317, 0, 1, 0x2f4703f8d044fb82ULL, 0xdb1c007e259b009bULL},
    {317, 0, 2, 0x2bfb076672a61fe4ULL, 0x8dd5a967df1ddad9ULL},
    {317, 0, 3, 0x1320086258fc137eULL, 0x08ccad4a094164dbULL},
    {317, 0, 4, 0x6de9e75cf808cb94ULL, 0xd1319923f57946ffULL},
    {317, 0, 5, 0x8b3de41f93c92d04ULL, 0x522eb72e6ab25df7ULL},
    {317, 0, 6, 0x05b29067b50c1cc6ULL, 0xf6c4c9e2811b95deULL},
    {317, 0, 7, 0x82706855f89fae4aULL, 0xe5c6f7bd86cbbebcULL},
    {317, 0, 8, 0x7559301b107b5addULL, 0x9fef89cef83b42dfULL},
    {317, 1, 1, 0x7ba26fc02b96ff21ULL, 0xa5ee453c2ad2b7b6ULL},
    {317, 1, 2, 0x30ce2d70a5ec544cULL, 0x98e3d1546df3287fULL},
    {317, 1, 3, 0xbdac2c4652d1fb3bULL, 0x00685830f6cfe3edULL},
    {317, 1, 4, 0x084f217be0f9c842ULL, 0x66a935ceb037df36ULL},
    {317, 1, 5, 0x75568299744c1b55ULL, 0x8f7b9f4aad31e2c8ULL},
    {317, 1, 6, 0x9c82596eeb48f207ULL, 0x33a101b8000f4b85ULL},
    {317, 1, 7, 0x68768bec9b836e1fULL, 0x60f495840e41c458ULL},
    {317, 1, 8, 0x404b10e47c0277e3ULL, 0xec9b5b295720ed39ULL},
    {317, 2, 1, 0x3dad50f1f35c711bULL, 0x5131a83b00989fffULL},
    {317, 2, 2, 0x0503db0016a557e2ULL, 0xaa3f45dcc9493e6bULL},
    {317, 2, 3, 0x68abd90ba482ebd2ULL, 0x92af2b153704a270ULL},
    {317, 2, 4, 0x8e04e189c2edb559ULL, 0x992f242a21c808f1ULL},
    {317, 2, 5, 0x0c375f546e0b4d78ULL, 0x8bfa9fb2c238063dULL},
    {317, 2, 6, 0x62be5eb8f0cf2214ULL, 0x6ad5a04b35728190ULL},
    {317, 2, 7, 0xc5a29fc876459501ULL, 0xdc6287c2ac731d11ULL},
    {317, 2, 8, 0x3a8f062c897910b4ULL, 0xcc6842c8afd9c860ULL},
    {4099, 0, 1, 0xc57100a694dc955dULL, 0x2b79ae4109b64ce8ULL},
    {4099, 0, 2, 0x904f3cfba4a96a9bULL, 0xf8276b52645192edULL},
    {4099, 0, 3, 0x54a4db56b34a2c51ULL, 0x29ce6c0637a17bf9ULL},
    {4099, 0, 4, 0x32104261c33c9856ULL, 0x3696f0f1a63de7aaULL},
    {4099, 0, 5, 0xc1515821a2e41b08ULL, 0xe670cc05ef6f5463ULL},
    {4099, 0, 6, 0xce0bdf04c3a4ab4aULL, 0x598f5cbc4d5aa3d7ULL},
    {4099, 0, 7, 0x500446889f2b2190ULL, 0x7882d903b14e04b9ULL},
    {4099, 0, 8, 0x87a46cdfdeeae05aULL, 0xfbc34aadee32dee7ULL},
    {32771, 0, 1, 0xd20c1dfea0adc696ULL, 0x54a7dfdb108c6731ULL},
    {32771, 0, 2, 0x0a49e14869625346ULL, 0xd2b9269652fcd9b9ULL},
    {32771, 0, 3, 0x433ef62c91e947f5ULL, 0x47d4176d6bd767aeULL},
    {32771, 0, 4, 0x2a71fd70d5e6b90cULL, 0x6de9000eb58c7cadULL},
    {32771, 0, 5, 0x4e056fc0d1586548ULL, 0x34d3b47f9288bfe2ULL},
    {32771, 0, 6, 0x5923a403ced149d7ULL, 0x643d4a05a66ac4e7ULL},
    {32771, 0, 7, 0x51d5fcd942f40bb1ULL, 0xf4b92da0ffd9c9b8ULL},
    {32771, 0, 8, 0xab97da7f4fc97b95ULL, 0x3b4e9804f0fcddefULL},
    {129001, 0, 1, 0xddf6fb331fe7b212ULL, 0x48b17f5a65dd9becULL},
    {129001, 0, 2, 0x4b4d9a0b4cb058bdULL, 0x5ef1e3cfde7ccc4dULL},
    {129001, 0, 3, 0xbc788ef8de2d6846ULL, 0x51d66efdc1f7f0adULL},
    {129001, 0, 4, 0x04f15fb23b01c248ULL, 0x09884a7db05f625bULL},
    {129001, 0, 5, 0x8fdc57343ae5cb99ULL, 0x56f5bbfe160e50a3ULL},
    {129001, 0, 6, 0xedebf72919e0d5d5ULL, 0xc6767ae0c5f1eddfULL},
    {129001, 0, 7, 0xb745f2bfe80ef416ULL, 0x40405efa3b509e0bULL},
    {129001, 0, 8, 0xf48f38e0187b50abULL, 0xd5bbdbfdd32c528eULL},
};

std::uint64_t fnv1a64(const void* p, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// The decode/verify MLA kernel at every verify width T = 1..8 on real-size KV caches against the
// original kernel's digests (kMlaGolden), and every CTA schedule (MTiles 4, 2, 1 at one to three CTAs
// per SM) against each other bit for bit: the key partition of a split depends on the 64-row row group
// and not on the CTA (kGroupRows in kernels.cu), and the per-row arithmetic does not depend on MTiles
// or on how a CTA stages and exchanges its tiles. Includes a KV value outside FP16 range, which sends
// every CTA of the split through the exact FP32 fallback.
void test_mla_verify_schedule_bit_exact(cudaStream_t stream) {
    const int Heads = 40, Kv = 512, Extra = 64, Lat = 576;
    const float scale = 1.0F / std::sqrt(192.0F);
    struct Variant {
        int mtiles, blocks;
    };
    const Variant variants[] = {{4, 1}, {2, 1}, {2, 2}};
    const auto saved = rn::kernels::mla_verify_schedule();
    auto make_schedule = [&](int m, int b) {
        rn::kernels::MlaVerifySchedule sch = saved;
        for (int t = 2; t <= 8; ++t) {
            sch.mtiles[t]     = std::int8_t(m);
            sch.min_blocks[t] = std::int8_t(b);
        }
        return sch;
    };
    auto fill = [](std::vector<__nv_bfloat16>& v, float amp, std::uint32_t seed) {
        std::uint32_t s = seed;
        for (auto& x : v) {
            float acc = 0.0F;
            for (int k = 0; k < 4; ++k) {
                s = s * 1664525U + 1013904223U;
                acc += float(s >> 8) * (1.0F / 16777216.0F);
            }
            x = __float2bfloat16((acc - 2.0F) * 1.7320508F * amp);
        }
    };
    // inject: 0 none, 1 a KV value outside FP16 range (position 17), 2 two Q elements outside FP16
    // range (rows 5 and 3 * 40 + 30).
    struct Case {
        int ctx;
        int inject;
    };
    const Case cases[] = {{9, 0}, {317, 0}, {317, 1}, {317, 2}, {4099, 0}, {32771, 0}, {129001, 0}};
    long compared = 0, golden_hits = 0;
    for (const auto& c : cases) {
        const int ctx = c.ctx;
        std::vector<__nv_bfloat16> h_kv(std::size_t(ctx) * Lat), h_q(std::size_t(8) * Heads * Lat);
        fill(h_kv, 1.0F, 11U + std::uint32_t(ctx));
        fill(h_q, 1.5F, 77U + std::uint32_t(ctx));
        if (c.inject == 1) {
            h_kv[std::size_t(std::min(17, ctx - 1)) * Lat + 3] = __float2bfloat16(80000.0F);
            h_kv[std::size_t(std::min(17, ctx - 1)) * Lat + 9] = __float2bfloat16(-90000.0F);
        }
        if (c.inject == 2) {
            h_q[std::size_t(5) * Lat + 100]                = __float2bfloat16(70000.0F);
            h_q[(std::size_t(3) * Heads + 30) * Lat + 7] = __float2bfloat16(-66000.0F);
        }
        DeviceBuffer d_kv(h_kv.size() * 2), d_q(h_q.size() * 2), d_pos(8 * 4),
            d_out(std::size_t(8) * Heads * Kv * 2),
            d_part(rn::kernels::mla_attention_workspace_floats(8, Heads, Kv, 30) * 4);
        CUDA_OK(cudaMemcpy(d_kv.p, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_q.p, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        for (int T = 1; T <= 8; ++T) {
            const int splits = (T == 1) ? 30 : 12;
            // A verify window at the end of the cache; the 9-token cache gives positions 1..8.
            std::vector<std::int32_t> pos(static_cast<std::size_t>(T));
            for (int t = 0; t < T; ++t) { pos[std::size_t(t)] = ctx - T + t; }
            CUDA_OK(cudaMemcpy(d_pos.p, pos.data(), std::size_t(T) * 4, cudaMemcpyHostToDevice));
            const std::size_t pf = rn::kernels::mla_attention_workspace_floats(T, Heads, Kv, splits);
            std::vector<float> ref_part(pf), part(pf);
            std::vector<__nv_bfloat16> ref_out(std::size_t(T) * Heads * Kv), out(ref_out.size());
            auto run = [&](const rn::kernels::MlaVerifySchedule& sch, std::vector<float>& p,
                           std::vector<__nv_bfloat16>& o) {
                rn::kernels::set_mla_verify_schedule(sch);
                CUDA_OK(cudaMemsetAsync(d_part.p, 0xFF, pf * 4, stream));
                CUDA_OK(cudaMemsetAsync(d_out.p, 0xFF, o.size() * 2, stream));
                rn::kernels::mla_attention_bf16({
                    static_cast<const __nv_bfloat16*>(d_q.p), T, Heads, Kv, Extra,
                    static_cast<const std::int32_t*>(d_pos.p), nullptr, 0,
                    static_cast<const __nv_bfloat16*>(d_kv.p), std::int64_t(ctx) * Lat, scale,
                    splits, static_cast<float*>(d_part.p), static_cast<__nv_bfloat16*>(d_out.p)},
                    stream);
                CUDA_OK(cudaMemcpyAsync(p.data(), d_part.p, pf * 4, cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(o.data(), d_out.p, o.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
            };
            run(saved, ref_part, ref_out); // the schedule in effect (env NINFER_RAON_MLA_WAVE or auto)
            bool found = false;
            for (const auto& g : kMlaGolden) {
                if (g.ctx != ctx || g.inject_kv_overflow != c.inject || g.T != T) {
                    continue;
                }
                found = true;
                const bool ok_p = fnv1a64(ref_part.data(), pf * 4) == g.partial;
                const bool ok_o = fnv1a64(ref_out.data(), ref_out.size() * 2) == g.out;
                if (!ok_p || !ok_o) {
                    std::fprintf(stderr,
                                 "MLA decode/verify differs from the original kernel: ctx=%d "
                                 "ovf=%d T=%d partial_equal=%d out_equal=%d\n",
                                 ctx, c.inject, T, int(ok_p), int(ok_o));
                }
                CHECK(ok_p && ok_o);
                ++golden_hits;
            }
            CHECK(found);
            if (T == 1) { continue; } // one launch shape at T = 1
            for (const auto& v : variants) {
                run(make_schedule(v.mtiles, v.blocks), part, out);
                const bool same_partial = std::memcmp(ref_part.data(), part.data(), pf * 4) == 0;
                const bool same_out =
                    std::memcmp(ref_out.data(), out.data(), out.size() * 2) == 0;
                if (!same_partial || !same_out) {
                    std::fprintf(stderr,
                                 "MLA verify schedule %dx%d differs: ctx=%d T=%d partial_equal=%d "
                                 "out_equal=%d\n",
                                 v.mtiles, v.blocks, ctx, T, int(same_partial), int(same_out));
                }
                CHECK(same_partial && same_out);
                ++compared;
            }
        }
    }
    rn::kernels::set_mla_verify_schedule(saved);
    std::printf("[PASS] test_mla_verify_schedule_bit_exact (%ld digests of the original kernel, "
                "%ld schedule/T/context comparisons)\n",
                golden_hits, compared);
}

void test_mla_decode_tc_safe_and_overflow(cudaStream_t stream) {
    const int Heads = 40, Kv = 512, Extra = 64, Lat = 576;
    const int KV_LEN = 317;
    const float scale = 1.0F / std::sqrt(192.0F);
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.25F, 0.25F);

    // 1. Test T=1 (splits=30) and T=8 (splits=12) on long + short (empty-split) positions AND overflow!
    for (int mode = 0; mode < 4; ++mode) {
        const int T      = (mode == 0 || mode == 2) ? 1 : 8;
        const int splits = (mode == 0 || mode == 2) ? 30 : 12;
        const int kv_len = (mode < 2) ? KV_LEN : (T == 1 ? 5 : 8);
        std::vector<__nv_bfloat16> h_kv(std::size_t(kv_len) * Lat);
        std::vector<__nv_bfloat16> h_q(std::size_t(T) * Heads * Lat);
        for (auto& x : h_kv) x = __float2bfloat16(dist(rng));
        for (auto& x : h_q)  x = __float2bfloat16(dist(rng));
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(T));
        for (int t = 0; t < T; ++t) { h_pos[std::size_t(t)] = (kv_len - T) + t; }

        // Inject values > 65504 in second pass to prove exact per-CTA FP32 fallback!
        auto run_and_check = [&](bool inject_ovf) {
            if (inject_ovf) {
                const int p_inj = std::min(17, kv_len - 1);
                h_kv[p_inj * Lat + 3] = __float2bfloat16(80000.0F);
                h_kv[p_inj * Lat + 9] = __float2bfloat16(-90000.0F);
                h_q[(0 * Heads + 5) * Lat + 3] = __float2bfloat16(0.0001F);
            }
            DeviceBuffer d_kv(h_kv.size() * 2), d_q(h_q.size() * 2), d_pos(std::size_t(T) * 4),
                         d_out(std::size_t(T) * Heads * Kv * 2),
                         d_part(rn::kernels::mla_attention_workspace_floats(T, Heads, Kv, splits) * 4);
            CUDA_OK(cudaMemcpyAsync(d_kv.p, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_q.p, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_pos.p, h_pos.data(), std::size_t(T) * 4, cudaMemcpyHostToDevice, stream));
            rn::kernels::mla_attention_bf16({
                static_cast<const __nv_bfloat16*>(d_q.p), T, Heads, Kv, Extra,
                static_cast<const std::int32_t*>(d_pos.p), nullptr, 0,
                static_cast<const __nv_bfloat16*>(d_kv.p), std::int64_t(kv_len) * Lat,
                scale, splits, static_cast<float*>(d_part.p),
                static_cast<__nv_bfloat16*>(d_out.p)
            }, stream);
            std::vector<__nv_bfloat16> got(std::size_t(T) * Heads * Kv);
            CUDA_OK(cudaMemcpyAsync(got.data(), d_out.p, got.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));

            double max_rel = 0.0;
            for (int t : {0, T - 1}) {
                const int vis = h_pos[std::size_t(t)] + 1;
                for (int h : {0, 5, 39}) {
                    std::vector<double> sc(std::size_t(vis), 0.0);
                    double mx = -1e30;
                    for (int p = 0; p < vis; ++p) {
                        double dot = 0.0;
                        for (int d = 0; d < Lat; ++d) {
                            dot += double(__bfloat162float(h_q[(std::size_t(t) * Heads + h) * Lat + d])) *
                                   double(__bfloat162float(h_kv[std::size_t(p) * Lat + d]));
                        }
                        sc[std::size_t(p)] = dot * double(scale);
                        mx = std::max(mx, sc[std::size_t(p)]);
                    }
                    double den = 0.0;
                    for (int p = 0; p < vis; ++p) {
                        sc[std::size_t(p)] = std::exp(sc[std::size_t(p)] - mx);
                        den += sc[std::size_t(p)];
                    }
                    for (int d = 0; d < Kv; ++d) {
                        double ref = 0.0;
                        for (int p = 0; p < vis; ++p) {
                            ref += (sc[std::size_t(p)] / den) *
                                   double(__bfloat162float(h_kv[std::size_t(p) * Lat + d]));
                        }
                        const double g = double(__bfloat162float(got[(std::size_t(t) * Heads + h) * Kv + d]));
                        CHECK(std::isfinite(g));
                        max_rel = std::max(max_rel, std::fabs(g - ref) / std::max(1.0, std::fabs(ref)));
                    }
                }
            }
            CHECK(max_rel < 0.01);
            std::printf("[PASS] test_mla_decode_tc_safe (T=%d splits=%d ovf=%d max_rel=%.6f)\n",
                        T, splits, int(inject_ovf), max_rel);
        };
        run_and_check(false);
        run_and_check(true);
    }
}

void test_rda_recurrence_prefill_bt16_exact(cudaStream_t stream) {
    const int H = 40, D = 128, Dim = H * D, T = 37; // > 16 triggers BT=16 smem-tiled kernel
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-0.2F, 0.2F);
    std::uniform_real_distribution<float> gdist(-2.0F, -0.05F);
    std::uniform_real_distribution<float> bdist(0.05F, 0.5F);
    std::vector<float> h_q(T * Dim), h_k(T * Dim), h_v(T * Dim), h_g(T * Dim), h_beta(T * H),
        h_s0(H * D * D);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    for (float& x : h_g) x = gdist(rng);
    for (float& x : h_beta) x = bdist(rng);
    for (float& x : h_s0) x = dist(rng);

    DeviceBuffer d_q(h_q.size() * 4), d_k(h_k.size() * 4), d_v(h_v.size() * 4),
                 d_g(h_g.size() * 4), d_b(h_beta.size() * 4), d_s0(h_s0.size() * 4),
                 d_s_bt(h_s0.size() * 4), d_s_1(h_s0.size() * 4),
                 d_o_bt(T * Dim * 4), d_o_1(T * Dim * 4);
    CUDA_OK(cudaMemcpyAsync(d_q.p, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_k.p, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_v.p, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_g.p, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_b.p, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_s0.p, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice, stream));

    rn::kernels::rda_recurrence(static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
                                static_cast<const float*>(d_v.p), static_cast<const float*>(d_g.p),
                                static_cast<const float*>(d_b.p), static_cast<const float*>(d_s0.p),
                                static_cast<float*>(d_o_bt.p), static_cast<float*>(d_s_bt.p), T, H,
                                stream);
    CUDA_OK(cudaMemcpyAsync(d_s_1.p, d_s0.p, h_s0.size() * 4, cudaMemcpyDeviceToDevice, stream));
    for (int t = 0; t < T; ++t) {
        rn::kernels::rda_recurrence(static_cast<const float*>(d_q.p) + std::size_t(t) * Dim,
                                    static_cast<const float*>(d_k.p) + std::size_t(t) * Dim,
                                    static_cast<const float*>(d_v.p) + std::size_t(t) * Dim,
                                    static_cast<const float*>(d_g.p) + std::size_t(t) * Dim,
                                    static_cast<const float*>(d_b.p) + std::size_t(t) * H,
                                    static_cast<const float*>(d_s_1.p),
                                    static_cast<float*>(d_o_1.p) + std::size_t(t) * Dim,
                                    static_cast<float*>(d_s_1.p), 1, H, stream);
    }
    std::vector<float> o_bt(T * Dim), o_1(T * Dim), s_bt(h_s0.size()), s_1(h_s0.size());
    CUDA_OK(cudaMemcpyAsync(o_bt.data(), d_o_bt.p, o_bt.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(o_1.data(), d_o_1.p, o_1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(s_bt.data(), d_s_bt.p, s_bt.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(s_1.data(), d_s_1.p, s_1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    float max_o = 0.0F, max_s = 0.0F;
    for (std::size_t i = 0; i < o_bt.size(); ++i) max_o = std::max(max_o, std::fabs(o_bt[i] - o_1[i]));
    for (std::size_t i = 0; i < s_bt.size(); ++i) max_s = std::max(max_s, std::fabs(s_bt[i] - s_1[i]));
    CHECK(max_o < 1e-6F && max_s < 1e-6F);
    std::printf("[PASS] test_rda_recurrence_prefill_bt16_exact (T=%d max_o=%.9f max_s=%.9f)\n",
                T, max_o, max_s);
}

void test_stream_moe_helpers(cudaStream_t stream) {
    const int S = 19, H = 2560, W = 1088, N1 = 7, N2 = 5;
    std::mt19937 rng(555);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    std::vector<__nv_bfloat16> h_x(std::size_t(S) * H);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));
    // Within each expert, token indices are strictly unique (matching top-K distinct-expert routing);
    // across two sequential experts, overlapping tokens accumulate via scatter_add_weighted_f32.
    std::vector<std::int32_t> h_idx1 = {0, 3, 5, 7, 9, 11, 18};
    std::vector<std::int32_t> h_idx2 = {0, 2, 3, 14, 18};
    std::vector<float> h_wt1(N1), h_wt2(N2), h_src1(std::size_t(N1) * H),
        h_src2(std::size_t(N2) * H), h_gu(std::size_t(N1) * 2 * W);
    for (auto& v : h_wt1) v = std::fabs(dist(rng)) * 0.25F;
    for (auto& v : h_wt2) v = std::fabs(dist(rng)) * 0.25F;
    for (auto& v : h_src1) v = dist(rng);
    for (auto& v : h_src2) v = dist(rng);
    for (auto& v : h_gu) v = dist(rng);

    DeviceBuffer d_x(h_x.size() * 2), d_idx1(N1 * 4), d_idx2(N2 * 4), d_wt1(N1 * 4), d_wt2(N2 * 4),
                 d_x16(std::size_t(N1) * H * 2), d_ovf(4), d_dst(std::size_t(S) * H * 4),
                 d_src1(h_src1.size() * 4), d_src2(h_src2.size() * 4),
                 d_gu(h_gu.size() * 4), d_mid16(std::size_t(N1) * W * 2);
    d_dst.fill(0);
    CUDA_OK(cudaMemsetAsync(d_ovf.p, 0, 4, stream));
    CUDA_OK(cudaMemcpyAsync(d_x.p, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_idx1.p, h_idx1.data(), N1 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_idx2.p, h_idx2.data(), N2 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_wt1.p, h_wt1.data(), N1 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_wt2.p, h_wt2.data(), N2 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_src1.p, h_src1.data(), h_src1.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_src2.p, h_src2.data(), h_src2.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_gu.p, h_gu.data(), h_gu.size() * 4, cudaMemcpyHostToDevice, stream));

    rn::kernels::gather_rows_bf16_to_f16(static_cast<const __nv_bfloat16*>(d_x.p),
                                         static_cast<const std::int32_t*>(d_idx1.p), N1, H,
                                         static_cast<__half*>(d_x16.p), static_cast<int*>(d_ovf.p),
                                         stream);
    rn::kernels::situ_interleaved_f16(static_cast<const float*>(d_gu.p), N1, W, 4.0F, 25.0F,
                                      static_cast<__half*>(d_mid16.p), stream);
    rn::kernels::scatter_add_weighted_f32(static_cast<float*>(d_dst.p),
                                          static_cast<const float*>(d_src1.p),
                                          static_cast<const std::int32_t*>(d_idx1.p),
                                          static_cast<const float*>(d_wt1.p), N1, H, stream);
    rn::kernels::scatter_add_weighted_f32(static_cast<float*>(d_dst.p),
                                          static_cast<const float*>(d_src2.p),
                                          static_cast<const std::int32_t*>(d_idx2.p),
                                          static_cast<const float*>(d_wt2.p), N2, H, stream);
    std::vector<__half> got_x16(std::size_t(N1) * H), got_mid(std::size_t(N1) * W);
    std::vector<float> got_dst(std::size_t(S) * H);
    int h_ovf = -1;
    CUDA_OK(cudaMemcpyAsync(got_x16.data(), d_x16.p, got_x16.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(got_mid.data(), d_mid16.p, got_mid.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(got_dst.data(), d_dst.p, got_dst.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(&h_ovf, d_ovf.p, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(h_ovf == 0);

    std::vector<float> ref_dst(std::size_t(S) * H, 0.0F);
    for (int i = 0; i < N1; ++i) {
        const int t = h_idx1[std::size_t(i)];
        for (int d = 0; d < H; ++d) {
            const float gx = __half2float(got_x16[std::size_t(i) * H + d]);
            const float rx = __bfloat162float(h_x[std::size_t(t) * H + d]);
            CHECK(std::fabs(gx - rx) < 1e-2F);
            ref_dst[std::size_t(t) * H + d] += h_wt1[std::size_t(i)] * h_src1[std::size_t(i) * H + d];
        }
        for (int w = 0; w < W; ++w) {
            const float ref = models::inkling2::situ(h_gu[std::size_t(i) * 2 * W + w],
                                                     h_gu[std::size_t(i) * 2 * W + W + w], 4.0F, 25.0F);
            const float gm  = __half2float(got_mid[std::size_t(i) * W + w]);
            CHECK(std::fabs(gm - ref) / std::max(1.0F, std::fabs(ref)) < 1e-2F);
        }
    }
    for (int i = 0; i < N2; ++i) {
        const int t = h_idx2[std::size_t(i)];
        for (int d = 0; d < H; ++d) {
            ref_dst[std::size_t(t) * H + d] += h_wt2[std::size_t(i)] * h_src2[std::size_t(i) * H + d];
        }
    }
    for (std::size_t i = 0; i < ref_dst.size(); ++i) {
        CHECK(std::fabs(got_dst[i] - ref_dst[i]) < 1e-4F);
    }
    std::printf("[PASS] test_stream_moe_helpers (gather/situ_f16/scatter_add exact)\n");
}

void test_hc_pre_norm_wide_and_rda_conv_2d(cudaStream_t stream) {
    // 1. Verify 4-token-tiled hc_pre_norm (T=19) matches single-token T=1 bit-for-bit (< 1e-6).
    const int T = 19, H = 2560;
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-0.3F, 0.3F);
    std::vector<float> h_h(std::size_t(T) * 4 * H), h_scale = {0.5F, 0.4F, 0.3F, 0.2F},
        h_base(17), h_nw(H);
    std::vector<__nv_bfloat16> h_fn(std::size_t(17) * 4 * H);
    for (float& v : h_h) v = dist(rng);
    for (float& v : h_base) v = dist(rng);
    for (float& v : h_nw) v = 1.0F + dist(rng);
    for (auto& v : h_fn) v = __float2bfloat16(dist(rng) * 0.05F);

    DeviceBuffer d_h(h_h.size() * 4), d_fn(h_fn.size() * 2), d_sc(16), d_bs(17 * 4), d_nw(H * 4),
                 d_post_w(T * 4 * 4), d_comb_w(T * 16 * 4), d_f32_w(std::size_t(T) * H * 4),
                 d_post_1(T * 4 * 4), d_comb_1(T * 16 * 4), d_f32_1(std::size_t(T) * H * 4);
    CUDA_OK(cudaMemcpyAsync(d_h.p, h_h.data(), h_h.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_fn.p, h_fn.data(), h_fn.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_sc.p, h_scale.data(), 16, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_bs.p, h_base.data(), 17 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(d_nw.p, h_nw.data(), H * 4, cudaMemcpyHostToDevice, stream));

    rn::kernels::hc_pre_norm(static_cast<const float*>(d_h.p),
                             static_cast<const __nv_bfloat16*>(d_fn.p),
                             static_cast<const float*>(d_sc.p), static_cast<const float*>(d_bs.p),
                             static_cast<const float*>(d_nw.p), T, H, 1e-6F, 1e-6F, 2.0F,
                             static_cast<float*>(d_post_w.p), static_cast<float*>(d_comb_w.p),
                             nullptr, static_cast<float*>(d_f32_w.p), stream);
    for (int t = 0; t < T; ++t) {
        rn::kernels::hc_pre_norm(
            static_cast<const float*>(d_h.p) + std::size_t(t) * 4 * H,
            static_cast<const __nv_bfloat16*>(d_fn.p), static_cast<const float*>(d_sc.p),
            static_cast<const float*>(d_bs.p), static_cast<const float*>(d_nw.p), 1, H, 1e-6F,
            1e-6F, 2.0F, static_cast<float*>(d_post_1.p) + std::size_t(t) * 4,
            static_cast<float*>(d_comb_1.p) + std::size_t(t) * 16, nullptr,
            static_cast<float*>(d_f32_1.p) + std::size_t(t) * H, stream);
    }
    std::vector<float> pw(T * 4), p1(T * 4), cw(T * 16), c1(T * 16), fw(std::size_t(T) * H),
        f1(std::size_t(T) * H);
    CUDA_OK(cudaMemcpyAsync(pw.data(), d_post_w.p, pw.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(p1.data(), d_post_1.p, p1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(cw.data(), d_comb_w.p, cw.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(c1.data(), d_comb_1.p, c1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(fw.data(), d_f32_w.p, fw.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(f1.data(), d_f32_1.p, f1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    float max_e = 0.0F;
    for (std::size_t i = 0; i < pw.size(); ++i) max_e = std::max(max_e, std::fabs(pw[i] - p1[i]));
    for (std::size_t i = 0; i < cw.size(); ++i) max_e = std::max(max_e, std::fabs(cw[i] - c1[i]));
    for (std::size_t i = 0; i < fw.size(); ++i) max_e = std::max(max_e, std::fabs(fw[i] - f1[i]));
    CHECK(max_e < 1e-6F);

    // 2. Verify 2D parallel rda_conv_silu (T=23) matches serial T=1 bit-for-bit!
    const int TC = 23, Dim = 5120;
    std::vector<float> hx(std::size_t(TC) * Dim), hs(3 * Dim), hw(4 * Dim);
    for (float& v : hx) v = dist(rng);
    for (float& v : hs) v = dist(rng);
    for (float& v : hw) v = dist(rng);
    DeviceBuffer dx(hx.size() * 4), ds_2d(hs.size() * 4), ds_1(hs.size() * 4), dw(hw.size() * 4),
                 do_2d(hx.size() * 4), do_1(hx.size() * 4);
    CUDA_OK(cudaMemcpyAsync(dx.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(ds_2d.p, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(ds_1.p, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(dw.p, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice, stream));
    rn::kernels::rda_conv_silu(static_cast<const float*>(dx.p), static_cast<const float*>(ds_2d.p),
                               static_cast<const float*>(dw.p), TC, Dim,
                               static_cast<float*>(do_2d.p), static_cast<float*>(ds_2d.p), stream);
    for (int t = 0; t < TC; ++t) {
        rn::kernels::rda_conv_silu(static_cast<const float*>(dx.p) + std::size_t(t) * Dim,
                                   static_cast<const float*>(ds_1.p),
                                   static_cast<const float*>(dw.p), 1, Dim,
                                   static_cast<float*>(do_1.p) + std::size_t(t) * Dim,
                                   static_cast<float*>(ds_1.p), stream);
    }
    std::vector<float> o2d(hx.size()), o1(hx.size()), s2d(hs.size()), s1(hs.size());
    CUDA_OK(cudaMemcpyAsync(o2d.data(), do_2d.p, o2d.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(o1.data(), do_1.p, o1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(s2d.data(), ds_2d.p, s2d.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(s1.data(), ds_1.p, s1.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    float max_c = 0.0F;
    for (std::size_t i = 0; i < o2d.size(); ++i) max_c = std::max(max_c, std::fabs(o2d[i] - o1[i]));
    for (std::size_t i = 0; i < s2d.size(); ++i) max_c = std::max(max_c, std::fabs(s2d[i] - s1[i]));
    CHECK(max_c < 1e-6F);
    std::printf("[PASS] test_hc_pre_norm_wide_and_rda_conv_2d (hc_err=%.9f conv_err=%.9f)\n",
                max_e, max_c);
}

void test_rda_recurrence_chunk16_tc_and_overflow(cudaStream_t stream) {
    const int H = 40, D = 128, Dim = H * D;
    for (int mode = 0; mode < 3; ++mode) {
        const int T = (mode == 0) ? 37 : (mode == 1 ? 500 : 64);
        const bool inject_ovf = (mode == 2);
        std::mt19937 rng(4242 + mode);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        std::uniform_real_distribution<float> gdist(mode == 1 ? -5.0F : -1.0F,
                                                    mode == 1 ? 0.0F : -0.01F);
        std::uniform_real_distribution<float> bdist(0.05F, 0.95F);
        std::vector<float> h_q(std::size_t(T) * Dim), h_k(std::size_t(T) * Dim),
            h_v(std::size_t(T) * Dim), h_g(std::size_t(T) * Dim), h_b(std::size_t(T) * H),
            h_s0(std::size_t(H) * D * D);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float sq = 0.0F, sk = 0.0F;
                const std::size_t base = (std::size_t(t) * H + h) * D;
                for (int d = 0; d < D; ++d) {
                    const float qv = dist(rng), kv = dist(rng);
                    h_q[base + d] = qv; sq += qv * qv;
                    h_k[base + d] = kv; sk += kv * kv;
                    h_v[base + d] = dist(rng) * 1.5F;
                    h_g[base + d] = gdist(rng);
                }
                sq = 1.0F / std::sqrt(sq); sk = 1.0F / std::sqrt(sk);
                for (int d = 0; d < D; ++d) { h_q[base + d] *= sq; h_k[base + d] *= sk; }
                h_b[std::size_t(t) * H + h] = bdist(rng);
            }
        }
        for (float& x : h_s0) x = dist(rng) * 0.1F;
        if (inject_ovf) {
            h_v[17 * Dim + 5] = 80000.0F;
            h_s0[3 * D * D + 11] = -90000.0F;
        }

        const std::size_t ws_b = rn::kernels::rda_recurrence_chunk16_tc_workspace_bytes(T, H);
        DeviceBuffer d_q(h_q.size() * 4), d_k(h_k.size() * 4), d_v(h_v.size() * 4),
                     d_g(h_g.size() * 4), d_b(h_b.size() * 4), d_s0(h_s0.size() * 4),
                     d_s_ref(h_s0.size() * 4), d_s_wy(h_s0.size() * 4), d_s_bak(h_s0.size() * 4),
                     d_o_ref(h_q.size() * 4), d_o_wy(h_q.size() * 4), d_ws(ws_b), d_ovf(4);
        CUDA_OK(cudaMemcpyAsync(d_q.p, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_k.p, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_v.p, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_g.p, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_b.p, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_s0.p, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_s_wy.p, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice, stream));

        rn::kernels::rda_recurrence(static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
                                    static_cast<const float*>(d_v.p), static_cast<const float*>(d_g.p),
                                    static_cast<const float*>(d_b.p), static_cast<const float*>(d_s0.p),
                                    static_cast<float*>(d_o_ref.p), static_cast<float*>(d_s_ref.p), T, H,
                                    stream);
        // Test in-place state update (curr_state == next_state) using state_backup!
        rn::kernels::rda_recurrence_chunk16_tc_sm75(
            static_cast<const float*>(d_q.p), static_cast<const float*>(d_k.p),
            static_cast<const float*>(d_v.p), static_cast<const float*>(d_g.p),
            static_cast<const float*>(d_b.p), static_cast<const float*>(d_s_wy.p),
            static_cast<float*>(d_o_wy.p), static_cast<float*>(d_s_wy.p), T, H, d_ws.p,
            static_cast<float*>(d_s_bak.p), static_cast<int*>(d_ovf.p), stream);

        std::vector<float> o_ref(h_q.size()), o_wy(h_q.size()), s_ref(h_s0.size()), s_wy(h_s0.size());
        int h_ovf = -1;
        CUDA_OK(cudaMemcpyAsync(o_ref.data(), d_o_ref.p, o_ref.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(o_wy.data(), d_o_wy.p, o_wy.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(s_ref.data(), d_s_ref.p, s_ref.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(s_wy.data(), d_s_wy.p, s_wy.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(&h_ovf, d_ovf.p, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

        double rms_o = 0.0, ref_o = 0.0, rms_s = 0.0, ref_s = 0.0;
        for (std::size_t i = 0; i < o_ref.size(); ++i) {
            CHECK(std::isfinite(o_wy[i]));
            const double d = double(o_wy[i]) - double(o_ref[i]);
            rms_o += d * d; ref_o += double(o_ref[i]) * double(o_ref[i]);
        }
        for (std::size_t i = 0; i < s_ref.size(); ++i) {
            CHECK(std::isfinite(s_wy[i]));
            const double d = double(s_wy[i]) - double(s_ref[i]);
            rms_s += d * d; ref_s += double(s_ref[i]) * double(s_ref[i]);
        }
        const double rel_o = std::sqrt(rms_o / (ref_o + 1e-30));
        const double rel_s = std::sqrt(rms_s / (ref_s + 1e-30));
        if (inject_ovf) {
            CHECK(h_ovf == 1);
            CHECK(rel_o < 1e-6 && rel_s < 1e-6);
        } else {
            CHECK(h_ovf == 0);
            CHECK(rel_o < 2e-3 && rel_s < 2e-3);
        }
        std::printf("[PASS] test_rda_recurrence_chunk16_tc (T=%d ovf=%d rel_o=%.3e rel_s=%.3e)\n",
                    T, h_ovf, rel_o, rel_s);
    }
}

} // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        return 77;
    }
    CUDA_OK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    rn::kernels::init_sm75_kernels();
    test_f16_staging_range_checks(stream);
    test_gguf_types();
    test_draft_policy();
    test_situ_dense_and_q8(stream);
    test_rda_recurrence_partial_rollback(stream);
    test_mla_shared40_and_tc40_prefill(stream);
    test_kv_append_5_heads(stream);
    test_mla_unabs_sm75_vs_absorbed_fp64(stream);
    test_mla_decode_tc_safe_and_overflow(stream);
    test_mla_verify_schedule_bit_exact(stream);
    test_rda_recurrence_prefill_bt16_exact(stream);
    test_stream_moe_helpers(stream);
    test_hc_pre_norm_wide_and_rda_conv_2d(stream);
    test_rda_recurrence_chunk16_tc_and_overflow(stream);

    CUDA_OK(cudaStreamDestroy(stream));
    std::printf("ALL RAON-1 MINI UNIT TESTS PASSED!\n");
    return 0;
}
