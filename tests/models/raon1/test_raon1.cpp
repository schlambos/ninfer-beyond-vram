#include "core/device_buffer.h"
#include "core/qtype.h"
#include "models/inkling2/situ.h"
#include "models/raon1/config.h"
#include "models/raon1/kernels.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "runtime/contract/draft_policy.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

} // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        return 77;
    }
    CUDA_OK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    test_gguf_types();
    test_draft_policy();
    test_situ_dense_and_q8(stream);
    test_rda_recurrence_partial_rollback(stream);
    test_mla_shared40_and_tc40_prefill(stream);
    test_kv_append_5_heads(stream);

    CUDA_OK(cudaStreamDestroy(stream));
    std::printf("ALL RAON-1 MINI UNIT TESTS PASSED!\n");
    return 0;
}
