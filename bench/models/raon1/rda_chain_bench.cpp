// WP3 microbench: one RDA layer's GPU chain (products, convolutions, bf16 side chain, prep, recurrence,
// norm-gate, output product) as a CUDA graph of 18 layers over cold weights, the way the engine replays it,
// in the variants the engine switches between: separate/grouped products, one or three convolutions, the
// side chain serial or on a GraphBranch, the recurrence kernel. Real Raon-1 Q6_K weights when RAON_GGUF is set.
// Build/run: see impl/wp3.md (links tests' libs like ninfer_raon1_test plus the worktree's kernels.cu.o and
// ggml_vec_q6_k.cu.o).
#include "core/device_buffer.h"
#include "core/graph_branch.h"
#include "models/raon1/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "gguf_pool.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
namespace rn = ninfer::models::raon1;
namespace gguf = ninfer::ops::gguf;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA err %s line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1);} } while (0)

static const int H = 2560, D = 5120, NH = 40, HD = 128, RANK = 128, LAYERS = 18, SETS = 6;
static std::mt19937 rng(99);

struct LayerW {
    DeviceBuffer q, k, v, g, out;       // Q6_K
    DeviceBuffer fa, fb, beta, rda;     // BF16
    DeviceBuffer conv[3], dt_bias, ssm_a, o_norm;
};

static DeviceBuffer upload(const std::vector<std::uint8_t>& b) { DeviceBuffer d(b.size()); CK(cudaMemcpy(d.p, b.data(), b.size(), cudaMemcpyHostToDevice)); return d; }
static DeviceBuffer rand_bytes(std::size_t n) { std::vector<std::uint8_t> b(n); for (auto& x : b) x = std::uint8_t(rng()); return upload(b); }
static DeviceBuffer rand_f32(std::size_t n, float lo, float hi) { std::uniform_real_distribution<float> d(lo, hi); std::vector<float> v(n); for (auto& x : v) x = d(rng); DeviceBuffer b(n * 4); CK(cudaMemcpy(b.p, v.data(), n * 4, cudaMemcpyHostToDevice)); return b; }
static DeviceBuffer rand_bf16(std::size_t n, float s) { std::uniform_real_distribution<float> d(-s, s); std::vector<__nv_bfloat16> v(n); for (auto& x : v) x = __float2bfloat16(d(rng)); DeviceBuffer b(n * 2); CK(cudaMemcpy(b.p, v.data(), n * 2, cudaMemcpyHostToDevice)); return b; }
static DeviceBuffer q6k(GgufFile* gg, const std::string& name, int rows, int k) {
    std::vector<std::uint8_t> b;
    if (gg && gg->f && gg->read(name, b, k, rows)) { return upload(b); }
    const std::size_t n = std::size_t(rows) * (k / 256) * 210;
    b.resize(n); for (auto& x : b) x = std::uint8_t(rng());
    for (std::size_t o = 0; o + 210 <= n; o += 210) { const std::uint16_t d = std::uint16_t(0x1000 + rng() % 0x300); std::memcpy(b.data() + o + 208, &d, 2); }
    return upload(b);
}

struct Opt { bool grouped, conv3, branch, smem_kda; };

int main(int argc, char** argv) {
    int T = argc > 1 ? std::atoi(argv[1]) : 1;
    GgufFile gg;
    if (const char* p = std::getenv("RAON_GGUF")) { if (!gg.open(p)) { std::printf("cannot open gguf\n"); return 1; } }
    cudaStream_t st; CK(cudaStreamCreate(&st));
    rn::kernels::init_sm75_kernels();
    // RDA layers of the model (blocks with attn_q): 0,1,2,4,5,6,8,... use the first SETS found
    std::vector<LayerW> W(SETS);
    int found = 0;
    for (int blk = 0; blk < 25 && found < SETS; ++blk) {
        const std::string b = "blk." + std::to_string(blk) + ".";
        if (gg.f && gg.t.find(b + "attn_q.weight") == gg.t.end()) continue;
        LayerW& w = W[found++];
        w.q = q6k(&gg, b + "attn_q.weight", D, H); w.k = q6k(&gg, b + "attn_k.weight", D, H);
        w.v = q6k(&gg, b + "attn_v.weight", D, H); w.g = q6k(&gg, b + "ssm_g.weight", D, H);
        w.out = q6k(&gg, b + "attn_output.weight", H, D);
        w.fa = rand_bf16(std::size_t(RANK) * H, 0.05F); w.fb = rand_bf16(std::size_t(D) * RANK, 0.05F);
        w.beta = rand_bf16(std::size_t(NH) * H, 0.05F); w.rda = rand_bf16(std::size_t(NH) * H, 0.05F);
        for (int i = 0; i < 3; ++i) w.conv[i] = rand_f32(4 * D, -0.5F, 0.5F);
        w.dt_bias = rand_f32(D, -1, 1); w.ssm_a = rand_f32(NH, -1, -0.1F); w.o_norm = rand_f32(HD, 0.5F, 1.5F);
    }
    for (; found < SETS; ++found) {  // no gguf: random
        LayerW& w = W[found];
        w.q = q6k(nullptr, "", D, H); w.k = q6k(nullptr, "", D, H); w.v = q6k(nullptr, "", D, H); w.g = q6k(nullptr, "", D, H); w.out = q6k(nullptr, "", H, D);
        w.fa = rand_bf16(std::size_t(RANK) * H, 0.05F); w.fb = rand_bf16(std::size_t(D) * RANK, 0.05F);
        w.beta = rand_bf16(std::size_t(NH) * H, 0.05F); w.rda = rand_bf16(std::size_t(NH) * H, 0.05F);
        for (int i = 0; i < 3; ++i) w.conv[i] = rand_f32(4 * D, -0.5F, 0.5F);
        w.dt_bias = rand_f32(D, -1, 1); w.ssm_a = rand_f32(NH, -1, -0.1F); w.o_norm = rand_f32(HD, 0.5F, 1.5F);
    }
    DeviceBuffer x = rand_bf16(std::size_t(T) * H, 2.0F);
    DeviceBuffer act(gguf::vector_activation_bytes(D > H ? D : H, T)), act2(gguf::vector_activation_bytes(D, T));
    DeviceBuffer raw[3] = {DeviceBuffer(std::size_t(T) * D * 4), DeviceBuffer(std::size_t(T) * D * 4), DeviceBuffer(std::size_t(T) * D * 4)};
    DeviceBuffer q(std::size_t(T) * D * 4), k(std::size_t(T) * D * 4), v(std::size_t(T) * D * 4), g2(std::size_t(T) * D * 4), fa(std::size_t(T) * RANK * 4), fa16(std::size_t(T) * RANK * 2),
        fb(std::size_t(T) * D * 4), beta_raw(std::size_t(T) * NH * 4), rda_raw(std::size_t(T) * NH * 4), gg_(std::size_t(T) * D * 4), beta(std::size_t(T) * NH * 4),
        out(std::size_t(T) * D * 4), gated(std::size_t(T) * D * 2), sub(std::size_t(T) * H * 4);
    DeviceBuffer s_in = rand_f32(std::size_t(NH) * HD * HD * LAYERS / 3, -0.05F, 0.05F), s_out(std::size_t(NH) * HD * HD * 4), conv_state = rand_f32(std::size_t(9) * D, -1, 1);
    const std::int64_t rb = std::int64_t(H / 256) * 210, rb_out = std::int64_t(D / 256) * 210;
    const auto F = [](DeviceBuffer& b) { return static_cast<float*>(b.p); };
    const auto CF = [](const DeviceBuffer& b) { return static_cast<const float*>(b.p); };
    const auto B16 = [](const DeviceBuffer& b) { return static_cast<const __nv_bfloat16*>(b.p); };

    const auto layer = [&](const LayerW& w, const Opt& o) {
        const CaptureDependencies entry = capture_dependencies(st);
        GraphBranch side;
        const auto side_chain = [&]() {
            rn::kernels::gemm_bf16_f32(RANK, T, H, B16(w.fa), B16(x), F(fa), nullptr, 0, st);
            rn::kernels::f32_to_bf16(CF(fa), static_cast<__nv_bfloat16*>(fa16.p), std::int64_t(T) * RANK, st);
            rn::kernels::gemm_bf16_f32(D, T, RANK, B16(w.fb), B16(fa16), F(fb), nullptr, 0, st);
            rn::kernels::gemm_bf16_f32(NH, T, H, B16(w.beta), B16(x), F(beta_raw), nullptr, 0, st);
            rn::kernels::gemm_bf16_f32(NH, T, H, B16(w.rda), B16(x), F(rda_raw), nullptr, 0, st);
        };
        gguf::quantize_vector_activation(B16(x), H, T, nullptr, act.p, st, false);
        if (o.branch) { side.fork(st, entry, side_chain); }
        const DeviceBuffer* mats[4] = {&w.q, &w.k, &w.v, &w.g};
        float* outs[4] = {F(raw[0]), F(raw[1]), F(raw[2]), F(g2)};
        if (o.grouped) {
            std::array<gguf::VectorJob, 4> jobs;
            for (int i = 0; i < 4; ++i) { jobs[i].weight = mats[i]->p; jobs[i].rows = D; jobs[i].activation = act.p; jobs[i].out = gguf::VectorOutput{.f32 = outs[i], .column_stride = D}; }
            gguf::vector_products(gguf::GgmlType::Q6_K, rb, H, jobs, T, st);
        } else if (o.conv3) {
            for (int i = 0; i < 4; ++i) { const gguf::VectorOutput vo{.f32 = outs[i], .column_stride = D}; gguf::vector_product(gguf::GgmlType::Q6_K, mats[i]->p, rb, D, H, act.p, T, vo, st); }
        }
        float* dsts[3] = {F(q), F(k), F(v)};
        if (o.conv3 || o.grouped) {
            rn::kernels::RdaConv3 c3{};
            for (int i = 0; i < 3; ++i) { c3.x_in[i] = outs[i]; c3.state_in[i] = CF(conv_state) + i * 3 * D; c3.conv_w[i] = CF(w.conv[i]); c3.x_out[i] = dsts[i]; c3.state_out[i] = F(conv_state) + i * 3 * D; }
            rn::kernels::rda_conv_silu3(c3, T, D, st);
        } else {
            for (int i = 0; i < 3; ++i) {
                const gguf::VectorOutput vo{.f32 = F(raw[0]), .column_stride = D};
                gguf::vector_product(gguf::GgmlType::Q6_K, mats[i]->p, rb, D, H, act.p, T, vo, st);
                rn::kernels::rda_conv_silu(CF(raw[0]), CF(conv_state) + i * 3 * D, CF(w.conv[i]), T, D, dsts[i], F(conv_state) + i * 3 * D, st);
            }
        }
        if (!o.branch) { side_chain(); }
        if (!(o.grouped)) {
            const gguf::VectorOutput vo{.f32 = F(g2), .column_stride = D};
            gguf::vector_product(gguf::GgmlType::Q6_K, w.g.p, rb, D, H, act.p, T, vo, st);
        }
        side.join(st);
        rn::kernels::rda_prep_gates_and_norm(F(q), F(k), F(v), CF(fb), CF(w.dt_bias), CF(w.ssm_a), CF(beta_raw), CF(rda_raw), T, NH, HD, 0.0F, F(gg_), F(beta), st);
        rn::kernels::set_rda_recurrence_smem_small(o.smem_kda ? 1 : 0);
        rn::kernels::rda_recurrence(CF(q), CF(k), CF(v), CF(gg_), CF(beta), CF(s_in), F(out), F(s_out), T, NH, st);
        rn::kernels::rda_norm_gate(CF(out), CF(w.o_norm), CF(g2), T, NH, HD, 1e-6F, static_cast<__nv_bfloat16*>(gated.p), st);
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(gated.p), D, T, nullptr, act2.p, st, false);
        const gguf::VectorOutput vo{.f32 = F(sub), .column_stride = H};
        gguf::vector_product(gguf::GgmlType::Q6_K, w.out.p, rb_out, H, D, act2.p, T, vo, st);
    };
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const auto run = [&](const char* name, const Opt& o) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < LAYERS; ++l) layer(W[l % SETS], o);
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        double best = 1e30;
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(e0, st); for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge, st)); cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1));
            float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, double(ms) * 1e3 / 20 / LAYERS);
        }
        std::printf("chain T=%d %-52s %8.1f us per RDA layer (%.2f ms per 18)\n", T, name, best, best * LAYERS / 1e3);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    };
    const char* sched = std::getenv("BENCH_Q6K");
    for (const char* s : {"legacy", "staged"}) {
        gguf::set_dense_q6k_schedule(s);
        std::string tag = std::string("q6k=") + s;
        run((tag + " serial (old chain)").c_str(), Opt{false, false, false, false});
        run((tag + " + conv3").c_str(), Opt{false, true, false, false});
        run((tag + " + grouped q/k/v/g + conv3").c_str(), Opt{true, true, false, false});
        run((tag + " + grouped + conv3 + side branch").c_str(), Opt{true, true, true, false});
        run((tag + " + grouped + conv3 + branch + smem KDA").c_str(), Opt{true, true, true, true});
        run((tag + " serial + branch only").c_str(), Opt{false, false, true, false});
    }
    (void)sched;
    return 0;
}
