// WP3 microbench: dense GGUF vector products on sm_75 (Q6_K / Q8_0, 1..8 columns).
// Standalone: includes the worktree's ggml_bridge_vec.cuh and stubs the three symbols the header takes
// from the rest of the library, so nothing is linked. Times launches replayed back to back inside a CUDA
// graph over a pool of distinct weight matrices (the engine's access pattern: every product reads cold
// weights), and checks every variant bit for bit against the baseline kernel.
#include "ggml_bridge_vec.cuh"
#include "gguf_pool.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace ninfer {
void raise_dynamic_shared_memory(const void*, int) {}
} // namespace ninfer
namespace ninfer::ops {
std::string_view device_route_schedule(std::string_view, std::int32_t) { return {}; }
} // namespace ninfer::ops
namespace ninfer::ops::gguf::detail {
const DeviceFacts& device_facts() {
    static const DeviceFacts f = [] {
        DeviceFacts d;
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, 0);
        d.cc                     = 100 * p.major + 10 * p.minor;
        d.sm_count               = p.multiProcessorCount;
        d.shared_per_block_optin = p.sharedMemPerBlockOptin;
        return d;
    }();
    return f;
}
} // namespace ninfer::ops::gguf::detail

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA err %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)

using namespace ninfer::ops::gguf;
using namespace ninfer::ops::gguf::detail;

struct Shape { const char* name; ggml_type type; int rows, k; };
static std::vector<std::string> candidates(const std::string& shape) {
    std::vector<std::string> c;
    auto blk = [&](const char* suffix, int lo = 0, int hi = 25) { for (int i = lo; i < hi; ++i) c.push_back("blk." + std::to_string(i) + "." + suffix); };
    if (shape == "q6_5120x2560") { for (int i = 0; i < 25; ++i) { c.push_back("blk." + std::to_string(i) + ".attn_q.weight"); c.push_back("blk." + std::to_string(i) + ".attn_k.weight"); c.push_back("blk." + std::to_string(i) + ".attn_v.weight"); c.push_back("blk." + std::to_string(i) + ".ssm_g.weight"); c.push_back("blk." + std::to_string(i) + ".attn_gate.weight"); } }
    else if (shape == "q6_2560x5120") blk("attn_output.weight");
    else if (shape == "q6_576x2560") blk("attn_q_a.weight");
    else if (shape == "q6_1088x2560") { blk("ffn_gate_shexp.weight"); blk("ffn_up_shexp.weight"); }
    else if (shape == "q6_12032x2560") { c.push_back("blk.0.ffn_gate.weight"); c.push_back("blk.0.ffn_up.weight"); }
    else if (shape == "q6_2560x12032") c.push_back("blk.0.ffn_down.weight");
    else if (shape == "q6_head259840x2560" || shape == "q6_head248320x2048") { c.push_back("output.weight"); }
    else if (shape == "q8_8192x2560") { for (int i = 0; i < 5; ++i) { c.push_back("blk." + std::to_string(i) + ".ffn_gate.weight"); c.push_back("blk." + std::to_string(i) + ".ffn_up.weight"); } }
    else if (shape == "q8_2560x8192") blk("ffn_down.weight", 0, 5);
    else if (shape == "q8_2560x2560") { for (int i = 0; i < 5; ++i) { c.push_back("blk." + std::to_string(i) + ".attn_q.weight"); c.push_back("blk." + std::to_string(i) + ".attn_output.weight"); } }
    else if (shape == "q8_640x2560") { for (int i = 0; i < 5; ++i) { c.push_back("blk." + std::to_string(i) + ".attn_k.weight"); c.push_back("blk." + std::to_string(i) + ".attn_v.weight"); } }
    else if (shape == "q8_7680x576") blk("attn_q_b.weight");
    else if (shape == "q8_2560x1088") blk("ffn_down_shexp.weight");
    return c;
}

static std::vector<std::uint8_t> make_weights(ggml_type type, int rows, int k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int bb = type == GGML_TYPE_Q6_K ? 210 : 34, be = type == GGML_TYPE_Q6_K ? 256 : 32;
    const std::size_t row_bytes = std::size_t(k / be) * bb;
    std::vector<std::uint8_t> w(row_bytes * rows);
    for (auto& b : w) b = std::uint8_t(rng());
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < k / be; ++j) {
            std::uint8_t* b = w.data() + r * row_bytes + std::size_t(j) * bb;
            __half d = __float2half(0.002f + 0.0001f * float(rng() % 16));
            if (type == GGML_TYPE_Q6_K) {
                for (int i = 0; i < 16; ++i) reinterpret_cast<std::int8_t*>(b + 192)[i] = std::int8_t(int(rng() % 41) - 20);
                std::memcpy(b + 208, &d, 2);
            } else {
                std::memcpy(b, &d, 2);
            }
        }
    }
    return w;
}

struct Act { std::vector<std::int8_t> q; std::vector<half2> ds; };
static Act make_act(int k, int cols, std::uint32_t seed) {
    std::mt19937 rng(seed);
    Act a; a.q.resize(std::size_t(k) * cols); a.ds.resize(std::size_t(k / 32) * cols);
    for (auto& v : a.q) v = std::int8_t(int(rng() % 255) - 127);
    for (auto& v : a.ds) v = __floats2half2_rn(0.01f + 0.001f * float(rng() % 8), float(int(rng() % 200) - 100));
    return a;
}

using Fn = std::function<void(const VecArgs&, cudaStream_t)>;
struct Variant { std::string name; Fn fn; };

// Direct launch with an explicit block count (the library's launch<> sizes it from occupancy).
template <ggml_type type, int T, int KS, int Rows, class D, int Warps, bool Coop = false>
static Fn direct(int grid_per_sm_x10) {
    return [=](const VecArgs& a, cudaStream_t s) {
        const int per_block = Warps * Rows;
        const int groups = (a.rows + per_block - 1) / per_block;
        int blocks = grid_per_sm_x10 < 0 ? std::min(groups, -grid_per_sm_x10) : grid_per_sm_x10 > 0 ? std::min(groups, grid_per_sm_x10 * device_facts().sm_count / 10) : groups;
        VecArgs v = a;
        vec::kernel<type, T, false, KS, Coop, Rows, D, false, Warps, false><<<blocks, Warps * 32, 0, s>>>(v);
    };
}

template <ggml_type type, int T, int KS, int Rows, int Warps>
static Fn staged(int grid_per_sm_x10) {
    return [=](const VecArgs& a, cudaStream_t s) {
        const int per_block = Warps * Rows;
        const int groups = (a.rows + per_block - 1) / per_block;
        int blocks = grid_per_sm_x10 < 0 ? std::min(groups, -grid_per_sm_x10) : grid_per_sm_x10 > 0 ? std::min(groups, grid_per_sm_x10 * device_facts().sm_count / 10) : groups;
        VecArgs v = a;
        vec::staged_kernel<type, T, KS, Rows, Warps><<<blocks, Warps * 32, 0, s>>>(v);
    };
}

// plain streaming read of the weight (the floor: no decode, no activation), 16-byte loads, one float out per block
__global__ void floor_rd(const uint4* __restrict__ p, std::size_t n16, float* out) {
    std::size_t per = (n16 + gridDim.x - 1) / gridDim.x, b = blockIdx.x * per, e = b + per; if (e > n16) e = n16;
    unsigned acc = 0;
    for (std::size_t i = b + threadIdx.x; i < e; i += blockDim.x) { uint4 v = p[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
    __shared__ unsigned sm[128]; sm[threadIdx.x] = acc; __syncthreads();
    if (threadIdx.x == 0) { unsigned t = 0; for (int i = 0; i < blockDim.x; i++) t += sm[i]; out[blockIdx.x] = float(t); }
}
static Fn floor_variant() {
    return [](const VecArgs& a, cudaStream_t s) {
        const std::size_t bytes = std::size_t(a.row_bytes) * a.rows;
        floor_rd<<<7 * device_facts().sm_count, 128, 0, s>>>(reinterpret_cast<const uint4*>(a.weight), bytes / 16, a.out.f32);
    };
}

// the library's own launch (baseline)
template <ggml_type type, int T, int KS, int Rows, class D, int Warps, bool Coop = false>
static Fn library() {
    return [](const VecArgs& a, cudaStream_t s) { vec::launch<type, T, false, KS, Coop, Rows, D, false, Warps, false>(a, s); };
}

#ifndef VARIANTS_INC
#define VARIANTS_INC "variants_default.inc"
#endif
#include VARIANTS_INC


// ---- grouped q/k/v/g: 4 products of one activation, as 4 launches or one staged jobs launch -------------
template <int T, int Rows, int Warps>
static void run_jobs_case(GgufFile& gg, cudaStream_t st, int layers) {
    const int rows = 5120, k = 2560;
    const std::int64_t rb = std::int64_t(k / 256) * 210;
    const std::size_t wbytes = std::size_t(rb) * rows;
    std::vector<std::uint8_t*> w;
    const char* names[4] = {"attn_q", "attn_k", "attn_v", "ssm_g"};
    for (int l = 0; l < 25 && (int)w.size() < 4 * layers; ++l) {
        for (int i = 0; i < 4; ++i) {
            std::vector<std::uint8_t> buf;
            if (!gg.read("blk." + std::to_string(l) + "." + names[i] + ".weight", buf, k, rows)) { continue; }
            std::uint8_t* d; CK(cudaMalloc(&d, wbytes)); CK(cudaMemcpy(d, buf.data(), wbytes, cudaMemcpyHostToDevice)); w.push_back(d);
        }
    }
    const int nlay = (int)w.size() / 4;
    Act act = make_act(k, T, 99);
    std::int8_t* dq; half2* dds; CK(cudaMalloc(&dq, act.q.size())); CK(cudaMalloc(&dds, act.ds.size() * 4));
    CK(cudaMemcpy(dq, act.q.data(), act.q.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dds, act.ds.data(), act.ds.size() * 4, cudaMemcpyHostToDevice));
    float* out[4]; for (int i = 0; i < 4; ++i) CK(cudaMalloc(&out[i], std::size_t(rows) * T * 4));
    auto args_of = [&](int layer, int i) {
        VecArgs a{}; a.weight = w[layer * 4 + i]; a.row_bytes = rb; a.rows = rows; a.k = k; a.qs = dq; a.ds = dds;
        a.out.f32 = out[i]; a.out.column_stride = rows; a.out.epilogue = Epilogue::Store; return a; };
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time_graph = [&](const char* name, auto&& body) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < nlay; ++l) body(l);
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        double best = 1e30;
        for (int rd = 0; rd < 5; ++rd) {
            cudaEventRecord(e0, st); for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(ge, st)); cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1));
            float ms; cudaEventElapsedTime(&ms, e0, e1); best = std::min(best, double(ms) * 1e3 / 100 / nlay);
        }
        printf("jobs T=%d %-40s %8.2f us per layer (4 matrices)  %6.1f GB/s\n", T, name, best, 4.0 * wbytes / best / 1e3);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    };
    time_graph("4 launches legacy r2w4", [&](int l) { for (int i = 0; i < 4; ++i) { VecArgs a = args_of(l, i); vec::launch<GGML_TYPE_Q6_K, T, false, 0, false, 2, vec::Decoder<GGML_TYPE_Q6_K>, false, 4, false>(a, st); } });
    time_graph("4 launches staged", [&](int l) { for (int i = 0; i < 4; ++i) { VecArgs a = args_of(l, i);
        vec::staged_kernel<GGML_TYPE_Q6_K, T, 2560, Rows, Warps><<<(rows + Rows * Warps - 1) / (Rows * Warps), Warps * 32, 0, st>>>(a); } });
    time_graph("1 launch staged jobs", [&](int l) {
        VecJobs j{}; j.count = 4; j.first[0] = 0;
        for (int i = 0; i < 4; ++i) { j.job[i] = args_of(l, i); j.first[i + 1] = j.first[i] + (rows + Rows * Warps - 1) / (Rows * Warps); }
        vec::staged_jobs_kernel<GGML_TYPE_Q6_K, T, 2560, Rows, Warps><<<j.first[4], Warps * 32, 0, st>>>(j); });
    time_graph("2+2 launches staged jobs", [&](int l) {
        for (int h = 0; h < 2; ++h) { VecJobs j{}; j.count = 2; j.first[0] = 0;
            for (int i = 0; i < 2; ++i) { j.job[i] = args_of(l, 2 * h + i); j.first[i + 1] = j.first[i] + (rows + Rows * Warps - 1) / (Rows * Warps); }
            vec::staged_jobs_kernel<GGML_TYPE_Q6_K, T, 2560, Rows, Warps><<<j.first[2], Warps * 32, 0, st>>>(j); } });
    time_graph("FLOOR: 4 plain stream reads", [&](int l) { for (int i = 0; i < 4; ++i) { VecArgs a = args_of(l, i); floor_variant()(a, st); } });
    time_graph("FLOOR: 1 plain read of 4 (fused)", [&](int l) {
        // 4 separate buffers: emulate one kernel by one launch over the first and 3 more is not possible; skip
        VecArgs a = args_of(l, 0); floor_variant()(a, st); });
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "jobs") {
        GgufFile gg; if (!gg.open(getenv("RAON_GGUF"))) return 1; cudaStream_t st; CK(cudaStreamCreate(&st));
        run_jobs_case<1, 2, 1>(gg, st, 6); run_jobs_case<2, 2, 1>(gg, st, 6); run_jobs_case<4, 2, 1>(gg, st, 6); run_jobs_case<4, 4, 4>(gg, st, 6);
        return 0;
    }
    const char* only_shape = argc > 1 ? argv[1] : nullptr;
    const int only_T = argc > 2 ? atoi(argv[2]) : 0;
    const char* only_var = argc > 3 ? argv[3] : nullptr;
    const int reps = 200;
    const bool bf16 = getenv("GGUF_OUT_BF16") != nullptr;
    const int element = bf16 ? 2 : 4;
    cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, 0));
    printf("device %s sm_%d%d SMs %d\n", p.name, p.major, p.minor, p.multiProcessorCount);
    std::vector<Shape> shapes = {
        {"q6_5120x2560", GGML_TYPE_Q6_K, 5120, 2560},
        {"q6_2560x5120", GGML_TYPE_Q6_K, 2560, 5120},
        {"q6_576x2560", GGML_TYPE_Q6_K, 576, 2560},
        {"q6_1088x2560", GGML_TYPE_Q6_K, 1088, 2560},
        {"q6_12032x2560", GGML_TYPE_Q6_K, 12032, 2560},
        {"q6_2560x12032", GGML_TYPE_Q6_K, 2560, 12032},
        {"q6_head259840x2560", GGML_TYPE_Q6_K, 259840, 2560},
        {"q6_head248320x2048", GGML_TYPE_Q6_K, 248320, 2048},
        {"q8_7680x576", GGML_TYPE_Q8_0, 7680, 576},
        {"q8_8192x2560", GGML_TYPE_Q8_0, 8192, 2560},
        {"q8_2560x8192", GGML_TYPE_Q8_0, 2560, 8192},
        {"q8_2560x2560", GGML_TYPE_Q8_0, 2560, 2560},
        {"q8_640x2560", GGML_TYPE_Q8_0, 640, 2560},
        {"q8_2560x1088", GGML_TYPE_Q8_0, 2560, 1088},
    };
    GgufFile gg, gg2;
    if (const char* gp = getenv("RAON_GGUF")) { if (!gg.open(gp)) { printf("cannot read %s\n", gp); return 1; } }
    if (const char* gp = getenv("RAON_GGUF2")) { if (!gg2.open(gp)) { printf("cannot read %s\n", gp); return 1; } }
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (const Shape& sh : shapes) {
        if (only_shape && std::string(sh.name).find(only_shape) == std::string::npos) continue;
        const int be = sh.type == GGML_TYPE_Q6_K ? 256 : 32, bb = sh.type == GGML_TYPE_Q6_K ? 210 : 34;
        const std::int64_t row_bytes = std::int64_t(sh.k / be) * bb;
        const std::size_t wbytes = std::size_t(row_bytes) * sh.rows;
        // pool of distinct matrices so no launch hits L2 from the previous one (L2 is 3 MiB; the pool is a few of them)
        const int pool = wbytes > (64u << 20) ? 1 : std::max(2, int((96u << 20) / wbytes));
        std::vector<std::uint8_t*> dw;
        int real = 0;
        for (GgufFile* src : {&gg, &gg2}) {
            if (!src->f) continue;
            for (const auto& nm : candidates(sh.name)) {
                if ((int)dw.size() >= pool) break;
                std::vector<std::uint8_t> buf;
                if (!src->read(nm, buf, sh.k, sh.rows) || buf.size() != wbytes) continue;
                std::uint8_t* d; CK(cudaMalloc(&d, wbytes)); CK(cudaMemcpy(d, buf.data(), wbytes, cudaMemcpyHostToDevice)); dw.push_back(d); ++real;
            }
        }
        if (dw.empty()) {
            auto host = make_weights(sh.type, sh.rows, sh.k, 1234);
            for (int i = 0; i < pool; ++i) { std::uint8_t* d; CK(cudaMalloc(&d, wbytes)); CK(cudaMemcpy(d, host.data(), wbytes, cudaMemcpyHostToDevice)); dw.push_back(d); }
        }
        const int npool = (int)dw.size();
        printf("-- %s: weights %s, pool %d x %.1f MiB, output %s\n", sh.name,
               real ? "REAL (gguf)" : "random", npool, wbytes / 1048576.0, bf16 ? "BF16" : "FP32");
        for (int T = 1; T <= 8; ++T) {
            if (only_T && T != only_T) continue;
            Act act = make_act(sh.k, T, 99);
            std::int8_t* dq; half2* dds; void *dout, *dref;
            CK(cudaMalloc(&dq, act.q.size())); CK(cudaMalloc(&dds, act.ds.size() * 4));
            CK(cudaMemcpy(dq, act.q.data(), act.q.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dds, act.ds.data(), act.ds.size() * 4, cudaMemcpyHostToDevice));
            const std::size_t on = std::size_t(sh.rows) * T;
            CK(cudaMalloc(&dout, on * element)); CK(cudaMalloc(&dref, on * element));
            auto vars = variants_for(sh.type, T, sh.rows, sh.k);
            bool have_ref = false; double base_us = 0;
            for (std::size_t vi = 0; vi < vars.size(); ++vi) {
                if (bf16 && vars[vi].name.find("FLOOR") != std::string::npos) continue;
                if (only_var && vars[vi].name.find(only_var) == std::string::npos && vi != 0) continue;
                auto make_args = [&](int w, void* out) {
                    VecArgs a{};
                    a.weight = dw[w % npool]; a.row_bytes = row_bytes; a.rows = sh.rows; a.k = sh.k;
                    a.qs = dq; a.ds = dds;
                    a.out.bf16 = bf16 ? static_cast<__nv_bfloat16*>(out) : nullptr;
                    a.out.f32 = bf16 ? nullptr : static_cast<float*>(out);
                    a.out.column_stride = sh.rows; a.out.epilogue = Epilogue::Store;
                    return a;
                };
                // correctness: run once into dout, compare against the first variant's output
                CK(cudaMemset(dout, 0xFF, on * element));
                vars[vi].fn(make_args(0, dout), st); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                if (!have_ref) { CK(cudaMemcpy(dref, dout, on * element, cudaMemcpyDeviceToDevice)); have_ref = true; }
                std::vector<std::uint8_t> a(on * element), b(on * element);
                CK(cudaMemcpy(a.data(), dout, on * element, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), dref, on * element, cudaMemcpyDeviceToHost));
                const bool same = std::memcmp(a.data(), b.data(), on * element) == 0;
                // timing: graph of `n` launches over the pool
                const int n = std::max(4, std::min(16, int((256u << 20) / std::max<std::size_t>(wbytes, 1))));
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int i = 0; i < n; ++i) vars[vi].fn(make_args(i, dout), st);
                CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
                for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                const int r = wbytes > (64u << 20) ? 20 : reps;
                // warm the clocks (a cold card starts at idle clocks and ramps during the first launches), then best of 3
                cudaEventRecord(e0, st);
                for (int i = 0; i < r; ++i) CK(cudaGraphLaunch(ge, st));
                cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1));
                double us = 1e30;
                for (int rd = 0; rd < 3; ++rd) {
                    cudaEventRecord(e0, st);
                    for (int i = 0; i < r; ++i) CK(cudaGraphLaunch(ge, st));
                    cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1));
                    float ms; cudaEventElapsedTime(&ms, e0, e1);
                    us = std::min(us, double(ms) * 1e3 / r / n);
                }
                if (vi == 0) base_us = us;
                printf("%-20s T=%d %-34s %8.2f us  %6.1f GB/s  %+5.1f%%  %s\n", sh.name, T, vars[vi].name.c_str(), us,
                       double(wbytes) / us / 1e3, 100.0 * (base_us / us - 1.0), same ? "bit-exact" : "** MISMATCH **");
                cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            }
            cudaFree(dq); cudaFree(dds); cudaFree(dout); cudaFree(dref);
        }
        for (auto* d : dw) cudaFree(d);
    }
    return 0;
}
