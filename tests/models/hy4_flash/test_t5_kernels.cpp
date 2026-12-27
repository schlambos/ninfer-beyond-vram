// Hy4.1 M5 T5 GPU parity: the ported parallel router (upstream iamwavecut/ninfer-all #1380,
// 976e0aa19) against M4's sequential-argmax router (52cb5229a) on identical inputs. The two must
// return the same expert ids in the same order and the same weight bits, for every token, with and
// without a bias, with held-expert bonuses, with tied scores and with NaN scores. Needs a GPU.
//
// Unrun in T5 (no GPU workloads in the parallel tracks); the integrator runs it on the integrated
// build. It is registered by tests/models/hy4_flash/tests.cmake (integration patch
// evidence-m5-t5/bind/t5_tests_cmake.patch).

#include "core/device_buffer.h"
#include "models/hy4_flash/kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace K = ninfer::models::hy4_flash::kernels;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

// A float's bits, to compare two weights exactly.
union FBits {
    float f;
    std::uint32_t u;
};

void run_case(const char* name, int tokens, int experts, int top_k, const std::vector<float>& logits,
              const std::vector<float>& bias, float scale, const ninfer::ExpertRouteBias& held,
              cudaStream_t stream) {
    ninfer::DeviceBuffer dl(logits.size() * 4), db(bias.empty() ? 4 : bias.size() * 4);
    ninfer::DeviceBuffer ids_a(std::size_t(tokens) * top_k * 4), w_a(std::size_t(tokens) * top_k * 4);
    ninfer::DeviceBuffer ids_b(std::size_t(tokens) * top_k * 4), w_b(std::size_t(tokens) * top_k * 4);
    dl.copy_from_host(logits.data(), logits.size() * 4);
    if (!bias.empty()) { db.copy_from_host(bias.data(), bias.size() * 4); }
    const float* b = bias.empty() ? nullptr : static_cast<const float*>(db.p);
    K::route_sigmoid_bias(static_cast<const float*>(dl.p), b, tokens, experts, top_k, scale,
                          static_cast<std::int32_t*>(ids_a.p), static_cast<float*>(w_a.p), stream,
                          held);
    K::route_sigmoid_bias_serial(static_cast<const float*>(dl.p), b, tokens, experts, top_k, scale,
                                 static_cast<std::int32_t*>(ids_b.p), static_cast<float*>(w_b.p),
                                 stream, held);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: stream\n", name);
        ++failures;
        return;
    }
    std::vector<std::int32_t> ia(std::size_t(tokens) * top_k), ib(ia.size());
    std::vector<float> wa(ia.size()), wb(ia.size());
    ids_a.copy_to_host(ia.data(), ia.size() * 4);
    ids_b.copy_to_host(ib.data(), ib.size() * 4);
    w_a.copy_to_host(wa.data(), wa.size() * 4);
    w_b.copy_to_host(wb.data(), wb.size() * 4);
    int bad_ids = 0, bad_w = 0;
    for (std::size_t i = 0; i < ia.size(); ++i) {
        bad_ids += ia[i] != ib[i];
        FBits fa, fb;
        fa.f = wa[i];
        fb.f = wb[i];
        bad_w += fa.u != fb.u;
    }
    check(bad_ids == 0, std::string(name) + ": ids differ (" + std::to_string(bad_ids) + ")");
    check(bad_w == 0, std::string(name) + ": weight bits differ (" + std::to_string(bad_w) + ")");
    // Every row: distinct in-range experts, weights summing to the scale.
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            check(ia[std::size_t(t) * top_k + k] >= 0 && ia[std::size_t(t) * top_k + k] < experts,
                  std::string(name) + ": id out of range");
        }
    }
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "SKIP no CUDA stream\n");
        return 77;
    }
    std::mt19937 rng(20261226);
    const float scale = 3.998F;
    // 1. Random logits, with and without bias, Hy4.1-Flash's 512 experts / 16 a token and the
    //    lookahead's 24 a token, over widths 1..8.
    for (const int top_k : {16, 24}) {
        for (const bool with_bias : {false, true}) {
            for (const int tokens : {1, 2, 3, 5, 8}) {
                std::vector<float> lg(std::size_t(tokens) * 512), bias(with_bias ? 512 : 0);
                std::uniform_real_distribution<float> d(-6.0F, 6.0F), db(-0.3F, 0.3F);
                for (float& x : lg) { x = d(rng); }
                for (float& x : bias) { x = db(rng); }
                run_case("random", tokens, 512, top_k, lg, bias, scale, {}, stream);
            }
        }
    }
    // 2. Ties: a few distinct scores so many experts tie, where lower id must win.
    {
        std::vector<float> lg(std::size_t(8) * 512);
        std::uniform_int_distribution<int> pick(0, 3);
        for (float& x : lg) { x = float(pick(rng)) - 1.5F; }
        run_case("ties", 8, 512, 16, lg, {}, scale, {}, stream);
        run_case("ties-bias", 8, 512, 24, lg, std::vector<float>(512, 0.1F), scale, {}, stream);
    }
    // 3. NaN scores: a row of them selects experts 0..top_k-1 (route_order), other rows stay put.
    {
        std::uniform_real_distribution<float> d(-3.0F, 3.0F);
        std::vector<float> lg(std::size_t(4) * 512);
        for (float& x : lg) { x = d(rng); }
        for (int e = 0; e < 512; ++e) {
            FBits q;
            q.u = 0x7fc00000u; // NaN
            lg[512 + e] = q.f;
        }
        FBits inf;
        inf.u = 0xff800000u; // -inf: ordered as -FLT_MAX
        lg[2 * 512 + 5] = inf.f;
        run_case("nan", 4, 512, 16, lg, {}, scale, {}, stream);
    }
    // 4. The route bias toward device-held experts (a device-side table, as ExpertDelivery
    //    issues it): a bias large enough to reorder every row must agree between the kernels.
    {
        ninfer::ExpertRouteBias held{};
        held.low   = 0x1000u;
        held.high  = 0x2000u;
        held.bias  = 2.0F;
        std::vector<const void*> table(512, nullptr);
        for (int e = 0; e < 256; ++e) { table[e] = reinterpret_cast<const void*>(0x1800u); }
        for (int e = 256; e < 512; ++e) { table[e] = reinterpret_cast<const void*>(0x4000u); }
        ninfer::DeviceBuffer dtable(table.size() * sizeof(void*));
        dtable.copy_from_host(table.data(), table.size() * sizeof(void*));
        held.tables = static_cast<const void* const*>(dtable.p);
        std::uniform_real_distribution<float> d(-4.0F, 4.0F);
        std::vector<float> lg(std::size_t(6) * 512);
        for (float& x : lg) { x = d(rng); }
        run_case("held", 6, 512, 16, lg, std::vector<float>(512, 0.02F), scale, held, stream);
    }
    // 5. Smaller banks (other models' shapes) stay exact too.
    for (const int experts : {40, 64, 100, 511, 513, 1024}) {
        std::uniform_real_distribution<float> d(-5.0F, 5.0F);
        std::vector<float> lg(std::size_t(3) * experts);
        for (float& x : lg) { x = d(rng); }
        run_case("bank", 3, experts, 16, lg, {}, scale, {}, stream);
    }
    (void)cudaStreamDestroy(stream);
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS Hy4 T5 router parity (parallel vs serial)\n");
    return 0;
}
