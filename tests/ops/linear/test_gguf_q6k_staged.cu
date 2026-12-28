// The scheduled dense Q6_K vector kernels (ggml_bridge_vec.cuh: staged_kernel, launch_q6k_dense) against
// the legacy kernel, bit for bit: every schedule (NINFER_Q6K_VEC), shape, static and runtime K, tail
// (rem) form, column count and epilogue, FP32 and BF16 outputs, with guards around the output. Weights
// and activations are random bytes under a sane scale, so every product is an ordinary finite sum.
#include "ops/linear/gguf/ggml_bridge_vec.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/common/device_route.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer::ops::gguf::detail;
namespace gguf = ninfer::ops::gguf;

void checked(cudaError_t error) {
    if (error != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(error)); }
}

constexpr ggml_type kType = GGML_TYPE_Q6_K;
constexpr int kBlockBytes = 210;

struct Problem {
    int rows = 0, k = 0, columns = 0;
    std::int64_t row_bytes = 0;
    std::uint8_t* weight = nullptr; // device, 16-byte aligned base
    std::uint8_t* base   = nullptr;
    std::int8_t* qs      = nullptr;
    half2* ds            = nullptr;
};

Problem make_problem(int rows, int k, int columns, std::uint32_t seed, int misalign = 0) {
    Problem p;
    p.rows = rows;
    p.k = k;
    p.columns = columns;
    p.row_bytes = std::int64_t(k / 256) * kBlockBytes;
    std::mt19937 random(seed);
    const std::size_t bytes = std::size_t(rows) * p.row_bytes;
    std::vector<std::uint8_t> w(bytes);
    for (auto& v : w) { v = std::uint8_t(random()); }
    for (std::size_t b = 0; b + kBlockBytes <= w.size(); b += kBlockBytes) {
        const std::uint16_t d = std::uint16_t(0x1400 + (random() % 0x300)); // small positive halves
        std::memcpy(w.data() + b + 208, &d, 2);
    }
    std::vector<std::int8_t> qs(std::size_t(k) * columns);
    for (auto& v : qs) { v = std::int8_t(int(random() % 255) - 127); }
    std::vector<half2> ds(std::size_t(k / 32) * columns);
    for (auto& v : ds) {
        v = __floats2half2_rn(0.01f + 0.001f * float(random() % 8), float(int(random() % 200) - 100));
    }
    checked(cudaMalloc(&p.base, bytes + 64));
    p.weight = p.base + misalign;
    checked(cudaMemcpy(p.weight, w.data(), bytes, cudaMemcpyHostToDevice));
    checked(cudaMalloc(&p.qs, qs.size()));
    checked(cudaMalloc(&p.ds, ds.size() * sizeof(half2)));
    checked(cudaMemcpy(p.qs, qs.data(), qs.size(), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(p.ds, ds.data(), ds.size() * sizeof(half2), cudaMemcpyHostToDevice));
    return p;
}

void free_problem(Problem& p) {
    checked(cudaFree(p.base));
    checked(cudaFree(p.qs));
    checked(cudaFree(p.ds));
}

VecArgs args_for(const Problem& p, int stride, float* out, gguf::Epilogue epilogue) {
    VecArgs a{p.weight, p.row_bytes, p.rows, p.k, p.qs, p.ds, {}};
    a.out.f32 = out;
    a.out.column_stride = stride;
    a.out.epilogue = epilogue;
    return a;
}

// The legacy kernel's output (one block, a loop over every row group), with its guard rows.
// (always the runtime-K kernel: the one that served every product before the schedules)
template <int T>
std::vector<float> reference(const VecArgs& a, int stride, const std::vector<float>& initial, float* out) {
    checked(cudaMemcpy(out, initial.data(), initial.size() * 4, cudaMemcpyHostToDevice));
    vec::kernel<kType, T, false, 0, false><<<1, 128>>>(a);
    checked(cudaGetLastError());
    std::vector<float> r(initial.size());
    checked(cudaMemcpy(r.data(), out, r.size() * 4, cudaMemcpyDeviceToHost));
    (void)stride;
    return r;
}

void expect_equal(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
    if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
        throw std::runtime_error("mismatch: " + what);
    }
}

template <int T, int KS>
void direct_case(int rows, int k) {
    const int stride = rows + 3;
    Problem p = make_problem(rows, k, T, 4001 + rows * 7 + k + T);
    if (!vec::q6k_stageable(VecArgs{p.weight, p.row_bytes, p.rows, p.k, p.qs, p.ds, {}})) {
        free_problem(p);
        throw std::runtime_error("test problem must be stageable");
    }
    float* out = nullptr;
    checked(cudaMalloc(&out, std::size_t(stride) * T * 4));
    std::vector<float> initial(std::size_t(stride) * T, 0.5f);
    for (const auto epilogue : {gguf::Epilogue::Store, gguf::Epilogue::Accumulate}) {
        const VecArgs a = args_for(p, stride, out, epilogue);
        const auto ref = reference<T>(a, stride, initial, out);
        // the staged kernel, both shapes, one block a group
        const auto run = [&](auto kernel, int rows_a_block, int threads, const char* name) {
            checked(cudaMemcpy(out, initial.data(), initial.size() * 4, cudaMemcpyHostToDevice));
            kernel<<<(rows + rows_a_block - 1) / rows_a_block, threads>>>(a);
            checked(cudaGetLastError());
            std::vector<float> got(initial.size());
            checked(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
            expect_equal(ref, got, std::string(name) + " rows=" + std::to_string(rows) +
                                       " k=" + std::to_string(k) + " T=" + std::to_string(T));
        };
        run(vec::staged_kernel<kType, T, KS, 2, 1>, 2, 32, "staged 2x1");
        run(vec::staged_kernel<kType, T, KS, 2, 4>, 8, 128, "staged 2x4");
        run(vec::staged_kernel<kType, T, KS, 4, 4>, 16, 128, "staged 4x4");
        run(vec::kernel<kType, T, false, KS, false, 4, vec::Decoder<kType>, false, 4, false>, 16, 128,
            "static 4x4");
        run(vec::kernel<kType, T, false, KS, false, 2, vec::Decoder<kType>, false, 1, false>, 2, 32,
            "static 2x1");
        // guard rows untouched (reference() already compares them equal to the legacy output)
        for (int t = 0; t < T; ++t) {
            for (int r = rows; r < stride; ++r) {
                if (ref[std::size_t(t) * stride + r] != 0.5f) {
                    throw std::runtime_error("output guard overwritten");
                }
            }
        }
    }
    checked(cudaFree(out));
    free_problem(p);
}

// vec_launch's dispatch: every NINFER_Q6K_VEC form against the legacy form; an unstageable weight falls
// back to legacy.
template <int T>
void dispatch_case(int rows, int k, int misalign) {
    const int stride = rows + 3;
    Problem p = make_problem(rows, k, T, 5003 + rows + k + T, misalign);
    float* out = nullptr;
    __nv_bfloat16* out16 = nullptr;
    checked(cudaMalloc(&out, std::size_t(stride) * T * 4));
    checked(cudaMalloc(&out16, std::size_t(stride) * T * 2));
    std::vector<float> initial(std::size_t(stride) * T, 0.25f), want(initial.size()), got(initial.size());
    std::vector<__nv_bfloat16> initial16(initial.size(), __float2bfloat16(0.25f)), want16(initial.size()),
        got16(initial.size());
    const auto launch = [&](const char* schedule, bool bf16, gguf::Epilogue epilogue) {
        vec::Q6kScheduleForce force(schedule);
        VecArgs a = args_for(p, stride, bf16 ? nullptr : out, epilogue);
        if (bf16) { a.out.bf16 = out16; }
        checked(cudaMemcpy(out, initial.data(), initial.size() * 4, cudaMemcpyHostToDevice));
        checked(cudaMemcpy(out16, initial16.data(), initial16.size() * 2, cudaMemcpyHostToDevice));
        VecJobs one{};
        one.job[0] = a;
        one.count = 1;
        vec_launch<kType>(one, T, false, nullptr);
        checked(cudaGetLastError());
        checked(cudaDeviceSynchronize());
    };
    for (const bool bf16 : {false, true}) {
        for (const auto epilogue : {gguf::Epilogue::Store, gguf::Epilogue::Accumulate}) {
            launch("legacy", bf16, epilogue);
            checked(cudaMemcpy(want.data(), out, want.size() * 4, cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(want16.data(), out16, want16.size() * 2, cudaMemcpyDeviceToHost));
            for (const char* schedule : {"staged", "staged:2x1", "staged:2x4", "staged:4x4", "static", "static:4x4",
                                         "static:2x1", "bogus"}) {
                launch(schedule, bf16, epilogue);
                checked(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
                checked(cudaMemcpy(got16.data(), out16, got16.size() * 2, cudaMemcpyDeviceToHost));
                const std::string what = std::string(schedule) + " rows=" + std::to_string(rows) +
                                         " k=" + std::to_string(k) + " T=" + std::to_string(T) +
                                         (bf16 ? " bf16" : " f32") + (misalign ? " misaligned" : "");
                expect_equal(want, got, what);
                if (std::memcmp(want16.data(), got16.data(), want16.size() * 2) != 0) {
                    throw std::runtime_error("bf16 mismatch: " + what);
                }
            }
        }
    }
    checked(cudaFree(out));
    checked(cudaFree(out16));
    free_problem(p);
}


// vec_launch of four products of one K (a layer's q/k/v/g): one staged launch against the legacy groups.
template <int T>
void jobs_case(int rows, int k) {
    constexpr int kJobs = 4;
    const int stride    = rows + 3;
    Problem p[kJobs];
    for (int i = 0; i < kJobs; ++i) { p[i] = make_problem(rows + 8 * i, k, T, 7001 + 13 * i + rows + k + T); }
    // one activation for all (a layer's input): reuse the first problem's
    float* out[kJobs];
    std::vector<float> initial(std::size_t(stride + 8 * kJobs) * T, 0.125f);
    for (int i = 0; i < kJobs; ++i) {
        checked(cudaMalloc(&out[i], initial.size() * 4));
    }
    const auto launch = [&](const char* schedule) {
        vec::Q6kScheduleForce force(schedule);
        VecJobs jobs{};
        for (int i = 0; i < kJobs; ++i) {
            checked(cudaMemcpy(out[i], initial.data(), initial.size() * 4, cudaMemcpyHostToDevice));
            jobs.job[i] = VecArgs{p[i].weight, p[i].row_bytes, p[i].rows, p[i].k, p[0].qs, p[0].ds, {}};
            jobs.job[i].out.f32 = out[i];
            jobs.job[i].out.column_stride = stride + 8 * kJobs;
            jobs.job[i].out.epilogue = gguf::Epilogue::Store;
        }
        jobs.count = kJobs;
        vec_launch<kType>(jobs, T, false, nullptr);
        checked(cudaGetLastError());
        checked(cudaDeviceSynchronize());
        std::vector<float> all;
        for (int i = 0; i < kJobs; ++i) {
            std::vector<float> r(initial.size());
            checked(cudaMemcpy(r.data(), out[i], r.size() * 4, cudaMemcpyDeviceToHost));
            all.insert(all.end(), r.begin(), r.end());
        }
        return all;
    };
    const auto want = launch("legacy");
    for (const char* schedule : {"staged", "staged:2x1", "staged:2x4", "staged:4x4", "static"}) {
        expect_equal(want, launch(schedule),
                     std::string("jobs ") + schedule + " rows=" + std::to_string(rows) +
                         " k=" + std::to_string(k) + " T=" + std::to_string(T));
    }
    for (int i = 0; i < kJobs; ++i) {
        checked(cudaFree(out[i]));
        free_problem(p[i]);
    }
}

template <int T>
void all_jobs() {
    jobs_case<T>(40, 2560);
    jobs_case<T>(64, 2560);
    jobs_case<T>(40, 5120);
    jobs_case<T>(24, 768);
}


// Two Q8_0 products of one activation above the grouped launch's block budget (each launches alone) through
// vec_launch with the profile's aligned single-warp route forced, against the plain four-warp kernel the
// single-product group used to take: bit for bit.
template <int T>
void q8_single_group_case(int rows, int k) {
    constexpr ggml_type kQ8 = GGML_TYPE_Q8_0;
    const std::int64_t row_bytes = std::int64_t(k / 32) * 34;
    std::mt19937 random(8800 + rows + k + T);
    std::vector<std::uint8_t> w[2];
    std::uint8_t* dw[2];
    for (int i = 0; i < 2; ++i) {
        w[i].resize(std::size_t(rows) * row_bytes);
        for (auto& v : w[i]) { v = std::uint8_t(random()); }
        for (std::size_t b = 0; b + 34 <= w[i].size(); b += 34) {
            const std::uint16_t d = std::uint16_t(0x1400 + (random() % 0x300));
            std::memcpy(w[i].data() + b, &d, 2);
        }
        checked(cudaMalloc(&dw[i], w[i].size()));
        checked(cudaMemcpy(dw[i], w[i].data(), w[i].size(), cudaMemcpyHostToDevice));
    }
    std::vector<std::int8_t> qs(std::size_t(k) * T);
    for (auto& v : qs) { v = std::int8_t(int(random() % 255) - 127); }
    std::vector<half2> ds(std::size_t(k / 32) * T, __floats2half2_rn(0.05f, 3.0f));
    for (auto& v : ds) { v = __floats2half2_rn(0.01f + 0.001f * float(random() % 8), float(int(random() % 200) - 100)); }
    std::int8_t* dqs;
    half2* dds;
    checked(cudaMalloc(&dqs, qs.size()));
    checked(cudaMalloc(&dds, ds.size() * sizeof(half2)));
    checked(cudaMemcpy(dqs, qs.data(), qs.size(), cudaMemcpyHostToDevice));
    checked(cudaMemcpy(dds, ds.data(), ds.size() * sizeof(half2), cudaMemcpyHostToDevice));
    float* out[2];
    std::vector<float> want[2], got[2];
    for (int i = 0; i < 2; ++i) {
        checked(cudaMalloc(&out[i], std::size_t(rows) * T * 4));
        VecArgs a{dw[i], row_bytes, rows, k, dqs, dds, {}};
        a.out.f32 = out[i];
        a.out.column_stride = rows;
        a.out.epilogue = gguf::Epilogue::Store;
        vec::kernel<kQ8, T, false, 0, false><<<(rows + 7) / 8, 128>>>(a);
        checked(cudaGetLastError());
        want[i].resize(std::size_t(rows) * T);
        checked(cudaDeviceSynchronize());
        checked(cudaMemcpy(want[i].data(), out[i], want[i].size() * 4, cudaMemcpyDeviceToHost));
        checked(cudaMemset(out[i], 0xFF, want[i].size() * 4));
    }
    for (const char* route : {"aligned_w1", "w1", ""}) {
        const ninfer::ops::DeviceRouteForce force("gguf_vector/q8_0", route);
        VecJobs jobs{};
        for (int i = 0; i < 2; ++i) {
            jobs.job[i] = VecArgs{dw[i], row_bytes, rows, k, dqs, dds, {}};
            jobs.job[i].out.f32 = out[i];
            jobs.job[i].out.column_stride = rows;
            jobs.job[i].out.epilogue = gguf::Epilogue::Store;
        }
        jobs.count = 2;
        vec_launch<kQ8>(jobs, T, false, nullptr);
        checked(cudaGetLastError());
        checked(cudaDeviceSynchronize());
        for (int i = 0; i < 2; ++i) {
            got[i].resize(want[i].size());
            checked(cudaMemcpy(got[i].data(), out[i], got[i].size() * 4, cudaMemcpyDeviceToHost));
            expect_equal(want[i], got[i], std::string("q8 single-product group, route '") + route + "' T=" + std::to_string(T));
        }
    }
    for (int i = 0; i < 2; ++i) {
        checked(cudaFree(out[i]));
        checked(cudaFree(dw[i]));
    }
    checked(cudaFree(dqs));
    checked(cudaFree(dds));
}

template <int T>
void all_q8() {
    q8_single_group_case<T>(2560, 2560); // above the 300-block budget at four warps of two rows
    q8_single_group_case<T>(2432, 576);
}

template <int T>
void all_dispatch() {
    // stageable: rows * (k / 256) a multiple of 8
    for (const int k : {256, 768, 1536, 2560, 5120, 12032}) {
        dispatch_case<T>(8, k, 0);
        dispatch_case<T>(40, k, 0);
    }
    dispatch_case<T>(64, 2560, 0);
    dispatch_case<T>(9, 768, 0);   // rows * blocks not a multiple of 8: legacy fallback
    dispatch_case<T>(40, 2560, 2); // misaligned weight: legacy fallback
}

template <int T>
void all_direct() {
    // direct kernels need stageable problems (rows * (k / 256) % 8 == 0)
    direct_case<T, 0>(8, 256);
    direct_case<T, 0>(40, 768);
    direct_case<T, 0>(24, 1536);
    direct_case<T, 0>(32, 12032);
    direct_case<T, 0>(40, 17408);
    direct_case<T, 2560>(40, 2560);
    direct_case<T, 2560>(64, 2560);
    direct_case<T, 5120>(40, 5120);
    direct_case<T, 5120>(16, 5120);
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        all_direct<1>();
        all_direct<2>();
        all_direct<3>();
        all_direct<4>();
        all_direct<5>();
        all_direct<6>();
        all_direct<7>();
        all_direct<8>();
        all_dispatch<1>();
        all_jobs<1>();
        all_q8<1>();
        all_dispatch<2>();
        all_jobs<2>();
        all_q8<2>();
        all_dispatch<3>();
        all_jobs<3>();
        all_q8<3>();
        all_dispatch<4>();
        all_jobs<4>();
        all_q8<4>();
        all_dispatch<5>();
        all_jobs<5>();
        all_q8<5>();
        all_dispatch<6>();
        all_jobs<6>();
        all_q8<6>();
        all_dispatch<7>();
        all_jobs<7>();
        all_q8<7>();
        all_dispatch<8>();
        all_jobs<8>();
        all_q8<8>();
        std::cout << "OK scheduled dense Q6_K kernels are bit-exact against the legacy kernel\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
