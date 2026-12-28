// WP8 tests / microbenchmark for the Raon-1 prompt-span expert prefetch (models/raon1/span_prefetch.h).
//
//   test_span_prefetch unit              host-only: candidate selection, prefix invariant, layout validator
//   test_span_prefetch stress [iters]    GPU protocol stress: tiny unique blobs per (layer, expert), random compute
//                                        jitter, every consumed slot hashed on the device and compared with the host
//                                        reference, consume ORDER compared with the legacy order (res, then misses
//                                        ascending).  Exercises the real span::Prefetcher with the same stream / event
//                                        structure as Executor::Impl::run_prompt_span (compute stream, ring on a
//                                        copy stream, prefetch stream, d2h stream).
//   test_span_prefetch bench [S...]      the same schedule with real expert sizes and spin kernels standing in for
//                                        compute: legacy vs prefetch vs prefetch + device-resident hidden state.
//
// Exit code 0 = all checks passed (77 = no GPU).
#include "models/raon1/span_prefetch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace sp = ninfer::models::raon1::span;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA FAIL %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

constexpr int E = 128;
constexpr int K = 6;
constexpr int kRing = 4;

std::size_t align256(std::size_t n) { return (n + 255) & ~std::size_t(255); }

// ------------------------------------------------------------------------------------------
// kernels
// ------------------------------------------------------------------------------------------
// Busy-wait on the GPU's global (wall-clock) timer, so a "compute" duration does not depend on the SM clock.
__device__ inline unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void k_spin(long long ns) {
    const unsigned long long t0 = gtimer();
    while (gtimer() - t0 < (unsigned long long)ns) { }
}

__host__ __device__ inline std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Order-independent hash of `bytes` bytes (8-byte words): sum of mix(word ^ position-tag).
__global__ void k_hash(const std::uint8_t* gu, std::size_t gu_bytes, const std::uint8_t* dn,
                       std::size_t dn_bytes, unsigned long long* out) {
    std::uint64_t acc = 0;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    const std::size_t tid    = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (std::size_t i = tid * 8; i < gu_bytes; i += stride * 8) {
        std::uint64_t w;
        std::memcpy(&w, gu + i, 8);
        acc += mix64(w ^ (i * 0x9E3779B97F4A7C15ULL));
    }
    for (std::size_t i = tid * 8; i < dn_bytes; i += stride * 8) {
        std::uint64_t w;
        std::memcpy(&w, dn + i, 8);
        acc += mix64(w ^ ((i + 0x1000000000ULL) * 0x9E3779B97F4A7C15ULL));
    }
    atomicAdd(out, acc);
}

__global__ void k_tail(const std::uint8_t* gu_tail, const std::uint8_t* dn_tail, int* bad) {
    const int i = threadIdx.x;
    if (i < 512 && (gu_tail[i] != 0 || dn_tail[i] != 0)) { atomicAdd(bad, 1); }
}

__global__ void k_append(int tag, int* log, int* n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { log[(*n)++] = tag; }
}

__host__ std::uint64_t host_hash(const std::uint8_t* gu, std::size_t gu_bytes, const std::uint8_t* dn,
                                 std::size_t dn_bytes) {
    std::uint64_t acc = 0;
    for (std::size_t i = 0; i < gu_bytes; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, gu + i, 8);
        acc += mix64(w ^ (i * 0x9E3779B97F4A7C15ULL));
    }
    for (std::size_t i = 0; i < dn_bytes; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, dn + i, 8);
        acc += mix64(w ^ ((i + 0x1000000000ULL) * 0x9E3779B97F4A7C15ULL));
    }
    return acc;
}

// ------------------------------------------------------------------------------------------
// unit tests (host only)
// ------------------------------------------------------------------------------------------
void unit_tests() {
    std::mt19937 rng(1234);
    // select_candidates + prefix invariant + compute order equality, random shapes
    for (int iter = 0; iter < 20000; ++iter) {
        std::vector<char> resident(E, 0);
        const int n_res = int(rng() % 40);
        for (int i = 0; i < n_res; ++i) { resident[rng() % E] = 1; }
        std::vector<int> cnt(E);
        const int p_zero = int(rng() % 60);
        for (int e = 0; e < E; ++e) { cnt[e] = (int(rng() % 100) < p_zero) ? 0 : 1 + int(rng() % 500); }
        const int cap = int(rng() % 150);
        auto cand = sp::select_candidates(E, cap, [&](int e) { return resident[e] != 0; });
        // ascending, non-resident, first `cap` of them
        CHECK(std::is_sorted(cand.begin(), cand.end()));
        int expect = 0;
        for (int e = 0; e < E && expect < cap; ++e) { if (!resident[e]) { CHECK(cand[expect] == e); ++expect; } }
        CHECK(int(cand.size()) == expect);

        // Pass B bookkeeping as the executor does it
        std::vector<int> res_list, miss_list;
        for (int e = 0; e < E; ++e) {
            if (cnt[e] == 0) { continue; }
            (resident[e] ? res_list : miss_list).push_back(e);
        }
        std::vector<int> slot_of(E, -1);
        for (std::size_t j = 0; j < cand.size(); ++j) { slot_of[cand[j]] = int(j); }
        int k = 0;
        while (k < int(miss_list.size()) && slot_of[miss_list[k]] >= 0) { ++k; }
        // no later miss is prefetched: the prefetched set is a PREFIX of the miss list
        for (int i = k; i < int(miss_list.size()); ++i) { CHECK(slot_of[miss_list[i]] < 0); }
        std::vector<int> order = res_list;
        for (int i = 0; i < k; ++i) { order.push_back(miss_list[i]); }          // prefetched slots first
        for (int i = k; i < int(miss_list.size()); ++i) { order.push_back(miss_list[i]); } // then the ring
        std::vector<int> legacy = res_list;
        legacy.insert(legacy.end(), miss_list.begin(), miss_list.end());
        CHECK(order == legacy);
        // slots are consumed in ascending slot order (cand is ascending in e and slot = index)
        for (int i = 1; i < k; ++i) { CHECK(slot_of[miss_list[i]] > slot_of[miss_list[i - 1]]); }
    }
    // region validator
    {
        std::vector<sp::Region> ok = {
            {"A", 0, 100, sp::kPhaseAll},
            {"mla", 100, 400, sp::kPhaseMlaA | sp::kPhaseFinal},
            {"rda", 100, 150, sp::kPhaseRdaA},
            {"passb", 100, 300, sp::kPhaseB},
            {"pool", 400, 900, sp::kPhaseRdaA | sp::kPhaseMlaA | sp::kPhaseB},
            {"stage", 900, 1000, sp::kPhaseAll},
        };
        CHECK(sp::check_regions(ok, 1000).empty());
        CHECK(!sp::check_regions(ok, 999).empty()); // stage past the bank
        auto bad = ok;
        bad[4].begin = 350; // pool now overlaps the MLA overlay while both live
        CHECK(!sp::check_regions(bad, 1000).empty());
        bad = ok;
        bad[2].live = sp::kPhaseB; // rda overlay now live with passB at the same bytes
        CHECK(!sp::check_regions(bad, 1000).empty());
        bad = ok;
        bad[3].end = 450; // passB runs into the pool
        CHECK(!sp::check_regions(bad, 1000).empty());
    }
    std::printf("[PASS] unit (candidate selection, prefix invariant / compute order, layout validator)\n");
}

// ------------------------------------------------------------------------------------------
// GPU schedule simulation
// ------------------------------------------------------------------------------------------
struct Cfg {
    int S              = 2048;
    int chunk          = 512;
    int layers         = 23;        // MoE layers 1..23
    std::size_t gu_bytes = 4569600;  // real: Q6_K gate_up of one expert
    std::size_t dn_bytes = 2959360;  // real: Q8_0 down
    bool prefetch      = false;
    bool resident      = false;
    int pool_slots     = 90;
    int batch_rda      = 5;
    int batch_mla      = 3;
    bool verify        = false;      // unique tiny blobs + hash check (stress); else shared real-size blobs
    bool jitter        = false;
    bool tail_pump     = false;      // one more batch released when Pass A has finished (covers the host sort window)
    bool hoist         = true;       // span metadata uploaded once + D2D per chunk (false: per-chunk H2D, as before)
    double a_us_per_token  = 13.1;   // Pass A compute per token per layer (RDA)   (from the 28.6K profile)
    double b_us_per_token  = 9.4;    // MoE compute per token per layer
    double mla_factor      = 1.5;
    int n_res          = 7;          // experts of a layer resident in the persistent cache
    double dead_frac   = 0.0;        // fraction of experts that receive no token (popularity 0)
    unsigned seed      = 1;
};

struct Sim {
    Cfg c;
    cudaStream_t stream{}, copy{}, d2h{}, pfs{};
    sp::Prefetcher pf;
    double cyc_per_ms = 1e6;

    // device memory
    std::uint8_t* ring[kRing][2]{};
    std::uint8_t* pool = nullptr;
    std::uint8_t* h_dev = nullptr;          // resident [S][4H] or 3 chunk buffers
    std::uint8_t* h_host = nullptr;
    std::uint8_t* d_meta_src = nullptr;
    std::uint8_t* d_meta_dst = nullptr;
    std::uint8_t* h_meta = nullptr;
    std::uint8_t* d_grp = nullptr;
    std::uint8_t* h_grp = nullptr;
    std::uint8_t* h_route = nullptr;
    std::uint8_t* d_route = nullptr;
    std::uint8_t* d_cache = nullptr;        // resident experts (verify: per layer)
    unsigned long long* d_out = nullptr;    // [layers+1][E] hashes
    int* d_log = nullptr;
    int* d_logn = nullptr;
    int* d_bad = nullptr;
    // host data
    std::uint8_t* host_blob = nullptr;      // pinned; verify: [layer][expert]; bench: [expert]
    std::size_t gu_pad = 0, dn_pad = 0;
    cudaEvent_t ev_ring_copied[kRing]{}, ev_ring_done[kRing]{}, ev_h2d[3]{}, ev_comp[3]{}, ev_d2h[3]{}, ev_x{};

    void spin_ms(double ms) {
        if (ms <= 0) { return; }
        k_spin<<<1, 1, 0, stream>>>((long long)(ms * cyc_per_ms));
    }
    std::uint8_t* blob(int layer, int e, int part) const {
        const std::size_t per = c.gu_bytes + c.dn_bytes;
        const std::size_t idx = c.verify ? (std::size_t(layer) * E + e) : std::size_t(e);
        return host_blob + idx * per + (part ? c.gu_bytes : 0);
    }
    std::uint8_t* resident_blob(int layer, int slot, int part) const {
        const std::size_t per = c.gu_bytes + c.dn_bytes;
        const std::size_t idx = c.verify ? (std::size_t(layer) * 64 + slot) : std::size_t(slot);
        return d_cache + idx * per + (part ? c.gu_bytes : 0);
    }

    void init() {
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&d2h, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&pfs, cudaStreamNonBlocking));
        pf.create(stream, pfs);
        for (auto& ev : ev_ring_copied) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (auto& ev : ev_ring_done) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (auto& ev : ev_h2d) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (auto& ev : ev_comp) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (auto& ev : ev_d2h) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_x, cudaEventDisableTiming));
    }

    void alloc() {
        gu_pad = align256(c.gu_bytes + 512);
        dn_pad = align256(c.dn_bytes + 512);
        // Poison everything, then zero ONLY the read-past tails exactly as Executor::Impl::run_prompt_span does
        // (1D memsets for the ring slots, 2D memsets with the slot pitch for the pool): a stale or unlanded read
        // then shows up as 0xEE bytes and a wrong tail as a non-zero byte.
        for (int s = 0; s < kRing; ++s) {
            CK(cudaMalloc(&ring[s][0], gu_pad));
            CK(cudaMalloc(&ring[s][1], dn_pad));
            CK(cudaMemsetAsync(ring[s][0], 0xEE, gu_pad, stream));
            CK(cudaMemsetAsync(ring[s][1], 0xEE, dn_pad, stream));
            CK(cudaMemsetAsync(ring[s][0] + c.gu_bytes, 0, gu_pad - c.gu_bytes, stream));
            CK(cudaMemsetAsync(ring[s][1] + c.dn_bytes, 0, dn_pad - c.dn_bytes, stream));
        }
        CK(cudaMalloc(&pool, std::size_t(c.pool_slots) * (gu_pad + dn_pad)));
        CK(cudaMemsetAsync(pool, 0xEE, std::size_t(c.pool_slots) * (gu_pad + dn_pad), stream));
        CK(cudaMemset2DAsync(pool + c.gu_bytes, gu_pad + dn_pad, 0, gu_pad - c.gu_bytes, std::size_t(c.pool_slots), stream));
        CK(cudaMemset2DAsync(pool + gu_pad + c.dn_bytes, gu_pad + dn_pad, 0, dn_pad - c.dn_bytes, std::size_t(c.pool_slots), stream));
        CK(cudaStreamSynchronize(stream));
        const std::size_t row_bytes = std::size_t(4) * 2560 * 4;
        const std::size_t h_bytes   = c.resident ? std::size_t(c.S) * row_bytes : std::size_t(3) * c.chunk * row_bytes;
        CK(cudaMalloc(&h_dev, h_bytes));
        CK(cudaHostAlloc(&h_host, std::size_t(c.S) * row_bytes, 0));
        std::memset(h_host, 1, std::size_t(c.S) * row_bytes);
        CK(cudaMalloc(&d_meta_src, std::size_t(c.S) * 12));
        CK(cudaMalloc(&d_meta_dst, 3 * 4096));
        CK(cudaHostAlloc(&h_meta, std::size_t(c.S) * 12, 0));
        CK(cudaMalloc(&d_grp, std::size_t(c.S) * K * 8));
        CK(cudaHostAlloc(&h_grp, std::size_t(c.S) * K * 8, 0));
        CK(cudaMalloc(&d_route, std::size_t(c.S) * K * 8));
        CK(cudaHostAlloc(&h_route, std::size_t(c.S) * K * 8, 0));
        const int layers_alloc = c.verify ? (c.layers + 1) : 1;
        CK(cudaMalloc(&d_cache, std::size_t(layers_alloc) * 64 * (c.gu_bytes + c.dn_bytes)));
        CK(cudaMalloc(&d_out, sizeof(unsigned long long) * (c.layers + 1) * E));
        CK(cudaMalloc(&d_log, sizeof(int) * (c.layers + 1) * E * 2));
        CK(cudaMalloc(&d_logn, sizeof(int)));
        CK(cudaMalloc(&d_bad, sizeof(int)));
        CK(cudaMemset(d_bad, 0, sizeof(int)));
        const std::size_t n_blob = c.verify ? std::size_t(c.layers + 1) * E : std::size_t(E);
        CK(cudaHostAlloc(&host_blob, n_blob * (c.gu_bytes + c.dn_bytes), 0));
    }

    // pattern: word = mix64(layer, expert, part, i)
    void fill_blobs(std::vector<std::uint64_t>* ref_hash, std::vector<std::uint64_t>* ref_res_hash) {
        const std::size_t per = c.gu_bytes + c.dn_bytes;
        const int nl = c.verify ? c.layers + 1 : 1;
        std::vector<std::uint8_t> tmp(per);
        for (int l = 0; l < nl; ++l) {
            for (int e = 0; e < E; ++e) {
                std::uint8_t* gu = host_blob + (std::size_t(l) * E + e) * per;
                std::uint8_t* dn = gu + c.gu_bytes;
                if (c.verify) {
                    for (std::size_t i = 0; i < c.gu_bytes; i += 8) { const std::uint64_t w = mix64((std::uint64_t(l) << 40) ^ (std::uint64_t(e) << 32) ^ (i / 8) ^ 0x1111ULL); std::memcpy(gu + i, &w, 8); }
                    for (std::size_t i = 0; i < c.dn_bytes; i += 8) { const std::uint64_t w = mix64((std::uint64_t(l) << 40) ^ (std::uint64_t(e) << 32) ^ (i / 8) ^ 0x2222ULL); std::memcpy(dn + i, &w, 8); }
                    if (ref_hash) { (*ref_hash)[std::size_t(l) * E + e] = host_hash(gu, c.gu_bytes, dn, c.dn_bytes); }
                } else {
                    if (e < 128 && l == 0) { std::memset(gu, e + 1, per); }
                }
            }
        }
        if (!c.verify) { return; }
        // resident experts: 64 slots per layer in device cache, hashed on the host the same way
        std::vector<std::uint8_t> cache(std::size_t(nl) * 64 * per);
        for (int l = 0; l < nl; ++l) {
            for (int s = 0; s < 64; ++s) {
                std::uint8_t* gu = cache.data() + (std::size_t(l) * 64 + s) * per;
                std::uint8_t* dn = gu + c.gu_bytes;
                for (std::size_t i = 0; i < c.gu_bytes; i += 8) { const std::uint64_t w = mix64((std::uint64_t(l) << 40) ^ (std::uint64_t(s) << 32) ^ (i / 8) ^ 0x3333ULL); std::memcpy(gu + i, &w, 8); }
                for (std::size_t i = 0; i < c.dn_bytes; i += 8) { const std::uint64_t w = mix64((std::uint64_t(l) << 40) ^ (std::uint64_t(s) << 32) ^ (i / 8) ^ 0x4444ULL); std::memcpy(dn + i, &w, 8); }
                if (ref_res_hash) { (*ref_res_hash)[std::size_t(l) * 64 + s] = host_hash(gu, c.gu_bytes, dn, c.dn_bytes); }
            }
        }
        CK(cudaMemcpy(d_cache, cache.data(), cache.size(), cudaMemcpyHostToDevice));
    }

    void calibrate() {
        cyc_per_ms = 1e6; // k_spin takes nanoseconds
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        k_spin<<<1, 1, 0, stream>>>(1000000);
        CK(cudaStreamSynchronize(stream));
        CK(cudaEventRecord(a, stream));
        k_spin<<<1, 1, 0, stream>>>(40000000);
        CK(cudaEventRecord(b, stream));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (ms < 39.0f || ms > 45.0f) { std::fprintf(stderr, "warning: 40 ms spin took %.2f ms\n", ms); }
    }

    // returns elapsed ms for the layer loop; log/out arrays are filled for verification
    double run(std::vector<std::vector<int>>* order_out, std::vector<std::vector<int>>* expect_order,
               std::vector<std::vector<int>>* resident_out) {
        std::mt19937 rng(c.seed);
        const int nch = (c.S + c.chunk - 1) / c.chunk;
        const std::size_t row_bytes = std::size_t(4) * 2560 * 4;
        const std::size_t chunk_bytes = std::size_t(c.chunk) * row_bytes;
        pf.configure({pool, gu_pad, dn_pad, c.pool_slots}, E, 0);
        CK(cudaMemsetAsync(d_logn, 0, sizeof(int), stream));
        CK(cudaMemsetAsync(d_out, 0, sizeof(unsigned long long) * (c.layers + 1) * E, stream));
        // span metadata once, before any speculative copy
        if (c.prefetch && c.hoist) { CK(cudaMemcpyAsync(d_meta_src, h_meta, std::size_t(c.S) * 12, cudaMemcpyHostToDevice, stream)); }
        CK(cudaStreamSynchronize(stream));
        auto t0 = std::chrono::steady_clock::now();

        // popularity skew for this run's routing
        std::vector<std::vector<double>> pop(c.layers + 1, std::vector<double>(E));
        std::normal_distribution<double> nd(0.0, 0.7);
        for (auto& v : pop) { for (auto& x : v) { x = (std::uniform_real_distribution<double>(0, 1)(rng) < c.dead_frac) ? 0.0 : std::exp(nd(rng)); } }

        auto build_cand = [&](int il, const std::vector<char>& resident) {
            return sp::select_candidates(E, c.pool_slots, [&](int e) { return resident[e] != 0; });
        };
        std::vector<std::vector<char>> resident_of(c.layers + 1, std::vector<char>(E, 0));
        std::vector<std::vector<int>> res_slot(c.layers + 1, std::vector<int>(E, -1));
        for (int il = 1; il <= c.layers; ++il) {
            std::vector<int> ids(E); std::iota(ids.begin(), ids.end(), 0);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int i = 0; i < c.n_res; ++i) { resident_of[il][ids[i]] = 1; res_slot[il][ids[i]] = i; }
        }
        if (resident_out) { *resident_out = res_slot; }

        auto src_for = [&](int il) {
            return [this, il](int e) {
                sp::ExpertSrc s;
                s.gu = blob(il, e, 0); s.gu_bytes = c.gu_bytes;
                s.dn = blob(il, e, 1); s.dn_bytes = c.dn_bytes;
                return s;
            };
        };

        const double a_chunk_ms = c.a_us_per_token * c.chunk * 1e-3;
        // Step 1 analogue: layer 0 pass over the chunks pumping layer 1's prefetch
        auto pass_a = [&](int il, bool is_layer0) {
            const bool mla = !is_layer0 && (il % 4 == 3);
            const int batch = mla ? c.batch_mla : c.batch_rda;
            if (!c.resident) {
                CK(cudaEventRecord(ev_x, stream));
                CK(cudaStreamWaitEvent(copy, ev_x, 0));
                CK(cudaStreamWaitEvent(d2h, ev_x, 0));
                for (int pre = 0; pre < std::min(3, nch); ++pre) {
                    const int cl = std::min(c.chunk, c.S - pre * c.chunk);
                    CK(cudaMemcpyAsync(h_dev + std::size_t(pre) * chunk_bytes, h_host + std::size_t(pre) * chunk_bytes, std::size_t(cl) * row_bytes, cudaMemcpyHostToDevice, copy));
                    CK(cudaEventRecord(ev_h2d[pre], copy));
                }
            }
            for (int ci = 0; ci < nch; ++ci) {
                const int b = ci % 3;
                const int cl = std::min(c.chunk, c.S - ci * c.chunk);
                if (!c.resident) { CK(cudaStreamWaitEvent(stream, ev_h2d[b], 0)); }
                if (c.prefetch) { pf.pump(batch); }
                // chunk metadata
                if (c.prefetch && c.hoist) {
                    for (int k = 0; k < 3; ++k) { CK(cudaMemcpyAsync(d_meta_dst + k * 4096, d_meta_src + std::size_t(k) * c.S * 4 + std::size_t(ci) * c.chunk * 4, std::size_t(cl) * 4, cudaMemcpyDeviceToDevice, stream)); }
                } else {
                    for (int k = 0; k < 3; ++k) { CK(cudaMemcpyAsync(d_meta_dst + k * 4096, h_meta + std::size_t(k) * c.S * 4 + std::size_t(ci) * c.chunk * 4, std::size_t(cl) * 4, cudaMemcpyHostToDevice, stream)); }
                }
                const double ms = a_chunk_ms * (double(cl) / c.chunk) * (mla ? c.mla_factor : 1.0);
                if (mla && c.prefetch) { spin_ms(ms * 0.5); pf.pump(batch); spin_ms(ms * 0.5); } else { spin_ms(ms); }
                if (!c.resident) {
                    CK(cudaEventRecord(ev_comp[b], stream));
                    CK(cudaStreamWaitEvent(d2h, ev_comp[b], 0));
                    CK(cudaMemcpyAsync(h_host + std::size_t(ci) * chunk_bytes, h_dev + std::size_t(b) * chunk_bytes, std::size_t(cl) * row_bytes, cudaMemcpyDeviceToHost, d2h));
                    CK(cudaEventRecord(ev_d2h[b], d2h));
                    if (ci + 3 < nch) {
                        const int nl = std::min(c.chunk, c.S - (ci + 3) * c.chunk);
                        CK(cudaStreamWaitEvent(copy, ev_d2h[b], 0));
                        CK(cudaMemcpyAsync(h_dev + std::size_t(b) * chunk_bytes, h_host + std::size_t(ci + 3) * chunk_bytes, std::size_t(nl) * row_bytes, cudaMemcpyHostToDevice, copy));
                        CK(cudaEventRecord(ev_h2d[b], copy));
                    }
                }
            }
            if (!c.resident) {
                CK(cudaEventRecord(ev_x, copy)); CK(cudaStreamWaitEvent(stream, ev_x, 0));
                CK(cudaEventRecord(ev_x, d2h)); CK(cudaStreamWaitEvent(stream, ev_x, 0));
            }
            if (c.prefetch && c.tail_pump) { pf.pump(batch); }
        };

        std::vector<std::vector<int>> order_per_layer(c.layers + 1), expect_per_layer(c.layers + 1);

        // layer 0 (pumping layer 1)
        if (c.prefetch) { pf.begin_layer(1, build_cand(1, resident_of[1]), src_for(1)); }
        pass_a(0, true);
        for (int il = 1; il <= c.layers; ++il) {
            if (c.prefetch && il > 1) { pf.begin_layer(il, build_cand(il, resident_of[il]), src_for(il)); }
            pass_a(il, false);
            // route readback (D2H + host sync), host sort, grp upload
            CK(cudaMemcpyAsync(h_route, d_route, std::size_t(c.S) * K * 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            // routing counts for this layer
            std::vector<int> cnt(E, 0);
            {
                std::discrete_distribution<int> dd(pop[il].begin(), pop[il].end());
                for (int t = 0; t < c.S; ++t) {
                    int pick[K]; int np = 0;
                    while (np < K) { const int e = dd(rng); bool dup = false; for (int q = 0; q < np; ++q) { dup |= pick[q] == e; } if (!dup) { pick[np++] = e; cnt[e]++; } }
                }
            }
            CK(cudaMemcpyAsync(d_grp, h_grp, std::size_t(c.S) * K * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_grp + std::size_t(c.S) * K * 4, h_grp + std::size_t(c.S) * K * 4, std::size_t(c.S) * K * 4, cudaMemcpyHostToDevice, stream));
            std::vector<int> res_list, miss_list;
            for (int e = 0; e < E; ++e) {
                if (cnt[e] == 0) { continue; }
                (resident_of[il][e] ? res_list : miss_list).push_back(e);
            }
            const int n_pf = c.prefetch ? pf.leading(miss_list) : 0;
            std::vector<int>& expect = expect_per_layer[il];
            expect = res_list; expect.insert(expect.end(), miss_list.begin(), miss_list.end());

            const double b_total_ms = c.b_us_per_token * c.S * 1e-3;
            auto expert_ms = [&](int e) { return 0.85 * b_total_ms * double(cnt[e]) / (double(c.S) * K) + 0.02; };
            auto consume = [&](int e, const std::uint8_t* gu, const std::uint8_t* dn, bool slot) {
                if (c.verify) {
                    k_hash<<<8, 128, 0, stream>>>(gu, c.gu_bytes, dn, c.dn_bytes, d_out + std::size_t(il) * E + e);
                    if (slot) { k_tail<<<1, 512, 0, stream>>>(gu + c.gu_bytes, dn + c.dn_bytes, d_bad); }
                } else { k_hash<<<2, 128, 0, stream>>>(gu, 4096, dn, 4096, d_out + std::size_t(il) * E + e); }
                k_append<<<1, 1, 0, stream>>>(il * E + e, d_log, d_logn);
                double ms = expert_ms(e);
                if (c.jitter) { ms *= (0.3 + (rng() % 1000) / 500.0); }
                spin_ms(ms);
            };
            auto ring_blob = [&](int slot, int part) { return ring[slot][part]; };
            const int M = int(miss_list.size()) - n_pf;
            // ring pre-copies
            CK(cudaEventRecord(ev_x, stream)); CK(cudaStreamWaitEvent(copy, ev_x, 0));
            for (int mi = 0; mi < std::min(kRing, M); ++mi) {
                const int e = miss_list[std::size_t(n_pf + mi)];
                CK(cudaMemcpyAsync(ring_blob(mi, 0), blob(il, e, 0), c.gu_bytes, cudaMemcpyHostToDevice, copy));
                CK(cudaMemcpyAsync(ring_blob(mi, 1), blob(il, e, 1), c.dn_bytes, cudaMemcpyHostToDevice, copy));
                CK(cudaEventRecord(ev_ring_copied[mi], copy));
            }
            spin_ms(0.15 * b_total_ms);  // shared expert
            for (int e : res_list) { consume(e, resident_blob(il, res_slot[il][e], 0), resident_blob(il, res_slot[il][e], 1), false); }
            for (int k = 0; k < n_pf; ++k) {
                const int e = miss_list[std::size_t(k)];
                const int slot = pf.slot_of(e);
                CHECK(slot >= 0);
                pf.wait_ready(slot);
                consume(e, static_cast<const std::uint8_t*>(pf.gu(slot)), static_cast<const std::uint8_t*>(pf.dn(slot)), true);
            }
            pf.note_used(n_pf);
            for (int mi = 0; mi < M; ++mi) {
                const int slot = mi % kRing;
                const int e = miss_list[std::size_t(n_pf + mi)];
                CK(cudaStreamWaitEvent(stream, ev_ring_copied[slot], 0));
                consume(e, ring_blob(slot, 0), ring_blob(slot, 1), true);
                CK(cudaEventRecord(ev_ring_done[slot], stream));
                if (mi + kRing < M) {
                    const int ne = miss_list[std::size_t(n_pf + mi + kRing)];
                    CK(cudaStreamWaitEvent(copy, ev_ring_done[slot], 0));
                    CK(cudaMemcpyAsync(ring_blob(slot, 0), blob(il, ne, 0), c.gu_bytes, cudaMemcpyHostToDevice, copy));
                    CK(cudaMemcpyAsync(ring_blob(slot, 1), blob(il, ne, 1), c.dn_bytes, cudaMemcpyHostToDevice, copy));
                    CK(cudaEventRecord(ev_ring_copied[slot], copy));
                }
            }
            if (c.prefetch) { pf.end_layer(); }
            CK(cudaEventRecord(ev_x, copy)); CK(cudaStreamWaitEvent(stream, ev_x, 0));
            CK(cudaStreamSynchronize(stream));   // read_overflow
        }
        pf.drain();
        CK(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (order_out || expect_order) {
            std::vector<int> log(std::size_t(c.layers + 1) * E * 2);
            int n = 0;
            CK(cudaMemcpy(&n, d_logn, sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(log.data(), d_log, std::size_t(n) * sizeof(int), cudaMemcpyDeviceToHost));
            log.resize(std::size_t(n));
            if (order_out) {
                order_out->assign(c.layers + 1, {});
                for (int tag : log) { (*order_out)[std::size_t(tag / E)].push_back(tag % E); }
            }
            if (expect_order) { *expect_order = expect_per_layer; }
        }
        return ms;
    }
};

// stress: correctness with unique tiny blobs
void stress(int iters) {
    int bad_total = 0;
    std::uint64_t used_total = 0, issued_total = 0;
    for (int it = 0; it < iters; ++it) {
        Cfg c;
        c.verify = true; c.jitter = true;
        c.gu_bytes = 64 * 1024; c.dn_bytes = 32 * 1024;
        c.layers = 23;
        const int s_choices[] = {513, 700, 1024, 2048, 3000, 4096, 5120, 600};
        c.S = s_choices[it % 8];
        c.dead_frac = (it % 3 == 0) ? 0.25 : 0.0;
        c.resident = ((it / 2) % 2) == 1;
        c.prefetch = (it % 5) != 4;       // some legacy iterations as the reference
        c.pool_slots = 8 + (it * 7) % 100;
        c.batch_rda = 1 + (it * 3) % 9;
        c.batch_mla = 1 + (it * 5) % 5;
        c.a_us_per_token = 1.0 + (it % 4) * 3.0;     // compress time: keep the stress fast, vary the interleaving
        c.b_us_per_token = 1.0 + (it % 3) * 2.0;
        c.seed = 100 + unsigned(it);
        Sim s; s.c = c;
        s.init(); s.alloc();
        std::vector<std::uint64_t> ref(std::size_t(c.layers + 1) * E), ref_res(std::size_t(c.layers + 1) * 64);
        s.fill_blobs(&ref, &ref_res);
        std::memset(s.h_meta, 0, std::size_t(c.S) * 12);
        s.calibrate();
        std::vector<std::vector<int>> order, expect;
        std::vector<std::vector<int>> resident;
        s.run(&order, &expect, &resident);
        // check order and hashes
        std::vector<unsigned long long> out(std::size_t(c.layers + 1) * E);
        CK(cudaMemcpy(out.data(), s.d_out, out.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int il = 1; il <= c.layers; ++il) {
            if (order[std::size_t(il)] != expect[std::size_t(il)]) { ++bad; std::fprintf(stderr, "iter %d layer %d: consume order differs\n", it, il); }
            for (int e : expect[std::size_t(il)]) {
                const std::uint64_t want = resident[il][e] >= 0 ? ref_res[std::size_t(il) * 64 + resident[il][e]] : ref[std::size_t(il) * E + e];
                if (out[std::size_t(il) * E + e] != want) { ++bad; std::fprintf(stderr, "iter %d layer %d expert %d: hash mismatch\n", it, il, e); }
            }
        }
        int tail_bad = 0;
        CK(cudaMemcpy(&tail_bad, s.d_bad, sizeof(int), cudaMemcpyDeviceToHost));
        if (tail_bad) { ++bad; std::fprintf(stderr, "iter %d: %d non-zero read-past tail bytes in ring/pool slots\n", it, tail_bad); }
        bad_total += bad;
        used_total += s.pf.stats().used; issued_total += s.pf.stats().issued;
        std::printf("  stress iter %2d S=%4d %-8s pf=%d slots=%3d batch=%d/%d : %s  (pf issued %llu used %llu)\n", it, c.S, c.resident ? "resident" : "streamed", int(c.prefetch), c.pool_slots, c.batch_rda, c.batch_mla, bad ? "MISMATCH" : "ok",
                    (unsigned long long)s.pf.stats().issued, (unsigned long long)s.pf.stats().used);
        // free
        CK(cudaDeviceSynchronize());
        for (int sidx = 0; sidx < kRing; ++sidx) { cudaFree(s.ring[sidx][0]); cudaFree(s.ring[sidx][1]); }
        cudaFree(s.pool); cudaFree(s.h_dev); cudaFreeHost(s.h_host); cudaFree(s.d_meta_src); cudaFree(s.d_meta_dst); cudaFreeHost(s.h_meta);
        cudaFree(s.d_grp); cudaFreeHost(s.h_grp); cudaFree(s.d_route); cudaFreeHost(s.h_route); cudaFree(s.d_cache); cudaFree(s.d_out); cudaFree(s.d_log); cudaFree(s.d_logn); cudaFree(s.d_bad); cudaFreeHost(s.host_blob);
    }
    CHECK(bad_total == 0);
    std::printf("[PASS] stress: %d iterations, prefetch issued %llu used %llu, every consumed expert hash and the consume order match the legacy order\n",
                iters, (unsigned long long)issued_total, (unsigned long long)used_total);
}

void bench(std::vector<int> sizes, int reps) {
    std::printf("simulated 23-layer span loop (spin kernels for compute; real expert bytes; real streams/events/FIFO)\n");
    std::printf("%6s | %-26s | %9s | %9s | %s\n", "S", "mode", "time ms", "vs legacy", "pf issued/used per layer");
    for (int S : sizes) {
        double legacy_ms = 0;
        struct M { const char* name; bool pf, res; };
        const M modes[] = {{"legacy (ring only)", false, false}, {"prefetch, h streamed", true, false}, {"prefetch + h resident", true, true}, {"h resident only", false, true}};
        const int mode_mask = int(sp::env_long("SIM_MODES", 15));   // 1 legacy, 2 pf streamed, 4 pf+resident, 8 resident only
        const int bs = int(sp::env_long("SIM_BATCH_STREAM", 3)), br = int(sp::env_long("SIM_BATCH_RES", 8)), bm = int(sp::env_long("SIM_BATCH_MLA", 3));
        const int slots = int(sp::env_long("SIM_SLOTS", 60)), slots_res = int(sp::env_long("SIM_SLOTS_RES", slots));
        int mode_idx = -1;
        for (const auto& m : modes) {
            ++mode_idx;
            if (!((mode_mask >> mode_idx) & 1)) { continue; }
            double best = 1e30; double issued = 0, used = 0;
            for (int r = 0; r < reps; ++r) {
                Cfg c;
                c.S = S; c.prefetch = m.pf; c.resident = m.res; c.verify = false;
                c.hoist = sp::env_long("SIM_HOIST", 1) != 0; c.tail_pump = sp::env_long("SIM_TAIL_PUMP", 0) != 0; c.pool_slots = m.res ? slots_res : slots; c.batch_rda = m.res ? br : bs; c.batch_mla = bm;
                c.seed = 7;
                Sim s; s.c = c; s.init(); s.alloc();
                s.fill_blobs(nullptr, nullptr);
                std::memset(s.h_meta, 0, std::size_t(c.S) * 12);
                s.calibrate();
                s.run(nullptr, nullptr, nullptr);          // warm (page-in host blobs)
                const double ms = s.run(nullptr, nullptr, nullptr);
                if (ms < best) { best = ms; issued = double(s.pf.stats().issued) / c.layers; used = double(s.pf.stats().used) / c.layers; }
                CK(cudaDeviceSynchronize());
                for (int sidx = 0; sidx < kRing; ++sidx) { cudaFree(s.ring[sidx][0]); cudaFree(s.ring[sidx][1]); }
                cudaFree(s.pool); cudaFree(s.h_dev); cudaFreeHost(s.h_host); cudaFree(s.d_meta_src); cudaFree(s.d_meta_dst); cudaFreeHost(s.h_meta);
                cudaFree(s.d_grp); cudaFreeHost(s.h_grp); cudaFree(s.d_route); cudaFreeHost(s.h_route); cudaFree(s.d_cache); cudaFree(s.d_out); cudaFree(s.d_log); cudaFree(s.d_logn); cudaFree(s.d_bad); cudaFreeHost(s.host_blob);
            }
            if (!m.pf && !m.res) { legacy_ms = best; }
            if (legacy_ms > 0) { std::printf("%6d | %-26s | %9.1f | %8.1f%% | %.1f / %.1f\n", S, m.name, best, 100.0 * (best / legacy_ms - 1.0), issued, used); }
            else { std::printf("%6d | %-26s | %9.1f |       n/a | %.1f / %.1f\n", S, m.name, best, issued, used); }
            std::fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "unit";
    if (mode == "unit") { unit_tests(); return 0; }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { return 77; }
    CK(cudaSetDevice(0));
    if (mode == "stress") {
        unit_tests();
        stress(argc > 2 ? std::atoi(argv[2]) : 24);
        return 0;
    }
    if (mode == "bench") {
        std::vector<int> sizes;
        for (int i = 2; i < argc; ++i) { sizes.push_back(std::atoi(argv[i])); }
        if (sizes.empty()) { sizes = {1024, 2048, 4096, 5120, 8192}; }
        bench(sizes, int(sp::env_long("SIM_REPS", 2)));
        return 0;
    }
    std::fprintf(stderr, "usage: %s unit|stress [iters]|bench [S...]\n", argv[0]);
    return 2;
}
