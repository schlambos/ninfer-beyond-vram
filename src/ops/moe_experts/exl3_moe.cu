// EXL3 routed experts for NInfer. Ported from Basalt-4090 (MIT, gdwrd) exl3_kernels.cu,
// exl3_rows.cuh, exl3_in_out.cuh, exl3_dequant.cuh and prefill/expert_fp16.cpp; the trellis layout,
// mul1 codebook and tile order are ExLlamaV3's (MIT, commit bd1f519172406a9560bd5c90e61000691bb69a07,
// Copyright (c) 2025 Turboderp).
#include "exl3_moe.h"

#include "core/qtype.h"
#include "ops/common/cublas_call.h"

#include "exl3/exl3_common.cuh"
#include "exl3/exl3_dequant.cuh"
#include "exl3/exl3_in_out.cuh"
#include "exl3/exl3_rows.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {
namespace ek = exl3_kernels;

constexpr int kDqRing = 8;
constexpr int kDqChunk = 2048;

inline std::size_t al256(std::size_t n) { return (n + 255) & ~std::size_t(255); }

std::size_t exl3_act_scratch_bytes(std::size_t cap, int ne, int nf) {
    const std::size_t c = cap, f = sizeof(float), h = 2;
    auto split = [&](std::size_t rows, int n) {
        return 2 * al256(rows * std::size_t(n) * h) + al256(rows * std::size_t(n / ek::kHad) * f);
    };
    return split(2 * c, ne) + al256(2 * c * std::size_t(nf) * f) + split(c, nf) +
           al256(c * std::size_t(ne) * f);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("exl3_moe: ") + what + ": " + cudaGetErrorString(e));
    }
}

void check_blas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("exl3_moe: ") + what + " failed (" +
                                 std::to_string(int(st)) + ")");
    }
}

__global__ void build_groups_kernel(const void* const* gate_table, const void* const* up_table,
                                    const void* const* down_table, const int32_t* bounds,
                                    const int32_t* sorted, const int32_t* active,
                                    const int32_t* active_count, int experts, int top,
                                    unsigned long long* grp_gate, unsigned long long* grp_up,
                                    unsigned long long* grp_down, int32_t* grp_start,
                                    int32_t* ent_dst, int32_t* ent_tok, int32_t* n_groups) {
    const int ng = *active_count;
    if (threadIdx.x == 0) { *n_groups = ng; }
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        const int e = active[g];
        grp_gate[g] = reinterpret_cast<unsigned long long>(gate_table[e]);
        grp_up[g]   = reinterpret_cast<unsigned long long>(up_table[e]);
        grp_down[g] = reinterpret_cast<unsigned long long>(down_table[e]);
        grp_start[g] = bounds[e];
    }
    const int entries = bounds[experts];
    if (threadIdx.x == 0) { grp_start[ng] = entries; }
    for (int i = threadIdx.x; i < entries; i += blockDim.x) {
        const int p = sorted[i];
        ent_dst[i]  = p;
        ent_tok[i]  = p / top;
    }
}

template <int NWARP>
void launch_rows_k2(int k2, dim3 grid, cudaStream_t s, const ek::RowsArgs& a) {
    switch (k2) {
    case 6: ek::launch_pdl(ek::exl3_rows_kernel<6, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
    case 7: ek::launch_pdl(ek::exl3_rows_kernel<7, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
    case 8: ek::launch_pdl(ek::exl3_rows_kernel<8, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
    default: throw std::invalid_argument("exl3_moe: unsupported bitrate");
    }
}

template <int NWARP, int MINBLK>
void launch_narrow_band2_k2(int k2, dim3 grid, cudaStream_t s, const ek::RowsArgs& a) {
    switch (k2) {
    case 6: ek::launch_pdl(ek::exl3_rows_narrow_band2_kernel<6, NWARP, MINBLK>, grid, dim3(32 * NWARP), 0, s, a); break;
    case 7: ek::launch_pdl(ek::exl3_rows_narrow_band2_kernel<7, NWARP, MINBLK>, grid, dim3(32 * NWARP), 0, s, a); break;
    case 8: ek::launch_pdl(ek::exl3_rows_narrow_band2_kernel<8, NWARP, MINBLK>, grid, dim3(32 * NWARP), 0, s, a); break;
    default: throw std::invalid_argument("exl3_moe: unsupported bitrate");
    }
}

void launch_rows(int k2, dim3 grid, cudaStream_t s, const ek::RowsArgs& a, bool narrow_decode) {
    const int nb = a.n_in / ek::kHad;
    if (narrow_decode && (a.n_out % 32 == 0) && (nb % 5 == 0)) {
        const dim3 grid2(grid.x / 2, grid.y);
        launch_narrow_band2_k2<5, 4>(k2, grid2, s, a);
        return;
    }
    if (nb % 5 == 0) { launch_rows_k2<5>(k2, grid, s, a); }
    else { launch_rows_k2<8>(k2, grid, s, a); }
}

// Prefill helpers (vectorized)
__global__ void exl3_gather_bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ x,
                                               const int32_t* __restrict__ sorted, int e0, int cnt,
                                               int top, int hidden, __half* __restrict__ dst) {
    const int row = int(blockIdx.y);
    if (row >= cnt) return;
    const int tok = sorted[e0 + row] / top;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + std::size_t(tok) * hidden);
    uint4* dst4 = reinterpret_cast<uint4*>(dst + std::size_t(row) * hidden);
    const int n4 = hidden >> 3;
    for (int c = int(blockIdx.x) * blockDim.x + threadIdx.x; c < n4;
         c += int(gridDim.x) * blockDim.x) {
        const uint4 v = src4[c];
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&v);
        __half2 h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(bf[i]);
            h[i] = __floats2half2_rn(f.x, f.y);
        }
        dst4[c] = *reinterpret_cast<const uint4*>(h);
    }
}

__global__ void exl3_swiglu_interleaved_f16_kernel(const __half* __restrict__ gu, int cnt, int nf,
                                                   __half* __restrict__ hh) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(cnt) * (nf >> 1);
    if (idx >= total) return;
    const __half2* gu2 = reinterpret_cast<const __half2*>(gu);
    const float2 p0 = __half22float2(gu2[2 * idx]);
    const float2 p1 = __half22float2(gu2[2 * idx + 1]);
    const float o0 = (p0.x / (1.0f + __expf(-p0.x))) * p0.y;
    const float o1 = (p1.x / (1.0f + __expf(-p1.x))) * p1.y;
    reinterpret_cast<__half2*>(hh)[idx] = __floats2half2_rn(o0, o1);
}

__global__ void exl3_scatter_f16_fixed_kernel(const __half* __restrict__ dm,
                                              const int32_t* __restrict__ sorted,
                                              const float* __restrict__ weights, int e0, int cnt,
                                              int top, int hidden,
                                              unsigned long long* __restrict__ fixed_out) {
    const int row = int(blockIdx.y);
    if (row >= cnt) return;
    const int p = sorted[e0 + row];
    const int tok = p / top;
    const float w = weights[p];
    const __half* src_row = dm + std::size_t(row) * hidden;
    unsigned long long* dst_row = fixed_out + std::size_t(tok) * hidden;
    for (int c = int(blockIdx.x) * blockDim.x + threadIdx.x; c < hidden;
         c += int(gridDim.x) * blockDim.x) {
        const long long q = llrintf(ldexpf(w * __half2float(src_row[c]), 32));
        atomicAdd(dst_row + c, static_cast<unsigned long long>(q));
    }
}

__global__ void exl3_scatter_f16_fp32_kernel(const __half* __restrict__ dm,
                                             const int32_t* __restrict__ sorted,
                                             const float* __restrict__ weights, int e0, int cnt,
                                             int top, int hidden, float* __restrict__ fp32_out) {
    const int row = int(blockIdx.y);
    if (row >= cnt) return;
    const int p = sorted[e0 + row];
    const int tok = p / top;
    const float w = weights[p];
    const __half* src_row = dm + std::size_t(row) * hidden;
    float* dst_row = fp32_out + std::size_t(tok) * hidden;
    for (int c = int(blockIdx.x) * blockDim.x + threadIdx.x; c < hidden;
         c += int(gridDim.x) * blockDim.x) {
        atomicAdd(dst_row + c, w * __half2float(src_row[c]));
    }
}

void launch_dequant(int k2, ek::DqArgs& a, int nm, cudaStream_t s) {
    int base = 0;
    for (int i = 0; i < nm; ++i) {
        ek::DqMat& M = a.m[i];
        M.nkb = M.n_in / ek::kHad;
        M.blocks = M.nkb * (M.n_out / ek::kHad);
        M.base = base;
        base += M.blocks;
    }
    a.nm = nm;
    if (base <= 0) return;
    switch (k2) {
    case 6:
        ek::set_smem<6, 0>();
        ek::exl3_dequant_kernel<6, 0><<<unsigned(base), ek::kDqT, ek::kDqSmem, s>>>(a);
        break;
    case 7:
        ek::set_smem<7, 0>();
        ek::exl3_dequant_kernel<7, 0><<<unsigned(base), ek::kDqT, ek::kDqSmem, s>>>(a);
        break;
    case 8:
        ek::set_smem<8, 0>();
        ek::exl3_dequant_kernel<8, 0><<<unsigned(base), ek::kDqT, ek::kDqSmem, s>>>(a);
        break;
    default:
        throw std::invalid_argument("exl3_moe: unsupported dequant bitrate");
    }
    check("exl3 dequant");
}

struct PrefillSync {
    cudaStream_t dq_stream = nullptr;
    cudaEvent_t dq_done[kDqRing]{};
    cudaEvent_t dq_free[kDqRing]{};
    cudaEvent_t dq_end = nullptr;
    int32_t* h_meta = nullptr; // pinned: [1 active_count | (E+1) bounds | E active]
    const void** h_ptrs = nullptr; // pinned: [3 * E]
    int h_cap = 0;
    bool ready = false;
    void ensure(int experts = 512) {
        if (!ready) {
            if (cudaStreamCreateWithFlags(&dq_stream, cudaStreamNonBlocking) != cudaSuccess) {
                throw std::runtime_error("exl3_moe: failed to create dq_stream");
            }
            for (int i = 0; i < kDqRing; ++i) {
                cudaEventCreateWithFlags(&dq_done[i], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&dq_free[i], cudaEventDisableTiming);
            }
            cudaEventCreateWithFlags(&dq_end, cudaEventDisableTiming);
            ready = true;
        }
        if (experts > h_cap) {
            if (h_meta) cudaFreeHost(h_meta);
            if (h_ptrs) cudaFreeHost(h_ptrs);
            cudaHostAlloc(&h_meta, std::size_t(2 * experts + 4) * sizeof(int32_t), cudaHostAllocDefault);
            cudaHostAlloc(&h_ptrs, std::size_t(3 * experts) * sizeof(void*), cudaHostAllocDefault);
            h_cap = experts;
        }
    }
};

PrefillSync& prefill_sync_for_device() {
    static std::mutex mu;
    static std::array<PrefillSync, 16> per_dev;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= int(per_dev.size())) dev = 0;
    std::lock_guard<std::mutex> lock(mu);
    per_dev[dev].ensure();
    return per_dev[dev];
}

int k2_of(QType format) {
    return format == QType::EXL3_3_ROW_FP16   ? 6
         : format == QType::EXL3_3_5_ROW_FP16 ? 7
                                               : 8;
}

} // namespace

bool exl3_moe_type_supported(QType format) noexcept {
    static const int cc_major = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { return 0; }
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return 0;
        }
        return major;
    }();
    if (cc_major < 8) { return false; }
    return format == QType::EXL3_3_ROW_FP16 || format == QType::EXL3_3_5_ROW_FP16 ||
           format == QType::EXL3_4_ROW_FP16;
}

std::size_t exl3_moe_scratch_bytes(int pairs, int experts, int hidden, int width) {
    const std::size_t p = pairs > 0 ? std::size_t(pairs) : 1, e = std::size_t(experts) + 1;
    std::size_t off = 0;
    off = al256(off + e * sizeof(unsigned long long)); // grp_gate
    off = al256(off + e * sizeof(unsigned long long)); // grp_up
    off = al256(off + e * sizeof(unsigned long long)); // grp_down
    off = al256(off + e * sizeof(int32_t));            // grp_start
    off = al256(off + p * sizeof(int32_t));            // ent_dst
    off = al256(off + p * sizeof(int32_t));            // ent_tok
    off = al256(off + 256);                            // n_groups
    return off + al256(exl3_act_scratch_bytes(p, hidden, width));
}

std::size_t exl3_moe_prefill_scratch_bytes(int hidden, int width) {
    const std::size_t gu_bytes = al256(std::size_t(2) * width * hidden * sizeof(__half));
    const std::size_t dn_bytes = al256(std::size_t(hidden) * width * sizeof(__half));
    const std::size_t xs_bytes = al256(std::size_t(kDqChunk) * hidden * sizeof(__half));
    const std::size_t gu_act   = al256(std::size_t(kDqChunk) * 2 * width * sizeof(__half));
    const std::size_t hh_bytes = al256(std::size_t(kDqChunk) * width * sizeof(__half));
    const std::size_t dm_bytes = al256(std::size_t(kDqChunk) * hidden * sizeof(__half));
    return std::size_t(kDqRing) * (gu_bytes + dn_bytes) + xs_bytes + gu_act + hh_bytes + dm_bytes;
}

void exl3_moe_grouped(int hidden, int width, int top, int experts, QType gate_type, QType up_type,
                      QType down_type, const void* const* gate_table, const void* const* up_table,
                      const void* const* down_table, const int32_t* bounds, const int32_t* sorted,
                      const int32_t* active, const int32_t* active_count, int pairs,
                      const void* x_bf16, float* rows_out, unsigned long long* fixed_out,
                      const float* weights, void* scratch, cudaStream_t stream) {
    // Also guard per call so a cached type check on one device cannot enable another sm_75 device.
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        major < 8) {
        throw std::runtime_error("exl3_moe: EXL3 tensor-core kernels require sm_80 or newer (unsupported on sm_75)");
    }
    if (!exl3_moe_type_supported(gate_type) || gate_type != up_type ||
        !exl3_moe_type_supported(down_type)) {
        throw std::invalid_argument("exl3_moe: unsupported EXL3 bank formats");
    }
    if (pairs <= 0) { return; }
    const int k2g = k2_of(gate_type);
    const int k2d = k2_of(down_type);
    const int ne = hidden, nf = width;
    const std::size_t vec_off_g = std::size_t(nf) * ne * k2g / 16;
    const std::size_t vec_off_d = std::size_t(ne) * nf * k2d / 16;
    const std::size_t cap = std::size_t(pairs), e = std::size_t(experts) + 1;
    uint8_t* p = static_cast<uint8_t*>(scratch);
    auto take = [&](std::size_t bytes) {
        uint8_t* r = p;
        p += al256(bytes);
        return r;
    };
    auto* gg = reinterpret_cast<unsigned long long*>(take(e * sizeof(unsigned long long)));
    auto* gu = reinterpret_cast<unsigned long long*>(take(e * sizeof(unsigned long long)));
    auto* gd = reinterpret_cast<unsigned long long*>(take(e * sizeof(unsigned long long)));
    auto* gs = reinterpret_cast<int32_t*>(take(e * sizeof(int32_t)));
    auto* ed = reinterpret_cast<int32_t*>(take(cap * sizeof(int32_t)));
    auto* et = reinterpret_cast<int32_t*>(take(cap * sizeof(int32_t)));
    auto* ng = reinterpret_cast<int32_t*>(take(256));
    build_groups_kernel<<<1, 1024, 0, stream>>>(
        gate_table, up_table, down_table, bounds, sorted, active, active_count, experts, top, gg,
        gu, gd, gs, ed, et, ng);
    check("exl3 groups");

    uint8_t* sp = p;
    auto split = [&](std::size_t rows, int n, ek::ActRef& r) {
        r.hi = reinterpret_cast<__half*>(sp);
        sp += al256(rows * std::size_t(n) * sizeof(__half));
        r.lo = reinterpret_cast<__half*>(sp);
        sp += al256(rows * std::size_t(n) * sizeof(__half));
        r.inv = reinterpret_cast<float*>(sp);
        sp += al256(rows * std::size_t(n / ek::kHad) * sizeof(float));
    };
    ek::ActRef xa, ha;
    split(2 * cap, ne, xa);
    float* gu_out = reinterpret_cast<float*>(sp);
    sp += al256(2 * cap * std::size_t(nf) * sizeof(float));
    split(cap, nf, ha);
    float* dn_out = reinterpret_cast<float*>(sp);
    const unsigned gy = unsigned(std::min<int>(experts, pairs));
    const dim3 grid_gu(unsigned(2 * nf / 16), gy);
    const dim3 grid_d(unsigned(ne / 16), gy);
    const dim3 grid_in(unsigned(2 * ne / ek::kHad), unsigned(cap));
    const dim3 grid_mid(unsigned(nf / ek::kHad), unsigned(cap));
    const dim3 grid_out(unsigned(ne / ek::kHad), unsigned(cap));
    ek::RowsArgs rgu{gg, gu, gs, ng, xa, gu_out, 0, 0, (long long)cap, 2, ne, nf};
    ek::RowsArgs rd{gd, nullptr, gs, ng, ha, dn_out, 0, 0, (long long)cap, 1, nf, ne};

    // Dedicated NARROW 2-band kernel is exact whenever every expert has <= 4 pairs (guaranteed when tokens <= 4).
    const bool narrow_decode = (pairs <= 16 * top);
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    ek::exl3_in_kernel<<<grid_in, ek::kHad, 0, stream>>>(gg, gu, gs, ng, et, x, xa, vec_off_g,
                                                         vec_off_g, ne, nf, (long long)cap);
    launch_rows(k2g, grid_gu, stream, rgu, narrow_decode);
    ek::launch_pdl(ek::exl3_mid_kernel, grid_mid, dim3(ek::kHad), 0, stream, gg, gu, gd, gs, ng,
                   gu_out, ha, vec_off_g, vec_off_g, vec_off_d, ne, nf, (long long)cap, 0.0f);
    launch_rows(k2d, grid_d, stream, rd, narrow_decode);
    if (fixed_out != nullptr && weights != nullptr) {
        ek::launch_pdl(ek::exl3_out_fixed_kernel, grid_out, dim3(ek::kHad), 0, stream, gd, gs, ng,
                       ed, et, weights, dn_out, fixed_out, vec_off_d, ne, nf);
    } else {
        ek::launch_pdl(ek::exl3_out_kernel, grid_out, dim3(ek::kHad), 0, stream, gd, gs, ng, ed,
                       dn_out, rows_out, vec_off_d, ne, nf);
    }
    check("exl3 chain");
}

void exl3_moe_prefill_fp16(int hidden, int width, int top, int experts, QType gate_type,
                           QType up_type, QType down_type, const void* const* gate_table,
                           const void* const* up_table, const void* const* down_table,
                           const int32_t* bounds, const int32_t* sorted, const int32_t* active,
                           const int32_t* active_count, int tokens, const void* x_bf16,
                           const float* weights, unsigned long long* fixed_out, float* fp32_out,
                           void* scratch, cudaStream_t stream) {
    if (!exl3_moe_type_supported(gate_type) || gate_type != up_type ||
        !exl3_moe_type_supported(down_type)) {
        throw std::invalid_argument("exl3_moe_prefill_fp16: unsupported EXL3 bank formats");
    }
    if (tokens <= 0) return;

    PrefillSync& sync = prefill_sync_for_device();
    sync.ensure(experts);
    int32_t* h_ng = sync.h_meta;
    int32_t* h_bounds = sync.h_meta + 1;
    int32_t* h_active = sync.h_meta + 2 + experts;
    const void** h_gate = sync.h_ptrs;
    const void** h_up   = sync.h_ptrs + experts;
    const void** h_down = sync.h_ptrs + 2 * experts;
    cudaMemcpyAsync(h_ng, active_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_bounds, bounds, std::size_t(experts + 1) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_active, active, std::size_t(experts) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_gate, gate_table, std::size_t(experts) * sizeof(void*),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_up, up_table, std::size_t(experts) * sizeof(void*),
                    cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_down, down_table, std::size_t(experts) * sizeof(void*),
                    cudaMemcpyDeviceToHost, stream);
    if (fixed_out == nullptr && fp32_out != nullptr) {
        cudaMemsetAsync(fp32_out, 0, std::size_t(tokens) * hidden * sizeof(float), stream);
    }
    cudaStreamSynchronize(stream);
    const int32_t ng = *h_ng;
    if (ng <= 0) return;

    const int k2g = k2_of(gate_type);
    const int k2d = k2_of(down_type);
    const int ne = hidden, nf = width;
    const std::size_t vec_off_g = std::size_t(nf) * ne * k2g / 16;
    const std::size_t vec_off_d = std::size_t(ne) * nf * k2d / 16;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    auto take = [&](std::size_t bytes) {
        uint8_t* r = p;
        p += al256(bytes);
        return r;
    };
    const std::size_t gu_bytes = std::size_t(2) * nf * ne * sizeof(__half);
    const std::size_t dn_bytes = std::size_t(ne) * nf * sizeof(__half);
    uint16_t* dq_gu[kDqRing];
    uint16_t* dq_d[kDqRing];
    for (int i = 0; i < kDqRing; ++i) {
        dq_gu[i] = reinterpret_cast<uint16_t*>(take(gu_bytes));
        dq_d[i]  = reinterpret_cast<uint16_t*>(take(dn_bytes));
    }
    __half* Xs = reinterpret_cast<__half*>(take(std::size_t(kDqChunk) * ne * sizeof(__half)));
    __half* GU = reinterpret_cast<__half*>(take(std::size_t(kDqChunk) * 2 * nf * sizeof(__half)));
    __half* Hh = reinterpret_cast<__half*>(take(std::size_t(kDqChunk) * nf * sizeof(__half)));
    __half* Dm = reinterpret_cast<__half*>(take(std::size_t(kDqChunk) * ne * sizeof(__half)));

    int dq_of[kDqRing];
    for (int i = 0; i < kDqRing; ++i) dq_of[i] = -1;

    // Ensure dq_stream waits for prior compute on stream (e.g. expert staging) before touching ring.
    cudaEventRecord(sync.dq_end, stream);
    cudaStreamWaitEvent(sync.dq_stream, sync.dq_end, 0);

    detail::CublasCall blas(stream);
    const float alpha = 1.0f, beta = 0.0f;
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);

    for (int j = 0; j < ng; ++j) {
        const int q = j % kDqRing;
        if (dq_of[q] != j) {
            const int run = std::min<int>(ek::kDqBatch, ng - j);
            ek::DqArgs gu_args{};
            ek::DqArgs dn_args{};
            for (int i = 0; i < run; ++i) {
                const int qi = (j + i) % kDqRing;
                if (dq_of[qi] >= 0) {
                    cudaStreamWaitEvent(sync.dq_stream, sync.dq_free[qi], 0);
                }
                const int e = h_active[j + i];
                const uint8_t* gp = static_cast<const uint8_t*>(h_gate[e]);
                const uint8_t* up = static_cast<const uint8_t*>(h_up[e]);
                const uint8_t* dp = static_cast<const uint8_t*>(h_down[e]);
                // Interleaved gate (row 2r) and up (row 2r+1)
                gu_args.m[2 * i] = ek::DqMat{
                    reinterpret_cast<const uint32_t*>(gp),
                    reinterpret_cast<const __half*>(gp + vec_off_g),
                    reinterpret_cast<const __half*>(gp + vec_off_g + std::size_t(ne) * 2),
                    dq_gu[qi], ne, nf, 2, 0, 0, 0, 0};
                gu_args.m[2 * i + 1] = ek::DqMat{
                    reinterpret_cast<const uint32_t*>(up),
                    reinterpret_cast<const __half*>(up + vec_off_g),
                    reinterpret_cast<const __half*>(up + vec_off_g + std::size_t(ne) * 2),
                    dq_gu[qi], ne, nf, 2, 1, 0, 0, 0};
                dn_args.m[i] = ek::DqMat{
                    reinterpret_cast<const uint32_t*>(dp),
                    reinterpret_cast<const __half*>(dp + vec_off_d),
                    reinterpret_cast<const __half*>(dp + vec_off_d + std::size_t(nf) * 2),
                    dq_d[qi], nf, ne, 1, 0, 0, 0, 0};
            }
            launch_dequant(k2g, gu_args, 2 * run, sync.dq_stream);
            launch_dequant(k2d, dn_args, run, sync.dq_stream);
            for (int i = 0; i < run; ++i) {
                const int qi = (j + i) % kDqRing;
                cudaEventRecord(sync.dq_done[qi], sync.dq_stream);
                dq_of[qi] = j + i;
            }
        }
        cudaStreamWaitEvent(stream, sync.dq_done[q], 0);
        const int e = h_active[j];
        const int e0 = h_bounds[e];
        const int e1 = h_bounds[e + 1];
        const int total_rows = e1 - e0;
        for (int off = 0; off < total_rows; off += kDqChunk) {
            const int cnt = std::min<int>(kDqChunk, total_rows - off);
            const dim3 g_grid(unsigned((ne + 255) / 256), unsigned(cnt));
            const dim3 g_vec(unsigned(((ne >> 3) + 127) / 128), unsigned(cnt));
            exl3_gather_bf16_to_f16_kernel<<<g_vec, 128, 0, stream>>>(
                x, sorted, e0 + off, cnt, top, ne, Xs);
            check_blas(cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, 2 * nf, cnt, ne,
                                    &alpha, dq_gu[q], CUDA_R_16F, ne, Xs, CUDA_R_16F, ne, &beta,
                                    GU, CUDA_R_16F, 2 * nf, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "prefill gu gemm");
            const unsigned sw_blocks = unsigned((std::size_t(cnt) * (nf >> 1) + 255) / 256);
            exl3_swiglu_interleaved_f16_kernel<<<sw_blocks, 256, 0, stream>>>(GU, cnt, nf, Hh);
            check_blas(cublasGemmEx(blas.handle(), CUBLAS_OP_T, CUBLAS_OP_N, ne, cnt, nf,
                                    &alpha, dq_d[q], CUDA_R_16F, nf, Hh, CUDA_R_16F, nf, &beta,
                                    Dm, CUDA_R_16F, ne, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "prefill down gemm");
            if (fixed_out != nullptr) {
                exl3_scatter_f16_fixed_kernel<<<g_grid, 256, 0, stream>>>(
                    Dm, sorted, weights, e0 + off, cnt, top, ne, fixed_out);
            } else {
                exl3_scatter_f16_fp32_kernel<<<g_grid, 256, 0, stream>>>(
                    Dm, sorted, weights, e0 + off, cnt, top, ne, fp32_out);
            }
        }
        cudaEventRecord(sync.dq_free[q], stream);
    }
    cudaEventRecord(sync.dq_end, sync.dq_stream);
    cudaStreamWaitEvent(stream, sync.dq_end, 0);
    check("exl3 prefill fp16");
}

} // namespace ninfer::ops
