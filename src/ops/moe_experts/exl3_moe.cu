// EXL3 routed experts for NInfer. Ported from Basalt-4090 (MIT, gdwrd) exl3_kernels.cu and headers; the
// trellis layout, mul1 codebook and tile order are ExLlamaV3\x27s (MIT, commit
// bd1f519172406a9560bd5c90e61000691bb69a07, Copyright (c) 2025 Turboderp).
#include "exl3_moe.h"

#include "core/qtype.h"

#include "exl3/exl3_common.cuh"
#include "exl3/exl3_in_out.cuh"
#include "exl3/exl3_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {
namespace ek = exl3_kernels;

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
        grp_up[g] = reinterpret_cast<unsigned long long>(up_table[e]);
        grp_down[g] = reinterpret_cast<unsigned long long>(down_table[e]);
        grp_start[g] = bounds[e];
    }
    const int entries = bounds[experts];
    if (threadIdx.x == 0) { grp_start[ng] = entries; }
    for (int i = threadIdx.x; i < entries; i += blockDim.x) {
        const int p = sorted[i];
        ent_dst[i] = p;
        ent_tok[i] = p / top;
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

void launch_rows(int k2, dim3 grid, cudaStream_t s, const ek::RowsArgs& a) {
    const int nb = a.n_in / ek::kHad;
    if (nb % 5 == 0) { launch_rows_k2<5>(k2, grid, s, a); }
    else { launch_rows_k2<8>(k2, grid, s, a); }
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
    off = al256(off + sizeof(int32_t) + 252);          // n_groups (256-aligned block)
    off = al256(off);
    return off + al256(exl3_act_scratch_bytes(p, hidden, width));
}

void exl3_moe_grouped(int hidden, int width, int top, int experts, QType gate_type, QType up_type,
                      QType down_type, const void* const* gate_table, const void* const* up_table,
                      const void* const* down_table, const int32_t* bounds, const int32_t* sorted,
                      const int32_t* active, const int32_t* active_count, int pairs,
                      const void* x_bf16, float* rows_out, void* scratch, cudaStream_t stream) {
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
    const int k2g = int(gate_type == QType::EXL3_3_ROW_FP16   ? 6
                       : gate_type == QType::EXL3_3_5_ROW_FP16 ? 7
                                                               : 8);
    const int k2d = int(down_type == QType::EXL3_3_ROW_FP16   ? 6
                       : down_type == QType::EXL3_3_5_ROW_FP16 ? 7
                                                               : 8);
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
        gate_table, up_table, down_table, bounds, sorted, active, active_count, experts, top, gg, gu, gd,
        gs, ed, et, ng);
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
    (void)dn_out;
    const unsigned gy = unsigned(std::min<int>(experts, pairs));
    const dim3 grid_gu(unsigned(2 * nf / 16), gy);
    const dim3 grid_d(unsigned(ne / 16), gy);
    const dim3 grid_in(unsigned(2 * ne / ek::kHad), unsigned(cap));
    const dim3 grid_mid(unsigned(nf / ek::kHad), unsigned(cap));
    const dim3 grid_out(unsigned(ne / ek::kHad), unsigned(cap));
    ek::RowsArgs rgu{gg, gu, gs, ng, xa, gu_out, 0, 0, (long long)cap, 2, ne, nf};
    ek::RowsArgs rd{gd, nullptr, gs, ng, ha, reinterpret_cast<float*>(sp), 0, 0, (long long)cap, 1, nf, ne};
    float* out = rows_out;
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    ek::exl3_in_kernel<<<grid_in, ek::kHad, 0, stream>>>(gg, gu, gs, ng, et, x, xa, vec_off_g, vec_off_g,
                                                         ne, nf, (long long)cap);
    {
        const int nb = ne / ek::kHad;
        if (nb % 5 == 0) {
            switch (k2g) {
            case 6: ek::launch_pdl(ek::exl3_rows_kernel<6, 0, 5>, grid_gu, dim3(160), 0, stream, rgu); break;
            case 7: ek::launch_pdl(ek::exl3_rows_kernel<7, 0, 5>, grid_gu, dim3(160), 0, stream, rgu); break;
            default: ek::launch_pdl(ek::exl3_rows_kernel<8, 0, 5>, grid_gu, dim3(160), 0, stream, rgu); break;
            }
        } else {
            switch (k2g) {
            case 6: ek::launch_pdl(ek::exl3_rows_kernel<6, 0, 8>, grid_gu, dim3(256), 0, stream, rgu); break;
            case 7: ek::launch_pdl(ek::exl3_rows_kernel<7, 0, 8>, grid_gu, dim3(256), 0, stream, rgu); break;
            default: ek::launch_pdl(ek::exl3_rows_kernel<8, 0, 8>, grid_gu, dim3(256), 0, stream, rgu); break;
            }
        }
    }
    ek::launch_pdl(ek::exl3_mid_kernel, grid_mid, dim3(ek::kHad), 0, stream, gg, gu, gd, gs, ng, gu_out,
                   ha, vec_off_g, vec_off_g, vec_off_d, ne, nf, (long long)cap, 0.0f);
    {
        const int nb = nf / ek::kHad;
        const float* dn_out_c = reinterpret_cast<const float*>(sp);
        // dn buffer is at sp + al256(factor)? recompute via rd.out pointer
        (void)dn_out_c;
        if (nb % 5 == 0) {
            switch (k2d) {
            case 6: ek::launch_pdl(ek::exl3_rows_kernel<6, 0, 5>, grid_d, dim3(160), 0, stream, rd); break;
            case 7: ek::launch_pdl(ek::exl3_rows_kernel<7, 0, 5>, grid_d, dim3(160), 0, stream, rd); break;
            default: ek::launch_pdl(ek::exl3_rows_kernel<8, 0, 5>, grid_d, dim3(160), 0, stream, rd); break;
            }
        } else {
            switch (k2d) {
            case 6: ek::launch_pdl(ek::exl3_rows_kernel<6, 0, 8>, grid_d, dim3(256), 0, stream, rd); break;
            case 7: ek::launch_pdl(ek::exl3_rows_kernel<7, 0, 8>, grid_d, dim3(256), 0, stream, rd); break;
            default: ek::launch_pdl(ek::exl3_rows_kernel<8, 0, 8>, grid_d, dim3(256), 0, stream, rd); break;
            }
        }
        ek::launch_pdl(ek::exl3_out_kernel, grid_out, dim3(ek::kHad), 0, stream, gd, gs, ng, ed, rd.out,
                       out, vec_off_d, ne, nf);
    }
    check("exl3 chain");
}

} // namespace ninfer::ops
