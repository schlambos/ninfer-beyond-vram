#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/ggml_bridge_vec.cuh"
#include "ops/linear/gguf/hy4_moe_streaming.cuh"

#include <stdexcept>

namespace ninfer::ops::gguf {

void hy4_moe_gu_clamped_q8(const Hy4StreamGuLaunch& args, cudaStream_t stream) {
    const int pairs = args.tokens * args.top_k;
    if (pairs <= 0) { return; }
    const std::size_t x_off   = vector_activation_scales_offset(args.lat, args.tokens);
    const std::size_t out_off = vector_activation_scales_offset(args.width, pairs);
    detail::vec::Hy4StreamGuArgs p{};
    p.gu_tables    = args.gu_tables;
    p.row_bytes    = args.row_bytes;
    p.width        = args.width;
    p.lat          = args.lat;
    p.top_k        = args.top_k;
    p.pairs        = pairs;
    p.swiglu_limit = args.swiglu_limit;
    p.ids          = args.ids;
    p.expert_list  = args.expert_list;
    p.x_qs         = static_cast<const std::int8_t*>(args.x_q8);
    p.x_ds         = reinterpret_cast<const half2*>(static_cast<const std::byte*>(args.x_q8) + x_off);
    p.x_guard      = args.x_guard;
    p.out_qs       = args.out_q8 ? static_cast<std::int8_t*>(args.out_q8) : nullptr;
    p.out_ds       = args.out_q8
                         ? reinterpret_cast<half2*>(static_cast<std::byte*>(args.out_q8) + out_off)
                         : nullptr;
    p.out_fp32     = args.out_fp32;
    p.ctrl         = static_cast<ninfer::streaming::StreamLayerCtrl*>(args.ctrl);
    p.d_sequence   = args.d_sequence;

    const int blocks  = multiprocessor_count();
    const bool st     = args.ctrl != nullptr;
    const bool fp32   = args.out_fp32 != nullptr;
    auto go = [&]<int T>() {
        if (fp32) {
            if (st) {
                ninfer::pdl::launch_arch(blocks, 128, 0, stream,
                                         detail::vec::hy4_moe_gu_clamped_q8_kernel<T, true, true>, p);
            } else {
                ninfer::pdl::launch_arch(blocks, 128, 0, stream,
                                         detail::vec::hy4_moe_gu_clamped_q8_kernel<T, false, true>, p);
            }
        } else {
            if (st) {
                ninfer::pdl::launch_arch(blocks, 128, 0, stream,
                                         detail::vec::hy4_moe_gu_clamped_q8_kernel<T, true, false>, p);
            } else {
                ninfer::pdl::launch_arch(blocks, 128, 0, stream,
                                         detail::vec::hy4_moe_gu_clamped_q8_kernel<T, false, false>, p);
            }
        }
    };
    if (args.tokens <= 1) { go.template operator()<1>(); }
    else if (args.tokens <= 2) { go.template operator()<2>(); }
    else if (args.tokens <= 4) { go.template operator()<4>(); }
    else { go.template operator()<8>(); }
    detail::check(cudaGetLastError(), "hy4_moe_gu_clamped_q8 launch");
}

void hy4_moe_down_streaming(const Hy4StreamDownLaunch& args, cudaStream_t stream) {
    const int pairs = args.tokens * args.top_k;
    if (pairs <= 0) { return; }
    const std::size_t mid_off = vector_activation_scales_offset(args.width, pairs);
    detail::vec::Hy4StreamDownArgs p{};
    p.dn_tables   = args.dn_tables;
    p.row_bytes   = args.row_bytes;
    p.lat         = args.lat;
    p.width       = args.width;
    p.top_k       = args.top_k;
    p.pairs       = pairs;
    p.ids         = args.ids;
    p.expert_list = args.expert_list;
    p.weights     = args.weights;
    p.mid_qs      = static_cast<const std::int8_t*>(args.mid_q8);
    p.mid_ds      = reinterpret_cast<const half2*>(static_cast<const std::byte*>(args.mid_q8) + mid_off);
    p.fixed_sums  = args.fixed_sums;
    p.ctrl        = static_cast<ninfer::streaming::StreamLayerCtrl*>(args.ctrl);
    p.retire      = static_cast<ninfer::streaming::StreamHostRetire*>(args.retire);
    p.d_sequence  = args.d_sequence;
    p.layer_idx   = args.layer_idx;

    const int blocks = multiprocessor_count();
    const bool st    = args.ctrl != nullptr;
    auto go_type = [&]<ggml_type GT>() {
        auto go_t = [&]<int T>() {
            if (st) {
                ninfer::pdl::launch_arch(blocks, 128, 0, stream,
                                         detail::vec::hy4_moe_down_streaming_kernel<GT, T, true>, p);
            } else {
                ninfer::pdl::launch_arch(blocks, 128, 0, stream,
                                         detail::vec::hy4_moe_down_streaming_kernel<GT, T, false>, p);
            }
        };
        if (args.tokens <= 1) { go_t.template operator()<1>(); }
        else if (args.tokens <= 2) { go_t.template operator()<2>(); }
        else if (args.tokens <= 4) { go_t.template operator()<4>(); }
        else { go_t.template operator()<8>(); }
    };
    if (args.type == GgmlType::Q4_K) { go_type.template operator()<GGML_TYPE_Q4_K>(); }
    else if (args.type == GgmlType::Q6_K) { go_type.template operator()<GGML_TYPE_Q6_K>(); }
    else { throw std::invalid_argument("hy4_moe_down_streaming: unsupported GgmlType"); }
    detail::check(cudaGetLastError(), "hy4_moe_down_streaming launch");
}

} // namespace ninfer::ops::gguf
