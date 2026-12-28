// The routed experts of a model of an OrbitQuant calibration: STQ rows of any width, each expert's
// its own, over inputs rotated and quantized to INT8 (ops/moe_experts/stq_rows.h). A pair's rows
// have the same bits in every call.
#include "core/device.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_decode.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

// Calls of more tokens run in slices whose rotated inputs fit past their own rows in
// `intermediate`, which holds the whole call's; the workspace serves the smaller ones.
constexpr int kOwnTokens = 256;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The rotated inputs of an up product, then of a down product.
template <class G>
std::size_t input_bytes(const RpbhInput& up, const RpbhInput& down, int tokens, int routes) {
    return std::max(ops::stq_expert_input_bytes(tokens, G::latent, up),
                    ops::stq_expert_input_bytes(tokens * routes, G::width, down));
}

} // namespace

template <class G>
std::size_t stq_workspace_bytes(const RpbhInput& up, const RpbhInput& down, int n, int routes) {
    const std::size_t base = round256(ops::gguf::moe_routing_bytes(experts, n * routes)) +
                             input_bytes<G>(up, down, std::min(n, kOwnTokens), routes);
    const std::size_t dec = ops::detail::stq_decode_state_bytes(
        G::latent, G::width, std::min(n, int(ops::detail::kStqDecodeTokens)),
        std::min(routes, int(ops::detail::kStqDecodeTop)));
    return std::max(base, round256(ops::stq_expert_input_bytes(
                              std::min(n, int(ops::detail::kStqDecodeTokens)), G::latent, up)) +
                              round256(dec));
}

template <class G>
bool stq_experts_decode_up(const StqExperts& bank, const void* const* table, int count,
                           const int* ids, const B* input, void* workspace, int n, int routes,
                           bool missing, cudaStream_t stream) {
    if (!table || n <= 0 || n > ops::detail::kStqDecodeTokens ||
        routes > ops::detail::kStqDecodeTop || !bank.up.own_code() || !bank.down.own_code()) {
        return false;
    }
    ops::StqMoeWeights stq_w;
    stq_w.gate_up       = &bank.up;
    stq_w.down          = &bank.down;
    stq_w.gate_up_norms = table;
    stq_w.down_norms    = table + count;
    stq_w.input         = bank.up_basis;
    stq_w.middle        = bank.down_basis;
    ops::GgufMoeWeights banks;
    banks.gate.experts = table + 2 * std::int64_t(count);
    banks.down.experts = table + 3 * std::int64_t(count);
    banks.top          = routes;
    banks.stq          = &stq_w;
    if (!ops::detail::stq_decode_supported(banks, G::width, n)) { return false; }

    ops::GgufMoeDecode dec;
    dec.tokens = n;
    dec.hidden = G::latent;
    dec.width  = G::width;
    dec.top    = routes;
    dec.stq    = workspace;
    if (!missing) {
        ops::detail::stq_decode_open_bf16(dec, input, banks, stream);
    }
    ops::detail::stq_decode_up(dec, ids, banks, false, missing, stream, /*gated=*/false, nullptr, nullptr, /*norm_offsets=*/false);
    return true;
}

template <class G>
void stq_experts_decode_down(const StqExperts& bank, const void* const* table, int count,
                             const int* cached_ids, const int* missing_ids, B* products,
                             void* workspace, int n, int routes, cudaStream_t stream) {
    ops::StqMoeWeights stq_w;
    stq_w.gate_up       = &bank.up;
    stq_w.down          = &bank.down;
    stq_w.gate_up_norms = table;
    stq_w.down_norms    = table + count;
    stq_w.input         = bank.up_basis;
    stq_w.middle        = bank.down_basis;
    ops::GgufMoeWeights banks;
    banks.gate.experts = table + 2 * std::int64_t(count);
    banks.down.experts = table + 3 * std::int64_t(count);
    banks.top          = routes;
    banks.stq          = &stq_w;
    ops::GgufMoeDecode dec;
    dec.tokens = n;
    dec.hidden = G::latent;
    dec.width  = G::width;
    dec.top    = routes;
    dec.stq    = workspace;
    ops::detail::StqDecodeSum sum;
    sum.ids           = cached_ids;
    sum.missing_ids   = missing_ids;
    sum.products_bf16 = products;
    sum.gated         = false;
    ops::detail::stq_decode_down(dec, banks, sum, stream);
}

template <class G>
void stq_experts(const StqExperts& bank, const void* const* table, int count, const int* ids,
                 const B* input, B* intermediate, B* products, void* workspace, int n, int routes,
                 cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    if (!table) { throw std::logic_error("Mistral 5: STQ experts are reached through a table"); }
    auto* own = static_cast<std::byte*>(workspace) +
                round256(ops::gguf::moe_routing_bytes(experts, n * routes));
    // The most tokens whose rows and inputs the call's `intermediate` holds, in even slices.
    int slice = n;
    if (n > kOwnTokens) {
        const std::size_t held = std::size_t(n) * routes * width * sizeof(B);
        const auto fits        = [&](int tokens) {
            return round256(std::size_t(tokens) * routes * width * sizeof(B)) +
                       input_bytes<G>(bank.up_basis, bank.down_basis, tokens, routes) <=
                   held;
        };
        int parts = 2;
        while (!fits(slice = (n + parts - 1) / parts) && slice > kOwnTokens) { ++parts; }
        slice = std::max(slice, kOwnTokens);
    }
    // The table's lists: the up and the down rows' norms, then their tiles.
    const ops::StqExpertBank up{table + 2 * std::int64_t(count), table, &bank.up};
    const ops::StqExpertBank down{table + 3 * std::int64_t(count), table + count, &bank.down};
    for (int first = 0; first < n; first += slice) {
        const int tokens = std::min(slice, n - first), pairs = tokens * routes;
        const int slots    = std::min(pairs, count);
        const int* own_ids = ids + std::int64_t(first) * routes;
        const auto routing = ops::gguf::moe_sort_routes(own_ids, pairs, count, workspace, stream);
        auto* scratch      = tokens <= kOwnTokens ? own
                                                  : reinterpret_cast<std::byte*>(intermediate) +
                                                   round256(std::size_t(pairs) * width * sizeof(B));
        const auto rotated = ops::stq_expert_input(input + std::int64_t(first) * latent, tokens,
                                                   latent, bank.up_basis, scratch, stream);
        ops::stq_expert_rows(up, width, latent, bank.up_basis, routing, slots, pairs, rotated,
                             routes, intermediate, ops::StqRowsOut::ClampedRelu2, stream);
        const auto middle =
            ops::stq_expert_input(intermediate, pairs, width, bank.down_basis, scratch, stream);
        ops::stq_expert_rows(down, latent, width, bank.down_basis, routing, slots, pairs, middle, 1,
                             products + std::int64_t(first) * routes * latent,
                             ops::StqRowsOut::Bf16, stream);
    }
}

#define NINFER_MISTRAL5_STQ(G)                                                                     \
    template std::size_t stq_workspace_bytes<G>(const RpbhInput&, const RpbhInput&, int, int);     \
    template void stq_experts<G>(const StqExperts&, const void* const*, int, const int*, const B*, \
                                 B*, B*, void*, int, int, cudaStream_t);                           \
    template bool stq_experts_decode_up<G>(const StqExperts&, const void* const*, int, const int*, \
                                           const B*, void*, int, int, bool, cudaStream_t);         \
    template void stq_experts_decode_down<G>(const StqExperts&, const void* const*, int,           \
                                             const int*, const int*, B*, void*, int, int,          \
                                             cudaStream_t);
NINFER_MISTRAL5_STQ(Nano)
NINFER_MISTRAL5_STQ(Flash)
#undef NINFER_MISTRAL5_STQ

} // namespace ninfer::models::mistral5::kernels
