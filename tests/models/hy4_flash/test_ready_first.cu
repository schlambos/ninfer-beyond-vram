// T2 GPU parity fixture (integration build; not run by the worker track).
// Adapted from tests/models/hy4_flash/test_kernels.cpp::test_cpu_experts and
// tests/models/hy4_flash/test_cached_experts_real.cpp.  It checks the actual
// Q4_K/Q6_K vector products and fixed-point sums, not a simulated float sum.
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_ready_first_gpu.h"
#include "core/mapped_host_copy.h"
#include "core/qtype.h"
#include "models/hy4_flash/kernels.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::hy41_t2;
namespace K = ninfer::models::hy4_flash::kernels;
namespace gguf = ninfer::ops::gguf;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}
void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

std::vector<int> half_fields(QType type) {
    switch (type) {
    case QType::GGUF_Q4_K: return {0, 2};
    case QType::GGUF_Q6_K: return {208};
    default: throw std::invalid_argument("ready-first fixture: unsupported format");
    }
}

// Random stored blocks with finite multipliers, adapted from
// tests/ops/linear/test_gguf_vector_rows.cpp::random_blocks.
std::vector<std::uint8_t> random_blocks(QType type, int rows, int k, std::mt19937& rng) {
    const auto block = gguf_block_shape(type);
    const std::int64_t count = std::int64_t(rows) * (k / block.elements);
    std::vector<std::uint8_t> bytes(std::size_t(count) * block.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    const float least = type == QType::GGUF_Q6_K ? 2e-5F : 0.002F;
    std::uniform_real_distribution<float> scale(least, 10 * least);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (std::int64_t i = 0; i < count; ++i) {
        auto* base = bytes.data() + i * block.bytes;
        for (const int offset : half_fields(type)) {
            const std::uint16_t bits = half_bits(scale(rng));
            std::memcpy(base + offset, &bits, sizeof(bits));
        }
    }
    return bytes;
}

void test_wave_protocol(cudaStream_t compute, cudaStream_t copy) {
    constexpr std::uint32_t pairs = 16, experts = 8;
    const std::vector<std::int32_t> ids{0, 1, 2, 2, -1, 7, 3, 4, 5, 6, 0, 11, 2, 1, 7, 3};
    DeviceBuffer d_ids(ids.size() * 4);
    d_ids.copy_from_host(ids.data(), d_ids.bytes);
    ReadyFirstGpu gpu(pairs, experts, 2);
    gpu.begin(42);
    std::vector<std::int32_t> mask(experts, 0);
    mask[0] = mask[1] = mask[2] = 1;
    require(!gpu.publish(0, mask.data(), copy, 41), "stale generation published");
    require(gpu.publish(0, mask.data(), copy, 42), "current generation rejected");
    require(gpu.wait(0, compute), "ready wave reported failure");
    gpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 0);
    gpu.retire(0, compute);
    std::vector<std::int32_t> got(pairs);
    check(cudaMemcpy(got.data(), gpu.filtered_ids(0), got.size() * 4, cudaMemcpyDeviceToHost),
          "read filtered ids");
    const std::vector<std::int32_t> want{0, 1, 2, 2, -1, -1, -1, -1, -1, -1, 0, -1, 2, 1, -1, -1};
    require(got == want, "whole-expert wave filter changed route identity");
    gpu.release(0);

    // Reuse slot zero in the same generation.  Its new publication sequence,
    // not the previous Ready word, controls this wait.
    std::fill(mask.begin(), mask.end(), 0);
    mask[7] = mask[3] = 1;
    require(gpu.publish(0, mask.data(), copy, 42), "slot reuse rejected");
    require(gpu.wait(0, compute), "reused slot reported failure");
    gpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 0);
    gpu.retire(0, compute);
    check(cudaMemcpy(got.data(), gpu.filtered_ids(0), got.size() * 4, cudaMemcpyDeviceToHost),
          "read reused filtered ids");
    const std::vector<std::int32_t> reused{-1, -1, -1, -1, -1, 7, 3, -1, -1, -1, -1, -1, -1, -1, 7, 3};
    require(got == reused, "stale readiness released a reused slot");
    gpu.release(0);

    require(gpu.publish_failure(1, copy, 42), "failure publication rejected");
    require(!gpu.wait(1, compute), "failed read became ready");
    gpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 1);
    gpu.retire(1, compute);
    check(cudaMemcpy(got.data(), gpu.filtered_ids(1), got.size() * 4, cudaMemcpyDeviceToHost),
          "read failed filtered ids");
    require(std::all_of(got.begin(), got.end(), [](int e) { return e == -1; }),
            "failed read produced a route");
    gpu.release(1);

    // Capture the same wait/filter/retire topology and compare replay with the
    // eager result.  Publication and generation begin outside capture; the
    // integrated graph producer binds its independent copy stream as well.
    gpu.begin(43);
    std::fill(mask.begin(), mask.end(), 0);
    mask[0] = mask[1] = mask[2] = 1;
    require(gpu.publish(0, mask.data(), copy, 43), "graph publication rejected");
    check(cudaStreamSynchronize(copy), "graph publication copy");
    check(cudaStreamBeginCapture(compute, cudaStreamCaptureModeGlobal), "begin graph capture");
    (void)gpu.wait(0, compute);
    gpu.filter(static_cast<const std::int32_t*>(d_ids.p), compute, 0);
    gpu.retire(0, compute);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(compute, &graph), "end graph capture");
    cudaGraphExec_t executable = nullptr;
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate graph");
    check(cudaGraphLaunch(executable, compute), "launch graph");
    check(cudaStreamSynchronize(compute), "graph replay");
    check(cudaMemcpy(got.data(), gpu.filtered_ids(0), got.size() * 4, cudaMemcpyDeviceToHost),
          "read graph filtered ids");
    require(got == want, "graph/eager filtered ids differ");
    require(gpu.retired(0), "graph did not record retirement");
    gpu.release(0);
    check(cudaGraphExecDestroy(executable), "destroy graph exec");
    check(cudaGraphDestroy(graph), "destroy graph");
}

enum class Stage { Full, GateUp, Down };

struct ProductFixture {
    ProductFixture(QType down_type, int tokens, std::mt19937& rng, cudaStream_t stream)
        : tokens(tokens), pairs(tokens * kTopK), stream(stream) {
        const auto gu_block = gguf_block_shape(QType::GGUF_Q4_K);
        const auto dn_block = gguf_block_shape(down_type);
        gu_row = std::int64_t(kLat / gu_block.elements) * gu_block.bytes;
        dn_row = std::int64_t(kWidth / dn_block.elements) * dn_block.bytes;
        gu_type = ninfer::ops::detail::gguf_type(QType::GGUF_Q4_K);
        dn_type = ninfer::ops::detail::gguf_type(down_type);
        for (int i = 0; i < kDistinct; ++i) {
            auto gu = random_blocks(QType::GGUF_Q4_K, 2 * kWidth, kLat, rng);
            auto dn = random_blocks(down_type, kLat, kWidth, rng);
            banks.emplace_back(gu.size() + 256);
            check(cudaMemset(banks.back().p, 0, banks.back().bytes), "zero GU tail");
            banks.back().copy_from_host(gu.data(), gu.size());
            gu_bytes.push_back(std::move(gu));
            banks.emplace_back(dn.size() + 256);
            check(cudaMemset(banks.back().p, 0, banks.back().bytes), "zero down tail");
            banks.back().copy_from_host(dn.data(), dn.size());
            dn_bytes.push_back(std::move(dn));
        }
        std::vector<const void*> table(2 * std::size_t(kExperts));
        for (int e = 0; e < kExperts; ++e) {
            table[e] = banks[2 * std::size_t(e % kDistinct)].p;
            table[kExperts + e] = banks[2 * std::size_t(e % kDistinct) + 1].p;
        }
        d_table = DeviceBuffer(table.size() * sizeof(void*));
        d_table.copy_from_host(table.data(), d_table.bytes);
        tables = static_cast<const void* const*>(d_table.p);
        gu_table = gguf::MoeTable{tables, gu_row, 2 * kWidth, kLat, true, false};
        dn_table = gguf::MoeTable{tables + kExperts, dn_row, kLat, kWidth, true, false};

        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<__nv_bfloat16> x(std::size_t(tokens) * kLat);
        for (int t = 0; t < tokens; ++t) {
            const float magnitude = t == tokens - 1 && tokens > 1 ? 3e4F : 1.0F;
            for (int i = 0; i < kLat; ++i) {
                x[std::size_t(t) * kLat + i] = __float2bfloat16(magnitude * normal(rng));
            }
        }
        ids.resize(pairs);
        weights.resize(pairs);
        std::uniform_real_distribution<float> unit(0.05F, 2.5F);
        for (int p = 0; p < pairs; ++p) {
            // Duplicates, negative padding and positive out-of-range padding.
            ids[p] = p % 7 == 6 ? -1 : (p % 11 == 10 ? kExperts + 3 : (p * 3 + p / 4) % kExperts);
            weights[p] = unit(rng);
        }
        d_x = DeviceBuffer(x.size() * 2);
        d_x.copy_from_host(x.data(), d_x.bytes);
        d_scale = DeviceBuffer(std::size_t(tokens) * 4);
        d_ids = DeviceBuffer(ids.size() * 4);
        d_ids.copy_from_host(ids.data(), d_ids.bytes);
        d_w = DeviceBuffer(weights.size() * 4);
        d_w.copy_from_host(weights.data(), d_w.bytes);
        K::guard_columns(static_cast<__nv_bfloat16*>(d_x.p), kLat, tokens,
                         static_cast<float*>(d_scale.p), stream);
        d_xq = DeviceBuffer(gguf::vector_activation_bytes(kLat, tokens));
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), kLat, tokens,
                                         nullptr, d_xq.p, stream,
                                         gguf::vector_activation_transposed(gu_type, tokens));
        d_routing = DeviceBuffer(gguf::moe_routing_bytes(kExperts, pairs));
        d_gu = DeviceBuffer(std::size_t(pairs) * 2 * kWidth * 4);
        d_mid = DeviceBuffer(std::size_t(pairs) * kWidth * 2);
        d_act = DeviceBuffer(gguf::vector_activation_bytes(kWidth, pairs));
        d_fixed = DeviceBuffer(std::size_t(tokens) * kLat * 8);
    }

    void run_stage(const std::int32_t* active_ids, Stage stage, unsigned long long* fixed) {
        const auto routing = gguf::moe_sort_routes(active_ids, pairs, kExperts, d_routing.p, stream);
        const int max_active = std::min(pairs, kExperts);
        const int chunk = tokens <= 1 ? 1 : (tokens <= 2 ? 2 : (tokens <= 4 ? 4 : 8));
        if (stage != Stage::Down) {
            check(cudaMemsetAsync(d_gu.p, 0, d_gu.bytes, stream), "zero GU rows");
            gguf::MoeOutput out;
            out.f32 = static_cast<float*>(d_gu.p);
            gguf::moe_vector_product(gu_type, gu_table, routing, max_active, kTopK, kTopK,
                                     d_xq.p, tokens, out, chunk, stream);
        }
        if (stage == Stage::GateUp) { return; }
        K::clamped_swiglu(static_cast<const float*>(d_gu.p), 2 * kWidth, pairs, kWidth,
                          10.0F, static_cast<const float*>(d_scale.p), kTopK,
                          static_cast<__nv_bfloat16*>(d_mid.p), kWidth, stream);
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_mid.p), kWidth,
                                         pairs, nullptr, d_act.p, stream,
                                         gguf::vector_activation_transposed(dn_type, pairs));
        gguf::MoeOutput out;
        out.weighted = fixed;
        out.weights = static_cast<const float*>(d_w.p);
        gguf::moe_vector_product(dn_type, dn_table, routing, max_active, 1, kTopK, d_act.p,
                                 pairs, out, chunk, stream);
    }

    void compare_products(const std::vector<std::int32_t>& mask,
                          const std::vector<float>& reference_gu,
                          const std::vector<std::uint16_t>& reference_mid) {
        std::vector<float> gu(reference_gu.size());
        std::vector<std::uint16_t> mid(reference_mid.size());
        d_gu.copy_to_host(gu.data(), d_gu.bytes);
        d_mid.copy_to_host(mid.data(), d_mid.bytes);
        for (int p = 0; p < pairs; ++p) {
            const int e = ids[p];
            if (e < 0 || e >= kExperts || !mask[e]) { continue; }
            for (int r = 0; r < 2 * kWidth; ++r) {
                const std::size_t at = std::size_t(p) * 2 * kWidth + r;
                require(std::memcmp(&gu[at], &reference_gu[at], sizeof(float)) == 0,
                        "per-wave gate/up product differs");
            }
            for (int r = 0; r < kWidth; ++r) {
                const std::size_t at = std::size_t(p) * kWidth + r;
                require(mid[at] == reference_mid[at], "per-wave clamped middle differs");
            }
        }
    }

    void run(QType down_type) {
        (void)down_type;
        check(cudaMemsetAsync(d_fixed.p, 0, d_fixed.bytes, stream), "zero reference sums");
        run_stage(static_cast<const std::int32_t*>(d_ids.p), Stage::Full,
                  static_cast<unsigned long long*>(d_fixed.p));
        check(cudaStreamSynchronize(stream), "whole reference");
        std::vector<float> reference_gu(std::size_t(pairs) * 2 * kWidth);
        std::vector<std::uint16_t> reference_mid(std::size_t(pairs) * kWidth);
        std::vector<unsigned long long> reference_fixed(std::size_t(tokens) * kLat);
        d_gu.copy_to_host(reference_gu.data(), d_gu.bytes);
        d_mid.copy_to_host(reference_mid.data(), d_mid.bytes);
        d_fixed.copy_to_host(reference_fixed.data(), d_fixed.bytes);

        DeviceBuffer d_fixed_wave(d_fixed.bytes);
        ReadyFirstGpu gpu(pairs, kExperts, 2);
        cudaStream_t copy = create_copy_stream(true);
        gpu.begin(100 + tokens);
        const std::vector<std::vector<int>> masks{{0, 1, 2}, {3, 4}, {5, 6, 7}};
        const std::vector<int> order{2, 0, 1};
        check(cudaMemsetAsync(d_fixed_wave.p, 0, d_fixed_wave.bytes, stream), "zero wave sums");
        for (const int which : order) {
            std::vector<std::int32_t> mask(kExperts, 0);
            for (const int e : masks[which]) { mask[e] = 1; }
            const std::uint32_t slot = std::uint32_t(which & 1);
            require(gpu.publish(slot, mask.data(), copy, 100 + tokens), "wave publish");
            require(gpu.wait(slot, stream), "wave wait");
            gpu.filter(static_cast<const std::int32_t*>(d_ids.p), stream, slot);
            run_stage(gpu.filtered_ids(slot), Stage::Full,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            gpu.retire(slot, stream);
            compare_products(mask, reference_gu, reference_mid);
            gpu.release(slot);
        }
        std::vector<unsigned long long> wave_fixed(reference_fixed.size());
        d_fixed_wave.copy_to_host(wave_fixed.data(), d_fixed_wave.bytes);
        require(wave_fixed == reference_fixed, "reordered wave fixed sums differ");

        // The same masks through independent GateUp and Down callbacks.  The
        // scheduler's single-outstanding rule is mirrored here by finishing
        // Down before publishing another GateUp wave.
        check(cudaMemsetAsync(d_fixed_wave.p, 0, d_fixed_wave.bytes, stream), "zero split sums");
        for (const int which : order) {
            std::vector<std::int32_t> mask(kExperts, 0);
            for (const int e : masks[which]) { mask[e] = 1; }
            const std::uint32_t slot = std::uint32_t(which & 1);
            require(gpu.publish(slot, mask.data(), copy, 100 + tokens), "split publish");
            require(gpu.wait(slot, stream), "split wait");
            gpu.filter(static_cast<const std::int32_t*>(d_ids.p), stream, slot);
            run_stage(gpu.filtered_ids(slot), Stage::GateUp,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            run_stage(gpu.filtered_ids(slot), Stage::Down,
                      static_cast<unsigned long long*>(d_fixed_wave.p));
            gpu.retire(slot, stream);
            compare_products(mask, reference_gu, reference_mid);
            gpu.release(slot);
        }
        d_fixed_wave.copy_to_host(wave_fixed.data(), d_fixed_wave.bytes);
        require(wave_fixed == reference_fixed, "GateUp/Down split fixed sums differ");
        check(cudaStreamSynchronize(copy), "fixture copy stream");
        check(cudaStreamDestroy(copy), "destroy fixture copy stream");
    }

    static constexpr int kLat = 1536, kWidth = 1536, kTopK = 4, kExperts = 8, kDistinct = 4;
    int tokens = 0, pairs = 0;
    cudaStream_t stream = nullptr;
    std::int64_t gu_row = 0, dn_row = 0;
    gguf::GgmlType gu_type{}, dn_type{};
    std::vector<std::vector<std::uint8_t>> gu_bytes, dn_bytes;
    std::vector<DeviceBuffer> banks;
    DeviceBuffer d_table, d_x, d_scale, d_ids, d_w, d_xq, d_routing, d_gu, d_mid, d_act, d_fixed;
    const void* const* tables = nullptr;
    gguf::MoeTable gu_table{}, dn_table{};
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

void test_products(QType down_type, int tokens, std::mt19937& rng, cudaStream_t stream) {
    ProductFixture fixture(down_type, tokens, rng, stream);
    fixture.run(down_type);
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP ready-first CUDA fixture: no device\n";
        return 77;
    }
    try {
        cudaStream_t compute = nullptr;
        check(cudaStreamCreate(&compute), "compute stream");
        cudaStream_t copy = create_copy_stream(true);
        test_wave_protocol(compute, copy);
        check(cudaStreamSynchronize(copy), "protocol copy stream");
        check(cudaStreamDestroy(copy), "protocol copy stream destroy");
        std::mt19937 rng(20261226);
        for (int tokens = 1; tokens <= 8; ++tokens) {
            test_products(QType::GGUF_Q4_K, tokens, rng, compute);
            test_products(QType::GGUF_Q6_K, tokens, rng, compute);
        }
        check(cudaStreamDestroy(compute), "compute stream destroy");
        std::cout << "PASS ready-first CUDA protocol and Q4_K/Q6_K wave parity\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL ready-first CUDA fixture: " << error.what() << '\n';
        return 1;
    }
}
