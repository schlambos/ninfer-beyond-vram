#pragma once

// Xing4.1-Flash routed experts (hidden=4096, width=2048, unclamped SwiGLU) computed on CPU
// threads from the stored STQ rows or GGUF blocks of host/disk experts: ExpertDelivery's CPU
// share of a decode/verification call's misses.
// Adapted from ninfer models/hy4_flash/cpu_experts.h (854fc8542).

#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "ninfer/ops/batch_rows.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ops/moe_experts/stq_expert_cpu.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::xing4_1_flash {

struct CpuExpertLayer {
    QType gate_up = QType::GGUF_Q8_0, down = QType::GGUF_Q8_0;
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    bool split                = false;
    QType up                  = gate_up;
    std::int64_t up_row_bytes = 0;
    struct StqRows {
        QType format = QType::STQ2_ROW_BF16;
        float factor = 0;
    };
    std::shared_ptr<const ops::StqCpuBasis> down_basis;
    std::vector<StqRows> stq_gate_up, stq_down;
};

class CpuExperts final : public ExpertCpuProducts {
public:
    static constexpr int kMaxTokens = ops::kMaximumDecodeRows;

    CpuExperts(std::vector<CpuExpertLayer> layers, int hidden, int width, int top_k);

    [[nodiscard]] static bool computes(const CpuExpertLayer& layer, int hidden, int width) noexcept;
    [[nodiscard]] std::size_t activation_bytes(std::size_t layer, int tokens) const;
    [[nodiscard]] std::size_t weight_bytes(int tokens) const;
    [[nodiscard]] static std::size_t scale_bytes(int tokens) { return std::size_t(tokens) * 4; }
    [[nodiscard]] std::size_t input_bytes() const;
    [[nodiscard]] std::size_t product_bytes() const;

    [[nodiscard]] bool supports(std::size_t layer) const override;
    Done compute(const Work& work) override;

private:
    struct Job {
        std::int32_t expert = -1;
        std::vector<int> pairs, tokens;
        const std::uint8_t* gate_up = nullptr;
        const std::uint8_t* up_rows = nullptr;
        const std::uint8_t* down    = nullptr;
        ops::GgufCpuActivation input, middle;
        ops::GgufCpuActivation up_input;
        std::vector<float> gate, up, rows;
        std::vector<std::uint16_t> middle_bf16;
        const std::uint16_t *gate_up_norms = nullptr, *down_norms = nullptr;
        ops::StqCpuActivation stq_input, stq_middle;
    };

    void gate_rows(const CpuExpertLayer& layer, Job& job, bool up, int begin, int end) const;
    void down_rows(const CpuExpertLayer& layer, Job& job, int begin, int end) const;

    std::vector<CpuExpertLayer> layers_;
    int hidden_ = 0, width_ = 0, top_k_ = 0;
    ops::GgufCpuBackend backend_;
    std::vector<Job> jobs_;
};

} // namespace ninfer::models::xing4_1_flash
