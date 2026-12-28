#pragma once

// Balanced prefill tail step planner.
// Ported/adapted from ValerioDolci/capy-flash v0.15.0 (af0d2e07),
// src/models/context/planning/prompt_steps.h and PR #174.

#include <algorithm>
#include <cstdint>

namespace ninfer {

[[nodiscard]] inline std::uint32_t balanced_prompt_step(
    std::uint32_t remaining,
    std::uint32_t max_step,
    bool floor_min = false,
    std::uint32_t align = 64U) noexcept {
    if (remaining == 0U || max_step == 0U) { return 0U; }
    if (remaining <= max_step) { return remaining; }
    const std::uint32_t steps = (remaining + max_step - 1U) / max_step;
    std::uint32_t step = (remaining + steps - 1U) / steps;
    if (align > 1U && step < max_step) {
        const std::uint32_t up = ((step + align - 1U) / align) * align;
        if (up <= max_step) { step = up; }
    }
    if (floor_min && max_step >= 2U) {
        step = std::max(step, max_step / 2U);
    }
    return std::min(step, max_step);
}

} // namespace ninfer
