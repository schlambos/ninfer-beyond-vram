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

// Balanced prefill tail splitter, ported from capy-flash v0.21.0 (9a871e94)
// src/models/context/planning/prompt_steps.h + PR #174.
inline std::uint32_t balanced_prompt_tail_step(std::uint32_t segment,
                                          std::uint32_t max_step,
                                          bool equal_widths = false,
                                          std::uint32_t alignment = 128U) noexcept {
    if (segment == 0 || max_step == 0 || segment <= max_step) {
        return std::min(segment, max_step);
    }
    const std::uint32_t steps = (segment + max_step - 1U) / max_step;
    if (steps <= 1U) { return segment; }
    std::uint32_t target = (segment + steps - 1U) / steps;
    if (!equal_widths && steps > 1U && alignment > 1U) {
        const std::uint32_t aligned_up = ((target + alignment - 1U) / alignment) * alignment;
        if (aligned_up <= max_step && aligned_up < segment) {
            const std::uint32_t rem = segment - aligned_up;
            if ((rem + max_step - 1U) / max_step == steps - 1U) {
                return aligned_up;
            }
        }
    }
    if (equal_widths && alignment > 1U) {
        const std::uint32_t aligned_up = ((target + alignment - 1U) / alignment) * alignment;
        if (aligned_up <= max_step && aligned_up < segment &&
            (segment + aligned_up - 1U) / aligned_up == steps) {
            return aligned_up;
        }
    }
    return std::min(target, max_step);
}

} // namespace ninfer
