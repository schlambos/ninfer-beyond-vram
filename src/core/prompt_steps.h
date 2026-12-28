#pragma once

// Balanced prefill step sizing for MoE models with offloaded routed experts.
// Ported/adapted from ValerioDolci/capy-flash (v0.15.0 af0d2e07, v0.21.0 9a871e94),
// src/models/context/planning/prompt_steps.h.

#include <algorithm>
#include <cstdint>

namespace ninfer {

[[nodiscard]] inline std::uint32_t
balanced_prompt_step(std::uint32_t segment, std::uint32_t max_step, bool equal_widths,
                     std::uint32_t align = 128U) noexcept {
    if (!equal_widths || segment <= max_step || max_step == 0U) {
        return std::min(max_step, segment);
    }
    const std::uint32_t chunks = (segment - 1U) / max_step + 1U;
    const std::uint32_t even   = ((segment - 1U) / chunks + 1U + align - 1U) / align * align;
    return std::min(max_step, even);
}

} // namespace ninfer
