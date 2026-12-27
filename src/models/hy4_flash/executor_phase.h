#pragma once

// Semantic call phases and the CUDA-graph key shared by Hy4 executor code and host-side binding
// tests. This is deliberately independent of execute_body's numerical is_prefill flag.
#include <cstdint>

namespace ninfer::models::hy4_flash {

enum class ExecutorPhase : std::uint8_t { Prefill = 1, Decode = 2, Speculative = 3 };

// A graph contains the phase flags and the mapped-ID copy behavior of its capture. Width alone is
// therefore not a sufficient key: decode and verification can have the same T.
struct ExecutorGraphKey {
    int width                 = 0;
    ExecutorPhase phase       = ExecutorPhase::Prefill;

    friend constexpr bool operator==(const ExecutorGraphKey&,
                                     const ExecutorGraphKey&) noexcept = default;
    friend constexpr bool operator<(const ExecutorGraphKey& a,
                                    const ExecutorGraphKey& b) noexcept {
        if (a.width != b.width) { return a.width < b.width; }
        return static_cast<std::uint8_t>(a.phase) < static_cast<std::uint8_t>(b.phase);
    }
};

constexpr ExecutorGraphKey make_executor_graph_key(int width, ExecutorPhase phase) noexcept {
    return {width, phase};
}

} // namespace ninfer::models::hy4_flash
