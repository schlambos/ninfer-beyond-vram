#pragma once

// Mapped-pinned lookahead mailbox shared between Hy4-Flash GPU kernels and ExpertDelivery's
// async NVMe / non-evicting GPU prefetchers.
// CUDA-graph safe: the GPU writes rank-major predicted expert IDs into ring[seq & 63] and
// publishes both slot.seq and ring.latest_seq with __threadfence_system().

#include <cstdint>

namespace ninfer {

constexpr std::uint32_t kExpertLookaheadRingSize = 64;
constexpr std::uint32_t kExpertLookaheadMaxIds   = 192; // up to T=8 * top_k=24

enum : std::uint32_t {
    kLookaheadPreL1  = 1, // pre-MoE hidden state predicting layer L+1 (buried inside L's await)
    kLookaheadPostL1 = 2, // post-MoE hidden state predicting layer L+1 (NVMe + non-evicting GPU H2D)
    kLookaheadPreL2  = 3, // pre-MoE hidden state predicting layer L+2 (NVMe only, ~5 ms lead)
};

struct alignas(64) ExpertLookaheadSlot {
    volatile std::uint32_t seq;
    std::uint32_t target_li;
    std::uint32_t tokens;
    std::uint32_t top_k;
    std::uint32_t count;
    std::uint32_t kind;
    std::uint32_t pad[2];
    std::int32_t ids[kExpertLookaheadMaxIds];
};

struct alignas(64) ExpertLookaheadRing {
    volatile std::uint32_t latest_seq;
    std::uint32_t pad[15];
    ExpertLookaheadSlot slots[kExpertLookaheadRingSize];
};

} // namespace ninfer
