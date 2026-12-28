#pragma once

// The leftover of a block drafter's proposal (Raon-1 DFlash2 round economics).
//
// A block drafter proposes the drafts of the positions after its anchor in one pass, each draft
// chosen and scored given the ones before it. A round that verifies fewer drafts than the block
// holds (the policy's window) leaves the rest unverified; when the target's own tokens that
// followed then equal the block's drafts in order, the rest of the block is exactly what the
// drafter would have proposed for the earlier drafts being right, with the confidences it gave
// them given that. Verifying that leftover in a later round needs no drafter run. A proposal is
// only a guess the verification checks, so which drafts a round verifies never changes the tokens
// it commits.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime {

struct DraftBlock {
    std::uint64_t request         = 0; // whose block
    std::uint32_t anchor_position = 0; // where its anchor was fed
    std::int32_t anchor_token     = 0;
    std::vector<std::int32_t> drafts; // the whole block, in position order after the anchor
    std::vector<float> confidence;    // each draft's confidence given the ones before it
};

// How many drafts of `block` the request's committed tokens have confirmed, 0 when none is left
// to verify: the block is another request's, the request has not moved past its anchor, every draft
// is spent, or a committed token differs from its draft. `position` is the request's next
// position (the newest committed token's, not yet fed), `fed` the tokens it has fed in order (the
// anchor at fed[fed.size() - (position - anchor_position)], the committed tokens after it), and
// `newest` the token at `position`. The leftover is block.drafts[confirmed...] with
// block.confidence[confirmed...].
[[nodiscard]] inline std::size_t confirmed_drafts(const DraftBlock& block, std::uint64_t request,
                                                  std::uint32_t position,
                                                  std::span<const std::int32_t> fed,
                                                  std::int32_t newest) {
    if (block.request != request || block.drafts.empty() ||
        block.confidence.size() != block.drafts.size() || position <= block.anchor_position) {
        return 0;
    }
    const std::size_t m = position - block.anchor_position; // committed since the anchor
    if (m >= block.drafts.size() || fed.size() < m) { return 0; }
    if (fed[fed.size() - m] != block.anchor_token) { return 0; }
    for (std::size_t i = 0; i < m; ++i) {
        const std::int32_t token = i + 1 < m ? fed[fed.size() - m + 1 + i] : newest;
        if (token != block.drafts[i]) { return 0; }
    }
    return m;
}

} // namespace ninfer::runtime
