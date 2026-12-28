#pragma once

#include "ninfer/ops/sampling.h"
#include "ninfer/request.h"

namespace ninfer::runtime {

// A drafting row's sampler. A row whose target draws by Gumbel (--gumbel-sampling) and samples
// keeps its request's filters, seed and draw, without the penalties, masks and counts that belong
// to the target's draws, and names a valid id (0) where the selected logit is not finite, since the
// target verifies every proposal anyway. A drafter that draws with it at the key of the
// verification column it proposes for, (seed, length + i + 1, kSamplePurposeDecode), adds the same
// Gumbel noise to each token as the target's own draw there, so the two draws agree wherever the
// two distributions do; the verification keeps exactly the target's draws either way. Every other
// row (temperature 0, or an inverse-CDF target, whose one uniform per position couples the two
// draws only through their cumulative orders) drafts the argmax: temperature 0.
[[nodiscard]] inline ops::SamplingConfig draft_sampling(const ops::SamplingConfig& target) noexcept {
    ops::SamplingConfig config;
    config.non_finite_token = 0;
    if (target.draw != ops::kSampleDrawGumbel || target.temperature <= 0.0F) { return config; }
    config.temperature = target.temperature;
    config.top_k       = target.top_k;
    config.top_p       = target.top_p;
    config.min_p       = target.min_p;
    config.seed        = target.seed;
    config.draw        = target.draw;
    return config;
}

// A drafting row's sampler for rejection-sampling verification
// (speculative_accept_sparse_drafts): a target row that samples drafts by a draw of the drafter's
// own proposal law at a key no target draw shares (ops::kSampleDrawProposal), instead of the
// argmax. The verification accepts a draft d with probability min(1, p(d) / q(d)) and corrects a
// rejection from max(p - q, 0), which commits exactly the target's law p whatever q is; the closer
// q is to p, the more drafts it keeps (1 - TV(p, q) a draft, where the greedy draft the coupled
// verification takes keeps p(argmax q)).
//   temperature_scale  scales the target's temperature for the proposal's softmax (1: the
//                      drafter's own law; below 1 sharpens it toward the greedy draft);
//   filters            applies the target's top_k / top_p / min_p to the drafter's candidates, so
//                      the proposal puts no weight where the target's truncation does not;
//   counts             a device I32 [token_domain] array of the request's generated-token counts,
//                      or null, with the target's presence/frequency penalties applied to the
//                      candidates' edges as the target's logits are (null with penalties off: the
//                      proposal ignores them).
// A greedy target row drafts greedily (temperature 0), as draft_sampling().
[[nodiscard]] inline ops::SamplingConfig proposal_sampling(
    const ResolvedSamplingParameters& sampling, float temperature_scale, bool filters,
    bool penalize, std::int32_t* counts) noexcept {
    ops::SamplingConfig config;
    config.non_finite_token = 0;
    if (!(sampling.temperature > 0.0F)) { return config; }
    config.temperature = sampling.temperature * temperature_scale;
    if (filters) {
        config.top_k = sampling.top_k;
        config.top_p = sampling.top_p;
        config.min_p = sampling.min_p;
    } else {
        config.top_k = 0;
        config.top_p = 1.0F;
        config.min_p = 0.0F;
    }
    config.seed = sampling.seed;
    config.draw = ops::kSampleDrawProposal;
    if (penalize) {
        config.presence_penalty  = sampling.presence_penalty;
        config.frequency_penalty = sampling.frequency_penalty;
        config.token_counts      = counts;
    }
    return config;
}

[[nodiscard]] inline ops::SamplingConfig draft_sampling(
    const ResolvedSamplingParameters& sampling) noexcept {
    ops::SamplingConfig target;
    target.temperature = sampling.temperature;
    target.top_k       = sampling.top_k;
    target.top_p       = sampling.top_p;
    target.min_p       = sampling.min_p;
    target.seed        = sampling.seed;
    target.draw        = sampling.gumbel ? ops::kSampleDrawGumbel : ops::kSampleDrawInverseCdf;
    return draft_sampling(target);
}

} // namespace ninfer::runtime
