#pragma once

// Hy4-Flash prompt-span workspace budget and elastic mini-bank capacity decisions.
//
// Engineering track T1 of Hy4.1 Milestone 5. Every decision here is arithmetic over bytes the
// caller already knows; nothing in this header touches CUDA, so a host test drives it directly.
//
// Ported and adapted from donor implementations (see RESULT-t1.md for the full disposition table):
//   * iamwavecut/ninfer-all PR #1424, head 07e0ec4be (Apache-2.0), src/core/prompt_span.h:
//     PromptSpanMemory, span_pays(), half_span().
//   * iamwavecut/ninfer-all PR #1426, head c3d057baf (Apache-2.0), src/core/expert_delivery.cu:
//     restore_bank()'s refusal hysteresis (bank_refused) and its slot floor, drop_bank()/make_room().
//   * iamwavecut/ninfer-all PR #1437, head a75d3b7cc (Apache-2.0),
//     src/core/workspace_expert_loan.{h,cpp}: lendable_bytes() (only whole granules inside a range).
//   * zorantodorovski/ninfer-vram-tune 414293acb (Apache-2.0), src/models/mistral5/executor.cpp:
//     the aligned() byte discipline ("every slice starts on a 256-byte boundary") and the
//     borrow/give-back discipline of Loan.
//   * jesdga95/basalt PR #4863, head 7fcace55d (MIT), src/models/hy4flash/context_policy.hpp:
//     chunk_fits()/last_chunk(): a reserve a prompt may borrow is not a floor it may not.
//
// The Hy4-Flash sweep of this fork differs from the donors' spans in three ways the arithmetic
// below follows: its rows are staged on the host (h_H_all) rather than kept on the device, its
// second mini-bank is a growable region mapped only while a sweep runs, and its temporary device
// buffers are plain allocations freed on return rather than a borrowed region.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::hy4_span {

// Every device buffer of a sweep, and every slice of a borrowed region, starts on this boundary
// (src/models/hy4_flash/executor.cpp's kAlign).
inline constexpr std::size_t kAlign = 256;

[[nodiscard]] constexpr std::size_t aligned(std::size_t bytes) noexcept {
    return (bytes + kAlign - 1) / kAlign * kAlign;
}

// ---------------------------------------------------------------------------------------------
// The device bytes one prefill_sweep of `tokens` tokens allocates.
// ---------------------------------------------------------------------------------------------

// The shape a sweep's buffers follow: the routed experts' latent width, the routes per token and
// the compacted batch (max_t * top_k) the layer-major MoE gathers into.
struct SweepShape {
    std::size_t latent    = 0; // cfg.expert_latent_size
    std::size_t top_k     = 0; // cfg.top_k_experts
    std::size_t batch_cap = 0; // max_t * top_k
};

struct SweepBytes {
    std::size_t per_token = 0; // the seven buffers sized by the token count, each aligned
    std::size_t batch     = 0; // the five buffers sized by the compacted batch, each aligned
    std::size_t device    = 0; // per_token + batch: what the device must find
    std::size_t host_rows = 0; // h_H_all: host bytes, never device
};

// The unaligned bytes one more token adds to the seven per-token buffers. device() never exceeds
// tokens * slope + 7 * (kAlign - 1) + batch, which is what sizes a span that must fit a room.
[[nodiscard]] constexpr std::size_t sweep_slope(const SweepShape& shape) noexcept {
    // d_sweep_pos, d_sweep_ids, d_sweep_wt, d_sweep_x, d_sweep_guard, d_sweep_fixed,
    // d_layer_pairs: 4 + 3 * (top_k * 4) + latent * 2 + 4 + latent * 8 bytes a token.
    return 4 + 3 * (4 * shape.top_k) + shape.latent * 2 + 4 + shape.latent * 8;
}

// The most tokens whose per-token buffers stay inside `bytes`: the slope bound above, so the
// caller never budgets less than the sweep allocates.
[[nodiscard]] constexpr std::size_t tokens_in(const SweepShape& shape, std::uint64_t bytes) noexcept {
    const std::uint64_t slack = 7 * (kAlign - 1);
    if (bytes <= slack) { return 0; }
    const std::uint64_t slope = sweep_slope(shape);
    return slope == 0 ? 0 : std::size_t((bytes - slack) / slope);
}

// The exact bytes of executor.cpp's prefill_sweep buffers, in the order it allocates them:
//   d_sweep_pos (i32/token), d_sweep_ids and d_sweep_wt (top_k i32/token), d_sweep_x (latent BF16),
//   d_sweep_guard (f32/token), d_sweep_fixed (latent i64/token), d_layer_pairs (top_k i32/token),
//   then d_comp_ids, d_comp_wt, d_comp_x, d_comp_guard, d_comp_tok (the compacted batch).
// host_rows is the residual-stream shadow the sweep keeps on the host: hc_mult * hidden * f32 a
// token, which the caller supplies through `hidden_rows` (0 when the model has no such rows).
[[nodiscard]] constexpr SweepBytes sweep_bytes(const SweepShape& shape, std::size_t tokens,
                                               std::size_t hidden_rows = 0) noexcept {
    SweepBytes at;
    const std::size_t n = tokens;
    at.per_token = aligned(n * 4)                    // d_sweep_pos
                 + aligned(n * shape.top_k * 4)      // d_sweep_ids
                 + aligned(n * shape.top_k * 4)      // d_sweep_wt
                 + aligned(n * shape.latent * 2)     // d_sweep_x
                 + aligned(n * 4)                    // d_sweep_guard
                 + aligned(n * shape.latent * 8)     // d_sweep_fixed
                 + aligned(n * shape.top_k * 4);     // d_layer_pairs
    at.batch = aligned(shape.batch_cap * 4)          // d_comp_ids
             + aligned(shape.batch_cap * 4)          // d_comp_wt
             + aligned(shape.batch_cap * shape.latent * 2) // d_comp_x
             + aligned(shape.batch_cap * 4)          // d_comp_guard
             + aligned(shape.batch_cap * 4);         // d_comp_tok
    at.device    = at.per_token + at.batch;
    at.host_rows = n * hidden_rows * 4;
    return at;
}

// ---------------------------------------------------------------------------------------------
// The working set a prompt span needs beside everything already resident.
// ---------------------------------------------------------------------------------------------

// What a span must find on the device: its own buffers, the second mini-bank a full sweep maps
// (0 when the caller runs without one), and the bytes that must stay free after all of it.
struct SpanBudget {
    std::uint64_t buffers = 0;
    std::uint64_t bank    = 0;
    std::uint64_t reserve = 0; // keep_free_bytes plus the headroom CUDA graphs and kernel loading
                               // take at their first launch; never borrowed

    [[nodiscard]] constexpr std::uint64_t total() const noexcept {
        return buffers + bank + reserve;
    }
};

// How a span of `want` tokens proceeds in `room` free device bytes.
//   Run   - `want` tokens fit beside the reserve; run them as one sweep.
//   Lend  - they fit once the elastic expert cache gives `lend` bytes back; lend and run.
//   Split - they do not fit; run `take` tokens now and the rest after them.
//   Direct- not even one chunk fits beside the reserve; fall back to chunk-by-chunk forward_into.
enum class SpanChoice { Run, Lend, Split, Direct };

struct SpanPlan {
    SpanChoice choice = SpanChoice::Direct;
    std::size_t take  = 0; // the tokens of the first (or only) span; whole chunks
    std::uint64_t lend = 0; // the bytes the elastic cache must give back first
};

// The most tokens, in whole chunks and at least one chunk, whose budget `room` holds. 0 when even
// one chunk does not fit. `chunk` is options.prefill_chunk, the sweep's tile. The result always
// fits: device() is at most tokens * slope + 7 * (kAlign - 1) + batch, and the room left for the
// per-token part is reduced by that slack before the slope divides it.
[[nodiscard]] constexpr std::size_t span_that_fits(const SweepShape& shape, std::size_t chunk,
                                                   std::uint64_t room, std::uint64_t bank,
                                                   std::uint64_t reserve) noexcept {
    if (chunk == 0) { return 0; }
    const SweepBytes one = sweep_bytes(shape, chunk);
    if (one.device + bank + reserve > room) { return 0; }
    const std::uint64_t fixed = one.batch + bank + reserve;
    if (room <= fixed) { return chunk; }
    const std::size_t tokens = tokens_in(shape, room - fixed);
    if (tokens < chunk) { return chunk; }
    return tokens / chunk * chunk;
}

// The first half of `tokens` in whole chunks, for a span whose memory the cache cannot lend; 0 for
// one chunk or less. Ported verbatim from PR #1424's half_span().
[[nodiscard]] constexpr std::size_t half_span(std::size_t tokens, std::size_t chunk) noexcept {
    return tokens <= chunk ? 0 : (tokens / 2 + chunk - 1) / chunk * chunk;
}

// Plan a span of `want` tokens against `room` free device bytes.
//   * `want <= chunk` is not a span at all: the caller's direct path runs it chunk by chunk.
//   * a span that fits runs whole, whatever its length; the sweep tiles it internally.
//   * a span that fits only once the elastic cache gives memory back is a Lend.
//   * a span that fits neither is a Split: `take` whole chunks now, the rest re-planned after
//     them, down to one chunk. Splitting never lends, so no split span pays for a borrow it
//     cannot use twice.
// `lent_room` is what the device would have once the elastic cache gave back everything it may.
[[nodiscard]] constexpr SpanPlan plan_span(const SweepShape& shape, std::size_t want,
                                           std::size_t chunk, std::uint64_t room,
                                           std::uint64_t lent_room, std::uint64_t bank,
                                           std::uint64_t reserve) noexcept {
    SpanPlan plan;
    if (chunk == 0 || want <= chunk) {
        plan.choice = SpanChoice::Direct;
        return plan;
    }
    const SpanBudget budget{
        .buffers = sweep_bytes(shape, want).device, .bank = bank, .reserve = reserve};
    const std::uint64_t need = budget.total();
    if (need <= room) {
        plan.choice = SpanChoice::Run;
        plan.take   = want;
        return plan;
    }
    if (need <= lent_room) {
        plan.choice = SpanChoice::Lend;
        plan.take   = want;
        plan.lend   = need - room;
        return plan;
    }
    const std::size_t take = span_that_fits(shape, chunk, room, bank, reserve);
    if (take != 0) {
        plan.choice = SpanChoice::Split;
        plan.take   = std::min(take, want);
        return plan;
    }
    const std::size_t lent_take = span_that_fits(shape, chunk, lent_room, bank, reserve);
    if (lent_take == 0) {
        plan.choice = SpanChoice::Direct;
        return plan;
    }
    plan.choice = SpanChoice::Lend;
    plan.take   = std::min(lent_take, want);
    plan.lend   = SpanBudget{.buffers = sweep_bytes(shape, plan.take).device,
                             .bank    = bank,
                             .reserve = reserve}
                      .total() - room;
    return plan;
}

// ---------------------------------------------------------------------------------------------
// Whether a span pays for the memory it borrows (PR #1424's span_pays, adapted).
// ---------------------------------------------------------------------------------------------

// The expert cache beside the span: elastic, so it lends the span its memory while the span runs
// and takes it back afterwards; the experts that gave way are misses again for decode.
struct PromptSpanMemory {
    // Free on the device beside all else and the banks. An elastic cache has what the growing KV
    // caches have not taken: a span that no longer fits beside them runs as its halves.
    std::uint64_t room    = 0;
    std::uint64_t cache   = 0; // the expert cache's mapped bytes
    std::uint64_t experts = 0; // every routed expert's bytes
};

// Whether a span with `others` chunks after its first pays for `buffers` bytes of borrowed memory.
// A chunk routes to nearly every expert of every block, so each of the others alone would copy or
// read about what the cache lacks. An elastic cache keeps its most routed experts in what it has
// not lent: the span copies those that gave way, and decode after it copies them back, at most
// once each. Ported from PR #1424; the Given and Automatic kinds of the donor do not exist in this
// fork, which only runs an elastic cache beside growing KV.
[[nodiscard]] constexpr bool span_pays(const PromptSpanMemory& memory, std::uint64_t buffers,
                                       std::uint64_t others) noexcept {
    if (memory.cache >= memory.experts || buffers > memory.room) { return false; }
    return others * (memory.experts - memory.cache) > 2 * buffers;
}

// ---------------------------------------------------------------------------------------------
// The second mini-bank (PR #1426's restore_bank, adapted to a bank mapped on demand).
// ---------------------------------------------------------------------------------------------

// The state a decision about the second mini-bank reads.
struct BankOffer {
    std::uint64_t room      = 0; // free device bytes
    std::uint64_t held      = 0; // the elastic cache's mapped bytes
    std::uint64_t bank      = 0; // the bytes the bank needs mapped
    std::uint64_t keep_free = 0; // ExpertDeliveryOptions::keep_free_bytes
    std::uint64_t refused   = 0; // room + held when the device last refused the bank (0: never)
    std::uint64_t beside    = 0; // the most cache bytes the device held beside both banks
};

enum class BankChoice {
    Map,  // map the bank from free memory alone
    Lend, // shrink the cache by `lend` bytes, then map the bank
    Wait, // do not try: nothing changed since the last refusal, or the bank would starve the cache
    Half, // the bank does not fit and must not be forced: run the sweep on half of bank 0
};

struct BankPlan {
    BankChoice choice = BankChoice::Half;
    std::uint64_t lend = 0;
};

// Ported from PR #1426's restore_bank(), whose `room` is the free device memory beyond
// keep_free_bytes:
//  * after a refused allocation, wait until the device has more memory than it had then, so a
//    sweep that cannot have the bank does not shrink the cache again on every layer;
//  * the bank may cost the cache only what leaves the slots at least half of what they were beside
//    both banks (or half a bank): fewer would shorten the prompt spans that borrow them, and the
//    next growth would take the bank again.
// M4's sweep maps the bank per sweep rather than holding it between calls, so `refused` and
// `beside` are this fork's own state; the arithmetic is the donor's. `refused` is spare + held at
// the last refusal (0: the device never refused the bank).
[[nodiscard]] constexpr BankPlan plan_bank(const BankOffer& offer) noexcept {
    BankPlan plan;
    if (offer.bank == 0) {
        plan.choice = BankChoice::Map;
        return plan;
    }
    const std::uint64_t spare = offer.room > offer.keep_free ? offer.room - offer.keep_free : 0;
    if (offer.bank <= spare) {
        // Nothing to evict, and no refusal can be pending: the bank fits from free memory.
        plan.choice = BankChoice::Map;
        return plan;
    }
    if (spare + offer.held <= offer.refused) {
        plan.choice = BankChoice::Wait;
        return plan;
    }
    const std::uint64_t floor = std::min(offer.beside, offer.bank) / 2;
    if (spare + offer.held < offer.bank + floor) {
        plan.choice = BankChoice::Wait;
        return plan;
    }
    plan.choice = BankChoice::Lend;
    plan.lend   = offer.bank - spare;
    return plan;
}

// ---------------------------------------------------------------------------------------------
// What a growable region may lend (PR #1437's WorkspaceExpertLoan::lendable_bytes).
// ---------------------------------------------------------------------------------------------

// The bytes of [begin, end) that lie in whole granules: only those may be unmapped for another
// user, since a partially mapped granule stays resident. Ported verbatim from PR #1437.
[[nodiscard]] constexpr std::size_t lendable_bytes(std::size_t begin, std::size_t end,
                                                   std::size_t granule) noexcept {
    if (granule == 0 || begin >= end) { return 0; }
    const std::size_t first = (begin + granule - 1) / granule;
    const std::size_t last  = end / granule;
    return first < last ? (last - first) * granule : 0;
}

} // namespace ninfer::hy4_span
