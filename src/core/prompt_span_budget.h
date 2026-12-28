#pragma once

// Hy4-Flash prompt-span workspace budget and elastic mini-bank capacity decisions.
//
// Engineering track T1 of Hy4.1 Milestone 5. Every decision here is arithmetic over bytes the
// caller already knows; nothing in this header touches CUDA, so a host test drives it directly.
//
// Ported and adapted from donor implementations (see RESULT-t1.md for the full disposition table):
//   * iamwavecut/ninfer-all PR #1424, head 07e0ec4be (Apache-2.0), src/core/prompt_span.h:
//     half_span()'s whole-chunk halving (span_that_fits() is its budgeted form). span_pays() and
//     PromptSpanMemory are not carried: they decide whether a span is used at all, which is a
//     policy this fork's sweep does not make, and nothing here would call them.
//   * iamwavecut/ninfer-all PR #1426, head c3d057baf (Apache-2.0), src/core/expert_delivery.cu:
//     restore_bank()'s refusal hysteresis (bank_refused) and its slot floor, drop_bank()/make_room().
//   * iamwavecut/ninfer-all PR #1437, head a75d3b7cc (Apache-2.0),
//     src/core/workspace_expert_loan.{h,cpp}: the lend/take discipline (the lender gives a range
//     back and re-reads what the device has before relying on it). lendable_bytes() is NOT carried:
//     this fork's cache pools start on granule boundaries and ExpertDelivery::shrink() rounds up
//     to whole granules itself, so no partial granule can be lent or stranded.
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
#include "core/prompt_steps.h"

namespace ninfer::hy4_span {

// Every device buffer of a sweep, and every slice of a borrowed region, starts on this boundary
// (src/models/hy4_flash/executor.cpp's kAlign).
inline constexpr std::size_t kAlign = 256;

[[nodiscard]] constexpr std::size_t aligned(std::size_t bytes) noexcept {
    return (bytes + kAlign - 1) / kAlign * kAlign;
}

// `bytes` rounded up to `unit` (a power of two or any positive size); unit 0 or 1 is no rounding.
[[nodiscard]] constexpr std::uint64_t round_to(std::uint64_t bytes, std::uint64_t unit) noexcept {
    return unit <= 1 ? bytes : (bytes + unit - 1) / unit * unit;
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
    // The device's physical allocation unit (vmm::granularity, 2 MiB on the 3090). cudaMalloc takes
    // whole units, so each of a sweep's twelve buffers costs its 256-byte-aligned size rounded up
    // to it. 0 counts alignment only, which is what the host tests of the arithmetic use.
    std::size_t granule = 0;
    // The bytes one buffer of `bytes` costs the device.
    [[nodiscard]] constexpr std::size_t buffer(std::size_t bytes) const noexcept {
        const std::size_t a = ((bytes + kAlign - 1) / kAlign) * kAlign;
        return std::size_t(round_to(a, granule));
    }
};

struct SweepBytes {
    std::size_t per_token = 0; // the seven buffers sized by the token count, each aligned
    std::size_t batch     = 0; // the five buffers sized by the compacted batch, each aligned
    std::size_t device    = 0; // per_token + batch: what the device must find
    std::size_t host_rows = 0; // h_H_all: host bytes, never device
};

// The unaligned bytes one more token adds to the seven per-token buffers. device() never exceeds
// tokens * slope + 7 * (max(kAlign, granule) - 1) + batch, which is what sizes a span that must fit
// a room.
[[nodiscard]] constexpr std::size_t sweep_slope(const SweepShape& shape) noexcept {
    // d_sweep_pos, d_sweep_ids, d_sweep_wt, d_sweep_x, d_sweep_guard, d_sweep_fixed,
    // d_layer_pairs: 4 + 3 * (top_k * 4) + latent * 2 + 4 + latent * 8 bytes a token.
    return 4 + 3 * (4 * shape.top_k) + shape.latent * 2 + 4 + shape.latent * 8;
}

// The most tokens whose per-token buffers stay inside `bytes`: the slope bound above, so the
// caller never budgets less than the sweep allocates.
[[nodiscard]] constexpr std::size_t tokens_in(const SweepShape& shape, std::uint64_t bytes) noexcept {
    const std::uint64_t slack = 7 * (std::max<std::uint64_t>(kAlign, shape.granule) - 1);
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
    at.per_token = shape.buffer(n * 4)                    // d_sweep_pos
                 + shape.buffer(n * shape.top_k * 4)      // d_sweep_ids
                 + shape.buffer(n * shape.top_k * 4)      // d_sweep_wt
                 + shape.buffer(n * shape.latent * 2)     // d_sweep_x
                 + shape.buffer(n * 4)                    // d_sweep_guard
                 + shape.buffer(n * shape.latent * 8)     // d_sweep_fixed
                 + shape.buffer(n * shape.top_k * 4);     // d_layer_pairs
    at.batch = shape.buffer(shape.batch_cap * 4)          // d_comp_ids
             + shape.buffer(shape.batch_cap * 4)          // d_comp_wt
             + shape.buffer(shape.batch_cap * shape.latent * 2) // d_comp_x
             + shape.buffer(shape.batch_cap * 4)          // d_comp_guard
             + shape.buffer(shape.batch_cap * 4);         // d_comp_tok
    at.device    = at.per_token + at.batch;
    at.host_rows = n * hidden_rows * 4;
    return at;
}

// ---------------------------------------------------------------------------------------------
// The working set a prompt span needs beside everything already resident.
// ---------------------------------------------------------------------------------------------

// What a span must find on the device: its own buffers and the bytes that must stay free after
// them. The second mini-bank is NOT part of it. sweep_prepare maps the bank after these buffers
// exist, from the free memory it reads at that moment, and asks the cache only for the shortfall
// (map_bank below), so the bank is charged exactly once, by the code that makes the allocation,
// and never against the reserve. Whether bank 1 is elastic or permanent is the delivery's own
// state, which the executor cannot see and must not guess.
struct SpanBudget {
    std::uint64_t buffers = 0;
    std::uint64_t reserve = 0; // keep_free_bytes: headroom CUDA graphs and kernel loading take at
                               // their first launch; never borrowed, never planned into

    [[nodiscard]] constexpr std::uint64_t total() const noexcept { return buffers + reserve; }
};

[[nodiscard]] constexpr SpanBudget budget_for(const SweepShape& shape, std::size_t tokens,
                                              std::uint64_t reserve) noexcept {
    return {.buffers = sweep_bytes(shape, tokens).device, .reserve = reserve};
}

// How a span of `want` tokens proceeds in `room` free device bytes.
//   Run   - `want` tokens fit beside the reserve; run them as one sweep.
//   Lend  - they fit once the elastic expert cache gives `lend` bytes back. take == want always:
//           a lend is only ever made for a span that then runs whole.
//   Split - they do not fit; `take` whole chunks (< want) make the first piece. Each piece plans
//           for itself, so it lends what it needs when it runs, not before.
//   Direct- no sweep of this span fits even with the cache's help (or it is one chunk or less and
//           does not fit): run it chunk by chunk, never as a sweep.
enum class SpanChoice { Run, Lend, Split, Direct };

struct SpanPlan {
    SpanChoice choice = SpanChoice::Direct;
    std::size_t take  = 0;  // the tokens of the first (or only) piece
    std::uint64_t lend = 0; // Lend: the bytes the elastic cache must give back first
};

// The most tokens, in whole chunks and at least one chunk, whose budget `room` holds. 0 when even
// one chunk does not fit. `chunk` is options.prefill_chunk, the sweep's tile. The result always
// fits: device() is at most tokens * slope + 7 * (max(kAlign, granule) - 1) + batch, and the room
// left for the per-token part is reduced by that slack before the slope divides it.
[[nodiscard]] constexpr std::size_t span_that_fits(const SweepShape& shape, std::size_t chunk,
                                                   std::uint64_t room,
                                                   std::uint64_t reserve) noexcept {
    if (chunk == 0) { return 0; }
    if (budget_for(shape, chunk, reserve).total() > room) { return 0; }
    // tokens_in() is a safe bound (it charges the worst alignment slack), not the exact fit: start
    // from it, then settle on the largest whole-chunk span whose exact cost holds. The two loops
    // move by at most a few chunks.
    const std::uint64_t fixed = sweep_bytes(shape, chunk).batch + reserve;
    std::size_t tokens        = room > fixed ? tokens_in(shape, room - fixed) / chunk * chunk : 0;
    if (tokens < chunk) { tokens = chunk; }
    while (tokens > chunk && budget_for(shape, tokens, reserve).total() > room) { tokens -= chunk; }
    while (budget_for(shape, tokens + chunk, reserve).total() <= room) { tokens += chunk; }
    return tokens;
}

// The first half of `tokens` in whole chunks; 0 for one chunk or less. Ported verbatim from
// PR #1424's half_span(). plan_span() sizes its pieces by the budget instead (span_that_fits), and
// this stays as the documented bound a piece must respect: never past half of what it came from
// unless the budget allows more.
[[nodiscard]] constexpr std::size_t half_span(std::size_t tokens, std::size_t chunk) noexcept {
    return tokens <= chunk ? 0 : (tokens / 2 + chunk - 1) / chunk * chunk;
}

// Plan a span of `want` tokens against `room` free device bytes; `lent_room` is what the device
// would have once the elastic cache gave back everything it may (== room when it cannot lend).
//   * a span that fits runs whole, whatever its length; the sweep tiles it internally;
//   * a span that fits only once the cache gives memory back is a Lend, of exactly the shortfall;
//   * a longer span that fits neither is a Split into whole chunks, strictly fewer than `want`;
//   * anything else is Direct.
[[nodiscard]] constexpr SpanPlan plan_span(const SweepShape& shape, std::size_t want,
                                           std::size_t chunk, std::uint64_t room,
                                           std::uint64_t lent_room,
                                           std::uint64_t reserve) noexcept {
    SpanPlan plan;
    if (lent_room < room) { lent_room = room; }
    if (chunk == 0 || want == 0) { return plan; }
    const std::uint64_t need = budget_for(shape, want, reserve).total();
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
    if (want <= chunk) { return plan; } // Direct: nothing smaller than a chunk to cut it into
    const std::size_t take = span_that_fits(shape, chunk, lent_room, reserve);
    if (take == 0) { return plan; } // Direct
    plan.choice = SpanChoice::Split;
    plan.take   = std::min(take, (want - 1) / chunk * chunk); // whole chunks, strictly < want
    return plan;
}

// ---------------------------------------------------------------------------------------------
// Consuming a plan: which tokens run where, and which logit rows each piece owns.
// ---------------------------------------------------------------------------------------------

// The logit rows a call asked for: the LAST `rows` tokens of the whole call, into rows
// [dst, dst + rows) of the executor's logits.
struct SpanLogits {
    std::size_t rows = 0;
    int dst          = 0;
};

// One piece of the call: tokens [off, off + size) of it, and the logit rows that fall inside it.
// The rows a piece owns are a suffix of the piece (the call's rows are its last ones): rows == 0
// for a piece before them, at most `size` for the piece they start in, `size` for every piece
// after it. dst is where the piece's first row goes.
struct Piece {
    std::size_t off    = 0;
    std::size_t size   = 0;
    std::uint32_t rows = 0;
    int dst            = 0;
};

[[nodiscard]] constexpr Piece piece_of(std::size_t off, std::size_t size, std::size_t total,
                                       SpanLogits logits) noexcept {
    Piece piece{.off = off, .size = size};
    if (logits.rows == 0 || logits.rows > total) { return piece; }
    const std::size_t first = total - logits.rows;
    const std::size_t lo    = std::max(off, first);
    if (off + size > lo) {
        piece.rows = std::uint32_t(off + size - lo);
        piece.dst  = logits.dst + int(lo - first);
    }
    return piece;
}

// Runs one prompt call of `total` tokens as the plan says, against an Env that owns the device:
//   Env::free_bytes()          -> free device bytes now (cudaMemGetInfo)
//   Env::lendable_bytes()      -> the most the elastic expert cache could give back (0: cannot)
//   Env::reclaim(bytes)        -> asks the cache for `bytes`; the bytes it reports freeing
//   Env::sweep(off, n, rows, dst) -> one layer-major sweep of tokens [off, off + n)
//   Env::chunk(off, n, rows, dst) -> the ordinary path for n <= chunk tokens
// The executor's Env does the real work and a host test's does arithmetic; the decisions are these.
//
// Guarantees (checked by tests/models/hy4_flash/test_prompt_span_budget.cpp against fake devices):
//   * every token of [0, total) is run exactly once, in order; no piece reaches past `total`, the
//     last piece is exactly what is left, and a chunk-path piece never exceeds `chunk` tokens;
//   * every sweep starts on a whole chunk of the call, so each tile holds the tokens the unsplit
//     sweep's tile would;
//   * a sweep starts only with its buffers and the reserve free, as read AFTER any reclaim and
//     whatever the reclaim reported: memory the reserve protects is never planned into;
//   * a piece reclaims at most once, sized to its shortfall; when a reclaim leaves the piece short
//     the cache is not asked again during this call, and the piece falls to what is free;
//   * a piece is strictly smaller than the span it came from, so planning cannot recurse without
//     progress; a Direct plan runs chunks only and can never re-enter a sweep;
//   * each logit row is produced once, by the piece that holds its token, at its own destination.
template <typename Env>
class SpanRunner {
public:
    SpanRunner(const SweepShape& shape, std::size_t chunk, std::size_t min_sweep,
               std::uint64_t reserve, std::size_t total, SpanLogits logits, Env& env)
        : shape_(shape), chunk_(chunk), min_sweep_(min_sweep), reserve_(reserve), total_(total),
          logits_(logits), env_(env) {}

    // A sweep keeps its logit rows in one tile (the tail rows pass through a tile-sized buffer), so
    // a call that wants more rows than a chunk runs on the chunk path, which cuts them by chunk.
    void run() { run(0, total_, logits_.rows <= chunk_); }

private:
    void run(std::size_t off, std::size_t n, bool sweep_ok) {
        if (n == 0) { return; }
        if (!sweep_ok || chunk_ == 0 || n < min_sweep_) {
            direct(off, n);
            return;
        }
        const std::uint64_t room = env_.free_bytes();
        const std::uint64_t lent = exhausted_ ? 0 : env_.lendable_bytes();
        SpanPlan plan = plan_span(shape_, n, chunk_, room, room + lent, reserve_);
        if (plan.choice == SpanChoice::Lend) {
            (void)env_.reclaim(plan.lend);
            const std::uint64_t after = env_.free_bytes();
            const std::uint64_t need  = budget_for(shape_, n, reserve_).total();
            if (after >= need) {
                plan.choice = SpanChoice::Run;
            } else {
                // The cache freed less than the plan counted on, or something else took it: plan
                // again from what the device has now, and leave the cache alone for the call.
                exhausted_ = true;
                plan       = plan_span(shape_, n, chunk_, after, after, reserve_);
            }
        }
        switch (plan.choice) {
        case SpanChoice::Run:
        case SpanChoice::Lend: // unreachable after the re-plan above; a sweep needs it satisfied
            sweep(off, n);
            return;
        case SpanChoice::Split:
            for (std::size_t at = 0; at < n;) {
                const std::size_t rem = n - at;
                const std::size_t step_n =
                    rem > plan.take
                        ? std::size_t(ninfer::balanced_prompt_step(
                              std::uint32_t(rem), std::uint32_t(plan.take), false,
                              std::uint32_t(std::max<std::size_t>(chunk_, 128U))))
                        : rem;
                run(off + at, step_n, true);
                at += step_n;
            }
            return;
        case SpanChoice::Direct:
            direct(off, n);
            return;
        }
    }

    void direct(std::size_t off, std::size_t n) {
        for (std::size_t at = 0; at < n;) {
            const std::size_t rem = n - at;
            const std::size_t take =
                (chunk_ && rem > chunk_)
                    ? std::size_t(ninfer::balanced_prompt_step(
                          std::uint32_t(rem), std::uint32_t(chunk_), false, 64U))
                    : rem;
            const Piece piece = piece_of(off + at, take, total_, logits_);
            env_.chunk(piece.off, piece.size, piece.rows, piece.dst);
            at += take;
        }
    }

    void sweep(std::size_t off, std::size_t n) {
        const Piece piece = piece_of(off, n, total_, logits_);
        env_.sweep(piece.off, piece.size, piece.rows, piece.dst);
    }

    SweepShape shape_;
    std::size_t chunk_, min_sweep_;
    std::uint64_t reserve_;
    std::size_t total_;
    SpanLogits logits_;
    Env& env_;
    bool exhausted_ = false;
};

// ---------------------------------------------------------------------------------------------
// The second mini-bank (PR #1426's restore_bank, adapted to a bank mapped on demand).
// ---------------------------------------------------------------------------------------------

// The state a decision about the second mini-bank reads. `bank` is what the device must supply:
// the bank's bytes rounded up to the device's granule.
struct BankOffer {
    std::uint64_t room      = 0; // free device bytes now, after the sweep's own buffers exist
    std::uint64_t held      = 0; // the elastic cache's mapped bytes
    std::uint64_t bank      = 0;
    std::uint64_t keep_free = 0; // ExpertDeliveryOptions::keep_free_bytes
    std::uint64_t refused   = 0; // spare + held when the device last refused the bank (0: never)
    std::uint64_t beside    = 0; // the most cache bytes the device has held (a high-water mark)
};

enum class BankChoice {
    Map,  // map the bank from free memory beyond the reserve
    Lend, // the cache gives back `lend` bytes, then the bank maps
    Wait, // do not try; the sweep runs on half of bank 0
};

struct BankPlan {
    BankChoice choice = BankChoice::Wait;
    std::uint64_t lend = 0;
};

// Ported from PR #1426's restore_bank(), whose `room` is the free device memory beyond
// keep_free_bytes:
//  * after a refused allocation, wait until the device has more memory than it had then, so a
//    sweep that cannot have the bank shrinks the cache again. M4 maps the bank per sweep, so the
//    memory of the refusal is kept across sweeps: the state at the next sweep's decision equals
//    the one at the refusal until something else frees memory, and then the bank is tried again;
//  * the bank may cost the cache only what leaves the slots at least half of the bank (or half
//    of what the cache ever held, if smaller): fewer would shorten the prompt spans that borrow
//    them, and the next growth would take the bank again.
[[nodiscard]] constexpr BankPlan plan_bank(const BankOffer& offer) noexcept {
    BankPlan plan;
    if (offer.bank == 0) {
        plan.choice = BankChoice::Map;
        return plan;
    }
    const std::uint64_t spare = offer.room > offer.keep_free ? offer.room - offer.keep_free : 0;
    if (offer.bank <= spare) {
        plan.choice = BankChoice::Map;
        return plan;
    }
    if (offer.refused != 0 && spare + offer.held <= offer.refused) { return plan; } // Wait
    const std::uint64_t floor = std::min(offer.beside, offer.bank) / 2;
    if (spare + offer.held < offer.bank + floor) { return plan; } // Wait
    plan.choice = BankChoice::Lend;
    plan.lend   = offer.bank - spare;
    return plan;
}

enum class BankOutcome {
    Mapped,
    Waited,  // plan_bank declined; nothing was reclaimed
    Short,   // the cache gave back less than the plan counted on: nothing was mapped, and the
             // reserve was not touched
    Refused, // the device refused the allocation
};

// Decides, reclaims at most once, re-reads the device and maps, against a Dev that owns it:
//   Dev::free_bytes()      -> free device bytes now
//   Dev::cache_bytes()     -> the elastic cache's mapped bytes
//   Dev::reclaim(bytes)    -> the cache gives back at least `bytes`; the bytes it freed
//   Dev::map()             -> maps the bank; false when the device cannot supply it (the region is
//                             then as it was)
// The bank is only mapped when, after any reclaim, the free memory held the bank AND the reserve:
// a reclaim that freed less than asked is not made good from keep_free_bytes. `refused` is the
// caller's memory across sweeps (BankOffer::refused): set when the bank could not be had, cleared
// when it was. `beside` is the most cache bytes the device has held.
template <typename Dev>
[[nodiscard]] BankOutcome map_bank(Dev& dev, std::uint64_t bank, std::uint64_t keep_free,
                                   std::uint64_t beside, std::uint64_t& refused) {
    if (bank == 0) { return BankOutcome::Mapped; }
    BankOffer offer{.room      = dev.free_bytes(),
                    .held      = dev.cache_bytes(),
                    .bank      = bank,
                    .keep_free = keep_free,
                    .refused   = refused,
                    .beside    = beside};
    const std::uint64_t spare = offer.room > keep_free ? offer.room - keep_free : 0;
    const std::uint64_t mark  = spare + offer.held;
    const BankPlan plan       = plan_bank(offer);
    if (plan.choice == BankChoice::Wait) { return BankOutcome::Waited; }
    if (plan.choice == BankChoice::Lend) {
        (void)dev.reclaim(plan.lend);
        if (dev.free_bytes() < bank + keep_free) {
            refused = mark;
            return BankOutcome::Short;
        }
    }
    if (dev.map()) {
        refused = 0;
        return BankOutcome::Mapped;
    }
    refused = mark;
    return BankOutcome::Refused;
}

} // namespace ninfer::hy4_span
