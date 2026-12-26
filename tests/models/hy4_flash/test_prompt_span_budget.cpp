// Hy4-Flash prompt-span budget and elastic mini-bank decisions, driven on the host.
//
// This is engineering track T1's scoped test for src/core/prompt_span_budget.h. It needs no CUDA,
// no artifact and no device: every expectation is arithmetic over the same shape the served model
// runs (Hy4.1-flash Q4_K_M: routed_expert_hidden_size 1536, top-16 of 512, hc_mult 4 x hidden 3072,
// prefill_chunk 256, mini-bank 2 x 64 slots, keep_free 160 MiB). Run it with any C++20 host
// compiler, e.g.
//
//   c++ -std=c++20 -O2 -I src tests/models/hy4_flash/test_prompt_span_budget.cpp -o /tmp/t1_budget
//
// The GPU-side counterpart is tests/models/hy4_flash/test_prompt_span_real.cpp, which needs a real
// artifact and a device and is delivered unrun.

#include "core/prompt_span_budget.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace ninfer::hy4_span;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

// The served shape: latent 1536, top-16, batch max_t(256) * 16, residual rows hc_mult * hidden.
constexpr std::size_t kChunk     = 256;
constexpr std::size_t kSweepMax  = 10240;
constexpr SweepShape kShape{.latent = 1536, .top_k = 16, .batch_cap = 256 * 16};
constexpr std::size_t kHiddenRows = 4 * 3072;

constexpr std::uint64_t kMiB      = std::uint64_t(1) << 20;
constexpr std::uint64_t kGiB      = std::uint64_t(1) << 30;
constexpr std::uint64_t kBank     = 140 * kMiB; // one mini-bank of 64 slots
constexpr std::uint64_t kKeepFree = 160 * kMiB; // ExpertDeliveryOptions::keep_free_bytes

// The independent count of executor.cpp's twelve sweep buffers, so the header's arithmetic is
// checked against the allocations rather than against itself.
std::size_t expected_device(std::size_t tokens) {
    std::size_t all = 0;
    all += aligned(tokens * 4);                             // d_sweep_pos
    all += aligned(tokens * kShape.top_k * 4);               // d_sweep_ids
    all += aligned(tokens * kShape.top_k * 4);               // d_sweep_wt
    all += aligned(tokens * kShape.latent * 2);              // d_sweep_x
    all += aligned(tokens * 4);                              // d_sweep_guard
    all += aligned(tokens * kShape.latent * 8);              // d_sweep_fixed
    all += aligned(tokens * kShape.top_k * 4);               // d_layer_pairs
    all += aligned(kShape.batch_cap * 4);                    // d_comp_ids
    all += aligned(kShape.batch_cap * 4);                    // d_comp_wt
    all += aligned(kShape.batch_cap * kShape.latent * 2);    // d_comp_x
    all += aligned(kShape.batch_cap * 4);                    // d_comp_guard
    all += aligned(kShape.batch_cap * 4);                    // d_comp_tok
    return all;
}

void test_sweep_bytes() {
    for (const std::size_t tokens : {std::size_t(0), std::size_t(1), std::size_t(255),
                                     std::size_t(256), std::size_t(257), std::size_t(2048),
                                     std::size_t(9216), std::size_t(10239), std::size_t(10240),
                                     std::size_t(10241)}) {
        const SweepBytes at = sweep_bytes(kShape, tokens, kHiddenRows);
        check(at.device == expected_device(tokens),
              "sweep_bytes(" + std::to_string(tokens) + ") counts the twelve buffers exactly");
        check(at.device == at.per_token + at.batch, "per_token + batch is the device total");
        check(at.host_rows == tokens * kHiddenRows * 4,
              "host rows are hc_mult * hidden * f32 a token");
    }
    const SweepBytes one = sweep_bytes(kShape, 1), big = sweep_bytes(kShape, kSweepMax);
    check(one.batch == big.batch, "the compacted batch buffers do not grow with the span");
    check(big.per_token > one.per_token, "the per-token buffers grow with the span");

    // A token costs 15,560 unaligned bytes; the slope bound must never undercount a real span.
    const std::size_t slope = sweep_slope(kShape);
    check(slope == 15560, "the unaligned per-token cost of the served shape");
    for (const std::size_t tokens : {std::size_t(1), std::size_t(255), std::size_t(256),
                                     std::size_t(257), std::size_t(2048), std::size_t(10240),
                                     std::size_t(10241)}) {
        const SweepBytes at = sweep_bytes(kShape, tokens);
        check(at.device <= tokens * slope + 7 * (kAlign - 1) + at.batch,
              "the slope bound holds for " + std::to_string(tokens) + " tokens");
    }
    check(tokens_in(kShape, 15560 * 256 + 7 * (kAlign - 1)) >= 256,
          "tokens_in covers a chunk once the alignment slack is allowed for");
    check(tokens_in(kShape, 15560 * 256) == 255, "tokens_in keeps the alignment slack in hand");
    check(tokens_in(kShape, 0) == 0 && tokens_in(kShape, 7 * (kAlign - 1)) == 0,
          "tokens_in of nothing is nothing");

    // 10,240 tokens is the sweep this fork is tuned for: about 164 MiB of device buffers, and
    // 503 MiB of host residual rows that are not device memory at all.
    const double mib = double(sweep_bytes(kShape, kSweepMax).device) / double(kMiB);
    check(mib > 160.0 && mib < 168.0, "a 10,240-token sweep takes 160-168 MiB of device buffers");
    check(sweep_bytes(kShape, kSweepMax, kHiddenRows).host_rows == 10240ULL * 12288 * 4,
          "a 10,240-token sweep stages 503 MiB of rows on the host");
    check(sweep_bytes(kShape, 0).per_token == 0, "no tokens, no per-token buffers");
}

void test_half_span() {
    check(half_span(0, kChunk) == 0, "half_span of nothing");
    check(half_span(255, kChunk) == 0, "half_span of less than a chunk");
    check(half_span(256, kChunk) == 0, "half_span of one chunk");
    check(half_span(257, kChunk) == 256, "half_span of a chunk and one token is a chunk");
    check(half_span(512, kChunk) == 256, "half_span of two chunks");
    check(half_span(10240, kChunk) == 5120, "half_span of the whole sweep");
    check(half_span(10241, kChunk) == 5120, "half_span rounds to whole chunks");
    for (std::size_t tokens = kChunk + 1; tokens <= 20481; tokens += 1) {
        const std::size_t half = half_span(tokens, kChunk);
        if (half == 0) { continue; }
        check(half % kChunk == 0, "half_span stays in whole chunks");
        check(half < tokens, "half_span is a proper part");
    }
}

void test_span_that_fits() {
    const SweepBytes chunk = sweep_bytes(kShape, kChunk);
    const std::uint64_t one = chunk.device + kBank + kKeepFree;
    check(span_that_fits(kShape, kChunk, 0, kBank, kKeepFree) == 0, "no free space: no span");
    check(span_that_fits(kShape, kChunk, one - 1, kBank, kKeepFree) == 0,
          "one byte short of one chunk: no span");
    check(span_that_fits(kShape, kChunk, one, kBank, kKeepFree) == kChunk, "one chunk fits exactly");
    check(span_that_fits(kShape, kChunk, one + 1, kBank, kKeepFree) == kChunk,
          "one byte more does not buy a second chunk");
    check(span_that_fits(kShape, kChunk, one, 0, kKeepFree) > kChunk,
          "without a bank the same room holds more than one chunk");
    check(span_that_fits(kShape, kChunk, chunk.device, 0, 0) == kChunk,
          "with no bank and no reserve a chunk fits its own buffers");
    check(span_that_fits(kShape, 0, one, kBank, kKeepFree) == 0, "no chunk, no span");

    std::uint64_t last = 0;
    for (std::uint64_t room = one; room <= one + 400 * kMiB; room += 8 * kMiB) {
        const std::size_t take = span_that_fits(kShape, kChunk, room, kBank, kKeepFree);
        check(take >= kChunk && take % kChunk == 0, "the fit is whole chunks and at least one");
        check(sweep_bytes(kShape, take).device + kBank + kKeepFree <= room,
              "the span the fit returns fits the room it was given");
        check(take >= last, "the fit never shrinks as the room grows");
        last = take;
    }
}

void test_plan_span() {
    const std::uint64_t cache = 15 * kGiB;      // mapped elastic cache at rest
    const std::uint64_t floor = 1 * kGiB;       // the slots it must keep
    const std::uint64_t lendable = cache - floor;

    {   // The 10,240-token opportunity is preserved whenever the cache may lend.
        const std::uint64_t need = sweep_bytes(kShape, kSweepMax).device + kBank + kKeepFree;
        const SpanPlan p = plan_span(kShape, kSweepMax, kChunk, need - 1, need - 1 + lendable,
                                     kBank, kKeepFree);
        check(p.choice == SpanChoice::Lend, "a 10,240-token span lends from the cache");
        check(p.take == kSweepMax, "the whole sweep runs as one span");
        check(p.lend == 1, "the lend is exactly the shortfall");
    }
    {   // It runs outright when the device has the bytes.
        const std::uint64_t need = sweep_bytes(kShape, kSweepMax).device + kBank + kKeepFree;
        const SpanPlan p = plan_span(kShape, kSweepMax, kChunk, need, need, kBank, kKeepFree);
        check(p.choice == SpanChoice::Run && p.take == kSweepMax && p.lend == 0,
              "a span that fits runs without a lend");
    }
    {   // A lend is never asked for more than the cache can give.
        const SpanPlan p = plan_span(kShape, kSweepMax, kChunk, 1, 1 + lendable, kBank, kKeepFree);
        check(p.choice == SpanChoice::Lend, "an almost empty device still lends");
        check(p.lend <= lendable, "the lend stays inside what the cache may give");
    }
    {   // Nothing fits and nothing may be lent: split into whole chunks, never below one chunk.
        const std::uint64_t room = 400 * kMiB;
        const SpanPlan p = plan_span(kShape, kSweepMax, kChunk, room, room, kBank, kKeepFree);
        check(p.choice == SpanChoice::Split, "a sweep that cannot fit splits");
        check(p.take % kChunk == 0 && p.take >= kChunk && p.take < kSweepMax,
              "the first span is whole chunks and a proper part");
        check(p.lend == 0, "a split does not lend");
        check(sweep_bytes(kShape, p.take).device + kBank + kKeepFree <= room, "the split span fits");
    }
    {   // Even one chunk does not fit: the direct fallback.
        const SpanPlan p = plan_span(kShape, kSweepMax, kChunk, 0, 0, kBank, kKeepFree);
        check(p.choice == SpanChoice::Direct && p.take == 0,
              "no room at all falls back to chunk-by-chunk forward_into");
    }
    {   // The partial final span: 10,239, 10,240 and 10,241 tokens each run whole when they fit.
        for (const std::size_t want : {std::size_t(10239), std::size_t(10240), std::size_t(10241)}) {
            const std::uint64_t need = sweep_bytes(kShape, want).device + kBank + kKeepFree;
            const SpanPlan p = plan_span(kShape, want, kChunk, need, need, kBank, kKeepFree);
            check(p.choice == SpanChoice::Run && p.take == want,
                  "a span of " + std::to_string(want) + " tokens runs whole");
        }
    }
    {   // A request of a chunk or less is never a span, however much room there is.
        for (const std::size_t want : {std::size_t(0), std::size_t(1), std::size_t(255),
                                       std::size_t(256)}) {
            const SpanPlan p = plan_span(kShape, want, kChunk, 64 * kGiB, 64 * kGiB, kBank,
                                         kKeepFree);
            check(p.choice == SpanChoice::Direct && p.take == 0,
                  "a request of " + std::to_string(want) + " tokens is not a span");
        }
    }
    {   // A span that needs the bank cannot run without it: the bank is part of the budget.
        const std::uint64_t need = sweep_bytes(kShape, kSweepMax).device + kBank + kKeepFree;
        const SpanPlan p = plan_span(kShape, kSweepMax, kChunk, need - kBank, need - kBank, kBank,
                                     kKeepFree);
        check(p.choice == SpanChoice::Split, "without the bank's memory the sweep splits");
    }
}

void test_plan_bank() {
    {   // It fits from free memory beyond keep_free: nothing is evicted.
        const BankPlan p = plan_bank({.room = kBank + kKeepFree + 1, .held = 15 * kGiB,
                                      .bank = kBank, .keep_free = kKeepFree, .refused = 0,
                                      .beside = 15 * kGiB});
        check(p.choice == BankChoice::Map && p.lend == 0, "a bank that fits maps without a lend");
    }
    {   // Exactly at the reserve boundary it still fits; one byte less does not.
        check(plan_bank({.room = kBank + kKeepFree, .held = 15 * kGiB, .bank = kBank,
                         .keep_free = kKeepFree, .refused = 0, .beside = 15 * kGiB}).choice ==
                  BankChoice::Map,
              "the last byte of the reserve still maps the bank");
        check(plan_bank({.room = kBank + kKeepFree - 1, .held = 15 * kGiB, .bank = kBank,
                         .keep_free = kKeepFree, .refused = 0, .beside = 15 * kGiB}).choice ==
                  BankChoice::Lend,
              "one byte into the reserve lends from the cache");
    }
    {   // It needs the cache to give way, and the slots stay above half of what they were.
        const BankPlan p = plan_bank({.room = 100 * kMiB, .held = 15 * kGiB, .bank = kBank,
                                      .keep_free = kKeepFree, .refused = 0, .beside = 15 * kGiB});
        check(p.choice == BankChoice::Lend, "a bank that does not fit lends from the cache");
        check(p.lend == kBank, "the lend covers the bank beyond the reserve");
    }
    {   // Refusal hysteresis: nothing changed since the device last refused the bank.
        check(plan_bank({.room = 100 * kMiB, .held = 1000 * kMiB, .bank = kBank,
                         .keep_free = kKeepFree, .refused = 1000 * kMiB, .beside = 15 * kGiB})
                  .choice == BankChoice::Wait,
              "no more memory than at the last refusal: wait");
        check(plan_bank({.room = 100 * kMiB, .held = 1000 * kMiB + 1, .bank = kBank,
                         .keep_free = kKeepFree, .refused = 1000 * kMiB, .beside = 15 * kGiB})
                  .choice == BankChoice::Lend,
              "one byte past the refusal: try again");
    }
    {   // The slot floor: the bank would starve the cache, so it is not forced.
        check(plan_bank({.room = 0, .held = kBank + 1, .bank = kBank, .keep_free = kKeepFree,
                         .refused = 0, .beside = 15 * kGiB})
                  .choice == BankChoice::Wait,
              "a bank that would starve the cache waits");
        check(plan_bank({.room = 0, .held = kBank + kBank / 2, .bank = kBank,
                         .keep_free = kKeepFree, .refused = 0, .beside = 15 * kGiB})
                  .choice == BankChoice::Lend,
              "exactly half a bank left beside it is still worth taking");
    }
    {   // An empty device with an empty cache waits rather than forcing a half.
        check(plan_bank({.room = 0, .held = 0, .bank = kBank, .keep_free = kKeepFree,
                         .refused = 0, .beside = 0})
                  .choice == BankChoice::Wait,
              "an empty device with an empty cache waits");
    }
    {   // No bank to map at all.
        const BankPlan p = plan_bank({.room = 0, .held = 0, .bank = 0, .keep_free = kKeepFree});
        check(p.choice == BankChoice::Map && p.lend == 0, "no bank, nothing to decide");
    }
}

void test_lendable_bytes() {
    const std::size_t g = 2 * kMiB; // a typical VMM granule
    check(lendable_bytes(0, 0, g) == 0, "an empty range lends nothing");
    check(lendable_bytes(10, 10, g) == 0, "an empty range at an offset lends nothing");
    check(lendable_bytes(0, g - 1, g) == 0, "a range short of one granule lends nothing");
    check(lendable_bytes(0, g, g) == g, "exactly one granule lends one granule");
    check(lendable_bytes(1, g + 1, g) == 0, "a range that straddles one granule lends nothing");
    check(lendable_bytes(g, 3 * g, g) == 2 * g, "two whole granules inside a range");
    check(lendable_bytes(1, 3 * g - 1, g) == g, "only the whole granule inside a range");
    check(lendable_bytes(0, 5, 0) == 0, "no granule, nothing lendable");
    check(lendable_bytes(0, 10 * g, g) == 10 * g, "a whole region lends whole");
}

void test_span_pays() {
    const PromptSpanMemory memory{.room = 4 * kGiB, .cache = 15 * kGiB, .experts = 85 * kGiB};
    check(span_pays(memory, 164 * kMiB, 39), "a 10,240-token span pays for its buffers");
    check(!span_pays(memory, 164 * kMiB, 0), "a one-chunk span does not borrow");
    check(!span_pays(memory, 5 * kGiB, 39), "buffers past the room never pay");
    const PromptSpanMemory full{.room = 4 * kGiB, .cache = 85 * kGiB, .experts = 85 * kGiB};
    check(!span_pays(full, 164 * kMiB, 39), "a cache that holds every expert never lends");
}

// A whole run of requests against a fixed device, checking that the ledger returns to where it
// started and that no request loses tokens.
void test_request_run() {
    const std::uint64_t cache_floor = 1 * kGiB;
    const std::uint64_t cache_rest  = 15 * kGiB;
    const std::uint64_t room_rest   = 161 * kMiB;

    // With the cache able to lend, every request runs as one span.
    for (const std::size_t want : {std::size_t(2048), std::size_t(9216), std::size_t(10240),
                                   std::size_t(10241)}) {
        const std::uint64_t lendable = cache_rest - cache_floor;
        const SpanPlan p = plan_span(kShape, want, kChunk, room_rest, room_rest + lendable, kBank,
                                     kKeepFree);
        check(p.choice == SpanChoice::Lend && p.take == want,
              "a request of " + std::to_string(want) + " tokens runs as one lent span");
        check(p.lend <= lendable, "the lend stays inside the cache");
        check(sweep_bytes(kShape, p.take).device + kBank + kKeepFree == room_rest + p.lend,
              "the lend is exactly what the span needs");
    }

    // A final short request is never a span and leaves the ledger where it was.
    for (const std::size_t want : {std::size_t(37), std::size_t(255), std::size_t(256)}) {
        const SpanPlan p = plan_span(kShape, want, kChunk, room_rest,
                                     room_rest + cache_rest - cache_floor, kBank, kKeepFree);
        check(p.choice == SpanChoice::Direct && p.take == 0,
              "a final request of " + std::to_string(want) + " tokens is not a span");
    }

    // A request one token past a chunk is a span, as the served default sweep_min_tokens has it.
    check(plan_span(kShape, 257, kChunk, room_rest, room_rest + cache_rest - cache_floor, kBank,
                    kKeepFree)
                  .choice == SpanChoice::Lend,
          "a request of 257 tokens is a span");

    // Without a lend the same requests split into whole chunks and lose no tokens. 330 MiB holds
    // one chunk beside the bank and the reserve, and none of the requests whole.
    const std::uint64_t room_split = 330 * kMiB;
    for (const std::size_t want : {std::size_t(2048), std::size_t(9216), std::size_t(10240),
                                   std::size_t(10241)}) {
        std::size_t left = want;
        int spans = 0;
        bool split = false;
        while (left > kChunk) {
            const SpanPlan p = plan_span(kShape, left, kChunk, room_split, room_split, kBank,
                                         kKeepFree);
            check(p.choice == SpanChoice::Split || p.choice == SpanChoice::Run,
                  "a request of " + std::to_string(want) + " tokens splits or runs");
            if (p.choice == SpanChoice::Direct) { break; }
            check(p.lend == 0, "a span planned without a lend does not lend");
            check(sweep_bytes(kShape, p.take).device + kBank + kKeepFree <= room_split,
                  "every span fits the room it was given");
            if (p.choice == SpanChoice::Split) {
                split = true;
                check(p.take >= kChunk && p.take % kChunk == 0 && p.take < left,
                      "a split span is whole chunks and a proper part");
            } else {
                check(p.take == left, "a span that runs takes the whole remainder");
            }
            left -= p.take;
            ++spans;
            check(spans < 4096, "the split terminates");
        }
        check(left <= kChunk, "a request of " + std::to_string(want) +
                                  " tokens ends in a chunk or less");
        check(spans >= 1, "a request of " + std::to_string(want) + " tokens ran at least one span");
        check(split, "a request of " + std::to_string(want) + " tokens split at least once");
    }

    // The sweep opportunity survives: a 10,240-token request is still one span afterwards.
    const SpanPlan again = plan_span(kShape, kSweepMax, kChunk, room_rest,
                                     room_rest + cache_rest - cache_floor, kBank, kKeepFree);
    check(again.choice == SpanChoice::Lend && again.take == kSweepMax,
          "the 10,240-token sweep is still one span after the run");
}

} // namespace

int main() {
    test_sweep_bytes();
    test_half_span();
    test_span_that_fits();
    test_plan_span();
    test_plan_bank();
    test_lendable_bytes();
    test_span_pays();
    test_request_run();
    std::printf("%s prompt-span budget (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
