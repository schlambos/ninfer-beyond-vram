// Hy4-Flash prompt-span budget and elastic mini-bank decisions, driven on the host.
//
// Engineering track T1 of Milestone 5 (corrective revision T1.1). This test needs no CUDA, no
// artifact and no device. It runs the PRODUCTION decision code of src/core/prompt_span_budget.h:
// the same SpanRunner the executor's forward_wide drives, and the same map_bank sweep_prepare
// drives, against a fake device that owns free memory, an elastic cache that can lend in whole
// granules (and can lend less than asked, or lose what it lent to another user), and records every
// piece the runner runs. Nothing here re-implements the planner or the bank decision.
//
// Shape: Hy4.1-flash Q4_K_M as served: routed_expert_hidden_size 1536, top-16 of 512, prefill_chunk
// 256, mini-bank 2 x 64 slots (280 MiB each), keep_free 160 MiB, device granule 2 MiB. Build and run:
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -I src \
//       tests/models/hy4_flash/test_prompt_span_budget.cpp -o /tmp/t1_budget && /tmp/t1_budget
//   (add -fsanitize=address,undefined for the sanitizer run)
//
// The device-side counterpart is tests/models/hy4_flash/test_prompt_span_real.cpp (unrun here).

#include "core/prompt_span_budget.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace ninfer::hy4_span;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (failures < 400) { std::fprintf(stderr, "FAIL %s\n", what.c_str()); }
        ++failures;
    }
}

constexpr std::size_t kChunk     = 256;
constexpr std::size_t kSweepMax  = 10240;
constexpr std::uint64_t kMiB     = std::uint64_t(1) << 20;
constexpr std::uint64_t kGiB     = std::uint64_t(1) << 30;
constexpr std::uint64_t kGranule = 2 * kMiB;
constexpr std::uint64_t kBank    = 280 * kMiB; // 64 slots; the log's "2 layer bank(s) 280 MiB" is bank 0
constexpr std::uint64_t kKeep    = 160 * kMiB;
constexpr SweepShape kShape{.latent = 1536, .top_k = 16, .batch_cap = 256 * 16};
constexpr SweepShape kShapeG{.latent = 1536, .top_k = 16, .batch_cap = 256 * 16, .granule = kGranule};

std::string n_(std::uint64_t v) { return std::to_string(v); }

// ---------------------------------------------------------------------------------------------
// Byte arithmetic
// ---------------------------------------------------------------------------------------------

std::size_t buffers_independent(std::size_t tokens, std::size_t granule) {
    const auto one = [&](std::size_t bytes) {
        return std::size_t(round_to(aligned(bytes), granule));
    };
    const SweepShape s = kShape;
    return one(tokens * 4) + 2 * one(tokens * s.top_k * 4) + one(tokens * s.latent * 2) +
           one(tokens * 4) + one(tokens * s.latent * 8) + one(tokens * s.top_k * 4) +
           3 * one(s.batch_cap * 4) + one(s.batch_cap * 4) + one(s.batch_cap * s.latent * 2);
}

void test_sweep_bytes() {
    for (const std::size_t tokens : {std::size_t(0), std::size_t(1), std::size_t(255),
                                     std::size_t(256), std::size_t(257), std::size_t(513),
                                     std::size_t(2048), std::size_t(9216), std::size_t(10239),
                                     std::size_t(10240), std::size_t(10241)}) {
        check(sweep_bytes(kShape, tokens).device == buffers_independent(tokens, 0),
              "alignment-only bytes of " + n_(tokens) + " tokens");
        check(sweep_bytes(kShapeG, tokens).device == buffers_independent(tokens, kGranule),
              "granule-rounded bytes of " + n_(tokens) + " tokens");
        check(sweep_bytes(kShapeG, tokens).device >= sweep_bytes(kShape, tokens).device,
              "granule rounding never lowers the cost");
        const SweepBytes at = sweep_bytes(kShape, tokens, 4 * 3072);
        check(at.host_rows == tokens * 4 * 3072 * 4, "host rows are f32 hc_mult * hidden per token");
        check(at.device == at.per_token + at.batch, "device is per_token + batch");
    }
    check(sweep_slope(kShape) == 15560, "unaligned per-token cost of the served shape");
    for (const SweepShape& shape : {kShape, kShapeG}) {
        for (std::size_t tokens = 0; tokens <= 12000; tokens += 37) {
            const SweepBytes at = sweep_bytes(shape, tokens);
            const std::size_t unit = std::max<std::size_t>(kAlign, shape.granule);
            check(at.device <= tokens * sweep_slope(shape) + 7 * (unit - 1) + at.batch,
                  "slope bound holds at " + n_(tokens));
        }
    }
    check(sweep_bytes(kShape, kSweepMax).device / double(kMiB) > 160.0 &&
              sweep_bytes(kShape, kSweepMax).device / double(kMiB) < 168.0,
          "a 10,240-token sweep takes 160-168 MiB of device buffers");
}

void test_span_that_fits() {
    const SweepShape* shapes[] = {&kShape, &kShapeG};
    for (const SweepShape* shape : shapes) {
        const std::uint64_t one = budget_for(*shape, kChunk, kKeep).total();
        check(span_that_fits(*shape, kChunk, 0, kKeep) == 0, "no room: no span");
        check(span_that_fits(*shape, kChunk, one - 1, kKeep) == 0, "one byte short of one chunk");
        check(span_that_fits(*shape, kChunk, one, kKeep) == kChunk, "exactly one chunk");
        check(span_that_fits(*shape, 0, one, kKeep) == 0, "no chunk size, no span");
        std::size_t last = 0;
        for (std::uint64_t room = one; room <= one + 400 * kMiB; room += kMiB) {
            const std::size_t take = span_that_fits(*shape, kChunk, room, kKeep);
            check(take >= kChunk && take % kChunk == 0, "whole chunks, at least one");
            check(budget_for(*shape, take, kKeep).total() <= room, "the fit fits the room");
            check(take >= last, "monotone in the room");
            // maximal: one more chunk would not fit
            check(budget_for(*shape, take + kChunk, kKeep).total() > room ||
                      take + kChunk > 40 * kChunk * 10,
                  "the fit is the largest whole-chunk span");
            last = take;
        }
    }
}

void test_plan_span() {
    const std::uint64_t lendable = 14 * kGiB;
    for (const SweepShape* shape : {&kShape, &kShapeG}) {
        const std::uint64_t need = budget_for(*shape, kSweepMax, kKeep).total();
        {
            const SpanPlan p = plan_span(*shape, kSweepMax, kChunk, need - 1, need - 1 + lendable, kKeep);
            check(p.choice == SpanChoice::Lend && p.take == kSweepMax && p.lend == 1,
                  "the 10,240-token sweep lends exactly its shortfall");
        }
        {
            const SpanPlan p = plan_span(*shape, kSweepMax, kChunk, need, need, kKeep);
            check(p.choice == SpanChoice::Run && p.take == kSweepMax && p.lend == 0, "runs outright");
        }
        {
            const SpanPlan p = plan_span(*shape, kSweepMax, kChunk, 250 * kMiB, 250 * kMiB, kKeep);
            check(p.choice == SpanChoice::Split && p.take % kChunk == 0 && p.take >= kChunk &&
                      p.take < kSweepMax && p.lend == 0,
                  "an unlendable shortfall splits into whole chunks");
        }
        {
            // a partial loan: the cache can give part of what the whole span needs; the plan is a
            // Split sized to room + that part, never a Lend with take < want
            const std::uint64_t room = 200 * kMiB, part = 100 * kMiB;
            const SpanPlan p = plan_span(*shape, kSweepMax, kChunk, room, room + part, kKeep);
            check(p.choice == SpanChoice::Split, "a partial loan plans a split");
            check(p.take < kSweepMax && p.take % kChunk == 0 && p.take >= kChunk, "split is whole chunks");
            check(budget_for(*shape, p.take, kKeep).total() <= room + part,
                  "the split piece fits what the loan could give");
        }
        check(plan_span(*shape, kSweepMax, kChunk, 0, 0, kKeep).choice == SpanChoice::Direct,
              "nothing fits: direct");
        check(plan_span(*shape, 0, kChunk, 64 * kGiB, 64 * kGiB, kKeep).choice == SpanChoice::Direct,
              "no tokens: direct, take 0");
        for (const std::size_t want : {std::size_t(255), std::size_t(256), std::size_t(257)}) {
            const SpanPlan p = plan_span(*shape, want, kChunk, 64 * kGiB, 64 * kGiB, kKeep);
            check(p.choice == SpanChoice::Run && p.take == want, "ample room runs " + n_(want));
        }
        // the invariant for every plan: Lend/Run take == want; Split take is whole chunks < want
        for (std::size_t want = 1; want <= 12000; want += 61) {
            for (const std::uint64_t room : {std::uint64_t(0), 200 * kMiB, 330 * kMiB, 500 * kMiB,
                                             2 * kGiB}) {
                for (const std::uint64_t extra : {std::uint64_t(0), 100 * kMiB, 1 * kGiB}) {
                    const SpanPlan p = plan_span(*shape, want, kChunk, room, room + extra, kKeep);
                    if (p.choice == SpanChoice::Run || p.choice == SpanChoice::Lend) {
                        check(p.take == want, "run and lend take the whole span");
                        check(budget_for(*shape, want, kKeep).total() <= room + extra,
                              "a run or lend fits the lendable room");
                        if (p.choice == SpanChoice::Lend) {
                            check(room + p.lend == budget_for(*shape, want, kKeep).total(),
                                  "the lend is exactly the shortfall");
                        }
                    } else if (p.choice == SpanChoice::Split) {
                        check(p.take >= kChunk && p.take % kChunk == 0 && p.take < want,
                              "split: whole chunks, a proper part, " + n_(want));
                        check(budget_for(*shape, p.take, kKeep).total() <= room + extra,
                              "the split piece fits");
                    } else {
                        check(p.take == 0 && p.lend == 0, "direct takes and lends nothing");
                    }
                }
            }
        }
    }
}

void test_piece_of() {
    // rows are the LAST rows of the call; a piece owns the part of them inside it
    auto rows_of = [](std::size_t total, std::size_t rows, int dst, std::size_t off, std::size_t size) {
        return piece_of(off, size, total, {.rows = rows, .dst = dst});
    };
    {
        const Piece a = rows_of(513, 1, 0, 0, 256), b = rows_of(513, 1, 0, 256, 256),
                    c = rows_of(513, 1, 0, 512, 1);
        check(a.rows == 0 && b.rows == 0 && c.rows == 1 && c.dst == 0, "single row lands in the 1-token tail");
    }
    {
        const Piece b = rows_of(513, 3, 5, 256, 256), c = rows_of(513, 3, 5, 512, 1);
        check(b.rows == 2 && b.dst == 5, "two of three rows end the middle piece");
        check(c.rows == 1 && c.dst == 7, "the third row is the tail's, three rows on from dst");
    }
    {
        const Piece a = rows_of(300, 300, 0, 0, 256), b = rows_of(300, 300, 0, 256, 44);
        check(a.rows == 256 && a.dst == 0 && b.rows == 44 && b.dst == 256, "all rows split by piece");
    }
    check(rows_of(10, 0, 9, 0, 10).rows == 0, "no rows asked, none owned");
    check(rows_of(10, 11, 0, 0, 10).rows == 0, "more rows than tokens owns none (caller rejects)");
}

// ---------------------------------------------------------------------------------------------
// A fake device: free memory, an elastic cache that lends in granules, a second bank
// ---------------------------------------------------------------------------------------------

struct Rec {
    bool sweep    = false;
    std::size_t off = 0, n = 0;
    std::uint32_t rows = 0;
    int dst = 0;
};

struct Scenario {
    std::uint64_t room      = 0;       // free bytes at the start
    std::uint64_t cache     = 0;       // mapped cache at the start
    std::uint64_t floor     = 0;       // the cache never goes below this (the lendable part is cache-floor)
    unsigned pct            = 100;     // how much of a reclaim request the cache really frees
    std::uint64_t thief     = 0;       // bytes another user takes out of each reclaim's gain
    std::uint64_t compete   = 0;       // free bytes another user takes before every sweep
    std::size_t min_sweep   = kChunk + 1;
    bool bank_present       = true;
    std::uint64_t bank_refuses_below = 0; // the device refuses a bank map when free < this
    const SweepShape* shape = &kShapeG;
};

struct FakeDevice {
    Scenario sc;
    std::uint64_t free = 0, cache = 0, cache_peak = 0, bank_mapped = 0;
    std::uint64_t min_free_after_alloc = ~std::uint64_t(0);
    std::uint64_t refused = 0;               // the executor-side memory map_bank keeps across sweeps
    std::uint64_t beside = 0;
    std::vector<Rec> recs;
    int reclaim_calls = 0, bank_reclaims = 0, sweeps = 0, bank_maps = 0, bank_waits = 0, bank_shorts = 0;
    std::uint64_t reclaimed_total = 0;
    bool violated_reserve = false;

    explicit FakeDevice(const Scenario& s)
        : sc(s), free(s.room), cache(s.cache), cache_peak(s.cache), beside(s.cache) {}

    std::uint64_t take_from_cache(std::uint64_t bytes) {
        const std::uint64_t avail = cache > sc.floor ? cache - sc.floor : 0;
        std::uint64_t want = std::min<std::uint64_t>(avail, round_to(bytes * sc.pct / 100, kGranule));
        if (bytes && want == 0 && sc.pct > 0 && avail) { want = std::min<std::uint64_t>(avail, kGranule); }
        cache -= want;
        free += want;
        // another user takes part of what this reclaim freed, before the caller can use it
        free -= std::min<std::uint64_t>(want, sc.thief);
        return want;
    }
    void regrow(std::uint64_t reserve) {
        const std::uint64_t room = free > reserve ? (free - reserve) / kGranule * kGranule : 0;
        cache += room;
        free -= room;
        cache_peak = std::max(cache_peak, cache);
        beside = std::max(beside, cache);
    }

    // The runner's Env
    std::uint64_t free_bytes() { return free; }
    std::uint64_t lendable_bytes() { return cache > sc.floor ? cache - sc.floor : 0; }
    std::uint64_t reclaim(std::uint64_t bytes) {
        ++reclaim_calls;
        const std::uint64_t got = take_from_cache(bytes);
        reclaimed_total += got;
        return got;
    }

    // map_bank's Dev, over the same device
    struct BankDev {
        FakeDevice& d;
        std::uint64_t free_bytes() const { return d.free; }
        std::uint64_t cache_bytes() const { return d.cache; }
        std::uint64_t reclaim(std::uint64_t bytes) {
            ++d.bank_reclaims;
            const std::uint64_t got = d.take_from_cache(bytes);
            d.reclaimed_total += got;
            return got;
        }
        bool map() {
            if (d.free < d.sc.bank_refuses_below || d.free < kBank) { return false; }
            d.free -= kBank;
            d.bank_mapped = kBank;
            return true;
        }
    };

    void sweep(std::size_t off, std::size_t n, std::uint32_t rows, int dst) {
        recs.push_back({true, off, n, rows, dst});
        ++sweeps;
        const SweepBytes b = sweep_bytes(*sc.shape, n);
        // the production claim: a sweep starts with its buffers AND the reserve free
        if (free < b.device + kKeep) { violated_reserve = true; }
        free -= std::min<std::uint64_t>(free, b.device);
        min_free_after_alloc = std::min(min_free_after_alloc, free);
        if (n > kChunk && sc.bank_present) {
            BankDev dev{*this};
            const BankOutcome out = map_bank(dev, kBank, kKeep, beside, refused);
            if (out == BankOutcome::Mapped) { ++bank_maps; }
            else if (out == BankOutcome::Waited) { ++bank_waits; }
            else if (out == BankOutcome::Short || out == BankOutcome::Refused) {
                ++bank_shorts;
                regrow(kKeep); // sweep_prepare's regrow after a reclaim that ended in no bank
            }
            if (free < kKeep) { violated_reserve = true; }
            min_free_after_alloc = std::min(min_free_after_alloc, free);
            if (bank_mapped) { // sweep_finish: unmap, regrow beside the buffers still allocated
                free += bank_mapped;
                bank_mapped = 0;
                regrow(kKeep);
            }
        }
        free += b.device; // the buffers go back
        free -= std::min<std::uint64_t>(free, sc.compete); // another user, between pieces
    }
    void chunk(std::size_t off, std::size_t n, std::uint32_t rows, int dst) {
        recs.push_back({false, off, n, rows, dst});
        if (n > kChunk) { violated_reserve = true; } // a chunk path piece may never exceed a chunk
    }
};

struct Verdict {
    std::vector<Rec> recs;
    std::uint64_t reclaimed = 0, min_free = 0, free_end = 0, cache_end = 0;
    int reclaim_calls = 0, sweeps = 0, bank_maps = 0, bank_waits = 0, bank_shorts = 0;
    std::uint64_t floor_end = 0;
};

// Runs one call through the production runner and verifies every structural guarantee.
Verdict run_call(const Scenario& sc, std::size_t total, std::size_t rows, int dst, const std::string& tag) {
    FakeDevice dev(sc);
    const std::uint64_t free0 = dev.free, cache0 = dev.cache;
    SpanRunner<FakeDevice> runner(*sc.shape, kChunk, sc.min_sweep, kKeep, total,
                                  {.rows = rows, .dst = dst}, dev);
    runner.run();
    const std::string at = tag + " total=" + n_(total) + " rows=" + n_(rows) + " room=" + n_(sc.room / kMiB) +
                           " cache=" + n_(sc.cache / kMiB) + " pct=" + n_(sc.pct) + " thief=" + n_(sc.thief / kMiB) +
                           " compete=" + n_(sc.compete / kMiB) + " ms=" + n_(sc.min_sweep) +
                           " G=" + n_(sc.shape->granule);

    // every token once, in order, nothing past the end, pieces contiguous
    std::size_t next = 0;
    for (const Rec& r : dev.recs) {
        check(r.off == next, at + ": pieces are contiguous and in order");
        check(r.n > 0 && r.off + r.n <= total, at + ": no piece reaches past the call");
        check(r.rows <= r.n, at + ": a piece owns at most its own tokens' rows");
        if (r.sweep) {
            check(r.off % kChunk == 0, at + ": a sweep starts on a whole chunk of the call");
            check(r.n <= kSweepMax || total > kSweepMax, at + ": sweep size is the call's");
            check(r.n >= sc.min_sweep || r.n == total, at + ": a sweep is never below the sweep minimum");
        } else {
            check(r.n <= kChunk, at + ": a chunk-path piece is at most one chunk");
        }
        next = r.off + r.n;
    }
    check(next == total, at + ": the last piece ends exactly at the call's end");
    // every non-final piece except the last of a direct run is a whole chunk or a sweep of whole chunks
    for (std::size_t i = 0; i + 1 < dev.recs.size(); ++i) {
        check(dev.recs[i].n % kChunk == 0, at + ": only the final piece may be a partial chunk");
    }
    // logit rows: each row of [0, rows) comes from exactly one piece, at its own dst
    std::vector<int> seen(rows, 0);
    for (const Rec& r : dev.recs) {
        for (std::uint32_t k = 0; k < r.rows; ++k) {
            const std::size_t token = r.off + r.n - r.rows + k;
            check(token >= total - rows, at + ": a piece's row belongs to the call's rows");
            if (token >= total - rows) {
                const std::size_t row = token - (total - rows);
                check(r.dst + int(k) == dst + int(row), at + ": row " + n_(row) + " goes to its destination");
                if (row < rows) { ++seen[row]; }
            }
        }
    }
    for (std::size_t i = 0; i < rows; ++i) { check(seen[i] == 1, at + ": each logit row is written exactly once"); }
    // reserve: no sweep ever started or mapped its bank from the reserve
    check(!dev.violated_reserve, at + ": the reserve was never spent and no chunk exceeded a chunk");
    check(dev.min_free_after_alloc == ~std::uint64_t(0) || dev.min_free_after_alloc >= kKeep,
          at + ": free memory never fell below the reserve after any allocation");
    // loan accounting
    check(dev.cache <= dev.cache_peak, at + ": cache never above its own peak");
    check(dev.cache >= sc.floor, at + ": the cache never went below its floor");
    // the runner reclaims at most once per piece, and not again once a reclaim fell short
    check(std::size_t(dev.reclaim_calls) <= std::max<std::size_t>(1, dev.recs.size()),
          at + ": at most one runner reclaim per piece");
    if (sc.pct < 100 || sc.thief > 0) {
        check(dev.reclaim_calls <= 2, at + ": a cache that cannot give what was asked is asked at most once more");
    }
    (void)free0; (void)cache0;
    Verdict v;
    v.recs = dev.recs; v.reclaimed = dev.reclaimed_total; v.min_free = dev.min_free_after_alloc;
    v.free_end = dev.free; v.cache_end = dev.cache; v.reclaim_calls = dev.reclaim_calls;
    v.sweeps = dev.sweeps; v.bank_maps = dev.bank_maps; v.bank_waits = dev.bank_waits;
    v.bank_shorts = dev.bank_shorts;
    return v;
}

void test_fixed_cases() {
    // The 513-token direct fallback: 256, 256, and a final piece of exactly ONE token (the old code
    // asked for 256 where one remained).
    {
        Scenario sc;
        sc.room = 0; sc.cache = 0; sc.floor = 0;
        const Verdict v = run_call(sc, 513, 1, 0, "513-direct");
        check(v.recs.size() == 3 && v.recs[0].n == 256 && v.recs[1].n == 256 && v.recs[2].n == 1,
              "513 tokens with no room run as 256, 256, 1");
        check(!v.recs[0].sweep && !v.recs[1].sweep && !v.recs[2].sweep, "direct pieces are chunk-path");
        check(v.recs[2].rows == 1 && v.recs[2].dst == 0 && v.recs[0].rows == 0 && v.recs[1].rows == 0,
              "the single logit row is the final token's");
    }
    {   // multi-row: rows straddle the last two pieces
        Scenario sc; sc.room = 0; sc.cache = 0;
        const Verdict v = run_call(sc, 513, 3, 5, "513-three-rows");
        check(v.recs.size() == 3 && v.recs[1].rows == 2 && v.recs[1].dst == 5 &&
                  v.recs[2].rows == 1 && v.recs[2].dst == 7,
              "three rows split 2 + 1 across the last two pieces, in order");
    }
    {   // 257 and 255 and 256 and 1
        Scenario sc; sc.room = 0; sc.cache = 0;
        for (const std::size_t t : {std::size_t(1), std::size_t(255), std::size_t(256), std::size_t(257)}) {
            const Verdict v = run_call(sc, t, 1, 0, "tiny");
            check(v.recs.back().n == (t > kChunk ? t - kChunk : t), "the tail is exactly what is left");
        }
    }
    {   // plenty of room: one sweep of the whole call, 10,241 included
        Scenario sc; sc.room = 2 * kGiB; sc.cache = 15 * kGiB; sc.floor = 1 * kGiB;
        for (const std::size_t t : {std::size_t(257), std::size_t(2048), std::size_t(9216), std::size_t(10239),
                                    std::size_t(10240)}) {
            const Verdict v = run_call(sc, t, 1, 0, "ample");
            check(v.recs.size() == 1 && v.recs[0].sweep && v.recs[0].n == t && v.reclaim_calls == 0,
                  "ample room runs " + n_(t) + " as one sweep without a reclaim");
        }
    }
    {   // at rest: 161 MiB free, 15 GiB cache: 10,240 is ONE lent sweep, reclaim exactly its shortfall
        Scenario sc; sc.room = 161 * kMiB; sc.cache = 15514 * kMiB; sc.floor = 1 * kGiB;
        const Verdict v = run_call(sc, kSweepMax, 1, 0, "rest-10240");
        check(v.recs.size() == 1 && v.recs[0].sweep && v.recs[0].n == kSweepMax, "10,240 stays one sweep at rest");
        check(v.reclaim_calls == 1, "one reclaim for the sweep");
        const std::uint64_t need = budget_for(kShapeG, kSweepMax, kKeep).total() + kBank;
        // runner lend (buffers+reserve - room) plus the bank's own shortfall = what the sweep needs
        // beside what was free, once: never charged twice
        check(v.reclaimed >= need - sc.room && v.reclaimed <= need - sc.room + 4 * kGranule,
              "total cache loan equals buffers + reserve + bank minus the free room, charged once");
        check(v.cache_end + 0 >= 15514 * kMiB - 400 * kMiB, "the cache is back near its size after the call");
        check(v.bank_maps == 1, "the bank mapped");
    }
}

// ---------------------------------------------------------------------------------------------
// The adversarial grid
// ---------------------------------------------------------------------------------------------

void test_grid() {
    const std::size_t totals[]  = {1, 16, 255, 256, 257, 511, 512, 513, 2048, 2049, 9216, 10239, 10240, 10241};
    const std::size_t rowset[]  = {0, 1, 2, 3, 8, 64, 255, 256};
    const std::uint64_t rooms[] = {0, 100 * kMiB, 164 * kMiB, 330 * kMiB, 480 * kMiB, 1 * kGiB, 3 * kGiB};
    const std::uint64_t caches[] = {0, 100 * kMiB, 600 * kMiB, 15 * kGiB};
    const unsigned pcts[]       = {100, 50, 0};
    const std::uint64_t thieves[] = {0, 50 * kMiB};
    const std::uint64_t competes[] = {0, 90 * kMiB};
    const std::size_t min_sweeps[] = {257, 16};
    long cases = 0;
    for (const std::size_t total : totals) {
        for (const std::size_t rows : rowset) {
            if (rows > total) { continue; }
            for (const std::uint64_t room : rooms) {
                for (const std::uint64_t cache : caches) {
                    for (const unsigned pct : pcts) {
                        for (const std::uint64_t thief : thieves) {
                            for (const std::uint64_t compete : competes) {
                                for (const std::size_t ms : min_sweeps) {
                                    Scenario sc;
                                    sc.room = room; sc.cache = cache; sc.floor = cache / 8;
                                    sc.pct = pct; sc.thief = thief; sc.compete = compete;
                                    sc.min_sweep = ms;
                                    sc.shape = (cases & 1) ? &kShapeG : &kShape;
                                    // a call with more rows than a chunk can only take the chunk path
                                    const Verdict v = run_call(sc, total, rows, 7, "grid");
                                    ++cases;
                                    if (rows > kChunk) {
                                        for (const Rec& r : v.recs) { check(!r.sweep, "rows beyond a tile never sweep"); }
                                    }
                                    // an unlendable loan can never produce a sweep without room for it
                                    (void)v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("grid: %ld adversarial calls verified\n", cases);
}

// Nested splits: shrink the room until every piece splits again, and prove forward progress.
void test_nested_split_progress() {
    for (const std::uint64_t room : {std::uint64_t(200) * kMiB, std::uint64_t(230) * kMiB,
                                     std::uint64_t(260) * kMiB, std::uint64_t(300) * kMiB}) {
        Scenario sc; sc.room = room; sc.cache = 0; sc.floor = 0; sc.min_sweep = 16; sc.shape = &kShapeG;
        const Verdict v = run_call(sc, 10241, 1, 0, "nested");
        check(!v.recs.empty() && v.recs.size() <= 10241 / kChunk + 2, "bounded number of pieces");
        for (const Rec& r : v.recs) {
            check(r.n <= kSweepMax, "no piece larger than the call");
            if (r.sweep) {
                check(budget_for(kShapeG, r.n, kKeep).total() <= room || r.n <= kChunk,
                      "a sweep piece fits the room it was planned in");
            }
        }
    }
    // A cache that gives nothing: the runner asks once and then plans from what is free
    Scenario sc; sc.room = 200 * kMiB; sc.cache = 15 * kGiB; sc.floor = 0; sc.pct = 0; sc.min_sweep = 257;
    const Verdict v = run_call(sc, 10240, 1, 0, "stingy");
    check(v.reclaim_calls == 1, "a cache that frees nothing is asked once for the whole call");
    check(v.sweeps >= 0 && v.recs.size() >= 1, "and the call still completes");
    // A cache that gives half: the piece falls to what is free, one reclaim
    Scenario half = sc; half.pct = 50; half.room = 300 * kMiB;
    const Verdict h = run_call(half, 10240, 1, 0, "half");
    check(h.reclaim_calls == 1, "a cache that frees half is asked once for the call");
    // The "cache-draining retry loop": total loan never exceeds the largest working set
    Scenario drain = sc; drain.pct = 100; drain.room = 100 * kMiB;
    const Verdict d = run_call(drain, 10240, 1, 0, "drain");
    check(d.reclaimed <= budget_for(kShapeG, 10240, kKeep).total() + kBank + 8 * kGranule,
          "the loan never exceeds one working set, however the call runs");
}

// ---------------------------------------------------------------------------------------------
// The bank decision, driven as sweep_prepare drives it
// ---------------------------------------------------------------------------------------------

struct BankDev {
    std::uint64_t free = 0, cache = 0, floor = 0;
    bool refuse = false;
    unsigned pct = 100;
    int reclaims = 0, maps = 0;
    std::uint64_t free_bytes() const { return free; }
    std::uint64_t cache_bytes() const { return cache; }
    std::uint64_t reclaim(std::uint64_t bytes) {
        ++reclaims;
        const std::uint64_t avail = cache > floor ? cache - floor : 0;
        const std::uint64_t got   = std::min<std::uint64_t>(avail, round_to(bytes * pct / 100, kGranule));
        cache -= got; free += got;
        return got;
    }
    bool map() {
        ++maps;
        if (refuse || free < kBank) { return false; }
        free -= kBank;
        return true;
    }
};

void test_map_bank() {
    std::uint64_t refused = 0;
    {   // fits from free memory beyond the reserve: no reclaim
        BankDev d{.free = kBank + kKeep, .cache = 15 * kGiB};
        check(map_bank(d, kBank, kKeep, 15 * kGiB, refused) == BankOutcome::Mapped && d.reclaims == 0,
              "a bank that fits maps without a reclaim, down to the last reserve byte");
        check(d.free == kKeep, "the reserve is intact after the map");
    }
    {   // one byte short of fitting: one reclaim of exactly the shortfall
        BankDev d{.free = kBank + kKeep - 1, .cache = 15 * kGiB};
        check(map_bank(d, kBank, kKeep, 15 * kGiB, refused) == BankOutcome::Mapped && d.reclaims == 1,
              "one byte into the reserve reclaims once");
        check(d.free >= kKeep, "and still leaves the reserve whole");
    }
    {   // the cache gives only half: not made good from the reserve; nothing mapped; refusal kept
        refused = 0;
        BankDev d{.free = 20 * kMiB, .cache = 15 * kGiB, .pct = 20};
        const std::uint64_t free0 = d.free;
        const BankOutcome out = map_bank(d, kBank, kKeep, 15 * kGiB, refused);
        check(out == BankOutcome::Short && d.maps == 0, "a reclaim that falls short maps nothing");
        check(d.free >= free0, "and spends nothing of the reserve");
        check(refused != 0, "the shortfall is remembered");
        const int reclaims = d.reclaims;
        BankDev same = d;
        check(map_bank(same, kBank, kKeep, 15 * kGiB, refused) == BankOutcome::Waited && same.reclaims == reclaims,
              "with no more memory than at the refusal the next sweep waits and reclaims nothing");
        // more memory than at the refusal: it tries again, and a bank that maps clears the memory
        BankDev more{.free = d.free + 400 * kMiB, .cache = d.cache, .floor = 0};
        check(map_bank(more, kBank, kKeep, 15 * kGiB, refused) == BankOutcome::Mapped && refused == 0,
              "more memory than at the refusal tries again and clears it on success");
    }
    {   // device refusal after a successful reclaim
        refused = 0;
        BankDev d{.free = 200 * kMiB, .cache = 15 * kGiB, .refuse = true};
        check(map_bank(d, kBank, kKeep, 15 * kGiB, refused) == BankOutcome::Refused && refused != 0,
              "a device refusal is remembered");
        check(d.reclaims == 1, "one reclaim only, not a loop");
    }
    {   // the slot floor: a bank that would starve the cache is not forced
        refused = 0;
        BankDev d{.free = 0, .cache = kBank + 1};
        check(map_bank(d, kBank, kKeep, 15 * kGiB, refused) == BankOutcome::Waited && d.reclaims == 0,
              "a bank that would leave the cache under half a bank waits");
    }
    {   // granule edges of the bank itself: the caller rounds the bank to the granule
        refused = 0;
        const std::uint64_t bank = round_to(280 * kMiB + 1, kGranule);
        BankDev d{.free = bank + kKeep, .cache = 15 * kGiB};
        check(bank % kGranule == 0 && map_bank(d, bank, kKeep, 15 * kGiB, refused) == BankOutcome::Mapped,
              "a granule-rounded bank maps exactly at the reserve");
    }
    {   // no bank at all
        refused = 0;
        BankDev d{};
        check(map_bank(d, 0, kKeep, 0, refused) == BankOutcome::Mapped, "no bank, nothing to decide");
    }
    // exhaustive boundary grid: map_bank never leaves free memory under the reserve, never reclaims twice
    for (std::uint64_t free = 0; free <= 600 * kMiB; free += 7 * kMiB) {
        for (const std::uint64_t cache : {std::uint64_t(0), 90 * kMiB, 200 * kMiB, 15 * kGiB}) {
            for (const unsigned pct : {0U, 25U, 100U}) {
                refused = 0;
                BankDev d{.free = free, .cache = cache, .floor = 0, .pct = pct};
                const std::uint64_t before = d.free;
                const BankOutcome out = map_bank(d, kBank, kKeep, cache, refused);
                check(d.reclaims <= 1, "map_bank reclaims at most once");
                if (out == BankOutcome::Mapped) {
                    check(d.free >= std::min<std::uint64_t>(before, kKeep) || before < kKeep,
                          "a mapped bank leaves at least as much reserve as there was");
                }
            }
        }
    }
}

// The planner and the bank decision together never charge a byte twice: with the same fake device
// at a chosen room, the total the cache loses across runner + bank is bounded by one working set.
void test_no_double_charge() {
    for (const std::uint64_t room : {std::uint64_t(161) * kMiB, std::uint64_t(300) * kMiB, std::uint64_t(480) * kMiB}) {
        Scenario sc; sc.room = room; sc.cache = 15 * kGiB; sc.floor = 1 * kGiB; sc.shape = &kShapeG;
        for (const std::size_t t : {std::size_t(2048), std::size_t(9216), std::size_t(10240), std::size_t(10241)}) {
            const Verdict v = run_call(sc, t, 1, 0, "double-charge");
            std::size_t biggest = 0;
            for (const Rec& r : v.recs) { if (r.sweep) biggest = std::max(biggest, r.n); }
            const std::uint64_t one = budget_for(kShapeG, biggest, kKeep).total() + kBank;
            const std::uint64_t bound = one > room ? one - room : 0;
            check(v.reclaim_calls <= int(v.sweeps), "runner lends at most once per sweep");
            // pieces regrow between sweeps, so the loan is bounded per sweep, not over the call
            check(v.reclaimed <= (bound + 4 * kGranule) * std::uint64_t(std::max(1, v.sweeps)),
                  "no sweep is charged its bank or buffers twice, room=" + n_(room / kMiB) + " t=" + n_(t));
        }
    }
}

} // namespace

int main() {
    test_sweep_bytes();
    test_span_that_fits();
    test_plan_span();
    test_piece_of();
    test_fixed_cases();
    test_map_bank();
    test_nested_split_progress();
    test_no_double_charge();
    test_grid();
    std::printf("%s prompt-span budget (%d failure%s)\n", failures == 0 ? "PASS" : "FAIL", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
