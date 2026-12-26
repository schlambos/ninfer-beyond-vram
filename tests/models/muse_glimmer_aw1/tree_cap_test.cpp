// AW1 Glimmer M3 gate: the adaptive draft-tree node budget (runtime/contract/tree_cap.h), adapted
// from Basalt PR #4889. Bounds, scoring, the block rule, the deadband, the step and the
// rebaseline are exercised; the controller must never leave its range and must hold a cap that is
// already the best of the block it measured.
// Usage: ninfer_aw1_tree_cap_test
#include "runtime/contract/tree_cap.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace ninfer::runtime;

namespace {
int failures = 0, checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

// A synthetic round cost: the wall time of a round at `cap`, and its accepted drafts.
TreeCapObservation round(int cap, double cost_ms, int accepted) {
    TreeCapObservation o;
    o.cap            = cap;
    o.offered        = cap;
    o.accepted_draft = accepted;
    o.wall_ms        = cost_ms;
    return o;
}
} // namespace

int main() {
    check(tree_cap_valid_requested(kTreeCapAuto), "auto is a valid request");
    check(tree_cap_valid_requested(kTreeCapMin) && tree_cap_valid_requested(kTreeCapMax),
          "the range's ends are valid requests");
    check(!tree_cap_valid_requested(kTreeCapMin - 1) && !tree_cap_valid_requested(kTreeCapMax + 1),
          "outside the range is refused");
    check(tree_cap_resolve(kTreeCapAuto) == kTreeCapStart, "auto starts at the measured optimum");
    check(tree_cap_clamp(0) == kTreeCapMin && tree_cap_clamp(99) == kTreeCapMax, "clamp");

    // Scoring.
    check(tree_cap_tokens_advanced(round(5, 10.0, 2)) == 3, "advanced is the accepted drafts plus one");
    check(tree_cap_tokens_advanced(round(5, 10.0, 9)) == -1, "more accepted than offered is refused");
    check(tree_cap_tokens_advanced(round(5, -1.0, 2)) == -1, "a negative wall time is refused");
    check(std::abs(tree_cap_rate(round(5, 100.0, 2)) - 30.0) < 1e-9, "rate is tokens per second");
    check(std::abs(tree_cap_acceptance(round(5, 100.0, 2)) - 0.4) < 1e-9, "acceptance");

    // A controller that sees a strictly better cap moves toward it, and never leaves the range.
    // cap 5: 250 ms for 3 tokens (12.0 tok/s); cap 3: 150 ms for 2 tokens (13.3 tok/s); every
    // other cap is worse than both.
    {
        TreeCapController c;
        int best_seen = kTreeCapStart;
        for (int block = 0; block < 60; ++block) {
            const int cap = c.current_cap();
            for (int w = 0; w < TreeCapController::kWindowSamples; ++w) {
                if (cap == 5) { c.observe(round(cap, 250.0, 2)); }
                else if (cap == 3) { c.observe(round(cap, 150.0, 1)); }
                else { c.observe(round(cap, 400.0, 1)); }
            }
            check(c.current_cap() >= kTreeCapMin && c.current_cap() <= kTreeCapMax,
                  "the cap stays inside the range");
            if (c.current_cap() == 3) { best_seen = 3; }
        }
        check(best_seen == 3, "a strictly better cap is reached");
    }
    // The donor's rule is a hill-climb with a 3% deadband, not a converged optimiser: on a smooth
    // cost surface it oscillates one step either side of the optimum instead of settling on it.
    // That is the property to assert, and to report.
    {
        TreeCapController c;
        int lo = 99, hi = 0;
        for (int block = 0; block < 60; ++block) {
            const int cap = c.current_cap();
            for (int w = 0; w < TreeCapController::kWindowSamples; ++w) {
                const double cost = 200.0 + 12.0 * std::abs(cap - kTreeCapStart);
                c.observe(round(cap, cost, 1));
            }
            // The first blocks explore (the initial step is 2, so it reaches 3 once); the
            // steady state is what the deadband rule governs.
            if (block >= 4) {
                lo = std::min(lo, c.current_cap());
                hi = std::max(hi, c.current_cap());
            }
        }
        check(lo >= kTreeCapStart - 1 && hi <= kTreeCapStart + 1,
              "a smooth optimum is held within one step, not converged on");
    }
    // An observation at another cap, or an unscoreable one, changes nothing.
    {
        TreeCapController c;
        const int before = c.current_cap();
        check(c.observe(round(before + 1, 100.0, 1)) == before, "another cap's observation is ignored");
        check(c.observe(round(before, -1.0, 1)) == before, "an unscoreable observation is ignored");
        check(c.current_cap() == before, "the cap did not move");
    }
    // A sharp acceptance shift rebaselines without moving the cap.
    {
        TreeCapController c;
        for (int w = 0; w < TreeCapController::kWindowSamples; ++w) { c.observe(round(5, 250.0, 2)); }
        const int after_first = c.current_cap();
        for (int w = 0; w < TreeCapController::kWindowSamples; ++w) { c.observe(round(5, 250.0, 5)); }
        check(c.current_cap() == after_first, "an acceptance shift rebaselines, it does not move the cap");
    }
    std::printf("tree cap: %d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
