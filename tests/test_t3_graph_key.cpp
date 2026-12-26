// Host-side regression for the actual ExecutorGraphKey type used by Hy4 decode/verify capture.
// This tests key composition and cache lookup order without requiring a GPU. Device capture,
// replay, OOM fallback and numerical parity remain integration tests.
#include "models/hy4_flash/executor_phase.h"

#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

using ninfer::models::hy4_flash::ExecutorGraphKey;
using ninfer::models::hy4_flash::ExecutorPhase;
using ninfer::models::hy4_flash::make_executor_graph_key;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void run_order(bool speculative_first) {
    constexpr int kWidth = 4;
    const auto decode = make_executor_graph_key(kWidth, ExecutorPhase::Decode);
    const auto speculative = make_executor_graph_key(kWidth, ExecutorPhase::Speculative);
    require(decode != speculative, "same-width phases share a graph key");
    require(decode == make_executor_graph_key(kWidth, ExecutorPhase::Decode),
            "identical decode keys do not compare equal");
    require(speculative != make_executor_graph_key(kWidth + 1, ExecutorPhase::Speculative),
            "different widths share a graph key");

    // The integer is the captured phase/ID-copy behavior, not a numerical result. Looking up the
    // other phase must never return it, in either capture order.
    std::map<ExecutorGraphKey, int> graphs;
    std::map<ExecutorGraphKey, bool> oom;
    const auto capture = [&](const ExecutorGraphKey& key, int marker) {
        graphs[key] = marker;
    };
    if (speculative_first) {
        capture(speculative, 2);
        capture(decode, 1);
    } else {
        capture(decode, 1);
        capture(speculative, 2);
    }
    require(graphs.size() == 2 && graphs.at(decode) == 1 && graphs.at(speculative) == 2,
            "same-width graph reuse crossed phases");
    require(!oom.count(decode) && !oom.count(speculative), "unexpected OOM marker");
    oom[speculative] = true;
    graphs.erase(speculative);
    require(graphs.at(decode) == 1 && oom.at(speculative) && !oom.count(decode),
            "verify OOM erase/fallback damaged the decode graph");
    oom[decode] = true;
    require(oom.at(speculative) && oom.at(decode),
            "phase-specific OOM markers are not independent");
    oom.erase(decode);
    capture(speculative, 2);
    require(graphs.at(decode) == 1 && graphs.at(speculative) == 2,
            "phase-specific recapture did not preserve both graphs");
}

} // namespace

int main() {
    try {
        run_order(false);
        run_order(true);
        std::cout << "PASS t3 graph key phase specialization (both capture orders)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
