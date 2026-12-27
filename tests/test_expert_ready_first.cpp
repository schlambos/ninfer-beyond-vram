// Offline T2 readiness/scheduler and exact-sum tests.  No CUDA or model file is
// needed; the GPU parity counterpart is test_ready_first.cu.
#include "core/expert_ready_first.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer::hy41_t2;
namespace {

#define CHECK_TRUE(x)                                                                            \
    do {                                                                                         \
        if (!(x)) {                                                                              \
            std::cerr << "FAIL " << __FILE__ << ':' << __LINE__ << ": " #x "\n";             \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (false)

std::uint32_t rng_state = 0x12345678U;
std::uint32_t rng() {
    rng_state = rng_state * 1664525U + 1013904223U;
    return rng_state;
}
float random_float() {
    // Moderate values keep the test below the fixed-point clamp while still
    // exercising signs, zeroes, subnormals and rounding.
    const int exponent = int(rng() % 17U) - 8;
    const float mantissa = (int(rng() % 2000001U) - 1000000) / 1000000.0F;
    return std::ldexp(mantissa, exponent);
}

Route route(std::uint64_t generation, std::uint32_t ordinal, std::int32_t expert,
            std::uint32_t row = 0, std::uint32_t layer = 3) {
    return Route{generation, layer, ordinal, row, expert};
}

CallRoutes basic_call(std::uint64_t generation = 7, std::uint32_t experts = 8) {
    CallRoutes call;
    call.generation = generation;
    call.layer = 3;
    call.experts = experts;
    for (std::uint32_t e = 0; e < experts; ++e) { call.file.push_back(std::int32_t(e)); }
    return call;
}

Completion completion(const CallRoutes& call, std::int32_t expert,
                      Projection projection = Projection::Full, std::uint64_t fence = 0,
                      std::uint64_t lease = 0) {
    static const int storage[64] = {};
    return Completion{call.generation,
                      call.layer,
                      expert,
                      projection,
                      CompletionKind::Weights,
                      &storage[std::size_t(expert + 32)],
                      4096,
                      fence,
                      lease};
}

void acknowledge_all(ReadyFirstScheduler& scheduler, std::vector<Work>& seen) {
    for (;;) {
        Work work;
        const auto result = scheduler.next(work);
        if (result == NextResult::Empty) { break; }
        CHECK_TRUE(result == NextResult::Ready);
        seen.push_back(work);
        CHECK_TRUE(scheduler.acknowledge(work.wave));
    }
}

void test_invalid_call_rollback() {
    auto bad = basic_call(80, 2);
    bad.routes.push_back(route(bad.generation, 0, 9));
    ReadyFirstScheduler scheduler;
    bool threw = false;
    try { scheduler.begin_call(bad); } catch (const std::invalid_argument&) { threw = true; }
    CHECK_TRUE(threw && scheduler.failed());
    SyntheticCompletionAdapter adapter(scheduler);
    CHECK_TRUE(adapter.weights(completion(bad, 0)) == PublishResult::Stale);
    auto good = basic_call(81, 1);
    good.routes.push_back(route(good.generation, 0, 0));
    scheduler.begin_call(good);
    CHECK_TRUE(!scheduler.failed());
    CHECK_TRUE(adapter.weights(completion(good, 0)) == PublishResult::Accepted);
    Work work;
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(scheduler.acknowledge(work.wave));
    CHECK_TRUE(scheduler.drained());
}

void test_route_adapter() {
    const std::int32_t ids[] = {0, 1, 2, 2, -1};
    const std::int32_t cached[] = {1, 0};
    const std::int32_t missing[] = {3, 1, 2, 3};
    const auto call = make_call_routes(88, 3, 4, 2, ids, 5, cached, missing,
                                       [](std::uint32_t, std::int32_t e) {
                                           return e == 1 ? Source::Ram
                                                : e == 2 ? Source::Prefetched
                                                         : Source::File;
                                       });
    CHECK_TRUE(call.resident == std::vector<std::int32_t>({0}));
    CHECK_TRUE(call.ram == std::vector<std::int32_t>({1}));
    CHECK_TRUE(call.prefetched == std::vector<std::int32_t>({2}));
    CHECK_TRUE(call.file == std::vector<std::int32_t>({3}));
    CHECK_TRUE(call.routes.size() == 5 && call.routes[4].expert == -1);
    CHECK_TRUE(call.routes[4].ordinal == 4 && call.routes[4].row == 2);
    ReadyFirstScheduler scheduler;
    scheduler.begin_call(call);
    Work work;
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(work.experts == std::vector<std::int32_t>({0, 1, 2}));
    CHECK_TRUE(work.routes.size() == 4);
    CHECK_TRUE(scheduler.acknowledge(work.wave));
    CHECK_TRUE(scheduler.next(work) == NextResult::Empty);
    CHECK_TRUE(scheduler.drained()); // expert 3 is unrouted and cannot block drain
}

void test_zero_one_and_all_misses() {
    for (std::uint32_t width = 1; width <= 8; ++width) {
        auto call = basic_call(10 + width, 16);
        call.file.clear();
        call.resident = {0, 1, 2, 3};
        for (std::uint32_t p = 0; p < width * 2; ++p) {
            const std::int32_t e = p % 5 == 4 ? -1 : std::int32_t(p % 4);
            call.routes.push_back(route(call.generation, p, e, p / 2));
        }
        ReadyFirstScheduler scheduler;
        scheduler.begin_call(call);
        std::vector<Work> seen;
        acknowledge_all(scheduler, seen);
        CHECK_TRUE(seen.size() == 1);
        CHECK_TRUE(seen[0].routes.size() == width * 2 - (2 * width) / 5);
        CHECK_TRUE(scheduler.drained());
        CHECK_TRUE(scheduler.stats().invalid_routes == (2 * width) / 5);
    }

    // One file miss, with all other work resident: the miss is not dispatched
    // before its completion, and the resident contribution is not repeated.
    auto call = basic_call(30, 4);
    call.file = {3};
    call.resident = {0, 1, 2};
    for (std::uint32_t p = 0; p < 4; ++p) {
        call.routes.push_back(route(call.generation, p, std::int32_t(p)));
    }
    ReadyFirstScheduler scheduler;
    scheduler.begin_call(call);
    Work work;
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(work.experts == std::vector<std::int32_t>({0, 1, 2}));
    CHECK_TRUE(scheduler.acknowledge(work.wave));
    CHECK_TRUE(scheduler.next(work) == NextResult::Empty);
    SyntheticCompletionAdapter adapter(scheduler);
    CHECK_TRUE(adapter.weights(completion(call, 3)) == PublishResult::Accepted);
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(work.experts == std::vector<std::int32_t>({3}));
    CHECK_TRUE(scheduler.acknowledge(work.wave));
    CHECK_TRUE(scheduler.drained());

    // All misses already landed are coalesced into one bounded wave when the
    // bound permits it; there are no empty work items.
    call = basic_call(31, 4);
    for (std::uint32_t p = 0; p < 4; ++p) {
        call.routes.push_back(route(call.generation, p, std::int32_t(p)));
    }
    ReadyFirstScheduler all(ReadyFirstScheduler::Options{.max_experts_per_wave = 0,
                                                         .max_in_flight = 4});
    all.begin_call(call);
    SyntheticCompletionAdapter adapter_all(all);
    for (std::int32_t e = 3; e >= 0; --e) {
        CHECK_TRUE(adapter_all.weights(completion(call, e)) == PublishResult::Accepted);
    }
    std::vector<Work> seen;
    acknowledge_all(all, seen);
    CHECK_TRUE(seen.size() == 1 && seen[0].experts.size() == 4);
    CHECK_TRUE(all.drained());
}

void test_out_of_order_and_exactly_once() {
    auto call = basic_call(40, 8);
    call.resident = {0};
    call.prefetched = {1};
    call.ram = {2, 3};
    call.file = {4, 5, 6, 7};
    // Duplicate experts across rows and a negative padded route.
    const std::int32_t ids[] = {0, 1, 2, 2, 3, 4, 5, 6, 7, 4, -1, 7};
    for (std::uint32_t p = 0; p < std::size(ids); ++p) {
        call.routes.push_back(route(call.generation, p, ids[p], p / 3));
    }
    ReadyFirstScheduler scheduler(ReadyFirstScheduler::Options{.max_experts_per_wave = 2,
                                                               .max_in_flight = 16});
    scheduler.begin_call(call);
    std::vector<Work> seen;
    Work work;
    // Resident/prefetched/RAM work is eligible without any file read.
    while (scheduler.next(work) == NextResult::Ready) {
        seen.push_back(work);
        CHECK_TRUE(scheduler.acknowledge(work.wave));
    }
    std::size_t early_routes = 0;
    for (const auto& w : seen) { early_routes += w.routes.size(); }
    CHECK_TRUE(early_routes == 5); // 0,1,2,2,3; no file route leaked into an early wave

    SyntheticCompletionAdapter adapter(scheduler);
    // Slowest-first submission order must not block later landings.
    CHECK_TRUE(adapter.weights(completion(call, 7)) == PublishResult::Accepted);
    CHECK_TRUE(adapter.weights(completion(call, 5)) == PublishResult::Accepted);
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(std::find(work.experts.begin(), work.experts.end(), 6) == work.experts.end());
    CHECK_TRUE(scheduler.acknowledge(work.wave));
    seen.push_back(work);
    CHECK_TRUE(adapter.weights(completion(call, 4)) == PublishResult::Accepted);
    CHECK_TRUE(adapter.weights(completion(call, 6)) == PublishResult::Accepted);
    acknowledge_all(scheduler, seen);

    std::vector<std::uint32_t> ordinals;
    for (const auto& w : seen) {
        for (const auto& r : w.routes) { ordinals.push_back(r.ordinal); }
    }
    std::sort(ordinals.begin(), ordinals.end());
    std::vector<std::uint32_t> expected;
    for (std::uint32_t p = 0; p < std::size(ids); ++p) {
        if (ids[p] >= 0) { expected.push_back(p); }
    }
    CHECK_TRUE(ordinals == expected); // every logical route exactly once
    CHECK_TRUE(scheduler.drained());

    // Duplicate completion is idempotent and cannot dispatch a second contribution.
    auto duplicate_call = basic_call(41, 1);
    duplicate_call.routes.push_back(route(duplicate_call.generation, 0, 0));
    duplicate_call.routes.push_back(route(duplicate_call.generation, 1, 0));
    ReadyFirstScheduler duplicate;
    duplicate.begin_call(duplicate_call);
    SyntheticCompletionAdapter duplicate_adapter(duplicate);
    const auto c = completion(duplicate_call, 0);
    CHECK_TRUE(duplicate_adapter.weights(c) == PublishResult::Accepted);
    CHECK_TRUE(duplicate_adapter.weights(c) == PublishResult::Duplicate);
    CHECK_TRUE(duplicate.next(work) == NextResult::Ready);
    CHECK_TRUE(work.routes.size() == 2);
    CHECK_TRUE(duplicate.acknowledge(work.wave));
    CHECK_TRUE(!duplicate.acknowledge(work.wave));
    CHECK_TRUE(duplicate.next(work) == NextResult::Empty);
}

void test_fences_stale_failure_and_cancellation() {
    auto call = basic_call(50, 3);
    for (std::uint32_t e = 0; e < 3; ++e) {
        call.routes.push_back(route(call.generation, e, std::int32_t(e)));
    }
    ReadyFirstScheduler scheduler;
    scheduler.begin_call(call);
    SyntheticCompletionAdapter adapter(scheduler);
    auto fenced = completion(call, 0, Projection::Full, 99);
    CHECK_TRUE(adapter.weights(fenced) == PublishResult::Rejected);
    Work work;
    CHECK_TRUE(scheduler.next(work) == NextResult::Empty);
    adapter.fence(99);
    CHECK_TRUE(adapter.weights(fenced) == PublishResult::Accepted);
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(scheduler.acknowledge(work.wave));

    // A completion from an earlier generation cannot affect sequence reuse.
    const auto stale = completion(call, 1);
    call.generation = 51;
    for (auto& r : call.routes) { r.generation = 51; }
    scheduler.begin_call(call);
    CHECK_TRUE(adapter.weights(stale) == PublishResult::Stale);
    CHECK_TRUE(scheduler.next(work) == NextResult::Empty);
    CHECK_TRUE(adapter.weights(completion(call, 1)) == PublishResult::Accepted);
    CHECK_TRUE(scheduler.next(work) == NextResult::Ready);
    CHECK_TRUE(scheduler.acknowledge(work.wave));

    // Failure invalidates all still-pending readiness and wakes a waiter.  No
    // failed or partially landed expert is returned as work.
    call.generation = 52;
    for (auto& r : call.routes) { r.generation = 52; }
    scheduler.begin_call(call);
    std::atomic<bool> waiter_done{false};
    std::thread waiter([&] {
        Work ignored;
        CHECK_TRUE(scheduler.wait_next(ignored) == NextResult::Failed);
        waiter_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    adapter.fail(2, "synthetic short read");
    waiter.join();
    CHECK_TRUE(waiter_done.load(std::memory_order_acquire));
    CHECK_TRUE(scheduler.failed());
    CHECK_TRUE(scheduler.next(work) == NextResult::Failed);
    scheduler.wait_drained();

    // Cancellation is also drainable with an unrouted pending tail.
    CallRoutes large = basic_call(53, 512);
    large.file.resize(512);
    std::iota(large.file.begin(), large.file.end(), 0);
    large.resident = {1};
    large.file.erase(std::find(large.file.begin(), large.file.end(), 1));
    large.routes.push_back(route(large.generation, 0, 1));
    ReadyFirstScheduler cancelled;
    cancelled.begin_call(large);
    CHECK_TRUE(cancelled.next(work) == NextResult::Ready);
    CHECK_TRUE(cancelled.acknowledge(work.wave));
    cancelled.cancel();
    cancelled.wait_drained();
    CHECK_TRUE(cancelled.cancelled());
}

void test_backpressure_and_projection_lifetimes() {
    auto call = basic_call(60, 3);
    for (std::uint32_t e = 0; e < 3; ++e) {
        call.routes.push_back(route(call.generation, e, std::int32_t(e)));
    }
    ReadyFirstScheduler bounded(ReadyFirstScheduler::Options{.max_experts_per_wave = 1,
                                                             .max_in_flight = 1});
    bounded.begin_call(call);
    SyntheticCompletionAdapter adapter(bounded);
    for (std::int32_t e = 0; e < 3; ++e) { adapter.weights(completion(call, e)); }
    Work first, second;
    CHECK_TRUE(bounded.next(first) == NextResult::Ready);
    CHECK_TRUE(bounded.next(second) == NextResult::Backpressure);
    CHECK_TRUE(bounded.acknowledge(first.wave));
    CHECK_TRUE(bounded.next(second) == NextResult::Ready);
    CHECK_TRUE(bounded.acknowledge(second.wave));

    // Without a scratch lease, projection completions are retained but the
    // safe whole-expert fallback is the only dispatchable form.
    ReadyFirstScheduler fallback(ReadyFirstScheduler::Options{.max_experts_per_wave = 1,
                                                               .max_in_flight = 1,
                                                               .projection_split = true});
    fallback.begin_call(call);
    SyntheticCompletionAdapter fallback_adapter(fallback);
    CHECK_TRUE(fallback_adapter.weights(completion(call, 0, Projection::GateUp)) ==
               PublishResult::Accepted);
    CHECK_TRUE(fallback_adapter.weights(completion(call, 0, Projection::Down)) ==
               PublishResult::Accepted);
    CHECK_TRUE(fallback.next(first) == NextResult::Ready);
    CHECK_TRUE(first.projection == Projection::Full);
    CHECK_TRUE(fallback.acknowledge(first.wave));

    // With a lease, gate/up can run first, but down waits for both the product
    // and the gate/up consumer's acknowledgement.  The lease retires once,
    // after down, never at gate/up acknowledgement.
    ReadyFirstScheduler split(ReadyFirstScheduler::Options{.max_experts_per_wave = 1,
                                                            .max_in_flight = 1,
                                                            .projection_split = true});
    std::vector<std::uint64_t> retired;
    split.set_retire_callback([&](std::uint64_t lease) { retired.push_back(lease); });
    split.begin_call(call);
    SyntheticCompletionAdapter split_adapter(split);
    const std::uint64_t lease = 0xabc;
    CHECK_TRUE(split_adapter.weights(completion(call, 0, Projection::GateUp, 0, lease)) ==
               PublishResult::Accepted);
    CHECK_TRUE(split.next(first) == NextResult::Ready);
    CHECK_TRUE(first.projection == Projection::GateUp);
    CHECK_TRUE(first.scratch_leases == std::vector<std::uint64_t>({lease}));
    CHECK_TRUE(split_adapter.weights(completion(call, 0, Projection::Down)) ==
               PublishResult::Accepted);
    auto product = completion(call, 0, Projection::GateUp, 0, lease);
    product.bytes = 256;
    CHECK_TRUE(split_adapter.product(product) == PublishResult::Accepted);
    CHECK_TRUE(split.next(second) == NextResult::Empty); // gate/up not acknowledged yet
    CHECK_TRUE(split.acknowledge(first.wave));
    CHECK_TRUE(retired.empty());
    CHECK_TRUE(split.next(second) == NextResult::Ready);
    CHECK_TRUE(second.projection == Projection::Down);
    CHECK_TRUE(split.acknowledge(second.wave));
    CHECK_TRUE(retired == std::vector<std::uint64_t>({lease}));
    for (std::int32_t e = 1; e < 3; ++e) {
        CHECK_TRUE(split_adapter.weights(completion(call, e)) == PublishResult::Accepted);
    }
    std::vector<Work> remaining;
    acknowledge_all(split, remaining);
    CHECK_TRUE(split.drained());
}

void test_projection_rejection_and_wait_for_any_landing() {
    auto call = basic_call(70, 2);
    call.routes.push_back(route(call.generation, 0, 0));
    call.routes.push_back(route(call.generation, 1, 1));
    ReadyFirstScheduler split(ReadyFirstScheduler::Options{.max_experts_per_wave = 1,
                                                            .max_in_flight = 1,
                                                            .projection_split = true});
    split.begin_call(call);
    SyntheticCompletionAdapter adapter(split);
    const std::uint64_t lease0 = 100, lease1 = 101;
    CHECK_TRUE(adapter.weights(completion(call, 0, Projection::GateUp, 0, lease0)) ==
               PublishResult::Accepted);
    CHECK_TRUE(adapter.weights(completion(call, 1, Projection::GateUp, 0, lease1)) ==
               PublishResult::Accepted);
    auto forged = completion(call, 1, Projection::GateUp, 0, lease1);
    CHECK_TRUE(adapter.product(forged) == PublishResult::Rejected); // no GU dispatch yet
    Work gu0, other;
    CHECK_TRUE(split.next(gu0) == NextResult::Ready);
    CHECK_TRUE(gu0.projection == Projection::GateUp && gu0.experts[0] == 0);
    CHECK_TRUE(adapter.weights(completion(call, 0, Projection::Down)) == PublishResult::Accepted);
    auto wrong_product = completion(call, 0, Projection::GateUp, 0, lease1);
    CHECK_TRUE(adapter.product(wrong_product) == PublishResult::Rejected);
    CHECK_TRUE(split.acknowledge(gu0.wave));
    // Expert 1's GU weights are ready, but its launch would overwrite the
    // guarded product of expert 0 while down is still pending.
    CHECK_TRUE(split.next(other) == NextResult::Empty);
    CHECK_TRUE(!split.drained()); // GU alone is not a complete logical contribution
    auto product0 = completion(call, 0, Projection::GateUp, 0, lease0);
    CHECK_TRUE(adapter.product(product0) == PublishResult::Accepted);
    CHECK_TRUE(split.next(other) == NextResult::Ready);
    CHECK_TRUE(other.projection == Projection::Down && other.experts[0] == 0);
    CHECK_TRUE(split.acknowledge(other.wave));
    CHECK_TRUE(split.next(other) == NextResult::Ready);
    CHECK_TRUE(other.projection == Projection::GateUp && other.experts[0] == 1);
    CHECK_TRUE(split.acknowledge(other.wave));
    split.cancel();
    split.wait_drained();

    // Basalt next_landed behavior: when no item is ready, wait for any state
    // change, not specifically the oldest/slowest pending read.
    auto waiting_call = basic_call(71, 3);
    for (std::uint32_t e = 0; e < 3; ++e) {
        waiting_call.routes.push_back(route(waiting_call.generation, e, std::int32_t(e)));
    }
    ReadyFirstScheduler waiting;
    waiting.begin_call(waiting_call);
    SyntheticCompletionAdapter waiting_adapter(waiting);
    Work landed;
    std::thread consumer([&] {
        CHECK_TRUE(waiting.wait_next(landed) == NextResult::Ready);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK_TRUE(waiting_adapter.weights(completion(waiting_call, 2)) == PublishResult::Accepted);
    consumer.join();
    CHECK_TRUE(landed.experts == std::vector<std::int32_t>({2}));
    CHECK_TRUE(waiting.acknowledge(landed.wave));
    waiting.cancel();
    waiting.wait_drained();
}

void test_fixed_point_partitioning() {
    CHECK_TRUE(fixed_sum(nullptr, nullptr, 0) == 0);
    for (std::size_t width = 1; width <= 8; ++width) {
        for (int trial = 0; trial < 200; ++trial) {
            std::vector<float> values(width), weights(width);
            for (std::size_t i = 0; i < width; ++i) {
                values[i] = random_float();
                weights[i] = random_float();
            }
            const auto whole = fixed_sum(values.data(), weights.data(), width);
            // Different wave shapes and completion orders all reduce to the
            // same unsigned integer sum, including negative contributions.
            for (std::size_t cut = 0; cut <= width; ++cut) {
                const auto a = fixed_sum(values.data(), weights.data(), cut);
                const auto b = fixed_sum(values.data() + cut, weights.data() + cut, width - cut);
                CHECK_TRUE(static_cast<unsigned long long>(a + b) == whole);
            }
            std::vector<std::size_t> order(width);
            std::iota(order.begin(), order.end(), 0);
            std::reverse(order.begin(), order.end());
            unsigned long long reverse_sum = 0;
            for (const auto i : order) { reverse_sum += fixed_contribution(values[i], weights[i]); }
            CHECK_TRUE(reverse_sum == whole);
        }
    }
    // Existing saturation behavior is preserved rather than replaced by a
    // floating-point or wider intermediate sum.
    const float huge = std::numeric_limits<float>::max();
    CHECK_TRUE(fixed_contribution(huge, huge) ==
               static_cast<unsigned long long>(4000000000000000000LL));
    CHECK_TRUE(fixed_contribution(-huge, huge) ==
               static_cast<unsigned long long>(-4000000000000000000LL));
}

} // namespace

int main() {
    test_invalid_call_rollback();
    test_route_adapter();
    test_zero_one_and_all_misses();
    test_out_of_order_and_exactly_once();
    test_fences_stale_failure_and_cancellation();
    test_backpressure_and_projection_lifetimes();
    test_projection_rejection_and_wait_for_any_landing();
    test_fixed_point_partitioning();
    std::cout << "PASS expert ready-first scheduler and exact fixed-point partitioning\n";
    return 0;
}
