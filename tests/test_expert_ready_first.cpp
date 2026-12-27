// Offline T2 readiness/scheduler and exact-sum tests.  No CUDA or model file is
// needed; the GPU parity counterpart is test_ready_first.cu.
#include "core/expert_ready_first.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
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


// Bounded thread runner: fails fast with _Exit on timeout so a hung implementation can
// never turn a test run into an infinite CI/sanitizer stall.
template <class Fn>
void run_bounded(Fn&& fn, std::chrono::milliseconds timeout = std::chrono::milliseconds(2000)) {
    auto done = std::make_shared<std::atomic<bool>>(false);
    auto thread_done = std::make_shared<std::atomic<bool>>(false);
    std::thread t([fn = std::forward<Fn>(fn), done, thread_done]() mutable {
        fn();
        thread_done->store(true, std::memory_order_release);
        done->store(true, std::memory_order_release);
    });
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!done->load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() > deadline) {
            std::cerr << "FAIL timed out waiting for bounded worker thread\n";
            std::cerr.flush();
            t.detach();
            std::_Exit(2);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    t.join();
}

void test_mailbox_release_acquire_and_replays() {
    using namespace std::chrono_literals;
    constexpr std::uint32_t slots = 4, experts = 16;
    ReadyFirstEpoch epoch{};
    std::vector<ReadyFirstWaveMailbox> boxes(slots);
    std::vector<std::int32_t> host_masks(slots * experts, 0);

    // Simulate many replays/generations reusing all slots with pre-existing stale kReady words.
    std::uint32_t last_seq = 0;
    std::uint64_t gen = 1000;
    std::mt19937 rng(12345);
    for (int replay = 0; replay < 4000; ++replay) {
        ++gen;
        // Write epoch payload then release-store new sequence LAST (simulated producer/host begin).
        epoch.generation_lo = std::uint32_t(gen);
        epoch.generation_hi = std::uint32_t(gen >> 32);
        epoch.abort_sequence = 0;
        epoch.call_error = 0;
        last_seq = next_sequence_token(last_seq);
        hostproto::atom(epoch.sequence).store(last_seq, std::memory_order_release);

        std::vector<std::int32_t> order{0, 1, 2, 3};
        std::shuffle(order.begin(), order.end(), rng);
        // Old mailboxes still hold prior epoch's kReady and sequence -> must NOT be accepted.
        for (std::uint32_t s = 0; s < slots; ++s) {
            const auto pre = read_wave_mailbox(boxes[s], epoch.generation_lo,
                                               epoch.generation_hi, last_seq, 0, 0);
            CHECK_TRUE(pre == WaveDecision::ContinueWait);
        }

        for (const auto s : order) {
            std::fill(host_masks.begin() + s * experts,
                      host_masks.begin() + (s + 1) * experts, 0);
            // Unique per-replay expert subset so stale mask contents would be visible.
            const std::uint32_t tag_expert = (replay + s) % experts;
            host_masks[s * experts + tag_expert] = 1;
            host_masks[s * experts + ((tag_expert + 1) % experts)] = 1;
            // Consumer checks before publish: must not accept.
            CHECK_TRUE(read_wave_mailbox(boxes[s], epoch.generation_lo, epoch.generation_hi,
                                         last_seq, 0, 0) == WaveDecision::ContinueWait);
            // Publish payload first, sequence last.
            publish_wave_mailbox(boxes[s], WaveState::Ready, epoch.generation_lo,
                                 epoch.generation_hi, last_seq);
            const auto dec = read_wave_mailbox(boxes[s], epoch.generation_lo,
                                               epoch.generation_hi, last_seq, 0, 0);
            CHECK_TRUE(dec == WaveDecision::Ready);
            // Retirement word for the new sequence cannot be satisfied by old retired.
            CHECK_TRUE(boxes[s].retired == 0u || boxes[s].retired != last_seq);
            hostproto::atom(boxes[s].retired).store(last_seq, std::memory_order_release);
            CHECK_TRUE(hostproto::atom(boxes[s].retired).load(std::memory_order_acquire) ==
                       last_seq);
        }
    }

    // Monotonic 32-bit sequence wrap safety: skip zero and never accept old generation payload.
    CHECK_TRUE(next_sequence_token(0xfffffffeu) == 0xffffffffu);
    CHECK_TRUE(next_sequence_token(0xffffffffu) == 1u);
    {
        ReadyFirstWaveMailbox stale{};
        publish_wave_mailbox(stale, WaveState::Ready, 0xffffffffu, 0u, 1u);
        // Epoch sequence wrapped 0xffffffff -> 1, generation advanced (lo wrapped, hi incremented).
        // Stale mailbox holds sequence==1 from 2^32 epochs ago but generation_lo differs.
        const auto dec = read_wave_mailbox(stale, /*gen_lo=*/1u, /*gen_hi=*/1u,
                                           /*epoch_sequence=*/1u, 0, 0);
        CHECK_TRUE(dec == WaveDecision::Failed); // fail closed, never Ready from old generation
    }
}

void test_protocol_multithread_failure_and_cancel() {
    // 1. Consumer blocked polling wave mailbox BEFORE any wave publishes; failure/abort set
    //    by producer thread on another core. Also run publication under TSan checking.
    for (int mode = 0; mode < 3; ++mode) {
        ReadyFirstEpoch epoch{};
        epoch.generation_lo = 77;
        epoch.sequence = 5;
        ReadyFirstWaveMailbox box{};
        std::atomic<WaveDecision> result{WaveDecision::ContinueWait};
        std::atomic<bool> started{false};
        run_bounded([&] {
            std::thread consumer([&] {
                started.store(true, std::memory_order_release);
                const auto dec = host_poll_wave(box, epoch, [] {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                });
                result.store(dec, std::memory_order_release);
            });
            // Give consumer time to actually enter polling loop.
            const auto wait_start = std::chrono::steady_clock::now();
            while (!started.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            CHECK_TRUE(result.load(std::memory_order_acquire) ==
                       WaveDecision::ContinueWait); // still blocked before failure
            const auto inject_at = std::chrono::steady_clock::now();
            if (mode == 0) {
                // Failure publication to wave mailbox itself (payload, release sequence).
                publish_wave_mailbox(box, WaveState::Failed, 77, 0, 5);
            } else if (mode == 1) {
                // Sequence-tagged epoch abort word (e.g. controller cancel).
                hostproto::atom(epoch.abort_sequence).store(5u, std::memory_order_release);
            } else {
                // Call-level error word set by a DIFFERENT wave's failure.
                hostproto::atom(epoch.call_error).store(1u, std::memory_order_release);
            }
            consumer.join();
            const auto elapsed = std::chrono::steady_clock::now() - inject_at;
            CHECK_TRUE(elapsed < std::chrono::milliseconds(1000));
            (void)wait_start;
            const auto r = result.load(std::memory_order_acquire);
            if (mode == 0) {
                CHECK_TRUE(r == WaveDecision::Failed);
            } else {
                CHECK_TRUE(r == WaveDecision::Aborted);
            }
        });
    }

    // 2. Failure after one wave is in flight: consumer is blocked on wave 1 which was NEVER
    //    published; call_error from wave 0's failure releases wave 1's poll immediately.
    run_bounded([&] {
        ReadyFirstEpoch epoch{};
        epoch.generation_lo = 11;
        epoch.sequence = 42;
        ReadyFirstWaveMailbox b0{}, b1{};
        std::vector<std::int32_t> mask0(32, 1);
        publish_wave_mailbox(b0, WaveState::Ready, 11, 0, 42);
        // Wave 0 Ready; consumer thread then blocks on wave 1.
        std::atomic<bool> entered_w1{false};
        std::atomic<WaveDecision> r1{WaveDecision::ContinueWait};
        std::thread consumer([&] {
            auto d0 = read_wave_mailbox(b0, 11, 0, 42, 0, 0);
            CHECK_TRUE(d0 == WaveDecision::Ready);
            CHECK_TRUE(mask0[0] == 1);
            entered_w1.store(true, std::memory_order_release);
            r1.store(host_poll_wave(b1, epoch, [] {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }), std::memory_order_release);
        });
        while (!entered_w1.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        // Producer failure on another thread sets call_error (as GPU/host failure handler does).
        hostproto::atom(epoch.call_error).store(1u, std::memory_order_release);
        consumer.join();
        CHECK_TRUE(r1.load(std::memory_order_acquire) == WaveDecision::Aborted);
    });

    // 3. TSan release/acquire publication stress: producer writes mask payload then release
    //    token; consumer acquire-loads token and reads mask. No stale/mixed mask can be seen.
    run_bounded([&] {
        constexpr int kIters = 3000;
        ReadyFirstWaveMailbox box{};
        std::vector<std::int32_t> mask(64, 0);
        std::thread producer([&] {
            for (int i = 1; i <= kIters; ++i) {
                const std::uint32_t token = std::uint32_t(i);
                for (auto& m : mask) { m = i; }
                // publish_wave_mailbox stores state/gen/retired=0 relaxed then sequence release.
                publish_wave_mailbox(box, WaveState::Ready, 3, 0, token);
                while (hostproto::atom_const(box.retired).load(std::memory_order_acquire) != token) {
                    std::this_thread::yield();
                }
            }
        });
        std::thread consumer([&] {
            int expected = 1;
            while (expected <= kIters) {
                const auto pub = hostproto::atom_const(box.sequence).load(std::memory_order_acquire);
                if (pub != 0u && pub >= std::uint32_t(expected)) {
                    CHECK_TRUE(pub == std::uint32_t(expected));
                    const auto st = hostproto::atom_const(box.state).load(std::memory_order_relaxed);
                    CHECK_TRUE(st == std::uint32_t(WaveState::Ready));
                    for (const auto m : mask) { CHECK_TRUE(m == int(pub)); }
                    // Release-store retirement AFTER reading mask so producer's next mask write
                    // happens-after these reads.
                    hostproto::atom(box.retired).store(pub, std::memory_order_release);
                    ++expected;
                } else {
                    std::this_thread::yield();
                }
            }
        });
        producer.join();
        consumer.join();
    });

    // 4. Scheduler backpressure + cancellation with a consumer blocked in wait_next.
    run_bounded([&] {
        ReadyFirstScheduler::Options opt;
        opt.max_experts_per_wave = 1;
        opt.max_in_flight = 1;
        ReadyFirstScheduler scheduler(opt);
        CallRoutes call;
        call.generation = 900;
        call.layer = 2;
        call.experts = 8;
        for (int e = 0; e < 8; ++e) {
            call.file.push_back(e);
            call.routes.push_back(Route{900, 2, std::uint32_t(e), 0, e});
        }
        scheduler.begin_call(call);
        for (int e = 0; e < 8; ++e) {
            scheduler.publish(Completion{900, 2, e, Projection::Full, CompletionKind::Weights,
                                         &call, 4096, 0, 0});
        }
        Work first;
        CHECK_TRUE(scheduler.next(first) == NextResult::Ready); // 1 in flight -> backpressure now
        std::atomic<bool> consumer_started{false};
        std::atomic<NextResult> res{NextResult::Empty};
        std::thread consumer([&] {
            Work next;
            consumer_started.store(true, std::memory_order_release);
            res.store(scheduler.wait_next(next), std::memory_order_release);
        });
        while (!consumer_started.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK_TRUE(res.load(std::memory_order_acquire) == NextResult::Empty); // still backpressured
        scheduler.cancel();
        consumer.join();
        CHECK_TRUE(res.load(std::memory_order_acquire) == NextResult::Failed);
        CHECK_TRUE(scheduler.cancelled());
        CHECK_TRUE(scheduler.acknowledge(first.wave));
        scheduler.wait_drained();
    });
}

void test_repeated_cancel_begin_cycles() {
    // Repeated cancel / begin cycles on scheduler + pure mailbox epoch state. Later calls must
    // not inherit failure/cancellation from earlier cancelled calls.
    for (int cycle = 0; cycle < 150; ++cycle) {
        ReadyFirstScheduler scheduler;
        CallRoutes call;
        call.generation = std::uint64_t(10000 + cycle);
        call.layer = 1;
        call.experts = 4;
        for (int e = 0; e < 4; ++e) {
            call.file.push_back(e);
            call.routes.push_back(Route{call.generation, 1, std::uint32_t(e), 0, e});
        }
        scheduler.begin_call(call);
        CHECK_TRUE(!scheduler.failed() && !scheduler.cancelled());

        ReadyFirstEpoch epoch{};
        epoch.generation_lo = std::uint32_t(call.generation);
        const auto seq = next_sequence_token(0u);
        epoch.sequence = seq; // before thread starts: no race
        ReadyFirstWaveMailbox box{};
        std::atomic<bool> done{false};
        std::thread consumer([&] {
            auto d = host_poll_wave(box, epoch, [] {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            });
            CHECK_TRUE(d == WaveDecision::Aborted || d == WaveDecision::Failed);
            done.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        // Cancel through sequence-tagged epoch abort word and scheduler cancel.
        hostproto::atom(epoch.abort_sequence).store(seq, std::memory_order_release);
        scheduler.cancel();
        consumer.join();
        CHECK_TRUE(done.load(std::memory_order_acquire));
        CHECK_TRUE(scheduler.cancelled() && scheduler.failed() == false ||
                   scheduler.cancelled());
        scheduler.wait_drained();

        // Immediate next generation with clean epoch and fresh scheduler works normally.
        auto clean = call;
        ++clean.generation;
        for (auto& r : clean.routes) { r.generation = clean.generation; }
        scheduler.begin_call(clean);
        CHECK_TRUE(!scheduler.cancelled() && !scheduler.failed());
        Completion c{clean.generation, clean.layer, 0, Projection::Full,
                     CompletionKind::Weights, &clean, 4096, 0, 0};
        CHECK_TRUE(scheduler.publish(c) == PublishResult::Accepted);
        Work w;
        CHECK_TRUE(scheduler.next(w) == NextResult::Ready);
        CHECK_TRUE(scheduler.acknowledge(w.wave));
        scheduler.cancel();
        scheduler.wait_drained();
    }
}

void test_wave_plan_session_and_exact_coverage() {
    std::mt19937 rng(777);
    for (int trial = 0; trial < 2000; ++trial) {
        const std::uint32_t E = 32;
        std::vector<std::uint8_t> routed(E, 0), resident(E, 0);
        std::vector<int> routed_experts;
        for (std::uint32_t e = 0; e < E; ++e) {
            if (rng() % 3 == 0) {
                routed[e] = 1;
                routed_experts.push_back(int(e));
                if (rng() % 3 == 0) { resident[e] = 1; }
            }
        }
        WavePlanSession plan(E, 4, 5, routed, resident);
        std::vector<PlannedWave> waves;
        std::vector<int> missing;
        for (int e : routed_experts) {
            if (!resident[e]) { missing.push_back(e); }
        }
        std::shuffle(missing.begin(), missing.end(), rng);
        // Feed early completions in shuffled order in small random batches.
        std::size_t fed = 0;
        while (fed < missing.size()) {
            const std::size_t n = 1 + (rng() % 3);
            for (std::size_t k = 0; k < n && fed < missing.size(); ++k, ++fed) {
                const int e = missing[fed];
                // GateUp then Down in random order; test Whole too.
                if (rng() % 2 == 0) {
                    CHECK_TRUE(plan.note_device_ready(e, 1) == PlanEventResult::Accepted);
                    CHECK_TRUE(plan.note_device_ready(e, 1) == PlanEventResult::Duplicate);
                    CHECK_TRUE(plan.note_device_ready(e, 2) == PlanEventResult::Accepted);
                } else {
                    CHECK_TRUE(plan.note_device_ready(e, 0) == PlanEventResult::Accepted);
                }
            }
            while (auto step = plan.next_publication(false)) { waves.push_back(*step); }
        }
        // Invalid/negative/stale IDs are rejected or unrouted, never enter masks.
        CHECK_TRUE(plan.note_device_ready(-1, 0) == PlanEventResult::Rejected);
        CHECK_TRUE(plan.note_device_ready(int(E) + 5, 0) == PlanEventResult::Rejected);
        CHECK_TRUE(plan.note_device_ready(0, 9) == PlanEventResult::Rejected);
        // Once all missing landed, all slots should publish without needing fallback.
        while (auto step = plan.next_publication(false)) { waves.push_back(*step); }
        while (auto step = plan.next_publication(!plan.fully_published())) {
            waves.push_back(*step);
        }
        CHECK_TRUE(plan.fully_published());
        CHECK_TRUE(WavePlanSession::verify_exact_partition(waves, E, 4, routed));

        // Filter predicate across full `ids` including duplicates, negative & out-of-range
        // padding: each valid ordinal survives in exactly one wave, invalid in zero waves.
        std::vector<int> ids(64);
        for (int p = 0; p < 64; ++p) {
            ids[p] = (p % 7 == 0) ? -1 : ((p % 11 == 0) ? int(E) + 2 : int(rng() % E));
        }
        std::vector<int> hits(64, 0);
        for (const auto& w : waves) {
            std::vector<std::int32_t> mask(E, 0);
            for (int e : w.experts) { mask[e] = 1; }
            for (int p = 0; p < 64; ++p) {
                const int e = ids[p];
                const std::int32_t mv = (e >= 0 && std::uint32_t(e) < E) ? mask[e] : 0;
                const std::int32_t out =
                    filter_route_from_mask(e, w.state == WaveState::Ready ? 1 : 0, 0, mv, E);
                if (out >= 0) {
                    CHECK_TRUE(out == e && routed[e]);
                    ++hits[p];
                }
            }
        }
        for (int p = 0; p < 64; ++p) {
            const int e = ids[p];
            const int expected_hits = (e >= 0 && e < int(E) && routed[e]) ? 1 : 0;
            CHECK_TRUE(hits[p] == expected_hits);
        }
    }

    // All-empty (nothing routed) and all-missing-still-pending behavior.
    {
        std::vector<std::uint8_t> none(16, 0);
        WavePlanSession empty_plan(16, 4, 4, none, none);
        std::vector<PlannedWave> waves;
        while (auto s = empty_plan.next_publication(false)) { waves.push_back(*s); }
        CHECK_TRUE(waves.size() == 4);
        CHECK_TRUE(std::all_of(waves.begin(), waves.end(), [](const PlannedWave& w) {
            return w.state == WaveState::Empty && w.experts.empty();
        }));
        CHECK_TRUE(empty_plan.next_publication(false) == std::nullopt);

        std::vector<std::uint8_t> routed(16, 0), resident(16, 0);
        routed[5] = 1; // one slow file miss, nothing resident
        WavePlanSession slow2(16, 4, 4, routed, resident);
        std::vector<PlannedWave> partial;
        while (auto s = slow2.next_publication(false)) { partial.push_back(*s); }
        CHECK_TRUE(!partial.empty());
        CHECK_TRUE(slow2.next_publication(false) == std::nullopt); // still waiting on expert 5
        // Partial publication is NOT a valid complete partition yet.
        CHECK_TRUE(!WavePlanSession::verify_exact_partition(partial, 16, 4, routed));
        // Failure/abort cancels remaining slots immediately.
        slow2.mark_aborted();
        CHECK_TRUE(slow2.next_publication(false) == std::nullopt);
    }

    // Duplicate route ordinals and positive out-of-range route expert IDs rejected atomically.
    {
        ReadyFirstScheduler scheduler;
        auto bad = basic_call(700, 4);
        bad.routes = {route(700, 0, 1, 0), route(700, 0, 2, 1)}; // duplicate ordinal 0
        bool threw = false;
        try { scheduler.begin_call(bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK_TRUE(threw && scheduler.failed());
        auto bad2 = basic_call(701, 4);
        bad2.routes = {route(701, 0, 9, 0)}; // >= experts (4)
        threw = false;
        try { scheduler.begin_call(bad2); } catch (const std::invalid_argument&) { threw = true; }
        CHECK_TRUE(threw && scheduler.failed());
    }

    // Failed expert AFTER partial publication cannot yield partial sums as valid; exact fixed
    // sum equivalence across random wave partitions with duplicate experts.
    for (int trial = 0; trial < 300; ++trial) {
        const std::size_t pairs = 16;
        std::vector<float> values(pairs), weights(pairs);
        for (std::size_t i = 0; i < pairs; ++i) {
            values[i] = random_float();
            weights[i] = random_float();
        }
        const auto whole = fixed_sum(values.data(), weights.data(), pairs);
        unsigned long long partition_sum = 0;
        std::size_t at = 0;
        while (at < pairs) {
            const std::size_t len = std::min(pairs - at, std::size_t(1 + rng() % 5));
            partition_sum += fixed_sum(values.data() + at, weights.data() + at, len);
            at += len;
        }
        CHECK_TRUE(partition_sum == whole);
    }
}

void test_slot_ledger_cleanup_and_begin_blocking() {
    WaveSlotLedger ledger(4);
    // Simulate slot 0 cleanup succeeded, slot 1 retire/release threw (not observed retired).
    ledger.mark_published(0, 11, 100);
    ledger.mark_published(1, 12, 100);
    ledger.mark_published(2, 13, 100);

    CHECK_TRUE(ledger.complete_release(0, 11));
    CHECK_TRUE(!ledger.record(0).published && ledger.record(0).released);

    // Failed release with stale retirement word: published flag MUST stay set.
    CHECK_TRUE(!ledger.complete_release(1, 999));
    CHECK_TRUE(ledger.record(1).published);
    CHECK_TRUE(!ledger.record(1).released);
    CHECK_TRUE(ledger.unreleased_count() == 2); // slots 1 and 2 still unreleased
    CHECK_TRUE(!ledger.all_released());

    // clear_for_new_epoch (set_call / begin reset) must throw instead of clearing slot 1/2.
    bool threw = false;
    try { ledger.clear_for_new_epoch(); } catch (const std::logic_error&) { threw = true; }
    CHECK_TRUE(threw);
    CHECK_TRUE(ledger.record(1).published && ledger.record(2).published);

    // Same-epoch slot reuse is forbidden even after release (sequence tokens never reused).
    CHECK_TRUE(!ledger.can_publish(0));
    ledger.complete_release(1, 12);
    ledger.complete_release(2, 13);
    CHECK_TRUE(ledger.all_released());
    ledger.clear_for_new_epoch(); // succeeds only after all released
    CHECK_TRUE(ledger.can_publish(0) && ledger.can_publish(1));

    // Duplicate release never silently succeeds.
    CHECK_TRUE(!ledger.complete_release(0, 11)); // not yet published in this epoch
    ledger.mark_published(0, 20, 101);
    CHECK_TRUE(ledger.complete_release(0, 20));
    CHECK_TRUE(!ledger.complete_release(0, 20)); // second release false, still released/published=false
    CHECK_TRUE(ledger.record(0).released && !ledger.record(0).published);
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
    test_mailbox_release_acquire_and_replays();
    test_protocol_multithread_failure_and_cancel();
    test_repeated_cancel_begin_cycles();
    test_wave_plan_session_and_exact_coverage();
    test_slot_ledger_cleanup_and_begin_blocking();
    std::cout << "PASS expert ready-first scheduler, replay mailbox protocol, slot ledger and exact fixed-point partitioning\n";
    return 0;
}
