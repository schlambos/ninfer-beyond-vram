#pragma once

// Deterministic fake completion ring for file_read_queue.cpp's portable driver. The driver logic
// under test is the real one: this header only replaces the kernel ring, so a fault injected
// here exercises the same classification, cancellation, drain and retirement code that runs on
// Linux. It never blocks: an enter that asks to wait for a completion that cannot arrive is
// recorded as an impossible wait instead of hanging, which is exactly the defect T4.1 item 4
// names.

#include "core/file_read_queue_ring.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

namespace ninfer::test {

inline constexpr std::uint64_t kFakeCancelBit = std::uint64_t{1} << 63;

struct FakeOp {
    std::size_t slot = 0;
    std::uint64_t tag = 0;
    bool cancel = false;
    std::uint64_t target_tag = 0;
    std::size_t file = 0;
    std::uint64_t offset = 0;
    void* addr = nullptr;
    std::size_t len = 0;
};

struct FakeRing {
    std::deque<FakeOp> sq;              // appended, not yet consumed by the "kernel"
    std::deque<FakeOp> inflight;        // consumed, completion not yet produced
    std::deque<std::pair<std::uint64_t, std::int64_t>> cq;
    std::uint64_t consumed = 0;
    std::size_t depth = 0;
    bool direct = false;

    // Fault injection.
    unsigned enter_failures = 0;    // how many enters fail before any succeeds
    int enter_error = 5;            // errno returned by a failing enter
    unsigned consume_per_enter = 0; // 0: consume everything; otherwise at most this many
    unsigned fail_after_consuming = 0; // consume this many, then fail the enter
    bool auto_complete_on_poll = false; // completions become visible without another enter
    bool complete_on_enter = true;  // produce completions for consumed reads in the same enter
    bool cancel_honored = true;     // a cancel turns the read into -ECANCELED
    std::int64_t read_result = -1;  // -1: full length; otherwise the completion result
    std::function<void(FakeRing&)> on_enter; // scripted per-enter behaviour
    // Completions of the operations this predicate selects are withheld, modelling an unrelated
    // delayed read that is still outstanding while earlier reads land.
    std::function<bool(const FakeOp&)> defer;
    std::vector<std::uint64_t> deferred_tags;

    // Observations.
    std::vector<std::pair<unsigned, unsigned>> enter_calls; // (to_submit, min_complete)
    unsigned blocking_enters = 0;
    unsigned impossible_waits = 0;
    unsigned cancellations = 0;
    unsigned rollbacks = 0;
    std::vector<std::uint64_t> delivered_tags;

    void complete_read(const FakeOp& op) {
        std::int64_t res = read_result < 0 ? static_cast<std::int64_t>(op.len) : read_result;
        cq.emplace_back(op.tag, res);
    }

    // Completes every withheld operation.
    void release_deferred() {
        while (!inflight.empty()) {
            const FakeOp op = inflight.front();
            inflight.pop_front();
            complete_read(op);
        }
    }
};

inline FakeRing*& active_ring() {
    static FakeRing* ring = nullptr;
    return ring;
}

inline bool queue_read(void* ctx, std::size_t slot, std::uint64_t tag, std::size_t file,
                       std::uint64_t offset, void* addr, std::size_t len) {
    auto* ring = static_cast<FakeRing*>(ctx);
    if (ring->sq.size() >= ring->depth * 4) { return false; }
    ring->sq.push_back(FakeOp{slot, tag, false, 0, file, offset, addr, len});
    return true;
}

inline bool queue_cancel(void* ctx, std::size_t slot, std::uint64_t target_tag) {
    auto* ring = static_cast<FakeRing*>(ctx);
    ++ring->cancellations;
    ring->sq.push_back(FakeOp{slot, kFakeCancelBit | target_tag, true, target_tag, 0, 0,
                              nullptr, 0});
    return true;
}

inline std::uint64_t consumed(void* ctx) {
    return static_cast<FakeRing*>(ctx)->consumed;
}

inline void rollback(void* ctx) {
    auto* ring = static_cast<FakeRing*>(ctx);
    ++ring->rollbacks;
    ring->sq.clear();
}

inline int enter(void* ctx, unsigned to_submit, unsigned min_complete, bool wait) {
    auto* ring = static_cast<FakeRing*>(ctx);
    ring->enter_calls.emplace_back(to_submit, min_complete);
    if (wait) { ++ring->blocking_enters; }
    if (ring->on_enter) { ring->on_enter(*ring); }
    if (ring->fail_after_consuming > 0) {
        const unsigned take =
            static_cast<unsigned>(std::min<std::size_t>(ring->fail_after_consuming, ring->sq.size()));
        for (unsigned i = 0; i < take; ++i) {
            FakeOp op = ring->sq.front();
            ring->sq.pop_front();
            ++ring->consumed;
            if (op.cancel) { ring->cq.emplace_back(op.tag, 0); }
            else { ring->inflight.push_back(op); }
        }
        ring->fail_after_consuming = 0;
        return ring->enter_error;
    }
    if (ring->enter_failures > 0) {
        --ring->enter_failures;
        return ring->enter_error;
    }
    unsigned take = to_submit;
    if (ring->consume_per_enter != 0) { take = std::min(take, ring->consume_per_enter); }
    take = static_cast<unsigned>(std::min<std::size_t>(take, ring->sq.size()));
    for (unsigned i = 0; i < take; ++i) {
        FakeOp op = ring->sq.front();
        ring->sq.pop_front();
        ++ring->consumed;
        if (op.cancel) {
            ring->cq.emplace_back(op.tag, 0);
            if (ring->cancel_honored) {
                for (auto it = ring->inflight.begin(); it != ring->inflight.end(); ++it) {
                    if (it->tag == op.target_tag) {
                        ring->cq.emplace_back(it->tag, -125 /* ECANCELED */);
                        ring->inflight.erase(it);
                        break;
                    }
                }
            }
            continue;
        }
        ring->inflight.push_back(op);
    }
    if (ring->complete_on_enter) {
        std::deque<FakeOp> held;
        while (!ring->inflight.empty()) {
            const FakeOp op = ring->inflight.front();
            ring->inflight.pop_front();
            if (ring->defer && ring->defer(op)) {
                ring->deferred_tags.push_back(op.tag);
                held.push_back(op);
                continue;
            }
            ring->complete_read(op);
        }
        ring->inflight.swap(held);
    }
    if (wait && min_complete > 0 && ring->cq.empty() && ring->inflight.empty() &&
        ring->sq.empty()) {
        // Nothing is in flight and nothing can complete: a real kernel would block forever here.
        ++ring->impossible_waits;
    }
    return 0;
}

inline bool poll(void* ctx, std::uint64_t* tag, std::int64_t* res) {
    auto* ring = static_cast<FakeRing*>(ctx);
    if (ring->cq.empty() && ring->auto_complete_on_poll && !ring->inflight.empty()) {
        const FakeOp op = ring->inflight.front();
        ring->inflight.pop_front();
        ring->complete_read(op);
    }
    if (ring->cq.empty()) { return false; }
    const auto entry = ring->cq.front();
    ring->cq.pop_front();
    ring->delivered_tags.push_back(entry.first);
    if (tag) { *tag = entry.first; }
    if (res) { *res = entry.second; }
    return true;
}

inline bool has_cqe(void* ctx) { return !static_cast<FakeRing*>(ctx)->cq.empty(); }

inline void destroy(void* ctx) {
    auto* ring = static_cast<FakeRing*>(ctx);
    if (active_ring() == ring) { active_ring() = nullptr; }
    delete ring;
}

inline detail::RingOps make_ring_ops(std::size_t depth, bool direct) {
    auto* ring = new FakeRing();
    ring->depth = depth;
    ring->direct = direct;
    active_ring() = ring;
    detail::RingOps ops;
    ops.ctx = ring;
    ops.queue_read = &queue_read;
    ops.queue_cancel = &queue_cancel;
    ops.consumed = &consumed;
    ops.rollback = &rollback;
    ops.enter = &enter;
    ops.poll = &poll;
    ops.has_cqe = &has_cqe;
    ops.destroy = &destroy;
    return ops;
}

} // namespace ninfer::test
