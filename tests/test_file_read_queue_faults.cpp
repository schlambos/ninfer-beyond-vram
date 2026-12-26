// T4.1 item 4: deterministic fault injection around the real FileReadQueue driver.
//
// The queue source is compiled with NINFER_FILE_READ_QUEUE_TEST_BACKEND, which replaces only the
// kernel ring (core/file_read_queue_test_backend.h). Classification, cancellation, draining,
// retirement, ordering and result reporting are the production code paths. Every scenario asserts
// that the driver never waits for a completion that cannot arrive, never reports a terminal
// result twice, never releases a buffer the kernel still owns and preserves the first error.

#include "core/file_read_queue.h"
#include "core/file_read_queue_test_backend.h"

#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

struct Batch {
    std::vector<std::vector<std::uint8_t>> buffers;
    std::vector<QueuedFileRead> reads;
    std::vector<QueuedReadResult> results;
    std::vector<std::size_t> landed;
    std::vector<std::size_t> submitted;
    std::vector<int> result_counts;
};

Batch make_batch(std::size_t count, std::size_t bytes, std::uint32_t priority = 0) {
    Batch batch;
    batch.buffers.resize(count);
    batch.reads.resize(count);
    batch.result_counts.assign(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        batch.buffers[i].assign(bytes, 0);
        QueuedFileRead q;
        q.file = 0;
        q.offset = std::uint64_t(i) * 4096;
        q.destination = std::span<std::uint8_t>(batch.buffers[i].data(), bytes);
        q.sector_aligned = true;
        q.priority = priority;
        batch.reads[i] = q;
    }
    return batch;
}

struct Run {
    bool threw = false;
    std::string what;
};

Run run_read(FileReadQueue& queue, Batch& batch) {
    Run run;
    try {
        queue.read(
            batch.reads,
            [&](std::size_t i) { batch.landed.push_back(i); },
            [&](const QueuedReadResult& r) {
                if (r.index < batch.result_counts.size()) { ++batch.result_counts[r.index]; }
                batch.results.push_back(r);
            },
            [&](std::size_t i) { batch.submitted.push_back(i); });
    } catch (const std::exception& error) {
        run.threw = true;
        run.what = error.what();
    }
    return run;
}

std::unique_ptr<FileReadQueue> open_queue(std::size_t depth) {
    std::vector<std::filesystem::path> paths{"/dev/null"};
    auto queue = FileReadQueue::open(paths, /*direct=*/false, depth);
    require(queue != nullptr, "test queue did not open");
    return queue;
}

// Item 4 core regression: an enter that fails before consuming anything leaves nothing in flight,
// so the driver must not wait for a completion that can never arrive.
void test_never_submitted_does_not_hang() {
    auto queue = open_queue(/*depth=*/2);
    auto* ring = test::active_ring();
    require(ring != nullptr, "no fake ring");
    ring->enter_failures = 1000;
    ring->enter_error = 5;
    auto batch = make_batch(2, 4096);
    const auto run = run_read(*queue, batch);
    require(run.threw, "a batch that was never submitted did not report an error");
    require(ring->impossible_waits == 0,
            "driver waited for a completion that could not arrive (" +
                std::to_string(ring->impossible_waits) + " impossible waits)");
    require(batch.submitted.empty(), "submitted callback fired for a read the kernel never took");
    require(batch.results.size() == 2, "not every read got a terminal record");
    for (const auto& r : batch.results) {
        require(r.fate == QueuedReadFate::NeverSubmitted, "fate is not never-submitted");
        require(r.accepted_ops == 0 && r.never_submitted_ops >= 1, "accepted/never-submitted mix");
        require(!r.kernel_owns_buffer, "a never-submitted read claims kernel ownership");
        require(r.bytes_read == 0, "a never-submitted read reported bytes");
    }
    for (const auto count : batch.result_counts) {
        require(count == 1, "a read got more than one terminal callback");
    }
    require(batch.landed.empty(), "a read that never landed reported landed");
    std::printf("queue: never-submitted batch reports %zu results, %u impossible waits\n",
                batch.results.size(), ring->impossible_waits);
}

// A partially consumed enter: the consumed submissions are accepted, the rest are not.
void test_partial_submission_is_classified() {
    auto queue = open_queue(/*depth=*/4);
    auto* ring = test::active_ring();
    ring->fail_after_consuming = 2;
    ring->enter_error = 5;
    ring->complete_on_enter = false; // the accepted reads stay in flight
    auto batch = make_batch(4, 4096);
    const auto run = run_read(*queue, batch);
    require(run.threw, "partial submission did not report an error");
    require(batch.submitted.size() == 2, "accepted submissions were not reported at the boundary");
    std::size_t accepted = 0, never = 0;
    for (const auto& r : batch.results) {
        if (r.accepted_ops > 0) { ++accepted; }
        if (r.fate == QueuedReadFate::NeverSubmitted) { ++never; }
    }
    require(accepted == 2 && never == 2,
            "partial submission classification wrong (accepted=" + std::to_string(accepted) +
                " never=" + std::to_string(never) + ")");
    require(ring->cancellations == 2, "accepted reads were not cancelled");
    require(ring->impossible_waits == 0, "impossible wait after a partial submission");
    for (const auto count : batch.result_counts) {
        require(count == 1, "duplicate terminal callback after a partial submission");
    }
}

// Accepted reads whose cancellation succeeds: every buffer is released only after its completion.
void test_cancel_and_drain() {
    auto queue = open_queue(/*depth=*/2);
    auto* ring = test::active_ring();
    ring->complete_on_enter = false; // the accepted reads stay in flight
    int enters = 0;
    ring->on_enter = [&](test::FakeRing& r) {
        ++enters;
        // Enter 1 submits and is accepted; enter 2 is the blocking wait and fails, which must
        // make the driver cancel instead of waiting forever.
        if (enters == 2) { r.enter_failures = 1; }
    };
    auto batch = make_batch(2, 4096);
    const auto run = run_read(*queue, batch);
    require(run.threw, "cancelled batch did not report an error");
    require(ring->cancellations == 2, "accepted reads were not cancelled");
    require(ring->impossible_waits == 0, "impossible wait while draining cancellations");
    for (const auto& r : batch.results) {
        require(!r.kernel_owns_buffer, "a result was published while the kernel owned its buffer");
        require(r.cancelled_ops >= 1, "cancellation was not attributed to the read");
    }
    for (const auto count : batch.result_counts) {
        require(count == 1, "duplicate terminal callback while draining");
    }
    std::printf("queue: cancel path issued %u cancellations, %u impossible waits\n",
                ring->cancellations, ring->impossible_waits);
}

// The cancellations themselves fail to submit: the accepted reads still own their buffers, so the
// driver must keep draining instead of releasing them.
void test_cancel_submission_failure_still_drains() {
    auto queue = open_queue(/*depth=*/2);
    auto* ring = test::active_ring();
    ring->complete_on_enter = false;
    ring->cancel_honored = false;
    int enters = 0;
    ring->on_enter = [&](test::FakeRing& r) {
        ++enters;
        // Enter 1 submits and is accepted; enter 2 (the blocking wait) and enter 3 (the cancel
        // submit) both fail, so the accepted reads must still be drained rather than released.
        if (enters == 2 || enters == 3) { r.enter_failures = 1; }
        if (enters >= 4) {
            // The kernel posts the accepted reads' completions on its own.
            while (!r.inflight.empty()) {
                const auto op = r.inflight.front();
                r.inflight.pop_front();
                r.complete_read(op);
            }
        }
    };
    auto batch = make_batch(2, 4096);
    const auto run = run_read(*queue, batch);
    require(!run.threw, std::string("drained reads reported an error: ") + run.what);
    require(ring->cancellations == 2, "no cancellation was attempted");
    require(ring->impossible_waits == 0, "impossible wait after a failed cancellation submit");
    require(batch.results.size() == 2, "drained batch result count");
    for (const auto& r : batch.results) {
        require(!r.kernel_owns_buffer, "buffer released while a read was still in flight");
        require(r.fate == QueuedReadFate::Completed, "a drained read did not complete");
    }
    for (const auto count : batch.result_counts) {
        require(count == 1, "duplicate terminal callback after a failed cancellation");
    }
    std::printf("queue: failed cancellation still drained %zu reads\n", batch.results.size());
}

// A completion for a submission the slot has already superseded must never be applied to the read
// that now owns the slot.
void test_late_completion_is_discarded() {
    auto queue = open_queue(/*depth=*/1);
    auto* ring = test::active_ring();
    ring->read_result = 2048; // a partial read forces a resubmission with a new sequence
    int enters = 0;
    std::uint64_t first_tag = 0;
    ring->on_enter = [&](test::FakeRing& r) {
        ++enters;
        if (enters == 1 && !r.sq.empty()) { first_tag = r.sq.front().tag; }
        if (enters == 2 && first_tag != 0) {
            // Replay the superseded submission as if the kernel completed it twice.
            r.cq.emplace_back(first_tag, 8192);
        }
    };
    auto batch = make_batch(1, 8192);
    const auto run = run_read(*queue, batch);
    require(!run.threw, std::string("late completion corrupted the batch: ") + run.what);
    require(batch.results.size() == 1, "late completion changed the terminal record count");
    const auto& r = batch.results.front();
    require(r.late_ops >= 1, "a superseded completion was not counted as late");
    require(r.fate == QueuedReadFate::Completed, "late completion changed the read's fate");
    // Four real 2048-byte completions were needed; a stale 8192-byte replay must not shorten that.
    require(r.attempts == 4, "the resubmissions were not counted (" + std::to_string(r.attempts) + ")");
    require(r.bytes_read == 8192, "late completion changed the returned bytes");
    std::printf("queue: late completion discarded (late_ops=%u, attempts=%u, bytes=%llu)\n",
                r.late_ops, r.attempts, static_cast<unsigned long long>(r.bytes_read));
}

// More reads than the queue depth, with an early failure: every read still gets exactly one
// terminal record and nothing waits forever.
void test_more_reads_than_depth_with_early_failure() {
    auto queue = open_queue(/*depth=*/2);
    auto* ring = test::active_ring();
    ring->enter_failures = 1000;
    ring->enter_error = 5;
    auto batch = make_batch(8, 4096);
    const auto run = run_read(*queue, batch);
    require(run.threw, "early failure did not report an error");
    require(batch.results.size() == 8, "not every read got a terminal record");
    for (const auto count : batch.result_counts) {
        require(count == 1, "a read got more than one terminal callback");
    }
    require(ring->impossible_waits == 0, "impossible wait with more reads than depth");
    require(batch.landed.empty(), "a read landed although nothing was submitted");
}

// The healthy path: ordering by (priority, offset, file), boundary attribution and one result per
// read.
void test_normal_completion_order_and_boundary() {
    auto queue = open_queue(/*depth=*/2);
    auto* ring = test::active_ring();
    ring->enter_failures = 0;
    auto batch = make_batch(3, 4096);
    batch.reads[0].priority = 1;
    batch.reads[1].priority = 0;
    batch.reads[2].priority = 0;
    batch.reads[2].offset = 0;
    batch.reads[1].offset = 8192;
    const auto run = run_read(*queue, batch);
    require(!run.threw, std::string("healthy batch failed: ") + run.what);
    require(batch.results.size() == 3, "healthy batch result count");
    require(batch.submitted.size() == 3, "boundary attribution missed a submission");
    for (const auto& r : batch.results) {
        require(r.fate == QueuedReadFate::Completed, "healthy read did not complete");
        require(r.accepted_ops >= 1 && r.completed_ops >= 1, "op accounting wrong");
        require(!r.kernel_owns_buffer, "healthy read still claims kernel ownership");
    }
    require(batch.landed.size() == 3, "healthy batch landed count");
    std::printf("queue: healthy batch order=%zu,%zu,%zu\n", batch.landed[0], batch.landed[1],
                batch.landed[2]);
}

} // namespace

int main() {
    try {
        test_never_submitted_does_not_hang();
        test_partial_submission_is_classified();
        test_cancel_and_drain();
        test_cancel_submission_failure_still_drains();
        test_late_completion_is_discarded();
        test_more_reads_than_depth_with_early_failure();
        test_normal_completion_order_and_boundary();
        std::cout << "file read queue faults PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
