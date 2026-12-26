// T4.3: incremental readiness through the EXACT shared production early-seal helper and the real
// FileReadQueue driver (compiled with the deterministic test ring backend).
//
// Both ExpertDelivery::Impl::xport_try_seal() and this fixture call the exact same portable
// helpers in core/expert_transport.h (`try_early_seal_projection` and
// `queue_projection_zero_tails`). Positive assertions here MUST fail under T4.2's broken ordering
// (`projection_sealable` before `queue_projection_zero_tails`), where any positive
// `expected_padding_bytes` blocks early zero-tail queueing and early sealing.

#include "core/expert_transport.h"
#include "core/file_read_queue.h"
#include "core/file_read_queue_test_backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::transport;

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

// Ordered copy stream recorder: captures the exact operation order and executes host-side
// zero-tail clears so tail byte contents are also verified.
struct StreamRecorder {
    std::vector<std::string> ops;

    void visibility(const std::string& tag) { ops.push_back("vis:" + tag); }
    void copy(const std::string& tag) { ops.push_back("copy:" + tag); }
    void zero(const std::string& tag, void* target, std::uint64_t bytes) {
        ops.push_back("zero:" + tag);
        if (target != nullptr && bytes > 0) {
            std::memset(target, 0, static_cast<std::size_t>(bytes));
        }
    }
    void fence(const std::string& tag) { ops.push_back("fence:" + tag); }

    [[nodiscard]] std::size_t count_of(const std::string& op) const {
        return static_cast<std::size_t>(std::count(ops.begin(), ops.end(), op));
    }
    [[nodiscard]] std::size_t first_index_of(const std::string& op) const {
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (ops[i] == op) { return i; }
        }
        return ops.size();
    }
    [[nodiscard]] std::size_t last_index_of(const std::string& op) const {
        for (std::size_t i = ops.size(); i > 0; --i) {
            if (ops[i - 1] == op) { return i - 1; }
        }
        return ops.size();
    }
};

struct ProducerProjection {
    TransferKey key;
    std::string name;
    std::vector<std::uint8_t> destination;
    std::vector<std::uint8_t> tail_buffer;
    std::uint64_t expected_bytes = 0;
    std::uint64_t expected_payload = 0;
    std::uint64_t expected_padding = 0;
    std::uint64_t fence_id = 0;
    bool single_writer = true;
    DestinationRef destination_ref;
};

// Scenario 1: delayed unrelated read B + zero-tail projection A.
// Drives the exact shared `try_early_seal_projection` helper from the real FileReadQueue per-read
// callback. Proves copy:A -> copy:A -> zero:A -> fence:A -> copy:B -> fence:B, early device-ready
// publication while B is still outstanding and before read() returns, exact-once tail emission
// across repeated callback and final-flush opportunities, and actual tail zeroing.
void test_zero_tail_early_seal_before_delayed_read() {
    std::vector<std::filesystem::path> paths{"/dev/null"};
    auto queue = FileReadQueue::open(paths, /*direct=*/false, /*depth=*/4);
    require(queue != nullptr, "test queue did not open");
    auto* ring = test::active_ring();
    require(ring != nullptr, "no fake ring");

    CompletionTracker tracker;
    ProducerAdapter adapter(tracker, /*split_ready=*/true);
    StreamRecorder stream;
    std::vector<ProjectionReadyEvent> device_events;
    tracker.set_callbacks({}, [&](const ProjectionReadyEvent& ev) {
        device_events.push_back(ev);
    });

    const auto request = tracker.begin_request();
    require(request != 0, "request refused");

    ProducerProjection a;
    a.name = "A";
    a.key = TransferKey{request, 1, 3, 40, Projection::GateUp};
    a.destination.assign(8192, 0);
    a.tail_buffer.assign(1024, 0xA5); // larger earlier blob left non-zero tail bytes
    a.expected_bytes = 8192;
    a.expected_payload = 8192;
    a.expected_padding = 1024;
    a.fence_id = 51;
    a.destination_ref = DestinationRef{DestinationKind::Slot, 1, 1};

    ProducerProjection b;
    b.name = "B";
    b.key = TransferKey{request, 1, 3, 41, Projection::GateUp};
    b.destination.assign(4096, 0);
    b.expected_bytes = 4096;
    b.expected_payload = 4096;
    b.expected_padding = 0;
    b.fence_id = 52;
    b.destination_ref = DestinationRef{DestinationKind::Slot, 2, 1};

    std::map<TransferKey, ProducerProjection*> by_key{{a.key, &a}, {b.key, &b}};
    ZeroTailMap key_zeroes;
    key_zeroes[a.key].push_back(ZeroTailRange{a.tail_buffer.data(), a.expected_padding});

    for (auto* p : {&a, &b}) {
        tracker.declare(p->key, p->expected_bytes, /*table_required=*/true, p->destination_ref,
                        {}, p->expected_payload, p->expected_padding, p->single_writer);
        require(tracker.require_table_generation(p->key, 2), "require_table_generation failed");
        require(tracker.require_range_generation(p->key, 3), "require_range_generation failed");
    }

    // Ordered visibility uploaded on the same copy stream before any payload copy or fence
    // (mirrors ExpertDelivery::Impl::xport_upload_visibility).
    stream.visibility("table+ranges");
    tracker.mark_table_uploaded(3, 2);
    tracker.mark_range_visibility(3, 3);

    std::vector<QueuedFileRead> reads;
    std::vector<ProducerProjection*> read_owner;
    std::vector<std::uint64_t> read_token;
    auto add_read = [&](ProducerProjection& p, std::uint64_t offset, std::uint64_t bytes,
                        std::uint64_t destination_offset) {
        QueuedFileRead q;
        q.file = 0;
        q.offset = offset;
        q.destination = std::span<std::uint8_t>(p.destination.data() + destination_offset,
                                                static_cast<std::size_t>(bytes));
        q.sector_aligned = true;
        reads.push_back(q);
        read_owner.push_back(&p);
        RangeSpec spec;
        spec.bytes = bytes;
        spec.cover_bytes = bytes;
        spec.destination_offset = destination_offset;
        read_token.push_back(tracker.add_range(p.key, spec));
    };
    add_read(a, 0, 4096, 0);
    add_read(a, 4096, 4096, 4096);
    add_read(b, 8192, 4096, 0);

    // Withhold read B (offset 8192) until after A's reads land and A publishes early.
    ring->defer = [](const test::FakeOp& op) { return op.offset == 8192; };
    int enters = 0;
    bool b_released = false;
    std::size_t a_published_at = 0, b_released_at = 0, read_returned_at = 0;
    bool a_published = false;
    std::uint64_t unsealed_work_hits = 0;
    std::uint64_t early_seals = 0;
    std::size_t a_reads_completed = 0;

    ring->on_enter = [&](test::FakeRing& r) {
        ++enters;
        if (enters >= 3 && !b_released) {
            b_released = true;
            b_released_at = stream.ops.size();
            r.release_deferred();
        }
    };

    auto queue_zero_for = [&](const TransferKey& k) {
        return [&, k](void* target, std::uint64_t bytes) {
            stream.zero(by_key.at(k)->name, target, bytes);
        };
    };
    auto record_fence_for = [&](const TransferKey& k) -> bool {
        ProducerProjection& p = *by_key.at(k);
        stream.fence(p.name);
        if (!tracker.mark_device_submitted(k, p.fence_id)) { return false; }
        (void)tracker.mark_fence_signaled(p.fence_id, monotonic_ns());
        return true;
    };

    bool b_completed = false;
    queue->read(
        reads,
        [&](std::size_t i) {
            // Mirrors read_cold_striped::landed_cb (sub_landed H2D + xport_note_work).
            ProducerProjection& p = *read_owner[i];
            stream.copy(p.name);
            require(tracker.note_device_work(p.key, reads[i].destination.size(),
                                             DeviceWorkKind::Payload),
                    "payload note refused");
        },
        [&](const QueuedReadResult& res) {
            // Mirrors read_cold_striped::result_cb (complete_range + xport_try_seal).
            ProducerProjection& p = *read_owner[res.index];
            RangeCompletion rc;
            rc.bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.cover_bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.error = res.error;
            rc.completed_ns = monotonic_ns();
            (void)tracker.complete_range(read_token[res.index], rc);
            if (p.name == "A") { ++a_reads_completed; }
            if (p.name == "B") { b_completed = true; }

            const auto outcome = try_early_seal_projection(
                tracker, key_zeroes, p.key, /*early_seal_enabled=*/true, queue_zero_for(p.key),
                record_fence_for, [&]() { ++unsealed_work_hits; });
            if (p.name == "A" && a_reads_completed == 1) {
                require(outcome == EarlySealOutcome::NotEligible,
                        "A attempted early seal after only its first stripe");
                require(stream.count_of("zero:A") == 0,
                        "A queued zero tail before payload/host completion");
            }
            if (outcome == EarlySealOutcome::SealedAndFenced) {
                ++early_seals;
                if (p.name == "A" && !a_published) {
                    a_published = true;
                    a_published_at = stream.last_index_of("fence:A");
                    // Decisive assertion: A's device-ready event arrived while B is still in flight.
                    require(!ring->inflight.empty(),
                            "A published only after the delayed read B was released");
                    require(device_events.size() == 1 && device_events[0].key == a.key,
                            "A did not publish device_ready during its own callback");
                    // Repeated callback opportunity must NOT re-emit A's zero tail or fence.
                    const auto repeat = try_early_seal_projection(
                        tracker, key_zeroes, a.key, /*early_seal_enabled=*/true,
                        queue_zero_for(a.key), record_fence_for, [&]() { ++unsealed_work_hits; });
                    require(repeat == EarlySealOutcome::NotEligible,
                            "repeated callback re-sealed an already-sealed projection");
                    require(tracker.complete_range(read_token[res.index], rc) ==
                                CompletionOutcome::Duplicate,
                            "duplicate range callback was not rejected");
                }
            }
        },
        [&](std::size_t) {});
    read_returned_at = stream.ops.size();

    // Final-flush cleanup (mirrors flush_pieces tail): must emit 0 duplicate tails for A.
    for (const auto* p : {&a, &b}) {
        (void)queue_projection_zero_tails(tracker, key_zeroes, p->key, queue_zero_for(p->key),
                                          [&]() { ++unsealed_work_hits; });
    }
    require(tracker.finalize_all() == 0, "unexpected incomplete projections at finalize");

    require(a_published, "zero-tail projection A never published while delayed read B was pending");
    require(b_released, "delayed read B was never released");
    require(b_completed, "delayed read B never completed");
    require(early_seals == 2, "expected both A and B to seal early via shared helper");
    require(a_published_at < b_released_at,
            "A's readiness was observed only after delayed read B was released");
    require(a_published_at < read_returned_at,
            "A's readiness was observed only after read() returned");

    const auto vis_op = stream.first_index_of("vis:table+ranges");
    const auto a_copy_first = stream.first_index_of("copy:A");
    const auto a_copy_last = stream.last_index_of("copy:A");
    const auto a_zero = stream.first_index_of("zero:A");
    const auto a_fence = stream.first_index_of("fence:A");
    const auto b_copy = stream.first_index_of("copy:B");
    const auto b_fence = stream.first_index_of("fence:B");
    require(stream.count_of("copy:A") == 2, "expected two payload copies for A");
    require(stream.count_of("zero:A") == 1,
            "A's zero tail was omitted or duplicated across callback/final-flush");
    require(stream.count_of("fence:A") == 1, "A's fence was not recorded exactly once");
    require(vis_op < a_copy_first && a_copy_first < a_copy_last && a_copy_last < a_zero &&
                a_zero < a_fence && a_fence < b_copy && b_copy < b_fence,
            "ordered stream violated vis < copy:A < copy:A < zero:A < fence:A < copy:B < fence:B");

    for (const std::uint8_t byte : a.tail_buffer) {
        require(byte == 0, "A's zero tail buffer was not actually cleared");
    }
    require(unsealed_work_hits == 0, "unexpected post-seal work recorded");
    require(device_events.size() == 2, "both A and B must publish device readiness");
    require(device_events[0].key == a.key && device_events[0].device_ready,
            "first device-ready event is not A");
    require(device_events[0].table_generation == 2 && device_events[0].range_generation == 3,
            "A's device-ready event lost required visibility generations");
    require(adapter.poll_device().size() == 2, "ProducerAdapter did not expose both device events");
    require(tracker.footprint().live_ranges == 0, "ranges stayed live after batch");
    require(tracker.counters().failures == 0, "unexpected tracker failure");

    std::printf("zero-tail early seal: A fence=op %zu, B released=op %zu, read() returned=op %zu; "
                "zero:A=%zu stream=%zu ops\n",
                a_published_at, b_released_at, read_returned_at, stream.count_of("zero:A"),
                stream.ops.size());
}

// Scenario 2: no-padding early case (expected_padding == 0) with delayed read.
void test_no_padding_early_seal_before_delayed_read() {
    std::vector<std::filesystem::path> paths{"/dev/null"};
    auto queue = FileReadQueue::open(paths, /*direct=*/false, /*depth=*/4);
    require(queue != nullptr, "test queue did not open");
    auto* ring = test::active_ring();
    require(ring != nullptr, "no fake ring");

    CompletionTracker tracker;
    StreamRecorder stream;
    std::vector<ProjectionReadyEvent> device_events;
    tracker.set_callbacks({}, [&](const ProjectionReadyEvent& ev) {
        device_events.push_back(ev);
    });

    const auto request = tracker.begin_request();
    ProducerProjection c;
    c.name = "C";
    c.key = TransferKey{request, 1, 4, 10, Projection::GateUp};
    c.destination.assign(4096, 0);
    c.expected_bytes = 4096;
    c.expected_payload = 4096;
    c.expected_padding = 0;
    c.fence_id = 61;
    c.destination_ref = DestinationRef{DestinationKind::Slot, 3, 1};

    ProducerProjection d;
    d.name = "D";
    d.key = TransferKey{request, 1, 4, 11, Projection::Down};
    d.destination.assign(4096, 0);
    d.expected_bytes = 4096;
    d.expected_payload = 4096;
    d.expected_padding = 0;
    d.fence_id = 62;
    d.destination_ref = DestinationRef{DestinationKind::Slot, 4, 1};

    std::map<TransferKey, ProducerProjection*> by_key{{c.key, &c}, {d.key, &d}};
    ZeroTailMap key_zeroes;
    for (auto* p : {&c, &d}) {
        tracker.declare(p->key, p->expected_bytes, /*table_required=*/true, p->destination_ref,
                        {}, p->expected_payload, 0, true);
        tracker.require_table_generation(p->key, 1);
    }
    stream.visibility("table");
    tracker.mark_table_uploaded(4, 1);

    std::vector<QueuedFileRead> reads;
    std::vector<ProducerProjection*> read_owner;
    std::vector<std::uint64_t> read_token;
    auto add_read = [&](ProducerProjection& p, std::uint64_t offset) {
        QueuedFileRead q;
        q.file = 0;
        q.offset = offset;
        q.destination = std::span<std::uint8_t>(p.destination.data(), p.destination.size());
        q.sector_aligned = true;
        reads.push_back(q);
        read_owner.push_back(&p);
        RangeSpec spec;
        spec.bytes = p.expected_bytes;
        spec.cover_bytes = p.expected_bytes;
        spec.destination_offset = 0;
        read_token.push_back(tracker.add_range(p.key, spec));
    };
    add_read(c, 0);
    add_read(d, 4096);

    ring->defer = [](const test::FakeOp& op) { return op.offset == 4096; };
    int enters = 0;
    bool d_released = false;
    bool c_published = false;
    std::size_t c_published_at = 0, d_released_at = 0;
    ring->on_enter = [&](test::FakeRing& r) {
        ++enters;
        if (enters >= 2 && !d_released) {
            d_released = true;
            d_released_at = stream.ops.size();
            r.release_deferred();
        }
    };

    queue->read(
        reads,
        [&](std::size_t i) {
            ProducerProjection& p = *read_owner[i];
            stream.copy(p.name);
            require(tracker.note_device_work(p.key, reads[i].destination.size(),
                                             DeviceWorkKind::Payload),
                    "no-padding payload note refused");
        },
        [&](const QueuedReadResult& res) {
            ProducerProjection& p = *read_owner[res.index];
            RangeCompletion rc{res.bytes_read, res.bytes_read, res.error, false, monotonic_ns()};
            (void)tracker.complete_range(read_token[res.index], rc);
            const auto outcome = try_early_seal_projection(
                tracker, key_zeroes, p.key, /*early_seal_enabled=*/true,
                [&](void* target, std::uint64_t bytes) { stream.zero(p.name, target, bytes); },
                [&](const TransferKey& k) {
                    ProducerProjection& own = *by_key.at(k);
                    stream.fence(own.name);
                    if (!tracker.mark_device_submitted(k, own.fence_id)) { return false; }
                    (void)tracker.mark_fence_signaled(own.fence_id, monotonic_ns());
                    return true;
                },
                []() { require(false, "unexpected unsealed work in no-padding test"); });
            require(outcome == EarlySealOutcome::SealedAndFenced,
                    "no-padding projection failed to seal early");
            if (p.name == "C") {
                c_published = true;
                c_published_at = stream.last_index_of("fence:C");
                require(!ring->inflight.empty(), "C published only after delayed D completed");
            }
        },
        [&](std::size_t) {});

    const std::size_t read_returned_at = stream.ops.size();
    require(c_published && d_released, "no-padding early case did not complete");
    require(c_published_at < d_released_at && c_published_at < read_returned_at,
            "no-padding projection did not publish before delayed read");
    require(stream.count_of("zero:C") == 0, "spurious zero emitted for no-padding projection");
    require(stream.first_index_of("copy:C") < stream.first_index_of("fence:C") &&
                stream.first_index_of("fence:C") < stream.first_index_of("copy:D"),
            "no-padding stream order wrong");
    require(device_events.size() == 2 && device_events[0].key == c.key,
            "no-padding device events wrong");
    std::printf("no-padding early seal: C fence=op %zu, D released=op %zu, read() returned=op %zu\n",
                c_published_at, d_released_at, read_returned_at);
}

// Scenario 3: multi-writer projection keeps final-flush fallback (never queues tails or seals
// early during callbacks; emits zero tail exactly once at final flush and publishes there).
void test_multi_writer_final_fallback() {
    std::vector<std::filesystem::path> paths{"/dev/null"};
    auto queue = FileReadQueue::open(paths, /*direct=*/false, /*depth=*/4);
    require(queue != nullptr, "test queue did not open");
    auto* ring = test::active_ring();
    require(ring != nullptr, "no fake ring");

    CompletionTracker tracker;
    StreamRecorder stream;
    std::vector<ProjectionReadyEvent> device_events;
    tracker.set_callbacks({}, [&](const ProjectionReadyEvent& ev) {
        device_events.push_back(ev);
    });

    const auto request = tracker.begin_request();
    ProducerProjection m;
    m.name = "M";
    m.key = TransferKey{request, 1, 5, 20, Projection::GateUp};
    m.destination.assign(4096, 0);
    m.tail_buffer.assign(512, 0xA5);
    m.expected_bytes = 4096;
    m.expected_payload = 4096;
    m.expected_padding = 512;
    m.fence_id = 71;
    m.single_writer = false; // multi-writer destination: must NOT seal early
    m.destination_ref = DestinationRef{DestinationKind::Slot, 5, 1};

    ProducerProjection d;
    d.name = "D";
    d.key = TransferKey{request, 1, 5, 21, Projection::GateUp};
    d.destination.assign(4096, 0);
    d.expected_bytes = 4096;
    d.expected_payload = 4096;
    d.expected_padding = 0;
    d.fence_id = 72;
    d.single_writer = true;
    d.destination_ref = DestinationRef{DestinationKind::Slot, 6, 1};

    ZeroTailMap key_zeroes;
    // Even if key_zeroes holds a tail for M, try_early_seal_projection MUST NOT emit it early
    // because single_writer == false.
    key_zeroes[m.key].push_back(ZeroTailRange{m.tail_buffer.data(), m.expected_padding});

    tracker.declare(m.key, m.expected_bytes, true, m.destination_ref, {}, m.expected_payload,
                    m.expected_padding, /*single_writer=*/false);
    tracker.declare(d.key, d.expected_bytes, true, d.destination_ref, {}, d.expected_payload, 0,
                    /*single_writer=*/true);
    tracker.require_table_generation(m.key, 1);
    tracker.require_table_generation(d.key, 1);
    tracker.mark_table_uploaded(5, 1);

    std::vector<QueuedFileRead> reads;
    std::vector<ProducerProjection*> read_owner;
    std::vector<std::uint64_t> read_token;
    auto add_read = [&](ProducerProjection& p, std::uint64_t offset) {
        QueuedFileRead q;
        q.file = 0;
        q.offset = offset;
        q.destination = std::span<std::uint8_t>(p.destination.data(), p.destination.size());
        q.sector_aligned = true;
        reads.push_back(q);
        read_owner.push_back(&p);
        read_token.push_back(
            tracker.add_range(p.key, RangeSpec{0, 0, 0, 0, p.expected_bytes, 0, p.expected_bytes,
                                               false, false, false, 0}));
    };
    add_read(m, 0);
    add_read(d, 4096);

    ring->defer = [](const test::FakeOp& op) { return op.offset == 4096; };
    int enters = 0;
    ring->on_enter = [&](test::FakeRing& r) {
        if (++enters >= 2) { r.release_deferred(); }
    };

    queue->read(
        reads,
        [&](std::size_t i) {
            ProducerProjection& p = *read_owner[i];
            stream.copy(p.name);
            require(tracker.note_device_work(p.key, reads[i].destination.size(),
                                             DeviceWorkKind::Payload),
                    "multi-writer payload note refused");
        },
        [&](const QueuedReadResult& res) {
            ProducerProjection& p = *read_owner[res.index];
            RangeCompletion rc{res.bytes_read, res.bytes_read, res.error, false, monotonic_ns()};
            (void)tracker.complete_range(read_token[res.index], rc);
            const auto outcome = try_early_seal_projection(
                tracker, key_zeroes, p.key, /*early_seal_enabled=*/true,
                [&](void* target, std::uint64_t bytes) { stream.zero(p.name, target, bytes); },
                [&](const TransferKey& k) {
                    stream.fence(p.name);
                    if (!tracker.mark_device_submitted(k, p.fence_id)) { return false; }
                    (void)tracker.mark_fence_signaled(p.fence_id, monotonic_ns());
                    return true;
                },
                []() { require(false, "unexpected unsealed work in multi-writer test"); });
            if (p.name == "M") {
                require(outcome == EarlySealOutcome::NotEligible,
                        "multi-writer destination was sealed early");
                require(stream.count_of("zero:M") == 0,
                        "multi-writer zero tail was queued early");
                require(!tracker.state(m.key).sealed, "multi-writer marked sealed early");
            } else {
                require(outcome == EarlySealOutcome::SealedAndFenced,
                        "single-writer sibling failed early seal");
            }
        },
        [&](std::size_t) {});

    const std::size_t read_returned_at = stream.ops.size();
    require(stream.count_of("zero:M") == 0, "multi-writer tail ran before final flush");
    require(device_events.size() == 1 && device_events[0].key == d.key,
            "multi-writer published before final flush");

    // Final-flush fallback queues remaining tails once, seals M, records fence, and publishes.
    const auto tail_bytes = queue_projection_zero_tails(
        tracker, key_zeroes, m.key,
        [&](void* target, std::uint64_t bytes) { stream.zero("M", target, bytes); },
        []() { require(false, "unexpected unsealed work at final flush"); });
    require(tail_bytes == 512, "final-flush fallback omitted multi-writer tail");
    // Second drain must emit nothing (no duplicate tails).
    require(queue_projection_zero_tails(
                tracker, key_zeroes, m.key,
                [&](void* target, std::uint64_t bytes) { stream.zero("M", target, bytes); },
                []() { require(false, "duplicate drain touched sealed state"); }) == 0,
            "final-flush fallback duplicated multi-writer tail");
    require(tracker.seal_device_work(m.key), "final-flush seal refused multi-writer");
    stream.fence("M");
    require(tracker.mark_device_submitted(m.key, m.fence_id), "multi-writer fence attach refused");
    require(tracker.mark_fence_signaled(m.fence_id, monotonic_ns()) == 1,
            "multi-writer failed to publish at final flush");

    require(stream.count_of("zero:M") == 1, "multi-writer zero tail count != 1");
    require(stream.first_index_of("zero:M") >= read_returned_at,
            "multi-writer zero tail did not stay at final flush");
    require(stream.first_index_of("zero:M") < stream.first_index_of("fence:M"),
            "multi-writer zero tail not ordered before final fence");
    for (const std::uint8_t byte : m.tail_buffer) {
        require(byte == 0, "multi-writer tail buffer not cleared");
    }
    require(device_events.size() == 2 && device_events[1].key == m.key,
            "multi-writer did not publish at final flush");
    std::printf("multi-writer fallback: M zero=op %zu, M fence=op %zu, read() returned=op %zu\n",
                stream.first_index_of("zero:M"), stream.first_index_of("fence:M"), read_returned_at);
}

// Scenario 4: later-work rejection, ineligible projections (failed / cancelled / incomplete tail /
// unstable Scratch destination), and missing visibility gating.
void test_ineligible_visibility_and_later_work_rejection() {
    // 4a. Failed read via FakeRing (0-byte EOF error): try_early_seal_projection MUST NOT queue
    // zero tails or fence.
    {
        std::vector<std::filesystem::path> paths{"/dev/null"};
        auto queue = FileReadQueue::open(paths, /*direct=*/false, /*depth=*/2);
        auto* ring = test::active_ring();
        ring->read_result = 0; // kernel returns 0 bytes (unexpected EOF -> FileReadError)
        CompletionTracker tracker;
        const auto req = tracker.begin_request();
        const TransferKey k{req, 1, 6, 1, Projection::GateUp};
        std::vector<std::uint8_t> buf(4096, 0), tail(512, 0xA5);
        tracker.declare(k, 4096, false, DestinationRef{DestinationKind::Slot, 1, 1}, {}, 4096, 512,
                        true);
        const auto tok =
            tracker.add_range(k, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, false, 0});
        ZeroTailMap key_zeroes;
        key_zeroes[k].push_back(ZeroTailRange{tail.data(), 512});
        std::size_t zeros_emitted = 0, fences_emitted = 0;
        QueuedFileRead q;
        q.file = 0;
        q.offset = 0;
        q.destination = buf;
        q.sector_aligned = true;
        bool threw = false;
        try {
            queue->read(
                std::span<const QueuedFileRead>(&q, 1),
                [&](std::size_t) { tracker.note_device_work(k, 4096, DeviceWorkKind::Payload); },
                [&](const QueuedReadResult& res) {
                    RangeCompletion rc{0, 0, res.error != 0 ? res.error : -1, false, monotonic_ns()};
                    (void)tracker.complete_range(tok, rc);
                    const auto out = try_early_seal_projection(
                        tracker, key_zeroes, k, true,
                        [&](void*, std::uint64_t) { ++zeros_emitted; },
                        [&](const TransferKey&) { ++fences_emitted; return true; }, []() {});
                    require(out == EarlySealOutcome::NotEligible,
                            "failed projection accepted by early seal");
                },
                [&](std::size_t) {});
        } catch (const FileReadError&) {
            threw = true;
        }
        require(threw, "injected EIO did not throw from queue");
        require(zeros_emitted == 0 && fences_emitted == 0,
                "failed projection emitted zero tail or fence");
        require(tail[0] == 0xA5, "failed projection cleared tail buffer");
    }

    // 4b. Cancelled, unstable Scratch, partial-padding, later-work rejection, and missing visibility.
    CompletionTracker tracker;
    const auto req = tracker.begin_request();

    // Cancelled projection: must not queue zero tail or seal.
    {
        const TransferKey k{req, 1, 6, 2, Projection::GateUp};
        tracker.declare(k, 4096, false, DestinationRef{DestinationKind::Slot, 2, 1}, {}, 4096, 512,
                        true);
        (void)tracker.add_range(k, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(k, 4096, DeviceWorkKind::Payload), "payload note");
        require(tracker.cancel_projection(k), "cancel failed");
        ZeroTailMap kz;
        kz[k].push_back(ZeroTailRange{nullptr, 512});
        std::size_t zeros = 0, fences = 0;
        const auto out = try_early_seal_projection(
            tracker, kz, k, true, [&](void*, std::uint64_t) { ++zeros; },
            [&](const TransferKey&) { ++fences; return true; }, []() {});
        require(out == EarlySealOutcome::NotEligible && zeros == 0 && fences == 0,
                "cancelled projection queued tails or sealed");
    }

    // Unstable Scratch destination: must not queue zero tail or seal early.
    {
        const TransferKey k{req, 0, 6, 3, Projection::GateUp};
        tracker.declare(k, 4096, false, DestinationRef{DestinationKind::Scratch, 3, 0}, {}, 4096,
                        512, true);
        (void)tracker.add_range(k, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(k, 4096, DeviceWorkKind::Payload), "payload note");
        ZeroTailMap kz;
        kz[k].push_back(ZeroTailRange{nullptr, 512});
        std::size_t zeros = 0, fences = 0;
        const auto out = try_early_seal_projection(
            tracker, kz, k, true, [&](void*, std::uint64_t) { ++zeros; },
            [&](const TransferKey&) { ++fences; return true; }, []() {});
        require(out == EarlySealOutcome::NotEligible && zeros == 0 && fences == 0,
                "Scratch destination queued tails or sealed early");
    }

    // Incomplete declared padding (expected 1024, only 512 queued): must NOT seal or fence.
    {
        const TransferKey k{req, 1, 6, 4, Projection::GateUp};
        tracker.declare(k, 4096, false, DestinationRef{DestinationKind::Slot, 4, 1}, {}, 4096,
                        1024, true);
        (void)tracker.add_range(k, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(k, 4096, DeviceWorkKind::Payload), "payload note");
        ZeroTailMap kz;
        kz[k].push_back(ZeroTailRange{nullptr, 512});
        std::size_t fences = 0;
        const auto out = try_early_seal_projection(
            tracker, kz, k, true, [](void*, std::uint64_t) {},
            [&](const TransferKey&) { ++fences; return true; }, []() {});
        require(out == EarlySealOutcome::IncompleteWork && fences == 0 && !tracker.state(k).sealed,
                "incomplete zero tail still sealed or fenced");
    }

    // Later-work rejection: post-seal note_device_work withdraws device publication.
    {
        const TransferKey k{req, 1, 6, 5, Projection::GateUp};
        tracker.declare(k, 4096, false, DestinationRef{DestinationKind::Slot, 5, 1}, {}, 4096, 512,
                        true);
        (void)tracker.add_range(k, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(k, 4096, DeviceWorkKind::Payload), "payload note");
        ZeroTailMap kz;
        kz[k].push_back(ZeroTailRange{nullptr, 512});
        const auto out = try_early_seal_projection(
            tracker, kz, k, true, [](void*, std::uint64_t) {},
            [&](const TransferKey& key) { return tracker.mark_device_submitted(key, 81); },
            []() {});
        require(out == EarlySealOutcome::SealedAndFenced, "expected early seal before later work");
        // Later work touches the already-sealed destination before the fence signals.
        require(!tracker.note_device_work(k, 256, DeviceWorkKind::Payload),
                "post-seal work was accepted");
        require(tracker.state(k).unsealed_work, "unsealed_work flag not set");
        require(tracker.mark_fence_signaled(81, monotonic_ns()) == 0,
                "device readiness published despite post-seal later work");
        require(!tracker.state(k).device_ready, "later-work projection became device_ready");
    }

    // Missing table and lent-range visibility blocks publication even after early seal + fence.
    {
        const TransferKey k{req, 1, 7, 6, Projection::GateUp};
        tracker.declare(k, 4096, true, DestinationRef{DestinationKind::Lent, 2, 1}, {}, 4096, 512,
                        true);
        require(tracker.require_table_generation(k, 4), "require table gen");
        require(tracker.require_range_generation(k, 5), "require range gen");
        (void)tracker.add_range(k, RangeSpec{0, 0, 0, 0, 4096, 0, 4096, false, false, true, 0});
        require(tracker.note_device_work(k, 4096, DeviceWorkKind::Payload), "payload note");
        ZeroTailMap kz;
        kz[k].push_back(ZeroTailRange{nullptr, 512});
        const auto out = try_early_seal_projection(
            tracker, kz, k, true, [](void*, std::uint64_t) {},
            [&](const TransferKey& key) { return tracker.mark_device_submitted(key, 82); },
            []() {});
        require(out == EarlySealOutcome::SealedAndFenced, "expected early seal");
        require(tracker.mark_fence_signaled(82, monotonic_ns()) == 0,
                "published before table and range visibility uploads");
        require(tracker.mark_table_uploaded(7, 4) == 0,
                "published before lent-range visibility upload");
        require(tracker.mark_range_visibility(7, 5) == 1,
                "did not publish once both table and lent-range visibility uploaded");
    }

    std::printf("ineligible/visibility/later-work checks: PASS\n");
}

// Scenario 5: default-off whole-wait control (early_seal_enabled == false, split_ready == false).
// No early zero tails, no early seals, no fences, no device-ready events; M4 tail order preserved.
void test_default_off_whole_wait_control() {
    std::vector<std::filesystem::path> paths{"/dev/null"};
    auto queue = FileReadQueue::open(paths, /*direct=*/false, /*depth=*/4);
    require(queue != nullptr, "test queue did not open");
    auto* ring = test::active_ring();
    require(ring != nullptr, "no fake ring");

    CompletionTracker tracker;
    ProducerAdapter adapter(tracker, /*split_ready=*/false);
    StreamRecorder stream;
    const auto request = tracker.begin_request();

    ProducerProjection a;
    a.name = "A";
    a.key = TransferKey{request, 1, 8, 1, Projection::GateUp};
    a.destination.assign(4096, 0);
    a.tail_buffer.assign(1024, 0xA5);
    a.expected_bytes = 4096;
    a.expected_payload = 4096;
    a.expected_padding = 1024;
    a.destination_ref = DestinationRef{DestinationKind::Slot, 1, 1};

    ProducerProjection b;
    b.name = "B";
    b.key = TransferKey{request, 1, 8, 2, Projection::GateUp};
    b.destination.assign(4096, 0);
    b.expected_bytes = 4096;
    b.expected_payload = 4096;
    b.expected_padding = 0;
    b.destination_ref = DestinationRef{DestinationKind::Slot, 2, 1};

    // With default-off, zeroes stay in tail order (not early-sealed) just like flush_pieces.
    ZeroTailMap key_zeroes;
    std::vector<std::pair<TransferKey, ZeroTailRange>> tail_zeroes{
        {a.key, ZeroTailRange{a.tail_buffer.data(), a.expected_padding}}};

    tracker.declare(a.key, a.expected_bytes, /*table_required=*/false, a.destination_ref, {},
                    a.expected_payload, a.expected_padding, true);
    tracker.declare(b.key, b.expected_bytes, /*table_required=*/false, b.destination_ref, {},
                    b.expected_payload, 0, true);

    std::vector<QueuedFileRead> reads;
    std::vector<ProducerProjection*> read_owner;
    std::vector<std::uint64_t> read_token;
    auto add_read = [&](ProducerProjection& p, std::uint64_t offset) {
        QueuedFileRead q;
        q.file = 0;
        q.offset = offset;
        q.destination = std::span<std::uint8_t>(p.destination.data(), p.destination.size());
        q.sector_aligned = true;
        reads.push_back(q);
        read_owner.push_back(&p);
        read_token.push_back(
            tracker.add_range(p.key, RangeSpec{0, 0, 0, 0, p.expected_bytes, 0, p.expected_bytes,
                                               false, false, false, 0}));
    };
    add_read(a, 0);
    add_read(b, 4096);

    ring->defer = [](const test::FakeOp& op) { return op.offset == 4096; };
    int enters = 0;
    ring->on_enter = [&](test::FakeRing& r) {
        if (++enters >= 2) { r.release_deferred(); }
    };

    std::size_t fences_recorded = 0;
    queue->read(
        reads,
        [&](std::size_t i) {
            ProducerProjection& p = *read_owner[i];
            stream.copy(p.name);
            require(tracker.note_device_work(p.key, reads[i].destination.size(),
                                             DeviceWorkKind::Payload),
                    "default-off payload note refused");
        },
        [&](const QueuedReadResult& res) {
            ProducerProjection& p = *read_owner[res.index];
            RangeCompletion rc{res.bytes_read, res.bytes_read, res.error, false, monotonic_ns()};
            (void)tracker.complete_range(read_token[res.index], rc);
            const auto out = try_early_seal_projection(
                tracker, key_zeroes, p.key, /*early_seal_enabled=*/false,
                [&](void* target, std::uint64_t bytes) { stream.zero(p.name, target, bytes); },
                [&](const TransferKey&) { ++fences_recorded; return true; },
                []() { require(false, "unexpected unsealed work in default-off"); });
            require(out == EarlySealOutcome::Disabled,
                    "default-off path did not return Disabled");
        },
        [&](std::size_t) {});

    const std::size_t read_returned_at = stream.ops.size();
    require(stream.count_of("zero:A") == 0, "default-off queued zero tail early");
    require(fences_recorded == 0, "default-off recorded an early fence");
    require(!tracker.state(a.key).sealed && !tracker.state(b.key).sealed,
            "default-off sealed during read()");

    // M4 tail zeroing runs after read() returns, in original order (after copy:B).
    for (const auto& [key, zr] : tail_zeroes) {
        stream.zero("A", zr.target, zr.bytes);
        require(tracker.note_device_work(key, zr.bytes, DeviceWorkKind::Padding),
                "default-off tail padding note refused");
    }
    require(tracker.finalize_all() == 0, "default-off finalize_all failed");
    require(tracker.seal_device_work(a.key) && tracker.seal_device_work(b.key),
            "default-off tail seal failed");

    require(stream.count_of("zero:A") == 1, "default-off tail zero count != 1");
    require(stream.first_index_of("zero:A") >= read_returned_at,
            "default-off zero tail did not stay after read()");
    require(stream.first_index_of("copy:B") < stream.first_index_of("zero:A"),
            "default-off did not preserve M4 tail order after B's copy");
    for (const std::uint8_t byte : a.tail_buffer) {
        require(byte == 0, "default-off tail buffer not cleared");
    }
    require(!adapter.split_ready(), "default-off adapter reported split_ready");
    require(adapter.poll_device().empty(), "default-off adapter emitted device events");
    require(adapter.poll_host().size() == 2, "default-off host events missing");
    require(tracker.footprint().live_ranges == 0, "default-off left live ranges");
    std::printf("default-off whole-wait: copy:B=op %zu, zero:A=op %zu, read() returned=op %zu; "
                "fences=%zu\n",
                stream.first_index_of("copy:B"), stream.first_index_of("zero:A"), read_returned_at,
                fences_recorded);
}

int run() {
    test_zero_tail_early_seal_before_delayed_read();
    test_no_padding_early_seal_before_delayed_read();
    test_multi_writer_final_fallback();
    test_ineligible_visibility_and_later_work_rejection();
    test_default_off_whole_wait_control();
    std::cout << "incremental readiness PASS\n";
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
