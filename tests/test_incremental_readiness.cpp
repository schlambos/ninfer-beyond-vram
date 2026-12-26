// T4.2 item 1 and 5: incremental readiness through the real producer callbacks.
//
// This fixture drives the production readiness protocol (CompletionTracker + the seal decision +
// the ordered-stream contract) from the real per-read callbacks of the real FileReadQueue driver,
// compiled with the deterministic test ring (core/file_read_queue_test_backend.h). One read is
// withheld so an earlier projection must become consumable while it is still outstanding.
//
// The test fails if readiness for the early projection is first observed only after the delayed
// read is released, or only after read() returns.

#include "core/expert_transport.h"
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
using namespace ninfer::transport;

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

// The ordered copy stream, recorded instead of executed.
struct StreamRecorder {
    std::vector<std::string> ops;
    void copy(const std::string& tag) { ops.push_back("copy:" + tag); }
    void zero(const std::string& tag) { ops.push_back("zero:" + tag); }
    void fence(const std::string& tag) { ops.push_back("fence:" + tag); }
    [[nodiscard]] std::size_t index_of(const std::string& op) const {
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (ops[i] == op) { return i; }
        }
        return ops.size();
    }
};

struct ProducerProjection {
    TransferKey key;
    std::string name;
    std::vector<std::uint8_t> destination;
    std::uint64_t expected_bytes = 0;
    std::uint64_t expected_payload = 0;
    std::uint64_t expected_padding = 0;
    bool zero_queued = false;
};

int run() {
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
    require(request != 0, "request refused");
    ProducerProjection a;
    a.name = "A";
    a.key = TransferKey{request, 1, 3, 40, Projection::GateUp};
    a.destination.assign(8192, 0);
    a.expected_bytes = 8192;
    a.expected_payload = 8192;
    a.expected_padding = 1024; // a larger earlier blob left a tail this destination must re-zero
    ProducerProjection b;
    b.name = "B";
    b.key = TransferKey{request, 1, 3, 41, Projection::GateUp};
    b.destination.assign(4096, 0);
    b.expected_bytes = 4096;
    b.expected_payload = 4096;

    tracker.declare(a.key, a.expected_bytes, /*table_required=*/true,
                    DestinationRef{DestinationKind::Slot, 1, 1}, {}, a.expected_payload,
                    a.expected_padding, /*single_writer=*/true);
    tracker.declare(b.key, b.expected_bytes, /*table_required=*/true,
                    DestinationRef{DestinationKind::Slot, 2, 1}, {}, b.expected_payload, 0,
                    /*single_writer=*/true);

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

    // The third read (projection B) is withheld: an unrelated delayed read.
    ring->defer = [](const test::FakeOp& op) { return op.offset == 8192; };
    int enters = 0;
    bool b_released = false;
    std::size_t a_published_at = 0, b_released_at = 0, read_returned_at = 0;
    bool a_published = false;
    ring->on_enter = [&](test::FakeRing& r) {
        ++enters;
        if (enters >= 3 && !b_released) {
            b_released = true;
            b_released_at = stream.ops.size();
            r.release_deferred();
        }
    };

    auto note_and_seal = [&](ProducerProjection& p, std::uint64_t bytes) {
        tracker.note_device_work(p.key, bytes, DeviceWorkKind::Payload);
        if (!tracker.state(p.key).host_ready) { return; }
        // The destination's zero tails are queued once its payload is complete, before its fence.
        if (p.expected_padding > 0 && !p.zero_queued) {
            p.zero_queued = true;
            stream.zero(p.name);
            tracker.note_device_work(p.key, p.expected_padding, DeviceWorkKind::Padding);
        }
        if (!projection_sealable(tracker, p.key)) { return; }
        require(tracker.seal_device_work(p.key), "seal refused for a complete projection");
        stream.fence(p.name);
        const std::uint64_t fence = p.name == "A" ? 51 : 52;
        require(tracker.mark_device_submitted(p.key, fence), "fence attach refused");
        tracker.mark_table_uploaded(p.key.layer, 1);
        tracker.mark_range_visibility(p.key.layer, 1);
        tracker.mark_fence_signaled(fence, monotonic_ns());
        if (p.name == "A" && !a_published) {
            a_published = true;
            a_published_at = stream.ops.size() - 1; // the index of A's fence
            // The decisive assertion: A is consumable while B's read is still outstanding.
            require(!ring->inflight.empty(),
                    "A published only after the delayed read was released");
        }
    };

    bool b_completed = false;
    queue->read(
        reads,
        [&](std::size_t i) {
            // The real per-read H2D enqueue point.
            stream.copy(read_owner[i]->name);
        },
        [&](const QueuedReadResult& res) {
            ProducerProjection& p = *read_owner[res.index];
            RangeCompletion rc;
            rc.bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.cover_bytes_read = res.error == 0 ? res.bytes_read : 0;
            rc.error = res.error;
            rc.completed_ns = monotonic_ns();
            (void)tracker.complete_range(read_token[res.index], rc);
            if (p.name == "B") { b_completed = true; }
            note_and_seal(p, res.bytes_read);
        },
        [&](std::size_t) {});
    read_returned_at = stream.ops.size();

    require(a_published, "the early projection never published while a later read was pending");
    require(b_released, "the delayed read was never released");
    require(b_completed, "the delayed read never completed");
    require(a_published_at < b_released_at,
            "readiness for A was first observed only after the delayed read was released");
    require(a_published_at < read_returned_at,
            "readiness for A was first observed only after read() returned");
    const auto a_copy = stream.index_of("copy:A");
    const auto a_zero = stream.index_of("zero:A");
    const auto a_fence = stream.index_of("fence:A");
    const auto b_copy = stream.index_of("copy:B");
    require(a_copy < a_zero && a_zero < a_fence,
            "the ordered stream did not place A's zero tail before its fence");
    require(a_fence < b_copy, "A's fence was not recorded before B's copies were queued");
    require(device_events.size() == 2, "both projections must publish device readiness");
    require(device_events[0].key == a.key, "the first device-ready event is not the early one");
    require(tracker.footprint().live_ranges == 0, "ranges stayed live after the batch");

    std::printf("incremental readiness: A's fence is stream op %zu, the delayed read was released "
                "after op %zu, read() returned after op %zu; stream=%zu ops\n",
                a_published_at, b_released_at, read_returned_at, stream.ops.size());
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
