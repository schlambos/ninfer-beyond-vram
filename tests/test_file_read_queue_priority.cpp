// T4 scoped FileReadQueue test: projection priority waves, completion result payload and
// short-read/failure reporting (Linux io_uring; skips where a queue backend is unavailable).
#include "core/file_read_queue.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

struct Fixture {
    std::filesystem::path path;
    std::vector<std::uint8_t> bytes;
    Fixture() : bytes(256 * 1024 + 17) {
        std::mt19937 rng(4242);
        for (auto& b : bytes) { b = static_cast<std::uint8_t>(rng()); }
        path = std::filesystem::current_path() /
               ("ninfer_queue_priority_" + std::to_string(std::random_device{}()));
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
        require(bool(f), "cannot write fixture");
    }
    ~Fixture() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

int run() {
    Fixture fixture;
    const std::filesystem::path paths[]{fixture.path};
    auto queue = ninfer::FileReadQueue::open(paths, false, 1);
    if (!queue) {
        std::cout << "SKIP file read queue priority: backend unavailable\n";
        return 77;
    }
    // depth 1 and priority waves: landed order follows (priority, file, offset).
    std::vector<std::uint8_t> out[4];
    for (auto& o : out) { o.resize(1024); }
    std::vector<ninfer::QueuedFileRead> reads;
    reads.push_back({0, 64 * 1024, out[0], false, nullptr, 0, 2});
    reads.push_back({0, 0, out[1], false, nullptr, 0, 0});
    reads.push_back({0, 32 * 1024, out[2], false, nullptr, 0, 1});
    reads.push_back({0, 48 * 1024, out[3], false, nullptr, 0, 0});
    std::vector<std::size_t> landed;
    std::vector<std::size_t> submitted;
    std::vector<ninfer::QueuedReadResult> results;
    queue->read(
        reads,
        [&](std::size_t i) { landed.push_back(i); },
        [&](const ninfer::QueuedReadResult& r) { results.push_back(r); },
        [&](std::size_t i) { submitted.push_back(i); });
    const std::size_t want_order[] = {1, 3, 2, 0};
    require(landed.size() == 4 && results.size() == 4 && submitted.size() == 4,
            "missing landed/completion/boundary records");
    for (std::size_t i = 0; i < 4; ++i) {
        require(landed[i] == want_order[i], "priority wave or spatial order wrong");
        const auto& r = results[i];
        require(r.index == want_order[i] && r.error == 0 && r.attempts == 1 &&
                    r.requested_bytes == 1024 && r.bytes_read == 1024 &&
                    r.padding_complete,
                "completion payload wrong");
        // T4.1: the queue reports the real fate and never claims a buffer the kernel still owns.
        require(r.fate == ninfer::QueuedReadFate::Completed && r.accepted_ops >= 1 &&
                    r.completed_ops >= 1 && !r.kernel_owns_buffer && r.late_ops == 0,
                "completion fate/ownership wrong");
        const auto& q = reads[want_order[i]];
        require(std::equal(q.destination.begin(), q.destination.end(),
                           fixture.bytes.begin() + std::ptrdiff_t(q.offset)),
                "queued bytes differ");
    }
    // Empty read completes with a zero record and no payload.
    std::vector<std::uint8_t> empty;
    const ninfer::QueuedFileRead none{0, fixture.bytes.size(), empty, false, nullptr, 0, 0};
    std::vector<ninfer::QueuedReadResult> empty_results;
    queue->read(std::span(&none, 1), {}, [&](const ninfer::QueuedReadResult& r) {
        empty_results.push_back(r);
    });
    require(empty_results.size() == 1 && empty_results[0].error == 0 &&
                empty_results[0].bytes_read == 0 && empty_results[0].padding_complete,
            "empty read result wrong");
    // Short read: completion reports an error before the exception is thrown.
    std::uint8_t small[128]{};
    const ninfer::QueuedFileRead past{0, fixture.bytes.size() - 5, {small, sizeof small},
                                      false, nullptr, 0, 0};
    std::vector<ninfer::QueuedReadResult> short_results;
    bool threw = false;
    try {
        queue->read(std::span(&past, 1), {}, [&](const ninfer::QueuedReadResult& r) {
            short_results.push_back(r);
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw && short_results.size() == 1 && short_results[0].error != 0,
            "short read did not report failure");
    std::cout << "file read queue priority/results PASS\n";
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
