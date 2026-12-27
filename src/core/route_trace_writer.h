#pragma once

// RouteTrace V3 sink: numbering, CRC framing, the byte bound and the footer
// (core/route_trace_format.h). Host-only and CUDA-free, so the encoding is tested without a GPU
// (tests/test_route_trace_v3.cpp). Thread-safe: the engine thread writes steps and requests, the
// expert delivery worker writes calls and routes, and the CUPTI buffer thread writes activity.

#include "core/route_trace_format.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace ninfer::route_trace_v3 {

class Writer {
public:
    // `out`: an open file the writer closes. `limit_bytes`: records past it are counted, not
    // written, and the footer reports Overflow.
    Writer(std::FILE* out, std::uint64_t limit_bytes) : out_(out), limit_(limit_bytes) {}
    ~Writer() {
        if (out_) {
            finish(Status::Aborted, 0);
        }
    }
    Writer(const Writer&)            = delete;
    Writer& operator=(const Writer&) = delete;

    template <class Payload>
    bool emit(Kind kind, std::uint8_t flags, const Payload& payload) {
        std::lock_guard lock(mutex_);
        if (!out_ || closed_) { return false; }
        // The footer always fits: the bound reserves one record.
        if (bytes_ + 2 * kRecordBytes > limit_) {
            overflowed_ = true;
            ++unwritten_;
            return false;
        }
        const Record r = pack(kind, flags, seq_, payload);
        if (std::fwrite(r.data(), 1, r.size(), out_) != r.size()) {
            io_error_ = true;
            closed_  = true;
            return false;
        }
        ++seq_;
        bytes_ += kRecordBytes;
        if (kind == Kind::StepEnd) { ++steps_; }
        if (kind == Kind::Route) { ++routes_; }
        return true;
    }

    // A record that failed validation upstream (an id out of range, a CUPTI interval with
    // end < start): the footer reports Dropped. Serialized with emit()/finish() under mutex_.
    void mark_dropped() noexcept {
        std::lock_guard lock(mutex_);
        dropped_ = true;
    }
    void flush() {
        std::lock_guard lock(mutex_);
        if (out_) { std::fflush(out_); }
    }

    // Writes the footer and closes the file; later emits are refused. Returns the status written.
    Status finish(Status requested, std::uint64_t cupti_dropped) {
        std::lock_guard lock(mutex_);
        if (!out_) { return Status::IoError; }
        Status status = requested;
        if (status == Status::Complete) {
            if (io_error_) {
                status = Status::IoError;
            } else if (overflowed_) {
                status = Status::Overflow;
            } else if (dropped_ || cupti_dropped) {
                status = Status::Dropped;
            }
        }
        if (!io_error_) {
            FooterPayload f{};
            f.status        = std::uint8_t(status);
            f.records       = seq_;
            f.cupti_dropped = cupti_dropped + unwritten_;
            f.bytes         = bytes_;
            f.steps         = steps_;
            f.routes        = routes_;
            const Record r  = pack(Kind::Footer, 0, seq_, f);
            if (std::fwrite(r.data(), 1, r.size(), out_) != r.size()) { status = Status::IoError; }
        }
        std::fclose(out_);
        out_    = nullptr;
        closed_ = true;
        return status;
    }

    [[nodiscard]] bool open() const {
        std::lock_guard lock(mutex_);
        return out_ != nullptr && !closed_;
    }
    [[nodiscard]] std::uint32_t records() const {
        std::lock_guard lock(mutex_);
        return seq_;
    }

private:
    mutable std::mutex mutex_;
    std::FILE* out_ = nullptr;
    std::uint64_t limit_ = 0;
    std::uint64_t bytes_ = 0, steps_ = 0, routes_ = 0, unwritten_ = 0;
    std::uint32_t seq_ = 0;
    bool closed_ = false, overflowed_ = false, io_error_ = false;
    bool dropped_ = false;
};

} // namespace ninfer::route_trace_v3
