#pragma once

// The operations the portable submission/retirement driver in file_read_queue.cpp needs from a
// completion ring. Kept in its own header so a deterministic test ring can implement the same
// contract and fault-inject the *real* driver logic (no second idealized queue).

#include <cstddef>
#include <cstdint>

namespace ninfer::detail {

struct RingOps {
    void* ctx = nullptr;

    // Append one read submission. Returns false when the submission could not be placed at all,
    // which the driver reports as never submitted (never as a failed transfer).
    bool (*queue_read)(void*, std::size_t slot, std::uint64_t tag, std::size_t file,
                       std::uint64_t offset, void* addr, std::size_t len) = nullptr;
    // Append one cancellation for the submission identified by `target_tag`.
    bool (*queue_cancel)(void*, std::size_t slot, std::uint64_t target_tag) = nullptr;
    // Absolute count of submissions the kernel has consumed so far.
    std::uint64_t (*consumed)(void*) = nullptr;
    // Drop every submission the kernel has not consumed.
    void (*rollback)(void*) = nullptr;
    // Submit up to `to_submit` unconsumed submissions and, when `wait`, block for `min_complete`
    // completions. Returns 0 on success or a positive errno.
    int (*enter)(void*, unsigned to_submit, unsigned min_complete, bool wait) = nullptr;
    // Pop one available completion; false when the completion queue is empty.
    bool (*poll)(void*, std::uint64_t* tag, std::int64_t* res) = nullptr;
    bool (*has_cqe)(void*) = nullptr;
    void (*destroy)(void*) = nullptr;
    // True when enter(to_submit, 1, true) atomically submits SQEs and waits for >=1 CQE in one
    // syscall (Linux io_uring), avoiding an extra round-trip on batch start while keeping fake
    // fault-injection test rings on the two-step contract.
    bool supports_submit_and_wait = false;
};

} // namespace ninfer::detail
