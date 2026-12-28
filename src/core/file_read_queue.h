#pragma once

#include "core/file_read_error.h"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <utility>

namespace ninfer {

struct DirectReadUnsupported : FileReadError {
    using FileReadError::FileReadError;
};

struct QueuedFileRead {
    std::size_t file = 0;
    std::uint64_t offset = 0;
    std::span<std::uint8_t> destination;
    bool sector_aligned = false;
    // Optional zero-copy O_DIRECT target: if non-null, `direct_buf` must be 4096-byte aligned
    // with capacity >= align_up((offset & 4095) + destination.size(), 4096). In direct mode the
    // queue reads straight into `direct_buf` with zero bounce allocation and zero memcpy; the
    // logical bytes start at `direct_buf + (offset & 4095)`.
    std::uint8_t* direct_buf = nullptr;
    std::size_t direct_cap = 0;
    // Submission priority groups: lower values are submitted first; within a group reads keep
    // the historical (offset, file) order so a single-group caller preserves M4 behaviour and
    // projection waves stay ahead of later waves. Default 0 preserves the historical path.
    std::uint32_t priority = 0;
};

// How one queued read actually ended. A read that the queue never handed to the kernel is
// reported as NeverSubmitted, never as a failed transfer of bytes that were never requested.
enum class QueuedReadFate : std::uint8_t {
    Pending = 0,
    Completed = 1,
    Failed = 2,
    Cancelled = 3,
    NeverSubmitted = 4
};

// Physical completion of one queued read (adapted from QSA's explicit completion state and
// upstream #1428's completion accounting). `bytes_read` is the raw bytes returned by the
// positioned reads including any direct prefix/padding; `requested_bytes` is the logical
// destination payload; `aligned_bytes` is the O_DIRECT cover the queue asked the kernel for.
struct QueuedReadResult {
    std::size_t index = 0;
    std::uint64_t destination_bytes = 0;
    std::uint64_t requested_bytes = 0;
    std::uint64_t aligned_bytes = 0;
    std::uint64_t bytes_read = 0;
    int error = 0;
    std::uint32_t attempts = 0;
    bool direct = false;
    bool padding_complete = false;
    QueuedReadFate fate = QueuedReadFate::Pending;
    std::uint32_t accepted_ops = 0;        // submissions the kernel took
    std::uint32_t completed_ops = 0;       // completions attributed to this read
    std::uint32_t cancelled_ops = 0;       // cancellations attributed to this read
    std::uint32_t never_submitted_ops = 0; // submissions the kernel never took
    std::uint32_t late_ops = 0;            // completions for a superseded submission, discarded
    bool kernel_owns_buffer = false;       // a submission may still target this read's buffer
};

// A bounded OS queue for positioned reads into host memory. Call read() from the owning
// worker to overlap a batch with device execution. Output ranges must not overlap and stay
// alive until read() returns. Even a failed read drains every submitted operation first.
// The owner serializes calls; successive batches may run on different threads (startup priming,
// then a service worker) while the earlier caller keeps running.
class FileReadQueue {
public:
    // Linux: io_uring (SINGLE_ISSUER + DEFER_TASKRUN/COOP_TASKRUN + registered files + IORING_OP_READ);
    // Windows: overlapped reads and IOCP. Returns null when the OS or its sandbox disables the
    // backend. File/open/allocation failures throw. Direct mode accepts unaligned logical ranges;
    // the queue owns at most depth aligned bounce buffers.
    [[nodiscard]] static std::unique_ptr<FileReadQueue>
    open(std::span<const std::filesystem::path> paths, bool direct, std::size_t depth);
    ~FileReadQueue();
    FileReadQueue(const FileReadQueue&) = delete;
    FileReadQueue& operator=(const FileReadQueue&) = delete;

    void read(std::span<const QueuedFileRead> reads);
    // Streaming overload: sorts submissions by (priority, offset, file), keeps up to `depth`
    // reads concurrently in flight, and invokes `landed(orig_index)` immediately as each read
    // completes. `completed` (if set) receives exactly one physical completion record per read,
    // including short/failed reads and the aligned cover/payload actually returned.
    void read(std::span<const QueuedFileRead> reads,
              const std::function<void(std::size_t)>& landed);
    void read(std::span<const QueuedFileRead> reads,
              const std::function<void(std::size_t)>& landed,
              const std::function<void(const QueuedReadResult&)>& completed);
    // `submitted(orig_index)` fires when the queue has actually handed that read's submission to
    // the kernel, so a producer can attribute issued bytes at the real queue boundary instead of
    // at plan creation. It fires once per accepted submission.
    void read(std::span<const QueuedFileRead> reads,
              const std::function<void(std::size_t)>& landed,
              const std::function<void(const QueuedReadResult&)>& completed,
              const std::function<void(std::size_t)>& submitted);
    [[nodiscard]] const char* backend() const noexcept;
    // Register pre-allocated host memory regions with Linux io_uring (IORING_REGISTER_BUFFERS)
    // so O_DIRECT reads inside those regions issue IORING_OP_READ_FIXED without per-I/O page
    // pinning (adapted from V3sr/chonk.cpp 98632185a). Gracefully returns false on unsupported
    // platforms or tight RLIMIT_MEMLOCK and falls back to IORING_OP_READ.
    bool register_buffers(std::span<const std::pair<void*, std::size_t>> regions);
    [[nodiscard]] bool using_fixed_buffers() const noexcept;
    [[nodiscard]] bool using_sqpoll() const noexcept;

    // Persistent multi-group async io_uring API (Wave 3 unified demand + lookahead pipeline).
    // Keeps background prefetch SQEs (e.g. group 1) live in hardware while waiting ONLY for the
    // active demand group (group 0), eliminating per-layer QD=0 NVMe pipeline drains.
    // All async calls must be serialized by the single owning worker thread.
    struct AsyncReadOp {
        QueuedFileRead read;
        std::uint32_t group = 0;
        std::uint64_t user_tag = 0;
    };
    using AsyncCompleteFn = std::function<void(std::uint64_t user_tag, const QueuedReadResult&)>;

    [[nodiscard]] bool async_supported() const noexcept;
    [[nodiscard]] std::size_t async_inflight() const noexcept;
    [[nodiscard]] std::size_t async_group_inflight(std::uint32_t group) const noexcept;
    [[nodiscard]] std::size_t async_capacity() const noexcept;
    // Submit up to remaining free slots non-blockingly into the persistent io_uring; returns
    // number of ops accepted. Buffers must remain alive until on_done fires for each user_tag.
    std::size_t submit_async(std::span<const AsyncReadOp> ops, const AsyncCompleteFn& on_done = {});
    // Non-blocking CQE reap; returns number of completed ops delivered to on_done.
    std::size_t poll_async(const AsyncCompleteFn& on_done);
    // Block until `done()` returns true (or async_inflight()==0), invoking on_done for every
    // completed op across all groups as it lands.
    void wait_async_until(const std::function<bool()>& done, const AsyncCompleteFn& on_done);
    // Wait until all in-flight ops belonging to `group` finish, leaving other groups in flight.
    void wait_async_group(std::uint32_t group, const AsyncCompleteFn& on_done);
    // Drain every in-flight async op across all groups cleanly.
    void drain_async(const AsyncCompleteFn& on_done);

private:
    struct Impl;
    explicit FileReadQueue(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
