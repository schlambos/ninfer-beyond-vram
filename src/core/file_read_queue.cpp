#include "core/file_read_queue.h"
#include "core/file_read_error.h"
#include "core/file_read_queue_ring.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__linux__)
#    include <cerrno>
#    include <fcntl.h>
#    include <linux/io_uring.h>
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <sys/uio.h>
#    include <unistd.h>
#endif

// The submission/retirement driver below is portable; only the ring operations are
// platform-specific. A test may compile this file with
// NINFER_FILE_READ_QUEUE_TEST_BACKEND and provide its own deterministic ring so the real driver
// logic can be fault-injected without a kernel.
#if defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
#    include "core/file_read_queue_test_backend.h"
#endif

namespace ninfer {
namespace {
constexpr std::size_t kAlignment = 4096;
[[maybe_unused]] constexpr std::uint64_t kCancelBit = std::uint64_t{1} << 63;
[[maybe_unused]] constexpr std::uint64_t kSlotMask = 0xffffffffULL;

// A submission is identified by (slot, sequence). The sequence makes a late completion for a
// superseded read distinguishable from a completion of the read that now owns the slot.
[[maybe_unused]] inline std::uint64_t make_tag(std::size_t slot, std::uint32_t seq) noexcept {
    return (std::uint64_t(seq) << 32) | (std::uint64_t(slot) & kSlotMask);
}
[[maybe_unused]] inline std::size_t tag_slot(std::uint64_t tag) noexcept {
    return static_cast<std::size_t>(tag & kSlotMask);
}
[[maybe_unused]] inline std::uint32_t tag_seq(std::uint64_t tag) noexcept {
    return static_cast<std::uint32_t>(tag >> 32);
}
[[maybe_unused]] inline bool tag_is_cancel(std::uint64_t tag) noexcept {
    return (tag & kCancelBit) != 0;
}

struct AlignedFree {
    void operator()(std::uint8_t* p) const noexcept {
        ::operator delete(p, std::align_val_t{kAlignment});
    }
};

using detail::RingOps;

struct ReadSlot {
    std::unique_ptr<std::uint8_t, AlignedFree> bounce;
    std::size_t capacity = 0;
    std::uint8_t* data = nullptr;
    std::uint64_t offset = 0;
    std::size_t requested = 0, needed = 0, have = 0, prefix = 0;
    std::size_t dest_bytes = 0, aligned_bytes = 0;
    std::size_t orig_index = 0;
    std::size_t file = 0;
    int error = 0;
    std::uint32_t attempts = 0;
    std::uint32_t seq = 0;         // sequence of the submission currently owning the slot
    std::uint32_t outstanding = 0; // accepted submissions with no completion yet
    std::uint32_t accepted_ops = 0, completed_ops = 0, cancelled_ops = 0,
                  never_submitted_ops = 0, late_ops = 0;
    bool done = false;
    bool active = false;
    bool needs_copy = false;
    bool direct = false;
    bool result_reported = false;
    bool finished = false;
    bool kernel_owns = false; // an accepted read may still write this slot's buffer
    bool quarantined = false; // never reused: the kernel may still own the buffer
    QueuedReadFate fate = QueuedReadFate::Pending;
};

#if defined(__linux__)
unsigned acquire(unsigned* p) { return std::atomic_ref<unsigned>(*p).load(std::memory_order_acquire); }
void release(unsigned* p, unsigned value) {
    std::atomic_ref<unsigned>(*p).store(value, std::memory_order_release);
}
long current_tid() noexcept {
    return static_cast<long>(::syscall(__NR_gettid));
}

// The io_uring ring plus the file descriptors. The submission log is kept by the driver, so this
// struct only exposes ring memory and the syscall.
struct IoUring {
    bool direct = false;
    int ring = -1;
    long ring_tid = -1;
    bool single_issuer = false;
    bool fixed_files = false;
    std::vector<int> files;
    void* sq_map = MAP_FAILED;
    void* cq_map = MAP_FAILED;
    void* entries_map = MAP_FAILED;
    std::size_t sq_bytes = 0, cq_bytes = 0, entries_bytes = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_sqe* entries = nullptr;
    io_uring_cqe* completions = nullptr;
    std::size_t depth = 0;

    void close_ring() noexcept {
        if (entries_map != MAP_FAILED) { ::munmap(entries_map, entries_bytes); entries_map = MAP_FAILED; }
        if (cq_map != MAP_FAILED && cq_map != sq_map) { ::munmap(cq_map, cq_bytes); }
        cq_map = MAP_FAILED;
        if (sq_map != MAP_FAILED) { ::munmap(sq_map, sq_bytes); sq_map = MAP_FAILED; }
        if (ring >= 0) { ::close(ring); ring = -1; }
        ring_tid = -1;
        single_issuer = false;
        fixed_files = false;
    }

    bool setup_ring_for_current_thread() {
        close_ring();
        io_uring_params params{};
        unsigned try_flags[] = {
#ifdef IORING_SETUP_DEFER_TASKRUN
            IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN,
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
            IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN,
            IORING_SETUP_COOP_TASKRUN,
#endif
            0U,
        };
        for (unsigned flags : try_flags) {
            params = {};
            params.flags = flags;
            ring = static_cast<int>(::syscall(__NR_io_uring_setup, depth, &params));
            if (ring >= 0) {
#ifdef IORING_SETUP_SINGLE_ISSUER
                single_issuer = (flags & IORING_SETUP_SINGLE_ISSUER) != 0;
#endif
                break;
            }
            if (errno != EINVAL) { break; }
        }
        if (ring < 0) {
            if (errno == EINVAL || errno == ENOSYS || errno == EPERM || errno == EACCES || errno == EOPNOTSUPP) {
                return false;
            }
            throw std::runtime_error("file read queue: io_uring_setup: " + std::string(std::strerror(errno)));
        }
        sq_bytes = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool shared = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (shared) { sq_bytes = std::max(sq_bytes, cq_bytes); }
        const auto map = [&](std::size_t bytes, std::uint64_t offset) {
            void* memory = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring, offset);
            if (memory == MAP_FAILED) {
                throw std::runtime_error("file read queue: mmap: " + std::string(std::strerror(errno)));
            }
            return memory;
        };
        sq_map = map(sq_bytes, IORING_OFF_SQ_RING);
        cq_map = shared ? sq_map : map(cq_bytes, IORING_OFF_CQ_RING);
        entries_bytes = params.sq_entries * sizeof(io_uring_sqe);
        entries_map = map(entries_bytes, IORING_OFF_SQES);
        const auto field = [](void* base, unsigned offset) {
            return reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(base) + offset);
        };
        sq_head = field(sq_map, params.sq_off.head);
        sq_tail = field(sq_map, params.sq_off.tail);
        sq_mask = field(sq_map, params.sq_off.ring_mask);
        sq_array = field(sq_map, params.sq_off.array);
        cq_head = field(cq_map, params.cq_off.head);
        cq_tail = field(cq_map, params.cq_off.tail);
        cq_mask = field(cq_map, params.cq_off.ring_mask);
        entries = static_cast<io_uring_sqe*>(entries_map);
        completions = reinterpret_cast<io_uring_cqe*>(
            static_cast<std::uint8_t*>(cq_map) + params.cq_off.cqes);
        ring_tid = current_tid();
        if (!files.empty()) {
            if (::syscall(__NR_io_uring_register, ring, IORING_REGISTER_FILES, files.data(),
                          static_cast<unsigned>(files.size())) == 0) {
                fixed_files = true;
            }
        }
        return true;
    }

    static bool queue_read(void* ctx, std::size_t slot, std::uint64_t tag, std::size_t file,
                           std::uint64_t offset, void* addr, std::size_t len) {
        auto* self = static_cast<IoUring*>(ctx);
        const unsigned tail = acquire(self->sq_tail);
        const unsigned entry = tail & *self->sq_mask;
        auto& sqe = self->entries[entry];
        sqe = {};
        sqe.opcode = IORING_OP_READ;
        sqe.fd = self->fixed_files ? static_cast<int>(file) : self->files[file];
        if (self->fixed_files) { sqe.flags = IOSQE_FIXED_FILE; }
        sqe.off = offset;
        sqe.addr = reinterpret_cast<std::uintptr_t>(addr);
        sqe.len = static_cast<std::uint32_t>(len);
        sqe.user_data = tag;
        self->sq_array[entry] = entry;
        release(self->sq_tail, tail + 1);
        (void)slot;
        return true;
    }

    static bool queue_cancel(void* ctx, std::size_t slot, std::uint64_t target_tag) {
        auto* self = static_cast<IoUring*>(ctx);
        const unsigned tail = acquire(self->sq_tail);
        const unsigned entry = tail & *self->sq_mask;
        auto& sqe = self->entries[entry];
        sqe = {};
        sqe.opcode = IORING_OP_ASYNC_CANCEL;
        sqe.addr = static_cast<std::uintptr_t>(target_tag);
        sqe.user_data = kCancelBit | target_tag;
        self->sq_array[entry] = entry;
        release(self->sq_tail, tail + 1);
        (void)slot;
        return true;
    }

    static std::uint64_t consumed(void* ctx) {
        auto* self = static_cast<IoUring*>(ctx);
        return acquire(self->sq_head);
    }

    static void rollback(void* ctx) {
        auto* self = static_cast<IoUring*>(ctx);
        release(self->sq_tail, acquire(self->sq_head));
    }

    static int enter(void* ctx, unsigned to_submit, unsigned min_complete, bool wait) {
        auto* self = static_cast<IoUring*>(ctx);
        const long result = ::syscall(__NR_io_uring_enter, self->ring, to_submit, min_complete,
                                      wait ? IORING_ENTER_GETEVENTS : 0U, nullptr, 0);
        if (result < 0) { return errno; }
        return 0;
    }

    static bool poll(void* ctx, std::uint64_t* tag, std::int64_t* res) {
        auto* self = static_cast<IoUring*>(ctx);
        if (acquire(self->cq_head) == acquire(self->cq_tail)) { return false; }
        const unsigned head = acquire(self->cq_head);
        const auto cqe = self->completions[head & *self->cq_mask];
        release(self->cq_head, head + 1);
        if (tag) { *tag = cqe.user_data; }
        if (res) { *res = cqe.res; }
        return true;
    }

    static bool has_cqe(void* ctx) {
        auto* self = static_cast<IoUring*>(ctx);
        return acquire(self->cq_head) != acquire(self->cq_tail);
    }

    static void destroy(void* ctx) {
        auto* self = static_cast<IoUring*>(ctx);
        self->close_ring();
        for (const int file : self->files) { ::close(file); }
        delete self;
    }
};
#endif // __linux__

#if defined(_WIN32)
// Overlapped reads and an IOCP. `enter(wait=true)` blocks for one completion and parks it for
// `poll`, which preserves the driver's non-blocking drain semantics.
struct IocpRing {
    HANDLE port = nullptr;
    std::vector<HANDLE> files;
    std::vector<OVERLAPPED> positions;
    std::deque<std::pair<std::uint64_t, std::int64_t>> parked;
    bool have_parked = false;
    std::uint64_t parked_tag = 0;
    std::int64_t parked_res = 0;
    std::size_t depth = 0;
    std::uint64_t issued = 0;

    static bool queue_read(void* ctx, std::size_t slot, std::uint64_t tag, std::size_t file,
                           std::uint64_t offset, void* addr, std::size_t len) {
        auto* self = static_cast<IocpRing*>(ctx);
        auto& position = self->positions[slot];
        position = {};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32);
        const BOOL ok = ReadFile(self->files[file], addr, static_cast<DWORD>(len), nullptr,
                                 &position);
        if (!ok && GetLastError() != ERROR_IO_PENDING) { return false; }
        ++self->issued;
        (void)tag;
        return true;
    }

    static bool queue_cancel(void*, std::size_t, std::uint64_t) { return true; }

    static std::uint64_t consumed(void* ctx) {
        return static_cast<IocpRing*>(ctx)->issued;
    }

    static void rollback(void*) {}

    static int enter(void* ctx, unsigned, unsigned min_complete, bool wait) {
        auto* self = static_cast<IocpRing*>(ctx);
        if (!wait || min_complete == 0) { return 0; }
        for (;;) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* position = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(self->port, &bytes, &key, &position, INFINITE);
            if (position != nullptr) {
                self->have_parked = true;
                self->parked_tag = static_cast<std::uint64_t>(position - self->positions.data());
                self->parked_res = ok ? std::int64_t(bytes) : -std::int64_t(GetLastError());
                return 0;
            }
            for (const auto file : self->files) { CancelIoEx(file, nullptr); }
            std::this_thread::yield();
        }
    }

    static bool poll(void* ctx, std::uint64_t* tag, std::int64_t* res) {
        auto* self = static_cast<IocpRing*>(ctx);
        if (!self->have_parked) { return false; }
        self->have_parked = false;
        if (tag) { *tag = self->parked_tag; }
        if (res) { *res = self->parked_res; }
        return true;
    }

    static bool has_cqe(void* ctx) { return static_cast<IocpRing*>(ctx)->have_parked; }

    static void destroy(void* ctx) {
        auto* self = static_cast<IocpRing*>(ctx);
        for (const auto file : self->files) { CloseHandle(file); }
        if (self->port != nullptr) { CloseHandle(self->port); }
        delete self;
    }
};
#endif // _WIN32

} // namespace

struct FileReadQueue::Impl {
    bool direct;
    std::vector<ReadSlot> slots;
    std::vector<std::filesystem::path> paths;
    std::vector<std::size_t> order;
    RingOps ops;

    Impl(bool direct_io, std::size_t depth) : direct(direct_io), slots(depth) {
        for (auto& slot : slots) { slot.done = true; }
    }

    ~Impl() {
        if (ops.destroy) { ops.destroy(ops.ctx); ops.ctx = nullptr; }
    }

    bool initialize(std::span<const std::filesystem::path> input) {
        paths.assign(input.begin(), input.end());
#if defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
        ops = test::make_ring_ops(slots.size(), direct);
        return ops.ctx != nullptr;
#elif defined(_WIN32)
        auto* ring = new IocpRing();
        ring->positions.resize(slots.size());
        ring->depth = slots.size();
        ring->files.reserve(paths.size());
        ring->port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0,
                                            static_cast<DWORD>(std::numeric_limits<LONG>::max()));
        if (ring->port == nullptr) { delete ring; throw std::runtime_error("file read queue: cannot create IOCP"); }
        for (const auto& path : paths) {
            DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
            if (direct) { flags |= FILE_FLAG_NO_BUFFERING; }
            const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                             OPEN_EXISTING, flags, nullptr);
            if (file == INVALID_HANDLE_VALUE) {
                ring->destroy(ring);
                throw std::runtime_error("file read queue: cannot open " + path.string() +
                                         " (error " + std::to_string(GetLastError()) + ")");
            }
            ring->files.push_back(file);
            if (CreateIoCompletionPort(file, ring->port, 0, 0) == nullptr) {
                ring->destroy(ring);
                throw std::runtime_error("file read queue: cannot attach " + path.string() + " to IOCP");
            }
        }
        ops.ctx = ring;
        ops.queue_read = &IocpRing::queue_read;
        ops.queue_cancel = &IocpRing::queue_cancel;
        ops.consumed = &IocpRing::consumed;
        ops.rollback = &IocpRing::rollback;
        ops.enter = &IocpRing::enter;
        ops.poll = &IocpRing::poll;
        ops.has_cqe = &IocpRing::has_cqe;
        ops.destroy = &IocpRing::destroy;
        return true;
#elif defined(__linux__)
        auto* ring = new IoUring();
        ring->direct = direct;
        ring->depth = slots.size();
        ring->files.reserve(paths.size());
        for (const auto& path : paths) {
            const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
            if (file < 0 && direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
                delete ring;
                return false;
            }
            if (file < 0) {
                const int error = errno;
                delete ring;
                throw std::runtime_error("file read queue: cannot open " + path.string() + ": " +
                                         std::strerror(error));
            }
            ring->files.push_back(file);
        }
        if (!ring->setup_ring_for_current_thread()) { delete ring; return false; }
        ops.ctx = ring;
        ops.queue_read = &IoUring::queue_read;
        ops.queue_cancel = &IoUring::queue_cancel;
        ops.consumed = &IoUring::consumed;
        ops.rollback = &IoUring::rollback;
        ops.enter = &IoUring::enter;
        ops.poll = &IoUring::poll;
        ops.has_cqe = &IoUring::has_cqe;
        ops.destroy = &IoUring::destroy;
        return true;
#else
        (void)input;
        return false;
#endif
    }

#if defined(__linux__) && !defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
    void rebind_if_needed() {
        if (ops.ctx == nullptr) { return; }
        auto* ring = static_cast<IoUring*>(ops.ctx);
        if (ring->single_issuer && current_tid() != ring->ring_tid) {
            if (!ring->setup_ring_for_current_thread()) {
                throw FileReadError("file read queue: cannot rebind io_uring ring to worker thread");
            }
        }
    }
#else
    void rebind_if_needed() {}
#endif

    void prepare_one(std::size_t slot_idx, std::size_t orig_idx, const QueuedFileRead& read) {
        auto& slot = slots[slot_idx];
        slot.orig_index = orig_idx;
        slot.file = read.file;
        slot.have = 0;
        slot.error = 0;
        slot.attempts = 0;
        slot.active = false;
        slot.done = read.destination.empty();
        slot.needs_copy = false;
        slot.direct = direct;
        slot.result_reported = false;
        slot.finished = false;
        slot.kernel_owns = false;
        slot.outstanding = 0;
        slot.accepted_ops = 0;
        slot.completed_ops = 0;
        slot.cancelled_ops = 0;
        slot.never_submitted_ops = 0;
        slot.late_ops = 0;
        slot.fate = QueuedReadFate::Pending;
        slot.dest_bytes = read.destination.size();
        slot.aligned_bytes = 0;
        if (slot.done) {
            slot.prefix = 0;
            slot.offset = read.offset;
            slot.needed = 0;
            slot.requested = 0;
            slot.data = read.destination.data();
            slot.fate = QueuedReadFate::Completed;
            return;
        }
        if (direct && read.direct_buf != nullptr) {
            slot.prefix = read.offset % kAlignment;
            slot.offset = read.offset - slot.prefix;
            slot.needed = slot.prefix + read.destination.size();
            slot.requested = (slot.needed + kAlignment - 1) & ~(kAlignment - 1);
            slot.data = read.direct_buf;
            slot.aligned_bytes = slot.requested;
            slot.needs_copy = false;
            return;
        }
        const bool exact = direct && read.sector_aligned &&
                           !(read.offset % 512) && !(read.destination.size() % 512);
        const bool inplace = exact && !(reinterpret_cast<std::uintptr_t>(
                                                read.destination.data()) % 512);
        slot.prefix = direct && !exact ? read.offset % kAlignment : 0;
        slot.offset = read.offset - slot.prefix;
        slot.needed = slot.prefix + read.destination.size();
        slot.requested = direct && !exact ? (slot.needed + kAlignment - 1) & ~(kAlignment - 1) : slot.needed;
        slot.aligned_bytes = slot.requested;
        if (direct && !inplace) {
            if (slot.requested > slot.capacity) {
                slot.bounce.reset(static_cast<std::uint8_t*>(
                    ::operator new(slot.requested, std::align_val_t{kAlignment})));
                slot.capacity = slot.requested;
            }
            slot.data = slot.bounce.get();
            slot.needs_copy = true;
        } else {
            slot.data = read.destination.data();
            slot.needs_copy = false;
        }
    }

    // Hands one submission to the ring and records it in the driver's log. Returns false when the
    // submission could not be placed at all (never submitted).
    bool enqueue(std::size_t index, std::size_t file) {
        auto& slot = slots[index];
        ++slot.attempts;
        ++slot.seq;
        const auto offset = slot.offset + slot.have;
        const std::uint64_t tag = make_tag(index, slot.seq);
        if (!ops.queue_read(ops.ctx, index, tag, file, offset, slot.data + slot.have,
                            slot.requested - slot.have)) {
            return false;
        }
        pending_.push_back(PendingSubmission{index, tag, false});
        return true;
    }

    struct PendingSubmission {
        std::size_t slot = 0;
        std::uint64_t tag = 0;
        bool cancel = false;
    };

    void read(std::span<const QueuedFileRead> reads,
              const std::function<void(std::size_t)>& landed,
              const std::function<void(const QueuedReadResult&)>& completed,
              const std::function<void(std::size_t)>& submitted) {
        if (reads.empty()) { return; }
        rebind_if_needed();
        std::size_t max_bounce = 0;
        for (const auto& read : reads) {
            if (read.file >= paths.size() || read.destination.size() > (1U << 30) ||
                read.offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) -
                                  read.destination.size() - kAlignment) {
                throw std::invalid_argument("file read queue: invalid file, offset or range size");
            }
            if (direct && read.direct_buf != nullptr && !read.destination.empty()) {
                const std::size_t pfx = read.offset % kAlignment;
                const std::size_t req = (pfx + read.destination.size() + kAlignment - 1) & ~(kAlignment - 1);
                if ((reinterpret_cast<std::uintptr_t>(read.direct_buf) % kAlignment) != 0 ||
                    read.direct_cap < req) {
                    throw std::invalid_argument("file read queue: direct_buf misaligned or too small");
                }
            } else if (direct && !read.destination.empty()) {
                const bool exact = read.sector_aligned && !(read.offset % 512) &&
                                   !(read.destination.size() % 512);
                const bool inplace = exact && !(reinterpret_cast<std::uintptr_t>(
                                                    read.destination.data()) % 512);
                if (!inplace) {
                    const std::size_t pfx = !exact ? read.offset % kAlignment : 0;
                    const std::size_t req =
                        !exact ? ((pfx + read.destination.size() + kAlignment - 1) & ~(kAlignment - 1))
                               : read.destination.size();
                    max_bounce = std::max(max_bounce, req);
                }
            }
        }
        if (max_bounce > 0) {
            const std::size_t need_slots = std::min(slots.size(), reads.size());
            for (std::size_t i = 0; i < need_slots; ++i) {
                if (slots[i].capacity < max_bounce) {
                    slots[i].bounce.reset(static_cast<std::uint8_t*>(
                        ::operator new(max_bounce, std::align_val_t{kAlignment})));
                    slots[i].capacity = max_bounce;
                }
            }
        }

        order.resize(reads.size());
        std::iota(order.begin(), order.end(), 0);
        if (reads.size() > 1) {
            // Projection priority waves first (qsa-lookahead f63c1b660 batch ordering adapted
            // to projection waves); within one wave keep Matt's historical (offset, file)
            // order, so priority 0 reproduces the M4 fallback path byte-for-byte.
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                if (reads[a].priority != reads[b].priority) {
                    return reads[a].priority < reads[b].priority;
                }
                if (reads[a].offset != reads[b].offset) { return reads[a].offset < reads[b].offset; }
                return reads[a].file < reads[b].file;
            });
        }

        pending_.clear();
        outstanding_tags_.clear();
        cancel_issued_ = false;
        enter_failures_ = 0;
        consumed_count_ = ops.consumed ? ops.consumed(ops.ctx) : 0;
        std::size_t next = 0;
        std::size_t in_flight = 0;
        int first_err = 0;
        std::size_t err_file = 0;
        std::exception_ptr callback_err, result_err, submitted_err;

        std::vector<char> reported(reads.size(), 0);

        auto report_result = [&](std::size_t s) {
            auto& slot = slots[s];
            if (slot.result_reported) { return; }
            slot.result_reported = true;
            if (slot.orig_index < reported.size()) { reported[slot.orig_index] = 1; }
            if (!completed) { return; }
            QueuedReadResult r;
            r.index = slot.orig_index;
            r.destination_bytes = slot.dest_bytes;
            r.requested_bytes = slot.dest_bytes;
            r.aligned_bytes = slot.aligned_bytes;
            r.bytes_read = slot.error ? 0 : slot.have;
            r.error = slot.error;
            r.attempts = slot.attempts;
            r.direct = slot.direct;
            r.fate = slot.fate;
            r.accepted_ops = slot.accepted_ops;
            r.completed_ops = slot.completed_ops;
            r.cancelled_ops = slot.cancelled_ops;
            r.never_submitted_ops = slot.never_submitted_ops;
            r.late_ops = slot.late_ops;
            r.kernel_owns_buffer = slot.kernel_owns;
            if (slot.dest_bytes == 0) {
                r.padding_complete = slot.error == 0;
            } else if (slot.direct) {
                r.padding_complete = slot.error == 0 && slot.have >= slot.aligned_bytes;
            } else {
                r.padding_complete = slot.error == 0 && slot.have >= slot.dest_bytes;
            }
            try {
                completed(r);
            } catch (...) {
                if (!result_err) { result_err = std::current_exception(); }
            }
        };

        std::function<void(std::size_t)> submit_slot;
        submit_slot = [&](std::size_t s) {
            while (next < order.size() && first_err == 0 && !callback_err && !result_err &&
                   !submitted_err) {
                const std::size_t orig = order[next++];
                if (slots[s].quarantined) {
                    // The kernel may still own this slot's buffer: never reuse it.
                    auto& slot = slots[s];
                    slot.orig_index = orig;
                    slot.file = reads[orig].file;
                    slot.dest_bytes = reads[orig].destination.size();
                    slot.aligned_bytes = 0;
                    slot.have = 0;
                    slot.error = EIO;
                    slot.attempts = 0;
                    slot.direct = direct;
                    slot.result_reported = false;
                    slot.finished = false;
                    slot.active = false;
                    slot.done = true;
                    slot.fate = QueuedReadFate::NeverSubmitted;
                    slot.never_submitted_ops = 1;
                    if (first_err == 0) { first_err = EIO; err_file = slot.file; }
                    report_result(s);
                    continue;
                }
                prepare_one(s, orig, reads[orig]);
                if (slots[s].done) {
                    report_result(s);
                    if (landed) {
                        try { landed(orig); } catch (...) { callback_err = std::current_exception(); }
                    }
                    continue;
                }
                if (!enqueue(s, reads[orig].file)) {
                    // The submission never reached the ring: nothing can complete it.
                    slots[s].never_submitted_ops += 1;
                    slots[s].fate = QueuedReadFate::NeverSubmitted;
                    slots[s].error = EAGAIN;
                    slots[s].done = true;
                    if (first_err == 0) { first_err = slots[s].error; err_file = slots[s].file; }
                    report_result(s);
                    continue;
                }
                slots[s].active = true;
                ++in_flight;
                break;
            }
        };

        const std::size_t initial = std::min(slots.size(), order.size());
        for (std::size_t s = 0; s < initial; ++s) {
            submit_slot(s);
        }

        auto finish_slot = [&](std::size_t idx) {
            auto& slot = slots[idx];
            if (slot.finished) { return; }
            slot.finished = true;
            if (slot.active) {
                slot.active = false;
                if (in_flight > 0) { --in_flight; }
            }
            if (slot.error != 0) {
                if (first_err == 0) {
                    first_err = slot.error;
                    err_file = slot.file;
                }
            } else if (first_err == 0 && !callback_err && !result_err && !submitted_err) {
                if (slot.needs_copy) {
                    const auto& r = reads[slot.orig_index];
                    if (!r.destination.empty()) {
                        std::memcpy(r.destination.data(), slot.data + slot.prefix,
                                    r.destination.size());
                    }
                }
                if (landed) {
                    try {
                        landed(slot.orig_index);
                    } catch (...) {
                        callback_err = std::current_exception();
                    }
                }
            }
            report_result(idx);
            submit_slot(idx);
        };

        auto handle_completion = [&](std::uint64_t tag, std::int64_t result) {
            const std::size_t idx = tag_slot(tag);
            if (idx >= slots.size()) { return; }
            auto& slot = slots[idx];
            const bool cancel = tag_is_cancel(tag);
            if (outstanding_tags_.erase(tag) == 0) {
                // Late or duplicate completion for a submission we no longer track.
                ++late_completions_;
                if (idx < slots.size()) { ++slots[idx].late_ops; }
                return;
            }
            if (tag_seq(tag) != slot.seq && !cancel) {
                // A completion for a submission this slot has already superseded: never apply it
                // to the read that now owns the slot.
                ++slot.late_ops;
                return;
            }
            if (cancel) {
                ++slot.cancelled_ops;
                if (outstanding() == 0 && !slot.done) {
                    // Every accepted read of this slot is accounted for and cancelled.
                    slot.error = ECANCELED;
                    slot.fate = QueuedReadFate::Cancelled;
                    slot.done = true;
                }
                return;
            }
            ++slot.completed_ops;
            if (slot.outstanding > 0) { --slot.outstanding; }
            if (slot.outstanding == 0) { slot.kernel_owns = false; }
            if (result <= 0) {
                slot.error = result < 0 ? static_cast<int>(-result) : -1;
                slot.fate = slot.error == ECANCELED ? QueuedReadFate::Cancelled
                                                    : QueuedReadFate::Failed;
                slot.done = true;
            } else {
                slot.have += static_cast<std::size_t>(result);
                if (slot.have >= slot.needed) {
                    slot.fate = QueuedReadFate::Completed;
                    slot.done = true;
                } else if (direct && slot.have % kAlignment != 0) {
                    slot.error = -1;
                    slot.fate = QueuedReadFate::Failed;
                    slot.done = true;
                } else if (slot.outstanding == 0) {
                    // Partial read: resubmit the remainder with a fresh sequence.
                    if (!enqueue(idx, slot.file)) {
                        slot.never_submitted_ops += 1;
                        slot.error = EAGAIN;
                        slot.fate = QueuedReadFate::NeverSubmitted;
                        slot.done = true;
                    }
                    return;
                }
            }
            if (slot.done && slot.outstanding == 0) { finish_slot(idx); }
        };

        // Marks every submission the kernel consumed since the last check as accepted.
        auto settle_accepted = [&]() {
            const std::uint64_t consumed = ops.consumed(ops.ctx);
            while (!pending_.empty() && consumed_count_ < consumed) {
                const PendingSubmission entry = pending_.front();
                pending_.pop_front();
                ++consumed_count_;
                outstanding_tags_.insert(entry.tag);
                auto& slot = slots[entry.slot];
                if (entry.cancel) { continue; }
                ++slot.accepted_ops;
                ++slot.outstanding;
                slot.kernel_owns = true;
                if (slot.accepted_ops == 1 && submitted) {
                    try {
                        submitted(slot.orig_index);
                    } catch (...) {
                        if (!submitted_err) { submitted_err = std::current_exception(); }
                    }
                }
            }
        };

        // Submits whatever is pending and, only when a completion can still arrive, waits for one.
        // An enter failure classifies the unconsumed submissions as never submitted, cancels what
        // the kernel did accept, and never waits for a completion that cannot exist.
        auto submit_and_wait = [&]() {
            for (;;) {
                const std::uint64_t consumed = ops.consumed(ops.ctx);
                const std::uint64_t submitted_total = consumed_count_ + pending_.size();
                const unsigned to_submit =
                    static_cast<unsigned>(submitted_total > consumed
                                              ? submitted_total - consumed
                                              : 0);
                const bool have_cqe = ops.has_cqe(ops.ctx);
                // Blocking is only legitimate while an accepted submission can still complete.
                const bool may_block = !outstanding_tags_.empty();
                if (to_submit == 0 && !have_cqe && !may_block) { return; }
                const unsigned min_complete = (have_cqe || !may_block) ? 0U : 1U;
                const int error = ops.enter(ops.ctx, to_submit, min_complete, min_complete != 0);
                settle_accepted();
                if (error == 0) {
                    if (ops.has_cqe(ops.ctx) || to_submit == 0 || !may_block) { return; }
                    continue;
                }
                if (error == EINTR) { continue; }
                // Enter failed. Everything still unconsumed was never handed to the kernel.
                for (const auto& entry : pending_) {
                    if (entry.cancel) { continue; }
                    auto& slot = slots[entry.slot];
                    ++slot.never_submitted_ops;
                    if (slot.outstanding == 0 && !slot.done) {
                        slot.error = error;
                        slot.fate = QueuedReadFate::NeverSubmitted;
                        slot.done = true;
                    }
                }
                pending_.clear();
                ops.rollback(ops.ctx);
                consumed_count_ = ops.consumed(ops.ctx);
                if (!cancel_issued_) {
                    cancel_issued_ = true;
                    for (std::size_t i = 0; i < slots.size(); ++i) {
                        if (slots[i].outstanding == 0 || slots[i].done) { continue; }
                        const std::uint64_t tag = make_tag(i, slots[i].seq);
                        if (ops.queue_cancel(ops.ctx, i, tag)) {
                            // The ring identifies a cancellation by the cancel bit; track the same
                            // value so its completion is matched to this submission.
                            pending_.push_back(PendingSubmission{i, kCancelBit | tag, true});
                        }
                    }
                    if (!pending_.empty()) {
                        const unsigned cancel_submit =
                            static_cast<unsigned>(pending_.size());
                        const int cancel_error =
                            ops.enter(ops.ctx, cancel_submit, 0U, false);
                        settle_accepted();
                        if (cancel_error != 0) {
                            // The cancellations never reached the kernel either; the accepted
                            // reads still own their buffers and must be drained, not released.
                            pending_.clear();
                            ops.rollback(ops.ctx);
                            consumed_count_ = ops.consumed(ops.ctx);
                        }
                    }
                }
                if (outstanding_tags_.empty() && !ops.has_cqe(ops.ctx)) {
                    // Nothing is in flight and nothing can complete: never block here.
                    return;
                }
                if (++enter_failures_ > kMaxEnterFailures) {
                    for (auto& slot : slots) {
                        if (slot.outstanding > 0) { slot.quarantined = true; }
                    }
                    throw FileReadError("file read queue: io_uring_enter keeps failing while "
                                        "submissions are still owned by the kernel");
                }
            }
        };

        while (in_flight > 0) {
            for (std::size_t s = 0; s < slots.size(); ++s) {
                if (slots[s].active && slots[s].done && slots[s].outstanding == 0 &&
                    !slots[s].finished) {
                    finish_slot(s);
                }
            }
            if (in_flight == 0) { break; }
            std::uint64_t tag = 0;
            std::int64_t res = 0;
            while (ops.poll(ops.ctx, &tag, &res)) {
                handle_completion(tag, res);
                if (in_flight == 0) { break; }
            }
            if (in_flight == 0) { break; }
            submit_and_wait();
        }

        pending_.clear();
        // Every read in the batch gets exactly one terminal record, including the ones the queue
        // never submitted because an earlier failure latched the batch.
        if (completed) {
            for (std::size_t i = 0; i < reads.size(); ++i) {
                if (reported[i]) { continue; }
                QueuedReadResult r;
                r.index = i;
                r.destination_bytes = reads[i].destination.size();
                r.requested_bytes = reads[i].destination.size();
                r.aligned_bytes = 0;
                r.bytes_read = 0;
                r.error = first_err != 0 ? first_err : EIO;
                r.attempts = 0;
                r.direct = direct;
                r.padding_complete = false;
                r.fate = QueuedReadFate::NeverSubmitted;
                r.never_submitted_ops = 1;
                try {
                    completed(r);
                } catch (...) {
                    if (!result_err) { result_err = std::current_exception(); }
                }
            }
        }
        if (first_err != 0) {
#if defined(__linux__)
            if (direct && (first_err == EINVAL || first_err == EOPNOTSUPP)) {
                throw DirectReadUnsupported("file read queue: unsupported direct I/O");
            }
#endif
            throw FileReadError("file read queue: " + paths[err_file].string() +
                                (first_err == -1 ? " ends early"
                                                 : " read failed (error " +
                                                       std::to_string(first_err) + ")"));
        }
        if (callback_err) { std::rethrow_exception(callback_err); }
        if (result_err) { std::rethrow_exception(result_err); }
        if (submitted_err) { std::rethrow_exception(submitted_err); }
    }

    std::deque<PendingSubmission> pending_;
    // Exact set of submissions the kernel accepted and has not completed. A completion for a tag
    // outside this set is late or duplicate and must never be applied to the current read.
    std::unordered_set<std::uint64_t> outstanding_tags_;
    std::uint64_t outstanding() const noexcept { return outstanding_tags_.size(); }
    std::uint64_t consumed_count_ = 0;
    bool cancel_issued_ = false;
    unsigned enter_failures_ = 0;
    std::uint64_t late_completions_ = 0;
    static constexpr unsigned kMaxEnterFailures = 1024;
};

std::unique_ptr<FileReadQueue> FileReadQueue::open(
    std::span<const std::filesystem::path> paths, bool direct, std::size_t depth) {
    if (depth == 0 || depth > 1024) { throw std::invalid_argument("file read queue: depth must be 1..1024"); }
    auto impl = std::make_unique<Impl>(direct, depth);
    if (!impl->initialize(paths)) { return nullptr; }
    return std::unique_ptr<FileReadQueue>(new FileReadQueue(std::move(impl)));
}

FileReadQueue::FileReadQueue(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
FileReadQueue::~FileReadQueue() = default;
void FileReadQueue::read(std::span<const QueuedFileRead> reads) {
    impl_->read(reads, {}, {}, {});
}
void FileReadQueue::read(std::span<const QueuedFileRead> reads,
                         const std::function<void(std::size_t)>& landed) {
    impl_->read(reads, landed, {}, {});
}
void FileReadQueue::read(std::span<const QueuedFileRead> reads,
                         const std::function<void(std::size_t)>& landed,
                         const std::function<void(const QueuedReadResult&)>& completed) {
    impl_->read(reads, landed, completed, {});
}
void FileReadQueue::read(std::span<const QueuedFileRead> reads,
                         const std::function<void(std::size_t)>& landed,
                         const std::function<void(const QueuedReadResult&)>& completed,
                         const std::function<void(std::size_t)>& submitted) {
    impl_->read(reads, landed, completed, submitted);
}
const char* FileReadQueue::backend() const noexcept {
#ifdef _WIN32
    return "iocp";
#elif defined(__linux__)
    return "io_uring";
#else
    return "none";
#endif
}

} // namespace ninfer
