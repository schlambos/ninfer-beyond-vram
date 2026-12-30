#include "core/file_read_queue.h"
#include "core/file_read_error.h"
#include "core/file_read_queue_ring.h"

#include <algorithm>
#include <array>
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
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <unordered_map>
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
#    include <sys/stat.h>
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
    std::uint64_t active_read_tag = 0;
    std::uint64_t active_cancel_tag = 0;
    bool has_active_read_tag = false;
    bool has_active_cancel_tag = false;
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
    struct FixedRegion {
        std::uintptr_t base = 0;
        std::uintptr_t end  = 0;
        std::uint16_t idx   = 0;
    };

    bool direct = false;
    int ring = -1;
    long ring_tid = -1;
    bool single_issuer = false;
    bool sqpoll = false;
    bool fixed_files = false;
    bool fixed_buffers = false;
    std::vector<int> files;
    std::vector<std::pair<void*, std::size_t>> saved_regions;
    std::vector<FixedRegion> fixed_regions;
    void* sq_map = MAP_FAILED;
    void* cq_map = MAP_FAILED;
    void* entries_map = MAP_FAILED;
    std::size_t sq_bytes = 0, cq_bytes = 0, entries_bytes = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    unsigned *sq_flags = nullptr;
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
        sqpoll = false;
        fixed_files = false;
        fixed_buffers = false;
        fixed_regions.clear();
        sq_flags = nullptr;
    }

    // Register contiguous host slabs with IORING_REGISTER_BUFFERS (adapted from V3sr/chonk.cpp
    // 98632185a fixed-buffer pattern). Splits any region > 1 GiB (kernel SZ_1G iovec cap) and
    // gracefully falls back to IORING_OP_READ if RLIMIT_MEMLOCK or kernel rejects registration.
    bool apply_fixed_buffers() noexcept {
        fixed_buffers = false;
        fixed_regions.clear();
        if (ring < 0 || saved_regions.empty()) { return false; }
        constexpr std::size_t kMaxIovecBytes = std::size_t(1) << 30;
        constexpr std::size_t kMaxIovecs = 1024;
        std::vector<iovec> iovs;
        std::vector<FixedRegion> regs;
        iovs.reserve(saved_regions.size());
        regs.reserve(saved_regions.size());
        for (const auto& [ptr, bytes] : saved_regions) {
            if (!ptr || bytes == 0) { continue; }
            auto* cur = static_cast<std::uint8_t*>(ptr);
            std::size_t rem = bytes;
            while (rem > 0 && iovs.size() < kMaxIovecs) {
                const std::size_t take = std::min(rem, kMaxIovecBytes);
                const auto idx = static_cast<std::uint16_t>(iovs.size());
                iovs.push_back(iovec{cur, take});
                const auto b = reinterpret_cast<std::uintptr_t>(cur);
                regs.push_back(FixedRegion{b, b + take, idx});
                cur += take;
                rem -= take;
            }
        }
        if (iovs.empty()) { return false; }
        (void)::syscall(__NR_io_uring_register, ring, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        if (::syscall(__NR_io_uring_register, ring, IORING_REGISTER_BUFFERS, iovs.data(),
                      static_cast<unsigned>(iovs.size())) != 0) {
            return false;
        }
        std::sort(regs.begin(), regs.end(),
                  [](const FixedRegion& a, const FixedRegion& b) { return a.base < b.base; });
        fixed_regions = std::move(regs);
        fixed_buffers = true;
        return true;
    }

    bool register_buffers(std::span<const std::pair<void*, std::size_t>> regions) {
        saved_regions.assign(regions.begin(), regions.end());
        return apply_fixed_buffers();
    }

    int find_fixed_buf(const void* addr, std::size_t len) const noexcept {
        if (!fixed_buffers || fixed_regions.empty() || len == 0) { return -1; }
        const auto a = reinterpret_cast<std::uintptr_t>(addr);
        const auto e = a + len;
        if (e < a) { return -1; }
        std::size_t lo = 0, hi = fixed_regions.size();
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (fixed_regions[mid].base <= a) { lo = mid + 1; }
            else { hi = mid; }
        }
        if (lo == 0) { return -1; }
        const auto& r = fixed_regions[lo - 1];
        return (a >= r.base && e <= r.end) ? static_cast<int>(r.idx) : -1;
    }

    bool setup_ring_for_current_thread() {
        close_ring();
        io_uring_params params{};
        const char* sqp_env = std::getenv("NINFER_IO_SQPOLL");
        const bool want_sqpoll = (sqp_env && sqp_env[0] == '1' && sqp_env[1] == '\0');
        unsigned sqpoll_cpu = 4;
        if (const char* ce = std::getenv("NINFER_IO_SQPOLL_CPU"); ce && ce[0]) {
            const long v = std::strtol(ce, nullptr, 10);
            if (v >= 0 && v < 1024) { sqpoll_cpu = static_cast<unsigned>(v); }
        }
        if (want_sqpoll) {
#ifdef IORING_SETUP_SQPOLL
            params = {};
            params.flags = IORING_SETUP_SQPOLL;
#    ifdef IORING_SETUP_SQ_AFF
            params.flags |= IORING_SETUP_SQ_AFF;
            params.sq_thread_cpu = sqpoll_cpu;
#    endif
            params.sq_thread_idle = 2000;
            ring = static_cast<int>(::syscall(__NR_io_uring_setup, depth, &params));
            if (ring < 0 && (errno == EINVAL || errno == EPERM)) {
                params = {};
                params.flags = IORING_SETUP_SQPOLL;
                params.sq_thread_idle = 2000;
                ring = static_cast<int>(::syscall(__NR_io_uring_setup, depth, &params));
            }
            if (ring >= 0) { sqpoll = true; }
#endif
        }
        if (ring < 0) {
            unsigned try_flags[] = {
#if defined(IORING_SETUP_DEFER_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
                IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG,
#endif
#ifdef IORING_SETUP_DEFER_TASKRUN
                IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN,
#endif
#if defined(IORING_SETUP_COOP_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
                IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG,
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
        sq_flags = field(sq_map, params.sq_off.flags);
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
        if (!saved_regions.empty()) {
            (void)apply_fixed_buffers();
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
        const int bidx = self->find_fixed_buf(addr, len);
        if (bidx >= 0) {
            sqe.opcode = IORING_OP_READ_FIXED;
            sqe.buf_index = static_cast<std::uint16_t>(bidx);
        } else {
            sqe.opcode = IORING_OP_READ;
        }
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
        if (!self->sqpoll) {
            release(self->sq_tail, acquire(self->sq_head));
        }
    }

    static int enter(void* ctx, unsigned to_submit, unsigned min_complete, bool wait) {
        auto* self = static_cast<IoUring*>(ctx);
        unsigned flags = wait ? IORING_ENTER_GETEVENTS : 0U;
        if (self->sqpoll) {
            // Full barrier (matching liburing io_uring_smp_mb) between publishing sq_tail
            // and reading sq_flags to prevent x86-64 store-load reordering missing SQ_NEED_WAKEUP.
            std::atomic_thread_fence(std::memory_order_seq_cst);
            const bool need_wake =
                self->sq_flags && (acquire(self->sq_flags) & IORING_SQ_NEED_WAKEUP) != 0;
            if (need_wake) { flags |= IORING_ENTER_SQ_WAKEUP; }
            if (!wait && !need_wake) { return 0; }
        }
        const long result = ::syscall(__NR_io_uring_enter, self->ring, to_submit, min_complete,
                                      flags, nullptr, 0);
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

    struct AsyncMeta {
        bool active = false;
        std::uint32_t group = 0;
        std::uint64_t user_tag = 0;
        std::uint8_t* dest_ptr = nullptr;
        std::size_t dest_len = 0;
    };

    std::vector<AsyncMeta> async_meta_;
    std::vector<std::size_t> async_free_slots_;
    std::size_t async_active_count_ = 0;
    std::array<std::size_t, 8> async_group_counts_{};
    std::size_t async_group_overflow_ = 0;

    // Optional measurement only. The binary record is nine uint64_t fields followed by int64_t:
    // tag, offset, submitted_ns, completed_ns, device, length, file, group, queue_id, result.
    struct TraceSubmission {
        std::uint64_t offset = 0;
        std::uint64_t submitted_ns = 0;
        std::uint64_t length = 0;
        std::uint64_t file = 0;
        std::uint64_t group = 0;
    };
    struct TraceRecord {
        std::uint64_t tag = 0;
        std::uint64_t offset = 0;
        std::uint64_t submitted_ns = 0;
        std::uint64_t completed_ns = 0;
        std::uint64_t device = 0;
        std::uint64_t length = 0;
        std::uint64_t file = 0;
        std::uint64_t group = 0;
        std::uint64_t queue_id = 0;
        std::int64_t result = 0;
    };
    bool trace_enabled_ = false;
    int trace_fd_ = -1;
    std::string trace_path_;
    std::uint64_t trace_queue_id_ = 0;
    std::vector<std::uint64_t> trace_file_devices_;
    std::unordered_map<std::uint64_t, TraceSubmission> trace_pending_;
    std::vector<TraceRecord> trace_records_;

    static std::uint64_t trace_now_ns() noexcept {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    void flush_trace() {
#if defined(__linux__)
        if (!trace_enabled_) { return; }
        const auto* data = reinterpret_cast<const std::uint8_t*>(trace_records_.data());
        std::size_t done = 0;
        const std::size_t bytes = trace_records_.size() * sizeof(TraceRecord);
        while (done < bytes) {
            const ssize_t n = ::write(trace_fd_, data + done, bytes - done);
            if (n < 0 && errno == EINTR) { continue; }
            if (n <= 0) { throw std::runtime_error("file read queue: cannot write SQE trace"); }
            done += static_cast<std::size_t>(n);
        }
        trace_records_.clear();
#endif
    }

    void write_trace_meta() {
        if (!trace_enabled_) { return; }
        const std::string meta_path = trace_path_ + ".files";
        std::FILE* meta = std::fopen(meta_path.c_str(), "a");
        if (!meta) { throw std::runtime_error("file read queue: cannot write SQE trace metadata"); }
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const std::uint64_t device = i < trace_file_devices_.size()
                ? trace_file_devices_[i] : 0;
            std::fprintf(meta, "%llu %zu %llu %s\n",
                         static_cast<unsigned long long>(trace_queue_id_), i,
                         static_cast<unsigned long long>(device), paths[i].string().c_str());
        }
        if (std::fclose(meta) != 0) {
            throw std::runtime_error("file read queue: cannot close SQE trace metadata");
        }
    }

    void trace_completion(std::uint64_t tag, std::int64_t result) {
        if (!trace_enabled_ || tag_is_cancel(tag)) { return; }
        const std::uint64_t completed_ns = trace_now_ns();
        const auto it = trace_pending_.find(tag);
        if (it == trace_pending_.end()) { return; }
        const auto& submission = it->second;
        TraceRecord record;
        record.tag = tag;
        record.offset = submission.offset;
        record.submitted_ns = submission.submitted_ns;
        record.completed_ns = completed_ns;
        record.device = submission.file < trace_file_devices_.size()
            ? trace_file_devices_[static_cast<std::size_t>(submission.file)] : 0;
        record.length = submission.length;
        record.file = submission.file;
        record.group = submission.group;
        record.queue_id = trace_queue_id_;
        record.result = result;
        trace_records_.push_back(record);
        trace_pending_.erase(it);
    }

    Impl(bool direct_io, std::size_t depth)
        : direct(direct_io), slots(depth), async_meta_(depth) {
        async_free_slots_.reserve(depth);
        for (std::size_t i = depth; i > 0; --i) {
            slots[i - 1].done = true;
            async_free_slots_.push_back(i - 1);
        }
        trace_queue_id_ = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(this));
#if defined(__linux__)
        if (const char* path = std::getenv("NINFER_FILE_READ_TRACE");
            path && path[0] && path[0] != '0') {
            trace_path_ = path;
            trace_fd_ = ::open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0666);
            if (trace_fd_ < 0) {
                throw std::runtime_error("file read queue: cannot open SQE trace");
            }
            trace_enabled_ = true;
            trace_pending_.reserve(1024);
            trace_records_.reserve(65536);
        }
#endif
    }

    ~Impl() {
        if (async_active_count_ > 0) {
            try { drain_async({}); } catch (...) {}
        }
        try { flush_trace(); } catch (...) {}
#if defined(__linux__)
        if (trace_fd_ >= 0) {
            ::fsync(trace_fd_);
            ::close(trace_fd_);
        }
#endif
        if (ops.destroy) { ops.destroy(ops.ctx); ops.ctx = nullptr; }
    }

    bool initialize(std::span<const std::filesystem::path> input) {
        paths.assign(input.begin(), input.end());
        trace_file_devices_.clear();
        trace_file_devices_.reserve(paths.size());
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
            struct stat st {};
            trace_file_devices_.push_back(
                ::fstat(file, &st) == 0 ? static_cast<std::uint64_t>(st.st_dev) : 0);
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
        ops.supports_submit_and_wait = true;
        write_trace_meta();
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
            if (async_active_count_ > 0) { drain_async({}); }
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
    bool enqueue(std::size_t index, std::size_t file,
                 std::uint64_t group = std::numeric_limits<std::uint64_t>::max()) {
        auto& slot = slots[index];
        ++slot.attempts;
        ++slot.seq;
        const auto offset = slot.offset + slot.have;
        const std::uint64_t tag = make_tag(index, slot.seq);
        if (trace_enabled_) {
            TraceSubmission submission;
            submission.offset = offset;
            submission.length = slot.requested - slot.have;
            submission.file = file;
            submission.group = group;
            auto [it, inserted] = trace_pending_.insert_or_assign(tag, submission);
            (void)inserted;
            it->second.submitted_ns = trace_now_ns();
        }
        if (!ops.queue_read(ops.ctx, index, tag, file, offset, slot.data + slot.have,
                            slot.requested - slot.have)) {
            if (trace_enabled_) { trace_pending_.erase(tag); }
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
        if (async_active_count_ > 0) { drain_async({}); }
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

        // Interleave across distinct files within each priority wave only when reads exceed
        // queue depth (keeps both NVMe drives busy on giant batches while preserving exact
        // (priority, offset, file) order whenever reads fit in depth or share one file).
        if (reads.size() > slots.size() && paths.size() > 1) {
            std::size_t run_begin = 0;
            while (run_begin < order.size()) {
                const auto prio = reads[order[run_begin]].priority;
                std::size_t run_end = run_begin + 1;
                while (run_end < order.size() && reads[order[run_end]].priority == prio) {
                    ++run_end;
                }
                if (run_end - run_begin > slots.size()) {
                    std::vector<std::vector<std::size_t>> buckets(paths.size());
                    std::size_t active_files = 0;
                    for (std::size_t k = run_begin; k < run_end; ++k) {
                        const std::size_t f = reads[order[k]].file;
                        if (f < buckets.size()) {
                            if (buckets[f].empty()) { ++active_files; }
                            buckets[f].push_back(order[k]);
                        }
                    }
                    if (active_files > 1) {
                        std::size_t out_pos = run_begin;
                        std::vector<std::size_t> curs(buckets.size(), 0);
                        while (out_pos < run_end) {
                            for (std::size_t f = 0; f < buckets.size(); ++f) {
                                if (curs[f] < buckets[f].size()) {
                                    order[out_pos++] = buckets[f][curs[f]++];
                                }
                            }
                        }
                    }
                }
                run_begin = run_end;
            }
        }

        pending_.clear();
        clear_outstanding_tags();
        cancel_issued_ = false;
        enter_failures_ = 0;
        consumed_count_ = ops.consumed ? ops.consumed(ops.ctx) : 0;
        std::size_t next = 0;
        std::size_t in_flight = 0;
        int first_err = 0;
        std::size_t err_file = 0;
        std::exception_ptr callback_err, result_err, submitted_err;

        reported_.assign(reads.size(), 0);
        auto& reported = reported_;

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
            if (!erase_outstanding_tag(idx, tag)) {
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
                insert_outstanding_tag(entry.slot, entry.tag);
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
                // Blocking is only legitimate while an accepted submission can still complete,
                // or on Linux io_uring where enter(to_submit, 1, GETEVENTS) atomically submits
                // and waits in one syscall (eliminating the double io_uring_enter on batch start).
                const bool may_block =
                    outstanding_count_ > 0 || (ops.supports_submit_and_wait && to_submit > 0);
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
                if (outstanding_count_ == 0 && !ops.has_cqe(ops.ctx)) {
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
                trace_completion(tag, res);
                handle_completion(tag, res);
                if (in_flight == 0) { break; }
            }
            flush_trace();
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

    void clear_outstanding_tags() noexcept {
        for (auto& s : slots) {
            s.has_active_read_tag = false;
            s.has_active_cancel_tag = false;
            s.active_read_tag = 0;
            s.active_cancel_tag = 0;
        }
        overflow_tags_.clear();
        outstanding_count_ = 0;
    }

    void insert_outstanding_tag(std::size_t idx, std::uint64_t tag) {
        if (idx < slots.size()) {
            auto& s = slots[idx];
            if (tag_is_cancel(tag)) {
                if (!s.has_active_cancel_tag) {
                    s.active_cancel_tag = tag;
                    s.has_active_cancel_tag = true;
                    ++outstanding_count_;
                    return;
                }
                if (s.active_cancel_tag == tag) { return; }
            } else {
                if (!s.has_active_read_tag) {
                    s.active_read_tag = tag;
                    s.has_active_read_tag = true;
                    ++outstanding_count_;
                    return;
                }
                if (s.active_read_tag == tag) { return; }
            }
        }
        if (std::find(overflow_tags_.begin(), overflow_tags_.end(), tag) == overflow_tags_.end()) {
            overflow_tags_.push_back(tag);
            ++outstanding_count_;
        }
    }

    bool erase_outstanding_tag(std::size_t idx, std::uint64_t tag) noexcept {
        if (idx < slots.size()) {
            auto& s = slots[idx];
            if (tag_is_cancel(tag)) {
                if (s.has_active_cancel_tag && s.active_cancel_tag == tag) {
                    s.has_active_cancel_tag = false;
                    s.active_cancel_tag = 0;
                    --outstanding_count_;
                    return true;
                }
            } else {
                if (s.has_active_read_tag && s.active_read_tag == tag) {
                    s.has_active_read_tag = false;
                    s.active_read_tag = 0;
                    --outstanding_count_;
                    return true;
                }
            }
        }
        for (std::size_t i = 0; i < overflow_tags_.size(); ++i) {
            if (overflow_tags_[i] == tag) {
                overflow_tags_[i] = overflow_tags_.back();
                overflow_tags_.pop_back();
                --outstanding_count_;
                return true;
            }
        }
        return false;
    }

    std::deque<PendingSubmission> pending_;
    std::vector<char> reported_;
    // O(1) zero-alloc flat per-slot active tag tracking (replaces std::unordered_set per-I/O heap
    // churn); overflow_tags_ handles rare multi-tag edge cases with zero steady-state allocations.
    std::vector<std::uint64_t> overflow_tags_;
    std::size_t outstanding_count_ = 0;
    std::uint64_t outstanding() const noexcept { return outstanding_count_; }
    std::uint64_t consumed_count_ = 0;
    bool cancel_issued_ = false;
    unsigned enter_failures_ = 0;
    std::uint64_t late_completions_ = 0;
    static constexpr unsigned kMaxEnterFailures = 1024;

    // -----------------------------------------------------------------------
    // Persistent multi-group async io_uring path (Wave 3)
    // -----------------------------------------------------------------------
    [[nodiscard]] bool async_supported() const noexcept {
#if defined(__linux__) && !defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
        return ops.ctx != nullptr && ops.supports_submit_and_wait;
#else
        return false;
#endif
    }

    [[nodiscard]] std::size_t async_group_inflight(std::uint32_t group) const noexcept {
        return group < async_group_counts_.size() ? async_group_counts_[group] : async_group_overflow_;
    }

    void async_inc_group(std::uint32_t group) noexcept {
        if (group < async_group_counts_.size()) { ++async_group_counts_[group]; }
        else { ++async_group_overflow_; }
        ++async_active_count_;
    }

    void async_dec_group(std::uint32_t group) noexcept {
        if (group < async_group_counts_.size()) {
            if (async_group_counts_[group] > 0) { --async_group_counts_[group]; }
        } else {
            if (async_group_overflow_ > 0) { --async_group_overflow_; }
        }
        if (async_active_count_ > 0) { --async_active_count_; }
    }

    QueuedReadResult build_async_result(std::size_t s, const AsyncMeta& meta) const noexcept {
        const auto& slot = slots[s];
        QueuedReadResult r;
        r.index = 0;
        r.destination_bytes = slot.dest_bytes;
        r.requested_bytes = slot.dest_bytes;
        r.aligned_bytes = slot.aligned_bytes;
        r.bytes_read = slot.have;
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
        (void)meta;
        return r;
    }

    void async_settle_accepted() {
        const std::uint64_t consumed = ops.consumed(ops.ctx);
        while (!pending_.empty() && consumed_count_ < consumed) {
            const PendingSubmission entry = pending_.front();
            pending_.pop_front();
            ++consumed_count_;
            insert_outstanding_tag(entry.slot, entry.tag);
            auto& slot = slots[entry.slot];
            if (entry.cancel) { continue; }
            ++slot.accepted_ops;
            ++slot.outstanding;
            slot.kernel_owns = true;
        }
    }

    void async_complete_slot(std::size_t s, const FileReadQueue::AsyncCompleteFn& on_done) {
        auto& slot = slots[s];
        auto& meta = async_meta_[s];
        if (!meta.active) { return; }
        if (slot.error == 0 && slot.needs_copy && meta.dest_ptr != nullptr && meta.dest_len > 0) {
            std::memcpy(meta.dest_ptr, slot.data + slot.prefix, meta.dest_len);
        }
        const QueuedReadResult r = build_async_result(s, meta);
        const std::uint64_t user_tag = meta.user_tag;
        const std::uint32_t group = meta.group;
        meta.active = false;
        meta.dest_ptr = nullptr;
        meta.dest_len = 0;
        slot.active = false;
        slot.finished = true;
        async_dec_group(group);
        if (!slot.quarantined) { async_free_slots_.push_back(s); }
        if (on_done) { on_done(user_tag, r); }
    }

    int async_flush_pending(bool wait, const FileReadQueue::AsyncCompleteFn& on_done) {
        const std::uint64_t consumed = ops.consumed(ops.ctx);
        const std::uint64_t submitted_total = consumed_count_ + pending_.size();
        const unsigned to_submit = static_cast<unsigned>(
            submitted_total > consumed ? (submitted_total - consumed) : 0);
        const bool have_cqe = ops.has_cqe(ops.ctx);
        const bool do_wait = wait && !have_cqe && (outstanding_count_ > 0 || to_submit > 0);
        if (to_submit == 0 && !do_wait) { return 0; }
        const unsigned min_complete = do_wait ? 1U : 0U;
        const int error = ops.enter(ops.ctx, to_submit, min_complete, do_wait);
        async_settle_accepted();
        if (error != 0 && error != EINTR) {
            std::vector<std::size_t> failed_slots;
            for (const auto& entry : pending_) {
                if (entry.cancel) { continue; }
                auto& slot = slots[entry.slot];
                ++slot.never_submitted_ops;
                if (slot.outstanding == 0 && !slot.done) {
                    slot.error = error;
                    slot.fate = QueuedReadFate::NeverSubmitted;
                    slot.done = true;
                    failed_slots.push_back(entry.slot);
                }
            }
            pending_.clear();
            if (ops.rollback) { ops.rollback(ops.ctx); }
            consumed_count_ = ops.consumed(ops.ctx);
            for (const std::size_t fs : failed_slots) {
                async_complete_slot(fs, on_done);
            }
        }
        return error;
    }

    std::size_t reap_async_cqes(const FileReadQueue::AsyncCompleteFn& on_done) {
        std::size_t completed_n = 0;
        bool need_resubmit = false;
        std::uint64_t tag = 0;
        std::int64_t res = 0;
        while (ops.poll(ops.ctx, &tag, &res)) {
            trace_completion(tag, res);
            const std::size_t idx = tag_slot(tag);
            const bool is_cancel = tag_is_cancel(tag);
            if (!erase_outstanding_tag(idx, tag)) {
                ++late_completions_;
                continue;
            }
            if (idx >= slots.size() || is_cancel) { continue; }
            auto& slot = slots[idx];
            if (!async_meta_[idx].active) {
                ++slot.late_ops;
                continue;
            }
            ++slot.completed_ops;
            if (slot.outstanding > 0) { --slot.outstanding; }
            if (slot.outstanding == 0) { slot.kernel_owns = false; }
            if (res <= 0) {
                slot.error = res < 0 ? static_cast<int>(-res) : -1;
                slot.fate = slot.error == ECANCELED ? QueuedReadFate::Cancelled
                                                    : QueuedReadFate::Failed;
                slot.done = true;
            } else {
                slot.have += static_cast<std::size_t>(res);
                if (slot.have >= slot.needed) {
                    slot.fate = QueuedReadFate::Completed;
                    slot.done = true;
                } else if (direct && (slot.have % kAlignment) != 0) {
                    slot.error = -1;
                    slot.fate = QueuedReadFate::Failed;
                    slot.done = true;
                } else if (slot.outstanding == 0) {
                    if (!enqueue(idx, slot.file, async_meta_[idx].group)) {
                        ++slot.never_submitted_ops;
                        slot.error = EAGAIN;
                        slot.fate = QueuedReadFate::NeverSubmitted;
                        slot.done = true;
                    } else {
                        need_resubmit = true;
                    }
                }
            }
            if (slot.done && slot.outstanding == 0) {
                ++completed_n;
                async_complete_slot(idx, on_done);
            }
        }
        flush_trace();
        if (need_resubmit && !pending_.empty()) {
            (void)async_flush_pending(/*wait=*/false, on_done);
        }
        return completed_n;
    }

    std::size_t submit_async(std::span<const FileReadQueue::AsyncReadOp> reqs,
                             const FileReadQueue::AsyncCompleteFn& on_done) {
        if (reqs.empty() || !async_supported()) { return 0; }
        if (async_active_count_ == 0) {
            rebind_if_needed();
            pending_.clear();
            clear_outstanding_tags();
            consumed_count_ = ops.consumed(ops.ctx);
        }
        std::size_t accepted = 0;
        for (const auto& op : reqs) {
            const auto& r = op.read;
            if (r.file >= paths.size() || r.destination.size() > (1U << 30) ||
                r.offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()) -
                               r.destination.size() - kAlignment) {
                throw std::invalid_argument("file read queue: invalid async file, offset or range");
            }
            if (direct && r.direct_buf != nullptr && !r.destination.empty()) {
                const std::size_t pfx = r.offset % kAlignment;
                const std::size_t req = (pfx + r.destination.size() + kAlignment - 1) & ~(kAlignment - 1);
                if ((reinterpret_cast<std::uintptr_t>(r.direct_buf) % kAlignment) != 0 ||
                    r.direct_cap < req) {
                    throw std::invalid_argument("file read queue: async direct_buf misaligned or too small");
                }
            }
            if (async_free_slots_.empty()) { break; }
            const std::size_t s = async_free_slots_.back();
            async_free_slots_.pop_back();
            prepare_one(s, 0, r);
            if (slots[s].done) {
                AsyncMeta m{};
                m.group = op.group;
                m.user_tag = op.user_tag;
                const QueuedReadResult res = build_async_result(s, m);
                async_free_slots_.push_back(s);
                ++accepted;
                if (on_done) { on_done(op.user_tag, res); }
                continue;
            }
            if (pending_.size() >= slots.size() / 2 && !pending_.empty()) {
                (void)async_flush_pending(/*wait=*/false, on_done);
            }
            if (!enqueue(s, r.file, op.group)) {
                (void)async_flush_pending(/*wait=*/false, on_done);
                if (!enqueue(s, r.file, op.group)) {
                    async_free_slots_.push_back(s);
                    break;
                }
            }
            slots[s].active = true;
            async_meta_[s] = AsyncMeta{true, op.group, op.user_tag,
                                       r.destination.data(), r.destination.size()};
            async_inc_group(op.group);
            ++accepted;
        }
        if (!pending_.empty()) {
            (void)async_flush_pending(/*wait=*/false, on_done);
        }
        return accepted;
    }

    std::size_t poll_async(const FileReadQueue::AsyncCompleteFn& on_done) {
        if (!async_supported() || (async_active_count_ == 0 && pending_.empty())) { return 0; }
        if (!pending_.empty()) { (void)async_flush_pending(/*wait=*/false, on_done); }
        // Under IORING_SETUP_DEFER_TASKRUN / COOP_TASKRUN, completed NVMe CQEs are not posted to
        // the CQ ring until userspace invokes io_uring_enter(..., IORING_ENTER_GETEVENTS).
        // Calling enter(0, 0, wait=true) flushes deferred task_work non-blockingly (min_complete=0).
        if (outstanding_count_ > 0 && !ops.has_cqe(ops.ctx)) {
            (void)ops.enter(ops.ctx, 0, 0, /*wait=*/true);
        }
        return reap_async_cqes(on_done);
    }

    void wait_async_until(const std::function<bool()>& done,
                          const FileReadQueue::AsyncCompleteFn& on_done) {
        if (!async_supported()) { return; }
        if (!pending_.empty()) { (void)async_flush_pending(/*wait=*/false, on_done); }
        reap_async_cqes(on_done);
        while ((!done || !done()) && async_active_count_ > 0) {
            if (ops.has_cqe(ops.ctx)) {
                reap_async_cqes(on_done);
                continue;
            }
            const int err = async_flush_pending(/*wait=*/true, on_done);
            reap_async_cqes(on_done);
            if (err != 0 && err != EINTR && outstanding_count_ == 0 && pending_.empty()) {
                break;
            }
        }
    }

    void wait_async_group(std::uint32_t group, const FileReadQueue::AsyncCompleteFn& on_done) {
        wait_async_until([&]() { return async_group_inflight(group) == 0; }, on_done);
    }

    void drain_async(const FileReadQueue::AsyncCompleteFn& on_done) {
        wait_async_until([&]() { return async_active_count_ == 0; }, on_done);
    }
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

bool FileReadQueue::register_buffers(std::span<const std::pair<void*, std::size_t>> regions) {
#if defined(__linux__) && !defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
    if (!impl_ || !impl_->ops.ctx) { return false; }
    auto* ring = static_cast<IoUring*>(impl_->ops.ctx);
    return ring->register_buffers(regions);
#else
    (void)regions;
    return false;
#endif
}

bool FileReadQueue::using_fixed_buffers() const noexcept {
#if defined(__linux__) && !defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
    if (!impl_ || !impl_->ops.ctx) { return false; }
    return static_cast<const IoUring*>(impl_->ops.ctx)->fixed_buffers;
#else
    return false;
#endif
}

bool FileReadQueue::using_sqpoll() const noexcept {
#if defined(__linux__) && !defined(NINFER_FILE_READ_QUEUE_TEST_BACKEND)
    if (!impl_ || !impl_->ops.ctx) { return false; }
    return static_cast<const IoUring*>(impl_->ops.ctx)->sqpoll;
#else
    return false;
#endif
}

bool FileReadQueue::async_supported() const noexcept {
    return impl_ && impl_->async_supported();
}
std::size_t FileReadQueue::async_inflight() const noexcept {
    return impl_ ? impl_->async_active_count_ : 0;
}
std::size_t FileReadQueue::async_group_inflight(std::uint32_t group) const noexcept {
    return impl_ ? impl_->async_group_inflight(group) : 0;
}
std::size_t FileReadQueue::async_capacity() const noexcept {
    return impl_ ? impl_->slots.size() : 0;
}
std::size_t FileReadQueue::submit_async(std::span<const AsyncReadOp> ops,
                                        const AsyncCompleteFn& on_done) {
    return impl_ ? impl_->submit_async(ops, on_done) : 0;
}
std::size_t FileReadQueue::poll_async(const AsyncCompleteFn& on_done) {
    return impl_ ? impl_->poll_async(on_done) : 0;
}
void FileReadQueue::wait_async_until(const std::function<bool()>& done,
                                     const AsyncCompleteFn& on_done) {
    if (impl_) { impl_->wait_async_until(done, on_done); }
}
void FileReadQueue::wait_async_group(std::uint32_t group, const AsyncCompleteFn& on_done) {
    if (impl_) { impl_->wait_async_group(group, on_done); }
}
void FileReadQueue::drain_async(const AsyncCompleteFn& on_done) {
    if (impl_) { impl_->drain_async(on_done); }
}

} // namespace ninfer
