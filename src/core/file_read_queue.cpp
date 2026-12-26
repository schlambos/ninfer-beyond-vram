#include "core/file_read_queue.h"
#include "core/file_read_error.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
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

namespace ninfer {
namespace {
constexpr std::size_t kAlignment = 4096;
[[maybe_unused]] constexpr std::uint64_t kCancelCompletion = std::uint64_t{1} << 63;

struct AlignedFree {
    void operator()(std::uint8_t* p) const noexcept {
        ::operator delete(p, std::align_val_t{kAlignment});
    }
};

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
    bool done = false;
    bool active = false;
    bool needs_copy = false;
    bool direct = false;
    bool result_reported = false;
};

#if defined(__linux__)
unsigned acquire(unsigned* p) { return std::atomic_ref<unsigned>(*p).load(std::memory_order_acquire); }
void release(unsigned* p, unsigned value) {
    std::atomic_ref<unsigned>(*p).store(value, std::memory_order_release);
}
long current_tid() noexcept {
    return static_cast<long>(::syscall(__NR_gettid));
}
#endif
} // namespace

struct FileReadQueue::Impl {
    bool direct;
    std::vector<ReadSlot> slots;
    std::vector<std::filesystem::path> paths;
    std::vector<std::size_t> order;
#ifdef _WIN32
    HANDLE port = nullptr;
    std::vector<HANDLE> files;
    std::vector<OVERLAPPED> positions;
#elif defined(__linux__)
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
#endif

    Impl(bool direct_io, std::size_t depth) : direct(direct_io), slots(depth) {
        for (auto& slot : slots) { slot.done = true; }
    }

#if defined(__linux__)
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
            ring = static_cast<int>(::syscall(__NR_io_uring_setup, slots.size(), &params));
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
        completions = reinterpret_cast<io_uring_cqe*>(static_cast<std::uint8_t*>(cq_map) + params.cq_off.cqes);
        ring_tid = current_tid();
        if (!files.empty()) {
            if (::syscall(__NR_io_uring_register, ring, IORING_REGISTER_FILES, files.data(),
                          static_cast<unsigned>(files.size())) == 0) {
                fixed_files = true;
            }
        }
        return true;
    }
#endif

    ~Impl() {
#ifdef _WIN32
        for (const auto file : files) { CloseHandle(file); }
        if (port != nullptr) { CloseHandle(port); }
#elif defined(__linux__)
        close_ring();
        for (const int file : files) { ::close(file); }
#endif
    }

    bool initialize(std::span<const std::filesystem::path> input) {
        paths.assign(input.begin(), input.end());
#ifdef _WIN32
        positions.resize(slots.size());
        files.reserve(paths.size());
        port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0,
                                      static_cast<DWORD>(std::numeric_limits<LONG>::max()));
        if (port == nullptr) { throw std::runtime_error("file read queue: cannot create IOCP"); }
        for (const auto& path : paths) {
            DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
            if (direct) { flags |= FILE_FLAG_NO_BUFFERING; }
            const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, flags, nullptr);
            if (file == INVALID_HANDLE_VALUE) {
                throw std::runtime_error("file read queue: cannot open " + path.string() +
                                         " (error " + std::to_string(GetLastError()) + ")");
            }
            files.push_back(file);
            if (CreateIoCompletionPort(file, port, 0, 0) == nullptr) {
                throw std::runtime_error("file read queue: cannot attach " + path.string() + " to IOCP");
            }
        }
        return true;
#elif defined(__linux__)
        files.reserve(paths.size());
        for (const auto& path : paths) {
            const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
            if (file < 0 && direct && (errno == EINVAL || errno == EOPNOTSUPP)) return false;
            if (file < 0) {
                throw std::runtime_error("file read queue: cannot open " + path.string() + ": " +
                                         std::strerror(errno));
            }
            files.push_back(file);
        }
        return setup_ring_for_current_thread();
#else
        return false;
#endif
    }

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
        slot.dest_bytes = read.destination.size();
        slot.aligned_bytes = 0;
        if (slot.done) {
            slot.prefix = 0;
            slot.offset = read.offset;
            slot.needed = 0;
            slot.requested = 0;
            slot.data = read.destination.data();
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

    void enqueue(std::size_t index, std::size_t file) noexcept {
        auto& slot = slots[index];
        ++slot.attempts;
        const auto offset = slot.offset + slot.have;
#ifdef _WIN32
        auto& position = positions[index];
        position = {};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32);
        const BOOL ok = ReadFile(files[file], slot.data + slot.have,
                                 static_cast<DWORD>(slot.requested - slot.have), nullptr, &position);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            slot.error = static_cast<int>(GetLastError());
            slot.done = true;
        }
#elif defined(__linux__)
        const unsigned tail = acquire(sq_tail);
        const unsigned entry = tail & *sq_mask;
        auto& sqe = entries[entry];
        sqe = {};
        sqe.opcode = IORING_OP_READ;
        sqe.fd = fixed_files ? static_cast<int>(file) : files[file];
        if (fixed_files) { sqe.flags = IOSQE_FIXED_FILE; }
        sqe.off = offset;
        sqe.addr = reinterpret_cast<std::uintptr_t>(slot.data + slot.have);
        sqe.len = static_cast<std::uint32_t>(slot.requested - slot.have);
        sqe.user_data = index;
        sq_array[entry] = entry;
        release(sq_tail, tail + 1);
#else
        (void)file;
        (void)offset;
#endif
    }

    bool try_complete(std::pair<std::size_t, std::int64_t>& out) noexcept {
#if defined(__linux__)
        while (acquire(cq_head) != acquire(cq_tail)) {
            const unsigned head = acquire(cq_head);
            const auto cqe = completions[head & *cq_mask];
            release(cq_head, head + 1);
            if ((cqe.user_data & kCancelCompletion) != 0) { continue; }
            out = {static_cast<std::size_t>(cqe.user_data), cqe.res};
            return true;
        }
#else
        (void)out;
#endif
        return false;
    }

    // Combined submit + optional wait-for-1-CQE in a single io_uring_enter syscall.
    // On a persistent enter error, live reads are cancelled by user_data and both read and
    // cancellation completions are drained before read() releases any caller/bounce buffer
    // (adapted from 13thblade/ninfer-all-QSA qsa-lookahead 91af426b5).
    void submit_and_wait(bool& cancel_issued) noexcept {
#if defined(__linux__)
        for (;;) {
            const unsigned shead = acquire(sq_head), stail = acquire(sq_tail);
            const unsigned to_submit = stail - shead;
            const bool have_cqe = acquire(cq_head) != acquire(cq_tail);
            if (to_submit == 0 && have_cqe) { return; }
            const unsigned min_complete = have_cqe ? 0U : 1U;
            const unsigned flags = min_complete ? IORING_ENTER_GETEVENTS : 0U;
            const long result = ::syscall(__NR_io_uring_enter, ring, to_submit, min_complete,
                                          flags, nullptr, 0);
            if (result >= 0) {
                if (acquire(sq_head) == stail && (acquire(cq_head) != acquire(cq_tail) || min_complete == 0)) {
                    return;
                }
                continue;
            }
            if (errno == EINTR) { continue; }
            const int error = errno;
            const unsigned consumed = acquire(sq_head);
            for (unsigned item = consumed; item != stail; ++item) {
                const std::uint64_t data = entries[sq_array[item & *sq_mask]].user_data;
                if ((data & kCancelCompletion) != 0) { continue; }
                auto& slot = slots[data];
                slot.error = error;
                slot.done = true;
            }
            release(sq_tail, consumed);
            if (!cancel_issued) {
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    if (slots[i].done) { continue; }
                    const unsigned tail = acquire(sq_tail);
                    const unsigned entry = tail & *sq_mask;
                    auto& sqe = entries[entry];
                    sqe = {};
                    sqe.opcode = IORING_OP_ASYNC_CANCEL;
                    sqe.addr = i;
                    sqe.user_data = kCancelCompletion | i;
                    sq_array[entry] = entry;
                    release(sq_tail, tail + 1);
                }
                const unsigned cshend = acquire(sq_head), cstail = acquire(sq_tail);
                if (cstail != cshend) {
                    const long cr = ::syscall(__NR_io_uring_enter, ring, cstail - cshend, 0, 0,
                                              nullptr, 0);
                    if (cr < 0) {
                        for (unsigned item = cshend; item != cstail; ++item) {
                            const std::uint64_t data = entries[sq_array[item & *sq_mask]].user_data;
                            if ((data & kCancelCompletion) == 0) {
                                auto& slot = slots[data];
                                if (!slot.done) {
                                    slot.error = error;
                                    slot.done = true;
                                }
                            }
                        }
                        release(sq_tail, cshend);
                    }
                }
                cancel_issued = true;
            }
            if (have_cqe) { return; }
            if (acquire(sq_head) == acquire(sq_tail) && acquire(cq_head) == acquire(cq_tail)) {
                std::this_thread::yield();
            }
        }
#else
        (void)cancel_issued;
#endif
    }

#ifdef _WIN32
    std::pair<std::size_t, std::int64_t> complete() noexcept {
        for (;;) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* position = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &position, INFINITE);
            if (position != nullptr) {
                return {static_cast<std::size_t>(position - positions.data()),
                        ok ? std::int64_t(bytes) : -std::int64_t(GetLastError())};
            }
            for (const auto file : files) { CancelIoEx(file, nullptr); }
            std::this_thread::yield();
        }
    }
#endif

    void read(std::span<const QueuedFileRead> reads,
              const std::function<void(std::size_t)>& landed,
              const std::function<void(const QueuedReadResult&)>& completed) {
        if (reads.empty()) { return; }
#if defined(__linux__)
        if (single_issuer && current_tid() != ring_tid) {
            if (!setup_ring_for_current_thread()) {
                throw FileReadError("file read queue: cannot rebind io_uring ring to worker thread");
            }
        }
#endif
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

        std::size_t next = 0;
        std::size_t in_flight = 0;
        int first_err = 0;
        std::size_t err_file = 0;
        std::exception_ptr callback_err, result_err;

        auto report_result = [&](std::size_t s) {
            auto& slot = slots[s];
            if (slot.result_reported) { return; }
            slot.result_reported = true;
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
            while (next < order.size() && first_err == 0 && !callback_err && !result_err) {
                const std::size_t orig = order[next++];
                prepare_one(s, orig, reads[orig]);
                if (slots[s].done) {
                    report_result(s);
                    if (landed) {
                        try { landed(orig); } catch (...) { callback_err = std::current_exception(); }
                    }
                    continue;
                }
                enqueue(s, reads[orig].file);
                if (slots[s].done) {
                    if (slots[s].error != 0 && first_err == 0) {
                        first_err = slots[s].error;
                        err_file = slots[s].file;
                    }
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
            if (slot.active) {
                slot.active = false;
                if (in_flight > 0) { --in_flight; }
            }
            if (slot.error != 0) {
                if (first_err == 0) {
                    first_err = slot.error;
                    err_file = slot.file;
                }
            } else if (first_err == 0 && !callback_err && !result_err) {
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

        [[maybe_unused]] auto handle_cqe = [&](std::size_t idx, std::int64_t result) {
            auto& slot = slots[idx];
            if (result <= 0) {
                slot.error = result < 0 ? static_cast<int>(-result) : -1;
                slot.done = true;
            } else {
                slot.have += static_cast<std::size_t>(result);
                if (slot.have >= slot.needed) {
                    slot.done = true;
                } else if (direct && slot.have % kAlignment != 0) {
                    slot.error = -1;
                    slot.done = true;
                } else {
                    enqueue(idx, slot.file);
                    return;
                }
            }
            finish_slot(idx);
        };

        [[maybe_unused]] bool cancel_flag = false;
        while (in_flight > 0) {
#if defined(__linux__)
            submit_and_wait(cancel_flag);
            for (std::size_t s = 0; s < slots.size(); ++s) {
                if (slots[s].active && slots[s].done) { finish_slot(s); }
            }
            std::pair<std::size_t, std::int64_t> cqe;
            while (in_flight > 0 && try_complete(cqe)) {
                handle_cqe(cqe.first, cqe.second);
            }
#elif defined(_WIN32)
            auto cqe = complete();
            handle_cqe(cqe.first, cqe.second);
#endif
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
    impl_->read(reads, {}, {});
}
void FileReadQueue::read(std::span<const QueuedFileRead> reads,
                         const std::function<void(std::size_t)>& landed) {
    impl_->read(reads, landed, {});
}
void FileReadQueue::read(std::span<const QueuedFileRead> reads,
                         const std::function<void(std::size_t)>& landed,
                         const std::function<void(const QueuedReadResult&)>& completed) {
    impl_->read(reads, landed, completed);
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
