#include "core/cuda_host_handshake.h"

#include "core/cuda_host_handshake.cuh"
#include "core/device_poll.cuh"
#include "core/device_wait.h"
#include "core/host_service_watch.h"

#include <chrono>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer {
namespace {
using handshake::Atomic;
using handshake::DeviceMailbox;
using handshake::Mailbox;

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

void wait_host(Mailbox& box, bool complete,
               std::uint32_t ready = handshake::kMaxReadyPhases) {
    const auto sequence = Atomic(box.requested).load(cuda::memory_order_acquire);
    auto& phase = ready < handshake::kMaxReadyPhases
                      ? box.ready[ready].value
                      : (complete ? box.completed : box.prepared);
    while (Atomic(phase).load(cuda::memory_order_acquire) != sequence &&
           Atomic(box.aborted).load(cuda::memory_order_acquire) != sequence) {
        std::this_thread::yield();
    }
}

std::int64_t steady_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

__global__ void publish_request(DeviceMailbox mailbox, std::uint32_t tag, std::uint32_t width,
                                std::uint32_t flags) {
    handshake::publish(mailbox, tag, width, flags);
}

__global__ void wait_phase(DeviceMailbox mailbox, bool complete) {
    const auto sequence = *mailbox.sequence;
    auto& phase         = complete ? mailbox.box->completed : mailbox.box->prepared;
    // T6: only the final prepared wait (`!complete`, launched by wait_prepared while
    // capturing) writes a stamp; completed-waits share this kernel and never touch it.
    std::uint64_t enter = 0;
    bool already_ready  = false;
    std::uint32_t tag_now = 0;
    if (!complete) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(enter));
        already_ready = Atomic(phase).load(cuda::memory_order_acquire) == sequence;
        tag_now = Atomic(mailbox.box->tag).load(cuda::memory_order_acquire);
    }
    // Original T2 polling loop preserved verbatim (abort word and #1440 loop compose).
    while (Atomic(phase).load(cuda::memory_order_acquire) != sequence &&
           Atomic(mailbox.box->aborted).load(cuda::memory_order_acquire) != sequence) {
        core::device_poll_pause(256);
    }
    if (!complete) {
        std::uint64_t now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        using U64Atomic = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;
        auto& stamp = mailbox.box->stamps[sequence % handshake::kWaitStamps];
        const bool aborted_now =
            Atomic(mailbox.box->aborted).load(cuda::memory_order_acquire) == sequence;
        std::uint32_t flags = (aborted_now ? handshake::kWaitStampAborted : 0u) |
                              (already_ready ? handshake::kWaitStampAlreadyReady : 0u);
        const auto prev_state = Atomic(stamp.seq_state).load(cuda::memory_order_relaxed);
        // Odd seq_state marks write-in-progress (slot's sole writer on compute stream).
        Atomic(stamp.seq_state).store(prev_state + 1u, cuda::memory_order_release);
        U64Atomic(stamp.enter).store(enter, cuda::memory_order_relaxed);
        U64Atomic(stamp.exit).store(now, cuda::memory_order_relaxed);
        Atomic(stamp.tag).store(tag_now, cuda::memory_order_relaxed);
        Atomic(stamp.flags).store(flags, cuda::memory_order_relaxed);
        Atomic(stamp.sequence).store(sequence, cuda::memory_order_relaxed);
        // Release-store even seq_state LAST; host verifies sequence tag inside too.
        Atomic(stamp.seq_state).store(prev_state + 2u, cuda::memory_order_release);
    }
}

__global__ void wait_ready_phase(DeviceMailbox mailbox, std::uint32_t index) {
    const auto sequence = *mailbox.sequence;
    auto& phase         = mailbox.box->ready[index].value;
    while (Atomic(phase).load(cuda::memory_order_acquire) != sequence &&
           Atomic(mailbox.box->aborted).load(cuda::memory_order_acquire) != sequence) {
        core::device_poll_pause(256);
    }
}

__global__ void wait_phase_status_kernel(DeviceMailbox mailbox, std::uint32_t index,
                                         std::uint32_t* out_status) {
    const auto sequence = *mailbox.sequence;
    auto& phase         = mailbox.box->ready[index].value;
    for (;;) {
        if (Atomic(mailbox.box->aborted).load(cuda::memory_order_acquire) == sequence) {
            *out_status = 0u;
            return;
        }
        if (Atomic(phase).load(cuda::memory_order_acquire) == sequence) {
            *out_status = 1u;
            return;
        }
        core::device_poll_pause(256);
    }
}

__global__ void retire_request(DeviceMailbox mailbox) {
    const auto sequence = *mailbox.sequence;
    Atomic(mailbox.box->retired).store(sequence, cuda::memory_order_release);
    while (Atomic(mailbox.box->released).load(cuda::memory_order_acquire) != sequence &&
           Atomic(mailbox.box->aborted).load(cuda::memory_order_acquire) != sequence) {
        core::device_poll_pause(256);
    }
}
} // namespace

CudaHostHandshake::CudaHostHandshake(const RankContext& rank, std::uint32_t* sequence,
                                     std::string owner)
    : sequence_(sequence), ordinal_(rank.device), owner_(std::move(owner)),
      phase_since_ns_(steady_ns()) {
    DeviceBinding bind(rank.device);
    CUDA_CHECK(cudaHostAlloc(&host_, sizeof(Mailbox), cudaHostAllocMapped | cudaHostAllocPortable));
    try {
        ::new (host_) Mailbox();
        CUDA_CHECK(cudaHostGetDevicePointer(&device_, host_, 0));
        watch_host_service(ordinal_, this, [this] { return describe(); });
    } catch (...) {
        ninfer::free_host_memory(host_);
        throw;
    }
}
CudaHostHandshake::~CudaHostHandshake() {
    unwatch_host_service(this);
    if (host_) { ninfer::free_host_memory(host_); }
}

void CudaHostHandshake::phase(const char* name) noexcept {
    phase_since_ns_.store(steady_ns(), std::memory_order_relaxed);
    phase_.store(name, std::memory_order_release);
}

std::string CudaHostHandshake::describe() const {
    auto& box = *static_cast<Mailbox*>(host_);
    const auto word = [](std::uint32_t& value) {
        return std::to_string(Atomic(value).load(cuda::memory_order_acquire));
    };
    const std::int64_t since = phase_since_ns_.load(std::memory_order_relaxed);
    return owner_ + ": requested " + word(box.requested) + " (tag " + std::to_string(box.tag) +
           ", width " + std::to_string(box.width) + "), prepared " + word(box.prepared) +
           ", completed " + word(box.completed) + ", retired " + word(box.retired) +
           ", released " + word(box.released) + ", aborted " + word(box.aborted) + "; " +
           phase_.load(std::memory_order_acquire) +
           " for " + std::to_string((steady_ns() - since) / 1'000'000'000) + " s";
}

handshake::DeviceMailbox CudaHostHandshake::device() const noexcept {
    return {static_cast<Mailbox*>(device_), sequence_};
}

void CudaHostHandshake::resume() {
    const auto sequence =
        Atomic(static_cast<Mailbox*>(host_)->requested).load(cuda::memory_order_acquire);
    CUDA_CHECK(
        ninfer::copy_and_wait(sequence_, &sequence, sizeof(sequence), cudaMemcpyHostToDevice));
}

void CudaHostHandshake::publish(std::uint32_t tag, std::uint32_t width, std::uint32_t flags,
                               cudaStream_t stream) {
    publish_request<<<1, 1, 0, stream>>>(device(), tag, width, flags);
    CUDA_CHECK(cudaGetLastError());
}
std::uint64_t CudaHostHandshake::wait_prepared(cudaStream_t stream) {
    if (!capturing(stream)) {
        // A later first-use kernel can make lazy loading synchronize the CUDA context while
        // holding its driver lock. A running GPU wait would then block both that load and the
        // worker's DMA calls. Eager execution waits on the host; graph capture loads its whole
        // kernel set before any wait runs.
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        const auto start = steady_ns();
        wait_host(*static_cast<Mailbox*>(host_), false);
        return std::uint64_t(steady_ns() - start);
    }
    wait_phase<<<1, 1, 0, stream>>>(device(), false);
    CUDA_CHECK(cudaGetLastError());
    return 0;
}
std::uint64_t CudaHostHandshake::wait_prepared_phase(cudaStream_t stream, std::uint32_t phase) {
    if (phase >= handshake::kMaxReadyPhases) {
        throw std::invalid_argument("cuda host handshake: ready phase outside mailbox");
    }
    if (!capturing(stream)) {
        // Match wait_prepared(): no eager device wait may hold up lazy kernel
        // loading or the worker's DMA calls while the host thread is blocked.
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        const auto start = steady_ns();
        wait_host(*static_cast<Mailbox*>(host_), false, phase);
        return std::uint64_t(steady_ns() - start);
    }
    wait_ready_phase<<<1, 1, 0, stream>>>(device(), phase);
    CUDA_CHECK(cudaGetLastError());
    return 0;
}
void CudaHostHandshake::wait_phase_status(cudaStream_t stream, std::uint32_t phase,
                                          std::uint32_t* device_status) {
    if (phase >= handshake::kMaxReadyPhases || device_status == nullptr) {
        throw std::invalid_argument("cuda host handshake: invalid phase or status pointer");
    }
    if (!capturing(stream)) {
        // Lazy-load safety: no eager device poll before modules load.
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        wait_host(*static_cast<Mailbox*>(host_), false, phase);
    }
    wait_phase_status_kernel<<<1, 1, 0, stream>>>(device(), phase, device_status);
    CUDA_CHECK(cudaGetLastError());
}
std::optional<handshake::WaitStamp>
CudaHostHandshake::wait_stamp(std::uint32_t sequence,
                              std::uint32_t* slot_sequence) const noexcept {
    if (sequence == 0) { return std::nullopt; }
    auto& stamp =
        static_cast<handshake::Mailbox*>(host_)->stamps[sequence % handshake::kWaitStamps];
    using U64Atomic = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>;
    const auto s1 = Atomic(stamp.seq_state).load(cuda::memory_order_acquire);
    const auto tag_now = Atomic(stamp.sequence).load(cuda::memory_order_acquire);
    if (slot_sequence != nullptr) { *slot_sequence = tag_now; }
    if ((s1 & 1u) != 0 || s1 == 0 || tag_now != sequence) { return std::nullopt; }
    handshake::WaitStamp out{};
    out.enter    = U64Atomic(stamp.enter).load(cuda::memory_order_relaxed);
    out.exit     = U64Atomic(stamp.exit).load(cuda::memory_order_relaxed);
    out.tag      = Atomic(stamp.tag).load(cuda::memory_order_relaxed);
    out.flags    = Atomic(stamp.flags).load(cuda::memory_order_relaxed);
    out.sequence = tag_now;
    // Acquire fence orders payload loads BEFORE the closing seq_state load (weak memory).
    cuda::atomic_thread_fence(cuda::memory_order_acquire);
    const auto s2 = Atomic(stamp.seq_state).load(cuda::memory_order_acquire);
    // s1 == s2 and even proves no writer began/finished overwriting this slot in between.
    if (s1 != s2 || (s2 & 1u) != 0 || out.enter == 0 || out.exit < out.enter) { return std::nullopt; }
    return out;
}

void CudaHostHandshake::wait_completed(cudaStream_t stream) {
    if (!capturing(stream)) {
        wait_host(*static_cast<Mailbox*>(host_), true);
        return;
    }
    wait_phase<<<1, 1, 0, stream>>>(device(), true);
    CUDA_CHECK(cudaGetLastError());
}
void CudaHostHandshake::retire(cudaStream_t stream) {
    const bool captured = capturing(stream);
    retire_request<<<1, 1, 0, stream>>>(device());
    CUDA_CHECK(cudaGetLastError());
    // No eager GPU wait may remain when the caller first launches another layer's kernels.
    if (!captured) { CUDA_CHECK(ninfer::wait_for_stream(stream)); }
}
std::optional<CudaHostHandshake::Request> CudaHostHandshake::pending(std::uint32_t last) const noexcept {
    auto& box = *static_cast<Mailbox*>(host_);
    const auto sequence = Atomic(box.requested).load(cuda::memory_order_acquire);
    if (sequence == last) { return std::nullopt; }
    return Request{sequence, box.tag, box.width, box.flags};
}
std::uint32_t CudaHostHandshake::requested_sequence() const noexcept {
    return Atomic(static_cast<Mailbox*>(host_)->requested).load(cuda::memory_order_acquire);
}
void CudaHostHandshake::read_words(std::uint32_t* requested, std::uint32_t* prepared,
                                   std::uint32_t* aborted, std::uint32_t* tag) const noexcept {
    auto& box = *static_cast<Mailbox*>(host_);
    if (requested) {
        *requested = Atomic(box.requested).load(cuda::memory_order_acquire);
    }
    if (prepared) {
        *prepared = Atomic(box.prepared).load(cuda::memory_order_acquire);
    }
    if (aborted) {
        *aborted = Atomic(box.aborted).load(cuda::memory_order_acquire);
    }
    if (tag) {
        // tag is payload written by split_routes before requested's release-store; callers read
        // tag after an acquire-load of requested via this snapshot's requested field.
        *tag = Atomic(box.tag).load(cuda::memory_order_acquire);
    }
}
void CudaHostHandshake::prepared_phase(std::uint32_t sequence, std::uint32_t phase) noexcept {
    if (phase >= handshake::kMaxReadyPhases) { return; }
    Atomic(static_cast<Mailbox*>(host_)->ready[phase].value)
        .store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
void CudaHostHandshake::abort(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->aborted).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
bool CudaHostHandshake::aborted(std::uint32_t sequence) const noexcept {
    return Atomic(static_cast<Mailbox*>(host_)->aborted).load(cuda::memory_order_acquire) ==
           sequence;
}
void CudaHostHandshake::prepared(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->prepared).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
void CudaHostHandshake::completed(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->completed).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
bool CudaHostHandshake::retired(std::uint32_t sequence) const noexcept {
    return Atomic(static_cast<Mailbox*>(host_)->retired).load(cuda::memory_order_acquire) == sequence;
}
void CudaHostHandshake::release(std::uint32_t sequence) noexcept {
    Atomic(static_cast<Mailbox*>(host_)->released).store(sequence, cuda::memory_order_release);
    note_host_service_progress(ordinal_);
}
std::size_t CudaHostHandshake::pinned_bytes() const noexcept { return sizeof(Mailbox); }

} // namespace ninfer
