#include "core/expert_ready_first_gpu.h"

#include "core/cuda_host_handshake.cuh"
#include "core/device.h"
#include "core/device_launch.h"
#include "core/device_poll.cuh"
#include "core/device_wait.h"

#include <cuda/atomic>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninfer::hy41_t2 {

namespace {
using handshake::Atomic;
constexpr std::uint32_t kReady = 1;
constexpr std::uint32_t kFailed = 2;

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

std::uint32_t generation_lo(std::uint64_t generation) {
    return static_cast<std::uint32_t>(generation);
}
std::uint32_t generation_hi(std::uint64_t generation) {
    return static_cast<std::uint32_t>(generation >> 32);
}

// A mapped-host copy kernel, rather than a copy-engine memcpy, is intentional:
// on a serialized copy queue an engine copy can be queued behind the very graph
// wait that needs it.  The mask is tiny (one word per expert), and this launch is
// capturable on the producer's independent stream.
__global__ void copy_mask_kernel(const std::int32_t* source, std::int32_t* target,
                                 std::uint32_t experts) {
    const std::uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < experts) { target[e] = source[e]; }
}

__global__ void wait_wave_kernel(ReadyFirstWaveMailbox* box, std::uint32_t sequence,
                                 std::uint32_t generation_lo, std::uint32_t generation_hi,
                                 int* status) {
    int result = -1;
    for (;;) {
        const auto published = Atomic(box->sequence).load(cuda::memory_order_acquire);
        const auto state = Atomic(box->state).load(cuda::memory_order_acquire);
        if (published == sequence &&
            Atomic(box->generation_lo).load(cuda::memory_order_acquire) == generation_lo &&
            Atomic(box->generation_hi).load(cuda::memory_order_acquire) == generation_hi) {
            if (state == kReady) { result = 1; break; }
            if (state == kFailed) { result = -1; break; }
        }
        core::device_poll_pause(256);
    }
    *status = result;
}

__global__ void retire_wave_kernel(ReadyFirstWaveMailbox* box, std::uint32_t sequence) {
    Atomic(box->retired).store(sequence, cuda::memory_order_release);
}

__global__ void filter_wave_kernel(const std::int32_t* ids, std::int32_t* out,
                                   const std::int32_t* masks, const int* status,
                                   std::uint32_t pairs, std::uint32_t experts,
                                   std::uint32_t wave) {
    const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) { return; }
    const int e = ids[p];
    const bool ready = status[wave] > 0 && e >= 0 && std::uint32_t(e) < experts &&
                       masks[std::size_t(wave) * experts + std::size_t(e)] != 0;
    out[p] = ready ? e : -1;
}
} // namespace

struct ReadyFirstGpu::Impl {
    Impl(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves)
        : pairs(pairs), active_pairs(pairs), experts(experts), wave_count(waves) {
        if (pairs == 0 || experts == 0 || waves == 0 || waves > handshake::kMaxReadyPhases) {
            throw std::invalid_argument("ready-first GPU: invalid wave geometry");
        }
        try {
            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            DeviceBinding bind(device);
            filtered = std::make_unique<DeviceBuffer[]>(waves);
            for (std::uint32_t w = 0; w < waves; ++w) {
                filtered[w] = DeviceBuffer(std::size_t(pairs) * sizeof(std::int32_t));
            }
            masks = DeviceBuffer(std::size_t(waves) * experts * sizeof(std::int32_t));
            status = DeviceBuffer(std::size_t(waves) * sizeof(int));
            copy_done = std::make_unique<cudaEvent_t[]>(waves);
            for (std::uint32_t w = 0; w < waves; ++w) {
                CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[w], cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaHostAlloc(&host_mailboxes,
                                     std::size_t(waves) * sizeof(ReadyFirstWaveMailbox),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostAlloc(&host_masks,
                                     std::size_t(waves) * experts * sizeof(std::int32_t),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            for (std::uint32_t w = 0; w < waves; ++w) {
                ::new (host_mailboxes + w) ReadyFirstWaveMailbox();
            }
            CUDA_CHECK(cudaHostGetDevicePointer(&device_mailboxes, host_mailboxes, 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&device_host_masks, host_masks, 0));
            published = std::make_unique<bool[]>(waves);
            used = std::make_unique<bool[]>(waves);
            released = std::make_unique<bool[]>(waves);
            retire_launched = std::make_unique<bool[]>(waves);
            published_sequence = std::make_unique<std::uint32_t[]>(waves);
            std::fill_n(published.get(), waves, false);
            std::fill_n(used.get(), waves, false);
            std::fill_n(released.get(), waves, false);
            std::fill_n(retire_launched.get(), waves, false);
            std::fill_n(published_sequence.get(), waves, 0);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Impl() { cleanup(); }

    void cleanup() noexcept {
        if (copy_done) {
            for (std::uint32_t w = 0; w < wave_count; ++w) {
                if (copy_done[w]) { cudaEventDestroy(copy_done[w]); }
            }
            copy_done.reset();
        }
        if (host_mailboxes) {
            cudaFreeHost(host_mailboxes);
            host_mailboxes = nullptr;
            device_mailboxes = nullptr;
        }
        if (host_masks) {
            cudaFreeHost(host_masks);
            host_masks = nullptr;
            device_host_masks = nullptr;
        }
    }

    ReadyFirstWaveMailbox* mailbox(std::uint32_t wave) const { return host_mailboxes + wave; }
    ReadyFirstWaveMailbox* device_mailbox(std::uint32_t wave) const {
        return device_mailboxes + wave;
    }
    int* device_status(std::uint32_t wave) { return static_cast<int*>(status.p) + wave; }
    std::int32_t* wave_mask(std::uint32_t wave) {
        return static_cast<std::int32_t*>(masks.p) + std::size_t(wave) * experts;
    }
    std::int32_t* wave_host_mask(std::uint32_t wave) {
        return host_masks + std::size_t(wave) * experts;
    }

    void check_wave(std::uint32_t wave) const {
        if (wave >= wave_count) { throw std::out_of_range("ready-first GPU: wave index"); }
    }
    void check_reusable(std::uint32_t wave) const {
        if (used[wave] && !released[wave]) {
            throw std::logic_error("ready-first GPU: wave buffer reused before release");
        }
        if (published[wave]) {
            throw std::logic_error("ready-first GPU: duplicate wave publication");
        }
    }

    // mutex_ is held by the caller.  Generation and sequence are written before
    // the release store of state; the device wait acquire-loads state first.
    void write_publication(std::uint32_t wave, std::uint32_t state) {
        auto* box = mailbox(wave);
        const auto gen = generation.load(std::memory_order_relaxed);
        const auto seq = sequence.load(std::memory_order_relaxed) + 1;
        if (seq == 0) { throw std::overflow_error("ready-first GPU: publication sequence wrapped"); }
        sequence.store(seq, std::memory_order_relaxed);
        published_sequence[wave] = seq;
        Atomic(box->generation_lo).store(generation_lo(gen), cuda::memory_order_relaxed);
        Atomic(box->generation_hi).store(generation_hi(gen), cuda::memory_order_relaxed);
        Atomic(box->sequence).store(seq, cuda::memory_order_relaxed);
        Atomic(box->state).store(state, cuda::memory_order_release);
        published[wave] = true;
        used[wave] = true;
        released[wave] = false;
        retire_launched[wave] = false;
    }

    void wait_host(std::uint32_t wave, std::uint32_t seq, std::uint64_t gen) const {
        auto* box = mailbox(wave);
        for (;;) {
            const auto published_sequence = Atomic(box->sequence).load(cuda::memory_order_acquire);
            const auto state = Atomic(box->state).load(cuda::memory_order_acquire);
            if (published_sequence == seq &&
                Atomic(box->generation_lo).load(cuda::memory_order_acquire) == generation_lo(gen) &&
                Atomic(box->generation_hi).load(cuda::memory_order_acquire) == generation_hi(gen) &&
                (state == kReady || state == kFailed)) {
                return;
            }
            std::this_thread::yield();
        }
    }

    std::uint32_t pairs = 0, active_pairs = 0, experts = 0, wave_count = 0;
    std::atomic<std::uint32_t> sequence{0};
    std::atomic<std::uint64_t> generation{0};
    mutable std::mutex mutex_;
    std::unique_ptr<DeviceBuffer[]> filtered;
    DeviceBuffer masks, status;
    std::unique_ptr<cudaEvent_t[]> copy_done;
    ReadyFirstWaveMailbox* host_mailboxes = nullptr;
    ReadyFirstWaveMailbox* device_mailboxes = nullptr;
    std::int32_t* host_masks = nullptr;
    std::int32_t* device_host_masks = nullptr;
    std::unique_ptr<bool[]> published, used, released, retire_launched;
    std::unique_ptr<std::uint32_t[]> published_sequence;
};

ReadyFirstGpu::ReadyFirstGpu(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves)
    : impl_(std::make_unique<Impl>(pairs, experts, waves)) {}
ReadyFirstGpu::~ReadyFirstGpu() = default;

void ReadyFirstGpu::begin(std::uint64_t generation, std::uint32_t active_pairs) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    const std::uint32_t selected = active_pairs == 0 ? p.pairs : active_pairs;
    if (selected == 0 || selected > p.pairs) {
        throw std::invalid_argument("ready-first GPU: active pairs exceed capacity");
    }
    for (std::uint32_t w = 0; w < p.wave_count; ++w) {
        if (p.used[w] && !p.released[w]) {
            throw std::logic_error("ready-first GPU: beginning with an unreleased wave");
        }
    }
    p.active_pairs = selected;
    p.generation.store(generation, std::memory_order_relaxed);
    for (std::uint32_t w = 0; w < p.wave_count; ++w) {
        // Old mailboxes stay untouched until their next publication.  Their
        // old sequence cannot satisfy a wait for a later publication.
        p.published[w] = false;
        p.used[w] = false;
        p.released[w] = false;
        p.retire_launched[w] = false;
        p.published_sequence[w] = 0;
    }
}

bool ReadyFirstGpu::publish(std::uint32_t wave, const std::int32_t* expert_mask,
                            cudaStream_t copy_stream, std::uint64_t generation) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    if (generation != p.generation.load(std::memory_order_relaxed)) { return false; }
    p.check_reusable(wave);
    if (expert_mask == nullptr || copy_stream == nullptr) {
        throw std::invalid_argument("ready-first GPU: null mask or copy stream");
    }
    for (std::uint32_t e = 0; e < p.experts; ++e) {
        if (expert_mask[e] < 0 || expert_mask[e] > 1) {
            throw std::invalid_argument("ready-first GPU: mask is not binary");
        }
    }
    std::copy_n(expert_mask, p.experts, p.wave_host_mask(wave));
    copy_mask_kernel<<<(p.experts + 255) / 256, 256, 0, copy_stream>>>(
        p.device_host_masks + std::size_t(wave) * p.experts, p.wave_mask(wave), p.experts);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(p.copy_done[wave], copy_stream));
    p.write_publication(wave, kReady);
    return true;
}

bool ReadyFirstGpu::publish_failure(std::uint32_t wave, cudaStream_t copy_stream,
                                    std::uint64_t generation) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    if (generation != p.generation.load(std::memory_order_relaxed)) { return false; }
    p.check_reusable(wave);
    if (copy_stream == nullptr) { throw std::invalid_argument("ready-first GPU: null stream"); }
    // The event gives the compute stream a fixed predecessor even on failure;
    // no later copy on the blocked compute stream is needed to finish it.
    CUDA_CHECK(cudaEventRecord(p.copy_done[wave], copy_stream));
    p.write_publication(wave, kFailed);
    return true;
}

bool ReadyFirstGpu::wait(std::uint32_t wave, cudaStream_t compute_stream) {
    auto& p = *impl_;
    std::uint32_t seq = 0;
    std::uint64_t gen = 0;
    {
        std::lock_guard lock(p.mutex_);
        p.check_wave(wave);
        if (!p.published[wave]) {
            throw std::logic_error("ready-first GPU: wait before publication");
        }
        seq = p.published_sequence[wave];
        gen = p.generation.load(std::memory_order_relaxed);
    }
    if (compute_stream == nullptr) { throw std::invalid_argument("ready-first GPU: null stream"); }
    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, p.copy_done[wave], 0));
    const bool captured = capturing(compute_stream);
    if (!captured) {
        // As in CudaHostHandshake::wait_prepared(), synchronize before the
        // host wait so a lazy driver load cannot be blocked by a device poll.
        CUDA_CHECK(ninfer::wait_for_stream(compute_stream));
        p.wait_host(wave, seq, gen);
    }
    const auto state = Atomic(p.mailbox(wave)->state).load(cuda::memory_order_acquire);
    const bool host_ok = state != kFailed;
    wait_wave_kernel<<<1, 1, 0, compute_stream>>>(p.device_mailbox(wave), seq,
                                                  generation_lo(gen), generation_hi(gen),
                                                  p.device_status(wave));
    CUDA_CHECK(cudaGetLastError());
    // In capture mode this is only a host-side diagnostic; the device status,
    // not a host branch, controls the captured filter and subsequent work.
    return host_ok;
}

void ReadyFirstGpu::filter(const std::int32_t* ids, cudaStream_t compute_stream,
                           std::uint32_t wave) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    if (ids == nullptr) { throw std::invalid_argument("ready-first GPU: null route ids"); }
    filter_wave_kernel<<<(p.active_pairs + 255) / 256, 256, 0, compute_stream>>>(
        ids, static_cast<std::int32_t*>(p.filtered[wave].p),
        static_cast<const std::int32_t*>(p.masks.p), static_cast<const int*>(p.status.p),
        p.active_pairs, p.experts, wave);
    CUDA_CHECK(cudaGetLastError());
}

const std::int32_t* ReadyFirstGpu::filtered_ids(std::uint32_t wave) const {
    impl_->check_wave(wave);
    return static_cast<const std::int32_t*>(impl_->filtered[wave].p);
}
const std::int32_t* ReadyFirstGpu::device_mask(std::uint32_t wave) const {
    impl_->check_wave(wave);
    return static_cast<const std::int32_t*>(impl_->masks.p) +
           std::size_t(wave) * impl_->experts;
}

void ReadyFirstGpu::retire(std::uint32_t wave, cudaStream_t compute_stream) {
    auto& p = *impl_;
    std::uint32_t seq = 0;
    {
        std::lock_guard lock(p.mutex_);
        p.check_wave(wave);
        if (!p.published[wave]) {
            throw std::logic_error("ready-first GPU: retire before publication");
        }
        if (p.retire_launched[wave]) {
            throw std::logic_error("ready-first GPU: duplicate wave retirement");
        }
        p.retire_launched[wave] = true;
        seq = p.published_sequence[wave];
    }
    retire_wave_kernel<<<1, 1, 0, compute_stream>>>(p.device_mailbox(wave), seq);
    CUDA_CHECK(cudaGetLastError());
    if (!capturing(compute_stream)) { CUDA_CHECK(ninfer::wait_for_stream(compute_stream)); }
}

void ReadyFirstGpu::release(std::uint32_t wave) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    if (!p.published[wave]) {
        throw std::logic_error("ready-first GPU: duplicate wave release");
    }
    const auto seq = p.published_sequence[wave];
    if (Atomic(p.mailbox(wave)->retired).load(cuda::memory_order_acquire) != seq) {
        throw std::logic_error("ready-first GPU: release before device retirement");
    }
    Atomic(p.mailbox(wave)->released).store(seq, cuda::memory_order_release);
    p.released[wave] = true;
    p.published[wave] = false;
    p.used[wave] = false;
    p.retire_launched[wave] = false;
}

bool ReadyFirstGpu::retired(std::uint32_t wave) const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    return p.published_sequence[wave] != 0 &&
           Atomic(p.mailbox(wave)->retired).load(cuda::memory_order_acquire) ==
               p.published_sequence[wave];
}
bool ReadyFirstGpu::failed(std::uint32_t wave) const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    return p.published_sequence[wave] != 0 &&
           Atomic(p.mailbox(wave)->state).load(cuda::memory_order_acquire) == kFailed &&
           Atomic(p.mailbox(wave)->sequence).load(cuda::memory_order_acquire) ==
               p.published_sequence[wave];
}

std::uint32_t ReadyFirstGpu::waves() const noexcept { return impl_->wave_count; }
std::uint32_t ReadyFirstGpu::active_pairs() const noexcept {
    std::lock_guard lock(impl_->mutex_);
    return impl_->active_pairs;
}
std::uint32_t ReadyFirstGpu::sequence() const noexcept {
    return impl_->sequence.load(std::memory_order_relaxed);
}
std::uint64_t ReadyFirstGpu::generation() const noexcept {
    return impl_->generation.load(std::memory_order_relaxed);
}
std::size_t ReadyFirstGpu::device_bytes() const noexcept {
    const auto& p = *impl_;
    return std::size_t(p.wave_count) * p.pairs * sizeof(std::int32_t) +
           std::size_t(p.wave_count) * p.experts * sizeof(std::int32_t) +
           std::size_t(p.wave_count) * sizeof(int);
}
std::size_t ReadyFirstGpu::pinned_bytes() const noexcept {
    const auto& p = *impl_;
    return std::size_t(p.wave_count) * sizeof(ReadyFirstWaveMailbox) +
           std::size_t(p.wave_count) * p.experts * sizeof(std::int32_t);
}

} // namespace ninfer::hy41_t2
