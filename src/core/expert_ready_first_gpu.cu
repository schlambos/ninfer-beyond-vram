#include "core/expert_ready_first_gpu.h"

#include "core/cuda_host_handshake.cuh"
#include "core/device.h"
#include "core/device_launch.h"
#include "core/device_poll.cuh"
#include "core/device_wait.h"

#include <cuda/atomic>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>

namespace ninfer::hy41_t2 {

namespace {
using handshake::Atomic; // cuda::atomic_ref<uint32_t, thread_scope_system>

constexpr std::uint32_t kFailedWord = static_cast<std::uint32_t>(WaveState::Failed);

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

// Capturable per-epoch advance. Payload words (generation, abort_sequence=0, call_error=0)
// are stored first, then sequence release-stored LAST so host producer and device waits
// never observe a new sequence token with stale epoch state.
__global__ void advance_epoch_kernel(ReadyFirstEpoch* epoch) {
    const auto old_seq = Atomic(epoch->sequence).load(cuda::memory_order_relaxed);
    const auto seq = next_sequence_token(old_seq);
    const auto old_glo = Atomic(epoch->generation_lo).load(cuda::memory_order_relaxed);
    auto glo = old_glo + 1u;
    auto ghi = Atomic(epoch->generation_hi).load(cuda::memory_order_relaxed);
    if (glo == 0u) {
        glo = 1u;
        ghi += 1u; // 32-bit generation-low wrap carries into high word
    }
    Atomic(epoch->generation_lo).store(glo, cuda::memory_order_relaxed);
    Atomic(epoch->generation_hi).store(ghi, cuda::memory_order_relaxed);
    Atomic(epoch->abort_sequence).store(0u, cuda::memory_order_relaxed);
    Atomic(epoch->call_error).store(0u, cuda::memory_order_relaxed);
    Atomic(epoch->sequence).store(seq, cuda::memory_order_release);
}

// Sequence and generation are read from mapped epoch memory at kernel execution time via
// pointer indirection (DeviceMailbox pattern), never captured as host scalar arguments.
__global__ void wait_wave_kernel(ReadyFirstWaveMailbox* box, ReadyFirstEpoch* epoch,
                                 std::uint32_t* status) {
    const auto seq = Atomic(epoch->sequence).load(cuda::memory_order_acquire);
    int result = -2;
    for (;;) {
        const auto abort_seq = Atomic(epoch->abort_sequence).load(cuda::memory_order_acquire);
        const auto call_err = Atomic(epoch->call_error).load(cuda::memory_order_acquire);
        if (wave_abort_requested(abort_seq, seq, call_err)) {
            Atomic(epoch->call_error).store(1u, cuda::memory_order_release);
            result = -2;
            break;
        }
        if (seq != 0u) {
            // Acquire-load token FIRST; read payload ONLY after token matches this replay.
            const auto published = Atomic(box->sequence).load(cuda::memory_order_acquire);
            if (wave_token_ready(published, seq)) {
                const auto state = Atomic(box->state).load(cuda::memory_order_relaxed);
                const auto plo = Atomic(box->generation_lo).load(cuda::memory_order_relaxed);
                const auto phi = Atomic(box->generation_hi).load(cuda::memory_order_relaxed);
                const auto elo = Atomic(epoch->generation_lo).load(cuda::memory_order_relaxed);
                const auto ehi = Atomic(epoch->generation_hi).load(cuda::memory_order_relaxed);
                const auto decision =
                    classify_wave_payload(state, plo, phi, elo, ehi, abort_seq, seq, call_err);
                if (decision == WaveDecision::Ready) {
                    result = 1;
                    break;
                }
                if (decision == WaveDecision::Empty) {
                    result = 0;
                    break;
                }
                if (decision == WaveDecision::Failed || decision == WaveDecision::Aborted) {
                    Atomic(epoch->call_error).store(1u, cuda::memory_order_release);
                    result = decision == WaveDecision::Failed ? -1 : -2;
                    break;
                }
            }
        }
        core::device_poll_pause(256);
    }
    *status = result;
}

__global__ void retire_wave_kernel(ReadyFirstWaveMailbox* box, ReadyFirstEpoch* epoch) {
    const auto seq = Atomic(epoch->sequence).load(cuda::memory_order_acquire);
    Atomic(box->retired).store(seq, cuda::memory_order_release);
}

// Stream-ordered after wait_wave_kernel on compute_stream: reads host_masks over UVA only
// after the mailbox release/acquire pair, never through a captured cross-stream event wait.
__global__ void filter_wave_kernel(const std::int32_t* ids, std::int32_t* out,
                                   std::int32_t* dev_mask, const std::int32_t* host_mask,
                                   const int* status, ReadyFirstEpoch* epoch,
                                   std::uint32_t pairs, std::uint32_t experts) {
    __shared__ std::uint32_t s_status, s_err;
    if (threadIdx.x == 0) {
        s_status = *reinterpret_cast<const std::uint32_t*>(status);
        s_err = Atomic(epoch->call_error).load(cuda::memory_order_acquire);
    }
    __syncthreads();
    const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < pairs) {
        const int e = ids[p];
        const std::int32_t mask_value =
            (e >= 0 && static_cast<std::uint32_t>(e) < experts) ? host_mask[e] : 0;
        out[p] = filter_route_from_mask(e, static_cast<int>(s_status), s_err, mask_value, experts);
    }
    if (p < experts) {
        dev_mask[p] = (s_status == 1u && s_err == 0u) ? host_mask[p] : 0;
    }
}
} // namespace

struct ReadyFirstGpu::Impl {
    Impl(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves)
        : pairs(pairs), active_pairs(pairs), experts(experts), wave_count(waves), ledger(waves) {
        if (pairs == 0 || experts == 0 || waves == 0 || waves > kMaxReadyFirstWaves) {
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
            CUDA_CHECK(cudaHostAlloc(&host_mailboxes,
                                     std::size_t(waves) * sizeof(ReadyFirstWaveMailbox),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(host_mailboxes, 0, std::size_t(waves) * sizeof(ReadyFirstWaveMailbox));
            CUDA_CHECK(cudaHostAlloc(&host_masks,
                                     std::size_t(waves) * experts * sizeof(std::int32_t),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(host_masks, 0, std::size_t(waves) * experts * sizeof(std::int32_t));
            CUDA_CHECK(cudaHostAlloc(&host_epoch, sizeof(ReadyFirstEpoch),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            host_epoch = new (host_epoch) ReadyFirstEpoch();
            CUDA_CHECK(cudaHostGetDevicePointer(&device_mailboxes, host_mailboxes, 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&device_host_masks, host_masks, 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&device_epoch, host_epoch, 0));
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Impl() { cleanup(); }

    void cleanup() noexcept {
        if (host_epoch) {
            cudaFreeHost(host_epoch);
            host_epoch = nullptr;
            device_epoch = nullptr;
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
    std::int32_t* wave_host_mask(std::uint32_t wave) const {
        return host_masks + std::size_t(wave) * experts;
    }
    std::int32_t* wave_device_host_mask(std::uint32_t wave) const {
        return device_host_masks + std::size_t(wave) * experts;
    }
    int* wave_status(std::uint32_t wave) const { return static_cast<int*>(status.p) + wave; }
    std::uint64_t current_generation_locked() const {
        const auto hi = hostproto::atom_const(host_epoch->generation_hi).load(std::memory_order_relaxed);
        const auto lo = hostproto::atom_const(host_epoch->generation_lo).load(std::memory_order_relaxed);
        return (std::uint64_t(hi) << 32) | lo;
    }

    void check_wave(std::uint32_t wave) const {
        if (wave >= wave_count) { throw std::out_of_range("ready-first GPU: wave index"); }
    }

    bool publish_state(std::uint32_t wave, WaveState state, const std::int32_t* expert_mask,
                       std::uint64_t expected_generation, std::uint32_t expected_sequence) {
        check_wave(wave);
        std::lock_guard lock(mutex_);
        const auto seq = hostproto::atom_const(host_epoch->sequence).load(std::memory_order_acquire);
        const auto gen = current_generation_locked();
        if (seq != expected_sequence || gen != expected_generation || seq == 0u) { return false; }
        if (ledger_epoch_seq != seq) {
            // Epoch advanced since the last host publication (e.g. via begin_replay_epoch).
            // Only reset per-epoch slot state once every prior epoch slot is released.
            ledger.clear_for_new_epoch(); // throws if any prior slot is unreleased
            ledger_epoch_seq = seq;
        }
        if (!ledger.can_publish(wave)) {
            throw std::logic_error("ready-first GPU: duplicate wave publication in epoch");
        }
        if (state == WaveState::Ready) {
            if (expert_mask == nullptr) { throw std::invalid_argument("ready-first GPU: null mask"); }
            for (std::uint32_t e = 0; e < experts; ++e) {
                if (expert_mask[e] < 0 || expert_mask[e] > 1) {
                    throw std::invalid_argument("ready-first GPU: mask is not binary");
                }
            }
            std::copy_n(expert_mask, experts, wave_host_mask(wave));
        } else {
            // Scope/clear masks so failure or empty publications never expose stale masks.
            std::memset(wave_host_mask(wave), 0, std::size_t(experts) * sizeof(std::int32_t));
        }
        const auto glo = hostproto::atom_const(host_epoch->generation_lo).load(std::memory_order_relaxed);
        const auto ghi = hostproto::atom_const(host_epoch->generation_hi).load(std::memory_order_relaxed);
        publish_wave_mailbox(*mailbox(wave), state, glo, ghi, seq);
        ledger.mark_published(wave, seq, gen);
        return true;
    }

    std::uint32_t pairs = 0, active_pairs = 0, experts = 0, wave_count = 0;
    mutable std::mutex mutex_;
    std::condition_variable release_cv_;
    WaveSlotLedger ledger;
    std::uint32_t ledger_epoch_seq = 0;
    std::unique_ptr<DeviceBuffer[]> filtered;
    DeviceBuffer masks, status;
    ReadyFirstWaveMailbox* host_mailboxes = nullptr;
    ReadyFirstWaveMailbox* device_mailboxes = nullptr;
    std::int32_t* host_masks = nullptr;
    std::int32_t* device_host_masks = nullptr;
    ReadyFirstEpoch* host_epoch = nullptr;
    ReadyFirstEpoch* device_epoch = nullptr;
};

ReadyFirstGpu::ReadyFirstGpu(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves)
    : impl_(std::make_unique<Impl>(pairs, experts, waves)) {}
ReadyFirstGpu::~ReadyFirstGpu() = default;

void ReadyFirstGpu::begin(std::uint64_t generation, std::uint32_t active_pairs) {
    auto& p = *impl_;
    const auto selected = active_pairs == 0 ? p.pairs : active_pairs;
    if (selected == 0 || selected > p.pairs) {
        throw std::invalid_argument("ready-first GPU: active pairs exceed capacity");
    }
    std::unique_lock lock(p.mutex_);
    if (!p.release_cv_.wait_for(lock, std::chrono::seconds(5),
                                [&] { return p.ledger.all_released(); })) {
        throw std::logic_error("ready-first GPU: begin blocked by unreleased prior waves");
    }
    const auto old_seq = hostproto::atom_const(p.host_epoch->sequence).load(std::memory_order_acquire);
    const auto seq = next_sequence_token(old_seq);
    const auto glo = static_cast<std::uint32_t>(generation);
    const auto ghi = static_cast<std::uint32_t>(generation >> 32);
    // Epoch payload first (including reset of abort_sequence and call_error), sequence LAST.
    hostproto::atom(p.host_epoch->generation_lo).store(glo, std::memory_order_relaxed);
    hostproto::atom(p.host_epoch->generation_hi).store(ghi, std::memory_order_relaxed);
    hostproto::atom(p.host_epoch->abort_sequence).store(0u, std::memory_order_relaxed);
    hostproto::atom(p.host_epoch->call_error).store(0u, std::memory_order_relaxed);
    p.active_pairs = selected;
    if (p.ledger_epoch_seq != seq) {
        p.ledger.clear_for_new_epoch();
        p.ledger_epoch_seq = seq;
    }
    hostproto::atom(p.host_epoch->sequence).store(seq, std::memory_order_release);
}

void ReadyFirstGpu::begin_replay_epoch(cudaStream_t compute_stream) {
    if (compute_stream == nullptr) { throw std::invalid_argument("ready-first GPU: null stream"); }
    advance_epoch_kernel<<<1, 1, 0, compute_stream>>>(impl_->device_epoch);
    CUDA_CHECK(cudaGetLastError());
}

void ReadyFirstGpu::set_active_pairs(std::uint32_t active_pairs) {
    auto& p = *impl_;
    if (active_pairs == 0 || active_pairs > p.pairs) {
        throw std::invalid_argument("ready-first GPU: active pairs exceed capacity");
    }
    std::lock_guard lock(p.mutex_);
    p.active_pairs = active_pairs;
}

bool ReadyFirstGpu::publish(std::uint32_t wave, const std::int32_t* expert_mask,
                            cudaStream_t copy_stream, std::uint64_t generation) {
    (void)copy_stream; // mapped host masks consumed after system acquire on compute stream
    const auto seq = sequence();
    return impl_->publish_state(wave, WaveState::Ready, expert_mask, generation, seq);
}

bool ReadyFirstGpu::publish_sequence(std::uint32_t wave, const std::int32_t* expert_mask,
                                     std::uint64_t generation, std::uint32_t sequence) {
    return impl_->publish_state(wave, WaveState::Ready, expert_mask, generation, sequence);
}

bool ReadyFirstGpu::publish_failure(std::uint32_t wave, cudaStream_t copy_stream,
                                    std::uint64_t generation) {
    (void)copy_stream;
    const auto seq = sequence();
    return impl_->publish_state(wave, WaveState::Failed, nullptr, generation, seq);
}

bool ReadyFirstGpu::publish_failure_sequence(std::uint32_t wave, std::uint64_t generation,
                                             std::uint32_t sequence) {
    return impl_->publish_state(wave, WaveState::Failed, nullptr, generation, sequence);
}

bool ReadyFirstGpu::publish_empty(std::uint32_t wave, std::uint64_t generation) {
    const auto seq = sequence();
    return impl_->publish_state(wave, WaveState::Empty, nullptr, generation, seq);
}

bool ReadyFirstGpu::publish_empty_sequence(std::uint32_t wave, std::uint64_t generation,
                                           std::uint32_t sequence) {
    return impl_->publish_state(wave, WaveState::Empty, nullptr, generation, sequence);
}

bool ReadyFirstGpu::abort(std::uint64_t generation) noexcept {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    if (p.current_generation_locked() != generation) { return false; }
    const auto seq = hostproto::atom_const(p.host_epoch->sequence).load(std::memory_order_acquire);
    if (seq == 0u) { return false; }
    hostproto::atom(p.host_epoch->abort_sequence).store(seq, std::memory_order_release);
    return true;
}

void ReadyFirstGpu::abort_current() noexcept {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    const auto seq = hostproto::atom_const(p.host_epoch->sequence).load(std::memory_order_acquire);
    if (seq == 0u) { return; }
    hostproto::atom(p.host_epoch->abort_sequence).store(seq, std::memory_order_release);
}

bool ReadyFirstGpu::wait(std::uint32_t wave, cudaStream_t compute_stream) {
    auto& p = *impl_;
    p.check_wave(wave);
    if (compute_stream == nullptr) { throw std::invalid_argument("ready-first GPU: null stream"); }
    if (!capturing(compute_stream)) {
        // Lazy-load safety: synchronize stream before any host wait so driver module loading
        // cannot deadlock behind a GPU polling kernel (same rule as CudaHostHandshake).
        CUDA_CHECK(ninfer::wait_for_stream(compute_stream));
        WaveDecision decision;
        {
            // Do not hold p.mutex_ during the blocking host poll: producer threads need mutex_
            // to publish wave mailboxes and abort_current.
            decision = host_poll_wave(*p.mailbox(wave), *p.host_epoch,
                                      [] { std::this_thread::yield(); });
        }
        if (decision == WaveDecision::Failed || decision == WaveDecision::Aborted) {
            hostproto::atom(p.host_epoch->call_error).store(1u, std::memory_order_release);
        }
        wait_wave_kernel<<<1, 1, 0, compute_stream>>>(p.device_mailbox(wave), p.device_epoch,
                                                      reinterpret_cast<std::uint32_t*>(p.wave_status(wave)));
        CUDA_CHECK(cudaGetLastError());
        return decision == WaveDecision::Ready || decision == WaveDecision::Empty;
    }
    wait_wave_kernel<<<1, 1, 0, compute_stream>>>(p.device_mailbox(wave), p.device_epoch,
                                                  reinterpret_cast<std::uint32_t*>(p.wave_status(wave)));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ReadyFirstGpu::filter(const std::int32_t* ids, cudaStream_t compute_stream,
                           std::uint32_t wave) {
    auto& p = *impl_;
    p.check_wave(wave);
    if (ids == nullptr || compute_stream == nullptr) {
        throw std::invalid_argument("ready-first GPU: null ids or stream");
    }
    std::uint32_t active = 0;
    {
        std::lock_guard lock(p.mutex_);
        active = p.active_pairs;
    }
    const auto upper = std::max(active, p.experts);
    filter_wave_kernel<<<(upper + 255) / 256, 256, 0, compute_stream>>>(
        ids, static_cast<std::int32_t*>(p.filtered[wave].p), p.wave_device_host_mask(wave),
        p.wave_host_mask(wave), p.wave_status(wave), p.device_epoch, active, p.experts);
    CUDA_CHECK(cudaGetLastError());
}

const std::int32_t* ReadyFirstGpu::filtered_ids(std::uint32_t wave) const {
    impl_->check_wave(wave);
    return static_cast<const std::int32_t*>(impl_->filtered[wave].p);
}

const std::int32_t* ReadyFirstGpu::device_mask(std::uint32_t wave) const {
    impl_->check_wave(wave);
    return static_cast<const std::int32_t*>(impl_->masks.p) + std::size_t(wave) * impl_->experts;
}

void ReadyFirstGpu::retire(std::uint32_t wave, cudaStream_t compute_stream) {
    auto& p = *impl_;
    p.check_wave(wave);
    if (compute_stream == nullptr) { throw std::invalid_argument("ready-first GPU: null stream"); }
    {
        std::lock_guard lock(p.mutex_);
        p.ledger.mark_retire_launched(wave);
    }
    retire_wave_kernel<<<1, 1, 0, compute_stream>>>(p.device_mailbox(wave), p.device_epoch);
    CUDA_CHECK(cudaGetLastError());
    if (!capturing(compute_stream)) { CUDA_CHECK(ninfer::wait_for_stream(compute_stream)); }
}

void ReadyFirstGpu::release(std::uint32_t wave) { release_sequence(wave, 0u); }

void ReadyFirstGpu::release_sequence(std::uint32_t wave, std::uint32_t expected_sequence) {
    auto& p = *impl_;
    std::unique_lock lock(p.mutex_);
    p.check_wave(wave);
    auto* box = p.mailbox(wave);
    const auto observed = hostproto::atom_const(box->retired).load(std::memory_order_acquire);
    const auto rec_seq = p.ledger.record(wave).sequence;
    if (expected_sequence != 0u && expected_sequence != rec_seq) {
        throw std::logic_error("ready-first GPU: release sequence is not slot's published sequence");
    }
    // Ledger checks observed retirement == published sequence BEFORE clearing published.
    if (!p.ledger.complete_release(wave, observed)) {
        throw std::logic_error(
            "ready-first GPU: release before device retirement or duplicate release");
    }
    hostproto::atom(box->released).store(observed, std::memory_order_release);
    lock.unlock();
    p.release_cv_.notify_all();
}

bool ReadyFirstGpu::try_release_retired(std::uint32_t wave) noexcept {
    auto& p = *impl_;
    try {
        if (wave >= p.wave_count) { return false; }
        std::unique_lock lock(p.mutex_);
        const auto observed =
            hostproto::atom_const(p.mailbox(wave)->retired).load(std::memory_order_acquire);
        if (!p.ledger.complete_release(wave, observed)) { return false; }
        hostproto::atom(p.mailbox(wave)->released).store(observed, std::memory_order_release);
        lock.unlock();
        p.release_cv_.notify_all();
        return true;
    } catch (...) {
        return false;
    }
}

bool ReadyFirstGpu::retired(std::uint32_t wave) const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    const auto seq = p.ledger.record(wave).sequence;
    const auto observed = hostproto::atom_const(p.mailbox(wave)->retired).load(std::memory_order_acquire);
    return p.ledger.record(wave).published && seq != 0u && observed == seq;
}

bool ReadyFirstGpu::failed(std::uint32_t wave) const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    const auto seq = p.ledger.record(wave).sequence;
    const auto published = hostproto::atom_const(p.mailbox(wave)->sequence).load(std::memory_order_acquire);
    return seq != 0u && published == seq &&
           hostproto::atom_const(p.mailbox(wave)->state).load(std::memory_order_relaxed) ==
               kFailedWord;
}

bool ReadyFirstGpu::is_released(std::uint32_t wave) const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    return p.ledger.record(wave).released;
}

bool ReadyFirstGpu::is_published(std::uint32_t wave) const {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    p.check_wave(wave);
    return p.ledger.record(wave).published;
}

std::size_t ReadyFirstGpu::unreleased_count() const noexcept {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex_);
    return p.ledger.unreleased_count();
}

std::uint32_t ReadyFirstGpu::retired_word(std::uint32_t wave) const {
    auto& p = *impl_;
    p.check_wave(wave);
    return hostproto::atom_const(p.mailbox(wave)->retired).load(std::memory_order_acquire);
}

std::uint32_t ReadyFirstGpu::waves() const noexcept { return impl_->wave_count; }
std::uint32_t ReadyFirstGpu::active_pairs() const noexcept {
    std::lock_guard lock(impl_->mutex_);
    return impl_->active_pairs;
}
std::uint32_t ReadyFirstGpu::sequence() const noexcept {
    return hostproto::atom_const(impl_->host_epoch->sequence).load(std::memory_order_acquire);
}
std::uint64_t ReadyFirstGpu::generation() const noexcept {
    std::lock_guard lock(impl_->mutex_);
    return impl_->current_generation_locked();
}
std::size_t ReadyFirstGpu::device_bytes() const noexcept {
    const auto& p = *impl_;
    return std::size_t(p.wave_count) * p.pairs * sizeof(std::int32_t) + // filtered ids
           std::size_t(p.wave_count) * p.experts * sizeof(std::int32_t) + // device masks
           std::size_t(p.wave_count) * sizeof(int);                       // wave status
}
std::size_t ReadyFirstGpu::pinned_bytes() const noexcept {
    const auto& p = *impl_;
    return std::size_t(p.wave_count) * sizeof(ReadyFirstWaveMailbox) +
           std::size_t(p.wave_count) * p.experts * sizeof(std::int32_t) + sizeof(ReadyFirstEpoch);
}

} // namespace ninfer::hy41_t2
