#pragma once

// CUDA subset/readiness primitives for Hy4.1 M5 T2 (correction-1 replay-safe protocol).
//
// Ownership: T2 consumes expert masks whose producers have already established device
// visibility. It does not read files, allocate expert cache slots or choose cache policy.
//
// Replay-safe contract (adapts cuda_host_handshake.cuh DeviceMailbox + handshake::publish):
// - Sequence and generation are read from a mapped `ReadyFirstEpoch` pointer by
//   wait_wave_kernel and retire_wave_kernel AT DEVICE EXECUTION TIME, never passed as
//   captured scalar kernel arguments. One captured fixed-topology cudaGraphExec_t can be
//   replayed repeatedly across new epochs without re-capturing.
// - Producer publication writes host_masks (for Ready) and mailbox generation/state payload
//   FIRST, then release-stores box.sequence LAST. Readers acquire-load box.sequence FIRST and
//   read payload/mask ONLY after observing a token equal to the current epoch sequence and
//   matching generation. `retired` is zeroed in payload before publishing a new token so a
//   wrapped 32-bit sequence can never alias an old retirement word.
// - Mask transfer uses NO cross-stream cudaEvent dependency: filter_wave_kernel is stream-ordered
//   after wait_wave_kernel on compute_stream and reads the mapped host_masks via UVA after the
//   system-scope acquire-load of box.sequence. Thus producer copies never serialize compute,
//   and re-recording an event outside a graph can never invalidate a captured wait.
// - Failure/abort: `abort_current` / `abort(generation)` release-store `epoch.abort_sequence =
//   current_sequence` (sequence-tagged). Every wait_wave_kernel and host wait observes that word
//   (and `epoch.call_error`, set on any Failed wave or abort) and exits immediately, setting
//   device status negative so filter_wave_kernel emits all `-1` and sets no product contribution.
//   Later fixed-topology waves never published by a failing producer also wake via call_error.

#include "core/device_buffer.h"
#include "core/expert_ready_first_protocol.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::hy41_t2 {

class ReadyFirstGpu {
public:
    // `pairs` is the capacity of each filtered-id buffer. `waves` is the fixed topology slot
    // count (<= kMaxReadyFirstWaves). Each slot is used at most once per epoch/generation;
    // host `begin` or captured `begin_replay_epoch` starts a new epoch after release.
    ReadyFirstGpu(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves = 2);
    ~ReadyFirstGpu();
    ReadyFirstGpu(const ReadyFirstGpu&) = delete;
    ReadyFirstGpu& operator=(const ReadyFirstGpu&) = delete;

    // Starts a new host generation. Blocks on a condition variable until every wave from the
    // prior generation has been retired on device and released on host (bounded timeout throws
    // logic_error rather than spinning forever). Resets call_error/abort_sequence as epoch
    // payload before release-storing a fresh nonzero sequence token. Old mailboxes are scoped
    // by their new sequence token and cannot satisfy the new generation's waits.
    void begin(std::uint64_t generation, std::uint32_t active_pairs = 0);

    // Capturable tiny kernel that advances sequence (skipping 0) and 64-bit generation and
    // clears abort_sequence/call_error as epoch payload, release-storing sequence LAST. Place
    // on compute_stream before wave 0's wait. Host producer observes the new epoch by
    // acquire-loading epoch_sequence(). Must run only after the prior epoch's waves on that
    // compute stream have finished (guaranteed by stream order when per-layer).
    void begin_replay_epoch(cudaStream_t compute_stream);
    void set_active_pairs(std::uint32_t active_pairs);

    // Publishes a binary expert mask ([experts], 1 = device-visible, 0 = not) for the current
    // epoch. `copy_stream` is accepted for source compatibility and ignored: mask transfer is
    // performed on compute_stream after the mailbox wait, so `copy_stream` may be nullptr.
    // Returns false without side effects if `generation` is stale for the current epoch.
    bool publish(std::uint32_t wave, const std::int32_t* expert_mask,
                 cudaStream_t copy_stream, std::uint64_t generation);
    // Explicit (sequence, generation) form: returns false if either is not current, preventing
    // a slow host producer from publishing into a newer epoch after sequence reset/advance.
    bool publish_sequence(std::uint32_t wave, const std::int32_t* expert_mask,
                          std::uint64_t generation, std::uint32_t sequence);
    bool publish_failure(std::uint32_t wave, cudaStream_t copy_stream,
                         std::uint64_t generation);
    bool publish_failure_sequence(std::uint32_t wave, std::uint64_t generation,
                                  std::uint32_t sequence);
    bool publish_empty(std::uint32_t wave, std::uint64_t generation);
    bool publish_empty_sequence(std::uint32_t wave, std::uint64_t generation,
                                std::uint32_t sequence);

    // Sequence-tagged wave abort for both host waits and device polling kernels. Writes
    // epoch.abort_sequence = current epoch sequence with release ordering. Idempotent.
    // `abort(generation)` returns false without effect when `generation` is stale.
    bool abort(std::uint64_t generation) noexcept;
    void abort_current() noexcept;

    // Orders wave consumption on compute_stream. In capture mode only enqueues the capturable
    // device wait kernel (no host pre-publication requirement and no host blocking). In eager
    // mode synchronizes compute_stream first (lazy-load safety, as CudaHostHandshake::wait_prepared),
    // polls the mailbox on host with abort/call_error exits, sets call_error on failure/abort, and
    // enqueues the same wait_wave_kernel so device `status` and eager/captured kernels match.
    // Returns true for Ready or Empty (skipped), false for Failed/Aborted.
    bool wait(std::uint32_t wave, cudaStream_t compute_stream);

    // Filters original route ids into this wave's stable device buffer (and refreshes device
    // mask diagnostic storage). Negative, out-of-range, masked-out, non-ready and call-failed
    // routes become -1 while pair positions are preserved. Existing moe_sort_routes and narrow
    // vector products consume filtered_ids() unchanged.
    void filter(const std::int32_t* ids, cudaStream_t compute_stream, std::uint32_t wave);
    [[nodiscard]] const std::int32_t* filtered_ids(std::uint32_t wave) const;
    [[nodiscard]] const std::int32_t* device_mask(std::uint32_t wave) const;

    // Capturable last-reader marker: retire_wave_kernel reads epoch.sequence from mapped memory
    // at execution time and release-stores it to box.retired. Idempotent for fixed-topology
    // cleanup. In eager mode synchronizes compute_stream so retirement is observable on return.
    void retire(std::uint32_t wave, cudaStream_t compute_stream);
    // Host acknowledgement after observing device retirement. On success stores box.released
    // (release-store) and marks the ledger slot released/unpublished, waking blocked begin().
    // Throws without modifying host or mailbox state if retirement for the current sequence
    // has NOT been observed.
    void release(std::uint32_t wave);
    void release_sequence(std::uint32_t wave, std::uint32_t expected_sequence);
    // Non-throwing observer form used by replay/release workers: returns true and releases
    // exactly when this published slot's device retirement word matches its published
    // sequence; returns false (changing nothing) otherwise.
    bool try_release_retired(std::uint32_t wave) noexcept;

    [[nodiscard]] bool retired(std::uint32_t wave) const;
    [[nodiscard]] bool failed(std::uint32_t wave) const;
    [[nodiscard]] bool is_released(std::uint32_t wave) const;
    [[nodiscard]] bool is_published(std::uint32_t wave) const;
    [[nodiscard]] std::size_t unreleased_count() const noexcept;
    [[nodiscard]] std::uint32_t retired_word(std::uint32_t wave) const;

    [[nodiscard]] std::uint32_t waves() const noexcept;
    [[nodiscard]] std::uint32_t active_pairs() const noexcept;
    [[nodiscard]] std::uint32_t sequence() const noexcept; // current epoch sequence token
    [[nodiscard]] std::uint64_t generation() const noexcept;
    [[nodiscard]] std::size_t device_bytes() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::hy41_t2
