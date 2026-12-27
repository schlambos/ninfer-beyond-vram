#pragma once

// CUDA subset/readiness primitives for Hy4.1 M5 T2.  This class deliberately
// does not read files, allocate expert slots, or choose cache policy: T4 owns
// those producers.  It consumes a stable expert mask and publishes one bounded
// wave at a time.

#include "core/device_buffer.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::hy41_t2 {

// Host-mapped, device-polled publication for one wave.  All fields are naturally
// aligned 32-bit words; the sequence/state release store publishes the generation
// and mask metadata written before it.  The layout is public for T1's byte
// accounting, but only the .cu implementation accesses it.
struct alignas(64) ReadyFirstWaveMailbox {
    std::uint32_t sequence = 0;
    std::uint32_t state = 0; // ReadState: Pending, Ready, Failed
    std::uint32_t generation_lo = 0;
    std::uint32_t generation_hi = 0;
    alignas(64) std::uint32_t retired = 0;
    alignas(64) std::uint32_t released = 0;
};

class ReadyFirstGpu {
public:
    // `pairs` is the capacity of each filtered-id buffer.  begin() selects the
    // active pair count for the current call, which may be smaller (decode vs
    // prefill); `waves` is the fixed graph topology bound.  Eager callers can
    // use fewer waves and skip empty ones; a captured caller must keep the same
    // bound.
    ReadyFirstGpu(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves = 2);
    ~ReadyFirstGpu();
    ReadyFirstGpu(const ReadyFirstGpu&) = delete;
    ReadyFirstGpu& operator=(const ReadyFirstGpu&) = delete;

    // Starts a new generation.  Every wave of the preceding generation must
    // have been retired and released; otherwise this throws rather than
    // recycling a pinned mask or filtered-id buffer under a reader.
    void begin(std::uint64_t generation, std::uint32_t active_pairs = 0);

    // Publishes a complete expert mask ([experts], 1 = device-visible whole
    // expert, 0 = not eligible).  The caller guarantees that all weight copies,
    // pointer-table updates and prerequisite fences for these experts are done.
    // The mask H2D copy is ordered by copy_done(wave), independently of the
    // compute stream's wait.  A duplicate publication is rejected.
    // Returns false without changing state when `generation` is stale.
    bool publish(std::uint32_t wave, const std::int32_t* expert_mask,
                 cudaStream_t copy_stream, std::uint64_t generation);
    bool publish_failure(std::uint32_t wave, cudaStream_t copy_stream,
                         std::uint64_t generation);

    // Orders the compute stream after the mask copy and waits for this
    // generation's mailbox.  In eager mode the host waits after stream
    // synchronization (the lazy-load deadlock avoidance used by
    // CudaHostHandshake); in capture mode a small device polling kernel is
    // launched.  Returns false for an observed eager failure.  A captured
    // failure is represented by the device status consumed by filter().
    bool wait(std::uint32_t wave, cudaStream_t compute_stream);

    // Filters original route ids into this wave's stable device buffer.  Every
    // output pair retains its original ordinal; ineligible, padded, negative,
    // out-of-range and failed routes become -1.  Launch after wait() on the same
    // stream.  The existing moe_sort_routes/moe_vector_product path can then run
    // unchanged, including its exact fixed-point accumulation.
    void filter(const std::int32_t* ids, cudaStream_t compute_stream, std::uint32_t wave);
    [[nodiscard]] const std::int32_t* filtered_ids(std::uint32_t wave) const;
    [[nodiscard]] const std::int32_t* device_mask(std::uint32_t wave) const;

    // Records the last reader.  release() is the host acknowledgement that the
    // mapped retirement word was observed; it is intentionally separate so a
    // captured graph cannot free a buffer merely because enqueue returned.
    void retire(std::uint32_t wave, cudaStream_t compute_stream);
    void release(std::uint32_t wave);
    [[nodiscard]] bool retired(std::uint32_t wave) const;
    [[nodiscard]] bool failed(std::uint32_t wave) const;

    [[nodiscard]] std::uint32_t waves() const noexcept;
    [[nodiscard]] std::uint32_t active_pairs() const noexcept;
    [[nodiscard]] std::uint32_t sequence() const noexcept;
    [[nodiscard]] std::uint64_t generation() const noexcept;
    [[nodiscard]] std::size_t device_bytes() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::hy41_t2
