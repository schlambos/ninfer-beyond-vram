#pragma once

#include "core/device.h"

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <optional>
#include <string>

namespace ninfer {
namespace handshake {
struct DeviceMailbox;

// T6: one device-side wait_prepared wait measured with %globaltimer (ns).
// Publication: seq_state -> odd (release) before payload, payload+tag relaxed, seq_state -> even (release) last.
// Host reads seq_state acquire, skips odd, reads payload+tag, acquire-fences,
// re-loads seq_state (must match, be even) and checks sequence tag.
struct WaitStamp {
    std::uint64_t enter = 0;
    std::uint64_t exit = 0;
    std::uint32_t sequence = 0;
    std::uint32_t flags = 0;
    std::uint32_t tag = 0;
    std::uint32_t seq_state = 0; // seqlock: odd = writing, even = done
};
inline constexpr std::uint32_t kWaitStamps = 256;
inline constexpr std::uint32_t kWaitStampAborted = 1u;
inline constexpr std::uint32_t kWaitStampAlreadyReady = 2u;

// T6: pure serial-number helper — a slot was overwritten by a newer sequence
// only when it holds a sequence strictly newer than `expected` (mod 2^32 serial
// arithmetic). An eager call's slot holds an OLDER sequence (or 0), never newer.
constexpr bool t6_stamp_slot_overwritten(std::uint32_t slot_sequence,
                                        std::uint32_t expected_sequence) noexcept {
    return slot_sequence != expected_sequence &&
           static_cast<std::int32_t>(slot_sequence - expected_sequence) > 0;
}
}

// One in-flight exchange between a CUDA stream and a host worker. Every launch is capturable;
// eager waits block the calling host thread to allow first-use CUDA kernel loading, while a
// captured graph waits on the GPU after its kernel set has loaded.
// the worker owns its scheduling and payload buffers. The stream publishes after its D2H copies,
// waits for preparation before consuming host operands, and retires after consuming the result.
// Retirement acknowledgement prevents a later graph node from reusing the shared host buffers.
class CudaHostHandshake {
public:
    struct Request {
        std::uint32_t sequence, tag, width, flags;
    };

    // `sequence`: a zeroed device word the owner keeps for the handshake's lifetime, the last
    // request's sequence. Only the device writes it; resume() restores it after its backing was
    // replaced. `owner` names the worker in a stall message of the device (host_service_watch.h),
    // with the mailbox's sequences and the worker's last phase().
    CudaHostHandshake(const RankContext& rank, std::uint32_t* sequence, std::string owner);
    ~CudaHostHandshake();
    CudaHostHandshake(const CudaHostHandshake&) = delete;
    CudaHostHandshake& operator=(const CudaHostHandshake&) = delete;

    void publish(std::uint32_t tag, std::uint32_t width, std::uint32_t flags, cudaStream_t stream);
    // For a kernel that publishes the request itself (handshake::publish, cuda_host_handshake.cuh).
    [[nodiscard]] handshake::DeviceMailbox device() const noexcept;
    void resume();
    // Returns the host wait in ns after stream synchronization (zero during capture).
    std::uint64_t wait_prepared(cudaStream_t stream);
    // T6: acquire/seqlock-style read of the device wait stamp for `sequence` (graph replay).
    // Returns a complete matching stamp only; `*slot_sequence` (optional) always receives
    // the slot's current tag so the caller can tell an unwritten/older slot from an
    // overwritten one. Never blocks on the GPU.
    [[nodiscard]] std::optional<handshake::WaitStamp>
    wait_stamp(std::uint32_t sequence, std::uint32_t* slot_sequence = nullptr) const noexcept;

    void wait_completed(cudaStream_t stream);
    void retire(cudaStream_t stream);

    // T2 ready-first: phase i is an independent, sequence-tagged publication
    // for wave i, not an early form of the final prepared/completed states.
    // The producer publishes phase i only after that wave's destination,
    // pointer table, copies and fences are visible.  A captured wait therefore
    // never depends on later work on its own blocked stream.  The final
    // wait_prepared() remains the whole-call barrier and safe fallback.
    std::uint64_t wait_prepared_phase(cudaStream_t stream, std::uint32_t phase);
    // Capturable device-status wait: writes 1 to *device_status when phase is prepared for the
    // current device sequence, or 0 when aborted for that sequence. Consumers read *device_status
    // on the same stream after this call to distinguish readiness from abort before computing.
    void wait_phase_status(cudaStream_t stream, std::uint32_t phase,
                           std::uint32_t* device_status);
    void prepared_phase(std::uint32_t sequence, std::uint32_t phase) noexcept;
    // Releases every current wait for this sequence without marking the request
    // prepared or completed.  A failed read can consequently never become
    // logits; the owner still checks its latched error before publishing output.
    void abort(std::uint32_t sequence) noexcept;
    [[nodiscard]] bool aborted(std::uint32_t sequence) const noexcept;

    [[nodiscard]] std::optional<Request> pending(std::uint32_t last_sequence) const noexcept;
    // The currently published request word, for validating a producer's
    // sequence-tagged phase publication.  It is not a completion indication.
    [[nodiscard]] std::uint32_t requested_sequence() const noexcept;
    // Acquire snapshot of mapped request/prepare/abort words and tag for T2's host producer.
    void read_words(std::uint32_t* requested, std::uint32_t* prepared, std::uint32_t* aborted,
                    std::uint32_t* tag) const noexcept;
    void prepared(std::uint32_t sequence) noexcept;
    void completed(std::uint32_t sequence) noexcept;
    [[nodiscard]] bool retired(std::uint32_t sequence) const noexcept;
    void release(std::uint32_t sequence) noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;
    // What the worker does from now on, named in a stall message with the seconds since; a string
    // literal or another string that outlives the handshake.
    void phase(const char* name) noexcept;

private:
    [[nodiscard]] std::string describe() const;

    void* host_ = nullptr;
    void* device_ = nullptr;
    std::uint32_t* sequence_ = nullptr;
    // The CUDA device whose requests this answers: each answer counts as host-service progress
    // for a wait on that device (note_host_service_progress).
    int ordinal_ = 0;
    std::string owner_;
    std::atomic<const char*> phase_{"waiting for a request"};
    std::atomic<std::int64_t> phase_since_ns_{0};
};

} // namespace ninfer
