#pragma once

// Hy4.1 M5 T2 correction-1: pure, CUDA-header-free wave mailbox protocol and slot ledger.
//
// Adapted from in-tree cuda_host_handshake.cuh handshake::publish / DeviceMailbox (Apache-2.0,
// Matt's NInfer / ninfer-all): payload words are written first with relaxed stores and the
// sequence token is release-stored LAST. Readers acquire-load the sequence token FIRST and
// never read state/generation/mask payload until the token matches the current replay's
// epoch sequence read from memory at execution time.
//
// This header has no CUDA includes so the host protocol state machine and slot ledger run in
// Mac CPU tests (plain, ASan/UBSan and TSan). The CUDA .cu kernels use cuda::atomic_ref with the
// identical load order and call the same pure classify_wave_payload / filter_route_from_mask
// decision functions.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::hy41_t2 {

enum class WaveState : std::uint32_t { Pending = 0, Ready = 1, Failed = 2, Empty = 3 };

enum class WaveDecision : std::uint32_t {
    ContinueWait = 0,
    Ready = 1,
    Failed = 2,
    Empty = 3,
    Aborted = 4
};

inline constexpr std::uint32_t kMaxReadyFirstWaves = 64;
// Handshake-equivalent residency bits from ExpertDelivery's split_routes (`needed` words).
// Mirrored here so pure host logic and tests do not depend on anonymous-namespace constants;
// expert_delivery.cu static_asserts these against its kHit/kMiss/kCountMask definitions.
inline constexpr std::uint32_t kSplitCountMask = (1u << 30) - 1u;
inline constexpr std::uint32_t kSplitHitBit = 1u << 30;
inline constexpr std::uint32_t kSplitMissBit = 1u << 31;

// Host-mapped, device-polled mailbox for one fixed wave slot. Every word is a naturally aligned
// 32-bit word (system-atomic loads/stores on PCIe mapped memory per CCCL). Three 64-byte cache
// lines: sequence publication, retirement and release acknowledgement.
struct alignas(64) ReadyFirstWaveMailbox {
    alignas(64) std::uint32_t sequence = 0; // release-store token, ALWAYS written last
    std::uint32_t state = 0;                // WaveState payload
    std::uint32_t generation_lo = 0;        // 64-bit generation payload (low word)
    std::uint32_t generation_hi = 0;        // 64-bit generation payload (high word)
    alignas(64) std::uint32_t retired = 0;  // device retire writes current epoch sequence
    std::uint32_t reserved_0 = 0;
    alignas(64) std::uint32_t released = 0; // host release acknowledgement
};

// Per-ReadyFirstGpu-instance epoch word block in mapped pinned memory (device pointer passed
// to kernels). `sequence` changes on every host begin() and on every captured advance kernel;
// generation is a 64-bit monotonic value whose high word survives 32-bit sequence wrap.
struct alignas(64) ReadyFirstEpoch {
    alignas(64) std::uint32_t sequence = 0; // current replay sequence token (nonzero once begun)
    std::uint32_t generation_lo = 0;
    std::uint32_t generation_hi = 0;
    std::uint32_t reserved_0 = 0;
    alignas(64) std::uint32_t abort_sequence = 0; // aborts iff == sequence (and sequence != 0)
    std::uint32_t call_error = 0;                 // set on wave failure/abort; skips later waves
};

#if defined(__CUDACC__)
#    define NINFER_WAVE_HD __host__ __device__
#else
#    define NINFER_WAVE_HD
#endif

[[nodiscard]] NINFER_WAVE_HD inline std::uint32_t next_sequence_token(std::uint32_t previous) noexcept {
    const std::uint32_t next = previous + 1u;
    return next == 0u ? 1u : next;
}

// First-stage check: call ONLY after an acquire-load of box sequence and a load of epoch sequence.
// Never inspect state/generation/mask before this returns true.
[[nodiscard]] NINFER_WAVE_HD inline bool wave_token_ready(std::uint32_t published_sequence,
                                           std::uint32_t epoch_sequence) noexcept {
    return epoch_sequence != 0u && published_sequence == epoch_sequence;
}

[[nodiscard]] NINFER_WAVE_HD inline bool wave_abort_requested(std::uint32_t abort_sequence,
                                               std::uint32_t epoch_sequence,
                                               std::uint32_t call_error) noexcept {
    return (epoch_sequence != 0u && abort_sequence == epoch_sequence) || call_error != 0u;
}

// Second-stage check: call ONLY after wave_token_ready() (or after loading abort/call_error).
// `state`, `pub_gen_*` are plain values loaded after the acquire-load of sequence.
[[nodiscard]] NINFER_WAVE_HD inline WaveDecision classify_wave_payload(
    std::uint32_t state, std::uint32_t pub_gen_lo, std::uint32_t pub_gen_hi,
    std::uint32_t expected_gen_lo, std::uint32_t expected_gen_hi,
    std::uint32_t abort_sequence, std::uint32_t epoch_sequence,
    std::uint32_t call_error) noexcept {
    if (wave_abort_requested(abort_sequence, epoch_sequence, call_error)) {
        return WaveDecision::Aborted;
    }
    if (pub_gen_lo != expected_gen_lo || pub_gen_hi != expected_gen_hi) {
        // A matching sequence token with inconsistent generation payload is a producer fault;
        // fail closed rather than spin forever.
        return WaveDecision::Failed;
    }
    switch (static_cast<WaveState>(state)) {
        case WaveState::Ready: return WaveDecision::Ready;
        case WaveState::Failed: return WaveDecision::Failed;
        case WaveState::Empty: return WaveDecision::Empty;
        default: return WaveDecision::Failed; // invalid state for a valid token: fail closed
    }
}

// Exact filter predicate used by filter_wave_kernel. A route survives only when its own wave
// is Ready (status 1), the call has not failed/aborted, the expert id is in [0, experts) and the
// current generation's mask marks it. `mask_value` must only be loaded by the caller for an
// in-range expert id.
[[nodiscard]] NINFER_WAVE_HD inline std::int32_t filter_route_from_mask(
    std::int32_t expert, int wave_status, std::uint32_t call_error,
    std::int32_t mask_value, std::uint32_t experts) noexcept {
    if (wave_status != 1 || call_error != 0) { return -1; }
    if (expert < 0 || static_cast<std::uint32_t>(expert) >= experts) { return -1; }
    return mask_value != 0 ? expert : -1;
}

#undef NINFER_WAVE_HD

namespace hostproto {
inline std::atomic_ref<std::uint32_t> atom(std::uint32_t& word) noexcept {
    return std::atomic_ref<std::uint32_t>(word);
}
inline std::atomic_ref<std::uint32_t> atom_const(const std::uint32_t& word) noexcept {
    // Underlying storage is always non-const uint32_t; const is only a view qualifier here.
    // (Also avoids libc++ atomic_ref<const T> load pointer-qualifier quirk on Darwin.)
    return std::atomic_ref<std::uint32_t>(const_cast<std::uint32_t&>(word));
}
} // namespace hostproto

// Producer publication: writes generation, state and a cleared retired word first (relaxed),
// then release-stores the sequence token LAST. Never touches masks on failure/empty publication;
// on `kReady` the caller must have written host_masks BEFORE calling this function.
inline void publish_wave_mailbox(ReadyFirstWaveMailbox& box, WaveState state,
                                 std::uint32_t gen_lo, std::uint32_t gen_hi,
                                 std::uint32_t sequence) noexcept {
    hostproto::atom(box.state).store(static_cast<std::uint32_t>(state), std::memory_order_relaxed);
    hostproto::atom(box.generation_lo).store(gen_lo, std::memory_order_relaxed);
    hostproto::atom(box.generation_hi).store(gen_hi, std::memory_order_relaxed);
    hostproto::atom(box.retired).store(0u, std::memory_order_relaxed);
    hostproto::atom(box.sequence).store(sequence, std::memory_order_release);
}

// Reads a wave only when its token matches the current epoch sequence. Payload reads happen
// strictly after the acquire-load of box.sequence that matched epoch_sequence.
[[nodiscard]] inline WaveDecision read_wave_mailbox(const ReadyFirstWaveMailbox& box,
                                                    std::uint32_t gen_lo,
                                                    std::uint32_t gen_hi,
                                                    std::uint32_t epoch_sequence,
                                                    std::uint32_t abort_sequence,
                                                    std::uint32_t call_error) noexcept {
    const auto published = hostproto::atom_const(box.sequence).load(std::memory_order_acquire);
    if (!wave_token_ready(published, epoch_sequence)) { return WaveDecision::ContinueWait; }
    const auto state = hostproto::atom_const(box.state).load(std::memory_order_relaxed);
    const auto pub_lo = hostproto::atom_const(box.generation_lo).load(std::memory_order_relaxed);
    const auto pub_hi = hostproto::atom_const(box.generation_hi).load(std::memory_order_relaxed);
    return classify_wave_payload(state, pub_lo, pub_hi, gen_lo, gen_hi, abort_sequence,
                                 epoch_sequence, call_error);
}

// Full host eager polling loop shared by tests and ReadyFirstGpu eager waits. Exits on ready,
// failed, empty, abort or call error; PauseFn yields or sleeps (and may bound test time).
template <class PauseFn>
[[nodiscard]] WaveDecision host_poll_wave(const ReadyFirstWaveMailbox& box,
                                         const ReadyFirstEpoch& epoch,
                                         PauseFn&& pause) {
    for (;;) {
        const auto seq = hostproto::atom_const(epoch.sequence).load(std::memory_order_acquire);
        const auto abort_seq = hostproto::atom_const(epoch.abort_sequence).load(std::memory_order_acquire);
        const auto call_err = hostproto::atom_const(epoch.call_error).load(std::memory_order_acquire);
        if (wave_abort_requested(abort_seq, seq, call_err)) { return WaveDecision::Aborted; }
        if (seq != 0u) {
            const auto gen_lo = hostproto::atom_const(epoch.generation_lo).load(std::memory_order_relaxed);
            const auto gen_hi = hostproto::atom_const(epoch.generation_hi).load(std::memory_order_relaxed);
            const auto dec = read_wave_mailbox(box, gen_lo, gen_hi, seq, abort_seq, call_err);
            if (dec != WaveDecision::ContinueWait) { return dec; }
        }
        pause();
    }
}

// Per-slot host lifetime bookkeeping. Distinct meanings, never conflated:
//   published: a wave mask/state was published into this slot for `sequence`.
//   used/released: slot resources are in use until host release completes.
//   retired (in the mailbox): device last-reader kernel wrote `sequence` to box.retired.
//   released (in the mailbox): host observed retirement and completed release for `sequence`.
// `complete_release` NEVER clears `published` or marks `released` unless the caller passes
// an observed retirement word equal to this slot's sequence. External `cleanup` paths that
// fail must leave the record untouched and report it back.
struct WaveSlotRecord {
    bool published = false;
    bool used = false;
    bool released = true;
    bool retire_launched = false;
    std::uint32_t sequence = 0;
    std::uint64_t generation = 0;
};

class WaveSlotLedger {
public:
    WaveSlotLedger() = default;
    explicit WaveSlotLedger(std::uint32_t slots) { assign(slots); }

    void assign(std::uint32_t slots) {
        records_.assign(slots, WaveSlotRecord{});
    }

    [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }

    [[nodiscard]] const WaveSlotRecord& record(std::uint32_t slot) const {
        return at(slot);
    }

    [[nodiscard]] bool can_publish(std::uint32_t slot) const {
        const auto& r = at(slot);
        // A slot is published at most once per epoch; release marks it retired/released for
        // the epoch and clear_for_new_epoch() re-arms it only after all slots are released.
        return !r.published && !r.used;
    }

    void mark_published(std::uint32_t slot, std::uint32_t sequence,
                        std::uint64_t generation) {
        if (sequence == 0u) { throw std::logic_error("wave ledger: zero sequence"); }
        if (!can_publish(slot)) {
            throw std::logic_error("wave ledger: wave slot not reusable/released");
        }
        auto& r = records_[slot];
        r.published = true;
        r.used = true;
        r.released = false;
        r.retire_launched = false;
        r.sequence = sequence;
        r.generation = generation;
    }

    void mark_retire_launched(std::uint32_t slot) {
        auto& r = at(slot);
        if (r.published) { r.retire_launched = true; }
    }

    // Returns true ONLY when retirement for this exact publication was observed and the slot
    // is marked released. Returns false without mutating the record otherwise.
    bool complete_release(std::uint32_t slot, std::uint32_t observed_retired_sequence) noexcept {
        auto& r = at(slot);
        if (!r.published || r.released) { return false; }
        if (observed_retired_sequence == 0u || observed_retired_sequence != r.sequence) {
            return false;
        }
        r.published = false;
        r.released = true;
        r.retire_launched = false;
        return true;
    }

    // Re-arms all slots for a new epoch. Refuses to clear any unreleased slot.
    void clear_for_new_epoch() {
        if (!all_released()) {
            throw std::logic_error("wave ledger: new epoch before prior release completed");
        }
        assign(static_cast<std::uint32_t>(records_.size()));
    }

    [[nodiscard]] bool all_released() const noexcept {
        for (const auto& r : records_) {
            if (r.used && !r.released) { return false; }
        }
        return true;
    }

    [[nodiscard]] std::size_t unreleased_count() const noexcept {
        std::size_t count = 0;
        for (const auto& r : records_) {
            if (r.used && !r.released) { ++count; }
        }
        return count;
    }

    [[nodiscard]] std::size_t published_count() const noexcept {
        std::size_t count = 0;
        for (const auto& r : records_) {
            if (r.published) { ++count; }
        }
        return count;
    }

private:
    const WaveSlotRecord& at(std::uint32_t slot) const {
        if (slot >= records_.size()) { throw std::out_of_range("wave ledger: slot index"); }
        return records_[slot];
    }
    WaveSlotRecord& at(std::uint32_t slot) {
        if (slot >= records_.size()) { throw std::out_of_range("wave ledger: slot index"); }
        return records_[slot];
    }
    std::vector<WaveSlotRecord> records_;
};

} // namespace ninfer::hy41_t2
