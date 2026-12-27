#pragma once

// Device side of CudaHostHandshake, for a kernel that publishes its own request after writing the
// worker's operands into mapped host memory: the stream then needs no publish() or D2H copy.

#include "core/cuda_host_handshake.h"
#include <cuda/atomic>

#include <cstdint>

namespace ninfer::handshake {

// T2 ready-first phases are separate from the original final prepared word.
// Each phase has its own cache line: a producer publishing one wave must not
// invalidate the word another wave is polling.  The array is appended to the
// original mailbox so existing users retain their field offsets and semantics.
inline constexpr std::uint32_t kMaxReadyPhases = 8;
struct ReadyPhase {
    alignas(64) std::uint32_t value = 0;
};

struct Mailbox {
    alignas(64) std::uint32_t requested = 0;
    std::uint32_t tag = 0, width = 0, flags = 0;
    alignas(64) std::uint32_t prepared = 0;
    alignas(64) std::uint32_t completed = 0;
    alignas(64) std::uint32_t retired = 0;
    alignas(64) std::uint32_t released = 0;
    ReadyPhase ready[kMaxReadyPhases];
    alignas(64) std::uint32_t aborted = 0;
    // T6: device-wait stamps ring appended after T2's fields (own cache line).
    alignas(64) WaitStamp stamps[kWaitStamps]{};
};
static_assert(sizeof(Mailbox) == 9088 && sizeof(WaitStamp) == 32 && kWaitStamps == 256);
static_assert(offsetof(Mailbox, ready) == 320 && offsetof(Mailbox, aborted) == 832 &&
              offsetof(Mailbox, stamps) == 896);

// Naturally aligned 32-bit loads/stores to mapped host memory are system-atomic even on PCIe
// devices without hostNativeAtomicSupported. Do not replace these with RMW operations.
// https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html
using Atomic = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>;

// The mapped mailbox and the device's copy of its request sequence, which the device alone writes:
// device code reads it without a round trip over the bus.
struct DeviceMailbox {
    Mailbox* box             = nullptr;
    std::uint32_t* sequence  = nullptr;
};

// One thread, once every thread whose writes the worker reads has fenced them at system scope and
// the block has synchronized.
__device__ inline void publish(DeviceMailbox mailbox, std::uint32_t tag, std::uint32_t width,
                               std::uint32_t flags) {
    const auto sequence = *mailbox.sequence + 1;
    *mailbox.sequence   = sequence;
    mailbox.box->tag    = tag;
    mailbox.box->width  = width;
    mailbox.box->flags  = flags;
    Atomic(mailbox.box->requested).store(sequence, cuda::memory_order_release);
}

} // namespace ninfer::handshake
