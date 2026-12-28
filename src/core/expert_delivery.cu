#include "core/expert_delivery.h"
#include "core/expert_pin_exchange.h"
#include "core/expert_transport.h"
#include "core/expert_prefetch_pins.h"
#include "core/route_trace.h"
#include "core/replay_capture.h"

#include "core/cpu_spin_pool.h"
#include "core/cuda_host_handshake.h"
#include "core/cuda_host_handshake.cuh"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_direct.h"
#include "core/expert_mirror.h"
#include "core/expert_split.h"
#include "core/file_read_pool.h"
#include "core/file_read_queue.h"
#include "core/host_expert_cache.h"
#include "core/growable_region.h"
#include "core/compressed_arena.h"
#include "core/mapped_host_copy.h"
#include "core/memcpy_batch.h"
#include "core/mxfp4_pal2.h"
#include "core/mxfp4_rans.h"
#include "core/mxfp4_rans_gpu.h"
#include "core/pinned_memory.h"
#include "core/prompt_span_budget.h"
#include "core/stream_copy.h"
#include "core/vmm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif
#include <utility>

namespace ninfer {

namespace {

// A size for an error message: bytes under a MiB, else whole MiB.
std::string size_text(std::uint64_t bytes) {
    if (bytes < (1U << 20)) { return std::to_string(bytes) + " bytes"; }
    return std::to_string((bytes >> 20) + ((bytes >> 19) & 1U)) + " MiB";
}

} // namespace

std::string expert_residents(std::uint64_t weight_bytes, std::uint64_t cache_bytes,
                             std::uint64_t workspace_bytes) {
    std::string out;
    const auto add = [&out](std::uint64_t bytes, const char* what) {
        if (bytes == 0) { return; }
        if (!out.empty()) { out += ", "; }
        out += size_text(bytes) + " of " + what;
    };
    add(weight_bytes, "weights");
    add(cache_bytes, "attention caches and states");
    add(workspace_bytes, "workspace");
    return out;
}
namespace {

// A round's copies a call's post work issues at most: 4 MiB of experts (the first one whatever its
// size), of which kRoundFileBytes read from files. They share the copy engine with the next
// layer's misses, which wait behind them: with eight experts a call (27 MB of Mistral 5 Nano's)
// host experts decoded up to 4% slower on an RTX 3090, 5% on an RTX 4090 (7% with MTP) and 3% on
// an RTX 5090, Gemma 4 26B-A4B and Qwen3.6-35B-A3B up to 2% and 5% on the RTX 5090; one expert a
// call was as fast as 4 MiB, and disk experts kept their rate (docs/flash-experts.md).
constexpr std::uint64_t kRoundBytes = 4ULL << 20;
// Copy kernel segments between waits for the copies stream (a call's pieces, staged runs, zeros
// and table uploads) and the rounds stream; a fuller list waits for its stream first.
constexpr std::size_t kCallSegments  = 4096;
constexpr std::size_t kRoundSegments = 256;
constexpr std::uint64_t kRoundFileBytes = 8ULL << 20;
// Batches of the copies that bring in the next layer's bank: 3-deep ring of ~10 experts each.
constexpr int kAheadRing            = 3;
constexpr std::uint64_t kAheadBytes = 26ULL << 20;
// NMR1 decode staging a copy stream: compressed bytes in flight between decode launches,
// and the most jobs one launch decodes.
constexpr std::uint64_t kRansArenaBytes = 32ULL << 20;
constexpr std::size_t kRansJobs = 2048;

// needed[e] of a call: its pairs routed to expert e, and whether the table entry the split read
// lies in the persistent cache.
constexpr std::uint32_t kCountMask = (1u << 30) - 1;
// Request flag: begin() received the family's CPU inputs, so the call may leave misses to the CPU.
constexpr std::uint32_t kCpuCall = 1;
// Optional explicit phase tags in request flags (wired via integration-only patch to
// expert_delivery.h / executor.cpp). Without a tag a call is classified by the prompt session the
// engine bracketed with prompt_phase(), and only a call outside any session and without a tag
// falls back to M4's width heuristic.
constexpr std::uint32_t kPhasePrefill     = 1u << 1;
constexpr std::uint32_t kPhaseDecode      = 1u << 2;
constexpr std::uint32_t kPhaseSpeculative = 1u << 3;
constexpr std::uint32_t kHit     = 1u << 30;
constexpr std::uint32_t kMiss    = 1u << 31;
// What a call is, for the tier: a prompt chunk (its routes are transient), a committed decode call
// (its routes are learned at once) or a speculative verification call (its routes are journaled
// until the verifier reports which columns it committed).
enum class CallPhase : std::uint8_t { Prefill, Decode, Speculative };

// The split's shared count of an expert whose table entry hits.
constexpr std::uint32_t kInCache = 1u << 31;

std::uint64_t aligned(std::uint64_t n) {
    if (n > std::numeric_limits<std::uint64_t>::max() - 255) {
        throw std::invalid_argument("expert delivery: byte extent overflow");
    }
    return (n + 255) / 256 * 256;
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::invalid_argument("expert delivery: byte count overflow");
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument("expert delivery: byte count overflow");
    }
    return a * b;
}

// Use the core's existing fixed-address allocation when the Program supports model suspend. An
// elastic cache is a growable region: addresses for every expert, `bytes` of them in slots.
struct Storage {
    DeviceBuffer owned;
    VmmRegion region;
    GrowableRegion growable;
    void* p = nullptr;
    std::size_t bytes = 0;
    Storage() = default;
    Storage(std::size_t n, int device, bool suspendable) : bytes(n) {
        if (suspendable) {
            region = VmmRegion(n, {.device = device});
            p = region.span().data;
        } else {
            owned = DeviceBuffer(n);
            p = owned.p;
        }
    }
    void fill() {
        if (growable) {
            // An elastic cache maps a run of granules for each of its pools: zero every run.
            const std::size_t g = growable.granule();
            for (std::size_t at = 0; at < growable.bytes();) {
                if (!growable.mapped(at, g)) {
                    at += g;
                    continue;
                }
                std::size_t end = at + g;
                while (end < growable.bytes() && growable.mapped(end, g)) { end += g; }
                CUDA_CHECK(ninfer::fill_and_wait(static_cast<std::byte*>(p) + at, 0, end - at));
                at = end;
            }
        } else {
            CUDA_CHECK(ninfer::fill_and_wait(p, 0, bytes));
        }
    }
    [[nodiscard]] std::uint64_t backing_bytes() const noexcept {
        return growable ? growable.mapped_bytes() : region ? region.reserved_bytes() : bytes;
    }
    void release_backing() {
        if (growable) { growable.release_backing(); }
        else { region.release_backing(); }
    }
    void restore_backing() {
        if (growable) { growable.restore_backing(); }
        else { region.restore_backing(); }
    }
};

// Device ranges a call hands the host service (the CPU's operands), into mapped host memory: the
// pairs' expert ids, then up to kCpuInputs inputs of the family's.
constexpr int kCpuInputs = 3;
struct HostCopies {
    const std::byte* source[1 + kCpuInputs]{};
    std::byte* target[1 + kCpuInputs]{};
    std::uint32_t bytes[1 + kCpuInputs]{};
};

// One block: a shared histogram of the call's experts, then each pair's cached/missing id and each
// set's experts (their count, then the experts ascending) by the table entry the expert has now.
// It writes the mask and `copies` into mapped host memory and publishes the request itself.
// Tables change only at missing entries or at experts absent from this call, so cached consumers
// can read them while the host prepares the rest. An entry in a lent bank (`lent`: [bank][low,
// high), empty when not lent) hits in a narrow call only: a wide call, which routes half the
// layer's experts or more, may take that bank back while its cached pairs run.
__global__ void split_routes(const std::int32_t* ids, std::uint32_t pairs, int experts,
                             std::uint32_t wide_min_pairs,
                             const void* const* tables, std::uintptr_t low, std::uintptr_t high,
                             const std::uintptr_t* lent, std::int32_t* cached,
                             std::int32_t* missing, std::int32_t* cached_experts,
                             std::int32_t* missing_experts, std::uint32_t* needed,
                             HostCopies copies, handshake::DeviceMailbox mailbox, std::uint32_t tag,
                             std::uint32_t flags) {
    extern __shared__ std::uint32_t counts[];
    __shared__ std::uint32_t routes, sets[2][32], listed[2];
    if (threadIdx.x == 0) {
        routes    = 0;
        listed[0] = listed[1] = 0;
    }
    for (int e = threadIdx.x; e < experts; e += blockDim.x) { counts[e] = 0; }
    __syncthreads();
    for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { atomicAdd(counts + e, 1u); }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        if (counts[e]) { atomicAdd(&routes, 1u); }
    }
    __syncthreads();
    const bool wide = (pairs >= wide_min_pairs && 2 * routes >= std::uint32_t(experts)) || (wide_min_pairs > 0 && routes >= 450u);
    const std::uintptr_t lent_low[2]{lent[0], lent[2]}, lent_high[2]{lent[1], lent[3]};
    const auto hit = [&](const void* entry) {
        const auto address = reinterpret_cast<std::uintptr_t>(entry);
        if (address >= low && address < high) { return true; }
        return !wide && ((address >= lent_low[0] && address < lent_high[0]) ||
                         (address >= lent_low[1] && address < lent_high[1]));
    };
    // Each warp ballots its experts of a block-wide pass; earlier warps and passes place them.
    // A routed expert's count keeps its hit in the top bit for the pairs below.
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int first = 0; first < experts; first += blockDim.x) {
        const int e               = first + threadIdx.x;
        const std::uint32_t count = e < experts ? counts[e] : 0;
        const bool in_cache       = count != 0 && hit(tables[e]);
        const unsigned hits       = __ballot_sync(~0u, in_cache);
        const unsigned misses     = __ballot_sync(~0u, count != 0 && !in_cache);
        if (e < experts) {
            needed[e] = count == 0 ? 0u : (count & kCountMask) | (in_cache ? kHit : kMiss);
            if (in_cache) { counts[e] = count | kInCache; }
        }
        if (lane == 0) {
            sets[0][warp] = __popc(hits);
            sets[1][warp] = __popc(misses);
        }
        __syncthreads();
        std::uint32_t at[2]{listed[0], listed[1]};
        for (int w = 0; w < warp; ++w) {
            at[0] += sets[0][w];
            at[1] += sets[1][w];
        }
        const unsigned below = (1u << lane) - 1;
        if (count != 0) {
            if (in_cache) {
                cached_experts[1 + at[0] + __popc(hits & below)] = e;
            } else {
                missing_experts[1 + at[1] + __popc(misses & below)] = e;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 0; w < int(blockDim.x >> 5); ++w) {
                listed[0] += sets[0][w];
                listed[1] += sets[1][w];
            }
        }
        __syncthreads();
    }
    for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e            = ids[p];
        const bool valid       = e >= 0 && e < experts;
        const bool cached_pair = valid && (counts[e] & kInCache) != 0;
        cached[p]  = cached_pair ? e : -1;
        missing[p] = valid && !cached_pair ? e : -1;
    }
    // 16-byte words where both ends and the length allow, else 4-byte words or bytes: a warp's
    // writes into mapped memory cross the bus as fewer, wider writes.
    for (int c = 0; c < 1 + kCpuInputs; ++c) {
        const std::byte* source = copies.source[c];
        std::byte* target       = copies.target[c];
        const std::uint32_t n   = copies.bytes[c];
        const auto ends = reinterpret_cast<std::uintptr_t>(source) |
                          reinterpret_cast<std::uintptr_t>(target) | n;
        if ((ends & 15) == 0) {
            for (std::uint32_t i = threadIdx.x; i < n / 16; i += blockDim.x) {
                reinterpret_cast<uint4*>(target)[i] = reinterpret_cast<const uint4*>(source)[i];
            }
        } else if ((ends & 3) == 0) {
            for (std::uint32_t i = threadIdx.x; i < n / 4; i += blockDim.x) {
                reinterpret_cast<std::uint32_t*>(target)[i] =
                    reinterpret_cast<const std::uint32_t*>(source)[i];
            }
        } else {
            for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) { target[i] = source[i]; }
        }
    }
    // The host reads the mask and the copies once it sees the request.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        cached_experts[0]  = std::int32_t(listed[0]);
        missing_experts[0] = std::int32_t(listed[1]);
        handshake::publish(mailbox, tag, pairs, flags);
    }
}

} // namespace

struct ExpertDelivery::Impl {
    struct Layer {
        ExpertDeliveryLayer source;
        Storage tables;
        std::size_t table_bytes = 0;
        std::size_t pal2_words  = 0;
        std::unique_ptr<PinnedHostBuffer> mirror;
        // Whole-table uploads alternate between two pinned copies, so the mirror can change while
        // an earlier upload still reads its copy.
        std::unique_ptr<PinnedHostBuffer> upload[2];
        cudaEvent_t uploaded[2]{};
        int next_upload = 0;
        bool dirty      = false;
        std::vector<std::int32_t> slot_of;
        std::uint32_t cached = 0; // slots holding this layer's experts
        std::uint32_t pool   = 0; // the pool of slots its experts fit
        // Bank stride of each blob: the blob's bytes when every expert's are equal (the resident
        // layout, one copy per run of experts), else its aligned maximum.
        std::vector<std::uint64_t> stride;
        // The other layer whose wide call followed this layer's last wide call; before the first
        // pass the next layer, or none (-1) after the last.
        std::int64_t successor = -1;
        std::vector<std::uint64_t> total; // the narrow calls' routes of each expert
        bool cpu = false;                 // the family computes its experts on the CPU
        std::vector<std::uint32_t> last_prompt;
        std::vector<std::uint64_t> prompt_hits;
        std::vector<std::uint64_t> previous;
        std::vector<double> recent;
        // Where each expert's entries point besides a cache slot: the lent slot holding it, and
        // the bank whose layout they address (-1: none).
        std::vector<std::int32_t> lent_of;
        std::vector<std::int8_t> bank_of;
        // FXS: per-blob host swap slot index [expert * blobs + b] in fxs_host->slots (-1: none).
        std::vector<std::int32_t> host_slot_of;
        // FXS: per-expert CPU-miss counter; nominates for background VRAM promotion on the
        // (K+1)-th CPU miss (f70093802 + AW1 e336bd3ec async promotion).
        std::vector<std::uint8_t> fxs_cpu_misses;
        // FXS: exponentially-decayed narrow route frequency (decayed 0.95x every 4 passes,
        // matching ExpertTier::decay, since tier->end_pass() does not run under FXS).
        std::vector<float> fxs_recent_hits;
    };
    struct Bank {
        std::int64_t layer = -1;
        std::vector<unsigned char> valid;
        std::vector<std::uint64_t> pal_bytes; // [expert * blobs + b]
    };
    struct Slot {
        std::int32_t layer = -1, expert = -1;
        std::uint32_t pool = 0;
        // Its table entries still point elsewhere: a promotion's are patched at the next call, a
        // round's once its copy has landed.
        bool pending             = false;
        std::uint64_t generation = 0;
        std::uint64_t lru_used   = 0;
        bool from_bg_fill        = false;
        bool bg_hit_seen         = false;
        std::vector<std::uint64_t> written;
        std::vector<std::uint64_t> blob_offset, pal_bytes, stored_bytes;
    };
    // A slot of a lent bank: bank k holds slots [k * per_bank, (k + 1) * per_bank). `used`: the
    // last call that routed its expert.
    struct LentSlot {
        std::int32_t layer = -1, expert = -1;
        std::uint64_t used       = 0;
        std::uint64_t generation = 0;
        bool from_bg_fill        = false;
        bool bg_hit_seen         = false;
        std::vector<std::uint64_t> written;
        std::vector<std::uint64_t> blob_offset, pal_bytes, stored_bytes;
    };

    // The cache slots of the layers whose experts' blobs need the same room (each blob's largest
    // bytes and tail in those layers, 256-byte aligned): the tier's pools (core/expert_tier.h). A
    // pool's slots are ids [first, first + capacity), the first `count` of them backed, at `base`
    // in the cache one after another; an elastic cache reserves `span` bytes for each, a whole
    // number of granules.
    struct Pool {
        std::vector<std::uint64_t> offset, size; // per blob, within a slot
        std::uint64_t slot_bytes = 0, base = 0, span = 0;
        std::int32_t first     = 0;
        std::uint32_t capacity = 0, count = 0, layers = 0;
        std::vector<std::int32_t> free; // popped lowest first
    };
    // The next layer's bank, which post work fills in batches on a stream of its own while the call's
    // consumers and the layer's other calls run: the bank (-1: none), its layer, the experts it
    // brings in, the most routed first, of which `next` on are left, and the last two batches' ends.
    struct Ahead {
        int bank          = -1;
        std::size_t layer = 0, next = 0;
        std::vector<std::int32_t> experts;
        std::size_t issued = 0;
        cudaEvent_t landed[kAheadRing]{};
        int batch = 0;
    };
    struct Deferred {
        std::size_t layer;
        std::int32_t expert, slot;
        cudaEvent_t landed = nullptr; // a round's copy; null: a promotion, ordered on `copies`
        std::int32_t demote_hslot = -1; // optional HostTier slot receiving D2H demotion of evicted victim
        std::uint64_t demote_bytes[HostExpertCache::kMaxBlobs]{};
        std::uint32_t demote_blobs = 0;
    };
    // A host-to-device copy of contiguous bytes from one pinned range or a run of file extents.
    struct Piece {
        std::byte* target = nullptr;
        const std::byte* pinned = nullptr;
        const std::byte* pinned_device = nullptr; // where the copy kernel reads `pinned`
        std::uintptr_t region = 0;
        std::vector<ExpertExtent> extents;
        std::uint64_t bytes = 0;
        std::uint64_t stored = 0; // NMR1/NMR2 stored bytes of `bytes` raw bytes; 0: verbatim
        std::uint64_t pal2 = 0;   // PAL2-bitmap stored bytes (inline decode); 0: not PAL2
        std::uint8_t rans_version = 0;
        std::uint64_t tail = 0;   // the blob's zero tail, for the decoder's guard
        // The compressed tier's key for this blob (~0: none), and the tier run holding its
        // stored bytes when a flush can decode from there instead of staging (~0: miss).
        std::uint64_t tier_key = ~0ULL, tier_offset = ~0ULL;
        std::int32_t host_slot = -1;
        std::uint8_t host_blob = 0;
        std::uint32_t host_prefix = 0;
        // Identified decode mini-bank scratch destination (-1 when not a scratch piece).
        std::int16_t scratch_bank = -1;
        std::int32_t scratch_slot = -1;
    };

    RankContext rank;
    ExpertDeliveryOptions options;
    std::shared_ptr<replay_capture::Writer> replay_;
    std::uint32_t replay_call_id_ = 0;
    std::uint32_t replay_route_call_id_ = 0;
    std::string replay_context_;
    std::vector<Layer> layers;
    std::uint32_t max_experts = 0;
    // Per blob: a lent slot's offset/size (aligned for the largest blob and tail of any layer), the
    // bank region offset/size and the zero tail kept after a bank run.
    std::vector<std::uint64_t> slot_offset, slot_size, bank_offset, bank_size, tail;
    std::uint64_t slot_bytes = 0, bank_bytes = 0;
    std::vector<Pool> pools;
    // What backs a pool's slots: an elastic cache maps whole granules for each pool; one region
    // holds every pool's slots and rounds once.
    std::uint64_t unit         = 1;
    std::uint64_t expert_count = 0;
    Storage cache, cached_ids, missing_ids;
    // The call's expert lists, cached then missing (each its count, then the experts), and last
    // the handshake's sequence word.
    Storage lists;
    std::int32_t* cached_experts  = nullptr;
    std::int32_t* missing_experts = nullptr;
    // The addresses a table entry lies in when it points into the cache: an elastic cache's whole
    // reservation, so graphs captured before it grew still find its later slots.
    std::uint64_t cache_span = 0;
    std::vector<Storage> banks;
    std::vector<Bank> bank_state;
    int last_bank = 0;
    // Lent banks (ExpertDeliveryOptions::lend_banks): their slots, the slots one bank holds (0:
    // banks are never lent), which banks are lent, the device copy of their address ranges the
    // split reads and its pinned source, the narrow passes since the last wide call, and the
    // served calls' count.
    std::vector<LentSlot> lent_slots;
    std::uint32_t per_bank = 0;
    std::vector<unsigned char> bank_lent;
    Storage lent_ranges;
    std::unique_ptr<PinnedHostBuffer> host_ranges;
    bool ranges_dirty         = false;
    std::uint32_t quiet_passes = 0;
    std::uint64_t stamp        = 0;
    std::unique_ptr<PinnedHostBuffer> needed_host, staging;
    void* needed_mapped = nullptr;
    std::vector<Slot> slots; // every pool's, backed or not
    std::vector<Deferred> deferred;
    // The tier over the pools, the last narrow call's layer (a lower one starts a pass), and a
    // round's candidates whose copies post work has not issued yet.
    std::unique_ptr<ExpertTier> tier;
    std::int64_t last_narrow = -1;
    std::vector<Deferred> queued;
    cudaStream_t rounds = nullptr;
    std::vector<cudaEvent_t> spare_events;
    std::unique_ptr<PinnedHostBuffer> round_staging; // disk experts: a call's round reads
    cudaEvent_t round_staged = nullptr;               // the staging's last copies
    // A CPU share: the pool, the split, the call's inputs and ids on the host, the CPU's
    // products and flag, the corrected missing ids, and disk experts' bytes read for the CPU.
    std::unique_ptr<CpuSpinPool> pool;
    ExpertSplit split;
    // host_ids is written by split_routes before the handshake publishes a request and read by
    // the worker before prepared(). spec_begin/spec_commit drain around a round, so graph replay
    // cannot reuse the mapped storage while the worker is consuming it.
    std::unique_ptr<PinnedHostBuffer> host_inputs, host_ids, host_products, host_flag, host_missing;
    void* host_inputs_mapped = nullptr;
    void* host_ids_mapped    = nullptr;
    Storage products, cpu_flag;
    std::vector<std::byte> cpu_bytes;
    cudaEvent_t copies_begun = nullptr, copies_done = nullptr; // a call's copies, timed
    // The CPU workers spin (spinning) until cpu_until, 500 ms after the last call whose misses
    // they computed; a call with none (every expert cached, a wide call, no CPU share) keeps
    // them asleep, and a call that has some wakes them.
    bool spinning = false;
    std::chrono::steady_clock::time_point cpu_until{};
    std::optional<CudaHostHandshake> handshake;
    cudaStream_t copies = nullptr, ahead_copies = nullptr, la_copies = nullptr;
    Ahead ahead;
    // With the copy kernel (ExpertDeliveryOptions::copy_kernel): the queues of `copies`, `rounds`
    // and `ahead_copies`, and -1 ids for a failed call's missing pairs.
    bool copy_kernel = false;
    std::unique_ptr<SegmentCopies> call_queue, round_queue, ahead_queue;
    std::unique_ptr<PinnedHostBuffer> unrouted;
    cudaEvent_t copied[2]{};
    std::uint64_t half_bytes = 0;
    int half = 0;
    std::uint64_t staging_cursor = 0;
    std::vector<FileRead> batch_reads;
    struct StagedCopy {
        void* target;
        const std::uint8_t* source;
        std::size_t bytes;
        const std::uint8_t* device_source = nullptr; // copy-kernel source, when it differs
    };
    std::vector<StagedCopy> batch_copies;
    std::vector<void*> batch_dsts;
    std::vector<const void*> batch_srcs;
    std::vector<std::size_t> batch_lens;
    bool batch_copy_ok = true;
    // A decode call's CPU share: its experts' file reads, which the call's last staged reads take
    // along (compute_cpu), and their part of that submission's time once read.
    std::vector<FileRead>* share_reads = nullptr;
    double share_read_us = -1;
    std::unique_ptr<FileReadPool> files; // the artifact's, then a drive mirror's
    std::size_t artifact_files = 0; // with a drive mirror, the artifact's file count
    std::vector<FileRead> striped_reads;
    // T4 producer transport: projection planning, physical completion tracking, demand-aware
    // prefetch gating and per-operation traffic accounting (core/expert_transport.h). The M4
    // consumer path is unchanged; split public readiness is opt-in (NINFER_T4_SPLIT_READY=1)
    // until the T2 consumer binding activates it.
    transport::TransportAccounting xport_acct;
    transport::CompletionTracker xport_tracker;
    transport::PrefetchGate xport_pf_gate;
    transport::FenceTable xport_fence_table;
    transport::TrafficClass xport_class = transport::TrafficClass::Internal;
    bool xport_enabled = true;
    bool xport_track_enabled = false;
    bool xport_split_ready = false;
    bool xport_fence_allowed = false;
#ifdef NINFER_HY41_T2_READY_FIRST
    // T4.3 <-> T2 attribution: handshake sequence of the active demand serve() (0 outside
    // demand serve, so post()/lookahead flushes never publish demand early waves), and a
    // bounded flush-counter -> handshake-sequence map for device_ready event lookup.
    std::atomic<std::uint32_t> t2_active_serve_seq{0};
    mutable std::mutex t2_flush_mu;
    std::map<std::uint64_t, std::uint32_t> t2_flush_to_handshake;
#endif
    bool xport_gate_up_first = true;
    std::uint32_t xport_gate_up_lead = 6;
    std::uint64_t xport_request = 0;
    std::uint64_t xport_next_fence = 1;
    std::size_t xport_event_cap = 2048;
    std::size_t xport_event_init = 256;
    std::vector<transport::ProjectionLayout> xport_layouts;
    std::vector<std::uint64_t> xport_table_generation;
    std::vector<std::uint64_t> xport_range_generation;
    // Bounded, synchronized fence ownership: the producer creates, records, queries and destroys
    // its CUDA events; T2 polls through xport_poll_fences() and never touches this state.
    std::vector<std::pair<std::uint64_t, cudaEvent_t>> xport_fences;
    std::atomic<std::size_t> xport_fences_pending{0};
    std::vector<std::uint64_t> xport_poll_signalled;
    std::vector<std::uint64_t> xport_poll_failed;
    // Separate take_event/spare_events pool: only this pool is shared with the fence poller.
    struct FenceEvents {
        std::vector<cudaEvent_t> all, free;
        ~FenceEvents() { for (auto event : all) { cudaEventDestroy(event); } }
    } xport_events;
    std::mutex xport_fence_mu;
    std::vector<transport::TransferKey> xport_pending_projections; // sealed at the flush's end
    // Zero tails of this flush, split by the destination they re-zero. Single-writer,
    // split-eligible destinations when early fencing is enabled queue their tails through the
    // shared early-seal helper; everything else keeps M4's end-of-flush tail order.
    transport::ZeroTailMap xport_key_zeroes;
    std::vector<std::pair<std::byte*, std::uint64_t>> xport_tail_zeroes;
    cudaStream_t xport_flush_stream = nullptr;
    struct XportJoin {
        std::uint32_t layer = 0;
        std::uint32_t expert = 0;
        std::uint64_t bytes = 0;
        bool arrived = false;
        bool served_by_prefetch = true; // false once the join fell back to a cold read
    };
    std::vector<XportJoin> xport_pending_joins; // resolved at the end of the flush
    std::uint64_t xport_unsealed_work = 0;
    std::uint64_t xport_range_generation_counter = 0;
    std::uint64_t xport_early_seals = 0; // projections sealed before the batch finished
    cudaStream_t xport_ready_stream = nullptr;
    std::uint64_t pf_deadline_us = 5000;
    // Explicit, auditable producer-side outcomes.
    std::uint64_t xport_request_refused = 0;      // a flush refused to start while work was live
    std::uint64_t xport_fence_cap_hits = 0;       // event cap reached: whole-expert fallback
    std::uint64_t xport_fence_errors = 0;          // create/record/query failures
    std::uint64_t xport_unidentified_destinations = 0; // no stable destination generation
    std::uint64_t xport_whole_fallbacks = 0;      // projections T2 must not consume as split
    std::uint64_t xport_joined_fallbacks = 0;     // a joined prefetch fell back to a cold read
    struct XportClassGuard {
        Impl& owner;
        transport::TrafficClass previous;
        XportClassGuard(Impl& o, transport::TrafficClass c)
            : owner(o), previous(o.xport_class) { owner.xport_class = c; }
        ~XportClassGuard() { owner.xport_class = previous; }
    };
    struct XportReadId {
        transport::TransferKey key{};
        transport::DestinationRef destination{};
        std::uint32_t blob = 0;
        bool valid = false;
        bool split_ok = false; // a stable destination generation exists for this piece
    };
    std::vector<XportReadId> batch_xport;
    // Direct reads (core/expert_direct.h): the window holds the two staging halves, then the round
    // area of round_window bytes; a batch's reads go to direct_reads instead of batch_reads.
    std::unique_ptr<DirectExpertWindow> direct;
    std::unique_ptr<FileReadQueue> cold_queue;
    bool cold_demand = false, cold_reported = false;
    bool cold_direct_all = false;
    bool cpu_ram_only = false;
    bool cpu_overlap_en = true;
    bool rounds_ram_only = false;
    std::uint32_t wide_min_pairs = 0;
    std::size_t cpu_max_experts = 0;
    std::unique_ptr<HostExpertCache> host_cache;
    // Dedicated worker overlapping RAM-only CPU expert compute with NVMe O_DIRECT reads.
    std::thread cpu_overlap_thread;
    std::mutex cpu_overlap_mu;
    std::condition_variable cpu_overlap_cv;
    bool cpu_overlap_stop = false;
    bool cpu_overlap_busy = false;
    bool cpu_overlap_done = false;
    const ExpertCpuProducts::Work* cpu_overlap_work = nullptr;
    ExpertCpuProducts::Done cpu_overlap_res{};
    std::exception_ptr cpu_overlap_err;
    std::vector<std::uint8_t*> batch_direct_bufs;
    std::vector<std::size_t> batch_direct_caps;
    std::vector<std::int32_t> batch_host_slots;
    struct ServeHostDemote {
        std::int32_t hslot = -1;
        std::byte* src_dev[HostExpertCache::kMaxBlobs]{};
        std::uint64_t bytes[HostExpertCache::kMaxBlobs]{};
        std::uint32_t nb = 0;
    };
    struct HostStagePending {
        std::int32_t hslot = -1;
        std::uint32_t rem  = 0;
        bool force_main    = false;
    };
    std::vector<HostStagePending> host_stage_pending;
    std::vector<std::pair<std::size_t, std::int32_t>> serve_host_releases;
    std::vector<ServeHostDemote> serve_host_demotes;
    struct PendingHostDemote {
        std::int32_t slot = -1;
        std::uint32_t pool = 0;
        std::int32_t hslot = -1;
        cudaEvent_t done = nullptr;
    };
    cudaStream_t demote_stream = nullptr;
    std::vector<PendingHostDemote> pending_demotes;
    std::vector<StagedCopy> deferred_demote_copies;
    std::vector<StagedCopy> pf_ready_batch;
    bool demote_low_prio = true;
    bool demote_defer = true;
    std::size_t demote_reserve_env = 0;
    bool demote_reserve_env_set = false;
    bool vram_2hit_lru = false;
    std::uint64_t vram_lru_clock = 0;
    float vram_pool0_pct = 0.0F;
    bool host_promote_cnt2 = false;
    std::uint32_t host_prefill_min_hits = 0;
    std::uint32_t gpu_pref_base = 32;
    std::uint32_t gpu_pref_per_bank = 16;
    bool pin_threads = false;
    int pin_cpu_service = 0;
    int pin_cpu_pf = 1;
    bool host_exclusive = true;
    bool host_demote = true;
    bool decode_scratch_mode = false;
    bool bank1_elastic = false;
    // The second mini-bank's memory decisions (core/prompt_span_budget.h's map_bank, ported from
    // iamwavecut/ninfer-all PR #1426's restore_bank): the most slot memory the cache has held, and
    // the free plus slot memory when the device last could not give the bank (0: never, or since
    // mapped). banks[1] is mapped per sweep, so a refusal outlives its sweep: the next sweep tries
    // again only once the device has more memory than it had then.
    std::uint64_t beside_banks = 0;
    std::uint64_t bank_refused = 0;
    // Hidden-state router lookahead: async NVMe->PinnedRAM prefetcher + non-evicting GPU H2D ring
    // in banks[0][32..63] (inspired by SP-MoE 2510.10302 & Speculating Experts 2603.19289).
    bool la_enabled = false;
    bool la_gpu_stream_en = true;
    std::uint32_t la_gpu_k = 3;
    std::uint32_t la_gpu_cap = 0;
    float la_nvme_min_w = 0.0F;
    float la_gpu_min_w = 0.0F;
    std::uint32_t la_nvme_max_batch = 0;
    std::size_t direct_qd = 0;
    bool host_prefill_bypass = false;
    std::uint32_t la_nvme_k_pre1 = 8, la_nvme_k_post1 = 10, la_nvme_k_pre2 = 6, la_nvme_k_pre3 = 0;
    ExpertLookaheadRing* la_ring_host = nullptr;
    ExpertLookaheadRing* la_ring_dev  = nullptr;
    DeviceBuffer d_la_seq;
    std::unique_ptr<std::atomic<std::uint8_t>[]> vram_present;
    std::atomic<std::int32_t> serve_cur_li{-1};
    bool mirror_is_full = false;
    std::uint32_t full_mirror_split_max_n = 8U;
    bool tail_latency_aware_mirror = false;
    bool group_physical_records = false;
    bool io_fixed_bufs = false;
    std::atomic<std::uint64_t> drive_inflight_bytes[2]{{0}, {0}};
    std::atomic<std::uint64_t> demand_inflight_bytes{0};
    std::atomic<double> drive_bw_ewma[2]{{6.5e9}, {4.2e9}};
    // Wave 3 Unified Persistent Async io_uring pipeline (single service-thread ring for both
    // demand and L+1/L+2/L+3 NVMe lookahead, zero QD=0 drains, zero pf_thread/pf_mu contention).
    bool unified_async_io = false;
    float la_nvme_min_w_l2 = 0.25F;
    float la_nvme_min_w_l3 = 0.32F;
    std::uint32_t async_pf_max_inflight = 10U;
    std::uint32_t async_pf_demand_max_exp = 6U;
    static constexpr std::uint32_t kAsyncGroupDemand = 0U;
    static constexpr std::uint32_t kAsyncGroupPf     = 1U;
    static constexpr std::size_t   kAsyncPfSlots     = 32;
    static constexpr std::uint64_t kAsyncTagPfBit    = 1ULL << 63;
    struct AsyncPfSlot {
        static constexpr std::size_t kMaxPieces = 16;
        std::int32_t  li = -1;
        std::int32_t  exp = -1;
        std::int32_t  hslot = -1;
        std::uint8_t  state = 0; // 0=free, 1=inflight, 2=ready_pinned
        std::uint16_t gen = 0;
        std::uint32_t nb = 0;
        std::uint32_t rem_pieces = 0;
        std::uint32_t total_pieces = 0;
        std::uint64_t bytes[2]{0, 0};
        std::uint32_t pfx[2]{0, 0};
        bool          failed = false;
        bool          used = false;
        std::uint8_t  piece_blob[kMaxPieces]{};
        std::uint8_t  piece_drive[kMaxPieces]{};
        std::uint8_t  piece_done[kMaxPieces]{};
        std::uint64_t piece_off[kMaxPieces]{};
        std::uint64_t piece_len[kMaxPieces]{};
        // Active in-flight join state during current serve(L) call (service thread only):
        bool          joined = false;
        std::byte*    join_dst[2]{nullptr, nullptr};
        bool          join_force_main = false;
        bool          join_admit_host = true;
        bool          join_fallback_needed = false;
    };
    std::unique_ptr<AsyncPfSlot[]> async_pf_slots;
    std::vector<std::int16_t>      async_pf_map;
    std::uint32_t                  async_pf_inflight_experts = 0;
    std::size_t                    async_pf_cursor = 0;
    std::uint32_t                  async_la_last_seq = 0;
    std::vector<std::int16_t>      serve_async_joined_slots;
    std::vector<std::int16_t>      serve_async_ready_pins;
    std::vector<StagedCopy>        serve_async_prelanded_copies;
    std::vector<FileReadQueue::AsyncReadOp> async_submit_buf;
    std::vector<FileReadQueue::AsyncReadOp> async_demand_ops;
    std::atomic<bool>              kick_la_pending{false};
    std::atomic<std::uint64_t>     async_drain_req{0};
    std::atomic<std::uint64_t>     async_drain_ack{0};
    // Reusable scratch vectors for read_cold_striped (eliminates ~10 vector allocs/layer x 41K).
    std::vector<transport::LogicalRead> rc_logical;
    std::vector<std::size_t> rc_orig_index;
    std::vector<QueuedFileRead> rc_sub_reads;
    std::vector<std::size_t> rc_parent_of, rc_sub_off_of, rc_sub_len_of;
    std::vector<std::uint8_t> rc_sub_drive;
    std::vector<std::uint64_t> rc_sub_tokens;
    std::vector<transport::TransportAccounting::ReadTicket> rc_sub_tickets;
    std::vector<std::uint8_t> rc_sub_reported, rc_sub_landed_seen, rc_sub_inflight;
    std::vector<std::uint32_t> rc_remaining;
    std::atomic<bool> demand_io_active{false};
    std::atomic<bool> pf_stop{false};
    std::vector<std::filesystem::path> pf_all_files;
    std::unique_ptr<FileReadQueue> pf_queue;
    std::thread pf_thread;
    static constexpr std::size_t kPfRingSlots = 24;
    std::uint64_t cold_subchunk_bytes = 512ULL << 10;
    bool la_nvme_active = false;
    bool pf_direct_host = false; // zero-copy NVMe LA directly into HostTier slots (0 MiB pf_mem_base)
    struct PfSlot {
        std::byte* base       = nullptr;
        const std::byte* dev  = nullptr;
        std::int32_t hslot    = -1; // HostExpertCache slot when pf_direct_host == true
        std::size_t off[2]{};
        std::size_t cap[2]{};
        std::uint32_t pfx[2]{};
        std::uint64_t bytes[2]{};
        std::uint32_t nb      = 0;
        std::int32_t li       = -1;
        std::int32_t exp      = -1;
        std::atomic<std::uint8_t> state{0}; // 0=Empty, 1=Reading, 2=Ready
        std::uint32_t pin_count = 0;
        std::uint64_t valid_bytes = 0;
        std::uint64_t deadline_ns = 0;
        bool outcome_counted = false;
        std::uint32_t generation = 0;
    };
    std::byte* pf_mem_base      = nullptr;
    const std::byte* pf_mem_dev = nullptr;
    std::size_t pf_mem_bytes    = 0;
    bool pf_mem_thp             = false;
    std::unique_ptr<PfSlot[]> pf_slots;
    std::mutex pf_mu;
    std::vector<std::int16_t> pf_map; // [layers * max_experts] -> slot or -1
    std::size_t pf_cursor       = 0;
    std::atomic<std::uint64_t> pf_nvme_issued_ctr{0};
    std::atomic<std::uint64_t> pf_nvme_filtered_low_w_ctr{0};
    std::atomic<std::uint64_t> la_gpu_filtered_low_w_ctr{0};
    std::atomic<std::uint64_t> pf_nvme_score_cnt_ctr{0};
    std::atomic<std::uint64_t> pf_nvme_score_sum_milli_ctr{0};
    std::atomic<float> pf_nvme_score_min_ctr{1e9F};
    std::atomic<float> pf_nvme_score_max_ctr{-1e9F};
    // T6: completed lookahead drive read bytes (completed payload, attributed at completion).
    std::atomic<std::uint64_t> pf_nvme_read_bytes_ctr{0};
    struct ServePfWait {
        std::int16_t slot = -1;
        std::int32_t hslot = -1;
        std::size_t li    = 0;
        std::int32_t exp  = -1;
        std::uint32_t nb  = 0;
        std::int16_t scratch_bank = -1;
        std::int32_t scratch_slot = -1;
        std::byte* dst[2]{};
        std::uint64_t bytes[2]{};
    };
    struct PostPfHostAdmit {
        std::int16_t slot = -1;
        std::size_t li    = 0;
        std::int32_t exp  = -1;
    };
    std::vector<std::int16_t> serve_pf_pins;
    std::vector<ServePfWait> serve_pf_waits;
    std::vector<PostPfHostAdmit> post_pf_host_admits;
    std::uint64_t serve_la_nvme_hits = 0, serve_la_nvme_inflight_hits = 0;
    struct ServeD2DCopy {
        std::byte* dst = nullptr;
        const std::byte* src = nullptr;
        std::uint64_t bytes = 0;
    };
    std::vector<ServeD2DCopy> serve_d2d_copies;
    struct GpuPrefEntry {
        std::int32_t exp    = -1;
        std::uint32_t pslot = 0;
    };
    struct GpuPrefBank {
        std::int32_t target_li = -1;
        bool has_post = false;
        bool event_recorded = false;
        cudaEvent_t ready_ev = nullptr;
        std::vector<GpuPrefEntry> entries;
        std::vector<std::int16_t> pf_pins;
        std::vector<std::int32_t> host_pins;
    };
    GpuPrefBank gpu_pref[2];
    int serve_wait_la_bank = -1;
    std::uint32_t last_gpu_la_seq = 0;
    std::atomic<std::uint64_t> la_gpu_issued_ctr{0};
    std::atomic<std::uint64_t> la_gpu_copied_bytes_ctr{0}; // T6: H2D bytes of staged lookahead
    bool active_sweep_split_bank0 = false;
    std::uint32_t mini_bank_cap = 0;
    std::uint32_t active_sweep_cap = 0;
    struct ScratchEntry {
        std::size_t layer = 0;
        std::int32_t expert = -1;
    };
    std::vector<ScratchEntry> scratch_used;
    std::vector<Storage> sweep_dev_tables;
    std::vector<std::unique_ptr<PinnedHostBuffer>> sweep_host_tables;
    std::vector<cudaEvent_t> sweep_bank_ready;
    std::vector<bool> sweep_ready_recorded;
    cudaEvent_t sweep_compute_ev = nullptr;
    // NMR1 decode staging, one per copy stream: compressed bytes land in the arena, then
    // one kernel decodes the pending jobs into their raw targets. Descriptor uploads
    // alternate two pinned/device pairs, waited like the table uploads.
    struct RansStage {
        Storage arena, descriptors[2];
        std::unique_ptr<PinnedHostBuffer> host_jobs[2];
        cudaEvent_t uploaded[2]{};
        int next_upload = 0;
        std::uint64_t cursor = 0;
        std::uint32_t max_segments = 0;
        // Jobs whose stored bytes are already staged (pinned, tier hits) decode as soon
        // as they are launched; file-backed jobs wait for flush_reads to land theirs.
        std::vector<Mxfp4RansJob> pending, pending_file;
        std::uint32_t max_segments_file = 0;
        std::vector<StagedCopy> copies;
        std::vector<StagedCopy> tier_copies; // arena -> compressed tier retentions
        std::vector<std::uint64_t> tier_keys; // their directory keys, this flush
    };
    bool any_rans = false;
    bool any_pal2 = false;
    RansStage rans_call, rans_round, rans_ahead;
    // The decode error word lives in mapped pinned memory: kernels flag it over the bus
    // and the service reads it after its stream finish, so checking costs no extra sync
    // (a synchronous copy here would drain the whole device once a layer call).
    std::unique_ptr<PinnedHostBuffer> rans_error_host;
    std::uint32_t* rans_error_device = nullptr;
    // Host compressed arenas by pinned region, adopted over the blobs' load layout so an
    // idle exchange can move residency between a locked expert and a hot arena one.
    struct HostArena {
        CompressedArena arena{0};
        std::byte* base = nullptr;
        std::int64_t device_delta = 0;
        bool has_device_alias = false;
    };
    std::map<std::uintptr_t, HostArena> host_arenas;
    // The compressed device tier: a fixed-VA growable region whose mapped granules shrink
    // first under KV pressure. Entries are retained copies of staged NMR1 blobs, decoded
    // in place of a bus copy on later misses; the host or file always keeps the original.
    Storage rans_tier;
    CompressedArena tier_arena{0};
    struct TierEntry { std::uint64_t offset = 0, stored = 0, stamp = 0; bool unique = false; };
    std::map<std::uint64_t, TierEntry> tier_directory;
    std::uint64_t tier_clock = 0;
    std::atomic<std::uint32_t> tier_blobs{0}, tier_experts{0}, tier_unique{0};
    [[nodiscard]] static std::uint64_t tier_key_of(std::size_t layer, std::int32_t expert,
                                                   std::size_t blob) noexcept {
        return (std::uint64_t(layer) << 32) | (std::uint64_t(std::uint32_t(expert)) << 8) |
               std::uint64_t(blob);
    }
    std::vector<DirectRead> direct_reads;
    std::uint64_t round_window = 0;
    std::atomic<bool> stopping{false};
    std::atomic<std::uint32_t> finished{0}; // the last request whose service, post work included, ended
    std::thread service;
    // Guards failure, counters and allocation (read by stats()/memory() off the service thread).
    // Recursive: shrink_cache()/grow_cache() hold it across shrink()/grow(), whose land(),
    // evict() and fxs_cancel_bg() publish those same counters through set_fxs_bg_pending() and
    // set_lent_count(); with a plain mutex a shrink that cancels a background fill self-deadlocks.
    // Ported from schlambos/ninfer-nemochonk-3090 828f39b7d (alienware-4070). No condition
    // variable waits on this mutex: cpu_overlap_cv and fxs_rehyd_cv have their own.
    mutable std::recursive_mutex mutex;
    std::exception_ptr failure;
    std::atomic<std::uint64_t> bank_wait_ns{0};
    // T6: device graph-wait stamp counters (observational only; no scheduling reads them).
    std::atomic<std::uint64_t> bank_wait_graph_ns{0}, bank_wait_graph_samples{0},
        bank_wait_graph_lost{0};
    mutable std::mutex harvest_mu;
    std::uint32_t next_harvest_seq = 1; // next handshake sequence not yet harvested
    ExpertDeliveryStats counters;
    ExpertDeliveryMemory allocation;
    bool released = false;
    bool all_resident = false;

    // FXS full-duplex exclusive VRAM<->Host-RAM swap state (zero-lock 2-segment SLRU).
    static constexpr std::size_t kFxsReserve          = 10;
    static constexpr std::uint32_t kFxsWideMinPairs   = 1024; // >= ~103 tokens before reclaiming lent banks
    static constexpr std::uint64_t kFxsPal1SlotBytes  = 3276800ULL; // 3.125 MiB (PAL1 pair + single raw fallback)
    static constexpr std::uint8_t kFxsCpuPromoteMisses    = 1;   // nominate on 2nd CPU miss (K=1)
    static constexpr std::uint32_t kFxsCpuMissDecayPasses = 128; // halve counters every 128 decode passes
    static constexpr std::uint32_t kFxsRecentDecayPasses  = 4;   // decay recent hits every 4 passes
    static constexpr float kFxsRecentDecay                = 0.95f;
    static constexpr std::size_t kMaxFxsBgCandidates      = 64;
    static constexpr double kFxsEotSlackMultiplier        = 1.5;
    std::uint32_t fxs_decode_passes                       = 0;
    std::uint32_t fxs_recent_passes                       = 0;
    struct FxsBgCandidate {
        std::size_t layer   = 0;
        std::int32_t expert = -1;
        std::uint32_t pairs = 0;
        std::uint8_t misses = 0;
    };
    struct FxsBgQueued {
        std::size_t layer        = 0;
        std::int32_t expert      = -1;
        bool dst_is_lent         = false;
        std::int32_t dst_idx     = -1;
        std::uint64_t generation = 0;
        std::uint32_t nb         = 0;
        std::int32_t h_src[2]{-1, -1};
        std::uint64_t len[2]{};
        std::uint64_t pal[2]{};
        std::uint64_t off1       = 0;
        std::uint64_t total      = 0;
    };
    struct FxsBgInflight {
        FxsBgQueued item;
        cudaEvent_t landed = nullptr;
    };
    std::vector<FxsBgCandidate> fxs_bg_candidates;
    std::vector<FxsBgQueued> fxs_bg_queued;
    std::vector<FxsBgInflight> fxs_bg_inflight;
    cudaEvent_t rounds_idle_event = nullptr;
    bool rounds_submitted         = false;
    std::chrono::steady_clock::time_point eot_prepared_at{};
    bool eot_waiting_next         = false;
    double eot_gap_us             = 0.0;
    std::uint64_t eot_gap_samples = 0;
    std::vector<std::pair<std::size_t, std::int32_t>> fxs_evicted_ssd;
    FxsHostPool* fxs_host     = nullptr;
    std::size_t fxs_max_blobs = 0;
    cudaStream_t fxs_d2h      = nullptr;
    cudaEvent_t fxs_d2h_done  = nullptr;
    struct FxsNode {
        std::int32_t prev = -1, next = -1;
        std::uint8_t seg  = 0; // 0 = out, 1 = probationary, 2 = protected
    };
    std::vector<FxsNode> fxs_nodes; // [0..slots.size()) persistent, [slots.size()..) lent
    std::int32_t fxs_prob_head = -1, fxs_prob_tail = -1;
    std::int32_t fxs_prot_head = -1, fxs_prot_tail = -1;
    std::size_t fxs_prob_count = 0, fxs_prot_count = 0;
    std::vector<std::int32_t> fxs_free_lent;
    struct FxsPendingD2H {
        bool vram_is_lent        = false;
        std::int32_t vram_idx    = -1;
        std::size_t layer        = 0;
        std::int32_t expert      = -1;
        std::uint32_t blob_count = 0;
        std::int32_t host_slot[2]{-1, -1};
        std::uint64_t len[2]{};
        std::uint64_t pal[2]{};
        cudaEvent_t done         = nullptr;
    };
    struct FxsPendingHostRelease {
        std::size_t layer      = 0;
        std::int32_t expert    = -1;
        std::uint8_t blob_idx  = 0;
        std::int32_t host_slot = -1;
    };
    struct FxsD2HCopy {
        void* dst_host      = nullptr;
        const void* src_dev = nullptr;
        std::size_t bytes   = 0;
    };
    std::vector<FxsPendingD2H> fxs_d2h_pending;
    std::vector<FxsPendingHostRelease> fxs_host_release;
    std::vector<FxsD2HCopy> fxs_d2h_copies;
    // On-the-fly PAL1 encoding scratch for SSD->VRAM admissions under fxs_pal1_vram.
    std::unique_ptr<PinnedHostBuffer> fxs_stage;
    cudaEvent_t fxs_staged[2]{};
    std::uint64_t fxs_stage_half = 0;
    int fxs_stage_idx            = 0;
    std::vector<std::uint8_t> fxs_raw_buf[2];
    std::vector<std::uint8_t> fxs_wire_buf[2];

    // FXS overlapped background rehydration pipeline: reads SSD-displaced experts (evicted by
    // wide-span shrink_cache or lent-bank reclaim_bank) hottest-first on a dedicated FileReadPool
    // + PAL1 encoder into a pinned ring buffer, issues async H2D on `rounds` during narrow `post()`,
    // and publishes table entries non-blockingly via `cudaEventQuery` in `serve()`.
    static constexpr std::size_t kFxsRehydRing        = 16;
    static constexpr std::size_t kFxsRehydMaxInflight = 2;
    struct FxsRehydJob {
        std::size_t li = 0;
        std::int32_t e = -1;
        std::uint32_t nb = 0;
        std::uint64_t raw_bytes[2]{};
        std::vector<ExpertExtent> extents[2];
    };
    struct FxsRehydReady {
        std::uint64_t gen        = 0;
        std::size_t ring_idx     = 0;
        std::size_t li           = 0;
        std::int32_t e           = -1;
        std::uint32_t nb         = 0;
        bool packed_pal1         = false;
        std::uint64_t buf_off[2]{};
        std::uint64_t len[2]{};
        std::uint64_t pal[2]{};
        std::uint64_t total_copy = 0;
        std::uint64_t read_bytes = 0;
    };
    struct FxsRehydInflight {
        FxsRehydReady item;
        bool dst_is_lent     = false;
        std::int32_t dst_idx = -1;
        cudaEvent_t landed   = nullptr;
    };
    std::unique_ptr<FileReadPool> fxs_rehyd_files;
    std::unique_ptr<PinnedHostBuffer> fxs_rehyd_ring;
    std::uint64_t fxs_rehyd_stride = 0;
    std::vector<std::uint64_t> fxs_rehyd_max_raw;
    std::mutex fxs_rehyd_mu;
    std::condition_variable fxs_rehyd_cv;
    std::deque<FxsRehydJob> fxs_rehyd_jobs;
    std::deque<FxsRehydReady> fxs_rehyd_ready;
    std::vector<std::size_t> fxs_rehyd_free_ring;
    std::uint64_t fxs_rehyd_gen = 0;
    bool fxs_rehyd_working      = false;
    bool fxs_rehyd_stop         = false;
    std::exception_ptr fxs_rehyd_err;
    std::thread fxs_rehyd_thread;
    std::vector<FxsRehydInflight> fxs_rehyd_inflight;
    std::vector<std::size_t> fxs_call_rings;

    // Adopts the load layout of the pinned NMR1 blobs as one arena a pinned region, so
    // idle exchanges can allocate and free their runs exactly.
    void build_host_arenas() {
        struct Span { std::byte* at; std::uint64_t stored; };
        std::map<std::uintptr_t, std::vector<Span>> by_region;
        std::map<std::uintptr_t, const ExpertBlob*> sample;
        for (const auto& layer : layers) {
            for (const auto& expert : layer.source.experts) {
                for (const auto& blob : expert) {
                    if (!blob.stored_bytes || !blob.pinned) { continue; }
                    auto* at = const_cast<std::byte*>(
                        static_cast<const std::byte*>(blob.pinned));
                    by_region[blob.pinned_region].push_back({at, blob.stored_bytes});
                    sample[blob.pinned_region] = &blob;
                }
            }
        }
        for (auto& [region, spans] : by_region) {
            std::sort(spans.begin(), spans.end(),
                      [](const Span& a, const Span& b) { return a.at < b.at; });
            std::byte* base = spans.front().at;
            std::uint64_t end = 0;
            for (const auto& span : spans) {
                end = std::max(end, std::uint64_t(span.at - base) +
                                        CompressedArena::round(span.stored));
            }
            HostArena host{CompressedArena(end), base, 0, false};
            if (const auto* blob = sample[region]; blob->pinned_device) {
                host.has_device_alias = true;
                host.device_delta = static_cast<const std::byte*>(blob->pinned_device) -
                                    static_cast<const std::byte*>(blob->pinned);
            }
            for (const auto& span : spans) {
                host.arena.reserve(std::uint64_t(span.at - base), span.stored);
            }
            host_arenas.emplace(region, std::move(host));
        }
    }

    [[nodiscard]] bool can_preload_all() const noexcept {
        if (options.elastic || released || pools.empty()) { return false; }
        for (const auto& pool : pools) {
            if (pool.count < pool.capacity) { return false; }
        }
        return true;
    }
    // The call being served and its post work: layer, bank, whether wide, whether it came with
    // the CPU's operands, and its routed experts.
    // Between a call's ready signal and the next request the GPU may read any layer's table (the
    // next split, then that call's cached pairs), so post work writes only free slots. Cached
    // experts are replaced only while a request is served, never one it routes.
    std::int64_t previous_layer = -1;
    std::uint32_t call_sequence = 0; // the handshake sequence of the call being served (T6)
    bool previous_wide          = false;
    // A prompt's routes joined the tier (top_k): the next narrow call settles the cache.
    bool settle_pending         = false;
    std::atomic<bool> prompting{false};
    std::atomic<std::uint64_t> prompt_owner_{0};
    std::size_t swaps_done = 0;
    std::size_t call_layer      = 0;
    int call_bank               = 0;
    bool call_wide              = false;
    bool call_cpu_operands      = false;
    // What this call is, as serve() classified it; post() reads the same value, so a wide decode or
    // verification call can never be taken for a prompt observation there.
    CallPhase call_phase        = CallPhase::Decode;
    // Transport/admission prompt state: Isolate uses the semantic call phase, Legacy retains M4's
    // global bracket behavior for unrelated families.
    bool call_prompt_transport  = false;
    std::atomic<bool> last_sweep_speculative{false};
    std::atomic<bool> last_sweep_decode{false};
    std::vector<unsigned char> call_routed, call_cpu;
    std::vector<std::uint32_t> call_count;
    std::vector<Piece> pieces;
    std::vector<std::pair<std::byte*, std::uint64_t>> zeroes;
    // Per-call scratch of the service thread (serve() and the helpers it calls run only there),
    // kept across calls so serving a decode call allocates nothing on its critical path.
    // Ported from AW1 bf51e7bde, with this tree's rans/pal2 and FXS pick lists beside AW1's.
    std::vector<std::pair<std::uint32_t, std::int32_t>> share_order;
    std::vector<int> share_pairs;
    std::vector<std::int32_t> share_out, serve_to_bank, serve_lent_taken, serve_fxs_picked;
    std::vector<std::vector<const std::byte*>> cpu_blobs;
    std::vector<std::vector<std::uint32_t>> cpu_rans, cpu_pal2;
    std::vector<FileRead> cpu_reads;

    void replay_context(const char* context, std::uint32_t call_id, std::uint32_t layer,
                        std::uint64_t aux) noexcept {
        replay_context_ = context;
        replay_call_id_ = call_id;
        if (replay_) { replay_->set_context(call_id, layer, aux); }
    }

    void replay_capacity(const char* op, std::uint32_t call_id, std::uint32_t layer,
                         std::uint64_t aux) noexcept {
        if (!replay_) { return; }
        replay_context(op, call_id, layer, aux);
        for (std::size_t pi = 0; pi < pools.size(); ++pi) {
            const auto& pool = pools[pi];
            replay_->event(replay_capture::kCapacity, call_id, layer, aux,
                           {replay_capture::Field::S("op", op),
                            replay_capture::Field::U("pool", pi),
                            replay_capture::Field::I("first", pool.first),
                            replay_capture::Field::U("count", pool.count),
                            replay_capture::Field::U("capacity", pool.capacity),
                            replay_capture::Field::U("layers", pool.layers),
                            replay_capture::Field::U("slot_bytes", pool.slot_bytes),
                            replay_capture::Field::U("free_count", pool.free.size()),
                            replay_capture::Field::B("free", pool.free.data(),
                                                     pool.free.size() * sizeof(pool.free.front())),
                            replay_capture::Field::U("cache_bytes", allocation.cache_bytes),
                            replay_capture::Field::U("cache_backing_bytes", cache.backing_bytes()),
                            replay_capture::Field::U("cache_slots", allocation.cache_slots),
                            replay_capture::Field::U("lent_slots", allocation.lent_slots),
                            replay_capture::Field::U("mini_bank_cap", mini_bank_cap),
                            replay_capture::Field::U("active_sweep_cap", active_sweep_cap),
                            replay_capture::Field::Bool("active_split_bank0", active_sweep_split_bank0),
                            replay_capture::Field::U("beside_banks", beside_banks)});
        }
    }

    void replay_vram(const char* op, std::size_t li, std::int32_t e, std::int32_t s,
                     bool pending) noexcept {
        if (!replay_ || li >= layers.size() || s < 0 || static_cast<std::size_t>(s) >= slots.size()) {
            return;
        }
        const auto& slot = slots[std::size_t(s)];
        const auto& pool = pools[slot.pool];
        replay_->event(replay_capture::kVramEvent, replay_call_id_, static_cast<std::uint32_t>(li),
                       replay_->context_aux(),
                       {replay_capture::Field::S("op", op),
                        replay_capture::Field::S("context", replay_context_),
                        replay_capture::Field::U("pool", slot.pool),
                        replay_capture::Field::I("slot", s),
                        replay_capture::Field::I("expert", e),
                        replay_capture::Field::Bool("pending", pending),
                        replay_capture::Field::U("layer_cached", layers[li].cached),
                        replay_capture::Field::U("free_count", pool.free.size()),
                        replay_capture::Field::U("tier_state",
                                                 static_cast<std::uint8_t>(tier->state(li, e))),
                        replay_capture::Field::F("tier_count", tier->count(li, e)),
                        replay_capture::Field::F("tier_priority", tier->priority(li, e))});
    }

    void replay_call_end(const ExpertDeliveryStats& delta) noexcept {
        if (!replay_) { return; }
        replay_->event(replay_capture::kCallEnd, replay_route_call_id_,
                       static_cast<std::uint32_t>(call_layer), replay_->context_aux(),
                       {replay_capture::Field::U("sequence", call_sequence),
                        replay_capture::Field::U("requests", delta.requests),
                        replay_capture::Field::U("routes", delta.routes),
                        replay_capture::Field::U("hits", delta.hits),
                        replay_capture::Field::U("misses", delta.misses),
                        replay_capture::Field::U("ram", delta.ram_miss_count),
                        replay_capture::Field::U("file", delta.file_miss_count),
                        replay_capture::Field::U("la_gpu", delta.la_gpu_hits),
                        replay_capture::Field::U("la_nvme", delta.la_nvme_hits +
                                                     delta.la_nvme_inflight_hits),
                        replay_capture::Field::U("copied_bytes", delta.copied_bytes),
                        replay_capture::Field::U("read_bytes", delta.read_bytes),
                        replay_capture::Field::U("admissions", delta.admissions),
                        replay_capture::Field::U("evictions", delta.evictions),
                        replay_capture::Field::F("service_seconds", delta.service_seconds)});
        replay_capacity("call_end", replay_route_call_id_,
                        static_cast<std::uint32_t>(call_layer), replay_->context_aux());
    }

    void replay_prime_snapshot() noexcept {
        if (!replay_) { return; }
        replay_context("prime", 0, 0, 0);
        replay_capacity("prime", 0, 0, 0);
        for (std::size_t pi = 0; pi < pools.size(); ++pi) {
            const auto& pool = pools[pi];
            for (std::int32_t s = pool.first; s < pool.first + std::int32_t(pool.count); ++s) {
                const auto& slot = slots[std::size_t(s)];
                if (slot.layer < 0) { continue; }
                replay_->event(replay_capture::kPrime, 0,
                               static_cast<std::uint32_t>(slot.layer), s,
                               {replay_capture::Field::U("pool", pi),
                                replay_capture::Field::I("slot", s),
                                replay_capture::Field::I("expert", slot.expert),
                                replay_capture::Field::Bool("pending", slot.pending),
                                replay_capture::Field::U("tier_state",
                                    static_cast<std::uint8_t>(tier->state(
                                        std::size_t(slot.layer), slot.expert)))});
            }
        }
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const std::size_t n = layers[li].source.experts.size();
            std::vector<std::uint8_t> states(n);
            std::vector<float> counts(n), host_scores(n);
            for (std::size_t e = 0; e < n; ++e) {
                states[e] = static_cast<std::uint8_t>(tier->state(li, std::int32_t(e)));
                counts[e] = tier->count(li, std::int32_t(e));
                host_scores[e] = host_cache ? host_cache->route_score(li, std::int32_t(e)) : 0.0F;
            }
            replay_->event(replay_capture::kTierSnapshot, 0, static_cast<std::uint32_t>(li), 0,
                           {replay_capture::Field::U("pool", layers[li].pool),
                            replay_capture::Field::U("cached", layers[li].cached),
                            replay_capture::Field::B("states", states.data(), states.size()),
                            replay_capture::Field::B("counts", counts.data(),
                                                     counts.size() * sizeof(counts.front())),
                            replay_capture::Field::B("host_scores", host_scores.data(),
                                                     host_scores.size() * sizeof(host_scores.front()))});
        }
        if (host_cache) { host_cache->replay_snapshot(); }
    }

    void replay_ring(const char* consumer, std::uint32_t seq,
                     const ExpertLookaheadSlot& slot, std::int32_t cur_li) noexcept {
        if (!replay_) { return; }
        const std::uint32_t count = std::min<std::uint32_t>(slot.count, kExpertLookaheadMaxIds);
        replay_->event(replay_capture::kRing, replay_route_call_id_, slot.target_li, seq,
                       {replay_capture::Field::S("consumer", consumer),
                        replay_capture::Field::U("seq", seq),
                        replay_capture::Field::U("slot_seq", slot.seq),
                        replay_capture::Field::U("latest_seq", la_ring_host ? la_ring_host->latest_seq : 0),
                        replay_capture::Field::U("target_li", slot.target_li),
                        replay_capture::Field::U("tokens", slot.tokens),
                        replay_capture::Field::U("top_k", slot.top_k),
                        replay_capture::Field::U("count", count),
                        replay_capture::Field::U("kind", slot.kind),
                        replay_capture::Field::Bool("has_scores", slot.has_scores != 0),
                        replay_capture::Field::I("cur_li", cur_li),
                        replay_capture::Field::B("ids", slot.ids, count * sizeof(slot.ids[0])),
                        replay_capture::Field::B("scores", slot.score_fp16,
                                                 count * sizeof(slot.score_fp16[0]))});
    }

    Impl(const RankContext& r, std::vector<std::filesystem::path> paths,
         std::vector<ExpertDeliveryLayer> specs, ExpertDeliveryOptions o)
        : rank(r), options(std::move(o)) {
        // T6: a trace the engine offered because its executor does not pass one.
        if (!options.trace) { options.trace = RouteTrace::take_offered(); }
        DeviceBinding bind(rank.device);
        if (specs.empty() || options.pair_capacity == 0) {
            throw std::invalid_argument("expert delivery: layers and pair capacity are required");
        }
        if (options.banks < 1 || options.banks > 2) {
            throw std::invalid_argument("expert delivery: one or two layer banks");
        }
        if (options.fxs) {
            if (!options.fxs_host) {
                throw std::invalid_argument("expert delivery: FXS requires an fxs_host pool");
            }
            fxs_host = options.fxs_host;
            if (options.fxs_pal1_vram) { any_pal2 = true; }
        }
        bool disk = false;
        std::vector<std::uint64_t> largest, largest_tail;
        // Per layer and blob: the room a slot needs (its largest blob and tail, aligned).
        std::vector<std::vector<std::uint64_t>> rooms;
        for (const auto& layer : specs) {
            expert_count += layer.experts.size();
            if (layer.experts.empty() || layer.aliases.empty()) {
                throw std::invalid_argument("expert delivery: empty expert or alias table");
            }
            if (layer.experts.size() > 8192) {
                throw std::invalid_argument("expert delivery: at most 8192 experts per layer");
            }
            max_experts = std::max(max_experts, std::uint32_t(layer.experts.size()));
            const std::size_t blobs = layer.experts.front().size();
            std::vector<std::uint64_t> layer_largest(blobs, 0), layer_tail(blobs, 0);
            for (const auto& expert : layer.experts) {
                if (expert.empty() || expert.size() != blobs) {
                    throw std::invalid_argument("expert delivery: every expert of a layer needs its blobs");
                }
                largest.resize(std::max(largest.size(), expert.size()), 0);
                largest_tail.resize(largest.size(), 0);
                for (std::size_t b = 0; b < expert.size(); ++b) {
                    const auto& blob = expert[b];
                    if (!blob.bytes || (blob.pinned != nullptr) == !blob.extents.empty()) {
                        throw std::invalid_argument("expert delivery: choose pinned bytes or extents");
                    }
                    if (blob.stored_bytes && blob.pal2_bytes) {
                        throw std::invalid_argument("expert delivery: blob cannot be both rANS and PAL2");
                    }
                    if (blob.stored_bytes && (blob.stored_bytes >= blob.bytes ||
                                              !(blob.rans_version == 2
                                                    ? mxfp4_rans_v2_codable(blob.bytes)
                                                    : mxfp4_rans_codable(blob.bytes)))) {
                        throw std::invalid_argument("expert delivery: bad rANS stored size");
                    }
                    if (blob.pal2_bytes && (blob.pal2_bytes >= blob.bytes ||
                                            !mxfp4_pal2_codable(blob.bytes))) {
                        throw std::invalid_argument("expert delivery: bad PAL2 stored size");
                    }
                    any_rans |= blob.stored_bytes != 0;
                    any_pal2 |= blob.pal2_bytes != 0;
                    const std::uint64_t stored =
                        blob.stored_bytes ? blob.stored_bytes
                                          : (blob.pal2_bytes ? blob.pal2_bytes : blob.bytes);
                    std::uint64_t extent_bytes = 0;
                    for (const auto& extent : blob.extents) {
                        if (extent.file >= paths.size() || !extent.bytes ||
                            extent.bytes > stored - std::min(stored, extent_bytes)) {
                            throw std::invalid_argument("expert delivery: invalid file extent");
                        }
                        extent_bytes += extent.bytes;
                    }
                    if (!blob.pinned && extent_bytes != stored) {
                        throw std::invalid_argument("expert delivery: extents do not cover blob");
                    }
                    if (blob.zero_tail > std::numeric_limits<std::uint64_t>::max() - blob.bytes) {
                        throw std::invalid_argument("expert delivery: blob tail overflow");
                    }
                    largest[b]      = std::max(largest[b], blob.bytes);
                    largest_tail[b] = std::max(largest_tail[b], blob.zero_tail);
                    layer_largest[b] = std::max(layer_largest[b], blob.bytes);
                    layer_tail[b]    = std::max(layer_tail[b], blob.zero_tail);
                    disk |= !blob.extents.empty();
                }
                for (const auto& alias : layer.aliases) {
                    if (alias.blob >= expert.size() || alias.offset >= expert[alias.blob].bytes) {
                        throw std::invalid_argument("expert delivery: alias outside blob");
                    }
                }
            }
            auto& room = rooms.emplace_back(blobs);
            for (std::size_t b = 0; b < blobs; ++b) {
                room[b] = aligned(checked_add(layer_largest[b], layer_tail[b]));
            }
        }
        for (std::size_t b = 0; b < largest.size(); ++b) {
            slot_offset.push_back(slot_bytes);
            slot_size.push_back(aligned(checked_add(largest[b], largest_tail[b])));
            slot_bytes = checked_add(slot_bytes, slot_size.back());
        }
        fxs_max_blobs = largest.size();
        if (options.fxs && options.fxs_pal1_vram && largest.size() == 2 &&
            slot_bytes > kFxsPal1SlotBytes) {
            slot_bytes = kFxsPal1SlotBytes;
        }
        tail = largest_tail;
        bank_size.assign(largest.size(), 0);
        if (options.cpu.products != nullptr &&
            (options.cpu.product_bytes == 0 || !(options.cpu.share >= 0 && options.cpu.share <= 1))) {
            throw std::invalid_argument("expert delivery: a CPU share needs its products and a share in [0, 1]");
        }
        // The largest expert's bytes, and its file reads' direct covers.
        std::uint64_t largest_expert = 0, largest_cover = 0;
        for (std::size_t index = 0; index < specs.size(); ++index) {
            auto& spec = specs[index];
            Layer layer;
            for (const auto& expert : spec.experts) {
                std::uint64_t bytes = 0, cover = 0;
                for (const auto& blob : expert) {
                    bytes += blob.bytes;
                    for (const auto& extent : blob.extents) {
                        cover += direct_cover(extent.offset, extent.bytes);
                    }
                }
                largest_expert = std::max(largest_expert, bytes);
                largest_cover  = std::max(largest_cover, cover);
            }
            layer.total.assign(spec.experts.size(), 0);
            layer.cpu = options.cpu.products != nullptr && options.cpu.products->supports(index);
            layer.pool = std::uint32_t(
                std::find_if(pools.begin(), pools.end(),
                             [&](const Pool& pool) { return pool.size == rooms[index]; }) -
                pools.begin());
            if (layer.pool == pools.size()) {
                auto& pool = pools.emplace_back();
                pool.size  = rooms[index];
                for (const auto size : pool.size) {
                    pool.offset.push_back(pool.slot_bytes);
                    pool.slot_bytes = checked_add(pool.slot_bytes, size);
                }
                if (options.fxs && options.fxs_pal1_vram && pool.size.size() == 2 &&
                    pool.slot_bytes > kFxsPal1SlotBytes) {
                    pool.slot_bytes = kFxsPal1SlotBytes;
                }
            }
            pools[layer.pool].capacity += std::uint32_t(spec.experts.size());
            ++pools[layer.pool].layers;
            const auto count = spec.experts.size();
            const auto blobs = spec.experts.front().size();
            for (std::size_t b = 0; b < blobs; ++b) {
                const auto first = spec.experts.front()[b].bytes;
                const bool equal = std::all_of(spec.experts.begin(), spec.experts.end(),
                    [&](const auto& expert) { return expert[b].bytes == first; });
                // Kernels read these planes as the resident bank: every expert at its index.
                const bool resident = equal && first % 4 == 0;
                layer.stride.push_back(resident ? first : aligned(largest[b]));
                bank_size[b] = std::max(bank_size[b],
                                        checked_add(checked_mul(count, layer.stride.back()), tail[b]));
            }
            layer.slot_of.assign(count, -1);
            layer.prompt_hits.assign(count, 0);
            if (options.tier.cost_aware) {
                layer.recent.resize(count);
                layer.previous.resize(count);
            }
            layer.lent_of.assign(count, -1);
            layer.bank_of.assign(count, -1);
            layer.host_slot_of.assign(count * blobs, -1);
            if (options.fxs) {
                layer.fxs_cpu_misses.assign(count, 0);
                layer.fxs_recent_hits.assign(count, 0.0f);
            }
            layer.table_bytes = count * spec.aliases.size() * sizeof(void*);
            layer.pal2_words  = any_pal2 ? (count + 31) / 32 : 0;
            const auto bytes  = layer.table_bytes +
                               (any_pal2 ? blobs * layer.pal2_words * sizeof(std::uint32_t) : 0);
            layer.mirror = std::make_unique<PinnedHostBuffer>(bytes);
            std::memset(layer.mirror->data(), 0, bytes);
            for (int u = 0; u < 2; ++u) {
                layer.upload[u] = std::make_unique<PinnedHostBuffer>(bytes);
                CUDA_CHECK(cudaEventCreateWithFlags(&layer.uploaded[u], cudaEventDisableTiming));
                allocation.pinned_bytes += bytes;
            }
            layer.source = std::move(spec);
            allocation.pinned_bytes += bytes;
            layers.push_back(std::move(layer));
        }
        for (std::size_t li = 0; li + 1 < layers.size(); ++li) {
            layers[li].successor = std::int64_t(li) + 1;
        }
        if (fxs_host) {
            for (std::size_t i = 0; i < fxs_host->slots.size(); ++i) {
                const auto& hs = fxs_host->slots[i];
                if (hs.layer >= 0 && std::size_t(hs.layer) < layers.size() && hs.expert >= 0 &&
                    hs.blob >= 0) {
                    auto& layer = layers[std::size_t(hs.layer)];
                    const std::size_t nb = layer.source.experts.front().size();
                    if (std::size_t(hs.expert) < layer.source.experts.size() &&
                        std::size_t(hs.blob) < nb) {
                        layer.host_slot_of[std::size_t(hs.expert) * nb + std::size_t(hs.blob)] =
                            std::int32_t(i);
                    }
                }
            }
        }
        if (options.bank_slots > 0 && options.bank_slots < max_experts) {
            mini_bank_cap = options.bank_slots;
            gpu_pref_base = mini_bank_cap / 2U;
            gpu_pref_per_bank = 16U;
#if defined(__linux__)
            if (options.decode_scratch_bank && !options.fxs && options.top_k == 16 &&
                options.bank_slots >= 32) {
                auto parse_u_early = [](const char* k, std::uint32_t def, std::uint32_t lo,
                                        std::uint32_t hi) {
                    const char* e = std::getenv(k);
                    if (!e || !e[0]) { return def; }
                    const long v = std::strtol(e, nullptr, 10);
                    return (v >= long(lo) && v <= long(hi)) ? std::uint32_t(v) : def;
                };
                const char* la_e = std::getenv("NINFER_HY4_LOOKAHEAD");
                const bool la_on = !(la_e && la_e[0] == '0');
                const std::uint32_t gk = parse_u_early("NINFER_LA_GPU_K", 10U, 0U, 16U);
                const std::uint32_t gcap = parse_u_early("NINFER_LA_GPU_CAP", 8U, 0U, 16U);
                const std::uint32_t per_b = (!la_on || gk == 0U)
                    ? 0U
                    : (gcap > 0U ? std::min<std::uint32_t>(16U, std::min(gk, gcap))
                                 : std::min<std::uint32_t>(16U, std::min<std::uint32_t>(gk + 1U, 16U)));
                // Size banks[0] to decode_scratch_slots (default 48 for Q<=16 verify) + 2*per_b
                // (default 2*8=16 GPU lookahead slots -> 48+16=64 slots, 0 extra VRAM vs baseline!).
                const std::uint32_t want_scratch =
                    parse_u_early("NINFER_DECODE_SCRATCH_SLOTS", 48U, 16U, options.bank_slots);
                const std::uint32_t total_b0 =
                    std::min<std::uint32_t>(options.bank_slots, want_scratch + 2U * per_b);
                if (total_b0 >= 2U * per_b + 16U) {
                    mini_bank_cap = total_b0;
                    gpu_pref_per_bank = per_b;
                    gpu_pref_base = total_b0 - 2U * per_b;
                }
            }
#endif
            active_sweep_cap = mini_bank_cap;
            bank_bytes = checked_mul(mini_bank_cap, slot_bytes);
            for (const auto size : bank_size) {
                (void)size;
                bank_offset.push_back(0);
            }
        } else {
            for (const auto size : bank_size) {
                bank_offset.push_back(bank_bytes);
                bank_bytes = checked_add(bank_bytes, aligned(size));
            }
        }
        cached_ids = Storage(std::size_t(options.pair_capacity) * 4, rank.device, options.suspendable);
        missing_ids = Storage(std::size_t(options.pair_capacity) * 4, rank.device, options.suspendable);
        lists =
            Storage((2 * std::size_t(1 + max_experts) + 1) * 4, rank.device, options.suspendable);
        lists.fill();
        cached_experts  = static_cast<std::int32_t*>(lists.p);
        missing_experts = cached_experts + 1 + max_experts;
        handshake.emplace(rank,
                          reinterpret_cast<std::uint32_t*>(missing_experts + 1 + max_experts),
                          "expert delivery");
        // Mapped: the split writes it.
        needed_host = std::make_unique<PinnedHostBuffer>(std::size_t(max_experts) * 4);
        std::memset(needed_host->data(), 0, needed_host->size());
        CUDA_CHECK(cudaHostGetDevicePointer(&needed_mapped, needed_host->data(), 0));
        allocation.metadata_bytes =
            cached_ids.backing_bytes() + missing_ids.backing_bytes() + lists.backing_bytes();
        allocation.pinned_bytes += needed_host->size() + handshake->pinned_bytes();
        for (auto& layer : layers) {
            const auto bytes = layer.mirror->size();
            layer.tables = Storage(bytes, rank.device, options.suspendable);
            layer.tables.fill();
            allocation.metadata_bytes += layer.tables.backing_bytes();
        }
        if (disk) {
            half_bytes = (aligned(std::max<std::uint64_t>(options.staging_bytes / 2, 4096)) + 4095ULL) & ~4095ULL;
            const auto mirror = expert_mirror_files(paths, options.disk.mirror);
            artifact_files    = mirror.empty() ? 0 : paths.size();
            mirror_is_full    = expert_mirror_is_full(paths, mirror);
            if (const char* sn = std::getenv("NINFER_FULL_MIRROR_SPLIT_MAX_N"); sn && sn[0]) {
                const long v = std::strtol(sn, nullptr, 10);
                if (v >= 0 && v <= 64) { full_mirror_split_max_n = std::uint32_t(v); }
            }
            if (const char* ta = std::getenv("NINFER_FULL_MIRROR_TAIL_AWARE"); ta && ta[0]) {
                tail_latency_aware_mirror = ta[0] == '1';
            }
            if (const char* pr = std::getenv("NINFER_EXPERT_PACK_RECORDS"); pr && pr[0]) {
                group_physical_records = pr[0] == '1';
            }
            if (artifact_files != 0) {
                std::fprintf(stderr, "expert delivery: dual-NVMe mirror mode=%s (%s, split_max_n=%u, tail_aware=%d, pack_records=%d)\n",
                             mirror_is_full ? "full-hybrid" : "sparse-striped-62.5/37.5",
                             options.disk.mirror.string().c_str(), full_mirror_split_max_n,
                             tail_latency_aware_mirror ? 1 : 0, group_physical_records ? 1 : 0);
            }
            std::vector<std::filesystem::path> all = paths;
            all.insert(all.end(), mirror.begin(), mirror.end());
            files = std::make_unique<FileReadPool>(all, artifact_files);
            if (options.fxs) { fxs_rehyd_files = std::make_unique<FileReadPool>(all); }
            // Direct reads fill halves of whole blocks and a round area that holds the largest
            // expert's covers; host staging is then unused.
            const std::uint64_t direct_half =
                checked_add(half_bytes, kDirectBlock - 1) / kDirectBlock * kDirectBlock;
            round_window = checked_add(std::max(kRoundFileBytes, largest_cover), kDirectBlock - 1) /
                           kDirectBlock * kDirectBlock;
            // NMR1 blobs decode from staging, never from the direct window.
            if (!any_rans) {
                direct =
                    open_direct_window(options.disk, rank.device, all,
                                       checked_add(2 * direct_half, round_window),
                                       "expert delivery");
            }
            if (!direct && !options.fxs && !any_rans && !any_pal2) {
                if (const char* env = std::getenv("NINFER_HOST_TIER_MIB"); env && env[0]) {
                    char* end = nullptr;
                    const unsigned long long mib = std::strtoull(env, &end, 10);
                    if (end != env && mib > 0) {
                        std::vector<std::vector<std::uint64_t>> layer_blobs(layers.size());
                        for (std::size_t li = 0; li < layers.size(); ++li) {
                            std::vector<std::uint64_t> lb(largest.size(), 0);
                            for (const auto& ex : layers[li].source.experts) {
                                for (std::size_t b = 0; b < ex.size() && b < lb.size(); ++b) {
                                    lb[b] = std::max(lb[b], ex[b].bytes);
                                }
                            }
                            layer_blobs[li] = std::move(lb);
                        }
                        host_cache = std::make_unique<HostExpertCache>(
                            std::uint64_t(mib) << 20, max_experts, layer_blobs);
                        allocation.pinned_bytes += host_cache->pinned_bytes();
                        const auto hst = host_cache->stats();
                        std::fprintf(stderr,
                                     "expert delivery: dynamic HostTier %.1f MiB (%zu %s slots, "
                                     "%zu size classes, thp=%d, 4KiB zero-copy O_DIRECT)\n",
                                     double(host_cache->pinned_bytes()) / 1048576.0,
                                     host_cache->capacity(), hst.policy_name,
                                     host_cache->pool_count(), int(hst.using_thp));
                    }
                }
            }
            if (const char* env = std::getenv("NINFER_CPU_RAM_ONLY"); env && env[0]) {
                cpu_ram_only = (env[0] == '1');
            } else {
                cpu_ram_only = (host_cache != nullptr);
            }
            if (const char* env = std::getenv("NINFER_NO_CPU_OVERLAP"); env && env[0] && env[0] != '0') {
                cpu_overlap_en = false;
            }
            if (const char* env = std::getenv("NINFER_ROUNDS_RAM_ONLY"); env && env[0]) {
                rounds_ram_only = (env[0] != '0');
            } else {
                rounds_ram_only = (host_cache != nullptr);
            }
            if (const char* env = std::getenv("NINFER_HOST_EXCLUSIVE"); env && env[0]) {
                host_exclusive = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_HOST_DEMOTE"); env && env[0]) {
                host_demote = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_HOST_PREFILL_BYPASS"); env && env[0]) {
                host_prefill_bypass = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_DEMOTE_LOW_PRIO"); env && env[0]) {
                demote_low_prio = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_DEMOTE_DEFER"); env && env[0]) {
                demote_defer = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_DEMOTE_RESERVE"); env && env[0]) {
                const long v = std::strtol(env, nullptr, 10);
                if (v >= 0 && v <= 512) {
                    demote_reserve_env = std::size_t(v);
                    demote_reserve_env_set = true;
                }
            }
            if (const char* env = std::getenv("NINFER_HOST_PREFILL_MIN_HITS"); env && env[0]) {
                const long v = std::strtol(env, nullptr, 10);
                if (v >= 0 && v <= 65536) { host_prefill_min_hits = std::uint32_t(v); }
            }
            if (host_cache) {
                const char* c2 = std::getenv("NINFER_HOST_PROMOTE_CNT2");
                if (c2 && c2[0]) {
                    host_promote_cnt2 = (c2[0] != '0');
                } else {
                    host_promote_cnt2 = (host_cache->pinned_bytes() >= (std::uint64_t(1) << 30));
                }
            }
            if (const char* env = std::getenv("NINFER_PIN_THREADS"); env && env[0]) {
                pin_threads = (env[0] != '0');
            }
            if (const char* env = std::getenv("NINFER_PIN_CORES"); env && env[0]) {
                int c0 = pin_cpu_service, c1 = pin_cpu_pf;
                if (std::sscanf(env, "%d,%d", &c0, &c1) == 2 && c0 >= 0 && c1 >= 0) {
                    pin_cpu_service = c0;
                    pin_cpu_pf = c1;
                }
            }
            if (pin_threads) {
                const unsigned ncpu = std::thread::hardware_concurrency();
                if (ncpu > 0 && (unsigned(pin_cpu_service) >= ncpu || unsigned(pin_cpu_pf) >= ncpu)) {
                    pin_threads = false;
                } else {
                    std::fprintf(stderr, "expert delivery: pinning service->cpu%d pf->cpu%d\n",
                                 pin_cpu_service, pin_cpu_pf);
                }
            }
            if (host_prefill_bypass) {
                std::fprintf(stderr, "expert delivery: HostTier prefill bypass enabled\n");
            }
            wide_min_pairs = options.fxs ? kFxsWideMinPairs : (host_cache != nullptr ? 1024u : 0u);
            if (const char* env = std::getenv("NINFER_WIDE_MIN_PAIRS"); env && env[0]) {
                const long v = std::strtol(env, nullptr, 10);
                if (v >= 0 && v <= 65536) { wide_min_pairs = std::uint32_t(v); }
            }
            if (const char* env = std::getenv("NINFER_CPU_MAX_EXPERTS"); env && env[0]) {
                const long v = std::strtol(env, nullptr, 10);
                if (v >= 0 && v <= 512) { cpu_max_experts = std::size_t(v); }
            }
#if defined(__linux__)
            if (!direct && (options.disk.cold_direct || host_cache != nullptr)) {
                std::size_t qd = artifact_files != 0 ? 128 : 64;
                if (const char* env = std::getenv("NINFER_DIRECT_QD"); env && env[0]) {
                    const long v = std::strtol(env, nullptr, 10);
                    if (v >= 1 && v <= 512) { qd = std::size_t(v); }
                }
                direct_qd = qd;
                cold_queue = FileReadQueue::open(all, true, qd);
                pf_all_files = all;
                cold_direct_all = (cold_queue != nullptr);
                if (!cold_queue)
                    std::fprintf(stderr, "cold experts: direct queue unavailable, using pread\n");
            }
#endif
            if (direct) {
                half_bytes = direct_half;
                allocation.metadata_bytes += direct->bytes();
            } else {
                // Keep 128 MiB staging default (64 MiB half_bytes) so prefill_bypass short
                // prompts batch ~15 experts per flush_reads() without QD=0 pipeline drains;
                // tunable down via NINFER_STAGING_MIB (8..256).
                if (host_cache) {
                    std::uint64_t cap_mib = 128ULL;
                    if (const char* sm = std::getenv("NINFER_STAGING_MIB"); sm && sm[0]) {
                        const long v = std::strtol(sm, nullptr, 10);
                        if (v >= 8 && v <= 256) { cap_mib = std::uint64_t(v); }
                    }
                    const std::uint64_t cap_half =
                        ((cap_mib << 19) + 4095ULL) & ~4095ULL;
                    half_bytes = std::min(half_bytes, std::max<std::uint64_t>(cap_half, largest_expert));
                }
                staging = std::make_unique<PinnedHostBuffer>(2 * half_bytes);
                allocation.pinned_bytes += staging->size();
            }
#if defined(__linux__)
            if (const char* fb = std::getenv("NINFER_IO_FIXED_BUFS"); fb && fb[0] == '1' && fb[1] == '\0') {
                io_fixed_bufs = true;
            }
            if (cold_queue) {
                bool ok_reg = false;
                std::size_t reg_n = 0;
                if (io_fixed_bufs) {
                    std::vector<std::pair<void*, std::size_t>> io_regs;
                    if (host_cache) { io_regs = host_cache->registered_regions(); }
                    if (staging && staging->data() && staging->size() > 0) {
                        io_regs.emplace_back(staging->data(), staging->size());
                    }
                    reg_n = io_regs.size();
                    if (!io_regs.empty()) { ok_reg = cold_queue->register_buffers(io_regs); }
                }
                std::fprintf(stderr,
                             "expert delivery: cold_queue io_uring fixed_bufs=%d (%zu regions) sqpoll=%d\n",
                             int(ok_reg), reg_n, int(cold_queue->using_sqpoll()));
            }
#endif
        }
        // T4 transport setup: keep the M4 producer path unchanged unless the opt-in flags ask
        // for projection split readiness; accounting/planner are available on all disk paths.
        xport_layouts.resize(layers.size());
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const std::size_t blobs = layers[li].source.experts.empty()
                                          ? 0
                                          : layers[li].source.experts.front().size();
            xport_layouts[li] = transport::infer_projection_layout(
                layers[li].source.aliases, blobs);
        }
        xport_table_generation.assign(layers.size(), 0);
        xport_range_generation.assign(layers.size(), 0);
        if (const char* e = std::getenv("NINFER_T4_TRANSPORT"); e && e[0] == '0') {
            xport_enabled = false;
        }
        if (const char* e = std::getenv("NINFER_T4_GATE_UP_LEAD"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 0 && v <= 65535) { xport_gate_up_lead = std::uint32_t(v); }
        }
        bool layouts_split = !layers.empty();
        for (const auto& layout : xport_layouts) {
            layouts_split = layouts_split && layout.split_ready;
        }
        xport_track_enabled = xport_enabled && !any_rans && !any_pal2 && !options.fxs &&
                              !direct && cold_queue != nullptr;
        const char* split_env = std::getenv("NINFER_T4_SPLIT_READY");
        xport_split_ready = split_env && split_env[0] && split_env[0] != '0' &&
                            xport_track_enabled && layouts_split;
        if (const char* e = std::getenv("NINFER_T4_EVENT_CAP"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 8192) { xport_event_cap = std::size_t(v); }
        }
        xport_event_init = std::min<std::size_t>(256, xport_event_cap);
        if (const char* e = std::getenv("NINFER_T4_EVENT_INIT"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 0 && std::size_t(v) <= xport_event_cap) { xport_event_init = std::size_t(v); }
        }
        if (const char* e = std::getenv("NINFER_LA_PF_DEADLINE_US"); e && e[0]) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 0 && v <= 1000000) { pf_deadline_us = std::uint64_t(v); }
        }
        if (xport_track_enabled) {
            xport_tracker.set_callbacks(
                [this](const transport::ProjectionReadyEvent& ev) { xport_on_ready(ev); },
                [this](const transport::ProjectionReadyEvent& ev) { xport_on_ready(ev); });
        }
        const std::uint64_t granule = options.suspendable ? vmm::granularity(rank.device) : 1;
        if (!granule) {
            throw std::invalid_argument("expert delivery: suspend needs VMM allocation granularity");
        }
        const std::uint64_t cache_granule = options.elastic ? vmm::granularity(rank.device) : granule;
        if (!cache_granule) {
            throw std::invalid_argument("expert delivery: an elastic cache needs VMM allocation");
        }
        unit                = options.elastic ? cache_granule : 1;
        const auto physical = [&](std::uint64_t bytes) {
            return checked_add(bytes, granule - 1) / granule * granule;
        };
        const auto available = [&] {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            return free > options.keep_free_bytes ? free - options.keep_free_bytes : 0;
        };
        // Banks before the cache: every miss lands in one. A second bank is dropped before the
        // last one, and an explicit cache keeps its size by dropping the second bank first.
        std::uint32_t bank_count = options.banks;
        std::uint64_t explicit_cache = 0;
        if (options.cache_bytes) {
            const auto counts =
                fill_pools(*options.cache_bytes, std::vector<std::uint32_t>(pools.size(), 0));
            for (std::size_t p = 0; p < pools.size(); ++p) {
                explicit_cache = checked_add(explicit_cache, backing(pools[p], counts[p]));
            }
            explicit_cache = physical(explicit_cache);
        }
        decode_scratch_mode = options.decode_scratch_bank && mini_bank_cap > 0 && !options.fxs;
        const bool allow_elastic_bank1 = [] {
            const char* e = std::getenv("NINFER_ELASTIC_BANK1");
            return !(e && e[0] == '0');
        }();
        bank1_elastic = allow_elastic_bank1 && decode_scratch_mode && options.elastic && bank_count == 2;
        const std::uint32_t upfront_banks = bank1_elastic ? 1U : bank_count;
        while (bank_count > 1 && !bank1_elastic &&
               bank_count * physical(bank_bytes) + explicit_cache > available()) {
            --bank_count;
        }
        if (upfront_banks * physical(bank_bytes) > available()) {
            throw DeviceMemoryExhausted(short_of("a layer bank of the experts the cache lacks",
                                                 physical(bank_bytes), available(), options));
        }
        banks.reserve(bank_count);
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            if (b == 1 && bank1_elastic) {
                Storage es;
                es.growable = GrowableRegion(bank_bytes, {.device = rank.device});
                es.p = es.growable.data();
                es.bytes = bank_bytes;
                banks.push_back(std::move(es));
            } else {
                banks.emplace_back(bank_bytes, rank.device, options.suspendable);
                banks.back().fill();
            }
            bank_state.push_back(
                {-1, std::vector<unsigned char>(max_experts, 0),
                 std::vector<std::uint64_t>(std::size_t(max_experts) * fxs_max_blobs, 0)});
            allocation.bank_bytes += banks.back().backing_bytes();
        }
        allocation.banks = bank_count;
        // A narrow call routes fewer than half a layer's experts, so one lent bank whose slots
        // number at least that many always has a slot for a miss that its call does not route.
        bank_lent.assign(bank_count, 0);
        const bool lend_fits =
            !decode_scratch_mode &&
            ((2 * (bank_bytes / slot_bytes) >= max_experts) ||
             (mini_bank_cap > 0 && bank_count * (bank_bytes / slot_bytes) >= 128));
        if (options.lend_banks && lend_fits) {
            per_bank = std::uint32_t(bank_bytes / slot_bytes);
            lent_slots.resize(std::size_t(per_bank) * bank_count);
            for (auto& slot : lent_slots) {
                slot.written.assign(slot_offset.size(), 0);
                slot.blob_offset = slot_offset;
                slot.pal_bytes.assign(slot_offset.size(), 0);
                slot.stored_bytes.assign(slot_offset.size(), 0);
            }
        }
        lent_ranges = Storage(4 * sizeof(std::uintptr_t), rank.device, options.suspendable);
        lent_ranges.fill();
        host_ranges = std::make_unique<PinnedHostBuffer>(4 * sizeof(std::uintptr_t));
        std::memset(host_ranges->data(), 0, host_ranges->size());
        allocation.metadata_bytes += lent_ranges.backing_bytes();
        allocation.pinned_bytes += host_ranges->size();
        if (any_rans) {
            const auto make_stage = [&](RansStage& stage) {
                stage.arena = Storage(kRansArenaBytes, rank.device, options.suspendable);
                stage.arena.fill();
                allocation.metadata_bytes += stage.arena.backing_bytes();
                allocation.rans_staging_bytes += stage.arena.backing_bytes();
                for (int u = 0; u < 2; ++u) {
                    stage.descriptors[u] = Storage(kRansJobs * sizeof(Mxfp4RansJob),
                                                   rank.device, options.suspendable);
                    stage.host_jobs[u] = std::make_unique<PinnedHostBuffer>(
                        kRansJobs * sizeof(Mxfp4RansJob));
                    CUDA_CHECK(cudaEventCreateWithFlags(&stage.uploaded[u],
                                                        cudaEventDisableTiming));
                    allocation.metadata_bytes += stage.descriptors[u].backing_bytes();
                    allocation.pinned_bytes += stage.host_jobs[u]->size();
                }
                stage.pending.reserve(kRansJobs);
            };
            make_stage(rans_call);
            make_stage(rans_round);
            make_stage(rans_ahead);
            rans_error_host = std::make_unique<PinnedHostBuffer>(4);
            std::memset(rans_error_host->data(), 0, 4);
            void* mapped = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped, rans_error_host->data(), 0));
            rans_error_device = static_cast<std::uint32_t*>(mapped);
            allocation.pinned_bytes += rans_error_host->size();
            build_host_arenas();
            if (options.rans_vram_bytes && options.elastic) {
                const std::uint64_t granule = vmm::granularity(rank.device);
                if (granule) {
                    const std::uint64_t reserve =
                        checked_add(options.rans_vram_bytes, granule - 1) / granule * granule;
                    rans_tier.growable = GrowableRegion(reserve, {.device = rank.device});
                    rans_tier.p = rans_tier.growable.data();
                    rans_tier.bytes = 0;
                    tier_arena = CompressedArena(reserve);
                }
            }
        }
        const std::uint64_t remaining = available();
        // Automatic slots may use only whole physical granules inside the remaining budget.
        // An explicit request must preserve the same reserve, including VMM rounding.
        const std::uint64_t tier_hold =
            rans_tier.growable ? std::min<std::uint64_t>(tier_arena.capacity(), remaining) : 0;
        // Non-uniform VRAM Pool 0 (20 large Q6_K-down layers) vs Pool 1 (21 small Q4_K-down)
        // byte budget (cache-sim #22: 56% large / 44% small). Default 56% when >=1 GiB HostTier;
        // NINFER_VRAM_POOL0_PCT=0 restores equal slots/layer.
        if (pools.size() == 2 && pools[0].slot_bytes > pools[1].slot_bytes) {
            if (const char* env = std::getenv("NINFER_VRAM_POOL0_PCT"); env && env[0]) {
                char* end = nullptr;
                const float v = std::strtof(env, &end);
                if (end != env && std::isfinite(v) && v >= 0.0F && v <= 85.0F) {
                    vram_pool0_pct = v;
                }
            } else if (host_cache && host_cache->pinned_bytes() >= (std::uint64_t(1) << 30)) {
                vram_pool0_pct = 56.0F;
            }
        }
        if (decode_scratch_mode && host_cache && !options.fxs) {
            const char* vp = std::getenv("NINFER_VRAM_POLICY");
            if (vp && vp[0]) {
                vram_2hit_lru = (std::strcmp(vp, "2hit_lru") == 0 || std::strcmp(vp, "lru") == 0);
            } else {
                vram_2hit_lru = false;
            }
            std::fprintf(stderr,
                         "expert delivery: VRAM policy=%s (pool0_pct=%.0f%%, cnt2_prot=%d, bank0=%u [scratch=%u + 2x%u gpu_pref])\n",
                         vram_2hit_lru ? "2hit_lru" : "score", double(vram_pool0_pct),
                         int(host_promote_cnt2), mini_bank_cap, gpu_pref_base, gpu_pref_per_bank);
        }
        const auto budget = options.cache_bytes.value_or(
            (remaining - tier_hold) / cache_granule * cache_granule);
        const auto counts = fill_pools(budget, std::vector<std::uint32_t>(pools.size(), 0));
        std::uint64_t cache_bytes = 0, reserve = 0;
        std::int32_t first = 0;
        for (std::size_t p = 0; p < pools.size(); ++p) {
            auto& pool = pools[p];
            pool.first = first;
            first += std::int32_t(pool.capacity);
            pool.count = counts[p];
            if (options.elastic) {
                // Each pool's reservation starts at a granule, so its slots map and unmap alone.
                pool.span =
                    checked_add(checked_mul(pool.capacity, pool.slot_bytes), cache_granule - 1) /
                    cache_granule * cache_granule;
                pool.base = reserve;
                reserve   = checked_add(reserve, pool.span);
            } else {
                pool.span = checked_mul(pool.count, pool.slot_bytes);
                pool.base = cache_bytes;
            }
            cache_bytes = checked_add(cache_bytes, backing(pool, pool.count));
        }
        const auto backing_bytes = checked_add(cache_bytes, cache_granule - 1) / cache_granule * cache_granule;
        if (backing_bytes > remaining) {
            throw std::invalid_argument(
                short_of("the expert cache", backing_bytes, remaining, options));
        }
        if (options.elastic) {
            cache.growable = GrowableRegion(reserve, {.device = rank.device});
            cache.p = cache.growable.data();
            for (const auto& pool : pools) {
                if (!cache.growable.map(pool.base, pool.count * pool.slot_bytes)) {
                    throw std::invalid_argument(
                        "expert delivery: the device cannot back the cache");
                }
            }
            cache.bytes = cache_bytes;
        }
        if (cache_bytes) {
            if (!options.elastic) { cache = Storage(cache_bytes, rank.device, options.suspendable); }
            cache.fill();
        }
        slots.resize(std::size_t(first));
        for (std::uint32_t p = 0; p < pools.size(); ++p) {
            auto& pool = pools[p];
            for (std::uint32_t i = 0; i < pool.capacity; ++i) {
                auto& slot = slots[std::size_t(pool.first) + i];
                slot.pool  = p;
                slot.written.assign(pool.offset.size(), 0);
                slot.blob_offset = pool.offset;
                slot.pal_bytes.assign(pool.offset.size(), 0);
                slot.stored_bytes.assign(pool.offset.size(), 0);
            }
            reset_free(pool);
        }
        if (options.fxs) { fxs_nodes.resize(slots.size() + lent_slots.size()); }
        cache_span = options.elastic ? cache.growable.bytes() : cache.bytes;
        allocation.cache_bytes = cache.backing_bytes();
        allocation.cache_slots = cache_slots();
        beside_banks = cache.backing_bytes();
        if (rans_tier.growable) {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t granule = rans_tier.growable.granule();
            const std::uint64_t room =
                free > options.keep_free_bytes
                    ? std::min(tier_arena.capacity(),
                               (free - options.keep_free_bytes) / granule * granule)
                    : 0;
            if (room && rans_tier.growable.map(0, room)) {
                rans_tier.bytes = room;
                allocation.compressed_bytes = rans_tier.growable.mapped_bytes();
                std::fprintf(stderr, "expert delivery: NMR1 compressed tier %.0f MiB mapped\n",
                             double(allocation.compressed_bytes) / 1048576);
            }
        }
        call_routed.assign(max_experts, 0);
        call_cpu.assign(max_experts, 0);
        call_count.assign(max_experts, 0);
        std::vector<std::uint32_t> widths, layer_pools;
        for (const auto& layer : layers) {
            widths.push_back(std::uint32_t(layer.source.experts.size()));
            layer_pools.push_back(layer.pool);
        }
        ExpertTierOptions tier_opts = options.tier;
        if (decode_scratch_mode && !options.fxs && !tier_opts.cost_aware) {
            // T3 default for Hy4 mini-bank config: adapt PR #1453 prompt isolation + Basalt #4823
            // 8-pass victim-only recent-hit protection. Unrelated families keep Legacy defaults.
            tier_opts.prompt_policy         = ExpertTierOptions::PromptPolicy::Isolate;
            tier_opts.recent_protect_passes = 8U;
            tier_opts.recent_protect_bonus  = 1.0F;
        }
        if (const char* env = std::getenv("NINFER_TIER_PROMPT_POLICY"); env && env[0]) {
            if (std::strcmp(env, "isolate") == 0) {
                tier_opts.prompt_policy = ExpertTierOptions::PromptPolicy::Isolate;
            } else if (std::strcmp(env, "legacy") == 0) {
                tier_opts.prompt_policy = ExpertTierOptions::PromptPolicy::Legacy;
            }
        }
        if (const char* env = std::getenv("NINFER_TIER_RECENT_PROTECT"); env && env[0]) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 0 && v <= 64) { tier_opts.recent_protect_passes = std::uint32_t(v); }
        }
        if (const char* env = std::getenv("NINFER_TIER_RECENT_BONUS"); env && env[0]) {
            char* end = nullptr;
            const float v = std::strtof(env, &end);
            if (end != env && std::isfinite(v) && v >= 0.0F && v <= 8.0F) {
                tier_opts.recent_protect_bonus = v;
            }
        }
        tier = std::make_unique<ExpertTier>(widths, layer_pools, tier_opts);
        if (tier_opts.prompt_policy == ExpertTierOptions::PromptPolicy::Isolate) {
            std::fprintf(stderr,
                         "expert delivery: T3 tier policy=isolate (recent_protect=%u, bonus=%.2f)\n",
                         tier_opts.recent_protect_passes, tier_opts.recent_protect_bonus);
        }
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const auto& source = layers[li].source.experts;
            for (std::size_t e = 0; e < source.size(); ++e)
                tier->backing(li, int(e), on_file(source[e]));
        }
        set_free();
        // Allocate round_staging lazily inside issue_rounds() when disk rounds are actually
        // needed (reclaims 8 MiB pinned RAM when NINFER_ROUNDS_RAM_ONLY=1 or swaps=0).
        if (disk && !direct && !rounds_ram_only && options.tier.swaps != 0) {
            round_staging = std::make_unique<PinnedHostBuffer>(
                std::size_t(std::max(kRoundFileBytes, largest_expert)));
            allocation.pinned_bytes += round_staging->size();
        }
        const auto pinned = [&](std::size_t bytes) {
            auto buffer = std::make_unique<PinnedHostBuffer>(std::max<std::size_t>(bytes, 64));
            std::memset(buffer->data(), 0, buffer->size());
            allocation.pinned_bytes += buffer->size();
            return buffer;
        };
        const bool journal_ids =
            tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
        const bool need_ids = options.cpu.products != nullptr || options.trace || journal_ids;
        if (need_ids && (options.pair_capacity == 0 ||
                         std::size_t(options.pair_capacity) >
                             std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t))) {
            throw std::invalid_argument("expert delivery: invalid pair capacity for mapped IDs");
        }
        const std::size_t id_bytes = std::size_t(options.pair_capacity) * sizeof(std::int32_t);
        if (options.cpu.products != nullptr) {
            host_inputs   = pinned(options.cpu.input_bytes);
            host_ids      = pinned(id_bytes);
            // Mapped: the split writes them. The same storage serves CPU products, tracing and
            // the acceptance journal; it is allocated and accounted exactly once.
            CUDA_CHECK(cudaHostGetDevicePointer(&host_inputs_mapped, host_inputs->data(), 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&host_ids_mapped, host_ids->data(), 0));
            host_missing  = pinned(std::size_t(options.pair_capacity + 1 + max_experts) * 4);
            host_products = pinned(options.cpu.product_bytes);
            host_flag     = pinned(4);
            products = Storage(options.cpu.product_bytes, rank.device, options.suspendable);
            cpu_flag = Storage(4, rank.device, options.suspendable);
            products.fill();
            cpu_flag.fill();
            allocation.metadata_bytes += products.backing_bytes() + cpu_flag.backing_bytes();
            pool = std::make_unique<CpuSpinPool>(
                options.cpu.threads != 0 ? options.cpu.threads : pool_cpu_count(), true);
        }
        if (need_ids && !host_ids) {
            // DMA-only delivery with tracing off still gets the journal's mapped IDs. No feature
            // is enabled to obtain them, and the existing handshake/publication lifetime is kept.
            host_ids = pinned(id_bytes);
            CUDA_CHECK(cudaHostGetDevicePointer(&host_ids_mapped, host_ids->data(), 0));
        }
        CUDA_CHECK(cudaFuncSetAttribute(split_routes, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(max_experts * 4)));
        copy_kernel = options.copy_kernel.value_or(copy_kernel_default(options.device_waits));
        copies      = create_copy_stream(copy_kernel);
        if (copy_kernel) { xport_split_ready = false; }
        xport_ready_stream = copies;
        // Preallocate a modest initial T4 event pool (default min(256, cap)) only when
        // split-ready is enabled; NEVER create/destroy CUDA events dynamically under a graph
        // waiting for host delivery (f46e2d5df driver-lock deadlock). Zero events are allocated
        // when NINFER_T4_TRANSPORT=0 or NINFER_T4_SPLIT_READY=0.
        if (xport_split_ready) {
            xport_events.all.reserve(xport_event_cap);
            xport_events.free.reserve(xport_event_cap);
            xport_fences.reserve(xport_event_init);
            for (std::size_t i = 0; i < xport_event_init; ++i) {
                cudaEvent_t event = nullptr;
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ++xport_fence_errors;
                    break;
                }
                xport_events.all.push_back(event);
                xport_events.free.push_back(event);
            }
        }
        try {
            rounds       = create_copy_stream(copy_kernel);
            ahead_copies = create_copy_stream(copy_kernel);
            if (options.trace && options.trace->v3()) {
                options.trace->stream("copies", copies);
                options.trace->stream("rounds", rounds);
                options.trace->stream("ahead_copies", ahead_copies);
                options.trace->stream("compute", rank.stream);
            }
            if (copy_kernel) {
                call_queue  = std::make_unique<SegmentCopies>(copies, kCallSegments);
                round_queue = std::make_unique<SegmentCopies>(rounds, kRoundSegments);
                ahead_queue = std::make_unique<SegmentCopies>(ahead_copies, kCallSegments);
                unrouted = std::make_unique<PinnedHostBuffer>(std::size_t(options.pair_capacity) * 4);
                std::memset(unrouted->data(), 0xff, unrouted->size());
                allocation.pinned_bytes += call_queue->pinned_bytes() +
                                           round_queue->pinned_bytes() +
                                           ahead_queue->pinned_bytes() + unrouted->size();
            }
            for (auto& event : copied) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
            if (mini_bank_cap > 0) {
                std::uint64_t max_tbl_bytes = 0;
                for (const auto& l : layers) { max_tbl_bytes = std::max(max_tbl_bytes, l.table_bytes); }
                sweep_dev_tables.reserve(banks.size());
                sweep_host_tables.reserve(banks.size());
                sweep_bank_ready.resize(banks.size(), nullptr);
                sweep_ready_recorded.assign(banks.size(), false);
                for (std::size_t b = 0; b < banks.size(); ++b) {
                    sweep_dev_tables.emplace_back(max_tbl_bytes, rank.device, options.suspendable);
                    sweep_dev_tables.back().fill();
                    sweep_host_tables.push_back(std::make_unique<PinnedHostBuffer>(max_tbl_bytes));
                    std::memset(sweep_host_tables.back()->data(), 0, max_tbl_bytes);
                    CUDA_CHECK(cudaEventCreateWithFlags(&sweep_bank_ready[b], cudaEventDisableTiming));
                    allocation.metadata_bytes += sweep_dev_tables.back().backing_bytes();
                    allocation.pinned_bytes += max_tbl_bytes;
                }
                CUDA_CHECK(cudaEventCreateWithFlags(&sweep_compute_ev, cudaEventDisableTiming));
            }
            for (auto& event : ahead.landed) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&round_staged, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&rounds_idle_event, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreate(&copies_begun));
            CUDA_CHECK(cudaEventCreate(&copies_done));
            if (host_cache && host_exclusive && host_demote && !options.fxs) {
                if (demote_low_prio) {
                    int least_prio = 0, greatest_prio = 0;
                    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) ==
                            cudaSuccess &&
                        least_prio != greatest_prio) {
                        CUDA_CHECK(cudaStreamCreateWithPriority(
                            &demote_stream, cudaStreamNonBlocking, least_prio));
                    } else {
                        (void)cudaGetLastError();
                        CUDA_CHECK(cudaStreamCreateWithFlags(&demote_stream, cudaStreamNonBlocking));
                    }
                } else {
                    CUDA_CHECK(cudaStreamCreateWithFlags(&demote_stream, cudaStreamNonBlocking));
                }
                std::fprintf(stderr,
                             "expert delivery: demote_stream prio=%s defer=%d reserve=%zu\n",
                             demote_low_prio ? "low" : "default", int(demote_defer),
                             demote_reserve_env ? demote_reserve_env : options.demote_reserve);
            }
            if (options.fxs) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&fxs_d2h, cudaStreamNonBlocking));
                CUDA_CHECK(cudaEventCreateWithFlags(&fxs_d2h_done, cudaEventDisableTiming));
                if (options.fxs_pal1_vram && largest.size() == 2) {
                    const std::uint64_t raw0 = largest[0], raw1 = largest[1];
                    fxs_stage_half = aligned(std::max<std::uint64_t>(
                        4ULL << 20, aligned(raw0) + raw1 + 512));
                    fxs_stage = std::make_unique<PinnedHostBuffer>(2 * fxs_stage_half);
                    allocation.pinned_bytes += fxs_stage->size();
                    for (auto& ev : fxs_staged) {
                        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                    }
                    for (std::size_t b = 0; b < 2; ++b) {
                        fxs_raw_buf[b].resize(std::size_t(largest[b]));
                        fxs_wire_buf[b].resize(std::max<std::size_t>(
                            std::size_t(largest[b]),
                            mxfp4_pal1_max_bytes(std::uint32_t(largest[b]))));
                    }
                }
                if (fxs_rehyd_files && !largest.empty() && largest.size() <= 2) {
                    fxs_rehyd_max_raw = largest;
                    std::uint64_t stride = 0;
                    for (const auto lb : largest) { stride += aligned(lb) + 512; }
                    fxs_rehyd_stride = aligned(std::max<std::uint64_t>(stride, 4096));
                    fxs_rehyd_ring =
                        std::make_unique<PinnedHostBuffer>(kFxsRehydRing * fxs_rehyd_stride);
                    allocation.pinned_bytes += fxs_rehyd_ring->size();
                    fxs_rehyd_free_ring.reserve(kFxsRehydRing);
                    for (std::size_t i = 0; i < kFxsRehydRing; ++i) {
                        fxs_rehyd_free_ring.push_back(kFxsRehydRing - 1 - i);
                    }
                    fxs_rehyd_thread = std::thread([this] { fxs_rehyd_loop(); });
                }
            }
#if defined(__linux__)
            {
                const char* la_env = std::getenv("NINFER_HY4_LOOKAHEAD");
                const bool la_opt  = !(la_env && la_env[0] == '0');
                if (la_opt && !options.fxs && decode_scratch_mode && cold_queue != nullptr &&
                    !direct && options.top_k == 16 && mini_bank_cap >= 32 && !layers.empty() &&
                    largest.size() == 2) {
                    auto parse_u = [](const char* k, std::uint32_t def, std::uint32_t lo, std::uint32_t hi) {
                        const char* e = std::getenv(k);
                        if (!e || !e[0]) { return def; }
                        const long v = std::strtol(e, nullptr, 10);
                        return (v >= long(lo) && v <= long(hi)) ? std::uint32_t(v) : def;
                    };
                    auto parse_f = [](const char* k, float def, float lo, float hi) {
                        const char* e = std::getenv(k);
                        if (!e || !e[0]) { return def; }
                        char* end = nullptr;
                        const float v = std::strtof(e, &end);
                        return (end != e && std::isfinite(v) && v >= lo && v <= hi) ? v : def;
                    };
                    la_gpu_k        = parse_u("NINFER_LA_GPU_K", 10U, 0U, 16U);
                    la_gpu_cap      = parse_u("NINFER_LA_GPU_CAP", 8U, 0U, 16U);
                    if (const char* ls = std::getenv("NINFER_LA_GPU_STREAM"); ls && ls[0] == '0') {
                        la_gpu_stream_en = false;
                    }
                    const char* ua_env = std::getenv("NINFER_UNIFIED_ASYNC_IO");
                    const bool want_unified_async = !(ua_env && ua_env[0] == '0');
                    const bool can_unified_async =
                        want_unified_async && cold_queue && cold_queue->async_supported() &&
                        host_cache && !direct && !xport_enabled && !pf_all_files.empty();
                    la_nvme_k_pre1  = parse_u("NINFER_LA_NVME_PRE1", can_unified_async ? 3U : 2U, 0U, 12U);
                    la_nvme_k_post1 = parse_u("NINFER_LA_NVME_POST1", can_unified_async ? 3U : 2U, 0U, 12U);
                    la_nvme_k_pre2  = parse_u("NINFER_LA_NVME_PRE2", can_unified_async ? 3U : 0U, 0U, 12U);
                    la_nvme_k_pre3  = parse_u("NINFER_LA_NVME_PRE3", can_unified_async ? 2U : 0U, 0U, 12U);
                    // Decaying per-hop confidence gates (L1 0.18 / L2 0.25 / L3 0.32; GPU 0.12).
                    la_nvme_min_w    = parse_f("NINFER_LA_NVME_MIN_W",    host_cache ? 0.18F : 0.0F, 0.0F, 10.0F);
                    la_nvme_min_w_l2 = parse_f("NINFER_LA_NVME_MIN_W_L2", host_cache ? 0.25F : 0.0F, 0.0F, 10.0F);
                    la_nvme_min_w_l3 = parse_f("NINFER_LA_NVME_MIN_W_L3", host_cache ? 0.32F : 0.0F, 0.0F, 10.0F);
                    la_gpu_min_w     = parse_f("NINFER_LA_GPU_MIN_W",     host_cache ? 0.12F : 0.0F, 0.0F, 10.0F);
                    async_pf_max_inflight   = parse_u("NINFER_ASYNC_PF_MAX_INFLIGHT", 10U, 1U, 24U);
                    async_pf_demand_max_exp = parse_u("NINFER_ASYNC_PF_DEMAND_MAX_EXP", 6U, 0U, 32U);
                    la_nvme_max_batch = parse_u("NINFER_LA_NVME_MAX_BATCH", 0U, 0U, 16U);
                    const std::uint32_t sc_kib = parse_u("NINFER_COLD_SUBCHUNK_KIB", 512U, 0U, 4096U);
                    cold_subchunk_bytes = std::uint64_t(sc_kib) << 10U;

                    const bool want_nvme_pf =
                        (la_nvme_k_pre1 > 0 || la_nvme_k_post1 > 0 || la_nvme_k_pre2 > 0 ||
                         la_nvme_k_pre3 > 0) &&
                        !pf_all_files.empty();
                    if (la_gpu_k > 0 || want_nvme_pf) {
                        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&la_ring_host),
                                                 sizeof(ExpertLookaheadRing),
                                                 cudaHostAllocMapped | cudaHostAllocPortable));
                        std::memset(la_ring_host, 0, sizeof(ExpertLookaheadRing));
                        void* la_dev_p = nullptr;
                        CUDA_CHECK(cudaHostGetDevicePointer(&la_dev_p, la_ring_host, 0));
                        la_ring_dev = static_cast<ExpertLookaheadRing*>(la_dev_p);
                        d_la_seq    = DeviceBuffer(4);
                        CUDA_CHECK(cudaMemset(d_la_seq.p, 0, 4));
                        allocation.pinned_bytes += sizeof(ExpertLookaheadRing);

                        vram_present = std::make_unique<std::atomic<std::uint8_t>[]>(
                            layers.size() * max_experts);
                        for (std::size_t i = 0; i < layers.size() * max_experts; ++i) {
                            vram_present[i].store(0, std::memory_order_relaxed);
                        }
                        if (want_nvme_pf && can_unified_async) {
                            unified_async_io = true;
                            pf_direct_host   = true;
                            la_nvme_active   = true;
                            async_pf_slots   = std::make_unique<AsyncPfSlot[]>(kAsyncPfSlots);
                            async_pf_map.assign(layers.size() * max_experts, -1);
                            async_submit_buf.reserve(64);
                            async_demand_ops.reserve(64);
                        } else if (want_nvme_pf) {
                            const std::size_t pf_qd = direct_qd ? direct_qd : (artifact_files != 0 ? 128 : 64);
                            pf_queue = FileReadQueue::open(pf_all_files, true, pf_qd);
                            if (pf_queue) {
                                pf_map.assign(layers.size() * max_experts, -1);
                                pf_slots = std::make_unique<PfSlot[]>(kPfRingSlots);
                                const char* dh_env = std::getenv("NINFER_PF_DIRECT_HOST");
                                const bool want_direct_host = !(dh_env && dh_env[0] == '0');
                                pf_direct_host = (host_cache != nullptr && want_direct_host);
                                if (pf_direct_host) {
                                    // Zero-copy NVMe LA directly into HostTier THP slabs: frees
                                    // 54 MiB pf_mem_base AND eliminates ~51 GB post_pf CPU memcpy!
                                    if (io_fixed_bufs) {
                                        const auto hregs = host_cache->registered_regions();
                                        if (!hregs.empty()) { (void)pf_queue->register_buffers(hregs); }
                                    }
                                } else {
                                    auto r4k = [](std::size_t x) { return (x + 4095ULL) & ~4095ULL; };
                                    const std::size_t cap0 = r4k(std::size_t(largest[0]) + 4096ULL);
                                    const std::size_t cap1 = r4k(std::size_t(largest[1]) + 4096ULL);
                                    const std::size_t sstr = cap0 + cap1;
                                    const std::size_t raw_b = kPfRingSlots * sstr;
                                    const std::size_t map_b = (raw_b + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
                                    void* pmem = ::mmap(nullptr, map_b, PROT_READ | PROT_WRITE,
                                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                                    if (pmem != MAP_FAILED) {
                                        (void)::madvise(pmem, map_b, MADV_HUGEPAGE);
                                        auto* pb = static_cast<std::uint8_t*>(pmem);
                                        for (std::size_t off = 0; off < map_b; off += (2ULL << 20)) { pb[off] = 0; }
                                        if (cudaHostRegister(pmem, map_b, cudaHostRegisterMapped) == cudaSuccess) {
                                            pf_mem_base  = static_cast<std::byte*>(pmem);
                                            pf_mem_bytes = map_b;
                                            pf_mem_thp   = true;
                                        } else {
                                            (void)cudaGetLastError();
                                            ::munmap(pmem, map_b);
                                        }
                                    }
                                    if (!pf_mem_base) {
                                        void* hptr = nullptr;
                                        CUDA_CHECK(cudaHostAlloc(&hptr, raw_b, cudaHostAllocMapped));
                                        pf_mem_base  = static_cast<std::byte*>(hptr);
                                        pf_mem_bytes = raw_b;
                                        pf_mem_thp   = false;
                                    }
                                    void* pdev = nullptr;
                                    CUDA_CHECK(cudaHostGetDevicePointer(&pdev, pf_mem_base, 0));
                                    pf_mem_dev = static_cast<const std::byte*>(pdev);
                                    allocation.pinned_bytes += pf_mem_bytes;
                                    if (io_fixed_bufs) {
                                        const std::pair<void*, std::size_t> reg{pf_mem_base, pf_mem_bytes};
                                        (void)pf_queue->register_buffers(std::span(&reg, 1));
                                    }
                                    for (std::size_t s = 0; s < kPfRingSlots; ++s) {
                                        pf_slots[s].base   = pf_mem_base + s * sstr;
                                        pf_slots[s].dev    = pf_mem_dev + s * sstr;
                                        pf_slots[s].off[0] = 0;
                                        pf_slots[s].cap[0] = cap0;
                                        pf_slots[s].off[1] = cap0;
                                        pf_slots[s].cap[1] = cap1;
                                    }
                                }
                                la_nvme_active = true;
                                pf_thread = std::thread([this] { pf_worker_loop(); });
                            }
                        }
                        // Dedicated lower-priority CUDA stream for speculative GPU lookahead H2D
                        // (adapted from ninfer-nemochonk-3090 fleet-combined 0b8bf0967 ahead_copies
                        // and aw2-qwen4-max-throughput 8a4361b40 commit_stream, Apache-2.0) so
                        // poll_gpu_lookahead() never queues behind or stalls demand H2D on `copies`.
                        if (la_gpu_k > 0 && la_gpu_stream_en && !copy_kernel) {
                            int least_prio = 0, greatest_prio = 0;
                            if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) ==
                                    cudaSuccess &&
                                least_prio != greatest_prio) {
                                CUDA_CHECK(cudaStreamCreateWithPriority(
                                    &la_copies, cudaStreamNonBlocking, least_prio));
                            } else {
                                (void)cudaGetLastError();
                                CUDA_CHECK(cudaStreamCreateWithFlags(
                                    &la_copies, cudaStreamNonBlocking));
                            }
                            for (int bi = 0; bi < 2; ++bi) {
                                CUDA_CHECK(cudaEventCreateWithFlags(
                                    &gpu_pref[bi].ready_ev, cudaEventDisableTiming));
                            }
                            if (options.trace && options.trace->v3()) {
                                options.trace->stream("la_copies", la_copies);
                            }
                        }
                        la_enabled = true;
                        std::fprintf(stderr,
                                     "expert delivery: lookahead prefetcher enabled (mode=%s NVMe ring=%zu slots/%.1f MiB THP=%d direct_host=%d fixed_bufs=%d max_inf=%u, GPU ring=2x%u (base=%u/bank0=%u), gpu_k=%u, gpu_cap=%u, gpu_min_w=%.3f, gpu_stream=%s, nvme_k=%u/%u/%u/%u, nvme_min_w=%.2f/%.2f/%.2f, nvme_max_batch=%u, subchunk=%uKiB)\n",
                                     unified_async_io ? "unified-async" : "pf-thread",
                                     la_nvme_active ? (unified_async_io ? kAsyncPfSlots : kPfRingSlots) : std::size_t(0),
                                     double(pf_mem_bytes) / 1048576.0, int(pf_mem_thp),
                                     int(pf_direct_host),
                                     int((unified_async_io ? cold_queue : pf_queue) &&
                                         (unified_async_io ? cold_queue->using_fixed_buffers() : pf_queue->using_fixed_buffers())),
                                     async_pf_max_inflight,
                                     gpu_pref_per_bank, gpu_pref_base, mini_bank_cap,
                                     la_gpu_k, la_gpu_cap, double(la_gpu_min_w),
                                     la_copies ? "dedicated-low" : "shared-copies",
                                     la_nvme_k_pre1, la_nvme_k_post1, la_nvme_k_pre2, la_nvme_k_pre3,
                                     double(la_nvme_min_w), double(la_nvme_min_w_l2), double(la_nvme_min_w_l3),
                                     la_nvme_max_batch, sc_kib);
                    }
                }
            }
#endif
            if (const char* path = std::getenv("NINFER_REPLAY_CAPTURE"); path && path[0]) {
                replay_ = replay_capture::Writer::activate(path, static_cast<std::uint32_t>(layers.size()),
                                                           max_experts, static_cast<std::uint32_t>(pools.size()),
                                                           options.top_k);
                replay_context("activate", 0, 0, 0);
                replay_->event(replay_capture::kNote, 0, 0, 0,
                               {replay_capture::Field::S("op", "activate"),
                                replay_capture::Field::U("tier_every", tier_opts.every),
                                replay_capture::Field::U("tier_swaps", tier_opts.swaps),
                                replay_capture::Field::F("tier_decay", tier_opts.decay),
                                replay_capture::Field::F("tier_gain_ratio", tier_opts.gain_ratio),
                                replay_capture::Field::F("tier_min_gain", tier_opts.min_gain),
                                replay_capture::Field::F("tier_min_count", tier_opts.min_count),
                                replay_capture::Field::F("tier_seed_scale", tier_opts.seed_scale),
                                replay_capture::Field::F("tier_prompt_scale", tier_opts.prompt_scale),
                                replay_capture::Field::U("tier_prompt_policy",
                                                         static_cast<std::uint8_t>(tier_opts.prompt_policy)),
                                replay_capture::Field::U("recent_protect", tier_opts.recent_protect_passes),
                                replay_capture::Field::F("recent_bonus", tier_opts.recent_protect_bonus),
                                replay_capture::Field::Bool("host_exclusive", host_exclusive),
                                replay_capture::Field::Bool("host_demote", host_demote),
                                replay_capture::Field::Bool("host_prefill_bypass", host_prefill_bypass),
                                replay_capture::Field::U("demote_reserve", demote_reserve_env_set
                                                                             ? demote_reserve_env
                                                                             : options.demote_reserve),
                                replay_capture::Field::Bool("decode_scratch_mode", decode_scratch_mode),
                                replay_capture::Field::Bool("unified_async_io", unified_async_io),
                                replay_capture::Field::Bool("pf_direct_host", pf_direct_host)});
                replay_capacity("activate", 0, 0, 0);
            }
            service = std::thread([this] { run(); });
        } catch (...) {
            if (fxs_rehyd_thread.joinable()) {
                {
                    std::lock_guard rlock(fxs_rehyd_mu);
                    fxs_rehyd_stop = true;
                }
                fxs_rehyd_cv.notify_all();
                fxs_rehyd_thread.join();
            }
            for (auto event : copied) { if (event) { cudaEventDestroy(event); } }
            for (auto event : ahead.landed) { if (event) { cudaEventDestroy(event); } }
            for (auto event : fxs_staged) { if (event) { cudaEventDestroy(event); } }
            for (auto event : {round_staged, rounds_idle_event, copies_begun, copies_done,
                               fxs_d2h_done}) {
                if (event) { cudaEventDestroy(event); }
            }
            for (auto& gb : gpu_pref) { if (gb.ready_ev) { cudaEventDestroy(gb.ready_ev); gb.ready_ev = nullptr; } }
            cudaStreamDestroy(copies);
            if (rounds) { cudaStreamDestroy(rounds); }
            if (ahead_copies) { cudaStreamDestroy(ahead_copies); }
            if (la_copies) { cudaStreamDestroy(la_copies); }
            if (fxs_d2h) { cudaStreamDestroy(fxs_d2h); }
            if (demote_stream) { cudaStreamDestroy(demote_stream); }
            throw;
        }
    }

    ~Impl() {
        if (host_cache) {
            const auto hs = host_cache->stats();
            const std::uint64_t tot = hs.hits + hs.misses;
            std::fprintf(stderr,
                         "expert delivery: HostTier summary (%s, thp=%d): hits=%llu misses=%llu (%.1f%%) "
                         "inserts=%llu evictions=%llu rejected=%llu ghost_hits=%llu vram_rel=%llu used=%llu/%llu\n",
                         hs.policy_name, int(hs.using_thp),
                         static_cast<unsigned long long>(hs.hits),
                         static_cast<unsigned long long>(hs.misses),
                         tot ? (100.0 * double(hs.hits) / double(tot)) : 0.0,
                         static_cast<unsigned long long>(hs.inserts),
                         static_cast<unsigned long long>(hs.evictions),
                         static_cast<unsigned long long>(hs.rejected_inserts),
                         static_cast<unsigned long long>(hs.ghost_hits),
                         static_cast<unsigned long long>(hs.vram_releases),
                         static_cast<unsigned long long>(hs.slots_used),
                         static_cast<unsigned long long>(hs.slots_total));
        }
        DeviceBinding bind(rank.device);
        // Keep the worker alive until the last graph's waits and consumers finish.
        ninfer::wait_for_stream(rank.stream);
        if (la_enabled) {
            const std::uint64_t sc_n = pf_nvme_score_cnt_ctr.load(std::memory_order_relaxed);
            const double sc_avg = sc_n ? double(pf_nvme_score_sum_milli_ctr.load(std::memory_order_relaxed)) / (1000.0 * double(sc_n)) : 0.0;
            const float sc_min = sc_n ? pf_nvme_score_min_ctr.load(std::memory_order_relaxed) : 0.0F;
            const float sc_max = sc_n ? pf_nvme_score_max_ctr.load(std::memory_order_relaxed) : 0.0F;
            std::fprintf(stderr,
                         "expert delivery: Lookahead summary: nvme_issued=%llu nvme_hits=%llu "
                         "nvme_inflight=%llu nvme_filtered_low_w=%llu nvme_score(n=%llu min=%.3f avg=%.3f max=%.3f) "
                         "gpu_issued=%llu gpu_hits=%llu gpu_filtered_low_w=%llu\n",
                         static_cast<unsigned long long>(counters.la_nvme_issued),
                         static_cast<unsigned long long>(counters.la_nvme_hits),
                         static_cast<unsigned long long>(counters.la_nvme_inflight_hits),
                         static_cast<unsigned long long>(pf_nvme_filtered_low_w_ctr.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(sc_n), double(sc_min), sc_avg, double(sc_max),
                         static_cast<unsigned long long>(counters.la_gpu_issued),
                         static_cast<unsigned long long>(counters.la_gpu_hits),
                         static_cast<unsigned long long>(la_gpu_filtered_low_w_ctr.load(std::memory_order_relaxed)));
        }
        if (const char* e = std::getenv("NINFER_T4_TRANSPORT_LOG"); e && e[0] && e[0] != '0') {
            const auto s = xport_acct.snapshot();
            const auto conservation = transport::check_conservation(s);
            std::fprintf(stderr,
                         "expert delivery: T4 transport summary: demand requested=%llu submitted=%llu "
                         "accepted=%llu accepted_cover=%llu returned=%llu validated=%llu "
                         "cancelled_before=%llu cancelled_after=%llu outstanding=%llu | "
                         "prefetch accepted=%llu validated=%llu joins=%llu consumed=%llu "
                         "join_failed=%llu unused=%llu duplicate=%llu | h2d_demand=%llu h2d_prefetch=%llu "
                         "d2h=%llu d2d=%llu projections_host=%llu device=%llu span_ns=%llu | "
                         "request_refused=%llu fence_cap=%llu fence_errors=%llu unsealed=%llu "
                         "whole_fallback=%llu joined_fallback=%llu unidentified_dest=%llu "
                         "early_seals=%llu conservation=%s\n",
                         static_cast<unsigned long long>(s.demand_reads.requested_bytes),
                         static_cast<unsigned long long>(s.demand_reads.submitted_bytes),
                         static_cast<unsigned long long>(s.demand_reads.accepted_bytes),
                         static_cast<unsigned long long>(s.demand_reads.accepted_cover_bytes),
                         static_cast<unsigned long long>(s.demand_reads.returned_bytes),
                         static_cast<unsigned long long>(s.demand_reads.validated_bytes),
                         static_cast<unsigned long long>(s.demand_reads.cancelled_before_issue_bytes),
                         static_cast<unsigned long long>(s.demand_reads.cancelled_after_issue_bytes),
                         static_cast<unsigned long long>(s.demand_reads.outstanding_bytes),
                         static_cast<unsigned long long>(s.prefetch_reads.accepted_bytes),
                         static_cast<unsigned long long>(s.prefetch_reads.validated_bytes),
                         static_cast<unsigned long long>(s.prefetch.join_candidate_bytes),
                         static_cast<unsigned long long>(s.prefetch.consumed_bytes),
                         static_cast<unsigned long long>(s.prefetch.join_failed_bytes),
                         static_cast<unsigned long long>(s.prefetch.unused_bytes),
                         static_cast<unsigned long long>(s.prefetch.duplicate_bytes),
                         static_cast<unsigned long long>(
                             s.copies.demand_h2d_bytes + s.copies.background_h2d_bytes +
                             s.copies.internal_h2d_bytes),
                         static_cast<unsigned long long>(s.copies.prefetch_h2d_bytes),
                         static_cast<unsigned long long>(
                             s.copies.demand_d2h_bytes + s.copies.prefetch_d2h_bytes +
                             s.copies.background_d2h_bytes + s.copies.internal_d2h_bytes),
                         static_cast<unsigned long long>(
                             s.copies.demand_d2d_bytes + s.copies.prefetch_d2d_bytes +
                             s.copies.background_d2d_bytes + s.copies.internal_d2d_bytes),
                         static_cast<unsigned long long>(s.projection_host_ready),
                         static_cast<unsigned long long>(s.projection_device_ready),
                         static_cast<unsigned long long>(s.observed_span_ns),
                         static_cast<unsigned long long>(xport_request_refused),
                         static_cast<unsigned long long>(xport_fence_cap_hits),
                         static_cast<unsigned long long>(xport_fence_errors),
                         static_cast<unsigned long long>(xport_unsealed_work),
                         static_cast<unsigned long long>(xport_whole_fallbacks),
                         static_cast<unsigned long long>(xport_joined_fallbacks),
                         static_cast<unsigned long long>(xport_unidentified_destinations),
                         static_cast<unsigned long long>(xport_early_seals),
                         conservation.ok ? "ok" : "VIOLATION");
            for (const auto& violation : conservation.violations) {
                std::fprintf(stderr, "expert delivery: T4 conservation: %s\n", violation.c_str());
            }
        }
        pf_stop.store(true, std::memory_order_release);
        stopping.store(true, std::memory_order_release);
        if (service.joinable()) { service.join(); }
        if (pf_thread.joinable()) { pf_thread.join(); }
        pf_queue.reset();
        if (pf_direct_host && host_cache && pf_slots) {
            for (std::size_t s = 0; s < kPfRingSlots; ++s) {
                if (pf_slots[s].hslot >= 0) {
                    if (pf_slots[s].state.load(std::memory_order_acquire) == 1) {
                        host_cache->stage_abort(pf_slots[s].hslot);
                    } else {
                        host_cache->unpin_pref(pf_slots[s].hslot);
                    }
                    pf_slots[s].hslot = -1;
                }
            }
        }
        if (pf_mem_base) {
#if defined(__linux__)
            if (pf_mem_thp) {
                cudaHostUnregister(pf_mem_base);
                ::munmap(pf_mem_base, pf_mem_bytes);
            } else {
                cudaFreeHost(pf_mem_base);
            }
#else
            cudaFreeHost(pf_mem_base);
#endif
            pf_mem_base = nullptr;
        }
        if (la_ring_host) {
            cudaFreeHost(la_ring_host);
            la_ring_host = nullptr;
        }
        if (cpu_overlap_thread.joinable()) {
            {
                std::lock_guard clock(cpu_overlap_mu);
                cpu_overlap_stop = true;
            }
            cpu_overlap_cv.notify_all();
            cpu_overlap_thread.join();
        }
        if (fxs_rehyd_thread.joinable()) {
            {
                std::lock_guard rlock(fxs_rehyd_mu);
                fxs_rehyd_stop = true;
            }
            fxs_rehyd_cv.notify_all();
            fxs_rehyd_thread.join();
        }
        for (auto stream : {copies, rounds, ahead_copies, la_copies, fxs_d2h, demote_stream}) {
            if (stream) { ninfer::wait_for_stream(stream); }
        }
        poll_demotes(/*wait_all=*/true);
        for (const auto& inf : fxs_rehyd_inflight) {
            if (inf.landed && std::find(spare_events.begin(), spare_events.end(), inf.landed) ==
                                  spare_events.end()) {
                spare_events.push_back(inf.landed);
            }
        }
        fxs_rehyd_inflight.clear();
        for (const auto& inf : fxs_bg_inflight) {
            if (inf.landed && std::find(spare_events.begin(), spare_events.end(), inf.landed) ==
                                  spare_events.end()) {
                spare_events.push_back(inf.landed);
            }
        }
        fxs_bg_inflight.clear();
        for (const auto& d : fxs_d2h_pending) {
            if (d.done && std::find(spare_events.begin(), spare_events.end(), d.done) ==
                              spare_events.end()) {
                spare_events.push_back(d.done);
            }
        }
        fxs_d2h_pending.clear();
        fxs_bg_queued.clear();
        fxs_bg_candidates.clear();
        xport_clear_fences();
        for (auto event : copied) { cudaEventDestroy(event); }
        for (auto event : sweep_bank_ready) { if (event) { cudaEventDestroy(event); } }
        if (sweep_compute_ev) { cudaEventDestroy(sweep_compute_ev); }
        for (auto event : fxs_staged) { if (event) { cudaEventDestroy(event); } }
        for (auto* stage : {&rans_call, &rans_round, &rans_ahead}) {
            for (auto event : stage->uploaded) {
                if (event) { cudaEventDestroy(event); }
            }
        }
        for (auto& layer : layers) {
            for (auto event : layer.uploaded) { if (event) { cudaEventDestroy(event); } }
        }
        for (const auto& d : deferred) {
            if (d.landed && std::find(spare_events.begin(), spare_events.end(), d.landed) ==
                                spare_events.end()) {
                spare_events.push_back(d.landed);
            }
        }
        for (auto event : spare_events) { cudaEventDestroy(event); }
        for (auto event : ahead.landed) { cudaEventDestroy(event); }
        for (auto& gb : gpu_pref) { if (gb.ready_ev) { cudaEventDestroy(gb.ready_ev); gb.ready_ev = nullptr; } }
        for (auto event : {round_staged, rounds_idle_event, copies_begun, copies_done,
                           fxs_d2h_done}) {
            if (event) { cudaEventDestroy(event); }
        }
        for (auto stream : {copies, rounds, ahead_copies, la_copies, fxs_d2h, demote_stream}) {
            if (stream) { cudaStreamDestroy(stream); }
        }
        replay_capacity("destructor", 0, 0, 0);
        replay_capture::Writer::deactivate(replay_);
        replay_.reset();
    }

    void check() const {
        std::lock_guard lock(mutex);
        if (failure) { std::rethrow_exception(failure); }
    }

    // With the copy kernel, the queue of `stream` (copies, rounds or ahead_copies); else null.
    [[nodiscard]] SegmentCopies* queue_of(cudaStream_t stream) const noexcept {
        if (!copy_kernel) { return nullptr; }
        return stream == copies ? call_queue.get()
               : stream == rounds ? round_queue.get()
               : stream == ahead_copies ? ahead_queue.get()
                                        : nullptr;
    }
    [[nodiscard]] cudaStream_t la_stream() const noexcept {
        return la_copies ? la_copies : copies;
    }
    void wait_gpu_pref_bank(GpuPrefBank& bank) {
        if (bank.event_recorded && bank.ready_ev) {
            CUDA_CHECK(ninfer::wait_for_event(bank.ready_ev));
            bank.event_recorded = false;
        }
        if (replay_) {
            std::vector<std::int32_t> ids;
            std::vector<std::uint32_t> pslots;
            for (const auto& entry : bank.entries) {
                ids.push_back(entry.exp);
                pslots.push_back(entry.pslot);
            }
            replay_->event(replay_capture::kGpuReady, replay_route_call_id_,
                           bank.target_li >= 0 ? static_cast<std::uint32_t>(bank.target_li) : 0,
                           static_cast<std::uint32_t>(&bank - gpu_pref),
                           {replay_capture::Field::I("target_li", bank.target_li),
                            replay_capture::Field::Bool("has_post", bank.has_post),
                            replay_capture::Field::Bool("event_recorded", bank.event_recorded),
                            replay_capture::Field::U("entries", bank.entries.size()),
                            replay_capture::Field::B("ids", ids.data(), ids.size() * sizeof(ids.front())),
                            replay_capture::Field::B("pslots", pslots.data(),
                                                     pslots.size() * sizeof(pslots.front()))});
        }
    }
    // `bytes` from `source` to `target` on `stream`: a copy-engine copy, or a segment of the
    // stream's next copy kernel launch that reads `device_source`, where the device reads a host
    // source in place.
    void transfer(cudaStream_t stream, void* target, const void* source, const void* device_source,
                  std::size_t bytes, cudaMemcpyKind kind) {
        // D2H must run on the caller's stream before its completion event, as in M4.
        // SegmentCopies only accepts device destinations; a demotion stream is not ahead_copies.
        if (auto* queue = kind == cudaMemcpyDeviceToHost ? nullptr : queue_of(stream)) {
            queue->queue(target, device_source, bytes);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, kind, stream));
        }
        const auto dir = kind == cudaMemcpyHostToDevice ? transport::CopyDirection::H2D
                       : kind == cudaMemcpyDeviceToHost ? transport::CopyDirection::D2H
                                                        : transport::CopyDirection::D2D;
        xport_acct.record_copy(dir, bytes, xport_class);
    }
    // A source the device reads at its host address: device memory, cudaHostAlloc memory, the
    // direct window.
    void transfer(cudaStream_t stream, void* target, const void* source, std::size_t bytes,
                  cudaMemcpyKind kind) {
        transfer(stream, target, source, source, bytes, kind);
    }
    // One runtime call for a flush's copies. The copy-kernel path and a refused/unsupported batch
    // use the identical individual transfers, including a distinct device-side host mapping.
    void transfer_batch(cudaStream_t stream, const std::vector<StagedCopy>& list,
                        cudaMemcpyKind kind) {
        if (list.empty()) { return; }
        if (!copy_kernel && batch_copy_ok) {
            batch_dsts.clear();
            batch_srcs.clear();
            batch_lens.clear();
            batch_dsts.reserve(list.size());
            batch_srcs.reserve(list.size());
            batch_lens.reserve(list.size());
            for (const auto& copy : list) {
                batch_dsts.push_back(copy.target);
                batch_srcs.push_back(copy.source);
                batch_lens.push_back(copy.bytes);
            }
            if (memcpy_batch_async(batch_dsts, batch_srcs, batch_lens, stream)) {
                const auto dir = kind == cudaMemcpyHostToDevice ? transport::CopyDirection::H2D
                               : kind == cudaMemcpyDeviceToHost ? transport::CopyDirection::D2H
                                                                : transport::CopyDirection::D2D;
                std::uint64_t total = 0;
                for (const auto& copy : list) { total += copy.bytes; }
                xport_acct.record_copy(dir, total, xport_class);
                return;
            }
            batch_copy_ok = false;
            std::fprintf(stderr,
                         "expert delivery: batched copies unavailable; using individual copies\n");
        }
        for (const auto& copy : list) {
            transfer(stream, copy.target, copy.source,
                     copy.device_source ? copy.device_source : copy.source, copy.bytes, kind);
        }
    }
    void zero(cudaStream_t stream, void* target, std::size_t bytes) {
        if (auto* queue = queue_of(stream)) {
            queue->queue(target, nullptr, bytes);
        } else {
            CUDA_CHECK(cudaMemsetAsync(target, 0, bytes, stream));
        }
    }
    // Starts the copies queued on `stream`: a wide call's on the queue's fewer wide blocks.
    void launch(cudaStream_t stream) {
        if (auto* queue = queue_of(stream)) { queue->launch(call_wide); }
    }
    void record(cudaEvent_t event, cudaStream_t stream) {
        launch(stream);
        CUDA_CHECK(cudaEventRecord(event, stream));
    }
    // Waits for every copy queued on `stream`.
    void finish(cudaStream_t stream) {
        launch(stream);
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        if (auto* queue = queue_of(stream)) { queue->restart(); }
    }
    [[nodiscard]] static const void* device_source(const ExpertBlob& blob) noexcept {
        return blob.pinned_device ? blob.pinned_device : blob.pinned;
    }

    template <typename Function> void each_storage(Function&& function) {
        for (Storage* storage : {&cache, &cached_ids, &missing_ids, &lists, &products, &cpu_flag,
                                 &lent_ranges}) {
            if (storage->bytes) { function(*storage); }
        }
        for (auto& bank : banks) { function(bank); }
        for (auto& layer : layers) { function(layer.tables); }
        if (rans_tier.growable) { function(rans_tier); }
        for (auto* stage : {&rans_call, &rans_round, &rans_ahead}) {
            if (stage->arena.bytes) { function(stage->arena); }
            for (auto& d : stage->descriptors) {
                if (d.bytes) { function(d); }
            }
        }
    }

    [[nodiscard]] std::byte* slot_base(std::int32_t slot) const {
        const auto& pool = pools[slots[std::size_t(slot)].pool];
        return static_cast<std::byte*>(cache.p) + pool.base +
               std::uint64_t(slot - pool.first) * pool.slot_bytes;
    }

    [[nodiscard]] std::byte* slot_blob(std::int32_t slot, std::size_t b) const {
        const auto& s = slots[std::size_t(slot)];
        const auto off = options.fxs ? s.blob_offset[b] : pools[s.pool].offset[b];
        return slot_base(slot) + off;
    }

    [[nodiscard]] std::byte* lent_blob(std::int32_t l, std::size_t b) const {
        const auto off = options.fxs ? lent_slots[std::size_t(l)].blob_offset[b] : slot_offset[b];
        return lent_base(l) + off;
    }

    [[nodiscard]] Pool& pool_of(std::size_t li) { return pools[layers[li].pool]; }

    // The bytes that back n slots of `pool` (`unit`).
    [[nodiscard]] std::uint64_t backing(const Pool& pool, std::uint64_t n) const {
        return checked_add(checked_mul(n, pool.slot_bytes), unit - 1) / unit * unit;
    }

    [[nodiscard]] std::uint32_t cache_slots() const {
        std::uint32_t n = 0;
        for (const auto& pool : pools) { n += pool.count; }
        return n;
    }

    // Every backed slot of `pool` free, popped lowest first.
    static void reset_free(Pool& pool) {
        pool.free.clear();
        for (std::int64_t i = std::int64_t(pool.count) - 1; i >= 0; --i) {
            pool.free.push_back(pool.first + std::int32_t(i));
        }
    }

    std::size_t demote_reserve_for(const Pool& pool) const noexcept {
        const std::size_t req = demote_reserve_env_set
            ? demote_reserve_env
            : (options.demote_reserve > 0
                   ? options.demote_reserve
                   : ((host_cache && host_demote && demote_stream) ? std::size_t(6) : std::size_t(0)));
        return (demote_stream && req > 0)
                   ? std::min<std::size_t>(req, pool.count / 16)
                   : 0;
    }

    void set_free() {
        for (std::uint32_t p = 0; p < pools.size(); ++p) {
            const auto& pool          = pools[p];
            const std::size_t reserve = demote_reserve_for(pool);
            const std::size_t avail   = pool.free.size() > reserve ? pool.free.size() - reserve : 0;
            tier->set_free(p, std::uint32_t(avail));
        }
    }

    // The bound rank's free device memory beside keep_free_bytes. Upstream caps this by
    // the WDDM adapter budget where copies queue serially; that helper rides with the
    // skipped WDDM work, and this tree runs on native Linux, so the CUDA figure stands.
    [[nodiscard]] std::uint64_t device_free() const {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    }

    // The error for a device that cannot hold `what` (`bytes`, of which `remain` would fit): the
    // device by index and name, its memory and keep_free_bytes, and what the owner placed on it
    // (ExpertDeliveryOptions::residents), so that the reader sees what to give up.
    [[nodiscard]] std::string short_of(std::string_view what, std::uint64_t bytes,
                                       std::uint64_t remain,
                                       const ExpertDeliveryOptions& options) const {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        std::string message = "expert delivery: " + std::string(what) + " needs " +
                              size_text(bytes) + ", but CUDA device " +
                              std::to_string(rank.device) + " (" + rank.props.name + ", " +
                              size_text(total) + ") has only " + size_text(remain) +
                              " left beside the " + size_text(options.keep_free_bytes) +
                              " it keeps free; " + size_text(total - free) + " are in use";
        if (!options.residents.empty()) { message += ", " + options.residents + " among them"; }
        return message;
    }

    // Whether na slots of pool a give its layers fewer each than nb of pool b give b's (the lower
    // pool first among equals).
    [[nodiscard]] bool fewer(std::size_t a, std::uint32_t na, std::size_t b,
                             std::uint32_t nb) const {
        if (vram_pool0_pct >= 15.0F && pools.size() == 2 && a < 2 && b < 2) {
            const double ta = (a == 0) ? double(vram_pool0_pct) / 100.0
                                       : (100.0 - double(vram_pool0_pct)) / 100.0;
            const double tb = (b == 0) ? double(vram_pool0_pct) / 100.0
                                       : (100.0 - double(vram_pool0_pct)) / 100.0;
            const double fa = (double(na) * double(pools[a].slot_bytes)) / ta;
            const double fb = (double(nb) * double(pools[b].slot_bytes)) / tb;
            if (fa != fb) { return fa < fb; }
            return a < b;
        }
        const auto x = std::uint64_t(na) * pools[b].layers, y = std::uint64_t(nb) * pools[a].layers;
        return x != y ? x < y : a < b;
    }

    // From `counts` (each pool's slots), one slot at a time to the pool whose layers hold the
    // fewest each, among those with experts left whose next slot keeps the backing within
    // `bytes`: every layer about as many slots as any other, whatever its experts' size.
    [[nodiscard]] std::vector<std::uint32_t> fill_pools(std::uint64_t bytes,
                                                        std::vector<std::uint32_t> counts) const {
        std::uint64_t used = 0;
        for (std::size_t p = 0; p < pools.size(); ++p) { used += backing(pools[p], counts[p]); }
        for (;;) {
            std::size_t best = pools.size();
            for (std::size_t p = 0; p < pools.size(); ++p) {
                if (counts[p] >= pools[p].capacity) { continue; }
                const auto more = backing(pools[p], counts[p] + 1) - backing(pools[p], counts[p]);
                if (more > bytes - std::min(bytes, used)) { continue; }
                if (best == pools.size() || fewer(p, counts[p], best, counts[best])) { best = p; }
            }
            if (best == pools.size()) { return counts; }
            used += backing(pools[best], counts[best] + 1) - backing(pools[best], counts[best]);
            ++counts[best];
        }
    }

    // From `counts`, one slot at a time from the pool whose layers hold the most each, until the
    // backing is within `bytes`.
    [[nodiscard]] std::vector<std::uint32_t> trim_pools(std::uint64_t bytes,
                                                        std::vector<std::uint32_t> counts) const {
        std::uint64_t used = 0;
        for (std::size_t p = 0; p < pools.size(); ++p) { used += backing(pools[p], counts[p]); }
        while (used > bytes) {
            std::size_t worst = pools.size();
            for (std::size_t p = 0; p < pools.size(); ++p) {
                if (counts[p] == 0) { continue; }
                if (worst == pools.size() || fewer(worst, counts[worst], p, counts[p])) {
                    worst = p;
                }
            }
            if (worst == pools.size()) { break; }
            used -= backing(pools[worst], counts[worst]) - backing(pools[worst], counts[worst] - 1);
            --counts[worst];
        }
        return counts;
    }
    [[nodiscard]] std::byte* bank_blob(int bank, std::size_t li, std::int32_t e, std::size_t b) const {
        return static_cast<std::byte*>(banks[std::size_t(bank)].p) + bank_offset[b] +
               std::uint64_t(e) * layers[li].stride[b];
    }

    // The table entries of (li, e) point at base(b) for each alias's blob, or at nothing.
    template <typename Base, typename IsPal>
    void point(std::size_t li, std::int32_t e, Base&& base, IsPal&& is_pal) {
        auto& layer = layers[li];
        const auto n = layer.source.experts.size();
        auto** mirror = static_cast<const void**>(layer.mirror->data());
        std::uint32_t* mask = any_pal2
                                  ? reinterpret_cast<std::uint32_t*>(
                                        static_cast<std::byte*>(layer.mirror->data()) +
                                        layer.table_bytes)
                                  : nullptr;
        for (std::size_t a = 0; a < layer.source.aliases.size(); ++a) {
            const auto alias = layer.source.aliases[a];
            std::byte* blob = base(alias.blob);
            mirror[a * n + std::size_t(e)] = blob ? blob + alias.offset : nullptr;
            if (mask) {
                const bool pal = blob != nullptr && is_pal(alias.blob);
                std::uint32_t& word = mask[alias.blob * layer.pal2_words + (std::size_t(e) >> 5)];
                const std::uint32_t bit = 1u << (std::uint32_t(e) & 31u);
                word = pal ? (word | bit) : (word & ~bit);
            }
        }
        layer.dirty = true;
    }
    // Before (li, e)'s entries point elsewhere: the lent slot holding it is free again.
    void leave(std::size_t li, std::int32_t e) {
        auto& layer = layers[li];
        layer.bank_of[std::size_t(e)] = -1;
        const auto l = layer.lent_of[std::size_t(e)];
        if (l < 0) { return; }
        layer.lent_of[std::size_t(e)] = -1;
        lent_slots[std::size_t(l)].layer = lent_slots[std::size_t(l)].expert = -1;
    }
    void point_slot(std::size_t li, std::int32_t e, std::int32_t slot) {
        leave(li, e);
        point(li, e, [&](std::size_t b) { return slot_blob(slot, b); },
              [&](std::size_t b) {
                  return options.fxs
                             ? slots[std::size_t(slot)].pal_bytes[b] != 0
                             : layers[li].source.experts[std::size_t(e)][b].pal2_bytes != 0;
              });
    }
    void point_bank(std::size_t li, std::int32_t e, int bank) {
        leave(li, e);
        const std::size_t blobs = layers[li].source.experts.front().size();
        point(li, e, [&](std::size_t b) { return bank_blob(bank, li, e, b); },
              [&](std::size_t b) {
                  return bank_state[std::size_t(bank)].pal_bytes[std::size_t(e) * blobs + b] != 0;
              });
        layers[li].bank_of[std::size_t(e)] = std::int8_t(bank);
    }
    void point_nowhere(std::size_t li, std::int32_t e) {
        leave(li, e);
        point(li, e, [](std::size_t) { return static_cast<std::byte*>(nullptr); },
              [](std::size_t) { return false; });
    }
    [[nodiscard]] std::byte* lent_base(std::int32_t l) const {
        const auto bank = std::uint32_t(l) / per_bank;
        return static_cast<std::byte*>(banks[bank].p) + std::uint64_t(std::uint32_t(l) % per_bank) * slot_bytes;
    }
    void point_lent(std::size_t li, std::int32_t e, std::int32_t l) {
        leave(li, e);
        point(li, e, [&](std::size_t b) { return lent_blob(l, b); },
              [&](std::size_t b) {
                  return options.fxs
                             ? lent_slots[std::size_t(l)].pal_bytes[b] != 0
                             : layers[li].source.experts[std::size_t(e)][b].pal2_bytes != 0;
              });
        layers[li].lent_of[std::size_t(e)] = l;
        auto& slot = lent_slots[std::size_t(l)];
        slot.layer = std::int32_t(li);
        slot.expert = e;
        slot.used = stamp;
    }

    // ---- FXS zero-lock 2-segment SLRU & exclusive VRAM<->Host swap helpers --------------------
    void slru_reset() {
        for (auto& n : fxs_nodes) { n = {}; }
        fxs_prob_head = fxs_prob_tail = -1;
        fxs_prot_head = fxs_prot_tail = -1;
        fxs_prob_count = fxs_prot_count = 0;
    }
    void slru_remove(std::int32_t uid) {
        if (uid < 0 || std::size_t(uid) >= fxs_nodes.size()) { return; }
        auto& n = fxs_nodes[std::size_t(uid)];
        if (n.seg == 0) { return; }
        auto& head  = (n.seg == 1) ? fxs_prob_head : fxs_prot_head;
        auto& tail  = (n.seg == 1) ? fxs_prob_tail : fxs_prot_tail;
        auto& count = (n.seg == 1) ? fxs_prob_count : fxs_prot_count;
        if (n.prev >= 0) { fxs_nodes[std::size_t(n.prev)].next = n.next; }
        else { head = n.next; }
        if (n.next >= 0) { fxs_nodes[std::size_t(n.next)].prev = n.prev; }
        else { tail = n.prev; }
        n.prev = n.next = -1;
        n.seg = 0;
        if (count > 0) { --count; }
    }
    void slru_push_seg(std::int32_t uid, std::uint8_t seg) {
        if (uid < 0 || std::size_t(uid) >= fxs_nodes.size()) { return; }
        slru_remove(uid);
        auto& n     = fxs_nodes[std::size_t(uid)];
        auto& head  = (seg == 1) ? fxs_prob_head : fxs_prot_head;
        auto& tail  = (seg == 1) ? fxs_prob_tail : fxs_prot_tail;
        auto& count = (seg == 1) ? fxs_prob_count : fxs_prot_count;
        n.prev = -1;
        n.next = head;
        n.seg  = seg;
        if (head >= 0) { fxs_nodes[std::size_t(head)].prev = uid; }
        else { tail = uid; }
        head = uid;
        ++count;
    }
    void slru_balance() {
        const std::size_t target_prot = (fxs_prob_count + fxs_prot_count) * 4 / 5;
        while (fxs_prot_count > target_prot && fxs_prot_tail >= 0) {
            const std::int32_t demote = fxs_prot_tail;
            slru_push_seg(demote, 1);
        }
    }
    void slru_touch(std::int32_t uid) {
        if (uid < 0 || std::size_t(uid) >= fxs_nodes.size()) { return; }
        const std::uint8_t seg = fxs_nodes[std::size_t(uid)].seg;
        if (seg == 0) {
            slru_push_seg(uid, 1);
        } else if (seg == 1) {
            slru_push_seg(uid, 2);
            slru_balance();
        } else {
            if (fxs_prot_head != uid) { slru_push_seg(uid, 2); }
        }
    }
    [[nodiscard]] std::size_t fxs_reserve_target() const noexcept {
        return std::min<std::size_t>(kFxsReserve,
                                     std::max<std::size_t>(2, options.top_k ? options.top_k : 4));
    }
    [[nodiscard]] std::int32_t fxs_uid(bool is_lent, std::int32_t idx) const noexcept {
        return is_lent ? std::int32_t(slots.size()) + idx : idx;
    }
    [[nodiscard]] std::size_t fxs_free_vram_count(std::uint32_t p) const noexcept {
        return pools[p].free.size() + fxs_free_lent.size();
    }
    [[nodiscard]] std::pair<bool, std::int32_t> fxs_pop_free_vram(std::uint32_t p) {
        auto& pf = pools[p].free;
        if (!pf.empty()) {
            const auto s = pf.back();
            pf.pop_back();
            return {false, s};
        }
        if (!fxs_free_lent.empty()) {
            const auto l = fxs_free_lent.back();
            fxs_free_lent.pop_back();
            return {true, l};
        }
        return {false, -1};
    }
    void fxs_push_free_vram(bool is_lent, std::int32_t idx) {
        if (is_lent) {
            if (per_bank > 0 && idx >= 0 && std::size_t(idx) < lent_slots.size() &&
                bank_lent[std::uint32_t(idx) / per_bank]) {
                fxs_free_lent.push_back(idx);
            }
        } else if (idx >= 0 && std::size_t(idx) < slots.size()) {
            auto& pool = pools[slots[std::size_t(idx)].pool];
            if (idx >= pool.first && idx < pool.first + std::int32_t(pool.count)) {
                pool.free.push_back(idx);
            }
        }
    }
    // Picks a free Host swap slot class that fits `need` bytes, reserving a small cushion of
    // large slots so normal victims never starve large outliers.
    [[nodiscard]] std::int32_t fxs_take_host_slot(std::uint64_t need, std::size_t min_keep = 0) {
        if (!fxs_host) { return -1; }
        const int cls = (need <= fxs_host->normal_bytes) ? 0 : 1;
        if (need > fxs_host->large_bytes) { return -1; }
        const auto take = [&](int c, std::size_t keep) -> std::int32_t {
            auto& free = fxs_host->free_slots[c];
            if (free.size() <= keep) { return -1; }
            for (auto i = free.size(); i > 0; --i) {
                const auto h = free[i - 1];
                if (fxs_host->slots[std::size_t(h)].capacity < need) { continue; }
                free[i - 1] = free.back();
                free.pop_back();
                return h;
            }
            return -1;
        };
        const auto h = take(cls, min_keep);
        if (h >= 0 || cls != 0) { return h; }
        return take(1, std::max<std::size_t>(8, min_keep));
    }
    [[nodiscard]] bool fxs_has_host_slot(std::uint64_t need, std::size_t min_keep = 0) const {
        if (!fxs_host || need > fxs_host->large_bytes) { return false; }
        const int cls = (need <= fxs_host->normal_bytes) ? 0 : 1;
        const auto fits = [&](int c, std::size_t keep) {
            const auto& free = fxs_host->free_slots[c];
            return free.size() > keep && std::any_of(free.rbegin(), free.rend(), [&](auto h) {
                return fxs_host->slots[std::size_t(h)].capacity >= need;
            });
        };
        return fits(cls, min_keep) || (cls == 0 && fits(1, std::max<std::size_t>(8, min_keep)));
    }
    [[nodiscard]] bool fxs_expert_in_host(std::size_t li, std::int32_t e) const noexcept {
        const auto& layer = layers[li];
        const std::size_t nb = layer.source.experts.front().size();
        for (std::size_t b = 0; b < nb; ++b) {
            if (layer.host_slot_of[std::size_t(e) * nb + b] < 0) { return false; }
        }
        return true;
    }
    void fxs_return_host_slot(std::int32_t h) {
        if (h < 0 || !fxs_host) { return; }
        auto& hs = fxs_host->slots[std::size_t(h)];
        hs.layer = hs.expert = -1;
        hs.blob = -1;
        fxs_host->free_slots[hs.size_class].push_back(h);
    }
    [[nodiscard]] bool fxs_take_host_slots(std::size_t nb, const std::vector<std::uint64_t>& lens,
                                           std::int32_t out[2], std::size_t min_keep = 0) {
        out[0] = out[1] = -1;
        for (std::size_t b = 0; b < nb && b < 2; ++b) {
            out[b] = fxs_take_host_slot(lens[b], min_keep);
            if (out[b] < 0) {
                for (std::size_t k = 0; k < b; ++k) { fxs_return_host_slot(out[k]); out[k] = -1; }
                return false;
            }
        }
        return true;
    }
    void fxs_issue_d2h() {
        if (fxs_d2h_copies.empty()) { return; }
        XportClassGuard bg(*this, transport::TrafficClass::Background);
        for (const auto& c : fxs_d2h_copies) {
            transfer(fxs_d2h, c.dst_host, c.src_dev, c.bytes, cudaMemcpyDeviceToHost);
        }
        const cudaEvent_t ev = take_event();
        CUDA_CHECK(cudaEventRecord(ev, fxs_d2h));
        for (auto& d : fxs_d2h_pending) {
            if (d.done == nullptr) { d.done = ev; }
        }
        fxs_d2h_copies.clear();
    }
    void fxs_release_host_sources() {
        if (fxs_host_release.empty()) { return; }
        for (const auto& rel : fxs_host_release) {
            auto& layer           = layers[rel.layer];
            const std::size_t nb  = layer.source.experts.front().size();
            const std::size_t key = std::size_t(rel.expert) * nb + std::size_t(rel.blob_idx);
            if (layer.host_slot_of[key] == rel.host_slot) {
                auto& blob =
                    layer.source.experts[std::size_t(rel.expert)][std::size_t(rel.blob_idx)];
                blob.extents            = blob.origin;
                blob.pinned             = nullptr;
                blob.pinned_device      = nullptr;
                blob.pinned_region      = 0;
                blob.pal2_bytes         = 0;
                layer.host_slot_of[key] = -1;
            }
            fxs_return_host_slot(rel.host_slot);
        }
        fxs_host_release.clear();
    }
    void fxs_commit_d2h(bool wait_all, std::optional<std::size_t> active_li = std::nullopt) {
        if (fxs_d2h_pending.empty()) { return; }
        if (!fxs_d2h_copies.empty()) { fxs_issue_d2h(); }
        bool need_wait = wait_all;
        if (!need_wait && active_li) {
            for (const auto& d : fxs_d2h_pending) {
                if (d.layer == *active_li && call_routed[std::size_t(d.expert)]) {
                    need_wait = true;
                    break;
                }
            }
        }
        std::vector<cudaEvent_t> finished_events;
        auto it = fxs_d2h_pending.begin();
        while (it != fxs_d2h_pending.end()) {
            const cudaEvent_t ev = it->done;
            if (ev != nullptr) {
                const bool already_done =
                    std::find(finished_events.begin(), finished_events.end(), ev) !=
                    finished_events.end();
                if (!already_done) {
                    if (need_wait) {
                        CUDA_CHECK(ninfer::wait_for_event(ev));
                    } else {
                        const cudaError_t st = cudaEventQuery(ev);
                        if (st == cudaErrorNotReady) { break; }
                        CUDA_CHECK(st);
                    }
                    finished_events.push_back(ev);
                }
            }
            const auto& d        = *it;
            auto& layer          = layers[d.layer];
            auto& blobs          = layer.source.experts[std::size_t(d.expert)];
            const std::size_t nb = blobs.size();
            for (std::size_t b = 0; b < nb && b < 2; ++b) {
                const std::int32_t h = d.host_slot[b];
                if (h < 0) { continue; }
                auto& hs   = fxs_host->slots[std::size_t(h)];
                hs.layer   = std::int32_t(d.layer);
                hs.expert  = d.expert;
                hs.blob    = std::int8_t(b);
                auto& blob = blobs[b];
                if (blob.origin.empty() && !blob.extents.empty()) { blob.origin = blob.extents; }
                blob.extents.clear();
                blob.pinned                                        = hs.host;
                blob.pinned_device                                 = hs.device_alias;
                blob.pinned_region                                 = hs.region;
                blob.pal2_bytes                                    = d.pal[b];
                layer.host_slot_of[std::size_t(d.expert) * nb + b] = h;
            }
            fxs_push_free_vram(d.vram_is_lent, d.vram_idx);
            it = fxs_d2h_pending.erase(it);
        }
        for (const auto ev : finished_events) {
            const bool still_used = std::any_of(
                fxs_d2h_pending.begin(), fxs_d2h_pending.end(),
                [&](const FxsPendingD2H& d) { return d.done == ev; });
            if (!still_used) { spare_events.push_back(ev); }
        }
    }
    void fxs_commit_d2h_only() { fxs_commit_d2h(/*wait_all=*/true); }
    // Picks the coldest eligible SLRU victim across unified VRAM slots (Probationary LRU first,
    // then Protected LRU), skipping active-layer routed experts, pending slots, wrong persistent
    // pools, and already-picked victims. Populates `out_h[0..nb-1]` (-1 if victim already in host).
    [[nodiscard]] std::int32_t fxs_pick_victim(std::size_t active_li, std::uint32_t want_pool,
                                               const std::vector<std::int32_t>& picked,
                                               std::int32_t out_h[2]) {
        out_h[0] = out_h[1] = -1;
        const auto scan = [&](std::int32_t start) -> std::int32_t {
            for (std::int32_t uid = start; uid >= 0; uid = fxs_nodes[std::size_t(uid)].prev) {
                if (std::find(picked.begin(), picked.end(), uid) != picked.end()) { continue; }
                const bool is_lent = std::size_t(uid) >= slots.size();
                const std::int32_t idx =
                    is_lent ? uid - std::int32_t(slots.size()) : uid;
                std::int32_t vl = -1, ve = -1;
                if (is_lent) {
                    if (!per_bank || !bank_lent[std::uint32_t(idx) / per_bank]) { continue; }
                    vl = lent_slots[std::size_t(idx)].layer;
                    ve = lent_slots[std::size_t(idx)].expert;
                } else {
                    if (slots[std::size_t(idx)].pending ||
                        slots[std::size_t(idx)].pool != want_pool) {
                        continue;
                    }
                    vl = slots[std::size_t(idx)].layer;
                    ve = slots[std::size_t(idx)].expert;
                }
                if (vl < 0 || ve < 0) { continue; }
                if (std::size_t(vl) == active_li && call_routed[std::size_t(ve)]) { continue; }
                if (fxs_expert_in_host(std::size_t(vl), ve)) {
                    out_h[0] = out_h[1] = -1;
                    return uid;
                }
                const auto& stored =
                    is_lent ? lent_slots[std::size_t(idx)].stored_bytes
                            : slots[std::size_t(idx)].stored_bytes;
                if (!fxs_take_host_slots(stored.size(), stored, out_h, 0)) { continue; }
                return uid;
            }
            return -1;
        };
        const auto uid = scan(fxs_prob_tail);
        if (uid >= 0) { return uid; }
        return scan(fxs_prot_tail);
    }

    // Explicit quiesce point for FXS full-duplex swaps: commits all pending D2H victims and
    // releases H2D source host slots.
    void fxs_commit_swaps() {
        if (fxs_d2h_pending.empty() && fxs_host_release.empty()) { return; }
        fxs_commit_d2h(/*wait_all=*/true);
        fxs_release_host_sources();
    }

    // Reads an SSD-only expert (li, e) from disk, encodes both blobs into PAL1-2level in the
    // pinned fxs_stage ping-pong buffer, and checks fit against `slot_cap`. On success, outputs
    // the staged buffer pointer and per-blob wire sizes; caller immediately queues H2D on `copies`
    // and records `fxs_staged[half]`.
    struct FxsStagedSsd {
        bool ok = false;
        int stage_idx = 0;
        std::byte* ptr = nullptr;
        std::uint64_t len[2]{};
        std::uint64_t pal[2]{};
        std::uint64_t off1 = 0;
        std::uint64_t total = 0;
    };
    FxsStagedSsd fxs_stage_ssd_pal1(std::size_t li, std::int32_t e, std::uint64_t slot_cap,
                                    ExpertDeliveryStats& delta) {
        FxsStagedSsd out;
        if (!fxs_stage || !files) { return out; }
        const auto& blobs = layers[li].source.experts[std::size_t(e)];
        if (blobs.size() != 2) { return out; }
        std::vector<FileRead> reads;
        for (std::size_t b = 0; b < 2; ++b) {
            std::uint64_t at = 0;
            for (const auto& ex : blobs[b].extents) {
                reads.push_back({ex.file, ex.offset,
                                 {fxs_raw_buf[b].data() + at, std::size_t(ex.bytes)}});
                at += ex.bytes;
                delta.read_bytes += ex.bytes;
            }
        }
        read_now(reads);
        const std::uint8_t* srcs[2]{};
        for (std::size_t b = 0; b < 2; ++b) {
            const auto raw_bytes = std::uint32_t(blobs[b].bytes);
            bool keep_raw = !mxfp4_pal2_codable(raw_bytes);
            std::uint32_t enc = 0;
            if (!keep_raw) {
                enc = mxfp4_pal1_encode(fxs_raw_buf[b].data(), raw_bytes, fxs_wire_buf[b].data());
                const auto hdr = enc ? mxfp4_pal1_header_fast(fxs_wire_buf[b].data(), enc, raw_bytes)
                                     : std::optional<Mxfp4Pal1Header>{};
                if (!hdr || (hdr->flags & kMxfp4Pal1FlagRaw) != 0 || enc >= raw_bytes) {
                    keep_raw = true;
                }
            }
            if (keep_raw) {
                out.len[b] = raw_bytes;
                out.pal[b] = 0;
                srcs[b]    = fxs_raw_buf[b].data();
            } else {
                out.len[b] = enc;
                out.pal[b] = enc;
                srcs[b]    = fxs_wire_buf[b].data();
            }
        }
        out.off1  = aligned(out.len[0]);
        out.total = out.off1 + out.len[1];
        if (out.total > slot_cap) { return out; }
        out.stage_idx = fxs_stage_idx;
        fxs_stage_idx = 1 - fxs_stage_idx;
        CUDA_CHECK(ninfer::wait_for_event(fxs_staged[out.stage_idx]));
        out.ptr = static_cast<std::byte*>(fxs_stage->data()) +
                  std::uint64_t(out.stage_idx) * fxs_stage_half;
        std::memcpy(out.ptr, srcs[0], std::size_t(out.len[0]));
        std::memcpy(out.ptr + out.off1, srcs[1], std::size_t(out.len[1]));
        out.ok = true;
        return out;
    }

    [[nodiscard]] std::byte* fxs_rehyd_slot_ptr(std::size_t ring_idx) const noexcept {
        return static_cast<std::byte*>(fxs_rehyd_ring->data()) +
               std::uint64_t(ring_idx) * fxs_rehyd_stride;
    }

    void fxs_recycle_ring(std::size_t ring_idx) {
        {
            std::lock_guard rlock(fxs_rehyd_mu);
            fxs_rehyd_free_ring.push_back(ring_idx);
        }
        fxs_rehyd_cv.notify_one();
    }

    void fxs_check_rehyd_error() {
        std::exception_ptr err;
        {
            std::lock_guard rlock(fxs_rehyd_mu);
            err = fxs_rehyd_err;
            fxs_rehyd_err = nullptr;
        }
        if (err) { std::rethrow_exception(err); }
    }

    // Background producer loop: reads batches of SSD-displaced experts via dedicated
    // `fxs_rehyd_files` and PAL1-encodes them directly into `fxs_rehyd_ring` pinned slots.
    // Touches no CUDA streams and no mutable `Impl` delivery tables.
    void fxs_rehyd_loop() {
        constexpr std::size_t kWorkerBatch = 4;
        const std::size_t nb_max = fxs_rehyd_max_raw.size();
        const std::size_t max_raw0 = nb_max > 0 ? std::size_t(fxs_rehyd_max_raw[0]) : 0;
        const std::size_t max_raw1 = nb_max > 1 ? std::size_t(fxs_rehyd_max_raw[1]) : 0;
        const std::size_t raw_stride = max_raw0 + max_raw1;
        const std::size_t max_wire0 =
            max_raw0 ? std::max<std::size_t>(max_raw0, mxfp4_pal1_max_bytes(std::uint32_t(max_raw0))) : 0;
        const std::size_t max_wire1 =
            max_raw1 ? std::max<std::size_t>(max_raw1, mxfp4_pal1_max_bytes(std::uint32_t(max_raw1))) : 0;
        const std::size_t wire_stride = max_wire0 + max_wire1;
        std::vector<std::uint8_t> raw_pool(kWorkerBatch * std::max<std::size_t>(1, raw_stride));
        std::vector<std::uint8_t> wire_pool(
            options.fxs_pal1_vram ? kWorkerBatch * std::max<std::size_t>(1, wire_stride) : 1);
        auto raw_at = [&](std::size_t i, std::size_t b) {
            return raw_pool.data() + i * raw_stride + (b ? max_raw0 : 0);
        };
        auto wire_at = [&](std::size_t i, std::size_t b) {
            return wire_pool.data() + i * wire_stride + (b ? max_wire0 : 0);
        };

        std::vector<FxsRehydJob> batch;
        std::vector<std::size_t> rings;
        batch.reserve(kWorkerBatch);
        rings.reserve(kWorkerBatch);

        for (;;) {
            batch.clear();
            rings.clear();
            std::uint64_t gen = 0;
            {
                std::unique_lock rlock(fxs_rehyd_mu);
                fxs_rehyd_cv.wait(rlock, [&] {
                    return fxs_rehyd_stop ||
                           (!fxs_rehyd_jobs.empty() && !fxs_rehyd_free_ring.empty());
                });
                if (fxs_rehyd_stop) { return; }
                gen = fxs_rehyd_gen;
                const std::size_t cnt = std::min({kWorkerBatch, fxs_rehyd_jobs.size(),
                                                  fxs_rehyd_free_ring.size()});
                for (std::size_t i = 0; i < cnt; ++i) {
                    batch.push_back(std::move(fxs_rehyd_jobs.front()));
                    fxs_rehyd_jobs.pop_front();
                    rings.push_back(fxs_rehyd_free_ring.back());
                    fxs_rehyd_free_ring.pop_back();
                }
                fxs_rehyd_working = true;
            }

            try {
                const std::size_t cnt = batch.size();
                std::vector<FileRead> reads;
                reads.reserve(cnt * 4);
                std::vector<std::uint64_t> item_read_bytes(cnt, 0);
                for (std::size_t i = 0; i < cnt; ++i) {
                    for (std::uint32_t b = 0; b < batch[i].nb && b < 2; ++b) {
                        std::uint64_t at = 0;
                        for (const auto& ex : batch[i].extents[b]) {
                            reads.push_back({ex.file, ex.offset,
                                             {raw_at(i, b) + at, std::size_t(ex.bytes)}});
                            at += ex.bytes;
                            item_read_bytes[i] += ex.bytes;
                        }
                    }
                }
                if (!reads.empty()) { fxs_rehyd_files->read(reads); }

                std::vector<FxsRehydReady> produced(cnt);
                const std::size_t workers = std::min<std::size_t>(3, cnt);
                auto encode_slice = [&](std::size_t tid) {
                    for (std::size_t i = tid; i < cnt; i += workers) {
                        const auto& job = batch[i];
                        auto& out       = produced[i];
                        out.gen         = gen;
                        out.ring_idx    = rings[i];
                        out.li          = job.li;
                        out.e           = job.e;
                        out.nb          = job.nb;
                        out.read_bytes  = item_read_bytes[i];
                        auto* dst_ring  = fxs_rehyd_slot_ptr(rings[i]);
                        if (options.fxs_pal1_vram && job.nb == 2) {
                            const std::uint8_t* srcs[2]{};
                            for (std::size_t b = 0; b < 2; ++b) {
                                const auto rb = std::uint32_t(job.raw_bytes[b]);
                                bool keep_raw = !mxfp4_pal2_codable(rb);
                                std::uint32_t enc = 0;
                                if (!keep_raw) {
                                    enc = mxfp4_pal1_encode(raw_at(i, b), rb, wire_at(i, b));
                                    const auto hdr =
                                        enc ? mxfp4_pal1_header_fast(wire_at(i, b), enc, rb)
                                            : std::optional<Mxfp4Pal1Header>{};
                                    if (!hdr || (hdr->flags & kMxfp4Pal1FlagRaw) != 0 || enc >= rb) {
                                        keep_raw = true;
                                    }
                                }
                                out.len[b] = keep_raw ? rb : enc;
                                out.pal[b] = keep_raw ? 0 : enc;
                                srcs[b]    = keep_raw ? raw_at(i, b) : wire_at(i, b);
                            }
                            out.packed_pal1 = true;
                            out.buf_off[0]  = 0;
                            out.buf_off[1]  = aligned(out.len[0]);
                            out.total_copy  = out.buf_off[1] + out.len[1];
                            std::memcpy(dst_ring, srcs[0], std::size_t(out.len[0]));
                            std::memcpy(dst_ring + out.buf_off[1], srcs[1],
                                        std::size_t(out.len[1]));
                        } else {
                            out.packed_pal1 = false;
                            std::uint64_t cur = 0;
                            for (std::uint32_t b = 0; b < job.nb && b < 2; ++b) {
                                out.buf_off[b] = cur;
                                out.len[b]     = job.raw_bytes[b];
                                out.pal[b]     = 0;
                                std::memcpy(dst_ring + cur, raw_at(i, b),
                                            std::size_t(job.raw_bytes[b]));
                                cur += aligned(job.raw_bytes[b]);
                                out.total_copy += job.raw_bytes[b];
                            }
                        }
                    }
                };
                if (workers > 1 && options.fxs_pal1_vram) {
                    std::vector<std::jthread> ths;
                    ths.reserve(workers - 1);
                    for (std::size_t t = 1; t < workers; ++t) { ths.emplace_back(encode_slice, t); }
                    encode_slice(0);
                } else {
                    encode_slice(0);
                }

                {
                    std::lock_guard rlock(fxs_rehyd_mu);
                    fxs_rehyd_working = false;
                    if (fxs_rehyd_stop || gen != fxs_rehyd_gen) {
                        for (const auto r : rings) { fxs_rehyd_free_ring.push_back(r); }
                    } else {
                        for (auto& item : produced) {
                            fxs_rehyd_ready.push_back(std::move(item));
                        }
                    }
                }
                fxs_rehyd_cv.notify_all();
            } catch (...) {
                {
                    std::lock_guard rlock(fxs_rehyd_mu);
                    fxs_rehyd_working = false;
                    if (!fxs_rehyd_err) { fxs_rehyd_err = std::current_exception(); }
                    for (const auto r : rings) { fxs_rehyd_free_ring.push_back(r); }
                }
                fxs_rehyd_cv.notify_all();
            }
        }
    }

    [[nodiscard]] std::optional<FxsRehydReady> fxs_try_pop_ready(std::size_t li, std::int32_t e) {
        std::lock_guard rlock(fxs_rehyd_mu);
        for (auto it = fxs_rehyd_ready.begin(); it != fxs_rehyd_ready.end(); ++it) {
            if (it->gen == fxs_rehyd_gen && it->li == li && it->e == e) {
                FxsRehydReady out = *it;
                fxs_rehyd_ready.erase(it);
                return out;
            }
        }
        return std::nullopt;
    }

    bool fxs_commit_rehydrated_item(const FxsRehydReady& it, bool dst_is_lent,
                                    std::int32_t dst_idx, ExpertDeliveryStats& delta) {
        if (layers[it.li].slot_of[std::size_t(it.e)] >= 0 ||
            layers[it.li].lent_of[std::size_t(it.e)] >= 0 ||
            fxs_expert_in_host(it.li, it.e)) {
            fxs_push_free_vram(dst_is_lent, dst_idx);
            return false;
        }
        auto& pool    = pool_of(it.li);
        auto& dst_off = dst_is_lent ? lent_slots[std::size_t(dst_idx)].blob_offset
                                    : slots[std::size_t(dst_idx)].blob_offset;
        auto& dst_pal = dst_is_lent ? lent_slots[std::size_t(dst_idx)].pal_bytes
                                    : slots[std::size_t(dst_idx)].pal_bytes;
        auto& dst_len = dst_is_lent ? lent_slots[std::size_t(dst_idx)].stored_bytes
                                    : slots[std::size_t(dst_idx)].stored_bytes;
        auto& dst_wr  = dst_is_lent ? lent_slots[std::size_t(dst_idx)].written
                                    : slots[std::size_t(dst_idx)].written;
        if (it.packed_pal1 && it.nb == 2) {
            dst_off[0] = 0;
            dst_off[1] = it.buf_off[1];
            dst_pal[0] = it.pal[0];
            dst_pal[1] = it.pal[1];
            dst_len[0] = it.len[0];
            dst_len[1] = it.len[1];
            dst_wr[0]  = it.len[0];
            dst_wr[1]  = it.len[1];
        } else {
            dst_off = dst_is_lent ? slot_offset : pool.offset;
            for (std::uint32_t b = 0; b < it.nb && b < dst_len.size(); ++b) {
                dst_pal[b] = it.pal[b];
                dst_len[b] = it.len[b];
                dst_wr[b]  = it.len[b];
            }
        }
        if (!dst_is_lent) {
            occupy(dst_idx, it.li, it.e, false);
            point_slot(it.li, it.e, dst_idx);
            ++delta.admissions;
            slru_push_seg(fxs_uid(false, dst_idx), 2);
        } else {
            point_lent(it.li, it.e, dst_idx);
            ++delta.lent_admissions;
            slru_push_seg(fxs_uid(true, dst_idx), 1);
        }
        if (!layers[it.li].fxs_cpu_misses.empty()) {
            layers[it.li].fxs_cpu_misses[std::size_t(it.e)] = 0;
        }
        slru_balance();
        return true;
    }

    std::size_t fxs_land_rehydrated(bool wait_all, std::optional<std::size_t> active_li,
                                    ExpertDeliveryStats& delta) {
        if (fxs_rehyd_inflight.empty()) { return 0; }
        std::size_t landed_cnt = 0;
        for (auto it = fxs_rehyd_inflight.begin(); it != fxs_rehyd_inflight.end();) {
            const bool demand_hit =
                active_li && it->item.li == *active_li &&
                call_routed[std::size_t(it->item.e)] != 0;
            if (it->landed) {
                if (wait_all || demand_hit) {
                    CUDA_CHECK(ninfer::wait_for_event(it->landed));
                } else {
                    const cudaError_t st = cudaEventQuery(it->landed);
                    if (st == cudaErrorNotReady) {
                        ++it;
                        continue;
                    }
                    CUDA_CHECK(st);
                }
                spare_events.push_back(it->landed);
            }
            if (fxs_commit_rehydrated_item(it->item, it->dst_is_lent, it->dst_idx, delta)) {
                ++landed_cnt;
            }
            fxs_recycle_ring(it->item.ring_idx);
            it = fxs_rehyd_inflight.erase(it);
        }
        if (landed_cnt > 0) { set_free(); }
        return landed_cnt;
    }

    // Pops up to `max_issue` pre-encoded experts from `fxs_rehyd_ready` and queues async H2D copies
    // on `stream` (`rounds` during `post()` overlap, or `copies` during `idle_rebalance()` drain)
    // into already-free persistent or lent VRAM slots without touching active table pointers.
    std::size_t fxs_issue_rehydrate(cudaStream_t stream, std::size_t max_issue,
                                    std::size_t max_inflight, bool include_lent,
                                    ExpertDeliveryStats& delta) {
        if (!options.fxs || !fxs_rehyd_ring) { return 0; }
        fxs_check_rehyd_error();
        std::size_t issued = 0;
        bool queue_restarted = false;
        while (issued < max_issue && fxs_rehyd_inflight.size() < max_inflight) {
            FxsRehydReady item;
            {
                std::lock_guard rlock(fxs_rehyd_mu);
                if (fxs_rehyd_ready.empty()) { break; }
                item = fxs_rehyd_ready.front();
                fxs_rehyd_ready.pop_front();
                if (item.gen != fxs_rehyd_gen) {
                    fxs_rehyd_free_ring.push_back(item.ring_idx);
                    fxs_rehyd_cv.notify_one();
                    continue;
                }
            }
            delta.read_bytes += item.read_bytes;
            const bool already_inflight = std::any_of(
                fxs_rehyd_inflight.begin(), fxs_rehyd_inflight.end(),
                [&](const FxsRehydInflight& x) {
                    return x.item.li == item.li && x.item.e == item.e;
                });
            if (already_inflight || layers[item.li].slot_of[std::size_t(item.e)] >= 0 ||
                layers[item.li].lent_of[std::size_t(item.e)] >= 0 ||
                fxs_expert_in_host(item.li, item.e)) {
                fxs_recycle_ring(item.ring_idx);
                continue;
            }
            auto& pool = pool_of(item.li);
            const std::size_t keep = std::min<std::size_t>(fxs_reserve_target(), pool.count);
            bool dst_is_lent = false;
            std::int32_t dst_idx = -1;
            if (pool.free.size() > keep) {
                dst_idx = pool.free.back();
                pool.free.pop_back();
            } else if (include_lent && !fxs_free_lent.empty()) {
                dst_is_lent = true;
                dst_idx = fxs_free_lent.back();
                fxs_free_lent.pop_back();
            } else {
                fxs_recycle_ring(item.ring_idx);
                continue;
            }
            const std::uint64_t slot_cap = dst_is_lent ? slot_bytes : pool.slot_bytes;
            if (item.packed_pal1 && item.total_copy > slot_cap) {
                fxs_push_free_vram(dst_is_lent, dst_idx);
                fxs_recycle_ring(item.ring_idx);
                continue;
            }
            if (!queue_restarted) {
                if (auto* q = queue_of(stream)) { q->restart_if_idle(); }
                queue_restarted = true;
            }
            auto* src_base      = fxs_rehyd_slot_ptr(item.ring_idx);
            std::byte* dst_base = dst_is_lent ? lent_base(dst_idx) : slot_base(dst_idx);
            if (item.packed_pal1 && item.nb == 2) {
                transfer(stream, dst_base, src_base, std::size_t(item.total_copy),
                         cudaMemcpyHostToDevice);
            } else {
                const auto& dst_off = dst_is_lent ? slot_offset : pool.offset;
                for (std::uint32_t b = 0; b < item.nb && b < dst_off.size(); ++b) {
                    transfer(stream, dst_base + dst_off[b], src_base + item.buf_off[b],
                             std::size_t(item.len[b]), cudaMemcpyHostToDevice);
                }
            }
            const cudaEvent_t done = take_event();
            record(done, stream);
            delta.copied_bytes += item.total_copy;
            fxs_rehyd_inflight.push_back({item, dst_is_lent, dst_idx, done});
            ++issued;
        }
        if (issued > 0 && stream == rounds) {
            record(rounds_idle_event, rounds);
            rounds_submitted = true;
        }
        return issued;
    }

    void fxs_cancel_rehydrate(ExpertDeliveryStats& delta) {
        if (!options.fxs) { return; }
        {
            std::lock_guard rlock(fxs_rehyd_mu);
            ++fxs_rehyd_gen;
            fxs_rehyd_jobs.clear();
            while (!fxs_rehyd_ready.empty()) {
                fxs_rehyd_free_ring.push_back(fxs_rehyd_ready.front().ring_idx);
                fxs_rehyd_ready.pop_front();
            }
            fxs_rehyd_err = nullptr;
        }
        fxs_rehyd_cv.notify_all();
        if (!fxs_rehyd_inflight.empty()) {
            if (rounds) { finish(rounds); }
            (void)fxs_land_rehydrated(/*wait_all=*/true, std::nullopt, delta);
        }
    }

    // ---- FXS asynchronous background CPU-miss promotion (adapted from AW1 e336bd3ec +
    //      in-tree 1051a1c6f / f70093802 + thehun927/cascade-sm86 8b05aa6ca) ----------------
    [[nodiscard]] bool round_stream_idle() {
        if (!rounds_submitted) { return true; }
        const cudaError_t status = cudaEventQuery(rounds_idle_event);
        if (status == cudaErrorNotReady) { return false; }
        CUDA_CHECK(status);
        rounds_submitted = false;
        return true;
    }

    void set_fxs_bg_pending() {
        const std::uint32_t n = std::uint32_t(fxs_bg_queued.size() + fxs_bg_inflight.size());
        std::lock_guard lock(mutex);
        allocation.fxs_bg_pending = n;
    }

    [[nodiscard]] bool fxs_is_bg_pending(std::size_t li, std::int32_t e) const {
        for (const auto& q : fxs_bg_queued) {
            if (q.layer == li && q.expert == e) { return true; }
        }
        for (const auto& inf : fxs_bg_inflight) {
            if (inf.item.layer == li && inf.item.expert == e) { return true; }
        }
        return false;
    }

    [[nodiscard]] std::uint64_t fxs_slot_gen(bool is_lent, std::int32_t idx) const noexcept {
        return is_lent ? lent_slots[std::size_t(idx)].generation
                       : slots[std::size_t(idx)].generation;
    }

    std::uint64_t fxs_bump_gen(bool is_lent, std::int32_t idx) noexcept {
        if (is_lent) { return ++lent_slots[std::size_t(idx)].generation; }
        return ++slots[std::size_t(idx)].generation;
    }

    void fxs_record_bg_hit(bool is_lent, std::int32_t idx, ExpertDeliveryStats& delta) {
        if (is_lent) {
            auto& ls = lent_slots[std::size_t(idx)];
            if (ls.from_bg_fill) {
                if (!ls.bg_hit_seen) {
                    ls.bg_hit_seen = true;
                    ++delta.fxs_bg_useful_fills;
                }
                ++delta.fxs_bg_useful_hits;
            }
        } else {
            auto& ps = slots[std::size_t(idx)];
            if (ps.from_bg_fill && !ps.pending) {
                if (!ps.bg_hit_seen) {
                    ps.bg_hit_seen = true;
                    ++delta.fxs_bg_useful_fills;
                }
                ++delta.fxs_bg_useful_hits;
            }
        }
    }

    void fxs_record_bg_evict(bool is_lent, std::int32_t idx, ExpertDeliveryStats& delta) {
        if (is_lent) {
            auto& ls = lent_slots[std::size_t(idx)];
            if (ls.from_bg_fill && !ls.bg_hit_seen) { ++delta.fxs_bg_unused_evictions; }
            ls.from_bg_fill = false;
            ls.bg_hit_seen  = false;
            ++ls.generation;
        } else {
            auto& ps = slots[std::size_t(idx)];
            if (ps.from_bg_fill && !ps.pending && !ps.bg_hit_seen) {
                ++delta.fxs_bg_unused_evictions;
            }
            ps.from_bg_fill = false;
            ps.bg_hit_seen  = false;
            ++ps.generation;
        }
    }

    // Non-mutating peek of the coldest eligible SLRU victim (same order as fxs_pick_victim) to
    // score profitability without consuming fxs_host slots yet.
    [[nodiscard]] std::int32_t fxs_peek_victim(std::size_t active_li, std::uint32_t want_pool,
                                               const std::vector<std::int32_t>& picked,
                                               std::size_t& out_vl, std::int32_t& out_ve,
                                               bool& out_saw_busy,
                                               bool& out_no_host_slot) const {
        out_vl           = 0;
        out_ve           = -1;
        out_saw_busy     = false;
        out_no_host_slot = false;
        const auto scan  = [&](std::int32_t start) -> std::int32_t {
            for (std::int32_t uid = start; uid >= 0; uid = fxs_nodes[std::size_t(uid)].prev) {
                if (std::find(picked.begin(), picked.end(), uid) != picked.end()) { continue; }
                const bool is_lent = std::size_t(uid) >= slots.size();
                const std::int32_t idx =
                    is_lent ? uid - std::int32_t(slots.size()) : uid;
                std::int32_t vl = -1, ve = -1;
                if (is_lent) {
                    if (!per_bank || !bank_lent[std::uint32_t(idx) / per_bank]) { continue; }
                    vl = lent_slots[std::size_t(idx)].layer;
                    ve = lent_slots[std::size_t(idx)].expert;
                } else {
                    if (slots[std::size_t(idx)].pending ||
                        slots[std::size_t(idx)].pool != want_pool) {
                        continue;
                    }
                    vl = slots[std::size_t(idx)].layer;
                    ve = slots[std::size_t(idx)].expert;
                }
                if (vl < 0 || ve < 0) { continue; }
                if (std::size_t(vl) == active_li && call_routed[std::size_t(ve)]) {
                    out_saw_busy = true;
                    continue;
                }
                if (!fxs_expert_in_host(std::size_t(vl), ve)) {
                    const auto& stored =
                        is_lent ? lent_slots[std::size_t(idx)].stored_bytes
                                : slots[std::size_t(idx)].stored_bytes;
                    bool fits = true;
                    for (std::size_t b = 0; b < stored.size() && b < 2; ++b) {
                        if (!fxs_has_host_slot(stored[b], 0)) {
                            fits = false;
                            break;
                        }
                    }
                    if (!fits) {
                        out_no_host_slot = true;
                        continue;
                    }
                }
                out_vl = std::size_t(vl);
                out_ve = ve;
                return uid;
            }
            return -1;
        };
        const auto uid = scan(fxs_prob_tail);
        return uid >= 0 ? uid : scan(fxs_prot_tail);
    }

    // Records a repeated CPU-served host-resident miss into the bounded per-token candidate list.
    // Never evicts or reserves a slot on nomination.
    void fxs_nominate_bg_candidate(std::size_t li, std::int32_t e, std::uint32_t pairs,
                                   std::uint8_t misses, ExpertDeliveryStats& delta) {
        const auto& layer = layers[li];
        if (layer.slot_of[std::size_t(e)] >= 0 || layer.lent_of[std::size_t(e)] >= 0) {
            ++delta.fxs_bg_skip_resident;
            return;
        }
        if (fxs_is_bg_pending(li, e)) {
            ++delta.fxs_bg_skip_pending;
            return;
        }
        if (!fxs_expert_in_host(li, e)) {
            ++delta.fxs_bg_skip_no_host_slot;
            return;
        }
        for (auto& existing : fxs_bg_candidates) {
            if (existing.layer == li && existing.expert == e) {
                existing.pairs += pairs;
                existing.misses = misses;
                ++delta.fxs_bg_skip_duplicate;
                return;
            }
        }
        if (fxs_bg_candidates.size() < kMaxFxsBgCandidates) {
            fxs_bg_candidates.push_back({li, e, pairs, misses});
            return;
        }
        const float incoming = layer.fxs_recent_hits[std::size_t(e)];
        std::size_t worst    = 0;
        float worst_score =
            layers[fxs_bg_candidates[0].layer].fxs_recent_hits[std::size_t(fxs_bg_candidates[0].expert)];
        for (std::size_t i = 1; i < fxs_bg_candidates.size(); ++i) {
            const float sc =
                layers[fxs_bg_candidates[i].layer].fxs_recent_hits[std::size_t(fxs_bg_candidates[i].expert)];
            if (sc < worst_score) {
                worst_score = sc;
                worst       = i;
            }
        }
        if (incoming > worst_score) { fxs_bg_candidates[worst] = {li, e, pairs, misses}; }
        ++delta.fxs_bg_skip_budget;
    }

    // Runs at end-of-token inside serve() AFTER compute_cpu() and learn() and BEFORE
    // upload_tables() / finish(copies) / handshake->prepared(). Selects up to
    // fxs_bg_fills_per_token profitable host-resident promotion targets, isolates their target
    // free VRAM slots, evicts any non-busy SLRU victim now so upload_tables() clears its GPU
    // pointer before GPU resume, and queues victim D2H on fxs_d2h. Issues ZERO H2D copies here.
    void fxs_select_bg_fill(std::vector<std::int32_t>& fxs_picked, ExpertDeliveryStats& delta) {
        if (fxs_bg_candidates.empty()) { return; }
        fxs_commit_d2h(/*wait_all=*/false);
        auto candidates = std::move(fxs_bg_candidates);
        fxs_bg_candidates.clear();
        delta.fxs_bg_candidates += candidates.size();
        if (options.fxs_bg_fills_per_token == 0 || options.fxs_bg_fill_max_bytes == 0) {
            delta.fxs_bg_skip_budget += candidates.size();
            return;
        }
        if (!fxs_bg_queued.empty() || !fxs_bg_inflight.empty() || !fxs_rehyd_inflight.empty() ||
            !round_stream_idle()) {
            delta.fxs_bg_skip_rounds_busy += candidates.size();
            return;
        }
        struct Ranked {
            double net_benefit_us = 0.0;
            float cand_score      = 0.0f;
            FxsBgCandidate cand;
            std::uint32_t nb      = 0;
            std::uint64_t len[2]{};
            std::uint64_t pal[2]{};
            std::uint64_t off1    = 0;
            std::uint64_t total   = 0;
            double xfer_us        = 0.0;
            double cpu_save_us    = 0.0;
        };
        std::vector<Ranked> eligible;
        eligible.reserve(candidates.size());
        for (const auto& cand : candidates) {
            const auto& clayer = layers[cand.layer];
            if (clayer.slot_of[std::size_t(cand.expert)] >= 0 ||
                clayer.lent_of[std::size_t(cand.expert)] >= 0) {
                ++delta.fxs_bg_skip_resident;
                continue;
            }
            if (fxs_is_bg_pending(cand.layer, cand.expert)) {
                ++delta.fxs_bg_skip_pending;
                continue;
            }
            if (!fxs_expert_in_host(cand.layer, cand.expert)) {
                ++delta.fxs_bg_skip_no_host_slot;
                continue;
            }
            if (clayer.fxs_cpu_misses.empty() ||
                clayer.fxs_cpu_misses[std::size_t(cand.expert)] <
                    std::uint8_t(kFxsCpuPromoteMisses + 1)) {
                ++delta.fxs_bg_skip_one_off;
                continue;
            }
            const auto& blobs    = clayer.source.experts[std::size_t(cand.expert)];
            const std::size_t nb = blobs.size();
            if (nb == 0 || nb > 2) {
                ++delta.fxs_bg_skip_budget;
                continue;
            }
            std::uint64_t in_len[2]{}, in_pal[2]{};
            for (std::size_t b = 0; b < nb; ++b) {
                in_pal[b] = blobs[b].pal2_bytes;
                in_len[b] = in_pal[b] ? in_pal[b] : blobs[b].bytes;
            }
            const std::uint64_t in_off1  = nb > 1 ? aligned(in_len[0]) : 0;
            const std::uint64_t in_total = nb > 1 ? in_off1 + in_len[1] : in_len[0];
            const std::uint64_t slot_cap =
                std::min(pools[clayer.pool].slot_bytes, per_bank ? slot_bytes : pools[clayer.pool].slot_bytes);
            if (in_total == 0 || in_total > options.fxs_bg_fill_max_bytes ||
                (options.fxs_pal1_vram && nb == 2 && in_total > slot_cap)) {
                ++delta.fxs_bg_skip_budget;
                continue;
            }
            const double mb = double(in_total) / 1e6;
            const double xfer_us = split.copy_us(mb);
            // `rounds` runs clean simplex H2D during EOT slack without simultaneous demand D2H;
            // cap the EOT slack time model at simplex PCIe rate while scaling down on faster links.
            const double bg_xfer_us = std::min(xfer_us, 10.0 + 85.0 * mb);
            const double cpu_save_us =
                options.cpu.balance ? split.cpu_marginal_us(megabytes(cand.layer), 1)
                                    : split.cpu_us(megabytes(cand.layer), 1);
            if (eot_gap_samples == 0 || eot_gap_us < kFxsEotSlackMultiplier * bg_xfer_us) {
                ++delta.fxs_bg_skip_no_slack;
                continue;
            }
            const float cand_score = clayer.fxs_recent_hits[std::size_t(cand.expert)];
            const bool need_victim = fxs_free_vram_count(clayer.pool) <= fxs_reserve_target();
            float victim_score     = 0.0f;
            if (need_victim) {
                std::size_t vl       = 0;
                std::int32_t ve      = -1;
                bool saw_busy        = false;
                bool no_host_slot    = false;
                const auto v_uid     = fxs_peek_victim(call_layer, clayer.pool, fxs_picked, vl, ve,
                                                       saw_busy, no_host_slot);
                if (v_uid < 0) {
                    if (no_host_slot) {
                        ++delta.fxs_bg_skip_no_host_slot;
                    } else if (saw_busy) {
                        ++delta.fxs_bg_skip_busy_victim;
                    } else {
                        ++delta.fxs_bg_skip_unprofitable;
                    }
                    continue;
                }
                victim_score = layers[vl].fxs_recent_hits[std::size_t(ve)];
                if (cand_score < 1.5f || cand_score < 1.25f * victim_score + 0.5f) {
                    ++delta.fxs_bg_skip_unprofitable;
                    continue;
                }
            } else if (cand_score < 1.5f) {
                ++delta.fxs_bg_skip_unprofitable;
                continue;
            }
            // Background fills execute asynchronously in proven EOT slack on the side stream,
            // so charge residual bus/D2H contention (25%) rather than full critical-path H2D.
            const double net_benefit_us =
                (double(cand_score) - double(victim_score)) * cpu_save_us - 0.25 * xfer_us;
            if (options.cpu.balance && !(net_benefit_us > 0.0)) {
                ++delta.fxs_bg_skip_unprofitable;
                continue;
            }
            Ranked r;
            r.net_benefit_us = net_benefit_us;
            r.cand_score     = cand_score;
            r.cand           = cand;
            r.nb             = std::uint32_t(nb);
            r.len[0]         = in_len[0];
            r.len[1]         = in_len[1];
            r.pal[0]         = in_pal[0];
            r.pal[1]         = in_pal[1];
            r.off1           = in_off1;
            r.total          = in_total;
            r.xfer_us        = bg_xfer_us;
            r.cpu_save_us    = cpu_save_us;
            eligible.push_back(r);
        }
        if (eligible.empty()) { return; }
        std::sort(eligible.begin(), eligible.end(), [](const Ranked& a, const Ranked& b) {
            if (a.net_benefit_us != b.net_benefit_us) { return a.net_benefit_us > b.net_benefit_us; }
            if (a.cand_score != b.cand_score) { return a.cand_score > b.cand_score; }
            if (a.cand.misses != b.cand.misses) { return a.cand.misses > b.cand.misses; }
            if (a.cand.layer != b.cand.layer) { return a.cand.layer < b.cand.layer; }
            return a.cand.expert < b.cand.expert;
        });

        std::uint32_t selected       = 0;
        std::uint64_t selected_bytes = 0;
        double selected_xfer_us      = 0.0;
        for (const auto& item : eligible) {
            if (selected >= options.fxs_bg_fills_per_token ||
                selected_bytes + item.total > options.fxs_bg_fill_max_bytes) {
                ++delta.fxs_bg_skip_budget;
                continue;
            }
            if (selected > 0 && selected_xfer_us + item.xfer_us > 0.85 * eot_gap_us) {
                ++delta.fxs_bg_skip_no_slack;
                continue;
            }
            const auto& clayer = layers[item.cand.layer];
            if (clayer.slot_of[std::size_t(item.cand.expert)] >= 0 ||
                clayer.lent_of[std::size_t(item.cand.expert)] >= 0 ||
                !fxs_expert_in_host(item.cand.layer, item.cand.expert)) {
                ++delta.fxs_bg_skip_resident;
                continue;
            }
            if (fxs_free_vram_count(clayer.pool) <= 1) {
                ++delta.fxs_bg_skip_budget;
                continue;
            }
            // If taking one free VRAM slot dips below the reserve, isolate and evict one coldest
            // non-busy SLRU victim now so upload_tables() clears its GPU table entry before resume.
            if (fxs_free_vram_count(clayer.pool) <= fxs_reserve_target()) {
                std::int32_t h_dst[2]{-1, -1};
                const auto v_uid = fxs_pick_victim(call_layer, clayer.pool, fxs_picked, h_dst);
                if (v_uid < 0) {
                    ++delta.fxs_bg_skip_no_host_slot;
                    continue;
                }
                const bool v_lent = std::size_t(v_uid) >= slots.size();
                const std::int32_t v_idx =
                    v_lent ? v_uid - std::int32_t(slots.size()) : v_uid;
                const std::size_t vl = std::size_t(v_lent ? lent_slots[std::size_t(v_idx)].layer
                                                          : slots[std::size_t(v_idx)].layer);
                const std::int32_t ve =
                    v_lent ? lent_slots[std::size_t(v_idx)].expert : slots[std::size_t(v_idx)].expert;
                // Re-verify profitability against the actual chosen victim for 2nd+ items.
                const float v_score = layers[vl].fxs_recent_hits[std::size_t(ve)];
                const double net_us =
                    (double(item.cand_score) - double(v_score)) * item.cpu_save_us -
                    0.25 * item.xfer_us;
                if (item.cand_score < 1.25f * v_score + 0.5f ||
                    (options.cpu.balance && !(net_us > 0.0))) {
                    for (std::size_t b = 0; b < 2; ++b) { fxs_return_host_slot(h_dst[b]); }
                    ++delta.fxs_bg_skip_unprofitable;
                    continue;
                }
                fxs_picked.push_back(v_uid);
                slru_remove(v_uid);
                fxs_record_bg_evict(v_lent, v_idx, delta);
                const std::vector<std::uint64_t>* v_off = nullptr;
                const std::vector<std::uint64_t>* v_pal = nullptr;
                const std::vector<std::uint64_t>* v_len = nullptr;
                std::byte* v_base                       = nullptr;
                if (v_lent) {
                    auto& ls = lent_slots[std::size_t(v_idx)];
                    v_off    = &ls.blob_offset;
                    v_pal    = &ls.pal_bytes;
                    v_len    = &ls.stored_bytes;
                    v_base   = lent_base(v_idx);
                    point_nowhere(vl, ve);
                    ++delta.lent_evictions;
                } else {
                    auto& ps = slots[std::size_t(v_idx)];
                    v_off    = &ps.blob_offset;
                    v_pal    = &ps.pal_bytes;
                    v_len    = &ps.stored_bytes;
                    v_base   = slot_base(v_idx);
                    layers[vl].slot_of[std::size_t(ve)] = -1;
                    --layers[vl].cached;
                    point_nowhere(vl, ve);
                    ps.layer = ps.expert = -1;
                    ps.pending           = false;
                    ++delta.evictions;
                }
                if (h_dst[0] >= 0) {
                    const std::size_t vnb = v_len->size();
                    FxsPendingD2H pend;
                    pend.vram_is_lent = v_lent;
                    pend.vram_idx     = v_idx;
                    pend.layer        = vl;
                    pend.expert       = ve;
                    pend.blob_count   = std::uint32_t(vnb);
                    for (std::size_t b = 0; b < vnb && b < 2; ++b) {
                        const auto& hs = fxs_host->slots[std::size_t(h_dst[b])];
                        fxs_d2h_copies.push_back(
                            {hs.host, v_base + (*v_off)[b], std::size_t((*v_len)[b])});
                        delta.fxs_d2h_bytes += (*v_len)[b];
                        pend.host_slot[b] = h_dst[b];
                        pend.len[b]       = (*v_len)[b];
                        pend.pal[b]       = (*v_pal)[b];
                    }
                    fxs_d2h_pending.push_back(pend);
                    ++delta.fxs_swaps;
                } else {
                    fxs_push_free_vram(v_lent, v_idx);
                }
            }
            const auto [dst_is_lent, dst_idx] = fxs_pop_free_vram(clayer.pool);
            if (dst_idx < 0) {
                ++delta.fxs_bg_skip_budget;
                continue;
            }
            const std::uint64_t gen = fxs_bump_gen(dst_is_lent, dst_idx);
            FxsBgQueued q;
            q.layer       = item.cand.layer;
            q.expert      = item.cand.expert;
            q.dst_is_lent = dst_is_lent;
            q.dst_idx     = dst_idx;
            q.generation  = gen;
            q.nb          = item.nb;
            for (std::size_t b = 0; b < item.nb && b < 2; ++b) {
                q.h_src[b] = clayer.host_slot_of[std::size_t(q.expert) * item.nb + b];
                q.len[b]   = item.len[b];
                q.pal[b]   = item.pal[b];
            }
            q.off1  = item.off1;
            q.total = item.total;
            fxs_bg_queued.push_back(q);
            ++selected;
            selected_bytes += item.total;
            selected_xfer_us += item.xfer_us;
        }
        if (!fxs_d2h_copies.empty()) { fxs_issue_d2h(); }
        if (selected > 0) {
            set_free();
            set_fxs_bg_pending();
        }
    }

    void fxs_cancel_bg_queued(ExpertDeliveryStats* delta = nullptr) {
        if (fxs_bg_queued.empty()) { return; }
        for (const auto& q : fxs_bg_queued) {
            fxs_bump_gen(q.dst_is_lent, q.dst_idx);
            fxs_push_free_vram(q.dst_is_lent, q.dst_idx);
            if (delta) { ++delta->fxs_bg_cancelled; }
        }
        fxs_bg_queued.clear();
        set_free();
        set_fxs_bg_pending();
    }

    // Runs in post() after handshake->prepared(): issues async H2D copies of reserved FXS
    // background promotion targets on the `rounds` side stream only during proven EOT slack.
    // Source host slots remain owned in fxs_host until fxs_land_bg() observes completion.
    bool fxs_issue_bg_fill(std::uint32_t served, bool at_token_end, ExpertDeliveryStats& delta) {
        if (fxs_bg_queued.empty()) { return false; }
        if (!at_token_end || stopping.load(std::memory_order_acquire) ||
            handshake->pending(served).has_value() || !round_stream_idle()) {
            const std::uint64_t n = fxs_bg_queued.size();
            if (stopping.load(std::memory_order_acquire) || handshake->pending(served).has_value()) {
                delta.fxs_bg_skip_no_slack += n;
            } else {
                delta.fxs_bg_skip_rounds_busy += n;
            }
            fxs_cancel_bg_queued(&delta);
            return false;
        }
        auto items = std::move(fxs_bg_queued);
        fxs_bg_queued.clear();
        bool queue_restarted = false;
        bool issued_any      = false;
        for (const auto& q : items) {
            const auto& layer = layers[q.layer];
            bool valid = layer.slot_of[std::size_t(q.expert)] < 0 &&
                         layer.lent_of[std::size_t(q.expert)] < 0 &&
                         fxs_slot_gen(q.dst_is_lent, q.dst_idx) == q.generation &&
                         (!q.dst_is_lent ||
                          (per_bank > 0 && bank_lent[std::uint32_t(q.dst_idx) / per_bank]));
            for (std::uint32_t b = 0; valid && b < q.nb && b < 2; ++b) {
                const auto h = q.h_src[b];
                if (h < 0 || layer.host_slot_of[std::size_t(q.expert) * q.nb + b] != h) {
                    valid = false;
                }
            }
            if (!valid) {
                fxs_bump_gen(q.dst_is_lent, q.dst_idx);
                fxs_push_free_vram(q.dst_is_lent, q.dst_idx);
                ++delta.fxs_bg_cancelled;
                continue;
            }
            if (!queue_restarted) {
                if (auto* rq = queue_of(rounds)) { rq->restart_if_idle(); }
                queue_restarted = true;
            }
            std::byte* dst_base = q.dst_is_lent ? lent_base(q.dst_idx) : slot_base(q.dst_idx);
            const auto& pool    = pools[layer.pool];
            const auto& dst_off = q.dst_is_lent ? slot_offset : pool.offset;
            std::uint64_t bytes = 0;
            for (std::uint32_t b = 0; b < q.nb && b < 2; ++b) {
                const auto& hs      = fxs_host->slots[std::size_t(q.h_src[b])];
                const std::uint64_t off =
                    (options.fxs_pal1_vram && q.nb == 2) ? (b == 0 ? 0 : q.off1) : dst_off[b];
                transfer(rounds, dst_base + off, hs.host,
                         hs.device_alias ? hs.device_alias : hs.host, std::size_t(q.len[b]),
                         cudaMemcpyHostToDevice);
                bytes += q.len[b];
            }
            const cudaEvent_t done = take_event();
            record(done, rounds);
            fxs_bg_inflight.push_back({q, done});
            ++delta.fxs_bg_issued;
            delta.fxs_bg_copied_bytes += bytes;
            delta.copied_bytes += bytes;
            issued_any = true;
        }
        if (issued_any) {
            CUDA_CHECK(cudaEventRecord(rounds_idle_event, rounds));
            rounds_submitted = true;
        }
        set_free();
        set_fxs_bg_pending();
        return issued_any;
    }

    // Publishes completed asynchronous FXS background fills into VRAM tables and releases their
    // fxs_host source slots (only after the rounds completion event fires for matching generation).
    std::size_t fxs_land_bg(bool wait_all, std::optional<std::size_t> active_li,
                            ExpertDeliveryStats& delta) {
        if (fxs_bg_inflight.empty()) { return 0; }
        std::size_t landed_cnt = 0;
        for (auto it = fxs_bg_inflight.begin(); it != fxs_bg_inflight.end();) {
            const auto& q         = it->item;
            const bool demand_hit = active_li && q.layer == *active_li &&
                                    call_routed[std::size_t(q.expert)] != 0;
            if (it->landed) {
                if (wait_all || demand_hit) {
                    CUDA_CHECK(ninfer::wait_for_event(it->landed));
                } else {
                    const cudaError_t st = cudaEventQuery(it->landed);
                    if (st == cudaErrorNotReady) {
                        ++it;
                        continue;
                    }
                    CUDA_CHECK(st);
                }
                spare_events.push_back(it->landed);
            }
            auto& layer        = layers[q.layer];
            const bool can_pub = layer.slot_of[std::size_t(q.expert)] < 0 &&
                                 layer.lent_of[std::size_t(q.expert)] < 0 &&
                                 fxs_slot_gen(q.dst_is_lent, q.dst_idx) == q.generation &&
                                 (!q.dst_is_lent ||
                                  (per_bank > 0 && bank_lent[std::uint32_t(q.dst_idx) / per_bank]));
            if (can_pub) {
                auto& pool    = pool_of(q.layer);
                auto& dst_off = q.dst_is_lent ? lent_slots[std::size_t(q.dst_idx)].blob_offset
                                              : slots[std::size_t(q.dst_idx)].blob_offset;
                auto& dst_pal = q.dst_is_lent ? lent_slots[std::size_t(q.dst_idx)].pal_bytes
                                              : slots[std::size_t(q.dst_idx)].pal_bytes;
                auto& dst_len = q.dst_is_lent ? lent_slots[std::size_t(q.dst_idx)].stored_bytes
                                              : slots[std::size_t(q.dst_idx)].stored_bytes;
                auto& dst_wr  = q.dst_is_lent ? lent_slots[std::size_t(q.dst_idx)].written
                                              : slots[std::size_t(q.dst_idx)].written;
                if (options.fxs_pal1_vram && q.nb == 2) {
                    dst_off[0] = 0;
                    dst_off[1] = q.off1;
                    dst_pal[0] = q.pal[0];
                    dst_pal[1] = q.pal[1];
                    dst_len[0] = q.len[0];
                    dst_len[1] = q.len[1];
                    dst_wr[0]  = q.len[0];
                    dst_wr[1]  = q.len[1];
                } else {
                    dst_off = q.dst_is_lent ? slot_offset : pool.offset;
                    for (std::uint32_t b = 0; b < q.nb && b < dst_len.size(); ++b) {
                        dst_pal[b] = q.pal[b];
                        dst_len[b] = q.len[b];
                        dst_wr[b]  = q.len[b];
                    }
                }
                if (!q.dst_is_lent) {
                    occupy(q.dst_idx, q.layer, q.expert, false);
                    auto& ps        = slots[std::size_t(q.dst_idx)];
                    ps.from_bg_fill = true;
                    ps.bg_hit_seen  = false;
                    point_slot(q.layer, q.expert, q.dst_idx);
                    ++delta.admissions;
                } else {
                    auto& ls        = lent_slots[std::size_t(q.dst_idx)];
                    ls.from_bg_fill = true;
                    ls.bg_hit_seen  = false;
                    point_lent(q.layer, q.expert, q.dst_idx);
                    ++delta.lent_admissions;
                }
                if (!layer.fxs_cpu_misses.empty()) {
                    layer.fxs_cpu_misses[std::size_t(q.expert)] = 0;
                }
                slru_push_seg(fxs_uid(q.dst_is_lent, q.dst_idx), 1);
                slru_balance();
                // Release H2D source host slots now that the copy has provably landed.
                const std::size_t nb = layer.source.experts.front().size();
                for (std::uint32_t b = 0; b < q.nb && b < 2; ++b) {
                    const auto h          = q.h_src[b];
                    const std::size_t key = std::size_t(q.expert) * nb + std::size_t(b);
                    if (h >= 0 && layer.host_slot_of[key] == h) {
                        auto& blob         = layer.source.experts[std::size_t(q.expert)][b];
                        blob.extents       = blob.origin;
                        blob.pinned        = nullptr;
                        blob.pinned_device = nullptr;
                        blob.pinned_region = 0;
                        blob.pal2_bytes    = 0;
                        layer.host_slot_of[key] = -1;
                        fxs_return_host_slot(h);
                    }
                }
                ++delta.fxs_bg_completed;
                ++landed_cnt;
            } else {
                fxs_push_free_vram(q.dst_is_lent, q.dst_idx);
                ++delta.fxs_bg_cancelled;
            }
            it = fxs_bg_inflight.erase(it);
        }
        if (landed_cnt > 0) { set_free(); }
        set_fxs_bg_pending();
        return landed_cnt;
    }

    void fxs_cancel_bg(ExpertDeliveryStats& delta) {
        if (!options.fxs) { return; }
        fxs_bg_candidates.clear();
        fxs_cancel_bg_queued(&delta);
        if (!fxs_bg_inflight.empty()) {
            if (rounds) { finish(rounds); }
            (void)fxs_land_bg(/*wait_all=*/true, std::nullopt, delta);
        }
    }

    // Builds a hottest-first background rehydration schedule covering all currently SSD-only
    // experts up to the available persistent + lent VRAM slot budget. Non-blocking (< 0.3 ms).
    // Caller holds `mutex`.
    std::size_t fxs_start_async_rehydrate_locked(bool include_lent) {
        if (!options.fxs || !fxs_rehyd_files || !fxs_rehyd_ring || released || all_resident) {
            return 0;
        }
        {
            std::lock_guard rlock(fxs_rehyd_mu);
            if (!fxs_rehyd_jobs.empty() || fxs_rehyd_working || !fxs_rehyd_ready.empty()) {
                return 0;
            }
        }
        std::size_t avail_pers = 0;
        for (const auto& pool : pools) {
            const std::size_t keep = std::min<std::size_t>(fxs_reserve_target(), pool.count);
            if (pool.free.size() > keep) { avail_pers += pool.free.size() - keep; }
        }
        const std::size_t avail_lent = include_lent ? fxs_free_lent.size() : 0;
        const std::size_t budget = avail_pers + avail_lent;
        if (budget == 0) { return 0; }

        struct RankedTarget {
            double score   = 0.0;
            std::size_t li = 0;
            std::int32_t e = -1;
        };
        std::vector<RankedTarget> ranked;
        ranked.reserve(2560);
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const auto& layer = layers[li];
            for (std::size_t e = 0; e < layer.source.experts.size(); ++e) {
                if (layer.slot_of[e] >= 0 || layer.lent_of[e] >= 0 ||
                    fxs_expert_in_host(li, std::int32_t(e))) {
                    continue;
                }
                const bool inflight = std::any_of(
                    fxs_rehyd_inflight.begin(), fxs_rehyd_inflight.end(),
                    [&](const FxsRehydInflight& x) {
                        return x.item.li == li && x.item.e == std::int32_t(e);
                    });
                if (inflight) { continue; }
                const auto& blobs = layer.source.experts[e];
                if (blobs.empty() || blobs.size() > 2 ||
                    std::any_of(blobs.begin(), blobs.end(),
                                [](const ExpertBlob& b) { return b.extents.empty(); })) {
                    continue;
                }
                const double score =
                    double(layer.prompt_hits[e]) * 16.0 +
                    double(layer.total[e]) * 64.0 +
                    double(tier->count(li, std::int32_t(e))) * 1024.0;
                ranked.push_back({score, li, std::int32_t(e)});
            }
        }
        fxs_evicted_ssd.clear();
        if (ranked.empty()) { return 0; }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const RankedTarget& a, const RankedTarget& b) {
                             return a.score > b.score;
                         });
        if (ranked.size() > budget) { ranked.resize(budget); }

        std::deque<FxsRehydJob> jobs;
        for (const auto& t : ranked) {
            const auto& blobs = layers[t.li].source.experts[std::size_t(t.e)];
            FxsRehydJob job;
            job.li = t.li;
            job.e  = t.e;
            job.nb = std::uint32_t(blobs.size());
            for (std::size_t b = 0; b < blobs.size() && b < 2; ++b) {
                job.raw_bytes[b] = blobs[b].bytes;
                job.extents[b]   = blobs[b].extents;
            }
            jobs.push_back(std::move(job));
        }
        const std::size_t queued_n = jobs.size();
        {
            std::lock_guard rlock(fxs_rehyd_mu);
            ++fxs_rehyd_gen;
            fxs_rehyd_jobs = std::move(jobs);
        }
        fxs_rehyd_cv.notify_all();
        return queued_n;
    }

    // Lends any un-lent ping-pong banks back to FXS unified VRAM immediately and starts async
    // hottest-first background rehydration. Caller has quiesced delivery, bound device, and holds `mutex`.
    void fxs_lend_and_start_rehydrate_locked(bool include_lent) {
        if (!options.fxs || released || all_resident) { return; }
        bool lent_any = false;
        if (include_lent && per_bank > 0) {
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (!bank_lent[b]) {
                    lend_bank(int(b), /*lock_mutex=*/false);
                    lent_any = true;
                }
            }
            if (lent_any) { quiet_passes = 2; }
        }
        if (lent_any) {
            if (ranges_dirty) {
                transfer(copies, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                         cudaMemcpyHostToDevice);
                ranges_dirty = false;
            }
            upload_tables();
            finish(copies);
        }
        (void)fxs_start_async_rehydrate_locked(include_lent && any_lent());
    }

    // Drains any active or remaining FXS rehydration synchronously during `idle_rebalance()`.
    // Caller has quiesced delivery, bound device, and holds `mutex`.
    std::size_t fxs_drain_rehydrate_locked(bool include_lent) {
        if (!options.fxs || !files || released || all_resident) { return 0; }
        if (!fxs_rehyd_files || !fxs_rehyd_ring) { return fxs_rehydrate_vram(include_lent); }
        ExpertDeliveryStats delta;
        std::size_t restored = 0;
        for (int pass = 0; pass < 2; ++pass) {
            (void)fxs_start_async_rehydrate_locked(include_lent);
            for (;;) {
                fxs_check_rehyd_error();
                (void)fxs_issue_rehydrate(copies, 8, 8, include_lent, delta);
                restored += fxs_land_rehydrated(/*wait_all=*/false, std::nullopt, delta);
                bool done = false;
                bool has_ready = false;
                {
                    std::lock_guard rlock(fxs_rehyd_mu);
                    has_ready = !fxs_rehyd_ready.empty();
                    done = fxs_rehyd_jobs.empty() && !fxs_rehyd_working && !has_ready;
                }
                if (done) {
                    if (!fxs_rehyd_inflight.empty()) {
                        finish(copies);
                        restored += fxs_land_rehydrated(/*wait_all=*/true, std::nullopt, delta);
                    }
                    break;
                }
                if (!has_ready && fxs_rehyd_inflight.size() >= 8) {
                    finish(copies);
                    restored += fxs_land_rehydrated(/*wait_all=*/true, std::nullopt, delta);
                } else if (!has_ready) {
                    std::unique_lock rlock(fxs_rehyd_mu);
                    fxs_rehyd_cv.wait_for(rlock, std::chrono::microseconds(250), [&] {
                        return !fxs_rehyd_ready.empty() ||
                               (fxs_rehyd_jobs.empty() && !fxs_rehyd_working) ||
                               fxs_rehyd_err != nullptr;
                    });
                }
            }
        }
        if (ranges_dirty) {
            transfer(copies, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                     cudaMemcpyHostToDevice);
            ranges_dirty = false;
        }
        upload_tables();
        finish(copies);
        slru_balance();
        set_free();
        counters = counters + delta;
        return restored;
    }

    // Re-hydrates SSD-only experts (evicted by shrink_cache during wide prefill or displaced by
    // reclaim_bank) back into free VRAM slots in parallel batches (NVMe + multi-threaded PAL1).
    // Caller holds `mutex` and device binding, and delivery is quiesced.
    std::size_t fxs_rehydrate_vram(bool include_lent) {
        if (!options.fxs || !files) { return 0; }
        std::size_t avail_pers = 0;
        for (const auto& pool : pools) {
            const std::size_t keep = std::min<std::size_t>(fxs_reserve_target(), pool.count);
            if (pool.free.size() > keep) { avail_pers += pool.free.size() - keep; }
        }
        const std::size_t avail_lent = include_lent ? fxs_free_lent.size() : 0;
        const std::size_t budget = avail_pers + avail_lent;
        if (budget == 0) { return 0; }

        std::vector<unsigned char> seen(layers.size() * std::size_t(max_experts), 0);
        std::vector<std::pair<std::size_t, std::int32_t>> targets;
        targets.reserve(budget);
        const auto consider = [&](std::size_t li, std::int32_t e) {
            const std::size_t key = li * std::size_t(max_experts) + std::size_t(e);
            if (seen[key]) { return; }
            const auto& layer = layers[li];
            if (layer.slot_of[std::size_t(e)] >= 0 || layer.lent_of[std::size_t(e)] >= 0 ||
                fxs_expert_in_host(li, e)) {
                return;
            }
            const auto& blobs = layer.source.experts[std::size_t(e)];
            if (std::any_of(blobs.begin(), blobs.end(),
                            [](const ExpertBlob& b) { return b.extents.empty(); })) {
                return;
            }
            seen[key] = 1;
            targets.emplace_back(li, e);
        };
        for (const auto& [li, e] : fxs_evicted_ssd) { consider(li, e); }
        std::vector<std::pair<std::size_t, std::int32_t>> remaining_evicted;
        if (include_lent && targets.size() < budget) {
            std::vector<std::tuple<std::uint64_t, std::size_t, std::int32_t>> rest;
            for (std::size_t li = 0; li < layers.size(); ++li) {
                for (std::size_t e = 0; e < layers[li].source.experts.size(); ++e) {
                    const std::size_t key = li * std::size_t(max_experts) + e;
                    if (seen[key]) { continue; }
                    if (layers[li].slot_of[e] >= 0 || layers[li].lent_of[e] >= 0 ||
                        fxs_expert_in_host(li, std::int32_t(e))) {
                        continue;
                    }
                    rest.emplace_back(layers[li].total[e], li, std::int32_t(e));
                }
            }
            std::stable_sort(rest.begin(), rest.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            for (const auto& [cnt, li, e] : rest) {
                if (targets.size() >= budget) { break; }
                consider(li, e);
            }
        }
        if (targets.empty()) {
            fxs_evicted_ssd.clear();
            return 0;
        }
        if (targets.size() > budget) {
            for (std::size_t i = budget; i < targets.size(); ++i) {
                remaining_evicted.push_back(targets[i]);
            }
            targets.resize(budget);
        }
        fxs_evicted_ssd = std::move(remaining_evicted);

        ExpertDeliveryStats delta;
        std::size_t restored = 0;
        if (options.fxs_pal1_vram && fxs_stage) {
            constexpr std::size_t kBatch = 16;
            struct EncodedItem {
                bool ok = false;
                std::size_t li = 0;
                std::int32_t e = -1;
                std::uint64_t len[2]{}, pal[2]{}, off1 = 0, total = 0;
                bool use_raw[2]{};
            };
            const std::size_t max_raw0 = fxs_raw_buf[0].size(), max_raw1 = fxs_raw_buf[1].size();
            const std::size_t max_wire0 = fxs_wire_buf[0].size(), max_wire1 = fxs_wire_buf[1].size();
            std::vector<std::uint8_t> raw_pool(kBatch * (max_raw0 + max_raw1));
            std::vector<std::uint8_t> wire_pool(kBatch * (max_wire0 + max_wire1));
            auto raw_at = [&](std::size_t i, std::size_t b) {
                return raw_pool.data() + i * (max_raw0 + max_raw1) + (b ? max_raw0 : 0);
            };
            auto wire_at = [&](std::size_t i, std::size_t b) {
                return wire_pool.data() + i * (max_wire0 + max_wire1) + (b ? max_wire0 : 0);
            };
            for (std::size_t base = 0; base < targets.size(); base += kBatch) {
                const std::size_t cnt = std::min(kBatch, targets.size() - base);
                std::vector<FileRead> reads;
                reads.reserve(cnt * 4);
                for (std::size_t i = 0; i < cnt; ++i) {
                    const auto [li, e] = targets[base + i];
                    const auto& blobs = layers[li].source.experts[std::size_t(e)];
                    for (std::size_t b = 0; b < 2; ++b) {
                        std::uint64_t at = 0;
                        for (const auto& ex : blobs[b].extents) {
                            reads.push_back({ex.file, ex.offset,
                                             {raw_at(i, b) + at, std::size_t(ex.bytes)}});
                            at += ex.bytes;
                            delta.read_bytes += ex.bytes;
                        }
                    }
                }
                read_now(reads);
                std::vector<EncodedItem> items(cnt);
                const std::size_t workers = std::min<std::size_t>(4, cnt);
                auto encode_slice = [&](std::size_t tid) {
                    for (std::size_t i = tid; i < cnt; i += workers) {
                        const auto [li, e] = targets[base + i];
                        const auto& blobs = layers[li].source.experts[std::size_t(e)];
                        auto& it = items[i];
                        it.li = li;
                        it.e  = e;
                        for (std::size_t b = 0; b < 2; ++b) {
                            const auto rb = std::uint32_t(blobs[b].bytes);
                            bool keep_raw = !mxfp4_pal2_codable(rb);
                            std::uint32_t enc = 0;
                            if (!keep_raw) {
                                enc = mxfp4_pal1_encode(raw_at(i, b), rb, wire_at(i, b));
                                const auto hdr =
                                    enc ? mxfp4_pal1_header_fast(wire_at(i, b), enc, rb)
                                        : std::optional<Mxfp4Pal1Header>{};
                                if (!hdr || (hdr->flags & kMxfp4Pal1FlagRaw) != 0 || enc >= rb) {
                                    keep_raw = true;
                                }
                            }
                            it.use_raw[b] = keep_raw;
                            it.len[b]     = keep_raw ? rb : enc;
                            it.pal[b]     = keep_raw ? 0 : enc;
                        }
                        it.off1  = aligned(it.len[0]);
                        it.total = it.off1 + it.len[1];
                        it.ok    = true;
                    }
                };
                if (workers > 1) {
                    std::vector<std::jthread> ths;
                    ths.reserve(workers - 1);
                    for (std::size_t t = 1; t < workers; ++t) { ths.emplace_back(encode_slice, t); }
                    encode_slice(0);
                } else {
                    encode_slice(0);
                }
                for (std::size_t i = 0; i < cnt; ++i) {
                    const auto& it = items[i];
                    if (!it.ok) { continue; }
                    auto& pool = pool_of(it.li);
                    const std::size_t keep = std::min<std::size_t>(fxs_reserve_target(), pool.count);
                    bool dst_is_lent = false;
                    std::int32_t dst_idx = -1;
                    if (pool.free.size() > keep) {
                        dst_idx = pool.free.back();
                        pool.free.pop_back();
                    } else if (include_lent && !fxs_free_lent.empty()) {
                        dst_is_lent = true;
                        dst_idx = fxs_free_lent.back();
                        fxs_free_lent.pop_back();
                    } else {
                        continue;
                    }
                    const std::uint64_t slot_cap = dst_is_lent ? slot_bytes : pool.slot_bytes;
                    if (it.total > slot_cap) {
                        fxs_push_free_vram(dst_is_lent, dst_idx);
                        continue;
                    }
                    const int sidx = fxs_stage_idx;
                    fxs_stage_idx  = 1 - fxs_stage_idx;
                    CUDA_CHECK(ninfer::wait_for_event(fxs_staged[sidx]));
                    auto* stg = static_cast<std::byte*>(fxs_stage->data()) +
                                std::uint64_t(sidx) * fxs_stage_half;
                    std::memcpy(stg, it.use_raw[0] ? raw_at(i, 0) : wire_at(i, 0),
                                std::size_t(it.len[0]));
                    std::memcpy(stg + it.off1, it.use_raw[1] ? raw_at(i, 1) : wire_at(i, 1),
                                std::size_t(it.len[1]));
                    std::byte* dst_base = dst_is_lent ? lent_base(dst_idx) : slot_base(dst_idx);
                    transfer(copies, dst_base, stg, std::size_t(it.total), cudaMemcpyHostToDevice);
                    record(fxs_staged[sidx], copies);
                    delta.copied_bytes += it.total;
                    auto& dst_off = dst_is_lent ? lent_slots[std::size_t(dst_idx)].blob_offset
                                                : slots[std::size_t(dst_idx)].blob_offset;
                    auto& dst_pal = dst_is_lent ? lent_slots[std::size_t(dst_idx)].pal_bytes
                                                : slots[std::size_t(dst_idx)].pal_bytes;
                    auto& dst_len = dst_is_lent ? lent_slots[std::size_t(dst_idx)].stored_bytes
                                                : slots[std::size_t(dst_idx)].stored_bytes;
                    auto& dst_wr  = dst_is_lent ? lent_slots[std::size_t(dst_idx)].written
                                                : slots[std::size_t(dst_idx)].written;
                    dst_off[0] = 0;
                    dst_off[1] = it.off1;
                    dst_pal[0] = it.pal[0];
                    dst_pal[1] = it.pal[1];
                    dst_len[0] = it.len[0];
                    dst_len[1] = it.len[1];
                    dst_wr[0]  = it.len[0];
                    dst_wr[1]  = it.len[1];
                    if (!dst_is_lent) {
                        occupy(dst_idx, it.li, it.e, false);
                        point_slot(it.li, it.e, dst_idx);
                        ++delta.admissions;
                        slru_push_seg(fxs_uid(false, dst_idx), 2);
                    } else {
                        point_lent(it.li, it.e, dst_idx);
                        ++delta.lent_admissions;
                        slru_push_seg(fxs_uid(true, dst_idx), 1);
                    }
                    ++restored;
                }
            }
        } else {
            for (const auto& [li, e] : targets) {
                auto& pool = pool_of(li);
                const std::size_t keep = std::min<std::size_t>(fxs_reserve_target(), pool.count);
                bool dst_is_lent = false;
                std::int32_t dst_idx = -1;
                if (pool.free.size() > keep) {
                    dst_idx = pool.free.back();
                    pool.free.pop_back();
                } else if (include_lent && !fxs_free_lent.empty()) {
                    dst_is_lent = true;
                    dst_idx = fxs_free_lent.back();
                    fxs_free_lent.pop_back();
                } else {
                    continue;
                }
                const auto& blobs = layers[li].source.experts[std::size_t(e)];
                std::byte* dst_base = dst_is_lent ? lent_base(dst_idx) : slot_base(dst_idx);
                auto& dst_off = dst_is_lent ? lent_slots[std::size_t(dst_idx)].blob_offset
                                            : slots[std::size_t(dst_idx)].blob_offset;
                auto& dst_pal = dst_is_lent ? lent_slots[std::size_t(dst_idx)].pal_bytes
                                            : slots[std::size_t(dst_idx)].pal_bytes;
                auto& dst_len = dst_is_lent ? lent_slots[std::size_t(dst_idx)].stored_bytes
                                            : slots[std::size_t(dst_idx)].stored_bytes;
                auto& dst_wr  = dst_is_lent ? lent_slots[std::size_t(dst_idx)].written
                                            : slots[std::size_t(dst_idx)].written;
                dst_off = dst_is_lent ? slot_offset : pool.offset;
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    const auto& blob = blobs[b];
                    dst_pal[b] = blob.pal2_bytes;
                    dst_len[b] = blob.pal2_bytes ? blob.pal2_bytes : blob.bytes;
                    add_piece(dst_base + dst_off[b], blob, tier_key_of(li, e, b));
                    dst_wr[b] = dst_len[b];
                }
                if (!dst_is_lent) {
                    occupy(dst_idx, li, e, false);
                    point_slot(li, e, dst_idx);
                    ++delta.admissions;
                    slru_push_seg(fxs_uid(false, dst_idx), 2);
                } else {
                    point_lent(li, e, dst_idx);
                    ++delta.lent_admissions;
                    slru_push_seg(fxs_uid(true, dst_idx), 1);
                }
                ++restored;
            }
            flush_pieces(delta, copies);
        }
        if (ranges_dirty) {
            transfer(copies, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                     cudaMemcpyHostToDevice);
            ranges_dirty = false;
        }
        upload_tables();
        finish(copies);
        slru_balance();
        set_free();
        counters = counters + delta;
        return restored;
    }

    void fxs_log_residency() const {
        std::size_t tot_vram = 0, tot_cache = 0, tot_lent = 0, tot_host = 0, tot_both = 0,
                    tot_ssd = 0, tot_all = 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const auto& layer = layers[li];
            const std::size_t n = layer.source.experts.size();
            std::size_t c = 0, l = 0, h = 0, both = 0, ssd = 0;
            for (std::size_t e = 0; e < n; ++e) {
                const bool in_c = layer.slot_of[e] >= 0;
                const bool in_l = layer.lent_of[e] >= 0;
                const bool in_v = in_c || in_l;
                const auto& blobs = layer.source.experts[e];
                const bool in_h = std::all_of(blobs.begin(), blobs.end(),
                                              [](const ExpertBlob& b) { return b.pinned != nullptr; });
                c += in_c;
                l += in_l;
                h += in_h;
                both += (in_v && in_h);
                ssd += (!in_v && !in_h);
            }
            const std::size_t v = c + l;
            tot_vram += v;
            tot_cache += c;
            tot_lent += l;
            tot_host += h;
            tot_both += both;
            tot_ssd += ssd;
            tot_all += n;
            std::fprintf(stderr,
                         "expert delivery: layer %zu: vram %zu (cache %zu lent %zu) host %zu "
                         "both %zu ssd_only %zu / %zu\n",
                         li, v, c, l, h, both, ssd, n);
        }
        std::size_t free_vram = fxs_free_lent.size();
        for (const auto& pool : pools) { free_vram += pool.free.size(); }
        const std::size_t free_host =
            fxs_host ? (fxs_host->free_slots[0].size() + fxs_host->free_slots[1].size()) : 0;
        std::fprintf(stderr,
                     "expert delivery: residency summary: vram %zu (cache %zu lent %zu) host %zu "
                     "both %zu ssd_only %zu / %zu (free_vram %zu free_host %zu)\n",
                     tot_vram, tot_cache, tot_lent, tot_host, tot_both, tot_ssd, tot_all,
                     free_vram, free_host);
    }

    // Lends bank k: nothing points into its layout any more, and its zeroed bytes hold free slots.
    // The served call's split read every such entry as a miss, and earlier calls' consumers are done.
    void lend_bank(int k, bool lock_mutex = true) {
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (std::size_t e = 0; e < layers[li].bank_of.size(); ++e) {
                if (layers[li].bank_of[e] == k) { point_nowhere(li, std::int32_t(e)); }
            }
        }
        bank_state[std::size_t(k)].layer = -1;
        std::fill(bank_state[std::size_t(k)].valid.begin(), bank_state[std::size_t(k)].valid.end(), 0);
        std::fill(bank_state[std::size_t(k)].pal_bytes.begin(),
                  bank_state[std::size_t(k)].pal_bytes.end(), 0);
        zero(copies, banks[std::size_t(k)].p, banks[std::size_t(k)].bytes);
        // The segments of one copy kernel launch run in no order: the call's misses may enter the
        // bank's slots, so its zeros launch first.
        launch(copies);
        for (std::uint32_t i = 0; i < per_bank; ++i) {
            const auto l = std::int32_t(std::size_t(k) * per_bank + i);
            auto& slot = lent_slots[std::size_t(l)];
            slot.layer = slot.expert = -1;
            std::fill(slot.written.begin(), slot.written.end(), 0);
            slot.blob_offset = slot_offset;
            std::fill(slot.pal_bytes.begin(), slot.pal_bytes.end(), 0);
            std::fill(slot.stored_bytes.begin(), slot.stored_bytes.end(), 0);
            if (options.fxs) {
                slru_remove(fxs_uid(true, l));
                fxs_free_lent.push_back(l);
            }
        }
        bank_lent[std::size_t(k)] = 1;
        auto* ranges = static_cast<std::uintptr_t*>(host_ranges->data());
        ranges[2 * k]     = reinterpret_cast<std::uintptr_t>(banks[std::size_t(k)].p);
        ranges[2 * k + 1] = ranges[2 * k] + std::uint64_t(per_bank) * slot_bytes;
        ranges_dirty = true;
        if (lock_mutex) { set_lent_count(); }
        else { set_lent_count_locked(); }
    }

    // A wide call takes bank k back: the experts of its slots leave (the call read their entries
    // as misses).
    void reclaim_bank(int k, ExpertDeliveryStats& delta) {
        const auto lo = std::int32_t(std::size_t(k) * per_bank);
        const auto hi = std::int32_t(std::size_t(k + 1) * per_bank);
        if (options.fxs) {
            fxs_free_lent.erase(
                std::remove_if(fxs_free_lent.begin(), fxs_free_lent.end(),
                               [&](std::int32_t l) { return l >= lo && l < hi; }),
                fxs_free_lent.end());
        }
        for (std::uint32_t i = 0; i < per_bank; ++i) {
            const auto l = lo + std::int32_t(i);
            if (options.fxs) {
                slru_remove(fxs_uid(true, l));
                fxs_record_bg_evict(true, l, delta);
            }
            const auto& slot = lent_slots[std::size_t(l)];
            if (slot.layer < 0) { continue; }
            point_nowhere(std::size_t(slot.layer), slot.expert);
            ++delta.lent_evictions;
        }
        bank_lent[std::size_t(k)] = 0;
        auto* ranges = static_cast<std::uintptr_t*>(host_ranges->data());
        ranges[2 * k] = ranges[2 * k + 1] = 0;
        ranges_dirty = true;
        set_lent_count();
    }

    void set_lent_count_locked() {
        std::uint32_t lent = 0;
        for (const auto flag : bank_lent) { lent += flag ? per_bank : 0; }
        allocation.lent_slots = lent;
    }

    void set_lent_count() {
        std::lock_guard lock(mutex);
        set_lent_count_locked();
    }

    [[nodiscard]] bool any_lent() const {
        return std::any_of(bank_lent.begin(), bank_lent.end(), [](unsigned char flag) { return flag != 0; });
    }

    // The lent slot a narrow call of layer li fills next, other than those it took (`taken`): a
    // free one, else the least routed expert (the tier's counts, then the oldest use) that the call
    // does not route, the lower slot first among equals. -1: none. A call's misses take them one
    // by one; nothing they change moves another slot's place in this order.
    [[nodiscard]] bool expert_in_host_ram(std::size_t li, std::int32_t e) const noexcept {
        if (!on_file(layers[li].source.experts[std::size_t(e)])) { return true; }
        return host_cache != nullptr && host_cache->contains(li, e);
    }

    void abort_host_stages() noexcept {
        if (!host_cache) {
            host_stage_pending.clear();
            return;
        }
        for (const auto& entry : host_stage_pending) {
            if (entry.rem > 0) { host_cache->stage_abort(entry.hslot); }
        }
        host_stage_pending.clear();
    }

    void complete_host_stage_blob(std::int32_t hslot) noexcept {
        if (!host_cache || hslot < 0) { return; }
        for (std::size_t i = 0; i < host_stage_pending.size(); ++i) {
            if (host_stage_pending[i].hslot == hslot && host_stage_pending[i].rem > 0) {
                if (--host_stage_pending[i].rem == 0) {
                    host_cache->stage_commit(hslot, host_stage_pending[i].force_main);
                    host_stage_pending[i] = host_stage_pending.back();
                    host_stage_pending.pop_back();
                }
                return;
            }
        }
    }

    // Adapter over the prefetch slots' pin counts for the portable rollback helpers in
    // core/expert_prefetch_pins.h. Those helpers take the pin lock exactly once, so a rollback
    // running inside a pf_mu scope can never re-enter it.
    struct PfPinTable {
        Impl& owner;
        std::mutex& mutex() { return owner.pf_mu; }
        std::uint32_t& count(std::int16_t slot) {
            static std::uint32_t sink = 0;
            if (slot < 0 || std::size_t(slot) >= kPfRingSlots) { return sink; }
            return owner.pf_slots[std::size_t(slot)].pin_count;
        }
    };
    [[nodiscard]] PfPinTable pf_pin_table() { return PfPinTable{*this}; }

    void release_pf_pins(std::vector<std::int16_t>& pins) noexcept {
        if (pins.empty()) { return; }
        auto table = pf_pin_table();
        transport::release_pin_registrations(table, pins);
    }

    void unpin_gpu_pref_host(GpuPrefBank& bank) {
        if (host_cache && !bank.host_pins.empty()) {
            for (const std::int32_t hs : bank.host_pins) { host_cache->unpin_pref(hs); }
        }
        bank.host_pins.clear();
    }

    [[nodiscard]] bool xport_decode_piece(const Piece& piece, XportReadId& out) const {
        out = {};
        if (!xport_track_enabled || piece.stored || piece.tier_key == ~0ULL) { return false; }
        const std::uint64_t tk = piece.tier_key;
        const std::uint32_t blob = std::uint32_t(tk & 0xffULL);
        const std::uint32_t expert = std::uint32_t((tk >> 8) & 0xffffffULL);
        const std::uint32_t li = std::uint32_t(tk >> 32);
        if (li >= layers.size() || expert >= layers[li].source.experts.size() ||
            blob >= layers[li].source.experts[expert].size()) {
            return false;
        }
        transport::TransferKey key;
        key.request = xport_request;
        key.layer = li;
        key.expert = expert;
        key.projection = transport::blob_projection(xport_layouts[li], blob);
        // A stable destination identity: which kind, which index, which generation. A slot
        // re-admitted for a smaller blob keeps its address but advances its generation, so the
        // zero tail of the larger earlier blob must be queued before anything reads it.
        transport::DestinationRef dest;
        const std::int32_t s = layers[li].slot_of[expert];
        const std::int32_t l = layers[li].lent_of[expert];
        if (s >= 0 && std::size_t(s) < slots.size()) {
            dest.kind = transport::DestinationKind::Slot;
            dest.index = std::uint32_t(s);
            dest.generation = slots[std::size_t(s)].generation;
        } else if (l >= 0 && std::size_t(l) < lent_slots.size()) {
            dest.kind = transport::DestinationKind::Lent;
            dest.index = std::uint32_t(l);
            dest.generation = lent_slots[std::size_t(l)].generation;
        } else if (decode_scratch_mode && piece.scratch_bank >= 0 && piece.scratch_slot >= 0 &&
                   xport_request > 0) {
            // Decode mini-bank scratch slots are single-writer per flush and retired before bank
            // reuse. Encoding (bank_id, scratch_slot) with generation = xport_request gives every
            // scratch projection a unique, auditable split-ready identity.
            dest.kind = transport::DestinationKind::Scratch;
            dest.index = (std::uint32_t(piece.scratch_bank) << 24) |
                         (std::uint32_t(piece.scratch_slot) & 0x00ffffffU);
            dest.generation = xport_request;
        } else {
            // A bank/untagged-scratch/promoted destination has no stable generation here. It is
            // tracked for accounting only and never published as split-ready.
            dest.kind = decode_scratch_mode ? transport::DestinationKind::Scratch
                                             : transport::DestinationKind::Bank;
            dest.index = expert;
            dest.generation = 0;
        }
        key.generation = dest.generation;
        out.key = key;
        out.destination = dest;
        out.blob = blob;
        out.valid = true;
        out.split_ok = transport::destination_split_eligible(dest);
        return true;
    }

    // Device work attribution. Every queued copy, zero tail and visibility upload that touches a
    // destination must be noted before that destination is sealed, otherwise a fence recorded
    // earlier would claim readiness for bytes it does not cover.
    void xport_note_work(const transport::TransferKey& key, std::uint64_t bytes,
                         transport::DeviceWorkKind kind) {
        if (bytes == 0) { return; }
        if (!xport_tracker.note_device_work(key, bytes, kind)) {
            ++xport_unsealed_work;
        }
    }

    // Queues any remaining declared zero tails for this destination on the flush stream once and
    // notes them as padding work via the shared portable helper.
    void xport_queue_key_zeroes(const transport::TransferKey& key) {
        (void)transport::queue_projection_zero_tails(
            xport_tracker, xport_key_zeroes, key,
            [&](void* target, std::uint64_t bytes) {
                zero(xport_flush_stream, target, static_cast<std::size_t>(bytes));
            },
            [&]() { ++xport_unsealed_work; });
    }

    // Ordered visibility: the lent-range block and every dirty address table are uploaded on the
    // same ordered stream before any projection fence, and a generation is marked uploaded only
    // when its update was actually queued.
    void xport_upload_visibility(cudaStream_t stream) {
        XportClassGuard ig(*this, transport::TrafficClass::Internal);
        if (ranges_dirty) {
            transfer(stream, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                     cudaMemcpyHostToDevice);
            ranges_dirty = false;
            ++xport_range_generation_counter;
            for (std::size_t li = 0; li < layers.size(); ++li) {
                xport_range_generation[li] = xport_range_generation_counter;
                xport_tracker.mark_range_visibility(std::uint32_t(li), xport_range_generation[li]);
            }
        } else {
            for (std::size_t li = 0; li < layers.size(); ++li) {
                xport_tracker.mark_range_visibility(std::uint32_t(li), xport_range_generation[li]);
            }
        }
        upload_tables();
        for (std::size_t li = 0; li < layers.size(); ++li) {
            xport_tracker.mark_table_uploaded(std::uint32_t(li), xport_table_generation[li]);
        }
    }

    // A prefetch join is only useful once demand actually consumed and validated its bytes.
    void xport_resolve_joins() {
        for (const auto& join : xport_pending_joins) {
            bool declared = false, ready = true;
            for (const auto& key : xport_pending_projections) {
                if (key.layer != join.layer || key.expert != join.expert) { continue; }
                declared = true;
                const auto st = xport_tracker.state(key);
                if (!st.host_ready || st.failed || st.cancelled) { ready = false; }
            }
            if (!declared) {
                // The prefetch completed physically but no demand projection ever used it: the
                // bytes were displaced, not consumed. That is not a failed join.
                xport_acct.record_prefetch_unused(join.bytes);
                continue;
            }
            if (ready && join.served_by_prefetch) {
                // Demand validated bytes that really came from the prefetched slot.
                xport_acct.record_prefetch_consumed(join.bytes, join.arrived, !join.arrived);
                continue;
            }
            // Either the join fell back to a cold read (the projection still completes, but not
            // from prefetched bytes) or it never validated: never count it as useful.
            xport_acct.record_prefetch_join_failed(join.bytes);
            ++xport_joined_fallbacks;
        }
        xport_pending_joins.clear();
    }

    // Records the ordered fence for one already-sealed projection. Returns true only when an
    // ordered fence was recorded and published; false means whole-expert fallback.
    bool xport_fence_one(const transport::TransferKey& key) {
        const auto st = xport_tracker.state(key);
        if (!st.sealed || st.device_submitted) { return false; }
        // A destination without a stable generation is tracked for accounting only: T2 must
        // never receive a split-ready event for it.
        if (!transport::destination_split_eligible(st.destination)) { return false; }
        if (!xport_split_ready || !xport_fence_allowed || xport_ready_stream == nullptr) {
            return false;
        }
        std::lock_guard lk(xport_fence_mu);
        if (xport_fence_table.size() >= xport_event_cap) {
            // The event budget is exhausted: fall back to whole-expert readiness explicitly
            // instead of silently dropping a projection T2 might wait for.
            ++xport_fence_cap_hits;
            ++xport_whole_fallbacks;
            return false;
        }
        if (xport_events.free.empty()) {
            // Never call cudaEventCreateWithFlags here: creating a CUDA event while a captured
            // graph waits for host delivery deadlocks on the CUDA driver lock (f46e2d5df).
            // Fall back cleanly to whole-expert readiness instead.
            ++xport_fence_cap_hits;
            ++xport_whole_fallbacks;
            return false;
        }
        const auto event = xport_events.free.back();
        xport_events.free.pop_back();
        if (cudaEventRecord(event, xport_ready_stream) != cudaSuccess) {
            (void)cudaGetLastError();
            xport_events.free.push_back(event);
            ++xport_fence_errors;
            ++xport_whole_fallbacks;
            return false;
        }
        const std::uint64_t fence = xport_next_fence++;
        if (!xport_tracker.mark_device_submitted(key, fence)) {
            xport_events.free.push_back(event);
            ++xport_whole_fallbacks;
            return false;
        }
        if (xport_fence_table.publish(fence, reinterpret_cast<std::uint64_t>(event)) !=
            transport::FenceTable::Insert::Ok) {
            xport_events.free.push_back(event);
            ++xport_whole_fallbacks;
            return false;
        }
        xport_fences.emplace_back(fence, event);
        xport_fences_pending.fetch_add(1, std::memory_order_release);
        return true;
    }

    // Called from the real per-read and per-copy producer callbacks: drives the shared portable
    // early-seal sequence (pre-padding eligibility -> queue declared zero tails once + record
    // padding -> recheck projection_sealable -> seal -> record ordered fence).
    void xport_try_seal(const transport::TransferKey& key) {
        const auto outcome = transport::try_early_seal_projection(
            xport_tracker, xport_key_zeroes, key, xport_fence_allowed,
            [&](void* target, std::uint64_t bytes) {
                zero(xport_flush_stream, target, static_cast<std::size_t>(bytes));
            },
            [&](const transport::TransferKey& k) { return xport_fence_one(k); },
            [&]() { ++xport_unsealed_work; });
        if (outcome == transport::EarlySealOutcome::SealedAndFenced) {
            ++xport_early_seals;
        }
    }

    // Fence ownership: the producer records one ordered event per sealed, host-ready projection
    // after all of that destination's device work is queued. It never records an event from a
    // completion callback.
    void xport_seal_and_fence() {
        const std::size_t n = xport_pending_projections.size();
        for (std::size_t i = 0; i < n; ++i) {
            const auto& key = xport_pending_projections[i];
            const auto st = xport_tracker.state(key);
            if (!st.declared) { continue; }
            if (st.failed || st.cancelled || !st.host_ready) {
                // No valid completion exists for this projection: T2 must keep whole-expert
                // readiness rather than wait for an event that can never be published.
                ++xport_whole_fallbacks;
                continue;
            }
            if (st.sealed) { continue; }
            if (!xport_tracker.seal_device_work(key)) {
                ++xport_whole_fallbacks;
                continue;
            }
            (void)xport_fence_one(key);
            continue;
        }
        xport_pending_projections.clear();
    }


    void xport_on_ready(const transport::ProjectionReadyEvent& ev) {
        // Accounting only. No CUDA call and no shared-state mutation may happen from a completion
        // callback: the fence is recorded by the owning producer at the seal point.
        xport_acct.record_projection_ready(ev.device_ready, ev.ready_ns);
    }

    void xport_poll_fences() {
        if (xport_fences_pending.load(std::memory_order_acquire) == 0) { return; }
        std::lock_guard lk(xport_fence_mu);
        if (xport_fences.empty()) {
            xport_fences_pending.store(0, std::memory_order_release);
            return;
        }
        xport_poll_signalled.clear();
        xport_poll_failed.clear();
        auto& signalled = xport_poll_signalled;
        auto& failed = xport_poll_failed;
        xport_fence_table.poll(
            [](std::uint64_t handle) {
                const auto status = cudaEventQuery(reinterpret_cast<cudaEvent_t>(handle));
                if (status == cudaSuccess) { return transport::FenceTable::Query::Signalled; }
                if (status == cudaErrorNotReady) { return transport::FenceTable::Query::Pending; }
                (void)cudaGetLastError();
                return transport::FenceTable::Query::Error;
            },
            signalled, failed);
        for (const auto id : signalled) {
            xport_tracker.mark_fence_signaled(id, transport::monotonic_ns());
            for (auto it = xport_fences.begin(); it != xport_fences.end(); ++it) {
                if (it->first != id) { continue; }
                std::uint64_t handle = 0;
                xport_fence_table.retire(id, &handle);
                xport_events.free.push_back(it->second);
                xport_fences.erase(it);
                break;
            }
        }
        for (const auto id : failed) {
            // A fence whose query failed can never be shown signalled: retire it and fall back to
            // whole-expert readiness instead of leaving T2 waiting on an event that cannot fire.
            ++xport_fence_errors;
            ++xport_whole_fallbacks;
            for (auto it = xport_fences.begin(); it != xport_fences.end(); ++it) {
                if (it->first != id) { continue; }
                std::uint64_t handle = 0;
                xport_fence_table.retire(id, &handle);
                xport_events.free.push_back(it->second);
                xport_fences.erase(it);
                break;
            }
        }
        xport_fences_pending.store(xport_fences.size(), std::memory_order_release);
    }

    void xport_clear_fences() noexcept {
        std::lock_guard lk(xport_fence_mu);
        xport_fence_table.shutdown();
        (void)xport_fence_table.drain(); // FenceEvents owns all handles until teardown.
        xport_fences.clear();
        xport_fences_pending.store(0, std::memory_order_release);
    }

    [[nodiscard]] transport::AccountingSnapshot xport_snapshot() const {
        return xport_acct.snapshot();
    }

    void clear_gpu_prefetch() {
        bool any = false;
        for (int b = 0; b < 2; ++b) {
            if (gpu_pref[b].target_li >= 0 || gpu_pref[b].event_recorded) { any = true; }
        }
        if (any) { finish(la_stream()); }
        for (int b = 0; b < 2; ++b) {
            if (replay_) {
                std::vector<std::int32_t> ids;
                for (const auto& entry : gpu_pref[b].entries) { ids.push_back(entry.exp); }
                replay_->event(replay_capture::kGpuReady, replay_route_call_id_,
                               gpu_pref[b].target_li >= 0
                                   ? static_cast<std::uint32_t>(gpu_pref[b].target_li) : 0,
                               static_cast<std::uint32_t>(b),
                               {replay_capture::Field::S("op", "clear"),
                                replay_capture::Field::I("target_li", gpu_pref[b].target_li),
                                replay_capture::Field::U("entries", ids.size()),
                                replay_capture::Field::B("ids", ids.data(),
                                                         ids.size() * sizeof(ids.front()))});
            }
            gpu_pref[b].target_li = -1;
            gpu_pref[b].has_post = false;
            gpu_pref[b].event_recorded = false;
            gpu_pref[b].entries.clear();
            release_pf_pins(gpu_pref[b].pf_pins);
            unpin_gpu_pref_host(gpu_pref[b]);
        }
    }

    [[nodiscard]] static float decode_fp16_weight(std::uint16_t h) noexcept {
        const std::uint32_t sign = std::uint32_t(h & 0x8000U) << 16;
        const std::uint32_t exp  = (h >> 10) & 0x1FU;
        const std::uint32_t mant = h & 0x03FFU;
        if (exp == 0) {
            if (mant == 0) { return 0.0F; }
            const float v = std::ldexp(float(mant), -24);
            return sign ? -v : v;
        }
        const std::uint32_t bits =
            (exp == 31) ? (sign | 0x7F800000U | (mant << 13))
                        : (sign | ((exp + 112U) << 23) | (mant << 13));
        float w = 0.0F;
        std::memcpy(&w, &bits, sizeof(w));
        return w;
    }

    void pf_worker_loop() {
#if defined(__linux__)
        if (pin_threads) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpu_pf, &set);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
        }
#endif
        std::uint32_t last_seq = 0;
        auto active_until = std::chrono::steady_clock::now();
        std::vector<std::pair<std::size_t, std::int32_t>> cand_near;
        std::vector<std::pair<std::size_t, std::int32_t>> cand_far;
        std::vector<std::pair<std::size_t, std::int32_t>> cand;
        cand_near.reserve(32);
        cand_far.reserve(32);
        cand.reserve(32);
        std::vector<std::int16_t> alloc_slots;
        alloc_slots.reserve(32);
        std::vector<QueuedFileRead> sub_reads;
        std::vector<std::int16_t> parent_slot;
        std::vector<std::uint32_t> remaining;
        std::vector<std::uint64_t> gate_ids;
        std::vector<transport::TransportAccounting::ReadTicket> sub_tickets;
        std::vector<bool> sub_reported;

        while (!pf_stop.load(std::memory_order_acquire)) {
            if (!la_ring_host) { break; }
            std::uint32_t lat = la_ring_host->latest_seq;
            if (lat == last_seq) {
                const auto now = std::chrono::steady_clock::now();
                if (now < active_until) {
                    for (int sp = 0; sp < 128 && (lat = la_ring_host->latest_seq) == last_seq; ++sp) {
                        spin_hint();
                    }
                    if (lat == last_seq) { std::this_thread::yield(); }
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(40));
                }
                continue;
            }
            active_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            // Always track the live frontier: if behind by > 6 slots, jump to the latest 4 slots!
            if (la_nvme_k_pre1 == 0 && la_nvme_k_post1 == 0 && la_nvme_k_pre2 == 0 &&
                la_nvme_k_pre3 == 0) {
                last_seq = lat;
                continue;
            }
            // Demand-priority yield: never compete head-of-line against active demand reads
            // on DRAM-less BG6 / SN850. Issue NVMe prefetch cleanly during idle non_s windows.
            if (demand_io_active.load(std::memory_order_acquire)) {
                spin_hint();
                continue;
            }
            if (lat - last_seq > 8U) { last_seq = lat - 4U; }
            cand_near.clear();
            cand_far.clear();
            bool has_dfly_non_s_burst = false;
            const std::int32_t cur_li = serve_cur_li.load(std::memory_order_acquire);
            for (std::uint32_t seq = lat; seq != last_seq; --seq) {
                const auto& sl = la_ring_host->slots[seq & (kExpertLookaheadRingSize - 1U)];
                if (sl.seq != seq) { continue; }
                const std::uint32_t tli  = sl.target_li;
                const std::uint32_t cnt  = std::min<std::uint32_t>(sl.count, kExpertLookaheadMaxIds);
                const std::uint32_t toks = sl.tokens;
                const std::uint32_t kind = sl.kind;
                std::int32_t local_ids[kExpertLookaheadMaxIds];
                std::uint16_t local_scores[kExpertLookaheadMaxIds];
                const bool local_has_scores = (sl.has_scores != 0);
                for (std::uint32_t i = 0; i < cnt; ++i) {
                    local_ids[i] = sl.ids[i];
                    local_scores[i] = local_has_scores ? sl.score_fp16[i] : 0U;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (sl.seq != seq || tli >= layers.size()) { continue; }
                replay_ring("pf_worker", seq, sl, cur_li);
                if (cur_li >= 0 && int(tli) <= cur_li && (cur_li - int(tli)) < 20) { continue; }
                // Accept multi-token pre-verify lookahead (L+2/L+3, toks>=4) during DFly non_s
                // windows while honoring explicit NINFER_LA_NVME_PRE2=0 on per-layer single-token LA.
                const bool wide_pre_dfly = (toks >= 4U);
                std::uint32_t cap = (kind == kLookaheadPostL1) ? la_nvme_k_post1
                                  : (kind == kLookaheadPreL1)  ? la_nvme_k_pre1
                                  : (kind == kLookaheadPreL2)  ? (la_nvme_k_pre2 > 0 ? la_nvme_k_pre2 : (wide_pre_dfly ? la_nvme_k_pre1 : 0U))
                                                               : (la_nvme_k_pre3 > 0 ? la_nvme_k_pre3 : (wide_pre_dfly ? la_nvme_k_pre1 : 0U));
                if (wide_pre_dfly && (kind == kLookaheadPreL2 || kind == kLookaheadPreL3) && cap > 0U) {
                    has_dfly_non_s_burst = true;
                    cap = std::min<std::uint32_t>(cap * 2U, 4U);
                } else if (kind == kLookaheadPreL2 && la_nvme_k_pre2 > 0U) {
                    has_dfly_non_s_burst = true;
                }
                if (cap == 0) { continue; }
                // Rank-major cutoffs across tokens (supports multi-token PRE_DFLY_LA up to T=24..32):
                const std::uint32_t rcut = (kind == kLookaheadPreL1)  ? 4U
                                         : (kind == kLookaheadPostL1) ? 6U : 8U;
                const std::uint32_t hi_cnt = std::min<std::uint32_t>(cnt, std::max<std::uint32_t>(1U, toks) * rcut);
                auto& dst_vec = (kind == kLookaheadPreL2 || kind == kLookaheadPreL3) ? cand_far : cand_near;
                std::uint8_t seen[512]{};
                std::uint32_t added = 0;
                const bool use_min_w = local_has_scores && (la_nvme_min_w > 0.0F);
                for (std::uint32_t i = 0; i < hi_cnt && added < cap; ++i) {
                    const int e = local_ids[i];
                    if (e < 0 || e >= int(max_experts) || seen[e]) { continue; }
                    seen[e] = 1;
                    if (local_has_scores) {
                        const float w = decode_fp16_weight(local_scores[i]);
                        if (std::isfinite(w)) {
                            pf_nvme_score_cnt_ctr.fetch_add(1, std::memory_order_relaxed);
                            if (w > 0.0F) {
                                pf_nvme_score_sum_milli_ctr.fetch_add(
                                    std::uint64_t(double(w) * 1000.0), std::memory_order_relaxed);
                            }
                            float cur_min = pf_nvme_score_min_ctr.load(std::memory_order_relaxed);
                            while (w < cur_min && !pf_nvme_score_min_ctr.compare_exchange_weak(
                                                      cur_min, w, std::memory_order_relaxed)) {}
                            float cur_max = pf_nvme_score_max_ctr.load(std::memory_order_relaxed);
                            while (w > cur_max && !pf_nvme_score_max_ctr.compare_exchange_weak(
                                                      cur_max, w, std::memory_order_relaxed)) {}
                        }
                        if (use_min_w && !(w >= la_nvme_min_w)) {
                            pf_nvme_filtered_low_w_ctr.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    }
                    const std::size_t key = std::size_t(tli) * max_experts + std::size_t(e);
                    if (vram_present && vram_present[key].load(std::memory_order_relaxed)) { continue; }
                    if (host_cache && host_cache->contains_concurrent(tli, e)) { continue; }
                    if (!on_file(layers[tli].source.experts[std::size_t(e)])) { continue; }
                    dst_vec.emplace_back(std::size_t(tli), e);
                    ++added;
                }
            }
            last_seq = lat;
            cand.clear();
            // Prioritize immediate L+1 candidates first, then fill with L+2.
            // When weight-gated (NINFER_LA_NVME_MIN_W > 0) or NINFER_LA_NVME_MAX_BATCH is set,
            // allow >=2 high-confidence candidates so both NVMe drives stay fed without flooding.
            const std::size_t default_batch =
                (mirror_is_full && has_dfly_non_s_burst) ? 4U : 2U;
            const std::size_t kMaxPfBatch =
                la_nvme_max_batch > 0U ? std::size_t(la_nvme_max_batch) : default_batch;
            for (const auto& kv : cand_near) {
                if (cand.size() >= kMaxPfBatch) { break; }
                cand.push_back(kv);
            }
            for (const auto& kv : cand_far) {
                if (cand.size() >= kMaxPfBatch) { break; }
                cand.push_back(kv);
            }
            if (cand.empty()) { continue; }

            alloc_slots.clear();
            gate_ids.clear();
            std::vector<std::int32_t> old_hslots_to_unpin;
            for (const auto& [tli, e] : cand) {
                const auto& blobs = layers[tli].source.experts[std::size_t(e)];
                if (blobs.size() > 2) { continue; }
                bool ok = true;
                std::uint64_t total_bytes = 0;
                std::uint32_t prefixes[HostExpertCache::kMaxBlobs]{};
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    if (blobs[b].pinned || blobs[b].stored_bytes || blobs[b].pal2_bytes ||
                        blobs[b].extents.size() != 1 || blobs[b].extents[0].bytes != blobs[b].bytes) {
                        ok = false; break;
                    }
                    prefixes[b] = std::uint32_t(blobs[b].extents[0].offset & 4095ULL);
                    total_bytes += blobs[b].bytes;
                }
                if (!ok) { continue; }
                std::int32_t staged_hslot = -1;
                if (pf_direct_host && host_cache) {
                    staged_hslot = host_cache->stage_begin(
                        tli, e, std::span<const std::uint32_t>(prefixes, blobs.size()),
                        /*bypass_gate=*/false);
                    if (staged_hslot < 0) { continue; }
                }
                bool keep_staged = false;
                {
                    std::lock_guard lk(pf_mu);
                    const std::size_t key = tli * max_experts + std::size_t(e);
                    if (pf_map[key] < 0) {
                        const std::int32_t cur_li_now = serve_cur_li.load(std::memory_order_acquire);
                        std::int16_t picked = -1;
                        for (int pass = 0; pass < 2 && picked < 0; ++pass) {
                            for (std::size_t tries = 0; tries < kPfRingSlots; ++tries) {
                                const std::size_t idx = (pf_cursor + tries) % kPfRingSlots;
                                auto& ps = pf_slots[idx];
                                if (ps.pin_count > 0 || ps.state.load(std::memory_order_relaxed) == 1) { continue; }
                                const int n_layers_i = int(layers.size());
                                const bool protect_wrap =
                                    (cur_li_now >= 0 && n_layers_i > 0 &&
                                     (ps.li == (cur_li_now + 1) % n_layers_i ||
                                      ps.li == (cur_li_now + 2) % n_layers_i));
                                if (pass == 0 && ps.li >= 0 && cur_li_now >= 0 &&
                                    (ps.li == cur_li_now || ps.li == cur_li_now + 1 ||
                                     ps.li == cur_li_now + 2 || protect_wrap)) {
                                    continue;
                                }
                                picked = std::int16_t(idx);
                                pf_cursor = (idx + 1) % kPfRingSlots;
                                break;
                            }
                        }
                        if (picked >= 0) {
                            auto& ps = pf_slots[std::size_t(picked)];
                            const std::uint64_t now_ns = transport::monotonic_ns();
                            const std::uint64_t gid =
                                (std::uint64_t(tli) << 16) | std::uint64_t(std::uint16_t(e));
                            bool verdict_ok = true;
                            if (xport_enabled) {
                                const auto verdict = xport_pf_gate.evaluate(
                                    gid, ps.generation + 1,
                                    static_cast<std::uint32_t>(
                                        std::min<std::uint64_t>(total_bytes, 0xffffffffULL)),
                                    now_ns, now_ns);
                                verdict_ok = (verdict == transport::PrefetchVerdict::Issue);
                            }
                            if (verdict_ok) {
                                if (ps.li >= 0 && ps.exp >= 0) {
                                    const std::size_t old_k =
                                        std::size_t(ps.li) * max_experts + std::size_t(ps.exp);
                                    if (pf_map[old_k] == picked) { pf_map[old_k] = -1; }
                                    if (ps.state.load(std::memory_order_relaxed) == 2 &&
                                        !ps.outcome_counted && ps.valid_bytes > 0) {
                                        xport_acct.record_prefetch_unused(ps.valid_bytes);
                                    }
                                }
                                if (ps.hslot >= 0) {
                                    old_hslots_to_unpin.push_back(ps.hslot);
                                    ps.hslot = -1;
                                }
                                ps.li = std::int32_t(tli);
                                ps.exp = e;
                                ps.hslot = staged_hslot;
                                ps.nb = std::uint32_t(blobs.size());
                                for (std::size_t b = 0; b < blobs.size(); ++b) {
                                    ps.bytes[b] = blobs[b].bytes;
                                    ps.pfx[b]   = prefixes[b];
                                }
                                ps.valid_bytes = total_bytes;
                                ps.outcome_counted = false;
                                ++ps.generation;
                                ps.deadline_ns = pf_deadline_us
                                    ? now_ns + pf_deadline_us * 1000ULL
                                    : 0;
                                ps.state.store(1, std::memory_order_release);
                                pf_map[key] = picked;
                                alloc_slots.push_back(picked);
                                gate_ids.push_back(xport_enabled ? gid : 0);
                                keep_staged = true;
                            }
                        }
                    }
                }
                if (staged_hslot >= 0 && !keep_staged) {
                    host_cache->stage_abort(staged_hslot);
                }
            }
            for (const std::int32_t old_h : old_hslots_to_unpin) {
                if (host_cache) { host_cache->unpin_pref(old_h); }
            }
            if (alloc_slots.empty()) { continue; }

            // Build dual-NVMe zero-copy O_DIRECT reads for all allocated slots.
            sub_reads.clear();
            parent_slot.clear();
            remaining.assign(alloc_slots.size(), 0);
            sub_tickets.clear();
            sub_reported.clear();
            std::vector<std::uint8_t> sub_drive;
            std::vector<std::uint8_t> sub_inflight;
            std::vector<std::size_t> expert_begin(alloc_slots.size(), 0);
            std::vector<std::size_t> expert_end(alloc_slots.size(), 0);
            const auto built_ns = transport::monotonic_ns();
            const double bw0 = std::max(5.0e8, drive_bw_ewma[0].load(std::memory_order_relaxed));
            const double bw1 = std::max(5.0e8, drive_bw_ewma[1].load(std::memory_order_relaxed));
            std::uint64_t pf_load[2] = {
                drive_inflight_bytes[0].load(std::memory_order_relaxed),
                drive_inflight_bytes[1].load(std::memory_order_relaxed),
            };
            for (std::size_t idx = 0; idx < alloc_slots.size(); ++idx) {
                expert_begin[idx] = sub_reads.size();
                const auto s = alloc_slots[idx];
                auto& ps = pf_slots[std::size_t(s)];
                const auto& blobs = layers[std::size_t(ps.li)].source.experts[std::size_t(ps.exp)];
                const int record_drive = packed_record_drive(blobs, pf_load, bw0, bw1);
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    const auto& ex = blobs[b].extents[0];
                    auto* dst_base = (pf_direct_host && host_cache && ps.hslot >= 0)
                        ? host_cache->stage_buf(ps.hslot, b)
                        : reinterpret_cast<std::uint8_t*>(ps.base + ps.off[b]);
                    const std::size_t dcap = (pf_direct_host && host_cache && ps.hslot >= 0)
                        ? host_cache->blob_cap(ps.hslot, b)
                        : ps.cap[b];
                    const std::uint64_t orig_aligned = ex.offset & ~4095ULL;
                    const std::size_t total = std::size_t(ex.bytes);
                    const std::size_t base_file = artifact_files ? (ex.file % artifact_files) : ex.file;
                    if (mirror_is_full && artifact_files != 0) {
                        const double t0 = double(pf_load[0] + total) / bw0;
                        const double t1 = double(pf_load[1] + total) / bw1;
                        const std::uint8_t drive = record_drive >= 0
                            ? static_cast<std::uint8_t>(record_drive)
                            : (tail_latency_aware_mirror ? 1U : ((t1 < t0) ? 1U : 0U));
                        pf_load[drive] += total;
                        const std::size_t c_file = base_file + artifact_files * drive;
                        const std::size_t need = (ps.pfx[b] + total + 4095ULL) & ~4095ULL;
                        std::uint8_t* c_dbuf = (need <= dcap) ? dst_base : nullptr;
                        QueuedFileRead q;
                        q.file = c_file;
                        q.offset = ex.offset;
                        q.destination = std::span<std::uint8_t>(dst_base + ps.pfx[b], total);
                        q.sector_aligned = true;
                        q.direct_buf = c_dbuf;
                        q.direct_cap = c_dbuf ? need : 0;
                        q.priority = 0;
                        sub_reads.push_back(q);
                        parent_slot.push_back(std::int16_t(idx));
                        sub_drive.push_back(drive);
                        sub_inflight.push_back(0);
                        ++remaining[idx];
                        sub_tickets.push_back({});
                        sub_reported.push_back(false);
                    } else {
                        std::size_t done = 0;
                        while (done < total) {
                            const std::uint64_t c_off = ex.offset + done;
                            std::uint64_t max_len = artifact_files
                                ? std::min<std::uint64_t>(total - done, expert_mirror_run_remaining(c_off))
                                : std::uint64_t(total - done);
                            if (cold_subchunk_bytes > 0 && max_len > cold_subchunk_bytes) {
                                max_len = cold_subchunk_bytes;
                            }
                            const std::size_t c_len = std::size_t(max_len);
                            const std::uint8_t drive = artifact_files
                                ? static_cast<std::uint8_t>(expert_mirror_copy(c_off))
                                : std::uint8_t(0);
                            const std::size_t c_file = artifact_files
                                ? (base_file + artifact_files * drive)
                                : base_file;
                            const std::uint64_t c_aligned = c_off & ~4095ULL;
                            const std::uint64_t delta_b = c_aligned - orig_aligned;
                            const std::size_t c_pfx = std::size_t(c_off & 4095ULL);
                            const std::size_t need = (c_pfx + c_len + 4095ULL) & ~4095ULL;
                            std::uint8_t* c_dbuf = (delta_b + need <= dcap) ? (dst_base + delta_b) : nullptr;
                            QueuedFileRead q;
                            q.file = c_file;
                            q.offset = c_off;
                            q.destination = std::span<std::uint8_t>(
                                dst_base + ps.pfx[b] + done, c_len);
                            q.sector_aligned = true;
                            q.direct_buf = c_dbuf;
                            q.direct_cap = c_dbuf ? need : 0;
                            q.priority = 0;
                            sub_reads.push_back(q);
                            parent_slot.push_back(std::int16_t(idx));
                            sub_drive.push_back(drive);
                            sub_inflight.push_back(0);
                            ++remaining[idx];
                            sub_tickets.push_back({});
                            sub_reported.push_back(false);
                            done += c_len;
                        }
                    }
                }
                expert_end[idx] = sub_reads.size();
            }
            pf_nvme_issued_ctr.fetch_add(alloc_slots.size(), std::memory_order_relaxed);
            std::vector<std::uint64_t> slot_success(alloc_slots.size(), 0);
            std::vector<bool> slot_failed(alloc_slots.size(), false);
            std::vector<bool> slot_cancelled(alloc_slots.size(), false);
            std::vector<bool> slot_committed(alloc_slots.size(), false);
            auto release_pf_inflight = [&](std::size_t gi) {
                if (gi < sub_inflight.size() && sub_inflight[gi]) {
                    sub_inflight[gi] = 0;
                    const std::uint8_t d = sub_drive[gi] < 2U ? sub_drive[gi] : std::uint8_t(0);
                    drive_inflight_bytes[d].fetch_sub(sub_reads[gi].destination.size(),
                                                      std::memory_order_relaxed);
                }
            };
            auto submit_range = [&](std::size_t at, std::size_t end) -> bool {
                if (at >= end) { return true; }
                std::vector<QueuedFileRead> group(sub_reads.begin() + std::ptrdiff_t(at),
                                                  sub_reads.begin() + std::ptrdiff_t(end));
                const auto issue_ns = transport::monotonic_ns();
                for (std::size_t i = at; i < end; ++i) {
                    const std::uint8_t d = sub_drive[i] < 2U ? sub_drive[i] : std::uint8_t(0);
                    drive_inflight_bytes[d].fetch_add(sub_reads[i].destination.size(),
                                                      std::memory_order_relaxed);
                    sub_inflight[i] = 1;
                    if (xport_enabled) {
                        transport::PhysicalRead pr{};
                        pr.file = sub_reads[i].file;
                        pr.base_file = artifact_files ? sub_reads[i].file % artifact_files
                                                      : sub_reads[i].file;
                        pr.offset = sub_reads[i].offset;
                        pr.bytes = sub_reads[i].destination.size();
                        pr.physical_offset = sub_reads[i].offset & ~4095ULL;
                        pr.prefix = static_cast<std::uint32_t>(sub_reads[i].offset & 4095ULL);
                        pr.cover_bytes = sub_reads[i].direct_buf != nullptr
                            ? direct_cover(sub_reads[i].offset,
                                           sub_reads[i].destination.size())
                            : sub_reads[i].destination.size();
                        pr.drive = d;
                        sub_tickets[i] = xport_acct.begin_read(
                            transport::TrafficClass::Prefetch, pr, built_ns);
                        xport_acct.submit_read(sub_tickets[i], issue_ns);
                    }
                }
                try {
                    pf_queue->read(
                        group,
                        [&](std::size_t local) {
                            const std::size_t gi = at + local;
                            const std::size_t p_idx = std::size_t(parent_slot[gi]);
                            if (remaining[p_idx] > 0 && --remaining[p_idx] == 0 &&
                                !slot_failed[p_idx]) {
                                auto& ps = pf_slots[std::size_t(alloc_slots[p_idx])];
                                if (pf_direct_host && host_cache && ps.hslot >= 0 &&
                                    !slot_committed[p_idx]) {
                                    const std::int32_t committed =
                                        host_cache->stage_commit_pinned(ps.hslot, /*force_main=*/false);
                                    if (committed >= 0) {
                                        ps.hslot = committed;
                                        slot_committed[p_idx] = true;
                                        ps.state.store(2, std::memory_order_release);
                                    } else {
                                        ps.hslot = -1;
                                        slot_failed[p_idx] = true;
                                    }
                                } else {
                                    ps.state.store(2, std::memory_order_release);
                                }
                            }
                        },
                        [&](const QueuedReadResult& res) {
                            const std::size_t gi = at + res.index;
                            if (gi >= sub_reported.size() || sub_reported[gi]) { return; }
                            sub_reported[gi] = true;
                            release_pf_inflight(gi);
                            const std::size_t p_idx = std::size_t(parent_slot[gi]);
                            const auto& q = sub_reads[gi];
                            const std::uint64_t prefix = res.direct ? (q.offset & 4095ULL) : 0;
                            std::uint64_t logical = 0;
                            if (res.error == 0) {
                                logical = res.bytes_read > prefix
                                    ? std::min<std::uint64_t>(q.destination.size(),
                                                              res.bytes_read - prefix)
                                    : 0;
                            }
                            const auto now = transport::monotonic_ns();
                            if (xport_enabled) {
                                transport::TransportAccounting::ReadResult ar;
                                ar.bytes_returned = res.bytes_read;
                                ar.cover_returned = res.bytes_read;
                                ar.bytes_validated = res.error == 0 ? logical : 0;
                                ar.cover_validated = res.error == 0 ? res.bytes_read : 0;
                                ar.failed = res.error != 0;
                                ar.cancelled = res.fate == QueuedReadFate::Cancelled;
                                ar.retried = res.attempts > 1;
                                ar.exact_cover = res.bytes_read == q.destination.size();
                                ar.tail_short = res.error == 0 &&
                                                res.bytes_read < q.destination.size();
                                ar.completed_ns = now;
                                xport_acct.complete_read(sub_tickets[gi], ar);
                            }
                            if (res.error != 0) {
                                if (!slot_committed[p_idx]) { slot_failed[p_idx] = true; }
                            } else {
                                slot_success[p_idx] += logical;
                                pf_nvme_read_bytes_ctr.fetch_add(logical, std::memory_order_relaxed);
                            }
                        },
                        [&](std::size_t local) {
                            const std::size_t gi = at + local;
                            if (!xport_enabled || gi >= sub_tickets.size()) { return; }
                            xport_acct.accept_read(sub_tickets[gi], transport::monotonic_ns());
                        });
                } catch (...) {
                    const auto now = transport::monotonic_ns();
                    for (std::size_t i = at; i < end; ++i) {
                        release_pf_inflight(i);
                        const std::size_t p_idx = std::size_t(parent_slot[i]);
                        if (!slot_committed[p_idx]) { slot_failed[p_idx] = true; }
                        if (sub_reported[i]) { continue; }
                        sub_reported[i] = true;
                        if (xport_enabled) {
                            xport_acct.complete_read(sub_tickets[i], 0, 0, true, false,
                                                     false, now);
                        }
                    }
                    return false;
                }
                return true;
            };
            if (!xport_enabled) {
                (void)submit_range(0, sub_reads.size());
            } else {
                for (std::size_t idx = 0; idx < alloc_slots.size(); ++idx) {
                    const bool stop_all = pf_stop.load(std::memory_order_acquire) ||
                                          xport_pf_gate.demand_active();
                    if (stop_all) {
                        for (std::size_t j = idx; j < alloc_slots.size(); ++j) {
                            slot_cancelled[j] = true;
                        }
                        break;
                    }
                    const auto now_ns = transport::monotonic_ns();
                    const auto& ps = pf_slots[std::size_t(alloc_slots[idx])];
                    if (ps.deadline_ns && now_ns >= ps.deadline_ns) {
                        slot_cancelled[idx] = true;
                        continue;
                    }
                    if (!submit_range(expert_begin[idx], expert_end[idx])) {
                        for (std::size_t j = idx + 1; j < alloc_slots.size(); ++j) {
                            slot_cancelled[j] = true;
                        }
                        break;
                    }
                }
            }
            std::vector<std::uint64_t> remaining_bytes(alloc_slots.size(), 0);
            std::vector<std::uint64_t> slot_bytes_snap(alloc_slots.size(), 0);
            std::vector<bool> gate_used(alloc_slots.size(), false);
            std::vector<bool> slot_done(alloc_slots.size(), false);
            std::vector<std::int32_t> failed_hslots_to_abort;
            std::vector<std::int32_t> failed_hslots_to_unpin;
            for (std::size_t idx = 0; idx < alloc_slots.size(); ++idx) {
                slot_done[idx] = slot_committed[idx] ||
                    (!slot_failed[idx] && !slot_cancelled[idx] && remaining[idx] == 0);
                if (slot_done[idx] && pf_direct_host && host_cache && !slot_committed[idx]) {
                    auto& ps = pf_slots[std::size_t(alloc_slots[idx])];
                    if (ps.hslot >= 0) {
                        const std::int32_t committed =
                            host_cache->stage_commit_pinned(ps.hslot, /*force_main=*/false);
                        if (committed >= 0) {
                            ps.hslot = committed;
                            slot_committed[idx] = true;
                        } else {
                            ps.hslot = -1;
                            slot_failed[idx] = true;
                            slot_done[idx] = false;
                        }
                    }
                }
            }
            {
                std::lock_guard lk(pf_mu);
                for (std::size_t idx = 0; idx < alloc_slots.size(); ++idx) {
                    auto& ps = pf_slots[std::size_t(alloc_slots[idx])];
                    slot_bytes_snap[idx] = ps.valid_bytes;
                    remaining_bytes[idx] = ps.valid_bytes > slot_success[idx]
                        ? ps.valid_bytes - slot_success[idx] : 0;
                    gate_used[idx] = ps.outcome_counted;
                    if (slot_done[idx]) {
                        ps.state.store(2, std::memory_order_release);
                    } else {
                        if (ps.li >= 0 && ps.exp >= 0) {
                            const std::size_t k =
                                std::size_t(ps.li) * max_experts + std::size_t(ps.exp);
                            if (pf_map[k] == alloc_slots[idx]) { pf_map[k] = -1; }
                        }
                        if (ps.hslot >= 0) {
                            if (slot_committed[idx]) { failed_hslots_to_unpin.push_back(ps.hslot); }
                            else { failed_hslots_to_abort.push_back(ps.hslot); }
                            ps.hslot = -1;
                        }
                        ps.li = ps.exp = -1;
                        ps.state.store(0, std::memory_order_release);
                    }
                }
            }
            for (const std::int32_t h : failed_hslots_to_abort) {
                if (host_cache) { host_cache->stage_abort(h); }
            }
            for (const std::int32_t h : failed_hslots_to_unpin) {
                if (host_cache) { host_cache->unpin_pref(h); }
            }
            const auto end_ns = transport::monotonic_ns();
            for (std::size_t idx = 0; idx < alloc_slots.size(); ++idx) {
                const std::uint64_t bytes = slot_bytes_snap[idx];
                if (slot_done[idx]) {
                    xport_acct.record_prefetch_completed(bytes,
                                                         transport::TrafficClass::Prefetch);
                } else if (slot_failed[idx]) {
                    xport_acct.record_prefetch_failed(remaining_bytes[idx]);
                } else {
                    xport_acct.record_prefetch_cancelled(remaining_bytes[idx]);
                }
                if (xport_enabled) {
                    xport_pf_gate.finish(gate_ids[idx], static_cast<std::uint32_t>(
                        std::min<std::uint64_t>(bytes, 0xffffffffULL)),
                        slot_failed[idx], !slot_done[idx] && !slot_failed[idx],
                        gate_used[idx], end_ns);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Wave 3 Unified Persistent Async io_uring Pipeline (service thread only)
    // -----------------------------------------------------------------------
    static constexpr std::uint64_t encode_async_pf_tag(std::size_t slot_idx,
                                                       std::uint16_t gen,
                                                       std::size_t piece_idx) noexcept {
        return kAsyncTagPfBit |
               (std::uint64_t(gen & 0x7FFFU) << 48) |
               (std::uint64_t(slot_idx & 0xFFFFU) << 32) |
               std::uint64_t(piece_idx & 0xFFFFU);
    }

    void handle_async_pf_completion(std::uint64_t user_tag, const QueuedReadResult& res,
                                    cudaStream_t active_h2d_stream) {
        if (!unified_async_io || !async_pf_slots || !host_cache) { return; }
        const std::size_t slot_idx = std::size_t((user_tag >> 32) & 0xFFFFULL);
        const std::uint16_t gen    = std::uint16_t((user_tag >> 48) & 0x7FFFULL);
        const std::size_t piece_idx = std::size_t(user_tag & 0xFFFFULL);
        if (slot_idx >= kAsyncPfSlots) { return; }
        auto& ps = async_pf_slots[slot_idx];
        if (ps.state != 1 || ps.gen != gen || piece_idx >= ps.total_pieces) { return; }
        const auto replay_completion = [&](const char* op) noexcept {
            if (!replay_) { return; }
            replay_->event(replay_capture::kNvmeComplete, replay_route_call_id_,
                           ps.li >= 0 ? static_cast<std::uint32_t>(ps.li) : 0, user_tag,
                           {replay_capture::Field::S("op", op),
                            replay_capture::Field::U("user_tag", user_tag),
                            replay_capture::Field::U("slot_idx", slot_idx),
                            replay_capture::Field::U("gen", gen),
                            replay_capture::Field::U("piece_idx", piece_idx),
                            replay_capture::Field::I("expert", ps.exp),
                            replay_capture::Field::I("hslot", ps.hslot),
                            replay_capture::Field::U("state", ps.state),
                            replay_capture::Field::U("rem_pieces", ps.rem_pieces),
                            replay_capture::Field::U("total_pieces", ps.total_pieces),
                            replay_capture::Field::Bool("failed", ps.failed),
                            replay_capture::Field::Bool("used", ps.used),
                            replay_capture::Field::Bool("joined", ps.joined),
                            replay_capture::Field::I("error", res.error),
                            replay_capture::Field::U("fate", static_cast<std::uint8_t>(res.fate)),
                            replay_capture::Field::U("bytes_read", res.bytes_read),
                            replay_capture::Field::U("requested_bytes", res.requested_bytes),
                            replay_capture::Field::U("aligned_bytes", res.aligned_bytes),
                            replay_capture::Field::U("destination_bytes", res.destination_bytes),
                            replay_capture::Field::Bool("active_h2d", active_h2d_stream != nullptr)});
        };
        replay_completion("begin");
        const std::uint8_t d = ps.piece_drive[piece_idx] < 2U ? ps.piece_drive[piece_idx] : std::uint8_t(0);
        const std::uint64_t plen = ps.piece_len[piece_idx];
        drive_inflight_bytes[d].fetch_sub(plen, std::memory_order_relaxed);
        if (res.error != 0) {
            ps.failed = true;
        } else {
            ps.piece_done[piece_idx] = 1;
            pf_nvme_read_bytes_ctr.fetch_add(plen, std::memory_order_relaxed);
            if (ps.joined && active_h2d_stream != nullptr && ps.hslot >= 0 && plen > 0) {
                const std::size_t b = ps.piece_blob[piece_idx];
                const std::uint64_t off = ps.piece_off[piece_idx];
                if (b < 2 && ps.join_dst[b] != nullptr) {
                    const std::uint8_t* src = host_cache->stage_buf(ps.hslot, b) + ps.pfx[b] + off;
                    transfer(active_h2d_stream, ps.join_dst[b] + off, src, src,
                             std::size_t(plen), cudaMemcpyHostToDevice);
                }
            }
        }
        if (ps.rem_pieces > 0 && --ps.rem_pieces == 0) {
            if (async_pf_inflight_experts > 0) { --async_pf_inflight_experts; }
            if (ps.joined) {
                // Keep ps.hslot staged (un-evictable, un-freeable) until finalize_serve_async_joins()
                // runs after finish(copies), guaranteeing zero UAF while H2D DMA is in flight.
                if (ps.failed) { ps.join_fallback_needed = true; }
            } else {
                if (!ps.failed && ps.hslot >= 0) {
                    const std::int32_t committed =
                        host_cache->stage_commit_pinned(ps.hslot, /*force_main=*/false);
                    if (committed >= 0) {
                        ps.hslot = committed;
                        ps.state = 2;
                    } else {
                        ps.hslot = -1;
                        ps.failed = true;
                    }
                }
                if (ps.failed) {
                    if (ps.hslot >= 0) {
                        host_cache->stage_abort(ps.hslot);
                        ps.hslot = -1;
                    }
                    if (ps.li >= 0 && ps.exp >= 0) {
                        const std::size_t k = std::size_t(ps.li) * max_experts + std::size_t(ps.exp);
                        if (k < async_pf_map.size() && async_pf_map[k] == std::int16_t(slot_idx)) {
                            async_pf_map[k] = -1;
                        }
                    }
                    ps.li = ps.exp = -1;
                    ps.state = 0;
                }
            }
        }
        replay_completion("end");
    }

    void finalize_serve_async_joins() noexcept {
        if (!unified_async_io || !async_pf_slots || !host_cache) { return; }
        for (const std::int16_t s : serve_async_joined_slots) {
            if (s < 0 || std::size_t(s) >= kAsyncPfSlots) { continue; }
            auto& ps = async_pf_slots[std::size_t(s)];
            const std::int32_t replay_li = ps.li, replay_exp = ps.exp;
            if (ps.rem_pieces == 0) {
                if (ps.li >= 0 && ps.exp >= 0) {
                    const std::size_t k = std::size_t(ps.li) * max_experts + std::size_t(ps.exp);
                    if (k < async_pf_map.size() && async_pf_map[k] == s) { async_pf_map[k] = -1; }
                }
                if (ps.hslot >= 0) {
                    if (!ps.failed && ps.join_admit_host) {
                        host_cache->stage_commit(ps.hslot, ps.join_force_main);
                    } else {
                        host_cache->stage_abort(ps.hslot);
                    }
                    ps.hslot = -1;
                }
                ps.li = ps.exp = -1;
                ps.state = 0;
                ps.joined = false;
                ps.join_fallback_needed = false;
            } else {
                // Abnormal unwind before join completed: detach so future completion cleans up.
                ps.joined = false;
                ps.join_dst[0] = ps.join_dst[1] = nullptr;
            }
            if (replay_) {
                replay_->event(replay_capture::kNvmeComplete, replay_route_call_id_,
                               replay_li >= 0 ? static_cast<std::uint32_t>(replay_li) : 0, s,
                               {replay_capture::Field::S("op", "finalize_join"),
                                replay_capture::Field::I("slot_idx", s),
                                replay_capture::Field::I("expert", replay_exp),
                                replay_capture::Field::I("hslot", ps.hslot),
                                replay_capture::Field::U("state", ps.state),
                                replay_capture::Field::U("rem_pieces", ps.rem_pieces),
                                replay_capture::Field::Bool("failed", ps.failed),
                                replay_capture::Field::Bool("joined", ps.joined)});
            }
        }
        serve_async_joined_slots.clear();
        serve_async_ready_pins.clear();
        serve_async_prelanded_copies.clear();
    }

    void drain_unified_async() {
        if (!unified_async_io || !cold_queue || !async_pf_slots) { return; }
        auto pf_cb = [&](std::uint64_t tag, const QueuedReadResult& res) {
            if ((tag & kAsyncTagPfBit) != 0) {
                handle_async_pf_completion(tag, res, nullptr);
            }
        };
        if (cold_queue->async_inflight() > 0) {
            cold_queue->drain_async(pf_cb);
        }
        for (std::size_t s = 0; s < kAsyncPfSlots; ++s) {
            auto& ps = async_pf_slots[s];
            if (ps.li >= 0 && ps.exp >= 0) {
                const std::size_t k = std::size_t(ps.li) * max_experts + std::size_t(ps.exp);
                if (k < async_pf_map.size() && async_pf_map[k] == std::int16_t(s)) {
                    async_pf_map[k] = -1;
                }
            }
            if (host_cache && ps.hslot >= 0) {
                if (ps.state == 1) { host_cache->stage_abort(ps.hslot); }
                else if (ps.state == 2) { host_cache->unpin_pref(ps.hslot); }
                ps.hslot = -1;
            }
            ps.li = ps.exp = -1;
            ps.state = 0;
            ps.rem_pieces = 0;
            ps.joined = false;
            ps.join_fallback_needed = false;
        }
        async_pf_inflight_experts = 0;
        serve_async_joined_slots.clear();
        serve_async_ready_pins.clear();
        serve_async_prelanded_copies.clear();
    }

    void request_drain_unified_async() {
        if (!unified_async_io) { return; }
        if (!service.joinable()) {
            drain_unified_async();
            return;
        }
        const std::uint64_t target = async_drain_req.fetch_add(1, std::memory_order_acq_rel) + 1;
        while (async_drain_ack.load(std::memory_order_acquire) < target &&
               !stopping.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void pump_unified_async_pf(int cur_li, bool allow_submit, std::size_t max_new_experts,
                               const FileReadQueue::AsyncCompleteFn& active_cb = {}) {
        if (!unified_async_io || !cold_queue || !host_cache || !la_ring_host || !async_pf_slots) {
            return;
        }
        const FileReadQueue::AsyncCompleteFn default_pf_cb =
            [&](std::uint64_t tag, const QueuedReadResult& res) {
                if ((tag & kAsyncTagPfBit) != 0) {
                    handle_async_pf_completion(tag, res, nullptr);
                }
            };
        const auto& cb = active_cb ? active_cb : default_pf_cb;
        if (cold_queue->async_inflight() > 0) {
            (void)cold_queue->poll_async(cb);
        }
        if (!allow_submit || max_new_experts == 0 ||
            async_pf_inflight_experts >= async_pf_max_inflight) {
            return;
        }
        const std::uint32_t lat = la_ring_host->latest_seq;
        if (lat == async_la_last_seq) { return; }
        if (lat - async_la_last_seq > 12U) { async_la_last_seq = lat - 8U; }

        std::vector<std::pair<std::size_t, std::int32_t>> cand_l1, cand_l2, cand_l3;
        cand_l1.reserve(16);
        cand_l2.reserve(12);
        cand_l3.reserve(8);
        const int n_layers_i = int(layers.size());
        for (std::uint32_t seq = lat; seq != async_la_last_seq; --seq) {
            const auto& sl = la_ring_host->slots[seq & (kExpertLookaheadRingSize - 1U)];
            if (sl.seq != seq) { continue; }
            const std::uint32_t tli  = sl.target_li;
            const std::uint32_t cnt  = std::min<std::uint32_t>(sl.count, kExpertLookaheadMaxIds);
            const std::uint32_t toks = sl.tokens;
            const std::uint32_t kind = sl.kind;
            std::int32_t local_ids[kExpertLookaheadMaxIds];
            std::uint16_t local_scores[kExpertLookaheadMaxIds];
            const bool local_has_scores = (sl.has_scores != 0);
            for (std::uint32_t i = 0; i < cnt; ++i) {
                local_ids[i] = sl.ids[i];
                local_scores[i] = local_has_scores ? sl.score_fp16[i] : 0U;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (sl.seq != seq || tli >= layers.size()) { continue; }
            replay_ring("pump_unified", seq, sl, cur_li);
            if (cur_li >= 0 && int(tli) <= cur_li && (cur_li - int(tli)) < 20) { continue; }

            const bool wide_pre_dfly = (toks >= 4U);
            std::uint32_t cap = 0;
            float min_w = la_nvme_min_w;
            auto* dst_vec = &cand_l1;
            if (kind == kLookaheadPostL1) {
                cap = la_nvme_k_post1;
                min_w = la_nvme_min_w;
                dst_vec = &cand_l1;
            } else if (kind == kLookaheadPreL1) {
                cap = la_nvme_k_pre1;
                min_w = la_nvme_min_w;
                dst_vec = &cand_l1;
            } else if (kind == kLookaheadPreL2) {
                cap = la_nvme_k_pre2 > 0 ? la_nvme_k_pre2 : (wide_pre_dfly ? la_nvme_k_pre1 : 0U);
                min_w = la_nvme_min_w_l2;
                dst_vec = &cand_l2;
            } else {
                cap = la_nvme_k_pre3 > 0 ? la_nvme_k_pre3
                                         : (wide_pre_dfly ? std::min<std::uint32_t>(la_nvme_k_pre1, 2U) : 0U);
                min_w = la_nvme_min_w_l3;
                dst_vec = &cand_l3;
            }
            if (cap == 0) { continue; }
            const std::uint32_t rcut = (kind == kLookaheadPreL1)  ? 4U
                                     : (kind == kLookaheadPostL1) ? 6U : 8U;
            const std::uint32_t hi_cnt =
                std::min<std::uint32_t>(cnt, std::max<std::uint32_t>(1U, toks) * rcut);
            std::uint8_t seen[512]{};
            std::uint32_t added = 0;
            const bool use_min_w = local_has_scores && (min_w > 0.0F);
            for (std::uint32_t i = 0; i < hi_cnt && added < cap; ++i) {
                const int e = local_ids[i];
                if (e < 0 || e >= int(max_experts) || seen[e]) { continue; }
                seen[e] = 1;
                if (local_has_scores) {
                    const float w = decode_fp16_weight(local_scores[i]);
                    if (std::isfinite(w)) {
                        pf_nvme_score_cnt_ctr.fetch_add(1, std::memory_order_relaxed);
                        if (w > 0.0F) {
                            pf_nvme_score_sum_milli_ctr.fetch_add(
                                std::uint64_t(double(w) * 1000.0), std::memory_order_relaxed);
                        }
                        float cur_min = pf_nvme_score_min_ctr.load(std::memory_order_relaxed);
                        while (w < cur_min && !pf_nvme_score_min_ctr.compare_exchange_weak(
                                                  cur_min, w, std::memory_order_relaxed)) {}
                        float cur_max = pf_nvme_score_max_ctr.load(std::memory_order_relaxed);
                        while (w > cur_max && !pf_nvme_score_max_ctr.compare_exchange_weak(
                                                  cur_max, w, std::memory_order_relaxed)) {}
                    }
                    if (use_min_w && !(w >= min_w)) {
                        pf_nvme_filtered_low_w_ctr.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                }
                const std::size_t key = std::size_t(tli) * max_experts + std::size_t(e);
                if (vram_present && vram_present[key].load(std::memory_order_relaxed)) { continue; }
                if (host_cache->contains(tli, e)) { continue; }
                if (async_pf_map[key] >= 0) { continue; }
                if (!on_file(layers[tli].source.experts[std::size_t(e)])) { continue; }
                dst_vec->emplace_back(std::size_t(tli), e);
                ++added;
            }
        }
        async_la_last_seq = lat;

        const std::size_t room_exp =
            std::min<std::size_t>(max_new_experts,
                                  std::size_t(async_pf_max_inflight - async_pf_inflight_experts));
        std::vector<std::pair<std::size_t, std::int32_t>> picked_cands;
        picked_cands.reserve(room_exp);
        auto take_from = [&](const std::vector<std::pair<std::size_t, std::int32_t>>& src) {
            for (const auto& kv : src) {
                if (picked_cands.size() >= room_exp) { break; }
                bool dup = false;
                for (const auto& ex : picked_cands) {
                    if (ex == kv) { dup = true; break; }
                }
                if (!dup) { picked_cands.push_back(kv); }
            }
        };
        take_from(cand_l1);
        take_from(cand_l2);
        take_from(cand_l3);
        if (picked_cands.empty()) { return; }

        const std::size_t cap_slots = cold_queue->async_capacity();
        const std::size_t reserve_demand = std::min<std::size_t>(32, cap_slots / 2);
        async_submit_buf.clear();
        const double bw0 = std::max(5.0e8, drive_bw_ewma[0].load(std::memory_order_relaxed));
        const double bw1 = std::max(5.0e8, drive_bw_ewma[1].load(std::memory_order_relaxed));
        std::uint64_t load[2] = {
            drive_inflight_bytes[0].load(std::memory_order_relaxed),
            drive_inflight_bytes[1].load(std::memory_order_relaxed),
        };

        auto is_pinned_for_serve = [&](std::size_t idx) noexcept {
            for (const std::int16_t p : serve_async_ready_pins) {
                if (p == std::int16_t(idx)) { return true; }
            }
            return false;
        };

        for (const auto& [tli, e] : picked_cands) {
            if (cold_queue->async_inflight() + async_submit_buf.size() + 4 > cap_slots - reserve_demand) {
                break;
            }
            const std::size_t key = tli * max_experts + std::size_t(e);
            if (async_pf_map[key] >= 0 || host_cache->contains(tli, e)) { continue; }
            const auto& blobs = layers[tli].source.experts[std::size_t(e)];
            if (blobs.empty() || blobs.size() > 2) { continue; }
            bool ok = true;
            std::uint32_t prefixes[HostExpertCache::kMaxBlobs]{};
            for (std::size_t b = 0; b < blobs.size(); ++b) {
                if (blobs[b].pinned || blobs[b].stored_bytes || blobs[b].pal2_bytes ||
                    blobs[b].extents.size() != 1 || blobs[b].extents[0].bytes != blobs[b].bytes) {
                    ok = false; break;
                }
                prefixes[b] = std::uint32_t(blobs[b].extents[0].offset & 4095ULL);
            }
            if (!ok) { continue; }

            // Pick a free or recyclable AsyncPfSlot (protecting cur_li..cur_li+3 mod n_layers)
            std::int16_t slot_idx = -1;
            for (int pass = 0; pass < 2 && slot_idx < 0; ++pass) {
                for (std::size_t tries = 0; tries < kAsyncPfSlots; ++tries) {
                    const std::size_t idx = (async_pf_cursor + tries) % kAsyncPfSlots;
                    const auto& ps = async_pf_slots[idx];
                    if (ps.state == 1 || is_pinned_for_serve(idx)) { continue; }
                    if (pass == 0 && ps.state == 2 && cur_li >= 0 && n_layers_i > 0 && ps.li >= 0) {
                        const int dist = (ps.li - cur_li + n_layers_i) % n_layers_i;
                        if (dist >= 0 && dist <= 3) { continue; }
                    }
                    slot_idx = std::int16_t(idx);
                    async_pf_cursor = (idx + 1) % kAsyncPfSlots;
                    break;
                }
            }
            if (slot_idx < 0) { break; }

            const std::int32_t hslot = host_cache->stage_begin(
                tli, e, std::span<const std::uint32_t>(prefixes, blobs.size()),
                /*bypass_gate=*/false);
            if (hslot < 0) { continue; }

            // Recycle prior ready_pinned occupant of slot_idx cleanly
            auto& ps = async_pf_slots[std::size_t(slot_idx)];
            if (ps.state == 2) {
                if (ps.li >= 0 && ps.exp >= 0) {
                    const std::size_t old_k = std::size_t(ps.li) * max_experts + std::size_t(ps.exp);
                    if (old_k < async_pf_map.size() && async_pf_map[old_k] == slot_idx) {
                        async_pf_map[old_k] = -1;
                    }
                }
                if (ps.hslot >= 0) {
                    host_cache->unpin_pref(ps.hslot);
                    ps.hslot = -1;
                }
                ps.state = 0;
            }

            // Plan 2-piece 4K-aligned unsplit reads on full mirror (matches demand latency!)
            // or sparse-striped pieces on sparse mirror.
            const std::size_t op_begin = async_submit_buf.size();
            std::uint32_t n_pieces = 0;
            const std::uint16_t next_gen = static_cast<std::uint16_t>((ps.gen + 1U) & 0x7FFFU);
            bool plan_ok = true;
            const int record_drive = packed_record_drive(blobs, load, bw0, bw1);
            for (std::size_t b = 0; b < blobs.size() && plan_ok; ++b) {
                const auto& ex = blobs[b].extents[0];
                auto* dst_base = host_cache->stage_buf(hslot, b);
                const std::size_t dcap = host_cache->blob_cap(hslot, b);
                const std::uint64_t orig_aligned = ex.offset & ~4095ULL;
                const std::uint64_t total = ex.bytes;
                const std::size_t base_file = artifact_files ? (ex.file % artifact_files) : ex.file;

                auto push_piece = [&](std::uint64_t off_in_blob, std::uint64_t len, std::uint8_t drive) {
                    if (n_pieces >= AsyncPfSlot::kMaxPieces) { plan_ok = false; return; }
                    const std::uint64_t c_off = ex.offset + off_in_blob;
                    const std::uint64_t c_aligned = c_off & ~4095ULL;
                    const std::uint64_t delta_b = c_aligned - orig_aligned;
                    const std::size_t c_pfx = std::size_t(c_off & 4095ULL);
                    const std::size_t need = (c_pfx + std::size_t(len) + 4095ULL) & ~4095ULL;
                    std::uint8_t* c_dbuf = (delta_b + need <= dcap) ? (dst_base + delta_b) : nullptr;
                    FileReadQueue::AsyncReadOp aop;
                    aop.group = kAsyncGroupPf;
                    aop.user_tag = encode_async_pf_tag(std::size_t(slot_idx), next_gen, n_pieces);
                    aop.read.file = artifact_files ? (base_file + artifact_files * drive) : base_file;
                    aop.read.offset = c_off;
                    aop.read.destination = std::span<std::uint8_t>(
                        dst_base + prefixes[b] + std::size_t(off_in_blob), std::size_t(len));
                    aop.read.sector_aligned = true;
                    aop.read.direct_buf = c_dbuf;
                    aop.read.direct_cap = c_dbuf ? need : 0;
                    aop.read.priority = 1U;
                    async_submit_buf.push_back(aop);
                    ps.piece_blob[n_pieces]  = std::uint8_t(b);
                    ps.piece_drive[n_pieces] = drive;
                    ps.piece_done[n_pieces]  = 0;
                    ps.piece_off[n_pieces]   = off_in_blob;
                    ps.piece_len[n_pieces]   = len;
                    load[drive] += len;
                    ++n_pieces;
                };

                if (mirror_is_full && artifact_files != 0) {
                    if (record_drive >= 0) {
                        push_piece(0, total, static_cast<std::uint8_t>(record_drive));
                        continue;
                    }
                    if (tail_latency_aware_mirror) {
                        // Asynchronous lookahead is throughput traffic: keep each blob whole on BG6
                        // and leave SN850 free for latency-sensitive demand reads.
                        push_piece(0, total, 1U);
                        continue;
                    }
                    if (total >= (1ULL << 20)) {
                        const double numer =
                            bw0 * (double(total) + double(load[1])) - bw1 * double(load[0]);
                        const double ideal = std::clamp(numer / (bw0 + bw1), 0.0, double(total));
                        const std::uint64_t target_end =
                            (ex.offset + static_cast<std::uint64_t>(ideal)) & ~4095ULL;
                        const std::uint64_t split =
                            (target_end > ex.offset) ? (target_end - ex.offset) : 0ULL;
                        if (split >= (384ULL << 10) && total - split >= (384ULL << 10)) {
                            push_piece(0, split, 0U);
                            push_piece(split, total - split, 1U);
                            continue;
                        }
                    }
                    const double t0 = double(load[0] + total) / bw0;
                    const double t1 = double(load[1] + total) / bw1;
                    push_piece(0, total, (t1 < t0) ? std::uint8_t(1U) : std::uint8_t(0U));
                } else {
                    std::uint64_t done = 0;
                    while (done < total && plan_ok) {
                        const std::uint64_t c_off = ex.offset + done;
                        std::uint64_t max_len = artifact_files
                            ? std::min<std::uint64_t>(total - done, expert_mirror_run_remaining(c_off))
                            : (total - done);
                        if (cold_subchunk_bytes > 0 && max_len > cold_subchunk_bytes) {
                            max_len = cold_subchunk_bytes;
                        }
                        const std::uint8_t d = artifact_files
                            ? static_cast<std::uint8_t>(expert_mirror_copy(c_off))
                            : std::uint8_t(0U);
                        push_piece(done, max_len, d);
                        done += max_len;
                    }
                }
            }
            if (!plan_ok || n_pieces == 0 ||
                cold_queue->async_inflight() + async_submit_buf.size() > cap_slots - reserve_demand) {
                async_submit_buf.resize(op_begin);
                host_cache->stage_abort(hslot);
                continue;
            }
            ps.li = std::int32_t(tli);
            ps.exp = e;
            ps.hslot = hslot;
            ps.gen = next_gen;
            ps.nb = std::uint32_t(blobs.size());
            ps.total_pieces = n_pieces;
            ps.rem_pieces = n_pieces;
            ps.failed = false;
            ps.used = false;
            ps.joined = false;
            ps.join_fallback_needed = false;
            for (std::size_t b = 0; b < blobs.size(); ++b) {
                ps.bytes[b] = blobs[b].bytes;
                ps.pfx[b]   = prefixes[b];
            }
            ps.state = 1;
            async_pf_map[key] = slot_idx;
            ++async_pf_inflight_experts;
            pf_nvme_issued_ctr.fetch_add(1, std::memory_order_relaxed);
            for (std::uint32_t pi = 0; pi < n_pieces; ++pi) {
                drive_inflight_bytes[ps.piece_drive[pi]].fetch_add(
                    ps.piece_len[pi], std::memory_order_relaxed);
            }
            if (replay_) {
                replay_->event(replay_capture::kNvmeSubmit, replay_route_call_id_,
                               static_cast<std::uint32_t>(tli), static_cast<std::uint32_t>(slot_idx),
                               {replay_capture::Field::S("op", "expert"),
                                replay_capture::Field::I("slot_idx", slot_idx),
                                replay_capture::Field::I("expert", e),
                                replay_capture::Field::I("hslot", hslot),
                                replay_capture::Field::U("gen", next_gen),
                                replay_capture::Field::U("nb", ps.nb),
                                replay_capture::Field::U("total_pieces", n_pieces),
                                replay_capture::Field::U("rem_pieces", ps.rem_pieces),
                                replay_capture::Field::U("async_inflight", async_pf_inflight_experts),
                                replay_capture::Field::B("bytes", ps.bytes, ps.nb * sizeof(ps.bytes[0])),
                                replay_capture::Field::B("prefixes", ps.pfx, ps.nb * sizeof(ps.pfx[0])),
                                replay_capture::Field::B("piece_blob", ps.piece_blob, n_pieces),
                                replay_capture::Field::B("piece_drive", ps.piece_drive, n_pieces),
                                replay_capture::Field::B("piece_off", ps.piece_off,
                                                         n_pieces * sizeof(ps.piece_off[0])),
                                replay_capture::Field::B("piece_len", ps.piece_len,
                                                         n_pieces * sizeof(ps.piece_len[0]))});
            }
        }
        if (async_submit_buf.empty()) { return; }
        const std::size_t acc = cold_queue->submit_async(async_submit_buf, cb);
        if (replay_) {
            replay_->event(replay_capture::kNvmeSubmit, replay_route_call_id_, 0, acc,
                           {replay_capture::Field::S("op", "queue_submit"),
                            replay_capture::Field::U("accepted", acc),
                            replay_capture::Field::U("requested", async_submit_buf.size())});
        }
        if (acc < async_submit_buf.size()) {
            QueuedReadResult fail_r{};
            fail_r.error = EAGAIN;
            fail_r.fate = QueuedReadFate::NeverSubmitted;
            for (std::size_t i = acc; i < async_submit_buf.size(); ++i) {
                handle_async_pf_completion(async_submit_buf[i].user_tag, fail_r, nullptr);
            }
        }
    }

    void run_joined_async_fallbacks(cudaStream_t stream, ExpertDeliveryStats* delta_out) {
        if (!unified_async_io || !async_pf_slots) { return; }
        for (const std::int16_t s : serve_async_joined_slots) {
            if (s < 0 || std::size_t(s) >= kAsyncPfSlots) { continue; }
            auto& ps = async_pf_slots[std::size_t(s)];
            if (!ps.join_fallback_needed) { continue; }
            ps.join_fallback_needed = false;
            const auto& blobs = layers[std::size_t(ps.li)].source.experts[std::size_t(ps.exp)];
            for (std::uint32_t b = 0; b < ps.nb; ++b) {
                const auto& ex = blobs[b].extents[0];
                CUDA_CHECK(ninfer::wait_for_event(copied[half]));
                auto* sb = static_cast<std::uint8_t*>(staging->data()) + half * half_bytes;
                FileRead fr{ex.file, ex.offset, {sb, std::size_t(ex.bytes)}};
                files->read(std::span<const FileRead>(&fr, 1));
                transfer(stream, ps.join_dst[b], sb, std::size_t(ex.bytes),
                         cudaMemcpyHostToDevice);
                record(copied[half], stream);
                half = 1 - half;
                if (delta_out) {
                    delta_out->read_bytes += ex.bytes;
                    delta_out->copied_bytes += ex.bytes;
                }
            }
        }
    }

    void flush_unified_async_demand(cudaStream_t stream, ExpertDeliveryStats* delta_out) {
        // Unified persistent async io_uring demand + piggybacked L+1/L+2/L+3 prefetch path:
        // submits Layer L demand ops (group 0) + background prefetch ops (group 1) on the single
        // service-thread cold_queue, fires sub-piece H2D immediately as each piece (demand OR
        // joined prefetch) lands, and returns the microsecond Layer L finishes without draining
        // L+1/L+2/L+3 SQEs to QD=0!
        const bool used_staging = (staging_cursor > 0);
        if (used_staging) { CUDA_CHECK(ninfer::wait_for_event(copied[half])); }

        std::vector<QueuedFileRead> orig_reads;
        const std::size_t n_batch = batch_reads.size();
        const bool have_direct_meta =
            (batch_direct_bufs.size() >= n_batch && batch_direct_caps.size() >= n_batch);
        orig_reads.reserve(n_batch);
        for (std::size_t i = 0; i < n_batch; ++i) {
            QueuedFileRead q;
            q.file = batch_reads[i].file;
            q.offset = batch_reads[i].offset;
            q.destination = batch_reads[i].destination;
            q.sector_aligned = true;
            if (have_direct_meta && batch_direct_bufs[i] != nullptr) {
                q.direct_buf = batch_direct_bufs[i];
                q.direct_cap = batch_direct_caps[i];
            }
            orig_reads.push_back(q);
        }

        auto& logical    = rc_logical;
        auto& orig_index = rc_orig_index;
        auto& sub_reads  = rc_sub_reads;
        auto& parent_of  = rc_parent_of;
        auto& sub_off_of = rc_sub_off_of;
        auto& sub_len_of = rc_sub_len_of;
        auto& sub_drive  = rc_sub_drive;
        auto& sub_inflight = rc_sub_inflight;
        auto& remaining  = rc_remaining;
        logical.clear(); orig_index.clear(); sub_reads.clear(); parent_of.clear();
        sub_off_of.clear(); sub_len_of.clear(); sub_drive.clear(); sub_inflight.clear();
        remaining.assign(orig_reads.size(), 0);

        for (std::size_t i = 0; i < orig_reads.size(); ++i) {
            if (orig_reads[i].destination.empty()) { continue; }
            transport::LogicalRead lr;
            lr.file = orig_reads[i].file;
            lr.offset = orig_reads[i].offset;
            lr.bytes = orig_reads[i].destination.size();
            lr.projection = transport::Projection::Whole;
            lr.order = static_cast<std::uint32_t>(i);
            lr.destination_offset = 0;
            logical.push_back(lr);
            orig_index.push_back(i);
        }

        std::size_t demand_rem = 0;
        std::uint64_t batch_drive_bytes[2]{0, 0};
        std::uint64_t batch_drive_end_ns[2]{0, 0};
        const std::uint64_t batch_start_ns = transport::monotonic_ns();
        int first_demand_err = 0;
        async_demand_ops.clear();

        if (!logical.empty()) {
            transport::ColdReadPlanConfig cfg;
            cfg.artifact_files = artifact_files;
            cfg.max_subchunk = cold_subchunk_bytes;
            cfg.direct = true;
            cfg.gate_up_first = false;
            cfg.full_mirror = mirror_is_full;
            cfg.full_mirror_split_max_n = full_mirror_split_max_n;
            cfg.tail_latency_aware = tail_latency_aware_mirror;
            cfg.group_physical_records = group_physical_records;
            cfg.drive_bw[0] = drive_bw_ewma[0].load(std::memory_order_relaxed);
            cfg.drive_bw[1] = drive_bw_ewma[1].load(std::memory_order_relaxed);
            cfg.drive_inflight[0] = drive_inflight_bytes[0].load(std::memory_order_relaxed);
            cfg.drive_inflight[1] = drive_inflight_bytes[1].load(std::memory_order_relaxed);
            const auto plan = transport::plan_cold_reads(logical, cfg);

            // If a huge demand burst exceeds available async slots, drain background first cleanly.
            if (cold_queue->async_inflight() + plan.size() > cold_queue->async_capacity()) {
                auto pf_drain_cb = [&](std::uint64_t tag, const QueuedReadResult& res) {
                    if ((tag & kAsyncTagPfBit) != 0) {
                        handle_async_pf_completion(tag, res, stream);
                    }
                };
                cold_queue->wait_async_group(kAsyncGroupPf, pf_drain_cb);
            }

            sub_reads.reserve(plan.size());
            parent_of.reserve(plan.size());
            sub_off_of.reserve(plan.size());
            sub_len_of.reserve(plan.size());
            sub_drive.reserve(plan.size());
            sub_inflight.reserve(plan.size());
            async_demand_ops.reserve(plan.size());

            for (const auto& p : plan) {
                if (p.source_index >= logical.size()) { continue; }
                const std::size_t parent = orig_index[p.source_index];
                const auto& r = orig_reads[parent];
                const std::size_t dest_off = static_cast<std::size_t>(p.offset - r.offset);
                std::uint8_t* c_dbuf = nullptr;
                std::size_t c_dcap = 0;
                if (r.direct_buf != nullptr) {
                    const std::uint64_t delta_b = p.physical_offset - (r.offset & ~4095ULL);
                    const std::size_t need = static_cast<std::size_t>(p.cover_bytes);
                    if (delta_b + need <= r.direct_cap) {
                        c_dbuf = r.direct_buf + delta_b;
                        c_dcap = need;
                    }
                }
                const std::size_t sub_idx = sub_reads.size();
                QueuedFileRead q;
                q.file = p.file;
                q.offset = p.offset;
                q.destination = std::span<std::uint8_t>(
                    r.destination.data() + dest_off, static_cast<std::size_t>(p.bytes));
                q.sector_aligned = true;
                q.direct_buf = c_dbuf;
                q.direct_cap = c_dcap;
                q.priority = 0U;
                sub_reads.push_back(q);
                parent_of.push_back(parent);
                sub_off_of.push_back(dest_off);
                sub_len_of.push_back(static_cast<std::size_t>(p.bytes));
                const std::uint8_t d = p.drive < 2U ? p.drive : std::uint8_t(0);
                sub_drive.push_back(d);
                sub_inflight.push_back(1);
                ++remaining[parent];
                drive_inflight_bytes[d].fetch_add(p.bytes, std::memory_order_relaxed);
                demand_inflight_bytes.fetch_add(p.bytes, std::memory_order_relaxed);
                async_demand_ops.push_back({q, kAsyncGroupDemand, std::uint64_t(sub_idx)});
            }
            demand_rem = async_demand_ops.size();
        }

        auto unified_cb = [&](std::uint64_t tag, const QueuedReadResult& res) {
            if ((tag & kAsyncTagPfBit) != 0) {
                handle_async_pf_completion(tag, res, stream);
                return;
            }
            const std::size_t sub_idx = std::size_t(tag);
            if (sub_idx >= sub_reads.size()) { return; }
            if (sub_inflight[sub_idx]) {
                sub_inflight[sub_idx] = 0;
                const std::uint8_t d = sub_drive[sub_idx];
                const std::uint64_t nb = sub_len_of[sub_idx];
                drive_inflight_bytes[d].fetch_sub(nb, std::memory_order_relaxed);
                demand_inflight_bytes.fetch_sub(nb, std::memory_order_relaxed);
                if (res.error == 0) {
                    batch_drive_bytes[d] += nb;
                    batch_drive_end_ns[d] = transport::monotonic_ns();
                }
            }
            if (demand_rem > 0) { --demand_rem; }
            if (res.error != 0) {
                if (first_demand_err == 0) { first_demand_err = res.error; }
                return;
            }
            const std::size_t p = parent_of[sub_idx];
            if (p < batch_copies.size() && sub_len_of[sub_idx] > 0) {
                const auto& copy = batch_copies[p];
                transfer(stream, static_cast<std::uint8_t*>(copy.target) + sub_off_of[sub_idx],
                         copy.source + sub_off_of[sub_idx], sub_len_of[sub_idx],
                         cudaMemcpyHostToDevice);
            }
            if (remaining[p] > 0 && --remaining[p] == 0) {
                if (p < batch_host_slots.size() && batch_host_slots[p] >= 0) {
                    complete_host_stage_blob(batch_host_slots[p]);
                }
            }
        };

        auto joined_done = [&]() noexcept {
            if (demand_rem > 0) { return false; }
            for (const std::int16_t s : serve_async_joined_slots) {
                if (s >= 0 && std::size_t(s) < kAsyncPfSlots &&
                    async_pf_slots[std::size_t(s)].rem_pieces > 0) {
                    return false;
                }
            }
            return true;
        };

        // Submit demand ops (in chunks if > capacity)
        std::size_t submitted_n = 0;
        while (submitted_n < async_demand_ops.size()) {
            const std::size_t n = cold_queue->submit_async(
                std::span<const FileReadQueue::AsyncReadOp>(
                    async_demand_ops.data() + submitted_n, async_demand_ops.size() - submitted_n),
                unified_cb);
            submitted_n += n;
            if (submitted_n < async_demand_ops.size()) {
                cold_queue->wait_async_until(
                    [&]() { return cold_queue->async_inflight() < cold_queue->async_capacity(); },
                    unified_cb);
            }
        }

        // Piggyback L+1/L+2/L+3 prefetches into the SAME persistent io_uring whenever demand is
        // small/moderate (<= async_pf_demand_max_exp experts, ~95% of decode layers!) so both NVMe
        // drives stay saturated and NEVER drain to QD=0 when Layer L finishes!
        const std::size_t n_demand_experts = (n_batch + 1) / 2;
        if (n_demand_experts <= async_pf_demand_max_exp) {
            pump_unified_async_pf(int(call_layer), /*allow_submit=*/true, 4U, unified_cb);
        }

        // Wait ONLY for Layer L demand + Layer L joined in-flight prefetches!
        cold_queue->wait_async_until(joined_done, unified_cb);

        // Update EWMA bandwidth only on >= 16 MiB drive batches (#83.1 balance polish).
        if (mirror_is_full) {
            for (int d = 0; d < 2; ++d) {
                if (batch_drive_bytes[d] >= (16ULL << 20) && batch_drive_end_ns[d] > batch_start_ns) {
                    const double dt = double(batch_drive_end_ns[d] - batch_start_ns) * 1e-9;
                    if (dt > 1e-4) {
                        const double sample =
                            std::clamp(double(batch_drive_bytes[d]) / dt, 1.5e9, 7.5e9);
                        const double prev = drive_bw_ewma[d].load(std::memory_order_relaxed);
                        drive_bw_ewma[d].store(0.85 * prev + 0.15 * sample,
                                               std::memory_order_relaxed);
                    }
                }
            }
        }

        if (used_staging) {
            record(copied[half], stream);
            half = 1 - half;
        }
        batch_reads.clear();
        batch_xport.clear();
        batch_direct_bufs.clear();
        batch_direct_caps.clear();
        batch_host_slots.clear();
        direct_reads.clear();
        batch_copies.clear();
        staging_cursor = 0;

        if (first_demand_err != 0) {
            abort_host_stages();
            throw FileReadError("expert delivery: unified async cold read failed (error " +
                                std::to_string(first_demand_err) + ")");
        }

        run_joined_async_fallbacks(stream, delta_out);
    }

    void poll_gpu_lookahead() {
        if (!la_enabled || !la_ring_host || la_gpu_k == 0 || !decode_scratch_mode || call_wide) { return; }
        XportClassGuard prefetch_guard(*this, transport::TrafficClass::Prefetch);
        const std::uint32_t lat = la_ring_host->latest_seq;
        if (lat == last_gpu_la_seq) { return; }
        if (lat - last_gpu_la_seq > 8U) { last_gpu_la_seq = lat - 4U; }

        while (last_gpu_la_seq != lat) {
            const std::uint32_t cur_s = last_gpu_la_seq + 1U;
            last_gpu_la_seq = cur_s;
            const auto& sl = la_ring_host->slots[cur_s & (kExpertLookaheadRingSize - 1U)];
            if (sl.seq != cur_s) { continue; }
            const std::uint32_t tli  = sl.target_li;
            const std::uint32_t cnt  = std::min<std::uint32_t>(sl.count, kExpertLookaheadMaxIds);
            const std::uint32_t toks = sl.tokens;
            const std::uint32_t kind = sl.kind;
            std::int32_t local_ids[kExpertLookaheadMaxIds];
            std::uint16_t local_scores[kExpertLookaheadMaxIds];
            const bool local_has_scores = (sl.has_scores != 0);
            for (std::uint32_t i = 0; i < cnt; ++i) {
                local_ids[i] = sl.ids[i];
                local_scores[i] = local_has_scores ? sl.score_fp16[i] : 0U;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (sl.seq != cur_s || tli >= layers.size()) { continue; }
            if (kind != kLookaheadPostL1 && kind != kLookaheadPreL1) { continue; }
            const std::int32_t cur_li = serve_cur_li.load(std::memory_order_acquire);
            replay_ring("poll_gpu", cur_s, sl, cur_li);
            if (cur_li >= 0 && int(tli) <= cur_li && (cur_li - int(tli)) < 20) { continue; }
            const bool wrap_l0 = (tli == 0U && cur_li >= 0 && cur_li + 1 >= int(layers.size()));
            if (kind == kLookaheadPreL1 && cur_li >= 0 && int(tli) != cur_li + 1 && !wrap_l0) {
                continue;
            }

            const std::size_t bi = tli & 1U;
            auto& bank = gpu_pref[bi];
            const bool is_post = (kind == kLookaheadPostL1);
            if (bank.target_li == std::int32_t(tli)) {
                if (!is_post || bank.has_post) { continue; }
            } else {
                wait_gpu_pref_bank(bank);
                release_pf_pins(bank.pf_pins);
                unpin_gpu_pref_host(bank);
                bank.entries.clear();
                bank.target_li = std::int32_t(tli);
                bank.has_post = false;
            }
            if (is_post) { bank.has_post = true; }

            if (gpu_pref_per_bank == 0U) { continue; }
            const auto& layer = layers[tli];
            const std::uint32_t base_pslot = gpu_pref_base + std::uint32_t(bi * gpu_pref_per_bank);
            // Stage 1 (pre_ihc right after L.serve()): up to 2 top-6 experts fill the 152us miss_moe+post_moe gap!
            // Stage 2 (post_ihc during L+1.attn): top-up to scaled_k top-14 experts fill the 580us attn+rtr gap!
            std::uint32_t scaled_k = (toks <= 1U) ? std::min<std::uint32_t>(la_gpu_k, 4U)
                                   : (toks >= 4U) ? std::min<std::uint32_t>(la_gpu_k + 1U, 16U)
                                                  : la_gpu_k;
            if (la_gpu_cap > 0U) { scaled_k = std::min<std::uint32_t>(scaled_k, la_gpu_cap); }
            scaled_k = std::min<std::uint32_t>(scaled_k, gpu_pref_per_bank);
            const std::uint32_t target_k = is_post
                ? scaled_k
                : std::min<std::uint32_t>(4U, scaled_k);
            const std::uint32_t rcut = is_post ? 14U : 6U;
            const std::uint32_t scan_n = std::min<std::uint32_t>(cnt, std::max<std::uint32_t>(1U, toks) * rcut);
            std::uint8_t seen[512]{};
            for (const auto& existing : bank.entries) {
                if (existing.exp >= 0 && existing.exp < 512) { seen[existing.exp] = 1; }
            }
            std::uint32_t queued_now = 0;
            std::uint64_t queued_bytes = 0; // T6: H2D payload bytes queued in this poll
            const bool use_gpu_min_w = local_has_scores && (la_gpu_min_w > 0.0F);
            for (std::uint32_t i = 0; i < scan_n && bank.entries.size() < target_k; ++i) {
                const int e = local_ids[i];
                if (e < 0 || e >= int(max_experts) || seen[e]) { continue; }
                seen[e] = 1;
                if (use_gpu_min_w && !(decode_fp16_weight(local_scores[i]) >= la_gpu_min_w)) {
                    la_gpu_filtered_low_w_ctr.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (layer.slot_of[std::size_t(e)] >= 0 || layer.lent_of[std::size_t(e)] >= 0) { continue; }
                const auto& blobs = layer.source.experts[std::size_t(e)];
                if (!on_file(blobs) || blobs.size() > 2) { continue; }

                const std::byte* hp[2]{};
                const std::byte* dp[2]{};
                bool found = false;
                std::int32_t source_hslot = -1;
                std::int16_t source_pf = -1;
                if (host_cache) {
                    const std::int32_t hslot = host_cache->lookup(tli, e, /*count_stats=*/false);
                    if (hslot >= 0) {
                        source_hslot = hslot;
                        host_cache->pin_pref(hslot);
                        bank.host_pins.push_back(hslot);
                        for (std::size_t b = 0; b < blobs.size(); ++b) {
                            hp[b] = host_cache->blob_data(hslot, b);
                            dp[b] = hp[b];
                        }
                        found = true;
                    }
                }
                if (!found && la_nvme_active && !pf_direct_host) {
                    std::lock_guard lk(pf_mu);
                    const std::int16_t s = pf_map[tli * max_experts + std::size_t(e)];
                    if (s >= 0 && pf_slots[std::size_t(s)].state.load(std::memory_order_acquire) == 2) {
                        auto& ps = pf_slots[std::size_t(s)];
                        source_pf = s;
                        ++ps.pin_count;
                        bank.pf_pins.push_back(s);
                        for (std::size_t b = 0; b < blobs.size(); ++b) {
                            hp[b] = ps.base + ps.off[b] + ps.pfx[b];
                            dp[b] = ps.dev + ps.off[b] + ps.pfx[b];
                        }
                        found = true;
                    }
                }
                if (!found) { continue; }

                const std::uint32_t pslot = base_pslot + std::uint32_t(bank.entries.size());
                std::byte* pbase = static_cast<std::byte*>(banks[0].p) + std::size_t(pslot) * slot_bytes;
                cudaStream_t ls = la_stream();
                std::uint64_t expert_bytes = 0;
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    expert_bytes += blobs[b].bytes;
                    transfer(ls, pbase + slot_offset[b], hp[b], dp[b],
                             std::size_t(blobs[b].bytes), cudaMemcpyHostToDevice);
                }
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    if (blobs[b].zero_tail) {
                        zero(ls, pbase + slot_offset[b] + blobs[b].bytes, blobs[b].zero_tail);
                    }
                }
                bank.entries.push_back({e, pslot});
                ++queued_now;
                for (const auto& blob : blobs) { queued_bytes += blob.bytes; } // T6
                if (replay_) {
                    replay_->event(replay_capture::kGpuQueue, replay_route_call_id_, tli, cur_s,
                                   {replay_capture::Field::U("seq", cur_s),
                                    replay_capture::Field::U("kind", kind),
                                    replay_capture::Field::U("target_k", target_k),
                                    replay_capture::Field::U("scaled_k", scaled_k),
                                    replay_capture::Field::I("expert", e),
                                    replay_capture::Field::U("pslot", pslot),
                                    replay_capture::Field::I("source_hslot", source_hslot),
                                    replay_capture::Field::I("source_pf", source_pf),
                                    replay_capture::Field::U("bytes", expert_bytes),
                                    replay_capture::Field::U("bank_entries", bank.entries.size())});
                }
            }
            if (queued_now > 0) {
                cudaStream_t ls = la_stream();
                if (la_copies && bank.ready_ev) {
                    record(bank.ready_ev, la_copies);
                    bank.event_recorded = true;
                } else {
                    launch(ls);
                }
                la_gpu_issued_ctr.fetch_add(queued_now, std::memory_order_relaxed);
                la_gpu_copied_bytes_ctr.fetch_add(queued_bytes, std::memory_order_relaxed); // T6
            } else if (bank.entries.empty() && !is_post) {
                bank.target_li = -1;
            }
        }
    }

    template <class TargetFn>
    void add_expert_pieces(std::size_t li, std::int32_t e, TargetFn&& target_fn, bool admit_host,
                           std::int16_t scratch_bank = -1, std::int32_t scratch_slot = -1,
                           bool force_host_main = false) {
        const auto& blobs = layers[li].source.experts[std::size_t(e)];
        if (host_cache && on_file(blobs)) {
            auto try_pf_join = [&]() -> bool {
                if (!la_nvme_active || direct || blobs.size() > 2) { return false; }
                if (unified_async_io && async_pf_slots && !async_pf_map.empty()) {
                    const std::size_t key = li * max_experts + std::size_t(e);
                    const std::int16_t s = async_pf_map[key];
                    if (s < 0) { return false; }
                    auto& ps = async_pf_slots[std::size_t(s)];
                    if ((ps.state != 1 && ps.state != 2) || ps.li != std::int32_t(li) || ps.exp != e) {
                        return false;
                    }
                    if (ps.state == 2 && ps.hslot >= 0) {
                        ++serve_la_nvme_hits;
                        ps.used = true;
                        serve_async_ready_pins.push_back(s);
                        host_cache->touch_hit(ps.hslot, /*count_stats=*/false);
                        for (std::size_t b = 0; b < blobs.size(); ++b) {
                            ExpertBlob bcopy = blobs[b];
                            const std::byte* hp = host_cache->blob_data(ps.hslot, b);
                            bcopy.pinned = hp;
                            bcopy.pinned_device = hp;
                            bcopy.pinned_region = 0;
                            add_piece(target_fn(b), bcopy, tier_key_of(li, e, b),
                                      -1, 0, 0, scratch_bank, scratch_slot);
                        }
                        if (replay_) {
                            replay_->event(replay_capture::kNvmeJoin, replay_route_call_id_,
                                           static_cast<std::uint32_t>(li), s,
                                           {replay_capture::Field::S("op", "unified_ready"),
                                            replay_capture::Field::I("slot_idx", s),
                                            replay_capture::Field::I("expert", e),
                                            replay_capture::Field::I("hslot", ps.hslot),
                                            replay_capture::Field::U("state", ps.state),
                                            replay_capture::Field::Bool("used", ps.used),
                                            replay_capture::Field::Bool("joined", ps.joined)});
                        }
                        return true;
                    }
                    if (ps.state == 1 && !ps.joined && ps.hslot >= 0) {
                        ++serve_la_nvme_inflight_hits;
                        ps.used = true;
                        ps.joined = true;
                        ps.join_force_main = force_host_main;
                        ps.join_admit_host = admit_host;
                        ps.join_fallback_needed = false;
                        for (std::size_t b = 0; b < blobs.size(); ++b) {
                            ps.join_dst[b] = target_fn(b);
                        }
                        serve_async_joined_slots.push_back(s);
                        // Queue H2D immediately for any sub-pieces that already landed!
                        for (std::uint32_t pi = 0; pi < ps.total_pieces; ++pi) {
                            if (ps.piece_done[pi] && ps.piece_len[pi] > 0) {
                                const std::size_t b = ps.piece_blob[pi];
                                const std::uint64_t off = ps.piece_off[pi];
                                const std::uint8_t* src =
                                    host_cache->stage_buf(ps.hslot, b) + ps.pfx[b] + off;
                                serve_async_prelanded_copies.push_back(
                                    {ps.join_dst[b] + off, src, std::size_t(ps.piece_len[pi]), src});
                            }
                        }
                        if (replay_) {
                            replay_->event(replay_capture::kNvmeJoin, replay_route_call_id_,
                                           static_cast<std::uint32_t>(li), s,
                                           {replay_capture::Field::S("op", "unified_inflight"),
                                            replay_capture::Field::I("slot_idx", s),
                                            replay_capture::Field::I("expert", e),
                                            replay_capture::Field::I("hslot", ps.hslot),
                                            replay_capture::Field::U("state", ps.state),
                                            replay_capture::Field::U("rem_pieces", ps.rem_pieces),
                                            replay_capture::Field::U("total_pieces", ps.total_pieces),
                                            replay_capture::Field::Bool("used", ps.used),
                                            replay_capture::Field::Bool("joined", ps.joined),
                                            replay_capture::Field::Bool("join_admit_host", ps.join_admit_host),
                                            replay_capture::Field::Bool("join_force_main", ps.join_force_main)});
                        }
                        return true;
                    }
                    return false;
                }
                std::int16_t ps_idx = -1;
                std::int32_t ps_hslot = -1;
                std::uint8_t ps_st  = 0;
                {
                    std::lock_guard lk(pf_mu);
                    const std::int16_t s = pf_map[li * max_experts + std::size_t(e)];
                    if (s >= 0) {
                        auto& pslot = pf_slots[std::size_t(s)];
                        ps_st = pslot.state.load(std::memory_order_acquire);
                        if ((ps_st == 1 || ps_st == 2) && pslot.li == std::int32_t(li) &&
                            pslot.exp == e) {
                            ++pslot.pin_count;
                            ps_idx = s;
                            ps_hslot = (ps_st == 2) ? pslot.hslot : -1;
                            if (!pslot.outcome_counted) {
                                pslot.outcome_counted = true;
                                xport_pending_joins.push_back(
                                    {std::uint32_t(li), std::uint32_t(e), pslot.valid_bytes,
                                     ps_st == 2});
                                xport_acct.record_prefetch_join(pslot.valid_bytes, ps_st == 2,
                                                                ps_st == 1);
                            } else {
                                xport_acct.record_prefetch_duplicate_use(pslot.valid_bytes);
                            }
                        }
                    }
                }
                if (ps_idx < 0) { return false; }
                try {
                    serve_pf_pins.push_back(ps_idx);
                } catch (...) {
                    auto table = pf_pin_table();
                    transport::rollback_pin_registration(table, serve_pf_pins, ps_idx, 1);
                    throw;
                }
                if (!pf_direct_host && admit_host && host_cache) {
                    {
                        std::lock_guard lk(pf_mu);
                        ++pf_slots[std::size_t(ps_idx)].pin_count;
                    }
                    try {
                        post_pf_host_admits.push_back({ps_idx, li, e});
                    } catch (...) {
                        auto table = pf_pin_table();
                        transport::rollback_pin_registration(table, serve_pf_pins, ps_idx, 2);
                        throw;
                    }
                }
                if (ps_st == 2) {
                    ++serve_la_nvme_hits;
                    const auto& ps = pf_slots[std::size_t(ps_idx)];
                    if (pf_direct_host && ps_hslot >= 0) {
                        host_cache->touch_hit(ps_hslot, /*count_stats=*/false);
                    }
                    for (std::size_t b = 0; b < blobs.size(); ++b) {
                        ExpertBlob bcopy = blobs[b];
                        if (pf_direct_host && ps_hslot >= 0) {
                            const std::byte* hp = host_cache->blob_data(ps_hslot, b);
                            bcopy.pinned = hp;
                            bcopy.pinned_device = hp;
                        } else {
                            bcopy.pinned        = ps.base + ps.off[b] + ps.pfx[b];
                            bcopy.pinned_device = ps.dev + ps.off[b] + ps.pfx[b];
                        }
                        bcopy.pinned_region = 0;
                        add_piece(target_fn(b), bcopy, tier_key_of(li, e, b),
                                  -1, 0, 0, scratch_bank, scratch_slot);
                    }
                    if (replay_) {
                        replay_->event(replay_capture::kNvmeJoin, replay_route_call_id_,
                                       static_cast<std::uint32_t>(li), ps_idx,
                                       {replay_capture::Field::S("op", "legacy_ready"),
                                        replay_capture::Field::I("slot_idx", ps_idx),
                                        replay_capture::Field::I("expert", e),
                                        replay_capture::Field::I("hslot", ps_hslot),
                                        replay_capture::Field::U("state", ps_st)});
                    }
                    return true;
                }
                ++serve_la_nvme_inflight_hits;
                ServePfWait w{};
                w.slot  = ps_idx;
                w.hslot = ps_hslot;
                w.li    = li;
                w.exp   = e;
                w.nb    = std::uint32_t(blobs.size());
                w.scratch_bank = scratch_bank;
                w.scratch_slot = scratch_slot;
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    w.dst[b]   = target_fn(b);
                    w.bytes[b] = blobs[b].bytes;
                }
                try {
                    serve_pf_waits.push_back(w);
                } catch (...) {
                    const int references = (!pf_direct_host && admit_host && host_cache) ? 2 : 1;
                    if (!pf_direct_host && admit_host && host_cache &&
                        !post_pf_host_admits.empty() &&
                        post_pf_host_admits.back().slot == ps_idx) {
                        post_pf_host_admits.pop_back();
                    }
                    auto table = pf_pin_table();
                    transport::rollback_pin_registration(table, serve_pf_pins, ps_idx,
                                                         references);
                    throw;
                }
                if (replay_) {
                    replay_->event(replay_capture::kNvmeJoin, replay_route_call_id_,
                                   static_cast<std::uint32_t>(li), ps_idx,
                                   {replay_capture::Field::S("op", "legacy_inflight"),
                                    replay_capture::Field::I("slot_idx", ps_idx),
                                    replay_capture::Field::I("expert", e),
                                    replay_capture::Field::I("hslot", ps_hslot),
                                    replay_capture::Field::U("state", ps_st),
                                    replay_capture::Field::Bool("admit_host", admit_host)});
                }
                return true;
            };
            if (pf_direct_host && try_pf_join()) { return; }
            const std::int32_t hslot = host_cache->lookup(li, e, /*count_stats=*/true);
            if (hslot >= 0) {
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    ExpertBlob bcopy = blobs[b];
                    if (!bcopy.pinned) {
                        const std::byte* hp = host_cache->blob_data(hslot, b);
                        bcopy.pinned = hp;
                        bcopy.pinned_device = hp;
                        bcopy.pinned_region = 0;
                    }
                    add_piece(target_fn(b), bcopy, tier_key_of(li, e, b),
                              -1, 0, 0, scratch_bank, scratch_slot);
                }
                return;
            }
            if (!pf_direct_host && try_pf_join()) { return; }
            if (admit_host && !direct && blobs.size() <= HostExpertCache::kMaxBlobs) {
                bool eligible = true;
                std::uint32_t prefixes[HostExpertCache::kMaxBlobs]{};
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    const auto& blob = blobs[b];
                    if (blob.pinned || blob.stored_bytes || blob.pal2_bytes ||
                        blob.extents.size() != 1 ||
                        blob.extents[0].bytes != blob.bytes) {
                        eligible = false;
                        break;
                    }
                    prefixes[b] = std::uint32_t(blob.extents[0].offset % HostExpertCache::kDirectAlign);
                }
                if (eligible) {
                    const std::int32_t st = host_cache->stage_begin(
                        li, e, std::span<const std::uint32_t>(prefixes, blobs.size()));
                    if (st >= 0) {
                        // Register the staged slot before any piece is added: a throw before the
                        // pending entry exists would strand the slot in the staging state.
                        try {
                            host_stage_pending.push_back({st, std::uint32_t(blobs.size()), force_host_main});
                        } catch (...) {
                            host_cache->stage_abort(st);
                            throw;
                        }
                        for (std::size_t b = 0; b < blobs.size(); ++b) {
                            add_piece(target_fn(b), blobs[b], tier_key_of(li, e, b),
                                      st, std::uint8_t(b), prefixes[b],
                                      scratch_bank, scratch_slot);
                        }
                        return;
                    }
                }
            }
        }
        for (std::size_t b = 0; b < blobs.size(); ++b) {
            add_piece(target_fn(b), blobs[b], tier_key_of(li, e, b),
                      -1, 0, 0, scratch_bank, scratch_slot);
        }
    }

    [[nodiscard]] std::int32_t next_lent(std::size_t li,
                                         std::span<const std::int32_t> taken) const {
        std::int32_t best = -1;
        std::tuple<int, float, std::uint64_t> best_key{};
        for (std::size_t k = 0; k < bank_lent.size(); ++k) {
            if (!bank_lent[k]) { continue; }
            for (std::uint32_t i = 0; i < per_bank; ++i) {
                const auto l = std::int32_t(k * per_bank + i);
                const auto& slot = lent_slots[std::size_t(l)];
                if (slot.layer == std::int32_t(li) && call_routed[std::size_t(slot.expert)]) { continue; }
                if (std::find(taken.begin(), taken.end(), l) != taken.end()) { continue; }
                const auto key =
                    slot.layer < 0
                        ? std::tuple{0, 0.0F, std::uint64_t(0)}
                        : std::tuple{1, tier->priority(std::size_t(slot.layer), slot.expert),
                                     slot.used};
                if (best < 0 || key < best_key) {
                    best     = l;
                    best_key = key;
                }
            }
        }
        return best;
    }

    // Copies a narrow call's missing expert e of layer li into lent slot l.
    void admit_lent(std::int32_t l, std::size_t li, std::int32_t e, ExpertDeliveryStats& delta) {
        const auto& slot = lent_slots[std::size_t(l)];
        if (slot.layer >= 0) {
            point_nowhere(std::size_t(slot.layer), slot.expert);
            ++delta.lent_evictions;
        }
        auto& written = lent_slots[std::size_t(l)].written;
        std::byte* base = lent_base(l);
        add_expert_pieces(li, e, [&](std::size_t b) { return base + slot_offset[b]; },
                          !call_prompt_transport && !(host_prefill_bypass && call_wide));
        for (std::size_t b = 0; b < layers[li].source.experts[std::size_t(e)].size(); ++b) {
            const auto& blob = layers[li].source.experts[std::size_t(e)][b];
            if (!blob.pal2_bytes && written[b] > blob.bytes) {
                zeroes.push_back({base + slot_offset[b] + blob.bytes, written[b] - blob.bytes});
            }
            written[b] = blob.pal2_bytes ? blob.pal2_bytes : blob.bytes;
        }
        point_lent(li, e, l);
        ++delta.lent_admissions;
    }

    // One copy per changed table, from a pinned copy no earlier upload still reads.
    void upload_tables() {
        for (std::size_t li = 0; li < layers.size(); ++li) {
            auto& layer = layers[li];
            if (!layer.dirty) { continue; }
            const int u = layer.next_upload;
            layer.next_upload = 1 - u;
            CUDA_CHECK(ninfer::wait_for_event(layer.uploaded[u]));
            stream_copy(layer.upload[u]->data(), layer.mirror->data(), layer.mirror->size());
            transfer(copies, layer.tables.p, layer.upload[u]->data(), layer.mirror->size(),
                     cudaMemcpyHostToDevice);
            record(layer.uploaded[u], copies);
            layer.dirty = false;
            if (xport_track_enabled) {
                const std::uint64_t gen = ++xport_table_generation[li];
                xport_tracker.mark_table_uploaded(std::uint32_t(li), gen);
            }
        }
    }

    // Return one LPT drive for a physically adjacent packed gate_up/down record, or -1 when the
    // blobs are not a packed pair. This changes placement only, never the reads or their guards.
    int packed_record_drive(const std::vector<ExpertBlob>& blobs,
                            const std::uint64_t load[2], double bw0, double bw1) const noexcept {
        if (!group_physical_records || blobs.size() != 2 ||
            blobs[0].extents.size() != 1 || blobs[1].extents.size() != 1) {
            return -1;
        }
        const auto& first = blobs[0].extents[0];
        const auto& second = blobs[1].extents[0];
        if (first.file != second.file || first.offset + first.bytes != second.offset) {
            return -1;
        }
        const std::uint64_t bytes = first.bytes + second.bytes;
        const double t0 = double(load[0] + bytes) / bw0;
        const double t1 = double(load[1] + bytes) / bw1;
        return (t1 < t0) ? 1 : 0;
    }

    // Queue a host-to-device copy, extending the previous piece when both its source and its
    // target continue it.
    void add_piece(std::byte* target, const ExpertBlob& blob,
                   std::uint64_t tier_key = ~0ULL, std::int32_t host_slot = -1,
                   std::uint8_t host_blob = 0, std::uint32_t host_prefix = 0,
                   std::int16_t scratch_bank = -1, std::int32_t scratch_slot = -1) {
        if (host_slot < 0 && scratch_bank < 0 && scratch_slot < 0 &&
            !pieces.empty() && pieces.back().host_slot < 0 &&
            pieces.back().scratch_bank < 0 && pieces.back().scratch_slot < 0 &&
            !blob.stored_bytes && !pieces.back().stored &&
            !blob.pal2_bytes && !pieces.back().pal2) {
            auto& last = pieces.back();
            const bool target_follows = last.target + last.bytes == target;
            if (target_follows && blob.pinned && last.pinned && blob.pinned_region != 0 &&
                blob.pinned_region == last.region &&
                last.pinned + last.bytes == static_cast<const std::byte*>(blob.pinned) &&
                last.pinned_device + last.bytes ==
                    static_cast<const std::byte*>(device_source(blob))) {
                last.bytes += blob.bytes;
                return;
            }
            if (target_follows && !blob.pinned && !last.pinned) {
                for (const auto& extent : blob.extents) {
                    auto& end = last.extents.back();
                    if (end.file == extent.file && end.offset + end.bytes == extent.offset) {
                        end.bytes += extent.bytes;
                    } else {
                        last.extents.push_back(extent);
                    }
                }
                last.bytes += blob.bytes;
                return;
            }
        }
        Piece piece;
        piece.target = target;
        piece.pinned = static_cast<const std::byte*>(blob.pinned);
        piece.pinned_device = static_cast<const std::byte*>(device_source(blob));
        piece.region = blob.pinned_region;
        piece.extents = blob.extents;
        piece.bytes = blob.bytes;
        piece.stored = blob.stored_bytes;
        piece.pal2 = blob.pal2_bytes;
        piece.rans_version = blob.rans_version;
        piece.tail = blob.zero_tail;
        piece.tier_key = tier_key;
        piece.host_slot = host_slot;
        piece.host_blob = host_blob;
        piece.host_prefix = host_prefix;
        piece.scratch_bank = scratch_bank;
        piece.scratch_slot = scratch_slot;
        if (blob.stored_bytes && tier_key != ~0ULL && rans_tier.growable) {
            if (const auto it = tier_directory.find(tier_key);
                it != tier_directory.end() && it->second.stored == blob.stored_bytes) {
                piece.tier_offset = it->second.offset;
                it->second.stamp = ++tier_clock;
            }
        }
        pieces.push_back(std::move(piece));
    }

    // Zero-copy dual-NVMe stripe splitter for cold_queue (io_uring O_DIRECT):
    // Weighted 62.5%/37.5% 4 MiB stripe (kExpertMirrorPrimary 2.5 MiB) and 512 KiB sub-chunks
    // are preserved from M4; planning now also enforces 4 KiB direct covers, projection
    // scheduling (gate_up first with a bounded starvation quota), per-stripe completion tokens
    // and physical bytes accounting.
    void read_cold_striped(
        std::span<const QueuedFileRead> orig_reads,
        const std::function<void(std::size_t)>& landed = {},
        const std::function<void(std::size_t, std::size_t, std::size_t)>& sub_landed = {},
        const std::vector<XportReadId>* ids = nullptr) {
        auto& logical = rc_logical;
        auto& orig_index = rc_orig_index;
        logical.clear();
        orig_index.clear();
        logical.reserve(orig_reads.size());
        orig_index.reserve(orig_reads.size());
        for (std::size_t i = 0; i < orig_reads.size(); ++i) {
            const auto& r = orig_reads[i];
            if (r.destination.empty()) {
                if (landed) { landed(i); }
                continue;
            }
            transport::LogicalRead lr;
            lr.file = r.file;
            lr.offset = r.offset;
            lr.bytes = r.destination.size();
            lr.projection = (ids && i < ids->size() && (*ids)[i].valid)
                                ? (*ids)[i].key.projection
                                : transport::Projection::Whole;
            lr.order = static_cast<std::uint32_t>(i);
            lr.destination_offset = 0;
            logical.push_back(lr);
            orig_index.push_back(i);
        }
        transport::ColdReadPlanConfig cfg;
        cfg.artifact_files = artifact_files;
        cfg.max_subchunk = cold_subchunk_bytes;
        cfg.direct = true;
        cfg.gate_up_first = xport_enabled && xport_gate_up_first;
        cfg.max_gate_up_lead = cfg.gate_up_first ? xport_gate_up_lead : 0;
        cfg.full_mirror = mirror_is_full;
        cfg.full_mirror_split_max_n = full_mirror_split_max_n;
        cfg.tail_latency_aware = tail_latency_aware_mirror;
        cfg.group_physical_records = group_physical_records;
        cfg.drive_bw[0] = drive_bw_ewma[0].load(std::memory_order_relaxed);
        cfg.drive_bw[1] = drive_bw_ewma[1].load(std::memory_order_relaxed);
        cfg.drive_inflight[0] = drive_inflight_bytes[0].load(std::memory_order_relaxed);
        cfg.drive_inflight[1] = drive_inflight_bytes[1].load(std::memory_order_relaxed);
        const auto plan = transport::plan_cold_reads(logical, cfg);
        auto& sub_reads = rc_sub_reads;
        auto& parent_of = rc_parent_of;
        auto& sub_off_of = rc_sub_off_of;
        auto& sub_len_of = rc_sub_len_of;
        auto& sub_drive = rc_sub_drive;
        auto& sub_tokens = rc_sub_tokens;
        auto& sub_tickets = rc_sub_tickets;
        auto& sub_reported = rc_sub_reported;
        auto& sub_landed_seen = rc_sub_landed_seen;
        auto& sub_inflight = rc_sub_inflight;
        auto& remaining = rc_remaining;
        sub_reads.clear();
        parent_of.clear();
        sub_off_of.clear();
        sub_len_of.clear();
        sub_drive.clear();
        sub_tokens.clear();
        sub_tickets.clear();
        sub_reported.clear();
        sub_landed_seen.clear();
        sub_inflight.clear();
        remaining.assign(orig_reads.size(), 0);
        sub_reads.reserve(plan.size());
        parent_of.reserve(plan.size());
        sub_off_of.reserve(plan.size());
        sub_len_of.reserve(plan.size());
        sub_drive.reserve(plan.size());
        sub_tokens.reserve(plan.size());
        sub_tickets.reserve(plan.size());
        sub_reported.reserve(plan.size());
        sub_landed_seen.reserve(plan.size());
        sub_inflight.reserve(plan.size());
        for (const auto& p : plan) {
            if (p.source_index >= logical.size()) { continue; }
            const std::size_t parent = orig_index[p.source_index];
            const auto& r = orig_reads[parent];
            const std::size_t dest_off = static_cast<std::size_t>(p.offset - r.offset);
            if (dest_off > r.destination.size() || p.bytes > r.destination.size() - dest_off) {
                throw std::logic_error("expert delivery: cold plan outside logical read");
            }
            std::uint8_t* c_dbuf = nullptr;
            std::size_t c_dcap = 0;
            if (r.direct_buf != nullptr) {
                const std::uint64_t c_aligned = p.physical_offset;
                const std::uint64_t orig_aligned = r.offset & ~4095ULL;
                const std::uint64_t delta = c_aligned - orig_aligned;
                const std::size_t need = static_cast<std::size_t>(p.cover_bytes);
                if (delta + need <= r.direct_cap) {
                    c_dbuf = r.direct_buf + delta;
                    c_dcap = need;
                }
            }
            QueuedFileRead q;
            q.file = p.file;
            q.offset = p.offset;
            q.destination = std::span<std::uint8_t>(
                r.destination.data() + dest_off, static_cast<std::size_t>(p.bytes));
            q.sector_aligned = true;
            q.direct_buf = c_dbuf;
            q.direct_cap = c_dcap;
            q.priority = p.schedule_rank;
            const std::size_t sub_idx = sub_reads.size();
            sub_reads.push_back(q);
            parent_of.push_back(parent);
            sub_off_of.push_back(dest_off);
            sub_len_of.push_back(static_cast<std::size_t>(p.bytes));
            sub_drive.push_back(p.drive < 2U ? p.drive : std::uint8_t(0));
            sub_reported.push_back(0);
            sub_landed_seen.push_back(0);
            sub_inflight.push_back(0);
            std::uint64_t token = 0;
            const bool valid_id = ids && parent < ids->size() && (*ids)[parent].valid;
            if (valid_id) {
                transport::RangeSpec spec;
                spec.blob = (*ids)[parent].blob;
                spec.file = p.base_file;
                spec.drive = p.drive;
                spec.offset = p.offset;
                spec.bytes = p.bytes;
                spec.physical_offset = p.physical_offset;
                spec.cover_bytes = p.cover_bytes;
                spec.requires_full_cover = true;
                spec.requires_alignment = true;
                spec.preloaded = false;
                spec.destination_offset = dest_off;
                token = xport_tracker.add_range((*ids)[parent].key, spec);
            }
            sub_tokens.push_back(token);
            if (xport_enabled) {
                const auto now = transport::monotonic_ns();
                sub_tickets.push_back(xport_acct.begin_read(
                    transport::TrafficClass::Demand, p, now));
            } else {
                sub_tickets.push_back({});
            }
            ++remaining[parent];
        }
        if (sub_reads.empty()) { return; }
        if (xport_enabled) {
            // The plan is handed to the queue here; only the queue can say what it accepted.
            const auto now = transport::monotonic_ns();
            for (auto& ticket : sub_tickets) { xport_acct.submit_read(ticket, now); }
        }
        std::uint64_t batch_drive_bytes[2]{0, 0};
        std::uint64_t batch_drive_end_ns[2]{0, 0};
        const std::uint64_t batch_start_ns = transport::monotonic_ns();
        for (std::size_t i = 0; i < sub_reads.size(); ++i) {
            const std::uint8_t d = sub_drive[i];
            const std::uint64_t nb = sub_reads[i].destination.size();
            drive_inflight_bytes[d].fetch_add(nb, std::memory_order_relaxed);
            demand_inflight_bytes.fetch_add(nb, std::memory_order_relaxed);
            sub_inflight[i] = 1;
        }
        auto release_inflight = [&](std::size_t i) {
            if (i < sub_inflight.size() && sub_inflight[i]) {
                sub_inflight[i] = 0;
                const std::uint8_t d = sub_drive[i];
                const std::uint64_t nb = sub_reads[i].destination.size();
                drive_inflight_bytes[d].fetch_sub(nb, std::memory_order_relaxed);
                demand_inflight_bytes.fetch_sub(nb, std::memory_order_relaxed);
            }
        };
        auto landed_cb = [&](std::size_t sub_idx) {
            const std::size_t p = parent_of[sub_idx];
            sub_landed_seen[sub_idx] = 1;
            if (sub_landed) {
                sub_landed(p, sub_off_of[sub_idx], sub_len_of[sub_idx]);
            }
            // The H2D copy for this stripe is queued inside sub_landed: it is device work for the
            // projection's destination and must be noted before that destination is sealed.
            if (sub_tokens[sub_idx] != 0 && ids && p < ids->size() && (*ids)[p].valid) {
                xport_note_work((*ids)[p].key, sub_len_of[sub_idx],
                                transport::DeviceWorkKind::Payload);
            }
            if (remaining[p] > 0 && --remaining[p] == 0 && landed) { landed(p); }
        };
        auto submitted_cb = [&](std::size_t sub_idx) {
            if (!xport_enabled || sub_idx >= sub_tickets.size()) { return; }
            xport_acct.accept_read(sub_tickets[sub_idx], transport::monotonic_ns());
        };
        auto result_cb = [&](const QueuedReadResult& res) {
            if (res.index >= sub_reported.size() || sub_reported[res.index]) { return; }
            sub_reported[res.index] = 1;
            release_inflight(res.index);
            if (res.error == 0) {
                const std::uint8_t d = sub_drive[res.index];
                batch_drive_bytes[d] += sub_reads[res.index].destination.size();
                batch_drive_end_ns[d] = transport::monotonic_ns();
            }
            const auto& q = sub_reads[res.index];
            std::uint64_t prefix = 0;
            if (res.direct) { prefix = q.offset & 4095ULL; }
            std::uint64_t logical_read = 0;
            if (res.error == 0) {
                const std::uint64_t have = res.bytes_read;
                logical_read = have > prefix
                                   ? std::min<std::uint64_t>(q.destination.size(), have - prefix)
                                   : 0;
            }
            const std::uint64_t cover_read = res.bytes_read;
            const auto now = transport::monotonic_ns();
            const bool never_submitted = res.fate == QueuedReadFate::NeverSubmitted;
            // A successful physical read whose H2D callback was skipped after an earlier failure
            // (FileReadQueue latches the first error) must not publish readiness.
            const bool failed = res.error != 0 || never_submitted ||
                                !sub_landed_seen[res.index];
            if (xport_enabled) {
                transport::TransportAccounting::ReadResult ar;
                ar.bytes_returned = cover_read;
                ar.cover_returned = cover_read;
                ar.bytes_validated = failed ? 0 : logical_read;
                ar.cover_validated = failed ? 0 : cover_read;
                ar.failed = res.error != 0;
                ar.cancelled = res.fate == QueuedReadFate::Cancelled;
                ar.retried = res.attempts > 1;
                ar.exact_cover = cover_read == q.destination.size();
                ar.tail_short = res.error == 0 && cover_read < q.destination.size();
                ar.completed_ns = now;
                xport_acct.complete_read(sub_tickets[res.index], ar);
            }
            if (sub_tokens[res.index] != 0) {
                transport::RangeCompletion rc;
                rc.bytes_read = failed ? 0 : logical_read;
                rc.cover_bytes_read = failed ? 0 : cover_read;
                rc.error = failed ? (res.error != 0 ? res.error : -1) : 0;
                rc.partial = false;
                rc.completed_ns = now;
                const auto outcome = xport_tracker.complete_range(sub_tokens[res.index], rc);
                if (outcome == transport::CompletionOutcome::Duplicate) {
                    xport_acct.record_duplicate_callback(transport::TrafficClass::Demand);
                }
                // The real per-read callback: if this projection is now genuinely complete, seal it
                // and record its fence while unrelated reads of this batch are still outstanding.
                const std::size_t p = parent_of[res.index];
                if (ids && p < ids->size() && (*ids)[p].valid) {
                    xport_try_seal((*ids)[p].key);
                }
            }
        };
        try {
            cold_queue->read(sub_reads, landed_cb, result_cb, submitted_cb);
        } catch (...) {
            const auto now = transport::monotonic_ns();
            for (std::size_t i = 0; i < sub_reported.size(); ++i) {
                release_inflight(i);
                if (sub_reported[i]) { continue; }
                sub_reported[i] = 1;
                if (xport_enabled) {
                    xport_acct.complete_read(sub_tickets[i], 0, 0, true, false,
                                             false, now);
                }
                if (sub_tokens[i] != 0) {
                    (void)xport_tracker.reject_range(sub_tokens[i], -1);
                }
            }
            throw;
        }
        // Update per-drive EWMA bandwidth on substantial batches (>= 2 MiB on a drive).
        if (mirror_is_full) {
            for (int d = 0; d < 2; ++d) {
                if (batch_drive_bytes[d] >= (16ULL << 20) && batch_drive_end_ns[d] > batch_start_ns) {
                    const double dt = double(batch_drive_end_ns[d] - batch_start_ns) * 1e-9;
                    if (dt > 1e-4) {
                        const double sample =
                            std::clamp(double(batch_drive_bytes[d]) / dt, 1.5e9, 7.5e9);
                        const double prev = drive_bw_ewma[d].load(std::memory_order_relaxed);
                        drive_bw_ewma[d].store(0.85 * prev + 0.15 * sample,
                                               std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    // Several reads share one bounded half. `sub_landed` fires immediately per completed NVMe stripe
    // so H2D overlaps the slower drive; `landed` fires once the whole logical read has completed.
    void read_now(std::span<const FileRead> reads,
                  const std::function<void(std::size_t)>& landed = {},
                  const std::function<void(std::size_t, std::size_t, std::size_t)>& sub_landed = {},
                  const std::vector<XportReadId>* ids = nullptr) {
        const bool use_cold_queue =
            cold_queue && !reads.empty() &&
            (cold_direct_all || (cold_demand && std::all_of(reads.begin(), reads.end(), [](const auto& r) {
                return !(r.offset % 512) && !(r.destination.size() % 512);
            })));
        if (use_cold_queue) {
            std::vector<QueuedFileRead> batch;
            batch.reserve(reads.size());
            const bool have_direct_meta =
                (batch_direct_bufs.size() >= reads.size() && batch_direct_caps.size() >= reads.size() &&
                 reads.data() == batch_reads.data());
            for (std::size_t i = 0; i < reads.size(); ++i) {
                const auto& r = reads[i];
                QueuedFileRead q;
                q.file = r.file;
                q.offset = r.offset;
                q.destination = r.destination;
                q.sector_aligned = true;
                if (have_direct_meta && batch_direct_bufs[i] != nullptr) {
                    q.direct_buf = batch_direct_bufs[i];
                    q.direct_cap = batch_direct_caps[i];
                }
                batch.push_back(q);
            }
            const std::vector<XportReadId>* use_ids =
                (ids && ids->size() == reads.size()) ? ids : nullptr;
            try {
                read_cold_striped(batch, landed, sub_landed, use_ids);
            } catch (const DirectReadUnsupported&) {
                cold_queue.reset();
                cold_direct_all = false;
                std::fprintf(stderr, "cold experts: direct read unsupported, using pread\n");
            }
            if (cold_queue) {
                if (!cold_reported) {
                    std::fprintf(stderr,
                                 "cold experts: %s O_DIRECT streaming read succeeded (zero-copy=%d, dual-stripe=%d, sub-h2d=%d)\n",
                                 cold_queue->backend(), have_direct_meta ? 1 : 0,
                                 artifact_files != 0 ? 1 : 0, sub_landed ? 1 : 0);
                    cold_reported = true;
                }
                return;
            }
        }
        files->read(reads, [&](std::size_t i) {
            if (sub_landed && !reads[i].destination.empty()) {
                sub_landed(i, 0, reads[i].destination.size());
            }
            if (landed) { landed(i); }
        });
    }

    // The window file a direct read of `file` at `offset` goes to: with a drive mirror, the
    // mirror's copy for an odd stripe, as read_now() picks.
    [[nodiscard]] std::size_t window_file(std::size_t file, std::uint64_t offset) const noexcept {
        return artifact_files != 0 && expert_mirror_copy(offset) == 1 ? file + artifact_files
                                                                      : file;
    }

    [[nodiscard]] const std::uint8_t* in_window(std::uint64_t at) const noexcept {
        return reinterpret_cast<const std::uint8_t*>(direct->data() + at);
    }

    // `stream` takes the copies of the functions that flush pieces and reads: `copies`, or
    // `ahead_copies` for the next layer's bank.
    // With `share`, the CPU share's reads join this submission after the staged ones: they overlap
    // the copies' reads instead of starting when the last copy is queued, and share_read_us takes
    // their part of its time by bytes.
    void flush_reads(cudaStream_t stream, std::vector<FileRead>* share = nullptr,
                     ExpertDeliveryStats* delta_out = nullptr) {
        const bool use_unified =
            unified_async_io && cold_demand && !direct && !xport_enabled &&
            share == nullptr && cold_queue != nullptr;
        if (use_unified) {
            if (!batch_reads.empty() || !serve_async_joined_slots.empty()) {
                flush_unified_async_demand(stream, delta_out);
            }
            return;
        }
        if (unified_async_io && cold_queue &&
            (cold_queue->async_inflight() > 0 || !serve_async_joined_slots.empty())) {
            // Non-unified path (e.g. share != nullptr CPU overlap or wide): drain live async
            // prefetch ops WITH handle_async_pf_completion(..., stream) BEFORE cold_queue->read()
            // so drain_async({}) is never called with live kAsyncGroupPf ops!
            auto pf_drain_cb = [&](std::uint64_t tag, const QueuedReadResult& res) {
                if ((tag & kAsyncTagPfBit) != 0) {
                    handle_async_pf_completion(tag, res, stream);
                }
            };
            if (cold_queue->async_inflight() > 0) {
                cold_queue->drain_async(pf_drain_cb);
            }
            run_joined_async_fallbacks(stream, delta_out);
        }
        if (batch_reads.empty() && direct_reads.empty()) { return; }
        const bool used_staging = (staging_cursor > 0 || direct != nullptr);
        if (used_staging) { CUDA_CHECK(ninfer::wait_for_event(copied[half])); }
        if (direct) {
            direct->read(direct_reads);
            transfer_batch(stream, batch_copies, cudaMemcpyDefault);
        } else {
            // Copy i takes the bytes of read i, and leaves while the later reads are under way.
            const std::size_t staged = batch_reads.size();
            double staged_bytes = 0, share_bytes = 0;
            if (share != nullptr) {
                for (const auto& read : batch_reads) { staged_bytes += double(read.destination.size()); }
                for (const auto& read : *share) { share_bytes += double(read.destination.size()); }
                batch_reads.insert(batch_reads.end(), share->begin(), share->end());
            }
            batch_xport.resize(batch_reads.size());
            const auto reading = std::chrono::steady_clock::now();
            demand_io_active.store(true, std::memory_order_release);
            if (xport_enabled) { xport_pf_gate.begin_demand(); }
            try {
                read_now(
                    batch_reads,
                    [&](std::size_t i) {
                        if (i >= staged) { return; }
                        if (i < batch_host_slots.size() && batch_host_slots[i] >= 0) {
                            complete_host_stage_blob(batch_host_slots[i]);
                        }
                    },
                    [&](std::size_t i, std::size_t sub_off, std::size_t sub_len) {
                        if (i >= staged || sub_len == 0) { return; }
                        const auto& copy = batch_copies[i];
                        transfer(stream, static_cast<std::uint8_t*>(copy.target) + sub_off,
                                 copy.source + sub_off, sub_len, cudaMemcpyHostToDevice);
                    },
                    &batch_xport);
            } catch (...) {
                demand_io_active.store(false, std::memory_order_release);
                if (xport_enabled) { xport_pf_gate.end_demand(); }
                // The failed read may have landed H2D copies whose sources are host staging
                // slots. Wait for those copies before returning the slots to the free pool.
                record(copied[half], stream);
                CUDA_CHECK(ninfer::wait_for_event(copied[half]));
                abort_host_stages();
                batch_direct_bufs.clear();
                batch_direct_caps.clear();
                batch_host_slots.clear();
                batch_xport.clear();
                throw;
            }
            demand_io_active.store(false, std::memory_order_release);
            if (xport_enabled) { xport_pf_gate.end_demand(); }
            if (share != nullptr) {
                share_read_us = std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - reading).count() *
                                share_bytes / (staged_bytes + share_bytes);
            }
        }
        if (used_staging) {
            record(copied[half], stream);
            half = 1 - half;
        }
        batch_reads.clear();
        batch_xport.clear();
        batch_direct_bufs.clear();
        batch_direct_caps.clear();
        batch_host_slots.clear();
        direct_reads.clear();
        batch_copies.clear();
        staging_cursor = 0;
    }

    // Direct reads: each extent's cover in the half being filled (whole blocks, so the cursor
    // stays on a block and a half's room always exceeds a lead), its copy out of the window.
    void stage_direct(const Piece& piece, ExpertDeliveryStats& delta, cudaStream_t stream) {
        std::uint64_t destination = 0;
        for (const auto& extent : piece.extents) {
            std::uint64_t within = 0;
            while (within < extent.bytes) {
                if (staging_cursor == half_bytes) { flush_reads(stream); }
                const std::uint64_t offset = extent.offset + within;
                const std::uint64_t at     = half * half_bytes + staging_cursor;
                const auto bytes = std::min(extent.bytes - within,
                                            half_bytes - staging_cursor - direct_lead(offset));
                direct_reads.push_back({window_file(extent.file, offset), offset, bytes, at});
                batch_copies.push_back({piece.target + destination,
                                        in_window(at + direct_lead(offset)), std::size_t(bytes)});
                staging_cursor += direct_cover(offset, bytes);
                destination += bytes;
                within += bytes;
                delta.read_bytes += bytes;
            }
        }
    }

    void stage(const Piece& piece, ExpertDeliveryStats& delta, cudaStream_t stream) {
        if (direct) {
            stage_direct(piece, delta, stream);
            return;
        }
        XportReadId xid;
        (void)xport_decode_piece(piece, xid);
        if (piece.host_slot >= 0 && host_cache && piece.extents.size() == 1) {
            const auto& extent = piece.extents[0];
            auto* dbuf = host_cache->stage_buf(piece.host_slot, piece.host_blob);
            const std::size_t dcap = host_cache->blob_cap(piece.host_slot, piece.host_blob);
            auto* logical = dbuf + piece.host_prefix;
            batch_reads.push_back({extent.file, extent.offset,
                                   {logical, std::size_t(extent.bytes)}});
            batch_xport.push_back(xid);
            batch_direct_bufs.push_back(dbuf);
            batch_direct_caps.push_back(dcap);
            batch_host_slots.push_back(piece.host_slot);
            batch_copies.push_back({piece.target, logical, std::size_t(extent.bytes)});
            delta.read_bytes += extent.bytes;
            return;
        }
        std::uint64_t destination = 0;
        for (const auto& extent : piece.extents) {
            std::uint64_t within = 0;
            while (within < extent.bytes) {
                if (cold_queue && cold_direct_all) {
                    const std::uint64_t aligned_cur = (staging_cursor + 4095ULL) & ~4095ULL;
                    const std::uint64_t off = extent.offset + within;
                    const std::uint64_t pfx = off & 4095ULL;
                    const std::uint64_t max_rem =
                        aligned_cur + 8192ULL <= half_bytes ? (half_bytes - aligned_cur - pfx) : 0;
                    if (max_rem < 4096ULL) {
                        flush_reads(stream);
                        continue;
                    }
                    const std::uint64_t bytes = std::min(extent.bytes - within, max_rem);
                    const std::uint64_t need = (pfx + bytes + 4095ULL) & ~4095ULL;
                    if (aligned_cur + need > half_bytes) {
                        flush_reads(stream);
                        continue;
                    }
                    auto* dbuf = static_cast<std::uint8_t*>(staging->data()) +
                                 half * half_bytes + aligned_cur;
                    auto* logical = dbuf + pfx;
                    batch_reads.push_back({extent.file, off, {logical, std::size_t(bytes)}});
                    batch_xport.push_back(xid);
                    batch_direct_bufs.push_back(dbuf);
                    batch_direct_caps.push_back(std::size_t(need));
                    batch_host_slots.push_back(-1);
                    batch_copies.push_back({piece.target + destination, logical, std::size_t(bytes)});
                    staging_cursor = aligned_cur + need;
                    destination += bytes;
                    within += bytes;
                    delta.read_bytes += bytes;
                } else {
                    if (staging_cursor == half_bytes) { flush_reads(stream); }
                    auto* buffer = static_cast<std::uint8_t*>(staging->data()) +
                                   half * half_bytes + staging_cursor;
                    const auto bytes = std::min(extent.bytes - within, half_bytes - staging_cursor);
                    batch_reads.push_back({extent.file, extent.offset + within,
                                           {buffer, std::size_t(bytes)}});
                    batch_xport.push_back(xid);
                    batch_direct_bufs.push_back(nullptr);
                    batch_direct_caps.push_back(0);
                    batch_host_slots.push_back(-1);
                    batch_copies.push_back({piece.target + destination, buffer, std::size_t(bytes)});
                    staging_cursor += bytes;
                    destination += bytes;
                    within += bytes;
                    delta.read_bytes += bytes;
                }
            }
        }
    }

    RansStage& rans_stage(cudaStream_t stream) {
        return stream == copies ? rans_call : stream == rounds ? rans_round : rans_ahead;
    }

    // Drops the tier's least recently used entries until `bytes` fit (or it is empty).
    void tier_evict(std::uint64_t bytes) {
        while (!tier_directory.empty() &&
               tier_arena.largest_free() < CompressedArena::round(bytes)) {
            auto oldest = tier_directory.begin();
            for (auto it = tier_directory.begin(); it != tier_directory.end(); ++it) {
                if (it->second.stamp < oldest->second.stamp) { oldest = it; }
            }
            tier_forget(oldest);
        }
    }
    void tier_forget(std::map<std::uint64_t, TierEntry>::iterator it) {
        const std::uint64_t key = it->first;
        const bool unique = it->second.unique;
        tier_arena.free(it->second.offset, it->second.stored);
        tier_directory.erase(it);
        tier_blobs.fetch_sub(1, std::memory_order_relaxed);
        if (const auto sibling = tier_directory.find(key ^ 1);
            sibling != tier_directory.end()) {
            tier_experts.fetch_sub(1, std::memory_order_relaxed);
            if (unique || sibling->second.unique) {
                tier_unique.fetch_sub(1, std::memory_order_relaxed);
                sibling->second.unique = false;
            }
        }
    }
    // Retains the staged bytes at `source` (device) under `key`: a device copy on `stream`
    // queued with the stage's other work, decoded by later misses instead of a bus copy.
    void tier_retain(RansStage& stage, std::uint64_t key, const std::byte* source,
                     std::uint64_t stored, bool unique) {
        if (!rans_tier.growable || !rans_tier.growable.mapped_bytes() ||
            tier_directory.contains(key)) {
            return;
        }
        auto offset = tier_arena.allocate(stored);
        if (!offset) {
            tier_evict(stored);
            offset = tier_arena.allocate(stored);
            if (!offset) { return; }
        }
        if (!rans_tier.growable.mapped(*offset, stored)) {
            tier_arena.free(*offset, stored);
            return;
        }
        stage.tier_copies.push_back({static_cast<std::byte*>(rans_tier.p) + *offset,
                                     reinterpret_cast<const std::uint8_t*>(source),
                                     std::size_t(stored)});
        const bool completes = tier_directory.contains(key ^ 1);
        tier_directory.emplace(
            key, TierEntry{*offset, stored, ++tier_clock, completes && unique});
        stage.tier_keys.push_back(key);
        tier_blobs.fetch_add(1, std::memory_order_relaxed);
        if (completes) {
            tier_experts.fetch_add(1, std::memory_order_relaxed);
            if (unique) { tier_unique.fetch_add(1, std::memory_order_relaxed); }
        }
    }

    // One descriptor upload + kernel for `jobs` on `stream`.
    void decode_jobs(cudaStream_t stream, RansStage& stage,
                     const std::vector<Mxfp4RansJob>& jobs, std::uint32_t max_segments) {
        const int u = stage.next_upload;
        stage.next_upload = 1 - u;
        CUDA_CHECK(ninfer::wait_for_event(stage.uploaded[u]));
        std::memcpy(stage.host_jobs[u]->data(), jobs.data(),
                    jobs.size() * sizeof(Mxfp4RansJob));
        transfer(stream, stage.descriptors[u].p, stage.host_jobs[u]->data(),
                 jobs.size() * sizeof(Mxfp4RansJob), cudaMemcpyHostToDevice);
        launch(stream);
        bool any_v1 = false, any_v2 = false;
        for (const auto& j : jobs) {
            if (j.reserved == 2) { any_v2 = true; } else { any_v1 = true; }
        }
        const auto* base_dev = static_cast<const Mxfp4RansJob*>(stage.descriptors[u].p);
        if (any_v2 && !any_v1) {
            mxfp4_rans_v2_decode_gpu(base_dev, std::uint32_t(jobs.size()), max_segments,
                                     rans_error_device, stream);
        } else if (any_v1 && !any_v2) {
            mxfp4_rans_decode_gpu(base_dev, std::uint32_t(jobs.size()), max_segments,
                                  rans_error_device, stream);
        } else {
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                const auto segs = std::uint32_t(
                    jobs[i].raw_bytes /
                    (jobs[i].reserved == 2 ? kMxfp4SegmentBytesV2 : kMxfp4SegmentBytes));
                if (jobs[i].reserved == 2) {
                    mxfp4_rans_v2_decode_gpu(base_dev + i, 1, segs, rans_error_device, stream);
                } else {
                    mxfp4_rans_decode_gpu(base_dev + i, 1, segs, rans_error_device, stream);
                }
            }
        }
        record(stage.uploaded[u], stream);
    }

    // Launches a stage's decodes on `stream`: its staged pinned copies first, then the
    // ready jobs; with `file_ready` (the caller flushed the file reads) also the tier
    // retentions and the file-backed jobs. Splitting the two lets RAM-backed experts
    // decode while the host is still blocked reading file-backed ones.
    void launch_decode(cudaStream_t stream, RansStage& stage, bool file_ready = true) {
        transfer_batch(stream, stage.copies, cudaMemcpyHostToDevice);
        stage.copies.clear();
        launch(stream);
        if (!stage.pending.empty()) {
            decode_jobs(stream, stage, stage.pending, stage.max_segments);
            stage.pending.clear();
            stage.max_segments = 0;
        }
        if (!file_ready) { return; }
        if (!stage.tier_copies.empty()) {
            transfer_batch(stream, stage.tier_copies, cudaMemcpyDeviceToDevice);
            stage.tier_copies.clear();
            launch(stream);
        }
        if (!stage.pending_file.empty()) {
            decode_jobs(stream, stage, stage.pending_file, stage.max_segments_file);
            stage.pending_file.clear();
            stage.max_segments_file = 0;
        }
        stage.tier_keys.clear();
    }

    // Stages one NMR1 piece: its stored bytes into the stream's arena (a pinned copy, or
    // file reads through the staging halves like stage()), and a decode job to its target.
    // A full arena decodes what it holds first; same-stream order makes the reuse safe.
    void stage_rans(const Piece& piece, ExpertDeliveryStats& delta, cudaStream_t stream) {
        auto& stage = rans_stage(stream);
        if (piece.tier_offset != ~0ULL) {
            if (stage.pending.size() == kRansJobs) { launch_decode(stream, stage, false); }
            stage.pending.push_back(
                {static_cast<const std::byte*>(rans_tier.p) + piece.tier_offset,
                 piece.target, std::uint32_t(piece.stored), std::uint32_t(piece.bytes),
                 std::uint32_t(piece.tail), 0});
            stage.max_segments = std::max(
                stage.max_segments, std::uint32_t(piece.bytes / kMxfp4SegmentBytes));
            return;
        }
        const std::uint64_t room = CompressedArena::round(piece.stored);
        if (stage.cursor + room > kRansArenaBytes || stage.pending.size() == kRansJobs ||
            stage.pending_file.size() == kRansJobs) {
            flush_reads(stream);
            launch_decode(stream, stage);
            stage.cursor = 0;
        }
        auto* at = static_cast<std::byte*>(stage.arena.p) + stage.cursor;
        if (piece.pinned) {
            stage.copies.push_back(
                {at, reinterpret_cast<const std::uint8_t*>(piece.pinned),
                 std::size_t(piece.stored),
                 reinterpret_cast<const std::uint8_t*>(piece.pinned_device)});
        } else {
            std::uint64_t destination = 0;
            for (const auto& extent : piece.extents) {
                std::uint64_t within = 0;
                while (within < extent.bytes) {
                    if (staging_cursor == half_bytes) { flush_reads(stream); }
                    auto* buffer = static_cast<std::uint8_t*>(staging->data()) +
                                   half * half_bytes + staging_cursor;
                    const auto bytes =
                        std::min(extent.bytes - within, half_bytes - staging_cursor);
                    batch_reads.push_back({extent.file, extent.offset + within,
                                           {buffer, std::size_t(bytes)}});
                    batch_copies.push_back({at + destination, buffer, std::size_t(bytes)});
                    staging_cursor += bytes;
                    destination += bytes;
                    within += bytes;
                    delta.read_bytes += bytes;
                }
            }
        }
        const std::uint32_t segs = std::uint32_t(
            piece.bytes / (piece.rans_version == 2 ? kMxfp4SegmentBytesV2 : kMxfp4SegmentBytes));
        if (piece.pinned) {
            stage.pending.push_back({at, piece.target, std::uint32_t(piece.stored),
                                     std::uint32_t(piece.bytes), std::uint32_t(piece.tail),
                                     piece.rans_version});
            stage.max_segments = std::max(stage.max_segments, segs);
        } else {
            stage.pending_file.push_back({at, piece.target, std::uint32_t(piece.stored),
                                          std::uint32_t(piece.bytes),
                                          std::uint32_t(piece.tail), piece.rans_version});
            stage.max_segments_file = std::max(stage.max_segments_file, segs);
        }
        stage.cursor += room;
        if (piece.tier_key != ~0ULL) {
            tier_retain(stage, piece.tier_key, at, piece.stored, !piece.pinned);
        }
    }

    // After a stream's decodes have finished: a malformed stream anywhere since the last
    // check is fatal here rather than a wrong expert later.
    void check_rans() {
        if (!any_rans) { return; }
        if (*static_cast<volatile std::uint32_t*>(rans_error_host->data())) {
            throw std::runtime_error("expert delivery: malformed NMR1 stream");
        }
    }

    void flush_pieces(ExpertDeliveryStats& delta, cudaStream_t stream) {
        if (!serve_host_demotes.empty() && host_cache) {
            XportClassGuard bg(*this, transport::TrafficClass::Background);
            for (const auto& dm : serve_host_demotes) {
                for (std::uint32_t b = 0; b < dm.nb; ++b) {
                    transfer(stream, host_cache->stage_buf(dm.hslot, b), dm.src_dev[b],
                             std::size_t(dm.bytes[b]), cudaMemcpyDeviceToHost);
                }
            }
        }
        const transport::TrafficClass copy_class =
            xport_class == transport::TrafficClass::Background
                ? transport::TrafficClass::Background
                : transport::TrafficClass::Demand;
        XportClassGuard dg(*this, copy_class);
        std::vector<XportReadId> piece_ids;
        // Destination spans of this flush, used to attribute zero tails and visibility uploads to
        // the projection whose destination they touch.
        struct DestSpan {
            std::byte* base = nullptr;
            std::uint64_t bytes = 0;
            transport::TransferKey key{};
        };
        std::vector<DestSpan> dest_spans;
        bool tracking = false;
        if (xport_track_enabled) {
            xport_fence_allowed = xport_split_ready && stream == copies && !call_wide;
            // A later flush must not silently discard a completion the consumer still needs:
            // drain the fences first and refuse the new generation if work is still live.
            if (!xport_tracker.can_begin_request()) { xport_poll_fences(); }
            if (!xport_tracker.can_begin_request()) {
                ++xport_request_refused;
                tracking = false;
            } else {
                ++xport_request;
#ifdef NINFER_HY41_T2_READY_FIRST
                {
                    std::lock_guard t2lk(t2_flush_mu);
                    t2_flush_to_handshake[xport_request] =
                        t2_active_serve_seq.load(std::memory_order_acquire);
                    const std::uint64_t floor =
                        xport_request > 256 ? xport_request - 256 : 0;
                    auto it = t2_flush_to_handshake.begin();
                    while (it != t2_flush_to_handshake.end() && it->first < floor) {
                        it = t2_flush_to_handshake.erase(it);
                    }
                }
#endif
                tracking = xport_tracker.begin_request(xport_request) != 0;
            }
        } else {
            xport_fence_allowed = false;
        }
        xport_pending_projections.clear();
        xport_key_zeroes.clear();
        xport_tail_zeroes.clear();
        xport_flush_stream = stream;
        if (!tracking) {
            // M4 order: every zero tail is queued at the end of the flush, in the original order.
            xport_tail_zeroes = zeroes;
            zeroes.clear();
        } else {
            piece_ids.resize(pieces.size());
            std::map<transport::TransferKey, std::uint64_t> expected;
            std::map<transport::TransferKey, std::uint64_t> expected_payload;
            std::map<transport::TransferKey, bool> split_ok;
            std::map<transport::TransferKey, transport::DestinationRef> destinations;
            std::map<transport::TransferKey, int> writers;
            auto note_span = [&](const transport::TransferKey& key, std::byte* base,
                                 std::uint64_t bytes) {
                DestSpan span;
                span.base = base;
                span.bytes = bytes;
                span.key = key;
                if (base != nullptr) { dest_spans.push_back(span); }
            };
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                if (!xport_decode_piece(pieces[i], piece_ids[i])) { continue; }
                const auto& id = piece_ids[i];
                expected[id.key] += pieces[i].bytes;
                expected_payload[id.key] += pieces[i].pinned && !pieces[i].stored
                                               ? (pieces[i].pal2 ? pieces[i].pal2 : pieces[i].bytes)
                                               : pieces[i].bytes;
                split_ok[id.key] = split_ok[id.key] || id.split_ok;
                destinations[id.key] = id.destination;
                if (!id.split_ok) { ++xport_unidentified_destinations; }
                if (id.destination.kind == transport::DestinationKind::Bank) { continue; }
                const std::uint32_t blob = id.blob;
                const std::uint64_t span_bytes =
                    blob < slot_size.size() ? slot_size[blob] : pieces[i].bytes;
                ++writers[id.key];
                note_span(id.key, pieces[i].target, span_bytes);
            }
            // Joined prefetch waits contribute their own destinations and expectations: their H2D
            // copies are queued later in this flush and must be attributed before sealing.
            for (const auto& w : serve_pf_waits) {
                const auto& blobs = layers[w.li].source.experts[std::size_t(w.exp)];
                for (std::uint32_t b = 0; b < w.nb; ++b) {
                    Piece probe{};
                    probe.target = w.dst[b];
                    probe.bytes = blobs[b].bytes;
                    probe.tier_key = tier_key_of(w.li, w.exp, b);
                    probe.scratch_bank = w.scratch_bank;
                    probe.scratch_slot = w.scratch_slot;
                    XportReadId id;
                    if (!xport_decode_piece(probe, id)) { continue; }
                    expected[id.key] += probe.bytes;
                    expected_payload[id.key] += probe.bytes;
                    split_ok[id.key] = split_ok[id.key] || id.split_ok;
                    destinations[id.key] = id.destination;
                    if (!id.split_ok) { ++xport_unidentified_destinations; }
                    if (id.destination.kind == transport::DestinationKind::Bank) { continue; }
                    const std::uint32_t blob = id.blob;
                    const std::uint64_t span_bytes =
                        blob < slot_size.size() ? slot_size[blob] : probe.bytes;
                    ++writers[id.key];
                    note_span(id.key, probe.target, span_bytes);
                }
            }
            // A D2D promotion writes into a destination too: count it as a writer.
            for (const auto& d2d : serve_d2d_copies) {
                for (const auto& span : dest_spans) {
                    const auto* base = static_cast<const std::byte*>(d2d.dst);
                    if (base >= span.base && base < span.base + span.bytes) {
                        ++writers[span.key];
                        expected_payload[span.key] += d2d.bytes;
                        break;
                    }
                }
            }
            // Zero tails belong to the destination they re-zero. Only single-writer,
            // split-eligible destinations when early fencing is enabled queue their tails at
            // their own early seal point; multi-writer, unidentified, and default-off paths keep
            // M4's end-of-flush tail order.
            std::map<transport::TransferKey, std::uint64_t> expected_padding;
            for (const auto& [target, bytes] : zeroes) {
                const transport::TransferKey* owner = nullptr;
                for (const auto& span : dest_spans) {
                    if (target >= span.base && target < span.base + span.bytes) {
                        owner = &span.key;
                        break;
                    }
                }
                if (owner != nullptr) { expected_padding[*owner] += bytes; }
                if (xport_fence_allowed && owner != nullptr && writers[*owner] == 1 &&
                    split_ok[*owner]) {
                    xport_key_zeroes[*owner].push_back(transport::ZeroTailRange{target, bytes});
                } else {
                    xport_tail_zeroes.push_back({target, bytes});
                }
            }
            zeroes.clear();
            for (const auto& [key, bytes] : expected) {
                const bool ok = split_ok[key];
                // Only a projection that will publish a device event needs a visibility gate; the
                // default path keeps M4's later table upload and requires nothing.
                const bool require_visibility = xport_fence_allowed;
                const std::uint64_t required_table =
                    require_visibility
                        ? xport_table_generation[key.layer] + (layers[key.layer].dirty ? 1 : 0)
                        : 0;
                const std::uint64_t required_range =
                    require_visibility ? xport_range_generation_counter + (ranges_dirty ? 1 : 0)
                                       : 0;
                xport_tracker.declare(key, bytes, /*table_required=*/require_visibility,
                                      destinations[key], {}, expected_payload[key],
                                      expected_padding[key], writers[key] == 1);
                if (require_visibility) {
                    xport_tracker.require_table_generation(key, required_table);
                    if (required_range != 0) {
                        xport_tracker.require_range_generation(key, required_range);
                    }
                }
                if (!ok) { ++xport_whole_fallbacks; }
                xport_pending_projections.push_back(key);
            }
            // Ordered visibility before any projection fence: the lent-range block and every
            // dirty address table go out on this stream, and only an actually queued update marks
            // its generation uploaded.
            if (xport_fence_allowed) { xport_upload_visibility(stream); }
        }
        std::vector<StagedCopy> pinned;
        pinned.reserve(pieces.size());
        // Issue all pinned (HostTier RAM hit) H2D copies first as one contiguous batch so the
        // GPU copy engine is immediately saturated while dual-NVMe io_uring reads cold misses.
        for (const auto& piece : pieces) {
            if (!piece.stored && piece.pinned) {
                const std::uint64_t copy_bytes = piece.pal2 ? piece.pal2 : piece.bytes;
                pinned.push_back({piece.target, reinterpret_cast<const std::uint8_t*>(piece.pinned),
                                  static_cast<std::size_t>(copy_bytes),
                                  reinterpret_cast<const std::uint8_t*>(piece.pinned_device)});
            }
            delta.copied_bytes += piece.stored ? piece.stored : (piece.pal2 ? piece.pal2 : piece.bytes);
        }
        // Coalesce contiguous pinned copies (same target/source continuation) before the batch.
        std::vector<StagedCopy> pinned_merged;
        pinned_merged.reserve(pinned.size());
        for (const auto& copy : pinned) {
            if (!pinned_merged.empty()) {
                auto& last = pinned_merged.back();
                const std::uint8_t* last_dev =
                    last.device_source ? last.device_source : last.source;
                const std::uint8_t* this_dev =
                    copy.device_source ? copy.device_source : copy.source;
                if (static_cast<std::uint8_t*>(last.target) + last.bytes == copy.target &&
                    last.source + last.bytes == copy.source &&
                    last_dev + last.bytes == this_dev) {
                    last.bytes += copy.bytes;
                    continue;
                }
            }
            pinned_merged.push_back(copy);
        }
        if (!serve_async_prelanded_copies.empty()) {
            pinned_merged.insert(pinned_merged.end(),
                                 serve_async_prelanded_copies.begin(),
                                 serve_async_prelanded_copies.end());
            serve_async_prelanded_copies.clear();
        }
        transfer_batch(stream, pinned_merged, cudaMemcpyHostToDevice);
        if (tracking) {
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                const auto& piece = pieces[i];
                if (!piece_ids[i].valid || piece.stored || !piece.pinned) { continue; }
                transport::RangeSpec spec;
                spec.blob = piece_ids[i].blob;
                spec.bytes = piece.bytes;
                spec.cover_bytes = piece.bytes;
                spec.preloaded = true;
                spec.destination_offset = 0;
                (void)xport_tracker.add_range(piece_ids[i].key, spec);
                // The copy is queued before the range is declared ready: note it as device work.
                xport_note_work(piece_ids[i].key,
                                piece.pal2 ? piece.pal2 : piece.bytes,
                                transport::DeviceWorkKind::Payload);
                xport_try_seal(piece_ids[i].key);
            }
        }
        if (!serve_d2d_copies.empty()) {
            // Demand H2D above is already queued; only D2D promotions reading from the lookahead
            // bank wait for la_copies to finish writing that bank.
            if (la_copies && serve_wait_la_bank >= 0) {
                auto& gb = gpu_pref[serve_wait_la_bank];
                if (gb.event_recorded && gb.ready_ev) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, gb.ready_ev, 0));
                }
                serve_wait_la_bank = -1;
            }
            for (const auto& d2d : serve_d2d_copies) {
                transfer(stream, d2d.dst, d2d.src, d2d.src, std::size_t(d2d.bytes),
                         cudaMemcpyDeviceToDevice);
                if (tracking) {
                    for (const auto& span : dest_spans) {
                        const auto* base = static_cast<const std::byte*>(d2d.dst);
                        if (base >= span.base && base < span.base + span.bytes) {
                            xport_note_work(span.key, d2d.bytes,
                                            transport::DeviceWorkKind::Payload);
                            xport_try_seal(span.key);
                            break;
                        }
                    }
                }
            }
            serve_d2d_copies.clear();
        }
        for (const auto& piece : pieces) {
            if (piece.stored) {
                stage_rans(piece, delta, stream);
            } else if (!piece.pinned) {
                stage(piece, delta, stream);
            }
        }
        if (any_rans) { launch_decode(stream, rans_stage(stream), false); }
        const bool ram_only_unified =
            unified_async_io && cold_demand && !direct && !xport_enabled &&
            share_reads == nullptr && cold_queue != nullptr &&
            batch_reads.empty() && serve_async_joined_slots.empty();
        if (ram_only_unified) {
            // Zero-SSD RAM-only layer (~35% of decode layers): pump L+1/L+2/L+3 prefetches
            // asynchronously into cold_queue while GPU executes RAM H2D copies!
            pump_unified_async_pf(int(call_layer), /*allow_submit=*/true, 4U);
        } else {
            flush_reads(stream, direct ? nullptr : share_reads, &delta);
        }
        if (!serve_pf_waits.empty()) {
            // Ready-first 2-pass poll over serve_pf_waits: launch batched H2D for every
            // already-landed (state==2) prefetch immediately before spinning on any remaining
            // in-flight (state==1) straggler so a slow BG6 read never blocks ready SN850 slots.
            bool any_fallback = false;
            std::vector<std::uint8_t> pf_done(serve_pf_waits.size(), 0);
            std::vector<std::size_t> ready_indices;
            ready_indices.reserve(serve_pf_waits.size());
            std::size_t remaining_waits = serve_pf_waits.size();
            while (remaining_waits > 0) {
                pf_ready_batch.clear();
                ready_indices.clear();
                bool progressed = false;
                for (std::size_t wi = 0; wi < serve_pf_waits.size(); ++wi) {
                    if (pf_done[wi]) { continue; }
                    const auto& w = serve_pf_waits[wi];
                    auto& ps = pf_slots[std::size_t(w.slot)];
                    const std::uint8_t st = ps.state.load(std::memory_order_acquire);
                    if (st == 1) { continue; }
                    pf_done[wi] = 1;
                    --remaining_waits;
                    progressed = true;
                    if (st == 2) {
                        const std::int32_t wh = ps.hslot;
                        if (pf_direct_host && host_cache && wh >= 0) {
                            host_cache->touch_hit(wh, /*count_stats=*/false);
                        }
                        for (std::uint32_t b = 0; b < w.nb; ++b) {
                            const std::byte* hp = (pf_direct_host && host_cache && wh >= 0)
                                ? host_cache->blob_data(wh, b)
                                : (ps.base + ps.off[b] + ps.pfx[b]);
                            const std::byte* dp = (pf_direct_host && host_cache && wh >= 0)
                                ? hp
                                : (ps.dev + ps.off[b] + ps.pfx[b]);
                            pf_ready_batch.push_back(
                                {w.dst[b], reinterpret_cast<const std::uint8_t*>(hp),
                                 std::size_t(w.bytes[b]),
                                 reinterpret_cast<const std::uint8_t*>(dp)});
                        }
                        ready_indices.push_back(wi);
                    } else {
                        const auto& blobs = layers[w.li].source.experts[std::size_t(w.exp)];
                        for (std::uint32_t b = 0; b < w.nb; ++b) {
                            Piece fp{};
                            fp.target = w.dst[b];
                            fp.bytes = blobs[b].bytes;
                            fp.extents = blobs[b].extents;
                            // Keep the compressed-tier key so the fallback's cold reads attach to
                            // the projection this join already declared: a fallback must still
                            // complete.
                            fp.tier_key = tier_key_of(w.li, w.exp, b);
                            stage(fp, delta, stream);
                            delta.copied_bytes += blobs[b].bytes;
                        }
                        any_fallback = true;
                        ++xport_joined_fallbacks;
                        for (auto& join : xport_pending_joins) {
                            if (join.layer == std::uint32_t(w.li) &&
                                join.expert == std::uint32_t(w.exp)) {
                                join.served_by_prefetch = false;
                            }
                        }
                    }
                }
                if (!pf_ready_batch.empty()) {
                    transfer_batch(stream, pf_ready_batch, cudaMemcpyHostToDevice);
                    for (const std::size_t wi : ready_indices) {
                        const auto& w = serve_pf_waits[wi];
                        const auto& blobs = layers[w.li].source.experts[std::size_t(w.exp)];
                        for (std::uint32_t b = 0; b < w.nb; ++b) {
                            delta.copied_bytes += w.bytes[b];
                            if (!tracking) { continue; }
                            Piece probe{};
                            probe.target = w.dst[b];
                            probe.bytes = blobs[b].bytes;
                            probe.tier_key = tier_key_of(w.li, w.exp, b);
                            probe.scratch_bank = w.scratch_bank;
                            probe.scratch_slot = w.scratch_slot;
                            XportReadId id;
                            if (!xport_decode_piece(probe, id)) { continue; }
                            // The joined bytes are already in host memory: declare them preloaded
                            // and attribute the H2D copy before this destination can be sealed.
                            transport::RangeSpec spec;
                            spec.blob = id.blob;
                            spec.bytes = probe.bytes;
                            spec.cover_bytes = probe.bytes;
                            spec.preloaded = true;
                            spec.destination_offset = 0;
                            (void)xport_tracker.add_range(id.key, spec);
                            xport_note_work(id.key, w.bytes[b], transport::DeviceWorkKind::Payload);
                            xport_try_seal(id.key);
                        }
                    }
                }
                if (!progressed && remaining_waits > 0) {
                    spin_hint();
                }
            }
            serve_pf_waits.clear();
            if (any_fallback) { flush_reads(stream, nullptr); }
        }
        if (any_rans) { launch_decode(stream, rans_stage(stream)); }
        // Zero tails that could not be queued at an early seal point keep M4's end-of-flush order.
        for (const auto& [target, bytes] : xport_tail_zeroes) {
            zero(stream, target, bytes);
            if (tracking) {
                for (const auto& span : dest_spans) {
                    if (target >= span.base && target < span.base + span.bytes) {
                        xport_note_work(span.key, bytes, transport::DeviceWorkKind::Padding);
                        break;
                    }
                }
            }
        }
        if (tracking) {
            // Projections that were not sealed from a per-read callback (multi-writer
            // destinations, or ones that only completed at the tail) queue their tails here.
            for (const auto& key : xport_pending_projections) { xport_queue_key_zeroes(key); }
        }
        launch(stream); // the CPU's products and file reads that follow overlap the copies
        if (tracking) {
            (void)xport_tracker.finalize_all();
            xport_resolve_joins();
            xport_seal_and_fence();
        }
        xport_key_zeroes.clear();
        xport_tail_zeroes.clear();
        abort_host_stages();
        pieces.clear();
        zeroes.clear();
    }

    // Unlike a persistent slot, compact scratch and sweep slots have no written ledger.
    // A new, shorter projection must not inherit bytes from the previous size class.
    void compact_tails(std::byte* base, std::size_t li, std::int32_t e) {
        const auto& blobs = layers[li].source.experts[std::size_t(e)];
        for (std::size_t b = 0; b < blobs.size(); ++b) {
            const auto& blob = blobs[b];
            if (blob.zero_tail) {
                zeroes.push_back({base + slot_offset[b] + blob.bytes, blob.zero_tail});
            }
        }
    }

    // Bytes of blob b written into slot s: zero what a larger earlier blob left past them, so the
    // slot's tail stays zero.
    void slot_written(std::int32_t s, std::size_t b, std::uint64_t bytes) {
        auto& written = slots[std::size_t(s)].written[b];
        if (written > bytes) { zeroes.push_back({slot_blob(s, b) + bytes, written - bytes}); }
        written = bytes;
    }

    void evict(std::int32_t s, ExpertDeliveryStats& delta) {
        auto& slot = slots[std::size_t(s)];
        const std::size_t replay_layer = std::size_t(slot.layer);
        const std::int32_t replay_expert = slot.expert;
        fxs_record_bg_evict(false, s, delta);
        auto& layer = layers[std::size_t(slot.layer)];
        layer.slot_of[std::size_t(slot.expert)] = -1;
        --layer.cached;
        point_nowhere(std::size_t(slot.layer), slot.expert);
        if (vram_present) { vram_present[std::size_t(slot.layer) * max_experts + std::size_t(slot.expert)].store(0, std::memory_order_relaxed); }
        tier->set(std::size_t(slot.layer), slot.expert, ExpertTier::State::Out);
        slot.layer = slot.expert = -1;
        slot.pending = false;
        ++delta.evictions;
        replay_vram("evict", replay_layer, replay_expert, s, false);
    }

    void flush_deferred_demotes() {
        if (!demote_stream || deferred_demote_copies.empty()) { return; }
        XportClassGuard bg(*this, transport::TrafficClass::Background);
        transfer_batch(demote_stream, deferred_demote_copies, cudaMemcpyDeviceToHost);
        deferred_demote_copies.clear();
    }

    void record_pending_demotes() {
        flush_deferred_demotes();
        if (!demote_stream || pending_demotes.empty()) { return; }
        bool any_new = false;
        for (const auto& pd : pending_demotes) {
            if (pd.done == nullptr) { any_new = true; break; }
        }
        if (!any_new) { return; }
        const cudaEvent_t ev = take_event();
        CUDA_CHECK(cudaEventRecord(ev, demote_stream));
        for (auto& pd : pending_demotes) {
            if (pd.done == nullptr) { pd.done = ev; }
        }
    }

    void poll_demotes(bool wait_all) {
        if (pending_demotes.empty()) { return; }
        if (wait_all && demote_stream) {
            CUDA_CHECK(ninfer::wait_for_stream(demote_stream));
        }
        std::vector<std::pair<cudaEvent_t, cudaError_t>> queried;
        std::vector<cudaEvent_t> finished_evs;
        for (auto it = pending_demotes.begin(); it != pending_demotes.end();) {
            if (!wait_all) {
                if (it->done == nullptr) { ++it; continue; }
                cudaError_t st = cudaSuccess;
                bool cached = false;
                for (const auto& [ev, ans] : queried) {
                    if (ev == it->done) { st = ans; cached = true; break; }
                }
                if (!cached) {
                    st = cudaEventQuery(it->done);
                    queried.emplace_back(it->done, st);
                }
                if (st == cudaErrorNotReady) { ++it; continue; }
                CUDA_CHECK(st);
            }
            if (it->done != nullptr &&
                std::find(finished_evs.begin(), finished_evs.end(), it->done) == finished_evs.end()) {
                finished_evs.push_back(it->done);
            }
            if (host_cache && it->hslot >= 0) {
                host_cache->stage_commit(it->hslot, /*force_main=*/true);
            }
            if (it->slot >= 0 && it->pool < pools.size()) {
                auto& pool = pools[it->pool];
                if (it->slot >= pool.first && it->slot < pool.first + std::int32_t(pool.count)) {
                    pool.free.push_back(it->slot);
                }
            }
            it = pending_demotes.erase(it);
        }
        for (const auto ev : finished_evs) {
            const bool used = std::any_of(pending_demotes.begin(), pending_demotes.end(),
                                          [&](const PendingHostDemote& d) { return d.done == ev; });
            if (!used) { spare_events.push_back(ev); }
        }
    }

    void clear_scratch() {
        for (const auto& se : scratch_used) {
            if (layers[se.layer].slot_of[std::size_t(se.expert)] < 0) {
                point_nowhere(se.layer, se.expert);
            }
        }
        scratch_used.clear();
    }

    // A free slot for the served call's missing expert e of layer li, routed `pairs` times, else
    // the slot of the coldest expert the call does not route when the tier admits e. -1: none.
    // With demote_stream + demote_reserve, evictions D2H asynchronously on demote_stream into
    // HostTier while H2D writes the incoming expert into a reserved free slot on `copies` in parallel.
    std::int32_t admit_slot(std::size_t li, std::int32_t e, std::uint32_t pairs,
                            ExpertDeliveryStats& delta, bool is_host_hit = false) {
        XportClassGuard bg(*this, transport::TrafficClass::Background);
        auto& pool = pool_of(li);
        auto& free = pool.free;
        const std::size_t reserve = demote_reserve_for(pool);
        if (free.size() > reserve) {
            const auto s = free.back();
            free.pop_back();
            return s;
        }
        std::size_t vic_layer = 0;
        std::int32_t vic_expert = -1;
        std::int32_t s = -1;
        if (vram_2hit_lru) {
            // VRAM_2hit_LRU (cache-sim #22, -12.6 to -16.1 GB SSD free): promote to VRAM only on
            // HostTier hit (2nd hit) or multi-token batch hit (pairs>=2), evict LRU resident slot
            // in pool -> HostTier Protected.
            if (!is_host_hit && pairs < 2U) { return -1; }
            std::uint64_t best_lru = std::numeric_limits<std::uint64_t>::max();
            for (std::int32_t cand = pool.first; cand < pool.first + std::int32_t(pool.count);
                 ++cand) {
                const auto& sl = slots[std::size_t(cand)];
                if (sl.layer >= 0 && !sl.pending &&
                    !(std::size_t(sl.layer) == li && call_routed[std::size_t(sl.expert)])) {
                    if (sl.lru_used < best_lru) {
                        best_lru = sl.lru_used;
                        s = cand;
                    }
                }
            }
            if (s < 0) { return -1; }
            vic_layer = std::size_t(slots[std::size_t(s)].layer);
            vic_expert = slots[std::size_t(s)].expert;
        } else {
            const auto victim = tier->admission_victim(li, e, float(pairs), call_routed);
            if (victim.expert < 0) { return -1; }
            s = layers[victim.layer].slot_of[std::size_t(victim.expert)];
            if (s < 0 || slots[std::size_t(s)].pending) { return -1; }
            vic_layer = victim.layer;
            vic_expert = victim.expert;
        }
        struct { std::size_t layer; std::int32_t expert; } victim{vic_layer, vic_expert};
        if (host_cache && host_exclusive && host_demote && !options.fxs) {
            const auto& vblobs = layers[victim.layer].source.experts[std::size_t(victim.expert)];
            if (on_file(vblobs) && !host_cache->contains(victim.layer, victim.expert) &&
                vblobs.size() <= HostExpertCache::kMaxBlobs) {
                std::uint32_t zpfx[HostExpertCache::kMaxBlobs]{};
                const std::int32_t hslot = host_cache->stage_begin(
                    victim.layer, victim.expert,
                    std::span<const std::uint32_t>(zpfx, vblobs.size()), /*bypass_gate=*/true);
                if (hslot >= 0) {
                    bool ok = true;
                    for (std::size_t b = 0; b < vblobs.size(); ++b) {
                        if (host_cache->blob_cap(hslot, b) < vblobs[b].bytes) { ok = false; break; }
                    }
                    if (ok && demote_stream && reserve > 0) {
                        if (free.empty() && !pending_demotes.empty()) {
                            record_pending_demotes();
                            poll_demotes(/*wait_all=*/true);
                        }
                        if (!free.empty()) {
                            const auto dst = free.back();
                            free.pop_back();
                            const std::uint32_t vpool = slots[std::size_t(s)].pool;
                            // Register the ownership record before the asynchronous D2H: a throw
                            // between a transfer and the registration would orphan the staged
                            // host slot and its in-flight copy.
                            try {
                                pending_demotes.push_back({s, vpool, hslot, nullptr});
                            } catch (...) {
                                host_cache->stage_abort(hslot);
                                free.push_back(dst);
                                throw;
                            }
                            try {
                                if (demote_defer) {
                                    for (std::size_t b = 0; b < vblobs.size(); ++b) {
                                        deferred_demote_copies.push_back(
                                            {host_cache->stage_buf(hslot, b),
                                             reinterpret_cast<const std::uint8_t*>(slot_blob(s, b)),
                                             std::size_t(vblobs[b].bytes),
                                             reinterpret_cast<const std::uint8_t*>(slot_blob(s, b))});
                                    }
                                } else {
                                    for (std::size_t b = 0; b < vblobs.size(); ++b) {
                                        transfer(demote_stream, host_cache->stage_buf(hslot, b),
                                                 slot_blob(s, b), std::size_t(vblobs[b].bytes),
                                                 cudaMemcpyDeviceToHost);
                                    }
                                }
                            } catch (...) {
                                throw; // the registered entry is drained by fail()/poll_demotes
                            }
                            evict(s, delta);
                            return dst;
                        }
                    }
                    if (ok) {
                        ServeHostDemote dm{};
                        dm.hslot = hslot;
                        dm.nb = std::uint32_t(vblobs.size());
                        for (std::size_t b = 0; b < vblobs.size(); ++b) {
                            dm.src_dev[b] = slot_blob(s, b);
                            dm.bytes[b] = vblobs[b].bytes;
                        }
                        try {
                            serve_host_demotes.push_back(dm);
                        } catch (...) {
                            host_cache->stage_abort(hslot);
                            throw;
                        }
                    } else {
                        host_cache->stage_abort(hslot);
                    }
                }
            }
        }
        evict(s, delta);
        return s;
    }

    void occupy(std::int32_t s, std::size_t li, std::int32_t e, bool pending) {
        auto& slot = slots[std::size_t(s)];
#ifdef NINFER_HY41_T2_READY_FIRST
        // Re-admission advances slot generation: withdraw still-tracked projections bound to
        // the previous generation on the worker thread so no stale device_ready event can
        // reach T2 for a slot T3/policy reuses (matches T3.2 reclamation rules).
        if (xport_track_enabled && slot.generation != 0) {
            transport::DestinationRef prev{transport::DestinationKind::Slot,
                                           std::uint32_t(s), slot.generation};
            (void)xport_tracker.invalidate_destination(prev);
        }
#endif
        ++slot.generation;
        slot.layer        = std::int32_t(li);
        slot.expert       = e;
        slot.pending      = pending;
        slot.lru_used     = ++vram_lru_clock;
        slot.from_bg_fill = false;
        slot.bg_hit_seen  = false;
        layers[li].slot_of[std::size_t(e)] = s;
        ++layers[li].cached;
        if (vram_present && !pending) { vram_present[li * max_experts + std::size_t(e)].store(1, std::memory_order_relaxed); }
        tier->set(li, e, pending ? ExpertTier::State::Pending : ExpertTier::State::Held);
        replay_vram("occupy", li, e, s, pending);
    }

    cudaEvent_t take_event() {
        if (!spare_events.empty()) {
            const auto event = spare_events.back();
            spare_events.pop_back();
            return event;
        }
        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    // Promotions of an earlier wide call (their copies precede the next table upload on
    // `copies`) and round candidates whose copies have landed: their entries move to their slots.
    // With `keep_hits`, an expert the served narrow call routes from a lent slot stays there until
    // a later call: the call's cached pairs may still be reading that slot, which a miss of the
    // call would otherwise take once its expert left.
    void land(bool keep_hits = false) {
        // One query per distinct event per call: a deferred batch shares its completion
        // event and a completed event stays complete. Caching a not-ready answer for the
        // rest of this call can only land that batch one call later, where its pending
        // slots still count as misses, so no result changes. (AW1 bf51e7bde.)
        std::vector<std::pair<cudaEvent_t, cudaError_t>> queried;
        std::vector<cudaEvent_t> done;
        for (auto it = deferred.begin(); it != deferred.end();) {
            if (keep_hits && it->layer == call_layer && call_routed[std::size_t(it->expert)] &&
                layers[it->layer].lent_of[std::size_t(it->expert)] >= 0) {
                ++it;
                continue;
            }
            if (it->landed) {
                cudaError_t status = cudaSuccess;
                bool cached        = false;
                for (const auto& [event, answer] : queried) {
                    if (event == it->landed) {
                        status = answer;
                        cached = true;
                        break;
                    }
                }
                if (!cached) {
                    status = cudaEventQuery(it->landed);
                    queried.emplace_back(it->landed, status);
                }
                if (status == cudaErrorNotReady) {
                    ++it;
                    continue;
                }
                CUDA_CHECK(status);
                if (std::find(done.begin(), done.end(), it->landed) == done.end()) {
                    done.push_back(it->landed);
                }
            }
            auto& slot = slots[std::size_t(it->slot)];
            if (slot.layer == std::int32_t(it->layer) && slot.expert == it->expert && slot.pending) {
                slot.pending = false;
                point_slot(it->layer, it->expert, it->slot);
                if (vram_present) { vram_present[it->layer * max_experts + std::size_t(it->expert)].store(1, std::memory_order_relaxed); }
                tier->set(it->layer, it->expert, ExpertTier::State::Held);
                if (host_cache && it->demote_hslot >= 0) {
                    host_cache->stage_commit(it->demote_hslot, /*force_main=*/true);
                    it->demote_hslot = -1;
                }
                if (host_cache && host_exclusive) {
                    host_cache->release_to_vram(it->layer, it->expert);
                }
            } else if (host_cache && it->demote_hslot >= 0) {
                host_cache->stage_abort(it->demote_hslot);
                it->demote_hslot = -1;
            }
            it = deferred.erase(it);
        }
        for (const auto event : done) {
            const bool used = std::any_of(deferred.begin(), deferred.end(),
                                          [&](const Deferred& d) { return d.landed == event; });
            if (!used) { spare_events.push_back(event); }
        }
    }

    // A pass has ended: the tier's round. Victims leave now (never an expert the served call
    // routes); candidates hold their slots pending until post work has copied them in.
    void round(ExpertDeliveryStats& delta) {
        set_free();
        apply_swaps(tier->end_pass(), delta);
    }

    // The swaps of a round or a settle: each candidate's copy is queued for issue_rounds.
    void apply_swaps(const std::vector<ExpertTier::Swap>& swaps, ExpertDeliveryStats& delta) {
        for (const auto& swap : swaps) {
            auto& layer = layers[swap.layer];
            if (layer.slot_of[std::size_t(swap.in)] >= 0) { continue; }
            if (rounds_ram_only && !expert_in_host_ram(swap.layer, swap.in)) { continue; }
            std::int32_t s = -1;
            if (swap.out < 0) {
                auto& free                = pools[layer.pool].free;
                const std::size_t reserve = demote_reserve_for(pools[layer.pool]);
                if (free.size() <= reserve) { continue; }
                s = free.back();
                free.pop_back();
            } else {
                s = layers[swap.out_layer].slot_of[std::size_t(swap.out)];
                if (s < 0 || slots[std::size_t(s)].pending ||
                    (swap.out_layer == call_layer && call_routed[std::size_t(swap.out)])) {
                    continue;
                }
                std::int32_t dm_hslot = -1;
                std::uint64_t dm_bytes[HostExpertCache::kMaxBlobs]{};
                std::uint32_t dm_blobs = 0;
                if (host_cache && host_exclusive && host_demote && !options.fxs) {
                    const auto& vblobs = layers[swap.out_layer].source.experts[std::size_t(swap.out)];
                    if (on_file(vblobs) && !host_cache->contains(swap.out_layer, swap.out) &&
                        vblobs.size() <= HostExpertCache::kMaxBlobs) {
                        std::uint32_t zpfx[HostExpertCache::kMaxBlobs]{};
                        dm_hslot = host_cache->stage_begin(
                            swap.out_layer, swap.out,
                            std::span<const std::uint32_t>(zpfx, vblobs.size()), /*bypass_gate=*/true);
                        if (dm_hslot >= 0) {
                            dm_blobs = std::uint32_t(vblobs.size());
                            for (std::size_t b = 0; b < vblobs.size(); ++b) {
                                if (host_cache->blob_cap(dm_hslot, b) < vblobs[b].bytes) {
                                    host_cache->stage_abort(dm_hslot);
                                    dm_hslot = -1;
                                    dm_blobs = 0;
                                    break;
                                }
                                dm_bytes[b] = vblobs[b].bytes;
                            }
                        }
                    }
                }
                evict(s, delta);
                occupy(s, swap.layer, swap.in, true);
                Deferred qd{swap.layer, swap.in, s, nullptr, dm_hslot, {}, dm_blobs};
                for (std::uint32_t b = 0; b < dm_blobs; ++b) { qd.demote_bytes[b] = dm_bytes[b]; }
                queued.push_back(qd);
                ++delta.admissions;
                continue;
            }
            occupy(s, swap.layer, swap.in, true);
            queued.push_back({swap.layer, swap.in, s, nullptr});
            ++delta.admissions;
        }
    }

    // Post work of a narrow call: copies of the oldest queued candidates on the side stream,
    // kRoundBytes at a time, so the next call's misses do not wait behind them.
    void issue_rounds(ExpertDeliveryStats& delta) {
        if (queued.empty()) { return; }
        XportClassGuard bg(*this, transport::TrafficClass::Background);
        rans_round.cursor = 0;
        if (round_queue) { round_queue->restart_if_idle(); }
        const cudaEvent_t done = take_event();
        std::uint64_t staged = 0;
        std::size_t issued = 0;
        std::vector<FileRead> reads;
        std::vector<DirectRead> window_reads;
        std::vector<StagedCopy> staged_copies;
        if (files && !direct && !round_staging && !rounds_ram_only) {
            round_staging = std::make_unique<PinnedHostBuffer>(
                std::size_t(std::max<std::uint64_t>(kRoundFileBytes, slot_bytes)));
            allocation.pinned_bytes += round_staging->size();
        }
        auto* staging = round_staging ? static_cast<std::uint8_t*>(round_staging->data()) : nullptr;
        // Direct reads: the round area follows the window's two halves; `staged` counts covers.
        const std::uint64_t round_base = 2 * half_bytes;
        const std::uint64_t room = direct ? round_window : (staging ? round_staging->size() : 0);
        std::uint64_t round_bytes = 0;
        for (; issued < queued.size(); ++issued) {
            const auto& d = queued[issued];
            const auto& expert = layers[d.layer].source.experts[std::size_t(d.expert)];
            std::uint64_t bytes = 0;
            std::uint64_t file_bytes = 0;
            for (const auto& blob : expert) {
                // The cap counts wire bytes: a compressed blob crosses the bus compressed.
                const std::uint64_t bsz = blob.stored_bytes ? blob.stored_bytes
                                          : (blob.pal2_bytes ? blob.pal2_bytes : blob.bytes);
                bytes += bsz;
                if (blob.pinned) { continue; }
                if (host_cache && !blob.stored_bytes && !blob.pal2_bytes &&
                    host_cache->contains(d.layer, d.expert)) { continue; }
                if (!direct) {
                    file_bytes += bsz;
                    continue;
                }
                for (const auto& extent : blob.extents) {
                    file_bytes += direct_cover(extent.offset, extent.bytes);
                }
            }
            if (issued != 0 && round_bytes + bytes > kRoundBytes) { break; }
            if (file_bytes != 0 && staged != 0 &&
                (staged + file_bytes > room || staged + file_bytes > kRoundFileBytes)) {
                break;
            }
            round_bytes += bytes;
            if (file_bytes != 0 && staged == 0) {
                CUDA_CHECK(ninfer::wait_for_event(round_staged));
            }
            if (d.demote_hslot >= 0 && host_cache) {
                for (std::uint32_t b = 0; b < d.demote_blobs; ++b) {
                    transfer(rounds, host_cache->stage_buf(d.demote_hslot, b),
                             slot_blob(d.slot, b), std::size_t(d.demote_bytes[b]),
                             cudaMemcpyDeviceToHost);
                }
            }
            for (std::size_t b = 0; b < expert.size(); ++b) {
                const auto& blob = expert[b];
                std::byte* target = slot_blob(d.slot, b);
                if (blob.stored_bytes) {
                    auto& stage = rans_round;
                    const std::uint64_t key = tier_key_of(d.layer, d.expert, b);
                    if (rans_tier.growable) {
                        if (const auto it = tier_directory.find(key);
                            it != tier_directory.end() &&
                            it->second.stored == blob.stored_bytes) {
                            it->second.stamp = ++tier_clock;
                            if (stage.pending.size() == kRansJobs) {
                                launch_decode(rounds, stage);
                            }
                            const std::uint32_t segs = std::uint32_t(
                                blob.bytes / (blob.rans_version == 2 ? kMxfp4SegmentBytesV2
                                                                    : kMxfp4SegmentBytes));
                            stage.pending.push_back(
                                {static_cast<const std::byte*>(rans_tier.p) + it->second.offset,
                                 target, std::uint32_t(blob.stored_bytes),
                                 std::uint32_t(blob.bytes), std::uint32_t(blob.zero_tail),
                                 blob.rans_version});
                            stage.max_segments = std::max(stage.max_segments, segs);
                            auto& written = slots[std::size_t(d.slot)].written[b];
                            if (written > blob.bytes) {
                                zero(rounds, target + blob.bytes, written - blob.bytes);
                            }
                            written = blob.bytes;
                            delta.copied_bytes += blob.stored_bytes;
                            continue;
                        }
                    }
                    const std::uint64_t need = CompressedArena::round(blob.stored_bytes);
                    if (stage.cursor + need > kRansArenaBytes ||
                        stage.pending.size() == kRansJobs) {
                        if (!stage.pending_file.empty()) {
                            throw std::logic_error(
                                "expert delivery: NMR1 round exceeds its decode arena");
                        }
                        launch_decode(rounds, stage, false);
                        stage.cursor = 0;
                    }
                    auto* at = static_cast<std::byte*>(stage.arena.p) + stage.cursor;
                    if (blob.pinned) {
                        stage.copies.push_back(
                            {at, reinterpret_cast<const std::uint8_t*>(blob.pinned),
                             std::size_t(blob.stored_bytes),
                             reinterpret_cast<const std::uint8_t*>(device_source(blob))});
                    } else {
                        std::uint64_t off = 0;
                        for (const auto& extent : blob.extents) {
                            reads.push_back({extent.file, extent.offset,
                                             {staging + staged + off,
                                              std::size_t(extent.bytes)}});
                            off += extent.bytes;
                        }
                        staged_copies.push_back(
                            {at, staging + staged, std::size_t(blob.stored_bytes)});
                        staged += blob.stored_bytes;
                        delta.read_bytes += blob.stored_bytes;
                    }
                    const std::uint32_t segs = std::uint32_t(
                        blob.bytes /
                        (blob.rans_version == 2 ? kMxfp4SegmentBytesV2 : kMxfp4SegmentBytes));
                    if (blob.pinned) {
                        stage.pending.push_back({at, target, std::uint32_t(blob.stored_bytes),
                                                 std::uint32_t(blob.bytes),
                                                 std::uint32_t(blob.zero_tail),
                                                 blob.rans_version});
                        stage.max_segments = std::max(stage.max_segments, segs);
                    } else {
                        stage.pending_file.push_back(
                            {at, target, std::uint32_t(blob.stored_bytes),
                             std::uint32_t(blob.bytes), std::uint32_t(blob.zero_tail),
                             blob.rans_version});
                        stage.max_segments_file = std::max(stage.max_segments_file, segs);
                    }
                    stage.cursor += need;
                    tier_retain(stage, key, at, blob.stored_bytes, !blob.pinned);
                } else if (blob.pal2_bytes && blob.pinned) {
                    transfer(rounds, target, blob.pinned, device_source(blob), blob.pal2_bytes,
                             cudaMemcpyHostToDevice);
                } else if (blob.pinned) {
                    transfer(rounds, target, blob.pinned, device_source(blob), blob.bytes,
                             cudaMemcpyHostToDevice);
                } else if (host_cache && !blob.stored_bytes && !blob.pal2_bytes &&
                           host_cache->contains(d.layer, d.expert)) {
                    const std::int32_t hslot = host_cache->lookup(d.layer, d.expert, false);
                    if (hslot >= 0) {
                        host_cache->pin_for_rounds(hslot);
                        const std::byte* hp = host_cache->blob_data(hslot, b);
                        transfer(rounds, target, hp, hp, blob.bytes,
                                 cudaMemcpyHostToDevice);
                    }
                } else if (direct) {
                    std::uint64_t at = 0;
                    for (const auto& extent : blob.extents) {
                        const std::uint64_t window_at = round_base + staged;
                        window_reads.push_back({window_file(extent.file, extent.offset),
                                                extent.offset, extent.bytes, window_at});
                        staged_copies.push_back({target + at,
                                                 in_window(window_at + direct_lead(extent.offset)),
                                                 std::size_t(extent.bytes)});
                        staged += direct_cover(extent.offset, extent.bytes);
                        at += extent.bytes;
                    }
                    delta.read_bytes += blob.bytes;
                } else {
                    std::uint64_t at = 0;
                    for (const auto& extent : blob.extents) {
                        reads.push_back({extent.file, extent.offset,
                                         {staging + staged + at, std::size_t(extent.bytes)}});
                        at += extent.bytes;
                    }
                    staged_copies.push_back({target, staging + staged, std::size_t(blob.bytes)});
                    staged += blob.bytes;
                    delta.read_bytes += blob.bytes;
                }
                auto& written = slots[std::size_t(d.slot)].written[b];
                if (!blob.pal2_bytes && written > blob.bytes) {
                    zero(rounds, target + blob.bytes, written - blob.bytes);
                }
                written = blob.pal2_bytes ? blob.pal2_bytes : blob.bytes;
                delta.copied_bytes += blob.stored_bytes ? blob.stored_bytes
                                      : (blob.pal2_bytes ? blob.pal2_bytes : blob.bytes);
            }
        }
        if (any_rans) { launch_decode(rounds, rans_round, false); }
        if (!reads.empty() || !window_reads.empty()) {
            if (direct) {
                direct->read(window_reads);
            } else {
                read_now(reads);
            }
            transfer_batch(rounds, staged_copies,
                           direct ? cudaMemcpyDefault : cudaMemcpyHostToDevice);
            record(round_staged, rounds);
        }
        if (any_rans) { launch_decode(rounds, rans_round); }
        record(done, rounds);
        if (issued > 0) {
            record(rounds_idle_event, rounds);
            rounds_submitted = true;
        }
        for (std::size_t i = 0; i < issued; ++i) {
            auto d = queued[i];
            d.landed = done;
            deferred.push_back(d);
        }
        queued.erase(queued.begin(), queued.begin() + std::ptrdiff_t(issued));
        if (issued == 0) { spare_events.push_back(done); }
    }

    [[nodiscard]] int bank_holding(std::size_t li) const {
        for (std::size_t b = 0; b < bank_state.size(); ++b) {
            if (bank_state[b].layer == std::int64_t(li)) { return int(b); }
        }
        return -1;
    }

    // A served call may write any bank: the preceding call's consumers finished before it was
    // published. It takes the bank the last bank-using call did not use, which keeps that layer
    // for an immediate repeat (a second prefill slice, the next draft of the same layer).
    [[nodiscard]] int pick_bank(int avoid) const {
        return bank_state.size() == 1 ? 0 : avoid >= 0 ? 1 - avoid : 1 - last_bank;
    }
    void claim_bank(int k, std::size_t li) {
        auto& bank = bank_state[std::size_t(k)];
        bank.layer = std::int64_t(li);
        std::fill(bank.valid.begin(), bank.valid.end(), 0);
        std::fill(bank.pal_bytes.begin(), bank.pal_bytes.end(), 0);
    }

    // Copy experts of layer li into bank k at their indices, one piece per contiguous run, and keep
    // zeros after the last expert of each run that the bank does not already continue.
    void fill_bank(int k, std::size_t li, const std::vector<std::int32_t>& experts) {
        auto& layer = layers[li];
        auto& bank = bank_state[std::size_t(k)];
        const auto blobs = layer.source.experts.front().size();
        for (std::size_t b = 0; b < blobs; ++b) {
            for (const auto e : experts) {
                const auto& blob = layer.source.experts[std::size_t(e)][b];
                if (!blob.pinned && !blob.stored_bytes && !blob.pal2_bytes && host_cache) {
                    const std::int32_t hslot = host_cache->lookup(li, e, /*count_stats=*/b == 0);
                    if (hslot >= 0) {
                        ExpertBlob bcopy = blob;
                        const std::byte* hp = host_cache->blob_data(hslot, b);
                        bcopy.pinned = hp;
                        bcopy.pinned_device = hp;
                        bcopy.pinned_region = 0;
                        add_piece(bank_blob(k, li, e, b), bcopy, tier_key_of(li, e, b));
                        bank.pal_bytes[std::size_t(e) * blobs + b] = 0;
                        pieces.back().tail = 0;
                        continue;
                    }
                }
                add_piece(bank_blob(k, li, e, b), blob, tier_key_of(li, e, b));
                bank.pal_bytes[std::size_t(e) * blobs + b] = blob.pal2_bytes;
                pieces.back().tail = 0;
            }
        }
        for (const auto e : experts) { bank.valid[std::size_t(e)] = 1; }
        for (std::size_t b = 0; b < blobs; ++b) {
            if (!tail[b]) { continue; }
            for (const auto e : experts) {
                const auto next = std::size_t(e) + 1;
                if (next < layer.source.experts.size() && bank.valid[next]) { continue; }
                const auto end = std::uint64_t(e) * layer.stride[b] +
                                 layer.source.experts[std::size_t(e)][b].bytes;
                const auto room = bank_size[b] - std::min(bank_size[b], end);
                if (room) {
                    zeroes.push_back({static_cast<std::byte*>(banks[std::size_t(k)].p) +
                                          bank_offset[b] + end,
                                      std::min(tail[b], room)});
                }
            }
        }
    }

    // Device copies of bank expert e into slot s.
    void promote(std::int32_t s, std::size_t li, std::int32_t e, int bank, ExpertDeliveryStats& delta) {
        const auto& expert = layers[li].source.experts[std::size_t(e)];
        std::vector<StagedCopy> copies_to_make;
        copies_to_make.reserve(expert.size());
        for (std::size_t b = 0; b < expert.size(); ++b) {
            const auto bytes = expert[b].pal2_bytes ? expert[b].pal2_bytes : expert[b].bytes;
            copies_to_make.push_back({slot_blob(s, b),
                                      reinterpret_cast<const std::uint8_t*>(bank_blob(bank, li, e, b)),
                                      static_cast<std::size_t>(bytes)});
            slot_written(s, b, bytes);
            delta.promoted_bytes += bytes;
        }
        transfer_batch(copies, copies_to_make, cudaMemcpyDeviceToDevice);
        ++delta.admissions;
    }

    // The CPU's share of a call's misses that neither a slot nor the layer's bank holds:
    // the experts with the fewest pairs (a copy serves all of an expert's pairs at once, the CPU's
    // work grows with each). Marks them in call_cpu. Under FXS (adapted from AW1 e336bd3ec), equal-
    // pair ties order hottest-first by recent hits without imposing a gpu_least floor: repeated
    // CPU misses serve on the CPU now and promote asynchronously at end-of-token slack.
    const std::vector<std::int32_t>& cpu_share(std::size_t li, const std::uint32_t* needed,
                                               int held, bool hottest_first, bool wide,
                                               ExpertDeliveryStats& delta) {
        const auto& layer = layers[li];
        std::vector<std::pair<std::uint32_t, std::int32_t>>& order = share_order;
        order.clear();
        for (int e = 0; e < int(layer.source.experts.size()); ++e) {
            if (!(needed[e] & kMiss)) { continue; }
            const auto s = layer.slot_of[std::size_t(e)];
            if (s >= 0 && !slots[std::size_t(s)].pending) { continue; }
            if (!wide && layer.lent_of[std::size_t(e)] >= 0) { continue; }
            if (held >= 0 && bank_state[std::size_t(held)].valid[std::size_t(e)]) { continue; }
            if (cpu_ram_only && !expert_in_host_ram(li, e)) { continue; }
            order.emplace_back(needed[e] & kCountMask, e);
        }
        if (hottest_first && !layer.fxs_recent_hits.empty()) {
            std::stable_sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
                if (a.first != b.first) { return a.first > b.first; }
                const float ha = layer.fxs_recent_hits[std::size_t(a.second)];
                const float hb = layer.fxs_recent_hits[std::size_t(b.second)];
                return ha != hb ? ha > hb : a.second < b.second;
            });
        } else {
            std::stable_sort(order.begin(), order.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        const std::size_t gpu_least = 0;
        delta.cpu_promotions += gpu_least;
        std::size_t count = 0;
        if (options.cpu.balance) {
            share_pairs.clear();
            for (const auto& [n, e] : order) { share_pairs.push_back(int(n)); }
            count = split.cpu_count(share_pairs, megabytes(li), gpu_least);
        } else {
            const std::size_t eligible = order.size() - gpu_least;
            count = std::min(eligible,
                             std::size_t(std::lround(double(order.size()) * options.cpu.share)));
        }
        if (cpu_max_experts > 0 && count > 0) {
            std::size_t gpu_file_misses = 0;
            for (int e = 0; e < int(layer.source.experts.size()); ++e) {
                if ((needed[e] & kMiss) && !expert_in_host_ram(li, e)) { ++gpu_file_misses; }
            }
            if (gpu_file_misses < 2) { count = 0; }
            else { count = std::min(count, cpu_max_experts); }
        }
        share_out.clear();
        for (std::size_t i = order.size() - count; i < order.size(); ++i) {
            const auto e = order[i].second;
            share_out.push_back(e);
            call_cpu[std::size_t(e)] = 1;
            if (host_cache && on_file(layer.source.experts[std::size_t(e)])) {
                (void)host_cache->lookup(li, e, /*count_stats=*/false);
            }
        }
        return share_out;
    }

    [[nodiscard]] double megabytes(std::size_t li) const {
        double bytes = 0;
        for (const auto& blob : layers[li].source.experts.front()) { bytes += double(blob.bytes); }
        return bytes / 1e6;
    }

    // The CPU's products of `cpu` for the served call of `pairs` pairs after this thread issues
    // the call's copies (`issue`): the products' setup (the activation's repacking, the jobs'
    // buffers) would otherwise delay every copy of the call. A disk expert's reads join the
    // copies' last reads (flush_reads), or follow the copies where no read is staged. Then its
    // missing ids without the CPU's pairs, its products and flag for the device.
    void compute_cpu(std::size_t li, const std::vector<std::int32_t>& cpu, std::uint32_t pairs,
                     const std::uint32_t* needed, ExpertDeliveryStats& delta,
                     const std::function<void()>& issue, bool timed) {
        auto* flag = static_cast<std::int32_t*>(host_flag->data());
        if (cpu.empty()) {
            issue();
            if (*flag != 0) {
                *flag = 0;
                transfer(copies, cpu_flag.p, flag, 4, cudaMemcpyHostToDevice);
            }
            return;
        }
        const auto& layer = layers[li];
        cpu_blobs.resize(cpu.size());
        for (auto& expert_blobs : cpu_blobs) { expert_blobs.clear(); }
        std::vector<std::vector<const std::byte*>>& blobs = cpu_blobs;
        cpu_rans.resize(cpu.size());
        for (auto& expert_rans : cpu_rans) { expert_rans.clear(); }
        std::vector<std::vector<std::uint32_t>>& rans = cpu_rans;
        cpu_pal2.resize(cpu.size());
        for (auto& expert_pal2 : cpu_pal2) { expert_pal2.clear(); }
        std::vector<std::vector<std::uint32_t>>& pal2 = cpu_pal2;
        cpu_reads.clear();
        std::vector<FileRead>& reads = cpu_reads;
        std::uint64_t file_bytes = 0;
        std::vector<std::int32_t> cpu_hslots(cpu.size(), -1);
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            const auto e = cpu[i];
            if (host_cache && on_file(layer.source.experts[std::size_t(e)])) {
                cpu_hslots[i] = host_cache->lookup(li, e, /*count_stats=*/true);
            }
            for (const auto& blob : layer.source.experts[std::size_t(e)]) {
                const bool have_ram = blob.pinned != nullptr || cpu_hslots[i] >= 0;
                file_bytes += have_ram
                                  ? 0
                                  : (blob.stored_bytes ? blob.stored_bytes
                                                       : (blob.pal2_bytes ? blob.pal2_bytes : blob.bytes));
            }
        }
        if (cpu_bytes.size() < file_bytes) { cpu_bytes.resize(std::size_t(file_bytes)); }
        std::uint64_t at = 0;
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            const auto& exp_blobs = layer.source.experts[std::size_t(cpu[i])];
            for (std::size_t b = 0; b < exp_blobs.size(); ++b) {
                const auto& blob = exp_blobs[b];
                rans[i].push_back(std::uint32_t(blob.stored_bytes));
                pal2[i].push_back(std::uint32_t(blob.pal2_bytes));
                if (blob.pinned) {
                    blobs[i].push_back(static_cast<const std::byte*>(blob.pinned));
                    continue;
                }
                if (cpu_hslots[i] >= 0) {
                    blobs[i].push_back(host_cache->blob_data(cpu_hslots[i], b));
                    continue;
                }
                blobs[i].push_back(cpu_bytes.data() + at);
                for (const auto& extent : blob.extents) {
                    reads.push_back({extent.file, extent.offset,
                                     {reinterpret_cast<std::uint8_t*>(cpu_bytes.data() + at),
                                      std::size_t(extent.bytes)}});
                    at += extent.bytes;
                }
            }
        }
        double read_us = 0;
        std::uint64_t dma_disk_bytes = 0;
        const bool rans_pieces = std::any_of(pieces.begin(), pieces.end(),
                                             [](const Piece& piece) { return piece.stored != 0; });
        if (!direct && !reads.empty()) {
            for (const auto& piece : pieces) {
                if (!piece.pinned) { dma_disk_bytes += piece.pal2 ? piece.pal2 : piece.bytes; }
            }
        }
        // NMR1 pieces cannot take the small-DMA fast path below (their decodes launch
        // from flush_pieces), so a rans call takes the share path instead: issue() joins
        // the CPU reads with the call's last staged reads in flush_reads and prorates
        // their time by bytes. Either way the CPU share's reads overlap the copies
        // instead of starting when the last copy is queued.
        if (!direct && !reads.empty() && dma_disk_bytes <= half_bytes && !rans_pieces) {
            if (timed) { record(copies_begun, copies); }
            std::vector<StagedCopy> pinned;
            pinned.reserve(pieces.size());
            for (const auto& piece : pieces) {
                if (piece.pinned) {
                    const std::uint64_t copy_bytes = piece.pal2 ? piece.pal2 : piece.bytes;
                    pinned.push_back({piece.target, reinterpret_cast<const std::uint8_t*>(piece.pinned),
                                      static_cast<std::size_t>(copy_bytes),
                                      reinterpret_cast<const std::uint8_t*>(piece.pinned_device)});
                    delta.copied_bytes += copy_bytes;
                }
            }
            transfer_batch(copies, pinned, cudaMemcpyHostToDevice);
            for (const auto& [target, bytes] : zeroes) { zero(copies, target, bytes); }
            const bool have_dma = dma_disk_bytes != 0;
            if (have_dma) {
                CUDA_CHECK(ninfer::wait_for_event(copied[half]));
                for (const auto& piece : pieces) {
                    if (!piece.pinned) {
                        stage(piece, delta, copies);
                        delta.copied_bytes += piece.pal2 ? piece.pal2 : piece.bytes;
                    }
                }
            }
            const std::size_t dma_count = batch_reads.size();
            double staged_bytes = 0, share_bytes = 0;
            for (const auto& read : batch_reads) { staged_bytes += double(read.destination.size()); }
            for (const auto& read : reads) { share_bytes += double(read.destination.size()); }
            batch_reads.insert(batch_reads.end(), reads.begin(), reads.end());
            batch_xport.resize(batch_reads.size());
            batch_direct_bufs.resize(batch_reads.size(), nullptr);
            batch_direct_caps.resize(batch_reads.size(), 0);
            batch_host_slots.resize(batch_reads.size(), -1);
            const auto reading = std::chrono::steady_clock::now();
            try {
                read_now(batch_reads, [&](std::size_t i) {
                    if (i < dma_count) {
                        if (i < batch_host_slots.size() && batch_host_slots[i] >= 0) {
                            complete_host_stage_blob(batch_host_slots[i]);
                        }
                        const auto& copy = batch_copies[i];
                        transfer(copies, copy.target, copy.source, copy.bytes,
                                 cudaMemcpyHostToDevice);
                    }
                }, {}, &batch_xport);
            } catch (...) {
                if (have_dma) {
                    record(copied[half], copies);
                    CUDA_CHECK(ninfer::wait_for_event(copied[half]));
                }
                abort_host_stages();
                batch_reads.clear();
                batch_xport.clear();
                batch_direct_bufs.clear();
                batch_direct_caps.clear();
                batch_host_slots.clear();
                batch_copies.clear();
                throw;
            }
            read_us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - reading).count();
            // The submission also carried the DMA reads: charge the CPU only its byte share.
            if (staged_bytes + share_bytes > 0) {
                read_us *= share_bytes / (staged_bytes + share_bytes);
            }
            if (have_dma) {
                record(copied[half], copies);
                batch_copies.clear();
                staging_cursor = 0;
                half = 1 - half;
            }
            batch_reads.clear();
            batch_xport.clear();
            batch_direct_bufs.clear();
            batch_direct_caps.clear();
            batch_host_slots.clear();
            abort_host_stages();
            direct_reads.clear();
            pieces.clear();
            zeroes.clear();
            launch(copies);
            if (timed) { record(copies_done, copies); }
        } else if (reads.empty() && !pieces.empty() && cpu_overlap_en) {
            // All CPU experts are RAM-resident (pinned/HostTier) and GPU has misses to fetch:
            // run CPU AVX2 compute concurrently with io_uring NVMe reads & H2D DMA.
            const auto* ids_ov = static_cast<const std::int32_t*>(host_ids->data());
            ExpertCpuProducts::Work work_ov;
            work_ov.layer    = li;
            work_ov.experts  = cpu;
            work_ov.blobs    = blobs;
            work_ov.rans     = rans;
            work_ov.pal2     = pal2;
            work_ov.ids      = {ids_ov, pairs};
            work_ov.inputs   = static_cast<const std::byte*>(host_inputs->data());
            work_ov.products = static_cast<std::byte*>(host_products->data());
            work_ov.pool     = pool.get();
            if (!cpu_overlap_thread.joinable()) {
                cpu_overlap_thread = std::thread([this] {
                    std::unique_lock lock(cpu_overlap_mu);
                    for (;;) {
                        cpu_overlap_cv.wait(lock, [&] { return cpu_overlap_stop || cpu_overlap_busy; });
                        if (cpu_overlap_stop) { return; }
                        const auto* w = cpu_overlap_work;
                        lock.unlock();
                        ExpertCpuProducts::Done res{};
                        std::exception_ptr err;
                        try {
                            res = options.cpu.products->compute(*w);
                        } catch (...) { err = std::current_exception(); }
                        lock.lock();
                        cpu_overlap_res  = res;
                        cpu_overlap_err  = err;
                        cpu_overlap_busy = false;
                        cpu_overlap_done = true;
                        cpu_overlap_cv.notify_one();
                    }
                });
            }
            {
                std::lock_guard lock(cpu_overlap_mu);
                cpu_overlap_work = &work_ov;
                cpu_overlap_done = false;
                cpu_overlap_err  = nullptr;
                cpu_overlap_busy = true;
            }
            cpu_overlap_cv.notify_one();
            std::exception_ptr issue_err;
            try {
                issue();
            } catch (...) { issue_err = std::current_exception(); }
            ExpertCpuProducts::Done ov_res{};
            std::exception_ptr ov_err;
            {
                std::unique_lock lock(cpu_overlap_mu);
                cpu_overlap_cv.wait(lock, [&] { return cpu_overlap_done; });
                ov_res = cpu_overlap_res;
                ov_err = cpu_overlap_err;
            }
            if (issue_err) { std::rethrow_exception(issue_err); }
            if (ov_err) { std::rethrow_exception(ov_err); }
            const auto [used, microseconds] = ov_res;
            if (used > options.cpu.product_bytes) {
                throw std::logic_error("expert delivery: CPU products exceed their buffer");
            }
            auto* missing = static_cast<std::int32_t*>(host_missing->data());
            auto* listed  = missing + options.pair_capacity;
            const int experts = int(layer.source.experts.size());
            const auto left   = [&](std::int32_t e) {
                return e >= 0 && e < experts && (needed[e] & kMiss) && !call_cpu[std::size_t(e)];
            };
            for (std::uint32_t p = 0; p < pairs; ++p) { missing[p] = left(ids_ov[p]) ? ids_ov[p] : -1; }
            listed[0] = 0;
            for (int e = 0; e < experts; ++e) {
                if (left(e)) { listed[1 + listed[0]++] = e; }
            }
            std::vector<StagedCopy> result_copies;
            result_copies.reserve(used != 0 ? 4 : 3);
            result_copies.push_back({missing_ids.p, reinterpret_cast<const std::uint8_t*>(missing),
                                     std::size_t(pairs) * 4});
            result_copies.push_back({missing_experts, reinterpret_cast<const std::uint8_t*>(listed),
                                     std::size_t(1 + listed[0]) * 4});
            if (used != 0) {
                result_copies.push_back({products.p,
                                         static_cast<const std::uint8_t*>(host_products->data()), used});
            }
            *flag = 1;
            result_copies.push_back({cpu_flag.p, reinterpret_cast<const std::uint8_t*>(flag), 4});
            transfer_batch(copies, result_copies, cudaMemcpyHostToDevice);
            double work_done = 0;
            for (const auto e : cpu) {
                const int n = int(needed[e] & kCountMask);
                delta.cpu_pairs += std::uint64_t(n);
                work_done += ExpertSplit::cpu_work(megabytes(li), n);
            }
            tier->observe(ExpertTier::Service::Cpu, microseconds / double(cpu.size()));
            delta.cpu_experts += cpu.size();
            delta.read_bytes += file_bytes;
            if (options.cpu.balance) { split.computed(work_done, microseconds); }
            return;
        } else {
            share_reads   = reads.empty() ? nullptr : &reads;
            share_read_us = -1;
            try {
                issue();
            } catch (...) {
                share_reads = nullptr;
                throw;
            }
            share_reads = nullptr;
            read_us = share_read_us < 0 ? 0 : share_read_us;
            if (!reads.empty() && share_read_us < 0) { // no staged reads took them along
                const auto reading = std::chrono::steady_clock::now();
                read_now(reads);
                read_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - reading).count();
            }
        }
        const auto* ids = static_cast<const std::int32_t*>(host_ids->data());
        ExpertCpuProducts::Work work;
        work.layer    = li;
        work.experts  = cpu;
        work.blobs    = blobs;
        work.rans     = rans;
        work.pal2     = pal2;
        work.ids      = {ids, pairs};
        work.inputs   = static_cast<const std::byte*>(host_inputs->data());
        work.products = static_cast<std::byte*>(host_products->data());
        work.pool     = pool.get();
        const auto [used, microseconds] = options.cpu.products->compute(work);
        if (used > options.cpu.product_bytes) {
            throw std::logic_error("expert delivery: CPU products exceed their buffer");
        }
        // The missing set without the CPU's experts: per pair, then as a list.
        auto* missing = static_cast<std::int32_t*>(host_missing->data());
        auto* listed      = missing + options.pair_capacity;
        const int experts = int(layer.source.experts.size());
        const auto left   = [&](std::int32_t e) {
            return e >= 0 && e < experts && (needed[e] & kMiss) && !call_cpu[std::size_t(e)];
        };
        for (std::uint32_t p = 0; p < pairs; ++p) { missing[p] = left(ids[p]) ? ids[p] : -1; }
        listed[0] = 0;
        for (int e = 0; e < experts; ++e) {
            if (left(e)) { listed[1 + listed[0]++] = e; }
        }
        std::vector<StagedCopy> result_copies;
        result_copies.reserve(used != 0 ? 4 : 3);
        result_copies.push_back({missing_ids.p, reinterpret_cast<const std::uint8_t*>(missing),
                                 std::size_t(pairs) * 4});
        result_copies.push_back({missing_experts, reinterpret_cast<const std::uint8_t*>(listed),
                                 std::size_t(1 + listed[0]) * 4});
        if (used != 0) {
            result_copies.push_back({products.p,
                                     static_cast<const std::uint8_t*>(host_products->data()), used});
        }
        *flag = 1;
        result_copies.push_back({cpu_flag.p, reinterpret_cast<const std::uint8_t*>(flag), 4});
        transfer_batch(copies, result_copies, cudaMemcpyHostToDevice);
        double work_done = 0;
        for (const auto e : cpu) {
            const int n = int(needed[e] & kCountMask);
            delta.cpu_pairs += std::uint64_t(n);
            work_done += ExpertSplit::cpu_work(megabytes(li), n);
        }
        tier->observe(ExpertTier::Service::Cpu, microseconds / double(cpu.size()));
        delta.cpu_experts += cpu.size();
        delta.read_bytes += file_bytes;
        if (options.cpu.balance) { split.computed(work_done, microseconds + read_us); }
    }

    // The step of a request a stall message names (CudaHostHandshake::phase), with how this
    // delivery copies: a service stuck outside its watched waits shows which CUDA work it began.
    void step(const char* by_kernel, const char* by_engine) noexcept {
        handshake->phase(copy_kernel ? by_kernel : by_engine);
    }

    static bool on_file(const std::vector<ExpertBlob>& blobs) {
        return std::any_of(blobs.begin(), blobs.end(), [](const auto& b) { return !b.pinned; });
    }

    void serve(const CudaHostHandshake::Request& request) {
        const auto started = std::chrono::steady_clock::now();
        if (options.fxs) { fxs_release_host_sources(); }
        ExpertDeliveryStats delta;
        const std::size_t li = request.tag;
        auto& layer = layers.at(li);
        call_layer = li;
        replay_route_call_id_ = 0;
        replay_context("serve", request.sequence, static_cast<std::uint32_t>(li), request.sequence);
        replay_capacity("serve_begin", request.sequence, static_cast<std::uint32_t>(li), request.sequence);
        const auto* needed = static_cast<const std::uint32_t*>(needed_host->data());
        const int experts = int(layer.source.experts.size());
        delta.requests = 1;
        std::uint32_t routes = 0;
        std::fill(call_routed.begin(), call_routed.end(), 0);
        std::fill(call_cpu.begin(), call_cpu.end(), 0);
        for (int e = 0; e < experts; ++e) {
            const std::uint32_t count = needed[e] & kCountMask;
            call_count[std::size_t(e)] = count;
            if (!count) { continue; }
            ++routes;
            call_routed[std::size_t(e)] = 1;
            delta.pairs += count;
            if (needed[e] & kHit) {
                ++delta.hits;
                delta.pair_hits += count;
                if (vram_2hit_lru) {
                    const auto hs = layer.slot_of[std::size_t(e)];
                    if (hs >= 0) { slots[std::size_t(hs)].lru_used = ++vram_lru_clock; }
                }
                if (options.fxs) {
                    const auto s = layer.slot_of[std::size_t(e)];
                    const auto l = layer.lent_of[std::size_t(e)];
                    if (s >= 0) {
                        slru_touch(fxs_uid(false, s));
                        fxs_record_bg_hit(false, s, delta);
                    } else if (l >= 0) {
                        slru_touch(fxs_uid(true, l));
                        fxs_record_bg_hit(true, l, delta);
                    }
                }
            }
        }
        delta.routes = routes;
        const bool wide =
            ((request.width >= wide_min_pairs && 2 * routes >= std::uint32_t(experts)) ||
             (wide_min_pairs > 0 && routes >= 450u));
        // A call that came with the CPU's operands (a decode or verification call on the products
        // the CPU reproduces) leaves the CPU its share of the misses however many experts it routes.
        const bool cpu_operands = layer.cpu && (request.flags & kCpuCall);
        // The authoritative phase is the caller's explicit tag. A call with no tag is a prompt
        // chunk exactly while the engine holds a prompt session open (prompt_phase(true) set
        // prompting, which drain() makes visible to this thread before it is read); M4's width
        // heuristic remains only for a call that carries neither. An untagged narrow tail and an
        // untagged decode are inherently ambiguous after an abandoned bracket; the integrated
        // engine therefore tags every call and owns bracket retirement before the next call.
        const CallPhase phase =
            (request.flags & kPhaseSpeculative) != 0
                ? CallPhase::Speculative
                : (request.flags & kPhasePrefill) != 0
                      ? CallPhase::Prefill
                      : (request.flags & kPhaseDecode) != 0
                            ? CallPhase::Decode
                            : (prompting ? CallPhase::Prefill
                                         : ((wide && !cpu_operands) ? CallPhase::Prefill
                                                                    : CallPhase::Decode));
        const bool is_prefill_call = phase == CallPhase::Prefill;
        const bool is_speculative_call = phase == CallPhase::Speculative;
        const bool isolate_prompt =
            tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
        // Latch before any admission decision: helpers and post() must see the same phase.
        call_phase = phase;
        call_prompt_transport = isolate_prompt ? is_prefill_call : prompting.load();
        if (replay_) {
            replay_->event(replay_capture::kCallBegin, request.sequence, static_cast<std::uint32_t>(li),
                           request.sequence,
                           {replay_capture::Field::U("phase", static_cast<std::uint8_t>(phase)),
                            replay_capture::Field::U("pairs", request.width),
                            replay_capture::Field::U("routes", routes),
                            replay_capture::Field::Bool("wide", wide),
                            replay_capture::Field::Bool("cpu_operands", cpu_operands),
                            replay_capture::Field::Bool("prefill", is_prefill_call),
                            replay_capture::Field::Bool("speculative", is_speculative_call),
                            replay_capture::Field::Bool("prompt_transport", call_prompt_transport)});
        }
        if (prompting && is_prefill_call) {
            layer.last_prompt.assign(call_count.begin(), call_count.begin() + experts);
            for (int e = 0; e < experts; ++e) {
                layer.prompt_hits[std::size_t(e)] += call_count[std::size_t(e)];
            }
        }
        if (unified_async_io) {
            if (wide || is_prefill_call || call_prompt_transport) {
                if (cold_queue && cold_queue->async_inflight() > 0) { drain_unified_async(); }
            } else {
                // Reap any L/L+1/L+2 prefetches that completed during L-1 MoE + L MLA so they are
                // immediately visible as HostTier / ready_pinned hits during miss scanning!
                pump_unified_async_pf(int(li), /*allow_submit=*/false, 0U);
            }
        }
        if (options.fxs) {
            fxs_commit_d2h(/*wait_all=*/wide, wide ? std::nullopt : std::optional<std::size_t>(li));
        }
        if (!wide && li == 0 && eot_waiting_next) {
            const double gap_us =
                std::chrono::duration<double, std::micro>(started - eot_prepared_at).count();
            eot_waiting_next = false;
            if (gap_us > 0.0 && gap_us < 25000.0) {
                eot_gap_us =
                    eot_gap_samples == 0 ? gap_us : 0.75 * eot_gap_us + 0.25 * gap_us;
                ++eot_gap_samples;
            }
        } else if (wide) {
            eot_waiting_next = false;
        }
        step("serving, copies by kernel: querying earlier copies' events",
             "serving, copies by the copy engine: querying earlier copies' events");
        land(!wide);
        if (options.fxs && !fxs_rehyd_inflight.empty()) {
            ExpertDeliveryStats rdelta;
            (void)fxs_land_rehydrated(/*wait_all=*/false,
                                      wide ? std::nullopt : std::optional<std::size_t>(li), rdelta);
            add(rdelta);
        }
        if (options.fxs && !fxs_bg_inflight.empty()) {
            ExpertDeliveryStats bdelta;
            (void)fxs_land_bg(/*wait_all=*/false,
                              wide ? std::nullopt : std::optional<std::size_t>(li), bdelta);
            add(bdelta);
        }
        step("serving, copies by kernel: assigning the call's experts",
             "serving, copies by the copy engine: assigning the call's experts");
        ++stamp;
        for (int e = 0; e < experts; ++e) {
            const auto l = layer.lent_of[std::size_t(e)];
            if (call_routed[std::size_t(e)] && l >= 0) { lent_slots[std::size_t(l)].used = stamp; }
        }
        // Only wide calls in a row to two layers set a successor: the narrow calls between prompts
        // and a prompt span's repeated calls to one layer leave the order of its passes.
        if (wide && previous_wide && previous_layer >= 0 && previous_layer != std::int64_t(li)) {
            layers[std::size_t(previous_layer)].successor = std::int64_t(li);
        }
        // A short final chunk may route fewer than half the experts. It still has the
        // preceding wide call's bank, and that call reset quiet_passes, so neither bank
        // can be lent here. Keep filling the other bank after serving this chunk.
        const bool tail_chunk = previous_wide && call_bank >= 0 && !(request.flags & kCpuCall);
        if (previous_layer != std::int64_t(li) || (!wide && !tail_chunk)) { leave_ahead(delta); }
        if (options.fxs && wide && !previous_wide) {
            fxs_decode_passes = 0;
            fxs_recent_passes = 0;
            for (auto& l : layers) {
                std::fill(l.fxs_cpu_misses.begin(), l.fxs_cpu_misses.end(), std::uint8_t(0));
                std::fill(l.fxs_recent_hits.begin(), l.fxs_recent_hits.end(), 0.0f);
            }
        }
        if (options.fxs && wide) {
            ExpertDeliveryStats bdelta;
            fxs_cancel_bg(bdelta);
            add(bdelta);
        }
        previous_layer = std::int64_t(li);
        previous_wide  = wide;
        const bool new_pass = !wide && last_narrow >= 0 && std::int64_t(li) < last_narrow;
        if (options.fxs && !wide) {
            if (new_pass || li == 0) { fxs_bg_candidates.clear(); }
            if (new_pass && ++fxs_recent_passes >= kFxsRecentDecayPasses) {
                fxs_recent_passes = 0;
                for (auto& l : layers) {
                    for (auto& h : l.fxs_recent_hits) { h *= kFxsRecentDecay; }
                }
            }
            for (int e = 0; e < experts; ++e) {
                if (call_count[std::size_t(e)]) {
                    layer.fxs_recent_hits[std::size_t(e)] += float(call_count[std::size_t(e)]);
                }
            }
        }
        if (options.fxs && new_pass && (request.flags & kCpuCall) &&
            ++fxs_decode_passes >= kFxsCpuMissDecayPasses) {
            fxs_decode_passes = 0;
            for (auto& l : layers) {
                for (auto& c : l.fxs_cpu_misses) { c >>= 1; }
            }
        }
        if (la_enabled) {
            serve_cur_li.store(wide ? -1 : std::int32_t(li), std::memory_order_release);
            if (wide) { clear_gpu_prefetch(); }
        }
        if (host_cache) {
            host_cache->begin_epoch();
            if (!is_prefill_call && options.top_k > 0) {
                host_cache->set_wide_slru_mode(request.width >= 12U * options.top_k);
            }
            if (!rounds || cudaStreamQuery(rounds) == cudaSuccess) {
                host_cache->release_round_pins();
            }
        }
        if (wide) { quiet_passes = 0; }
        if (per_bank && ((mini_bank_cap > 0 && !wide) || (new_pass && ++quiet_passes >= 2))) {
            // Only narrow calls ran for two passes: the banks become cache slots.
            bool lent_now = false;
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (!bank_lent[b]) {
                    lend_bank(int(b));
                    lent_now = true;
                }
            }
            if (options.fxs && lent_now) {
                std::lock_guard lock(mutex);
                (void)fxs_start_async_rehydrate_locked(/*include_lent=*/true);
            }
        }
        const int held = bank_holding(li);
        int k = held;
        if (wide && per_bank) {
            if (options.fxs) {
                ExpertDeliveryStats rdelta;
                fxs_cancel_rehydrate(rdelta);
                add(rdelta);
            }
            // The wide call's bank: a lent one is taken back first.
            if (k < 0) { k = pick_bank(-1); }
            if (bank_lent[std::size_t(k)]) { reclaim_bank(k, delta); }
            // When a full layer resumes a known prompt order, the next layer needs the
            // other bank. Take it back before this call binds any of its lent rows.
            if (bank_state.size() == 2 && bank_lent[std::size_t(1 - k)] &&
                routes == std::uint32_t(experts) && layer.successor >= 0 && !cpu_operands) {
                reclaim_bank(1 - k, delta);
            }
        }
        const bool lent = !wide && any_lent();
        poll_demotes(/*wait_all=*/false);
        if (decode_scratch_mode && !wide) { clear_scratch(); }
        std::uint32_t scratch_cur = 0;
        serve_lent_taken.clear();
        serve_host_releases.clear();
        serve_host_demotes.clear();
        serve_d2d_copies.clear();
        serve_pf_waits.clear();
        serve_la_nvme_hits = 0;
        serve_la_nvme_inflight_hits = 0;
        std::int32_t gpu_pref_slot_of[512];
        bool has_gpu_pref_cur = false;
        serve_wait_la_bank = -1;
        if (la_enabled && !wide && gpu_pref[li & 1U].target_li == std::int32_t(li) &&
            !gpu_pref[li & 1U].entries.empty()) {
            std::fill_n(gpu_pref_slot_of, 512, -1);
            for (const auto& ge : gpu_pref[li & 1U].entries) {
                if (ge.exp >= 0 && ge.exp < 512) { gpu_pref_slot_of[ge.exp] = std::int32_t(ge.pslot); }
            }
            has_gpu_pref_cur = true;
            if (la_copies && gpu_pref[li & 1U].event_recorded) {
                serve_wait_la_bank = int(li & 1U);
            }
        }
        // The HostTier's S3-FIFO scores are persistent learning too: a speculative call's rows are
        // not scored until the verifier has committed them (ExpertDelivery::spec_commit replays
        // the committed ones). A prompt chunk never scored them under Isolate.
        if (host_cache && !wide && !is_prefill_call &&
            !(isolate_prompt && is_speculative_call)) {
            for (int e = 0; e < experts; ++e) {
                if (call_count[std::size_t(e)]) {
                    host_cache->on_route(li, e, float(call_count[std::size_t(e)]));
                }
            }
        }
        std::vector<std::int32_t>& lent_taken = serve_lent_taken;
        serve_fxs_picked.clear();
        std::vector<std::int32_t>& fxs_picked = serve_fxs_picked;
        const auto fxs_recycle_call_rings = [&] {
            for (const auto r : fxs_call_rings) { fxs_recycle_ring(r); }
            fxs_call_rings.clear();
        };
        const auto fxs_flush_mid_layer = [&] {
            if (!pieces.empty() || !fxs_d2h_copies.empty() ||
                !fxs_d2h_pending.empty() || !fxs_host_release.empty() ||
                !fxs_call_rings.empty()) {
                fxs_issue_d2h();
                flush_pieces(delta, copies);
                finish(copies);
                fxs_commit_swaps();
                fxs_recycle_call_rings();
                fxs_picked.clear();
            }
        };
        const std::vector<std::int32_t> no_cpu;
        const auto& cpu =
            cpu_operands ? cpu_share(li, needed, held, options.fxs && !wide, wide, delta) : no_cpu;
        if (!cpu.empty()) { cpu_until = started + std::chrono::milliseconds(500); }
        serve_to_bank.clear();
        std::vector<std::int32_t>& to_bank = serve_to_bank;
        for (int e = 0; e < experts; ++e) {
            if (!(needed[e] & kMiss)) { continue; }
            ++delta.misses;
            const bool file = !expert_in_host_ram(li, e);
            ++(file ? delta.file_miss_count : delta.ram_miss_count);
            if (!wide) tier->backing(li, e, file, call_cpu[std::size_t(e)] != 0);
            if (call_cpu[std::size_t(e)]) {
                if (options.fxs && !wide && !layer.fxs_cpu_misses.empty()) {
                    auto& cnt = layer.fxs_cpu_misses[std::size_t(e)];
                    const std::uint8_t prior = cnt;
                    if (cnt < std::uint8_t(255)) { ++cnt; }
                    if (prior < kFxsCpuPromoteMisses) {
                        ++delta.fxs_bg_skip_one_off;
                    } else {
                        ++delta.fxs_bg_nominations;
                        fxs_nominate_bg_candidate(li, e, needed[e] & kCountMask, cnt, delta);
                    }
                }
                continue;
            }
            const auto s = layer.slot_of[std::size_t(e)];
            if (s >= 0 && !slots[std::size_t(s)].pending) {
                // Promoted or landed after the split read its entry.
                point_slot(li, e, s);
                if (options.fxs) {
                    slru_touch(fxs_uid(false, s));
                    fxs_record_bg_hit(false, s, delta);
                    if (!layer.fxs_cpu_misses.empty()) { layer.fxs_cpu_misses[std::size_t(e)] = 0; }
                }
                continue;
            }
            if (held >= 0 && bank_state[std::size_t(held)].valid[std::size_t(e)]) {
                ++delta.bank_reuses;
                point_bank(li, e, held);
                continue;
            }
            // A wide call reads a lent slot's entry as a miss; the slot keeps its bytes until a
            // later call takes its bank back.
            if (layer.lent_of[std::size_t(e)] >= 0) {
                if (options.fxs && !wide) {
                    const auto l = layer.lent_of[std::size_t(e)];
                    slru_touch(fxs_uid(true, l));
                    fxs_record_bg_hit(true, l, delta);
                    if (!layer.fxs_cpu_misses.empty()) { layer.fxs_cpu_misses[std::size_t(e)] = 0; }
                }
                continue;
            }
            if (!wide && options.fxs && s < 0) {
                const auto& blobs = layer.source.experts[std::size_t(e)];
                const std::size_t nb = blobs.size();
                const bool in_host = fxs_expert_in_host(li, e);
                const std::uint64_t slot_cap =
                    std::min(pools[layer.pool].slot_bytes, slot_bytes);
                bool can_admit = true;
                FxsStagedSsd staged_ssd;
                std::optional<FxsRehydReady> ready_ssd;
                std::uint64_t in_len[2]{}, in_pal[2]{}, in_off1 = 0, in_total = 0;
                if (in_host) {
                    for (std::size_t b = 0; b < nb && b < 2; ++b) {
                        in_pal[b] = blobs[b].pal2_bytes;
                        in_len[b] = in_pal[b] ? in_pal[b] : blobs[b].bytes;
                    }
                    in_off1  = nb > 1 ? aligned(in_len[0]) : 0;
                    in_total = nb > 1 ? in_off1 + in_len[1] : in_len[0];
                    if (options.fxs_pal1_vram && nb == 2 && in_total > slot_cap) {
                        can_admit = false;
                    }
                } else if (options.fxs_pal1_vram && nb == 2) {
                    ready_ssd = fxs_try_pop_ready(li, e);
                    if (ready_ssd && ready_ssd->packed_pal1 && ready_ssd->total_copy <= slot_cap) {
                        in_len[0] = ready_ssd->len[0];
                        in_len[1] = ready_ssd->len[1];
                        in_pal[0] = ready_ssd->pal[0];
                        in_pal[1] = ready_ssd->pal[1];
                        in_off1   = ready_ssd->buf_off[1];
                        in_total  = ready_ssd->total_copy;
                        delta.read_bytes += ready_ssd->read_bytes;
                    } else {
                        if (ready_ssd) {
                            fxs_recycle_ring(ready_ssd->ring_idx);
                            ready_ssd.reset();
                        }
                        staged_ssd = fxs_stage_ssd_pal1(li, e, slot_cap, delta);
                        if (!staged_ssd.ok) { can_admit = false; }
                        else {
                            in_len[0] = staged_ssd.len[0];
                            in_len[1] = staged_ssd.len[1];
                            in_pal[0] = staged_ssd.pal[0];
                            in_pal[1] = staged_ssd.pal[1];
                            in_off1   = staged_ssd.off1;
                            in_total  = staged_ssd.total;
                        }
                    }
                } else {
                    for (std::size_t b = 0; b < nb && b < 2; ++b) {
                        in_pal[b] = blobs[b].pal2_bytes;
                        in_len[b] = in_pal[b] ? in_pal[b] : blobs[b].bytes;
                    }
                    in_off1  = nb > 1 ? aligned(in_len[0]) : 0;
                    in_total = nb > 1 ? in_off1 + in_len[1] : in_len[0];
                }
                if (can_admit && fxs_free_vram_count(layer.pool) == 0) {
                    fxs_flush_mid_layer();
                }
                if (can_admit && fxs_free_vram_count(layer.pool) == 0) {
                    // Extreme pressure fallback (e.g., many SSD misses in one narrow call after
                    // KV shrink when all free host slots are full): evict coldest non-routed SLRU
                    // victim back to its file origin so a narrow call never touches a lent bank.
                    const auto drop_scan = [&](std::int32_t start) -> std::int32_t {
                        for (std::int32_t uid = start; uid >= 0;
                             uid = fxs_nodes[std::size_t(uid)].prev) {
                            const bool vlent = std::size_t(uid) >= slots.size();
                            const std::int32_t vidx =
                                vlent ? uid - std::int32_t(slots.size()) : uid;
                            if (vlent && (!per_bank || !bank_lent[std::uint32_t(vidx) / per_bank])) {
                                continue;
                            }
                            if (!vlent && (slots[std::size_t(vidx)].pending ||
                                           slots[std::size_t(vidx)].pool != layer.pool)) {
                                continue;
                            }
                            const std::int32_t vl = vlent ? lent_slots[std::size_t(vidx)].layer
                                                          : slots[std::size_t(vidx)].layer;
                            const std::int32_t ve = vlent ? lent_slots[std::size_t(vidx)].expert
                                                          : slots[std::size_t(vidx)].expert;
                            if (vl < 0 || ve < 0) { continue; }
                            if (std::size_t(vl) == li && call_routed[std::size_t(ve)]) { continue; }
                            slru_remove(uid);
                            if (vlent) {
                                fxs_record_bg_evict(true, vidx, delta);
                                point_nowhere(std::size_t(vl), ve);
                                ++delta.lent_evictions;
                            } else {
                                evict(vidx, delta);
                            }
                            fxs_push_free_vram(vlent, vidx);
                            return uid;
                        }
                        return -1;
                    };
                    if (drop_scan(fxs_prob_tail) < 0) { (void)drop_scan(fxs_prot_tail); }
                }
                if (can_admit && fxs_free_vram_count(layer.pool) > 0) {
                    const auto [dst_is_lent, dst_idx] = fxs_pop_free_vram(layer.pool);
                    // Replenish the VRAM free reserve via concurrent D2H of the coldest SLRU
                    // victim when free VRAM dips below fxs_reserve_target(). If host swap slots
                    // ran dry mid-layer (e.g. a medium narrow prompt with >48 misses), flush the
                    // batch so completed H2D sources immediately return to fxs_host->free_slots.
                    if (fxs_free_vram_count(layer.pool) < fxs_reserve_target()) {
                        std::int32_t h_dst[2]{-1, -1};
                        auto v_uid = fxs_pick_victim(li, layer.pool, fxs_picked, h_dst);
                        if (v_uid < 0 &&
                            (!fxs_host_release.empty() || !fxs_d2h_pending.empty())) {
                            fxs_flush_mid_layer();
                            v_uid = fxs_pick_victim(li, layer.pool, fxs_picked, h_dst);
                        }
                        if (v_uid >= 0) {
                            fxs_picked.push_back(v_uid);
                            slru_remove(v_uid);
                            const bool v_lent = std::size_t(v_uid) >= slots.size();
                            const std::int32_t v_idx =
                                v_lent ? v_uid - std::int32_t(slots.size()) : v_uid;
                            fxs_record_bg_evict(v_lent, v_idx, delta);
                            std::size_t vl = 0;
                            std::int32_t ve = -1;
                            const std::vector<std::uint64_t>* v_off = nullptr;
                            const std::vector<std::uint64_t>* v_pal = nullptr;
                            const std::vector<std::uint64_t>* v_len = nullptr;
                            std::byte* v_base = nullptr;
                            if (v_lent) {
                                auto& ls = lent_slots[std::size_t(v_idx)];
                                vl       = std::size_t(ls.layer);
                                ve       = ls.expert;
                                v_off    = &ls.blob_offset;
                                v_pal    = &ls.pal_bytes;
                                v_len    = &ls.stored_bytes;
                                v_base   = lent_base(v_idx);
                                point_nowhere(vl, ve);
                                ++delta.lent_evictions;
                            } else {
                                auto& ps = slots[std::size_t(v_idx)];
                                vl       = std::size_t(ps.layer);
                                ve       = ps.expert;
                                v_off    = &ps.blob_offset;
                                v_pal    = &ps.pal_bytes;
                                v_len    = &ps.stored_bytes;
                                v_base   = slot_base(v_idx);
                                layers[vl].slot_of[std::size_t(ve)] = -1;
                                --layers[vl].cached;
                                point_nowhere(vl, ve);
                                ps.layer = ps.expert = -1;
                                ps.pending = false;
                                ++delta.evictions;
                            }
                            if (h_dst[0] >= 0) {
                                const std::size_t vnb = v_len->size();
                                FxsPendingD2H pend;
                                pend.vram_is_lent = v_lent;
                                pend.vram_idx     = v_idx;
                                pend.layer        = vl;
                                pend.expert       = ve;
                                pend.blob_count   = std::uint32_t(vnb);
                                for (std::size_t b = 0; b < vnb && b < 2; ++b) {
                                    const auto& hs = fxs_host->slots[std::size_t(h_dst[b])];
                                    fxs_d2h_copies.push_back(
                                        {hs.host, v_base + (*v_off)[b], std::size_t((*v_len)[b])});
                                    delta.fxs_d2h_bytes += (*v_len)[b];
                                    pend.host_slot[b] = h_dst[b];
                                    pend.len[b]       = (*v_len)[b];
                                    pend.pal[b]       = (*v_pal)[b];
                                }
                                fxs_d2h_pending.push_back(pend);
                                ++delta.fxs_swaps;
                            } else {
                                fxs_push_free_vram(v_lent, v_idx);
                            }
                        }
                    }
                    // Populate destination VRAM slot metadata and queue H2D transfer.
                    std::byte* dst_base = dst_is_lent ? lent_base(dst_idx) : slot_base(dst_idx);
                    auto& dst_off = dst_is_lent ? lent_slots[std::size_t(dst_idx)].blob_offset
                                                : slots[std::size_t(dst_idx)].blob_offset;
                    auto& dst_pal = dst_is_lent ? lent_slots[std::size_t(dst_idx)].pal_bytes
                                                : slots[std::size_t(dst_idx)].pal_bytes;
                    auto& dst_len = dst_is_lent ? lent_slots[std::size_t(dst_idx)].stored_bytes
                                                : slots[std::size_t(dst_idx)].stored_bytes;
                    auto& dst_wr  = dst_is_lent ? lent_slots[std::size_t(dst_idx)].written
                                                : slots[std::size_t(dst_idx)].written;
                    if (options.fxs_pal1_vram && nb == 2) {
                        dst_off[0] = 0;
                        dst_off[1] = in_off1;
                        dst_pal[0] = in_pal[0];
                        dst_pal[1] = in_pal[1];
                        dst_len[0] = in_len[0];
                        dst_len[1] = in_len[1];
                        dst_wr[0]  = in_len[0];
                        dst_wr[1]  = in_len[1];
                        if (in_host) {
                            for (std::size_t b = 0; b < 2; ++b) {
                                const auto h_src = layer.host_slot_of[std::size_t(e) * nb + b];
                                const auto& hs = fxs_host->slots[std::size_t(h_src)];
                                Piece piece;
                                piece.target = dst_base + dst_off[b];
                                piece.pinned = hs.host;
                                piece.pinned_device =
                                    hs.device_alias
                                        ? static_cast<const std::byte*>(hs.device_alias)
                                        : hs.host;
                                piece.region = hs.region;
                                piece.bytes  = in_len[b];
                                pieces.push_back(std::move(piece));
                                fxs_host_release.push_back({li, e, std::uint8_t(b), h_src});
                            }
                        } else if (ready_ssd) {
                            transfer(copies, dst_base, fxs_rehyd_slot_ptr(ready_ssd->ring_idx),
                                     std::size_t(in_total), cudaMemcpyHostToDevice);
                            fxs_call_rings.push_back(ready_ssd->ring_idx);
                            delta.copied_bytes += in_total;
                        } else {
                            transfer(copies, dst_base, staged_ssd.ptr, std::size_t(in_total),
                                     cudaMemcpyHostToDevice);
                            record(fxs_staged[staged_ssd.stage_idx], copies);
                            delta.copied_bytes += in_total;
                        }
                    } else {
                        dst_off = dst_is_lent ? slot_offset : pools[layer.pool].offset;
                        for (std::size_t b = 0; b < nb; ++b) {
                            const auto& blob = blobs[b];
                            dst_pal[b] = blob.pal2_bytes;
                            dst_len[b] = blob.pal2_bytes ? blob.pal2_bytes : blob.bytes;
                            add_piece(dst_base + dst_off[b], blob, tier_key_of(li, e, b));
                            if (!blob.pal2_bytes && dst_wr[b] > blob.bytes) {
                                zeroes.push_back(
                                    {dst_base + dst_off[b] + blob.bytes, dst_wr[b] - blob.bytes});
                            }
                            dst_wr[b] = dst_len[b];
                            if (in_host) {
                                const auto h_src = layer.host_slot_of[std::size_t(e) * nb + b];
                                fxs_host_release.push_back({li, e, std::uint8_t(b), h_src});
                            }
                        }
                    }
                    if (!dst_is_lent) {
                        occupy(dst_idx, li, e, false);
                        point_slot(li, e, dst_idx);
                        ++delta.admissions;
                    } else {
                        point_lent(li, e, dst_idx);
                        ++delta.lent_admissions;
                    }
                    if (!layer.fxs_cpu_misses.empty()) { layer.fxs_cpu_misses[std::size_t(e)] = 0; }
                    slru_push_seg(fxs_uid(dst_is_lent, dst_idx), 1);
                    continue;
                }
            }
            // A round's candidate whose copy is still in flight is served from the bank.
            if (has_gpu_pref_cur && e < 512 && gpu_pref_slot_of[e] >= 0) {
                ++delta.la_gpu_hits;
                const auto pslot = std::size_t(gpu_pref_slot_of[e]);
                const std::byte* pbase = static_cast<const std::byte*>(banks[0].p) + pslot * slot_bytes;
                const auto& blobs = layer.source.experts[std::size_t(e)];
                const auto replay_gpu_use = [&](const char* outcome, std::int32_t dst) noexcept {
                    if (!replay_) { return; }
                    std::uint64_t bytes = 0;
                    for (const auto& blob : blobs) { bytes += blob.bytes; }
                    replay_->event(replay_capture::kGpuUse, replay_route_call_id_,
                                   static_cast<std::uint32_t>(li), pslot,
                                   {replay_capture::Field::S("outcome", outcome),
                                    replay_capture::Field::I("expert", e),
                                    replay_capture::Field::U("pslot", pslot),
                                    replay_capture::Field::I("destination_slot", dst),
                                    replay_capture::Field::U("bytes", bytes)});
                };
                replay_gpu_use("offer", -1);
                if (!wide && !is_prefill_call && !options.fxs && s < 0) {
                    const auto slot = admit_slot(li, e, needed[e] & kCountMask, delta,
                                                 /*is_host_hit=*/true);
                    if (slot >= 0) {
                        occupy(slot, li, e, false);
                        const bool was_in_host = host_cache && host_cache->contains(li, e);
                        for (std::size_t b = 0; b < blobs.size(); ++b) {
                            serve_d2d_copies.push_back({slot_blob(slot, b), pbase + slot_offset[b], blobs[b].bytes});
                            slot_written(slot, b, blobs[b].bytes);
                        }
                        if (host_exclusive && was_in_host) { serve_host_releases.emplace_back(li, e); }
                        ++delta.admissions;
                        point_slot(li, e, slot);
                        replay_gpu_use("persistent", slot);
                        continue;
                    }
                }
                point(li, e, [&](std::size_t b) { return const_cast<std::byte*>(pbase + slot_offset[b]); },
                      [&](std::size_t b) { return blobs[b].pal2_bytes != 0; });
                scratch_used.push_back({li, e});
                ++delta.lent_admissions;
                replay_gpu_use("scratch", -1);
                continue;
            }
            if (!wide && !is_prefill_call && !options.fxs && s < 0) {
                const bool was_in_host = host_cache && host_cache->contains(li, e);
                const std::uint32_t epairs = needed[e] & kCountMask;
                const auto slot = admit_slot(li, e, epairs, delta, was_in_host);
                if (slot >= 0) {
                    occupy(slot, li, e, false);
                    add_expert_pieces(li, e, [&](std::size_t b) { return slot_blob(slot, b); },
                                      !host_exclusive && !call_prompt_transport,
                                      -1, -1, host_promote_cnt2 && epairs >= 2U);
                    if (host_exclusive && was_in_host) { serve_host_releases.emplace_back(li, e); }
                    for (std::size_t b = 0; b < layer.source.experts[std::size_t(e)].size(); ++b) {
                        slot_written(slot, b, layer.source.experts[std::size_t(e)][b].bytes);
                    }
                    ++delta.admissions;
                    point_slot(li, e, slot);
                    continue;
                }
            }
            if (decode_scratch_mode && !wide) {
                const std::uint32_t scratch_lim = la_enabled ? gpu_pref_base : mini_bank_cap;
                if (scratch_cur < scratch_lim) {
                    const std::uint32_t sslot = scratch_cur++;
                    std::byte* sbase =
                        static_cast<std::byte*>(banks[0].p) + std::size_t(sslot) * slot_bytes;
                    const std::uint32_t epairs = needed[e] & kCountMask;
                    const bool hot_prefill_admit =
                        host_prefill_bypass && is_prefill_call && host_prefill_min_hits > 0U &&
                        epairs >= host_prefill_min_hits;
                    const bool allow_host_admit =
                        !call_prompt_transport &&
                        (!(host_prefill_bypass && (wide || is_prefill_call)) || hot_prefill_admit);
                    add_expert_pieces(li, e, [&](std::size_t b) { return sbase + slot_offset[b]; },
                                      allow_host_admit,
                                      /*scratch_bank=*/std::int16_t(0),
                                      /*scratch_slot=*/std::int32_t(sslot),
                                      host_promote_cnt2 && !is_prefill_call && epairs >= 2U);
                    compact_tails(sbase, li, e);
                    point(li, e, [&](std::size_t b) { return sbase + slot_offset[b]; },
                          [&](std::size_t b) {
                              return layer.source.experts[std::size_t(e)][b].pal2_bytes != 0;
                          });
                    scratch_used.push_back({li, e});
                    ++delta.lent_admissions;
                    continue;
                }
                auto& pool = pool_of(li);
                std::int32_t fs = -1;
                // The demotion reserve is a promise to the full-duplex D2H path, so this last
                // resort does not spend it either.
                if (pool.free.size() > demote_reserve_for(pool)) {
                    fs = pool.free.back();
                    pool.free.pop_back();
                } else {
                    // No free slot: take the coldest slot the call does not route, ranked exactly
                    // as admission_victim() and round_swaps() rank victims, recent-hit protection
                    // included, so a warm decode expert is not the one that gives way.
                    float best_score = std::numeric_limits<float>::infinity();
                    std::uint64_t best_lru = std::numeric_limits<std::uint64_t>::max();
                    {
                        std::lock_guard lock(mutex);
                        for (std::int32_t cand = pool.first;
                             cand < pool.first + std::int32_t(pool.count); ++cand) {
                            const auto& sl = slots[std::size_t(cand)];
                            if (sl.layer >= 0 && !sl.pending &&
                                !(std::size_t(sl.layer) == li &&
                                  call_routed[std::size_t(sl.expert)])) {
                                if (vram_2hit_lru) {
                                    if (sl.lru_used < best_lru) {
                                        best_lru = sl.lru_used;
                                        fs       = cand;
                                    }
                                } else {
                                    const float sc =
                                        tier->victim_priority(std::size_t(sl.layer), sl.expert);
                                    if (sc < best_score) {
                                        best_score = sc;
                                        fs         = cand;
                                    }
                                }
                            }
                        }
                    }
                    if (fs >= 0) { evict(fs, delta); }
                }
                if (fs >= 0) {
                    occupy(fs, li, e, false);
                    const bool was_in_host = host_cache && host_cache->contains(li, e);
                    add_expert_pieces(li, e, [&](std::size_t b) { return slot_blob(fs, b); },
                                      !host_exclusive && !call_prompt_transport);
                    if (host_exclusive && was_in_host) { serve_host_releases.emplace_back(li, e); }
                    for (std::size_t b = 0; b < layer.source.experts[std::size_t(e)].size(); ++b) {
                        slot_written(fs, b, layer.source.experts[std::size_t(e)][b].bytes);
                    }
                    ++delta.admissions;
                    point_slot(li, e, fs);
                    continue;
                }
                throw std::logic_error("expert delivery: decode scratch bank overflow");
            }
            if (lent && !options.fxs) {
                // Lent banks take every miss no cache slot took, so none needs a bank.
                const auto l = next_lent(li, lent_taken);
                if (l < 0) {
                    throw std::logic_error("expert delivery: no lent slot for a narrow call's miss");
                }
                lent_taken.push_back(l);
                admit_lent(l, li, e, delta);
                continue;
            }
            to_bank.push_back(e);
        }
        // The tier learns from decode and verification only; a call below the last narrow one
        // starts a pass (a draft layer's repeated calls do not). It learns after the call's
        // copies are issued and its CPU products computed, so neither waits behind a pass's
        // round; the call's tables, uploaded after it, carry the round's evictions before
        // any later layer runs. (AW1 bf51e7bde.)
        const auto learn = [&] {
            if (isolate_prompt) {
                if (is_prefill_call) {
                    if (!wide && !options.fxs && options.top_k != 0 && pool_of(li).count != 0) {
                        std::lock_guard lock(mutex);
                        tier->prompt_narrow(li, std::span(call_count.data(), std::size_t(experts)),
                                            float(options.top_k));
                    }
                    return;
                }
                // Speculative calls journal even when their width selects the wide physical path;
                // width is not a semantic phase and must not silently skip accepted learning.
                if (is_speculative_call) {
                    settle_pending = false;
                    if (!wide) {
                        if (!options.fxs && new_pass) {
                            round(delta);
                            if (host_cache) { host_cache->on_pass_end(); }
                        }
                        last_narrow = std::int64_t(li);
                    }
                    // Nothing is learned before the verifier has accepted the row. The mapped ID
                    // supply is guaranteed for an opted-in journal; absence is an integration
                    // error, not an empty successful round.
                    std::lock_guard lock(mutex);
                    if (!tier->spec_open()) {
                        tier->spec_unjournaled();
                        throw std::logic_error(
                            "expert delivery: speculative call without an open journal");
                    } else {
                        const std::size_t id_bytes =
                            std::size_t(request.width) * sizeof(std::int32_t);
                        if (!host_ids || host_ids->size() < id_bytes) {
                            throw std::logic_error(
                                "expert delivery: speculative route IDs are unavailable");
                        }
                        tier->spec_route_layer(
                            li, std::span(static_cast<const std::int32_t*>(host_ids->data()),
                                          request.width));
                        if (!tier->spec_open()) {
                            throw std::logic_error(
                                "expert delivery: malformed speculative route record");
                        }
                    }
                    // Physical route totals include every row; persistent learning below does not.
                    for (int e = 0; e < experts; ++e) {
                        layer.total[std::size_t(e)] += call_count[std::size_t(e)];
                    }
                    return;
                }
                if (wide) {
                    // Wide Decode is explicitly bounded to M4's physical-only path. Wide
                    // Speculative is handled above and never takes this early return.
                    std::lock_guard lock(mutex);
                    tier->note_wide_decode_skipped();
                    return;
                }
                // Prompt brackets are retired by their owner before the next call. Never end a
                // different request's active bracket from this worker path.
                settle_pending = false;
                if (!options.fxs && new_pass) {
                    round(delta);
                    if (host_cache) { host_cache->on_pass_end(); }
                }
                last_narrow = std::int64_t(li);
                std::lock_guard lock(mutex);
                for (int e = 0; e < experts; ++e) {
                    const auto count = call_count[std::size_t(e)];
                    if (!count) { continue; }
                    tier->route(li, e, float(count));
                    layer.total[std::size_t(e)] += count;
                }
                return;
            }
            // Legacy policy (unrelated families until opted into Isolate).
            if (wide) { return; }
            if (!options.fxs) {
                if (settle_pending) {
                    settle_pending = false;
                    set_free();
                    apply_swaps(tier->settle(), delta);
                }
                if (new_pass) {
                    round(delta);
                    if (host_cache) { host_cache->on_pass_end(); }
                }
            }
            last_narrow = std::int64_t(li);
            std::lock_guard lock(mutex);
            for (int e = 0; e < experts; ++e) {
                const auto count = call_count[std::size_t(e)];
                if (!count) { continue; }
                tier->route(li, e, float(count));
                layer.total[std::size_t(e)] += count;
            }
        };
        if (!to_bank.empty()) {
            if (k < 0) {
                k = pick_bank(-1);
                if (!wide && bank_lent[std::size_t(k)]) {
                    const int other = 1 - k;
                    if (bank_state.size() == 2 && !bank_lent[std::size_t(other)]) {
                        k = other;
                    } else {
                        throw std::logic_error(
                            "expert delivery: narrow call cannot claim a lent bank");
                    }
                }
            }
            if (k != held) { claim_bank(k, li); }
            fill_bank(k, li, to_bank);
        }
        for (const auto e : to_bank) { point_bank(li, e, k); }
        if (k >= 0 && (held >= 0 || !to_bank.empty())) { last_bank = k; }
        call_bank = (held >= 0 || !to_bank.empty()) ? k : -1;
        call_wide         = wide;
        call_cpu_operands = cpu_operands;
        if (options.fxs) { fxs_issue_d2h(); }
        const bool timed = options.cpu.balance && !cpu.empty() && !pieces.empty();
        const auto copied_before = delta.copied_bytes;

        const auto issue = [&] {
            if (timed) { record(copies_begun, copies); }
            flush_pieces(delta, copies);
            if (timed) { record(copies_done, copies); }
        };
        step("serving, copies by kernel: reading the misses, queuing their copies, the CPU share",
             "serving, copies by the copy engine: reading the misses, issuing their copies, the "
             "CPU share");
        cold_demand = !wide && !call_prompt_transport;
        share_read_us = -1;
        if (layer.cpu && host_flag) {
            compute_cpu(li, cpu, request.width, needed, delta, issue, timed);
        } else {
            issue();
        }
        learn();
        if (options.fxs && !wide && li + 1 == layers.size()) {
            fxs_select_bg_fill(fxs_picked, delta);
        }
        cold_demand = false;
        step("serving, copies by kernel: uploading the call's tables",
             "serving, copies by the copy engine: uploading the call's tables");
        if (ranges_dirty) {
            transfer(copies, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                     cudaMemcpyHostToDevice);
            ranges_dirty = false;
        }
        upload_tables();
        step("serving, copies by kernel: launching the call's copy kernel",
             "serving, copies by the copy engine: launching the call's copies");
        if (la_copies && serve_wait_la_bank >= 0) {
            auto& gb = gpu_pref[serve_wait_la_bank];
            if (gb.event_recorded && gb.ready_ev) {
                CUDA_CHECK(cudaStreamWaitEvent(copies, gb.ready_ev, 0));
            }
            serve_wait_la_bank = -1;
        }
        launch(copies);
        record_pending_demotes();
        step("serving, copies by kernel: waiting for the call's copies",
             "serving, copies by the copy engine: waiting for the call's copies");
        finish(copies);
        if (unified_async_io) {
            finalize_serve_async_joins();
            if (!wide && !is_prefill_call && !call_prompt_transport) {
                pump_unified_async_pf(int(li), /*allow_submit=*/false, 0U);
            }
        }
        if (la_enabled) {
            release_pf_pins(serve_pf_pins);
            auto& cur_gb = gpu_pref[li & 1U];
            if (cur_gb.target_li == std::int32_t(li)) {
                wait_gpu_pref_bank(cur_gb);
                release_pf_pins(cur_gb.pf_pins);
                unpin_gpu_pref_host(cur_gb);
                cur_gb.entries.clear();
                cur_gb.target_li = -1;
                cur_gb.has_post = false;
            }
            delta.la_nvme_hits          += serve_la_nvme_hits;
            delta.la_nvme_inflight_hits += serve_la_nvme_inflight_hits;
            delta.la_nvme_issued        += pf_nvme_issued_ctr.exchange(0, std::memory_order_relaxed);
            delta.la_gpu_issued         += la_gpu_issued_ctr.exchange(0, std::memory_order_relaxed);
            // T6: fold lookahead bytes into the call's delta next to their count counterparts;
            // add(delta) accumulates via operator+ into cumulative ExpertDeliveryStats.
            delta.la_gpu_copied_bytes  += la_gpu_copied_bytes_ctr.exchange(0, std::memory_order_relaxed);
            delta.la_nvme_read_bytes   += pf_nvme_read_bytes_ctr.exchange(0, std::memory_order_relaxed);
        }
        if (host_cache && !serve_host_demotes.empty()) {
            for (const auto& dm : serve_host_demotes) {
                host_cache->stage_commit(dm.hslot, /*force_main=*/true);
            }
            serve_host_demotes.clear();
        }
        if (host_cache && !serve_host_releases.empty()) {
            for (const auto& [rli, re] : serve_host_releases) {
                host_cache->release_to_vram(rli, re);
            }
            serve_host_releases.clear();
        }
        fxs_recycle_call_rings();
        check_rans();
        if (timed) {
            float milliseconds = 0;
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, copies_begun, copies_done));
            // The CPU share's reads that joined the last copies' submission delayed them: their
            // part of it counts on the CPU's line, not the copies'.
            const double copy_us = 1e3 * double(milliseconds);
            split.copied(double(delta.copied_bytes - copied_before) / 1e6,
                         std::max(copy_us - std::max(share_read_us, 0.0), 0.5 * copy_us));
        }
        delta.service_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        delta.serve_seconds   = delta.service_seconds;
        const double layer_mb = megabytes(li);
        delta.split_copy_a_us        = split.copy_intercept_us();
        delta.split_copy_b_us_per_mb = split.copy_slope_us_per_mb();
        delta.split_cpu_a_us         = split.cpu_intercept_us();
        delta.split_cpu_b_us_per_mb  = split.cpu_slope_us_per_mb();
        delta.split_copy_1exp_us     = split.copy_us(layer_mb);
        delta.split_cpu_1exp_us      = split.cpu_us(layer_mb, 1);
        delta.eot_gap_us             = eot_gap_us;
        delta.miss_read_bytes        = delta.read_bytes;
        // Sample only homogeneous demand transfers. Exclude speculative reads,
        // resident bank hits and mixed CPU/DMA batches from the DMA estimate.
        if (!wide && cpu.empty() && delta.copied_bytes && !delta.bank_reuses &&
            (!delta.file_miss_count || !delta.ram_miss_count) && delta.misses) {
            tier->observe(delta.read_bytes ? ExpertTier::Service::File : ExpertTier::Service::Ram,
                          1e6 * delta.service_seconds / double(delta.misses));
        }
        delta.tier_cost_ratio = tier->ratio();
        call_sequence = request.sequence;
        if (options.trace && options.trace->v3()) {
            // T6: one call record and one record per routed row, all 16 ids of the row in router
            // order, stamped with this request's explicit handshake sequence. RouteTrace maps
            // the sequence to its owning trace step and returns a capture-unique call_id for
            // the route rows. A width that is not a multiple of top_k leaves the pair count
            // short, which the reader rejects.
            const unsigned k = options.top_k;
            const auto* ids  = static_cast<const int*>(host_ids->data());
            RouteTrace::Call call;
            call.call         = 0;
            call.sequence     = request.sequence;
            call.layer        = std::uint32_t(li);
            call.pairs        = request.width;
            call.routes       = delta.routes;
            call.hits         = delta.hits;
            call.ram          = delta.ram_miss_count;
            call.file         = delta.file_miss_count;
            call.la_gpu       = delta.la_gpu_hits;
            call.la_nvme      = delta.la_nvme_hits + delta.la_nvme_inflight_hits;
            call.slots        = allocation.cache_slots + allocation.lent_slots;
            call.service_ns   = std::uint64_t(delta.service_seconds * 1e9);
            call.copied_bytes = delta.copied_bytes;
            call.read_bytes   = delta.read_bytes;
            call.flags        = std::uint8_t((wide ? route_trace_v3::kCallWide : 0) |
                                             (cpu_operands ? route_trace_v3::kCallCpu : 0));
            const std::uint32_t index = options.trace->call(call);
            replay_route_call_id_ = index;
            for (unsigned i = 0; i + k <= request.width; i += k) {
                unsigned hits = 0, file = 0;
                for (unsigned j = 0; j < k; ++j) {
                    const int e = ids[i + j];
                    if (e < 0 || e >= experts) { options.trace->dropped(); break; }
                    if (needed[e] & kHit) hits |= 1u << j;
                    if (on_file(layer.source.experts[e])) file |= 1u << j;
                }
                options.trace->route(index, i / k, {ids + i, k}, hits, file, delta.tier_cost_ratio);
            }
        } else if (options.trace && (options.top_k == 10 || options.top_k == 16)) {
            const unsigned k = options.top_k;
            const auto* ids  = static_cast<const int*>(host_ids->data());
            for (unsigned i = 0; i + k <= request.width; i += k) {
                unsigned hits = 0, file = 0;
                for (unsigned j = 0; j < k; ++j) {
                    const int e = ids[i + j];
                    if (e < 0 || e >= experts) throw std::runtime_error("invalid trace id");
                    if (needed[e] & kHit) hits |= 1u << j;
                    if (on_file(layer.source.experts[e])) file |= 1u << j;
                }
                options.trace->route(std::uint32_t(li), allocation.cache_slots + allocation.lent_slots,
                                     {ids + i, k}, hits, file,
                                     std::uint64_t(delta.service_seconds * 1e9), delta.tier_cost_ratio);
            }
        }
        add(delta);
        replay_call_end(delta);
    }

    // After the call's experts are ready: a wide call joins its routes to the tier's counts (with
    // top_k; the next narrow call settles the cache by them), promotes its most routed bank experts
    // into free cache slots by device copies, up to the layer's share of the cache, so a first
    // prompt fills the cache across every layer and evicts nothing, and starts the bank of the
    // layer that followed it last time.
    void post(std::uint32_t served) {
        const auto started = std::chrono::steady_clock::now();
        poll_demotes(/*wait_all=*/false);
        replay_context("post", served, static_cast<std::uint32_t>(call_layer), served);
        replay_capacity("post_begin", served, static_cast<std::uint32_t>(call_layer), served);
        if (options.fxs) {
            // Release H2D source host slots immediately (copies stream already finished in serve())
            // and poll D2H completions non-blockingly so post() never stalls the next layer's serve().
            fxs_release_host_sources();
            fxs_commit_d2h(/*wait_all=*/false);
        }
        ExpertDeliveryStats delta;
        if (!post_pf_host_admits.empty()) {
            for (const auto& pa : post_pf_host_admits) {
                if (pa.slot >= 0 && std::size_t(pa.slot) < kPfRingSlots) {
                    const auto& ps = pf_slots[std::size_t(pa.slot)];
                    if (host_cache && ps.state.load(std::memory_order_acquire) == 2 &&
                        ps.li == std::int32_t(pa.li) && ps.exp == pa.exp &&
                        !host_cache->contains(pa.li, pa.exp) &&
                        ps.nb > 0 && ps.nb <= HostExpertCache::kMaxBlobs) {
                        std::uint32_t zpfx[HostExpertCache::kMaxBlobs]{};
                        const std::int32_t hslot = host_cache->stage_begin(
                            pa.li, pa.exp, std::span<const std::uint32_t>(zpfx, ps.nb));
                        if (hslot >= 0) {
                            bool ok = true;
                            for (std::uint32_t b = 0; b < ps.nb; ++b) {
                                if (host_cache->blob_cap(hslot, b) < ps.bytes[b]) { ok = false; break; }
                            }
                            if (ok) {
                                for (std::uint32_t b = 0; b < ps.nb; ++b) {
                                    std::memcpy(host_cache->stage_buf(hslot, b),
                                                ps.base + ps.off[b] + ps.pfx[b],
                                                std::size_t(ps.bytes[b]));
                                }
                                host_cache->stage_commit(hslot, /*force_main=*/false);
                            } else {
                                host_cache->stage_abort(hslot);
                            }
                        }
                    }
                    std::lock_guard lk(pf_mu);
                    if (pf_slots[std::size_t(pa.slot)].pin_count > 0) {
                        --pf_slots[std::size_t(pa.slot)].pin_count;
                    }
                }
            }
            post_pf_host_admits.clear();
        }
        if (!call_wide) {
            std::size_t fxs_issued = 0;
            bool bg_activity = false;
            if (options.fxs) {
                const bool at_token_end = (call_layer + 1 == layers.size());
                if (!fxs_bg_queued.empty()) {
                    (void)fxs_issue_bg_fill(served, at_token_end, delta);
                    bg_activity = true;
                }
                if (fxs_bg_inflight.empty()) {
                    fxs_issued =
                        fxs_issue_rehydrate(rounds, 2, kFxsRehydMaxInflight, any_lent(), delta);
                }
            }
            if (queued.empty() && ahead.bank < 0 && fxs_issued == 0 && !bg_activity) {
                replay_capacity("post_end", served, static_cast<std::uint32_t>(call_layer), served);
                return;
            }
            issue_rounds(delta);
            if (ahead.bank >= 0) { fill_ahead(served, delta); }
            delta.service_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            delta.post_seconds = delta.service_seconds;
            add(delta);
            replay_capacity("post_end", served, static_cast<std::uint32_t>(call_layer), served);
            return;
        }
        const std::size_t li = call_layer;
        auto& layer = layers[li];
        const bool isolate_prompt =
            tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
        // Under Isolate (adapted from PR #1453) a wide call's histogram reaches the tier only when
        // the call is a prompt chunk. call_cpu_operands selects a numerical execution path, not a
        // phase: an explicitly tagged wide decode or verification call must not become a prompt
        // observation here, and an untagged one is a prompt only inside the engine's bracket.
        if (!options.fxs && options.top_k != 0 && pool_of(li).count != 0 &&
            (!isolate_prompt || call_phase == CallPhase::Prefill)) {
            std::lock_guard lock(mutex);
            tier->prompt(li, std::span(call_count.data(), layer.source.experts.size()),
                         float(options.top_k));
            if (!isolate_prompt) { settle_pending = true; }
        }
        if (!options.fxs && pool_of(li).count != 0 && call_bank >= 0) {
            const auto& bank = bank_state[std::size_t(call_bank)];
            std::vector<std::int32_t> candidates;
            for (std::size_t e = 0; e < layer.source.experts.size(); ++e) {
                if (call_routed[e] && bank.valid[e] && layer.slot_of[e] < 0) {
                    candidates.push_back(std::int32_t(e));
                }
            }
            std::sort(candidates.begin(), candidates.end(), [&](std::int32_t a, std::int32_t b) {
                const auto ca = call_count[std::size_t(a)], cb = call_count[std::size_t(b)];
                return ca != cb ? ca > cb : a < b;
            });
            auto& pool                = pool_of(li);
            const auto share          = std::max<std::size_t>(1, pool.count / pool.layers);
            const std::size_t reserve = demote_reserve_for(pool);
            for (const auto e : candidates) {
                if (pool.free.size() <= reserve || layer.cached >= share) { break; }
                const auto s = pool.free.back();
                pool.free.pop_back();
                occupy(s, li, e, true);
                promote(s, li, e, call_bank, delta);
                deferred.push_back({li, e, s});
            }
        }
        // A wide call with the CPU's operands does not bring in the next layer's bank: the next
        // call's misses are then split between the CPU and the bus by the measured times (a
        // decode round of many requests), where the whole layer would cross the bus.
        // Its copies have a stream of their own, so the calls that follow do not wait for them.
        if (bank_state.size() == 2 && layer.successor >= 0 && !call_cpu_operands) {
            const auto next = std::size_t(layer.successor);
            const bool held = std::any_of(bank_state.begin(), bank_state.end(),
                                          [&](const Bank& b) { return b.layer == std::int64_t(next); });
            std::vector<std::int32_t> experts;
            for (std::size_t e = 0; e < layers[next].source.experts.size() && !held; ++e) {
                if (layers[next].slot_of[e] < 0) { experts.push_back(std::int32_t(e)); }
            }
            // Never the bank this call's consumers are reading, nor a lent one: the next call may
            // be narrow and read its slots.
            const int k = pick_bank(call_bank);
            if (!experts.empty() && !bank_lent[std::size_t(k)]) {
                leave_ahead(delta);
                claim_bank(k, next);
                std::stable_sort(experts.begin(), experts.end(), [&](std::int32_t a, std::int32_t b) {
                    return tier->order_count(next, a) > tier->order_count(next, b);
                });
                ahead.bank    = k;
                ahead.layer   = next;
                ahead.next    = 0;
                ahead.issued  = 0;
                ahead.experts = std::move(experts);
                ++delta.prefetched_layers;
            }
        }
        flush_pieces(delta, copies); // tables are unchanged: promoted entries are patched at the next request
        fill_ahead(served, delta);
        delta.service_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        delta.post_seconds = delta.service_seconds;
        add(delta);
        replay_capacity("post_end", served, static_cast<std::uint32_t>(call_layer), served);
    }

    // Fills the next layer's bank a batch at a time, after the first one only until a request follows
    // `served`: a call that finds the bank unfinished waits for two batches at most and brings in
    // only what it routes.
    void fill_ahead(std::uint32_t served, ExpertDeliveryStats& delta) {
        if (ahead.bank < 0 || ahead.next == ahead.experts.size()) {
            ++delta.ahead_empty;
            return;
        }
        XportClassGuard bg(*this, transport::TrafficClass::Background);
        for (bool first = true; ahead.next < ahead.experts.size();) {
            const auto pending = handshake->pending(served);
            const bool asked = stopping.load(std::memory_order_acquire) || pending.has_value();
            const auto landed = ahead.landed[ahead.batch];
            const auto status = cudaEventQuery(landed);
            if (asked && (!first || status == cudaErrorNotReady)) {
                ++delta.ahead_asked;
                if (pending && pending->tag == call_layer) { ++delta.ahead_same_layer; }
                return;
            }
            if (status == cudaErrorNotReady) {
                std::this_thread::yield();
                continue;
            }
            CUDA_CHECK(status);
            if (ahead_queue) { ahead_queue->restart_if_idle(); }
            const auto begin = ahead.experts.begin() + ahead.next;
            ahead.next = batch_end(ahead.next);
            std::vector<std::int32_t> batch(begin, ahead.experts.begin() + ahead.next);
            std::sort(batch.begin(), batch.end()); // neighbours copy as one piece
            fill_bank(ahead.bank, ahead.layer, batch);
            flush_pieces(delta, ahead_copies);
            record(landed, ahead_copies);
            ahead.batch = (ahead.batch + 1) % kAheadRing;
            ++ahead.issued;
            first       = false;
        }
        ++delta.ahead_completed;
    }

    std::size_t batch_end(std::size_t at) const {
        const auto& source = layers[ahead.layer].source.experts;
        for (std::uint64_t bytes = 0; at < ahead.experts.size() && bytes < kAheadBytes;) {
            for (const auto& blob : source[std::size_t(ahead.experts[at++])]) { bytes += blob.bytes; }
        }
        return at;
    }

    // Ends that filling: what follows on `copies` may read and write the bank.
    void leave_ahead(ExpertDeliveryStats& delta) {
        if (ahead.bank < 0) { return; }
        // Query newest first: a completed batch implies all earlier ones landed.
        auto landed      = ahead.issued;
        const int newest = (ahead.batch + kAheadRing - 1) % kAheadRing;
        for (int i = 0; i < kAheadRing && landed; ++i) {
            const auto status = cudaEventQuery(ahead.landed[(newest + kAheadRing - i) % kAheadRing]);
            if (status != cudaErrorNotReady) {
                CUDA_CHECK(status);
                break;
            }
            --landed;
        }
        delta.ahead_landed += landed;
        delta.ahead_issued += ahead.issued;
        delta.ahead_needed += ahead.issued;
        for (auto at = ahead.next; at < ahead.experts.size(); at = batch_end(at)) {
            ++delta.ahead_needed;
        }
        ahead.bank = -1;
        CUDA_CHECK(cudaStreamWaitEvent(copies, ahead.landed[newest], 0));
    }

    void add(const ExpertDeliveryStats& d) {
        std::lock_guard lock(mutex);
        counters = counters + d;
    }

    void discard_transfers() {
        cold_demand = false;
        for (auto* stage : {&rans_call, &rans_round, &rans_ahead}) {
            stage->pending.clear();
            stage->pending_file.clear();
            stage->max_segments_file = 0;
            stage->copies.clear();
            stage->tier_copies.clear();
            for (const auto key : stage->tier_keys) {
                if (const auto it = tier_directory.find(key); it != tier_directory.end()) {
                    tier_forget(it);
                }
            }
            stage->tier_keys.clear();
            stage->cursor = 0;
            stage->max_segments = 0;
        }
        batch_reads.clear();
        batch_xport.clear();
        batch_direct_bufs.clear();
        batch_direct_caps.clear();
        batch_host_slots.clear();
        direct_reads.clear();
        batch_copies.clear();
        pieces.clear();
        zeroes.clear();
        staging_cursor = 0;
        xport_pending_projections.clear();
        xport_key_zeroes.clear();
        xport_tail_zeroes.clear();
        for (const auto& join : xport_pending_joins) {
            xport_acct.record_prefetch_join_failed(join.bytes);
        }
        xport_pending_joins.clear();
        if (xport_enabled) {
            (void)xport_tracker.cancel_request();
            // A discarded call must not leave live ranges behind: retire them explicitly so a
            // late callback is rejected instead of silently dropped.
            (void)xport_tracker.abandon_request();
            xport_acct.discard_unfinished();
        }
        if (copy_kernel) {
            // The failed call's copies not launched yet are dropped; launched ones may still read
            // their lists.
            call_queue->discard();
            round_queue->discard();
            ahead_queue->discard();
        }
    }

    void fail(const CudaHostHandshake::Request* request) {
        {
            std::lock_guard lock(mutex);
            if (!failure) { failure = std::current_exception(); }
        }
        // T6 trace region: a failed delivery can leave a published sequence without its call
        // records; poison the trace footer to Aborted (non-Complete) so it is never read whole.
        if (options.trace && options.trace->v3()) { options.trace->abort(); }
        if (!post_pf_host_admits.empty()) {
            std::lock_guard lk(pf_mu);
            for (const auto& pa : post_pf_host_admits) {
                if (pa.slot >= 0 && std::size_t(pa.slot) < kPfRingSlots &&
                    pf_slots[std::size_t(pa.slot)].pin_count > 0) {
                    --pf_slots[std::size_t(pa.slot)].pin_count;
                }
            }
            post_pf_host_admits.clear();
        }
        if (unified_async_io) { finalize_serve_async_joins(); }
        discard_transfers();
#ifdef NINFER_HY41_T2_READY_FIRST
        // Release phase waits as well as the original final wait.  The abort
        // word is sequence-tagged and is distinct from prepared/completed.
        handshake->abort(request ? request->sequence : handshake->requested_sequence());
#endif
        if (request) {
            // Captured decode can finish safely; the caller checks before publishing output.
            if (copy_kernel) {
                try {
                    call_queue->queue(missing_ids.p, unrouted->data(),
                                      std::size_t(request->width) * 4);
                    call_queue->queue(missing_experts, nullptr, 4);
                    if (cpu_flag.bytes) { call_queue->queue(cpu_flag.p, nullptr, 4); }
                    call_queue->launch();
                } catch (...) {}
            } else {
                cudaMemsetAsync(missing_ids.p, 0xff, std::size_t(request->width) * 4, copies);
                cudaMemsetAsync(missing_experts, 0, 4, copies);
                if (cpu_flag.bytes) { cudaMemsetAsync(cpu_flag.p, 0, 4, copies); }
            }
            if (cpu_flag.bytes) { *static_cast<std::int32_t*>(host_flag->data()) = 0; }
        }
        ahead.bank = -1;
        fxs_d2h_copies.clear();
        fxs_bg_candidates.clear();
        fxs_cancel_bg_queued(nullptr);
        eot_waiting_next = false;
        rounds_submitted = false;
        ninfer::wait_for_stream(copies);
        for (const auto r : fxs_call_rings) { fxs_recycle_ring(r); }
        fxs_call_rings.clear();
        ninfer::wait_for_stream(ahead_copies);
        if (la_copies) { ninfer::wait_for_stream(la_copies); }
        serve_wait_la_bank = -1;
        if (rounds) { ninfer::wait_for_stream(rounds); }
        if (fxs_d2h) { ninfer::wait_for_stream(fxs_d2h); }
        // A demotion D2H on demote_stream can still be reading a host staging slot or a slot
        // about to be reused; drain it before any staging reference is released.
        flush_deferred_demotes();
        if (demote_stream) { ninfer::wait_for_stream(demote_stream); }
        // Nothing can still be reading host staging slots after the copy streams drained;
        // release every pending/prefetch/host-demote reference now.
        abort_host_stages();
        if (host_cache) {
            for (const auto& dm : serve_host_demotes) {
                if (dm.hslot >= 0) { host_cache->stage_abort(dm.hslot); }
            }
        }
        serve_host_demotes.clear();
        serve_host_releases.clear();
        serve_pf_waits.clear();
        serve_d2d_copies.clear();
        release_pf_pins(serve_pf_pins);
        if (copy_kernel) {
            call_queue->restart();
            round_queue->restart();
            ahead_queue->restart();
        }
    }

    // T6: harvests stamps for sequences [next_harvest_seq .. safe_inclusive_last] under
    // harvest_mu. Caller guarantees every sequence <= safe_inclusive_last has completed its
    // device wait_phase on the compute stream (stream-ordered successors for run(), or after
    // wait_for_stream / cudaStreamQuery idle). Pure mapped host reads otherwise: no GPU sync
    // per layer, and eager calls whose slot holds an older/zero tag are never counted lost.
    void harvest_device_waits(std::uint32_t safe_inclusive_last) {
        std::lock_guard lock(harvest_mu);
        while (static_cast<std::int32_t>(safe_inclusive_last - next_harvest_seq) >= 0) {
            const std::uint32_t s = next_harvest_seq;
            std::uint32_t slot_seq = 0;
            const auto st = handshake->wait_stamp(s, &slot_seq);
            if (st) {
                bank_wait_graph_ns.fetch_add(st->exit - st->enter, std::memory_order_relaxed);
                bank_wait_graph_samples.fetch_add(1, std::memory_order_relaxed);
                // Also expose the device wait in V3 RouteTrace as a Domain::GpuGlobal Wait
                // record joined by explicit sequence (raw domain kept separate in reader).
                if (options.trace && options.trace->v3()) {
                    options.trace->wait(route_trace_v3::Domain::GpuGlobal, s, st->tag,
                                        st->enter, st->exit, 0);
                }
            } else if (handshake::t6_stamp_slot_overwritten(slot_seq, s)) {
                // Slot holds a NEWER sequence: a device stamp for s was overwritten before
                // harvest. Eager sequences have older/zero slot tags and never reach here.
                bank_wait_graph_lost.fetch_add(1, std::memory_order_relaxed);
            }
            next_harvest_seq = s + 1;
        }
    }

    void run() {
        DeviceBinding bind(rank.device);
#if defined(__linux__)
        if (pin_threads) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpu_service, &set);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
        }
#endif
        std::uint32_t served = 0;
        auto active_until = std::chrono::steady_clock::now();
        while (!stopping.load(std::memory_order_acquire)) {
            const auto request = handshake->pending(served);
            const auto now     = std::chrono::steady_clock::now();
            if (spinning && now >= cpu_until) {
                pool->spin(false);
                spinning = false;
            }
            if (unified_async_io) {
                const std::uint64_t dreq = async_drain_req.load(std::memory_order_acquire);
                if (dreq != async_drain_ack.load(std::memory_order_relaxed)) {
                    drain_unified_async();
                    async_drain_ack.store(dreq, std::memory_order_release);
                }
            }
            if (!request) {
                if (unified_async_io && !call_wide) {
                    const bool kicked = kick_la_pending.exchange(false, std::memory_order_acq_rel);
                    if (kicked) {
                        pump_unified_async_pf(serve_cur_li.load(std::memory_order_relaxed),
                                              /*allow_submit=*/true,
                                              std::size_t(async_pf_max_inflight));
                        active_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                    } else if (now < active_until) {
                        pump_unified_async_pf(serve_cur_li.load(std::memory_order_relaxed),
                                              /*allow_submit=*/true, 2U);
                    } else if (cold_queue && cold_queue->async_inflight() > 0) {
                        pump_unified_async_pf(serve_cur_li.load(std::memory_order_relaxed),
                                              /*allow_submit=*/false, 0U);
                    }
                }
                if (la_enabled) { poll_gpu_lookahead(); }
                if (now < active_until) {
                    for (int spin = 0; spin < 64 && !handshake->pending(served).has_value();
                         ++spin) {
                        if (unified_async_io &&
                            async_drain_req.load(std::memory_order_acquire) !=
                                async_drain_ack.load(std::memory_order_relaxed)) {
                            break;
                        }
                        if ((spin & 7) == 0) {
                            if (unified_async_io && !call_wide) {
                                const bool kicked =
                                    kick_la_pending.exchange(false, std::memory_order_acq_rel);
                                pump_unified_async_pf(
                                    serve_cur_li.load(std::memory_order_relaxed),
                                    /*allow_submit=*/true,
                                    kicked ? std::size_t(async_pf_max_inflight) : 2U);
                            }
                            if (la_enabled) { poll_gpu_lookahead(); }
                        }
                        spin_hint();
                    }
                    if (!handshake->pending(served).has_value()) { std::this_thread::yield(); }
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
                continue;
            }
            // T6: sequence request->sequence was published on the compute stream AFTER every
            // earlier layer's wait_phase completed on device -> earlier stamps are complete.
            if (request->sequence > 0) { harvest_device_waits(request->sequence - 1); }
            if (pool && !spinning && now < cpu_until) {
                pool->spin(true);
                spinning = true;
            }
            bool served_ok = false;
            handshake->phase(copy_kernel ? "serving the request, copies by kernel"
                                         : "serving the request, copies by the copy engine");
#ifdef NINFER_HY41_T2_READY_FIRST
            t2_active_serve_seq.store(request->sequence, std::memory_order_release);
#endif
            try { check(); serve(*request); served_ok = true; }
            catch (...) { fail(&*request); }
#ifdef NINFER_HY41_T2_READY_FIRST
            // Reset BEFORE `prepared` and post() so lookahead/post flush work is tagged 0.
            t2_active_serve_seq.store(0, std::memory_order_release);
#endif
            handshake->prepared(request->sequence);
            if (served_ok && !call_wide && call_layer + 1 == layers.size()) {
                eot_prepared_at  = std::chrono::steady_clock::now();
                eot_waiting_next = true;
            }
            served = request->sequence;
            if (served_ok) {
                handshake->phase("post work: the next layer's bank, promotions, cache rounds");
                try {
                    if (la_enabled && !call_wide) { poll_gpu_lookahead(); }
                    post(served);
                    if (la_enabled && !call_wide) { poll_gpu_lookahead(); }
                } catch (...) { fail(nullptr); }
            }
            handshake->phase("waiting for a request");
            finished.store(served, std::memory_order_release);
            active_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        }
        if (unified_async_io) {
            drain_unified_async();
            async_drain_ack.store(async_drain_req.load(std::memory_order_acquire),
                                  std::memory_order_release);
        }
    }

    // After the compute stream is idle: the worker has finished every published request,
    // post work included, and its copies are done.
    void quiesce() {
        DeviceBinding bind(rank.device);
        CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        while (const auto request = handshake->pending(finished.load(std::memory_order_acquire))) {
            (void)request;
            std::this_thread::yield();
        }
        if (unified_async_io) { request_drain_unified_async(); }
        // T6: stream is idle and worker finished every published request -> harvest the tail
        // (last outstanding device wait included) so a run's final interval loses no samples.
        harvest_device_waits(finished.load(std::memory_order_acquire));
        for (auto stream : {copies, rounds, ahead_copies, la_copies, fxs_d2h}) {
            if (stream) { CUDA_CHECK(ninfer::wait_for_stream(stream)); }
        }
        if (options.fxs) {
            fxs_commit_swaps();
            ExpertDeliveryStats rdelta;
            bool need_upload = false;
            if (!fxs_bg_queued.empty()) { fxs_cancel_bg_queued(&rdelta); }
            if (!fxs_rehyd_inflight.empty()) {
                if (fxs_land_rehydrated(/*wait_all=*/true, std::nullopt, rdelta) > 0) {
                    need_upload = true;
                }
            }
            if (!fxs_bg_inflight.empty()) {
                if (fxs_land_bg(/*wait_all=*/true, std::nullopt, rdelta) > 0) {
                    need_upload = true;
                }
            }
            if (need_upload) {
                if (ranges_dirty) {
                    transfer(copies, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                             cudaMemcpyHostToDevice);
                    ranges_dirty = false;
                }
                upload_tables();
                finish(copies);
            }
            add(rdelta);
            rounds_submitted = false;
        }
        check_rans();
    }

    // An elastic cache, quiesced and locked: gives back at least `bytes` of whole granules, or
    // every slot, taking slots from the pools whose layers hold the most each (trim_pools). Each
    // pool keeps the most routed experts it holds (the tier's decayed counts, then the routes since
    // prime()), moved into its remaining slots when they sat past them; the others leave, and so
    // do a round's candidates whose copies were not issued yet.
    std::uint64_t shrink(std::uint64_t bytes) {
        const std::uint64_t before = cache.growable.mapped_bytes();
        replay_context("shrink", 0, 0, bytes);
        replay_capacity("shrink_begin", 0, 0, bytes);
        if (cache_slots() == 0 || bytes == 0) { return 0; }
        const std::uint64_t g    = cache.growable.granule();
        const std::uint64_t drop = (std::min(bytes, before) + g - 1) / g * g;
        std::vector<std::uint32_t> counts;
        for (const auto& pool : pools) { counts.push_back(pool.count); }
        const auto keep = trim_pools(before - std::min(before, drop), counts);
        ExpertDeliveryStats delta;
        if (options.fxs) {
            fxs_cancel_rehydrate(delta);
            fxs_cancel_bg(delta);
            eot_waiting_next = false;
        }
        record_pending_demotes();
        poll_demotes(/*wait_all=*/true);
        land();
        for (const auto& d : queued) {
            if (host_cache && d.demote_hslot >= 0) { host_cache->stage_abort(d.demote_hslot); }
            if (slots[std::size_t(d.slot)].layer >= 0) { evict(d.slot, delta); }
        }
        queued.clear();
        const auto rank_of = [&](std::int32_t s) {
            const auto& slot = slots[std::size_t(s)];
            const auto li = std::size_t(slot.layer);
            // A primed lock has no host duplicate. Keep it ahead of the pageable tier
            // when a growing context takes back the extra slots. Under FXS, keep Protected
            // SLRU experts ahead of Probationary ones.
            const bool keep_first =
                options.fxs
                    ? (fxs_nodes[std::size_t(s)].seg == 2)
                    : (options.lock_primed &&
                       tier->state(li, slot.expert) == ExpertTier::State::Pending);
            return std::tuple{keep_first, tier->priority(li, slot.expert),
                              layers[li].total[std::size_t(slot.expert)]};
        };
        for (std::size_t p = 0; p < pools.size(); ++p) {
            auto& pool     = pools[p];
            const auto end = pool.first + std::int32_t(keep[p]);
            std::vector<std::int32_t> held;
            for (std::int32_t s = pool.first; s < pool.first + std::int32_t(pool.count); ++s) {
                if (slots[std::size_t(s)].layer >= 0) { held.push_back(s); }
            }
            std::stable_sort(held.begin(), held.end(), [&](std::int32_t a, std::int32_t b) {
                return rank_of(a) > rank_of(b);
            });
            for (std::size_t i = keep[p]; i < held.size(); ++i) {
                const auto s = held[i];
                if (options.fxs) {
                    const std::uint8_t prev_seg = fxs_nodes[std::size_t(s)].seg;
                    slru_remove(s);
                    auto& ps      = slots[std::size_t(s)];
                    const auto vl = std::size_t(ps.layer);
                    const auto ve = ps.expert;
                    if (!prompting && !fxs_free_lent.empty()) {
                        // Rescue evicted persistent slot into a free lent VRAM slot (D2D) during
                        // narrow decode KV growth (during prompt_phase, wide Layer 0 reclaims lent
                        // banks immediately, so host swap rescue below preserves hot slots better).
                        const auto l = fxs_free_lent.back();
                        fxs_free_lent.pop_back();
                        transfer(copies, lent_base(l), slot_base(s), pool.slot_bytes,
                                 cudaMemcpyDeviceToDevice);
                        auto& ls        = lent_slots[std::size_t(l)];
                        ls.blob_offset  = ps.blob_offset;
                        ls.pal_bytes    = ps.pal_bytes;
                        ls.stored_bytes = ps.stored_bytes;
                        ls.written      = ps.written;
                        ls.from_bg_fill = ps.from_bg_fill;
                        ls.bg_hit_seen  = ps.bg_hit_seen;
                        ++ls.generation;
                        ps.from_bg_fill = false;
                        ps.bg_hit_seen  = false;
                        ++ps.generation;
                        layers[vl].slot_of[std::size_t(ve)] = -1;
                        --layers[vl].cached;
                        ps.layer = ps.expert = -1;
                        ps.pending = false;
                        point_lent(vl, ve, l);
                        slru_push_seg(fxs_uid(true, l), prev_seg ? prev_seg : 1);
                        continue;
                    }
                    if (!fxs_expert_in_host(vl, ve)) {
                        const std::size_t vnb = ps.stored_bytes.size();
                        std::int32_t h_dst[2]{-1, -1};
                        if (fxs_take_host_slots(vnb, ps.stored_bytes, h_dst, 16)) {
                            FxsPendingD2H pend;
                            pend.vram_is_lent = false;
                            pend.vram_idx     = -1; // slot is being unmapped, do not push back
                            pend.layer        = vl;
                            pend.expert       = ve;
                            pend.blob_count   = std::uint32_t(vnb);
                            for (std::size_t b = 0; b < vnb && b < 2; ++b) {
                                const auto& hs = fxs_host->slots[std::size_t(h_dst[b])];
                                fxs_d2h_copies.push_back(
                                    {hs.host, slot_base(s) + ps.blob_offset[b],
                                     std::size_t(ps.stored_bytes[b])});
                                delta.fxs_d2h_bytes += ps.stored_bytes[b];
                                pend.host_slot[b] = h_dst[b];
                                pend.len[b]       = ps.stored_bytes[b];
                                pend.pal[b]       = ps.pal_bytes[b];
                            }
                            fxs_d2h_pending.push_back(pend);
                            ++delta.fxs_swaps;
                        } else {
                            fxs_evicted_ssd.emplace_back(vl, ve);
                        }
                    }
                }
                if (!options.fxs && demote_stream && host_cache && host_exclusive && host_demote) {
                    const auto& ps = slots[std::size_t(s)];
                    if (ps.layer >= 0 && ps.expert >= 0) {
                        const auto vl = std::size_t(ps.layer);
                        const auto ve = ps.expert;
                        const auto& vblobs = layers[vl].source.experts[std::size_t(ve)];
                        if (on_file(vblobs) && !host_cache->contains(vl, ve) &&
                            vblobs.size() <= HostExpertCache::kMaxBlobs) {
                            std::uint32_t zpfx[HostExpertCache::kMaxBlobs]{};
                            const std::int32_t hslot = host_cache->stage_begin(
                                vl, ve, std::span<const std::uint32_t>(zpfx, vblobs.size()),
                                /*bypass_gate=*/true);
                            if (hslot >= 0) {
                                bool ok = true;
                                for (std::size_t b = 0; b < vblobs.size(); ++b) {
                                    if (host_cache->blob_cap(hslot, b) < vblobs[b].bytes) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if (ok) {
                                    // Register the pending entry before the copies are queued: a
                                    // throw partway through submission must not leave a staged
                                    // host slot with an in-flight D2H and no owner.
                                    try {
                                        pending_demotes.push_back({-1, 0, hslot, nullptr});
                                    } catch (...) {
                                        host_cache->stage_abort(hslot);
                                        throw;
                                    }
                                    XportClassGuard bg(*this,
                                                       transport::TrafficClass::Background);
                                    for (std::size_t b = 0; b < vblobs.size(); ++b) {
                                        transfer(demote_stream, host_cache->stage_buf(hslot, b),
                                                 slot_blob(s, b),
                                                 std::size_t(vblobs[b].bytes),
                                                 cudaMemcpyDeviceToHost);
                                    }
                                } else {
                                    host_cache->stage_abort(hslot);
                                }
                            }
                        }
                    }
                }
                evict(s, delta);
            }
            if (!options.fxs && !pending_demotes.empty()) { poll_demotes(/*wait_all=*/true); }
            if (options.fxs && !fxs_d2h_pending.empty()) { fxs_commit_d2h_only(); }
            held.resize(std::min<std::size_t>(held.size(), keep[p]));
            std::vector<std::int32_t> inside;
            for (std::int32_t s = end - 1; s >= pool.first; --s) {
                if (slots[std::size_t(s)].layer < 0) { inside.push_back(s); }
            }
            for (const auto from : held) {
                if (from < end) { continue; }
                const auto to = inside.back();
                inside.pop_back();
                transfer(copies, slot_base(to), slot_base(from), pool.slot_bytes,
                         cudaMemcpyDeviceToDevice);
                auto& source   = slots[std::size_t(from)];
                auto& target   = slots[std::size_t(to)];
                target.layer   = source.layer;
                target.expert  = source.expert;
                target.pending = false;
                target.written = source.written;
                target.blob_offset  = source.blob_offset;
                target.pal_bytes    = source.pal_bytes;
                target.stored_bytes = source.stored_bytes;
                target.from_bg_fill = source.from_bg_fill;
                target.bg_hit_seen  = source.bg_hit_seen;
                ++target.generation;
                source.from_bg_fill = false;
                source.bg_hit_seen  = false;
                ++source.generation;
                layers[std::size_t(source.layer)].slot_of[std::size_t(source.expert)] = to;
                point_slot(std::size_t(source.layer), source.expert, to);
                if (options.fxs) {
                    const std::uint8_t seg = fxs_nodes[std::size_t(from)].seg;
                    slru_remove(from);
                    slru_push_seg(to, seg ? seg : 1);
                }
                replay_vram("compact_target", std::size_t(source.layer), source.expert, to, false);
                replay_vram("compact_source", std::size_t(source.layer), source.expert, from, false);
                source.layer = source.expert = -1;
            }
            pool.free  = std::move(inside);
            pool.count = keep[p];
        }
        upload_tables();
        finish(copies);
        cache.bytes = 0;
        for (const auto& pool : pools) {
            const std::uint64_t end = std::uint64_t(pool.count) * pool.slot_bytes;
            cache.growable.unmap(pool.base + end, pool.span - end);
            cache.bytes += backing(pool, pool.count);
        }
        set_free();
        allocation.cache_bytes = cache.backing_bytes();
        allocation.cache_slots = cache_slots();
        counters = counters + delta;
        const std::uint64_t freed = before - cache.growable.mapped_bytes();
        if (replay_) {
            replay_->event(replay_capture::kShrink, 0, 0, bytes,
                           {replay_capture::Field::U("before", before),
                            replay_capture::Field::U("after", cache.growable.mapped_bytes()),
                            replay_capture::Field::U("freed", freed),
                            replay_capture::Field::U("requested", bytes)});
        }
        replay_capacity("shrink_end", 0, 0, bytes);
        return freed;
    }

    // An elastic cache, quiesced and locked: empty slots in the free device memory beyond
    // keep_free_bytes, up to every expert (or an explicit cache size), as much of it as the device
    // supplies, to the pools whose layers hold the fewest each (fill_pools).
    std::uint64_t grow() {
        const std::uint64_t before = cache.growable.mapped_bytes();
        replay_context("grow", 0, 0, 0);
        replay_capacity("grow_begin", 0, 0, 0);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t g    = cache.growable.granule();
        std::uint64_t room = free > options.keep_free_bytes
                                       ? (free - options.keep_free_bytes) / g * g : 0;
        // The compressed tier's unmapped share stays reserved, exactly as at startup:
        // growing the raw cache into it would squeeze the tier out at the first release
        // and change the slot count the startup sizing promised.
        if (rans_tier.growable) {
            const std::uint64_t unmapped =
                tier_arena.capacity() - rans_tier.growable.mapped_bytes();
            room = room > unmapped ? room - unmapped : 0;
        }
        std::uint64_t budget     = before + room;
        if (options.cache_bytes) { budget = std::min(budget, *options.cache_bytes); }
        std::vector<std::uint32_t> counts;
        for (const auto& pool : pools) { counts.push_back(pool.count); }
        const auto target = fill_pools(budget, counts);
        for (std::size_t p = 0; p < pools.size(); ++p) {
            auto& pool     = pools[p];
            const auto old = pool.count;
            auto want      = target[p];
            // The slots that fit in the granules mapped now and in `room` more.
            while (want > old &&
                   !cache.growable.map(pool.base + std::uint64_t(old) * pool.slot_bytes,
                                       std::uint64_t(want - old) * pool.slot_bytes)) {
                want = old + (want - old) / 2;
            }
            if (want <= old) { continue; }
            zero(copies, slot_base(pool.first + std::int32_t(old)),
                 std::uint64_t(want - old) * pool.slot_bytes);
            for (auto s = pool.first + std::int32_t(old); s < pool.first + std::int32_t(want);
                 ++s) {
                auto& sl = slots[std::size_t(s)];
                std::fill(sl.written.begin(), sl.written.end(), 0);
                sl.blob_offset = pool.offset;
                std::fill(sl.pal_bytes.begin(), sl.pal_bytes.end(), 0);
                std::fill(sl.stored_bytes.begin(), sl.stored_bytes.end(), 0);
                pool.free.push_back(s);
            }
            std::sort(pool.free.begin(), pool.free.end(), std::greater<>());
            pool.count = want;
        }
        finish(copies);
        cache.bytes = 0;
        for (const auto& pool : pools) { cache.bytes += backing(pool, pool.count); }
        set_free();
        allocation.cache_bytes = cache.backing_bytes();
        allocation.cache_slots = cache_slots();
        // The most slot memory the cache held beside both banks: banks[1] is unmapped whenever
        // grow() runs, so this is the size a sweep would find the cache at rest.
        beside_banks = std::max(beside_banks, cache.growable.mapped_bytes());
        const std::uint64_t grew = cache.growable.mapped_bytes() - before;
        if (replay_) {
            replay_->event(replay_capture::kGrow, 0, 0, 0,
                           {replay_capture::Field::U("before", before),
                            replay_capture::Field::U("after", cache.growable.mapped_bytes()),
                            replay_capture::Field::U("grew", grew)});
        }
        replay_capacity("grow_end", 0, 0, 0);
        return grew;
    }
};

ExpertDelivery::ExpertDelivery(const RankContext& rank, std::vector<std::filesystem::path> files,
                               std::vector<ExpertDeliveryLayer> layers, ExpertDeliveryOptions options)
    : impl_(std::make_unique<Impl>(rank, std::move(files), std::move(layers), options)) {}
ExpertDelivery::~ExpertDelivery() = default;

ExpertDelivery::Call ExpertDelivery::begin(std::size_t index, const std::int32_t* ids,
                                           std::uint32_t pairs, cudaStream_t stream,
                                           std::span<const Input> inputs, Phase phase) {
    auto& p = *impl_;
    p.check();
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    const auto& layer = p.layers.at(index);
    if (!ids || !pairs || pairs > p.options.pair_capacity || stream != p.rank.stream) {
        throw std::invalid_argument("expert delivery: invalid call or compute stream");
    }
    const auto low = reinterpret_cast<std::uintptr_t>(p.cache.p);
    const int experts = int(layer.source.experts.size());
    Call call{static_cast<const std::int32_t*>(p.cached_ids.p),
              static_cast<const std::int32_t*>(p.missing_ids.p), p.cached_experts,
              p.missing_experts};
    const bool cpu = p.host_flag && layer.cpu && !inputs.empty();
    // A speculative call under Isolate must reach its per-pair ids on the host whatever else the
    // call carries. Legacy does not use the journal and keeps M4's scoring path.
    const bool journal = phase == Phase::Speculative && p.tier &&
                         p.tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
    const bool want_ids = cpu || p.options.trace || journal;
    if (want_ids && (!p.host_ids || !p.host_ids_mapped ||
                     p.host_ids->size() < std::size_t(pairs) * sizeof(std::int32_t))) {
        throw std::logic_error("expert delivery: mapped route IDs are unavailable");
    }
    HostCopies copies;
    if (cpu) {
        // The CPU's operands: the pairs' experts and the family's inputs.
        if (inputs.size() > std::size_t(kCpuInputs)) {
            throw std::invalid_argument("expert delivery: more than three CPU inputs");
        }
        copies.source[0] = reinterpret_cast<const std::byte*>(ids);
        copies.target[0] = static_cast<std::byte*>(p.host_ids_mapped);
        copies.bytes[0]  = pairs * 4;
        std::size_t at = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            if (input.bytes > p.options.cpu.input_bytes - std::min(at, p.options.cpu.input_bytes)) {
                throw std::invalid_argument("expert delivery: CPU inputs exceed their buffer");
            }
            copies.source[1 + i] = static_cast<const std::byte*>(input.data);
            copies.target[1 + i] = static_cast<std::byte*>(p.host_inputs_mapped) + at;
            copies.bytes[1 + i]  = std::uint32_t(input.bytes);
            at += input.bytes;
        }
        call.products = p.products.p;
        call.cpu = static_cast<const std::int32_t*>(p.cpu_flag.p);
    }
    if (!cpu && want_ids) {
        copies.source[0] = reinterpret_cast<const std::byte*>(ids);
        copies.target[0] = static_cast<std::byte*>(p.host_ids_mapped);
        copies.bytes[0] = pairs * 4;
    }
    split_routes<<<1, pairs <= 256 ? 256 : 1024, std::size_t(experts) * 4, stream>>>(
        ids, pairs, experts, p.wide_min_pairs,
        static_cast<const void* const*>(layer.tables.p), low,
        low + p.cache_span, static_cast<const std::uintptr_t*>(p.lent_ranges.p),
        static_cast<std::int32_t*>(p.cached_ids.p), static_cast<std::int32_t*>(p.missing_ids.p),
        p.cached_experts, p.missing_experts, static_cast<std::uint32_t*>(p.needed_mapped), copies,
        p.handshake->device(), std::uint32_t(index),
        (cpu ? kCpuCall : 0u) |
            (phase == Phase::Prefill ? kPhasePrefill
             : phase == Phase::Decode ? kPhaseDecode
             : phase == Phase::Speculative ? kPhaseSpeculative
                                           : 0u));
    CUDA_CHECK(cudaGetLastError());
    return call;
}
#ifdef NINFER_HY41_T2_READY_FIRST
static_assert(kCountMask == 0x3fffffffu && kHit == 0x40000000u && kMiss == 0x80000000u,
              "ready-first protocol mirrors split_routes residency bit positions");
// T4's producer binding calls this with the request sequence it actually
// completed.  A late completion from an earlier request cannot publish into a
// reused mailbox sequence.
bool ExpertDelivery::publish_ready_phase(std::uint32_t sequence, std::uint32_t phase) noexcept {
    auto& p = *impl_;
    if (!p.handshake || sequence == 0 || sequence != p.handshake->requested_sequence()) {
        return false;
    }
    p.handshake->prepared_phase(sequence, phase);
    return true;
}

std::uint64_t ExpertDelivery::await_ready_phase(cudaStream_t stream, std::uint32_t phase) {
    const auto ns = impl_->handshake->wait_prepared_phase(stream, phase);
    if (ns) { impl_->bank_wait_ns.fetch_add(ns, std::memory_order_relaxed); }
    impl_->check();
    return ns;
}

bool ExpertDelivery::abort_ready_phase(std::uint32_t sequence) noexcept {
    auto& p = *impl_;
    if (!p.handshake || sequence == 0 || sequence != p.handshake->requested_sequence()) {
        return false;
    }
    p.handshake->abort(sequence);
    return true;
}

void ExpertDelivery::wait_ready_phase_status(cudaStream_t stream, std::uint32_t phase,
                                             std::uint32_t* device_status) {
    impl_->handshake->wait_phase_status(stream, phase, device_status);
}

// Host-only observation of the mapped handshake words (acquire loads) and split_routes' mapped
// `needed` array. Used by T2's graph producer/replay worker without a D2H copy or stream sync:
// split_routes writes `needed` and __threadfence_system() BEFORE handshake::publish release-stores
// `requested`, so observing a new `requested` sequence with `tag` == layer guarantees `needed` is
// current and complete for that request.
void ExpertDelivery::ready_first_state(std::uint32_t* requested, std::uint32_t* prepared,
                                       std::uint32_t* aborted, std::uint32_t* tag) const noexcept {
    impl_->handshake->read_words(requested, prepared, aborted, tag);
}

const std::uint32_t* ExpertDelivery::ready_first_needed_host() const noexcept {
    return static_cast<const std::uint32_t*>(impl_->needed_host->data());
}

std::uint32_t ExpertDelivery::ready_first_max_experts() const noexcept {
    return static_cast<std::uint32_t>(impl_->max_experts);
}

std::uint32_t ExpertDelivery::ready_first_handshake_for_flush(std::uint64_t flush_request) const noexcept {
    if (flush_request == 0) { return 0; }
    auto& p = *impl_;
    std::lock_guard lk(p.t2_flush_mu);
    const auto it = p.t2_flush_to_handshake.find(flush_request);
    return it == p.t2_flush_to_handshake.end() ? 0u : it->second;
}
#endif

void ExpertDelivery::await(cudaStream_t stream) {
    const auto ns = impl_->handshake->wait_prepared(stream);
    if (ns) { impl_->bank_wait_ns.fetch_add(ns, std::memory_order_relaxed); }
    if (ns && impl_->options.trace && impl_->options.trace->v3()) {
        // T6: the eager host wait after the stream caught up. wait_prepared() already synced
        // the compute stream and waited for box.prepared == the current box.requested sequence,
        // and the next request cannot publish until this host thread leaves await(): the latest
        // published mailbox request is therefore the exact sequence and layer THIS await waited
        // for (never the worker's last-served call_sequence/call_layer). Domain is HostSteady;
        // the reader converts it to Cupti via Kind::Clock brackets, never mixing raw clocks.
        const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
        std::uint32_t seq = 0, layer = 0;
        if (auto req = impl_->handshake->pending(UINT32_MAX)) {
            seq = req->sequence;
            layer = req->tag;
        } else if (auto req0 = impl_->handshake->pending(0)) {
            seq = req0->sequence;
            layer = req0->tag;
        }
        impl_->options.trace->wait(route_trace_v3::Domain::HostSteady, seq, layer,
                                   std::uint64_t(now) - ns, std::uint64_t(now), 0);
    }
    impl_->check();
}
const void* const* ExpertDelivery::tables(std::size_t layer) const {
    return static_cast<const void* const*>(impl_->layers.at(layer).tables.p);
}
const std::uint32_t* ExpertDelivery::pal2_mask(std::size_t layer) const {
    if (!impl_->any_pal2) { return nullptr; }
    const auto& l = impl_->layers.at(layer);
    return reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::byte*>(l.tables.p) + l.table_bytes);
}
ExpertRouteBias ExpertDelivery::route_bias(std::size_t layer, float bias) const {
    const auto low = reinterpret_cast<std::uintptr_t>(impl_->cache.p);
    return {.tables = tables(layer),
            .low    = low,
            .high   = low + impl_->cache_span,
            .ranges = static_cast<const std::uintptr_t*>(impl_->lent_ranges.p),
            .count  = 2,
            .bias   = bias};
}
bool ExpertDelivery::alias_aligned(std::size_t layer, std::size_t alias,
                                   std::uint64_t bytes) const {
    if (bytes == 0 || bytes > 256 || (bytes & (bytes - 1)) != 0) {
        throw std::invalid_argument("expert delivery: an alignment is a power of two up to 256");
    }
    const auto& l = impl_->layers.at(layer);
    const auto& a = l.source.aliases.at(alias);
    return a.offset % bytes == 0 && l.stride.at(a.blob) % bytes == 0;
}
void ExpertDelivery::check() const { impl_->check(); }
void ExpertDelivery::drain() {
    impl_->quiesce();
    impl_->check();
}
void ExpertDelivery::prompt_phase(bool active, std::uint64_t owner, bool replace) {
    auto& p = *impl_;
    const bool isolate =
        p.tier && p.tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
    if (!isolate && !p.options.tier.cost_aware) { return; }
    const auto same_owner = [&]() {
        return owner == 0 || p.prompt_owner_.load(std::memory_order_acquire) == owner;
    };
    const auto clear_last_prompt = [&]() {
        for (auto& layer : p.layers) { layer.last_prompt.clear(); }
    };
    const auto clear_prompt_bookkeeping = [&]() {
        for (auto& layer : p.layers) {
            layer.last_prompt.clear();
            std::fill(layer.prompt_hits.begin(), layer.prompt_hits.end(), 0);
        }
    };
    // Same-owner continuation is cheap. A different owner is never retired implicitly: it may be
    // another request's active shared-prefill bracket.
    if (active) {
        if (p.prompting && (!isolate || p.tier->prompt_active()) && same_owner()) { return; }
    } else {
        if (owner != 0 && p.prompting && !same_owner()) { return; }
        if (!p.prompting && (!isolate || !p.tier->prompt_active())) {
            if (owner == 0 || p.prompt_owner_.load(std::memory_order_acquire) == owner) {
                p.prompt_owner_.store(0, std::memory_order_release);
            }
            return;
        }
    }

    if (active) {
        drain();
        DeviceBinding bind(p.rank.device);
        std::lock_guard lock(p.mutex);
        if (p.prompting && owner != 0 &&
            p.prompt_owner_.load(std::memory_order_acquire) != owner) {
            if (!replace || !isolate) {
                throw std::logic_error("expert delivery: concurrent prompt brackets");
            }
            // The engine reaped every participant of the old bracket before authorizing replacement.
            p.prompting = false;
            p.prompt_owner_.store(0, std::memory_order_release);
            p.tier->end_prompt();
            clear_prompt_bookkeeping();
        }
        if (p.prompting && same_owner() && (!isolate || p.tier->prompt_active())) {
            p.prompt_owner_.store(owner, std::memory_order_release);
            return;
        }
        p.prompting = true;
        p.prompt_owner_.store(owner, std::memory_order_release);
        if (isolate) {
            p.settle_pending = false;
            p.tier->begin_prompt();
        }
        for (auto& layer : p.layers) {
            std::fill(layer.prompt_hits.begin(), layer.prompt_hits.end(), 0);
            layer.last_prompt.clear();
        }
        return;
    }

    // Retirement is a cleanup path: no exception may escape to a guard destructor or replace the
    // request's primary error. The fallback repeats only noexcept state clearing under the mutex.
    try {
        drain();
        DeviceBinding bind(p.rank.device);
        std::lock_guard lock(p.mutex);
        if (owner != 0 && p.prompting &&
            p.prompt_owner_.load(std::memory_order_acquire) != owner) {
            return;
        }
        p.prompting = false;
        p.prompt_owner_.store(0, std::memory_order_release);
        if (isolate) {
            p.settle_pending = false;
            p.tier->end_prompt();
            clear_last_prompt();
        } else {
            for (std::size_t l = 0; l < p.layers.size(); ++l) {
                auto& histogram = p.layers[l].last_prompt;
                if (!histogram.empty()) {
                    p.tier->prompt(l, histogram, float(p.options.top_k));
                    p.settle_pending = true;
                }
                histogram.clear();
            }
        }
        if (p.options.fxs) {
            p.fxs_lend_and_start_rehydrate_locked(/*include_lent=*/true);
        }
    } catch (...) {
        std::lock_guard lock(p.mutex);
        p.prompting = false;
        p.prompt_owner_.store(0, std::memory_order_release);
        p.settle_pending = false;
        p.tier->cancel_prompt();
        clear_prompt_bookkeeping();
    }
}

bool ExpertDelivery::speculative_journal_enabled() const noexcept {
    return impl_->tier &&
           impl_->tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
}

bool ExpertDelivery::spec_begin(std::span<const ExpertTier::SpecRow> rows,
                                std::uint32_t pairs_per_column) {
    auto& p = *impl_;
    if (!p.tier) { return false; }
    if (p.tier->options().prompt_policy != ExpertTierOptions::PromptPolicy::Isolate) {
        // Under Legacy a speculative call learns every row, as M4 does; the journal is not used.
        return false;
    }
    if (p.options.fxs || p.options.top_k == 0) {
        // These modes have no audited acceptance-journal binding. Refuse explicitly rather than
        // accepting a round that cannot record every route.
        return false;
    }
    // Do not open a round beside a worker that is still consuming the preceding call. The engine
    // retires its own prompt bracket before this entry point; this drain orders the journal itself.
    drain();
    std::lock_guard lock(p.mutex);
    return p.tier->spec_begin(rows, pairs_per_column);
}

void ExpertDelivery::spec_commit(std::span<const std::uint32_t> committed) {
    auto& p = *impl_;
    if (!p.tier) { return; }
    if (p.tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate) {
        // Every layer's mapped IDs must have been consumed before multiplicities are applied.
        drain();
    }
    // The HostTier's S3-FIFO scores follow the same acceptance: only committed rows are scored.
    // They land after the round's own on_pass_end(), so the round's first layer's weights miss one
    // decay step relative to scoring them during the call; that is the documented trade for not
    // scoring rows the verifier rejected. Keep the tier and HostTier replay in one critical section.
    std::lock_guard lock(p.mutex);
    const auto span = p.tier->spec_commit(committed);
    if (p.host_cache) {
        for (const auto& a : span) { p.host_cache->on_route(a.layer, a.expert, float(a.pairs)); }
    }
}

ExpertPolicySnapshot ExpertDelivery::policy_snapshot() {
    auto& p = *impl_;
    drain();
    ExpertPolicySnapshot out;
    std::lock_guard lock(p.mutex);
    if (!p.tier) { return out; }
    out.tier              = p.tier->stats();
    out.pair_capacity     = p.options.pair_capacity;
    out.mapped_id_bytes   = p.host_ids ? p.host_ids->size() : 0;
    out.pinned_bytes      = p.allocation.pinned_bytes;
    out.mapped_ids_ready  = p.host_ids && p.host_ids_mapped &&
                            p.host_ids->size() >=
                                std::size_t(p.options.pair_capacity) * sizeof(std::int32_t);
    out.last_call_wide         = p.call_wide;
    out.last_call_prefill      = p.call_phase == CallPhase::Prefill;
    out.last_call_speculative  = p.call_phase == CallPhase::Speculative;
    out.last_sweep_speculative = p.last_sweep_speculative.load(std::memory_order_acquire);
    out.last_sweep_decode      = p.last_sweep_decode.load(std::memory_order_acquire);
    out.prompt_owner       = p.prompt_owner_.load(std::memory_order_acquire);
    out.prompt_generation  = p.tier->prompt_generation();
    out.prompt_active     = p.tier->prompt_active();
    out.speculative_open  = p.tier->spec_open();
    out.layer_offsets.reserve(p.layers.size() + 1);
    out.layer_offsets.push_back(0);
    for (std::size_t li = 0; li < p.layers.size(); ++li) {
        const std::size_t n = p.layers[li].source.experts.size();
        for (std::size_t e = 0; e < n; ++e) {
            out.counts.push_back(p.tier->count(li, std::int32_t(e)));
            if (p.host_cache) {
                out.host_scores.push_back(p.host_cache->route_score(li, std::int32_t(e)));
            }
        }
        out.layer_offsets.push_back(out.counts.size());
    }
    return out;
}

std::size_t ExpertDelivery::idle_rebalance() {
    auto& p = *impl_;
    prompt_phase(false, p.prompt_owner_.load(std::memory_order_acquire));
    if (p.options.fxs) {
        if (!p.files || p.released || p.all_resident) { return 0; }
        drain();
        DeviceBinding bind(p.rank.device);
        std::lock_guard lock(p.mutex);
        p.fxs_lend_and_start_rehydrate_locked(/*include_lent=*/true);
        return p.fxs_drain_rehydrate_locked(/*include_lent=*/true);
    }
    if (!p.options.lock_primed || !p.options.tier.cost_aware || !p.files) return 0;
    drain();
    std::lock_guard lock(p.mutex);
    if (p.swaps_done >= 64 || p.released || p.all_resident) return 0;
    // Exchange lock status only after a demand admission already put the
    // candidate in VRAM. Both slots stay at their original addresses. Never
    // relabel a queued, lent, or still landing copy as a permanent lock.
    using Choice = std::tuple<double, std::size_t, int>;
    std::vector<Choice> cold, hot, hot_rans;
    for (std::size_t l = 0; l < p.layers.size(); ++l) {
        auto& layer = p.layers[l];
        for (std::size_t e = 0; e < layer.slot_of.size(); ++e) {
            const auto total = layer.total[e];
            const auto recent = layer.recent[e] = layer.recent[e] * .5 +
                double(total - std::min(total, layer.previous[e]));
            layer.previous[e] = total;
            const int s = layer.slot_of[e];
            if (s < 0 || p.slots[s].pending) continue;
            const auto& blobs = layer.source.experts[e];
            if (p.tier->state(l, int(e)) == ExpertTier::State::Pending) {
                if (std::all_of(blobs.begin(), blobs.end(), [](const auto& b) {
                        return !b.pinned && !b.extents.empty() && b.rans_version != 2;
                    })) cold.emplace_back(recent, l, int(e));
            } else if (recent >= 4 &&
                       std::all_of(blobs.begin(), blobs.end(), [](const auto& b) {
                           return !b.stored_bytes && !b.pal2_bytes && b.movable_pin && !b.origin.empty();
                       })) hot.emplace_back(-recent, l, int(e));
            else if (recent >= 4 &&
                     std::all_of(blobs.begin(), blobs.end(), [](const auto& b) {
                         return b.stored_bytes && b.pinned && b.rans_version != 2;
                     })) hot_rans.emplace_back(-recent, l, int(e));
        }
    }
    std::sort(cold.begin(), cold.end());
    std::sort(hot.begin(), hot.end());
    // Hottest candidate against coldest victim, each list advancing on its own: a pool or
    // geometry mismatch skips only the candidate, never the victim it could not take. The
    // net-gain gate compares windowed recents (routes since the last idle cycle, halved each
    // cycle), so a session-hot expert only needs a clear margin over a session-cold lock --
    // the old 2x gate on since-prime totals, where locked profile experts stay hot forever,
    // never fired once.
    std::size_t done = 0, next_cold = 0;
    for (const auto& [negative, h, in] : hot) {
        if (done == 32 || done + p.swaps_done == 64 || next_cold == cold.size()) break;
        const auto [score, c, out] = cold[next_cold];
        if (-negative < 1.25 * score + 8) break;
        auto& src = p.layers[h];
        auto& dst = p.layers[c];
        if (src.pool != dst.pool) continue;
        auto& a = src.source.experts[in];
        auto& b = dst.source.experts[out];
        if (!std::equal(a.begin(), a.end(), b.begin(), b.end(),
                        [](const auto& x, const auto& y) { return x.bytes == y.bytes; })) continue;
        ++next_cold;
        exchange_verified_pins(a, b, [&](bool promote, std::size_t j, void* host) {
            const int slot = promote ? src.slot_of[in] : dst.slot_of[out];
            CUDA_CHECK(ninfer::copy_and_wait(host, p.slot_blob(slot, j), a[j].bytes,
                                             cudaMemcpyDeviceToHost));
        });
        p.tier->backing(h, in, true);
        p.tier->backing(c, out, false);
        p.tier->set(h, in, ExpertTier::State::Pending);
        p.tier->set(c, out, ExpertTier::State::Held);
        ++done;
    }
    // Compressed candidates take the lock without any device payload motion: the victim's
    // stored bytes move into the host arena (read from its sidecar extents, or encoded from
    // its raw file bytes), the candidate's arena runs are freed and its blobs point at
    // their file origin again. Both experts keep their device slots and exact bytes; the
    // file (or sidecar) always retains a copy, so no placement is ever a sole copy.
    std::sort(hot_rans.begin(), hot_rans.end());
    std::vector<std::uint8_t> hold_raw, hold_wire;
    for (const auto& [negative, h, in] : hot_rans) {
        if (done == 32 || done + p.swaps_done == 64 || next_cold == cold.size()) break;
        const auto [score, c, out] = cold[next_cold];
        if (-negative < 1.25 * score + 8) break;
        auto& src = p.layers[h];
        auto& dst = p.layers[c];
        if (src.pool != dst.pool) continue;
        auto& a = src.source.experts[in];
        auto& b = dst.source.experts[out];
        if (a.size() != b.size()) continue;
        struct Placement {
            std::uintptr_t region = 0;
            std::uint64_t offset = 0, stored = 0;
            std::vector<std::uint8_t> bytes;
        };
        std::vector<Placement> placed;
        bool ok = true;
        // Free the candidate's runs first (bookkeeping only; its bytes stay in place until
        // the victim's are published, and a failure below re-reserves them untouched).
        for (const auto& blob : a) {
            auto& host = p.host_arenas.at(blob.pinned_region);
            host.arena.free(
                std::uint64_t(static_cast<const std::byte*>(blob.pinned) - host.base),
                blob.stored_bytes);
        }
        for (const auto& blob : b) {
            Placement place;
            if (blob.stored_bytes) {
                place.stored = blob.stored_bytes;
                place.bytes.resize(blob.stored_bytes);
            } else {
                hold_raw.resize(blob.bytes);
                hold_wire.resize(blob.bytes);
            }
            std::vector<FileRead> reads;
            std::uint64_t at = 0;
            auto* target = blob.stored_bytes ? place.bytes.data() : hold_raw.data();
            for (const auto& extent : blob.extents) {
                reads.push_back({extent.file, extent.offset,
                                 {target + at, std::size_t(extent.bytes)}});
                at += extent.bytes;
            }
            try {
                p.files->read(reads);
            } catch (...) {
                ok = false;
                break;
            }
            if (!blob.stored_bytes) {
                place.stored = mxfp4_rans_encode(hold_raw.data(),
                                                 std::uint32_t(blob.bytes),
                                                 hold_wire.data());
                if (place.stored == blob.bytes) { ok = false; break; }
                place.bytes.assign(hold_wire.begin(), hold_wire.begin() + place.stored);
            }
            bool fit = false;
            for (auto& [region, host] : p.host_arenas) {
                if (const auto offset = host.arena.allocate(place.stored)) {
                    place.region = region;
                    place.offset = *offset;
                    fit = true;
                    break;
                }
            }
            if (!fit) { ok = false; break; }
            placed.push_back(std::move(place));
        }
        if (!ok) {
            for (const auto& place : placed) {
                p.host_arenas.at(place.region).arena.free(place.offset, place.stored);
            }
            for (const auto& blob : a) {
                auto& host = p.host_arenas.at(blob.pinned_region);
                host.arena.reserve(
                    std::uint64_t(static_cast<const std::byte*>(blob.pinned) - host.base),
                    blob.stored_bytes);
            }
            continue;
        }
        for (std::size_t j = 0; j < b.size(); ++j) {
            auto& host = p.host_arenas.at(placed[j].region);
            std::byte* at = host.base + placed[j].offset;
            std::memcpy(at, placed[j].bytes.data(), placed[j].stored);
            auto& blob = b[j];
            blob.origin = blob.extents;
            blob.origin_stored = blob.stored_bytes;
            blob.extents.clear();
            blob.pinned = at;
            blob.pinned_device = host.has_device_alias ? at + host.device_delta : nullptr;
            blob.pinned_region = placed[j].region;
            blob.stored_bytes = placed[j].stored;
            blob.movable_pin = nullptr;
        }
        for (auto& blob : a) {
            blob.extents = blob.origin;
            blob.stored_bytes = blob.origin_stored;
            blob.origin.clear();
            blob.origin_stored = 0;
            blob.pinned = nullptr;
            blob.pinned_device = nullptr;
            blob.pinned_region = 0;
            blob.movable_pin = nullptr;
        }
        p.tier->backing(h, in, true);
        p.tier->backing(c, out, false);
        p.tier->set(h, in, ExpertTier::State::Pending);
        p.tier->set(c, out, ExpertTier::State::Held);
        ++next_cold;
        ++done;
    }
    p.swaps_done += done;
    if (done) std::fprintf(stderr, "expert delivery: idle lock swaps %zu, total %zu\n",
                           done, p.swaps_done);
    return done;
}

void ExpertDelivery::invalidate() {
    auto& p = *impl_;
    if (p.released) { throw std::logic_error("expert delivery: restore backing before invalidation"); }
    drain();
    p.poll_demotes(/*wait_all=*/true);
    if (p.la_enabled) {
        p.clear_gpu_prefetch();
        p.serve_cur_li.store(-1, std::memory_order_release);
        for (std::size_t i = 0; i < p.layers.size() * p.max_experts; ++i) { p.vram_present[i].store(0, std::memory_order_relaxed); }
    }
    p.clear_scratch();
    p.allocation.locked_bytes = 0;
    p.allocation.locked_slots = 0;
    for (auto& layer : p.layers) {
        layer.tables.fill();
        std::memset(layer.mirror->data(), 0, layer.mirror->size());
        std::fill(layer.slot_of.begin(), layer.slot_of.end(), -1);
        layer.cached = 0;
        layer.dirty = false;
    }
    for (auto& slot : p.slots) {
        slot.layer = slot.expert = -1;
        slot.pending = false;
        slot.from_bg_fill = false;
        slot.bg_hit_seen  = false;
        ++slot.generation;
        slot.blob_offset = p.pools[slot.pool].offset;
        std::fill(slot.pal_bytes.begin(), slot.pal_bytes.end(), 0);
        std::fill(slot.stored_bytes.begin(), slot.stored_bytes.end(), 0);
    }
    for (auto& pool : p.pools) { Impl::reset_free(pool); }
    if (p.options.fxs) {
        ExpertDeliveryStats rdelta;
        p.fxs_cancel_rehydrate(rdelta);
        p.fxs_cancel_bg(rdelta);
        p.slru_reset();
        p.fxs_free_lent.clear();
        p.fxs_evicted_ssd.clear();
        p.fxs_decode_passes = 0;
        p.fxs_recent_passes = 0;
        p.rounds_submitted  = false;
        p.eot_waiting_next  = false;
        p.eot_gap_us        = 0.0;
        p.eot_gap_samples   = 0;
        p.set_fxs_bg_pending();
        for (auto& layer : p.layers) {
            std::fill(layer.prompt_hits.begin(), layer.prompt_hits.end(), 0);
            std::fill(layer.fxs_cpu_misses.begin(), layer.fxs_cpu_misses.end(), std::uint8_t(0));
            std::fill(layer.fxs_recent_hits.begin(), layer.fxs_recent_hits.end(), 0.0f);
        }
    }
    p.ahead.bank = -1;
    for (auto& bank : p.bank_state) {
        bank.layer = -1;
        std::fill(bank.valid.begin(), bank.valid.end(), 0);
        std::fill(bank.pal_bytes.begin(), bank.pal_bytes.end(), 0);
    }
    // No bank stays lent: the split reads an empty range for each.
    for (auto& layer : p.layers) {
        std::fill(layer.lent_of.begin(), layer.lent_of.end(), -1);
        std::fill(layer.bank_of.begin(), layer.bank_of.end(), std::int8_t(-1));
    }
    for (auto& slot : p.lent_slots) {
        slot.layer = slot.expert = -1;
        slot.from_bg_fill = false;
        slot.bg_hit_seen  = false;
        ++slot.generation;
        slot.blob_offset = p.slot_offset;
        std::fill(slot.pal_bytes.begin(), slot.pal_bytes.end(), 0);
        std::fill(slot.stored_bytes.begin(), slot.stored_bytes.end(), 0);
    }
    std::fill(p.bank_lent.begin(), p.bank_lent.end(), 0);
    std::memset(p.host_ranges->data(), 0, p.host_ranges->size());
    p.lent_ranges.fill();
    p.ranges_dirty = false;
    p.quiet_passes = 0;
    p.set_lent_count();
    for (const auto& d : p.deferred) {
        if (d.landed && std::find(p.spare_events.begin(), p.spare_events.end(), d.landed) ==
                            p.spare_events.end()) {
            p.spare_events.push_back(d.landed);
        }
    }
    for (const auto& d : p.deferred) {
        if (p.host_cache && d.demote_hslot >= 0) { p.host_cache->stage_abort(d.demote_hslot); }
    }
    for (const auto& d : p.queued) {
        if (p.host_cache && d.demote_hslot >= 0) { p.host_cache->stage_abort(d.demote_hslot); }
    }
    p.deferred.clear();
    p.queued.clear();
    for (std::size_t li = 0; li < p.layers.size(); ++li) {
        for (std::size_t e = 0; e < p.layers[li].source.experts.size(); ++e) {
            p.tier->set(li, std::int32_t(e), ExpertTier::State::Out);
        }
    }
    p.set_free();
    p.previous_layer = -1;
    p.previous_wide  = false;
    p.last_narrow = -1;
    p.settle_pending = false;
    p.prompting      = false;
    p.prompt_owner_.store(0, std::memory_order_release);
    p.tier->cancel_prompt();
    p.tier->spec_discard();
    for (auto& layer : p.layers) {
        layer.last_prompt.clear();
        std::fill(layer.prompt_hits.begin(), layer.prompt_hits.end(), 0);
    }
    p.all_resident   = false;
    if (p.host_flag) {
        *static_cast<std::int32_t*>(p.host_flag->data()) = 0;
        p.cpu_flag.fill();
    }
}
void ExpertDelivery::release_device_backing() {
    auto& p = *impl_;
    if (!p.options.suspendable) { throw std::logic_error("expert delivery: suspend was not enabled"); }
    if (p.released) { return; }
    drain();
    p.poll_demotes(/*wait_all=*/true);
    DeviceBinding bind(p.rank.device);
    if (p.options.fxs) {
        ExpertDeliveryStats rdelta;
        p.fxs_cancel_rehydrate(rdelta);
        p.fxs_cancel_bg(rdelta);
        p.eot_waiting_next = false;
        p.rounds_submitted = false;
    }
    if (p.la_enabled) { p.clear_gpu_prefetch(); }
    p.all_resident = false;
    p.each_storage([](Storage& storage) { storage.release_backing(); });
    p.released = true;
}
void ExpertDelivery::restore_device_backing() {
    auto& p = *impl_;
    if (!p.options.suspendable) { throw std::logic_error("expert delivery: suspend was not enabled"); }
    if (!p.released) { return; }
    DeviceBinding bind(p.rank.device);
    try {
        p.each_storage([](Storage& storage) { storage.restore_backing(); });
        p.each_storage([](Storage& storage) { storage.fill(); });
        p.tier_directory.clear();
        p.tier_arena.clear();
        p.tier_blobs.store(0, std::memory_order_relaxed);
        p.tier_experts.store(0, std::memory_order_relaxed);
        p.tier_unique.store(0, std::memory_order_relaxed);
        p.handshake->resume();
        for (auto& slot : p.slots) { std::fill(slot.written.begin(), slot.written.end(), 0); }
        p.released = false;
        invalidate();
    } catch (...) {
        p.each_storage([](Storage& storage) { storage.release_backing(); });
        p.released = true;
        throw;
    }
}
std::uint64_t ExpertDelivery::state_backing_bytes() const noexcept {
    const auto memory = this->memory();
    return memory.cache_bytes + memory.bank_bytes + memory.metadata_bytes;
}
ExpertDeliveryStats ExpertDelivery::stats() const {
    std::lock_guard lock(impl_->mutex);
    // T6: non-blocking tail harvest if the compute stream is already idle (never syncs GPU).
    if (cudaStreamQuery(impl_->rank.stream) == cudaSuccess) {
        impl_->harvest_device_waits(impl_->finished.load(std::memory_order_acquire));
    }
    auto out = impl_->counters;
    out.bank_wait_ns = impl_->bank_wait_ns.load(std::memory_order_relaxed);
    out.bank_wait_graph_ns = impl_->bank_wait_graph_ns.load(std::memory_order_relaxed);
    out.bank_wait_graph_samples = impl_->bank_wait_graph_samples.load(std::memory_order_relaxed);
    out.bank_wait_graph_lost = impl_->bank_wait_graph_lost.load(std::memory_order_relaxed);
    return out;
}
ExpertDeliveryTransportStats ExpertDelivery::transport_stats() const {
    const auto s = impl_->xport_snapshot();
    ExpertDeliveryTransportStats out;
    out.prefetch_outstanding_bytes = s.prefetch_reads.outstanding_bytes;
    out.drive0_accepted_cover_bytes = s.by_drive.size() > 0 ? s.by_drive[0].accepted_cover_bytes : 0;
    out.drive0_validated_bytes = s.by_drive.size() > 0 ? s.by_drive[0].validated_bytes : 0;
    out.drive0_outstanding_bytes = s.by_drive.size() > 0 ? s.by_drive[0].outstanding_bytes : 0;
    out.drive0_failed_bytes = s.by_drive.size() > 0 ? s.by_drive[0].failed_bytes : 0;
    out.drive0_retried_bytes = s.by_drive.size() > 0 ? s.by_drive[0].retried_bytes : 0;
    out.drive1_accepted_cover_bytes = s.by_drive.size() > 1 ? s.by_drive[1].accepted_cover_bytes : 0;
    out.drive1_validated_bytes = s.by_drive.size() > 1 ? s.by_drive[1].validated_bytes : 0;
    out.drive1_outstanding_bytes = s.by_drive.size() > 1 ? s.by_drive[1].outstanding_bytes : 0;
    out.drive1_failed_bytes = s.by_drive.size() > 1 ? s.by_drive[1].failed_bytes : 0;
    out.drive1_retried_bytes = s.by_drive.size() > 1 ? s.by_drive[1].retried_bytes : 0;
    out.demand_requested_bytes = s.demand_reads.requested_bytes;
    out.demand_submitted_bytes = s.demand_reads.submitted_bytes;
    out.demand_accepted_bytes = s.demand_reads.accepted_bytes;
    out.demand_accepted_cover_bytes = s.demand_reads.accepted_cover_bytes;
    out.demand_returned_bytes = s.demand_reads.returned_bytes;
    out.demand_validated_bytes = s.demand_reads.validated_bytes;
    out.demand_cancelled_before_issue_bytes = s.demand_reads.cancelled_before_issue_bytes;
    out.demand_cancelled_after_issue_bytes = s.demand_reads.cancelled_after_issue_bytes;
    out.demand_outstanding_bytes = s.demand_reads.outstanding_bytes;
    out.prefetch_accepted_bytes = s.prefetch_reads.accepted_bytes;
    out.prefetch_validated_bytes = s.prefetch_reads.validated_bytes;
    out.prefetch_join_candidate_bytes = s.prefetch.join_candidate_bytes;
    out.prefetch_consumed_bytes = s.prefetch.consumed_bytes;
    out.prefetch_join_failed_bytes = s.prefetch.join_failed_bytes;
    out.prefetch_unused_bytes = s.prefetch.unused_bytes;
    out.prefetch_duplicate_bytes = s.prefetch.duplicate_bytes;
    out.prefetch_cancelled_bytes = s.prefetch.cancelled_bytes;
    out.prefetch_failed_bytes = s.prefetch.failed_bytes;
    out.h2d_demand_bytes = s.copies.demand_h2d_bytes;
    out.h2d_prefetch_bytes = s.copies.prefetch_h2d_bytes;
    out.d2h_bytes = s.copies.demand_d2h_bytes + s.copies.prefetch_d2h_bytes +
                    s.copies.background_d2h_bytes + s.copies.internal_d2h_bytes;
    out.d2d_bytes = s.copies.demand_d2d_bytes + s.copies.prefetch_d2d_bytes +
                    s.copies.background_d2d_bytes + s.copies.internal_d2d_bytes;
    out.projection_host_ready = s.projection_host_ready;
    out.projection_device_ready = s.projection_device_ready;
    out.queue_time_sum_ns = s.queue_time_sum_ns;
    out.service_time_sum_ns = s.service_time_sum_ns;
    out.observed_span_ns = s.observed_span_ns;
    out.exact_cover_reads = s.demand_reads.exact_cover_reads + s.prefetch_reads.exact_cover_reads;
    out.padded_cover_reads =
        s.demand_reads.padded_cover_reads + s.prefetch_reads.padded_cover_reads;
    out.tail_short_reads = s.demand_reads.tail_short_reads + s.prefetch_reads.tail_short_reads;
    out.conservation_ok = transport::check_conservation(s).ok;
    return out;
}
void ExpertDelivery::poll_transport_fences() { impl_->xport_poll_fences(); }
namespace {
std::size_t copy_events(const std::vector<transport::ProjectionReadyEvent>& events,
                        ExpertDeliveryReadyEvent* out, std::size_t capacity) {
    const std::size_t n = std::min(events.size(), capacity);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& ev = events[i];
        out[i].request = ev.key.request;
        out[i].generation = ev.key.generation;
        out[i].layer = ev.key.layer;
        out[i].expert = ev.key.expert;
        out[i].projection = static_cast<std::uint8_t>(ev.key.projection);
        out[i].destination_kind = static_cast<std::uint8_t>(ev.destination.kind);
        out[i].destination_index = ev.destination.index;
        out[i].destination_generation = ev.destination.generation;
        out[i].bytes = ev.bytes;
        out[i].fence = ev.fence;
        out[i].table_generation = ev.table_generation;
        out[i].range_generation = ev.range_generation;
        out[i].ready_ns = ev.ready_ns;
        out[i].device_ready = ev.device_ready;
    }
    return n;
}
} // namespace
std::size_t ExpertDelivery::take_transport_host_ready(ExpertDeliveryReadyEvent* out,
                                                      std::size_t capacity) {
    if (out == nullptr || capacity == 0) { return 0; }
    return copy_events(impl_->xport_tracker.take_host_ready(), out, capacity);
}
std::size_t ExpertDelivery::take_transport_device_ready(ExpertDeliveryReadyEvent* out,
                                                        std::size_t capacity) {
    if (out == nullptr || capacity == 0) { return 0; }
    return copy_events(impl_->xport_tracker.take_device_ready(), out, capacity);
}
void ExpertDelivery::invalidate_transport_destination(int kind, std::uint32_t index,
                                                      std::uint64_t generation) {
    transport::DestinationRef ref;
    ref.kind = static_cast<transport::DestinationKind>(kind);
    ref.index = index;
    ref.generation = generation;
    impl_->xport_tracker.invalidate_destination(ref);
}
ExpertDeliveryMemory ExpertDelivery::memory() const noexcept {
    std::lock_guard lock(impl_->mutex);
    auto out = impl_->allocation;
    out.compressed_blobs   = impl_->tier_blobs.load(std::memory_order_relaxed);
    out.compressed_experts = impl_->tier_experts.load(std::memory_order_relaxed);
    out.compressed_unique  = impl_->tier_unique.load(std::memory_order_relaxed);
    return out;
}

void ExpertDelivery::prime(const std::vector<std::vector<std::uint64_t>>* profile) {
    auto& p = *impl_;
    p.replay_context("prime", 0, 0, 0);
    p.replay_capacity("prime_begin", 0, 0, 0);
    if (p.all_resident) {
        drain();
    } else {
        invalidate();
    }
    p.tier->reset();
    p.settle_pending = false;
    p.prompting      = false;
    p.prompt_owner_.store(0, std::memory_order_release);
    for (auto& layer : p.layers) {
        layer.last_prompt.clear();
        std::fill(layer.prompt_hits.begin(), layer.prompt_hits.end(), 0);
    }
    {
        std::lock_guard lock(p.mutex);
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            auto& layer = p.layers[li];
            std::fill(layer.total.begin(), layer.total.end(), 0);
            if (p.all_resident) {
                for (std::size_t e = 0; e < layer.slot_of.size(); ++e) {
                    p.tier->set(li, std::int32_t(e), ExpertTier::State::Held);
                }
            }
        }
    }
    p.set_free();
    if (profile == nullptr) {
        p.replay_prime_snapshot();
        return;
    }
    const auto& counts = *profile;
    if (counts.size() != p.layers.size()) {
        throw std::invalid_argument("expert delivery: the profile describes other layers");
    }
    // Most routed first over every layer, each into its pool while it has slots; ties keep layer
    // and expert order.
    std::vector<std::tuple<std::uint64_t, std::size_t, std::int32_t>> ranked;
    for (std::size_t li = 0; li < p.layers.size(); ++li) {
        if (counts[li].size() != p.layers[li].source.experts.size()) {
            throw std::invalid_argument("expert delivery: the profile's bank width differs");
        }
        for (std::size_t e = 0; e < counts[li].size(); ++e) {
            if (counts[li][e] != 0 && p.layers[li].slot_of[e] < 0) {
                ranked.emplace_back(counts[li][e], li, std::int32_t(e));
            }
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    DeviceBinding bind(p.rank.device);
    // The service is idle before the first call; the lock orders these changes before it serves.
    std::lock_guard lock(p.mutex);
    ExpertDeliveryStats delta;
    if (p.options.fxs) {
        // Under FXS exclusive residency, immediately lend both banks so persistent + lent VRAM
        // form one unified zero-lock SLRU tier, and prime ALL non-host experts into VRAM (hottest
        // into persistent VRAM, keeping kFxsReserve free for full-duplex swaps, coldest into lent
        // VRAM). Zero experts are duplicated across VRAM and Host RAM.
        if (p.per_bank > 0) {
            for (std::size_t b = 0; b < p.banks.size(); ++b) {
                if (!p.bank_lent[b]) { p.lend_bank(int(b), /*lock_mutex=*/false); }
            }
            p.quiet_passes = 2;
        }
        // Build ordered list of ALL non-host experts (including 0-count profile entries so even
        // the coldest non-host experts enter lent VRAM instead of remaining SSD-only).
        std::vector<std::tuple<std::uint64_t, std::size_t, std::int32_t>> unpinned;
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            for (std::size_t e = 0; e < p.layers[li].source.experts.size(); ++e) {
                if (!p.fxs_expert_in_host(li, std::int32_t(e))) {
                    unpinned.emplace_back(counts[li][e], li, std::int32_t(e));
                }
            }
        }
        std::stable_sort(unpinned.begin(), unpinned.end(), [](const auto& a, const auto& b) {
            return std::get<0>(a) > std::get<0>(b);
        });
        std::vector<std::int32_t> primed_uids;
        primed_uids.reserve(unpinned.size());
        for (const auto& [count, li, e] : unpinned) {
            auto& pool = p.pool_of(li);
            const std::size_t keep_free =
                std::min<std::size_t>(p.fxs_reserve_target(), pool.count);
            bool dst_is_lent = false;
            std::int32_t dst_idx = -1;
            if (pool.free.size() > keep_free) {
                dst_idx = pool.free.back();
                pool.free.pop_back();
            } else if (!p.fxs_free_lent.empty()) {
                dst_is_lent = true;
                dst_idx = p.fxs_free_lent.back();
                p.fxs_free_lent.pop_back();
            } else {
                continue;
            }
            const auto& blobs = p.layers[li].source.experts[std::size_t(e)];
            const std::size_t nb = blobs.size();
            const std::uint64_t slot_cap = dst_is_lent ? p.slot_bytes : pool.slot_bytes;
            std::byte* dst_base = dst_is_lent ? p.lent_base(dst_idx) : p.slot_base(dst_idx);
            auto& dst_off = dst_is_lent ? p.lent_slots[std::size_t(dst_idx)].blob_offset
                                        : p.slots[std::size_t(dst_idx)].blob_offset;
            auto& dst_pal = dst_is_lent ? p.lent_slots[std::size_t(dst_idx)].pal_bytes
                                        : p.slots[std::size_t(dst_idx)].pal_bytes;
            auto& dst_len = dst_is_lent ? p.lent_slots[std::size_t(dst_idx)].stored_bytes
                                        : p.slots[std::size_t(dst_idx)].stored_bytes;
            auto& dst_wr  = dst_is_lent ? p.lent_slots[std::size_t(dst_idx)].written
                                        : p.slots[std::size_t(dst_idx)].written;
            if (p.options.fxs_pal1_vram && nb == 2) {
                const auto staged = p.fxs_stage_ssd_pal1(li, e, slot_cap, delta);
                if (!staged.ok) {
                    p.fxs_push_free_vram(dst_is_lent, dst_idx);
                    continue;
                }
                p.transfer(p.copies, dst_base, staged.ptr, std::size_t(staged.total),
                           cudaMemcpyHostToDevice);
                p.record(p.fxs_staged[staged.stage_idx], p.copies);
                delta.copied_bytes += staged.total;
                dst_off[0] = 0;
                dst_off[1] = staged.off1;
                dst_pal[0] = staged.pal[0];
                dst_pal[1] = staged.pal[1];
                dst_len[0] = staged.len[0];
                dst_len[1] = staged.len[1];
                dst_wr[0]  = staged.len[0];
                dst_wr[1]  = staged.len[1];
            } else {
                dst_off = dst_is_lent ? p.slot_offset : pool.offset;
                for (std::size_t b = 0; b < nb; ++b) {
                    const auto& blob = blobs[b];
                    dst_pal[b] = blob.pal2_bytes;
                    dst_len[b] = blob.pal2_bytes ? blob.pal2_bytes : blob.bytes;
                    p.add_piece(dst_base + dst_off[b], blob, Impl::tier_key_of(li, e, b));
                    dst_wr[b] = dst_len[b];
                }
            }
            if (!dst_is_lent) {
                p.occupy(dst_idx, li, e, false);
                p.point_slot(li, e, dst_idx);
                ++delta.admissions;
            } else {
                p.point_lent(li, e, dst_idx);
                ++delta.lent_admissions;
            }
            primed_uids.push_back(p.fxs_uid(dst_is_lent, dst_idx));
        }
        // Seed 2-segment SLRU: top 80% in Protected, bottom 20% in Probationary (hottest at MRU).
        const std::size_t prot_n = primed_uids.size() * 4 / 5;
        for (std::size_t i = primed_uids.size(); i > prot_n; --i) {
            p.slru_push_seg(primed_uids[i - 1], 1);
        }
        for (std::size_t i = prot_n; i > 0; --i) {
            p.slru_push_seg(primed_uids[i - 1], 2);
        }
        p.flush_pieces(delta, p.copies);
        if (p.ranges_dirty) {
            p.transfer(p.copies, p.lent_ranges.p, p.host_ranges->data(), p.host_ranges->size(),
                       cudaMemcpyHostToDevice);
            p.ranges_dirty = false;
        }
        p.upload_tables();
        p.finish(p.copies);
        p.set_free();
        if (p.options.top_k != 0) {
            for (std::size_t li = 0; li < p.layers.size(); ++li) {
                p.tier->seed(li, counts[li], float(p.options.top_k));
            }
        }
        p.fxs_log_residency();
        p.counters = p.counters + delta;
        return;
    }
    for (const auto& [count, li, e] : ranked) {
        auto& pool = p.pool_of(li);
        auto& free = pool.free;
        const std::size_t reserve = p.demote_reserve_for(pool);
        if (free.size() <= reserve) { continue; }
        const auto s = free.back();
        free.pop_back();
        p.occupy(s, li, e, false);
        for (std::size_t b = 0; b < p.layers[li].source.experts[std::size_t(e)].size(); ++b) {
            const auto& blob = p.layers[li].source.experts[std::size_t(e)][b];
            p.add_piece(p.slot_blob(s, b), blob, Impl::tier_key_of(li, e, b));
            p.slot_written(s, b, blob.bytes);
        }
        p.point_slot(li, e, s);
        ++delta.admissions;
    }
    p.flush_pieces(delta, p.copies);
    p.upload_tables();
    p.finish(p.copies);
    p.set_free();
    if (p.host_cache && p.host_cache->capacity() > 0) {
        const char* seed_env = std::getenv("NINFER_HOST_TIER_SEED");
        const bool do_seed = !(seed_env && seed_env[0] == '0');
        if (do_seed) {
            const auto t_seed0 = std::chrono::steady_clock::now();
            p.host_cache->clear();
            if (profile) { p.host_cache->seed_scores(*profile); }
            p.host_cache->begin_epoch();
            std::vector<std::pair<std::size_t, std::int32_t>> seed_list;
            seed_list.reserve(p.host_cache->capacity());
            // Seed up to each pool's exact capacity by scanning ranked candidates.
            for (const auto& [cnt, li, e] : ranked) {
                if (p.layers[li].slot_of[std::size_t(e)] >= 0) { continue; }
                const auto& blobs = p.layers[li].source.experts[std::size_t(e)];
                bool ok = !blobs.empty() && blobs.size() <= HostExpertCache::kMaxBlobs;
                for (const auto& blob : blobs) {
                    if (blob.pinned || blob.stored_bytes || blob.pal2_bytes ||
                        blob.extents.size() != 1 || blob.extents[0].bytes != blob.bytes) {
                        ok = false;
                        break;
                    }
                }
                if (ok) { seed_list.emplace_back(li, e); }
            }
            std::size_t seeded = 0;
            constexpr std::size_t kSeedBatch = 64;
            for (std::size_t off = 0; off < seed_list.size(); off += kSeedBatch) {
                const std::size_t end = std::min(seed_list.size(), off + kSeedBatch);
                std::vector<QueuedFileRead> qreads;
                std::vector<FileRead> freads;
                std::vector<std::int32_t> staged_slots;
                qreads.reserve((end - off) * 2);
                freads.reserve((end - off) * 2);
                staged_slots.reserve(end - off);
                for (std::size_t j = off; j < end; ++j) {
                    const auto [li, e] = seed_list[j];
                    if (!p.host_cache->has_free(li)) { continue; }
                    const auto& blobs = p.layers[li].source.experts[std::size_t(e)];
                    std::uint32_t prefixes[HostExpertCache::kMaxBlobs]{};
                    for (std::size_t b = 0; b < blobs.size(); ++b) {
                        prefixes[b] = std::uint32_t(blobs[b].extents[0].offset %
                                                    HostExpertCache::kDirectAlign);
                    }
                    const std::int32_t st = p.host_cache->stage_begin(
                        li, e, std::span<const std::uint32_t>(prefixes, blobs.size()),
                        /*bypass_gate=*/true);
                    if (st < 0) { continue; }
                    staged_slots.push_back(st);
                    for (std::size_t b = 0; b < blobs.size(); ++b) {
                        const auto& ex = blobs[b].extents[0];
                        auto* dbuf = p.host_cache->stage_buf(st, b);
                        const std::size_t dcap = p.host_cache->blob_cap(st, b);
                        auto* logical = dbuf + prefixes[b];
                        qreads.push_back({ex.file, ex.offset, {logical, std::size_t(ex.bytes)},
                                          true, dbuf, dcap});
                        freads.push_back({ex.file, ex.offset, {logical, std::size_t(ex.bytes)}});
                    }
                }
                if (p.cold_queue && !qreads.empty()) {
                    try {
                        p.read_cold_striped(qreads);
                    } catch (const DirectReadUnsupported&) {
                        p.cold_queue.reset();
                        p.cold_direct_all = false;
                        p.files->read(freads, {});
                    }
                } else if (!freads.empty()) {
                    p.files->read(freads, {});
                }
                for (const std::int32_t st : staged_slots) {
                    p.host_cache->stage_commit(st, /*force_main=*/true);
                    ++seeded;
                }
            }
            const double seed_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_seed0).count();
            std::fprintf(stderr,
                         "expert delivery: HostTier seeded %zu / %zu slots (%.1f MiB in %.2f s)\n",
                         seeded, p.host_cache->capacity(),
                         double(p.host_cache->pinned_bytes()) / 1048576.0, seed_s);
        }
    }
    if (p.mini_bank_cap > 0 && p.per_bank > 0) {
        for (std::size_t b = 0; b < p.banks.size(); ++b) {
            if (!p.bank_lent[b]) { p.lend_bank(int(b), /*lock_mutex=*/false); }
        }
        p.quiet_passes = 2;
        if (p.ranges_dirty) {
            p.transfer(p.copies, p.lent_ranges.p, p.host_ranges->data(), p.host_ranges->size(),
                       cudaMemcpyHostToDevice);
            p.ranges_dirty = false;
            p.finish(p.copies);
        }
    }
    if (p.options.top_k != 0) {
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            p.tier->seed(li, counts[li], float(p.options.top_k));
        }
    }
    if (p.options.lock_primed) {
        // The tier takes victims and candidates among Held and Out experts only, so Pending names
        // an expert to neither; its slot is not pending, and calls read it as any other. Without
        // the lock such an expert could lose its slot and come back from the artifact's files at
        // every later miss. `stranded`: experts hotter than the first one host memory holds that
        // found no slot, so they are in neither (the pinning assumed a larger cache than this).
        std::size_t locked = 0, placed = 0, stranded = 0;
        bool before_host = true;
        for (const auto& [count, li, e] : ranked) {
            const auto& blobs = p.layers[li].source.experts[std::size_t(e)];
            const bool in_host = std::none_of(
                blobs.begin(), blobs.end(), [](const ExpertBlob& blob) { return blob.pinned == nullptr; });
            if (in_host) { before_host = false; }
            if (p.layers[li].slot_of[std::size_t(e)] < 0) {
                stranded += before_host && !in_host;
                continue;
            }
            ++placed;
            if (!in_host) {
                p.tier->set(li, e, ExpertTier::State::Pending);
                ++locked;
            }
        }
        // Read-only sanity: the global profile ranking needs no Basalt kLayerSlotWeights table.
        // Show where its locked and cached slots actually landed, once for this prime/validation.
        std::vector<std::uint32_t> locked_pools(p.pools.size(), 0);
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            std::size_t locked_here = 0;
            for (std::size_t e = 0; e < p.layers[li].slot_of.size(); ++e) {
                const auto slot = p.layers[li].slot_of[e];
                if (slot >= 0 &&
                    p.tier->state(li, std::int32_t(e)) == ExpertTier::State::Pending) {
                    ++locked_here;
                    ++locked_pools[p.slots[std::size_t(slot)].pool];
                }
            }
            std::fprintf(stderr, "expert delivery: layer %zu locked %zu cached %u\n", li,
                         locked_here, p.layers[li].cached);
        }
        std::uint64_t locked_bytes = 0;
        for (std::size_t pool = 0; pool < p.pools.size(); ++pool) {
            locked_bytes += p.backing(p.pools[pool], locked_pools[pool]);
        }
        p.allocation.locked_bytes = locked_bytes;
        p.allocation.locked_slots = static_cast<std::uint32_t>(locked);
        std::fprintf(stderr, "expert delivery: locked %zu of %zu profile experts in the cache\n",
                     locked, placed);
        if (stranded != 0) {
            std::fprintf(stderr,
                         "expert delivery: WARNING %zu hot experts are in neither the cache nor "
                         "host memory\n",
                         stranded);
        }
        p.fxs_log_residency();
    }
    p.counters = p.counters + delta;
    p.replay_prime_snapshot();
}

void ExpertDelivery::preload_ranks(std::span<ExpertDelivery* const> ranks) {
    std::vector<std::exception_ptr> failures(ranks.size());
    {
        std::vector<std::jthread> workers;
        workers.reserve(ranks.size());
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            auto* target       = ranks[r];
            const auto earlier = ranks.first(r);
            if (!target || std::find(earlier.begin(), earlier.end(), target) != earlier.end() ||
                !target->impl_->can_preload_all()) {
                continue;
            }
            workers.emplace_back([target, r, &failures] {
                try {
                    (void)target->preload_all();
                } catch (...) { failures[r] = std::current_exception(); }
            });
        }
    }
    for (const auto& failure : failures) {
        if (failure) { std::rethrow_exception(failure); }
    }
}

bool ExpertDelivery::preload_all() {
    auto& p = *impl_;
    if (p.all_resident) { return true; }
    if (!p.can_preload_all()) { return false; }
    DeviceBinding bind(p.rank.device);
    invalidate();
    try {
        std::lock_guard lock(p.mutex);
        ExpertDeliveryStats delta;
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            auto& layer = p.layers[li];
            auto& free  = p.pool_of(li).free;
            for (std::size_t e = 0; e < layer.source.experts.size(); ++e) {
                const auto s = free.back();
                free.pop_back();
                p.occupy(s, li, std::int32_t(e), false);
                const auto& blobs = layer.source.experts[e];
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    p.add_piece(p.slot_blob(s, b), blobs[b],
                                Impl::tier_key_of(li, std::int32_t(e), b));
                    p.slot_written(s, b, blobs[b].bytes);
                }
                p.point_slot(li, std::int32_t(e), s);
                ++delta.admissions;
            }
            // Bound staging by one layer. Publish the tables only after every read succeeded.
            p.flush_pieces(delta, p.copies);
        }
        p.upload_tables();
        p.finish(p.copies);
        p.set_free();
        p.counters     = p.counters + delta;
        p.all_resident = true;
    } catch (...) {
        // A late short read may leave copies in flight and a partially occupied host mirror.
        p.discard_transfers();
        invalidate(); // drains submitted copies before clearing the tables and freeing the slots
        if (p.copy_kernel) { p.call_queue->restart(); }
        throw;
    }
    return true;
}

bool ExpertDelivery::fully_resident() const noexcept { return impl_->all_resident; }

std::vector<std::vector<std::uint64_t>> ExpertDelivery::totals() const {
    std::lock_guard lock(impl_->mutex);
    std::vector<std::vector<std::uint64_t>> out;
    for (const auto& layer : impl_->layers) { out.push_back(layer.total); }
    return out;
}

std::uint64_t ExpertDelivery::shrink_cache(std::uint64_t bytes) {
    auto& p = *impl_;
    if (!p.options.elastic) { throw std::logic_error("expert delivery: the cache is not elastic"); }
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    drain();
    DeviceBinding bind(p.rank.device);
    std::lock_guard lock(p.mutex);
    std::uint64_t freed = 0;
    if (bytes && p.rans_tier.growable && p.rans_tier.growable.mapped_bytes()) {
        // The compressed tier is a victim cache: dropping it whole costs later misses
        // their bus copy, never correctness, and frees granules in one step.
        freed = p.rans_tier.growable.mapped_bytes();
        p.tier_directory.clear();
        p.tier_arena.clear();
        p.tier_blobs.store(0, std::memory_order_relaxed);
        p.tier_experts.store(0, std::memory_order_relaxed);
        p.tier_unique.store(0, std::memory_order_relaxed);
        p.rans_tier.growable.unmap(0, p.rans_tier.growable.bytes());
        p.rans_tier.bytes = 0;
        p.allocation.compressed_bytes = 0;
        std::fprintf(stderr, "expert delivery: NMR1 compressed tier dropped (%.0f MiB)\n",
                     double(freed) / 1048576);
        if (freed >= bytes) { return freed; }
    }
    return freed + p.shrink(bytes - freed);
}

std::uint64_t ExpertDelivery::grow_cache() {
    auto& p = *impl_;
    if (!p.options.elastic) { throw std::logic_error("expert delivery: the cache is not elastic"); }
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    drain();
    DeviceBinding bind(p.rank.device);
    std::lock_guard lock(p.mutex);
    std::uint64_t grew = p.grow();
    (void)grew;
    if (p.options.fxs) {
        p.fxs_lend_and_start_rehydrate_locked(/*include_lent=*/true);
    }
    if (p.rans_tier.growable &&
        p.rans_tier.growable.mapped_bytes() < p.tier_arena.capacity()) {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t granule = p.rans_tier.growable.granule();
        const std::uint64_t mapped  = p.rans_tier.growable.mapped_bytes();
        const std::uint64_t room =
            free > p.options.keep_free_bytes
                ? std::min(p.tier_arena.capacity() - mapped,
                           (free - p.options.keep_free_bytes) / granule * granule)
                : 0;
        if (room && p.rans_tier.growable.map(mapped, room)) {
            p.rans_tier.bytes = mapped + room;
            p.allocation.compressed_bytes = p.rans_tier.growable.mapped_bytes();
            grew += room;
            std::fprintf(stderr, "expert delivery: NMR1 compressed tier %.0f MiB mapped\n",
                         double(p.allocation.compressed_bytes) / 1048576);
        }
    }
    return grew;
}

void ExpertDelivery::set_keep_free_bytes(std::uint64_t bytes) {
    std::lock_guard lock(impl_->mutex);
    impl_->options.keep_free_bytes = bytes;
}

std::string ExpertDelivery::cpu_description() const {
    if (!impl_->pool) { return {}; }
    return std::to_string(impl_->pool->threads()) +
           (impl_->pool->pinned() ? " pinned threads" : " threads");
}

bool ExpertDelivery::lookahead_enabled() const noexcept { return impl_->la_enabled; }
bool ExpertDelivery::lookahead_wants_pre2() const noexcept { return impl_->la_enabled && impl_->la_nvme_k_pre2 > 0; }
void ExpertDelivery::kick_lookahead() noexcept {
    if (impl_ && impl_->unified_async_io) {
        impl_->kick_la_pending.store(true, std::memory_order_release);
    }
}
ExpertLookaheadRing* ExpertDelivery::lookahead_ring_device() const noexcept { return impl_->la_ring_dev; }
std::uint32_t* ExpertDelivery::lookahead_seq_device() const noexcept {
    return static_cast<std::uint32_t*>(impl_->d_la_seq.p);
}

std::uint32_t ExpertDelivery::mini_bank_slots() const noexcept {
    return impl_->mini_bank_cap;
}

void ExpertDelivery::sweep_prepare(cudaStream_t compute_stream, bool need_full_banks) {
    auto& p = *impl_;
    if (p.mini_bank_cap == 0) { return; }
    p.replay_context("sweep_prepare", 0, 0, need_full_banks ? 1 : 0);
    p.replay_capacity("sweep_prepare_begin", 0, 0, need_full_banks ? 1 : 0);
    drain();
    DeviceBinding bind(p.rank.device);
    ExpertDeliveryStats delta{};
    p.record_pending_demotes();
    p.poll_demotes(/*wait_all=*/true);
    p.land(false);
    if (p.la_enabled) { p.clear_gpu_prefetch(); p.serve_cur_li.store(-1, std::memory_order_release); }
    if (p.decode_scratch_mode) { p.clear_scratch(); }
    bool any_reclaimed = false;
    for (std::size_t k = 0; k < p.bank_lent.size(); ++k) {
        if (p.bank_lent[k]) {
            p.reclaim_bank(int(k), delta);
            any_reclaimed = true;
        }
    }
    CUDA_CHECK(cudaEventRecord(p.sweep_compute_ev, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(p.copies, p.sweep_compute_ev, 0));
    if (p.bank1_elastic && p.banks.size() >= 2 && p.banks[1].growable) {
        if (need_full_banks) {
            if (p.banks[1].growable.mapped_bytes() < p.banks[1].bytes) {
                std::lock_guard lock(p.mutex);
                // The bank is charged here and only here (core/prompt_span_budget.h, map_bank):
                // against the free memory the device has now, after the sweep's own buffers exist,
                // with the cache asked once for the shortfall and keep_free_bytes never spent. The
                // physical need is the bank rounded up to the region's granule.
                struct BankDevice {
                    Impl& p;
                    std::uint64_t need;
                    std::uint64_t free_bytes() const {
                        std::size_t free_b = 0, total_b = 0;
                        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                        return free_b;
                    }
                    std::uint64_t cache_bytes() const { return p.cache.growable.mapped_bytes(); }
                    std::uint64_t reclaim(std::uint64_t bytes) { return p.shrink(bytes); }
                    bool map() { return p.banks[1].growable.map(0, need); }
                };
                const std::uint64_t granule = p.banks[1].growable.granule();
                const std::uint64_t need    = hy4_span::round_to(p.banks[1].bytes, granule);
                BankDevice dev{p, p.banks[1].bytes};
                const auto outcome =
                    hy4_span::map_bank(dev, need, p.options.keep_free_bytes, p.beside_banks,
                                       p.bank_refused);
                if (outcome == hy4_span::BankOutcome::Mapped) {
                    p.allocation.bank_bytes =
                        p.banks[0].backing_bytes() + p.banks[1].backing_bytes();
                    p.active_sweep_split_bank0 = false;
                    p.active_sweep_cap = p.mini_bank_cap;
                } else {
                    if (outcome != hy4_span::BankOutcome::Waited) {
                        std::fprintf(stderr,
                                     "expert delivery: the second mini-bank (%.0f MiB) could not be "
                                     "mapped (%s); the sweep runs on half of bank 0\n",
                                     double(need) / 1048576,
                                     outcome == hy4_span::BankOutcome::Short
                                         ? "the cache gave back less than asked"
                                         : "refused by the device");
                    }
                    // A reclaim that did not end in a bank leaves the cache smaller for nothing:
                    // take the memory back at once (sweep_finish regrows only a sweep that mapped
                    // the bank). grow() keeps keep_free_bytes free, so the sweep's own buffers,
                    // already allocated, are untouched.
                    if (outcome == hy4_span::BankOutcome::Short ||
                        outcome == hy4_span::BankOutcome::Refused) {
                        (void)p.grow();
                    }
                    p.active_sweep_split_bank0 = true;
                    p.active_sweep_cap = std::max<std::uint32_t>(1U, p.mini_bank_cap / 2U);
                }
            } else {
                p.active_sweep_split_bank0 = false;
                p.active_sweep_cap = p.mini_bank_cap;
            }
        } else {
            p.active_sweep_split_bank0 = true;
            p.active_sweep_cap = std::max<std::uint32_t>(1U, p.mini_bank_cap / 2U);
        }
    } else {
        p.active_sweep_split_bank0 = false;
        p.active_sweep_cap = p.mini_bank_cap;
    }
    if (any_reclaimed && p.ranges_dirty) {
        p.transfer(p.copies, p.lent_ranges.p, p.host_ranges->data(), p.host_ranges->size(),
                   cudaMemcpyHostToDevice);
        p.ranges_dirty = false;
    }
    p.upload_tables();
    p.finish(p.copies);
    for (std::size_t k = 0; k < p.bank_state.size(); ++k) {
        p.bank_state[k].layer = -1;
        std::fill(p.bank_state[k].valid.begin(), p.bank_state[k].valid.end(), 0);
        p.sweep_ready_recorded[k] = false;
    }
    {
        std::lock_guard lock(p.mutex);
        p.counters = p.counters + delta;
    }
    p.replay_capacity("sweep_prepare_end", 0, 0, need_full_banks ? 1 : 0);
}

void ExpertDelivery::sweep_plan_layer(std::size_t li, const std::int32_t* ids_host,
                                      std::size_t num_ids,
                                      std::vector<std::int32_t>& out_resident_mask,
                                      std::vector<std::vector<std::int32_t>>& out_chunks,
                                      Phase phase) {
    auto& p = *impl_;
    p.replay_route_call_id_ = 0;
    p.replay_context("sweep_plan", 0, static_cast<std::uint32_t>(li), static_cast<std::uint8_t>(phase));
    p.replay_capacity("sweep_plan_begin", 0, static_cast<std::uint32_t>(li),
                      static_cast<std::uint8_t>(phase));
    if (p.host_cache) {
        // lookup() and stage_commit() mark the current epoch non-evictable. Rotating
        // per chunk exposed the *other* bank's RAM to stage_begin() before its copy
        // finished. Keep one epoch per layer, preserving ping-pong within that layer.
        for (std::size_t k = 0; k < p.sweep_ready_recorded.size(); ++k) {
            if (p.sweep_ready_recorded[k]) {
                CUDA_CHECK(ninfer::wait_for_event(p.sweep_bank_ready[k]));
                p.sweep_ready_recorded[k] = false;
            }
        }
        p.host_cache->begin_epoch();
    }
    p.last_sweep_speculative.store(phase == Phase::Speculative, std::memory_order_release);
    p.last_sweep_decode.store(phase == Phase::Decode, std::memory_order_release);
    const auto& layer = p.layers.at(li);
    const std::size_t E = layer.source.experts.size();
    std::vector<std::uint32_t> pcounts(E, 0);
    std::vector<std::uint8_t> needed(E, 0);
    for (std::size_t i = 0; i < num_ids; ++i) {
        const std::int32_t e = ids_host[i];
        if (e >= 0 && std::size_t(e) < E) {
            needed[std::size_t(e)] = 1;
            ++pcounts[std::size_t(e)];
        }
    }
    const bool isolate = p.tier &&
        p.tier->options().prompt_policy == ExpertTierOptions::PromptPolicy::Isolate;
    if (phase == Phase::Speculative && isolate) {
        // The mini-bank path bypasses begin(), but its host IDs are already available here. Journal
        // them directly; a valid verification sweep must report every layer and every pair.
        std::lock_guard lock(p.mutex);
        if (!p.tier->spec_open()) {
            p.tier->spec_unjournaled();
            throw std::logic_error("expert delivery: speculative sweep without an open journal");
        }
        p.tier->spec_route_layer(li, std::span<const std::int32_t>(ids_host, num_ids));
        if (!p.tier->spec_open()) {
            throw std::logic_error("expert delivery: malformed speculative sweep record");
        }
    } else if (phase == Phase::Decode && isolate) {
        // Sweep API is the wide/layer-major path. Tagged wide Decode remains M4's physical-only
        // behavior and is counted explicitly; it is never reclassified as a prompt observation.
        std::lock_guard lock(p.mutex);
        p.tier->note_wide_decode_skipped();
    } else if (!p.options.fxs && p.options.top_k != 0 && p.tier && p.pool_of(li).count != 0 &&
               (p.tier->options().prompt_policy != ExpertTierOptions::PromptPolicy::Isolate ||
                p.prompting)) {
        // Auto and explicit Prefill retain the existing bracketed transient-prompt behavior.
        std::lock_guard lock(p.mutex);
        p.tier->prompt(li, pcounts, float(p.options.top_k));
    }
    out_resident_mask.assign(E, 0);
    std::vector<std::int32_t> ram_hits;
    std::vector<std::int32_t> nvme_misses;
    ram_hits.reserve(E);
    nvme_misses.reserve(E);
    ExpertDeliveryStats delta{};
    delta.requests = 1;
    delta.pairs = num_ids;
    for (std::size_t e = 0; e < E; ++e) {
        if (!needed[e]) { continue; }
        ++delta.routes;
        const std::int32_t s = layer.slot_of[e];
        if (s >= 0 && !p.slots[std::size_t(s)].pending) {
            out_resident_mask[e] = 1;
            ++delta.hits;
        } else {
            ++delta.misses;
            if (p.expert_in_host_ram(li, std::int32_t(e))) {
                ++delta.ram_miss_count;
                ram_hits.push_back(std::int32_t(e));
            } else {
                ++delta.file_miss_count;
                nvme_misses.push_back(std::int32_t(e));
            }
        }
    }
    for (std::size_t i = 0; i < num_ids; ++i) {
        const std::int32_t e = ids_host[i];
        if (e >= 0 && std::size_t(e) < E && out_resident_mask[std::size_t(e)]) {
            ++delta.pair_hits;
        }
    }
    if (p.options.trace && p.options.trace->v3()) {
        // T6: the sweep plan routes every prompt row of this layer; the chunk loads that follow
        // are separate call records with bytes only.
        const unsigned k = p.options.top_k;
        RouteTrace::Call call;
        call.layer        = std::uint32_t(li);
        call.pairs        = std::uint32_t(num_ids);
        call.routes       = delta.routes;
        call.hits         = delta.hits;
        call.ram          = delta.ram_miss_count;
        call.file         = delta.file_miss_count;
        call.slots        = 0;
        call.flags        = route_trace_v3::kCallSweep;
        const std::uint32_t index = p.options.trace->call(call);
        p.replay_route_call_id_ = index;
        for (std::size_t i = 0; i + k <= num_ids; i += k) {
            unsigned hits = 0, file = 0;
            for (unsigned j = 0; j < k; ++j) {
                const std::int32_t e = ids_host[i + j];
                if (e < 0 || std::size_t(e) >= E) { p.options.trace->dropped(); break; }
                if (out_resident_mask[std::size_t(e)]) hits |= 1u << j;
                if (!p.expert_in_host_ram(li, e)) file |= 1u << j;
            }
            p.options.trace->route(index, std::uint32_t(i / k), {ids_host + i, k}, hits, file, 1.0F);
        }
    }
    {
        std::lock_guard lock(p.mutex);
        p.counters = p.counters + delta;
    }

    out_chunks.clear();
    const std::size_t total_miss = ram_hits.size() + nvme_misses.size();
    const std::size_t cap = std::max<std::size_t>(1, p.active_sweep_cap ? p.active_sweep_cap : p.mini_bank_cap);
    const std::size_t n_chunks = total_miss ? (total_miss + cap - 1) / cap : 0;
    const auto replay_plan = [&]() noexcept {
        if (!p.replay_) { return; }
        p.replay_->event(replay_capture::kSweepPlan, p.replay_route_call_id_,
                         static_cast<std::uint32_t>(li), static_cast<std::uint8_t>(phase),
                         {replay_capture::Field::U("routes", delta.routes),
                          replay_capture::Field::U("hits", delta.hits),
                          replay_capture::Field::U("ram", delta.ram_miss_count),
                          replay_capture::Field::U("file", delta.file_miss_count),
                          replay_capture::Field::U("total_miss", total_miss),
                          replay_capture::Field::U("cap", cap),
                          replay_capture::Field::U("n_chunks", n_chunks),
                          replay_capture::Field::B("ram_hits", ram_hits.data(),
                                                   ram_hits.size() * sizeof(ram_hits.front())),
                          replay_capture::Field::B("nvme_misses", nvme_misses.data(),
                                                   nvme_misses.size() * sizeof(nvme_misses.front()))});
        p.replay_capacity("sweep_plan_end", p.replay_route_call_id_,
                          static_cast<std::uint32_t>(li), static_cast<std::uint8_t>(phase));
    };
    if (total_miss == 0) {
        replay_plan();
        return;
    }
    out_chunks.resize(n_chunks);
    for (std::size_t c = 0; c < n_chunks; ++c) { out_chunks[c].reserve(cap); }
    std::size_t cursor = 0;
    for (const auto e : ram_hits) {
        out_chunks[cursor++ % n_chunks].push_back(e);
    }
    for (const auto e : nvme_misses) {
        out_chunks[cursor++ % n_chunks].push_back(e);
    }
    replay_plan();
}

const void* const* ExpertDelivery::sweep_load_chunk(std::size_t li, int bank_idx,
                                                    std::span<const std::int32_t> chunk_experts,
                                                    cudaEvent_t prev_bank_compute_done,
                                                    cudaEvent_t& out_bank_ready,
                                                    bool admit_host) {
    auto& p = *impl_;
    const auto started = std::chrono::steady_clock::now();
    DeviceBinding bind(p.rank.device);
    const int k = bank_idx % int(p.banks.size());
    const auto& layer = p.layers.at(li);
    const std::size_t n = layer.source.experts.size();
    p.replay_route_call_id_ = 0;
    p.replay_context("sweep_chunk", 0, static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(k));
    p.replay_capacity("chunk_begin", 0, static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(k));

    if (p.sweep_ready_recorded[std::size_t(k)]) {
        CUDA_CHECK(ninfer::wait_for_event(p.sweep_bank_ready[std::size_t(k)]));
    }
    if (prev_bank_compute_done != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(p.copies, prev_bank_compute_done, 0));
    }
    if (p.copy_kernel && p.call_queue) {
        p.call_queue->restart_if_idle();
    }

    auto** htbl = static_cast<const void**>(p.sweep_host_tables[std::size_t(k)]->data());
    std::memset(htbl, 0, layer.table_bytes);

    // The layer owns both banks' HostTier sources until their H2Ds have landed.
    ExpertDeliveryStats delta{};
    p.pieces.clear();
    p.zeroes.clear();
    p.serve_host_demotes.clear();
    p.cold_demand = false;
    p.call_wide = true;
    p.share_reads = nullptr;

    auto* bank_base = p.active_sweep_split_bank0
        ? static_cast<std::byte*>(p.banks[0].p) +
              std::size_t(k) * std::size_t(p.active_sweep_cap) * p.slot_bytes
        : static_cast<std::byte*>(p.banks[std::size_t(k)].p);
    for (std::size_t idx = 0; idx < chunk_experts.size(); ++idx) {
        const std::int32_t e = chunk_experts[idx];
        std::byte* slot_base = bank_base + idx * p.slot_bytes;
        for (std::size_t a = 0; a < layer.source.aliases.size(); ++a) {
            const auto alias = layer.source.aliases[a];
            htbl[a * n + std::size_t(e)] = slot_base + p.slot_offset[alias.blob] + alias.offset;
        }
        p.compact_tails(slot_base, li, e);
        p.add_expert_pieces(li, e,
                            [&](std::size_t b) { return slot_base + p.slot_offset[b]; },
                            admit_host && !p.host_prefill_bypass);
    }

    p.flush_pieces(delta, p.copies);
    p.transfer(p.copies, p.sweep_dev_tables[std::size_t(k)].p, htbl, layer.table_bytes,
               cudaMemcpyHostToDevice);
    p.record(p.sweep_bank_ready[std::size_t(k)], p.copies);
    p.sweep_ready_recorded[std::size_t(k)] = true;
    out_bank_ready = p.sweep_bank_ready[std::size_t(k)];

    delta.miss_read_bytes = delta.read_bytes;
    delta.serve_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    delta.service_seconds = delta.serve_seconds;
    if (p.options.trace && p.options.trace->v3()) {
        // T6: the chunk's submitted bytes; it routes nothing of its own.
        RouteTrace::Call call;
        call.layer        = std::uint32_t(li);
        call.service_ns   = std::uint64_t(delta.service_seconds * 1e9);
        call.copied_bytes = delta.copied_bytes;
        call.read_bytes   = delta.read_bytes;
        call.flags        = std::uint8_t(route_trace_v3::kCallSweep | route_trace_v3::kCallChunk);
        p.replay_route_call_id_ = p.options.trace->call(call);
    }
    {
        std::lock_guard lock(p.mutex);
        p.counters = p.counters + delta;
    }
    if (p.replay_) {
        p.replay_->event(replay_capture::kChunk, p.replay_route_call_id_,
                         static_cast<std::uint32_t>(li), static_cast<std::uint32_t>(k),
                         {replay_capture::Field::I("bank_idx", bank_idx),
                          replay_capture::Field::Bool("admit_host", admit_host),
                          replay_capture::Field::U("experts", chunk_experts.size()),
                          replay_capture::Field::B("ids", chunk_experts.data(),
                                                   chunk_experts.size() * sizeof(chunk_experts.front())),
                          replay_capture::Field::U("copied_bytes", delta.copied_bytes),
                          replay_capture::Field::U("read_bytes", delta.read_bytes),
                          replay_capture::Field::F("service_seconds", delta.service_seconds)});
    }
    p.replay_capacity("chunk_end", p.replay_route_call_id_, static_cast<std::uint32_t>(li),
                      static_cast<std::uint32_t>(k));
    return static_cast<const void* const*>(p.sweep_dev_tables[std::size_t(k)].p);
}

void ExpertDelivery::sweep_finish(cudaStream_t compute_stream) {
    auto& p = *impl_;
    if (p.mini_bank_cap == 0) { return; }
    p.replay_context("sweep_finish", 0, 0, 0);
    p.replay_capacity("sweep_finish_begin", 0, 0, 0);
    DeviceBinding bind(p.rank.device);
    CUDA_CHECK(cudaEventRecord(p.sweep_compute_ev, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(p.copies, p.sweep_compute_ev, 0));
    if (p.bank1_elastic && p.banks.size() >= 2 && p.banks[1].growable &&
        p.banks[1].growable.mapped_bytes() > 0) {
        p.finish(p.copies);
        CUDA_CHECK(ninfer::wait_for_stream(compute_stream));
        std::lock_guard lock(p.mutex);
        p.banks[1].growable.unmap(0, p.banks[1].growable.bytes());
        p.allocation.bank_bytes = p.banks[0].backing_bytes();
        (void)p.grow();
    } else if (p.host_cache || (p.copy_kernel && p.call_queue)) {
        // A following narrow request may advance the epoch before another sweep.
        p.finish(p.copies);
    }
    p.active_sweep_split_bank0 = false;
    p.active_sweep_cap = p.mini_bank_cap;
    p.quiet_passes = 2;
    p.last_narrow = -1;
    p.replay_capacity("sweep_finish_end", 0, 0, 0);
}

} // namespace ninfer
