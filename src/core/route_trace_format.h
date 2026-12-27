#pragma once

// RouteTrace V3 record layout, schema revision 4 (tools/hy4_t6/routetrace.py decodes it).
// Header-only so the writer, its host tests and any reader share one definition.
//
// Every record is 64 bytes, little-endian:
//   u16 magic (kMagic) | u8 kind | u8 flags | u32 seq | 52 payload bytes | u32 crc32
// `seq` counts every record the writer emitted, from 0 for the header, one apart: a gap is a lost
// record, a repeat or a step back is a reordering. The CRC-32 (IEEE) covers bytes 0..59. A file
// ends with exactly one Footer; a file without one was truncated. V1 (24-byte activity and
// 64-byte route/step records, Mistral 5) and the M4 V2 kind 13/14 framing are unchanged and are
// not written in a V3 file. kVersion is 4 (not 3): revision 3 drafts are never read as revision 4.
//
// Revision 4 join and completeness invariants:
// - Steps never overlap on the engine thread: StepBegin(s) precedes StepEnd(s) and both carry the
//   same resolved `phase` and `rows`. StepBegin.base_sequence is the highest handshake delivery
//   sequence already served before this step opened; a step's non-sweep Call records have exactly
//   the sequences [base_sequence + 1 .. base_sequence + count].
// - CallPayload.call_id is a capture-unique id (1, 2, ...), never reused. RoutePayload carries that
//   `call_id` and the same `step`, so a route row joins its Call by identity, never by file
//   adjacency or host timing. A Call may appear before or after its step's other records, but a
//   producer that emits Calls for a closed step must have stamped its explicit owning `step`.
// - Non-sweep calls (from ExpertDelivery::serve()) carry `sequence` = handshake request sequence
//   (> 0) and `pass` = (sequence - base_sequence - 1) / layers; within one pass (sorted by
//   `sequence`) layers are exactly 0..layers-1 in order and `pairs` is uniform and a multiple of
//   top_k. Each Call has `pairs / top_k` route rows with distinct row indices in [0, pairs/top_k).
// - Sweep calls (`kCallSweep` set) come from the engine thread (`sweep_plan_layer` and
//   `sweep_load_chunk`) and carry `sequence` = 0. Plans (`!kCallChunk`) form sweep passes in
//   ascending `layer` order within each `pass` value (pass indices 0..n-1 contiguous); chunk calls
//   (`kCallChunk` set, with `kCallSweep`) carry `pairs == 0`, no route rows, and `(pass, layer)`
//   matching a plan of that pass. A sweep pass's layer set is a non-empty increasing subsequence of
//   0..layers-1 (prefill_sweep's KV-only last-layer skip is therefore valid, as are its smaller
//   `logit_rows` last-layer pairs).
// - Phases (computed by the producer from what actually ran, never guessed before begin_prefill):
//     Decode, Verify, Control: exactly one pass (body pass width == StepEnd.width).
//     Prefill, PromptTail, Branch: at least one pass (multi-forward prefill/branch reads allowed);
//       per-pass width and completeness rules above hold for every pass.
//     Warmup: zero or more valid passes (delivery prime/capture warm-up may run no forwards).
//     Deferred, Idle: no Call records (deferred-only sampling, empty or cancelled-before-forward
//       steps, or `worked == false`). Phase Unknown never appears in a Complete capture.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ninfer::route_trace_v3 {

inline constexpr std::uint16_t kMagic       = 0x3352; // "R3"
inline constexpr std::uint32_t kVersion     = 4;
inline constexpr std::size_t kRecordBytes   = 64;
inline constexpr std::size_t kPayloadBytes  = 52;
inline constexpr std::uint32_t kMaxRouteIds = 16;

enum class Kind : std::uint8_t {
    Header    = 1,
    StepBegin = 2,
    StepEnd   = 3,
    Call      = 4,
    Route     = 5,
    Activity  = 6,
    Wait      = 7,
    Request   = 8,
    Stream    = 9,
    Clock     = 10,
    Footer    = 15,
};

// What a step ran. Tagged by the engine where it decides, never inferred from widths.
enum class Phase : std::uint8_t {
    Unknown     = 0,
    Warmup      = 1, // Executor::warm_up and graph capture
    Prefill     = 2, // prompt prefill forward(s) that do not finish a prompt tail alone
    PromptTail  = 3, // prompt prefill forward(s) that reach the prompt's end
    Decode      = 4, // plain decode of one token per row
    Verify      = 5, // speculative round: anchor + drafts verified at width w
    Control     = 6, // a forced control span (thinking close) fed as one forward
    Deferred    = 7, // sampling deferred for a grammar mask (or no forward ran), no forward
    Idle        = 8, // step() found nothing to run (worked == false)
    Branch      = 9, // branch-read forward pass(es) (branch_step chunk or branch_pass)
};

// Call flags (record header `flags` byte).
// Rev 4: a 10,240-row sweep has 163,840 pairs. Store bits 16..18 in formerly
// unused Call flag bits 4..6. Small records keep exactly their prior wire representation.
inline constexpr std::uint8_t kCallPairHigh = 0x70;
inline constexpr std::uint8_t kCallWide  = 1; // the delivery treated the call as wide
inline constexpr std::uint8_t kCallSweep = 2; // a sweep plan or chunk load (host thread, no serve())
inline constexpr std::uint8_t kCallCpu   = 4; // the call carried CPU operands
inline constexpr std::uint8_t kCallChunk = 8; // a mini-bank chunk load: bytes only, no routes
// 0x80: producer could not attribute the Call/Route/Wait to an explicit step (reader rejects).

// Activity classes (CUPTI kernel and memory records).
enum class ActivityClass : std::uint8_t {
    Kernel           = 1,
    WaitKernel       = 2, // device readiness wait on prepared/published (`wait_phase`)
    MemcpyH2D        = 3,
    MemcpyD2H        = 4,
    MemcpyD2D        = 5,
    MemcpyOther      = 6,
    Memset           = 7,
    WaitReadyKernel  = 8, // other device readiness wait (`wait_ready_phase`, `wait_published*`)
    WaveWaitKernel   = 9, // T2 wave readiness wait (`wait_wave*`)
    RetireWaitKernel = 10, // release/retirement wait (`retire_request`, `retire_wave*`)
};

// Wait record time domains.
enum class Domain : std::uint8_t {
    HostSteady   = 1, // std::chrono::steady_clock ns (eager host waits)
    GpuGlobal    = 2, // %globaltimer ns read by a device wait (graph replay)
    Cupti        = 3, // cuptiGetTimestamp ns
};

enum class RequestEvent : std::uint8_t { Begin = 1, Finish = 2, Cancel = 3, Fail = 4 };

// Footer status.
enum class Status : std::uint8_t {
    Complete  = 0,
    Dropped   = 1, // CUPTI reported dropped records or a record failed validation
    Overflow  = 2, // the byte bound was reached; later records were not written
    IoError   = 3,
    Aborted   = 4, // engine/delivery failed or aborted, or writer destroyed with step open
};

// Explicit kernel-name classification table for device handshake waits. Both the C++ CUPTI
// callback and the Python reader classify by these names (and the explicit ActivityClass values),
// keeping retire/release waits separate from readiness waits and T2 wave waits separate as a
// sub-kind of readiness.
enum class WaitKind : std::uint8_t { None = 0, Ready = 1, Wave = 2, Retire = 3 };

[[nodiscard]] inline WaitKind classify_wait_kernel_name(const char* name) noexcept {
    if (name == nullptr) { return WaitKind::None; }
    if (std::strstr(name, "retire_wave") != nullptr ||
        std::strstr(name, "retire_request") != nullptr) {
        return WaitKind::Retire;
    }
    if (std::strstr(name, "wait_wave") != nullptr) { return WaitKind::Wave; }
    if (std::strstr(name, "wait_ready_phase") != nullptr ||
        std::strstr(name, "wait_published") != nullptr ||
        std::strstr(name, "wait_phase") != nullptr) {
        return WaitKind::Ready;
    }
    return WaitKind::None;
}

[[nodiscard]] inline ActivityClass activity_class_for_wait(WaitKind kind,
                                                          ActivityClass fallback) noexcept {
    switch (kind) {
        case WaitKind::Ready:  return ActivityClass::WaitKernel;
        case WaitKind::Wave:   return ActivityClass::WaveWaitKernel;
        case WaitKind::Retire: return ActivityClass::RetireWaitKernel;
        case WaitKind::None:   return fallback;
    }
    return fallback;
}

#pragma pack(push, 1)
struct HeaderPayload {
    std::uint32_t version;
    std::uint32_t record_bytes;
    std::uint16_t top_k;
    std::uint16_t layers;
    std::uint16_t experts;
    std::uint8_t clock;      // Domain of record t_ns timestamps (Cupti on Linux+CUPTI)
    std::uint8_t cupti;      // 1 when CUPTI activity is recorded
    std::uint64_t start_ns;  // in `clock` domain
    std::uint64_t limit_bytes;
    std::uint32_t pid;
    std::uint8_t reserved[16];
};
struct StepBeginPayload {
    std::uint32_t step;
    std::uint8_t phase;
    std::uint8_t rows;       // active requests in the step
    std::uint16_t width;     // first known width or 0 (StepEnd.width is authoritative)
    std::uint64_t request;   // the first row's request id (0: none)
    std::uint64_t t_ns;      // in Header.clock domain
    std::uint32_t base_sequence; // highest handshake sequence already served before this step
    std::uint8_t reserved[24];
};
struct StepEndPayload {
    std::uint32_t step;
    std::uint8_t phase;      // always equal to StepBegin.phase
    std::uint8_t rows;
    std::uint16_t width;     // sum of engine-declared forward token widths (0 if none declared)
    std::uint64_t t_ns;      // in Header.clock domain, after the step-close stream barrier
    std::uint16_t proposed;  // draft tokens verified
    std::uint16_t accepted;  // drafts accepted
    std::uint16_t committed; // tokens the sequence kept (anchor + accepted drafts)
    std::uint16_t emitted;   // tokens the output policy took
    std::uint16_t reasoning; // of emitted, reasoning tokens
    std::uint16_t visible;   // of emitted, content tokens
    std::uint16_t control;   // forced control tokens fed
    std::uint16_t calls;     // all Call records in this step (body + sweep plan + chunk)
    std::uint32_t minflt;
    std::uint32_t majflt;
    std::uint8_t reserved[12];
};
struct CallPayload {
    std::uint32_t step;         // owning trace step id
    std::uint32_t call_id;      // capture-unique call id (1, 2, ...); join key for Route records
    std::uint32_t sequence;     // handshake request sequence for serve() calls; 0 for sweep calls
    std::uint32_t service_us;   // service duration in microseconds
    std::uint64_t copied_bytes; // submitted H2D payload (delivery's copied_bytes delta)
    std::uint64_t read_bytes;   // submitted drive reads (delivery's read_bytes delta)
    std::uint16_t layer;        // MoE layer index (0..layers-1)
    std::uint16_t pairs;        // routed (row, slot) pairs = rows * top_k (0 for chunk loads)
    std::uint16_t routes;       // distinct experts
    std::uint16_t hits;         // distinct experts resident on the device
    std::uint16_t ram;          // distinct misses served from host RAM
    std::uint16_t file;         // distinct misses read from drives
    std::uint16_t la_gpu;       // misses served by a lookahead device prefetch
    std::uint16_t la_nvme;      // misses joined to a lookahead drive read (ready + in flight)
    std::uint16_t pass;         // pass index within step (within body calls or within sweep plans)
    std::uint16_t slots;        // device cache slots (clamped to u16)
};
struct RoutePayload {
    std::uint32_t step;
    std::uint32_t call_id;   // matches CallPayload.call_id (not a per-step index)
    std::uint16_t row;       // row index within this call (0..pairs/top_k - 1)
    std::uint16_t count;     // ids present (top_k)
    std::uint16_t ids[kMaxRouteIds];
    std::uint16_t hit_mask;  // bit j: ids[j] was resident when the call was split
    std::uint16_t file_mask; // bit j: ids[j] lives on a drive
    float ratio;             // tier cost ratio
};
struct ActivityPayload {
    std::uint8_t cls;
    std::uint8_t reserved0[3];
    std::uint32_t stream;
    std::uint32_t correlation;
    std::uint32_t graph;
    std::uint64_t graph_node;
    std::uint64_t start;
    std::uint64_t end;
    std::uint64_t bytes;
    std::uint32_t name_hash; // FNV-1a 32 of the kernel name (0 for memory records)
};
struct WaitPayload {
    std::uint32_t step;      // resolved from `sequence`, never from ambient open-step state
    std::uint32_t sequence;  // handshake request sequence
    std::uint16_t layer;
    std::uint8_t domain;
    std::uint8_t reserved0;
    std::uint32_t lost;      // device stamps overwritten before the host read them
    std::uint64_t enter;     // in `domain`
    std::uint64_t exit;
    std::uint8_t reserved[20];
};
struct RequestPayload {
    std::uint64_t request;
    std::uint8_t event;
    std::uint8_t finish;     // FinishReason value at Finish
    std::uint16_t reserved0;
    std::uint32_t prompt_tokens;
    std::uint32_t reused_tokens;
    std::uint32_t generated;
    std::uint32_t reasoning;
    std::uint64_t t_ns;
    std::uint8_t reserved[16];
};
struct StreamPayload {
    std::uint32_t stream;    // CUPTI stream id, or kKernelNameStream for a kernel name
    std::uint32_t name_hash; // FNV-1a 32 of the kernel name (0 for a stream)
    char name[44];
};
struct ClockPayload {
    // One calibration bracket between Header.clock (the reference domain, normally Cupti) and
    // HostSteady (`std::chrono::steady_clock`):
    //   ref_before = ref_clock(); host_before = steady_ns(); host_after = steady_ns();
    //   ref_after = ref_clock();
    // True offset (ref - host) lies in [ref_before - host_after, ref_after - host_before].
    std::uint64_t ref_before;
    std::uint64_t host_before;
    std::uint64_t ref_after;
    std::uint64_t host_after;
    std::uint8_t reserved[20];
};
struct FooterPayload {
    std::uint8_t status;
    std::uint8_t reserved0[3];
    std::uint32_t records;   // records before the footer
    std::uint64_t cupti_dropped;
    std::uint64_t bytes;     // bytes before the footer
    std::uint64_t steps;
    std::uint64_t routes;
    std::uint8_t reserved[12];
};
#pragma pack(pop)

static_assert(sizeof(HeaderPayload) == kPayloadBytes);
static_assert(sizeof(StepBeginPayload) == kPayloadBytes);
static_assert(sizeof(StepEndPayload) == kPayloadBytes);
static_assert(sizeof(CallPayload) == kPayloadBytes);
static_assert(sizeof(RoutePayload) == kPayloadBytes);
static_assert(sizeof(ActivityPayload) == kPayloadBytes);
static_assert(sizeof(WaitPayload) == kPayloadBytes);
static_assert(sizeof(RequestPayload) == kPayloadBytes);
static_assert(sizeof(StreamPayload) == kPayloadBytes);
static_assert(sizeof(ClockPayload) == kPayloadBytes);
static_assert(sizeof(FooterPayload) == kPayloadBytes);

using Record = std::array<std::uint8_t, kRecordBytes>;

[[nodiscard]] inline std::uint32_t crc32(const std::uint8_t* p, std::size_t n) noexcept {
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) { c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u))); }
    }
    return ~c;
}

[[nodiscard]] inline std::uint32_t fnv1a32(const char* s) noexcept {
    std::uint32_t h = 2166136261u;
    for (; s && *s; ++s) { h = (h ^ std::uint8_t(*s)) * 16777619u; }
    return h;
}

// Little-endian hosts only (x86-64, aarch64), as the V1 recorder.
template <class Payload>
[[nodiscard]] inline Record pack(Kind kind, std::uint8_t flags, std::uint32_t seq,
                                 const Payload& payload) noexcept {
    static_assert(sizeof(Payload) == kPayloadBytes);
    Record r{};
    const std::uint16_t magic = kMagic;
    std::memcpy(r.data(), &magic, 2);
    r[2] = std::uint8_t(kind);
    r[3] = flags;
    std::memcpy(r.data() + 4, &seq, 4);
    std::memcpy(r.data() + 8, &payload, kPayloadBytes);
    const std::uint32_t c = crc32(r.data(), 60);
    std::memcpy(r.data() + 60, &c, 4);
    return r;
}

} // namespace ninfer::route_trace_v3
