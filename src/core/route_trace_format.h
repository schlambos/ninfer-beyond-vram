#pragma once

// RouteTrace V3 record layout (tools/hy4_evidence/routetrace.py decodes it). Header-only so the
// writer, its host test and any reader share one definition.
//
// Every record is 64 bytes, little-endian:
//   u16 magic (kMagic) | u8 kind | u8 flags | u32 seq | 52 payload bytes | u32 crc32
// `seq` counts every record the writer emitted, from 0 for the header, one apart: a gap is a lost
// record, a repeat or a step back is a reordering. The CRC-32 (IEEE) covers bytes 0..59. A file
// ends with exactly one Footer; a file without one was truncated. V1 (24-byte activity and
// 64-byte route/step records, Mistral 5) and the M4 V2 kind 13/14 framing are unchanged and are
// not written in a V3 file.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ninfer::route_trace_v3 {

inline constexpr std::uint16_t kMagic       = 0x3352; // "R3"
inline constexpr std::uint32_t kVersion     = 3;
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
    Prefill     = 2, // a prompt step that is not the prompt's last
    PromptTail  = 3, // the prompt step that produces the first token's logits
    Decode      = 4, // plain decode of one token per row
    Verify      = 5, // speculative round: anchor + drafts verified at width w
    Control     = 6, // a forced control span (thinking close) fed as one forward
    Deferred    = 7, // a sample deferred for a grammar mask, no forward
    Idle        = 8,
};

// Call flags.
inline constexpr std::uint8_t kCallWide  = 1; // the delivery treated the call as wide
inline constexpr std::uint8_t kCallSweep = 2; // a mini-bank prefill sweep plan (no serve())
inline constexpr std::uint8_t kCallCpu   = 4; // the call carried CPU operands
inline constexpr std::uint8_t kCallChunk = 8; // a mini-bank chunk load: bytes only, no routes

// Activity classes (CUPTI kernel and memory records).
enum class ActivityClass : std::uint8_t {
    Kernel     = 1,
    WaitKernel = 2, // a kernel whose name marks a host-handshake device wait
    MemcpyH2D  = 3,
    MemcpyD2H  = 4,
    MemcpyD2D  = 5,
    MemcpyOther = 6,
    Memset     = 7,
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
    Aborted   = 4, // the writer was destroyed while a step was open
};

#pragma pack(push, 1)
struct HeaderPayload {
    std::uint32_t version;
    std::uint32_t record_bytes;
    std::uint16_t top_k;
    std::uint16_t layers;
    std::uint16_t experts;
    std::uint8_t clock;      // Domain of record times (Cupti)
    std::uint8_t cupti;      // 1 when CUPTI activity is recorded
    std::uint64_t start_ns;  // Cupti
    std::uint64_t limit_bytes;
    std::uint32_t pid;
    std::uint8_t reserved[16];
};
struct StepBeginPayload {
    std::uint32_t step;
    std::uint8_t phase;
    std::uint8_t rows;       // requests in the step
    std::uint16_t width;     // tokens the forward ran (0: none yet known)
    std::uint64_t request;   // the first row's request id (0: none)
    std::uint64_t t_ns;
    std::uint8_t reserved[28];
};
struct StepEndPayload {
    std::uint32_t step;
    std::uint8_t phase;
    std::uint8_t rows;
    std::uint16_t width;
    std::uint64_t t_ns;
    std::uint16_t proposed;  // draft tokens verified
    std::uint16_t accepted;  // drafts accepted
    std::uint16_t committed; // tokens the sequence kept (anchor + accepted drafts)
    std::uint16_t emitted;   // tokens the output policy took
    std::uint16_t reasoning; // of emitted, reasoning tokens
    std::uint16_t visible;   // of emitted, content tokens
    std::uint16_t control;   // forced control tokens fed
    std::uint16_t calls;     // delivery Call records in the step
    std::uint32_t minflt;
    std::uint32_t majflt;
    std::uint8_t reserved[12];
};
struct CallPayload {
    std::uint32_t step;
    std::uint32_t call;      // per-step call index
    std::uint16_t layer;
    std::uint16_t pairs;     // routed (row, slot) pairs = rows * top_k
    std::uint16_t routes;    // distinct experts
    std::uint16_t hits;      // distinct experts resident on the device
    std::uint16_t ram;       // distinct misses served from host RAM
    std::uint16_t file;      // distinct misses read from drives
    std::uint16_t la_gpu;    // misses served by a lookahead device prefetch
    std::uint16_t la_nvme;   // misses joined to a lookahead drive read (ready + in flight)
    std::uint32_t slots;     // device cache slots (own + lent)
    std::uint64_t service_ns;
    std::uint64_t copied_bytes; // submitted H2D payload (delivery's copied_bytes delta)
    std::uint64_t read_bytes;   // submitted drive reads (delivery's read_bytes delta)
};
struct RoutePayload {
    std::uint32_t step;
    std::uint32_t call;
    std::uint16_t row;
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
    std::uint32_t step;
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
    // One calibration: a device %globaltimer read bracketed by two Cupti reads.
    std::uint64_t cupti_before;
    std::uint64_t gpu;
    std::uint64_t cupti_after;
    std::uint64_t host_steady;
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
