#pragma once
#include "core/route_trace_format.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer {

// One single-sequence, single-device trace per process (Mistral 5 V1/V2, or Hy4-Flash V3).
//
// Two layouts, chosen at construction:
//   * V1/V2 (Mistral 5): the original 24-byte CUPTI activity records and 64-byte step/route
//     records, with the M4 kind 13/14 framing for top_k > 10. Byte-compatible with M4.
//   * V3 (`Schema.top_k != 0`): core/route_trace_format.h, schema revision kVersion = 4.
//     Records are 64 bytes, CRC-framed and sequentially numbered. Join keys are explicit:
//     steps by `step` (1, 2, ...), Calls by capture-unique `call_id` and `sequence` ranges
//     relative to StepBegin.base_sequence, route rows by `(call_id, row)`. Calls and routes
//     never read ambient open-step state: worker delivery records map `request.sequence` to
//     its owning step (open step range or a closed step's sequence interval), and route()
//     looks its step up by `call_id`. StepBegin.phase == StepEnd.phase always holds because
//     RouteTrace resolves the phase from what actually ran and emits both records itself.
//     A V3 file is accepted by tools/hy4_t6/routetrace.py only when footer is Complete and
//     every step, sequence range, pass, call and row reconciles by those keys.
class RouteTrace {
public:
    struct Schema {
        std::uint32_t top_k = 0;   // routed experts per row (16 for Hy4-Flash)
        std::uint32_t layers = 0;  // MoE layers a forward pass calls in order (0: unchecked)
        std::uint32_t experts = 0; // experts per layer
        bool activity = true;      // record CUPTI kernel and memory activity
        // Optional host/test clock override (returns ns in `clock_domain`): lets host-only
        // builds drive the real V3 producer with a controlled CUPTI-domain clock. `clock_domain`
        // is a route_trace_v3::Domain value (0: default Cupti with CUPTI, HostSteady otherwise).
        std::uint64_t (*clock_fn)() = nullptr;
        std::uint8_t clock_domain = 0;
    };
    // What a step committed, from the engine's own counters before and after the step.
    struct StepCounts {
        std::uint32_t proposed = 0;  // draft tokens verified
        std::uint32_t accepted = 0;  // drafts accepted
        std::uint32_t committed = 0; // tokens the sequence kept
        std::uint32_t emitted = 0;   // tokens the output policy took
        std::uint32_t reasoning = 0; // of emitted, reasoning tokens
        std::uint32_t visible = 0;   // of emitted, content tokens
        std::uint32_t control = 0;   // forced control tokens fed
    };
    // One delivery call (one MoE layer of one forward, or one sweep plan/chunk load).
    struct Call {
        std::uint32_t call = 0;       // unused by V3 (call() returns the capture-unique call_id)
        std::uint32_t layer = 0;
        std::uint32_t pairs = 0;      // routed (row, slot) pairs
        std::uint32_t routes = 0;     // distinct experts
        std::uint32_t hits = 0;       // distinct experts resident on the device
        std::uint32_t ram = 0;        // distinct misses served from host RAM
        std::uint32_t file = 0;       // distinct misses read from drives
        std::uint32_t la_gpu = 0;     // misses served by a lookahead device prefetch
        std::uint32_t la_nvme = 0;    // misses joined to a lookahead drive read
        std::uint32_t slots = 0;      // device cache slots (own + lent)
        std::uint64_t service_ns = 0;
        std::uint64_t copied_bytes = 0; // submitted H2D payload
        std::uint64_t read_bytes = 0;   // submitted drive reads
        std::uint8_t flags = 0;
        std::uint32_t sequence = 0;     // handshake request sequence (serve() calls; 0 for sweep)
    };

    explicit RouteTrace(const std::filesystem::path& path);
    RouteTrace(const std::filesystem::path& path, const Schema& schema);
    ~RouteTrace();
    RouteTrace(const RouteTrace&)            = delete;
    RouteTrace& operator=(const RouteTrace&) = delete;

    [[nodiscard]] bool v3() const noexcept;
    [[nodiscard]] bool enabled() const noexcept;

    // --- V1/V2 (Mistral 5). In a V3 trace these throw std::logic_error.
    void begin();
    void draft(std::uint32_t proposed, std::uint32_t accepted);
    void end(bool prompt, bool idle);
    void route(std::uint32_t layer, std::uint32_t slots, std::span<const int> ids,
               std::uint32_t hits, std::uint32_t file, std::uint64_t service_ns, float ratio);

    // --- V3.
    using Phase = route_trace_v3::Phase;
    // Opens a trace step. `phase_hint` is Warmup for warm-up, Prefill for non-forward-bracketed
    // prefill work (such as score()), Idle for forced idle; otherwise pass Unknown and the phase
    // is resolved from the forward() calls (or Deferred when no forward ran). StepBegin is
    // buffered and emitted once with the resolved phase so StepBegin.phase == StepEnd.phase.
    void step_begin(Phase phase_hint, std::uint32_t rows, std::uint64_t request);
    // Records one actual executor forward pass of `width` tokens, called right before the
    // executor entry point that runs it. The first forward with a concrete phase also fixes
    // the step's phase.
    void forward(std::uint32_t width);
    void forward(Phase phase, std::uint32_t width);
    // Closes the open step. Emits buffered StepBegin (if not yet emitted) and StepEnd with the
    // same resolved phase. `phase_hint` is used when the step's phase is still Unknown (pass
    // Phase::Idle when step() returned worked == false). Never emits a phase mismatch.
    void step_end(Phase phase_hint, std::uint32_t rows, const StepCounts& counts);
    // Emits a Call and returns its capture-unique call_id (pass that value to route()).
    [[nodiscard]] std::uint32_t call(const Call& call);
    // One row of one call (`call_id` as returned by call()): `count` ids (top_k), bit j of the
    // masks describing ids[j]. Stamps `step` from the Call's owning step, never ambient state.
    void route(std::uint32_t call_id, std::uint32_t row, std::span<const int> ids,
               std::uint32_t hit_mask, std::uint32_t file_mask, float ratio);
    // Resolves `step` from `sequence` (open step sequence range or closed step interval).
    void wait(route_trace_v3::Domain domain, std::uint32_t sequence, std::uint32_t layer,
              std::uint64_t enter, std::uint64_t exit, std::uint32_t lost);
    void request(route_trace_v3::RequestEvent event, std::uint64_t request,
                 std::uint32_t prompt_tokens, std::uint32_t reused_tokens,
                 std::uint32_t generated, std::uint32_t reasoning, std::uint32_t finish);
    // Names a CUDA stream (cudaStream_t as void*) for the reader; ignored when CUPTI is off.
    void stream(const char* name, const void* cuda_stream);
    // A record the producer could not validate. The footer reports Dropped.
    void dropped() noexcept;
    // Marks the capture aborted (footer reports Aborted, never Complete). Used on engine or
    // delivery failure so a failed capture is never read as a shorter complete trace.
    void abort() noexcept;
    // Emits a Clock calibration bracket (reference clock vs std::chrono::steady_clock).
    void calibrate_clock();
    // Emits an Activity record (and names its kernel once via a Stream record when kernel_name
    // is non-null). Used by the CUPTI callback internally and by host tests directly.
    void activity(std::uint8_t cls, std::uint32_t stream, std::uint32_t correlation,
                  std::uint32_t graph, std::uint64_t graph_node, std::uint64_t start,
                  std::uint64_t end, std::uint64_t bytes, const char* kernel_name);

    // Activation for Hy4-Flash: the engine offers the trace before constructing its Executor;
    // an ExpertDelivery constructed with no trace of its own consumes the offer via
    // take_offered() (atomically exchanged to null under offer_mutex, so exactly one delivery
    // can adopt it). The engine's RAII guard withdraws the offer on every exit and checks
    // adopted() == 1 once Executor construction succeeds. No executor binding is needed.
    static void offer(std::shared_ptr<RouteTrace> trace) noexcept;
    static void withdraw_offer() noexcept;
    [[nodiscard]] static std::uint32_t adopted() noexcept;
    // For the delivery that adopts an offered trace: consumes the offer atomically.
    [[nodiscard]] static std::shared_ptr<RouteTrace> take_offered();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer
