#pragma once
#include "core/route_trace_format.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer {

// One single-sequence, single-device trace per process. Times share the
// CUPTI clock. Delivery publishes route records before releasing its caller.
//
// Two layouts, chosen at construction:
//   * V1/V2 (Mistral 5): the original 24-byte CUPTI activity records and 64-byte step/route
//     records, with the M4 kind 13/14 framing for top_k > 10. Unchanged.
//   * V3: core/route_trace_format.h. Every record is 64 bytes, CRC-framed and numbered; a step
//     is open between step_begin() and step_end(); calls and routes carry the step and the
//     per-step call index; CUPTI activity carries the stream, graph node, correlation id, byte
//     count and a kernel-name hash. A V3 file is rejected by a reader unless its footer says
//     Complete, so an unsupported, truncated or dropped capture is never read as a shorter
//     complete one.
class RouteTrace {
public:
    struct Schema {
        std::uint32_t top_k = 0;   // routed experts per row (16 for Hy4-Flash)
        std::uint32_t layers = 0;  // MoE layers a forward pass calls in order (0: unchecked)
        std::uint32_t experts = 0; // experts per layer
        bool activity = true;      // record CUPTI kernel and memory activity
    };
    // What a step's forward computed, told to the trace where the engine decides it.
    struct Forward {
        std::uint16_t width = 0;   // rows the forward ran (tokens)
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
    // One delivery call (one MoE layer of one forward).
    struct Call {
        std::uint32_t call = 0;       // per-step call index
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
    void step_begin(Phase phase, std::uint32_t rows, std::uint64_t request);
    void forward(std::uint32_t width);
    void step_end(Phase phase, std::uint32_t rows, const StepCounts& counts);
    // Returns the per-step call index the route rows of this call must carry (0: not recorded).
    [[nodiscard]] std::uint32_t call(const Call& call);
    // One row of one call: `count` ids (top_k), bit j of the masks describing ids[j].
    void route(std::uint32_t call, std::uint32_t row, std::span<const int> ids,
               std::uint32_t hit_mask, std::uint32_t file_mask, float ratio);
    void wait(route_trace_v3::Domain domain, std::uint32_t sequence, std::uint32_t layer,
              std::uint64_t enter, std::uint64_t exit, std::uint32_t lost);
    void request(route_trace_v3::RequestEvent event, std::uint64_t request,
                 std::uint32_t prompt_tokens, std::uint32_t reused_tokens,
                 std::uint32_t generated, std::uint32_t reasoning, std::uint32_t finish);
    // Names a CUDA stream (cudaStream_t as void*) for the reader; ignored when CUPTI is off.
    void stream(const char* name, const void* cuda_stream);
    // A record the producer could not validate. The footer reports Dropped.
    void dropped() noexcept;

    // An expert delivery built while a trace is offered adopts it when its own options carry
    // none. Hy4-Flash's executor does not pass one (its binding is an integration patch), so the
    // engine offers the trace here, withdraws the offer once the executor exists, and checks that
    // a delivery took it: a trace that reached no delivery would record steps and no routes.
    static void offer(std::shared_ptr<RouteTrace> trace) noexcept;
    static void withdraw_offer() noexcept;
    [[nodiscard]] static std::uint32_t adopted() noexcept;
    // For the delivery that adopts an offered trace.
    [[nodiscard]] static std::shared_ptr<RouteTrace> take_offered();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer
