// The RouteTrace calls the expert delivery, the sweep and the Hy4 engine make, compiled against
// the real interface. Host-only: on a box without CUPTI the recorder's definitions are the
// throwing stubs, which still have to match the declarations the call sites were written against.
#include "core/route_trace.h"
#include "core/route_trace_writer.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <memory>
#include <vector>

namespace {
using ninfer::RouteTrace;
namespace v3 = ninfer::route_trace_v3;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// The serve() emission, with the delivery's own values.
void serve_emission(RouteTrace* trace, const int* ids, std::uint32_t width, std::uint32_t top_k,
                    std::uint32_t layer, bool wide, bool cpu_operands, std::uint32_t slots) {
    RouteTrace::Call call;
    call.call         = 0;
    call.layer        = layer;
    call.pairs        = width;
    call.routes       = 30;
    call.hits         = 12;
    call.ram          = 3;
    call.file         = 15;
    call.la_gpu       = 1;
    call.la_nvme      = 2;
    call.slots        = slots;
    call.service_ns   = 1234;
    call.copied_bytes = 4096;
    call.read_bytes   = 2048;
    call.flags        = std::uint8_t((wide ? v3::kCallWide : 0) | (cpu_operands ? v3::kCallCpu : 0));
    const std::uint32_t index = trace->call(call);
    for (unsigned i = 0; i + top_k <= width; i += top_k) {
        unsigned hits = 0, file = 0;
        for (unsigned j = 0; j < top_k; ++j) {
            if (ids[i + j] >= 0) { hits |= 1u << j; }
            file |= 1u << j;
        }
        trace->route(index, i / top_k, {ids + i, top_k}, hits, file, 1.0F);
    }
}

// The sweep plan emission.
void sweep_emission(RouteTrace* trace, const std::int32_t* ids_host, std::size_t num_ids,
                    std::uint32_t top_k, std::uint32_t layer) {
    RouteTrace::Call call;
    call.layer  = layer;
    call.pairs  = std::uint32_t(num_ids);
    call.routes = 40;
    call.hits   = 7;
    call.ram    = 5;
    call.file   = 28;
    call.slots  = 0;
    call.flags  = v3::kCallSweep;
    const std::uint32_t index = trace->call(call);
    for (std::size_t i = 0; i + top_k <= num_ids; i += top_k) {
        trace->route(index, std::uint32_t(i / top_k), {ids_host + i, top_k}, 0xF, 0xFFFF, 1.0F);
    }
}

// The chunk load emission and the eager wait.
void chunk_and_wait(RouteTrace* trace, std::uint32_t layer, std::uint64_t service_ns,
                    std::uint64_t copied, std::uint64_t read, std::uint32_t sequence,
                    std::size_t call_layer, std::uint64_t ns) {
    RouteTrace::Call call;
    call.layer        = layer;
    call.service_ns   = service_ns;
    call.copied_bytes = copied;
    call.read_bytes   = read;
    call.flags        = std::uint8_t(v3::kCallSweep | v3::kCallChunk);
    (void)trace->call(call);
    trace->wait(v3::Domain::HostSteady, sequence, std::uint32_t(call_layer),
                std::uint64_t(0) - ns, std::uint64_t(0), 0);
}

// The engine's step and request records.
void engine_records(RouteTrace* trace) {
    trace->step_begin(v3::Phase::PromptTail, 1, 7);
    trace->forward(256);
    RouteTrace::StepCounts counts;
    counts.committed = 256;
    counts.emitted   = 1;
    counts.visible   = 1;
    trace->step_end(v3::Phase::PromptTail, 1, counts);
    trace->request(v3::RequestEvent::Begin, 7, 61, 0, 0, 0, 0);
    trace->request(v3::RequestEvent::Finish, 7, 61, 0, 12, 3, 1);
    trace->request(v3::RequestEvent::Cancel, 7, 61, 0, 12, 3, 5);
    trace->request(v3::RequestEvent::Fail, 7, 61, 0, 0, 0, 0);
    trace->stream("copies", reinterpret_cast<const void*>(std::uintptr_t{0x1000}));
    trace->dropped();
}

} // namespace

int main() {
    int failures = 0;
    // The recorder itself. On a box with CUPTI it writes a capture and the call sites run against
    // it; on a box without, its stubs throw. Either way the call sites must compile and behave.
    const std::string path = "route-trace-calls-test.bin";
    std::remove(path.c_str());
    bool threw = false, ran = false;
    try {
        RouteTrace trace(path, RouteTrace::Schema{.top_k = 16, .layers = 41, .experts = 512,
                                                  .activity = true});
        ran = trace.v3();
        failures += check(ran, "a schema with top_k 16 is not a V3 trace");
        std::vector<int> ids(32, 5);
        serve_emission(&trace, ids.data(), 32, 16, 0, false, false, 3801);
        sweep_emission(&trace, ids.data(), 32, 16, 1);
        chunk_and_wait(&trace, 1, 10, 20, 30, 4, 1, 0);
        engine_records(&trace);
    } catch (const std::exception&) {
        threw = true;
    }
    failures += check(threw || ran, "the recorder neither ran nor refused");
    std::remove(path.c_str());

    // The offer an expert delivery adopts.
    RouteTrace::offer(nullptr);
    failures += check(RouteTrace::take_offered() == nullptr, "an empty offer returned a trace");
    failures += check(RouteTrace::adopted() == 0, "an empty offer was adopted");
    RouteTrace::withdraw_offer();

    // The payloads the call sites fill are the ones the writer packs.
    v3::CallPayload call{};
    call.step = 1;
    call.call = 2;
    call.layer = 3;
    call.pairs = 32;
    call.routes = 30;
    call.hits = 12;
    call.ram = 3;
    call.file = 15;
    call.la_gpu = 1;
    call.la_nvme = 2;
    call.slots = 3801;
    call.service_ns = 1234;
    call.copied_bytes = 4096;
    call.read_bytes = 2048;
    const v3::Record packed = v3::pack(v3::Kind::Call, v3::kCallWide, 0, call);
    failures += check(packed[2] == std::uint8_t(v3::Kind::Call) && packed[3] == v3::kCallWide,
                      "the call record's kind and flags are not where the reader reads them");
    std::uint32_t stored = 0;
    std::memcpy(&stored, packed.data() + 60, 4);
    failures += check(v3::crc32(packed.data(), 60) == stored,
                      "the packed record's CRC does not cover its bytes");

    if (failures == 0) { std::cout << "route trace call sites: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
