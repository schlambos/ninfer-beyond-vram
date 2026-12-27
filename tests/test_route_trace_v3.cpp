// RouteTrace V3 (schema revision 4) encoding: numbering, CRC framing, the byte bound and the
// footer. Host-only: it needs neither CUDA nor CUPTI. With an argument it writes a complete
// capture that tools/hy4_t6/routetrace.py must accept (cross-language layout check).
#include "core/route_trace_format.h"
#include "core/route_trace_writer.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace ninfer::route_trace_v3;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::vector<std::uint8_t> read_all(const std::string& path) {
    std::vector<std::uint8_t> out;
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        std::uint8_t buf[4096];
        std::size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) { out.insert(out.end(), buf, buf + n); }
        std::fclose(f);
    }
    return out;
}

constexpr std::uint32_t kTopK = 16, kLayers = 4, kExperts = 512;

std::vector<std::uint16_t> ids_for(std::uint32_t layer, std::uint32_t row) {
    std::vector<std::uint16_t> ids(kTopK);
    for (std::uint32_t j = 0; j < kTopK; ++j) {
        ids[j] = std::uint16_t((layer * 37 + row * 11 + j * 7) % kExperts);
    }
    return ids;
}

// A complete capture through the public payloads, the way RouteTrace writes one.
void write_capture(Writer& w) {
    static_assert(kVersion == 4, "V3 schema revision is 4");
    HeaderPayload h{};
    h.version      = kVersion;
    h.record_bytes = std::uint32_t(kRecordBytes);
    h.top_k        = std::uint16_t(kTopK);
    h.layers       = std::uint16_t(kLayers);
    h.experts      = std::uint16_t(kExperts);
    h.clock        = std::uint8_t(Domain::Cupti);
    h.cupti        = 1;
    h.start_ns     = 1'000'000;
    h.limit_bytes  = 1ULL << 30;
    h.pid          = 4242;
    w.emit(Kind::Header, 0, h);
    StreamPayload s{};
    s.stream = 1;
    std::strncpy(s.name, "compute", sizeof s.name - 1);
    w.emit(Kind::Stream, 0, s);
    ClockPayload c{};
    c.ref_before   = 1'000'000;
    c.host_before  = 900'000;
    c.ref_after    = 1'000'100;
    c.host_after   = 900'100;
    w.emit(Kind::Clock, 0, c);
    RequestPayload r{};
    r.request       = 7;
    r.event         = std::uint8_t(RequestEvent::Begin);
    r.prompt_tokens = 61;
    r.t_ns          = 1'500'000;
    w.emit(Kind::Request, 0, r);

    std::uint32_t call_id = 0;
    const auto pass = [&](std::uint32_t step, std::uint32_t rows, std::uint32_t base_seq,
                          std::uint8_t flags) {
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            std::uint32_t distinct = 0;
            std::vector<std::vector<std::uint16_t>> rows_ids;
            for (std::uint32_t row = 0; row < rows; ++row) { rows_ids.push_back(ids_for(layer, row)); }
            std::vector<bool> seen(kExperts, false);
            for (const auto& ids : rows_ids) {
                for (auto e : ids) {
                    if (!seen[e]) { seen[e] = true; ++distinct; }
                }
            }
            const std::uint32_t cid = ++call_id;
            CallPayload call{};
            call.step      = step;
            call.call_id   = cid;
            call.sequence  = base_seq + layer + 1;
            call.layer     = std::uint16_t(layer);
            call.pairs     = std::uint16_t(rows * kTopK);
            call.routes    = std::uint16_t(distinct);
            call.hits      = std::uint16_t(distinct);
            call.slots     = 3801;
            call.service_us = 1;
            call.pass      = 0;
            w.emit(Kind::Call, flags, call);
            for (std::uint32_t row = 0; row < rows; ++row) {
                RoutePayload route{};
                route.step      = step;
                route.call_id   = cid;
                route.row       = std::uint16_t(row);
                route.count     = std::uint16_t(kTopK);
                for (std::uint32_t j = 0; j < kTopK; ++j) { route.ids[j] = rows_ids[row][j]; }
                route.hit_mask  = 0xFFFF;
                route.file_mask = 0;
                route.ratio     = 1.0F;
                w.emit(Kind::Route, 0, route);
            }
        }
    };

    StepBeginPayload b{};
    b.step = 1;
    b.phase = std::uint8_t(Phase::Decode);
    b.rows = 1;
    b.width = 1;
    b.request = 7;
    b.t_ns = 2'000'000;
    b.base_sequence = 0;
    w.emit(Kind::StepBegin, 0, b);
    pass(1, 1, 0, 0);
    ActivityPayload a{};
    a.cls        = std::uint8_t(ActivityClass::WaitKernel);
    a.stream     = 1;
    a.graph      = 3;
    a.graph_node = 11;
    a.start      = 2'100'000;
    a.end        = 2'300'000;
    a.name_hash  = fnv1a32("wait_phase");
    w.emit(Kind::Activity, 0, a);
    StreamPayload kn{};
    kn.stream = 0xFFFFFFFFu;
    kn.name_hash = fnv1a32("wait_phase");
    std::strncpy(kn.name, "wait_phase", sizeof kn.name - 1);
    w.emit(Kind::Stream, 0, kn);
    WaitPayload wt{};
    wt.step     = 1;
    wt.sequence = 1;
    wt.layer    = 0;
    wt.domain   = std::uint8_t(Domain::Cupti);
    wt.enter    = 2'100'000;
    wt.exit     = 2'300'000;
    w.emit(Kind::Wait, 0, wt);
    StepEndPayload e{};
    e.step = 1;
    e.phase = std::uint8_t(Phase::Decode);
    e.rows = 1;
    e.width = 1;
    e.t_ns = 2'400'000;
    e.committed = 1;
    e.emitted = 1;
    e.visible = 1;
    e.calls = std::uint16_t(kLayers);
    w.emit(Kind::StepEnd, 0, e);

    RequestPayload fin{};
    fin.request   = 7;
    fin.event     = std::uint8_t(RequestEvent::Finish);
    fin.finish    = 1;
    fin.generated = 1;
    fin.t_ns      = 2'500'000;
    w.emit(Kind::Request, 0, fin);
}

HeaderPayload valid_header() {
    HeaderPayload h{};
    h.version      = kVersion;
    h.record_bytes = std::uint32_t(kRecordBytes);
    h.top_k        = std::uint16_t(kTopK);
    h.layers       = std::uint16_t(kLayers);
    h.experts      = std::uint16_t(kExperts);
    h.clock        = std::uint8_t(Domain::Cupti);
    h.cupti        = 1;
    h.start_ns     = 1'000'000;
    h.limit_bytes  = 1ULL << 30;
    h.pid          = 4242;
    return h;
}

} // namespace

int main(int argc, char** argv) {
    int failures = 0;
    const std::string dir = argc > 1 ? argv[1] : "";

    // 1. A complete capture: every record is 64 bytes, numbered from 0, CRC-valid, footer last.
    {
        const std::string path = dir.empty() ? std::string("route_trace_v3_cpp.bin") : dir + "/route_trace_v3_cpp.bin";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        failures += check(f != nullptr, "cannot create the capture file");
        if (f) {
            Writer w(f, 1ULL << 30);
            write_capture(w);
            // Header + stream + clock + req_begin (4), StepBegin + 2*layers calls/routes + activity
            // + kernel-name stream + wait + StepEnd (5 + 2*layers), req_finish (1) = 10 + 2*layers.
            failures += check(w.records() == 10 + 2 * kLayers,
                              "the writer's record count is not the one written");
            const Status status = w.finish(Status::Complete, 0);
            failures += check(status == Status::Complete, "a complete capture did not finish Complete");
            failures += check(!w.open(), "the writer is open after finish()");
            failures += check(!w.emit(Kind::Request, 0, RequestPayload{}),
                              "the writer accepted a record after finish()");
        }
        const auto bytes = read_all(path);
        failures += check(bytes.size() % kRecordBytes == 0, "the file is not whole records");
        std::uint32_t expected_seq = 0;
        bool crc_ok = true, seq_ok = true, footer_last = false;
        for (std::size_t off = 0; off + kRecordBytes <= bytes.size(); off += kRecordBytes) {
            const std::uint8_t* r = bytes.data() + off;
            std::uint32_t seq = 0, crc = 0;
            std::memcpy(&seq, r + 4, 4);
            std::memcpy(&crc, r + 60, 4);
            seq_ok = seq_ok && seq == expected_seq++;
            crc_ok = crc_ok && crc == crc32(r, 60);
            footer_last = r[2] == std::uint8_t(Kind::Footer);
        }
        failures += check(crc_ok, "a record's CRC does not cover its bytes");
        failures += check(seq_ok, "record numbers are not contiguous");
        failures += check(footer_last, "the last record is not the footer");
    }

    // 2. The byte bound: records past it are counted, the footer still fits and says Overflow.
    {
        const std::string path = dir.empty() ? std::string("route_trace_v3_overflow.bin")
                                             : dir + "/route_trace_v3_overflow.bin";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f) {
            Writer w(f, 8 * kRecordBytes);
            bool wrote = w.emit(Kind::Header, 0, valid_header());
            RequestPayload r{};
            r.request = 1;
            r.event   = std::uint8_t(RequestEvent::Begin);
            for (int i = 0; i < 32 && wrote; ++i) { wrote = w.emit(Kind::Request, 0, r); }
            failures += check(!wrote, "the writer kept writing past its bound");
            const Status status = w.finish(Status::Complete, 0);
            failures += check(status == Status::Overflow, "an overflowed capture did not say Overflow");
        }
        const auto bytes = read_all(path);
        failures += check(bytes.size() <= 8 * kRecordBytes, "the file is larger than its bound");
        failures += check(bytes.size() % kRecordBytes == 0 && !bytes.empty(), "the overflow file is not whole records");
    }

    // 3. A dropped record, concurrent mark_dropped() calls and an aborted step report their footer.
    {
        const std::string path = dir.empty() ? std::string("route_trace_v3_dropped.bin")
                                             : dir + "/route_trace_v3_dropped.bin";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            Writer w(f, 1ULL << 30);
            w.emit(Kind::Header, 0, valid_header());
            w.mark_dropped();
            w.mark_dropped(); // concurrent mark_dropped is serialized, never data-races
            failures += check(w.finish(Status::Complete, 0) == Status::Dropped,
                              "a dropped record did not make the footer Dropped");
        }
        const std::string path2 = dir.empty() ? std::string("route_trace_v3_aborted.bin")
                                              : dir + "/route_trace_v3_aborted.bin";
        if (std::FILE* f = std::fopen(path2.c_str(), "wb")) {
            Writer w(f, 1ULL << 30);
            w.emit(Kind::Header, 0, valid_header());
            failures += check(w.finish(Status::Aborted, 0) == Status::Aborted,
                              "an aborted capture did not say Aborted");
        }
    }

    // 4. The payloads are the sizes the reader's struct formats assume.
    failures += check(sizeof(HeaderPayload) == 52 && sizeof(StepBeginPayload) == 52 &&
                          sizeof(StepEndPayload) == 52 && sizeof(CallPayload) == 52 &&
                          sizeof(RoutePayload) == 52 && sizeof(ActivityPayload) == 52 &&
                          sizeof(WaitPayload) == 52 && sizeof(RequestPayload) == 52 &&
                          sizeof(StreamPayload) == 52 && sizeof(ClockPayload) == 52 &&
                          sizeof(FooterPayload) == 52,
                      "a payload is not 52 bytes");

    // 5. Kernel-name wait table keeps retire/release separate from readiness and wave waits.
    failures += check(classify_wait_kernel_name("wait_phase") == WaitKind::Ready &&
                          classify_wait_kernel_name("wait_ready_phase") == WaitKind::Ready &&
                          classify_wait_kernel_name("wait_published_kernel") == WaitKind::Ready &&
                          classify_wait_kernel_name("wait_wave_kernel") == WaitKind::Wave &&
                          classify_wait_kernel_name("retire_request") == WaitKind::Retire &&
                          classify_wait_kernel_name("retire_wave_kernel") == WaitKind::Retire &&
                          classify_wait_kernel_name("moe_gemm_kernel") == WaitKind::None,
                      "kernel-name wait classification table is wrong");

    if (failures == 0) { std::cout << "route trace V3 writer: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
