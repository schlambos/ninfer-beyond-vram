#include "core/route_trace.h"
#include "core/route_trace_writer.h"

#include <stdexcept>
#if defined(__linux__) && __has_include(<cupti.h>)
#include <cupti.h>
#endif
#if defined(__linux__) && defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130301
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <dlfcn.h>
#include <sys/resource.h>

namespace ninfer {
namespace {
using namespace route_trace_v3;
// GPU records are 24 bytes. Other records are 64. Fixed little-endian layout.
struct Activity {
    std::uint32_t kind, reserved;
    std::uint64_t start, end;
};
struct V1Record {
    std::uint32_t kind, step;
    std::uint64_t a, b;
    std::uint32_t fields[4];
    std::uint16_t ids[10];
    float ratio;
};
static_assert(sizeof(V1Record) == 64 && sizeof(Activity) == 24);

template<class T> T symbol(void* handle, const char* name) {
    auto f = reinterpret_cast<T>(dlsym(handle, name));
    if (!f) throw std::runtime_error(std::string("route trace: CUPTI lacks ") + name);
    return f;
}
void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS)
        throw std::runtime_error("route trace: CUPTI error " + std::to_string(int(result)));
}
constexpr std::uint64_t kDefaultLimitBytes = 1ULL << 30;
// A Stream record with this stream id names a kernel (by its name hash) instead of a stream.
constexpr std::uint32_t kKernelNameStream = 0xFFFFFFFFu;
constexpr std::size_t kMaxKernelNames = 96;

bool is_wait_kernel(const char* name) {
    return std::strstr(name, "wait_phase") != nullptr ||
           std::strstr(name, "wait_published") != nullptr ||
           std::strstr(name, "retire_request") != nullptr;
}
} // namespace

struct RouteTrace::Impl {
    void* lib = dlopen("libcupti.so.13", RTLD_NOW | RTLD_LOCAL);
#define TRACE_API(name) decltype(&name) name##_fn = symbol<decltype(&name)>(lib, #name)
    TRACE_API(cuptiActivityRegisterCallbacks);
    TRACE_API(cuptiActivityEnable);
    TRACE_API(cuptiActivityDisable);
    TRACE_API(cuptiActivityGetNextRecord);
    TRACE_API(cuptiActivityGetNumDroppedRecords);
    TRACE_API(cuptiActivityFlushAll);
    TRACE_API(cuptiGetTimestamp);
#undef TRACE_API
    // Optional: names the streams the delivery created. Absent symbols leave them unnamed.
    decltype(&cuptiGetStreamIdEx) stream_id_fn =
        lib ? reinterpret_cast<decltype(&cuptiGetStreamIdEx)>(dlsym(lib, "cuptiGetStreamIdEx")) : nullptr;
    decltype(&cuCtxGetCurrent) ctx_fn =
        lib ? reinterpret_cast<decltype(&cuCtxGetCurrent)>(dlsym(RTLD_DEFAULT, "cuCtxGetCurrent")) : nullptr;

    inline static std::atomic<Impl*> owner{};
    std::mutex mutex;
    std::FILE* out = nullptr;
    std::filesystem::path path;
    std::uint64_t bytes = 0, last = 0;
    std::atomic<bool> failed{}, enabled{};
    V1Record step{};
    rusage usage{};
    // V3 state.
    bool is_v3 = false;
    Schema schema{};
    std::unique_ptr<Writer> writer;
    std::atomic<std::uint32_t> v3_step{0};
    std::atomic<std::uint32_t> v3_call{0};
    std::atomic<std::uint32_t> v3_forwards{0};
    std::atomic<std::uint32_t> v3_width{0};
    std::atomic<bool> v3_open{false};
    std::atomic<bool> v3_dropped{false};
    std::array<std::uint32_t, kMaxKernelNames> names{};
    std::size_t name_count = 0;

    void write(const void* p, std::size_t n) {
        std::lock_guard lock(mutex);
        if (failed || !out) return;
        if ((bytes += n) > kDefaultLimitBytes || std::fwrite(p, 1, n, out) != n) failed = true;
    }
    static void CUPTIAPI request(std::uint8_t** buf, std::size_t* size, std::size_t* records) {
        *size = 2 << 20;
        *buf = static_cast<std::uint8_t*>(std::malloc(*size));
        *records = 0;
    }
    static void CUPTIAPI complete(CUcontext ctx, std::uint32_t stream, std::uint8_t* buf,
                                  std::size_t, std::size_t valid) {
        if (auto* p = owner.load()) {
            CUpti_Activity* item = nullptr;
            CUptiResult result;
            while ((result = p->cuptiActivityGetNextRecord_fn(buf, valid, &item)) == CUPTI_SUCCESS) {
                if (!p->is_v3) {
                    Activity a{};
                    if (item->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                        auto* k = reinterpret_cast<CUpti_ActivityKernel12*>(item);
                        a = {1, 0, k->start, k->end};
                    } else if (item->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                        auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(item);
                        if (m->copyKind != CUPTI_ACTIVITY_MEMCPY_KIND_HTOD) continue;
                        a = {2, 0, m->start, m->end};
                    } else continue;
                    if (a.end >= a.start && a.start) p->write(&a, sizeof a);
                    else p->failed = true;
                    continue;
                }
                ActivityPayload a{};
                bool kernel = false;
                if (item->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                    auto* k = reinterpret_cast<CUpti_ActivityKernel12*>(item);
                    kernel       = true;
                    a.cls        = std::uint8_t(is_wait_kernel(k->name) ? ActivityClass::WaitKernel
                                                                       : ActivityClass::Kernel);
                    a.stream     = k->streamId;
                    a.correlation = k->correlationId;
                    a.graph      = k->graphId;
                    a.graph_node = k->graphNodeId;
                    a.start      = k->start;
                    a.end        = k->end;
                    a.name_hash  = fnv1a32(k->name);
                } else if (item->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                    auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(item);
                    a.cls = std::uint8_t(m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD ? ActivityClass::MemcpyH2D
                             : m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? ActivityClass::MemcpyD2H
                             : (m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOD ||
                                m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_PTOP) ? ActivityClass::MemcpyD2D
                                                                               : ActivityClass::MemcpyOther);
                    a.stream      = m->streamId;
                    a.correlation = m->correlationId;
                    a.graph       = m->graphId;
                    a.graph_node  = m->graphNodeId;
                    a.start       = m->start;
                    a.end         = m->end;
                    a.bytes       = m->bytes;
                } else if (item->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
                    auto* m = reinterpret_cast<CUpti_ActivityMemset4*>(item);
                    a.cls        = std::uint8_t(ActivityClass::Memset);
                    a.stream     = m->streamId;
                    a.correlation = m->correlationId;
                    a.graph      = m->graphId;
                    a.graph_node = m->graphNodeId;
                    a.start      = m->start;
                    a.end        = m->end;
                    a.bytes      = m->bytes;
                } else continue;
                if (!(a.end >= a.start && a.start)) { p->v3_dropped = true; continue; }
                if (kernel) { p->name_kernel(a.name_hash, reinterpret_cast<CUpti_ActivityKernel12*>(item)->name); }
                p->writer->emit(Kind::Activity, 0, a);
            }
            std::size_t drops = 0;
            if ((valid && result != CUPTI_ERROR_MAX_LIMIT_REACHED) ||
                p->cuptiActivityGetNumDroppedRecords_fn(ctx, stream, &drops) != CUPTI_SUCCESS ||
                drops) {
                p->failed = true;
                p->v3_dropped = true;
            }
        }
        std::free(buf);
    }
    // The first time a kernel name is seen, a Stream record names it for the reader.
    void name_kernel(std::uint32_t hash, const char* name) {
        std::lock_guard lock(mutex);
        for (std::size_t i = 0; i < name_count; ++i) {
            if (names[i] == hash) return;
        }
        if (name_count == names.size()) return;
        names[name_count++] = hash;
        StreamPayload s{};
        s.stream    = kKernelNameStream;
        s.name_hash = hash;
        std::strncpy(s.name, name, sizeof s.name - 1);
        writer->emit(Kind::Stream, 0, s);
    }
    std::uint64_t time() {
        std::uint64_t t = 0;
        check(cuptiGetTimestamp_fn(&t));
        return t;
    }
    void finish() {
        if (!enabled.exchange(false)) return;
        if (schema.activity || !is_v3) {
            cuptiActivityDisable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
            cuptiActivityDisable_fn(CUPTI_ACTIVITY_KIND_MEMCPY);
        }
        if (cuptiActivityFlushAll_fn(0) != CUPTI_SUCCESS) { failed = true; v3_dropped = true; }
        owner = nullptr;
        if (is_v3) {
            const Status status = v3_open.load() ? Status::Aborted : Status::Complete;
            writer->finish(status, v3_dropped.load() ? 1 : 0);
            out = nullptr; // the writer closes it
            return;
        }
        std::lock_guard lock(mutex);
        V1Record footer{};
        footer.kind = failed ? 9 : 5;
        std::fwrite(&footer, sizeof footer, 1, out);
        std::fflush(out);
    }
    ~Impl() {
        finish();
        if (out) { std::fclose(out); }
        // CUPTI retains callbacks process-wide; keep the library loaded.
    }
};

RouteTrace::RouteTrace(const std::filesystem::path& path) : RouteTrace(path, Schema{}) {
    impl_->is_v3 = false;
}

RouteTrace::RouteTrace(const std::filesystem::path& path, const Schema& schema)
    : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    p.path = path;
    if (!p.lib) {
        throw std::runtime_error("route trace: libcupti.so.13 is not loadable (Linux CUDA 13.3 required)");
    }
    if (Impl::owner || !(p.out = std::fopen(path.c_str(), "wbx"))) {
        if (p.out) { std::fclose(p.out); p.out = nullptr; }
        throw std::runtime_error("route trace requires a new writable file");
    }
    p.schema = schema;
    p.is_v3 = schema.top_k != 0;
    if (p.is_v3) {
        if (schema.top_k == 0 || schema.top_k > kMaxRouteIds || schema.experts == 0) {
            std::fclose(p.out);
            p.out = nullptr;
            throw std::invalid_argument("route trace V3 needs top_k in 1..16 and an expert count");
        }
        HeaderPayload h{};
        h.version      = kVersion;
        h.record_bytes = std::uint32_t(kRecordBytes);
        h.top_k        = std::uint16_t(schema.top_k);
        h.layers       = std::uint16_t(schema.layers);
        h.experts      = std::uint16_t(schema.experts);
        h.clock        = std::uint8_t(Domain::Cupti);
        h.cupti        = schema.activity ? 1 : 0;
        h.limit_bytes  = kDefaultLimitBytes;
        h.pid          = std::uint32_t(getpid());
        h.start_ns     = p.time();
        p.writer       = std::make_unique<Writer>(p.out, kDefaultLimitBytes);
        p.writer->emit(Kind::Header, 0, h);
    }
    check(p.cuptiActivityRegisterCallbacks_fn(Impl::request, Impl::complete));
    Impl::owner = &p;
    p.enabled = true;
    if (!p.is_v3 || schema.activity) {
        check(p.cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        check(p.cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_MEMCPY));
    }
}

namespace {
std::mutex& offer_mutex() {
    static std::mutex m;
    return m;
}
std::shared_ptr<RouteTrace>& offered_trace() {
    static std::shared_ptr<RouteTrace> t;
    return t;
}
std::atomic<std::uint32_t>& adopted_count() {
    static std::atomic<std::uint32_t> n{0};
    return n;
}
} // namespace
void RouteTrace::offer(std::shared_ptr<RouteTrace> trace) noexcept {
    std::lock_guard lock(offer_mutex());
    offered_trace() = std::move(trace);
    adopted_count().store(0);
}
void RouteTrace::withdraw_offer() noexcept {
    std::lock_guard lock(offer_mutex());
    offered_trace().reset();
}
std::uint32_t RouteTrace::adopted() noexcept { return adopted_count().load(); }
// The trace a delivery adopts when it was built with none.
std::shared_ptr<RouteTrace> RouteTrace::take_offered() {
    std::lock_guard lock(offer_mutex());
    auto t = offered_trace();
    if (t) { adopted_count().fetch_add(1); }
    return t;
}

RouteTrace::~RouteTrace() = default;
bool RouteTrace::v3() const noexcept { return impl_->is_v3; }
bool RouteTrace::enabled() const noexcept { return impl_->enabled.load(); }

void RouteTrace::begin() {
    auto& p = *impl_;
    if (p.is_v3) { throw std::logic_error("route trace V3 uses step_begin/step_end"); }
    if (!p.enabled) return;
    if (!p.last && p.step.step && !std::filesystem::exists(p.path)) {
        p.finish();
        return;
    }
    const auto id = p.step.step + 1;
    p.step = {};
    p.step.step = id;
    p.step.kind = 4;
    p.step.a = p.last ? p.last : p.time();
    if (!p.last) getrusage(RUSAGE_SELF, &p.usage);
}
void RouteTrace::draft(std::uint32_t proposed, std::uint32_t accepted) {
    if (impl_->is_v3) { throw std::logic_error("route trace V3 counts drafts in StepCounts"); }
    impl_->step.fields[0] += proposed;
    impl_->step.fields[1] += accepted;
}
void RouteTrace::end(bool prompt, bool idle) {
    auto& p = *impl_;
    if (p.is_v3) { throw std::logic_error("route trace V3 uses step_begin/step_end"); }
    if (!p.enabled) return;
    auto& r = p.step;
    r.b = p.time();
    rusage now{};
    getrusage(RUSAGE_SELF, &now);
    r.fields[2] = std::uint32_t(now.ru_minflt - p.usage.ru_minflt);
    r.fields[3] = std::uint32_t(now.ru_majflt - p.usage.ru_majflt);
    r.ids[0] = prompt;
    r.ids[1] = idle;
    p.write(&r, sizeof r);
    p.usage = now;
    p.last = idle ? 0 : r.b;
    if (idle) {
        check(p.cuptiActivityFlushAll_fn(0));
        std::fflush(p.out);
        // Moving the trace away at a request boundary ends the capture.
        if (!std::filesystem::exists(p.path)) p.finish();
        if (p.failed) std::fprintf(stderr, "route trace: truncated or dropped activity\n");
    }
}
void RouteTrace::route(std::uint32_t layer, std::uint32_t slots, std::span<const int> ids,
                       std::uint32_t hits, std::uint32_t file, std::uint64_t ns, float ratio) {
    auto& p = *impl_;
    if (p.is_v3) { throw std::logic_error("route trace V3 uses call()/route(call, row, ...)"); }
    if (!p.enabled || !p.step.step) return;
    if (ids.size() <= 10) {
        V1Record r{};
        r.kind = 3;
        r.step = p.step.step;
        r.a = ns;
        r.fields[0] = layer;
        r.fields[1] = slots;
        r.fields[2] = hits;
        r.fields[3] = file;
        for (unsigned i = 0; i < ids.size(); ++i) r.ids[i] = std::uint16_t(ids[i]);
        r.ratio = ratio;
        p.write(&r, sizeof r);
    } else {
        // Version 2 multi-record encoding (kind=13 head + kind=14 tail) for top_k > 10 (e.g., Hy4 top_k=16):
        // preserves fixed 64-byte V1Record framing while recording all 16 expert IDs without truncation.
        V1Record r1{};
        r1.kind = 13;
        r1.step = p.step.step;
        r1.a = ns;
        r1.fields[0] = layer;
        r1.fields[1] = slots;
        r1.fields[2] = hits;
        r1.fields[3] = file;
        for (unsigned i = 0; i < 10; ++i) r1.ids[i] = std::uint16_t(ids[i]);
        r1.ratio = ratio;
        p.write(&r1, sizeof r1);
        V1Record r2{};
        r2.kind = 14;
        r2.step = p.step.step;
        r2.fields[0] = layer;
        r2.fields[1] = std::uint32_t(ids.size());
        for (unsigned i = 10; i < ids.size() && i < 20; ++i) r2.ids[i - 10] = std::uint16_t(ids[i]);
        p.write(&r2, sizeof r2);
    }
}

// ---------------------------------------------------------------------------------------------
// V3
void RouteTrace::step_begin(Phase phase, std::uint32_t rows, std::uint64_t request) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled) return;
    if (p.v3_open.exchange(true)) { p.v3_dropped.store(true); return; } // a step was left open
    p.v3_step.fetch_add(1);
    p.v3_call.store(0);
    p.v3_forwards.store(0);
    p.v3_width.store(0);
    getrusage(RUSAGE_SELF, &p.usage);
    StepBeginPayload s{};
    s.step    = p.v3_step.load();
    s.phase   = std::uint8_t(phase);
    s.rows    = std::uint8_t(rows);
    s.request = request;
    s.t_ns    = p.time();
    p.writer->emit(Kind::StepBegin, 0, s);
}
void RouteTrace::forward(std::uint32_t width) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled || !p.v3_open.load()) return;
    p.v3_forwards.fetch_add(1);
    p.v3_width.store(width);
}
void RouteTrace::step_end(Phase phase, std::uint32_t rows, const StepCounts& counts) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled || !p.v3_open.exchange(false)) return;
    rusage now{};
    getrusage(RUSAGE_SELF, &now);
    StepEndPayload s{};
    s.step      = p.v3_step.load();
    s.phase     = std::uint8_t(phase);
    s.rows      = std::uint8_t(rows);
    s.width     = std::uint16_t(std::min<std::uint32_t>(p.v3_width.load(), 0xFFFF));
    s.t_ns      = p.time();
    s.proposed  = std::uint16_t(std::min<std::uint32_t>(counts.proposed, 0xFFFF));
    s.accepted  = std::uint16_t(std::min<std::uint32_t>(counts.accepted, 0xFFFF));
    s.committed = std::uint16_t(std::min<std::uint32_t>(counts.committed, 0xFFFF));
    s.emitted   = std::uint16_t(std::min<std::uint32_t>(counts.emitted, 0xFFFF));
    s.reasoning = std::uint16_t(std::min<std::uint32_t>(counts.reasoning, 0xFFFF));
    s.visible   = std::uint16_t(std::min<std::uint32_t>(counts.visible, 0xFFFF));
    s.control   = std::uint16_t(std::min<std::uint32_t>(counts.control, 0xFFFF));
    s.calls     = std::uint16_t(std::min<std::uint32_t>(p.v3_call.load(), 0xFFFF));
    s.minflt    = std::uint32_t(now.ru_minflt - p.usage.ru_minflt);
    s.majflt    = std::uint32_t(now.ru_majflt - p.usage.ru_majflt);
    // Flag 1: a step that must run a forward reported none. The reader rejects such a step.
    const bool needs_forward = phase == Phase::Prefill || phase == Phase::PromptTail ||
                               phase == Phase::Decode || phase == Phase::Verify ||
                               phase == Phase::Control;
    p.writer->emit(Kind::StepEnd, needs_forward && p.v3_forwards.load() == 0 ? 1 : 0, s);
    p.writer->flush();
    // Moving the trace away at a request boundary ends the capture.
    if (phase == Phase::Idle && !std::filesystem::exists(p.path)) { p.finish(); }
}
std::uint32_t RouteTrace::call(const Call& c) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled) return 0;
    // A call outside an open step (a worker still serving the step before) is written with flag
    // 0x80: the reader rejects it rather than filing it under another step.
    const bool orphan = !p.v3_open.load();
    if (!orphan) { p.v3_call.fetch_add(1); }
    CallPayload out{};
    out.step         = p.v3_step.load();
    out.call         = c.call;
    out.layer        = std::uint16_t(c.layer);
    out.pairs        = std::uint16_t(std::min<std::uint32_t>(c.pairs, 0xFFFF));
    out.routes       = std::uint16_t(std::min<std::uint32_t>(c.routes, 0xFFFF));
    out.hits         = std::uint16_t(std::min<std::uint32_t>(c.hits, 0xFFFF));
    out.ram          = std::uint16_t(std::min<std::uint32_t>(c.ram, 0xFFFF));
    out.file         = std::uint16_t(std::min<std::uint32_t>(c.file, 0xFFFF));
    out.la_gpu       = std::uint16_t(std::min<std::uint32_t>(c.la_gpu, 0xFFFF));
    out.la_nvme      = std::uint16_t(std::min<std::uint32_t>(c.la_nvme, 0xFFFF));
    out.slots        = c.slots;
    out.service_ns   = c.service_ns;
    out.copied_bytes = c.copied_bytes;
    out.read_bytes   = c.read_bytes;
    // Flag bits: 1 wide, 2 sweep plan, 4 CPU operands (the Call flags), plus 0x80 orphan.
    const std::uint8_t flags = std::uint8_t((c.flags & 0x7F) | (orphan ? 0x80 : 0));
    p.writer->emit(Kind::Call, flags, out);
    return orphan ? 0 : p.v3_call.load();
}
void RouteTrace::route(std::uint32_t call, std::uint32_t row, std::span<const int> ids,
                       std::uint32_t hit_mask, std::uint32_t file_mask, float ratio) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled) return;
    if (ids.size() != p.schema.top_k) { p.v3_dropped.store(true); return; }
    RoutePayload r{};
    r.step      = p.v3_step.load();
    r.call      = call;
    r.row       = std::uint16_t(row);
    r.count     = std::uint16_t(ids.size());
    for (unsigned j = 0; j < ids.size(); ++j) {
        const int e = ids[j];
        if (e < 0 || std::uint32_t(e) >= p.schema.experts) { p.v3_dropped.store(true); return; }
        r.ids[j] = std::uint16_t(e);
    }
    r.hit_mask  = std::uint16_t(hit_mask);
    r.file_mask = std::uint16_t(file_mask);
    r.ratio     = ratio;
    p.writer->emit(Kind::Route, p.v3_open.load() ? 0 : 0x80, r);
}
void RouteTrace::wait(route_trace_v3::Domain domain, std::uint32_t sequence, std::uint32_t layer,
                      std::uint64_t enter, std::uint64_t exit, std::uint32_t lost) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled) return;
    if (exit < enter) { p.v3_dropped.store(true); return; }
    WaitPayload w{};
    w.step     = p.v3_step.load();
    w.sequence = sequence;
    w.layer    = std::uint16_t(layer);
    w.domain   = std::uint8_t(domain);
    w.lost     = lost;
    w.enter    = enter;
    w.exit     = exit;
    p.writer->emit(Kind::Wait, p.v3_open.load() ? 0 : 0x80, w);
}
void RouteTrace::request(route_trace_v3::RequestEvent event, std::uint64_t request,
                         std::uint32_t prompt_tokens, std::uint32_t reused_tokens,
                         std::uint32_t generated, std::uint32_t reasoning, std::uint32_t finish) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled) return;
    RequestPayload r{};
    r.request       = request;
    r.event         = std::uint8_t(event);
    r.finish        = std::uint8_t(finish);
    r.prompt_tokens = prompt_tokens;
    r.reused_tokens = reused_tokens;
    r.generated     = generated;
    r.reasoning     = reasoning;
    r.t_ns          = p.time();
    p.writer->emit(Kind::Request, 0, r);
}
void RouteTrace::stream(const char* name, const void* cuda_stream) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled || !p.stream_id_fn || !p.ctx_fn || !cuda_stream) return;
    CUcontext ctx = nullptr;
    if (p.ctx_fn(&ctx) != CUDA_SUCCESS || ctx == nullptr) return;
    std::uint32_t id = 0;
    if (p.stream_id_fn(ctx, static_cast<CUstream>(const_cast<void*>(cuda_stream)), 0, &id) != CUPTI_SUCCESS) return;
    StreamPayload s{};
    s.stream = id;
    std::strncpy(s.name, name, sizeof s.name - 1);
    p.writer->emit(Kind::Stream, 0, s);
}
void RouteTrace::dropped() noexcept { impl_->v3_dropped.store(true); }
} // namespace ninfer
#else
namespace ninfer {
struct RouteTrace::Impl {};
RouteTrace::RouteTrace(const std::filesystem::path&) {
    throw std::runtime_error("--route-trace requires Linux and CUDA 13.3 CUPTI");
}
RouteTrace::RouteTrace(const std::filesystem::path&, const Schema&) {
    throw std::runtime_error("--route-trace requires Linux and CUDA 13.3 CUPTI");
}
RouteTrace::~RouteTrace() = default;
bool RouteTrace::v3() const noexcept { return false; }
bool RouteTrace::enabled() const noexcept { return false; }
void RouteTrace::begin() {}
void RouteTrace::end(bool, bool) {}
void RouteTrace::draft(std::uint32_t, std::uint32_t) {}
void RouteTrace::route(std::uint32_t, std::uint32_t, std::span<const int>,
                       std::uint32_t, std::uint32_t, std::uint64_t, float) {}
void RouteTrace::step_begin(Phase, std::uint32_t, std::uint64_t) {}
void RouteTrace::forward(std::uint32_t) {}
void RouteTrace::step_end(Phase, std::uint32_t, const StepCounts&) {}
std::uint32_t RouteTrace::call(const Call&) { return 0; }
void RouteTrace::route(std::uint32_t, std::uint32_t, std::span<const int>, std::uint32_t,
                       std::uint32_t, float) {}
void RouteTrace::wait(route_trace_v3::Domain, std::uint32_t, std::uint32_t, std::uint64_t,
                      std::uint64_t, std::uint32_t) {}
void RouteTrace::request(route_trace_v3::RequestEvent, std::uint64_t, std::uint32_t, std::uint32_t,
                         std::uint32_t, std::uint32_t, std::uint32_t) {}
void RouteTrace::stream(const char*, const void*) {}
void RouteTrace::dropped() noexcept {}
void RouteTrace::offer(std::shared_ptr<RouteTrace>) noexcept {}
void RouteTrace::withdraw_offer() noexcept {}
std::uint32_t RouteTrace::adopted() noexcept { return 0; }
std::shared_ptr<RouteTrace> RouteTrace::take_offered() { return nullptr; }
} // namespace ninfer
#endif
