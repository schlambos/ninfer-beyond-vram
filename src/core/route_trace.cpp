#include "core/route_trace.h"
#include "core/route_trace_writer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sys/resource.h>

#if defined(__linux__) && __has_include(<cupti.h>) && !defined(NINFER_ROUTE_TRACE_HOST_TEST)
#include <cupti.h>
#endif

#if defined(__linux__) && defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130301 && \
    !defined(NINFER_ROUTE_TRACE_HOST_TEST)
#define NINFER_RT_HAS_CUPTI 1
#else
#define NINFER_RT_HAS_CUPTI 0
#endif

#if NINFER_RT_HAS_CUPTI
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace ninfer {
namespace {
using namespace route_trace_v3;

// V1/V2 (Mistral 5) record framing: unchanged from M4.
struct V1Activity {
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
static_assert(sizeof(V1Record) == 64 && sizeof(V1Activity) == 24);

constexpr std::uint64_t kDefaultLimitBytes = 1ULL << 30;
// A Stream record with this stream id names a kernel (by its name hash) instead of a stream.
constexpr std::uint32_t kKernelNameStream = 0xFFFFFFFFu;
constexpr std::size_t kMaxKernelNames = 256;
constexpr std::uint64_t kClockIntervalNs = 1'000'000'000ULL; // calibrate at most once per second

std::uint64_t steady_ns() noexcept {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}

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

bool phase_needs_forward(Phase p) noexcept {
    return p == Phase::Prefill || p == Phase::PromptTail || p == Phase::Decode ||
           p == Phase::Verify || p == Phase::Control || p == Phase::Branch;
}

struct V3ClosedInterval {
    std::uint32_t lo_exclusive = 0; // the step's base_sequence
    std::uint32_t hi_inclusive = 0; // highest sequence served before the step closed
    std::uint32_t step = 0;
};

struct V3OpenCall {
    std::uint32_t step = 0;
    std::uint32_t rows_expected = 0;
    std::uint32_t rows_emitted = 0;
};
} // namespace

struct RouteTrace::Impl {
    inline static std::atomic<Impl*> owner{nullptr};
    std::mutex mutex; // V1 write serialization and CUPTI kernel-name table
    std::FILE* out = nullptr;
    std::filesystem::path path;
    std::uint64_t bytes = 0, last = 0;
    std::atomic<bool> failed{false}, enabled{false};
    V1Record step{};
    rusage usage{};

#if NINFER_RT_HAS_CUPTI
    void* lib = nullptr;
    decltype(&cuptiActivityRegisterCallbacks) cuptiActivityRegisterCallbacks_fn = nullptr;
    decltype(&cuptiActivityEnable) cuptiActivityEnable_fn = nullptr;
    decltype(&cuptiActivityDisable) cuptiActivityDisable_fn = nullptr;
    decltype(&cuptiActivityGetNextRecord) cuptiActivityGetNextRecord_fn = nullptr;
    decltype(&cuptiActivityGetNumDroppedRecords) cuptiActivityGetNumDroppedRecords_fn = nullptr;
    decltype(&cuptiActivityFlushAll) cuptiActivityFlushAll_fn = nullptr;
    decltype(&cuptiGetTimestamp) cuptiGetTimestamp_fn = nullptr;
    decltype(&cuptiGetStreamIdEx) stream_id_fn = nullptr;
    decltype(&cuCtxGetCurrent) ctx_fn = nullptr;
#endif

    // V3 state. `v3_mutex` guards every field below and every V3 `writer->emit` call that
    // touches step/call state, so index assignment and record emission are one atomic order
    // (no v3_call fetch_add outside the write lock). Lock order is always v3_mutex -> Writer.
    bool is_v3 = false;
    Schema schema{};
    std::unique_ptr<Writer> writer;
    std::mutex v3_mutex;
    std::atomic<bool> v3_dropped{false}, v3_aborted{false};
    bool v3_open = false;
    bool v3_step_begin_emitted = false;
    std::uint32_t v3_step = 0; // last assigned step id (first step is 1)
    std::uint32_t v3_base_sequence = 0;
    Phase v3_begin_hint = Phase::Unknown;
    Phase v3_cur_phase = Phase::Unknown; // locked once StepBegin is emitted
    std::uint32_t v3_step_rows = 0;
    std::uint64_t v3_step_request = 0;
    std::uint64_t v3_step_t_begin = 0;
    std::uint64_t v3_forwards = 0, v3_width_sum = 0;
    std::uint32_t v3_step_calls = 0;
    std::uint64_t v3_step_route_calls = 0;
    std::uint32_t v3_next_call_id = 0; // 0 then pre-increment -> call_id starts at 1
    std::uint32_t highest_seq_served = 0;
    int last_sweep_layer = -1;
    std::uint16_t sweep_pass_count = 0, cur_sweep_pass = 0;
    std::uint64_t v3_last_clock_ns = 0;
    std::vector<V3ClosedInterval> v3_intervals;
    std::unordered_map<std::uint32_t, V3OpenCall> v3_open_calls;
    std::array<std::uint32_t, kMaxKernelNames> names{};
    std::size_t name_count = 0;

    std::uint64_t time() const noexcept {
#if NINFER_RT_HAS_CUPTI
        if (schema.clock_fn == nullptr && cuptiGetTimestamp_fn != nullptr) {
            std::uint64_t t = 0;
            if (cuptiGetTimestamp_fn(&t) == CUPTI_SUCCESS) { return t; }
            return 0;
        }
#endif
        if (schema.clock_fn != nullptr) { return schema.clock_fn(); }
        return steady_ns();
    }

    void write(const void* p, std::size_t n) {
        std::lock_guard lock(mutex);
        if (failed || !out) return;
        if ((bytes += n) > kDefaultLimitBytes || std::fwrite(p, 1, n, out) != n) failed = true;
    }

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

    void emit_activity(const ActivityPayload& a, const char* kernel_name) {
        if (!is_v3 || !enabled.load(std::memory_order_relaxed)) return;
        if (!(a.end >= a.start && a.start != 0)) {
            v3_dropped.store(true, std::memory_order_relaxed);
            writer->mark_dropped();
            return;
        }
        ActivityPayload out = a;
        if (kernel_name != nullptr && kernel_name[0] != '\0') {
            out.name_hash = fnv1a32(kernel_name);
            out.cls       = std::uint8_t(
                activity_class_for_wait(classify_wait_kernel_name(kernel_name),
                                        static_cast<ActivityClass>(a.cls)));
            name_kernel(out.name_hash, kernel_name);
        }
        writer->emit(Kind::Activity, 0, out);
    }

#if NINFER_RT_HAS_CUPTI
    template <class T>
    static T symbol(void* handle, const char* name) {
        auto f = reinterpret_cast<T>(dlsym(handle, name));
        if (!f) throw std::runtime_error(std::string("route trace: CUPTI lacks ") + name);
        return f;
    }
    static void check(CUptiResult result) {
        if (result != CUPTI_SUCCESS) {
            throw std::runtime_error("route trace: CUPTI error " + std::to_string(int(result)));
        }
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
                    V1Activity a{};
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
                if (item->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                    auto* k = reinterpret_cast<CUpti_ActivityKernel12*>(item);
                    a.cls        = std::uint8_t(ActivityClass::Kernel);
                    a.stream     = k->streamId;
                    a.correlation = k->correlationId;
                    a.graph      = k->graphId;
                    a.graph_node = k->graphNodeId;
                    a.start      = k->start;
                    a.end        = k->end;
                    a.name_hash  = fnv1a32(k->name);
                    p->emit_activity(a, k->name);
                    continue;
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
                p->emit_activity(a, nullptr);
            }
            std::size_t drops = 0;
            if ((valid && result != CUPTI_ERROR_MAX_LIMIT_REACHED) ||
                p->cuptiActivityGetNumDroppedRecords_fn(ctx, stream, &drops) != CUPTI_SUCCESS ||
                drops) {
                p->failed = true;
                p->v3_dropped.store(true, std::memory_order_relaxed);
                if (p->writer) { p->writer->mark_dropped(); }
            }
        }
        std::free(buf);
    }
#endif

    // Must be called with v3_mutex held.
    std::uint32_t step_for_sequence_locked(std::uint32_t sequence) const noexcept {
        if (sequence == 0) { return 0; }
        if (v3_open && sequence > v3_base_sequence) { return v3_step; }
        // Closed intervals are non-overlapping and sorted by hi_inclusive ascending.
        const auto it = std::lower_bound(
            v3_intervals.begin(), v3_intervals.end(), sequence,
            [](const V3ClosedInterval& iv, std::uint32_t s) { return iv.hi_inclusive < s; });
        if (it != v3_intervals.end() && sequence > it->lo_exclusive) { return it->step; }
        return 0;
    }

    // Must be called with v3_mutex held. Emits buffered StepBegin once with `phase`.
    void emit_step_begin_locked(Phase phase) {
        StepBeginPayload s{};
        s.step          = v3_step;
        s.phase         = std::uint8_t(phase);
        s.rows          = std::uint8_t(std::min<std::uint32_t>(v3_step_rows, 0xFF));
        s.width         = std::uint16_t(std::min<std::uint64_t>(v3_width_sum, 0xFFFF));
        s.request       = v3_step_request;
        s.t_ns          = v3_step_t_begin;
        s.base_sequence = v3_base_sequence;
        v3_cur_phase    = phase;
        v3_step_begin_emitted = true;
        writer->emit(Kind::StepBegin, 0, s);
    }

    void emit_clock_locked() {
        if (!writer || !writer->open()) { return; }
        ClockPayload c{};
        c.ref_before = time();
        c.host_before = steady_ns();
        c.host_after = steady_ns();
        c.ref_after  = time();
        if (c.ref_after < c.ref_before) { c.ref_after = c.ref_before; }
        v3_last_clock_ns = c.ref_after;
        writer->emit(Kind::Clock, 0, c);
    }

    Phase resolve_unemitted_phase_locked(Phase close_hint) const noexcept {
        if (close_hint == Phase::Idle || v3_begin_hint == Phase::Idle) { return Phase::Idle; }
        if (v3_begin_hint == Phase::Warmup) { return Phase::Warmup; }
        Phase p = v3_cur_phase != Phase::Unknown ? v3_cur_phase : v3_begin_hint;
        if (v3_forwards == 0 && v3_step_route_calls == 0) {
            return Phase::Deferred;
        }
        if (p == Phase::Unknown || p == Phase::Deferred || p == Phase::Idle) {
            return v3_step_route_calls > 0 ? Phase::Prefill : Phase::Deferred;
        }
        return p;
    }

    // Must be called with v3_mutex held; closes the open step and writes its StepEnd.
    void close_step_locked(Phase close_hint, const StepCounts& counts) noexcept {
        if (!v3_open) return;
        const Phase phase = v3_step_begin_emitted ? v3_cur_phase
                                                  : resolve_unemitted_phase_locked(close_hint);
        if (!v3_step_begin_emitted) { emit_step_begin_locked(phase); }
        rusage now{};
        getrusage(RUSAGE_SELF, &now);
        StepEndPayload s{};
        s.step      = v3_step;
        s.phase     = std::uint8_t(phase);
        s.rows      = std::uint8_t(std::min<std::uint32_t>(v3_step_rows, 0xFF));
        s.width     = std::uint16_t(std::min<std::uint64_t>(v3_width_sum, 0xFFFF));
        s.t_ns      = time();
        s.proposed  = std::uint16_t(std::min<std::uint32_t>(counts.proposed, 0xFFFF));
        s.accepted  = std::uint16_t(std::min<std::uint32_t>(counts.accepted, 0xFFFF));
        s.committed = std::uint16_t(std::min<std::uint32_t>(counts.committed, 0xFFFF));
        s.emitted   = std::uint16_t(std::min<std::uint32_t>(counts.emitted, 0xFFFF));
        s.reasoning = std::uint16_t(std::min<std::uint32_t>(counts.reasoning, 0xFFFF));
        s.visible   = std::uint16_t(std::min<std::uint32_t>(counts.visible, 0xFFFF));
        s.control   = std::uint16_t(std::min<std::uint32_t>(counts.control, 0xFFFF));
        s.calls     = std::uint16_t(std::min<std::uint32_t>(v3_step_calls, 0xFFFF));
        s.minflt    = std::uint32_t(now.ru_minflt - usage.ru_minflt);
        s.majflt    = std::uint32_t(now.ru_majflt - usage.ru_majflt);
        const bool missing_forward = phase_needs_forward(phase) && v3_step_route_calls == 0;
        writer->emit(Kind::StepEnd, missing_forward ? 1 : 0, s);
        if (highest_seq_served > v3_base_sequence) {
            v3_intervals.push_back(V3ClosedInterval{v3_base_sequence, highest_seq_served, v3_step});
        }
        v3_open = false;
        v3_open_calls.clear();
        writer->flush();
    }

    void finish() {
        if (!enabled.exchange(false)) return;
#if NINFER_RT_HAS_CUPTI
        if (!is_v3 || schema.activity) {
            cuptiActivityDisable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
            cuptiActivityDisable_fn(CUPTI_ACTIVITY_KIND_MEMCPY);
        }
        if (cuptiActivityFlushAll_fn(0) != CUPTI_SUCCESS) {
            failed = true;
            v3_dropped.store(true, std::memory_order_relaxed);
        }
#endif
        Impl* expected = this;
        owner.compare_exchange_strong(expected, nullptr);
        if (is_v3) {
            std::lock_guard lock(v3_mutex);
            const bool was_open = v3_open;
            if (v3_open) {
                StepCounts none{};
                close_step_locked(Phase::Idle, none);
            }
            emit_clock_locked();
            Status requested = Status::Complete;
            if (v3_aborted.load(std::memory_order_relaxed) || was_open) {
                requested = Status::Aborted;
            }
            writer->finish(requested, v3_dropped.load(std::memory_order_relaxed) ? 1 : 0);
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
#if NINFER_RT_HAS_CUPTI
        // CUPTI retains callbacks process-wide; keep the library loaded.
#endif
    }
};

RouteTrace::RouteTrace(const std::filesystem::path& path) : RouteTrace(path, Schema{}) {
    // Schema{} (top_k == 0) already selects V1/V2 in the schema constructor.
}

RouteTrace::RouteTrace(const std::filesystem::path& path, const Schema& schema)
    : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    p.path = path;
    p.schema = schema;
    p.is_v3 = schema.top_k != 0;

#if !NINFER_RT_HAS_CUPTI
    if (!p.is_v3) {
        throw std::runtime_error("--route-trace requires Linux and CUDA 13.3 CUPTI");
    }
    if (schema.top_k > kMaxRouteIds || schema.experts == 0) {
        throw std::invalid_argument("route trace V3 needs top_k in 1..16 and an expert count");
    }
    if (Impl::owner.load() != nullptr || !(p.out = std::fopen(path.c_str(), "wbx"))) {
        if (p.out) { std::fclose(p.out); p.out = nullptr; }
        throw std::runtime_error("route trace requires a new writable file");
    }
    p.enabled = true;
#else
    p.lib = dlopen("libcupti.so.13", RTLD_NOW | RTLD_LOCAL);
    if (!p.lib) {
        throw std::runtime_error("route trace: libcupti.so.13 is not loadable (Linux CUDA 13.3 required)");
    }
#define TRACE_API(name) p.name##_fn = Impl::symbol<decltype(&name)>(p.lib, #name)
    TRACE_API(cuptiActivityRegisterCallbacks);
    TRACE_API(cuptiActivityEnable);
    TRACE_API(cuptiActivityDisable);
    TRACE_API(cuptiActivityGetNextRecord);
    TRACE_API(cuptiActivityGetNumDroppedRecords);
    TRACE_API(cuptiActivityFlushAll);
    TRACE_API(cuptiGetTimestamp);
#undef TRACE_API
    p.stream_id_fn =
        reinterpret_cast<decltype(&cuptiGetStreamIdEx)>(dlsym(p.lib, "cuptiGetStreamIdEx"));
    p.ctx_fn = reinterpret_cast<decltype(&cuCtxGetCurrent)>(dlsym(RTLD_DEFAULT, "cuCtxGetCurrent"));

    if (Impl::owner.load() != nullptr || !(p.out = std::fopen(path.c_str(), "wbx"))) {
        if (p.out) { std::fclose(p.out); p.out = nullptr; }
        throw std::runtime_error("route trace requires a new writable file");
    }
    if (p.is_v3 && (schema.top_k == 0 || schema.top_k > kMaxRouteIds || schema.experts == 0)) {
        std::fclose(p.out);
        p.out = nullptr;
        throw std::invalid_argument("route trace V3 needs top_k in 1..16 and an expert count");
    }
#endif

    if (p.is_v3) {
        const Domain header_domain = schema.clock_domain != 0
                                         ? static_cast<Domain>(schema.clock_domain)
                                         : (NINFER_RT_HAS_CUPTI && schema.clock_fn == nullptr
                                                ? Domain::Cupti
                                                : Domain::HostSteady);
        HeaderPayload h{};
        h.version      = kVersion;
        h.record_bytes = std::uint32_t(kRecordBytes);
        h.top_k        = std::uint16_t(schema.top_k);
        h.layers       = std::uint16_t(schema.layers);
        h.experts      = std::uint16_t(schema.experts);
        h.clock        = std::uint8_t(header_domain);
        h.cupti        = (NINFER_RT_HAS_CUPTI && schema.activity) ? 1 : 0;
        h.limit_bytes  = kDefaultLimitBytes;
#if NINFER_RT_HAS_CUPTI
        h.pid          = std::uint32_t(getpid());
#endif
        p.writer = std::make_unique<Writer>(p.out, kDefaultLimitBytes);
        h.start_ns = p.time();
        p.writer->emit(Kind::Header, 0, h);
        p.emit_clock_locked();
        p.v3_last_clock_ns = h.start_ns;
    }

#if NINFER_RT_HAS_CUPTI
    Impl::check(p.cuptiActivityRegisterCallbacks_fn(Impl::request, Impl::complete));
    Impl::owner.store(&p, std::memory_order_release);
    p.enabled.store(true, std::memory_order_release);
    if (!p.is_v3 || schema.activity) {
        Impl::check(p.cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        Impl::check(p.cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_MEMCPY));
    }
#else
    p.enabled.store(true, std::memory_order_release);
#endif
}

void RouteTrace::offer(std::shared_ptr<RouteTrace> trace) noexcept {
    std::lock_guard lock(offer_mutex());
    offered_trace() = std::move(trace);
    adopted_count().store(0, std::memory_order_relaxed);
}
void RouteTrace::withdraw_offer() noexcept {
    std::lock_guard lock(offer_mutex());
    offered_trace().reset();
}
std::uint32_t RouteTrace::adopted() noexcept {
    return adopted_count().load(std::memory_order_relaxed);
}
// The trace a delivery adopts when it was built with none: consumed atomically so exactly one
// delivery can adopt a given offer and adopted() becomes 1.
std::shared_ptr<RouteTrace> RouteTrace::take_offered() {
    std::lock_guard lock(offer_mutex());
    auto t = std::move(offered_trace());
    if (t) { adopted_count().fetch_add(1, std::memory_order_relaxed); }
    return t;
}

RouteTrace::~RouteTrace() = default;
bool RouteTrace::v3() const noexcept { return impl_->is_v3; }
bool RouteTrace::enabled() const noexcept { return impl_->enabled.load(); }

// ---------------------------------------------------------------------------------------------
// V1/V2 (Mistral 5). Byte-compatible with M4; throws on V3 traces.
void RouteTrace::begin() {
    auto& p = *impl_;
    if (p.is_v3) { throw std::logic_error("route trace V3 uses step_begin/step_end"); }
    if (!p.enabled.load()) return;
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
    if (!p.enabled.load()) return;
    auto& r = p.step;
    r.b = p.time();
    rusage now{};
    getrusage(RUSAGE_SELF, &now);
    r.fields[2] = std::uint32_t(now.ru_minflt - p.usage.ru_minflt);
    r.fields[3] = std::uint32_t(now.ru_majflt - p.usage.ru_majflt);
    r.ids[0] = std::uint16_t(prompt);
    r.ids[1] = std::uint16_t(idle);
    p.write(&r, sizeof r);
    p.usage = now;
    p.last = idle ? 0 : r.b;
    if (idle) {
#if NINFER_RT_HAS_CUPTI
        Impl::check(p.cuptiActivityFlushAll_fn(0));
#endif
        std::fflush(p.out);
        // Moving the trace away at a request boundary ends the capture.
        if (!std::filesystem::exists(p.path)) p.finish();
        if (p.failed.load()) std::fprintf(stderr, "route trace: truncated or dropped activity\n");
    }
}
void RouteTrace::route(std::uint32_t layer, std::uint32_t slots, std::span<const int> ids,
                       std::uint32_t hits, std::uint32_t file, std::uint64_t ns, float ratio) {
    auto& p = *impl_;
    if (p.is_v3) { throw std::logic_error("route trace V3 uses call()/route(call_id, row, ...)"); }
    if (!p.enabled.load() || !p.step.step) return;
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
// V3 producer (shared verbatim between Linux+CUPTI builds and host-test builds).
void RouteTrace::step_begin(Phase phase, std::uint32_t rows, std::uint64_t request) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return;
    std::lock_guard lock(p.v3_mutex);
    if (p.v3_open) {
        p.v3_dropped.store(true, std::memory_order_relaxed);
        p.writer->mark_dropped();
        return;
    }
    p.v3_step       = p.v3_step + 1;
    p.v3_base_sequence = p.highest_seq_served;
    p.v3_begin_hint = phase;
    p.v3_cur_phase  = Phase::Unknown;
    p.v3_step_begin_emitted = false;
    p.v3_step_rows  = rows;
    p.v3_step_request = request;
    p.v3_step_t_begin = p.time();
    p.v3_forwards   = 0;
    p.v3_width_sum  = 0;
    p.v3_step_calls = 0;
    p.v3_step_route_calls = 0;
    p.last_sweep_layer = -1;
    p.sweep_pass_count = 0;
    p.cur_sweep_pass = 0;
    p.v3_open       = true;
    getrusage(RUSAGE_SELF, &p.usage);
    if (p.v3_step_t_begin >= p.v3_last_clock_ns &&
        p.v3_step_t_begin - p.v3_last_clock_ns >= kClockIntervalNs) { p.emit_clock_locked(); }
}

void RouteTrace::forward(std::uint32_t width) {
    forward(Phase::Unknown, width);
}

void RouteTrace::forward(Phase phase, std::uint32_t width) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return;
    std::lock_guard lock(p.v3_mutex);
    if (!p.v3_open) {
        p.v3_dropped.store(true, std::memory_order_relaxed);
        p.writer->mark_dropped();
        return;
    }
    p.v3_forwards += 1;
    p.v3_width_sum += width;
    if (!p.v3_step_begin_emitted) {
        Phase resolved = phase != Phase::Unknown ? phase : p.v3_begin_hint;
        if (p.v3_begin_hint == Phase::Warmup) { resolved = Phase::Warmup; }
        else if (resolved == Phase::Unknown || resolved == Phase::Idle || resolved == Phase::Deferred) {
            resolved = Phase::Prefill;
        }
        p.emit_step_begin_locked(resolved);
    }
}

void RouteTrace::step_end(Phase phase, std::uint32_t rows, const StepCounts& counts) {
    auto& p = *impl_;
    (void)rows; // StepEnd.rows always repeats StepBegin.rows
    if (!p.is_v3 || !p.enabled.load()) return;
    bool end_idle_capture = false;
    {
        std::lock_guard lock(p.v3_mutex);
        if (!p.v3_open) { return; }
        const bool close_idle = (phase == Phase::Idle);
        p.close_step_locked(phase, counts);
        if (p.time() >= p.v3_last_clock_ns && p.time() - p.v3_last_clock_ns >= kClockIntervalNs) {
            p.emit_clock_locked();
        }
        end_idle_capture = close_idle && !std::filesystem::exists(p.path);
    }
    if (end_idle_capture) { p.finish(); }
}

std::uint32_t RouteTrace::call(const Call& c) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return 0;
    std::lock_guard lock(p.v3_mutex);
    CallPayload out{};
    if (c.pairs > 0x7ffffU) { p.writer->mark_dropped(); }
    out.pairs        = std::uint16_t(c.pairs & 0xffffU);
    out.layer        = std::uint16_t(c.layer);
    out.routes       = std::uint16_t(std::min<std::uint32_t>(c.routes, 0xFFFF));
    out.hits         = std::uint16_t(std::min<std::uint32_t>(c.hits, 0xFFFF));
    out.ram          = std::uint16_t(std::min<std::uint32_t>(c.ram, 0xFFFF));
    out.file         = std::uint16_t(std::min<std::uint32_t>(c.file, 0xFFFF));
    out.la_gpu       = std::uint16_t(std::min<std::uint32_t>(c.la_gpu, 0xFFFF));
    out.la_nvme      = std::uint16_t(std::min<std::uint32_t>(c.la_nvme, 0xFFFF));
    out.slots        = std::uint16_t(std::min<std::uint32_t>(c.slots, 0xFFFF));
    out.service_us   = std::uint32_t(std::min<std::uint64_t>(c.service_ns / 1000, 0xFFFFFFFFULL));
    out.copied_bytes = c.copied_bytes;
    out.read_bytes   = c.read_bytes;

    bool attributed = false;
    std::uint16_t pass = 0;
    std::uint32_t step_id = 0;
    if ((c.flags & kCallSweep) != 0) {
        // Host-thread sweep plan or chunk load: belongs to the currently open engine step.
        out.sequence = 0;
        if (p.v3_open) {
            attributed = true;
            step_id    = p.v3_step;
            if ((c.flags & kCallChunk) != 0) {
                pass = p.cur_sweep_pass;
            } else {
                if (p.last_sweep_layer < 0 || int(c.layer) <= p.last_sweep_layer) {
                    p.cur_sweep_pass = p.sweep_pass_count;
                    p.sweep_pass_count = std::uint16_t(std::min<unsigned>(p.sweep_pass_count + 1, 0xFFFF));
                }
                p.last_sweep_layer = int(c.layer);
                pass = p.cur_sweep_pass;
                p.v3_step_route_calls += 1;
            }
        }
    } else {
        // Delivery worker serve() call: explicit handshake sequence determines its step.
        out.sequence = c.sequence;
        step_id = p.step_for_sequence_locked(c.sequence);
        attributed = step_id != 0 && c.layer < std::max<std::uint32_t>(p.schema.layers, 1);
        if (attributed) {
            std::uint32_t base_seq = p.v3_base_sequence;
            if (step_id == p.v3_step && p.v3_open) {
                p.highest_seq_served = std::max(p.highest_seq_served, c.sequence);
                p.v3_step_route_calls += 1;
            } else {
                const auto it = std::lower_bound(
                    p.v3_intervals.begin(), p.v3_intervals.end(), c.sequence,
                    [](const V3ClosedInterval& iv, std::uint32_t s) { return iv.hi_inclusive < s; });
                if (it != p.v3_intervals.end() && c.sequence > it->lo_exclusive) {
                    base_seq = it->lo_exclusive;
                }
            }
            const std::uint64_t ordinal = c.sequence - base_seq - 1;
            const std::uint32_t layers = std::max<std::uint32_t>(p.schema.layers, 1);
            const std::uint64_t pass64 = ordinal / layers;
            if (pass64 > 0xFFFF) {
                attributed = false;
            } else {
                pass = std::uint16_t(pass64);
            }
        }
    }
    if (!attributed) { p.v3_dropped.store(true, std::memory_order_relaxed); }
    out.step   = attributed ? step_id : 0;
    out.call_id = ++p.v3_next_call_id;
    out.pass   = attributed ? pass : 0;
    const auto pair_high = (c.pairs >> 12) & kCallPairHigh;
    const std::uint8_t flags = std::uint8_t((c.flags & 0x0F) | pair_high | (attributed ? 0 : 0x80));
    p.writer->emit(Kind::Call, flags, out);
    if (step_id == p.v3_step && p.v3_open && attributed) { p.v3_step_calls += 1; }
    if (attributed && (c.flags & kCallChunk) == 0) {
        V3OpenCall tr{};
        tr.step = out.step;
        tr.rows_expected = c.pairs / (p.schema.top_k ? p.schema.top_k : 1);
        p.v3_open_calls.emplace(out.call_id, tr);
    }
    return out.call_id;
}

void RouteTrace::route(std::uint32_t call_id, std::uint32_t row, std::span<const int> ids,
                       std::uint32_t hit_mask, std::uint32_t file_mask, float ratio) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return;
    std::lock_guard lock(p.v3_mutex);
    RoutePayload r{};
    r.call_id = call_id;
    r.row     = std::uint16_t(row);
    r.count   = std::uint16_t(ids.size());
    if (ids.size() != p.schema.top_k) {
        p.v3_dropped.store(true, std::memory_order_relaxed);
        p.writer->mark_dropped();
        return;
    }
    for (unsigned j = 0; j < ids.size(); ++j) {
        const int e = ids[j];
        if (e < 0 || std::uint32_t(e) >= p.schema.experts) {
            p.v3_dropped.store(true, std::memory_order_relaxed);
            p.writer->mark_dropped();
            return;
        }
        r.ids[j] = std::uint16_t(e);
    }
    r.hit_mask  = std::uint16_t(hit_mask);
    r.file_mask = std::uint16_t(file_mask);
    r.ratio     = ratio;

    const auto it = p.v3_open_calls.find(call_id);
    if (it == p.v3_open_calls.end() || row >= it->second.rows_expected) {
        r.step = 0;
        p.v3_dropped.store(true, std::memory_order_relaxed);
        p.writer->emit(Kind::Route, 0x80, r);
        return;
    }
    r.step = it->second.step;
    p.writer->emit(Kind::Route, 0, r);
    ++it->second.rows_emitted;
    if (it->second.rows_emitted >= it->second.rows_expected && it->second.rows_expected > 0) {
        p.v3_open_calls.erase(it);
    }
}

void RouteTrace::wait(route_trace_v3::Domain domain, std::uint32_t sequence, std::uint32_t layer,
                      std::uint64_t enter, std::uint64_t exit, std::uint32_t lost) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return;
    std::lock_guard lock(p.v3_mutex);
    if (exit < enter) {
        p.v3_dropped.store(true, std::memory_order_relaxed);
        p.writer->mark_dropped();
        return;
    }
    WaitPayload w{};
    const std::uint32_t owner_step = p.step_for_sequence_locked(sequence);
    w.step     = owner_step;
    w.sequence = sequence;
    w.layer    = std::uint16_t(layer);
    w.domain   = std::uint8_t(domain);
    w.lost     = lost;
    w.enter    = enter;
    w.exit     = exit;
    p.writer->emit(Kind::Wait, owner_step != 0 ? 0 : 0x80, w);
}

void RouteTrace::request(route_trace_v3::RequestEvent event, std::uint64_t request,
                         std::uint32_t prompt_tokens, std::uint32_t reused_tokens,
                         std::uint32_t generated, std::uint32_t reasoning, std::uint32_t finish) {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return;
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
    if (!p.is_v3 || !p.enabled.load() || !cuda_stream || name == nullptr) return;
#if NINFER_RT_HAS_CUPTI
    if (!p.stream_id_fn || !p.ctx_fn) return;
    CUcontext ctx = nullptr;
    if (p.ctx_fn(&ctx) != CUDA_SUCCESS || ctx == nullptr) return;
    std::uint32_t id = 0;
    if (p.stream_id_fn(ctx, static_cast<CUstream>(const_cast<void*>(cuda_stream)), 0, &id) != CUPTI_SUCCESS) return;
#else
    const std::uint32_t id =
        std::uint32_t(reinterpret_cast<std::uintptr_t>(cuda_stream) & 0x7FFFFFFFu) + 1u;
#endif
    StreamPayload s{};
    s.stream = id;
    std::strncpy(s.name, name, sizeof s.name - 1);
    p.writer->emit(Kind::Stream, 0, s);
}

void RouteTrace::dropped() noexcept {
    impl_->v3_dropped.store(true, std::memory_order_relaxed);
    if (impl_->writer) { impl_->writer->mark_dropped(); }
}

void RouteTrace::abort() noexcept {
    impl_->v3_aborted.store(true, std::memory_order_relaxed);
}

void RouteTrace::calibrate_clock() {
    auto& p = *impl_;
    if (!p.is_v3 || !p.enabled.load()) return;
    std::lock_guard lock(p.v3_mutex);
    p.emit_clock_locked();
}

void RouteTrace::activity(std::uint8_t cls, std::uint32_t stream, std::uint32_t correlation,
                          std::uint32_t graph, std::uint64_t graph_node, std::uint64_t start,
                          std::uint64_t end, std::uint64_t bytes, const char* kernel_name) {
    ActivityPayload a{};
    a.cls       = cls;
    a.stream    = stream;
    a.correlation = correlation;
    a.graph     = graph;
    a.graph_node = graph_node;
    a.start     = start;
    a.end       = end;
    a.bytes     = bytes;
    impl_->emit_activity(a, kernel_name);
}

} // namespace ninfer
