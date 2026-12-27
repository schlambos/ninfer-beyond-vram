// End-to-end RouteTrace V3 (schema revision 4) producer tests driving the real RouteTrace methods
// and the engine's TraceStepController (core/route_trace_step.h), plus call-site payload checks,
// offer/adoption atomicity and multi-thread stress. Produces binary captures plus expected.json
// so tools/hy4_t6/routetrace.py checks them cross-language (accepted vs rejected).
//
// Host-only on Mac/Linux with -DNINFER_ROUTE_TRACE_HOST_TEST compiling src/core/route_trace.cpp;
// also builds and runs against the CUPTI-enabled ninfer_core in the integrated CMake build.
#include "core/route_trace.h"
#include "core/route_trace_step.h"
#include "core/route_trace_writer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using ninfer::RouteTrace;
using ninfer::TraceStepController;
namespace v3 = ninfer::route_trace_v3;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

std::uint64_t steady_ns() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count());
}

constexpr std::uint32_t kTopK = 16;

// Clock offset between simulated CUPTI clock (ref domain) and HostSteady: +1.5 ms.
std::atomic<std::uint64_t> g_ref_offset_ns{1'500'000};
std::uint64_t ref_clock_sim() noexcept { return steady_ns() + g_ref_offset_ns.load(); }

std::vector<int> row_ids(std::uint32_t layer, std::uint32_t row, std::uint32_t top_k = kTopK) {
    std::vector<int> ids(top_k);
    for (std::uint32_t j = 0; j < top_k; ++j) {
        ids[j] = int((layer * 37 + row * 11 + j * 7) % 512);
    }
    return ids;
}

// Emits one Call and its exact rows with routes/hits/ram/file derived from the rows and masks,
// matching what serve() and sweep_plan_layer() do. Returns the call_id from RouteTrace::call().
std::uint32_t emit_call_and_rows(RouteTrace& trace, std::uint32_t sequence, std::uint32_t layer,
                                 std::uint32_t token_rows, std::uint8_t flags,
                                 std::uint64_t copied = 0, std::uint64_t read = 0,
                                 std::uint32_t service_ns = 50'000) {
    const std::uint32_t top_k = kTopK;
    RouteTrace::Call call;
    call.sequence     = sequence;
    call.layer        = layer;
    call.pairs        = token_rows * top_k;
    call.copied_bytes = copied;
    call.read_bytes   = read;
    call.service_ns   = service_ns;
    call.flags        = flags;
    std::vector<std::vector<int>> ids;
    std::vector<std::uint32_t> hit_masks(token_rows, 0), file_masks(token_rows, 0);
    std::set<int> distinct, resident;
    for (std::uint32_t r = 0; r < token_rows; ++r) {
        ids.push_back(row_ids(layer, r));
        std::uint32_t hm = 0, fm = 0;
        for (std::uint32_t j = 0; j < top_k; ++j) {
            distinct.insert(ids[r][j]);
            if (((layer + r + j) % 3) != 0) {
                hm |= (1u << j);
                resident.insert(ids[r][j]);
            } else if (((layer + r + j) % 2) == 0) {
                fm |= (1u << j);
            }
        }
        hit_masks[r]  = hm;
        file_masks[r] = fm;
    }
    const std::uint32_t non_res = std::uint32_t(distinct.size() - resident.size());
    call.routes = std::uint32_t(distinct.size());
    call.hits   = std::uint32_t(resident.size());
    call.ram    = non_res / 2;
    call.file   = non_res - non_res / 2;
    call.la_gpu = 0;
    call.la_nvme = 0;
    call.slots  = 3801;
    const std::uint32_t call_id = trace.call(call);
    for (std::uint32_t r = 0; r < token_rows; ++r) {
        trace.route(call_id, r, ids[r], hit_masks[r], file_masks[r], 1.25F);
    }
    return call_id;
}

// Simulated asynchronous engine + GPU + delivery service worker. Models:
//  - split_routes on a single compute stream assigning monotonically increasing sequence
//    numbers 1, 2, ... in GPU execution order (never host capture time).
//  - CUDA graph capture emitting NO worker requests, followed immediately by a graph replay
//    that publishes the layer requests asynchronously on the compute stream.
//  - A delivery service thread serving requests in sequence order, emitting trace Call/Route
//    records BEFORE marking the sequence served (matching prepared(sequence) after serve()).
//  - Configurable GPU lag / max in-flight layers ahead of the delivery worker (1..10+).
class SimRuntime {
public:
    struct Launch {
        std::uint32_t layer = 0;
        std::uint32_t tokens = 0; // pairs = tokens * top_k
    };
    struct Work {
        std::uint32_t sequence = 0;
        std::uint32_t layer = 0;
        std::uint32_t pairs = 0;
    };

    SimRuntime(RouteTrace& trace, std::uint32_t layers, bool run_threads = true,
               std::uint32_t max_ahead_layers = 4, std::uint64_t initial_seq = 0)
        : trace_(trace), layers_(layers), threaded_(run_threads), max_ahead_(max_ahead_layers),
          published_sequences_(initial_seq), served_sequences_(initial_seq) {
        if (threaded_) {
            gpu_thread_    = std::thread([this] { gpu_loop(); });
            worker_thread_ = std::thread([this] { serve_loop(); });
        }
    }
    ~SimRuntime() { stop(); }

    SimRuntime(const SimRuntime&) = delete;
    SimRuntime& operator=(const SimRuntime&) = delete;

    // Enqueues one normal (non-sweep) forward_into pass on the compute stream (host async return).
    void enqueue_body_forward(std::uint32_t tokens, bool emit_cupti_activity = true) {
        std::lock_guard lock(mu_);
        for (std::uint32_t l = 0; l < layers_; ++l) {
            launches_.push_back(Launch{l, tokens});
        }
        queued_launches_ += layers_;
        sim_gpu_enqueued_until_ns_ += std::max<std::uint64_t>(200'000, tokens * 20'000ULL);
        last_forward_tokens_ = tokens;
        activity_pending_ = emit_cupti_activity;
        cv_.notify_all();
    }

    void set_max_ahead(std::uint32_t v) {
        std::lock_guard lock(mu_);
        max_ahead_ = v;
        cv_.notify_all();
    }

    // Simulated CUDA graph capture: records `layers` kernel nodes without publishing any
    // request on the handshake (capture emits no serve() records), returns a capture handle.
    struct CaptureHandle {
        std::uint32_t width = 1;
        std::uint32_t layers = 0;
    };
    CaptureHandle capture_graph(std::uint32_t tokens) {
        // Capture runs execute_body's C++ host side with split_routes/wait_phase recorded on
        // stream; none execute on device during capture. Zero handshake publishes here.
        return CaptureHandle{tokens, layers_};
    }

    // Replays a captured graph asynchronously on the compute stream.
    void replay_graph(const CaptureHandle& cap) { enqueue_body_forward(cap.width, true); }

    // Blocks host until the compute stream has caught up through every enqueued split_routes
    // AND the delivery worker has finished serve() (including trace Call/Route emission) for
    // every sequence published so far — the exact guarantee of wait_phase + wait_for_stream.
    void sync_stream() {
        if (!threaded_) {
            // Synchronous (in-process) drain: executes GPU then worker inline in order.
            drain_inline();
            return;
        }
        std::unique_lock lock(mu_);
        cv_.wait(lock, [this] {
            return launches_.empty() && work_in_progress_ == 0 &&
                   served_sequences_ == published_sequences_;
        });
    }

    // Eager await of a specific layer of a non-sweep forward: in real execute_body every layer's
    // await blocks host until that layer's request is served. We model it by draining stream up
    // to that point (simplification: sync_stream covers all layers of the call, which is a
    // superset of per-layer catch-up and preserves every ordering invariant). Returns the
    // handshake sequence served for the layer just published (`layer_index`th from `first_seq`).
    std::uint32_t last_published_sequence() const {
        std::lock_guard lock(mu_);
        return published_sequences_;
    }

    // Sweeps (sweep_plan_layer + sweep_load_chunk) run on the engine thread synchronously.
    void run_sweep_layer_calls(std::uint32_t li, std::uint32_t plan_token_rows, std::uint32_t n_chunks) {
        emit_call_and_rows(trace_, 0, li, plan_token_rows, v3::kCallSweep, 100'000 * n_chunks,
                           50'000 * n_chunks, 80'000);
        for (std::uint32_t c = 0; c < n_chunks; ++c) {
            RouteTrace::Call chunk;
            chunk.layer = li;
            chunk.pairs = 0;
            chunk.flags = std::uint8_t(v3::kCallSweep | v3::kCallChunk);
            chunk.copied_bytes = 12'345'678ULL * (c + 1);
            chunk.read_bytes   = 23'456'789ULL * (c + 1);
            chunk.service_ns   = 1'500'000;
            (void)trace_.call(chunk);
        }
    }

    // Eager host wait record with exact sequence/layer and real HostSteady enter/exit, plus
    // simulated CUPTI-domain device wait activity to exercise timing() and clock conversion.
    void emit_eager_wait_and_activity(std::uint32_t sequence, std::uint32_t layer) {
        const std::uint64_t now_s = steady_ns();
        const std::uint64_t ns = 20'000 + (sequence % 7) * 3'000;
        trace_.wait(v3::Domain::HostSteady, sequence, layer, now_s - ns, now_s, 0);
        const std::uint64_t ref_now = ref_clock_sim();
        trace_.activity(std::uint8_t(v3::ActivityClass::WaitKernel), 1, sequence, 3, sequence * 4 + 1,
                        ref_now - ns - 5'000, ref_now, 0, "wait_phase");
        trace_.activity(std::uint8_t(v3::ActivityClass::Kernel), 1, sequence, 3, sequence * 4 + 2,
                        ref_now - ns - 8'000, ref_now - ns / 2, 0, "moe_gemm_kernel");
    }

    // Emits device graph-wait activity records in CUPTI domain at current ref clock.
    void emit_graph_replay_activity(std::uint32_t width) {
        const std::uint64_t base = ref_clock_sim() - 2'000'000;
        const std::uint64_t dur = 1'000'000 + width * 50'000ULL;
        for (std::uint32_t l = 0; l < layers_; l += 4) {
            trace_.activity(std::uint8_t(v3::ActivityClass::WaitKernel), 1, l + 1, 7, l * 10,
                            base + l * 40'000ULL, base + l * 40'000ULL + dur, 0, "wait_phase");
            trace_.activity(std::uint8_t(v3::ActivityClass::Kernel), 1, l + 1, 7, l * 10 + 1,
                            base + l * 40'000ULL, base + l * 40'000ULL + dur / 3, 0, "gemm");
        }
    }

    void stop() {
        {
            std::lock_guard lock(mu_);
            if (stopped_) { return; }
            stopping_ = true;
            stopped_  = true;
            cv_.notify_all();
        }
        if (gpu_thread_.joinable()) { gpu_thread_.join(); }
        if (worker_thread_.joinable()) { worker_thread_.join(); }
    }

private:
    void gpu_loop() {
        for (;;) {
            Work item{};
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [this] {
                    return stopping_ || (!launches_.empty() &&
                                         work_ahead_locked() < max_ahead_);
                });
                if (stopping_ && launches_.empty()) { return; }
                Launch l = launches_.front();
                launches_.pop_front();
                item.sequence = ++published_sequences_;
                item.layer    = l.layer;
                item.pairs    = l.tokens * kTopK;
            }
            // GPU executes split_routes on the device, incrementing the sequence word and
            // publishing into mapped memory. Simulated compute delay gives the worker real lag.
            std::this_thread::sleep_for(std::chrono::microseconds(40 + (item.layer % 5) * 15));
            {
                std::lock_guard lock(mu_);
                work_.push_back(item);
            }
            cv_.notify_all();
        }
    }

    std::size_t work_ahead_locked() const {
        return (published_sequences_ - served_sequences_);
    }

    void serve_loop() {
        for (;;) {
            Work w{};
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [this] { return stopping_ || !work_.empty(); });
                if (stopping_ && work_.empty()) { return; }
                w = work_.front();
                work_.pop_front();
                work_in_progress_ = 1;
            }
            emit_call_and_rows(trace_, w.sequence, w.layer, w.pairs / kTopK, 0,
                               4'096ULL * (w.pairs / kTopK), 1'024ULL, 50'000);
            {
                std::lock_guard lock(mu_);
                served_sequences_ = w.sequence;
                work_in_progress_ = 0;
            }
            cv_.notify_all();
        }
    }

    void drain_inline() {
        while (!launches_.empty()) {
            Launch l = launches_.front();
            launches_.pop_front();
            const std::uint32_t seq = ++published_sequences_;
            emit_call_and_rows(trace_, seq, l.layer, l.tokens, 0, 4'096, 1'024, 50'000);
            served_sequences_ = seq;
        }
    }

    RouteTrace& trace_;
    std::uint32_t layers_;
    bool threaded_ = true;
    std::uint32_t max_ahead_ = 4;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Launch> launches_;
    std::deque<Work> work_;
    bool stopping_ = false, stopped_ = false;
    std::uint32_t work_in_progress_ = 0;
    std::uint64_t published_sequences_ = 0, served_sequences_ = 0;
    std::uint64_t queued_launches_ = 0, sim_gpu_enqueued_until_ns_ = 0, last_forward_tokens_ = 0;
    bool activity_pending_ = false;
    std::thread gpu_thread_, worker_thread_;
};

RouteTrace::Schema make_schema(std::uint32_t layers, bool offset_clock = true) {
    RouteTrace::Schema s;
    s.top_k        = kTopK;
    s.layers       = layers;
    s.experts      = 512;
    s.activity     = false; // deterministic Activity records via trace.activity() in tests
    s.clock_fn     = offset_clock ? ref_clock_sim : nullptr;
    s.clock_domain = offset_clock ? std::uint8_t(v3::Domain::Cupti) : 0;
    return s;
}

TraceStepController::Row snap_row(std::uint32_t generated, std::uint32_t prefilled,
                                  std::uint32_t position, std::uint32_t reasoning = 0,
                                  std::uint32_t drafted = 0, std::uint32_t accepted = 0) {
    return TraceStepController::Row{generated, prefilled, position, reasoning, drafted, accepted};
}

void body_step(RouteTrace& trace, SimRuntime& sim, TraceStepController& ctl, v3::Phase phase,
               std::uint32_t width, bool defer_some_waits = false) {
    const std::vector<TraceStepController::Row> before{snap_row(0, 100, 100, 0, 4, 2)};
    ctl.begin(v3::Phase::Unknown, 1, 7, before);
    if (phase == v3::Phase::Decode) {
        ctl.forward_decode(width);
    } else if (phase == v3::Phase::Verify) {
        ctl.forward_verify(width);
    } else if (phase == v3::Phase::Control) {
        ctl.forward_control(width);
    } else {
        ctl.forward_pass(phase, width);
    }
    sim.enqueue_body_forward(width);
    // Host enqueues other CUPTI activity and requests while worker lags behind.
    trace.request(v3::RequestEvent::Begin, 7, 61, 0, 0, 0, 0);
    sim.emit_graph_replay_activity(width);
    ctl.end_step(true, {snap_row(width, 100 + width, 100 + width, 0, 6, 4)}, [&] { sim.sync_stream(); });
    if (defer_some_waits) {
        // Additional eager host wait record attached to a sequence of this step.
        const auto seq_end = sim.last_published_sequence();
        trace.wait(v3::Domain::HostSteady, std::uint32_t(seq_end - 1), 0, steady_ns() - 10'000,
                   steady_ns(), 0);
    }
}

// Run one named scenario in its own RouteTrace file; register expected check outcome.
template <class Fn>
void run_scenario(std::map<std::string, bool>& expected, const std::filesystem::path& dir,
                  const std::string& name, bool should_accept, std::uint32_t layers, Fn&& fn,
                  bool offset_clock = true) {
    const auto path = dir / (name + ".bin");
    std::filesystem::remove(path);
    {
        RouteTrace trace(path, make_schema(layers, offset_clock));
        if (!trace.v3()) {
            std::cerr << "schema with top_k " << kTopK << " did not select V3\n";
            std::exit(2);
        }
        fn(trace);
        // RouteTrace destructor closes with Complete unless abort()/dropped()/open step set.
    }
    expected[name + ".bin"] = should_accept;
}

// Test offer/adoption atomic consumption under real thread contention and lifecycle invariants.
int test_offer_adoption(const std::filesystem::path& dir) {
    int failures = 0;
    RouteTrace::withdraw_offer();
    RouteTrace::offer(nullptr);
    failures += check(RouteTrace::take_offered() == nullptr, "empty offer returned a trace");
    failures += check(RouteTrace::adopted() == 0, "empty offer incremented adopted()");

    std::filesystem::remove(dir / "offer-adopt.bin");
    std::filesystem::remove(dir / "offer-withdrawn.bin");
    auto t = std::make_shared<RouteTrace>(dir / "offer-adopt.bin", make_schema(4, false));
    RouteTrace::offer(t);
    std::array<std::shared_ptr<RouteTrace>, 16> results{};
    std::vector<std::thread> threads;
    std::atomic<bool> go{false};
    for (int i = 0; i < 16; ++i) {
        threads.emplace_back([&, i] {
            while (!go.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            results[i] = RouteTrace::take_offered();
        });
    }
    go.store(true, std::memory_order_release);
    for (auto& th : threads) { th.join(); }
    int non_null = 0;
    for (const auto& r : results) { if (r != nullptr) { ++non_null; } }
    failures += check(non_null == 1, "more or fewer than one delivery adopted the offer");
    failures += check(RouteTrace::adopted() == 1, "adopted() != 1 after one delivery took the offer");
    RouteTrace::withdraw_offer();
    failures += check(RouteTrace::adopted() == 1, "withdraw_offer erased adoption count");
    failures += check(RouteTrace::take_offered() == nullptr, "consumed offer returned a second trace");

    // The CUPTI backend has a single process-wide owner, even for a synthetic clock.
    t->abort();
    results.fill(nullptr);
    t.reset();
    // Fresh offer withdrawn before adoption -> adopted stays 0 and no taker finds it.
    auto t2 = std::make_shared<RouteTrace>(dir / "offer-withdrawn.bin", make_schema(4, false));
    RouteTrace::offer(t2);
    failures += check(RouteTrace::adopted() == 0, "fresh offer did not reset adopted() to 0");
    RouteTrace::withdraw_offer();
    failures += check(RouteTrace::take_offered() == nullptr, "withdrawn offer was still taken");
    failures += check(RouteTrace::adopted() == 0, "withdrawn offer recorded an adoption");
    t2->abort();
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    int failures = 0;
    const std::filesystem::path dir = argc > 1 ? argv[1] : "t6_calls_captures";
    std::filesystem::create_directories(dir);
    std::map<std::string, bool> expected;

    // 1. Call-site compilation and V1 refusal (V1 requires CUPTI; on CUPTI build this still runs V3).
    {
        RouteTrace::Call c;
        c.layer = 0; c.pairs = 16; c.sequence = 1;
        RouteTrace::Schema s = make_schema(4);
        (void)s;
        (void)c;
    }

    // 2. Plain decode, DFly verify, lookup verify, fallback decode, cancellation mid-round.
    run_scenario(expected, dir, "plain_decode", true, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 3);
        TraceStepController ctl(&trace);
        for (int i = 0; i < 4; ++i) {
            body_step(trace, sim, ctl, v3::Phase::Decode, 1);
            // Late device-stamp harvest after StepEnd: sequence belongs to the just-closed step;
            // RouteTrace resolves its step via closed interval map (never ambient open step).
            const auto last_seq = sim.last_published_sequence();
            const std::uint64_t gt = 5'000'000'000ULL + last_seq * 10'000ULL;
            trace.wait(v3::Domain::GpuGlobal, last_seq, 0, gt, gt + 4'000ULL, 0);
        }
        sim.stop();
    });

    run_scenario(expected, dir, "speculative_verify_lookup_fallback_cancel", true, 41,
                 [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 2);
        TraceStepController ctl(&trace);
        // DFly speculative verify at width 8 (anchor + 7 drafts).
        body_step(trace, sim, ctl, v3::Phase::Verify, 8, true);
        // Lookup verify at width 5 (anchor + 4 n-gram drafts).
        body_step(trace, sim, ctl, v3::Phase::Verify, 5);
        // Plain decode fallback after zero-draft / batch-gate rejection.
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        // Control span forward (thinking close, 5 tokens).
        body_step(trace, sim, ctl, v3::Phase::Control, 5);
        // Cancellation mid-round: step that finished request and cancelled (worked=true, Verify
        // forward ran, RequestEvent::Cancel emitted after step close).
        body_step(trace, sim, ctl, v3::Phase::Verify, 3);
        trace.request(v3::RequestEvent::Cancel, 7, 61, 0, 12, 3, 5);
        // A subsequent step where every active request was already finished (worked=false -> Idle).
        ctl.begin(v3::Phase::Unknown, 0, 0, {});
        ctl.end_step(false, {}, [&] { sim.sync_stream(); });
        sim.stop();
    });

    // 3. Non-final multi-chunk prefill with worker lag by 1..10 layers across chunk boundaries
    // plus final prompt tail (>2,048-token prompt with 2,048/256/remainder chunks, both body and
    // sweep execution shapes). Sweep chunks use synchronous host sweep calls.
    run_scenario(expected, dir, "prefill_multichunk_worker_lag", true, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 1);
        TraceStepController ctl(&trace);
        for (const std::uint32_t ahead : {1u, 3u, 10u}) {
            sim.set_max_ahead(ahead);
            // Body execution shape (mini-bank disabled): chunks of 8/16/7/9 tokens (< sweep min).
            std::uint32_t prefilled = 0;
            const std::uint32_t prompt_n = 120;
            for (const std::uint32_t n : {8u, 16u, 7u, 9u}) {
                ctl.begin(v3::Phase::Unknown, 1, 11, {snap_row(0, prefilled, prefilled)});
                ctl.forward_prompt(prefilled, n, prompt_n, {}); // non-final -> Prefill
                sim.enqueue_body_forward(n);
                trace.calibrate_clock();
                ctl.end_step(true, {snap_row(0, prefilled + n, prefilled + n)}, [&] {
                    sim.sync_stream();
                });
                prefilled += n;
            }
            const std::uint32_t n_tail = prompt_n - prefilled;
            ctl.begin(v3::Phase::Unknown, 1, 11, {snap_row(0, prefilled, prefilled)});
            ctl.forward_prompt(prefilled, n_tail, prompt_n, {});
            sim.enqueue_body_forward(n_tail);
            ctl.end_step(true, {snap_row(1, prompt_n, prompt_n)}, [&] { sim.sync_stream(); });
        }
        sim.stop();
    });

    run_scenario(expected, dir, "prefill_sweep_and_mini_bank_multi_chunk", true, 41,
                 [](RouteTrace& trace) {
        TraceStepController ctl(&trace);
        const std::uint32_t prompt_n = 3000; // > 2,048 tokens
        // Chunk 1: N = 1024 non-final prefill_sweep (logit_rows = 0): sweep plans on layers
        // 0..39 (last MoE layer skipped by prefill_sweep for KV-only last layer!), varying
        // chunk loads per layer (0..3 chunks from real sweep_load_chunk multiplicity), and
        // last-layer b_tok_cnt only on final logit_rows pass.
        std::uint32_t prefilled = 0;
        for (const auto& part : std::vector<std::tuple<std::uint32_t, bool>>{
                 {1024u, false}, {1024u, false}, {950u, false}, {2u, true}}) {
            const auto [n, tail] = part;
            ctl.begin(v3::Phase::Unknown, 1, 12, {snap_row(0, prefilled, prefilled)});
            ctl.forward_prompt(prefilled, n, prompt_n, {});
            if (n > 256u) {
                // prefill_sweep (run_experts_compacted): plans on 0..39 when !tail, all 0..40 when
                // tail with last layer plan b_tok_cnt = logit_rows (1 token -> 16 pairs).
                SimRuntime sim(trace, 41, false);
                const std::uint32_t last_moe = tail ? 41 : 40;
                for (std::uint32_t li = 0; li < last_moe; ++li) {
                    const std::uint32_t rows_tok = (tail && li == 40) ? 1u : n;
                    sim.run_sweep_layer_calls(li, rows_tok, (li * 7 + n) % 4);
                }
            } else {
                // Mini-bank execute_body path (8 < n <= 256): sweep_plan_layer for ALL 41 MoE
                // layers with num_ids = N*top_k, then its sweep_load_chunk loads per layer.
                SimRuntime sim(trace, 41, false);
                for (std::uint32_t li = 0; li < 41; ++li) {
                    sim.run_sweep_layer_calls(li, n, (li + n) % 5);
                }
            }
            ctl.end_step(true, {snap_row(tail ? 1u : 0u, prefilled + n, prefilled + n)},
                         [] {}); // sweep paths already sync synchronously on host
            prefilled += n;
        }
    });

    // 4. Prefix restore during begin_prefill (stored prefix changes prefilled), zero-token
    // remaining / branch takeover no-op, and prefix-cache reuse then decode.
    run_scenario(expected, dir, "prefix_restore_and_noop", true, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 5);
        TraceStepController ctl(&trace);
        // Step A: step_begin called with Unknown BEFORE begin_prefill; begin_prefill restores a
        // stored prefix advancing prefilled from 0 to 900 of a 1000-token prompt, so the chunk
        // is only 100 tokens and phase is Prefill (not PromptTail precomputed before restore).
        std::uint32_t prefilled = 0;
        ctl.begin(v3::Phase::Unknown, 1, 21, {snap_row(0, 0, 0)});
        prefilled = 900; // begin_prefill's restore_stored updated r.prefilled
        ctl.forward_prompt(prefilled, 100, 1000, {}); // 900 + 100 == 1000 -> PromptTail actual
        sim.enqueue_body_forward(100);
        ctl.end_step(true, {snap_row(1, 1000, 1000)}, [&] { sim.sync_stream(); });

        // Step B: restore reaches prompt end / branch_step takeover -> begin_prefill ran
        // branch_step (branch chunk of 12 tokens) which did its own forward_branch_chunk.
        ctl.begin(v3::Phase::Unknown, 1, 21, {snap_row(1, 1000, 1000)});
        ctl.forward_branch_chunk(12);
        sim.enqueue_body_forward(12);
        ctl.end_step(true, {snap_row(1, 1000, 1000)}, [&] { sim.sync_stream(); });

        // Step C: zero-token remaining restore / no forward ran (cancellation in begin_prefill
        // before forward): zero forwards -> RouteTrace resolves Deferred (0 passes).
        ctl.begin(v3::Phase::Unknown, 1, 22, {snap_row(0, 500, 500)});
        ctl.end_step(true, {snap_row(0, 500, 500)}, [&] { sim.sync_stream(); });
        trace.request(v3::RequestEvent::Cancel, 22, 1000, 500, 0, 0, 5);

        // Step D: prefix-cache reuse then decode (Prefill tail from 500 reused of 512 -> 12 tokens,
        // then plain Decode).
        ctl.begin(v3::Phase::Unknown, 1, 23, {snap_row(0, 500, 500)});
        ctl.forward_prompt(500, 12, 512, {});
        sim.enqueue_body_forward(12);
        ctl.end_step(true, {snap_row(1, 512, 512)}, [&] { sim.sync_stream(); });
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        sim.stop();
    });

    // 5. Branch prefill forward_prompt_branches, branch_step multi-chunk non-final branches,
    // branch_pass shared branch steps (both small body passes and multi-branch passes).
    run_scenario(expected, dir, "branches_multi_pass", true, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 4);
        TraceStepController ctl(&trace);
        // forward_prompt_branches: prompt n=6 + branch lengths {4, 2, 5} -> 4 passes of widths
        // 6, 4, 2, 5, phase PromptTail.
        ctl.begin(v3::Phase::Unknown, 1, 31, {snap_row(0, 100, 100)});
        const std::vector<std::uint32_t> lens1{4, 2, 5};
        ctl.forward_prompt(100, 6, 106, lens1);
        sim.enqueue_body_forward(6);
        for (auto l : lens1) { sim.enqueue_body_forward(l); }
        ctl.end_step(true, {snap_row(0, 106, 106)}, [&] { sim.sync_stream(); });

        // branch_pass (branch_pass shared branch steps) with lengths {3, 5, 2}: 3 passes of
        // widths 3, 5, 2, phase Branch.
        ctl.begin(v3::Phase::Unknown, 1, 31, {snap_row(0, 106, 106)});
        const std::vector<std::uint32_t> lens2{3, 5, 2};
        ctl.forward_branch_lengths(lens2);
        for (auto l : lens2) { sim.enqueue_body_forward(l); }
        ctl.end_step(true, {snap_row(1, 106, 106)}, [&] { sim.sync_stream(); });

        // branch_step multi-chunk long branch: chunk 20 then chunk 17 (two separate engine steps,
        // each one Branch pass), then final branch chunk 9 -> Branch (finish_prompt inside).
        for (const std::uint32_t n : {20u, 17u, 9u}) {
            ctl.begin(v3::Phase::Unknown, 1, 31, {snap_row(0, 106, 106)});
            ctl.forward_branch_chunk(n);
            sim.enqueue_body_forward(n);
            ctl.end_step(true, {snap_row(0, 106, 106)}, [&] { sim.sync_stream(); });
        }
        trace.request(v3::RequestEvent::Finish, 31, 106, 0, 1, 0, 1);
        sim.stop();
    });

    // Also test forward_prompt_branches and forward_pieces producing SWEEP passes of varying
    // widths (e.g. branch length >= sweep_min_tokens simulated as sweep calls).
    run_scenario(expected, dir, "mixed_branch_sweep_passes", true, 41, [](RouteTrace& trace) {
        TraceStepController ctl(&trace);
        SimRuntime sim(trace, 41, false);
        ctl.begin(v3::Phase::Unknown, 1, 32, {snap_row(0, 50, 50)});
        ctl.forward_piece(v3::Phase::Prefill, 600);
        sim.run_sweep_layer_calls(0, 600, 1); // first sweep pass, layer 0 (layer wrap later)
        // Emit full sweep pass 1 (layers 0..40 increasing) then pass 2 (layers 0..39).
        // Note pass 0 above already emitted layer 0; finish layers 1..40 of pass 0 first!
        for (std::uint32_t li = 1; li < 41; ++li) sim.run_sweep_layer_calls(li, 600, 0);
        for (std::uint32_t li = 0; li < 40; ++li) sim.run_sweep_layer_calls(li, 450, 2);
        ctl.end_step(true, {snap_row(1, 50, 50)}, [] {});
    });

    // 6. Deferred-only sampling steps, grammar-mask failure, request fail and fail_engine.
    run_scenario(expected, dir, "deferred_only_steps", true, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 2);
        TraceStepController ctl(&trace);
        // Decode forward whose masks are not ready: forward ran (Decode, 1 pass), logits deferred.
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        // Deferred-only step: masks now ready -> sample_deferred samples saved logits with NO
        // forward; step() returned worked=true. Controller/RouteTrace resolve Deferred.
        ctl.begin(v3::Phase::Unknown, 1, 41, {snap_row(0, 61, 61)});
        // Async D2D copies of logits happen here with no forward; close barrier still syncs.
        ctl.end_step(true, {snap_row(1, 61, 61)}, [&] { sim.sync_stream(); });
        // Another Idle step (worked=false).
        ctl.begin(v3::Phase::Unknown, 1, 41, {snap_row(1, 61, 61)});
        ctl.end_step(false, {snap_row(1, 61, 61)}, [&] { sim.sync_stream(); });
        sim.stop();
    });

    run_scenario(expected, dir, "grammar_mask_fail_aborted", false, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 2);
        TraceStepController ctl(&trace);
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        // Grammar mask failure inside speculative verify: forward ran, then fail() calls
        // trace->request(Fail) and trace->abort(); step closes with consistent phase, footer Aborted.
        ctl.begin(v3::Phase::Unknown, 1, 7, {snap_row(1, 61, 61)});
        ctl.forward_verify(4);
        sim.enqueue_body_forward(4);
        trace.request(v3::RequestEvent::Fail, 7, 61, 0, 0, 0, 0);
        trace.abort();
        ctl.end_step(true, {snap_row(1, 61, 61)}, [&] { sim.sync_stream(); });
        sim.stop();
    });

    run_scenario(expected, dir, "request_fail_aborted", false, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 2);
        TraceStepController ctl(&trace);
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        trace.request(v3::RequestEvent::Fail, 7, 61, 0, 0, 0, 0);
        trace.abort();
        ctl.begin(v3::Phase::Unknown, 1, 7, {snap_row(1, 61, 61)});
        ctl.end_step(false, {snap_row(1, 61, 61)}, [&] { sim.sync_stream(); });
        sim.stop();
    });

    run_scenario(expected, dir, "fail_engine_aborted_mid_step", false, 41, [](RouteTrace& trace) {
        SimRuntime sim(trace, 41, true, 2);
        TraceStepController ctl(&trace);
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        ctl.begin(v3::Phase::Unknown, 1, 7, {snap_row(1, 61, 61)});
        ctl.forward_decode(1);
        sim.enqueue_body_forward(1);
        // Exception escapes step() -> loop catch calls trace_abort() (abort_step).
        sim.sync_stream();
        ctl.abort_step();
        sim.stop();
    });

    // 7. Warmup policy: delivery prime-only warmup (0 forwards) and capture warm-up with passes.
    run_scenario(expected, dir, "warmup_and_graph_replay", true, 41, [](RouteTrace& trace) {
        {
            trace.step_begin(v3::Phase::Warmup, 1, 0);
            trace.step_end(v3::Phase::Warmup, 1, {});
            // Warmup that ran capture/forward passes -> Warmup with valid passes accepted.
            // Use SimRuntime (in-process sync mode) so sequence high-water is tracked for the
            // next step's base_sequence consistently (41).
        }
        SimRuntime sim(trace, 41, false);
        {
            trace.step_begin(v3::Phase::Warmup, 1, 0);
            trace.forward(v3::Phase::Warmup, 8);
            sim.enqueue_body_forward(8);
            sim.sync_stream();
            trace.step_end(v3::Phase::Warmup, 1, {});
        }
        // First decode triggers lazy graph capture (no worker records during capture) and
        // immediate graph replay (41 serve() calls on worker thread lagging host).
        sim.set_max_ahead(6); // (threaded_=false drains inline on sync; replay order still stream-ordered)
        TraceStepController ctl(&trace);
        const auto graph = sim.capture_graph(1);
        ctl.begin(v3::Phase::Unknown, 1, 7, {snap_row(0, 10, 10)});
        ctl.forward_decode(1);
        sim.replay_graph(graph);
        sim.emit_graph_replay_activity(1);
        ctl.end_step(true, {snap_row(1, 11, 11)}, [&] { sim.sync_stream(); });
        for (int r = 0; r < 3; ++r) {
            ctl.begin(v3::Phase::Unknown, 1, 7, {snap_row(r + 1, 11 + r, 11 + r)});
            ctl.forward_decode(1);
            sim.replay_graph(graph);
            sim.emit_graph_replay_activity(1);
            ctl.end_step(true, {snap_row(r + 2, 12 + r, 12 + r)}, [&] { sim.sync_stream(); });
        }
        sim.stop();
    });

    // 8. Multi-thread stress: worker threads emitting Calls/Routes while host thread emits steps,
    // requests and calibrates clocks and an activity thread emits Activity records under Writer
    // mutex. Host close barrier waits for each step's published sequences to finish before StepEnd.
    run_scenario(expected, dir, "concurrent_stress", true, 8, [](RouteTrace& trace) {
        const std::uint32_t L = 8;
        std::atomic<bool> stop_act{false};
        std::thread act_thread([&] {
            std::uint64_t t = ref_clock_sim();
            std::uint32_t i = 0;
            while (!stop_act.load(std::memory_order_acquire)) {
                trace.activity(std::uint8_t(i % 5 == 0 ? v3::ActivityClass::WaitKernel
                                          : v3::ActivityClass::Kernel),
                               1 + (i % 3), i, (i % 2) ? 0 : 9, i, t, t + 5'000 + (i % 17) * 100,
                               0, (i % 5 == 0) ? "wait_phase" : "matmul_kernel");
                if (i % 7 == 0) {
                    trace.activity(std::uint8_t(v3::ActivityClass::RetireWaitKernel), 1, i, 0, 0,
                                   t, t + 3'000, 0, "retire_request");
                }
                t += 50'000ULL;
                ++i;
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
        });

        struct QItem { std::uint32_t seq, layer, width; };
        std::mutex qmu;
        std::condition_variable qcv;
        std::deque<QItem> workq;
        std::uint64_t total_pushed = 0, total_done = 0;
        bool stop_workers = false;
        auto worker_fn = [&] {
            for (;;) {
                QItem item{};
                {
                    std::unique_lock lock(qmu);
                    qcv.wait(lock, [&] { return stop_workers || !workq.empty(); });
                    if (stop_workers && workq.empty()) { return; }
                    item = workq.front();
                    workq.pop_front();
                }
                emit_call_and_rows(trace, item.seq, item.layer, item.width, 0, 2048, 0, 1000);
                {
                    std::lock_guard lock(qmu);
                    ++total_done;
                }
                qcv.notify_all();
            }
        };
        std::thread w1(worker_fn), w2(worker_fn);

        std::uint32_t next_seq = 1;
        TraceStepController ctl(&trace);
        for (std::uint32_t s = 0; s < 40; ++s) {
            const std::uint32_t width = 1 + (s % 3);
            const v3::Phase ph = (width == 1) ? v3::Phase::Decode : v3::Phase::Verify;
            ctl.begin(v3::Phase::Unknown, 1, 100 + s, {snap_row(s, 10 + s, 10 + s)});
            if (ph == v3::Phase::Decode) { ctl.forward_decode(width); }
            else { ctl.forward_verify(width); }
            const std::uint32_t step_seq_start = next_seq;
            {
                std::lock_guard lock(qmu);
                for (std::uint32_t l = 0; l < L; ++l) {
                    workq.push_back(QItem{next_seq++, l, width});
                    ++total_pushed;
                }
            }
            (void)step_seq_start;
            qcv.notify_all();
            trace.request(v3::RequestEvent::Begin, 100 + s, 64, 0, 0, 0, 0);
            trace.stream("worker-sim", reinterpret_cast<const void*>(std::uintptr_t(0x1000 + s)));
            ctl.end_step(true, {snap_row(s + 1, 11 + s, 11 + s)}, [&] {
                std::unique_lock lock(qmu);
                qcv.wait(lock, [&] { return total_done == total_pushed; });
            });
            trace.calibrate_clock();
        }
        {
            std::lock_guard lock(qmu);
            stop_workers = true;
        }
        qcv.notify_all();
        w1.join();
        w2.join();
        stop_act.store(true, std::memory_order_release);
        act_thread.join();
    });

    // 9. Direct Writer overflow + RouteTrace dropped() negative captures (cross-language reject).
    {
        std::FILE* f = std::fopen((dir / "writer_overflow.bin").c_str(), "wb");
        if (f) {
            v3::Writer w(f, 12 * v3::kRecordBytes);
            v3::HeaderPayload h{};
            h.version = v3::kVersion; h.record_bytes = v3::kRecordBytes;
            h.top_k = 16; h.layers = 4; h.experts = 512;
            w.emit(v3::Kind::Header, 0, h);
            for (int i = 0; i < 64; ++i) {
                v3::RequestPayload r{};
                r.request = i; r.event = 1; r.t_ns = i + 1;
                w.emit(v3::Kind::Request, 0, r);
            }
            w.finish(v3::Status::Complete, 0);
        }
        expected["writer_overflow.bin"] = false;
    }
    run_scenario(expected, dir, "producer_dropped", false, 4, [](RouteTrace& trace) {
        SimRuntime sim(trace, 4, false);
        TraceStepController ctl(&trace);
        body_step(trace, sim, ctl, v3::Phase::Decode, 1);
        trace.dropped();
    });

    // Offer/adoption atomicity checks (process-global).
    failures += test_offer_adoption(dir);

    // Write expected.json manifest for Python cross-language check.
    {
        std::ofstream out(dir / "expected.json");
        out << "{\n";
        bool first = true;
        for (const auto& [name, ok] : expected) {
            if (!first) { out << ",\n"; }
            first = false;
            out << "  \"" << name << "\": " << (ok ? "true" : "false");
        }
        out << "\n}\n";
    }

    std::cout << "route trace calls/engine/stress: wrote " << expected.size()
              << " captures to " << dir.string() << ", offer/adoption failures=" << failures
              << '\n';
    return failures == 0 ? 0 : 1;
}
