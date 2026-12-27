#include "models/hy4_flash/ready_first_controller.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/mapped_host_copy.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ninfer::hy41_t2 {
namespace {
ReadyFirstController*& current_slot() noexcept {
    static thread_local ReadyFirstController* current = nullptr;
    return current;
}

bool capturing_stream(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

constexpr std::uint8_t kT4Whole = 0, kT4GateUp = 1, kT4Down = 2;

// Verifies a producer-provided projection kind byte (0 Whole, 1 GateUp, 2 Down).
[[nodiscard]] bool valid_projection_kind(std::uint8_t kind) noexcept {
    return kind == kT4Whole || kind == kT4GateUp || kind == kT4Down;
}
} // namespace

ReadyFirstController* current_controller() noexcept { return current_slot(); }

std::uint32_t consume_controller_error_token() noexcept {
    auto* controller = current_controller();
    if (controller == nullptr) { return 0; }
    return controller->error_token()->exchange(0, std::memory_order_acq_rel);
}

ControllerScope::ControllerScope(ReadyFirstController* controller) noexcept
    : previous_(current_slot()) {
    current_slot() = controller;
}
ControllerScope::~ControllerScope() { current_slot() = previous_; }

#ifdef NINFER_HY41_T2_READY_FIRST
bool DeliveryPhaseBinding::publish(std::uint32_t phase) noexcept {
    return delivery_->publish_ready_phase(sequence_, phase);
}
std::uint64_t DeliveryPhaseBinding::wait(cudaStream_t stream, std::uint32_t phase) {
    return delivery_->await_ready_phase(stream, phase);
}
void DeliveryPhaseBinding::wait_status(cudaStream_t stream, std::uint32_t phase,
                                       std::uint32_t* device_status) {
    delivery_->wait_ready_phase_status(stream, phase, device_status);
}
bool DeliveryPhaseBinding::abort() noexcept { return delivery_->abort_ready_phase(sequence_); }
#endif

// ---------------------------------------------------------------------------
// LocalReadyFirstController (eager reference / completion adapter)
// ---------------------------------------------------------------------------

LocalReadyFirstController::LocalReadyFirstController(
    std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves,
    ReadyFirstScheduler::Options options)
    : gpu_(pairs, experts, waves), scheduler_(options), experts_(experts), waves_(waves),
      pending_ledger_(waves), pending_work_(waves) {
    if (waves == 0 || options.max_in_flight == 0 || options.max_in_flight > waves) {
        throw std::invalid_argument("ready-first controller: in-flight exceeds wave slots");
    }
    copy_stream_ = create_copy_stream(true);
}

LocalReadyFirstController::~LocalReadyFirstController() {
    cancel();
    // Wait for an in-flight execute on its caller thread to observe abort and unwind.
    {
        std::unique_lock lock(state_mu_);
        state_cv_.wait_for(lock, std::chrono::seconds(5), [&] { return !executing_.load(); });
    }
    if (active_stream_ != nullptr) { cleanup_slots(active_stream_); }
    if (copy_stream_ != nullptr) {
        cudaStreamSynchronize(copy_stream_);
        cudaStreamDestroy(copy_stream_);
        copy_stream_ = nullptr;
    }
}

void LocalReadyFirstController::set_call(const CallRoutes& call) {
    std::lock_guard lock(state_mu_);
    std::lock_guard clock(cleanup_mu_);
    if (executing_.load()) { throw std::logic_error("ready-first controller: concurrent set_call"); }
    if (pending_ledger_.unreleased_count() != 0) {
        throw std::logic_error("ready-first controller: previous call has unreleased wave slots");
    }
    if (active_ && !scheduler_.drained()) {
        throw std::logic_error("ready-first controller: previous call is not drained");
    }
    if (call.routes.empty() ||
        call.routes.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("ready-first controller: invalid route pair count");
    }
    const auto gpu_gen = next_gpu_generation();
    gpu_.begin(gpu_gen, std::uint32_t(call.routes.size()));
    try {
        scheduler_.begin_call(call);
    } catch (...) {
        active_ = false;
        throw;
    }
    pending_ledger_.clear_for_new_epoch();
    pending_work_.assign(waves_, Work{});
    call_ = call;
    next_slot_ = 0;
    cancel_requested_.store(false, std::memory_order_release);
    failed_.store(false, std::memory_order_release);
    {
        std::lock_guard rlock(reason_mu_);
        failure_reason_.clear();
    }
    error_token_->store(0, std::memory_order_release);
    active_.store(true, std::memory_order_release);
}

PublishResult LocalReadyFirstController::publish(const Completion& completion) {
    if (!active_.load(std::memory_order_acquire)) { return PublishResult::Stale; }
    return scheduler_.publish(completion);
}
void LocalReadyFirstController::publish_fence(std::uint64_t fence) {
    scheduler_.publish_fence(fence);
}
void LocalReadyFirstController::fail_expert(std::int32_t expert, const std::string& reason) {
    if (!active_.load(std::memory_order_acquire)) { return; }
    scheduler_.fail_expert(expert, reason);
    failed_.store(true, std::memory_order_release);
    {
        std::lock_guard lock(reason_mu_);
        failure_reason_ = reason.empty() ? "ready-first: expert read failed" : reason;
    }
    // Propagate failure into GPU wave mailboxes immediately, not only the CPU CV: a consumer
    // blocked in gpu_.wait() / wait_wave_kernel() never returns to scheduler_.wait_next().
    gpu_.abort_current();
    latch_error(1);
}

void LocalReadyFirstController::bind_after_barrier(std::size_t layer, const std::int32_t* ids,
                                                    std::uint32_t pairs, std::uint32_t top_k,
                                                    const ExpertDelivery::Call& call,
                                                    cudaStream_t stream) {
    if (!deferred_ || !can_execute(stream)) {
        throw std::logic_error("ready-first controller: deferred binding requires eager mode");
    }
    if (ids == nullptr || call.cached_experts == nullptr || call.missing_experts == nullptr ||
        call.products != nullptr || call.cpu != nullptr) {
        throw std::invalid_argument("ready-first controller: invalid deferred delivery call");
    }
    std::vector<std::int32_t> host_ids(pairs), cached(experts_ + 1), missing(experts_ + 1);
    CUDA_CHECK(cudaMemcpyAsync(host_ids.data(), ids, std::size_t(pairs) * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(cached.data(), call.cached_experts,
                               std::size_t(experts_ + 1) * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(missing.data(), call.missing_experts,
                               std::size_t(experts_ + 1) * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(ninfer::wait_for_stream(stream));
    const auto generation = next_generation_++;
    if (generation == 0) { throw std::overflow_error("ready-first controller: generation wrapped"); }
    auto routes = make_call_routes(generation, std::uint32_t(layer), experts_, top_k,
                                   host_ids.data(), pairs, cached.data(), missing.data());
    set_call(routes);
    // Sole readiness certification in deferred mode: the real delivery barrier completed.
    scheduler_.mark_all_ready_after_barrier();
}

bool LocalReadyFirstController::can_execute(cudaStream_t stream) const noexcept {
    if (stream == nullptr) { return false; }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status == cudaStreamCaptureStatusNone;
}

std::uint64_t LocalReadyFirstController::next_gpu_generation() noexcept {
    ++gpu_gen_counter_;
    if (gpu_gen_counter_ == 0) { gpu_gen_counter_ = 1; }
    return gpu_gen_counter_;
}

void LocalReadyFirstController::retire_slot(std::uint32_t slot, const Work& work,
                                            cudaStream_t stream,
                                            const StageCompletion& completion) {
    gpu_.retire(slot, stream); // eager retire synchronizes stream: device retirement observed
    if (work.projection == Projection::GateUp) {
        for (std::size_t i = 0; i < work.experts.size(); ++i) {
            Completion product{call_.generation,
                               call_.layer,
                               work.experts[i],
                               Projection::GateUp,
                               CompletionKind::Product,
                               completion.destination,
                               completion.bytes,
                               completion.fence,
                               work.scratch_leases[i]};
            const auto published = scheduler_.publish(product);
            if (published != PublishResult::Accepted && published != PublishResult::Duplicate) {
                throw std::logic_error("ready-first controller: invalid gate/up product completion");
            }
        }
    }
    // Release only after confirmed device retirement; Local ledger updated ONLY if release succeeded.
    gpu_.release(slot);
    if (!pending_ledger_.complete_release(slot, gpu_.retired_word(slot))) {
        throw std::logic_error("ready-first controller: slot ledger release mismatch");
    }
    if (!scheduler_.acknowledge(work.wave)) {
        throw std::logic_error("ready-first controller: duplicate wave acknowledgement");
    }
    pending_work_[slot] = Work{};
}

void LocalReadyFirstController::cleanup_slots(cudaStream_t stream) noexcept {
    std::lock_guard lock(cleanup_mu_);
    for (std::uint32_t slot = 0; slot < waves_; ++slot) {
        if (!pending_ledger_.record(slot).published) { continue; }
        // Retire is idempotent and retires even unpublished/aborted wave mailboxes; after
        // abort_current every prior wait/product on stream has unblocked or runs zero work.
        bool retired_ok = false;
        try {
            if (stream != nullptr) {
                gpu_.retire(slot, stream);
                retired_ok = true;
            }
        } catch (...) {
            retired_ok = false;
        }
        if (!retired_ok) {
            // Keep pending_ledger_ `published` set: never clear published while unreleased.
            continue;
        }
        try {
            gpu_.release(slot);
            (void)pending_ledger_.complete_release(slot, gpu_.retired_word(slot));
        } catch (...) {
            // Still unreleased: leave `published` intact so begin/set_call refuse reuse.
            continue;
        }
        (void)scheduler_.acknowledge(pending_work_[slot].wave);
        pending_work_[slot] = Work{};
    }
}

bool LocalReadyFirstController::recover_slots(cudaStream_t stream) noexcept {
    if (executing_.load(std::memory_order_acquire)) { return false; }
    cleanup_slots(stream != nullptr ? stream : active_stream_);
    return pending_ledger_.unreleased_count() == 0;
}

std::size_t LocalReadyFirstController::pending_ledger_unreleased() const noexcept {
    std::lock_guard lock(cleanup_mu_);
    return pending_ledger_.unreleased_count();
}

void LocalReadyFirstController::execute(const Callbacks& callbacks,
                                        const std::int32_t* ids, cudaStream_t stream,
                                        const std::function<void()>& before_await) {
    if (!active_.load(std::memory_order_acquire) || executing_.load(std::memory_order_acquire)) {
        throw std::logic_error("ready-first controller: inactive call");
    }
    if (!can_execute(stream)) {
        throw std::logic_error("ready-first controller: dynamic local consumer is eager-only");
    }
    if (ids == nullptr || !callbacks.full) {
        throw std::invalid_argument("ready-first controller: missing ids or full-expert callback");
    }
    {
        std::lock_guard lock(state_mu_);
        executing_.store(true, std::memory_order_release);
        active_stream_ = stream;
    }
    try {
        bool before_done = false;
        for (;;) {
            Work work;
            const auto result = scheduler_.wait_next(work);
            if (result == NextResult::Empty) { break; }
            if (result == NextResult::Failed || cancel_requested_.load(std::memory_order_acquire)) {
                throw std::runtime_error(scheduler_.failure_reason().empty()
                                             ? "ready-first controller: readiness failure/cancel"
                                             : scheduler_.failure_reason());
            }
            if (result != NextResult::Ready) { continue; }

            if (!before_done && before_await) {
                before_await();
                before_done = true;
            }

            const std::uint32_t slot = next_slot_++ % waves_;
            std::uint64_t gpu_gen = 0;
            {
                std::lock_guard lock(cleanup_mu_);
                if (pending_ledger_.record(slot).used) {
                    // Slot was used earlier in this GPU epoch; slots are used at most once per
                    // epoch so advance a fresh GPU epoch (all prior slots released here).
                    gpu_.begin(next_gpu_generation(),
                               static_cast<std::uint32_t>(call_.routes.size()));
                    pending_ledger_.clear_for_new_epoch();
                }
                gpu_gen = gpu_.generation();
            }
            std::vector<std::int32_t> mask(call_.experts, 0);
            for (const auto e : work.experts) {
                if (e < 0 || std::size_t(e) >= mask.size()) {
                    throw std::logic_error("ready-first controller: invalid work expert");
                }
                mask[std::size_t(e)] = 1;
            }
            if (!gpu_.publish(slot, mask.data(), copy_stream_, gpu_gen)) {
                throw std::logic_error("ready-first controller: stale wave publication");
            }
            pending_ledger_.mark_published(slot, gpu_.sequence(), gpu_gen);
            pending_work_[slot] = work;

            if (!gpu_.wait(slot, stream)) {
                throw std::runtime_error("ready-first controller: wave readiness failed/aborted");
            }
            gpu_.filter(ids, stream, slot);

            const StageFn* stage = &callbacks.full;
            if (work.projection == Projection::GateUp) { stage = &callbacks.gate_up; }
            if (work.projection == Projection::Down) { stage = &callbacks.down; }
            if (!*stage) {
                throw std::logic_error(
                    "ready-first controller: projection stage has no guarded callback");
            }
            if (scheduler_.failed() || scheduler_.cancelled() ||
                cancel_requested_.load(std::memory_order_acquire)) {
                throw std::runtime_error(scheduler_.failure_reason().empty()
                                             ? "ready-first controller: call failed before dispatch"
                                             : scheduler_.failure_reason());
            }
            const StageCompletion completion = (*stage)(work, gpu_.filtered_ids(slot));
            retire_slot(slot, work, stream, completion);
        }
        if (!before_done && before_await) { before_await(); }
        if (!scheduler_.drained() && !scheduler_.cancelled() && !scheduler_.failed()) {
            throw std::logic_error("ready-first controller: call ended with pending routes");
        }
        if (scheduler_.failed() || scheduler_.cancelled() ||
            cancel_requested_.load(std::memory_order_acquire)) {
            throw std::runtime_error("ready-first controller: call ended failed/cancelled");
        }
        executions_.fetch_add(1, std::memory_order_relaxed);
        if (deferred_) { deferred_executions_.fetch_add(1, std::memory_order_relaxed); }
        active_.store(false, std::memory_order_release);
        {
            std::lock_guard lock(state_mu_);
            executing_.store(false, std::memory_order_release);
            active_stream_ = nullptr;
        }
        state_cv_.notify_all();
    } catch (...) {
        failed_.store(true, std::memory_order_release);
        latch_error(1);
        cancel_requested_.store(true, std::memory_order_release);
        scheduler_.cancel();
        gpu_.abort_current();
        cleanup_slots(stream);
        active_.store(false, std::memory_order_release);
        {
            std::lock_guard lock(state_mu_);
            executing_.store(false, std::memory_order_release);
            active_stream_ = nullptr;
        }
        state_cv_.notify_all();
        throw;
    }
}

void LocalReadyFirstController::execute_layer(std::size_t layer, const Callbacks& callbacks,
                                              const std::int32_t* ids, cudaStream_t stream,
                                              const std::function<void()>& before_await) {
    (void)layer;
    execute(callbacks, ids, stream, before_await);
}

std::string LocalReadyFirstController::failure_message() const {
    std::lock_guard lock(reason_mu_);
    return failure_reason_.empty() ? std::string("ready-first: local controller failed")
                                   : failure_reason_;
}

void LocalReadyFirstController::cancel() {
    // Called from any thread (producer failure hook, cancellation thread or consumer catch).
    // Only touches thread-safe scheduler and mapped abort words; slot cleanup is performed
    // by the execute thread's catch path (or destructor after execute exits), never racing
    // concurrent retire/release on the same slots from another thread.
    cancel_requested_.store(true, std::memory_order_release);
    failed_.store(true, std::memory_order_release);
    {
        std::lock_guard lock(reason_mu_);
        if (failure_reason_.empty()) { failure_reason_ = "ready-first: call cancelled"; }
    }
    scheduler_.cancel();
    gpu_.abort_current();
    latch_error(1);
    if (!executing_.load(std::memory_order_acquire)) {
        active_.store(false, std::memory_order_release);
    }
}

// ---------------------------------------------------------------------------
// GraphReadyFirstController (eager early + captured fixed-topology replay)
// ---------------------------------------------------------------------------

GraphReadyFirstController::GraphReadyFirstController(Config config, ExpertDelivery* delivery)
    : cfg_(config) {
    if (delivery != nullptr) { delivery_ptr_.store(delivery, std::memory_order_release); }
    if (cfg_.pairs == 0 || cfg_.experts == 0 || cfg_.moe_layers == 0 || cfg_.wave_slots < 2 ||
        cfg_.wave_slots > kMaxReadyFirstWaves || cfg_.early_experts_per_wave == 0 ||
        cfg_.poll_interval_us == 0) {
        throw std::invalid_argument("graph ready-first: invalid configuration");
    }
    layers_.reserve(cfg_.moe_layers);
    for (std::uint32_t i = 0; i < cfg_.moe_layers; ++i) {
        auto lc = std::make_unique<LayerContext>(cfg_.pairs, cfg_.experts, cfg_.wave_slots);
        lc->gpu->begin(1, cfg_.pairs);
        lc->last_replay_epoch_seq.store(lc->gpu->sequence(), std::memory_order_relaxed);
        layers_.push_back(std::move(lc));
    }
    try {
        worker_ = std::thread(&GraphReadyFirstController::worker_loop, this);
    } catch (...) {
        layers_.clear();
        throw;
    }
}

GraphReadyFirstController::~GraphReadyFirstController() {
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard lock(mu_);
        cv_.notify_all();
    }
    if (worker_.joinable()) { worker_.join(); }
    // Producer thread has joined; nothing else touches wave mailboxes.
}

void GraphReadyFirstController::bind_delivery(ExpertDelivery* delivery) {
    if (delivery == nullptr) { return; }
    std::function<void(ExpertDelivery*)> invoke;
    ExpertDelivery* expected = nullptr;
    if (delivery_ptr_.compare_exchange_strong(expected, delivery, std::memory_order_acq_rel)) {
        std::lock_guard lock(mu_);
        if (!delivery_cb_called_ && delivery_bound_cb_) {
            delivery_cb_called_ = true;
            invoke = delivery_bound_cb_;
        }
    }
    if (invoke) { invoke(delivery); }
    cv_.notify_all();
}

void GraphReadyFirstController::set_delivery_bound_callback(std::function<void(ExpertDelivery*)> cb) {
    std::function<void(ExpertDelivery*)> invoke;
    ExpertDelivery* already = bound_delivery();
    {
        std::lock_guard lock(mu_);
        delivery_bound_cb_ = std::move(cb);
        if (already != nullptr && !delivery_cb_called_ && delivery_bound_cb_) {
            delivery_cb_called_ = true;
            invoke = delivery_bound_cb_;
        }
    }
    if (invoke) { invoke(already); }
    cv_.notify_all();
}

bool GraphReadyFirstController::can_execute(cudaStream_t stream) const noexcept {
    return stream != nullptr && bound_delivery() != nullptr &&
           enabled_.load(std::memory_order_acquire);
}

std::string GraphReadyFirstController::failure_message() const {
    std::lock_guard lock(mu_);
    return last_error_.empty() ? std::string("graph ready-first: wave failure or cancellation")
                               : last_error_;
}

void GraphReadyFirstController::set_fence_poller(std::function<void()> poller) {
    {
        std::lock_guard lock(mu_);
        fence_poller_ = std::move(poller);
    }
    cv_.notify_all();
}

void GraphReadyFirstController::on_transport_device_ready(
    std::uint32_t layer, std::int32_t expert, std::uint8_t projection_kind,
    std::uint64_t destination_generation, std::uint64_t handshake_sequence) {
    if (layer >= cfg_.moe_layers || expert < 0 ||
        static_cast<std::uint32_t>(expert) >= cfg_.experts ||
        !valid_projection_kind(projection_kind)) {
        stale_events_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    CompletionEvent ev{layer, expert, projection_kind, destination_generation,
                       handshake_sequence};
    {
        auto& lc = *layers_[layer];
        std::lock_guard lock(lc.events_mu);
        if (lc.events.size() >= 16384) {
            lc.events.pop_front();
            stale_events_.fetch_add(1, std::memory_order_relaxed);
        }
        lc.events.push_back(ev);
    }
    cv_.notify_all();
}

void GraphReadyFirstController::fail_active(const std::string& reason) {
    {
        std::lock_guard lock(mu_);
        last_error_ = reason.empty() ? "graph ready-first: injected producer failure" : reason;
        fail_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    for (auto& lc : layers_) { lc->gpu->abort_current(); }
    failed_flag_.store(true, std::memory_order_release);
    latch_error(1);
    cv_.notify_all();
}

void GraphReadyFirstController::on_delivery_failed(std::uint32_t handshake_sequence) {
    (void)handshake_sequence;
    fail_active("graph ready-first: delivery failure reported by producer");
}

void GraphReadyFirstController::cancel() {
    {
        std::lock_guard lock(mu_);
        cancel_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    for (auto& lc : layers_) { lc->gpu->abort_current(); }
#ifdef NINFER_HY41_T2_READY_FIRST
    if (bound_delivery() != nullptr) {
        std::uint32_t req = 0;
        bound_delivery()->ready_first_state(&req, nullptr, nullptr, nullptr);
        if (req != 0) { (void)bound_delivery()->abort_ready_phase(req); }
    }
#endif
    // Latch error for the round in flight (partial fixed sums must not commit). Later sessions
    // capture new cancel_gen_/fail_gen_ baselines so this cancellation cannot poison later calls.
    latch_error(1);
    cv_.notify_all();
}

void GraphReadyFirstController::release_layer_slots(std::size_t layer) noexcept {
    auto& gpu = *layers_[layer]->gpu;
    for (std::uint32_t w = 0; w < cfg_.wave_slots; ++w) {
        if (gpu.try_release_retired(w)) {
            released_waves_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

bool GraphReadyFirstController::layer_release_clean(std::size_t layer) const {
    const auto& lc = *layers_[layer];
    return lc.gpu->unreleased_count() == 0 &&
           !lc.graph_awaiting_release.load(std::memory_order_acquire);
}

void GraphReadyFirstController::execute(const Callbacks& callbacks,
                                        const std::int32_t* ids, cudaStream_t stream,
                                        const std::function<void()>& before_await) {
    execute_layer(0, callbacks, ids, stream, before_await);
}

void GraphReadyFirstController::execute_layer(std::size_t layer,
                                              const Callbacks& callbacks,
                                              const std::int32_t* ids, cudaStream_t stream,
                                              const std::function<void()>& before_await) {
    if (!can_execute(stream) || !callbacks.full || ids == nullptr) {
        throw std::logic_error("graph ready-first: controller inactive or invalid callbacks");
    }
    if (layer >= cfg_.moe_layers) {
        throw std::out_of_range("graph ready-first: layer outside configured moe_layers");
    }
    auto& lc = *layers_[layer];
    auto& gpu = *lc.gpu;
    const std::uint32_t active_pairs =
        callbacks.pairs != 0 ? callbacks.pairs : gpu.active_pairs();

    if (capturing_stream(stream)) {
        // Fixed topology capture: advance epoch from mapped memory per replay, run shared
        // overlap before wave 0 wait, then W fixed wait/filter/product/retire stages. All
        // sequence and generation words are read by kernels from epoch memory at execution.
        gpu.set_active_pairs(active_pairs);
        gpu.begin_replay_epoch(stream);
        if (before_await) { before_await(); }
        for (std::uint32_t w = 0; w < cfg_.wave_slots; ++w) {
            (void)gpu.wait(w, stream);
            gpu.filter(ids, stream, w);
            Work work;
            work.layer = static_cast<std::uint32_t>(layer);
            work.wave = w;
            work.projection = Projection::Full;
            (void)callbacks.full(work, gpu.filtered_ids(w));
            gpu.retire(w, stream);
        }
        return;
    }

    if (bound_delivery() == nullptr) {
        throw std::logic_error("graph ready-first: eager delivery-bound execution needs delivery");
    }

    // Eager non-deferred session on the caller thread. Claims this layer against replay worker.
    {
        std::lock_guard lock(mu_);
        if (lc.eager_busy.load(std::memory_order_acquire)) {
            throw std::logic_error("graph ready-first: concurrent eager execution on layer");
        }
        lc.eager_busy.store(true, std::memory_order_release);
    }
    struct EagerGuard {
        GraphReadyFirstController* self;
        LayerContext& lc;
        ReadyFirstGpu& gpu;
        ~EagerGuard() {
            lc.last_replay_epoch_seq.store(gpu.sequence(), std::memory_order_relaxed);
            {
                std::lock_guard lock(self->mu_);
                lc.eager_busy.store(false, std::memory_order_release);
            }
            self->cv_.notify_all();
        }
    } guard{this, lc, gpu};

    // Ensure any prior published slots from an earlier epoch are retired/released.
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (gpu.unreleased_count() != 0) {
            release_layer_slots(layer);
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::logic_error("graph ready-first: prior layer epoch not released");
            }
            std::this_thread::yield();
        }
    }
#ifdef NINFER_HY41_T2_READY_FIRST
    // Ensure split_routes for this eager layer call has written mapped `needed` and `requested`.
    // Stream has no dependency on delivery worker to reach split_routes (M4 lazy-load-safe).
    CUDA_CHECK(ninfer::wait_for_stream(stream));
    std::uint32_t req = 0, prep = 0, ab = 0, tag = 0;
    bound_delivery()->ready_first_state(&req, &prep, &ab, &tag);
    if (tag != static_cast<std::uint32_t>(layer) || req == 0) {
        throw std::logic_error("graph ready-first: handshake tag/request mismatch at layer");
    }

    const std::uint32_t wave_slots = cfg_.wave_slots;
    const std::uint32_t table_experts =
        std::min(cfg_.experts, bound_delivery()->ready_first_max_experts());
    auto& routed_mask   = lc.eager_routed;
    auto& resident_mask = lc.eager_resident;
    std::fill(routed_mask.begin(), routed_mask.end(), std::uint8_t{0});
    std::fill(resident_mask.begin(), resident_mask.end(), std::uint8_t{0});
    const std::uint32_t* needed = bound_delivery()->ready_first_needed_host();
    for (std::uint32_t e = 0; e < table_experts && e < cfg_.experts; ++e) {
        const std::uint32_t word = needed[e]; // plain host read after stream sync; kernel complete
        if ((word & kSplitCountMask) != 0) {
            routed_mask[e] = 1;
            if ((word & kSplitHitBit) != 0) { resident_mask[e] = 1; }
        }
    }

    static std::atomic<std::uint64_t> eager_gen_counter{1};
    const std::uint64_t gpu_gen = eager_gen_counter.fetch_add(1, std::memory_order_relaxed);
    gpu.begin(gpu_gen, active_pairs);
    const auto S = gpu.sequence();
    const auto G = gpu.generation();
    const auto cancel_base = cancel_gen_.load(std::memory_order_acquire);
    const auto fail_base = fail_gen_.load(std::memory_order_acquire);

    WavePlanSession plan(cfg_.experts, wave_slots, cfg_.early_experts_per_wave, routed_mask,
                         resident_mask);
    bool fallback = (prep == req && ab != req);
    bool aborted = (ab == req && req != 0);
    bool end_counted = false;
    bool failed_flag_local = false;
    std::string reason = "graph ready-first: eager wave failure or cancellation";
    auto& slot_pub = lc.eager_slot_pub;
    auto& steps    = lc.eager_steps;
    auto& produced = lc.eager_produced;
    auto& batch    = lc.eager_batch;
    auto& mask     = lc.eager_mask;
    std::fill(slot_pub.begin(), slot_pub.end(), false);
    produced.clear();
    batch.clear();
    std::uint32_t consume = 0;
    bool before_done = false;

    const auto fail_once = [&](const std::string& why, bool is_cancel) {
        if (!end_counted) {
            if (is_cancel) {
                cancellations_.fetch_add(1, std::memory_order_relaxed);
            } else {
                failures_.fetch_add(1, std::memory_order_relaxed);
            }
            end_counted = true;
        }
        failed_flag_local = true;
        reason = why;
        aborted = true;
        plan.mark_aborted();
        gpu.abort_current();
        (void)bound_delivery()->abort_ready_phase(req);
        latch_error(S);
    };

    while (consume < wave_slots && !aborted) {
        batch.clear();
        {
            std::lock_guard elock(lc.events_mu);
            while (!lc.events.empty()) {
                batch.push_back(lc.events.front());
                lc.events.pop_front();
            }
        }
        for (const auto& ev : batch) {
            if (ev.handshake_sequence == 0 || ev.handshake_sequence == uint64_t(req)) {
                (void)plan.note_device_ready(ev.expert, ev.kind);
            } else {
                stale_events_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        std::uint32_t p_now = 0, a_now = 0;
        bound_delivery()->ready_first_state(nullptr, &p_now, &a_now, nullptr);
        if (cancel_gen_.load(std::memory_order_acquire) != cancel_base) {
            fail_once("graph ready-first: eager session cancelled", true);
        } else if (fail_gen_.load(std::memory_order_acquire) != fail_base) {
            fail_once("graph ready-first: eager producer failure reported", false);
        } else if (a_now == req && req != 0) {
            fail_once("graph ready-first: delivery handshake aborted", false);
        } else {
            try {
                bound_delivery()->check();
            } catch (const std::exception& error) {
                fail_once(error.what(), false);
            }
        }
        if (aborted) { break; }
        if (p_now == req && req != 0) { fallback = true; }

        while (!aborted) {
            auto step = plan.next_publication(fallback);
            if (!step) { break; }
            bool pub_ok = false;
            if (step->state == WaveState::Ready) {
                std::fill(mask.begin(), mask.end(), std::int32_t{0});
                for (const auto e : step->experts) { mask[std::size_t(e)] = 1; }
                pub_ok = gpu.publish_sequence(step->slot, mask.data(), G, S);
            } else {
                pub_ok = gpu.publish_empty_sequence(step->slot, G, S);
            }
            if (!pub_ok) {
                fail_once("graph ready-first: epoch advanced during eager publication", false);
                break;
            }
            slot_pub[step->slot] = true;
            steps[step->slot] = *step;
            produced.push_back(*step);
            if (!fallback && step->state == WaveState::Ready && !step->experts.empty()) {
                early_waves_.fetch_add(1, std::memory_order_relaxed);
                if (step->has_missing) {
                    early_missing_waves_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        if (aborted) { break; }

        if (!before_done && slot_pub[0]) {
            if (before_await) { before_await(); }
            before_done = true;
        }

        while (consume < wave_slots && slot_pub[consume] && !aborted) {
            const bool w_ok = gpu.wait(consume, stream);
            gpu.filter(ids, stream, consume);
            if (!w_ok) {
                fail_once("graph ready-first: wave readiness failed/aborted", false);
                break;
            }
            Work work;
            work.generation = G;
            work.layer = static_cast<std::uint32_t>(layer);
            work.wave = consume;
            work.projection = Projection::Full;
            work.experts = steps[consume].experts;
            (void)callbacks.full(work, gpu.filtered_ids(consume));
            gpu.retire(consume, stream);
            gpu.release(consume);
            released_waves_.fetch_add(1, std::memory_order_relaxed);
            ++consume;
        }

        if (consume == wave_slots) { break; }
        if (aborted) { break; }
        std::unique_lock lock(mu_);
        cv_.wait_for(lock, std::chrono::microseconds(std::max<std::uint32_t>(1, cfg_.poll_interval_us)));
    }

    if (aborted || failed_flag_local) {
        latch_error(S);
        for (std::uint32_t w = 0; w < wave_slots; ++w) {
            if (!gpu.is_published(w)) { continue; }
            try {
                gpu.retire(w, stream);
                gpu.release(w);
                released_waves_.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
            }
        }
        failed_flag_.store(true, std::memory_order_release);
        {
            std::lock_guard lock(mu_);
            if (last_error_.empty()) { last_error_ = reason; }
        }
        throw std::runtime_error(reason);
    }

    if (!WavePlanSession::verify_exact_partition(produced, cfg_.experts, wave_slots, routed_mask)) {
        latch_error(S);
        failed_flag_.store(true, std::memory_order_release);
        throw std::runtime_error("graph ready-first: exact partition verification failed");
    }
    completed_sessions_.fetch_add(1, std::memory_order_relaxed);
    eager_sessions_.fetch_add(1, std::memory_order_relaxed);
    failed_flag_.store(false, std::memory_order_release);
    if (!before_done && before_await) { before_await(); }
#else
    (void)active_pairs;
    throw std::logic_error("graph ready-first: NINFER_HY41_T2_READY_FIRST is required");
#endif
}

void GraphReadyFirstController::worker_loop() {
    struct RSess {
        bool active = false;
        bool abort = false;
        bool abort_counted = false;
        bool cancel_kind = false;
        std::string reason;
        std::uint32_t seq = 0;
        std::uint64_t gen = 0;
        std::uint32_t hseq = 0;
        std::uint64_t cancel_base = 0, fail_base = 0;
        bool fallback = false;
        std::unique_ptr<WavePlanSession> plan;
        std::vector<PlannedWave> produced;
        std::vector<std::uint8_t> routed_mask;

        void reset_reuse() {
            active = false;
            abort = false;
            abort_counted = false;
            cancel_kind = false;
            reason.clear();
            seq = 0;
            gen = 0;
            hseq = 0;
            cancel_base = 0;
            fail_base = 0;
            fallback = false;
            plan.reset();
            produced.clear();
        }
    };
    std::vector<RSess> sess(cfg_.moe_layers);
    for (auto& rs : sess) {
        rs.routed_mask.resize(cfg_.experts, 0);
        rs.produced.reserve(cfg_.wave_slots);
    }
    // Pre-allocated worker scratch buffers (zero per-layer / per-wave heap allocations).
    std::vector<std::uint8_t> scratch_routed(cfg_.experts, 0);
    std::vector<std::uint8_t> scratch_resident(cfg_.experts, 0);
    std::vector<std::int32_t> scratch_mask(cfg_.experts, 0);
    std::vector<CompletionEvent> batch;
    batch.reserve(64);
    const std::uint32_t spin_us = []() {
        const char* e = std::getenv("NINFER_T2_SPIN_US");
        if (!e || !e[0]) { return 200U; }
        const long v = std::strtol(e, nullptr, 10);
        return (v >= 0 && v <= 5000) ? std::uint32_t(v) : 200U;
    }();
    auto last_work = std::chrono::steady_clock::now();
    auto next_poll = last_work;

    while (!stop_.load(std::memory_order_acquire)) {
        const auto now = std::chrono::steady_clock::now();
        // 1. Periodic fence polling outside controller locks (T4.3 ordered fence events).
        if (next_poll <= now) {
            std::function<void()> poller;
            {
                std::lock_guard lock(mu_);
                poller = fence_poller_;
            }
            if (poller) {
                try { poller(); } catch (...) {}
            }
            next_poll = now + std::chrono::microseconds(std::max<std::uint32_t>(1, cfg_.poll_interval_us));
        }

        bool any_active = false;
        bool made_progress = false;
        for (std::uint32_t li = 0; li < cfg_.moe_layers; ++li) {
            auto& lc = *layers_[li];
            auto& s  = sess[li];
            if (lc.eager_busy.load(std::memory_order_acquire)) { continue; }
            const bool awaiting_rel = lc.graph_awaiting_release.load(std::memory_order_acquire);
            if (awaiting_rel || s.active || lc.gpu->unreleased_count() != 0) {
                // Only acquire mu_ when this layer actually has slots to release.
                std::lock_guard lock(mu_);
                if (lc.eager_busy.load(std::memory_order_acquire)) { continue; }
                release_layer_slots(li);
            }
            if (awaiting_rel && !s.active && lc.gpu->unreleased_count() == 0) {
                lc.graph_awaiting_release.store(false, std::memory_order_release);
                graph_completed_sessions_.fetch_add(1, std::memory_order_relaxed);
                completed_sessions_.fetch_add(1, std::memory_order_relaxed);
                made_progress = true;
            }

            if (lc.eager_busy.load(std::memory_order_acquire)) { continue; }

            if (!s.active) {
#ifdef NINFER_HY41_T2_READY_FIRST
                if (bound_delivery() == nullptr) { continue; }
                const auto seq = lc.gpu->sequence();
                if (seq == 0 || seq == lc.last_replay_epoch_seq.load(std::memory_order_relaxed)) {
                    continue;
                }
                // Prior epoch slots must all be released before reusing masks/mailboxes.
                if (lc.gpu->unreleased_count() != 0 ||
                    lc.graph_awaiting_release.load(std::memory_order_acquire)) {
                    continue;
                }
                std::uint32_t req = 0, prep = 0, ab = 0, tag = 0;
                bound_delivery()->ready_first_state(&req, &prep, &ab, &tag);
                if (tag != li || req == 0) {
                    // compute stream must have passed layer li's split_routes before its
                    // advance_epoch_kernel ran; if tag differs, defer and re-check next tick.
                    continue;
                }
                const std::uint32_t table_experts =
                    std::min(cfg_.experts, bound_delivery()->ready_first_max_experts());
                const std::uint32_t* needed = bound_delivery()->ready_first_needed_host();
                std::fill(scratch_routed.begin(), scratch_routed.end(), std::uint8_t{0});
                std::fill(scratch_resident.begin(), scratch_resident.end(), std::uint8_t{0});
                for (std::uint32_t e = 0; e < table_experts && e < cfg_.experts; ++e) {
                    const std::uint32_t word = needed[e];
                    if ((word & kSplitCountMask) != 0) {
                        scratch_routed[e] = 1;
                        if ((word & kSplitHitBit) != 0) { scratch_resident[e] = 1; }
                    }
                }
                const auto gen = lc.gpu->generation();
                // Atomic claim against eager caller under mu_.
                {
                    std::lock_guard lock(mu_);
                    if (lc.eager_busy.load(std::memory_order_acquire)) { continue; }
                    if (seq != lc.gpu->sequence() ||
                        seq == lc.last_replay_epoch_seq.load(std::memory_order_relaxed)) { continue; }
                    lc.last_replay_epoch_seq.store(seq, std::memory_order_relaxed);
                    s.reset_reuse();
                    s.active = true;
                    s.seq = seq;
                    s.gen = gen;
                    s.hseq = req;
                    s.cancel_base = cancel_gen_.load(std::memory_order_acquire);
                    s.fail_base = fail_gen_.load(std::memory_order_acquire);
                    s.fallback = (prep == req && ab != req);
                    std::copy(scratch_routed.begin(), scratch_routed.end(), s.routed_mask.begin());
                    s.plan = std::make_unique<WavePlanSession>(
                        cfg_.experts, cfg_.wave_slots, cfg_.early_experts_per_wave,
                        s.routed_mask, scratch_resident);
                    made_progress = true;
                }
#else
                continue;
#endif
            }

            any_active = true;
            // Drain layer completion events into this replay session. Replay sessions NEVER
            // accept untagged (handshake_sequence == 0) events: strict sequence binding.
            batch.clear();
            {
                std::lock_guard elock(lc.events_mu);
                while (!lc.events.empty()) {
                    batch.push_back(lc.events.front());
                    lc.events.pop_front();
                }
            }
            for (const auto& ev : batch) {
                if (ev.handshake_sequence != 0 && ev.handshake_sequence == uint64_t(s.hseq)) {
                    (void)s.plan->note_device_ready(ev.expert, ev.kind);
                } else {
                    stale_events_.fetch_add(1, std::memory_order_relaxed);
                }
            }

            // Determine abort/cancel signals; defer all side effects and counters to one place.
            if (cancel_gen_.load(std::memory_order_acquire) != s.cancel_base) {
                s.abort = true;
                s.cancel_kind = true;
                if (s.reason.empty()) { s.reason = "graph ready-first: replay session cancelled"; }
            }
            if (fail_gen_.load(std::memory_order_acquire) != s.fail_base) {
                s.abort = true;
                if (s.reason.empty()) {
                    std::lock_guard lock(mu_);
                    s.reason = last_error_.empty()
                                   ? std::string("graph ready-first: producer failure")
                                   : last_error_;
                }
            }
#ifdef NINFER_HY41_T2_READY_FIRST
            std::uint32_t p_now = 0, a_now = 0;
            bound_delivery()->ready_first_state(nullptr, &p_now, &a_now, nullptr);
            if (s.hseq != 0 && a_now == s.hseq) {
                s.abort = true;
                if (s.reason.empty()) { s.reason = "graph ready-first: delivery handshake aborted"; }
            }
            try {
                bound_delivery()->check();
            } catch (const std::exception& error) {
                s.abort = true;
                if (s.reason.empty()) { s.reason = error.what(); }
            }
            if (!s.abort && p_now == s.hseq && a_now != s.hseq) { s.fallback = true; }
#endif
            if (stop_.load(std::memory_order_acquire)) {
                s.abort = true;
                if (s.reason.empty()) { s.reason = "graph ready-first: controller stopping"; }
            }

            if (!s.abort && !s.plan->fully_published()) {
                while (auto step = s.plan->next_publication(s.fallback)) {
                    bool ok = false;
                    try {
                        if (step->state == WaveState::Ready) {
                            std::fill(scratch_mask.begin(), scratch_mask.end(), std::int32_t{0});
                            for (const auto e : step->experts) {
                                scratch_mask[std::size_t(e)] = 1;
                            }
                            ok = lc.gpu->publish_sequence(step->slot, scratch_mask.data(), s.gen,
                                                          s.seq);
                        } else {
                            ok = lc.gpu->publish_empty_sequence(step->slot, s.gen, s.seq);
                        }
                    } catch (const std::exception& error) {
                        ok = false;
                        if (s.reason.empty()) { s.reason = error.what(); }
                    }
                    if (!ok) {
                        s.abort = true;
                        if (s.reason.empty()) {
                            s.reason = "graph ready-first: wave publication rejected by epoch/ledger";
                        }
                        break;
                    }
                    made_progress = true;
                    s.produced.push_back(std::move(*step));
                    const auto& pushed = s.produced.back();
                    if (!s.fallback && pushed.state == WaveState::Ready && !pushed.experts.empty()) {
                        early_waves_.fetch_add(1, std::memory_order_relaxed);
                        if (pushed.has_missing) {
                            early_missing_waves_.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }

            if (s.abort && !s.abort_counted) {
                s.plan->mark_aborted();
                lc.gpu->abort_current();
#ifdef NINFER_HY41_T2_READY_FIRST
                if (bound_delivery() != nullptr) { (void)bound_delivery()->abort_ready_phase(s.hseq); }
#endif
                if (s.cancel_kind) {
                    cancellations_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    failures_.fetch_add(1, std::memory_order_relaxed);
                    failed_flag_.store(true, std::memory_order_release);
                }
                latch_error(s.seq);
                if (!s.reason.empty()) {
                    std::lock_guard lock(mu_);
                    if (last_error_.empty()) { last_error_ = s.reason; }
                }
                s.abort_counted = true;
            }

            if (s.plan->fully_published() || s.abort) {
                if (!s.abort) {
                    if (!WavePlanSession::verify_exact_partition(s.produced, cfg_.experts,
                                                                 cfg_.wave_slots, s.routed_mask)) {
                        // Exact-once coverage failure must never produce publishable logits.
                        s.abort = true;
                        lc.gpu->abort_current();
                        failures_.fetch_add(1, std::memory_order_relaxed);
                        failed_flag_.store(true, std::memory_order_release);
                        latch_error(s.seq);
                        std::lock_guard lock(mu_);
                        if (last_error_.empty()) {
                            last_error_ = "graph ready-first: exact partition invariant failed";
                        }
                    } else {
                        graph_sessions_.fetch_add(1, std::memory_order_relaxed);
                        lc.graph_awaiting_release.store(true, std::memory_order_release);
                    }
                }
                s.active = false;
            }
        }

        if (made_progress || any_active) {
            last_work = std::chrono::steady_clock::now();
            if (spin_us > 0) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
                continue;
            }
        } else if (spin_us > 0 &&
                   std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - last_work)
                           .count() < spin_us) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
            continue;
        }
        const auto idle_us =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - last_work)
                .count();
        const auto sleep_us =
            idle_us < 2000 ? std::max<std::uint32_t>(1, cfg_.poll_interval_us)
                           : std::max<std::uint32_t>(200, cfg_.poll_interval_us * 4);
        std::unique_lock lock(mu_);
        cv_.wait_for(lock, std::chrono::microseconds(sleep_us));
    }

    // Shutdown: abort any active sessions so device polls exit, drain observable retirements
    // briefly (bounded), then return. Never blocks thread destruction indefinitely.
    for (std::uint32_t li = 0; li < cfg_.moe_layers; ++li) {
        if (sess[li].active) { layers_[li]->gpu->abort_current(); }
    }
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    do {
        for (std::uint32_t li = 0; li < cfg_.moe_layers; ++li) { release_layer_slots(li); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < drain_deadline);
}

bool GraphReadyFirstController::wait_idle(std::uint32_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    for (;;) {
        for (std::uint32_t li = 0; li < cfg_.moe_layers; ++li) { release_layer_slots(li); }
        bool clean = true;
        for (std::uint32_t li = 0; li < cfg_.moe_layers; ++li) {
            if (!layer_release_clean(li)) {
                clean = false;
                break;
            }
        }
        if (clean) {
            // Also ensure worker has no active session mid-publication: replay_running_ is
            // unused as a flag; graph_awaiting_release is set only once session fully published,
            // so also check worker session activity indirectly via no unreleased epochs after
            // a quiescent grace tick below.
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            bool still_clean = true;
            for (std::uint32_t li = 0; li < cfg_.moe_layers; ++li) {
                if (!layer_release_clean(li)) {
                    still_clean = false;
                    break;
                }
            }
            if (still_clean) { return true; }
        }
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::size_t GraphReadyFirstController::device_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& lc : layers_) { total += lc->gpu->device_bytes(); }
    return total;
}
std::size_t GraphReadyFirstController::pinned_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& lc : layers_) { total += lc->gpu->pinned_bytes(); }
    return total;
}
ReadyFirstGpu& GraphReadyFirstController::gpu_for_layer(std::size_t layer) const {
    if (layer >= layers_.size()) { throw std::out_of_range("graph ready-first: layer index"); }
    return *layers_[layer]->gpu;
}

} // namespace ninfer::hy41_t2
