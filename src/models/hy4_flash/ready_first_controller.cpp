#include "models/hy4_flash/ready_first_controller.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/mapped_host_copy.h"
#ifdef NINFER_HY41_T2_READY_FIRST
#include "core/expert_delivery.h"
#endif

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::hy41_t2 {
namespace {
ReadyFirstController*& current_slot() noexcept {
    static thread_local ReadyFirstController* current = nullptr;
    return current;
}
} // namespace

ReadyFirstController* current_controller() noexcept { return current_slot(); }

#ifdef NINFER_HY41_T2_READY_FIRST
bool DeliveryPhaseBinding::publish(std::uint32_t phase) noexcept {
    return delivery_->publish_ready_phase(sequence_, phase);
}
std::uint64_t DeliveryPhaseBinding::wait(cudaStream_t stream, std::uint32_t phase) {
    return delivery_->await_ready_phase(stream, phase);
}
bool DeliveryPhaseBinding::abort() noexcept { return delivery_->abort_ready_phase(sequence_); }
#endif

ControllerScope::ControllerScope(ReadyFirstController* controller) noexcept
    : previous_(current_slot()) {
    current_slot() = controller;
}
ControllerScope::~ControllerScope() { current_slot() = previous_; }

LocalReadyFirstController::LocalReadyFirstController(
    std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves,
    ReadyFirstScheduler::Options options)
    : gpu_(pairs, experts, waves), scheduler_(options), experts_(experts), waves_(waves),
      pending_(waves) {
    if (waves == 0 || options.max_in_flight == 0 || options.max_in_flight > waves) {
        throw std::invalid_argument("ready-first controller: in-flight exceeds wave slots");
    }
    copy_stream_ = create_copy_stream(true);
}

LocalReadyFirstController::~LocalReadyFirstController() {
    if (active_ || executing_) {
        scheduler_.cancel();
        if (active_stream_ != nullptr) { cleanup_slots(active_stream_); }
    }
    if (copy_stream_ != nullptr) {
        cudaStreamSynchronize(copy_stream_);
        cudaStreamDestroy(copy_stream_);
    }
}

void LocalReadyFirstController::set_call(const CallRoutes& call) {
    if (executing_) { throw std::logic_error("ready-first controller: concurrent set_call"); }
    if (active_ && !scheduler_.drained()) {
        throw std::logic_error("ready-first controller: previous call is not drained");
    }
    if (call.routes.empty() ||
        call.routes.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("ready-first controller: invalid route pair count");
    }
    gpu_.begin(call.generation, std::uint32_t(call.routes.size()));
    try {
        scheduler_.begin_call(call);
    } catch (...) {
        active_ = false;
        throw;
    }
    call_ = call;
    next_slot_ = 0;
    for (auto& slot : pending_) { slot = PendingSlot{}; }
    active_ = true;
}

PublishResult LocalReadyFirstController::publish(const Completion& completion) {
    if (!active_) { return PublishResult::Stale; }
    return scheduler_.publish(completion);
}
void LocalReadyFirstController::publish_fence(std::uint64_t fence) {
    scheduler_.publish_fence(fence);
}
void LocalReadyFirstController::fail_expert(std::int32_t expert, const std::string& reason) {
    scheduler_.fail_expert(expert, reason);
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
    // The executor calls this only after delivery->await() and its error check
    // have succeeded.  These D2H reads therefore observe the final split lists,
    // not a guessed or partially published route partition.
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
    // This is the sole readiness certification in deferred mode: the real
    // delivery barrier has completed, so no destination is fabricated here.
    scheduler_.mark_all_ready_after_barrier();
}

bool LocalReadyFirstController::can_execute(cudaStream_t stream) const noexcept {
    if (stream == nullptr) { return false; }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status == cudaStreamCaptureStatusNone;
}

void LocalReadyFirstController::retire_slot(std::uint32_t slot, const Work& work,
                                             cudaStream_t stream,
                                             const ReadyFirstController::StageCompletion& completion) {
    // Eager retirement synchronizes after the last reader, so release and the
    // scheduler acknowledgement cannot run ahead of the actual GPU consumer.
    gpu_.retire(slot, stream);
    if (work.projection == Projection::GateUp) {
        // The stage callback names the guarded product allocation.  Publish
        // only now, after its GPU producer has finished, and with the same
        // lease that authorized this gate/up wave.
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
    gpu_.release(slot);
    if (!scheduler_.acknowledge(work.wave)) {
        throw std::logic_error("ready-first controller: duplicate wave acknowledgement");
    }
    pending_[slot].published = false;
}

void LocalReadyFirstController::cleanup_slots(cudaStream_t stream) noexcept {
    for (std::uint32_t slot = 0; slot < waves_; ++slot) {
        if (!pending_[slot].published) { continue; }
        try {
            gpu_.retire(slot, stream);
            gpu_.release(slot);
            (void)scheduler_.acknowledge(pending_[slot].work.wave);
        } catch (...) {
            // Cancellation is best-effort during error teardown.  The delivery
            // owner's latched failure remains the authority; no new work is
            // dispatched after this path.
        }
        pending_[slot].published = false;
    }
}

void LocalReadyFirstController::execute(const Callbacks& callbacks,
                                        const std::int32_t* ids, cudaStream_t stream,
                                        const std::function<void()>& before_await) {
    if (!active_ || executing_) { throw std::logic_error("ready-first controller: inactive call"); }
    if (!can_execute(stream)) {
        throw std::logic_error("ready-first controller: dynamic local consumer is eager-only");
    }
    if (ids == nullptr || !callbacks.full) {
        throw std::invalid_argument("ready-first controller: missing ids or full-expert callback");
    }
    executing_ = true;
    active_stream_ = stream;
    try {
        bool before_done = false;
        for (;;) {
            Work work;
            const auto result = scheduler_.wait_next(work);
            if (result == NextResult::Empty) { break; }
            if (result == NextResult::Failed) {
                throw std::runtime_error(scheduler_.failure_reason().empty()
                                             ? "ready-first controller: readiness failure"
                                             : scheduler_.failure_reason());
            }
            if (result != NextResult::Ready) { continue; }

            // Shared-expert and lookahead work is independent of the routed
            // subset scratch.  Launch it before the first blocking readiness
            // wait, preserving its existing overlap purpose.
            if (!before_done && before_await) {
                before_await();
                before_done = true;
            }

            const std::uint32_t slot = next_slot_++ % waves_;
            if (pending_[slot].published) {
                throw std::logic_error("ready-first controller: wave slot was not retired");
            }
            std::vector<std::int32_t> mask(call_.experts, 0);
            for (const auto e : work.experts) {
                if (e < 0 || std::size_t(e) >= mask.size()) {
                    throw std::logic_error("ready-first controller: invalid work expert");
                }
                mask[std::size_t(e)] = 1;
            }
            if (!gpu_.publish(slot, mask.data(), copy_stream_, call_.generation)) {
                throw std::logic_error("ready-first controller: stale wave publication");
            }
            pending_[slot] = PendingSlot{true, work};
            if (!gpu_.wait(slot, stream)) {
                throw std::runtime_error("ready-first controller: device readiness failure");
            }
            gpu_.filter(ids, stream, slot);

            const StageFn* stage = &callbacks.full;
            if (work.projection == Projection::GateUp) { stage = &callbacks.gate_up; }
            if (work.projection == Projection::Down) { stage = &callbacks.down; }
            if (!*stage) {
                throw std::logic_error(
                    "ready-first controller: projection stage has no guarded callback");
            }
            if (scheduler_.failed() || scheduler_.cancelled()) {
                throw std::runtime_error(scheduler_.failure_reason().empty()
                                             ? "ready-first controller: call failed before dispatch"
                                             : scheduler_.failure_reason());
            }
            const ReadyFirstController::StageCompletion completion =
                (*stage)(work, gpu_.filtered_ids(slot));
            retire_slot(slot, work, stream, completion);
        }
        if (!before_done && before_await) { before_await(); }
        if (!scheduler_.drained()) {
            throw std::logic_error("ready-first controller: call ended with pending routes");
        }
        ++executions_;
        active_ = false;
        executing_ = false;
        active_stream_ = nullptr;
    } catch (...) {
        scheduler_.cancel();
        cleanup_slots(stream);
        active_ = false;
        executing_ = false;
        active_stream_ = nullptr;
        throw;
    }
}

void LocalReadyFirstController::cancel() {
    scheduler_.cancel();
    if (active_stream_ != nullptr) { cleanup_slots(active_stream_); }
    active_ = false;
    executing_ = false;
    active_stream_ = nullptr;
}

} // namespace ninfer::hy41_t2
