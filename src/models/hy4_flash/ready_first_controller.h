#pragma once

// T2 execution-consumer binding.  The executor keeps ownership of MoE arithmetic
// and supplies stage callbacks; the controller owns readiness consumption,
// subset filtering, waiting and retirement.  No shared ExpertDelivery header is
// changed by this interface.

#include "core/expert_ready_first.h"
#include "core/expert_ready_first_gpu.h"
#include "core/expert_delivery.h"

#include <cuda_runtime.h>

#include <atomic>
#include <functional>
#include <stdexcept>

namespace ninfer::hy41_t2 {

#ifdef NINFER_HY41_T2_READY_FIRST
// Non-owning T4/graph binding to ExpertDelivery's sequence-tagged phases.
// The caller supplies the request sequence from split_routes and keeps the
// delivery alive through the final await/retirement.
class DeliveryPhaseBinding {
public:
    DeliveryPhaseBinding(ExpertDelivery& delivery, std::uint32_t sequence) noexcept
        : delivery_(&delivery), sequence_(sequence) {}
    [[nodiscard]] bool publish(std::uint32_t phase) noexcept;
    std::uint64_t wait(cudaStream_t stream, std::uint32_t phase);
    [[nodiscard]] bool abort() noexcept;
    [[nodiscard]] std::uint32_t sequence() const noexcept { return sequence_; }

private:
    ExpertDelivery* delivery_;
    std::uint32_t sequence_;
};
#endif

class ReadyFirstController {
public:
    struct StageCompletion {
        const void* destination = nullptr;
        std::uint64_t bytes = 0;
        std::uint64_t fence = 0;
    };
    using StageFn = std::function<StageCompletion(const Work&, const std::int32_t* filtered_ids)>;
    struct Callbacks {
        StageFn full;
        // Empty stage callbacks are a hard safety stop, not permission to drop
        // a projection.  Whole-expert fallback remains available when the
        // scheduler was constructed with projection_split=false.
        StageFn gate_up;
        StageFn down;
    };

    virtual ~ReadyFirstController() = default;
    virtual bool active() const noexcept = 0;
    // False for the local eager adapter.  A graph controller must provide a
    // fixed topology and a worker that completes retirements during replay.
    virtual bool can_execute(cudaStream_t stream) const noexcept = 0;
    // Deferred mode is a correctness adapter: the executor completes M4's
    // real final barrier before bind_after_barrier(), then runs subsets.  It
    // is not an early-readiness or performance path.
    virtual bool deferred_binding() const noexcept { return false; }
    virtual void bind_after_barrier(std::size_t layer, const std::int32_t* ids,
                                    std::uint32_t pairs, std::uint32_t top_k,
                                    const ExpertDelivery::Call& call, cudaStream_t stream) {
        (void)layer; (void)ids; (void)pairs; (void)top_k; (void)call; (void)stream;
        throw std::logic_error("ready-first controller: no deferred route binding");
    }
    virtual void execute(const Callbacks& callbacks, const std::int32_t* ids,
                         cudaStream_t stream,
                         const std::function<void()>& before_await) = 0;
    virtual void cancel() = 0;
};

// The binding is thread-local because begin()/await() and graph capture run on
// the executor's calling thread, while the producer completes on its worker.
// A scope restores the previous controller, so nested/model-specific calls do
// not leak activation into another model.
[[nodiscard]] ReadyFirstController* current_controller() noexcept;
class ControllerScope {
public:
    explicit ControllerScope(ReadyFirstController* controller) noexcept;
    ~ControllerScope();
    ControllerScope(const ControllerScope&) = delete;
    ControllerScope& operator=(const ControllerScope&) = delete;

private:
    ReadyFirstController* previous_;
};

// Eager reference consumer and T4 synthetic-completion adapter.  It is fully
// functional without T4: set_call() supplies the route/source partition and
// publish()/publish_fence()/fail_expert() supply synthetic completions.  T4 can
// bind the same methods to actual DMA completion notifications.
class LocalReadyFirstController final : public ReadyFirstController {
public:
    LocalReadyFirstController(std::uint32_t pairs, std::uint32_t experts,
                              std::uint32_t waves = 2,
                              ReadyFirstScheduler::Options options = {});
    ~LocalReadyFirstController() override;

    void set_call(const CallRoutes& call);
    PublishResult publish(const Completion& completion);
    void publish_fence(std::uint64_t fence);
    void fail_expert(std::int32_t expert, const std::string& reason);
    void set_deferred_binding(bool enabled) noexcept { deferred_ = enabled; }
    bool deferred_binding() const noexcept override { return deferred_; }
    void bind_after_barrier(std::size_t layer, const std::int32_t* ids,
                            std::uint32_t pairs, std::uint32_t top_k,
                            const ExpertDelivery::Call& call, cudaStream_t stream) override;

    bool active() const noexcept override {
        return active_.load(std::memory_order_acquire);
    }
    bool can_execute(cudaStream_t stream) const noexcept override;
    void execute(const Callbacks& callbacks, const std::int32_t* ids,
                 cudaStream_t stream,
                 const std::function<void()>& before_await) override;
    void cancel() override;

    [[nodiscard]] ReadyFirstScheduler& scheduler() noexcept { return scheduler_; }
    [[nodiscard]] ReadyFirstGpu& gpu() noexcept { return gpu_; }
    [[nodiscard]] SchedulerStats stats() const { return scheduler_.stats(); }
    [[nodiscard]] std::uint64_t executions() const noexcept { return executions_; }

private:
    void retire_slot(std::uint32_t slot, const Work& work, cudaStream_t stream,
                     const ReadyFirstController::StageCompletion& completion);
    void cleanup_slots(cudaStream_t stream) noexcept;

    ReadyFirstGpu gpu_;
    ReadyFirstScheduler scheduler_;
    cudaStream_t copy_stream_ = nullptr;
    cudaStream_t active_stream_ = nullptr;
    CallRoutes call_{};
    std::uint32_t experts_ = 0;
    std::uint32_t waves_ = 0;
    std::uint32_t next_slot_ = 0;
    std::uint64_t next_generation_ = 1;
    std::uint64_t executions_ = 0;
    bool deferred_ = false;
    std::atomic<bool> active_{false};
    bool executing_ = false;
    // Slots published by this call and not yet released.  The fixed array is
    // bounded by waves_; Work is retained for exact scheduler acknowledgement.
    struct PendingSlot {
        bool published = false;
        Work work;
    };
    std::vector<PendingSlot> pending_;
};

} // namespace ninfer::hy41_t2
