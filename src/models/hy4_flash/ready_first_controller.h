#pragma once

// T2 execution-consumer binding. The executor keeps ownership of MoE arithmetic
// and supplies stage callbacks; the controller owns readiness consumption,
// subset filtering, waiting and retirement.

#include "core/expert_ready_first.h"
#include "core/expert_ready_first_gpu.h"
#include "core/expert_delivery.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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
    // Legacy elapsed-ns wait. For compute consumers that must not confuse abort with
    // readiness, use wait_status(): it writes 1 (ready) or 0 (aborted) into device_status
    // on `stream`, and the consuming kernel reads device_status on the same stream.
    std::uint64_t wait(cudaStream_t stream, std::uint32_t phase);
    void wait_status(cudaStream_t stream, std::uint32_t phase, std::uint32_t* device_status);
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
        // a projection. Whole-expert fallback remains available when the
        // scheduler was constructed with projection_split=false.
        StageFn gate_up;
        StageFn down;
        // Active route-pair count for this call/graph (T * top_k). Zero falls back to the
        // ReadyFirstGpu active_pairs set by begin(). Fixed per captured graph.
        std::uint32_t pairs = 0;
    };

    ReadyFirstController() = default;
    virtual ~ReadyFirstController() = default;
    ReadyFirstController(const ReadyFirstController&) = delete;
    ReadyFirstController& operator=(const ReadyFirstController&) = delete;

    virtual bool active() const noexcept = 0;
    virtual bool can_execute(cudaStream_t stream) const noexcept = 0;
    // Whether the controller can consume MoE delivery layer `layer` (moe_idx). Layers
    // outside its allocated set keep M4's exact original path.
    virtual bool supports_layer(std::size_t layer) const noexcept {
        (void)layer;
        return true;
    }
    // Deferred mode is a correctness adapter: the executor completes M4's
    // real final barrier before bind_after_barrier(), then runs subsets. It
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
    // Layer-qualified entry point used by Executor::run_experts_gpu so per-layer wave
    // contexts are distinct inside a multi-layer captured decode graph. Default forwards
    // to execute().
    virtual void execute_layer(std::size_t layer, const Callbacks& callbacks,
                               const std::int32_t* ids, cudaStream_t stream,
                               const std::function<void()>& before_await) {
        (void)layer;
        execute(callbacks, ids, stream, before_await);
    }
    // Thread-safe cancellation/failure notification. Never blocks a consumer forever.
    virtual void cancel() = 0;
    // Called by Executor::run_experts_gpu on the T2 path with its ExpertDelivery pointer so a
    // ControllerScope-installed controller binds without needing an Executor accessor.
    virtual void bind_delivery(ExpertDelivery* delivery) { (void)delivery; }
    virtual bool failed() const noexcept { return false; }
    virtual std::string failure_message() const { return {}; }

    // Shared one-shot failure token consumed by Executor::check_experts() (shared-only
    // integration hunk) via consume_controller_error_token(). A nonzero value is exchanged
    // to 0 on check so an aborted round cannot commit logits while later healthy rounds
    // after cleanup are not poisoned.
    [[nodiscard]] std::shared_ptr<std::atomic<std::uint32_t>> error_token() const noexcept {
        return error_token_;
    }

protected:
    std::shared_ptr<std::atomic<std::uint32_t>> error_token_ =
        std::make_shared<std::atomic<std::uint32_t>>(0);

    void latch_error(std::uint32_t code = 1) noexcept {
        if (code == 0) { code = 1; }
        auto cur = error_token_->load(std::memory_order_relaxed);
        while (cur == 0 &&
               !error_token_->compare_exchange_weak(cur, code, std::memory_order_release,
                                                    std::memory_order_relaxed)) {
        }
    }
};

// Binding is thread-local because begin()/await() and graph capture/replay launch run on
// the executor's calling thread. Scope restores previous controller on unwind.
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

// Reads current_controller() (or returns 0 if none) and exchanges its one-shot error token
// to 0. Called by Executor::check_experts() integration hunk before logits/token commit.
[[nodiscard]] std::uint32_t consume_controller_error_token() noexcept;

// Eager reference consumer, dynamic subset adapter and synthetic/real completion consumer.
// `publish`/`fail_expert`/`cancel` are thread-safe and feed BOTH the CPU scheduler and the
// GPU wave mailbox abort word so a consumer blocked in gpu_.wait never spins past failure.
class LocalReadyFirstController final : public ReadyFirstController {
public:
    LocalReadyFirstController(std::uint32_t pairs, std::uint32_t experts,
                              std::uint32_t waves = 4,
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

    bool active() const noexcept override { return active_.load(std::memory_order_acquire); }
    bool can_execute(cudaStream_t stream) const noexcept override;
    void execute(const Callbacks& callbacks, const std::int32_t* ids, cudaStream_t stream,
                 const std::function<void()>& before_await) override;
    void execute_layer(std::size_t layer, const Callbacks& callbacks,
                       const std::int32_t* ids, cudaStream_t stream,
                       const std::function<void()>& before_await) override;
    void cancel() override;
    bool failed() const noexcept override { return failed_.load(std::memory_order_acquire); }
    std::string failure_message() const override;

    // Best-effort retry of slot cleanup on `stream` for slots still unreleased after an
    // exception. Returns true when every slot is released. Never clears published flags
    // without confirmed device retirement.
    bool recover_slots(cudaStream_t stream) noexcept;

    [[nodiscard]] ReadyFirstScheduler& scheduler() noexcept { return scheduler_; }
    [[nodiscard]] ReadyFirstGpu& gpu() noexcept { return gpu_; }
    [[nodiscard]] SchedulerStats stats() const { return scheduler_.stats(); }
    [[nodiscard]] std::uint64_t executions() const noexcept {
        return executions_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t deferred_executions() const noexcept {
        return deferred_executions_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t unreleased_slots() const noexcept {
        return pending_ledger_unreleased();
    }
    std::size_t pending_ledger_unreleased() const noexcept;

private:
    std::uint64_t next_gpu_generation() noexcept;
    void retire_slot(std::uint32_t slot, const Work& work, cudaStream_t stream,
                     const StageCompletion& completion);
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
    std::uint64_t gpu_gen_counter_ = 1000;
    std::atomic<std::uint64_t> executions_{0}, deferred_executions_{0};
    bool deferred_ = false;
    std::atomic<bool> active_{false};
    std::atomic<bool> executing_{false};
    std::atomic<bool> failed_{false};
    std::atomic<bool> cancel_requested_{false};
    std::string failure_reason_;
    mutable std::mutex reason_mu_;
    mutable std::mutex state_mu_;
    std::condition_variable state_cv_;
    mutable std::mutex cleanup_mu_;
    WaveSlotLedger pending_ledger_;
    std::vector<Work> pending_work_;
};

// Concrete narrow decode/verify controller supporting BOTH:
//  1. Non-deferred eager execution (cuda_graphs=0): executes resident experts immediately,
//     early missing waves as real T4.3 device-ready events land, and remaining leftovers in
//     the single final wave after M4's real `prepared` delivery barrier.
//  2. Captured narrow CUDA graphs and repeated replay (cuda_graphs=1): captures a fixed
//     `wave_slots` topology per MoE layer using `ReadyFirstGpu` mapped-epoch kernels. During
//     replay, the controller's replay worker thread observes each layer's new mapped epoch
//     sequence (written on compute stream by advance_epoch_kernel after split_routes),
//     partitions routed experts from split_routes' mapped `needed` words into disjoint
//     WavePlanSession waves, publishes masks into wave mailboxes with release-ordered
//     sequence tokens, and releases slots as device `retired` words are observed. M4's
//     `delivery->await` is still captured after all waves to join the worker and preserve
//     stream ordering before the next layer's split_routes.
//
// Producer binding for T4.3: T43WaveProducerBinding (delivered in integration-t4_3-binding.patch)
// connects `on_transport_device_ready` and `set_fence_poller` to T4.3's real device-ready
// completions. This class itself depends only on T2 + shared `ExpertDelivery` accessors,
// so it also works on M4+T2 alone using real resident early waves and real `prepared` fallback.
class GraphReadyFirstController final : public ReadyFirstController {
public:
    struct Config {
        std::uint32_t pairs = 0;
        std::uint32_t experts = 512;
        std::uint32_t moe_layers = 41;
        std::uint32_t wave_slots = 4;          // fixed slots per layer (>= 2, <= 64)
        std::uint32_t early_experts_per_wave = 8;
        std::uint32_t poll_interval_us = 50;
    };

    explicit GraphReadyFirstController(Config config, ExpertDelivery* delivery = nullptr);
    ~GraphReadyFirstController() override;

    bool active() const noexcept override {
        return enabled_.load(std::memory_order_acquire);
    }
    bool can_execute(cudaStream_t stream) const noexcept override;
    bool supports_layer(std::size_t layer) const noexcept override {
        return layer < cfg_.moe_layers;
    }
    void set_enabled(bool enabled) noexcept { enabled_.store(enabled, std::memory_order_release); }
    void bind_delivery(ExpertDelivery* delivery) override;
    // Optional observer invoked (once) when a concrete ExpertDelivery is first bound.
    void set_delivery_bound_callback(std::function<void(ExpertDelivery*)> cb);

    void execute(const Callbacks& callbacks, const std::int32_t* ids, cudaStream_t stream,
                 const std::function<void()>& before_await) override;
    void execute_layer(std::size_t layer, const Callbacks& callbacks,
                       const std::int32_t* ids, cudaStream_t stream,
                       const std::function<void()>& before_await) override;
    void cancel() override;
    bool failed() const noexcept override { return failed_flag_.load(std::memory_order_acquire); }
    std::string failure_message() const override;

    // Thread-safe producer/fault entry points. Non-blocking; never call CUDA from inside.
    // `projection_kind`: 0 = Whole, 1 = GateUp, 2 = Down (ninfer::transport::Projection).
    // `handshake_sequence` must equal the layer's current delivery handshake request sequence
    // for replay sessions (0 accepted only by eager/test sessions as untagged).
    void on_transport_device_ready(std::uint32_t layer, std::int32_t expert,
                                   std::uint8_t projection_kind,
                                   std::uint64_t destination_generation,
                                   std::uint64_t handshake_sequence);
    void fail_active(const std::string& reason);
    void on_delivery_failed(std::uint32_t handshake_sequence);

    // Optional external fence poller (e.g. ExpertDelivery::poll_transport_fences). Called by
    // the worker thread outside controller locks.
    void set_fence_poller(std::function<void()> poller);
    void set_early_defer_for_test(std::uint32_t delay_us) noexcept {
        test_early_delay_us_.store(delay_us, std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t executions() const noexcept {
        return completed_sessions_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t eager_executions() const noexcept {
        return eager_sessions_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t graph_replay_executions() const noexcept {
        return graph_completed_sessions_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t graph_wave_sessions() const noexcept {
        return graph_sessions_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t early_waves() const noexcept {
        return early_waves_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t early_missing_waves() const noexcept {
        return early_missing_waves_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t released_waves() const noexcept {
        return released_waves_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t failures() const noexcept {
        return failures_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t cancellations() const noexcept {
        return cancellations_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t stale_or_dropped_events() const noexcept {
        return stale_events_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t device_bytes() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;
    [[nodiscard]] ReadyFirstGpu& gpu_for_layer(std::size_t layer) const;
    // Waits (bounded) until no replay session or unreleased wave slots remain.
    bool wait_idle(std::uint32_t timeout_ms = 5000);

private:
    struct CompletionEvent {
        std::uint32_t layer = 0;
        std::int32_t expert = -1;
        std::uint8_t kind = 0; // 0 Whole, 1 GateUp, 2 Down (transport::Projection encoding)
        std::uint64_t destination_generation = 0;
        std::uint64_t handshake_sequence = 0;
    };

    struct LayerContext {
        explicit LayerContext(std::uint32_t pairs, std::uint32_t experts, std::uint32_t waves)
            : gpu(std::make_unique<ReadyFirstGpu>(pairs, experts, waves)),
              eager_routed(experts, 0),
              eager_resident(experts, 0),
              eager_mask(experts, 0),
              eager_slot_pub(waves, false),
              eager_steps(waves) {
            eager_produced.reserve(waves);
            eager_batch.reserve(64);
        }
        std::unique_ptr<ReadyFirstGpu> gpu;
        std::atomic<bool> eager_busy{false};
        std::atomic<bool> graph_awaiting_release{false};
        std::atomic<std::uint32_t> last_replay_epoch_seq{0};
        std::mutex events_mu;
        std::deque<CompletionEvent> events; // bounded per-layer completion queue
        // Reusable per-layer eager scratch (avoids per-layer heap allocations).
        std::vector<std::uint8_t> eager_routed;
        std::vector<std::uint8_t> eager_resident;
        std::vector<std::int32_t> eager_mask;
        std::vector<bool> eager_slot_pub;
        std::vector<PlannedWave> eager_steps;
        std::vector<PlannedWave> eager_produced;
        std::vector<CompletionEvent> eager_batch;
    };

    void worker_loop();
    void release_layer_slots(std::size_t layer) noexcept;
    bool layer_release_clean(std::size_t layer) const;

    std::atomic<ExpertDelivery*> delivery_ptr_{nullptr};
    ExpertDelivery* bound_delivery() const noexcept {
        return delivery_ptr_.load(std::memory_order_acquire);
    }
    std::function<void(ExpertDelivery*)> delivery_bound_cb_;
    bool delivery_cb_called_ = false;
    Config cfg_{};
    std::vector<std::unique_ptr<LayerContext>> layers_; // sized moe_layers, built pre-capture
    std::atomic<bool> enabled_{true};
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> cancel_gen_{0}; // cancellation broadcast generation
    std::atomic<std::uint64_t> fail_gen_{0};   // producer-failure broadcast generation
    std::atomic<bool> failed_flag_{false};
    std::atomic<std::uint32_t> test_early_delay_us_{0};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> fence_poller_;
    std::string last_error_;
    std::atomic<bool> replay_running_{false};
    std::thread worker_;

    std::atomic<std::uint64_t> completed_sessions_{0}, eager_sessions_{0},
        graph_completed_sessions_{0}, graph_sessions_{0}, early_waves_{0},
        early_missing_waves_{0}, released_waves_{0}, failures_{0}, cancellations_{0},
        stale_events_{0};
};

} // namespace ninfer::hy41_t2
