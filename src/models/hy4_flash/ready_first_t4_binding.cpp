#include "models/hy4_flash/ready_first_t4_binding.h"

#include "core/expert_transport.h"

#include <chrono>
#include <thread>
#include <vector>

namespace ninfer::hy41_t2 {
namespace {
static_assert(static_cast<std::uint8_t>(transport::Projection::Whole) == 0 &&
                  static_cast<std::uint8_t>(transport::Projection::GateUp) == 1 &&
                  static_cast<std::uint8_t>(transport::Projection::Down) == 2,
              "T4.3 projection encoding matches T2 controller projection_kind contract");
} // namespace

T43WaveProducerBinding::T43WaveProducerBinding(GraphReadyFirstController& controller,
                                               std::uint32_t poll_interval_us)
    : controller_(&controller),
      poll_interval_us_(poll_interval_us == 0 ? 50 : poll_interval_us) {
    // Attaches lazily to the ExpertDelivery passed by Executor::run_experts_gpu through
    // controller->bind_delivery(), so callers only need ControllerScope (no Executor internals).
    controller_->set_delivery_bound_callback(
        [this](ExpertDelivery* delivery) { attach(delivery); });
}

T43WaveProducerBinding::~T43WaveProducerBinding() {
    controller_->set_delivery_bound_callback({});
    stop_.store(true, std::memory_order_release);
    std::thread to_join;
    {
        std::lock_guard lock(start_mu_);
        to_join = std::move(worker_);
    }
    if (to_join.joinable()) { to_join.join(); }
}

void T43WaveProducerBinding::attach(ExpertDelivery* delivery) {
    if (delivery == nullptr) { return; }
    std::lock_guard lock(start_mu_);
    if (started_) { return; }
    started_ = true;
    worker_ = std::thread(&T43WaveProducerBinding::loop, this, delivery, poll_interval_us_);
}

void T43WaveProducerBinding::loop(ExpertDelivery* delivery, std::uint32_t poll_us) {
    std::vector<ExpertDeliveryReadyEvent> events(256);
    while (!stop_.load(std::memory_order_acquire)) {
        try {
            delivery->poll_transport_fences();
            polls_.fetch_add(1, std::memory_order_relaxed);
            const std::size_t n =
                delivery->take_transport_device_ready(events.data(), events.size());
            for (std::size_t i = 0; i < n; ++i) {
                const auto& ev = events[i];
                // Early waves are restricted to stable-generation cache Slot destinations
                // (transport::DestinationKind::Slot == 1) and demand `serve` handshakes:
                // ready_first_handshake_for_flush returns 0 for lookahead/post/background
                // flushes and for expired entries, which are intentionally not early waves.
                if (!ev.device_ready ||
                    ev.destination_kind !=
                        static_cast<std::uint8_t>(transport::DestinationKind::Slot)) {
                    rejected_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const std::uint32_t hseq =
                    delivery->ready_first_handshake_for_flush(ev.request);
                if (hseq == 0) {
                    rejected_.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                controller_->on_transport_device_ready(
                    ev.layer, static_cast<std::int32_t>(ev.expert), ev.projection,
                    ev.destination_generation, uint64_t(hseq));
                forwarded_.fetch_add(1, std::memory_order_relaxed);
            }
            if (n > 0) { continue; } // keep draining bursts promptly
        } catch (...) {
            // Never let a polling error kill the thread silently while work is outstanding;
            // controller observes delivery->check()/handshake abort via its own checks.
        }
        std::this_thread::sleep_for(std::chrono::microseconds(poll_us));
    }
}

} // namespace ninfer::hy41_t2
