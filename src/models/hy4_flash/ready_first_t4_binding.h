#pragma once

// Integration-only T2 <-> T4.3 producer binding (NOT on the T2 branch; delivered in
// integration-t4_3-binding.patch against M4 + T4.3 c1af3b8b + T4.3 correction-3 transport
// integration patch + T2 branch + T2 shared-only patch).
//
// Connects real T4.3 device-ready completion events to GraphReadyFirstController without
// owning or modifying T4's transport code beyond small explicit hooks in that patch.
// Uses T4.3's public methods from correction-3/expert-transport-integration.patch:
//   ExpertDelivery::poll_transport_fences()
//   ExpertDelivery::take_transport_device_ready(ExpertDeliveryReadyEvent*, size_t)
// plus one method added by integration-t4_3-binding.patch:
//   ExpertDelivery::ready_first_handshake_for_flush(std::uint64_t) -> handshake sequence

#include "core/expert_delivery.h"
#include "models/hy4_flash/ready_first_controller.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>

namespace ninfer::hy41_t2 {

class T43WaveProducerBinding {
public:
    explicit T43WaveProducerBinding(GraphReadyFirstController& controller,
                                    std::uint32_t poll_interval_us = 50);
    ~T43WaveProducerBinding();
    T43WaveProducerBinding(const T43WaveProducerBinding&) = delete;
    T43WaveProducerBinding& operator=(const T43WaveProducerBinding&) = delete;

    [[nodiscard]] std::uint64_t forwarded_events() const noexcept {
        return forwarded_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t rejected_events() const noexcept {
        return rejected_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t polls() const noexcept {
        return polls_.load(std::memory_order_relaxed);
    }

private:
    void attach(ExpertDelivery* delivery);
    void loop(ExpertDelivery* delivery, std::uint32_t poll_us);

    GraphReadyFirstController* controller_ = nullptr;
    std::uint32_t poll_interval_us_ = 50;
    std::atomic<bool> stop_{false};
    std::mutex start_mu_;
    bool started_ = false;
    std::thread worker_;
    std::atomic<std::uint64_t> forwarded_{0}, rejected_{0}, polls_{0};
};

} // namespace ninfer::hy41_t2
