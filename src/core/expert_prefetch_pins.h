#pragma once

// T4.2: the producer's prefetch-pin reference rollback, extracted so it can be tested.
//
// `Table` must provide
//     <BasicLockable>& mutex();          (std::lock_guard deduces the type)
//     std::uint32_t& count(std::int16_t slot);
// and must be safe to index for every slot id the caller passes.
//
// The rollback takes the pin lock exactly once. The previous shape released the pin inside a
// `std::lock_guard` scope and then called a lock-taking release helper, which self-deadlocks on a
// non-recursive mutex; the fixture in tests/test_expert_transport.cpp proves the difference with a
// probe mutex that records re-entry instead of hanging.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace ninfer::transport {

// Releases exactly `references` references for `slot` and drops its most recent registration from
// `pins`, under a single lock acquisition. It never touches another slot's references.
template <class Table>
void rollback_pin_registration(Table& table, std::vector<std::int16_t>& pins,
                               std::int16_t slot, int references) {
    std::lock_guard lk(table.mutex());
    for (int i = 0; i < references; ++i) {
        auto& count = table.count(slot);
        if (count > 0) { --count; }
    }
    for (auto it = pins.rbegin(); it != pins.rend(); ++it) {
        if (*it == slot) {
            pins.erase(std::next(it).base());
            break;
        }
    }
}

// Releases every reference in `pins` and clears it, under a single lock acquisition.
template <class Table>
void release_pin_registrations(Table& table, std::vector<std::int16_t>& pins) {
    std::lock_guard lk(table.mutex());
    for (const auto slot : pins) {
        auto& count = table.count(slot);
        if (count > 0) { --count; }
    }
    pins.clear();
}

} // namespace ninfer::transport
