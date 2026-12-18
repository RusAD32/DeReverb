#pragma once
#include "SignalPeaks.h"
namespace dereverb
{
// Audio thread publishes once per callback; message thread exchanges peaks at
// its refresh rate. A peak between refreshes is retained, not overwritten by
// subsequent quiet callbacks. No locks, allocations or per-sample atomics.
class SignalMeters
{
public:
    void setActive (bool enabled) noexcept
    {
        if (! enabled) active.store (false, std::memory_order_relaxed);
        reset();
        if (enabled) active.store (true, std::memory_order_relaxed);
    }
    bool isActive() const noexcept { return active.load (std::memory_order_relaxed); }
    void reset() noexcept { for (auto& value : pending) value.store (0, std::memory_order_relaxed); }
    void publish (const SignalPeaks& peaks) noexcept
    {
        if (! isActive()) return;
        const std::array<float, 4> values { peaks.input, peaks.clean, peaks.reverb, peaks.output };
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            const auto value = std::isfinite (values[i]) ? std::max (0.0f, values[i]) : 0.0f;
            auto old = pending[i].load (std::memory_order_relaxed);
            while (value > old && ! pending[i].compare_exchange_weak (old, value, std::memory_order_relaxed)) {}
        }
    }
    SignalPeaks readAndReset() noexcept
    {
        return { pending[0].exchange (0, std::memory_order_relaxed),
                 pending[1].exchange (0, std::memory_order_relaxed),
                 pending[2].exchange (0, std::memory_order_relaxed),
                 pending[3].exchange (0, std::memory_order_relaxed) };
    }
private:
    static_assert (std::atomic<float>::is_always_lock_free);
    std::atomic<bool> active { false };
    std::array<std::atomic<float>, 4> pending {};
};
}
