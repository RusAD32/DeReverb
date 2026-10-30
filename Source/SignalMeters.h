#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

namespace dereverb
{
// Peaks at the host rate. Stems are measured after Strength, before their
// faders, Enable switches and master gain. No additional audio buffers.
struct SignalPeaks
{
    float input = 0, clean = 0, reverb = 0;
    void observe (float in, float cleaned, float removed) noexcept
    {
        const auto peak = [] (float current, float value)
        {
            return std::isfinite (value) ? std::max (current, std::abs (value)) : current;
        };
        input = peak (input, in);
        clean = peak (clean, cleaned);
        reverb = peak (reverb, removed);
    }
};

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
        const std::array<float, 3> values { peaks.input, peaks.clean, peaks.reverb };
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
                 pending[2].exchange (0, std::memory_order_relaxed) };
    }
private:
    static_assert (std::atomic<float>::is_always_lock_free);
    std::atomic<bool> active { false };
    std::array<std::atomic<float>, 3> pending {};
};
}
