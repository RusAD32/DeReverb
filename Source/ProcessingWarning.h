#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>

namespace dereverb
{
// Audio thread publishes failures; the editor reads their age independently
// of playback and debug logging. Clock injection keeps hold-time tests exact.
template <class Clock = std::chrono::steady_clock>
class ProcessingWarning final
{
public:
    struct State { bool lamp = false, message = false; };

    void observe (uint64_t late, uint64_t dropped, bool realtime) noexcept
    {
        const bool increased = late > previousLate || dropped > previousDropped;
        previousLate = late;
        previousDropped = dropped;
        if (realtime && increased) lastFailureMs.store (nowMs(), std::memory_order_relaxed);
    }

    State state() const noexcept
    {
        const auto last = lastFailureMs.load (std::memory_order_relaxed);
        if (last < 0) return {};
        const auto age = nowMs() - last;
        return { age >= 0 && age < 2000, age >= 0 && age < 30000 };
    }

    // Lifecycle only, while audio callbacks are stopped.
    void reset() noexcept
    {
        previousLate = previousDropped = 0;
        lastFailureMs.store (-1, std::memory_order_relaxed);
    }

private:
    static int64_t nowMs() noexcept
    {
        return std::chrono::duration_cast<std::chrono::milliseconds> (Clock::now().time_since_epoch()).count();
    }
    uint64_t previousLate = 0, previousDropped = 0;
    std::atomic<int64_t> lastFailureMs { -1 };
};
}
