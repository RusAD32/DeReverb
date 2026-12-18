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
    struct State
    {
        bool lamp = false, message = false, inputDropped = false;
        uint64_t late = 0, drops = 0;
    };

    void observe (uint64_t late, uint64_t dropped, bool realtime) noexcept
    {
        if (realtime && (late > previousLate || dropped > previousDropped))
        {
            if (late > previousLate) lateCount.fetch_add (late - previousLate, std::memory_order_relaxed);
            if (dropped > previousDropped) dropCount.fetch_add (dropped - previousDropped, std::memory_order_relaxed);
            lastDrop.store (dropped > previousDropped, std::memory_order_relaxed);
            lastFailureMs.store (nowMs(), std::memory_order_release);
        }
        previousLate = late;
        previousDropped = dropped;
    }

    State state() const noexcept
    {
        const auto last = lastFailureMs.load (std::memory_order_acquire);
        const auto age = last < 0 ? -1 : nowMs() - last;
        return { age >= 0 && age < 2000, age >= 0 && age < 30000, lastDrop.load(),
                 lateCount.load(), dropCount.load() };
    }

    // Counters span transport resets. Clearing them must not suppress a live warning.
    void clearCounts() noexcept
    {
        lateCount.store (0);
        dropCount.store (0);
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
    std::atomic<bool> lastDrop { false };
    std::atomic<uint64_t> lateCount { 0 }, dropCount { 0 };
    uint64_t previousLate = 0, previousDropped = 0;
    std::atomic<int64_t> lastFailureMs { -1 };
};
}
