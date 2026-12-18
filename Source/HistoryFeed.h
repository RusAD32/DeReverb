#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

namespace dereverb
{
// Single audio writer, single editor reader. Only 10 ms peak envelopes cross
// threads. Each peak is the maximum over the input channels.
class HistoryFeed final
{
public:
    static constexpr int columns = 400;
    struct Column
    {
        float original = 0, processed = 0;
        bool discontinuity = false;
        unsigned session = 0;
    };

    // Odd generations capture audio. An in-flight block from an older
    // editor cannot leak into a newly opened display.
    void setEnabled (bool active) noexcept
    {
        const auto old = requested.load (std::memory_order_relaxed);
        if (active == bool (old & 1u)) return;
        requested.store (old + 1, std::memory_order_release);
        if (! active) read.store (published.load (std::memory_order_acquire), std::memory_order_release);
    }

    bool beginBlock (double rate, bool reset) noexcept
    {
        const auto next = requested.load (std::memory_order_acquire);
        if (! (next & 1u)) return false;
        if (reset || next != current.session || rate != sampleRate)
        {
            sampleRate = rate;
            phase = 0;
            current = { 0, 0, true, next };
        }
        return true;
    }

    void write (float dry, float wet) noexcept
    {
        current.original = std::max (current.original, std::abs (dry));
        current.processed = std::max (current.processed, std::abs (wet));
    }

    void finishSample() noexcept
    {
        phase += 100;
        if (phase < sampleRate) return;
        phase -= sampleRate;
        const auto pos = published.load (std::memory_order_relaxed);
        const auto next = (pos + 1u) % capacity;
        const auto full = next == read.load (std::memory_order_acquire);
        if (! full)
        {
            queue[pos] = current;
            published.store (next, std::memory_order_release);
        }
        // Never block a render. Mark the next column after a gap.
        current = { 0, 0, full, current.session };
    }

    template<typename Consumer>
    void drain (Consumer consume)
    {
        auto pos = read.load (std::memory_order_relaxed);
        const auto end = published.load (std::memory_order_acquire);
        const auto session = requested.load (std::memory_order_relaxed);
        while (pos != end)
        {
            if (queue[pos].session == session) consume (queue[pos]);
            pos = (pos + 1u) % capacity;
        }
        read.store (pos, std::memory_order_release);
    }

private:
    static constexpr unsigned capacity = 512;
    std::array<Column, capacity> queue {};
    std::atomic<unsigned> requested { 0 }, published { 0 }, read { 0 };
    Column current;
    double phase = 0, sampleRate = 0;
};
}
