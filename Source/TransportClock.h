#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace dereverb
{
// A DAW may advance project time faster or slower than the audio it asks us
// to process. Confirm a new rate with two intervals so one seek cannot set it.
class TransportClock
{
public:
    void clearPosition() noexcept
    {
        previous.reset();
        rate = {};
        candidate.reset();
    }

    // Only call for a non-empty callback with a valid host position report.
    // A missing sample time is valid, e.g. a host reporting only play/stop.
    bool needsReset (bool playing, std::optional<int64_t> position, int blockSize,
                     bool drainedSilence) noexcept
    {
        if (blockSize <= 0) return false;
        const bool starting = playing && ! running;
        running = playing;
        if (! playing || ! position)
        {
            clearPosition();
            return starting;
        }

        bool jumped = false;
        if (previous)
        {
            const double advance = double (*position) - double (*previous);
            // After a complete silent tail a host may have omitted callbacks.
            // A backward seek still resets, as does an explicit host reset.
            jumped = ! followsRate (advance) && ! (drainedSilence && advance > previousBlock);
        }
        previous = *position;
        previousBlock = blockSize;
        return starting || jumped;
    }

    int64_t nextSampleForLog() const noexcept
    {
        if (! previous || *previous > std::numeric_limits<int64_t>::max() - previousBlock) return -1;
        return *previous + previousBlock;
    }

private:
    struct Rate
    {
        double ratio = 1.0;
        int measuredBlock = 0;
        bool matches (double advance, int block) const noexcept
        {
            // Integer sample positions round both the observation and the rate estimate.
            const auto tolerance = 1.0 + (measuredBlock > 0 ? double (block) / measuredBlock : 0.0);
            return advance > 0 && std::abs (advance - ratio * block) <= tolerance;
        }
    };

    bool followsRate (double advance) noexcept
    {
        const Rate observed { advance / previousBlock, previousBlock };
        const bool plausible = observed.ratio >= 0.125 && observed.ratio <= 8.0;
        if (rate.matches (advance, previousBlock))
        {
            if (rate.measuredBlock > 0 && previousBlock > rate.measuredBlock) rate = observed;
        }
        else if (plausible && candidate && candidate->matches (advance, previousBlock))
        {
            rate = previousBlock >= candidate->measuredBlock ? observed : *candidate;
        }
        else
        {
            candidate.reset();
            if (plausible) candidate = observed;
            return false;
        }
        candidate.reset();
        return true;
    }

    std::optional<int64_t> previous;
    int previousBlock = 0;
    bool running = false;
    Rate rate;
    std::optional<Rate> candidate;
};
}
