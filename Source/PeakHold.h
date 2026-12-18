#pragma once

#include <cmath>
#include <deque>

// Editor thread only. Keep smaller, more recent peaks so they are still
// visible for their full three seconds when a louder peak expires.
class PeakHold
{
public:
    void update (float gain, double nowMs)
    {
        while (! peaks.empty() && nowMs - peaks.front().timeMs >= 3000.0)
            peaks.pop_front();

        if (gain < 0.001f || ! std::isfinite (gain)) return;
        while (! peaks.empty() && peaks.back().gain <= gain)
            peaks.pop_back();
        peaks.push_back ({ gain, nowMs });
    }

    float value() const noexcept { return peaks.empty() ? 0.0f : peaks.front().gain; }
    void clear() { peaks.clear(); }

private:
    struct Peak { float gain; double timeMs; };
    std::deque<Peak> peaks;
};
