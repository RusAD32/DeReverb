#pragma once

#include "RealFFT.h"
#include <array>
#include <vector>

namespace dereverb
{
// Trailing Hann window, hop-sized overlap-add, one hop of output scheduling.
class SpectralTail final
{
public:
    static constexpr int latency = 2048;
    static constexpr int hop = latency / 4;
    static constexpr float defaultStrengthPercent = 25.0f;
    static constexpr int defaultTailTimeMs = 450;

    SpectralTail (int channels, double sampleRate);
    void reset() noexcept;
    void process (float* const* audio, int samples, float amount, int tailTimeMs,
                  int pauseSeconds = 2, bool bypass = false) noexcept;
    bool isSleeping() const noexcept { return sleeping; }

private:
    static constexpr int bins = latency / 2 + 1;
    using Frame = std::array<float, latency>;
    using Powers = std::array<float, bins>;
    struct Channel
    {
        Frame overlap {}, dry {};
        std::array<RealFFT::Complex, bins> spectrum {};
    };
    void clearFilter() noexcept;
    void renderHop() noexcept;
    float retentionFor (int milliseconds) const noexcept;

    RealFFT fft { latency };
    std::vector<Channel> channels;
    Frame window {}, weights {}, scratch {};
    Powers tail {}, background {}, gain {}, instant {}, power {};
    std::vector<Powers> past;
    int framePosition = 0, dryPosition = 0, pastPosition = 0;
    int activityFirst = 0, activityLast = bins;
    double sampleRate;
    int currentTailTimeMs = defaultTailTimeMs;
    float tailRetention, backgroundRise, backgroundFall, activityRise, activityFall, gainRetention;
    float activity = 0.0f, currentAmount = 0.0f, amountStep;
    int silentSamples = 0, weightHops = 0;
    bool sleeping = false, firstFrame = true;
};
}
