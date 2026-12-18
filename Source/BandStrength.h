#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace dereverb
{
struct BandSettings
{
    std::array<float, 3> amount { 1.0f, 1.0f, 1.0f };
    float lowHz = 350.0f, highHz = 3000.0f;
};

// Split only the correction. The bands are low-pass at the first crossover,
// the difference of the two low passes, and the complement of the second.
class BandStrength final
{
public:
    explicit BandStrength (double sampleRate)
        : rate (static_cast<float> (sampleRate)), step (1.0f / (0.008f * rate)) {}

    void set (BandSettings settings, bool reset) noexcept
    {
        target = settings.amount;
        if (settings.lowHz != lowHz || settings.highHz != highHz)
        {
            lowHz = settings.lowHz;
            highHz = settings.highHz;
            targetCoeff = { coefficient (lowHz), coefficient (highHz) };
        }
        if (reset || unity())
        {
            state = {};
            coeff = targetCoeff;
        }
        if (reset) current = target;
    }

    bool unity() const noexcept
    {
        return current[0] >= 1.0f && current[1] >= 1.0f && current[2] >= 1.0f
            && target[0] >= 1.0f && target[1] >= 1.0f && target[2] >= 1.0f;
    }

    void advance() noexcept
    {
        for (std::size_t i = 0; i < current.size(); ++i)
            current[i] += std::clamp (target[i] - current[i], -step, step);
        for (std::size_t i = 0; i < coeff.size(); ++i)
            coeff[i] += step * (targetCoeff[i] - coeff[i]);
    }

    float shape (std::size_t channel, float correction) noexcept
    {
        if (current[0] >= 1.0f && current[1] >= 1.0f && current[2] >= 1.0f)
            return correction;
        const auto low = lowPass (correction, state[channel][0], coeff[0]);
        const auto belowHigh = lowPass (correction, state[channel][1], coeff[1]);
        // This form also keeps the exact broadband scale for equal gains.
        return current[2] * correction + (current[1] - current[2]) * belowHigh
                                       + (current[0] - current[1]) * low;
    }

private:
    static float lowPass (float x, float& memory, float g) noexcept
    {
        const auto v = (x - memory) * g;
        const auto y = v + memory;
        memory = y + v;
        return y;
    }

    float coefficient (float hz) const noexcept
    {
        const auto g = std::tan (std::numbers::pi_v<float> * std::clamp (hz, 20.0f, rate * 0.45f) / rate);
        return g / (1.0f + g);
    }

    float rate, step;
    float lowHz = 0.0f, highHz = 0.0f;
    std::array<float, 2> coeff {}, targetCoeff {};
    std::array<float, 3> current { 1, 1, 1 }, target { 1, 1, 1 };
    std::array<std::array<float, 2>, 2> state {};
};
}
