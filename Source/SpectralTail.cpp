#include "SpectralTail.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace dereverb
{
namespace
{
constexpr float capPower = 0.063095734f; // -12 dB power floor at full strength
float smoothing (double timeSeconds, double hopSeconds)
{
    return static_cast<float> (1.0 - std::exp (-hopSeconds / timeSeconds));
}
}

SpectralTail::SpectralTail (int count, double rate)
    : channels (static_cast<std::size_t> (count)),
      past (static_cast<std::size_t> (std::max (1L, std::lround (0.032 * rate / hop)))),
      activityFirst (static_cast<int> (std::ceil (95.0 * latency / rate))),
      activityLast (std::min (bins, 1 + static_cast<int> (4800.0 * latency / rate))),
      sampleRate (rate),
      tailRetention (retentionFor (defaultTailTimeMs)),
      backgroundRise (smoothing (0.9, hop / rate)), backgroundFall (smoothing (0.15, hop / rate)),
      activityRise (smoothing (0.015, hop / rate)), activityFall (smoothing (0.095, hop / rate)),
      gainRetention (static_cast<float> (std::pow (0.4, 48000.0 / rate))),
      amountStep (static_cast<float> (1.0 / (0.01 * rate)))
{
    for (std::size_t i = 0; i < window.size(); ++i)
        window[i] = 0.5f - 0.5f * std::cos (2.0f * std::numbers::pi_v<float>
                                           * static_cast<float> (i) / latency);
    reset();
}

void SpectralTail::reset() noexcept
{
    for (auto& ch : channels) ch.dry.fill (0.0f);
    framePosition = dryPosition = silentSamples = 0;
    currentAmount = 0.0f;
    sleeping = false;
    weights.fill (0.0f);
    weightHops = 0;
    clearFilter();
}

void SpectralTail::clearFilter() noexcept
{
    for (auto& ch : channels) ch.overlap.fill (0.0f);
    tail.fill (0.0f);
    background.fill (0.0f);
    gain.fill (1.0f);
    for (auto& frame : past) frame.fill (0.0f);
    pastPosition = 0;
    activity = 0.0f;
    firstFrame = true;
}

void SpectralTail::renderHop() noexcept
{
    power.fill (0.0f);
    constexpr auto inverseWindowSum = 2.0f / latency;
    const auto normalization = inverseWindowSum * inverseWindowSum / static_cast<float> (channels.size());
    // A blank window has known zero power. Continue decaying the estimate
    // and draining pending overlap even when both FFTs can be skipped.
    for (auto& ch : channels)
    {
        if (silentSamples >= latency) break;
        // The aligned dry delay already contains the entire trailing window.
        const auto start = static_cast<std::size_t> (dryPosition);
        const auto split = window.size() - start;
        for (std::size_t i = 0; i < split; ++i) scratch[i] = ch.dry[start + i] * window[i];
        for (std::size_t i = split; i < window.size(); ++i) scratch[i] = ch.dry[i - split] * window[i];
        fft.forward (scratch.data(), ch.spectrum.data());
        for (std::size_t k = 0; k < power.size(); ++k)
        {
            const auto [re, im] = ch.spectrum[k];
            power[k] += (re * re + im * im) * normalization;
        }
    }

    // One gain curve for both channels preserves their relative levels and phase.
    if (firstFrame) background = power;
    firstFrame = false;
    float activePower = 0.0f, backgroundPower = 0.0f;
    for (int i = activityFirst; i < activityLast; ++i)
    {
        const auto k = static_cast<std::size_t> (i);
        const auto p = power[k];
        activePower += p;
        backgroundPower += background[k];
        background[k] += (p > background[k] ? backgroundRise : backgroundFall) * (p - background[k]);
    }
    const auto ratio = 10.0f * std::log10 (std::max (activePower, 1e-20f)
                                          / std::max (backgroundPower, 1e-20f));
    const auto target = activePower < 1e-20f ? 0.0f
        : 1.0f / (1.0f + std::exp (-std::clamp (ratio - 2.1f, -60.0f, 60.0f)));
    activity += (target > activity ? activityRise : activityFall) * (target - activity);
    const auto subtraction = 0.80f - 0.62f * activity;

    auto& delayed = past[static_cast<std::size_t> (pastPosition)];
    for (std::size_t k = 0; k < power.size(); ++k)
    {
        tail[k] = tailRetention * tail[k] + (1.0f - tailRetention) * delayed[k];
        delayed[k] = power[k];
        instant[k] = std::sqrt (std::max (capPower, 1.0f - subtraction * tail[k]
                                        / std::max (power[k], 1e-20f)));
    }
    if (++pastPosition == static_cast<int> (past.size())) pastPosition = 0;
    for (std::size_t k = 0; k < gain.size(); ++k)
    {
        const auto smooth = 0.25f * (instant[k == 0 ? 0 : k - 1] + 2.0f * instant[k]
                                    + instant[std::min (k + 1, gain.size() - 1)]);
        gain[k] += (1.0f - gainRetention) * (smooth - gain[k]);
    }
    for (auto& ch : channels)
    {
        std::move (ch.overlap.begin() + hop, ch.overlap.end(), ch.overlap.begin());
        std::fill (ch.overlap.end() - hop, ch.overlap.end(), 0.0f);
        if (silentSamples >= latency) continue;
        for (std::size_t k = 0; k < gain.size(); ++k)
        {
            ch.spectrum[k].r *= gain[k];
            ch.spectrum[k].i *= gain[k];
        }
        fft.inverse (ch.spectrum.data(), scratch.data());
        for (std::size_t i = 0; i < window.size(); ++i)
            ch.overlap[i] += scratch[i] * window[i] / latency;
    }
}

float SpectralTail::retentionFor (int milliseconds) const noexcept
{
    return static_cast<float> (std::pow (10.0, -6.0 * hop / (sampleRate * (0.001 * milliseconds))));
}

void SpectralTail::process (float* const* audio, int samples, float amount, int tailTimeMs, int pauseSeconds, bool bypass) noexcept
{
    if (tailTimeMs != currentTailTimeMs)
    {
        currentTailTimeMs = tailTimeMs;
        tailRetention = retentionFor (tailTimeMs);
    }

    // A nonzero sample in either channel keeps the stereo estimator awake.
    // Always drain the full analysis and synthesis windows before sleeping.
    const int pauseAfter = std::max (2 * latency, static_cast<int> (pauseSeconds * sampleRate));
    for (int n = 0; n < samples; ++n)
    {
        // Live bypass fades the contribution, while the estimator and overlap stay current.
        const auto target = bypass ? 0.0f : amount;
        currentAmount += std::clamp (target - currentAmount, -amountStep, amountStep);
        const auto pos = static_cast<std::size_t> (framePosition);
        const auto dryIndex = static_cast<std::size_t> (dryPosition);
        bool silent = true;
        for (std::size_t c = 0; c < channels.size(); ++c)
        {
            auto& ch = channels[c];
            const auto raw = audio[c][n];
            const auto input = std::isfinite (raw) ? raw : 0.0f;
            silent = silent && input == 0.0f;
            const auto dry = ch.dry[dryIndex];
            ch.dry[dryIndex] = input;
            if (sleeping || currentAmount <= 0.0f)
                audio[c][n] = dry;
            else
            {
                const auto wet = weights[pos] > 1e-12f ? ch.overlap[pos] / weights[pos] : 0.0f;
                audio[c][n] = dry + currentAmount * (wet - dry);
            }
        }
        silentSamples = silent ? std::min (silentSamples + 1, pauseAfter) : 0;
        if (++dryPosition == latency) dryPosition = 0;
        if (++framePosition < hop) continue;
        framePosition = 0;

        // Normalization depends only on the hop grid. After the first
        // four hops it is constant, even while the filter is asleep.
        if (weightHops < latency / hop)
        {
            std::move (weights.begin() + hop, weights.end(), weights.begin());
            std::fill (weights.end() - hop, weights.end(), 0.0f);
            for (std::size_t i = 0; i < window.size(); ++i) weights[i] += window[i] * window[i];
            ++weightHops;
        }
        const bool quiet = pauseSeconds > 0 && silentSamples >= pauseAfter;
        if (quiet)
        {
            if (! sleeping) clearFilter();
            sleeping = true;
            continue;
        }
        if (sleeping) firstFrame = false;
        sleeping = false;
        renderHop();
    }
}
}
