#pragma once

#include "SpectralTail.h"
#include "SignalMeters.h"
#include "BandStrength.h"
#include "SpectrumFeed.h"
#include "HistoryFeed.h"
#include <atomic>
#include <memory>

namespace dereverb
{
// The host dry path always has the combined latency of the prepared stages.
class AdvancedChain final
{
public:
    AdvancedChain (int channelCount, double rate, int blockSize, int latency, bool post, bool spectral)
        : blockCapacity (std::max (1, blockSize)), delaySamples (latency), channels (channelCount),
          afterNeural (post), sampleRate (rate), step (static_cast<float> (1.0 / (0.008 * rate))),
          bands (rate), tail (spectral ? std::make_unique<SpectralTail> (channelCount, rate) : nullptr)
    {
        for (int c = 0; c < channels; ++c)
        {
            dryRing[static_cast<std::size_t> (c)].resize (static_cast<std::size_t> (delaySamples));
            dryBlock[static_cast<std::size_t> (c)].resize (static_cast<std::size_t> (blockCapacity));
        }
    }

    void requestReset() noexcept { resetPending.store (true, std::memory_order_release); }

    struct Controls
    {
        float spectralAmount;
        int tailTimeMs, pauseSeconds;
        bool spectralBypass, delta, bypass, hostBypass;
        BandSettings bands;
    };

    template<typename Neural>
    void process (float* const* audio, int count, const Controls& controls,
                  SignalPeaks* peaks, SpectrumFeed& spectrum, HistoryFeed& history, Neural&& runNeural) noexcept
    {
        const auto targetFade = controls.bypass ? 0.0f : 1.0f;
        const auto targetDelta = ! controls.bypass && controls.delta ? 1.0f : 0.0f;
        const auto reset = resetPending.exchange (false, std::memory_order_acq_rel);
        if (reset)
        {
            for (auto& ring : dryRing) std::fill (ring.begin(), ring.end(), 0.0f);
            if (tail) tail->reset();
            position = 0;
            bypassFade = targetFade;
            currentDelta = targetDelta;
        }
        bands.set (controls.bands, reset);
        const auto captureHistory = history.beginBlock (sampleRate, reset);
        auto captureSpectrum = spectrum.beginBlock (sampleRate, channels, reset);
        const bool hostBypass = controls.hostBypass;
        for (int offset = 0; offset < count;)
        {
            const auto samples = std::min (count - offset, blockCapacity);
            float* block[2] { audio[0] + offset, channels == 2 ? audio[1] + offset : nullptr };
            for (int i = 0; i < samples; ++i)
            {
                for (int c = 0; c < channels; ++c)
                {
                    const auto channel = static_cast<std::size_t> (c);
                    const auto raw = block[channel][i];
                    const auto input = std::isfinite (raw) ? raw : 0.0f;
                    if (peaks) peaks->input = std::max (peaks->input, std::abs (input));
                    if (delaySamples > 0)
                    {
                        const auto index = static_cast<std::size_t> (position);
                        dryBlock[channel][static_cast<std::size_t> (i)] = dryRing[channel][index];
                        dryRing[channel][index] = input;
                    }
                    else
                        dryBlock[channel][static_cast<std::size_t> (i)] = input;
                }
                if (delaySamples > 0 && ++position == delaySamples) position = 0;
            }
            const auto runSpectral = [&]
            {
                tail->process (block, samples, controls.spectralAmount, controls.tailTimeMs,
                               controls.pauseSeconds, controls.spectralBypass);
            };
            if (tail && ! afterNeural) runSpectral();
            runNeural (block, samples);
            if (tail && afterNeural) runSpectral();
            const auto shapeBands = ! bands.unity();
            if (! captureHistory && ! captureSpectrum && ! shapeBands && ! hostBypass && bypassFade >= 1.0f && targetFade >= 1.0f
                             && currentDelta <= 0.0f && targetDelta <= 0.0f)
            {
                offset += samples;
                continue;
            }

            for (int i = 0; i < samples; ++i)
            {
                bypassFade += std::clamp (targetFade - bypassFade, -step, step);
                currentDelta += std::clamp (targetDelta - currentDelta, -step, step);
                if (shapeBands) bands.advance();
                for (int c = 0; c < channels; ++c)
                {
                    const auto channel = static_cast<std::size_t> (c);
                    const auto dry = dryBlock[channel][static_cast<std::size_t> (i)];
                    const auto wet = block[channel][i];
                    const auto correction = wet - dry;
                    const auto adjusted = shapeBands ? bands.shape (channel, correction) : correction;
                    const auto normal = ! shapeBands && bypassFade >= 1.0f ? wet : dry + bypassFade * adjusted;
                    if (captureHistory) history.write (dry, hostBypass ? dry : normal);
                    if (captureSpectrum) spectrum.write (c, dry, hostBypass ? dry : normal);
                    block[channel][i] = hostBypass ? dry
                        : (1.0f - currentDelta) * normal + currentDelta * (dry - normal);
                }
                if (captureHistory) history.finishSample();
                if (captureSpectrum) captureSpectrum = spectrum.finishSample();
            }
            offset += samples;
        }
    }

private:
    int blockCapacity, delaySamples, channels;
    bool afterNeural;
    double sampleRate;
    float step;
    BandStrength bands;
    std::array<std::vector<float>, 2> dryRing, dryBlock;
    std::unique_ptr<SpectralTail> tail;
    std::atomic<bool> resetPending { true };
    int position = 0;
    float bypassFade = 1.0f, currentDelta = 0.0f;
};
}
