#include "StreamingEngine.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
void require (bool ok, const char* message) { if (! ok) throw std::runtime_error (message); }

class DelayedIdentity final : public dereverb::EnhancementBackend
{
public:
    explicit DelayedIdentity (bool fail = false) : shouldFail (fail) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { std::fill (delay.begin(), delay.end(), 0); position = 0; }
    void processHop (const float* input, float* output) override
    {
        if (shouldFail) throw std::runtime_error ("Deliberate test failure");
        for (int i = 0; i < 48; ++i)
        {
            output[i] = delay[static_cast<std::size_t> (position)];
            delay[static_cast<std::size_t> (position)] = input[i];
            position = (position + 1) % 240;
        }
    }
private:
    const dereverb::BackendInfo description { "test", 48000, 48, 240, 336 };
    std::vector<float> delay = std::vector<float> (240);
    int position = 0;
    bool shouldFail;
};

std::vector<std::vector<float>> render (dereverb::StreamingEngine& engine, bool offline,
                                       int channels, int count, bool nonFinite = false)
{
    std::vector<std::vector<float>> data (static_cast<std::size_t> (channels), std::vector<float> (static_cast<std::size_t> (count)));
    for (int ch = 0; ch < channels; ++ch)
        for (int i = 0; i < count; ++i)
            data[static_cast<std::size_t> (ch)][static_cast<std::size_t> (i)] = static_cast<float> (std::sin (0.017 * i + ch));
    if (nonFinite) data[0][100] = std::numeric_limits<float>::quiet_NaN();
    const int blocks[] { 1, 17, 64, 511, 1024, 7, 128 };
    int position = 0, index = 0;
    while (position < count)
    {
        const auto n = std::min (blocks[index++ % 7], count - position);
        float* pointers[2] { data[0].data() + position, channels == 2 ? data[1].data() + position : nullptr };
        engine.process (pointers, 0, 1, 1, offline);
        engine.process (pointers, n, 1, 1, offline);
        position += n;
    }
    return data;
}
}

int main()
{
    try
    {
        for (const int channels : { 1, 2 })
        {
            dereverb::StreamingEngine engine ([] { return std::make_unique<DelayedIdentity>(); }, channels, false);
            const auto output = render (engine, true, channels, 12000);
            require (engine.latencySamples() == 576, "Latency metadata mismatch");
            require (engine.missedDeadlines() == 0 && engine.droppedInputs() == 0, "Offline scheduler lost data");
            for (int ch = 0; ch < channels; ++ch)
                for (int n = 0; n < 12000; ++n)
                {
                    const auto expected = n < 576 ? 0.0f : static_cast<float> (std::sin (0.017 * (n - 576) + ch));
                    require (std::abs (output[static_cast<std::size_t> (ch)][static_cast<std::size_t> (n)] - expected) < 1e-6f,
                             "Wet/dry signal alignment or block-size independence failed");
                }
            engine.requestReset();
            const auto resetOutput = render (engine, true, channels, 4000);
            dereverb::StreamingEngine fresh ([] { return std::make_unique<DelayedIdentity>(); }, channels, false);
            require (resetOutput == render (fresh, true, channels, 4000), "Reset leaked old audio or recurrent state");
        }
        for (bool fail : { false, true })
        {
            dereverb::StreamingEngine engine ([fail] { return std::make_unique<DelayedIdentity> (fail); }, 1, false);
            const auto data = render (engine, fail, 1, 12000, true);
            for (int n = 0; n < 12000; ++n)
            {
                const auto expected = n < 576 || n == 676 ? 0.0f : static_cast<float> (std::sin (0.017 * (n - 576)));
                require (std::abs (data[0][static_cast<std::size_t> (n)] - expected) < 1e-6f,
                         "Starvation/failure fallback changed time alignment or produced NaN");
            }
            require (fail ? engine.hasFailed() : engine.droppedInputs() > 0, "Failure/overflow was not recorded");
        }
        std::cout << "PASS: mono/stereo, arbitrary and empty blocks, exact delay, reset epochs, starvation, overflow, inference failure, NaN input\n";
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
