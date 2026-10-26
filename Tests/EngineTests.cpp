#include "StreamingEngine.h"
#include "SelectableBackend.h"
#include <algorithm>
#include <chrono>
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

class WarmupGain final : public dereverb::EnhancementBackend
{
public:
    explicit WarmupGain (float value) : gain (value) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { hops = 0; }
    void processHop (const float*, float* output) override
    {
        std::fill_n (output, 480, ++hops > 5 ? gain : 0.0f);
    }
private:
    const dereverb::BackendInfo description { "warmup test", 48000, 480, 2400, 3360 };
    float gain;
    int hops = 0;
};

class CopyableRecurrent final : public dereverb::EnhancementBackend
{
public:
    CopyableRecurrent (bool canCopy, std::shared_ptr<int> count) : copyEnabled (canCopy), calls (std::move (count)) {}
    const dereverb::BackendInfo& info() const noexcept override { return description; }
    void reset() override { memory = 0; }
    bool copyStateFrom (const dereverb::EnhancementBackend& source) override
    {
        const auto* other = dynamic_cast<const CopyableRecurrent*> (&source);
        if (! copyEnabled || ! other) return false;
        memory = other->memory;
        return true;
    }
    void processHop (const float* input, float* output) override
    {
        ++*calls;
        for (int i = 0; i < 480; ++i)
        {
            memory = 0.9999f * memory + 0.0001f * input[i];
            output[i] = memory;
        }
    }
private:
    const dereverb::BackendInfo description { "copyable recurrent", 48000, 480, 0, 3360 };
    bool copyEnabled;
    std::shared_ptr<int> calls;
    float memory = 0;
};

void testDualMono()
{
    constexpr int hops = 120, hop = 480;
    for (const bool diverge : { false, true })
    {
        auto fastCalls = std::make_shared<int> (0), referenceCalls = std::make_shared<int> (0);
        dereverb::StreamingEngine fast ([&] { return std::make_unique<CopyableRecurrent> (true, fastCalls); }, 2, false);
        dereverb::StreamingEngine reference ([&] { return std::make_unique<CopyableRecurrent> (false, referenceCalls); }, 2, false);
        const auto run = [&] (dereverb::StreamingEngine& engine)
        {
            std::vector<float> left (hops * hop), right (left.size());
            for (int i = 0; i < hops * hop; ++i)
            {
                left[static_cast<std::size_t> (i)] = static_cast<float> (0.2 * std::sin (0.017 * i));
                right[static_cast<std::size_t> (i)] = left[static_cast<std::size_t> (i)]
                    + (diverge && i >= 47 * hop + 13 && i < 80 * hop ? 0.1f : 0.0f);
            }
            for (int pos = 0; pos < hops * hop; pos += 257)
            {
                const auto n = std::min (257, hops * hop - pos);
                float* pointers[] { left.data() + pos, right.data() + pos };
                engine.process (pointers, n, 1, 1, true);
            }
            return std::pair { left, right };
        };
        require (run (fast) == run (reference), "Dual-mono fork changed recurrent audio history");
        require (*referenceCalls == 2 * hops, "Reference did not process both channels");
        require (*fastCalls == (diverge ? hops + (hops - 47) : hops),
                 "Dual-mono did not skip the duplicate network or relinked after divergence");
        fast.requestReset(); reference.requestReset();
        require (run (fast) == run (reference), "Dual-mono reset leaked an old channel state");
    }
}

void testModeSwitching()
{
    int mode = 0;
    auto backend = dereverb::makeSelectableBackend (
        std::make_unique<WarmupGain> (0.25f), std::make_unique<WarmupGain> (0.75f), [&] { return mode; });
    std::vector<float> input (480), output (480);
    for (int i = 0; i < 40; ++i) backend->processHop (input.data(), output.data());
    require (output.back() == 0.25f, "Economy not selected by default");
    for (const int next : { 1, 0, 1 })
    {
        const auto before = output.back();
        mode = next;
        auto previous = before;
        for (int hop = 0; hop < 40; ++hop)
        {
            backend->processHop (input.data(), output.data());
            for (const auto value : output)
            {
                require (value >= 0.25f && value <= 0.75f, "Mode switch inserted startup silence");
                require (std::abs (value - previous) < 0.001f, "Mode switch was discontinuous");
                previous = value;
            }
        }
        require (output.back() == (mode == 0 ? 0.25f : 0.75f), "Mode switch did not finish");
    }
    // Reset selects the requested model immediately at a new stream boundary.
    mode = 0;
    backend->reset();
    for (int i = 0; i < 6; ++i) backend->processHop (input.data(), output.data());
    require (output.back() == 0.25f, "Reset ignored mode selection");
}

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
        testModeSwitching();
        testDualMono();
        // A complete large callback must fit in the asynchronous allowance,
        // including the >64-hop queues exercised by this small-hop backend.
        {
            constexpr int block = 4096, count = block * 8;
            dereverb::StreamingEngine engine ([] { return std::make_unique<DelayedIdentity>(); }, 1, true, block);
            require (engine.latencySamples() >= block + 240, "Large callback not covered by PDC");
            std::vector<float> audio (count);
            for (int i = 0; i < count; ++i) audio[static_cast<std::size_t> (i)] = static_cast<float> (std::sin (.017 * i));
            const auto begin = std::chrono::steady_clock::now();
            for (int pos = 0; pos < count; pos += block)
            {
                float* pointer = audio.data() + pos;
                engine.process (&pointer, block, 1, 1, false);
                std::this_thread::sleep_until (begin + std::chrono::microseconds ((pos + block) * 1000000LL / 48000));
            }
            require (engine.missedDeadlines() == 0 && engine.droppedInputs() == 0, "Large realtime callback lost work");
            for (int i = 0; i < count; ++i)
            {
                const auto expected = i < engine.latencySamples() ? 0.f : static_cast<float> (std::sin (.017 * (i - engine.latencySamples())));
                require (audio[static_cast<std::size_t> (i)] == expected, "Realtime large-block output was shifted");
            }
        }
        // Destruction must wake a parked worker, including an epoch reset with
        // no complete input hop. No periodic poll is available to rescue it.
        for (int i = 0; i < 20; ++i)
        {
            dereverb::StreamingEngine parked ([] { return std::make_unique<DelayedIdentity>(); }, 1, true);
            parked.requestReset();
            std::this_thread::sleep_for (std::chrono::microseconds (100));
        }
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
