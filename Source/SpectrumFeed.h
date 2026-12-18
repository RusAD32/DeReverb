#pragma once

#include <array>
#include <atomic>

namespace dereverb
{
// One bounded audio-to-editor slot. The audio thread only copies samples;
// the editor takes a complete frame and performs the FFT off the audio thread.
class SpectrumFeed final
{
public:
    static constexpr int fftSize = 4096;
    struct Frame
    {
        std::array<std::array<float, fftSize>, 4> lanes {};
        double sampleRate = 48000;
        int channels = 0;
    };

    void setEnabled (bool active) noexcept { enabled.store (active, std::memory_order_relaxed); }

    bool beginBlock (double rate, int channelCount, bool reset) noexcept
    {
        if (reset || frame.sampleRate != rate || frame.channels != channelCount) offset = 0;
        if (! enabled.load (std::memory_order_relaxed))
        {
            offset = 0;
            return false;
        }
        if (ready.load (std::memory_order_acquire)) return false;
        frame.sampleRate = rate;
        frame.channels = channelCount;
        return true;
    }

    void write (int channel, float input, float output) noexcept
    {
        const auto lane = static_cast<std::size_t> (channel * 2);
        frame.lanes[lane][offset] = input;
        frame.lanes[lane + 1][offset] = output;
    }

    bool finishSample() noexcept
    {
        if (++offset < fftSize) return true;
        offset = 0;
        ready.store (true, std::memory_order_release);
        return false;
    }

    bool take (Frame& destination) noexcept
    {
        if (! ready.load (std::memory_order_acquire)) return false;
        destination = frame;
        ready.store (false, std::memory_order_release);
        return true;
    }

private:
    Frame frame;
    std::atomic<bool> enabled { false }, ready { false };
    std::size_t offset = 0;
};
}
