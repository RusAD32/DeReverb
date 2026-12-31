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

    // A close/reopen may happen while a block is being written. Tag the
    // frame so neither a partial frame nor a pending one can reappear.
    void setEnabled (bool active) noexcept
    {
        const auto old = requested.load (std::memory_order_relaxed);
        if (active == bool (old & 1u)) return;
        requested.store (old + 1, std::memory_order_release);
        if (! active) ready.store (false, std::memory_order_release);
    }

    bool beginBlock (double rate, int channelCount, bool reset) noexcept
    {
        const auto session = requested.load (std::memory_order_acquire);
        if (! (session & 1u)) return false;
        if (ready.load (std::memory_order_acquire)) return false;
        if (reset || session != writing || frame.sampleRate != rate || frame.channels != channelCount) offset = 0;
        writing = session;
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
        const bool current = writing == requested.load (std::memory_order_relaxed);
        if (current) destination = frame;
        ready.store (false, std::memory_order_release);
        return current;
    }

private:
    Frame frame;
    std::atomic<unsigned> requested { 0 };
    unsigned writing = 0;
    std::atomic<bool> ready { false };
    std::size_t offset = 0;
};
}
