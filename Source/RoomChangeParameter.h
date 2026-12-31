#pragma once

#include <juce_audio_processors_headless/juce_audio_processors_headless.h>
#include <array>
#include <span>
#include <utility>

namespace dereverb
{
// VST3 supplies offset/value pairs. JUCE forwards the final value to the
// parameter as usual. Preserve the intervening edges for the processing thread
// without allocating or doing message-thread work from the VST3 wrapper.
class RoomChangeParameter final : public juce::AudioParameterInt
{
public:
    static constexpr int last = 255;
    RoomChangeParameter() : AudioParameterInt ({ "roomChange", 1 }, "Room Change", 0, last, 0) {}
    bool isDiscrete() const override { return true; }

    struct RoomChangePoint { int offset = 0, token = 0; };
    void clearPoints() noexcept { count = 0; }

    void push (int offset, float normalized) noexcept
    {
        const auto token = juce::roundToInt (convertFrom0to1 (normalized));
        if (count > 0 && points[count - 1].token == token) return;
        if (count < points.size()) ++count;
        points[count - 1] = { offset, token };
    }

    // Consume on the audio thread, before the next wrapper callback. Hosts
    // without sample offsets supply a single value at the start of the block.
    std::span<const RoomChangePoint> takePoints() noexcept
    {
        if (count == 0)
        {
            points[0] = { 0, get() };
            return { points.data(), 1 };
        }
        return { points.data(), std::exchange (count, 0) };
    }

private:
    std::array<RoomChangePoint, 256> points {};
    std::size_t count = 0;
};
}
