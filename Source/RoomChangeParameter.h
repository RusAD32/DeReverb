#pragma once

#include <juce_audio_processors_headless/juce_audio_processors_headless.h>
#include <array>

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

    struct Point { int offset = 0, token = 0; };
    std::array<Point, 256> points {};
    int count = 0;

    void push (int offset, float normalized) noexcept
    {
        const auto token = juce::roundToInt (convertFrom0to1 (normalized));
        if (count > 0 && points[static_cast<size_t> (count - 1)].token == token) return;
        count = juce::jmin (count + 1, static_cast<int> (points.size()));
        points[static_cast<size_t> (count - 1)] = { offset, token };
    }
};
}
