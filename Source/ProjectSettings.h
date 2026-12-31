#pragma once

#include <JuceHeader.h>
#include "CpuRuntime.h"
#include <optional>

namespace dereverb
{
// Only the processing panel is shared. Sound, room profiles, logging and
// defaults for new instances never enter this message.
class ProjectSettings final : public juce::VST3ClientExtensions
{
public:
    struct Values
    {
        CpuRuntime runtime;
        int threads, scale;
        bool shareOpenVino, shareOnnx, gpu;
        bool operator== (const Values&) const = default;
    };

    ProjectSettings();
    void setIHostApplication (Steinberg::FUnknown*) override;
    bool available() const;
    int send (Values);
    std::optional<Values> take();

private:
    struct Endpoint;
    const std::shared_ptr<Endpoint> endpoint;
};
}
