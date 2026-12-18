#include "PluginProcessor.h"

namespace
{
#if DEREVERB_LOCAL_MODEL_SET
juce::StringArray modelLabels()
{
    juce::StringArray labels;
    for (const auto& model : dereverb::hostModels) labels.add (model.label);
    return labels;
}
#endif

juce::NormalisableRange<float> levelParameterRange()
{
    auto range = juce::NormalisableRange<float> (-60, 6,
        [] (float start, float end, float position) { return start + (end - start) * position; },
        [] (float start, float end, float value) { return (value - start) / (end - start); },
        [] (float start, float end, float value)
        {
            // Snap around zero rather than the negative range origin: avoid
            // turning unity into a tiny nonzero dB value during attachment.
            return juce::jlimit (start, end, std::round (value * 10.0f) / 10.0f);
        });
    range.interval = 0.1f;
    return range;
}
}

auto DeReverbProcessor::makeParameters() -> juce::AudioProcessorValueTreeState::ParameterLayout
{
    juce::AudioProcessorValueTreeState::ParameterLayout result;
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "strength", 1 }, "Strength", juce::NormalisableRange<float> (0, 100, 0.1f), 100.0f));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "output", 1 }, "Output", juce::NormalisableRange<float> (-24, 12, 0.1f), 0.0f));
    result.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "mode", 1 }, "Model",
#if DEREVERB_LOCAL_MODEL_SET
        modelLabels(), 0,
        juce::AudioParameterChoiceAttributes().withAutomatable (false)));
#elif DEREVERB_FASTENHANCER_PROTOTYPE
        juce::StringArray { "Model B - Quality", "Model A - Fast" }, 0));
#elif DEREVERB_UVR_PROTOTYPE
        juce::StringArray { "Model B", "Model A" }, 0));
#else
        juce::StringArray { "Model B", "Model A" }, 0));
#endif
    const auto levelAttributes = juce::AudioParameterFloatAttributes()
        .withStringFromValueFunction ([] (float value, int)
        {
            return value <= -60.0f ? juce::String ("-inf dB") : juce::String (value, 1) + " dB";
        })
        .withValueFromStringFunction ([] (const juce::String& text)
        {
            return text.containsIgnoreCase ("inf") || text.containsChar (0x221e)
                ? -60.0f : text.replaceCharacter (0x2212, '-').getFloatValue();
        });
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "cleanLevel", 1 }, "Clean level",
        levelParameterRange(), 0.0f, levelAttributes));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "reverbLevel", 1 }, "Reverb level",
        levelParameterRange(), 0.0f, levelAttributes));
#if DEREVERB_FASTENHANCER_PROTOTYPE
    result.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "silenceMode", 1 }, "Silence",
        juce::StringArray { "Continuous", "Pause after 1 s", "Pause after 2 s" }, 2));
#endif
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "cleanEnabled", 1 }, "Clean Enable", true));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "reverbEnabled", 1 }, "Reverb Enable", false));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "safeMode", 1 }, "Safe mode", false,
        juce::AudioParameterBoolAttributes().withAutomatable (false)));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "syncMode", 1 }, "Sync", true,
        juce::AudioParameterBoolAttributes().withAutomatable (false)));
    const auto routing = juce::AudioParameterBoolAttributes().withAutomatable (false);
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "neuralBypass", 1 }, "Neural Power Off", false, routing));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "spectralBypass", 1 }, "Spectral Power Off", true, routing));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "spectralAfter", 1 }, "Spectral After Neural", true, routing));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "spectralStrength", 1 }, "Spectral Strength",
        juce::NormalisableRange<float> (0, 100, 0.1f), dereverb::SpectralTail::defaultStrengthPercent));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "chainDelta", 1 }, "Global Delta", false));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "chainBypass", 1 }, "Global Bypass", false));
    for (const auto& band : { std::pair { "bandLow", "Low Strength" },
                              std::pair { "bandMid", "Mid Strength" },
                              std::pair { "bandHigh", "High Strength" } })
        result.add (std::make_unique<juce::AudioParameterFloat> (
            juce::ParameterID { band.first, 1 }, band.second,
            juce::NormalisableRange<float> (0, 100, 0.1f), 100.0f));
    auto lowRange = juce::NormalisableRange<float> (80, 1500, 1);
    auto highRange = juce::NormalisableRange<float> (1600, 12000, 1);
    lowRange.setSkewForCentre (350);
    highRange.setSkewForCentre (3000);
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "bandLowHz", 1 }, "Low/Mid Crossover", lowRange, 350));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "bandHighHz", 1 }, "Mid/High Crossover", highRange, 3000));
    auto tailTimeRange = juce::NormalisableRange<float> (100.0f, 1500.0f, 1.0f);
    tailTimeRange.setSkewForCentre (dereverb::SpectralTail::defaultTailTimeMs);
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "spectralTailTime", 1 }, "Spectral Tail Time",
        tailTimeRange, dereverb::SpectralTail::defaultTailTimeMs));
#if DEREVERB_LOCAL_MODEL_SET
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "autoLearn", 1 }, "Auto Learn", true));
    result.add (std::make_unique<dereverb::RoomChangeParameter>());
    const auto addFilter = [&result] (const char* id, const char* name, dereverb::RoomQuality initial)
    {
        result.add (std::make_unique<juce::AudioParameterChoice> (
            juce::ParameterID { id, 1 }, name, juce::StringArray { "Standard", "Light", "Full" },
            int (initial), juce::AudioParameterChoiceAttributes().withAutomatable (false)));
    };
    addFilter ("roomQuality", "Room filter", dereverb::RoomQuality::full);
#endif
    // Append live audition parameters so existing power IDs and indices stay stable.
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "neuralLiveBypass", 1 }, "Neural Bypass", false));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "spectralLiveBypass", 1 }, "Spectral Bypass", false));
#if DEREVERB_LOCAL_MODEL_SET
    // Keep every existing host parameter index stable.
    addFilter ("fastRoomQuality", "Fast room filter", dereverb::RoomQuality::light);
#endif
    return result;
}
