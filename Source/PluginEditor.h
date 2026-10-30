#pragma once
#include "PluginProcessor.h"

class DeReverbEditor final : public juce::AudioProcessorEditor
{
public:
    explicit DeReverbEditor (DeReverbProcessor&);
    ~DeReverbEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;

private:
    struct LookAndFeel;
    void configureDial (juce::Slider&, juce::Label&, const juce::String&);
    void updateStemAppearance();
    std::unique_ptr<LookAndFeel> theme;
    std::unique_ptr<juce::Drawable> logo;
    juce::TooltipWindow tooltips { this };
    juce::Slider clean, reverb;
    juce::Label cleanLabel, reverbLabel, modelLabel;
    juce::ToggleButton cleanEnable { "Enable" }, reverbEnable { "Enable" };
    juce::ComboBox model;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> cleanAttachment, reverbAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> cleanEnableAttachment, reverbEnableAttachment;
    std::unique_ptr<juce::ParameterAttachment> modelAttachment;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DeReverbEditor)
};
