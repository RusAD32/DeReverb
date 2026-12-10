#pragma once
#include "PluginProcessor.h"

class DeReverbEditor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit DeReverbEditor (DeReverbProcessor&);
    ~DeReverbEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;
    void parentHierarchyChanged() override;

private:
    struct LookAndFeel;
    struct LevelMeter;
    void timerCallback() override;
    void configureDial (juce::Slider&, juce::Label&, const juce::String&);
    void updateAsyncMode (float syncValue);
    void updateStemAppearance();
    void updateProcessingWarning();
    DeReverbProcessor& owner;
    std::unique_ptr<LookAndFeel> theme;
    std::unique_ptr<juce::Drawable> logo;
    juce::TooltipWindow tooltips { this };
    juce::Slider clean, reverb;
    juce::Label cleanLabel, reverbLabel;
    juce::ToggleButton cleanEnable { "Enable" }, reverbEnable { "Enable" };
    juce::ComboBox model;
    juce::TextButton debugEnable { "Debug log" }, showDebugLog { "Show log" };
    juce::TextButton advancedSettings { "Advanced settings" };
    juce::TextButton asyncMode { "Async mode" }, safeMode { "Safe mode" };
    juce::TextButton gpuEnable { "GPU acceleration" };
    juce::Label warningLamp, warningText;
    std::unique_ptr<LevelMeter> inputMeter, cleanMeter, reverbMeter;
    double lastMeterUpdate = 0;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> cleanAttachment, reverbAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> cleanEnableAttachment, reverbEnableAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> safeModeAttachment;
    std::unique_ptr<juce::ParameterAttachment> syncModeAttachment;
    std::unique_ptr<juce::ParameterAttachment> modelAttachment;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DeReverbEditor)
};
