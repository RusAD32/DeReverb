#pragma once

#include <JuceHeader.h>
#include "HostRateEngine.h"
#include <optional>

class DeReverbProcessor final : public juce::AudioProcessor
{
public:
    DeReverbProcessor();
    ~DeReverbProcessor() override;
    void prepareToPlay (double, int) override;
    void releaseResources() override;
    void reset() override;
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    void processBlockBypassed (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return reportedTailSeconds.load(); }
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;
    juce::String statusText() const;
    bool isReady() const;
    juce::AudioProcessorValueTreeState parameters;
    dereverb::SignalMeters levelMeters;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout makeParameters();
    void process (juce::AudioBuffer<float>&, bool bypassed);
    mutable std::mutex lifecycleMutex;
    std::unique_ptr<dereverb::HostRateEngine> engine;
    juce::String preparationError;
    std::atomic<bool> ready { false };
    std::atomic<double> reportedTailSeconds { 0.0 };
    std::atomic<float>* strength = nullptr;
    std::atomic<float>* output = nullptr;
    std::atomic<float>* mode = nullptr;
    std::atomic<float>* silenceMode = nullptr;
    std::atomic<float>* cleanLevel = nullptr;
    std::atomic<float>* reverbLevel = nullptr;
    std::atomic<float>* cleanEnabled = nullptr;
    std::atomic<float>* reverbEnabled = nullptr;
    double preparedSampleRate = 0;
    int preparedBlockSize = 0;
    std::optional<juce::int64> expectedHostSample;
    bool wasTransportRunning = false;
    juce::int64 silentInputSamples = 0;
    int silenceDrainSamples = 0;
    bool hostSilenceDrained = false;
    std::atomic<bool> silenceSuspended { false };
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DeReverbProcessor)
};
