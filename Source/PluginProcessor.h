#pragma once

#include <JuceHeader.h>
#include "HostRateEngine.h"
#include "RealtimeDebugLog.h"
#include "ProcessingWarning.h"
#include "GpuInference.h"
#include <chrono>
#include <optional>

class DeReverbProcessor final : public juce::AudioProcessor, private juce::Timer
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
    bool setDebugLogging (bool enabled); // Message thread only.
    bool isDebugLogging() const noexcept { return debugLog.isEnabled(); }
    juce::File getDebugLogFile() const { return debugLogFile; }
    dereverb::ProcessingWarning<>::State processingWarningState() const noexcept { return processingWarning.state(); }
    void applyProcessingOptions(); // Message thread only; suspend while changing latency.
    bool hasGpuAcceleration() const noexcept { return gpu->provider!=dereverb::GpuProvider::none; }
    void setGpuEnabled(bool enabled) { gpu->setEnabled(enabled); }
    bool isGpuRequested() const noexcept { return gpu->isRequested(); }
    bool isGpuLoading() const noexcept { return gpu->isLoading(); }
    bool hasGpuFailed() const noexcept { return gpu->hasFailed(); }
    juce::String gpuStatus() const { return gpu->status(); }
    juce::AudioProcessorValueTreeState parameters;
    dereverb::SignalMeters levelMeters;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout makeParameters();
    void process (juce::AudioBuffer<float>&, bool bypassed);
    void prepareEngine (double rate, int blockSize); // lifecycleMutex held, callbacks stopped.
    bool processingOptionsChanged() const noexcept;
    bool syncRequestedForModel() const noexcept;
    void timerCallback() override;
    mutable std::mutex lifecycleMutex;
    std::shared_ptr<dereverb::GpuController> gpu;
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
    std::atomic<float>* safeMode = nullptr;
    std::atomic<float>* syncMode = nullptr;
    std::atomic<bool> preparedSyncMode { true };
    std::atomic<bool> preparedSafeMode { false };
#if DEREVERB_LOCAL_MODEL_SET
    std::atomic<int> preparedModel { -1 };
#endif
    double preparedSampleRate = 0;
    int preparedBlockSize = 0;
    double preparedSchedulingMs = 0;
    struct TransportRate
    {
        double ratio = 1.0;
        int measuredBlockSize = 0;
        bool matches (double advance, int blockSize) const noexcept;
    };
    std::optional<juce::int64> expectedHostSample;
    TransportRate transportRate;
    std::optional<TransportRate> candidateTransportRate;
    int previousHostBlockSize = 0;
    void clearTransportClock() noexcept;
    bool wasTransportRunning = false;
    juce::int64 silentInputSamples = 0;
    int silenceDrainSamples = 0;
    bool hostSilenceDrained = false;
    std::atomic<bool> silenceSuspended { false };
    dereverb::RealtimeDebugLog debugLog;
    dereverb::ProcessingWarning<> processingWarning;
    juce::File debugLogFile;
    uint64_t debugCallbacks = 0, debugSamples = 0;
    std::atomic<uint64_t> debugResets { 0 };
    void captureDebug (const juce::AudioBuffer<float>&, const dereverb::SignalPeaks&,
                       bool bypassed, std::chrono::steady_clock::time_point) noexcept;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DeReverbProcessor)
};
