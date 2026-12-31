#pragma once

#include <JuceHeader.h>
#include "CpuRuntime.h"
#include "EditorHistory.h"
#include "HostRateEngine.h"
#include "RealtimeDebugLog.h"
#include "ProcessingWarning.h"
#include "GpuInference.h"
#include "MCRNetBackend.h"
#include "AdvancedChain.h"
#include "RoomChangeParameter.h"
#include "ModelOrder.h"
#include "TransportClock.h"
#include "RoomLearning.h"
#include <chrono>
#include <optional>

class DeReverbProcessor final : public juce::AudioProcessor, private juce::Timer
{
public:
    // The host factory supplies the local settings path. Headless renders and
    // tests use factory defaults unless given a settings file explicitly.
    explicit DeReverbProcessor (juce::File settingsFile = {});
    ~DeReverbProcessor() override;
    void prepareToPlay (double, int) override;
    void releaseResources() override;
    void reset() override;
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    using juce::AudioProcessor::processBlock;
    using juce::AudioProcessor::processBlockBypassed;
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
    const juce::String getProgramName (int index) override { return index == 0 ? "Default" : ""; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;
    juce::String statusText() const;
    bool isReady() const;
#if DEREVERB_LOCAL_MODEL_SET
    struct ProcessingInfo
    {
        int modelId;
        bool neural;
        dereverb::GpuController::Route route;
        int samples;
        double rate;
        juce::String failure;
        bool operator== (const ProcessingInfo&) const = default;
    };
    std::optional<ProcessingInfo> processingInfo() const;
    // Milliseconds in host parameter order. Unavailable before preparation or with Neural off.
    std::array<int, 4> modelLatencyMs() const;
#endif
    bool setDebugLogging (bool enabled, juce::File directory = {}); // Message thread only.
    bool isDebugLogging() const noexcept { return debugLog.isEnabled(); }
    juce::File getDebugLogFile() const { return debugLogFile; }
    dereverb::ProcessingWarning<>::State processingWarningState() const noexcept { return processingWarning.state(); }
    void clearProcessingCounts() noexcept { processingWarning.clearCounts(); }
    juce::File spectralPresetFile (int slot) const;
    bool saveSpectralPreset (int slot) const;
    void applyProcessingOptions(); // Message thread only; suspend while changing latency.
    dereverb::CpuRuntime cpuRuntime() const noexcept { return requestedRuntime.load(); }
    void setCpuRuntime (dereverb::CpuRuntime); // Message thread only.
    bool saveRam() const noexcept { return sharingPreference (cpuRuntime()); }
    void setSaveRam (bool); // Message thread only.
    static int maxCpuThreads() noexcept;
    int cpuThreads() const noexcept { return requestedThreads.load(); }
    void setCpuThreads (int); // Message thread only.
    bool didRuntimeFallback() const noexcept { return runtimeFallback.load(); }
    juce::Result saveSettings() const; // Explicit action on the message thread.
    int editorScale = 100; // Local preference, message thread only.
    const char* gpuName() const noexcept { return dereverb::gpuProviderName (gpu->provider); }
    bool hasGpuAcceleration() const noexcept { return gpu->provider!=dereverb::GpuProvider::none; }
    void setGpuEnabled(bool enabled) { gpu->setEnabled(enabled); }
    bool isGpuRequested() const noexcept { return gpu->isRequested(); }
    bool isGpuLoading() const noexcept { return gpu->isLoading(); }
    bool hasGpuFailed() const noexcept { return gpu->hasFailed(); }
    juce::String gpuStatus() const { return gpu->status(); }
    bool isAdvancedView() const noexcept { return advancedView.load (std::memory_order_relaxed); }
    int roomProgress() const noexcept { return roomMonitor.progress.load (std::memory_order_relaxed); }
    bool hasRoomProfile() const noexcept { return roomMonitor.hasProfile(); }
    bool isRoomFrozen() const noexcept { return roomMonitor.frozen(); }
    void freezeRoom (bool enable);
    void resetRoomMemory();
    void setAdvancedView (bool value) noexcept { advancedView.store (value, std::memory_order_relaxed); }
    juce::AudioProcessorValueTreeState parameters;
    dereverb::EditorHistory editorHistory;
    dereverb::SignalMeters levelMeters;
    dereverb::SpectrumFeed spectrum;
    dereverb::HistoryFeed history;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout makeParameters();
    void loadSettings();
    void process (juce::AudioBuffer<float>&, bool bypassed);
    void prepareEngine (double rate, int blockSize); // lifecycleMutex held, callbacks stopped.
    bool processingOptionsChanged() const noexcept;
    bool syncRequestedForModel() const noexcept;
    void resetAudioPath() noexcept;
    void timerCallback() override;
    mutable std::mutex lifecycleMutex;
    const juce::File settingsFile;
    std::atomic<dereverb::CpuRuntime> requestedRuntime { dereverb::defaultCpuRuntime };
    std::atomic<dereverb::CpuRuntime> preparedRuntime { dereverb::defaultCpuRuntime };
    std::atomic<int> requestedThreads { 1 }, preparedThreads { 1 };
    bool sharingPreference (dereverb::CpuRuntime r) const noexcept
    {
        return (r == dereverb::CpuRuntime::openVino ? saveRamOpenVino : saveRamOnnx).load();
    }
    std::atomic<bool> saveRamOpenVino { false }, saveRamOnnx { false }, preparedSharing { false };
    std::shared_ptr<dereverb::CpuSharing> cpuSharing;
    std::atomic<bool> runtimeFallback { false };
    std::shared_ptr<dereverb::GpuController> gpu;
    dereverb::RoomMonitor roomMonitor;
    dereverb::RoomChangeParameter* roomChange = nullptr;
    std::atomic<float>* autoLearn = nullptr;
    std::atomic<float>* roomQuality = nullptr;
    std::atomic<float>* fastRoomQuality = nullptr;
#if DEREVERB_LOCAL_MODEL_SET
    int selectedFilter (int slot) const noexcept
    {
        return int ((slot == int (dereverb::RoomModel::fast) ? fastRoomQuality : roomQuality)->load());
    }
#endif
    int lastRoom = 0;
    std::atomic<int> restoredRoom { -1 };
    std::unique_ptr<dereverb::HostRateEngine> engine;
    std::unique_ptr<dereverb::AdvancedChain> chain;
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
    std::atomic<float>* neuralBypass = nullptr;
    std::atomic<float>* spectralBypass = nullptr;
    std::atomic<float>* neuralLiveBypass = nullptr;
    std::atomic<float>* spectralLiveBypass = nullptr;
    std::atomic<float>* spectralAfter = nullptr;
    std::atomic<float>* spectralStrength = nullptr;
    std::atomic<float>* spectralTailTime = nullptr;
    std::atomic<float>* chainDelta = nullptr;
    std::atomic<float>* chainBypass = nullptr;
    std::array<std::atomic<float>*, 3> bandAmount {};
    std::atomic<float>* bandLowHz = nullptr;
    std::atomic<float>* bandHighHz = nullptr;
    std::atomic<bool> advancedView { false };
    std::atomic<bool> preparedNeural { true }, preparedSpectral { false }, preparedPost { true };
    std::atomic<bool> preparedSyncMode { true };
    std::atomic<bool> preparedSafeMode { false };
#if DEREVERB_LOCAL_MODEL_SET
    std::atomic<int> preparedModel { -1 };
    std::atomic<int> preparedQuality { -1 };
    std::atomic<bool> pendingRoomRecall { false };
#endif
    double preparedSampleRate = 0;
    int preparedBlockSize = 0;
    double preparedSchedulingMs = 0;
    dereverb::TransportClock transport;
    void updateTransport (int samples) noexcept;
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
