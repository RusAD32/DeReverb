#pragma once
#include "PluginProcessor.h"

class SpectrumPanel;
class HistoryPanel;

class DeReverbEditor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit DeReverbEditor (DeReverbProcessor&);
    ~DeReverbEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;
    void parentHierarchyChanged() override;
    void mouseDown (const juce::MouseEvent&) override;
    bool keyPressed (const juce::KeyPress&) override;

private:
    struct EditButton final : juce::TextButton
    {
        explicit EditButton (bool redo);
        void paintButton (juce::Graphics&, bool hover, bool down) override;
        bool forwards;
    };
    struct Dial final : juce::Slider
    {
        bool keyPressed (const juce::KeyPress&) override;
        std::optional<dereverb::EditorHistory::Edit> edit;
    };
    struct DeltaButton final : juce::TextButton
    {
        DeltaButton() : juce::TextButton ("Delta") { setTriggeredOnMouseDown (true); }
        void mouseDown (const juce::MouseEvent&) override;
        void mouseUp (const juce::MouseEvent&) override;
        void restoreIfHeld (double now);
        double pressedAt = -1;
        bool previous = false;
    };
    struct LookAndFeel;
    struct LevelMeter;
    struct SettingsPanel;
#if DEREVERB_LOCAL_MODEL_SET
    struct LicensePanel;
    void updateModelInfo();
    std::optional<DeReverbProcessor::ProcessingInfo> displayedInfo;
    void showLicenses (bool);
#endif
    void timerCallback() override;
    void setupStems();
    void setupModel();
#if DEREVERB_LOCAL_MODEL_SET
    void bindRoomFilter();
#endif
    void setupLogging();
    void setupRouting();
    void setupSettings();
    void setupWarnings();
    void setupMeters();
    void layoutSettings (int right);
    void configureDial (Dial&, juce::Label&, const juce::String&, const char* id);
    void updateEditButtons();
    void applyEdit (bool redo);
    std::unique_ptr<juce::ParameterAttachment> bindToggle (juce::TextButton&, const char* id, const char* name, bool rebuild = false);
    void updateAsyncMode (float syncValue);
    void updateRuntime();
    void updateSharing();
    void clearSaveMessage();
    void updateStemAppearance();
    void updateProcessingWarning();
    void updateView();
    void updateDiagnostics();
    void refreshPresets();
    void selectPreset();
    void savePreset (int slot);
    void updatePresetName();
    bool hasFooter() const;
    void updateCanvasSize();
    juce::Component canvas { "Controls" };
    float scale = 1.0f;
    juce::Label routeStatus, cost, latencyLabel, scaleLabel, flow;
    struct Preset { double strength = -1, tail = 0; };
    std::array<Preset, 4> presets {};
    juce::ComboBox zoom, presetSelector;
    juce::TextButton savePresetButton { "Save..." }, clearCounts;
    juce::Label presetLabel;
    juce::TextButton swapQuality { "Try B" };
    void paintHeader (juce::Graphics&);
    void updateRoutingLabels();
    void layoutModelInfo();
    void closeSettings();
    DeReverbProcessor& owner;
    std::unique_ptr<LookAndFeel> theme;
    std::unique_ptr<juce::Drawable> logo;
    juce::TooltipWindow tooltips { this };
    EditButton undoButton { false }, redoButton { true };
    uint64_t editRevision = 0;
    Dial clean, reverb;
    juce::Label cleanLabel, reverbLabel;
    juce::ToggleButton cleanMute { "Mute" }, reverbMute { "Mute" };
    juce::ComboBox model, roomQuality;
    juce::TextButton autoLearn { "Auto Learn" }, resetMemory { "Reset Memory" };
    juce::TextButton freezeRoom { "Freeze Room" };
    struct RoomStatus final : juce::Label
    {
        void update (int value, bool retained, bool frozen);
        void paint (juce::Graphics&) override;
        int progress = -2;
        bool learned = false, locked = false;
    } roomStatus;
    std::unique_ptr<SettingsPanel> settingsPanel;
#if DEREVERB_LOCAL_MODEL_SET
    std::unique_ptr<LicensePanel> licensePanel;
    juce::Label licenseHint;
    juce::HyperlinkButton licensesLink { "Licenses & credits", juce::URL() };
#endif
    juce::TextButton settingsButton { "Settings" };
    juce::Label cpuRuntimeLabel, cpuThreadsLabel, settingsHint;
    juce::ComboBox runtimeSelector, threadSelector;
    juce::ToggleButton saveRam { "Save RAM" };
    juce::TextButton saveSettings { "Save settings" };
    double saveMessageUntil = 0;
    dereverb::CpuRuntime displayedRuntime = dereverb::defaultCpuRuntime;
    bool displayedFallback = false;
    juce::HyperlinkButton diagnosticsLink { "Diagnostics", juce::URL() };
    bool showDiagnostics = false;
    juce::TextButton debugEnable { "Debug log" }, showDebugLog { "Show log" };
    juce::TextButton advancedSettings { "Advanced" };
    std::unique_ptr<HistoryPanel> historyPanel;
    juce::TextButton bandsButton { "Bands" };
    juce::TextButton neuralTab { "Neural" }, spectralTab { "Spectral" };
    juce::TextButton neuralBypass { "Bypass Neural" }, spectralBypass { "Bypass Spectral" };
    juce::TextButton neuralLiveBypass { "Bypass" }, spectralLiveBypass { "Bypass" };
    juce::TextButton spectralAfter { "After Neural" };
    juce::TextButton globalBypass { "Bypass" };
    DeltaButton delta;
    Dial spectralStrength, spectralTailTime;
    juce::Label spectralStrengthLabel, spectralTailTimeLabel, routingLabel;
    bool showingSpectral = false, wasMonitoring = false, wasBypassed = false;
    std::unique_ptr<SpectrumPanel> bandsPanel;
    juce::TextButton asyncMode { "Async mode" }, safeMode { "Safe mode" };
    juce::TextButton gpuEnable { "GPU acceleration" };
    juce::Label warningLamp, warningText;
#if DEREVERB_LOCAL_MODEL_SET
    juce::Label modelNoticeTitle, modelNotice;
    double modelNoticeUntil = 0;
#endif
    std::unique_ptr<LevelMeter> cleanMeter, reverbMeter;
    double lastMeterUpdate = 0;
    bool refreshHistory = false;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> cleanAttachment, reverbAttachment;
    std::unique_ptr<juce::ParameterAttachment> cleanMuteAttachment, reverbMuteAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> safeModeAttachment;
    std::unique_ptr<juce::ParameterAttachment> autoLearnAttachment;
    std::unique_ptr<juce::ParameterAttachment> syncModeAttachment;
    std::unique_ptr<juce::ParameterAttachment> modelAttachment;
    std::unique_ptr<juce::ParameterAttachment> roomQualityAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> spectralStrengthAttachment, spectralTailTimeAttachment;
    std::unique_ptr<juce::ParameterAttachment> neuralBypassAttachment,
        spectralBypassAttachment, neuralLiveBypassAttachment, spectralLiveBypassAttachment,
        spectralAfterAttachment, globalBypassAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> deltaAttachment;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DeReverbEditor)
};
