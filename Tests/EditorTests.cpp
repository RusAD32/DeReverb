#include "PluginProcessor.h"
#include "HistoryPanel.h"
#include "ReaperHost.h"
#include "SpectrumPanel.h"
#if JUCE_WINDOWS
#include "WindowsHost.h"
#endif
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
void require (bool ok, const char* reason) { if (! ok) throw std::runtime_error (reason); }

struct TestHost final : dereverb::ReaperHost
{
    void* project = this;
    Steinberg::uint32 refs = 1;
    int queries = 0;
    Steinberg::tresult PLUGIN_API queryInterface (const Steinberg::TUID id, void** out) override
    {
        if (std::memcmp (id, dereverb::reaperHostId, sizeof (Steinberg::TUID)) != 0)
            return Steinberg::kNoInterface;
        *out = this;
        addRef();
        return Steinberg::kResultOk;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return ++refs; }
    Steinberg::uint32 PLUGIN_API release() override { return --refs; }
    void* PLUGIN_API getReaperApi (const char*) override { return nullptr; }
    void* PLUGIN_API getReaperParent (Steinberg::uint32 id) override { ++queries; return id == 3 ? project : nullptr; }
    void* PLUGIN_API reaperExtended (Steinberg::uint32, void*, void*, void*) override { return nullptr; }

    void attach (DeReverbProcessor& p)
    {
        p.getVST3ClientExtensions()->setIHostApplication (this);
        require (p.canApplyToProject(), "Host project was not detected");
    }
};

// Visual QA with a real desktop peer and normal partial repainting. Feed a
// short fixture through the processor twice, then let both plots drain.
// No audio device or DAW is needed. No sound is sent to the speakers.
void playGraphs (const juce::File& wav)
{
    juce::WavAudioFormat format;
    auto stream = wav.createInputStream();
    require (stream != nullptr, "Cannot open graph fixture");
    std::unique_ptr<juce::AudioFormatReader> reader (format.createReaderFor (stream.release(), true));
    require (reader && reader->lengthInSamples > 0 && reader->sampleRate == 48000, "Expected a 48 kHz WAV file");
    const auto length = int (std::min<juce::int64> (reader->lengthInSamples, 48000 * 10));
    juce::AudioBuffer<float> clip (2, length);
    require (reader->read (&clip, 0, length, 0, true, true), "Cannot read graph fixture");
    if (reader->numChannels == 1) clip.copyFrom (1, 0, clip, 0, 0, length);
    const juce::TemporaryFile defaults (".json");
    DeReverbProcessor processor (defaults.getFile());
    processor.setAdvancedView (true);
    processor.setRateAndBufferSizeDetails (48000, 480);
    processor.prepareToPlay (48000, 480);
    require (processor.isReady(), "Could not prepare graph playback");
    std::unique_ptr<juce::AudioProcessorEditor> editor (processor.createEditor());
    editor->setTopLeftPosition (40, 40);
    editor->addToDesktop (0);
    editor->setVisible (true);
    editor->toFront (true);
    juce::AudioBuffer<float> block (2, 480);
    juce::MidiBuffer midi;
    int offset = 0;
    auto* loop = juce::MessageManager::getInstance();
    juce::TimedCallback feed ([&]
    {
        block.clear();
        if (offset < length * 2)
            for (int c = 0; c < 2; ++c)
                block.copyFrom (c, 0, clip, c, offset % length, std::min (480, length - offset % length));
        processor.processBlock (block, midi);
        offset += 480;
        if (offset >= length * 2 + 5 * 48000) loop->stopDispatchLoop();
    });
    feed.startTimer (10);
    std::cout << "Graph playback started" << std::endl;
    loop->runDispatchLoop();
    feed.stopTimer();
    editor.reset();
    processor.releaseResources();
}
// Compare only the graph area in the same process, without depending on
// machine fonts, DPI or a golden screenshot.
int changedPixels (const juce::Image& a, const juce::Image& b)
{
    require (a.isValid() && a.getBounds() == b.getBounds(), "Invalid plot snapshot");
    int changed = 0;
    for (int y = 30; y < a.getHeight() - 10; ++y)
        for (int x = 40; x < a.getWidth() - 10; ++x)
            changed += a.getPixelAt (x, y) != b.getPixelAt (x, y);
    return changed;
}

void checkHistory (HistoryPanel& panel, dereverb::HistoryFeed& feed, juce::Button& pause)
{
    const auto capture = [&] { return panel.createComponentSnapshot (panel.getLocalBounds()); };
    const auto submit = [&] (float level)
    {
        require (feed.beginBlock (48000, false), "Pause stopped audio capture");
        for (int sample = 0; sample < 48000; ++sample)
        {
            feed.write (level, level * 0.125f);
            feed.finishSample();
        }
        panel.refresh (feed);
    };
    const auto empty = capture();
    submit (0.f);
    require (changedPixels (empty, capture()) == 0, "Initial silence drew a creeping history baseline");
    submit (0.25f);
    const auto active = capture();
    require (changedPixels (empty, active) > 100, "Audio did not reach history");
    pause.onClick();
    submit (0.05f);
    require (pause.getToggleState() && changedPixels (active, capture()) == 0,
             "History changed while paused");
    pause.onClick();
    require (! pause.getToggleState() && changedPixels (active, capture()) > 100,
             "Resuming history did not reveal the captured audio");
    require (feed.beginBlock (48000, true), "History reset failed");
    submit (0.f);
    require (changedPixels (empty, capture()) == 0, "Silent reset left a partial trace or old audio");
}

void checkHistoryScroll()
{
    namespace palette = dereverb::signalColours;
    require (palette::processed.isOpaque() && palette::processed.getGreen() > palette::original.getGreen()
             && palette::grid.getGreen() == 255, "Processed signal or grid initialised with the wrong colour");
    HistoryPanel panel;
    dereverb::HistoryFeed feed;
    feed.setEnabled (true);
    panel.setSize (608, 164);
    const auto capture = [&] (float scale)
    {
        return panel.createComponentSnapshot (panel.getLocalBounds(), true, scale);
    };
    // Compare incremental strips against a freshly rasterised four-second
    // window. Skip tiny differences from subpixel rounding at the clip.
    int index = 0;
    for (const float scale : { 1.f, 1.5f })
    {
        for (const int columns : { 394, 7, 6, 8, 1, 21, 390, 9 })
        {
            require (feed.beginBlock (48000, columns == 394), "Missing history feed");
            for (int i = 0; i < columns; ++i, ++index)
            {
                const auto input = 0.97f * std::pow (0.65f, float (index % 17));
                const auto output = index % 5 == 0 ? 0.0f : input * 0.3f;
                feed.write (input, output);
                for (int s = 0; s < 480; ++s) feed.finishSample();
            }
            panel.refresh (feed);
            const auto incremental = capture (scale);
            panel.toggleHold();
            panel.toggleHold(); // Resuming must reconstruct from live data.
            const auto rebuilt = capture (scale);
            int errors = 0;
            for (int y = 0; y < rebuilt.getHeight(); ++y)
                for (int x = 0; x < rebuilt.getWidth(); ++x)
                    if (std::abs (int (rebuilt.getPixelAt (x, y).getGreen())
                                - int (incremental.getPixelAt (x, y).getGreen())) > 12)
                        ++errors;
            require (errors < 16, "Scrolling history no longer matches a full redraw");
        }
    }
}

void checkSpectrum (SpectrumPanel& panel, dereverb::SpectrumFeed& feed)
{
    const auto capture = [&]
    {
#if JUCE_WINDOWS
        // Match the native peer selected by DeReverbEditor. Wine's Direct2D
        // backend can extend a narrow peak all the way to the plot ceiling.
        if (dereverb::isRunningUnderWine())
            return panel.createComponentSnapshot (panel.getLocalBounds(), true, 1.f, juce::SoftwareImageType());
#endif
        return panel.createComponentSnapshot (panel.getLocalBounds());
    };
    const auto empty = capture();
    const auto submit = [&] (double rate)
    {
        require (feed.beginBlock (rate, 2, true), "Opening Bands did not start spectrum capture");
        for (int i = 0; i < dereverb::SpectrumFeed::fftSize; ++i)
        {
            const float input = 0.4f * std::sin (0.12f * i);
            const float output = 0.2f * std::sin (0.55f * i);
            feed.write (0, input, output);
            feed.write (1, -input, -output); // Opposite polarities must not cancel the traces.
            feed.finishSample();
        }
        panel.updateSpectrum();
    };
    submit (48000);
    const auto active = capture();
    require (changedPixels (empty, active) > 100, "Stereo input did not draw a spectrum");
    // A rate change moves the same FFT bins to different display frequencies.
    // Compare settled curves so the smoothing cannot account for the difference.
    for (int i = 0; i < 16; ++i) submit (48000);
    const auto settled = capture();
    for (int i = 0; i < 32; ++i) submit (96000);
    require (changedPixels (settled, capture()) > 100, "Spectrum ignored the host sample rate change");

    // FFT bin 1031 falls below the centre of display bin 206 and used
    // to disappear between neighbouring log buckets. It must peak close
    // to 12.08 kHz and -12 dBFS, away from controls and crossovers.
    constexpr int n = dereverb::SpectrumFeed::fftSize;
    for (int pass = 0; pass < 10; ++pass)
    {
        require (feed.beginBlock (48000, 1, false), "Spectrum stopped accepting frames");
        for (int i = 0; i < n; ++i)
        {
            feed.write (0, 0, float (0.25 * std::sin (juce::MathConstants<double>::twoPi * 1031 * i / n)));
            feed.finishSample();
        }
        panel.updateSpectrum();
    }
    const auto tone = capture();
    const auto x = 43 + juce::roundToInt ((tone.getWidth() - 93) * std::log (12082.0 / 30) / std::log (20000.0 / 30));
    const auto y = 64 + juce::roundToInt ((tone.getHeight() - 160) * 18.04 / 78);
    int peak = tone.getHeight();
    for (int row = y - 25; row < y + 25; ++row)
        for (int col = x - 3; col <= x + 3; ++col)
            if (tone.getPixelAt (col, row).getGreen() > 140) peak = std::min (peak, row);
    if (std::abs (peak - y) > 5)
    {
        std::cerr << "Expected 12 kHz tone at " << x << "," << y << ", found y=" << peak
                  << ", plot " << tone.getWidth() << "x" << tone.getHeight() << std::endl;
        throw std::runtime_error ("12 kHz processed peak missing or at the wrong level");
    }

    // Closing a panel mid-block must also discard an in-flight publication.
    require (feed.beginBlock (48000, 1, false), "Missing final frame");
    feed.setEnabled (false);
    feed.setEnabled (true);
    for (int i = 0; i < n; ++i) feed.finishSample();
    dereverb::SpectrumFeed::Frame pending;
    require (! feed.take (pending), "Reopening Bands showed a frame from the previous view");
}

void set (DeReverbProcessor& p, const char* id, float value)
{
    auto* parameter = p.parameters.getParameter (id);
    parameter->setValueNotifyingHost (parameter->convertTo0to1 (value));
}
float get (DeReverbProcessor& p, const char* id) { return p.parameters.getRawParameterValue (id)->load(); }
void checkProjectSettings()
{
    TestHost host, peerHost, otherHost;
    const juce::TemporaryFile defaults (".json");
    {
        DeReverbProcessor source (defaults.getFile()), peer, other, unknown;
        struct ChangeCounter final : juce::AudioProcessorListener
        {
            int changes = 0;
            void audioProcessorParameterChanged (juce::AudioProcessor*, int, float) override {}
            void audioProcessorChanged (juce::AudioProcessor*, const ChangeDetails& details) override
            {
                if (details.nonParameterStateChanged) ++changes;
            }
        } counter;
        const auto settle = []
        {
            // The test executable does not run JUCE's normal dispatch loop.
            for (int i = 0; i < 20; ++i)
            {
                juce::Timer::callPendingTimersSynchronously();
                juce::Thread::sleep (10);
            }
        };

        // REAPER may return null while it is still inserting the effect.
        peerHost.project = nullptr;
        peer.getVST3ClientExtensions()->setIHostApplication (&peerHost);
        require (! peer.canApplyToProject() && ! unknown.canApplyToProject(), "Missing project joined a global group");
        peerHost.project = host.project;
        host.attach (source);
        otherHost.attach (other);
        require (peer.canApplyToProject(), "Late host insertion did not recover");
        set (peer, "mode", 2);
        set (peer, "roomQuality", 1);
        set (peer, "autoLearn", 0);
        set (peer, "cleanLevel", -3);
        set (peer, "syncMode", 0);
        set (peer, "safeMode", 1);
        peer.setAdvancedView (true);
        const auto originalParameters = peer.parameters.copyState();
        source.editorScale = 125;
        source.setCpuThreads (2);
        source.setCpuRuntime (dereverb::CpuRuntime::onnxRuntime);
        source.setSaveRam (true);
        if (source.hasGpuAcceleration()) source.setGpuEnabled (true);
        peer.addListener (&counter);
        require (source.applyToProject() == 1, "Project scope included another tab or an unidentified processor");
        settle();
        require (peer.editorScale == 125, "Closed-editor recipient missed UI scale");
        require (peer.cpuRuntime() == source.cpuRuntime() && peer.cpuThreads() == source.cpuThreads() && peer.saveRam(),
                 "Closed-editor recipient missed CPU settings");
        require (peer.isGpuRequested() == source.isGpuRequested(), "Closed-editor recipient missed GPU setting");
        require (originalParameters.isEquivalentTo (peer.parameters.copyState()) && peer.isAdvancedView() && ! peer.isDebugLogging(), "Project action changed sound, view or diagnostics");
        require (other.editorScale == 100 && unknown.editorScale == 100 && ! defaults.getFile().existsAsFile(),
                 "Project action affected other projects or saved defaults");
        require (counter.changes == 1, "CPU choices were not batched");
        source.applyToProject();
        settle();
        require (counter.changes == 1, "Unchanged target was reconfigured");
        const auto queries = host.queries + peerHost.queries;
        settle();
        require (queries == host.queries + peerHost.queries, "Idle project action queried the host");
        source.editorScale = 150;
        source.applyToProject();
        peerHost.project = otherHost.project;
        settle();
        require (peer.editorScale == 125, "Settings followed a track to another project");
        peer.removeListener (&counter);
    }
    require (host.refs == 1 && peerHost.refs == 1 && otherHost.refs == 1, "Leaked host reference");
}

void restore (DeReverbProcessor& processor, const juce::ValueTree& state)
{
    juce::MemoryBlock data;
    juce::AudioProcessor::copyXmlToBinary (*state.createXml(), data);
    processor.setStateInformation (data.getData(), static_cast<int> (data.getSize()));
}
// A synthetic B/Standard room lets the editor exercise project recall without
// making UI tests depend on an audio device or several seconds of playback.
void loadRoom (DeReverbProcessor& p)
{
    set (p, "mode", float (dereverb::modelChoiceForSlot (0)));
    set (p, "roomQuality", 0);
    auto state = p.parameters.copyState();
    state.setProperty ("advancedView", true, nullptr);
    state.setProperty ("modelSetVersion", 7, nullptr);
    std::vector<float> profile { 2.f, 0.f, 1.f };
    profile.resize (3 + 2 * 96 * 128 + 4096 + 16384 + 1 + 2 * (512 - 18));
    state.setProperty ("roomProfileV2", juce::Base64::toBase64 (profile.data(), profile.size() * sizeof (float)), nullptr);
    restore (p, state);
}
}

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        if (argc == 3 && juce::String (argv[1]) == "--play-graphs")
        {
            playGraphs (juce::File::getCurrentWorkingDirectory().getChildFile (juce::String (argv[2])));
            return 0;
        }
        const juce::TemporaryFile defaults (".json");
        if (argc == 1) checkProjectSettings();
        TestHost host;
        DeReverbProcessor p (defaults.getFile());
        host.attach (p);
        require (! p.levelMeters.isActive(), "Meter capture should default off without an editor");
        std::unique_ptr<juce::AudioProcessorEditor> editor (p.createEditor());
        require (p.levelMeters.isActive(), "Editor did not activate metering");
        require (editor->getWidth() == 640 && editor->getHeight() == 492, "Expected vertically compact editor");
        juce::Slider *clean = nullptr, *reverb = nullptr;
        juce::ToggleButton *cleanMute = nullptr, *reverbMute = nullptr;
        juce::ComboBox *model = nullptr, *runtime = nullptr, *threads = nullptr;
        juce::TextButton *saveRam = nullptr, *apply = nullptr, *save = nullptr, *delta = nullptr, *bypass = nullptr, *swap = nullptr;
        juce::ComboBox *zoom = nullptr, *preset = nullptr;
        juce::Label* signalPath = nullptr;
        juce::Label *warningText = nullptr, *warningLamp = nullptr;
        juce::Label *cost = nullptr, *latency = nullptr;
        juce::Label *modelNoticeTitle = nullptr, *modelNotice = nullptr;
        juce::TextButton *advancedSettings = nullptr, *safeMode = nullptr, *asyncMode = nullptr;
        juce::TextButton* gpuEnable = nullptr;
        juce::TextButton *autoLearn = nullptr, *resetMemory = nullptr, *freezeRoom = nullptr;
        juce::ComboBox* filter = nullptr;
        juce::TextButton *debugEnable = nullptr, *showDebugLog = nullptr;
        juce::TextButton *bands = nullptr, *settings = nullptr, *neuralTab = nullptr, *spectralTab = nullptr;
        juce::Component* history = nullptr;
        juce::Label* roomCaption = nullptr;
        juce::TextButton *undo = nullptr, *redo = nullptr;
        juce::TextButton *nLive = nullptr, *sLive = nullptr, *sPower = nullptr;
        juce::HyperlinkButton* diagnostics = nullptr;
        juce::Slider *tailTime = nullptr;
        juce::Component* settingsPopover = nullptr;
        auto* canvas = editor->getChildComponent (0);
        require (canvas && canvas->getName() == "Controls", "Missing scaled controls");
        auto controls = canvas->getChildren();
        for (auto* component : canvas->getChildren())
        {
            if (component->getName() == "Processing settings")
            {
                settingsPopover = component;
                controls.addArray (component->getChildren());
            }
        }
        int dials = 0, buttons = 0, combos = 0, meters = 0;
        for (auto* component : controls)
        {
            if (component->getName() == "Model cost") cost = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Plug-in latency") latency = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Signal history") history = component;
            if (component->getName() == "Room learning status") roomCaption = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Neural bypass") nLive = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Spectral bypass") sLive = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Spectral power") sPower = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Diagnostics") diagnostics = dynamic_cast<juce::HyperlinkButton*> (component);
            if (component->getName() == "Delta") delta = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Global bypass") bypass = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Compare quality models") swap = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Interface scale") zoom = dynamic_cast<juce::ComboBox*> (component);
            if (component->getName() == "Spectral preset") preset = dynamic_cast<juce::ComboBox*> (component);
            require (component->getName() != "Output level meter", "Unexpected final output meter");
            if (component->getName() == "Signal path") signalPath = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Processing overload warning") warningText = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Processing overload indicator") warningLamp = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Model D processing notice") modelNoticeTitle = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Model D processing advice") modelNotice = dynamic_cast<juce::Label*> (component);
            if (component->getName() == "Undo") undo = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Redo") redo = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Advanced settings") advancedSettings = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "GPU acceleration") gpuEnable = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Auto Learn") autoLearn = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Freeze Room") freezeRoom = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Reset Room") resetMemory = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Async mode") asyncMode = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Safe mode") safeMode = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Debug log") debugEnable = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Show log") showDebugLog = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Per-band strength panel") bands = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Neural") neuralTab = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Spectral") spectralTab = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Settings") settings = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "RAM-saving mode") saveRam = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Apply to all") apply = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Save settings") save = dynamic_cast<juce::TextButton*> (component);
            if (component->getName() == "Clean level meter" || component->getName() == "Reverb level meter") ++meters;
            if (auto* slider = dynamic_cast<juce::Slider*> (component))
            {
                if (slider->isVisible() && slider->getSliderStyle() == juce::Slider::RotaryHorizontalVerticalDrag) ++dials;
                if (slider->getName() == "Clean Voice") clean = slider;
                if (slider->getName() == "Extracted Reverb") reverb = slider;
                if (slider->getName() == "Tail Time") tailTime = slider;
            }
            if (auto* button = dynamic_cast<juce::ToggleButton*> (component))
            {
                ++buttons;
                if (button->getName() == "Mute Clean Voice") cleanMute = button;
                if (button->getName() == "Mute Extracted Reverb") reverbMute = button;
            }
            if (auto* combo = dynamic_cast<juce::ComboBox*> (component))
            {
                if (combo->getName() == "Room filter") filter = combo;
                else if (combo->getName() == "CPU runtime") runtime = combo;
                else if (combo->getName() == "CPU threads") threads = combo;
                else if (combo->getName() == "Model") { ++combos; model = combo; }
            }
        }
        require (dials == 2 && buttons == 2 && combos == 1 && clean && reverb && cleanMute && reverbMute && model,
                 "Editor must contain just two level dials, two Mute buttons and one selector");
        require (signalPath && signalPath->getText().isEmpty(), "Routine Neural routing should be silent in Simple mode");
        require (delta && bypass && zoom && preset && delta->isVisible()
                 && bypass->isVisible(), "Monitoring, scale or presets missing");
        require (cost && latency && cost->getBottom() == latency->getY() && cost->getX() == latency->getX()
                 && latency->getText().isEmpty(), "Model info is misaligned or showed a delay before preparation");
        require (undo && redo && ! undo->isEnabled() && ! redo->isEnabled()
                 && undo->isVisible() && redo->isVisible() && undo->getRight() <= redo->getX()
                 && redo->getRight() < delta->getX(), "Incorrect initial edit controls");
        const auto editButton = [&] (juce::TextButton* button, const juce::String& name)
        {
            for (int i = 0; i < 50 && (! button->isEnabled() || ! button->getTooltip().contains (name)); ++i)
            {
                juce::Thread::sleep (10);
                juce::Timer::callPendingTimersSynchronously();
            }
            require (button->isEnabled() && button->getTooltip().contains (name), "Stale edit history or tooltip");
            button->onClick();
        };
        auto clickDelta = [delta] (int ms)
        {
            const auto time = juce::Time::getCurrentTime();
            const auto event = juce::MouseEvent (juce::Desktop::getInstance().getMainMouseSource(), { 10.f, 10.f },
                juce::ModifierKeys::leftButtonModifier, 0.f, 0.f, 0.f, 0.f, 0.f, delta, delta, time, { 10.f, 10.f }, time, 1, false);
            const auto old = delta->getToggleState();
            static_cast<juce::Component*> (delta)->mouseDown (event);
            require (delta->getToggleState() != old, "Delta did not audition on press");
            if (ms > 0) juce::Thread::sleep (ms);
            static_cast<juce::Component*> (delta)->mouseUp (event);
        };
        clickDelta (0);
        require (get (p, "chainDelta") == 1, "Short Delta click did not latch");
        clickDelta (310);
        require (get (p, "chainDelta") == 1, "Holding Delta did not restore latched monitoring");
        clickDelta (0);
        clickDelta (310);
        require (get (p, "chainDelta") == 0, "Holding Delta left monitoring on");
        set (p, "reverbLevel", -3);
        set (p, "cleanEnabled", 0);
        set (p, "spectralBypass", 0);
        set (p, "spectralBypass", 1);
        set (p, "cleanEnabled", 1);
        require (p.editorHistory.nextName (false).isEmpty(), "Automation or Delta populated undo history");
        require (! editor->keyPressed (juce::KeyPress ('Z', juce::ModifierKeys::ctrlModifier, 0)),
                 "The editor intercepted host Undo");
        {
            const juce::Slider::ScopedDragNotification drag (*clean);
            clean->setValue (-4, juce::sendNotificationSync);
            clean->setValue (-9, juce::sendNotificationSync);
        }
        set (p, "reverbLevel", -11);
        editButton (undo, "Clean Voice");
        require (get (p, "cleanLevel") == 0 && get (p, "reverbLevel") == -11
                 && ! undo->isEnabled() && redo->isEnabled(), "Undo split the drag or changed unrelated automation");
        editButton (redo, "Clean Voice");
        require (get (p, "cleanLevel") == -9 && ! redo->isEnabled(), "Redo failed to restore the gesture");
        editButton (undo, "Clean Voice");
        cleanMute->setToggleState (true, juce::sendNotificationSync);
        require (p.editorHistory.nextName (true).isEmpty(), "New edit left stale redo history");
        editButton (undo, "Clean Voice mute");
        require (get (p, "cleanEnabled") == 1 && clean->isEnabled(), "Undo did not unmute the dial");
        editButton (redo, "Clean Voice mute");
        require (! clean->isEnabled(), "Redo did not lock the muted dial");
        editButton (undo, "Clean Voice mute");
        set (p, "reverbLevel", 0);
        bypass->setToggleState (true, juce::sendNotificationSync);
        editButton (undo, "Global bypass");
        require (! bypass->getToggleState() && get (p, "chainBypass") == 0, "Global bypass did not undo");
        require (meters == 2, "Expected clean and removed-signal meters");
        require (advancedSettings && advancedSettings->isVisible() && ! advancedSettings->getToggleState(),
                 "Advanced settings must start collapsed");
        require (bands && ! bands->isVisible(), "Bands launcher should be hidden in Simple");
        require (settings && settingsPopover && settings->isVisible() && ! settingsPopover->isVisible(),
                 "Settings gear should start visible with the popover closed");
        require (p.parameters.getParameter ("chainMix") == nullptr
                 && ! p.parameters.copyState().getChildWithProperty ("id", "chainMix").isValid(),
                 "Global Mix leaked into automation or saved state");
        require (history && history->isVisible() && p.history.beginBlock (48000, true), "Missing inline history");
        auto* pause = dynamic_cast<juce::Button*> (history->getChildComponent (0));
        require (pause && pause->isVisible() && ! pause->getToggleState(), "Missing history pause");
        if (argc == 1)
        {
            checkHistory (dynamic_cast<HistoryPanel&> (*history), p.history, *pause);
            checkHistoryScroll();
        }
        require (nLive && sLive && sPower && ! nLive->isVisible() && ! sLive->isVisible(), "Unexpected stage controls");
        require (roomCaption && roomCaption->getText() == "Waiting for audio", "Unexpected initial room caption");
        require (filter && ! filter->isVisible() && autoLearn && resetMemory && freezeRoom && ! autoLearn->isVisible() && ! resetMemory->isVisible()
                 && ! freezeRoom->isVisible(), "Simple must hide room controls");
        require (asyncMode && safeMode && gpuEnable && debugEnable && showDebugLog,
                 "Processing or logging controls are missing from the popover");
        require (tailTime && ! tailTime->isVisible() && get (p, "spectralTailTime") == 450.0f,
                 "Tail time must default to 450 ms and be hidden in Simple");
        // The caption is painted by the hovered button. It must not move
        // the hit target, light up a neighbour or persist on mouse exit.
        const auto hasCaption = [] (juce::TextButton& button)
        {
            const auto image = button.createComponentSnapshot (button.getLocalBounds());
            for (int y = image.getHeight() - 8; y < image.getHeight(); ++y)
                for (int x = 0; x < image.getWidth(); ++x)
                    if (image.getPixelAt (x, y).getAlpha() > 0) return true;
            return false;
        };
        for (auto* target : { delta, bypass, settings })
        {
            const auto before = target->getBounds();
            require (! hasCaption (*target) && ! before.intersects (redo->getBounds()),
                     "Resting header shows a caption or overlaps Redo");
            target->setState (juce::Button::buttonOver);
            for (auto* button : { delta, bypass, settings })
                require (hasCaption (*button) == (target == button), "Hover caption affected the wrong button");
            require (target->getBounds() == before && canvas->getComponentAt (before.getCentreX(), before.getBottom() - 6) == target,
                     "Hover moved the button or excluded its caption from hit testing");
            target->setState (juce::Button::buttonNormal);
            require (! hasCaption (*target), "Caption stayed visible after hover");
        }
        // Exercise the real painted colours. A successful load can still
        // produce transparent icons if palette initialization is out of order.
        for (auto* button : { delta, bypass, settings })
        {
            const auto icon = button->createComponentSnapshot (button->getLocalBounds());
            bool visible = false;
            for (int y = 12; y < 34; ++y)
                for (int x = 9; x < 31; ++x)
                    visible |= icon.getPixelAt (x, y).getPerceivedBrightness() > 0.6f;
            require (visible, "Header icon was invisible on its button");
        }
        const auto settingsPosition = settings->getBounds();
        const auto deltaPosition = delta->getBounds();
        settings->setToggleState (true, juce::sendNotificationSync);
        require (settingsPopover->isVisible() && canvas->getLocalBounds().contains (settingsPopover->getBounds()),
                 "Simple mode settings did not fit");
        for (auto* child : canvas->getChildren())
            if (child->getName() == "Clean level meter")
                require (child->getRight() < settingsPopover->getX(), "Settings obscures the Clean Voice meter");
        require (save && zoom && save->getY() - zoom->getBottom() >= 16,
                 "Settings should separate Save from the display controls");
        require (diagnostics && ! debugEnable->isVisible() && ! asyncMode->isVisible(), "Diagnostics must start collapsed");
        require (apply && apply->isEnabled() && apply->getY() == save->getY()
                 && apply->getX() > save->getRight(), "Missing project action");
        require (save->getTooltip().contains ("new DeReverb instances")
                 && apply->getTooltip().contains ("current REAPER project")
                 && diagnostics->getY() - save->getBottom() == 8,
                 "Settings actions should explain their scope on hover without a caption row");
        require (saveRam && saveRam->getClickingTogglesState() && gpuEnable->getClickingTogglesState()
                 && saveRam->getTooltip().contains ("ONNX Runtime")
                 && runtime->getTooltip().isNotEmpty() && threads->getTooltip().contains ("stuttering")
                 && (! gpuEnable->isVisible() || gpuEnable->getTooltip().contains ("own risk")), "Missing settings tooltips");
        const auto bounds = [&]
        {
            std::vector<juce::Rectangle<int>> result;
            for (auto* control : std::initializer_list<juce::Component*> {runtime, threads, gpuEnable, saveRam, zoom, save, apply, diagnostics})
                result.push_back (control->getBoundsInParent() + settingsPopover->getPosition());
            return result;
        };
        apply->onClick();
        require (apply->getButtonText() == "No other instances", "Single-instance apply did not report an empty group");
        const auto originalLayout = bounds();
        diagnostics->onClick();
        require (bounds() == originalLayout, "Diagnostics moved the main controls");
        require (debugEnable->isVisible() && asyncMode->isVisible()
                 && canvas->getLocalBounds().contains (settingsPopover->getBounds()), "Diagnostics does not fit");
        diagnostics->onClick();
        for (const int pct : { 125, 150, 175, 200, 100 })
        {
            zoom->setSelectedId (pct, juce::sendNotificationSync);
            require (p.editorScale == pct && editor->getWidth() >= 640 && editor->getWidth() <= 640 * pct / 100
                     && editor->getHeight() == juce::roundToInt (canvas->getTransform().mat00 * 492),
                     "Scale did not preserve the editor geometry");
        }
        settings->setToggleState (false, juce::sendNotificationSync);
        require (swap && swap->isVisible() && ! swap->getMouseClickGrabsKeyboardFocus(), "Missing or focus-stealing Quality comparison");
        swap->onClick();
        require (get (p, "mode") == 2 && swap->getButtonText() == "Try A", "Quality B mapping changed");
        swap->onClick();
        require (get (p, "mode") == 0 && swap->getButtonText() == "Try B", "Quality A mapping changed");
        const auto cleanPosition = clean->getBounds();
        const auto reverbPosition = reverb->getBounds();
        const auto modelPosition = model->getBounds();
        advancedSettings->setToggleState (true, juce::sendNotificationSync);
        require (bands->getToggleState() && editor->getWidth() == 1144, "Advanced did not open with Bands visible");
        require (clean->getBounds() == cleanPosition && reverb->getBounds() == reverbPosition
                 && model->getBounds() == modelPosition && delta->getBounds() == deltaPosition
                 && settings->getBounds() == settingsPosition,
                 "Opening Advanced shifted the main controls");
        require (neuralTab && spectralTab && neuralTab->getBottom() < cleanPosition.getY()
                 && neuralTab->getY() == spectralTab->getY() && neuralTab->getRight() < spectralTab->getX()
                 && neuralTab->getBottom() < history->getY() && history->getBottom() < cleanPosition.getY(),
                 "History should be between tabs and dials");
        require (history->getHeight() >= 160 && nLive->getX() > clean->getRight()
                 && nLive->getRight() < reverb->getX() && nLive->getY() > clean->getY()
                 && nLive->getBottom() < clean->getBottom(), "Stage bypass must sit between the dials");
        require (nLive->isVisible() && nLive->isEnabled() && ! sLive->isVisible() && ! sLive->isEnabled(),
                 "Bypass must be available only on powered stages");
        nLive->setToggleState (true, juce::sendNotificationSync);
        require (signalPath->getText() == "Neural bypassed", "Stage bypass missing from Simple routing summary");
        editButton (undo, "Neural bypass");
        require (get (p, "neuralLiveBypass") == 0 && get (p, "neuralBypass") == 0, "Undo bypass changed power");
        editButton (redo, "Neural bypass");
        spectralTab->onClick();
        require (sLive->isVisible() && ! nLive->isVisible() && sLive->getBounds() == nLive->getBounds()
                 && neuralTab->getButtonText() == "Neural (bypassed)", "Wrong active stage bypass or hidden bypass indication");
        sPower->setToggleState (false, juce::sendNotificationSync);
        editButton (undo, "Spectral power");
        require (! sLive->isEnabled() && get (p, "spectralBypass") == 1, "Undo did not turn Spectral off");
        editButton (redo, "Spectral power");
        require (get (p, "neuralLiveBypass") == 1 && get (p, "neuralBypass") == 0 && sLive->isEnabled(),
                 "Live neural bypass or spectral power was disconnected");
        sLive->setToggleState (true, juce::sendNotificationSync);
        require (get (p, "spectralLiveBypass") == 1 && get (p, "spectralBypass") == 0, "Spectral bypass changed power");
        neuralTab->onClick();
        require (spectralTab->getButtonText() == "Spectral (bypassed)", "Hidden Spectral bypass is unclear");
        nLive->setToggleState (false, juce::sendNotificationSync);
        sLive->setToggleState (false, juce::sendNotificationSync);
        require (signalPath->getText().contains ("Spectral"), "Simple routing summary lost the active Spectral stage");
        sPower->setToggleState (true, juce::sendNotificationSync);
        require (signalPath->getText().isEmpty(), "Routine Neural route left a stale status");
        require (settings->isVisible() && ! settingsPopover->isVisible(), "Settings popover must start closed in Advanced");
        require (autoLearn->isVisible() && resetMemory->isVisible() && freezeRoom->isVisible()
                 && ! freezeRoom->isEnabled() && autoLearn->getToggleState(), "Missing default room settings for Model B");
        require (filter->isVisible() && filter->isEnabled() && filter->getNumItems() == 3 && filter->getText() == "Full"
                 && get (p, "roomQuality") == 2, "New instances must offer all room filters and default to Full");
        require (autoLearn->getY() > model->getBottom() && filter->getX() > autoLearn->getRight()
                 && resetMemory->getX() > filter->getRight()
                 && resetMemory->getRight() <= advancedSettings->getRight(), "Room controls overlap the model or Advanced");
        filter->setSelectedId (2, juce::sendNotificationSync);
        editButton (undo, "Room filter");
        require (get (p, "roomQuality") == 2 && filter->getSelectedId() == 3, "Room filter undo did not restore Full");
        resetMemory->onClick();
        require (get (p, "roomChange") == 1 && ! resetMemory->getToggleState(), "Reset didn't send a room change");
        set (p, "roomChange", 255);
        resetMemory->onClick();
        require (get (p, "roomChange") == 0, "Room Change failed to wrap");
        autoLearn->setToggleState (false, juce::sendNotificationSync);
        require (get (p, "autoLearn") == 0, "Auto Learn toggle didn't reach the processor");
        editButton (undo, "Auto Learn");
        require (autoLearn->getToggleState() && get (p, "roomChange") == 0,
                 "Undo Auto Learn must not generate a room reset");
        set (p, "autoLearn", 1);
        loadRoom (p);
        require (p.editorHistory.nextName (false).isEmpty() && p.editorHistory.nextName (true).isEmpty(),
                 "Project load failed to invalidate undo or redo");
        neuralTab->onClick();
        require (roomCaption->getText() == "Room learned", "Learned room caption missing");
        require (freezeRoom->isEnabled() && ! freezeRoom->getToggleState(), "Restored room was not available to freeze");
        freezeRoom->onClick();
        require (roomCaption->getText() == "Room locked", "Locked room caption missing");
        require (p.isRoomFrozen() && freezeRoom->getToggleState() && get (p, "autoLearn") == 1,
                 "Freeze should keep Auto Learn and correction enabled");
        spectralTab->onClick();
        require (freezeRoom->isVisible() && freezeRoom->isEnabled()
                 && ! freezeRoom->getBounds().intersects (bands->getBounds()), "Missing Spectral unlock");
        advancedSettings->setToggleState (false, juce::sendNotificationSync);
        require (freezeRoom->isVisible() && freezeRoom->isEnabled(), "Missing Simple unlock");
        advancedSettings->setToggleState (true, juce::sendNotificationSync);
        neuralTab->onClick();
        model->setSelectedItemIndex (0, juce::sendNotificationSync);
        require (editor->getHeight() == 540 && autoLearn->isVisible() && roomCaption->isVisible()
                 && freezeRoom->isVisible() && freezeRoom->isEnabled(), "Fast must show room controls");
        require (filter->getSelectedId() == 2 && get (p, "fastRoomQuality") == 1, "Fast did not start on Light");
        filter->setSelectedId (3, juce::sendNotificationSync);
        require (get (p, "fastRoomQuality") == 2 && get (p, "roomQuality") == 0,
                 "Fast filter edit changed Quality A");
        model->setSelectedId (1, juce::sendNotificationSync);
        require (filter->getSelectedId() == 1, "Quality A lost Standard when leaving Fast");
        model->setSelectedItemIndex (0, juce::sendNotificationSync);
        require (filter->getSelectedId() == 3, "Fast lost its manual Full choice");
        freezeRoom->onClick();
        require (! p.isRoomFrozen() && freezeRoom->isVisible(), "Fast could not release a room lock");
        spectralTab->onClick();
        require (editor->getHeight() == 540 && preset->isVisible(), "Fast lost its Spectral controls");
        neuralTab->onClick();
        require (editor->getHeight() == 540 && clean->getBounds() == cleanPosition, "Fast moved the knobs");
        model->setSelectedId (1, juce::sendNotificationSync);
        require (editor->getHeight() == 540 && ! p.isRoomFrozen() && p.hasRoomProfile(), "Releasing Freeze forgot the room");
        freezeRoom->onClick();
        resetMemory->onClick();
        require (! p.hasRoomProfile() && ! freezeRoom->getToggleState() && ! freezeRoom->isEnabled(),
                 "Reset did not clear the frozen room control");
        set (p, "roomChange", 0);
        for (int item : { 1, 2, 3 })
        {
            filter->setSelectedId (item, juce::sendNotificationSync);
            require (get (p, "roomQuality") == item - 1, "Room filter did not reach parameter");
        }
        require (warningText && modelNoticeTitle && modelNotice && ! modelNoticeTitle->isVisible() && ! modelNotice->isVisible(),
                 "Model D advice must start hidden");
        set (p, "mode", 1);
        require (model->getSelectedId() == 2 && ! modelNotice->isVisible(), "Host selection triggered the CPU advisory");
        for (int slot : { 2, 1, 3, 0 })
        {
            model->setSelectedId (dereverb::modelChoiceForSlot (slot) + 1, juce::sendNotificationSync);
            require (autoLearn->isVisible() && filter->isVisible(),
                     "Unexpected room controls for model");
            require (modelNotice->isVisible() == (slot == 3) && modelNoticeTitle->isVisible() == (slot == 3),
                     "CPU advisory should only appear for explicit Model D selection");
            if (slot == 3)
                require (modelNotice->getText().containsIgnoreCase ("offline")
                         && modelNotice->getText().contains ("GPU") == p.hasGpuAcceleration()
                         && modelNotice->getRight() <= undo->getX() && undo->isVisible() && ! warningText->isVisible(),
                         "Model D advice must match detected GPU availability and leave the edit controls visible");
        }
        model->setSelectedId (2, juce::sendNotificationSync);
        set (p, "mode", 0);
        require (! modelNotice->isVisible(), "Host change left stale Model D advice");
        set (p, "neuralBypass", 1);
        model->setSelectedId (2, juce::sendNotificationSync);
        require (! modelNotice->isVisible(), "Powered-off Neural stage displayed a CPU load warning");
        set (p, "neuralBypass", 0);
        set (p, "mode", 0);
        if (p.hasGpuAcceleration())
        {
            model->setSelectedId (2, juce::sendNotificationSync);
            require (saveRam && saveRam->isEnabled(), "Missing CPU memory option");
            saveRam->setToggleState (true, juce::sendNotificationSync);
            gpuEnable->setToggleState (true, juce::sendNotificationSync);
            require (! saveRam->isEnabled() && ! saveRam->getToggleState() && p.saveRam(), "GPU must hide the CPU preference without erasing it");
            require (p.isGpuRequested() && ! modelNotice->isVisible(), "Enabling GPU did not dismiss CPU advice");
            model->setSelectedId (1, juce::sendNotificationSync);
            model->setSelectedId (2, juce::sendNotificationSync);
            require (! modelNotice->isVisible(), "GPU selection triggered the CPU advisory");
            gpuEnable->setToggleState (false, juce::sendNotificationSync);
            require (saveRam->isEnabled() && saveRam->getToggleState(), "Missing CPU preference after GPU toggle");
            saveRam->setToggleState (false, juce::sendNotificationSync);
            require (! modelNotice->isVisible(), "GPU toggle revived stale Model D advice");
            model->setSelectedId (1, juce::sendNotificationSync);
        }
        require (advancedSettings->getButtonText() == "Advanced" && advancedSettings->getToggleState(),
                 "Advanced must keep its label when active");
        require (spectralTab->getButtonText() == "Spectral (off)", "Bypassed stage should show a parenthesized status");
        spectralTab->onClick();
        require (! filter->isVisible() && ! autoLearn->isVisible() && ! resetMemory->isVisible() && ! freezeRoom->isVisible(),
                 "Spectral tab must hide the neural room controls");
        require (tailTime->isVisible() && ! clean->isVisible(), "The spectral tab must show its own controls");
        {
            const juce::Slider::ScopedDragNotification drag (*tailTime);
            tailTime->setValue (750.0, juce::sendNotificationSync);
        }
        require (get (p, "spectralTailTime") == 750.0f, "Tail time control did not reach its parameter");
        editButton (undo, "Tail Time");
        require (get (p, "spectralTailTime") == 450.f, "Tail time undo failed");
        editButton (redo, "Tail Time");
        require (preset->getSelectedId() == 0 && tailTime->getAlpha() < 1.f, "Manual spectral edit or off state missing");
        preset->setSelectedId (1, juce::sendNotificationSync);
        require (get (p, "spectralTailTime") == 450.f && get (p, "spectralBypass") == 1.f
                 && get (p, "mode") == 0, "Spectral default changed routing or failed to restore values");
        const auto slot = p.spectralPresetFile (2);
        require (! slot.exists() && ! p.saveSpectralPreset (0), "Invalid or occupied temporary preset slot");
        set (p, "spectralStrength", 39.5f);
        set (p, "spectralTailTime", 875.0f);
        require (p.saveSpectralPreset (2) && slot.existsAsFile(), "Could not save spectral preset");
        neuralTab->onClick();
        set (p, "spectralStrength", 25.f);
        set (p, "spectralTailTime", 450.f);
        spectralTab->onClick();
        preset->setSelectedId (3, juce::sendNotificationSync);
        require (std::abs (get (p, "spectralStrength") - 39.5f) < 0.02f && get (p, "spectralTailTime") == 875.f
                 && get (p, "spectralBypass") == 1.f && get (p, "mode") == 0,
                 "User preset lost precision or changed unrelated controls");
        editButton (undo, "Spectral preset");
        require (get (p, "spectralStrength") == 25 && get (p, "spectralTailTime") == 450
                 && preset->getSelectedId() != 3, "Spectral preset did not undo both parameters");
        editButton (redo, "Spectral preset");
        require (std::abs (get (p, "spectralStrength") - 39.5f) < 0.02f && get (p, "spectralTailTime") == 875
                 && preset->getSelectedId() == 3, "Spectral preset redo did not restore both parameters");
        require (slot.deleteFile(), "Cannot remove temporary test preset");
        preset->setSelectedId (1, juce::sendNotificationSync);
        neuralTab->onClick();
        require (bands->isVisible() && bands->getToggleState(), "Tabs hid the Bands panel");
        require (editor->getWidth() > 640 && get (p, "bandLow") == 100.0f && get (p, "bandHighHz") == 3000.0f,
                 "Opening the spectrum did not expand the editor or changed the band parameters");
        juce::Component* spectrum = nullptr;
        for (auto* component : canvas->getChildren())
            if (component->getName() == "Per-band strength") spectrum = component;
        require (spectrum != nullptr, "Could not find the spectrum view");
        require (spectrum->isVisible() && history->isVisible() && p.history.beginBlock (48000, true)
                 && ! spectrum->getBounds().intersects (history->getBounds()), "History and Bands must coexist");
        if (argc == 1) checkSpectrum (dynamic_cast<SpectrumPanel&> (*spectrum), p.spectrum);
        const auto mouse = [spectrum] (juce::Point<float> point, int modifier, int clicks = 1)
        {
            const auto time = juce::Time::getCurrentTime();
            return juce::MouseEvent (juce::Desktop::getInstance().getMainMouseSource(), point, modifier,
                                     0.f, 0.f, 0.f, 0.f, 0.f, spectrum, spectrum, time, point, time, clicks, false);
        };
        constexpr juce::Point<float> lowLine { 96.0f, 76.0f };
        constexpr juce::Point<float> lowCrossover { 198.0f, 225.0f };
        constexpr auto left = juce::ModifierKeys::leftButtonModifier;
        constexpr auto right = juce::ModifierKeys::rightButtonModifier;
        spectrum->mouseMove (mouse (lowLine, 0));
        require (spectrum->getMouseCursor() == juce::MouseCursor (juce::MouseCursor::UpDownResizeCursor),
                 "Band line did not show a vertical drag cursor");
        spectrum->mouseDown (mouse (lowLine, left));
        spectrum->mouseDrag (mouse ({ lowLine.x, 215.0f }, left));
        spectrum->mouseUp (mouse ({ lowLine.x, 215.0f }, 0));
        require (get (p, "bandLow") > 0.0f && get (p, "bandLow") < 100.0f,
                 "Dragging the low line did not change its strength");
        const auto dragged = get (p, "bandLow");
        editButton (undo, "Low Strength");
        require (get (p, "bandLow") == 100, "Band drag undo failed");
        editButton (redo, "Low Strength");
        require (get (p, "bandLow") == dragged, "Band drag redo failed");
        spectrum->mouseDown (mouse ({ lowLine.x, 215.0f }, left, 2));
        require (get (p, "bandLow") == 100.0f, "Double-click did not reset the low strength");
        spectrum->mouseMove (mouse (lowCrossover, 0));
        require (spectrum->getMouseCursor() == juce::MouseCursor (juce::MouseCursor::LeftRightResizeCursor),
                 "Crossover did not show a horizontal drag cursor");
        spectrum->mouseDown (mouse (lowCrossover, right));
        juce::TextEditor* entry = nullptr;
        for (auto* component : spectrum->getChildren())
            if (auto* text = dynamic_cast<juce::TextEditor*> (component)) entry = text;
        require (entry && entry->isVisible(), "Right-click did not show precise crossover entry");
        entry->setText ("470", false);
        entry->onReturnKey();
        require (get (p, "bandLowHz") == 470.0f && ! entry->isVisible(), "Exact crossover entry did not commit");
        spectrum->mouseDown (mouse ({ 217.0f, lowCrossover.y }, left, 2));
        require (get (p, "bandLowHz") == 350.0f, "Double-click did not reset the low crossover");
        juce::Label* lowField = nullptr;
        for (auto* component : spectrum->getChildren())
            if (component->getName() == "Low/Mid crossover") lowField = dynamic_cast<juce::Label*> (component);
        require (lowField && lowField->isEditable() && lowField->getText() == "350 Hz",
                 "The footer crossover field did not follow the reset");
        lowField->setText ("625", juce::sendNotificationSync);
        require (get (p, "bandLowHz") == 625.0f && lowField->getText() == "625 Hz",
                 "Editing the footer crossover did not update its parameter");
        editButton (undo, "Low/Mid Crossover");
        require (lowField->getText() == "350 Hz", "Crossover edit did not undo");
        editButton (redo, "Low/Mid Crossover");
        set (p, "bandLow", 65);
        set (p, "bandMid", 35);
        set (p, "bandHigh", 85);
        set (p, "bandHighHz", 4000);
        juce::TextButton* resetBands = nullptr;
        for (auto* child : spectrum->getChildren())
            if (auto* button = dynamic_cast<juce::TextButton*> (child); button && button->getButtonText() == "Reset")
                resetBands = button;
        require (resetBands != nullptr, "Missing reset bands");
        resetBands->onClick();
        resetBands->onClick(); // A no-op must not consume a step.
        editButton (undo, "Reset bands");
        require (get (p, "bandLow") == 65 && get (p, "bandMid") == 35 && get (p, "bandHigh") == 85
                 && get (p, "bandHighHz") == 4000 && lowField->getText() == "625 Hz",
                 "Undo did not restore all five band parameters in one step");
        editButton (redo, "Reset bands");
        require (get (p, "bandLow") == 100 && get (p, "bandMid") == 100 && get (p, "bandHigh") == 100
                 && get (p, "bandHighHz") == 3000 && lowField->getText() == "350 Hz",
                 "Redo did not reset the five band parameters");

        bands->setToggleState (false, juce::sendNotificationSync);
        require (editor->getWidth() == 640, "Closing the spectrum did not restore the editor width");
        spectralTab->onClick();
        neuralTab->onClick();
        require (! bands->getToggleState() && editor->getWidth() == 640, "Switching tabs reopened Bands");
        settings->setToggleState (true, juce::sendNotificationSync);
        require (settingsPopover->isVisible() && settingsPopover->isParentOf (safeMode)
                 && settingsPopover->isParentOf (debugEnable) && settingsPopover->isParentOf (showDebugLog)
                 && editor->getLocalBounds().contains (settingsPopover->getBounds()), "Settings popover did not open inside the editor");
        require (gpuEnable->isVisible() == p.hasGpuAcceleration(), "GPU button visibility disagrees with discovery");
        diagnostics->onClick();
        require (save && settingsPopover->isParentOf (save) && save->getBottom() < safeMode->getY()
                 && (! gpuEnable->isVisible() || save->getY() > gpuEnable->getBottom())
                 && save->getBottom() < debugEnable->getY() && ! save->getMouseClickGrabsKeyboardFocus(),
                 "Save settings must be below the processing controls and above logging");
        require (runtime && settingsPopover->isParentOf (runtime)
                 && runtime->getBottom() < asyncMode->getY() && runtime->getText() == dereverb::cpuRuntimeName (p.cpuRuntime())
                 && runtime->isEnabled() == dereverb::hasOpenVinoCpu, "CPU runtime control is missing or out of sync");
        require (threads && settingsPopover->isParentOf (threads) && runtime->getBottom() < threads->getY()
                 && threads->getBottom() < zoom->getY() && threads->getNumItems() == p.maxCpuThreads()
                 && threads->getSelectedId() == 1 && ! p.parameters.getParameter ("cpuThreads"),
                 "Missing or invalid CPU threads menu");
        for (int i = 1; i <= p.maxCpuThreads(); ++i)
            require (threads->getItemId (i - 1) == i, "Missing CPU thread count");
        const auto count = juce::jmin (6, p.maxCpuThreads());
        threads->setSelectedId (count, juce::sendNotificationSync);
        require (p.cpuThreads() == count, "CPU threads menu did not update the processor");
        runtime->setSelectedItemIndex (runtime->getNumItems() - 1, juce::sendNotificationSync);
        require (p.cpuRuntime() == dereverb::CpuRuntime::onnxRuntime, "CPU runtime menu did not select ONNX Runtime");
        require (saveRam && settingsPopover->isParentOf (saveRam) && saveRam->isEnabled()
                 && ! saveRam->getToggleState() && ! saveRam->getMouseClickGrabsKeyboardFocus()
                 && saveRam->getY() > threads->getBottom() && saveRam->getBottom() < zoom->getY()
                 && (! gpuEnable->isVisible() || ! gpuEnable->getBounds().intersects (saveRam->getBounds())),
                 "Missing or overlapping RAM-saving mode button");
        saveRam->setToggleState (true, juce::sendNotificationSync);
        require (p.saveRam(), "Save RAM did not reach the processor");
        if (dereverb::hasOpenVinoCpu)
        {
            runtime->setSelectedItemIndex (0, juce::sendNotificationSync);
            require (! saveRam->getToggleState(), "Save RAM leaked to OpenVINO");
            runtime->setSelectedItemIndex (1, juce::sendNotificationSync);
            require (saveRam->getToggleState(), "ONNX option not restored");
        }
        juce::HyperlinkButton* licenses = nullptr;
        juce::Label* hint = nullptr;
        for (auto* child : settingsPopover->getChildren())
        {
            if (child->getName() == "Licenses & credits") licenses = dynamic_cast<juce::HyperlinkButton*> (child);
            if (auto* label = dynamic_cast<juce::Label*> (child))
                if (label->getText().contains ("restrictions")) hint = label;
        }
        require (licenses && licenses->getURL().isEmpty()
                 && licenses->getMouseCursor() == juce::MouseCursor (juce::MouseCursor::PointingHandCursor)
                 && hint && hint->getY() > debugEnable->getBottom()
                 && ! licenses->getBounds().intersects (hint->getBounds())
                 && settingsPopover->getLocalBounds().contains (licenses->getBounds()),
                 "Model terms must fit below the settings controls");
        const auto beforeReading = p.parameters.copyState();
        licenses->onClick();
        juce::Component* notices = nullptr;
        for (auto* child : canvas->getChildren())
            if (child->getName() == "Licenses & credits") notices = child;
        require (notices && notices->isVisible() && ! settingsPopover->isVisible()
                 && editor->getLocalBounds().contains (notices->getBounds())
                 && ! notices->getBounds().intersects (settings->getBounds()),
                 "The offline notices should replace settings and leave the gear accessible");
        juce::TextEditor* reader = nullptr;
        juce::ComboBox* selector = nullptr;
        juce::TextButton *back = nullptr, *terms = nullptr, *contact = nullptr;
        for (auto* child : notices->getChildren())
        {
            if (auto* control = dynamic_cast<juce::TextEditor*> (child)) reader = control;
            if (auto* control = dynamic_cast<juce::ComboBox*> (child)) selector = control;
            if (child->getName() == "Back") back = dynamic_cast<juce::TextButton*> (child);
            if (child->getName() == "OpenRAIL terms") terms = dynamic_cast<juce::TextButton*> (child);
            if (child->getName() == "Copyright concerns") contact = dynamic_cast<juce::TextButton*> (child);
        }
        require (reader && reader->isReadOnly() && selector && back && terms && contact
                 && reader->getText().contains ("You must comply with Section 2")
                 && reader->getText().contains ("NUS-48E") && reader->getText().contains ("OpenAIR"),
                 "Default notice must include terms and credits for voices and rooms");
        require (notices->keyPressed (juce::KeyPress (juce::KeyPress::pageDownKey))
                 && reader->getCaretPosition() > 0
                 && notices->keyPressed (juce::KeyPress (juce::KeyPress::homeKey))
                 && reader->getCaretPosition() == 0, "Offline notices must support keyboard navigation");
        terms->onClick();
        require (reader->getText().contains ("2. Use Restrictions") && reader->getText().contains ("11. To generate")
                 && reader->getText().contains ("3. Distribution and flow-down")
                 && reader->getText().contains ("4. Disclaimer"), "Missing sections of the Dialogs license");
        contact->onClick();
        require (reader->getText().contains ("contact me through the channel"), "No copyright contact information");
        require (selector->getNumItems() >= 13, "Missing license documents");
        for (int i = 0; i < selector->getNumItems(); ++i)
        {
            selector->setSelectedItemIndex (i, juce::sendNotificationSync);
            require (reader->getText().length() > 150 && reader->getCaretPosition() == 0
                     && reader->getCaretRectangleForCharIndex (0).getY() >= 0,
                     "Embedded license missing or failed to scroll to the top");
        }
        back->onClick();
        require (settingsPopover->isVisible() && ! notices->isVisible(), "Back must return to settings");
        licenses->onClick();
        require (selector->getSelectedId() == 1 && editor->keyPressed (juce::KeyPress (juce::KeyPress::escapeKey))
                 && settingsPopover->isVisible() && ! notices->isVisible(), "Escape must return to settings");
        licenses->onClick();
        settings->setToggleState (false, juce::sendNotificationSync);
        require (! notices->isVisible() && ! settingsPopover->isVisible()
                 && beforeReading.isEquivalentTo (p.parameters.copyState()), "Reading notices changed processor state");
        settings->setToggleState (true, juce::sendNotificationSync);
        require (editor->keyPressed (juce::KeyPress (juce::KeyPress::escapeKey)) && ! settingsPopover->isVisible(),
                 "Escape must dismiss the settings popover");
        settings->setToggleState (true, juce::sendNotificationSync);
        require (! gpuEnable->getToggleState() && ! p.isGpuRequested(), "Opening the editor activated GPU inference");
        require (p.parameters.getParameter("gpu") == nullptr, "GPU opt-in must not be restored or automated");
        if (! asyncMode->isVisible()) diagnostics->onClick();
        require (! asyncMode->getToggleState() && get (p, "syncMode") == 1.f, "Async mode must default off");
        require (! safeMode->isEnabled(), "Safe mode must be inactive in Sync");
        for (auto* button : { advancedSettings, asyncMode, safeMode, gpuEnable, debugEnable, showDebugLog })
            require (! button->getMouseClickGrabsKeyboardFocus(), "Mouse clicks must not leave the keyboard focus outline");
        asyncMode->setToggleState (true, juce::sendNotificationSync);
        require (get (p, "syncMode") == 0.f && safeMode->isEnabled(), "Turning on Async must enable the worker and its reserve control");
        require (! safeMode->getToggleState(), "Safe mode control must default off");
        safeMode->setToggleState (true, juce::sendNotificationSync);
        require (get (p, "safeMode") == 1.f, "Safe mode control did not reach its saved parameter");
        require (! defaults.getFile().exists(), "Settings changed the local defaults without a click");
        model->setSelectedItemIndex (2, juce::sendNotificationSync);
        filter->setSelectedItemIndex (1, juce::sendNotificationSync);
        autoLearn->setToggleState (false, juce::sendNotificationSync);
        zoom->setSelectedId (125, juce::sendNotificationSync);
        save->onClick();
        {
            const auto fresh = std::make_unique<DeReverbProcessor> (defaults.getFile());
            require (fresh->editorScale == 125 && fresh->isAdvancedView(), "Scale and mode were not saved as local defaults");
            zoom->setSelectedId (100, juce::sendNotificationSync);
            require (fresh->saveRam() == p.saveRam() && fresh->cpuRuntime() == p.cpuRuntime() && fresh->cpuThreads() == p.cpuThreads()
                     && get (*fresh, "syncMode") < .5f && get (*fresh, "safeMode") >= .5f,
                     "Save settings failed to seed a new instance");
            require (juce::roundToInt (get (*fresh, "mode")) == dereverb::modelChoiceForSlot (1)
                     && juce::roundToInt (get (*fresh, "roomQuality")) == 1 && get (*fresh, "autoLearn") < .5f,
                     "Save settings missed the alternate Wide model, Light filter or Auto Learn switch");
            model->setSelectedItemIndex (1, juce::sendNotificationSync);
            autoLearn->setToggleState (true, juce::sendNotificationSync);
            filter->setSelectedItemIndex (2, juce::sendNotificationSync);
        }
        runtime->setSelectedItemIndex (0, juce::sendNotificationSync);
        if (dereverb::hasOpenVinoCpu)
            require (save->getButtonText() == "Save settings", "A later change left a stale save confirmation");
        set (p, "safeMode", 0.f);
        require (! safeMode->getToggleState(), "Safe mode state did not update its control");
        advancedSettings->setToggleState (false, juce::sendNotificationSync);
        require (editor->getWidth() == 640 && editor->getHeight() == 492 && settings->isVisible() && ! settingsPopover->isVisible(),
                 "Closing Advanced settings must also close the popover");
        advancedSettings->setToggleState (true, juce::sendNotificationSync);
        require (bands->getToggleState() && spectrum->isVisible() && editor->getWidth() == 1144,
                 "Re-entering Advanced did not reopen Bands");
        advancedSettings->setToggleState (false, juce::sendNotificationSync);
        require (get (p, "syncMode") == 0.f && get (p, "safeMode") == 0.f && ! p.isGpuRequested(),
                 "Closing the panel changed processing settings");
        asyncMode->setToggleState (false, juce::sendNotificationSync);
        require (get (p, "syncMode") == 1.f && ! safeMode->isEnabled(), "Turning off Async must restore synchronous processing");
        set (p, "syncMode", 0.f);
        require (asyncMode->getToggleState() && safeMode->isEnabled(), "An existing async project must show Async mode enabled");
        set (p, "syncMode", 1.f);
        require (! asyncMode->getToggleState() && ! safeMode->isEnabled(), "An existing sync project must show Async mode disabled");
        require (warningText && warningLamp && ! warningText->isVisible() && ! warningLamp->isVisible(),
                 "Load warning should exist and be hidden before any missed deadlines");
        require (warningText->getText().contains ("deadline missed") && warningText->getText().contains ("audio buffer"),
                 "Load warning must explain what happened and its possible cause");
        for (auto* slider : { clean, reverb })
        {
            require (slider->getSliderStyle() == juce::Slider::RotaryHorizontalVerticalDrag, "Expected rotary level dial");
            require (slider->getMinimum() == -60 && slider->getMaximum() == 6 && std::abs (slider->getValue()) < 1e-5, "Wrong dial range/default");
            require (std::abs (slider->valueToProportionOfLength (0) - 0.5) < 1e-9, "Unity must be halfway round dial");
            require (slider->proportionOfLengthToValue (0) == -60 && std::abs (slider->proportionOfLengthToValue (1) - 6) < 1e-9, "Wrong dial endpoints");
            require (std::abs (slider->proportionOfLengthToValue (0.25) + 6.020599913) < 1e-6, "Lower dial taper is not logarithmic in dB");
            require (slider->getDoubleClickReturnValue() == 0, "Double click must restore unity");
        }
        require (! cleanMute->getToggleState() && reverbMute->getToggleState(), "Wrong default enabled stems");
        require (get (p, "cleanLevel") == 0 && get (p, "reverbLevel") == 0, "Enable flags must not be encoded as level changes");
        auto* level = p.parameters.getParameter ("cleanLevel");
        require (level->convertFrom0to1 (level->getValueForText (juce::String::fromUTF8 ("−∞"))) == -60,
                 "Infinity text must parse as mute");
        constexpr int fast = 3;
        require (model->getSelectedId() == 1 && get (p, "mode") == 0.f, "Editor must initially select Quality");
        require (model->getNumItems() == 4 && model->getItemText (2) == "Quality B"
                 && model->getItemText (3) == "Maximum (very slow)", "Missing Wide alternate or Best");
        require (model->getItemText (0) == (fast == 3 ? "Fast" : "Model A - Fast") && model->getItemText (1) == (fast == 3 ? "Quality A" : "Model B - Quality"),
                 "Current model labels/order changed");
        auto& modelParameter = *p.parameters.getParameter ("mode");
        const auto modelAValue = modelParameter.convertTo0to1 (static_cast<float>(fast));
        model->setSelectedId(fast + 1,juce::sendNotificationSync);
        require(get(p,"mode")==fast && modelParameter.getValue()==modelAValue,"Model A selection changed");
        model->setSelectedId(1,juce::sendNotificationSync);
        require(get(p,"mode")==0,"Model B endpoint changed");
        modelParameter.setValueNotifyingHost (modelAValue);
        require(model->getSelectedId()==fast + 1,"Model parameter did not update editor");
        auto editable = [] (juce::Slider* dial)
        {
            for (auto* child : dial->getChildren())
                if (auto* field = dynamic_cast<juce::Label*> (child)) return field->isEditable();
            throw std::runtime_error ("Missing dial text field");
        };
        require (clean->isEnabled() && editable (clean) && ! reverb->isEnabled() && ! editable (reverb),
                 "Default mute must lock only the extracted level and its text field");
        set (p, "reverbLevel", -9);
        const auto now = juce::Time::getCurrentTime();
        const juce::MouseEvent event (juce::Desktop::getInstance().getMainMouseSource(), { 60.f, 60.f },
            {}, 0.f, 0.f, 0.f, 0.f, 0.f, reverb, reverb, now, { 60.f, 60.f }, now, 2, false);
        auto* dial = static_cast<juce::Component*> (reverb);
        dial->mouseDoubleClick (event);
        dial->mouseWheelMove (event, { 0.f, 1.f, false, false, false });
        require (std::abs (reverb->getValue() + 9) < 1e-5 && get (p, "reverbLevel") == -9,
                 "Muted dial ignored automation or accepted a mouse edit");
        reverbMute->setToggleState (false, juce::sendNotificationSync);
        cleanMute->setToggleState (true, juce::sendNotificationSync);
        require (get (p, "cleanEnabled") == 0 && get (p, "reverbEnabled") == 1, "Enable controls did not reach processor");
        require (get (p, "reverbLevel") == -9 && reverb->isEnabled() && editable (reverb)
                 && ! clean->isEnabled() && ! editable (clean), "Unmute lost automation or locked the wrong stem");
        reverb->setValue (-6, juce::sendNotificationSync);
        require (get (p, "reverbLevel") == -6, "Unmuted level did not resume editing");
        set (p, "reverbEnabled", 0);
        require (reverbMute->getToggleState() && ! reverb->isEnabled() && ! editable (reverb) && get (p, "reverbLevel") == -6, "Host mute automation must preserve level");
        set (p, "cleanEnabled", 1);
        set (p, "reverbLevel", 0);
        require (std::abs (reverb->getValue()) < 1e-5 && ! cleanMute->getToggleState() && clean->isEnabled() && editable (clean), "Host controls did not update editor");
        juce::MemoryBlock saved;
        p.getStateInformation (saved);
        DeReverbProcessor resumed;
        resumed.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
        require (get (resumed, "mode") == get(p,"mode") && get (resumed, "cleanEnabled") == 1 && get (resumed, "reverbEnabled") == 0
                 && get (resumed, "cleanLevel") == 0 && get (resumed, "reverbLevel") == 0, "New controls did not round-trip");
        auto legacy = p.parameters.copyState();
        for (const auto* id : { "cleanEnabled", "reverbEnabled" }) legacy.removeChild (legacy.getChildWithProperty ("id", id), nullptr);
        legacy.getChildWithProperty ("id", "cleanLevel").setProperty ("value", -60.f, nullptr);
        legacy.getChildWithProperty ("id", "reverbLevel").setProperty ("value", 0.f, nullptr);
        legacy.getChildWithProperty ("id", "mode").setProperty ("value", 0.f, nullptr);
        juce::ValueTree removed ("PARAM");
        removed.setProperty ("id", "chainMix", nullptr);
        removed.setProperty ("value", 0.f, nullptr);
        legacy.appendChild (removed, nullptr);
        restore (resumed, legacy);
        require (! resumed.parameters.copyState().getChildWithProperty ("id", "chainMix").isValid(),
                 "Loading an old preset restored a removed parameter");
        require (get (resumed, "cleanEnabled") == 0 && get (resumed, "reverbEnabled") == 1
                 && get (resumed, "cleanLevel") == 0 && get (resumed, "reverbLevel") == 0 && get (resumed, "mode") == 0,
                 "Legacy delta-only state must migrate without reconstructing dry audio or changing the selected model");
        if (argc == 1)
        {
            const auto checkInfo = [&] (const char* top, const char* delay, int samples, double rate = 48000)
            {
                p.prepareToPlay (rate, 512);
                const auto expected = juce::String ("Latency: ") + delay;
                // JUCE posts timer updates asynchronously. Wait for the next
                // displayed change, including the 96 kHz case with identical PDC.
                for (int i = 0; i < 50; ++i)
                {
                    juce::Thread::sleep (10);
                    juce::Timer::callPendingTimersSynchronously();
                    if (cost->getText() == top && latency->getText() == expected) break;
                }
                require (p.isReady() && p.getLatencySamples() == samples, "Unexpected host latency");
                if (cost->getText() != top || latency->getText() != expected)
                    throw std::runtime_error (("Expected " + juce::String (top) + ", " + expected
                                               + ", got " + cost->getText() + ", " + latency->getText()).toStdString());
                require (latency->getTooltip() == cost->getTooltip()
                         && latency->getTooltip().contains (juce::String (samples) + " samples")
                         && cost->getBounds().getUnion (latency->getBounds()).getHeight() == 32,
                         "Model indicator tooltip or height disagrees with host latency or layout");
            };
            set (p, "neuralBypass", 0);
            set (p, "spectralBypass", 1);
            set (p, "mode", 0);
            p.prepareToPlay (1000., 512);
            for (int i = 0; i < 50 && cost->getText() != "Setup failed"; ++i)
            {
                juce::Thread::sleep (10);
                juce::Timer::callPendingTimersSynchronously();
            }
            require (! p.isReady() && cost->getText() == "Setup failed" && latency->getText() == "Passing dry"
                     && cost->getTooltip().contains ("Unsupported session rate"),
                     "Failed preparation looked like normal processing");
            checkInfo ("Medium CPU", "171 ms", 8192);
            require (p.modelLatencyMs() == std::array<int, 4> { 171, 1067, 171, 85 }, "Unexpected model menu latency");
            set (p, "syncMode", 0);
            checkInfo ("Medium CPU", "203 ms", 9728);
            set (p, "safeMode", 1);
            checkInfo ("Medium CPU", "416 ms", 19968);
            set (p, "syncMode", 1);
            set (p, "mode", 3);
            checkInfo ("Low CPU", "85 ms", 4096);
            set (p, "mode", 1);
            checkInfo ("Very high CPU", "1,067 ms", 51200);
            set (p, "mode", 2);
            set (p, "spectralBypass", 0);
            set (p, "spectralLiveBypass", 1);
            checkInfo ("Medium CPU", "213 ms", 10240);
            set (p, "neuralBypass", 1);
            checkInfo ("Neural off", "43 ms", 2048);
            checkInfo ("Neural off", "21 ms", 2048, 96000);
            set (p, "spectralBypass", 1);
            checkInfo ("Neural off", "0 ms", 0);
            require (p.modelLatencyMs()[0] == -1, "Neural off showed stale menu estimates");
            set (p, "neuralBypass", 0);
            set (p, "spectralBypass", 0);
            set (p, "syncMode", 0);
            for (double rate : { 44100., 48000., 96000. })
            {
                p.prepareToPlay (rate, 1024);
                const auto estimates = p.modelLatencyMs();
                for (int choice : { 3, 1, 0, 2 })
                {
                    set (p, "mode", float (choice));
                    p.prepareToPlay (rate, 1024);
                    require (p.isReady() && estimates[static_cast<size_t> (choice)] ==
                            juce::roundToInt (1000. * p.getLatencySamples() / rate),
                            "Model menu prediction disagrees with actual resampled or buffered latency");
                }
            }
        }
        if (argc > 1)
        {
            set (p, "mode", 0);
            if (argc > 2)
            {
                const auto view = juce::String (argv[2]);
                const bool showNotices = view == "--licenses" || view == "--openrail";
                if (view == "--large") set (p, "mode", 1);
                if (view == "--alternate") { set (p, "mode", 2); set (p, "roomQuality", 0); }
                if (view == "--advanced" || view == "--large" || view == "--best" || view == "--best-elapsed" || view == "--alternate" || view == "--bands" || view == "--settings" || view == "--spectral" || showNotices)
                    advancedSettings->setToggleState (true, juce::sendNotificationSync);
                if (view == "--paused" || view == "--history" || view == "--advanced" || view == "--spectral-on" || view == "--live")
                {
                    require (p.history.beginBlock (48000, true), "History feed is inactive");
                    // Illustrative envelope for visual QA, including quiet tails.
                    float tail = 0;
                    for (int i = 0; i < 192000; ++i)
                    {
                        const float t = float (i) / 48000.f;
                        const float env = std::max (0.f, std::sin (7.f * t) + 0.3f)
                                        * (0.25f + 0.20f * std::sin (51.f * t));
                        tail = std::max (tail * 0.9998f, env * 0.27f);
                        const float voice = env * std::sin (800.f * t);
                        p.history.write (voice + tail * std::sin (550.f * t), voice);
                        p.history.finishSample();
                    }
                }
                if (view == "--live")
                {
                    advancedSettings->setToggleState (true, juce::sendNotificationSync);
                    sPower->setToggleState (false, juce::sendNotificationSync);
                    nLive->setToggleState (true, juce::sendNotificationSync);
                }
                if (view == "--diagnostics")
                {
                    settings->setToggleState (true, juce::sendNotificationSync);
                    diagnostics->onClick();
                }
                if (view == "--bands") bands->setToggleState (true, juce::sendNotificationSync);
                if (view == "--settings" || view == "--settings-simple")
                {
                    p.setRateAndBufferSizeDetails (48000, 512);
                    p.prepareToPlay (48000, 512);
                }
                if (view == "--settings" || view == "--settings-simple" || showNotices) settings->setToggleState (true, juce::sendNotificationSync);
                if (view == "--best" || view == "--best-simple" || view == "--best-elapsed")
                {
                    model->setSelectedId (2, juce::sendNotificationSync);
                    require (modelNotice->isVisible(), "Missing Model D selection notice");
                    std::cout << "Model D advice: " << modelNotice->getText() << std::endl;
                    if (view == "--best-elapsed")
                    {
                        juce::Thread::sleep (10100);
                        juce::Timer::callPendingTimersSynchronously();
                        require (! modelNotice->isVisible() && ! modelNoticeTitle->isVisible(),
                                 "Model D advice did not expire after ten seconds");
                    }
                }
                if (view == "--frozen" || view == "--fast-locked")
                {
                    loadRoom (p);
                    advancedSettings->setToggleState (true, juce::sendNotificationSync);
                    neuralTab->onClick();
                    freezeRoom->onClick();
                    if (view == "--fast-locked") model->setSelectedItemIndex (0, juce::sendNotificationSync);
                }
                if (view == "--fast-advanced")
                {
                    advancedSettings->setToggleState (true, juce::sendNotificationSync);
                    neuralTab->onClick();
                    model->setSelectedItemIndex (0, juce::sendNotificationSync);
                }
                if (showNotices) licenses->onClick();
                if (view == "--openrail") terms->onClick();
                if (view == "--spectral" || view == "--spectral-on")
                {
                    advancedSettings->setToggleState (true, juce::sendNotificationSync);
                    spectralTab->onClick();
                    if (view == "--spectral-on") set (p, "spectralBypass", 0);
                }
                if (view == "--zoom") zoom->setSelectedId (150, juce::sendNotificationSync);
                if (view == "--fast") model->setSelectedItemIndex (0, juce::sendNotificationSync);
                if (view == "--delta") clickDelta (0);
                if (view == "--bypass") bypass->setToggleState (true, juce::sendNotificationSync);
            }
            p.setRateAndBufferSizeDetails (48000, 512);
            p.prepareToPlay (48000, 512);
            if (argc > 2 && juce::String (argv[2]) == "--learning")
            {
                p.setNonRealtime (true);
                juce::MidiBuffer midi;
                juce::AudioBuffer<float> audio (2, 512);
                for (int block = 0; block < 264; ++block)
                {
                    for (int i = 0; i < 512; ++i)
                    {
                        const auto t = (block * 512 + i) / 48000.f;
                        audio.setSample (0, i, 0.1f * std::sin (1100.f * t) * std::sin (9.f * t));
                    }
                    audio.copyFrom (1, 0, audio, 0, 0, 512);
                    p.processBlock (audio, midi);
                }
                require (p.roomProgress() > 0 && p.roomProgress() < 100, "Missing first-fit room progress");
            }
            if (argc > 2 && juce::String (argv[2]) == "--gpu-active")
            {
                require (p.hasGpuAcceleration(), "No GPU available for preview");
                p.setGpuEnabled (true);
                for (int i = 0; i < 3000 && p.isGpuLoading(); ++i) juce::Thread::sleep (10);
                require (! p.hasGpuFailed() && ! p.isGpuLoading(), "GPU preview failed to initialize");
            }
            // Illustrative meter readings for visual QA, not a model render.
            const auto preview = argc > 2 ? juce::String (argv[2]) : juce::String();
            p.levelMeters.publish ({ 0.25f, 0.15f, 0.065f });
            if (preview == "--advanced" || preview == "--spectral-on")
            {
                // A repeatable spectrum with both coincident and separated traces.
                require (p.spectrum.beginBlock (48000, 1, true), "Spectrum preview is inactive");
                juce::Random rng (73);
                float tail = 0.f;
                for (int i = 0; i < dereverb::SpectrumFeed::fftSize; ++i)
                {
                    const float t = float (i) / 48000.f;
                    const float signal = .18f * std::sin (890.f * t) + .09f * std::sin (1780.f * t)
                                       + .06f * std::sin (3550.f * t) + .035f * (rng.nextFloat() - .5f);
                    tail = .92f * tail + .08f * (rng.nextFloat() - .5f);
                    p.spectrum.write (0, signal + tail, signal);
                    p.spectrum.finishSample();
                }
            }
            juce::Thread::sleep (45);
            juce::Timer::callPendingTimersSynchronously();
            // History refreshes every other meter tick.
            juce::Thread::sleep (45);
            juce::Timer::callPendingTimersSynchronously();
            if (argc > 2 && juce::String (argv[2]) == "--paused") pause->onClick();
            if (argc > 2)
            {
                const auto view = juce::String (argv[2]);
                if (view == "--hover-delta") delta->setState (juce::Button::buttonOver);
                if (view == "--hover-bypass") bypass->setState (juce::Button::buttonOver);
                if (view == "--hover-settings") settings->setState (juce::Button::buttonOver);
            }
            if (preview == "--learning")
                require (roomCaption->getText().contains (juce::String (p.roomProgress()) + "%"),
                         "Room progress did not reach the editor");
            juce::Component* target = editor.get();
            if (preview == "--menu")
            {
                model->showPopup();
                target = juce::Component::getCurrentlyModalComponent();
                require (target && target->getWidth() >= 326 && target->getHeight() >= 160, "Clipped model popup");
            }
            const auto image = target->createComponentSnapshot (target->getLocalBounds(), true, 2.0f);
            if (preview == "--menu") model->hidePopup();
            const juce::File file { juce::String (argv[1]) };
            auto stream = file.createOutputStream();
            require (stream != nullptr, "Cannot create preview");
            stream->setPosition (0); stream->truncate();
            require (juce::PNGImageFormat().writeImageToStream (image, *stream), "Cannot encode preview");
        }
        if (argc == 1)
        {
            cleanMute->setToggleState (true, juce::sendNotificationSync);
            require (resumed.editorHistory.nextName (false).isEmpty(), "History leaked to another instance");
            editor.reset (nullptr);
            editor.reset (p.createEditor());
            require (p.editorHistory.nextName (false) == "Clean Voice mute" && p.editorHistory.apply (false)
                     && get (p, "cleanEnabled") == 1, "Editor reopen lost per-instance undo");
        }
        editor.reset();
        require (! p.levelMeters.isActive(), "Editor left metering active after close");
        std::cout << "PASS: editor, Delta tap and hold, mute automation, scale, presets, models, room controls and state migration\n";
    }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
