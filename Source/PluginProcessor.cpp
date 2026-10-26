#include "PluginProcessor.h"
#include <DeReverbModel.h>
#include "SelectableBackend.h"
#if DEREVERB_FASTENHANCER_PROTOTYPE
#include "FastEnhancerModelFactory.h"
#endif
#if DEREVERB_UVR_PROTOTYPE
#include <DeReverbUvrModel.h>
#include "UvrModelFactory.h"
#endif

namespace
{
class Editor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (DeReverbProcessor& p) : AudioProcessorEditor (p), owner (p)
    {
        title.setText ("DeReverb", juce::dontSendNotification);
        title.setFont (juce::Font (juce::FontOptions (30.0f, juce::Font::bold)));
        subtitle.setText ("SPEECH CLEANUP  /  CPU PROTOTYPE", juce::dontSendNotification);
        subtitle.setColour (juce::Label::textColourId, juce::Colour (0xff9caebf));
#if DEREVERB_FASTENHANCER_PROTOTYPE
        description.setText ("FastEnhancer / 48 kHz / CPU / v0.8.2", juce::dontSendNotification);
#elif DEREVERB_UVR_PROTOTYPE
        description.setText (juce::String ("UVR / ") + dereverb::uvrRuntimeName() + " / v0.7", juce::dontSendNotification);
#else
        description.setText ("DPDFNet / CPU prototype", juce::dontSendNotification);
#endif
        strengthLabel.setText ("Strength", juce::dontSendNotification);
        cleanLabel.setText ("Clean level", juce::dontSendNotification);
        reverbLabel.setText ("Reverb level", juce::dontSendNotification);
        clean.setSliderStyle (juce::Slider::LinearHorizontal);
        reverb.setSliderStyle (juce::Slider::LinearHorizontal);
        clean.setTextBoxStyle (juce::Slider::TextBoxRight, false, 80, 26);
        reverb.setTextBoxStyle (juce::Slider::TextBoxRight, false, 80, 26);
        clean.setTooltip ("Level of the cleaned signal after Strength. Minimum is mute.");
        reverb.setTooltip ("Original minus cleaned signal: everything being removed, including noise or voice. Minimum is mute.");
        outputLabel.setText ("Output", juce::dontSendNotification);
        modeLabel.setText ("Mode", juce::dontSendNotification);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        modelLabel.setText ("Model", juce::dontSendNotification);
        modeLabel.setText ("Checkpoint", juce::dontSendNotification);
        modelSize.addItem ("Small", 1); modelSize.addItem ("Medium", 2);
        silenceLabel.setText ("Silence", juce::dontSendNotification);
        silence.addItem ("Continuous", 1);
        silence.addItem ("Pause after 1 s", 2);
        silence.addItem ("Pause after 2 s", 3);
        silence.setTooltip ("Process a silent tail, then pause neural inference without resetting its memory. Keep the audio timeline and PDC; resume normal analysis on nonzero input. Continuous processes all silent frames.");
        mode.addItem ("Best checkpoint (step 3000)", 1);
        mode.addItem ("Latest checkpoint (step 7750)", 2);
#elif DEREVERB_UVR_PROTOTYPE
        mode.addItem ("112 past + 32 output + 16 future", 1);
        mode.addItem ("64 past + 32 output + 64 future", 2);
#else
        mode.addItem ("Economy (DPDFNet-2)", 1);
        mode.addItem ("CPU (DPDFNet-8)", 2);
#endif
        strength.setSliderStyle (juce::Slider::LinearHorizontal);
        output.setSliderStyle (juce::Slider::LinearHorizontal);
        strength.setTextBoxStyle (juce::Slider::TextBoxRight, false, 80, 26);
        output.setTextBoxStyle (juce::Slider::TextBoxRight, false, 80, 26);
        strength.setTextValueSuffix (" %");
        output.setTextValueSuffix (" dB");
        for (auto* slider : { &strength, &output, &clean, &reverb })
        {
            slider->setColour (juce::Slider::trackColourId, juce::Colour (0xff65d6b5));
            slider->setColour (juce::Slider::thumbColourId, juce::Colour (0xffc9fff0));
        }
        for (juce::Component* c : std::initializer_list<juce::Component*> {
                 &title, &subtitle, &description, &strengthLabel, &outputLabel,
                 &strength, &output, &cleanLabel, &reverbLabel, &clean, &reverb, &modeLabel, &mode, &status, &footer }) addAndMakeVisible (c);
        strengthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "strength", strength);
        outputAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "output", output);
        cleanAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "cleanLevel", clean);
        reverbAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "reverbLevel", reverb);
        modeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (p.parameters, "mode", mode);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        addAndMakeVisible (modelLabel); addAndMakeVisible (modelSize);
        sizeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (p.parameters, "modelSize", modelSize);
        addAndMakeVisible (silenceLabel); addAndMakeVisible (silence);
        silenceAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (p.parameters, "silenceMode", silence);
#endif
        footer.setText ("Mono / independent L-R  /  Equal PDC across all models", juce::dontSendNotification);
        footer.setColour (juce::Label::textColourId, juce::Colour (0xff9caebf));
        setSize (640, 530);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        setSize (640, 590);
#endif
        timerCallback();
        startTimerHz (4);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff111b25));
        g.setColour (juce::Colour (0xff203242));
        g.fillRoundedRectangle (24.0f, 134.0f, 592.0f, 292.0f, 12.0f);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        g.fillRoundedRectangle (24.0f, 134.0f, 592.0f, 350.0f, 12.0f);
#endif
    }
    void resized() override
    {
        title.setBounds (28, 22, 580, 42);
        subtitle.setBounds (28, 66, 580, 24);
        description.setBounds (28, 96, 580, 24);
        strengthLabel.setBounds (40, 153, 90, 30);
        cleanLabel.setBounds (40, 208, 90, 30);
        clean.setBounds (140, 205, 455, 36);
        reverbLabel.setBounds (40, 263, 100, 30);
        reverb.setBounds (140, 260, 455, 36);
        outputLabel.setBounds (40, 318, 90, 30);
        strength.setBounds (140, 150, 455, 36);
        output.setBounds (140, 315, 455, 36);
        modeLabel.setBounds (40, 376, 90, 30);
        mode.setBounds (144, 375, 365, 30);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        modelLabel.setBounds (40, 376, 70, 30); modelSize.setBounds (110, 375, 140, 30);
        modeLabel.setBounds (265, 376, 80, 30); mode.setBounds (345, 375, 250, 30);
#endif
        status.setBounds (28, 438, 584, 48);
        footer.setBounds (28, 494, 584, 22);
#if DEREVERB_FASTENHANCER_PROTOTYPE
        silenceLabel.setBounds (40, 431, 90, 30); silence.setBounds (144, 430, 365, 30);
        status.setBounds (28, 490, 584, 48); footer.setBounds (28, 550, 584, 22);
#endif
    }
private:
    void timerCallback() override
    {
#if DEREVERB_FASTENHANCER_PROTOTYPE
        const bool medium = owner.parameters.getRawParameterValue ("modelSize")->load() > .5f;
        mode.changeItemText (1, medium ? "Best (step 36000)" : "Best (step 3000)");
        mode.changeItemText (2, medium ? "Latest (step 46750)" : "Latest (step 7750)");
        const auto selected = juce::roundToInt (owner.parameters.getRawParameterValue ("mode")->load());
        mode.setText (mode.getItemText (selected), juce::dontSendNotification);
#endif
        status.setText (owner.statusText(), juce::dontSendNotification);
        status.setColour (juce::Label::textColourId,
                          owner.isReady() ? juce::Colour (0xff86e8c8) : juce::Colour (0xffffc082));
    }
    DeReverbProcessor& owner;
    juce::Label title, subtitle, description, strengthLabel, outputLabel, cleanLabel, reverbLabel, modeLabel, status, footer;
    juce::ComboBox mode;
    juce::Label modelLabel;
    juce::ComboBox modelSize;
    juce::Label silenceLabel;
    juce::ComboBox silence;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> silenceAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> sizeAttachment;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> modeAttachment;
    juce::Slider strength, output, clean, reverb;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> strengthAttachment, outputAttachment, cleanAttachment, reverbAttachment;
};
}

DeReverbProcessor::DeReverbProcessor()
    : AudioProcessor (BusesProperties().withInput ("Input", juce::AudioChannelSet::stereo(), true)
                                     .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      parameters (*this, nullptr, "DeReverbState", makeParameters())
{
    strength = parameters.getRawParameterValue ("strength");
    output = parameters.getRawParameterValue ("output");
    mode = parameters.getRawParameterValue ("mode");
#if DEREVERB_FASTENHANCER_PROTOTYPE
    modelSize = parameters.getRawParameterValue ("modelSize");
    silenceMode = parameters.getRawParameterValue ("silenceMode");
#endif
    cleanLevel = parameters.getRawParameterValue ("cleanLevel");
    reverbLevel = parameters.getRawParameterValue ("reverbLevel");
}
DeReverbProcessor::~DeReverbProcessor() { releaseResources(); }

auto DeReverbProcessor::makeParameters() -> juce::AudioProcessorValueTreeState::ParameterLayout
{
    juce::AudioProcessorValueTreeState::ParameterLayout result;
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "strength", 1 }, "Strength", juce::NormalisableRange<float> (0, 100, 0.1f), 100.0f));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "output", 1 }, "Output", juce::NormalisableRange<float> (-24, 12, 0.1f), 0.0f));
    result.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "mode", 1 }, "Mode",
#if DEREVERB_FASTENHANCER_PROTOTYPE
        juce::StringArray { "Best", "Latest" }, 0));
#elif DEREVERB_UVR_PROTOTYPE
        juce::StringArray { "112+32+16", "64+32+64" }, 0));
#else
        juce::StringArray { "Economy", "CPU" }, 0));
#endif
    const auto levelAttributes = juce::AudioParameterFloatAttributes()
        .withStringFromValueFunction ([] (float value, int)
        {
            return value <= -60.0f ? juce::String ("-inf dB") : juce::String (value, 1) + " dB";
        })
        .withValueFromStringFunction ([] (const juce::String& text)
        {
            return text.containsIgnoreCase ("inf") ? -60.0f : text.getFloatValue();
        });
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "cleanLevel", 1 }, "Clean level",
        juce::NormalisableRange<float> (-60, 12, 0.1f), 0.0f, levelAttributes));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "reverbLevel", 1 }, "Reverb level",
        juce::NormalisableRange<float> (-60, 12, 0.1f), -60.0f, levelAttributes));
#if DEREVERB_FASTENHANCER_PROTOTYPE
    result.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "modelSize", 1 }, "Model", juce::StringArray { "Small", "Medium" }, 0));
    result.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "silenceMode", 1 }, "Silence",
        juce::StringArray { "Continuous", "Pause after 1 s", "Pause after 2 s" }, 2));
#endif
    return result;
}

bool DeReverbProcessor::isBusesLayoutSupported (const BusesLayout& b) const
{
    return b.inputBuses.size() == 1 && b.outputBuses.size() == 1
        && b.getMainInputChannelSet() == b.getMainOutputChannelSet()
        && (b.getMainInputChannelSet() == juce::AudioChannelSet::mono()
            || b.getMainInputChannelSet() == juce::AudioChannelSet::stereo());
}

void DeReverbProcessor::prepareToPlay (double rate, int blockSize)
{
    const std::lock_guard lock (lifecycleMutex);
    ready.store (false);
    engine.reset();
    preparationError.clear();
    preparedSampleRate = rate;
    preparedBlockSize = blockSize;
    expectedHostSample.reset();
    wasTransportRunning = false;
    silentInputSamples = 0;
    silenceSuspended.store (false);
    silenceDrainSamples = 0;
    hostSilenceDrained = false;
    setLatencySamples (0);
    reportedTailSeconds.store (0);
    if (! dereverb::HostRateEngine::supportsSampleRate (rate))
    {
        preparationError = "Unsupported session rate. Use a standard rate from 8 to 384 kHz. Audio is passing through unchanged.";
        return;
    }
    try
    {
#if DEREVERB_FASTENHANCER_PROTOTYPE
        auto factory = dereverb::makeEmbeddedFastEnhancerFactory (
            [this] { return static_cast<int> (mode->load()) + 2*static_cast<int> (modelSize->load()); }, 0,
            [this] { return static_cast<int> (silenceMode->load()) * 1000; });
#else
        dereverb::StreamingEngine::Factory factory = [this]
        {
#if DEREVERB_UVR_PROTOTYPE
            return dereverb::makeEmbeddedUvr ([this] { return static_cast<int> (mode->load()); });
#else
            return dereverb::makeSelectableBackend (
                dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize)),
                dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8),
                [this] { return static_cast<int> (mode->load()); });
#endif
        };
#endif
        engine = std::make_unique<dereverb::HostRateEngine> (std::move (factory), getTotalNumInputChannels(), rate, true, blockSize);
        setLatencySamples (engine->latencySamples());
        // Keep a stable maximum tail across parameter changes. This covers
        // either pause choice even if a host caches getTailLengthSeconds().
        const auto neuralTail = engine->backendInfo().handlesSilenceInternally ? 2.0 : 0.0;
        reportedTailSeconds.store (neuralTail + engine->tailSamples() / rate);
        silenceDrainSamples = engine->tailSamples();
        ready.store (true);
    }
    catch (const std::exception& e)
    {
        engine.reset();
        preparationError = "Model unavailable: " + juce::String (e.what()) + ". Audio is passing through unchanged.";
    }
}

void DeReverbProcessor::releaseResources()
{
    const std::lock_guard lock (lifecycleMutex);
    ready.store (false);
    engine.reset();
}

void DeReverbProcessor::reset()
{
    // Audio-side buffers reset on the next callback; model state resets on its
    // worker. Epoch tags reject queued results from the previous transport.
    if (engine) engine->requestReset();
    silentInputSamples = 0;
    silenceSuspended.store (false);
    expectedHostSample.reset();
    hostSilenceDrained = false;
}

void DeReverbProcessor::process (juce::AudioBuffer<float>& audio, bool bypassed)
{
    juce::ScopedNoDenormals noDenormals;
    if (audio.getNumSamples() > 0)
      if (auto* playHead = getPlayHead())
        if (const auto position = playHead->getPosition())
        {
            const auto running = position->getIsPlaying() || position->getIsRecording();
            if (running)
            {
                bool needsReset = ! wasTransportRunning;
                if (const auto sample = position->getTimeInSamples())
                {
                    const bool jumped = expectedHostSample && *sample != *expectedHostSample;
                    // Hosts may omit callbacks after the declared silent tail.
                    // Preserve the whole frozen stream on a forward resume.
                    // Stop/start, backward jumps and jumps before drain reset.
                    // A forward seek from drained silence is indistinguishable
                    // from auto-bypass unless the host explicitly calls reset().
                    const bool silentResume = jumped && *sample > *expectedHostSample
                        && hostSilenceDrained && silenceMode && silenceMode->load() > 0;
                    needsReset = needsReset || (jumped && ! silentResume);
                    expectedHostSample = *sample + audio.getNumSamples();
                }
                if (needsReset && engine)
                {
                    engine->requestReset();
                    silentInputSamples = 0;
                    silenceSuspended.store (false);
                    hostSilenceDrained = false;
                }
            }
            else
            {
                expectedHostSample.reset();
                hostSilenceDrained = false;
            }
            wasTransportRunning = running;
        }
    if (! engine || audio.getNumSamples() == 0) return;
    const auto processSpan = [&] (int offset, int samples)
    {
        float* pointers[2] { audio.getWritePointer (0, offset),
                            audio.getNumChannels() == 2 ? audio.getWritePointer (1, offset) : nullptr };
        engine->process (pointers, samples,
                         bypassed ? 0.0f : strength->load() * 0.01f,
                         bypassed ? 1.0f : juce::Decibels::decibelsToGain (output->load()),
                         isNonRealtime(),
                         bypassed ? 1.0f : juce::Decibels::decibelsToGain (cleanLevel->load(), -60.0f),
                         bypassed ? 0.0f : juce::Decibels::decibelsToGain (reverbLevel->load(), -60.0f));
    };
    if (engine->backendInfo().handlesSilenceInternally)
    {
        // The backend may pause neural inference, while its analysis grid and
        // the resampler clock continue. Resetting here was clipping aspiration.
        // Inspect the INPUT before in-place processing. A quiet output alone
        // cannot establish that the neural tail has been fed digital zeroes.
        const auto drain = static_cast<juce::int64> (std::ceil (getTailLengthSeconds() * preparedSampleRate));
        for (int i = 0; i < audio.getNumSamples(); ++i)
        {
            bool zero = true;
            for (int ch = 0; ch < audio.getNumChannels(); ++ch)
                zero = zero && audio.getSample (ch, i) == 0;
            silentInputSamples = zero ? std::min (silentInputSamples + 1, drain) : 0;
        }
        processSpan (0, audio.getNumSamples());
        hostSilenceDrained = silenceMode && silenceMode->load() > 0 && silentInputSamples >= drain;
        for (int ch = 0; hostSilenceDrained && ch < audio.getNumChannels(); ++ch)
            for (int i = 0; hostSilenceDrained && i < audio.getNumSamples(); ++i)
                hostSilenceDrained = audio.getSample (ch, i) == 0;
        return;
    }
    const auto isZero = [&] (int sample)
    {
        for (int ch = 0; ch < audio.getNumChannels(); ++ch)
            if (audio.getSample (ch, sample) != 0.0f) return false;
        return true;
    };
    int offset = 0;
    while (offset < audio.getNumSamples())
    {
        if (silenceSuspended.load())
        {
            // This region is already digital zero; no buffer copy or dry
            // bypass is necessary. Resume at the exact first nonzero sample,
            // independent of the host's block partitioning.
            while (offset < audio.getNumSamples() && isZero (offset)) ++offset;
            if (offset == audio.getNumSamples()) return;
            engine->requestReset();
            silentInputSamples = 0;
            silenceSuspended.store (false);
        }
        auto end = offset;
        for (; end < audio.getNumSamples(); ++end)
        {
            silentInputSamples = isZero (end) ? silentInputSamples + 1 : 0;
            if (silentInputSamples >= silenceDrainSamples) { ++end; break; }
        }
        processSpan (offset, end - offset);
        if (silentInputSamples >= silenceDrainSamples)
        {
            if (isZero (end - 1))
            {
                silenceSuspended.store (true);
                engine->requestReset(); // discard any queued silent worker hops
            }
            else
            {
                // A future backend may have a longer tail than advertised.
                // Keep processing and retry after 10 ms instead of truncating.
                silentInputSamples = std::max (0, silenceDrainSamples - static_cast<int> (preparedSampleRate * 0.01));
            }
        }
        offset = end;
    }
}
void DeReverbProcessor::processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer&) { process (b, false); }
void DeReverbProcessor::processBlockBypassed (juce::AudioBuffer<float>& b, juce::MidiBuffer&) { process (b, true); }
juce::AudioProcessorEditor* DeReverbProcessor::createEditor() { return new Editor (*this); }

bool DeReverbProcessor::isReady() const
{
    const std::lock_guard lock (lifecycleMutex);
    return ready.load() && engine && ! engine->hasFailed();
}

juce::String DeReverbProcessor::statusText() const
{
    const std::lock_guard lock (lifecycleMutex);
    if (preparationError.isNotEmpty()) return preparationError;
    if (! engine) return "Waiting for audio.";
    if (engine->hasFailed()) return "Inference stopped: " + juce::String (engine->error()) + ". Using aligned dry before level controls.";
    const auto modelRateText = juce::String (engine->backendInfo().sampleRate / 1000.0, 1);
    const auto route = engine->isResampling()
        ? juce::String (engine->sampleRate() / 1000.0, 3).trimCharactersAtEnd ("0").trimCharactersAtEnd (".")
            + " kHz host / " + modelRateText + " kHz model / r8brain"
        : modelRateText + " kHz host/model / direct";
    if (silenceSuspended.load())
        return route + "\nSleeping on digital silence  |  Latency "
            + juce::String (1000.0 * engine->latencySamples() / engine->sampleRate(), 1) + " ms";
    return route + "\nInference budget " + juce::String (engine->cpuLoad() * 100.0, 1) + "%  |  Latency "
         + juce::String (1000.0 * engine->latencySamples() / engine->sampleRate(), 1) + " ms  |  Late hops "
         + juce::String (static_cast<juce::int64> (engine->missedDeadlines()))
         + "  |  Dropped " + juce::String (static_cast<juce::int64> (engine->droppedInputs()));
}

void DeReverbProcessor::getStateInformation (juce::MemoryBlock& data)
{
    if (auto xml = parameters.copyState().createXml()) copyXmlToBinary (*xml, data);
}
void DeReverbProcessor::setStateInformation (const void* data, int bytes)
{
    if (auto xml = getXmlFromBinary (data, bytes); xml && xml->hasTagName (parameters.state.getType()))
    {
        auto state = juce::ValueTree::fromXml (*xml);
        // Loading an older preset into an existing instance must not retain
        // its current delta-monitor levels (or a newer model selection).
        for (const auto defaultValue : { std::pair { "cleanLevel", 0.0f },
                                         std::pair { "reverbLevel", -60.0f },
                                         std::pair { "mode", 0.0f },
                                         std::pair { "modelSize", 0.0f },
                                         std::pair { "silenceMode", 2.0f } })
            if (! state.getChildWithProperty ("id", defaultValue.first).isValid())
            {
                juce::ValueTree parameter ("PARAM");
                parameter.setProperty ("id", defaultValue.first, nullptr);
                parameter.setProperty ("value", defaultValue.second, nullptr);
                state.appendChild (parameter, nullptr);
            }
        parameters.replaceState (state);
    }
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new DeReverbProcessor(); }
