#include "PluginProcessor.h"
#include <DeReverbModel.h>
#include "SelectableBackend.h"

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
        description.setText ("Reduce room tails and background noise in speech.", juce::dontSendNotification);
        strengthLabel.setText ("Strength", juce::dontSendNotification);
        outputLabel.setText ("Output", juce::dontSendNotification);
        modeLabel.setText ("Mode", juce::dontSendNotification);
        mode.addItem ("Economy (DPDFNet-2)", 1);
        mode.addItem ("CPU (DPDFNet-8)", 2);
        strength.setSliderStyle (juce::Slider::LinearHorizontal);
        output.setSliderStyle (juce::Slider::LinearHorizontal);
        strength.setTextBoxStyle (juce::Slider::TextBoxRight, false, 80, 26);
        output.setTextBoxStyle (juce::Slider::TextBoxRight, false, 80, 26);
        strength.setTextValueSuffix (" %");
        output.setTextValueSuffix (" dB");
        for (auto* slider : { &strength, &output })
        {
            slider->setColour (juce::Slider::trackColourId, juce::Colour (0xff65d6b5));
            slider->setColour (juce::Slider::thumbColourId, juce::Colour (0xffc9fff0));
        }
        for (juce::Component* c : std::initializer_list<juce::Component*> {
                 &title, &subtitle, &description, &strengthLabel, &outputLabel,
                 &strength, &output, &modeLabel, &mode, &status, &footer }) addAndMakeVisible (c);
        strengthAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "strength", strength);
        outputAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (p.parameters, "output", output);
        modeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment> (p.parameters, "mode", mode);
        footer.setText ("48 kHz models  /  Mono or independent L/R", juce::dontSendNotification);
        footer.setColour (juce::Label::textColourId, juce::Colour (0xff9caebf));
        setSize (640, 420);
        timerCallback();
        startTimerHz (4);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff111b25));
        g.setColour (juce::Colour (0xff203242));
        g.fillRoundedRectangle (24.0f, 134.0f, 592.0f, 182.0f, 12.0f);
    }
    void resized() override
    {
        title.setBounds (28, 22, 580, 42);
        subtitle.setBounds (28, 66, 580, 24);
        description.setBounds (28, 96, 580, 24);
        strengthLabel.setBounds (40, 153, 90, 30);
        outputLabel.setBounds (40, 211, 90, 30);
        strength.setBounds (130, 150, 465, 36);
        output.setBounds (130, 208, 465, 36);
        modeLabel.setBounds (40, 266, 90, 30);
        mode.setBounds (134, 265, 365, 30);
        status.setBounds (28, 328, 584, 48);
        footer.setBounds (28, 384, 584, 22);
    }
private:
    void timerCallback() override
    {
        status.setText (owner.statusText(), juce::dontSendNotification);
        status.setColour (juce::Label::textColourId,
                          owner.isReady() ? juce::Colour (0xff86e8c8) : juce::Colour (0xffffc082));
    }
    DeReverbProcessor& owner;
    juce::Label title, subtitle, description, strengthLabel, outputLabel, modeLabel, status, footer;
    juce::ComboBox mode;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> modeAttachment;
    juce::Slider strength, output;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> strengthAttachment, outputAttachment;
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
        juce::ParameterID { "mode", 1 }, "Mode", juce::StringArray { "Economy", "CPU" }, 0));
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
    setLatencySamples (0);
    if (! dereverb::HostRateEngine::supportsSampleRate (rate))
    {
        preparationError = "Unsupported session rate. Use a standard rate from 8 to 384 kHz. Audio is passing through unchanged.";
        return;
    }
    try
    {
        engine = std::make_unique<dereverb::HostRateEngine> ([this]
        {
            return dereverb::makeSelectableBackend (
                dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize)),
                dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8),
                [this] { return static_cast<int> (mode->load()); });
        }, getTotalNumInputChannels(), rate);
        setLatencySamples (engine->latencySamples());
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
    expectedHostSample.reset();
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
                    needsReset = needsReset || (expectedHostSample && *sample != *expectedHostSample);
                    expectedHostSample = *sample + audio.getNumSamples();
                }
                if (needsReset && engine) engine->requestReset();
            }
            else expectedHostSample.reset();
            wasTransportRunning = running;
        }
    if (engine)
        engine->process (audio.getArrayOfWritePointers(), audio.getNumSamples(),
                         bypassed ? 0.0f : strength->load() * 0.01f,
                         bypassed ? 1.0f : juce::Decibels::decibelsToGain (output->load()),
                         isNonRealtime());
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
    if (engine->hasFailed()) return "Inference stopped: " + juce::String (engine->error()) + ". Playing aligned dry audio.";
    const auto route = engine->isResampling()
        ? juce::String (engine->sampleRate() / 1000.0, 3).trimCharactersAtEnd ("0").trimCharactersAtEnd (".")
            + " kHz host / 48 kHz model / r8brain"
        : juce::String ("48 kHz host/model / direct");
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
        parameters.replaceState (juce::ValueTree::fromXml (*xml));
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new DeReverbProcessor(); }
