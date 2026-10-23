#include "PluginProcessor.h"
#include <DeReverbModel.h>
#include <iostream>
#include <stdexcept>

static void require (bool value, const char* message) { if (! value) throw std::runtime_error (message); }

namespace
{
class TestPlayHead final : public juce::AudioPlayHead
{
public:
    juce::Optional<PositionInfo> getPosition() const override
    {
        PositionInfo position;
        position.setIsPlaying (playing);
        position.setTimeInSamples (cursor);
        return position;
    }
    bool playing = true;
    juce::int64 cursor = 123456;
};

void testRepeatPlayback()
{
    for (const int mode : { 0, 1 })
      for (const double rate : { 48000.0, 44100.0 })
    {
        DeReverbProcessor p;
        TestPlayHead playHead;
        p.setPlayHead (&playHead);
        p.setNonRealtime (true);
        p.parameters.getParameter ("mode")->setValueNotifyingHost (static_cast<float> (mode));
        p.prepareToPlay (rate, 257);
        require (p.isReady(), p.statusText().toRawUTF8());
        const auto render = [&]
        {
            constexpr auto samples = 24013;
            std::vector<float> result (samples);
            juce::MidiBuffer midi;
            for (int pos = 0; pos < samples; pos += 257)
            {
                const auto n = std::min (257, samples - pos);
                juce::AudioBuffer<float> buffer (2, n);
                for (int i = 0; i < n; ++i)
                    for (int ch = 0; ch < 2; ++ch)
                        buffer.setSample (ch, i, static_cast<float> (0.1 * std::sin (0.031 * (pos + i))
                            + 0.03 * std::sin (0.147 * (pos + i))));
                playHead.cursor = 123456 + pos;
                p.processBlock (buffer, midi);
                std::copy_n (buffer.getReadPointer (0), n, result.data() + pos);
            }
            return result;
        };
        const auto first = render();
        // Verify that the processor actually selected the requested model,
        // independently of its selectable-backend wrapper.
        dereverb::HostRateEngine reference ([mode]
        {
            return mode == 0
                ? dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize))
                : dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8);
        }, 2, rate, false);
        juce::AudioBuffer<float> expected (2, static_cast<int> (first.size()));
        for (int i = 0; i < expected.getNumSamples(); ++i)
            for (int ch = 0; ch < 2; ++ch)
                expected.setSample (ch, i, static_cast<float> (0.1 * std::sin (0.031 * i) + 0.03 * std::sin (0.147 * i)));
        reference.process (expected.getArrayOfWritePointers(), expected.getNumSamples(), 1, 1, true);
        for (std::size_t i = 0; i < first.size(); ++i)
            require (std::abs (first[i] - expected.getSample (0, static_cast<int> (i))) < 1e-7f,
                     "Processor used the wrong model");
        // Hosts may keep calling the plugin while stopped, without reset() or
        // releaseResources(). Restarting must not reuse that stream's state.
        playHead.playing = false;
        juce::AudioBuffer<float> stopped (2, 257);
        stopped.clear();
        juce::MidiBuffer midi;
        p.processBlock (stopped, midi);
        playHead.playing = true;
        const auto second = render();
        double maximumError = 0;
        for (std::size_t i = 0; i < first.size(); ++i)
            maximumError = std::max (maximumError, static_cast<double> (std::abs (first[i] - second[i])));
        std::cout << "Repeat playback at " << rate << " Hz: peak difference " << maximumError << '\n';
        require (maximumError < 1e-7, "Stop/start replay reused old audio/model state");
        p.setPlayHead (nullptr);
    }
}
}

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        testRepeatPlayback();
        DeReverbProcessor processor;
        processor.setNonRealtime (true);
        processor.prepareToPlay (48000, 257);
        require (processor.isReady(), processor.statusText().toRawUTF8());
        require (processor.getLatencySamples() == 5760, "Expected fixed 120 ms latency");
        {
            std::unique_ptr<juce::AudioProcessorEditor> editor (processor.createEditor());
            require (editor && editor->getWidth() == 640, "Editor did not instantiate");
            const auto preview = editor->createComponentSnapshot (editor->getLocalBounds());
            auto previewFile = juce::File::getCurrentWorkingDirectory().getChildFile ("DeReverb-editor.png");
            previewFile.deleteFile();
            auto previewStream = previewFile.createOutputStream();
            require (previewStream && juce::PNGImageFormat().writeImageToStream (preview, *previewStream), "Could not render editor preview");
        }
        juce::AudioBuffer<float> buffer (2, 257);
        juce::MidiBuffer midi;
        for (int block = 0; block < 30; ++block)
        {
            buffer.clear();
            processor.processBlock (buffer, midi);
            for (int ch = 0; ch < 2; ++ch)
                for (int n = 0; n < buffer.getNumSamples(); ++n)
                    require (std::isfinite (buffer.getSample (ch, n)), "Non-finite output on silence");
        }
        processor.reset();
        buffer.clear();
        processor.processBlockBypassed (buffer, midi);
        processor.parameters.getParameter ("strength")->setValueNotifyingHost (0.37f);
        processor.parameters.getParameter ("output")->setValueNotifyingHost (0.5f);
        processor.parameters.getParameter ("mode")->setValueNotifyingHost (1.0f);
        juce::MemoryBlock state;
        processor.getStateInformation (state);
        DeReverbProcessor restored;
        restored.setStateInformation (state.getData(), static_cast<int> (state.getSize()));
        require (std::abs (restored.parameters.getRawParameterValue ("strength")->load() - 37.0f) < 0.01f,
                 "Parameter state did not round-trip");
        require (restored.parameters.getRawParameterValue ("mode")->load() == 1.0f,
                 "Mode did not round-trip");
        processor.releaseResources();
        for (const double rate : { 44100.0, 96000.0, 192000.0 })
        {
            processor.prepareToPlay (rate, 257);
            require (processor.isReady(), processor.statusText().toRawUTF8());
            require (processor.getLatencySamples() > rate * 0.120, "Resampling delay missing from PDC");
            require (std::abs (processor.getTailLengthSeconds() * rate - processor.getLatencySamples()) < 1e-6,
                     "Tail duration used the model rate instead of host rate");
            require (processor.statusText().contains ("r8brain"), "Conversion route missing from editor status");
            for (int block = 0; block < 10; ++block)
            {
                buffer.clear();
                processor.processBlock (buffer, midi);
                for (int ch = 0; ch < 2; ++ch)
                    for (int n = 0; n < buffer.getNumSamples(); ++n)
                        require (std::isfinite (buffer.getSample (ch, n)), "Non-finite resampled model output");
            }
            processor.releaseResources();
        }
        processor.prepareToPlay (1000, 257);
        require (! processor.isReady() && processor.getLatencySamples() == 0, "Unsupported rate did not bypass clearly");
        buffer.clear(); buffer.setSample (0, 7, 0.25f);
        processor.processBlock (buffer, midi);
        require (buffer.getSample (0, 7) == 0.25f, "Unsupported rate changed audio");
        auto layout = processor.getBusesLayout();
        layout.inputBuses.set (0, juce::AudioChannelSet::mono());
        layout.outputBuses.set (0, juce::AudioChannelSet::mono());
        require (processor.isBusesLayoutSupported (layout), "Mono rejected");
        layout.outputBuses.set (0, juce::AudioChannelSet::stereo());
        require (! processor.isBusesLayoutSupported (layout), "Mismatched buses accepted");
        std::cout << "PASS: actual model at 44.1/48/96/192 kHz, latency/tail, silence, reset/bypass, state recall, unsupported rate, bus contracts\n";
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
