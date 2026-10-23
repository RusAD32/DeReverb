#include "PluginProcessor.h"
#include <iostream>
#include <stdexcept>

static void require (bool value, const char* message) { if (! value) throw std::runtime_error (message); }

int main()
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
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
        juce::MemoryBlock state;
        processor.getStateInformation (state);
        DeReverbProcessor restored;
        restored.setStateInformation (state.getData(), static_cast<int> (state.getSize()));
        require (std::abs (restored.parameters.getRawParameterValue ("strength")->load() - 37.0f) < 0.01f,
                 "Parameter state did not round-trip");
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
