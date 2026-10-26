#include "PluginProcessor.h"
#include <DeReverbModel.h>
#include "SelectableBackend.h"
#if DEREVERB_FASTENHANCER_PROTOTYPE
#include "FastEnhancerModelFactory.h"
#endif
#if DEREVERB_UVR_PROTOTYPE
#include "UvrModelFactory.h"
#include <DeReverbUvrModel.h>
#endif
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

#if DEREVERB_UVR_PROTOTYPE
void testUvrComparison()
{
    for (double rate : { 44100.0, 48000.0 })
    {
        std::vector<float> modeOutputs[2];
        int sharedLatency = 0;
        for (int mode : { 0, 1 })
        {
            DeReverbProcessor p;
            p.setNonRealtime (true);
            p.parameters.getParameter ("mode")->setValueNotifyingHost (static_cast<float> (mode));
            p.prepareToPlay (rate, 4097);
            require (p.isReady(), p.statusText().toRawUTF8());
            if (mode == 0) sharedLatency = p.getLatencySamples();
            require (p.getLatencySamples() == sharedLatency, "A/B modes changed PDC");
            require (sharedLatency >= rate * 1.67 && sharedLatency < rate * 1.75, "Unexpected UVR PDC");
            const auto source = [rate] (int i)
            {
                return i < rate * 0.6 ? static_cast<float> (0.08 * std::sin (i * .031) + .02 * std::sin (i * .213)) : 0.0f;
            };
            const int count = static_cast<int> (rate * 5.5);
            const auto render = [&] (int block, bool sum)
            {
                p.reset();
                auto* reverb = p.parameters.getParameter ("reverbLevel");
                reverb->setValueNotifyingHost (reverb->convertTo0to1 (sum ? 0.0f : -60.0f));
                // prepare restarts gain smoothing at the requested levels.
                p.prepareToPlay (rate, 4097);
                std::vector<float> result (static_cast<std::size_t> (count));
                juce::MidiBuffer midi;
                for (int pos = 0; pos < count; pos += block)
                {
                    int n = std::min (block, count - pos);
                    juce::AudioBuffer<float> audio (2, n);
                    for (int i = 0; i < n; ++i)
                        for (int ch = 0; ch < 2; ++ch) audio.setSample (ch, i, source (pos+i));
                    p.processBlock (audio, midi);
                    for (int i = 0; i < n; ++i)
                    {
                        require (std::isfinite (audio.getSample (0,i)), "Non-finite UVR output");
                        require (audio.getSample (0,i) == audio.getSample (1,i), "Dual mono diverged");
                        result[static_cast<std::size_t> (pos+i)] = audio.getSample (0,i);
                        if (sum)
                        {
                            float expected = pos+i < sharedLatency ? 0 : source (pos+i-sharedLatency);
                            require (std::abs (audio.getSample (0,i)-expected) < 1e-7f, "UVR stems failed native dry reconstruction");
                        }
                    }
                }
                require (p.statusText().contains ("Sleeping"), "UVR silence tail never drained");
                juce::AudioBuffer<float> quiet (2,257);quiet.clear();quiet.setSample (0,17,1e-12f);
                p.processBlock (quiet,midi);
                require (! p.statusText().contains ("Sleeping"), "Nonzero input did not wake UVR");
                return result;
            };
            auto first = render (257, false);
            auto replay = render (4097, false);
            for (std::size_t i = 0; i < first.size(); ++i)
                require (std::abs (first[i] - replay[i]) < 1e-7f, "UVR reset/block partition changed audio");
            render (257, true);
            modeOutputs[mode] = std::move (first);
        }
        double difference = 0, energy = 0;
        for (std::size_t i = 0; i < modeOutputs[0].size(); ++i)
        {
            difference += std::abs (modeOutputs[0][i] - modeOutputs[1][i]);
            energy += std::abs (modeOutputs[0][i]);
        }
        require (difference > 0.001 && energy > 0.1, "UVR modes produced identical or empty output");
        std::cout << "UVR modes at " << rate << " Hz: shared latency " << sharedLatency << ", difference " << difference << '\n';
    }
    int mode = 0;
    const auto make = [&] { return dereverb::makeEmbeddedUvr ([&] { return mode; }); };
    auto left = make(), reference = make(), fork = make();
    const int hop = left->info().hopSize;
    std::vector<float> input (hop), output (hop), expected (hop), actual (hop);
    for (int block = 0; block < 56; ++block)
    {
        if (block == 37) { require (fork->copyStateFrom (*left), "UVR state fork failed"); mode = 1; }
        for (int i = 0; i < hop; ++i) input[i] = static_cast<float> (.1 * std::sin (.03 * (block*hop+i)));
        left->processHop (input.data(), output.data());
        if (block >= 37) input[17] += .01f;
        reference->processHop (input.data(), expected.data());
        if (block >= 37)
        {
            fork->processHop (input.data(), actual.data());
            for (int i = 0; i < hop; ++i)
                require (std::abs (actual[i] - expected[i]) < 1e-7f, "UVR fork lost audio history or overlap tail");
        }
    }
}
#endif

void testRealModelStateFork()
{
    // Cover Economy, CPU and a fork halfway through an active mode crossfade.
    for (const int scenario : { 0, 1, 2, 3, 4, 5 })
    {
        int mode = scenario < 4 ? scenario : 0;
#if DEREVERB_FASTENHANCER_PROTOTYPE
        const auto sharedFactory = dereverb::makeEmbeddedFastEnhancerFactory ([&] { return mode; });
#endif
        const auto makeBackend = [&]
        {
#if DEREVERB_FASTENHANCER_PROTOTYPE
            return sharedFactory();
#else
            return dereverb::makeSelectableBackend (
                dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize)),
                dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8), [&] { return mode; });
#endif
        };
        auto left = makeBackend(), rightReference = makeBackend(), forked = makeBackend();
        const auto hop = left->info().hopSize;
        std::vector<float> input (hop), rightInput (hop), output (hop), expected (hop), actual (hop);
        for (int frame = 0; frame < 100; ++frame)
        {
            if (scenario >= 4 && frame == 15) mode = scenario == 4 ? 2 : 3;
            if (frame == 50) require (forked->copyStateFrom (*left), "Could not copy actual selectable model state");
            for (int i = 0; i < hop; ++i)
            {
                input[static_cast<std::size_t> (i)] = static_cast<float> (0.1 * std::sin (0.031 * (frame * hop + i)));
                rightInput[static_cast<std::size_t> (i)] = input[static_cast<std::size_t> (i)]
                    + (frame >= 50 && frame < 80 ? 0.02f : 0.0f);
            }
            left->processHop (input.data(), output.data());
            rightReference->processHop (rightInput.data(), expected.data());
            if (frame >= 50)
            {
                forked->processHop (rightInput.data(), actual.data());
                require (actual == expected, "Actual model fork lost transform/recurrent/mode-transition state");
            }
        }
    }
}

void testDigitalSilence()
{
    for (const double rate : { 48000.0, 44100.0 })
    {
        const auto count = static_cast<int> (rate * 2.2);
        const auto source = [rate] (int i, int channel)
        {
            const auto seconds = i / rate;
            if ((seconds >= 0.2 && seconds < 0.4) || (seconds >= 1.1 && seconds < 1.3))
                return static_cast<float> (0.1 * std::sin (0.031 * i + 0.3));
            // Nonzero audio far below any sensible noise-gate threshold must
            // wake the processor and pass through the reconstructed dry path.
            if (seconds >= 1.5 && seconds < 1.7 && channel == 0) return 1e-12f;
            return 0.0f;
        };
        const auto render = [&] (int block, bool reconstruct)
        {
            DeReverbProcessor p;
            p.setNonRealtime (true);
            if (reconstruct)
            {
                auto* reverb = p.parameters.getParameter ("reverbLevel");
                reverb->setValueNotifyingHost (reverb->convertTo0to1 (0));
            }
            // Compare callback partitioning with the same declared maximum:
            // large preparation now intentionally advertises additional PDC.
            p.prepareToPlay (rate, 4097);
            require (p.isReady(), p.statusText().toRawUTF8());
            juce::AudioBuffer<float> result (2, count);
            juce::MidiBuffer midi;
            bool checkedSleep = false, checkedQuiet = false;
            for (int pos = 0; pos < count; pos += block)
            {
                const auto n = std::min (block, count - pos);
                juce::AudioBuffer<float> audio (2, n);
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < n; ++i) audio.setSample (ch, i, source (pos + i, ch));
                p.processBlock (audio, midi);
                for (int ch = 0; ch < 2; ++ch)
                    result.copyFrom (ch, pos, audio, ch, 0, n);
                if (! checkedSleep && pos + n >= rate * 0.9)
                {
                    require (p.statusText().contains ("Sleeping"), "Digital-zero gap did not suspend inference");
                    checkedSleep = true;
                }
                if (! checkedQuiet && pos + n >= rate * 1.6)
                {
                    require (! p.statusText().contains ("Sleeping"), "Extremely quiet nonzero audio did not wake inference");
                    checkedQuiet = true;
                }
            }
            require (p.statusText().contains ("Sleeping"), "Final digital-zero gap did not suspend");
            if (reconstruct)
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < count; ++i)
                    {
                        const auto expected = i < p.getLatencySamples() ? 0.0f : source (i - p.getLatencySamples(), ch);
                        const auto tolerance = std::abs (expected) > 0 && std::abs (expected) < 1e-10f ? 1e-18f : 1e-7f;
                        require (std::abs (result.getSample (ch, i) - expected) < tolerance,
                                 "Silence suspension lost or shifted input samples");
                    }
            return result;
        };
        for (const bool reconstruct : { false, true })
        {
            const auto small = render (257, reconstruct);
            const auto large = render (4097, reconstruct);
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < count; ++i)
                    require (std::abs (small.getSample (ch, i) - large.getSample (ch, i)) < 1e-7f,
                             "Sleep/wake depends on host block partitioning");
        }
    }
}

void testBufferSizePreparation()
{
    for (const int rate : { 44100, 48000, 96000 })
    {
        const int count = rate / 3;
        const auto render = [&] (int maximum)
        {
            DeReverbProcessor processor;
            processor.setNonRealtime (true);
            processor.prepareToPlay (rate, maximum);
            require (processor.isReady(), "Buffer preparation failed");
            const auto latency = processor.getLatencySamples();
            std::vector<float> result (static_cast<std::size_t> (count * 2));
            juce::MidiBuffer midi;
            for (int pos = 0; pos < count + latency; pos += 257)
            {
                const auto n = std::min (257, count + latency - pos);
                juce::AudioBuffer<float> audio (2, n);
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < n; ++i)
                        audio.setSample (ch, i, pos + i < count ? static_cast<float> (.1 * std::sin (.031 * (pos+i) + .2*ch)) : 0.f);
                processor.processBlock (audio, midi);
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < n; ++i)
                        if (pos+i >= latency && pos+i-latency < count)
                            result[static_cast<std::size_t> (ch*count+pos+i-latency)] = audio.getSample (ch, i);
            }
            return result;
        };
        const auto normal = render (257), large = render (4097);
        for (std::size_t i = 0; i < normal.size(); ++i)
            require (std::abs (normal[i]-large[i]) < 1e-7f, "Maximum host block changed model/resampler phase after PDC trimming");
    }
}

void testStemControls()
{
    for (const double rate : { 48000.0, 44100.0 })
    {
        const auto count = static_cast<int> (rate / 2);
        int latency = 0;
        const auto input = [rate] (int i)
        {
            return i < rate / 10 ? 0.0f : static_cast<float> (0.1 * std::sin (0.03 * i));
        };
        const auto render = [&] (float cleanDb, float reverbDb, bool bypass)
        {
            DeReverbProcessor p;
            p.setNonRealtime (true);
            p.parameters.getParameter ("strength")->setValueNotifyingHost (0.37f);
            for (const auto control : { std::pair { "cleanLevel", cleanDb }, std::pair { "reverbLevel", reverbDb } })
            {
                auto* parameter = p.parameters.getParameter (control.first);
                parameter->setValueNotifyingHost (parameter->convertTo0to1 (control.second));
            }
            p.prepareToPlay (rate, 257);
            require (p.isReady(), p.statusText().toRawUTF8());
            latency = p.getLatencySamples();
            std::vector<float> result (static_cast<std::size_t> (count));
            juce::MidiBuffer midi;
            for (int pos = 0; pos < count; pos += 257)
            {
                const auto n = std::min (257, count - pos);
                juce::AudioBuffer<float> audio (2, n);
                for (int i = 0; i < n; ++i)
                    for (int ch = 0; ch < 2; ++ch) audio.setSample (ch, i, input (pos + i));
                if (bypass) p.processBlockBypassed (audio, midi);
                else p.processBlock (audio, midi);
                std::copy_n (audio.getReadPointer (0), n, result.data() + pos);
            }
            return result;
        };
        const auto clean = render (0, -60, false);
        const auto removed = render (-60, 0, false);
        const auto sum = render (0, 0, false);
        const auto muted = render (-60, -60, false);
        const auto bypass = render (-60, 12, true);
        for (int i = 0; i < count; ++i)
        {
            const auto index = static_cast<std::size_t> (i);
            const auto dry = i < latency ? 0.0f : input (i - latency);
            require (std::abs (clean[index] + removed[index] - dry) < 1e-7f, "Processor delta has wrong gain or alignment");
            require (std::abs (sum[index] - dry) < 1e-7f, "Processor stems did not reconstruct original");
            require (muted[index] == 0.0f, "Processor mute is not silent");
            require (bypass[index] == dry, "Stem controls affected host bypass");
        }
    }
}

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
#if DEREVERB_FASTENHANCER_PROTOTYPE
            return dereverb::makeEmbeddedFastEnhancerModel (mode);
#else
            return mode == 0
                ? dereverb::makeDpdfNet2 (DeReverbModel::dpdfnet2_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet2_48khz_hr_onnxSize))
                : dereverb::makeDpdfNet (DeReverbModel::dpdfnet8_48khz_hr_onnx,
                    static_cast<std::size_t> (DeReverbModel::dpdfnet8_48khz_hr_onnxSize), 8);
#endif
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
#if DEREVERB_FASTENHANCER_PROTOTYPE
        const auto snapshot = juce::SystemStats::getEnvironmentVariable ("DEREVERB_EDITOR_SNAPSHOT", {});
        if (snapshot.isNotEmpty())
        {
            DeReverbProcessor p;
            p.prepareToPlay (48000, 512);
            auto* editor = p.createEditor();
            juce::DocumentWindow window ("DeReverb editor check", juce::Colours::black, juce::DocumentWindow::closeButton);
            window.setContentOwned (editor, true);
            window.setVisible (true);
            juce::ComboBox* size = nullptr;
            juce::ComboBox* checkpoint = nullptr;
            for (auto* child : editor->getChildren())
                if (auto* combo = dynamic_cast<juce::ComboBox*> (child))
                {
                    if (combo->getItemText (0) == "Small") size = combo;
                    else checkpoint = combo;
                }
            require (size && checkpoint, "Editor selectors missing");
            size->setSelectedId (2, juce::sendNotificationSync);
            checkpoint->setSelectedId (2, juce::sendNotificationSync);
            require (p.parameters.getRawParameterValue ("modelSize")->load() == 1.f
                     && p.parameters.getRawParameterValue ("mode")->load() == 1.f, "Editor selectors did not update both parameters");
            checkpoint->setSelectedId (1, juce::sendNotificationSync);
            juce::Thread::sleep (300);
            juce::Timer::callPendingTimersSynchronously();
            require (checkpoint->getItemText (0).contains ("36000"), "Medium checkpoint labels did not update");
            require (checkpoint->getText().contains ("36000"), "Selected Medium checkpoint text did not update");
            const auto image = editor->createComponentSnapshot (editor->getLocalBounds());
            auto stream = juce::File (snapshot).createOutputStream();
            require (stream != nullptr, "Cannot write editor snapshot");
            stream->setPosition (0);
            stream->truncate();
            juce::PNGImageFormat png;
            require (png.writeImageToStream (image, *stream), "Cannot encode editor snapshot");
            std::cout << "PASS: native editor Small/Medium and Best/Latest attachments and labels\n";
            return 0;
        }
#endif
#if DEREVERB_UVR_PROTOTYPE
        testUvrComparison();
#else
        testRepeatPlayback();
        testStemControls();
        testRealModelStateFork();
        testBufferSizePreparation();
        testDigitalSilence();
#endif
        DeReverbProcessor processor;
        processor.setNonRealtime (true);
        processor.prepareToPlay (48000, 257);
        require (processor.isReady(), processor.statusText().toRawUTF8());
        #if DEREVERB_FASTENHANCER_PROTOTYPE
        require (processor.getLatencySamples() == 3584, "Expected common four-model 74.67 ms PDC");
        #elif DEREVERB_UVR_PROTOTYPE
        require (processor.getLatencySamples() > 80000, "Expected UVR latency plus SRC buffering");
#else
        require (processor.getLatencySamples() == 5760, "Expected fixed 120 ms latency");
#endif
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
#if DEREVERB_FASTENHANCER_PROTOTYPE
        processor.parameters.getParameter ("modelSize")->setValueNotifyingHost (1.0f);
#endif
        processor.parameters.getParameter ("cleanLevel")->setValueNotifyingHost (0.0f);
        processor.parameters.getParameter ("reverbLevel")->setValueNotifyingHost (1.0f);
        juce::MemoryBlock state;
        processor.getStateInformation (state);
        DeReverbProcessor restored;
        restored.setStateInformation (state.getData(), static_cast<int> (state.getSize()));
        require (std::abs (restored.parameters.getRawParameterValue ("strength")->load() - 37.0f) < 0.01f,
                 "Parameter state did not round-trip");
        require (restored.parameters.getRawParameterValue ("mode")->load() == 1.0f,
                 "Mode did not round-trip");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        require (restored.parameters.getRawParameterValue ("modelSize")->load() == 1.f, "Model size did not round-trip");
#endif
        require (restored.parameters.getRawParameterValue ("cleanLevel")->load() == -60.0f
                 && restored.parameters.getRawParameterValue ("reverbLevel")->load() == 12.0f,
                 "Stem controls did not round-trip");
        auto legacy = processor.parameters.copyState();
        for (const auto* id : { "cleanLevel", "reverbLevel", "mode", "modelSize" })
            legacy.removeChild (legacy.getChildWithProperty ("id", id), nullptr);
        juce::MemoryBlock legacyState;
        juce::AudioProcessor::copyXmlToBinary (*legacy.createXml(), legacyState);
        restored.setStateInformation (legacyState.getData(), static_cast<int> (legacyState.getSize()));
        require (std::abs (restored.parameters.getRawParameterValue ("cleanLevel")->load()) < 1e-6f
                 && std::abs (restored.parameters.getRawParameterValue ("reverbLevel")->load() + 60.0f) < 1e-6f
                 && restored.parameters.getRawParameterValue ("mode")->load() < 0.5f,
                 "Legacy preset retained delta monitor or newer model selection");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        require (restored.parameters.getRawParameterValue ("modelSize")->load() < .5f,
                 "Legacy preset did not select Small");
#endif
        processor.releaseResources();
        for (const double rate : { 44100.0, 96000.0, 192000.0 })
        {
            processor.prepareToPlay (rate, 257);
            require (processor.isReady(), processor.statusText().toRawUTF8());
#if DEREVERB_FASTENHANCER_PROTOTYPE
            require (processor.getLatencySamples() > rate * (2560.0 / 48000.0), "Resampling delay missing from PDC");
            require (processor.getTailLengthSeconds() > processor.getLatencySamples() / rate + 0.021,
#else
            require (processor.getLatencySamples() > rate * 0.120, "Resampling delay missing from PDC");
            require (processor.getTailLengthSeconds() > processor.getLatencySamples() / rate + 0.039,
#endif
                     "Tail duration did not include filter support beyond PDC");
            #if DEREVERB_UVR_PROTOTYPE
            if (rate != 44100)
#endif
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
