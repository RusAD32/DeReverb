#include "PluginProcessor.h"
#if !DEREVERB_FASTENHANCER_PROTOTYPE
#include <DeReverbModel.h>
#endif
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
#include <ctime>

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

void testVariablePlaybackRate()
{
    DeReverbProcessor processor;
    TestPlayHead head;
    processor.setPlayHead (&head);
    processor.setNonRealtime (true);
    processor.prepareToPlay (48000, 512);
    require (processor.isReady(), processor.statusText().toRawUTF8());
    juce::MidiBuffer midi;
    const auto render = [&] (int count)
    {
        juce::AudioBuffer<float> audio (2, count);
        for (int ch = 0; ch < audio.getNumChannels(); ++ch)
            std::fill_n (audio.getWritePointer (ch), count, 0.1f);
        processor.processBlockBypassed (audio, midi);
        return audio.getMagnitude (0, count);
    };
    const auto checkSpeed = [&] (double speed, juce::int64 start)
    {
        const auto latency = processor.getLatencySamples();
        int elapsed = 0;
        int block = 0;
        const int sizes[] { 257, 512, 127, 343 };
        while (elapsed < latency + 4096)
        {
            const auto count = sizes[block++ % 4];
            head.cursor = start + std::llround (elapsed * speed);
            const auto output = render (count);
            if (elapsed > latency + 1024)
                require (output > 0.09f, "Changing timeline speed silenced steady audio");
            elapsed += count;
        }
        return start + std::llround (elapsed * speed);
    };
    auto next = checkSpeed (2.0, head.cursor);
    for (const int seek : { 96000, -48000 })
    {
        head.cursor = next + seek;
        require (render (257) == 0.f, "Seek at 2x leaked the old delay buffer");
        next = checkSpeed (2.0, head.cursor + 514);
    }
    next = checkSpeed (0.5, next);
    checkSpeed (1.0, next);
    processor.setPlayHead (nullptr);
}

#if DEREVERB_LOCAL_MODEL_SET
constexpr int fastIndex = 2;
constexpr int qualityDelayOffset = 4096;
#else
constexpr int fastIndex = 1;
constexpr int qualityDelayOffset = 0;
#endif

void selectModel(DeReverbProcessor& processor, int index)
{
    auto& mode = *processor.parameters.getParameter ("mode");
    mode.setValueNotifyingHost (mode.convertTo0to1 (static_cast<float> (index)));
}

#if DEREVERB_LOCAL_MODEL_SET
void testThreeModelLatency()
{
    DeReverbProcessor processor;
    require (! processor.parameters.getParameter ("mode")->isAutomatable(), "Model selection can change host latency");
    processor.prepareToPlay (48000, 512);
    for (const int index : { 0, 1, 2 })
    {
        selectModel(processor, index);
        processor.applyProcessingOptions();
        require (processor.isReady() && processor.getLatencySamples() == (index == 0 ? 8192 : 4096),
                 "Model switch did not update host latency");
    }
}
#endif

#if DEREVERB_FASTENHANCER_PROTOTYPE

void testSafeModeConfiguration()
{
    constexpr int syncLatency = 4096 + qualityDelayOffset;
    constexpr int asyncLatency = 5632 + qualityDelayOffset;
    constexpr int safeLatency = 15872 + qualityDelayOffset;
    DeReverbProcessor p;
    require (p.parameters.getRawParameterValue ("mode")->load() == 0.f, "New instance must default to Quality");
    auto* safe = p.parameters.getParameter ("safeMode");
    require (safe && ! safe->isAutomatable() && safe->getValue() == 0.f, "Safe mode must be opt-in and non-automatable");
    auto& sync = *p.parameters.getParameter ("syncMode");
    require (! sync.isAutomatable() && sync.getValue() == 1.f, "Sync must default on and be non-automatable");
    p.prepareToPlay (48000, 257);
    require (p.isReady() && p.getLatencySamples() == syncLatency, "Sync must remove the scheduling reserve");
    safe->setValueNotifyingHost (1.f);
    p.applyProcessingOptions();
    require (p.getLatencySamples() == syncLatency, "Safe mode must be inactive in Sync");
    safe->setValueNotifyingHost (0.f);
    sync.setValueNotifyingHost (0.f);
    p.applyProcessingOptions();
    require (p.isReady() && p.getLatencySamples() == asyncLatency, "Async latency changed");
    p.setNonRealtime (true);
    safe->setValueNotifyingHost (1.f);
    p.applyProcessingOptions();
    require (p.isReady() && ! p.isSuspended() && p.getLatencySamples() == safeLatency,
             "Safe mode must report 256 ms reserve plus model latency");
    p.parameters.getParameter ("strength")->setValueNotifyingHost (0.f);
    juce::MidiBuffer midi;
    const auto testLength = safeLatency + 1024;
    for (int pos = 0; pos < testLength; pos += 257)
    {
        const auto count = std::min (257, testLength - pos);
        juce::AudioBuffer<float> audio (2, count); audio.clear();
        if (pos == 0) for (int ch = 0; ch < 2; ++ch) audio.setSample (ch, 0, 0.5f);
        p.processBlock (audio, midi);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < count; ++i)
                require (audio.getSample (ch, i) == (pos + i == safeLatency ? 0.5f : 0.f), "Safe mode dry delay differs from reported PDC");
    }
    juce::MemoryBlock saved; p.getStateInformation (saved);
    DeReverbProcessor restored;
    restored.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
    restored.prepareToPlay (48000, 257);
    require (restored.isReady() && restored.getLatencySamples() == safeLatency
             && restored.parameters.getRawParameterValue ("mode")->load() == 0.f,
             "Saved safe mode or Quality selection was lost on load");
    p.suspendProcessing (true);
    safe->setValueNotifyingHost (0.f); p.applyProcessingOptions();
    require (p.isSuspended() && p.getLatencySamples() == asyncLatency, "Reconfiguration did not preserve suspension or restore normal latency");
    p.suspendProcessing (false);
    // State may arrive after prepare, with the editor closed. The processor's
    // configuration timer must apply it independently of GUI controls.
    p.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
    juce::Thread::sleep (120); juce::Timer::callPendingTimersSynchronously();
    require (p.getLatencySamples() == safeLatency, "Restored safe mode was not applied with the editor closed");
    auto oldState = p.parameters.copyState();
    oldState.removeChild (oldState.getChildWithProperty ("id", "safeMode"), nullptr);
    oldState.removeChild (oldState.getChildWithProperty ("id", "syncMode"), nullptr);
    juce::MemoryBlock legacy;
    juce::AudioProcessor::copyXmlToBinary (*oldState.createXml(), legacy);
    p.setStateInformation (legacy.getData(), static_cast<int> (legacy.getSize()));
    p.applyProcessingOptions();
    require (p.getLatencySamples() == syncLatency && p.parameters.getRawParameterValue ("mode")->load() == 0.f,
             "Old projects must default to Sync and retain Quality selection");
    std::cout << "PASS: Quality default, Safe mode PDC/dry alignment, saved state, closed-editor recall, legacy recall and suspension\n";
}
#endif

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
                p.parameters.getParameter ("reverbEnabled")->setValueNotifyingHost (sum ? 1.0f : 0.0f);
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
#if DEREVERB_LOCAL_MODEL_SET
    for (const int scenario : { 0, 1, 2 })
#elif DEREVERB_FASTENHANCER_PROTOTYPE
    for (const int scenario : { 0, 1, 4, 5 })
#else
    for (const int scenario : { 0, 1, 4, 5 })
#endif
    {
        int mode = scenario < 4 ? scenario : scenario == 4 ? 0 : scenario == 5 ? 1 : scenario == 6 ? 2 : 0;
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
            if (scenario >= 4 && frame == 15) mode = scenario == 4 ? 1 : scenario == 5 ? 0 : scenario == 6 ? 1 : 2;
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
#if DEREVERB_LOCAL_MODEL_SET
    for (const int selection : { 0, 1, 2 })
#elif DEREVERB_FASTENHANCER_PROTOTYPE
    for (const int selection : { 0, 1 })
#endif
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
#if DEREVERB_FASTENHANCER_PROTOTYPE
            selectModel(p, selection);
#endif
            if (reconstruct)
            {
                auto* reverb = p.parameters.getParameter ("reverbLevel");
                reverb->setValueNotifyingHost (reverb->convertTo0to1 (0));
                p.parameters.getParameter ("reverbEnabled")->setValueNotifyingHost (1.0f);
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
#if DEREVERB_FASTENHANCER_PROTOTYPE
                    require (! p.statusText().contains ("Sleeping"), "FastEnhancer reset its history during digital silence");
#else
                    require (p.statusText().contains ("Sleeping"), "Digital-zero gap did not suspend inference");
#endif
                    checkedSleep = true;
                }
                if (! checkedQuiet && pos + n >= rate * 1.6)
                {
                    require (! p.statusText().contains ("Sleeping"), "Extremely quiet nonzero audio did not wake inference");
                    checkedQuiet = true;
                }
            }
#if DEREVERB_FASTENHANCER_PROTOTYPE
            require (! p.statusText().contains ("Sleeping"), "Final digital silence reset FastEnhancer");
            if (! reconstruct)
            {
                dereverb::HostRateEngine reference ([selection]
                    { return dereverb::makeEmbeddedFastEnhancerModel (selection); },
                    2, rate, false, 4097, 0, true);
                juce::AudioBuffer<float> expected (2, count);
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < count; ++i) expected.setSample (ch, i, source (i, ch));
                reference.process (expected.getArrayOfWritePointers(), count, 1, 1, true);
                for (int ch = 0; ch < 2; ++ch)
                    for (int i = 0; i < count; ++i)
                        require (std::abs (result.getSample (ch, i) - expected.getSample (ch, i)) < 1e-6f,
                            "Digital silence changed audio versus continuous model inference");
            }
#else
            require (p.statusText().contains ("Sleeping"), "Final digital-zero gap did not suspend");
#endif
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
        std::optional<dereverb::SignalPeaks> referencePeaks;
        const auto input = [rate] (int i)
        {
            return i < rate / 10 ? 0.0f : static_cast<float> (0.1 * std::sin (0.03 * i));
        };
        const auto render = [&] (float cleanDb, float reverbDb, bool bypass)
        {
            DeReverbProcessor p;
            p.setNonRealtime (true);
            p.levelMeters.setActive (true);
            p.parameters.getParameter ("strength")->setValueNotifyingHost (0.37f);
            for (const auto control : { std::pair { "cleanLevel", cleanDb }, std::pair { "reverbLevel", reverbDb } })
            {
                auto* parameter = p.parameters.getParameter (control.first);
                // Leave disabled stems at unity: a broken Enable path must
                // not be masked by also putting the corresponding dial at mute.
                parameter->setValueNotifyingHost (parameter->convertTo0to1 (control.second <= -60 ? 0 : control.second));
            }
            p.parameters.getParameter ("cleanEnabled")->setValueNotifyingHost (cleanDb > -60 ? 1.0f : 0.0f);
            p.parameters.getParameter ("reverbEnabled")->setValueNotifyingHost (reverbDb > -60 ? 1.0f : 0.0f);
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
            const auto peaks = p.levelMeters.readAndReset();
            require (peaks.input > 0.09f && peaks.clean > 1e-6f, "Processor did not publish live input and clean meters");
            if (! bypass)
            {
                if (referencePeaks)
                    require (std::abs (peaks.clean - referencePeaks->clean) < 1e-7f
                             && std::abs (peaks.reverb - referencePeaks->reverb) < 1e-7f,
                             "Fader/Enable changes altered pre-fader stem metering");
                else referencePeaks = peaks;
            }
            return result;
        };
        const auto clean = render (0, -60, false);
        const auto removed = render (-60, 0, false);
        const auto sum = render (0, 0, false);
        const auto muted = render (-60, -60, false);
        const auto bypass = render (-60, -60, true);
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

#if DEREVERB_FASTENHANCER_PROTOTYPE
void testHostSilenceResume()
{
    for (const int selection : { 0, 1 })
      for (const double rate : { 48000.0, 44100.0 })
      for (const int silence : { 1, 2 })
    {
        const auto render = [&] (bool hostPause)
        {
            DeReverbProcessor p;
            TestPlayHead head;
            p.setPlayHead (&head);
            p.setNonRealtime (true);
            selectModel(p, selection);
            p.parameters.getParameter ("silenceMode")->setValueNotifyingHost (silence / 2.f);
            p.prepareToPlay (rate, 257);
            require (p.isReady(), p.statusText().toRawUTF8());
            const auto tail = p.getTailLengthSeconds();
            require (tail >= 2.0 + p.getLatencySamples()/rate + 1024.0/48000.0 - 1e-9,
                     "Host tail omits two-second neural drain");
            require (tail < 3.0, "Unreasonably long host tail");
            // Conservative constant tail remains valid if a host caches it.
            p.parameters.getParameter ("silenceMode")->setValueNotifyingHost (0.f);
            require (p.getTailLengthSeconds() == tail, "Silence choice changed the cached host tail");
            p.parameters.getParameter ("silenceMode")->setValueNotifyingHost (silence / 2.f);
            const int resume = static_cast<int> (std::ceil ((tail + .6)*rate));
            const int count = resume + 12000 + p.getLatencySamples();
            juce::MidiBuffer midi;
            std::vector<float> result;
            for (int pos = 0; pos < count;)
            {
                const int n = std::min ({ 257, count-pos, pos < resume ? resume-pos : count-pos });
                juce::AudioBuffer<float> audio (2, n); audio.clear();
                for (int i = 0; i < n; ++i)
                {
                    const int at = pos+i;
                    const float value = at < 12000 ? static_cast<float> (.1*std::sin (.031*at))
                        : at >= resume && at < resume+10000
                            ? static_cast<float> (.08*std::sin (.047*(at-resume))+.03*std::sin (.173*(at-resume))) : 0.f;
                    audio.setSample (0, i, value); audio.setSample (1, i, value);
                }
                head.cursor = 123456 + pos + (hostPause && pos >= resume ? static_cast<juce::int64> (rate*7.123) : 0);
                p.processBlock (audio, midi);
                if (pos >= resume)
                    result.insert (result.end(), audio.getReadPointer (0), audio.getReadPointer (0)+n);
                pos += n;
            }
            require (p.statusText().contains ("Late hops 0") && p.statusText().contains ("Dropped 0"),
                     "Host silence resume caused scheduler errors");
            // A jump while the resumed phrase has not drained is a seek.
            // Both directions must still discard the old stream.
            for (const auto jump : { static_cast<juce::int64> (rate*10), -static_cast<juce::int64> (rate*20) })
            {
                head.cursor += jump;
                juce::AudioBuffer<float> seek (2, 257);
                for (int ch = 0; ch < 2; ++ch) std::fill_n (seek.getWritePointer (ch), 257, .1f);
                p.processBlock (seek, midi);
                require (seek.getMagnitude (0, 257) == 0, "Seek retained pre-jump audio");
            }
            p.setPlayHead (nullptr);
            return result;
        };
        const auto expected = render (false), resumed = render (true);
        require (expected.size() == resumed.size(), "Host resume length changed");
        double energy = 0;
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            require (std::abs (expected[i]-resumed[i]) < 1e-7f, "Host silence resume reset the frozen stream");
            energy += std::abs (resumed[i]);
        }
        require (energy > .01, "Host resume lost the phrase");
    }
}

void testLongSilencePause()
{
    for (const int selection : { 0, 1 })
      for (const int silence : { 1, 2 })
    {
        std::vector<float> resumed[2];
        for (int trial = 0; trial < 2; ++trial)
        {
            DeReverbProcessor p;
            p.setNonRealtime (true);
            selectModel(p, selection);
            p.parameters.getParameter ("silenceMode")->setValueNotifyingHost (static_cast<float> (silence) / 2);
            p.prepareToPlay (48000, 512);
            require (p.isReady(), p.statusText().toRawUTF8());
            const auto second = 24000 + (trial == 0 ? 100 : 200) * 2560;
            const auto count = second + 12000 + p.getLatencySamples();
            juce::MidiBuffer midi;
            resumed[trial].resize (10000);
            for (int pos = 0; pos < count; pos += 257)
            {
                const auto n = std::min (257, count-pos);
                juce::AudioBuffer<float> audio (2, n);
                for (int i = 0; i < n; ++i)
                {
                    const auto sample = pos+i;
                    float value = 0;
                    if (sample >= 4800 && sample < 19200) value = static_cast<float> (.1*std::sin (.031*(sample-4800)));
                    if (sample >= second && sample < second+10000) value = static_cast<float> (.1*std::sin (.037*(sample-second))+.02*std::sin (.173*(sample-second)));
                    audio.setSample (0, i, value); audio.setSample (1, i, value);
                }
                p.processBlock (audio, midi);
                for (int i = 0; i < n; ++i)
                {
                    require (std::isfinite (audio.getSample (0, i)), "Pause produced non-finite output");
                    require (audio.getSample (0, i) == audio.getSample (1, i), "Pause diverged dual mono");
                    const auto index = pos+i-second-p.getLatencySamples();
                    if (index >= 0 && index < 10000) resumed[trial][static_cast<std::size_t> (index)] = audio.getSample (0, i);
                }
            }
            require (p.statusText().contains ("Late hops 0") && p.statusText().contains ("Dropped 0"), "Long pause caused scheduler errors");
        }
        double energy = 0;
        for (std::size_t i = 0; i < resumed[0].size(); ++i)
        {
            require (std::abs (resumed[0][i]-resumed[1][i]) < 1e-6f, "Resumed phrase changed with pause duration on the same analysis grid");
            energy += std::abs (resumed[0][i]);
        }
        require (energy > .01, "Pause lost the resumed phrase");
    }
}
#endif

void testRepeatPlayback()
{
#if DEREVERB_LOCAL_MODEL_SET
    const std::vector<int> testModes{0,1,2};
#else
    const std::vector<int> testModes{0,1};
#endif
    for (const int mode : testModes)
      for (const double rate : { 48000.0, 44100.0 })
    {
        DeReverbProcessor p;
        TestPlayHead playHead;
        p.setPlayHead (&playHead);
        p.setNonRealtime (true);
        selectModel(p, mode);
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
        }, 2, rate, false, 0, 0, true);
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

int main (int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
#if DEREVERB_FASTENHANCER_PROTOTYPE
        if (argc > 1 && juce::String (argv[1]) == "--safe-mode-only") { testSafeModeConfiguration(); return 0; }
        if (argc > 1 && juce::String (argv[1]) == "--transport-rate-only") { testVariablePlaybackRate(); return 0; }
        if (argc > 1 && juce::String (argv[1]) == "--render-input")
        {
            require (argc >= 5, "Usage: --render-input input output model-index [block=257] [realtime=0] [zero-floor=0] [silence=0|1|2] [simulate-host-suspend=0] [toggle-reverb=0]");
            const int selection = std::stoi (argv[4]);
            const int block = argc > 5 ? std::stoi (argv[5]) : 257;
            const bool realtime = argc > 6 && std::stoi (argv[6]) != 0;
            const float floor = argc > 7 ? std::stof (argv[7]) : 0.0f;
            const int silence = argc > 8 ? std::stoi (argv[8]) : 2;
            const bool hostSuspend = argc > 9 && std::stoi (argv[9]) != 0;
            const bool toggleReverb = argc > 10 && std::stoi (argv[10]) != 0;
            require (selection >= 0 && selection < dereverb::embeddedModelCount && block > 0, "Invalid render options");
            require (silence >= 0 && silence <= 2, "Invalid silence mode");
            juce::AudioFormatManager formats; formats.registerBasicFormats();
            std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (juce::File (argv[2])));
            require (reader && reader->numChannels >= 1 && reader->numChannels <= 2, "Cannot read input");
            TestPlayHead playHead;
            DeReverbProcessor p;
            auto layout = p.getBusesLayout();
            const auto channels = static_cast<int> (reader->numChannels);
            layout.inputBuses.set (0, channels == 1 ? juce::AudioChannelSet::mono() : juce::AudioChannelSet::stereo());
            layout.outputBuses.set (0, layout.inputBuses[0]);
            require (p.setBusesLayout (layout), "Cannot set render layout");
            selectModel(p, selection);
            p.parameters.getParameter ("silenceMode")->setValueNotifyingHost (static_cast<float> (silence) / 2);
            // Match knob automation in offline and paced renders. Keep the
            // clean stem audible while switching the removed stem at unity.
            if (toggleReverb)
            {
                auto* level = p.parameters.getParameter ("reverbLevel");
                level->setValueNotifyingHost (level->convertTo0to1 (0.f));
                p.parameters.getParameter ("reverbEnabled")->setValueNotifyingHost (0.f);
            }
            p.setNonRealtime (! realtime);
            p.setPlayHead (&playHead);
            p.prepareToPlay (reader->sampleRate, block);
            require (p.isReady(), p.statusText().toRawUTF8());
            const auto length = static_cast<int> (reader->lengthInSamples);
            juce::AudioBuffer<float> data (channels, length + p.getLatencySamples());
            data.clear(); reader->read (&data, 0, length, 0, true, true);
            if (floor != 0)
                for (int ch = 0; ch < channels; ++ch)
                    for (int i = 0; i < data.getNumSamples(); ++i)
                        if (data.getSample (ch, i) == 0) data.setSample (ch, i, floor);
            juce::MidiBuffer midi;
            const auto begin = juce::Time::getMillisecondCounterHiRes();
            const auto cpuBegin = std::clock();
            const auto paceBegin = std::chrono::steady_clock::now();
            double maxWakeLateMs = 0, maxCallbackMs = 0;
            int wakeOverBlock = 0, callbackOverBlock = 0;
            bool reverbOn = false;
            juce::int64 zeros = 0, skipped = 0;
            bool outputZero = false;
            const auto drain = static_cast<juce::int64> (std::ceil (p.getTailLengthSeconds()*reader->sampleRate));
            for (int pos = 0; pos < data.getNumSamples(); pos += block)
            {
                const auto n = std::min (block, data.getNumSamples() - pos);
                juce::AudioBuffer<float> audio (data.getArrayOfWritePointers(), channels, pos, n);
                bool inputZero = true;
                for (int ch = 0; inputZero && ch < channels; ++ch)
                    for (int i = 0; inputZero && i < n; ++i) inputZero = audio.getSample (ch, i) == 0;
                const bool skip = hostSuspend && silence > 0 && inputZero && outputZero && zeros >= drain;
                zeros = inputZero ? std::min (zeros+n, drain) : 0;
                playHead.cursor = 123456 + pos;
                if (toggleReverb)
                {
                    const bool enabled = (static_cast<int> (pos / reader->sampleRate) % 2) != 0;
                    if (enabled != reverbOn)
                    {
                        p.parameters.getParameter ("reverbEnabled")->setValueNotifyingHost (enabled ? 1.f : 0.f);
                        reverbOn = enabled;
                    }
                }
                const auto callBegin = std::chrono::steady_clock::now();
                const double blockMs = 1000.0 * n / reader->sampleRate;
                const auto wakeLateMs = std::chrono::duration<double, std::milli> (callBegin - paceBegin).count()
                    - 1000.0 * pos / reader->sampleRate;
                if (realtime)
                {
                    maxWakeLateMs = std::max (maxWakeLateMs, wakeLateMs);
                    wakeOverBlock += wakeLateMs > blockMs;
                }
                if (skip) skipped += n;
                else p.processBlock (audio, midi);
                const auto callbackMs = std::chrono::duration<double, std::milli> (
                    std::chrono::steady_clock::now() - callBegin).count();
                maxCallbackMs = std::max (maxCallbackMs, callbackMs);
                callbackOverBlock += callbackMs > blockMs;
                outputZero = true;
                for (int ch = 0; outputZero && ch < channels; ++ch)
                    for (int i = 0; outputZero && i < n; ++i) outputZero = audio.getSample (ch, i) == 0;
                if (realtime)
                    std::this_thread::sleep_until (paceBegin + std::chrono::duration_cast<std::chrono::steady_clock::duration> (
                        std::chrono::duration<double> ((pos+n) / reader->sampleRate)));
            }
            p.setPlayHead (nullptr);
            const auto processCpu = static_cast<double> (std::clock()-cpuBegin)/CLOCKS_PER_SEC;
            require (p.isReady(), p.statusText().toRawUTF8());
            const auto output = juce::File (argv[3]); output.deleteFile();
            std::unique_ptr<juce::OutputStream> stream = output.createOutputStream();
            juce::WavAudioFormat wav;
            auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions()
                .withSampleRate (reader->sampleRate).withNumChannels (channels).withBitsPerSample (24));
            require (writer && writer->writeFromAudioSampleBuffer (data, p.getLatencySamples(), length), "Cannot write render");
            auto object = std::make_unique<juce::DynamicObject>();
            object->setProperty ("latency_samples", p.getLatencySamples());
            object->setProperty ("status", p.statusText());
            object->setProperty ("zero_floor", floor);
            object->setProperty ("silence_mode", silence);
            object->setProperty ("reported_tail_seconds", p.getTailLengthSeconds());
            object->setProperty ("host_skipped_samples", skipped);
            object->setProperty ("process_cpu_seconds", processCpu);
            object->setProperty ("elapsed_seconds", (juce::Time::getMillisecondCounterHiRes() - begin) / 1000.0);
            object->setProperty ("toggle_reverb", toggleReverb);
            object->setProperty ("max_wake_late_ms", maxWakeLateMs);
            object->setProperty ("wake_late_over_block", wakeOverBlock);
            object->setProperty ("max_callback_ms", maxCallbackMs);
            object->setProperty ("callback_over_block", callbackOverBlock);
            object->setProperty ("debug_log", p.getDebugLogFile().getFullPathName());
            object->setProperty ("overload_lamp", p.processingWarningState().lamp);
            object->setProperty ("overload_message", p.processingWarningState().message);
            std::cout << juce::JSON::toString (juce::var (object.release()), true) << '\n';
            return 0;
        }
#if DEREVERB_LOCAL_MODEL_SET
        testThreeModelLatency();
#endif
        testSafeModeConfiguration();
        testVariablePlaybackRate();
        testLongSilencePause();
        testHostSilenceResume();
        const auto snapshot = juce::SystemStats::getEnvironmentVariable ("DEREVERB_EDITOR_SNAPSHOT", {});
        if (snapshot.isNotEmpty())
        {
            DeReverbProcessor p;
            p.prepareToPlay (48000, 512);
            auto* editor = p.createEditor();
            juce::DocumentWindow window ("DeReverb editor check", juce::Colours::black, juce::DocumentWindow::closeButton);
            window.setContentOwned (editor, true);
            window.setVisible (true);
            juce::ComboBox* model = nullptr;
            for (auto* child : editor->getChildren())
                if (auto* combo=dynamic_cast<juce::ComboBox*>(child); combo && combo->getItemText(0)=="Model A - Fast") model=combo;
            require(model && model->getNumItems()==dereverb::embeddedModelCount,"Missing model choices");
            model->setSelectedId(fastIndex + 1,juce::sendNotificationSync);
            require(p.parameters.getRawParameterValue("mode")->load()==fastIndex,"Fast selector did not update parameter");
            require(model->getItemText(1)=="Model B - Quality","Model B label missing");
            const auto image = editor->createComponentSnapshot (editor->getLocalBounds());
            auto stream = juce::File (snapshot).createOutputStream();
            require (stream != nullptr, "Cannot write editor snapshot");
            stream->setPosition (0);
            stream->truncate();
            juce::PNGImageFormat png;
            require (png.writeImageToStream (image, *stream), "Cannot encode editor snapshot");
            std::cout << "PASS: native editor Model A/B selector\n";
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
        require (processor.getLatencySamples() == 4096 + qualityDelayOffset, "Expected Model B Sync PDC");
        #elif DEREVERB_UVR_PROTOTYPE
        require (processor.getLatencySamples() > 80000, "Expected UVR latency plus SRC buffering");
#else
        require (processor.getLatencySamples() == 2880, "Expected fixed Sync latency");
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
        processor.parameters.getParameter ("silenceMode")->setValueNotifyingHost (0.0f);
#endif
        processor.parameters.getParameter ("cleanLevel")->setValueNotifyingHost (0.0f);
        processor.parameters.getParameter ("reverbLevel")->setValueNotifyingHost (1.0f);
        juce::MemoryBlock state;
        processor.getStateInformation (state);
        DeReverbProcessor restored;
        restored.setStateInformation (state.getData(), static_cast<int> (state.getSize()));
        require (std::abs (restored.parameters.getRawParameterValue ("strength")->load() - 37.0f) < 0.01f,
                 "Parameter state did not round-trip");
        require (restored.parameters.getRawParameterValue ("mode")->load() ==
#if DEREVERB_FASTENHANCER_PROTOTYPE
                     static_cast<float> (fastIndex),
#else
                     1.0f,
#endif
                 "Mode did not round-trip");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        require (restored.parameters.getRawParameterValue ("silenceMode")->load() == 0.f, "Silence mode did not round-trip");
#endif
        require (restored.parameters.getRawParameterValue ("cleanLevel")->load() == -60.0f
                 && restored.parameters.getRawParameterValue ("reverbLevel")->load() == 6.0f,
                 "Stem controls did not round-trip");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        require(processor.parameters.getParameter("modelSize")==nullptr,"Retired model-size parameter still exposed");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        {
            auto legacy=processor.parameters.copyState();legacy.setProperty("modelSetVersion",1,nullptr);
            legacy.getChildWithProperty("id","mode").setProperty("value",1.f,nullptr);
            juce::MemoryBlock bytes;juce::AudioProcessor::copyXmlToBinary(*legacy.createXml(),bytes);
            restored.setStateInformation(bytes.getData(),static_cast<int>(bytes.getSize()));
            require(restored.parameters.getRawParameterValue("mode")->load()==fastIndex && restored.parameters.getParameter("mode")->getValue()==1.f,"Legacy Model A preset/automation endpoint changed");
            processor.parameters.getParameter("mode")->setValueNotifyingHost(1.f);
            processor.getStateInformation(bytes);restored.setStateInformation(bytes.getData(),static_cast<int>(bytes.getSize()));
            require(restored.parameters.getRawParameterValue("mode")->load()==fastIndex,"Model A state did not round-trip");
        }
#endif
        auto oldFourModel=processor.parameters.copyState();
        oldFourModel.removeProperty("modelSetVersion",nullptr);
        juce::ValueTree oldSize("PARAM");oldSize.setProperty("id","modelSize",nullptr);oldSize.setProperty("value",1.f,nullptr);oldFourModel.appendChild(oldSize,nullptr);
        juce::MemoryBlock oldFourModelState;
        juce::AudioProcessor::copyXmlToBinary(*oldFourModel.createXml(),oldFourModelState);
        restored.setStateInformation(oldFourModelState.getData(),static_cast<int>(oldFourModelState.getSize()));
        require(restored.parameters.getRawParameterValue("mode")->load()==0.f,"Old four-model preset did not migrate to Model B");
#endif
        auto legacy = processor.parameters.copyState();
        for (const auto* id : { "cleanLevel", "reverbLevel", "mode", "modelSize", "silenceMode", "cleanEnabled", "reverbEnabled" })
            legacy.removeChild (legacy.getChildWithProperty ("id", id), nullptr);
        juce::MemoryBlock legacyState;
        juce::AudioProcessor::copyXmlToBinary (*legacy.createXml(), legacyState);
        restored.setStateInformation (legacyState.getData(), static_cast<int> (legacyState.getSize()));
        require (std::abs (restored.parameters.getRawParameterValue ("cleanLevel")->load()) < 1e-6f
                 && std::abs (restored.parameters.getRawParameterValue ("reverbLevel")->load()) < 1e-6f
                 && restored.parameters.getRawParameterValue ("cleanEnabled")->load() == 1.0f
                 && restored.parameters.getRawParameterValue ("reverbEnabled")->load() == 0.0f
                 && restored.parameters.getRawParameterValue ("mode")->load() < 0.5f,
                 "Legacy preset retained delta monitor or newer model selection");
#if DEREVERB_FASTENHANCER_PROTOTYPE
        require (restored.parameters.getRawParameterValue ("silenceMode")->load() == 2.f,
                 "Legacy preset did not select the default two-second pause");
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
            require (processor.getLatencySamples() > rate * 0.060, "Resampling delay missing from PDC");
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
