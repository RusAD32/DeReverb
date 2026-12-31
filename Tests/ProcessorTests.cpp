#include "DpdfNetBackend.h"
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

void testMeterBridge()
{
    dereverb::SignalMeters bridge;
    bridge.publish ({ 0.5f, 0.4f, 0.3f });
    require (bridge.readAndReset().input == 0, "Closed editor must not collect meter peaks");
    bridge.setActive (true);
    bridge.publish ({ 0.5f, 0.4f, 0.3f });
    bridge.publish ({ 0.1f, 0.2f, 0.6f });
    const auto held = bridge.readAndReset();
    require (held.input == 0.5f && held.clean == 0.4f && held.reverb == 0.6f, "Quiet callbacks overwrote a transient peak");
    const auto empty = bridge.readAndReset();
    require (empty.input == 0 && empty.clean == 0 && empty.reverb == 0, "Meter peaks did not clear after reading");
    dereverb::SignalPeaks guarded;
    guarded.observe (std::numeric_limits<float>::quiet_NaN(), -1.5f, std::numeric_limits<float>::infinity());
    bridge.publish (guarded);
    const auto safe = bridge.readAndReset();
    require (safe.input == 0 && safe.clean == 1.5f && safe.reverb == 0, "Meter must ignore non-finite values and retain overloads");
    bridge.setActive (false);
    bridge.publish ({ 1, 1, 1 });
    require (bridge.readAndReset().clean == 0, "Meter remained active after editor closed");
}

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
void testRoomLearning (bool gpu = false, int slot = 0, int quality = 2)
{
    const juce::TemporaryFile defaults (".json");
    DeReverbProcessor processor (defaults.getFile());
    require ((slot >= 0 && slot < 4) && quality >= 0 && quality <= 2, "Invalid room test");
    constexpr int hop = 512, cut = 437 * hop;
    const int latency = (slot == 2 ? 4096 : slot == 3 ? 51200 : 8192);
    // With Fast, exercise two estimation refreshes on a real speech fixture.
    // The usual steady tones can leave its agreement gate closed throughout.
    const int length = (slot == 2 ? 720 : 549) * hop + latency;
    const int freezePoint = latency + (slot == 2 ? 526 : 430) * hop;
    const auto set = [&] (const char* id, float value)
    {
        auto* p = processor.parameters.getParameter (id);
        p->setValueNotifyingHost (p->convertTo0to1 (value));
    };
    set ("mode", float (dereverb::modelChoiceForSlot (slot)));
    set (slot == 2 ? "fastRoomQuality" : "roomQuality", float (quality));
    processor.setNonRealtime (true);
    processor.prepareToPlay (48000, 1024);
    require (processor.getLatencySamples() == latency && processor.isReady(), "Room filter changed model latency");
    juce::MemoryBlock speech;
    if (slot == 2)
    {
        const auto file = juce::SystemStats::getEnvironmentVariable ("DEREVERB_FAST_ROOM_FIXTURE", "panel/1.f32");
        require (juce::File::getCurrentWorkingDirectory().getChildFile (file).loadFileAsData (speech)
                 && speech.getSize() == 576000 * sizeof (float), "Supply 12 s mono 48 kHz float32 via DEREVERB_FAST_ROOM_FIXTURE");
    }
    const auto sample = [&speech,slot] (int i)
    {
        if (slot == 2) return static_cast<const float*> (speech.getData())[i % 576000];
        const auto wave = [] (int index)
        {
            const auto t = index / 48000.;
            return std::sin (840 * t + 5.3 * std::sin (t * 13)) * std::sin (5.7 * t)
                 + .4 * std::sin (2764 * t + 2.8 * std::sin (t * 26));
        };
        return static_cast<float> (.08 * (wave (i) + .5 * wave (i - 1803) + .3 * wave (i - 5897)));
    };
    const auto render = [&] (DeReverbProcessor& plugin, int samples, int block, int marker = -1,
                             int split = -1, bool silence = false, std::function<void()> action = {})
    {
        const auto initialLatency = plugin.getLatencySamples();
        plugin.reset();
        juce::AudioBuffer<float> data (2, samples);
        for (int i = 0; i < samples; ++i)
        {
            data.setSample (0, i, silence ? 0.f : sample (i));
            data.setSample (1, i, silence ? 0.f : sample (split >= 0 && i >= split ? i + 99 : i));
        }
        juce::MidiBuffer midi;
        for (int pos = 0; pos < samples;)
        {
            if (pos == marker)
            {
                if (action) action();
                else plugin.resetRoomMemory();
            }
            const int count = std::min (block, (pos < marker ? marker : samples) - pos);
            juce::AudioBuffer<float> chunk (data.getArrayOfWritePointers(), 2, pos, count);
            plugin.processBlock (chunk, midi);
            pos += count;
        }
        require (plugin.isReady() && plugin.getLatencySamples() == initialLatency, "Room event broke audio or PDC");
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < samples; ++i)
                require (std::isfinite (data.getSample (c, i)), "Room processing produced non-finite output");
        return data;
    };
    const auto same = [] (const auto& a, const auto& b, int n, int ch = 0)
    {
        return std::equal (a.getReadPointer (ch), a.getReadPointer (ch) + n, b.getReadPointer (ch));
    };
    require (! processor.hasRoomProfile() && ! processor.isRoomFrozen(), "Room was already learned at startup");
    processor.freezeRoom (true);
    require (! processor.isRoomFrozen(), "Freeze must require a usable profile");
    const auto learned = render (processor, length, 257);
    require (processor.roomProgress() == 100 && processor.hasRoomProfile(), "No profile after active speech");
    require (std::equal (learned.getReadPointer (0), learned.getReadPointer (0) + length,
                         learned.getReadPointer (1)), "Dual-mono learning diverged");
    juce::MemoryBlock normal, saved;
    processor.getStateInformation (normal);
    require (normal.getSize() > 100000 && ! processor.isRoomFrozen(),
             "Automatic retention did not save an adaptive profile");
    const int shortLength = latency + 16000;
    const auto warm = render (processor, shortLength, 431);
    require (! same (learned, warm, shortLength), "Playback reset lost the automatically learned room");
    processor.freezeRoom (true);
    processor.getStateInformation (saved);
    require (processor.hasRoomProfile() && processor.isRoomFrozen() && saved.getSize() > 100000 && saved.getSize() < (slot == 3 ? 700000 : 300000),
             "Frozen mono setup did not save compactly");
    require (processor.saveSettings().wasOk() && defaults.getFile().getSize() < 1024 && processor.hasRoomProfile(),
             "Saving defaults lost or copied the project room");
    {
        const auto cleanStart = std::make_unique<DeReverbProcessor> (defaults.getFile());
        require (! cleanStart->hasRoomProfile() && ! cleanStart->isRoomFrozen() && cleanStart->roomProgress() == 0,
                 "A different recording inherited an existing room profile");
    }

    require (same (warm, render (processor, shortLength, 431), shortLength),
             "Freeze changed the seed or disabled correction");
    DeReverbProcessor restored;
    restored.setNonRealtime (true);
    restored.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
    restored.prepareToPlay (48000, 1024);
    require (restored.hasRoomProfile() && restored.isRoomFrozen() && same (warm, render (restored, shortLength, 512), shortLength),
             "Saved room did not survive project reload");
    if (gpu)
    {
        require (restored.hasGpuAcceleration(), "No GPU device for the room test");
        restored.setGpuEnabled (true);
        for (int i = 0; i < 3000 && restored.isGpuLoading(); ++i) juce::Thread::sleep (10);
        require (restored.isGpuRequested() && ! restored.isGpuLoading() && ! restored.hasGpuFailed(),
                 restored.gpuStatus().toRawUTF8());
        std::cout << restored.gpuStatus() << std::endl;
        const auto device = render (restored, length, 421, cut);
        const auto cpu = render (processor, length, 421, cut);
        require (restored.isGpuRequested() && ! restored.hasGpuFailed() && ! restored.hasRoomProfile(),
                 "Device silently fell back to the CPU or retained the frozen setup");
        for (auto section : { std::pair { 0, cut + latency }, std::pair { cut + latency, length } })
        {
            double error = 0, power = 0;
            for (int i = section.first; i < section.second; ++i)
            {
                const double expected = cpu.getSample (0, i);
                const auto diff = device.getSample (0, i) - expected;
                power += expected * expected;
                error += diff * diff;
            }
            std::cout << "CPU vs GPU room relative RMS " << std::sqrt (error / power) << std::endl;
            require (power > 0 && error < 0.0004 * power, "GPU room recall or reset differs excessively from CPU");
        }
        return;
    }
    if (slot == 0 && quality == 2)
    {
        const auto select = [&] (int model, int filter)
        {
            auto* mode = restored.parameters.getParameter ("mode");
            auto* size = restored.parameters.getParameter (model == 2 ? "fastRoomQuality" : "roomQuality");
            mode->setValueNotifyingHost (mode->convertTo0to1 (float (dereverb::modelChoiceForSlot (model))));
            size->setValueNotifyingHost (size->convertTo0to1 (float (filter)));
            restored.prepareToPlay (48000, 1024);
        };
        select (1, 1);
        require (! restored.hasRoomProfile() && restored.isRoomFrozen(), "Wrong profile on first use of Quality B");
        juce::MidiBuffer midi;
        juce::AudioBuffer<float> rightOnly (2, hop);
        for (int start = 0; start < length; start += hop)
        {
            rightOnly.clear();
            for (int i = 0; i < hop; ++i) rightOnly.setSample (1, i, sample (start + i));
            restored.processBlock (rightOnly, midi);
        }
        require (restored.hasRoomProfile(), "Silent left channel prevented learning on the right");
        juce::MemoryBlock bank;
        restored.getStateInformation (bank);
        require (bank.getSize() > 500000 && bank.getSize() < 520000, "Unexpected multi-model state size");
        const auto partial = render (restored, shortLength, 512);
        require (! std::equal (partial.getReadPointer (0), partial.getReadPointer (0) + shortLength,
                               partial.getReadPointer (1)), "Right-only room incorrectly linked");
        select (0, 1);
        require (! restored.hasRoomProfile(), "Another filter reused the wrong room");
        select (0, 2);
        require (same (warm, render (restored, shortLength, 512), shortLength), "Model switch lost the original room");
        restored.resetRoomMemory();
        require (! restored.hasRoomProfile() && restored.isRoomFrozen(), "Reset should keep other rooms locked");
        select (1, 1);
        const auto untouched = render (restored, shortLength, 512);
        require (restored.hasRoomProfile() && same (partial, untouched, shortLength) && same (partial, untouched, shortLength, 1),
                 "Manual reset changed another model's audio");
        restored.setStateInformation (bank.getData(), int (bank.getSize()));
        restored.prepareToPlay (48000, 1024);
        const auto again = render (restored, shortLength, 512);
        require (same (partial, again, shortLength) && same (partial, again, shortLength, 1),
                 "Partial profile lost at project recall");
        select (0, 2);
        require (same (warm, render (restored, shortLength, 512), shortLength), "Project lost the inactive room");
        select (2, 2);
        restored.freezeRoom (false);
        require (! restored.isRoomFrozen(), "Could not unlock from Fast");
        auto* cutToken = restored.parameters.getParameter ("roomChange");
        cutToken->setValueNotifyingHost (cutToken->convertTo0to1 (25.f));
        restored.processBlock (rightOnly, midi);
        select (0, 2);
        require (restored.hasRoomProfile(), "Fast cleared the saved Quality A profile");
        cutToken->setValueNotifyingHost (cutToken->convertTo0to1 (26.f));
        render (restored, shortLength, 512);
        require (! restored.hasRoomProfile(), "Automated cut retained the active model's profile");
        select (1, 1);
        require (restored.hasRoomProfile(), "Fast or an automated cut erased a different model");
        const auto retained = render (restored, shortLength, 512);
        require (same (partial, retained, shortLength) && same (partial, retained, shortLength, 1),
                 "Automated cut changed the other model's audio");
    }
    restored.resetRoomMemory();
    require (! restored.hasRoomProfile() && ! restored.isRoomFrozen(), "Room reset kept the old setup");
    // The pre-Freeze project format and automatically saved rooms both seed
    // fresh playback with adaptation enabled.
    restored.setStateInformation (normal.getData(), static_cast<int> (normal.getSize()));
    restored.prepareToPlay (48000, 1024);
    require (! restored.isRoomFrozen() && same (warm, render (restored, shortLength, 512), shortLength),
             "Adaptive project recall changed its room or froze it");
    const auto held = render (processor, length, 431);
    juce::MemoryBlock after;
    processor.getStateInformation (after);
    require (after == saved, "A frozen room changed during playback");
    const auto resumed = render (processor, length, 431, 32 * hop, -1, false,
                                 [&] { processor.freezeRoom (false); });
    processor.getStateInformation (after);
    require (processor.hasRoomProfile() && ! processor.isRoomFrozen() && after != normal
             && same (held, resumed, shortLength) && ! same (held, resumed, length),
             "Thaw did not resume live adaptation from the held filter");
    processor.resetRoomMemory();
    processor.prepareToPlay (48000, 1024);
    require (same (learned, render (processor, shortLength, 512), shortLength), "Reset leaked saved state");
    // Freeze during playback after the first fit. Later updates must no
    // longer change the stored room or the ongoing filter.
    juce::MemoryBlock mid;
    const auto live = render (processor, length, 421, freezePoint, -1, false, [&]
    {
        processor.freezeRoom (true);
        processor.getStateInformation (mid);
    });
    processor.getStateInformation (after);
    require (processor.isRoomFrozen() && mid == after && same (learned, live, freezePoint)
             && ! same (learned, live, length), "Live freeze failed to hold the learned filter");
    processor.resetRoomMemory();
    processor.prepareToPlay (48000, 1024);
    const auto reset = render (processor, length, 997, cut);
    require (same (reset, learned, cut + latency) && ! same (reset, learned, length),
             "Explicit room change affected pre-edit audio or did nothing");
    require (processor.roomProgress() < 100 && ! processor.hasRoomProfile(), "Stale fit survived room change");
    // Fork the channels while the first fit is in flight.
    const int split = latency + 377 * hop;
    const auto stereo = render (processor, length + latency, 673, -1, split);
    require (same (learned, stereo, length)
             && ! std::equal (stereo.getReadPointer (0), stereo.getReadPointer (0) + length + latency, stereo.getReadPointer (1)),
             "Stereo fork failed to preserve the learned stream or failed to split");
    require (std::equal (stereo.getReadPointer (0), stereo.getReadPointer (0) + split,
                         stereo.getReadPointer (1)), "Stereo fork altered already emitted audio");
    processor.freezeRoom (true);
    processor.getStateInformation (saved);
    require (saved.getSize() > (slot == 2 ? 275000 : 400000), "Different channels lost their independent room profiles");
    const auto two = render (processor, shortLength, 256);
    restored.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
    restored.prepareToPlay (48000, 1024);
    const auto again = render (restored, shortLength, 1024);
    require (restored.hasRoomProfile() && same (two, again, shortLength) && same (two, again, shortLength, 1),
             "Frozen stereo profiles did not round-trip");
    processor.freezeRoom (false);
    set ("reverbEnabled", 1.f);
    const auto sum = render (processor, length, 421, cut);
    for (int i = latency; i < length; ++i)
        require (std::abs (sum.getSample (0, i) - sample (i - latency)) < 1.e-7f,
                 "Room adaptation or reset broke stem reconstruction");
    set ("reverbEnabled", 0.f);
    auto old = processor.parameters.copyState();
    old.setProperty ("modelSetVersion", 5, nullptr);
    for (const auto* key : { "autoLearn", "roomChange" }) old.removeChild (old.getChildWithProperty ("id", key), nullptr);
    juce::AudioProcessor::copyXmlToBinary (*old.createXml(), saved);
    processor.setStateInformation (saved.getData(), static_cast<int> (saved.getSize()));
    require (processor.parameters.getRawParameterValue ("autoLearn")->load() < .5f,
             "Legacy preset gained room processing");
    processor.prepareToPlay (48000, 1024);
    const auto standard = render (processor, length, 512);
    require (same (standard, learned, latency + 390 * hop) && ! same (standard, learned, length),
             "Room correction timing or legacy passthrough failed");
    set ("autoLearn", 1.f);
    const auto empty = render (processor, length, 1024, -1, -1, true);
    require (! processor.hasRoomProfile() && empty.getMagnitude (0, length) < 1.e-6f,
             "Silent audio created a room profile or noise");

    // A cut inside a model hop moves to the following hop. A preceding
    // spectral stage must delay the event by its own buffering as well.
    set ("syncMode", 0.f);
    processor.prepareToPlay (48000, 1024);
    const auto asyncDelay = processor.getLatencySamples() - latency;
    require (asyncDelay >= 0, "Invalid Async delay");
    const auto async = render (processor, length + asyncDelay, 311, cut);
    require (std::equal (reset.getReadPointer (0) + latency, reset.getReadPointer (0) + length,
                         async.getReadPointer (0) + latency + asyncDelay),
             "Async room change differs from Sync after latency compensation");

    set ("syncMode", 1.f);
    set ("spectralBypass", 0.f);
    set ("spectralAfter", 0.f);
    processor.prepareToPlay (48000, 1024);
    require (processor.getLatencySamples() == latency + 2048, "Unexpected Spectral-before delay");
    const auto pre = render (processor, length, 311);
    processor.resetRoomMemory();
    processor.prepareToPlay (48000, 1024);
    const auto preReset = render (processor, length, 421, cut + 11);
    require (same (pre, preReset, cut + hop + processor.getLatencySamples()) && ! same (pre, preReset, length),
             "Reset did not follow the edit through Spectral-before");

    set ("spectralBypass", 1.f);
    processor.prepareToPlay (44100, 1024);
    const auto converted = render (processor, length, 257);
    require (processor.roomProgress() == 100, "Host rate conversion prevented learning");
    processor.resetRoomMemory();
    processor.prepareToPlay (44100, 1024);
    const auto convertedReset = render (processor, length, 743, cut + 11);
    // Allow one hop for the output resampler's finite impulse response.
    require (same (converted, convertedReset, cut + processor.getLatencySamples() - hop)
             && ! same (converted, convertedReset, length), "Resampled edit lost its reset or arrived early");
    std::cout << "PASS: room filtering, automatic recall, freeze/thaw, reset, stereo fork, stems, migration, silence, Async, Spectral and conversion\n";
}
#endif

void testSpectralSleepAndSwitch()
{
    using Stage = dereverb::SpectralTail;
    constexpr int wake = 51533;
    for (const int blockSize : { 127, 4097 })
    {
        Stage stage (2, 48000), reference (2, 48000);
        const auto run = [&] (int start, int end)
        {
            for (int i = start; i < end; i += blockSize)
            {
                const int n = std::min (blockSize, end - i);
                juce::AudioBuffer<float> data (2, n), control (2, n);
                data.clear();
                for (int j = 0; j < n; ++j)
                {
                    if (i + j < 2111) data.setSample (0, j, 0.1f * std::sin (0.03f * float (i + j)));
                    if (i + j == wake) data.setSample (1, j, 1.e-8f);
                }
                control.makeCopyOf (data);
                stage.process (data.getArrayOfWritePointers(), n, 1.f, 1500, 1);
                reference.process (control.getArrayOfWritePointers(), n, 1.f, 1500, 0);
                for (int j = 0; j < n; ++j)
                {
                    if (i + j < wake)
                        require (data.getSample (0, j) == control.getSample (0, j), "Spectral sleep truncated the tail");
                    if (i + j == wake + Stage::latency)
                        require (std::abs (data.getSample (1, j)) > 1.e-9f, "Spectral lost the quiet right-channel onset");
                    if (i + j >= wake && i + j < wake + Stage::latency)
                        require (std::abs (data.getSample (0, j)) < 1.e-7f, "Spectral replayed pre-sleep audio");
                }
            }
        };
        run (0, wake);
        require (stage.isSleeping() && ! reference.isSleeping(), "Spectral ignored the Silence policy");
        run (wake, wake + 4100);
        require (! stage.isSleeping(), "Spectral failed to wake for a quiet sample");
    }

    // Sustain a signal through a cold start, stop and rapid reversal.
    Stage stage (1, 48000);
    float previous = 0;
    for (int i = 0; i < 43000; ++i)
    {
        const bool off = i < 5003 || (i >= 24713 && i < 33121) || (i >= 39333 && i < 39450);
        float sample = 0.25f;
        auto* mono = &sample;
        stage.process (&mono, 1, 1.f, 450, 2, off);
        if (i >= Stage::latency && i < 5003) require (sample == 0.25f, "Bypassed signal was shifted");
        if (i > Stage::latency) require (std::abs (sample - previous) < 0.002f, "Abrupt Spectral transition");
        if (i == 24000) require (sample < 0.24f, "Spectral did not fade in");
        if (i == 26000) require (! stage.isSleeping() && sample == 0.25f, "Spectral did not fade out");
        previous = sample;
    }
}

void testAdvancedChain()
{
    testSpectralSleepAndSwitch();
    // Bypass the last stage in each order. Compare against both an uninterrupted
    // chain and the first stage alone, including host conversion and non-unity gains.
    for (const int rate : { 48000, 44100 })
        for (const bool post : { false, true })
        {
            DeReverbProcessor p;
            p.setNonRealtime (true);
            const auto param = [&] (const char* id, float value)
            {
                auto& v = *p.parameters.getParameter (id);
                v.setValueNotifyingHost (v.convertTo0to1 (value));
            };
            param ("spectralAfter", post ? 1.f : 0.f);
            param ("spectralStrength", 100.f);
            param ("cleanLevel", -6.f);
            param ("reverbEnabled", 1.f);
            param ("reverbLevel", -15.f);
            const auto* id = post ? "spectralLiveBypass" : "neuralLiveBypass";
            const auto* power = post ? "spectralBypass" : "neuralBypass";
            constexpr int block = 251;
            const auto run = [&] (bool off, bool compare)
            {
                param (power, off ? 1.f : 0.f);
                p.prepareToPlay (rate, block);
                require (p.isReady(), "Live bypass test failed to prepare");
                const int delay = p.getLatencySamples();
                juce::AudioBuffer<float> data (2, block * 230);
                juce::MidiBuffer midi;
                for (int n = 0; n < 230; ++n)
                {
                    if (compare && (n == 110 || n == 170))
                    {
                        param (id, n == 110 ? 1.f : 0.f);
                        p.applyProcessingOptions();
                        require (p.getLatencySamples() == delay, "Audition changed host delay");
                    }
                    juce::AudioBuffer<float> part (data.getArrayOfWritePointers(), 2, n * block, block);
                    for (int i = 0; i < block; ++i)
                    {
                        const int pos = n * block + i;
                        const float x = (pos % 5000 < 2000 ? 0.35f : 0.035f) * std::sin (0.057f * float (pos));
                        part.setSample (0, i, x);
                        part.setSample (1, i, 0.75f * x);
                    }
                    p.processBlock (part, midi);
                }
                return std::pair { std::move (data), delay };
            };
            const auto [wet, total] = run (false, false);
            const auto [switched, liveDelay] = run (false, true);
            const auto [first, firstDelay] = run (true, false);
            require (total == liveDelay && total > firstDelay, "Power did not release stage latency");
            float contrast = 0;
            for (int c = 0; c < 2; ++c)
                for (int i = 113 * block; i < wet.getNumSamples(); ++i)
                {
                    if (i >= 170 * block && i < 173 * block) continue;
                    const float dry = first.getSample (c, i - (total - firstDelay));
                    const float processed = wet.getSample (c, i);
                    const bool bypassed = i < 170 * block;
                    if (bypassed) contrast = std::max (contrast, std::abs (processed - dry));
                    require (std::abs (switched.getSample (c, i) - (bypassed ? dry : processed)) < 1.e-6f,
                             bypassed ? "Bypass did not isolate the stage" : "Stage lost its state during live bypass");
                }
            require (contrast > 0.001f, "Fixture did not exercise the bypassed stage");
        }
    DeReverbProcessor processor;
    processor.setNonRealtime (true);
    auto set = [&] (const char* id, float value)
    {
        auto* parameter = processor.parameters.getParameter (id);
        parameter->setValueNotifyingHost (parameter->convertTo0to1 (value));
    };
    processor.prepareToPlay (48000, 257);
    require (processor.isReady(), processor.statusText().toRawUTF8());
    const auto neuralLatency = processor.getLatencySamples();
    auto& live = *processor.parameters.getParameter ("spectralLiveBypass");
    require (live.isAutomatable() && processor.parameters.getParameter ("neuralLiveBypass")->isAutomatable()
             && ! processor.parameters.getParameter ("spectralBypass")->isAutomatable()
             && ! processor.parameters.getParameter ("neuralBypass")->isAutomatable(), "Stage automation flags are wrong");
    set ("spectralBypass", 0.f);
    // Zero strength makes both routes identical. A hidden neural rebuild or
    // lost delay samples will still produce a measurable discontinuity.
    set ("spectralStrength", 0.f);
    for (const float post : { 1.f, 0.f })
    {
        set ("spectralAfter", post);
        processor.applyProcessingOptions();
        const auto run = [&] (bool toggle)
        {
            processor.reset();
            juce::MidiBuffer midi;
            const int count = 30000 + neuralLatency;
            juce::AudioBuffer<float> samples (2, count);
            for (int pos = 0; pos < count; pos += 257)
            {
                if (toggle && pos > neuralLatency && (pos / 257) % 17 == 0)
                {
                    set ("spectralLiveBypass", 1.f - live.getValue());
                    processor.applyProcessingOptions();
                    require (processor.getLatencySamples() == neuralLatency + 2048, "Live bypass changed PDC");
                }
                const auto n = std::min (257, count - pos);
                juce::AudioBuffer<float> part (samples.getArrayOfWritePointers(), 2, pos, n);
                for (int i = 0; i < n; ++i)
                    for (int ch = 0; ch < 2; ++ch)
                        part.setSample (ch, i, 0.25f * std::sin (0.037f * float (pos + i)));
                processor.processBlock (part, midi);
            }
            return samples;
        };
        const auto steady = run (false), switched = run (true);
        require (steady.getMagnitude (0, steady.getNumSamples()) > 0.001f, "Empty toggle fixture");
        for (int i = 0; i < steady.getNumSamples(); ++i)
            require (steady.getSample (0, i) == switched.getSample (0, i), "Live Spectral switch interrupted neural output");
        set ("spectralLiveBypass", 0.f);
    }
    set ("spectralBypass", 1.f);
    set ("spectralAfter", 1.f);
    set ("spectralStrength", dereverb::SpectralTail::defaultStrengthPercent);
    processor.applyProcessingOptions();
    processor.setAdvancedView (true);
    processor.applyProcessingOptions();
    require (processor.getLatencySamples() == neuralLatency, "Opening Advanced changed latency");
    set ("spectralBypass", 0.0f);
    processor.applyProcessingOptions();
    require (processor.getLatencySamples() == neuralLatency + 2048, "Spectral did not add its delay");
    set ("spectralAfter", 0.0f);
    processor.applyProcessingOptions();
    require (processor.getLatencySamples() == neuralLatency + 2048, "Swapping stage order changed latency");
    set ("neuralBypass", 1.0f);
    processor.applyProcessingOptions();
    require (processor.isReady() && processor.getLatencySamples() == 2048, "Spectral-only latency is incorrect");

    constexpr int size = 24000;
    juce::AudioBuffer<float> input (2, size);
    for (int i = 0; i < size; ++i)
    {
        const auto time = static_cast<float> (i);
        const auto envelope = i % 6000 < 2000 ? 1.0f : 0.12f;
        const auto value = envelope * (0.25f * std::sin (0.031f * time) + 0.11f * std::sin (0.13f * time));
        input.setSample (0, i, value);
        input.setSample (1, i, value * 0.5f);
    }
    const auto render = [&] (int blockSize, bool hostBypass)
    {
        processor.reset();
        juce::MidiBuffer midi;
        juce::AudioBuffer<float> out (2, size);
        out.makeCopyOf (input);
        for (int i = 0; i < size; i += blockSize)
        {
            std::array<float*, 2> data { out.getWritePointer (0, i), out.getWritePointer (1, i) };
            juce::AudioBuffer<float> block (data.data(), 2, std::min (size - i, blockSize));
            if (hostBypass) processor.processBlockBypassed (block, midi);
            else processor.processBlock (block, midi);
        }
        return out;
    };
    const auto dry = render (257, true);
    const auto wet = render (193, false);
    const auto wetOtherBlocks = render (701, false); // May exceed the declared maximum block size.
    set ("chainDelta", 1.0f);
    const auto removed = render (257, false);
    set ("chainBypass", 1.0f);
    const auto bypass = render (257, false);
    set ("chainBypass", 0.0f);
    set ("chainDelta", 0.0f);
    auto maxEffect = 0.0f;
    for (int i = 0; i < size; ++i)
    {
        const auto intended = i >= 2048 ? input.getSample (0, i - 2048) : 0.0f;
        const auto aligned = dry.getSample (0, i);
        const auto filtered = wet.getSample (0, i);
        maxEffect = std::max (maxEffect, std::abs (filtered - aligned));
        require (std::abs (aligned - intended) < 1e-7f, "Host bypass shifted the dry signal");
        require (std::abs (filtered - wetOtherBlocks.getSample (0, i)) < 1e-7f,
                 "Spectral output depends on host block size");
        require (std::abs (wet.getSample (1, i) - filtered * 0.5f) < 1e-7f, "Spectral changed stereo balance");
        require (std::abs (removed.getSample (0, i) - (aligned - filtered)) < 1e-7f, "Global Delta is not aligned");
        require (std::abs (bypass.getSample (0, i) - aligned) < 1e-7f, "Global Bypass did not override Delta");
    }
    require (maxEffect > 1e-3f, "Spectral processing had no audible-scale effect on the fixture");
    for (auto* id : { "bandLow", "bandMid", "bandHigh" }) set (id, 0.0f);
    const auto bandsZero = render (193, false);
    for (int i = 0; i < size; ++i)
        require (std::abs (bandsZero.getSample (0, i) - dry.getSample (0, i)) < 1e-7f,
                 "Zero band strength did not produce aligned dry");
    for (auto* id : { "bandLow", "bandMid", "bandHigh" }) set (id, 100.0f);
    processor.history.setEnabled (true);
    const auto wetWithHistory = render (193, false);
    int column = 0;
    processor.history.drain ([&] (const dereverb::HistoryFeed::Column& c)
    {
        require (column < size / 480 && c.discontinuity == (column == 0), "History timeline mismatch");
        float original = 0, processed = 0;
        for (int i = column * 480; i < (column + 1) * 480; ++i)
            for (int channel = 0; channel < 2; ++channel)
            {
                const auto a = dry.getSample (channel, i);
                const auto b = wet.getSample (channel, i);
                require (wetWithHistory.getSample (channel, i) == b, "Opening History changed audio");
                original = std::max (original, std::abs (a));
                processed = std::max (processed, std::abs (b));
            }
        require (c.original == original && c.processed == processed,
                 "History did not measure aligned stereo peaks");
        ++column;
    });
    require (column == size / 480, "History lost frames");
    processor.history.setEnabled (false);
    processor.spectrum.setEnabled (true);
    const auto temp = juce::File::getSpecialLocation (juce::File::tempDirectory);
    require (processor.setDebugLogging (true, temp), "Could not start spectral diagnostic");
    const auto wetWithViewer = render (193, false);
    processor.setDebugLogging (false);
    const auto log = processor.getDebugLogFile();
    const auto records = juce::StringArray::fromLines (log.loadFileAsString());
    log.deleteFile();
    bool loggedLatency = false;
    for (const auto& line : records)
    {
        const auto event = juce::JSON::parse (line);
        if (event["event"].toString() != "callback") continue;
        require (int (event["latency_samples"]) == processor.getLatencySamples(),
                 "Spectral-only log disagrees with host latency");
        loggedLatency = true;
    }
    require (loggedLatency, "Diagnostic log contained no callback");
    dereverb::SpectrumFeed::Frame frame;
    require (processor.spectrum.take (frame) && frame.channels == 2, "Spectrum frame was not published");
    processor.spectrum.setEnabled (false);
    for (int i = 0; i < size; ++i)
        require (std::abs (wetWithViewer.getSample (0, i) - wet.getSample (0, i)) < 1e-7f,
                 "Opening spectrum capture changed the audio");
    for (int i = 0; i < dereverb::SpectrumFeed::fftSize; ++i)
    {
        const auto n = static_cast<std::size_t> (i);
        require (std::abs (frame.lanes[0][n] - dry.getSample (0, i)) < 1e-7f
                 && std::abs (frame.lanes[1][n] - wet.getSample (0, i)) < 1e-7f,
                 "Spectrum taps are not latency-aligned");
    }

    dereverb::BandStrength bandFilter (48000);
    bandFilter.set ({ { 0.0f, 1.0f, 1.0f }, 350.0f, 3000.0f }, true);
    double lowEnergy = 0.0, highEnergy = 0.0;
    for (int i = 0; i < 8192; ++i)
    {
        const auto phase = 2.0f * juce::MathConstants<float>::pi * static_cast<float> (i) / 48000.0f;
        const auto low = bandFilter.shape (0, std::sin (60.0f * phase));
        const auto high = bandFilter.shape (1, std::sin (7000.0f * phase));
        if (i > 2048) { lowEnergy += low * low; highEnergy += high * high; }
    }
    require (lowEnergy < 0.05 * highEnergy, "Low-band control did not spare the high band");

    set ("spectralTailTime", 100.0f);
    const auto shortTail = render (193, false);
    set ("spectralTailTime", 1500.0f);
    const auto longTail = render (193, false);
    auto tailTimeEffect = 0.0f;
    for (int i = 0; i < size; ++i)
        tailTimeEffect = std::max (tailTimeEffect, std::abs (shortTail.getSample (0, i) - longTail.getSample (0, i)));
    require (tailTimeEffect > 1e-3f && processor.getLatencySamples() == 2048,
             "Tail time did not change the estimate at fixed latency");

    set ("spectralStrength", 0.0f);
    const auto neutral = render (701, false);
    for (int i = 0; i < size; ++i)
        require (std::abs (neutral.getSample (0, i) - dry.getSample (0, i)) < 1e-7f,
                 "Spectral Strength 0 changed the signal");

    juce::MemoryBlock state;
    set ("neuralLiveBypass", 1.f);
    set ("spectralLiveBypass", 1.f);
    set ("bandLow", 42.0f);
    set ("bandHighHz", 3200.0f);
    processor.getStateInformation (state);
    DeReverbProcessor restored;
    restored.setStateInformation (state.getData(), static_cast<int> (state.getSize()));
    restored.prepareToPlay (48000, 257);
    require (restored.isAdvancedView() && restored.isReady() && restored.getLatencySamples() == 2048
             && restored.parameters.getRawParameterValue ("neuralLiveBypass")->load() == 1.f
             && restored.parameters.getRawParameterValue ("spectralLiveBypass")->load() == 1.f
             && std::abs (restored.parameters.getRawParameterValue ("bandLow")->load() - 42.0f) < 1e-4f
             && std::abs (restored.parameters.getRawParameterValue ("bandHighHz")->load() - 3200.0f) < 1e-4f
             && std::abs (restored.parameters.getRawParameterValue ("spectralTailTime")->load() - 1500.0f) < 1e-4f,
             "Advanced routing or view did not round-trip");
    set ("spectralBypass", 1.f);
    processor.applyProcessingOptions();
    require (processor.getLatencySamples() == 0, "Powered-off stages retained latency");
}

#if DEREVERB_LOCAL_MODEL_SET
constexpr int fastIndex = 3;
constexpr int qualityDelayOffset = 4096;
#else
constexpr int fastIndex = 1;
constexpr int qualityDelayOffset = 0;
#endif

void selectModel(DeReverbProcessor& processor, int index)
{
#if DEREVERB_LOCAL_MODEL_SET
    index = dereverb::modelChoiceForSlot (index);
#endif
    auto& mode = *processor.parameters.getParameter ("mode");
    mode.setValueNotifyingHost (mode.convertTo0to1 (static_cast<float> (index)));
}

#if DEREVERB_LOCAL_MODEL_SET
void testProjectMigration()
{
    auto processor = std::make_unique<DeReverbProcessor>();
    auto& params = processor->parameters;
    const auto load = [&] (const juce::ValueTree& state)
    {
        juce::MemoryBlock data;
        juce::AudioProcessor::copyXmlToBinary (*state.createXml(), data);
        processor->setStateInformation (data.getData(), int (data.getSize()));
    };
    const auto value = [&] (const char* id) { return params.getRawParameterValue (id)->load(); };
    // These are host indices from saved projects. Do not derive expected
    // values from the mapping under test.
    struct LegacyCase { int version, index, expected; };
    for (const auto& test : { LegacyCase { 0, 1, 0 }, LegacyCase { 1, 1, 3 },
                              LegacyCase { 2, 1, 0 }, LegacyCase { 2, 2, 3 },
                              LegacyCase { 3, 1, 3 }, LegacyCase { 4, 1, 2 },
                              LegacyCase { 4, 2, 3 }, LegacyCase { 5, 1, 1 },
                              LegacyCase { 5, 3, 3 }, LegacyCase { 6, 3, 3 } })
    {
        auto state = params.copyState();
        if (test.version) state.setProperty ("modelSetVersion", test.version, nullptr);
        else state.removeProperty ("modelSetVersion", nullptr);
        state.getChildWithProperty ("id", "mode").setProperty ("value", test.index, nullptr);
        state.getChildWithProperty ("id", "autoLearn").setProperty ("value", 1, nullptr);
        if (test.version < 6)
        {
            params.getParameter ("fastRoomQuality")->setValueNotifyingHost (1.f);
            state.removeChild (state.getChildWithProperty ("id", "fastRoomQuality"), nullptr);
        }
        load (state);
        require (value ("fastRoomQuality") == 1.f, "Legacy project inherited a custom Fast setting");
        require (juce::roundToInt (value ("mode")) == test.expected, "Legacy model selection changed");
        if (test.expected == 3)
            require (value ("autoLearn") == (test.version < 6 ? 0.f : 1.f), "Fast Auto Learn migration changed recall");
        if (test.version == 4 && test.index == 1)
            require (value ("autoLearn") == 0.f, "Legacy Model C unexpectedly acquired room correction");
    }

    params.getParameter ("strength")->setValueNotifyingHost (0.f);
    params.getParameter ("output")->setValueNotifyingHost (0.f);
    const char invalid[] = "invalid state";
    processor->setStateInformation (invalid, sizeof (invalid));
    require (value ("strength") == 0.f && value ("output") == -24.f, "Invalid state altered controls");
    load (juce::ValueTree (params.state.getType()));
    require (value ("strength") == 100.f && std::abs (value ("output")) < 0.01f
             && value ("cleanEnabled") == 1.f && value ("reverbEnabled") == 0.f,
             "Missing controls inherited a previous project's settings");
}

void testRoomProfileFormat()
{
    using namespace dereverb;
    RoomMonitor monitor;
    monitor.configure (RoomModel::wide, RoomQuality::standard);
    constexpr int perChannel = 2 * 96 * 128 + 4096 + 16384 + 1 + 2 * (512-18);
    std::vector<float> legacy (2 * perChannel);
    legacy[0] = .25f;
    legacy[perChannel] = -.75f;
    legacy.back() = 1.f;
    require (monitor.restore (legacy.data(), legacy.size() * sizeof (float)) && monitor.separateChannels(),
             "Legacy Wide stereo pin was rejected");
    require (! monitor.frozen() && ! monitor.takeNewProfile() && monitor.freeze (true),
             "Loading a legacy pin should neither freeze it nor mark the project dirty");
    const auto pin = monitor.save();
    require (pin.size() == legacy.size() + 3 && pin[0] == 2 && pin[1] == 0 && pin[2] == 2
             && std::equal (legacy.begin(), legacy.end(), pin.begin() + 3),
             "Legacy Wide pin changed during conversion");
    for (auto model : { RoomModel::alternate, RoomModel::fast, RoomModel::large })
    {
        monitor.configure (model, RoomQuality::standard);
        require (! monitor.hasProfile() && monitor.frozen() && ! monitor.separateChannels(),
                 "A different model applied the locked profile");
        require (monitor.freeze (false) && ! monitor.frozen() && ! monitor.freeze (true) && monitor.save() == pin,
                 "Unlocking from another model must keep the original profile without enabling incompatible recall");
        monitor.configure (RoomModel::wide, RoomQuality::standard);
        require (monitor.hasProfile() && monitor.freeze (true), "Could not relock original room");
    }
    monitor.configure (RoomModel::wide, RoomQuality::full);
    bool savedLock = true;
    require (! monitor.hasProfile() && monitor.frozen() && monitor.freeze (false)
             && monitor.save (&savedLock) == pin && ! savedLock && ! monitor.freeze (true),
             "Changing filters should allow unlocking but never apply the wrong room");
    monitor.configure (RoomModel::wide, RoomQuality::standard);
    require (monitor.freeze (true), "Could not lock profile again after filter change");
    monitor.configure (RoomModel::wide, RoomQuality::full);
    monitor.configure (RoomModel::wide, RoomQuality::standard);
    require (monitor.hasProfile() && monitor.separateChannels() && monitor.frozen() && monitor.freeze (false)
             && ! monitor.frozen() && monitor.save() == pin, "Thawing after a model round trip lost the profile");
    auto invalid = pin;
    require (! monitor.restore (invalid.data(), invalid.size() * sizeof (float) - 1) && ! monitor.hasProfile(),
             "A truncated profile was accepted");
    invalid[1] = float (int (RoomModel::large));
    require (! monitor.restore (invalid.data(), invalid.size() * sizeof (float)), "A wrong-sized Large pin was accepted");
    invalid[1] = 0;
    invalid.back() = std::numeric_limits<float>::quiet_NaN();
    require (! monitor.restore (invalid.data(), invalid.size() * sizeof (float)), "Profile accepted nonfinite data");
    require (monitor.restore (pin.data(), pin.size() * sizeof (float)) && monitor.save() == pin,
             "A valid version 2 stereo pin did not round-trip");
    std::vector<float> bank { 3, 12 };
    for (int filter = 0; filter < 3; ++filter)
        for (int model : { 0, 1, 2, 3 })
        {
            const int tag = 4 * filter + model;
            bank.push_back (float (tag));
            bank.push_back (6.f);
            const auto n = perChannel + (model == 2 ? -2 * 96 * 80 - 3072 : model == 1 ? 2 * 96 * 16 : model == 3 ? 2 * 96 * 320 + 20480 : 0);
            bank.resize (bank.size() + 2 * size_t (n), float (tag) / 16.f);
        }
    require (monitor.restore (bank.data(), bank.size() * sizeof (float), true) && monitor.save() == bank,
             "Complete multi-model bank did not round-trip");
    for (auto target : { RoomModel::wide, RoomModel::alternate, RoomModel::fast, RoomModel::large })
    {
        require (monitor.restore (bank.data(), bank.size() * sizeof (float), true), "Cannot restore all models");
        monitor.forgetModel (target);
        for (auto other : { RoomModel::wide, RoomModel::alternate, RoomModel::fast, RoomModel::large })
            for (auto filter : { RoomQuality::standard, RoomQuality::light, RoomQuality::full })
            {
                monitor.configure (other, filter);
                require (monitor.hasProfile() == (target != other) && monitor.separateChannels() == (target != other)
                         && monitor.frozen(), "Reset cleared the wrong filters or channels");
            }
        const auto reduced = monitor.save();
        require (reduced[0] == 3.f && reduced[1] == 9.f
                 && monitor.restore (reduced.data(), reduced.size() * sizeof (float), true) && monitor.save() == reduced,
                 "Scoped reset failed project round-trip");
        for (auto model : { RoomModel::wide, RoomModel::alternate, RoomModel::fast, RoomModel::large }) monitor.forgetModel (model);
        require (! monitor.hasStoredProfile() && ! monitor.frozen(), "Last room reset did not release the lock");
    }
    DeReverbProcessor host;
    auto state = host.parameters.copyState();
    const auto encoded = juce::Base64::toBase64 (bank.data(), bank.size() * sizeof (float));
    state.setProperty ("modelSetVersion", 7, nullptr);
    state.setProperty ("roomProfilesV3", encoded, nullptr);
    juce::MemoryBlock blob;
    juce::AudioProcessor::copyXmlToBinary (*state.createXml(), blob);
    host.setStateInformation (blob.getData(), int (blob.getSize()));
    host.getStateInformation (blob);
    const auto xml = juce::AudioProcessor::getXmlFromBinary (blob.getData(), int (blob.getSize()));
    require (xml && xml->getStringAttribute ("roomProfilesV3") == encoded, "Full project bank lost during save");
    // Same dimensions, different frequency basis. A frozen legacy profile
    // must not silently seed the new GRUs or prevent a fresh room estimate.
    state.setProperty ("modelSetVersion", 6, nullptr);
    state.setProperty ("roomFrozen", true, nullptr);
    state.getChildWithProperty ("id", "mode").setProperty ("value", 2, nullptr);
    juce::AudioProcessor::copyXmlToBinary (*state.createXml(), blob);
    host.setStateInformation (blob.getData(), int (blob.getSize()));
    host.getStateInformation (blob);
    const auto migrated = juce::AudioProcessor::getXmlFromBinary (blob.getData(), int (blob.getSize()));
    require (migrated && migrated->getIntAttribute ("modelSetVersion") == 7
             && ! migrated->hasAttribute ("roomProfilesV3") && ! migrated->hasAttribute ("roomFrozen")
             && ! host.hasRoomProfile() && ! host.isRoomFrozen()
             && host.parameters.getRawParameterValue ("mode")->load() == 2.f,
             "Old room state was reused or the selected model changed");
    require (! monitor.restore (bank.data(), (bank.size() - 1) * sizeof (float)), "Truncated bank accepted");
    bank[4 + 2 * perChannel] = 0.f;
    require (! monitor.restore (bank.data(), bank.size() * sizeof (float)), "Duplicate profile accepted");
}

void testFourModelLatency()
{
    DeReverbProcessor processor;
    require (! processor.parameters.getParameter ("mode")->isAutomatable(), "Model selection can change host latency");
    auto& fastQuality = *processor.parameters.getParameter ("fastRoomQuality");
    require (! fastQuality.isAutomatable() && fastQuality.getValue() == .5f, "Fast must default to Light");
    auto& quality = *processor.parameters.getParameter ("roomQuality");
    require (! quality.isAutomatable() && quality.getValue() == 1.f
             && processor.parameters.getRawParameterValue ("autoLearn")->load() == 1.f,
             "New instances should use Full with Auto Learn on");
    processor.prepareToPlay (48000, 512);
    for (const int index : { 0, 1, 2, 3 })
    {
        selectModel(processor, index);
        const int base = (index == 2 ? 4096 : index == 3 ? 51200 : 8192);
        for (const int reserve : { 0, 1536, 11776 })
        {
            processor.parameters.getParameter ("syncMode")->setValueNotifyingHost (reserve == 0 ? 1.f : 0.f);
            processor.parameters.getParameter ("safeMode")->setValueNotifyingHost (reserve == 11776 ? 1.f : 0.f);
            processor.applyProcessingOptions();
            require (processor.isReady() && processor.getLatencySamples() == base + reserve,
                     "Switching model or scheduling mode reported incorrect latency");
        }
        for (float filter : { .5f, 0.f, 1.f })
        {
            (index == 2 ? fastQuality : quality).setValueNotifyingHost (filter);
            processor.applyProcessingOptions();
            require (processor.isReady() && processor.getLatencySamples() == base + 11776,
                     "Switching filters changed latency");
        }
        juce::MemoryBlock preset;
        processor.getStateInformation (preset);
        DeReverbProcessor recalled;
        recalled.setStateInformation (preset.getData(), int (preset.getSize()));
        require (recalled.parameters.getRawParameterValue ("mode")->load() == dereverb::modelChoiceForSlot (index),
                 "New model selection did not round-trip");
    }
    auto& mode = *processor.parameters.getParameter ("mode");
    require (mode.convertFrom0to1 (.5f) == 2.f, "Legacy C midpoint maps to the wrong choice");
    for (int previous : { 0, 1, 2 })
    {
        auto old = processor.parameters.copyState();
        old.setProperty ("modelSetVersion", 4, nullptr);
        old.getChildWithProperty ("id","mode").setProperty ("value", float (previous), nullptr);
        old.getChildWithProperty ("id","autoLearn").setProperty ("value", 1.f, nullptr);
        old.removeChild (old.getChildWithProperty ("id","roomQuality"), nullptr);
        juce::MemoryBlock data;
        juce::AudioProcessor::copyXmlToBinary (*old.createXml(), data);
        processor.setStateInformation (data.getData(), int (data.getSize()));
        require (processor.parameters.getRawParameterValue ("mode")->load() == dereverb::modelChoiceForSlot (previous),
                 "Wrong model loaded from version 4");
        require (processor.parameters.getRawParameterValue ("roomQuality")->load() == 0.f
                 && processor.parameters.getRawParameterValue ("autoLearn")->load() == (previous == 0 ? 1.f : 0.f),
                 "A version 4 project silently acquired a learned filter");
    }
}
#endif

#if DEREVERB_FASTENHANCER_PROTOTYPE

void testSharedTransport()
{
    if (! dereverb::hasOpenVinoCpu || std::thread::hardware_concurrency() < 2) return;
    TestPlayHead head;
    const auto prepare = [] {
        auto p = std::make_unique<DeReverbProcessor>();
        p->setSaveRam (true);
        p->prepareToPlay (48000, 512);
        require (p->isReady() && p->cpuRuntime() == dereverb::CpuRuntime::openVino, "Shared CPU failed to prepare");
        return p;
    };
    auto first = prepare();
    first->setPlayHead (&head);
    const auto latency = first->getLatencySamples();
    auto second = prepare();
    const auto check = [&] (int n) {
        return first->statusText().contains ("Shared / " + juce::String (n) + " stream");
    };
    juce::AudioBuffer<float> audio (2, 512);
    juce::MidiBuffer midi;
    const auto render = [&] (float sample) {
        audio.clear();
        audio.setSample (0, 0, sample);
        first->processBlock (audio, midi);
        if (head.playing) head.cursor += 512;
    };
    // Drain the neural tail so that only the playhead blocks resizing.
    for (int i = 0; i < 275; ++i) render (0.f);
    for (int i = 0; i < 15; ++i) {
        render (0.f);
        juce::Thread::sleep (100);
        require (check (1), "Resized while transport was playing silence");
    }
    head.playing = false;
    for (int i = 0; i < 15; ++i) {
        render (0.1f);
        juce::Thread::sleep (100);
        require (check (1), "Resized while monitoring live input");
    }
    for (int i = 0; i < 275; ++i) render (0.f);
    for (int i = 0; i < 100 && ! check (2); ++i) juce::Thread::sleep (50);
    require (check (2) && second->statusText().contains ("Shared / 2 streams"), "No resize after playback stopped");
    second.reset();
    for (int i = 0; i < 100 && ! check (1); ++i) juce::Thread::sleep (50);
    require (check (1) && first->getLatencySamples() == latency, "Resize after unloading failed or changed latency");
    first->setPlayHead (nullptr);
    std::cout << "PASS: shared OpenVINO transport, live input, idle resize and teardown" << std::endl;
}

void testProcessingSettings (bool withGpu = false)
{
    using dereverb::CpuRuntime;
    constexpr int latency = 4096 + qualityDelayOffset;
    const juce::TemporaryFile defaults (".json");
    const auto& file = defaults.getFile();
    const auto enabled = [] (DeReverbProcessor& p, const char* key)
    {
        return p.parameters.getRawParameterValue (key)->load() >= .5f;
    };
    const auto checkGpu = [] (DeReverbProcessor& p)
    {
        for (int i = 0; i < 3000 && p.isGpuLoading(); ++i) juce::Thread::sleep (10);
        require (p.isGpuRequested() && ! p.isGpuLoading() && ! p.hasGpuFailed(), p.gpuStatus().toRawUTF8());
    };
    // Real hosts allocate these on the heap. Each has spectrum and debug
    // buffers, so multiple stack instances overflow a 1 MiB Windows stack.
    const auto first = std::make_unique<DeReverbProcessor> (file);
    juce::MemoryBlock original;
    first->getStateInformation (original);
    const int limit = DeReverbProcessor::maxCpuThreads();
    const int threads = juce::jmin (3, limit);
    require (! first->saveRam(), "Sharing must be opt-in");
    require (limit >= 1 && first->cpuThreads() == 1, "CPU threads must default to one");
    first->setCpuThreads (limit + 1);
    require (first->cpuThreads() == limit, "CPU threads exceeded physical core count");
    first->setCpuThreads (0);
    require (first->cpuThreads() == 1, "CPU thread count below one");
    require (! file.exists() && first->cpuRuntime() == dereverb::defaultCpuRuntime
             && enabled (*first, "syncMode") && ! enabled (*first, "safeMode")
             && ! first->isGpuRequested(), "Missing defaults must leave the stock configuration intact");
    first->setNonRealtime (true);
    first->prepareToPlay (48000, 512);
    const auto parameters = first->getParameters().size();
    first->setCpuThreads (threads);
    const auto threadText = juce::String (threads) + " thread";
    require (first->isReady() && first->statusText().contains (threadText)
             && ! first->didRuntimeFallback() && ! first->isSuspended()
             && first->getLatencySamples() == latency && first->getParameters().size() == parameters,
             "Changing CPU threads failed or changed latency or parameters");
    first->setCpuRuntime (CpuRuntime::onnxRuntime);
    require (first->statusText().contains (threadText), "Runtime switch lost CPU thread count");
    first->setSaveRam (true);
    require (first->saveRam() && first->statusText().contains ("Shared"), "ONNX sharing not prepared");
    if (dereverb::hasOpenVinoCpu)
    {
        first->setCpuRuntime (CpuRuntime::openVino);
        require (! first->saveRam() && ! first->statusText().contains ("Shared"), "Save RAM leaked between runtimes");
        first->setSaveRam (true);
        require (first->statusText().contains ("Shared / 1 stream"), "OpenVINO sharing not prepared");
        first->setSaveRam (false);
        first->setCpuRuntime (CpuRuntime::onnxRuntime);
        require (first->saveRam(), "ONNX preference lost on runtime switch");
    }
    require (first->isReady() && first->statusText().contains ("ONNX Runtime")
             && ! first->didRuntimeFallback() && ! first->isSuspended()
             && first->getLatencySamples() == latency && first->getParameters().size() == parameters,
             "Live CPU runtime switch changed latency or parameters, failed, or suspended processing");
    first->parameters.getParameter ("syncMode")->setValueNotifyingHost (0.f);
    first->parameters.getParameter ("safeMode")->setValueNotifyingHost (1.f);
    first->parameters.getParameter ("mode")->setValueNotifyingHost (1.f);
    first->parameters.getParameter ("chainDelta")->setValueNotifyingHost (1.f);
    first->parameters.getParameter ("cleanLevel")->setValueNotifyingHost (0.f);
    first->setAdvancedView (true);
#if DEREVERB_LOCAL_MODEL_SET
    first->parameters.getParameter ("autoLearn")->setValueNotifyingHost (0.f);
    first->parameters.getParameter ("roomQuality")->setValueNotifyingHost (0.f);
    first->resetRoomMemory();
#endif
    if (withGpu)
    {
        require (first->hasGpuAcceleration(), "No GPU for the settings test");
        first->setGpuEnabled (true);
        checkGpu (*first);
    }
    require (! file.exists(), "Editing an instance saved defaults automatically");
    const auto result = first->saveSettings();
    require (result.wasOk(), result.getErrorMessage().toRawUTF8());
    const auto saved = file.loadFileAsString();
    const auto json = juce::JSON::parse (saved);
    require (json.isObject() && json["model"].toString() == "A" && ! json.hasProperty ("roomProfileV2")
             && int (json["cpuThreads"]) == threads && json["cpuRuntime"].toString() == "onnxruntime" && bool (json["gpu"]) == withGpu,
             "Unexpected content in local defaults");
    const auto next = std::make_unique<DeReverbProcessor> (file);
    require (next->saveRam() && next->cpuThreads() == threads && next->cpuRuntime() == CpuRuntime::onnxRuntime && ! enabled (*next, "syncMode")
             && enabled (*next, "safeMode") && next->isGpuRequested() == withGpu,
             "A new instance did not pick up processing defaults");
    require (next->parameters.getParameter ("mode")->getValue() > .99f && ! enabled (*next, "chainDelta")
             && next->isAdvancedView() && ! next->isDebugLogging() && ! next->hasRoomProfile()
             && std::abs (next->parameters.getRawParameterValue ("cleanLevel")->load()) < .0001f,
             "A project-specific setting leaked into a different instance");
#if DEREVERB_LOCAL_MODEL_SET
    require (! enabled (*next, "autoLearn") && ! enabled (*next, "roomQuality")
             && ! enabled (*next, "roomChange"), "Room filter defaults or the room change event were incorrect");
#endif
    next->setNonRealtime (true);
    next->prepareToPlay (48000, 512);
    require (next->isReady() && next->getLatencySamples() == 4096 + 11776
             && next->statusText().contains ("ONNX Runtime"), "Saved worker settings not applied on prepare");
    if (withGpu) checkGpu (*next);
    juce::MemoryBlock overrideState;
    next->getStateInformation (overrideState);
    next->setStateInformation (original.getData(), int (original.getSize()));
    next->applyProcessingOptions();
    require (next->isReady() && next->getLatencySamples() == latency && ! next->didRuntimeFallback()
             && next->cpuThreads() == 1 && first->cpuThreads() == threads
             && next->cpuRuntime() == dereverb::defaultCpuRuntime
             && next->statusText().contains (dereverb::cpuRuntimeName (dereverb::defaultCpuRuntime))
             && first->cpuRuntime() == CpuRuntime::onnxRuntime && next->isGpuRequested() == withGpu,
             "Host recall must take priority over defaults without affecting the other instance");
    if (withGpu)
    {
        checkGpu (*next);
        std::cout << "GPU retained through CPU runtime change: " << next->gpuStatus() << std::endl;
        next->setGpuEnabled (false);
    }
    require (file.loadFileAsString() == saved && next->saveSettings().wasOk(),
             "Recall rewrote the defaults, or explicit overwrite failed");
    const auto recalled = std::make_unique<DeReverbProcessor> (file);
    require (enabled (*recalled, "syncMode") && ! enabled (*recalled, "safeMode") && ! recalled->isGpuRequested(),
             "Overwriting local defaults did not take effect");
    recalled->setStateInformation (overrideState.getData(), int (overrideState.getSize()));
    require (recalled->saveRam() && recalled->cpuThreads() == threads && recalled->cpuRuntime() == CpuRuntime::onnxRuntime && ! enabled (*recalled, "syncMode")
             && enabled (*recalled, "safeMode") && ! recalled->isGpuRequested(),
             "Saved project lost its runtime or enabled GPU on another system");
    auto legacy = juce::AudioProcessor::getXmlFromBinary (original.getData(), int (original.getSize()));
    require (legacy != nullptr, "Could not read previous state");
    legacy->setAttribute ("cpuThreads", limit + 100);
    juce::AudioProcessor::copyXmlToBinary (*legacy, original);
    recalled->setStateInformation (original.getData(), int (original.getSize()));
    require (recalled->cpuThreads() == limit, "Project from a larger CPU exceeded local limits");
    legacy->removeAttribute ("cpuThreads");
    legacy->removeAttribute ("cpuRuntime");
    juce::AudioProcessor::copyXmlToBinary (*legacy, original);
    recalled->setStateInformation (original.getData(), int (original.getSize()));
    require (! recalled->saveRam() && recalled->cpuThreads() == 1 && recalled->cpuRuntime() == dereverb::defaultCpuRuntime && enabled (*recalled, "syncMode"),
             "Legacy project retained a previous instance's runtime");
#if DEREVERB_LOCAL_MODEL_SET
    // Parameter order, the editor list and the model factory all differ.
    // Use different filter values for Fast and the other three models.
    for (const int slot : { 2, 0, 1, 3 })
        for (const int quality : { 0, 1, 2 })
            for (const bool learn : { false, true })
            {
                selectModel (*recalled, slot);
                recalled->parameters.getParameter ("autoLearn")->setValueNotifyingHost (learn ? 1.f : 0.f);
                const int fast = slot == 2 ? quality : (quality + 1) % 3;
                const int other = slot == 2 ? (quality + 1) % 3 : quality;
                recalled->parameters.getParameter ("fastRoomQuality")->setValueNotifyingHost (float (fast) * .5f);
                recalled->parameters.getParameter ("roomQuality")->setValueNotifyingHost (float (other) * .5f);
                require (recalled->saveSettings().wasOk(), "Could not save model and room defaults");
                const auto data = juce::JSON::parse (file);
                require (data["model"].toString() == juce::String::charToString ("BCAD"[slot])
                         && int (data["editorScale"]) == recalled->editorScale
                         && bool (data["advanced"]) == recalled->isAdvancedView()
                         && int (data["cpuThreads"]) == recalled->cpuThreads()
                         && data.getDynamicObject()->getProperties().size() == 14,
                         "Local preferences used the wrong model letter or included extra parameters");
                const auto fresh = std::make_unique<DeReverbProcessor> (file);
                require (juce::roundToInt (fresh->parameters.getRawParameterValue ("mode")->load())
                             == dereverb::modelChoiceForSlot (slot)
                         && juce::roundToInt (fresh->parameters.getRawParameterValue ("roomQuality")->load()) == other
                         && juce::roundToInt (fresh->parameters.getRawParameterValue ("fastRoomQuality")->load()) == fast
                         && enabled (*fresh, "autoLearn") == learn, "Model or room filter default did not round-trip");
            }
    if (dereverb::hasOpenVinoCpu)
    {
        auto check = std::make_unique<DeReverbProcessor> (file);
        check->setCpuRuntime (CpuRuntime::openVino);
        check->setSaveRam (true);
        check->setCpuRuntime (CpuRuntime::onnxRuntime);
        check->setSaveRam (false);
        require (check->saveSettings().wasOk(), "Failed to write per-runtime settings");
        auto fresh = std::make_unique<DeReverbProcessor> (file);
        require (! fresh->saveRam(), "Wrong ONNX sharing default");
        fresh->setCpuRuntime (CpuRuntime::openVino);
        require (fresh->saveRam(), "Lost OpenVINO sharing default");
        juce::MemoryBlock project;
        fresh->getStateInformation (project);
        fresh->setSaveRam (false);
        fresh->setStateInformation (project.getData(), int (project.getSize()));
        require (fresh->saveRam(), "Lost OpenVINO sharing in saved state");
        require (recalled->saveSettings().wasOk(), "Failed to restore defaults");
    }
    auto legacyPreferences = juce::JSON::parse (file);
    legacyPreferences.getDynamicObject()->removeProperty ("fastRoomFilter");
    require (file.replaceWithText (juce::JSON::toString (legacyPreferences)), "Cannot stage older preferences");
    const auto legacyInstance = std::make_unique<DeReverbProcessor> (file);
    require (legacyInstance->parameters.getRawParameterValue ("fastRoomQuality")->load() == 1.f,
             "Older preferences did not default Fast to Light");
    std::cout << "PASS: all 24 combinations of model, room filter and Auto Learn\n";
#endif
    require (file.replaceWithText (R"({"version":1,"gpu":false,"async":false,"safe":false,"cpuRuntime":"onnxruntime"})"),
             "Cannot stage legacy settings");
    const auto oldDefaults = std::make_unique<DeReverbProcessor> (file);
    require (! oldDefaults->saveRam() && oldDefaults->cpuThreads() == 1 && oldDefaults->cpuRuntime() == CpuRuntime::onnxRuntime,
             "Legacy settings should default to one thread without losing the CPU runtime");
    // A non-directory parent guarantees a write failure even for privileged test users.
    const auto unwritable = std::make_unique<DeReverbProcessor> (file.getChildFile ("settings.json"));
    require (unwritable->saveSettings().failed(), "Failed settings save was reported as a success");
    for (const auto* invalid : { "{", "[]", R"({"version":2,"gpu":true,"async":true})",
                                 R"({"version":2,"gpu":true,"async":true,"safe":true,"cpuRuntime":"onnxruntime","model":"X","roomFilter":"light","autoLearn":true})",
                                 R"({"version":1,"gpu":"true","async":true,"safe":true,"cpuRuntime":"onnxruntime"})" })
    {
        require (file.replaceWithText (invalid), "Cannot stage invalid settings");
        const auto stock = std::make_unique<DeReverbProcessor> (file);
        require (stock->cpuRuntime() == dereverb::defaultCpuRuntime && enabled (*stock, "syncMode")
                 && ! enabled (*stock, "safeMode") && ! stock->isGpuRequested(), "Invalid defaults were applied");
    }
    std::cout << "PASS: CPU runtime switching, 1-" << limit << " threads, settings, per-instance isolation, PDC and project recall\n";
}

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
    const std::vector<int> testModes{0,1,2,3};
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
            const auto samples = 24013 + p.getLatencySamples();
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
        if (argc > 1 && juce::String (argv[1]) == "--advanced-chain-only") { testAdvancedChain(); return 0; }
#if DEREVERB_FASTENHANCER_PROTOTYPE
        if (argc > 1 && (juce::String (argv[1]) == "--settings-only" || juce::String (argv[1]) == "--settings-device"))
        {
            testProcessingSettings (juce::String (argv[1]) == "--settings-device");
            return 0;
        }
#endif
#if DEREVERB_LOCAL_MODEL_SET
        if (argc > 1 && juce::String (argv[1]) == "--models-only")
        {
            testRoomProfileFormat();
            testFourModelLatency();
            std::cout << "PASS: four models, all scheduling modes, filter selection and pinned profiles\n";
            return 0;
        }
        if (argc > 1 && (juce::String (argv[1]) == "--rooms-only" || juce::String (argv[1]) == "--rooms-device"))
        {
            testRoomLearning (juce::String (argv[1]) == "--rooms-device", argc > 2 ? std::stoi (argv[2]) : 0,
                              argc > 3 ? std::stoi (argv[3]) : 2);
            return 0;
        }
#endif
        testAdvancedChain();
#if DEREVERB_FASTENHANCER_PROTOTYPE
        if (argc > 1 && juce::String (argv[1]) == "--safe-mode-only") { testSafeModeConfiguration(); return 0; }
        if (argc > 1 && juce::String (argv[1]) == "--transport-rate-only") { testVariablePlaybackRate(); return 0; }
        if (argc > 1 && juce::String (argv[1]) == "--render-input")
        {
            require (argc >= 5, "Usage: --render-input input output model-index [block=257] [realtime=0] [zero-floor=0] [silence=0|1|2] [simulate-host-suspend=0] [toggle-reverb=0] [filter=0:off|1:standard|2:light|3:full] [scheduling=0:sync|1:async|2:safe] [runtime=onnx|openvino]");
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
#if DEREVERB_LOCAL_MODEL_SET
            if (argc > 13)
            {
                const juce::String runtime (argv[13]);
                require (runtime == "onnx" || runtime == "openvino", "Unknown CPU runtime");
                p.setCpuRuntime (runtime == "onnx" ? dereverb::CpuRuntime::onnxRuntime : dereverb::CpuRuntime::openVino);
            }
            if (argc > 11)
            {
                const auto filter = std::stoi (argv[11]);
                require (filter >= 0 && filter <= 3, "Unknown filter");
                p.parameters.getParameter ("autoLearn")->setValueNotifyingHost (filter > 0 ? 1.f : 0.f);
                if (filter > 0) p.parameters.getParameter (selection == 2 ? "fastRoomQuality" : "roomQuality")->setValueNotifyingHost ((filter-1)*.5f);
            }
            if (argc > 12)
            {
                const int scheduling = std::stoi (argv[12]);
                require (scheduling >= 0 && scheduling <= 2, "Unknown scheduling mode");
                p.parameters.getParameter ("syncMode")->setValueNotifyingHost (scheduling == 0 ? 1.f : 0.f);
                p.parameters.getParameter ("safeMode")->setValueNotifyingHost (scheduling == 2 ? 1.f : 0.f);
            }
#endif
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
        testProjectMigration();
        testRoomProfileFormat();
        testFourModelLatency();
        testRoomLearning();
#endif
        testProcessingSettings();
        testSharedTransport();
        testSafeModeConfiguration();
        testMeterBridge();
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
            for (auto* child : editor->getChildComponent (0)->getChildren())
                if (auto* combo=dynamic_cast<juce::ComboBox*>(child); combo && combo->getName()=="Model") model=combo;
            require(model && model->getNumItems()==dereverb::embeddedModelCount,"Missing model choices");
            model->setSelectedId(fastIndex + 1,juce::sendNotificationSync);
            require(p.parameters.getRawParameterValue("mode")->load()==fastIndex,"Fast selector did not update parameter");
            require(model->getItemText(1)==(dereverb::embeddedModelCount == 4 ? "Quality A" : "Model B - Quality"),"Model B label missing");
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
