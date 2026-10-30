#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <cmath>
#if !DEREVERB_FASTENHANCER_PROTOTYPE
#include <DeReverbModel.h>
#endif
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
juce::NormalisableRange<float> levelParameterRange()
{
    auto range = juce::NormalisableRange<float> (-60, 6,
        [] (float start, float end, float position) { return start + (end - start) * position; },
        [] (float start, float end, float value) { return (value - start) / (end - start); },
        [] (float start, float end, float value)
        {
            // Snap around zero rather than the negative range origin: avoid
            // turning unity into a tiny nonzero dB value during attachment.
            return juce::jlimit (start, end, std::round (value * 10.0f) / 10.0f);
        });
    range.interval = 0.1f;
    return range;
}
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
    silenceMode = parameters.getRawParameterValue ("silenceMode");
#endif
    cleanLevel = parameters.getRawParameterValue ("cleanLevel");
    reverbLevel = parameters.getRawParameterValue ("reverbLevel");
    cleanEnabled = parameters.getRawParameterValue ("cleanEnabled");
    reverbEnabled = parameters.getRawParameterValue ("reverbEnabled");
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
        juce::ParameterID { "mode", 1 }, "Model",
#if DEREVERB_FASTENHANCER_PROTOTYPE
        juce::StringArray { "Model B", "Model A" }, 1));
#elif DEREVERB_UVR_PROTOTYPE
        juce::StringArray { "Model B", "Model A" }, 0));
#else
        juce::StringArray { "Model B", "Model A" }, 0));
#endif
    const auto levelAttributes = juce::AudioParameterFloatAttributes()
        .withStringFromValueFunction ([] (float value, int)
        {
            return value <= -60.0f ? juce::String ("-inf dB") : juce::String (value, 1) + " dB";
        })
        .withValueFromStringFunction ([] (const juce::String& text)
        {
            return text.containsIgnoreCase ("inf") || text.containsChar (0x221e)
                ? -60.0f : text.replaceCharacter (0x2212, '-').getFloatValue();
        });
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "cleanLevel", 1 }, "Clean level",
        levelParameterRange(), 0.0f, levelAttributes));
    result.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "reverbLevel", 1 }, "Reverb level",
        levelParameterRange(), 0.0f, levelAttributes));
#if DEREVERB_FASTENHANCER_PROTOTYPE
    result.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "silenceMode", 1 }, "Silence",
        juce::StringArray { "Continuous", "Pause after 1 s", "Pause after 2 s" }, 2));
#endif
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "cleanEnabled", 1 }, "Clean Enable", true));
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "reverbEnabled", 1 }, "Reverb Enable", false));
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
    levelMeters.reset();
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
            [this] { return static_cast<int> (mode->load()); }, 0,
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
    levelMeters.reset();
    const std::lock_guard lock (lifecycleMutex);
    ready.store (false);
    engine.reset();
}

void DeReverbProcessor::reset()
{
    levelMeters.reset();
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
    dereverb::SignalPeaks peaks;
    auto* capture = levelMeters.isActive() ? &peaks : nullptr;
    struct PublishPeaks
    {
        dereverb::SignalMeters& meters;
        const dereverb::SignalPeaks* captured;
        ~PublishPeaks() { if (captured != nullptr) meters.publish (*captured); }
    } publishPeaks { levelMeters, capture };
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
    if (! engine || audio.getNumSamples() == 0)
    {
        if (capture != nullptr)
            for (int ch = 0; ch < audio.getNumChannels(); ++ch)
                for (int i = 0; i < audio.getNumSamples(); ++i)
                    capture->observe (audio.getSample (ch, i), audio.getSample (ch, i), 0);
        return;
    }
    const auto processSpan = [&] (int offset, int samples)
    {
        float* pointers[2] { audio.getWritePointer (0, offset),
                            audio.getNumChannels() == 2 ? audio.getWritePointer (1, offset) : nullptr };
        engine->process (pointers, samples,
                         bypassed ? 0.0f : strength->load() * 0.01f,
                         bypassed ? 1.0f : juce::Decibels::decibelsToGain (output->load()),
                         isNonRealtime(),
                         bypassed ? 1.0f : (cleanEnabled->load() >= 0.5f
                             ? juce::Decibels::decibelsToGain (cleanLevel->load(), -60.0f) : 0.0f),
                         bypassed ? 0.0f : (reverbEnabled->load() >= 0.5f
                             ? juce::Decibels::decibelsToGain (reverbLevel->load(), -60.0f) : 0.0f), capture);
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
juce::AudioProcessorEditor* DeReverbProcessor::createEditor() { return new DeReverbEditor (*this); }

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
    auto state = parameters.copyState();
    state.setProperty ("modelSetVersion", 1, nullptr);
    if (auto xml = state.createXml()) copyXmlToBinary (*xml, data);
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
                                         std::pair { "silenceMode", 2.0f } })
            if (! state.getChildWithProperty ("id", defaultValue.first).isValid())
            {
                juce::ValueTree parameter ("PARAM");
                parameter.setProperty ("id", defaultValue.first, nullptr);
                parameter.setProperty ("value", defaultValue.second, nullptr);
                state.appendChild (parameter, nullptr);
            }
        for (const auto& stem : { std::pair { "cleanLevel", "cleanEnabled" },
                                  std::pair { "reverbLevel", "reverbEnabled" } })
        {
            auto level = state.getChildWithProperty ("id", stem.first);
            const auto db = static_cast<float> (level.getProperty ("value"));
            if (! state.getChildWithProperty ("id", stem.second).isValid())
            {
                juce::ValueTree enabled ("PARAM");
                enabled.setProperty ("id", stem.second, nullptr);
                enabled.setProperty ("value", db > -60.0f ? 1.0f : 0.0f, nullptr);
                state.appendChild (enabled, nullptr);
                if (db <= -60.0f) level.setProperty ("value", 0.0f, nullptr);
            }
            // The new public controls stop at +6 dB.
            level.setProperty ("value", juce::jlimit (-60.0f, 6.0f,
                               static_cast<float> (level.getProperty ("value"))), nullptr);
        }
        // Old Best/Latest + Small/Medium presets predate the new two-model set.
        // Restore them to Fresh Small, rather than silently choosing a new TCN.
        if (!state.hasProperty("modelSetVersion"))
        {
            auto selection=state.getChildWithProperty("id","mode");
            selection.setProperty("value",0.f,nullptr);
        }
        const auto oldSize=state.getChildWithProperty("id","modelSize");
        if (oldSize.isValid()) state.removeChild(oldSize,nullptr);
        state.setProperty("modelSetVersion",1,nullptr);
        const auto retired = state.getChildWithProperty ("id", "roomPostFilter");
        if (retired.isValid()) state.removeChild (retired, nullptr);
        parameters.replaceState (state);
    }
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new DeReverbProcessor(); }
