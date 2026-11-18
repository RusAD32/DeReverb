#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <cmath>
#include <cstdlib>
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
    gpu=std::make_shared<dereverb::GpuController>(
#if DEREVERB_FASTENHANCER_PROTOTYPE
        dereverb::availableGpuProvider()
#else
        dereverb::GpuProvider::none
#endif
        ,juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
            .getChildFile("DeReverb/GpuCache").getFullPathName().toStdString()
    );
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
    safeMode = parameters.getRawParameterValue ("safeMode");
    if (const auto* flag = std::getenv ("DEREVERB_DEBUG_LOG"))
        if (juce::String (flag) == "1") setDebugLogging (true);
    // Non-automatable configuration may also arrive through restored state
    // with no editor open. Never rebuild or post GUI messages from audio.
    startTimerHz (10);
}
DeReverbProcessor::~DeReverbProcessor() { stopTimer(); releaseResources(); gpu.reset(); }

void DeReverbProcessor::timerCallback()
{
    if (ready.load() && (safeMode->load() >= 0.5f) != preparedSafeMode.load())
        applyProcessingOptions();
}

void DeReverbProcessor::applyProcessingOptions()
{
    if ((safeMode->load() >= 0.5f) == preparedSafeMode.load()) return;
    const auto previouslySuspended = isSuspended();
    // JUCE synchronizes this flag with its callback lock. Release that lock
    // before model construction: suspended host callbacks must keep returning.
    suspendProcessing (true);
    struct Resume
    {
        DeReverbProcessor& processor; bool previous;
        ~Resume() { processor.suspendProcessing (previous); }
    } resume { *this, previouslySuspended };
    const std::lock_guard lock (lifecycleMutex);
    if (engine && (safeMode->load() >= 0.5f) != preparedSafeMode.load())
        prepareEngine (preparedSampleRate, preparedBlockSize);
}

bool DeReverbProcessor::setDebugLogging (bool enabled)
{
    if (! enabled) { debugLog.stop(); return true; }
    if (debugLog.isEnabled()) return true;
    const auto directory = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
                               .getChildFile ("DeReverbLogs");
    if (directory.createDirectory().failed()) return false;
    debugLogFile = directory.getChildFile ("DeReverb-" + juce::Time::getCurrentTime().formatted ("%Y%m%d-%H%M%S")
                                          + "-" + juce::Uuid().toString() + ".jsonl");
    return debugLog.start (std::filesystem::u8path (debugLogFile.getFullPathName().toStdString()),
                           JucePlugin_VersionString);
}

void DeReverbProcessor::captureDebug (const juce::AudioBuffer<float>& audio,
    const dereverb::SignalPeaks& peaks, bool bypassed, std::chrono::steady_clock::time_point begin) noexcept
{
    dereverb::RealtimeDebugLog::Snapshot s;
    s.callback = ++debugCallbacks;
    debugSamples += static_cast<uint64_t> (audio.getNumSamples()); s.samples = debugSamples;
    s.block = audio.getNumSamples(); s.channels = audio.getNumChannels(); s.rate = preparedSampleRate;
    s.schedulingMs = preparedSchedulingMs;
    s.offline = isNonRealtime(); s.bypassed = bypassed;
    s.cleanEnabled = cleanEnabled->load() >= 0.5f; s.reverbEnabled = reverbEnabled->load() >= 0.5f;
    s.cleanDb = cleanLevel->load(); s.reverbDb = reverbLevel->load(); s.outputDb = output->load();
    s.strength = strength->load(); s.model = static_cast<int> (mode->load()); s.resets = debugResets.load();
    s.hostSample = expectedHostSample.value_or (-1); s.inputPeak = peaks.input;
    for (int ch = 0; ch < audio.getNumChannels(); ++ch)
        for (int i = 0; i < audio.getNumSamples(); ++i)
            if (const auto v = audio.getSample (ch, i); std::isfinite (v))
                s.outputPeak = std::max (s.outputPeak, std::abs (v));
    if (engine)
    {
        s.late = engine->missedDeadlines(); s.dropped = engine->droppedInputs();
        s.inferenceLoad = engine->cpuLoad(); s.maxHopMs = engine->maxHopMilliseconds();
        s.latency = engine->latencySamples();
    }
    const auto now = std::chrono::steady_clock::now();
    s.callbackMs = std::chrono::duration<double, std::milli> (now - begin).count();
    s.steadyMs = std::chrono::duration<double, std::milli> (now.time_since_epoch()).count();
    debugLog.submit (s);
}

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
        juce::StringArray { "Model B (Quality)", "Model A (Fast)" }, 1));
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
    result.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "safeMode", 1 }, "Safe mode", false,
        juce::AudioParameterBoolAttributes().withAutomatable (false)));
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
    prepareEngine (rate, blockSize);
}

void DeReverbProcessor::prepareEngine (double rate, int blockSize)
{
    debugResets.fetch_add (1, std::memory_order_relaxed);
    levelMeters.reset();
    ready.store (false);
    engine.reset();
    processingWarning.reset();
    preparationError.clear();
    preparedSampleRate = rate;
    preparedBlockSize = blockSize;
    const bool useSafeMode = safeMode->load() >= 0.5f;
    preparedSafeMode.store (useSafeMode);
    preparedSchedulingMs = useSafeMode ? 256.0 : 0.0;
    if (const auto* value = std::getenv ("DEREVERB_SCHEDULING_MS"))
    {
        char* end = nullptr;
        const auto ms = std::strtod (value, &end);
        if (end != value && *end == '\0' && std::isfinite (ms) && ms >= 0 && ms <= 500)
            preparedSchedulingMs = std::max (preparedSchedulingMs, ms);
    }
    expectedHostSample.reset();
    wasTransportRunning = false;
    silentInputSamples = 0;
    silenceSuspended.store (false);
    silenceDrainSamples = 0;
    hostSilenceDrained = false;
    reportedTailSeconds.store (0);
    if (! dereverb::HostRateEngine::supportsSampleRate (rate))
    {
        setLatencySamples (0);
        preparationError = "Unsupported session rate. Use a standard rate from 8 to 384 kHz. Audio is passing through unchanged.";
        return;
    }
    try
    {
#if DEREVERB_FASTENHANCER_PROTOTYPE
        auto factory = dereverb::makeEmbeddedFastEnhancerFactory (
            [this] { return static_cast<int>(mode->load()); }, 0,
            [this] { return static_cast<int> (silenceMode->load()) * 1000; }, gpu);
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
        engine = std::make_unique<dereverb::HostRateEngine> (std::move (factory), getTotalNumInputChannels(), rate,
                                                           true, blockSize, preparedSchedulingMs);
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
        setLatencySamples (0);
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
    debugResets.fetch_add (1, std::memory_order_relaxed);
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
    const auto logging = debugLog.isEnabled();
    const auto debugBegin = logging ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
    auto* capture = levelMeters.isActive() || logging ? &peaks : nullptr;
    struct CaptureDebug
    {
        DeReverbProcessor* owner; const juce::AudioBuffer<float>& audio;
        const dereverb::SignalPeaks& peaks; bool bypassed; std::chrono::steady_clock::time_point begin;
        ~CaptureDebug() { if (owner) owner->captureDebug (audio, peaks, bypassed, begin); }
    } captureDebug { logging ? this : nullptr, audio, peaks, bypassed, debugBegin };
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
                    debugResets.fetch_add (1, std::memory_order_relaxed);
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
        processingWarning.observe (engine->missedDeadlines(), engine->droppedInputs(), ! isNonRealtime());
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
    state.setProperty ("modelSetVersion", 3, nullptr);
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
                                         std::pair { "safeMode", 0.0f },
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
        // Restore them to Model B; keep the legacy choice mapping.
        if (!state.hasProperty("modelSetVersion"))
        {
            auto selection=state.getChildWithProperty("id","mode");
            selection.setProperty("value",0.f,nullptr);
        }
#if DEREVERB_FASTENHANCER_PROTOTYPE
        else if (static_cast<int>(state.getProperty("modelSetVersion")) < 3)
        {
            auto selection=state.getChildWithProperty("id","mode");
            const int previous=juce::roundToInt(static_cast<float>(selection.getProperty("value")));
            // Version 2: B=0, C=1, A=2. Version 1: B=0, A=1.
            const int version=static_cast<int>(state.getProperty("modelSetVersion"));
            selection.setProperty("value",version<2 ? (previous==1 ? 1.f : 0.f)
                                                  : (previous==2 ? 1.f : 0.f),nullptr);
        }
#endif
        const auto oldSize=state.getChildWithProperty("id","modelSize");
        if (oldSize.isValid()) state.removeChild(oldSize,nullptr);
        state.setProperty("modelSetVersion",3,nullptr);
        const auto retired = state.getChildWithProperty ("id", "roomPostFilter");
        if (retired.isValid()) state.removeChild (retired, nullptr);
        parameters.replaceState (state);
    }
}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new DeReverbProcessor(); }
