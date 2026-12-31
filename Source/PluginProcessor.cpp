#include "DpdfNetBackend.h"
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

DeReverbProcessor::DeReverbProcessor (juce::File defaultsFile)
    : AudioProcessor (BusesProperties().withInput ("Input", juce::AudioChannelSet::stereo(), true)
                                     .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      parameters (*this, nullptr, "DeReverbState", makeParameters()),
      settingsFile (std::move (defaultsFile))
#if DEREVERB_LOCAL_MODEL_SET
      , roomMonitor (dereverb::embeddedRoomWeights())
#endif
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
    syncMode = parameters.getRawParameterValue ("syncMode");
    neuralBypass = parameters.getRawParameterValue ("neuralBypass");
    spectralBypass = parameters.getRawParameterValue ("spectralBypass");
    neuralLiveBypass = parameters.getRawParameterValue ("neuralLiveBypass");
    spectralLiveBypass = parameters.getRawParameterValue ("spectralLiveBypass");
    spectralAfter = parameters.getRawParameterValue ("spectralAfter");
    spectralStrength = parameters.getRawParameterValue ("spectralStrength");
    spectralTailTime = parameters.getRawParameterValue ("spectralTailTime");
    chainDelta = parameters.getRawParameterValue ("chainDelta");
    chainBypass = parameters.getRawParameterValue ("chainBypass");
    bandAmount = { parameters.getRawParameterValue ("bandLow"), parameters.getRawParameterValue ("bandMid"),
                   parameters.getRawParameterValue ("bandHigh") };
    bandLowHz = parameters.getRawParameterValue ("bandLowHz");
    bandHighHz = parameters.getRawParameterValue ("bandHighHz");
#if DEREVERB_LOCAL_MODEL_SET
    autoLearn = parameters.getRawParameterValue ("autoLearn");
    roomQuality = parameters.getRawParameterValue ("roomQuality");
    fastRoomQuality = parameters.getRawParameterValue ("fastRoomQuality");
    roomChange = static_cast<dereverb::RoomChangeParameter*> (parameters.getParameter ("roomChange"));
#endif
    loadSettings();
    if (const auto* flag = std::getenv ("DEREVERB_DEBUG_LOG"))
        if (juce::String (flag) == "1") setDebugLogging (true);
    // Non-automatable configuration may also arrive through restored state
    // with no editor open. Never rebuild or post GUI messages from audio.
    startTimerHz (10);
}
DeReverbProcessor::~DeReverbProcessor() { stopTimer(); releaseResources(); gpu.reset(); }

int DeReverbProcessor::maxCpuThreads() noexcept
{
    return juce::jmax (1, juce::SystemStats::getNumPhysicalCpus());
}

void DeReverbProcessor::setCpuThreads (int count)
{
    count = juce::jlimit (1, maxCpuThreads(), count);
    if (requestedThreads.exchange (count) == count) return;
    applyProcessingOptions();
    updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

void DeReverbProcessor::setCpuRuntime (dereverb::CpuRuntime runtime)
{
    runtime = dereverb::supportedRuntime (runtime);
    if (requestedRuntime.exchange (runtime) == runtime) return;
    runtimeFallback.store (false);
    applyProcessingOptions();
    updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

void DeReverbProcessor::setSaveRam (bool enable)
{
    if (isGpuRequested()) return;
    auto& preference = cpuRuntime() == dereverb::CpuRuntime::openVino ? saveRamOpenVino : saveRamOnnx;
    if (preference.exchange (enable) == enable) return;
    applyProcessingOptions();
    updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

void DeReverbProcessor::timerCallback()
{
    if (ready.load() && processingOptionsChanged())
        applyProcessingOptions();
    // Let hosts that cache plug-in state know when there is a room to save.
    // Never call the host from audio or dirty the project on every refresh.
    if (roomMonitor.takeNewProfile())
        updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

bool DeReverbProcessor::syncRequestedForModel() const noexcept
{
    return syncMode->load() >= 0.5f;
}

bool DeReverbProcessor::processingOptionsChanged() const noexcept
{
    const bool neural = neuralBypass->load() < 0.5f;
    const bool spectral = spectralBypass->load() < 0.5f;
    if (neural != preparedNeural.load() || spectral != preparedSpectral.load()
        || (neural && spectral && (spectralAfter->load() >= 0.5f) != preparedPost.load()))
        return true;
    if (! neural) return false;
    if (cpuRuntime() != preparedRuntime.load() || cpuThreads() != preparedThreads.load()) return true;
#if DEREVERB_FASTENHANCER_PROTOTYPE
    if (saveRam() != preparedSharing.load()) return true;
#endif
#if DEREVERB_LOCAL_MODEL_SET
    if (dereverb::modelSlotForChoice (int (mode->load())) != preparedModel.load() || pendingRoomRecall.load()) return true;
    if (selectedFilter (preparedModel.load()) != preparedQuality.load()) return true;
#endif
    const auto synchronous = syncRequestedForModel();
    return synchronous != preparedSyncMode.load()
        || (! synchronous && safeMode->load() >= 0.5f) != preparedSafeMode.load();
}

void DeReverbProcessor::applyProcessingOptions()
{
    if (! processingOptionsChanged()) return;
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
    if (preparedBlockSize > 0 && processingOptionsChanged())
        prepareEngine (preparedSampleRate, preparedBlockSize);
}

bool DeReverbProcessor::setDebugLogging (bool enabled, juce::File directory)
{
    if (! enabled) { debugLog.stop(); return true; }
    if (debugLog.isEnabled()) return true;
    if (directory == juce::File{})
        directory = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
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
    s.hostSample = transport.nextSampleForLog(); s.inputPeak = peaks.input;
    for (int ch = 0; ch < audio.getNumChannels(); ++ch)
        for (int i = 0; i < audio.getNumSamples(); ++i)
            if (const auto v = audio.getSample (ch, i); std::isfinite (v))
                s.outputPeak = std::max (s.outputPeak, std::abs (v));
    s.latency = getLatencySamples(); // Includes the spectral stage, even when running alone.
    if (engine)
    {
        s.late = engine->missedDeadlines(); s.dropped = engine->droppedInputs();
        s.inferenceLoad = engine->cpuLoad(); s.maxHopMs = engine->maxHopMilliseconds();
    }
    const auto now = std::chrono::steady_clock::now();
    s.callbackMs = std::chrono::duration<double, std::milli> (now - begin).count();
    s.steadyMs = std::chrono::duration<double, std::milli> (now.time_since_epoch()).count();
    debugLog.submit (s);
}

void DeReverbProcessor::resetRoomMemory()
{
    if (! roomChange) return;
    roomMonitor.forgetModel (dereverb::RoomModel (dereverb::modelSlotForChoice (int (mode->load()))));
    const int next = (roomChange->get() + 1) % (roomChange->last + 1);
    roomChange->beginChangeGesture();
    roomChange->setValueNotifyingHost (roomChange->convertTo0to1 (static_cast<float> (next)));
    roomChange->endChangeGesture();
}

void DeReverbProcessor::freezeRoom (bool enable)
{
    if (roomMonitor.freeze (enable))
        updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

bool DeReverbProcessor::isBusesLayoutSupported (const BusesLayout& b) const
{
    return b.inputBuses.size() == 1 && b.outputBuses.size() == 1
        && b.getMainInputChannelSet() == b.getMainOutputChannelSet()
        && (b.getMainInputChannelSet() == juce::AudioChannelSet::mono()
            || b.getMainInputChannelSet() == juce::AudioChannelSet::stereo());
}

void DeReverbProcessor::prepareToPlay (double rate, int maxBlockSamples)
{
    const std::lock_guard lock (lifecycleMutex);
    prepareEngine (rate, maxBlockSamples);
}

void DeReverbProcessor::prepareEngine (double rate, int maxBlockSamples)
{
    debugResets.fetch_add (1, std::memory_order_relaxed);
    levelMeters.reset();
    ready.store (false);
    engine.reset();
    cpuSharing.reset();
    chain.reset();
    processingWarning.reset();
    preparationError.clear();
    preparedSampleRate = rate;
    preparedBlockSize = maxBlockSamples;
    roomMonitor.resetCapture();
    roomMonitor.missedFits.store (0);
    if (roomChange)
    {
        restoredRoom.store (-1);
        lastRoom = roomChange->get();
    }
    const auto synchronous = syncRequestedForModel();
    preparedSyncMode.store (synchronous);
    const auto runtime = cpuRuntime();
    preparedRuntime.store (runtime);
    const auto threads = cpuThreads();
    preparedThreads.store (threads);
    const bool useSafeMode = ! synchronous && safeMode->load() >= 0.5f;
    preparedSafeMode.store (useSafeMode);
#if DEREVERB_LOCAL_MODEL_SET
    pendingRoomRecall.store (false);
    const auto selectedModel = dereverb::modelSlotForChoice (int (mode->load()));
    preparedModel.store (selectedModel);
    const auto selectedQuality = selectedFilter (selectedModel);
    preparedQuality.store (selectedQuality);
    roomMonitor.configure (dereverb::RoomModel (selectedModel), dereverb::RoomQuality (selectedQuality));
#endif
    preparedSchedulingMs = useSafeMode ? 256.0 : 0.0;
    if (const auto* value = synchronous ? nullptr : std::getenv ("DEREVERB_SCHEDULING_MS"))
    {
        char* end = nullptr;
        const auto ms = std::strtod (value, &end);
        if (end != value && *end == '\0' && std::isfinite (ms) && ms >= 0 && ms <= 500)
            preparedSchedulingMs = std::max (preparedSchedulingMs, ms);
    }
    transport = {};
    silentInputSamples = 0;
    silenceSuspended.store (false);
    silenceDrainSamples = 0;
    hostSilenceDrained = false;
    reportedTailSeconds.store (0);
    const bool neural = neuralBypass->load() < 0.5f;
    const bool post = spectralAfter->load() >= 0.5f;
    const bool spectral = spectralBypass->load() < 0.5f;
    preparedSpectral.store (spectral);
    preparedNeural.store (neural);
    preparedPost.store (post);
    if (! dereverb::HostRateEngine::supportsSampleRate (rate))
    {
        setLatencySamples (0);
        preparationError = "Unsupported session rate. Use a standard rate from 8 to 384 kHz. Audio is passing through unchanged.";
        return;
    }
    try
    {
        const auto channels = getTotalNumInputChannels();
        if (neural)
        {
#if DEREVERB_FASTENHANCER_PROTOTYPE
            // Compile only the selected runtime, including the CPU path used
            // during GPU warm-up and recovery. No second idle CPU session.
            const auto createFactory = [&] (dereverb::CpuRuntime selected)
            {
                const bool share = sharingPreference (selected);
                preparedSharing.store (share);
                cpuSharing = share ? std::make_shared<dereverb::CpuSharing>() : nullptr;
                return dereverb::makeEmbeddedFastEnhancerFactory (
#if DEREVERB_LOCAL_MODEL_SET
                    [selectedModel] { return selectedModel; }, threads,
#else
                    [this] { return static_cast<int> (mode->load()); }, threads,
#endif
                    [this] { return static_cast<int> (silenceMode->load()) * 1000; }, gpu, selected, cpuSharing);
            };
            dereverb::StreamingEngine::Factory factory;
            try
            {
                factory = createFactory (runtime);
            }
            catch (const std::exception&)
            {
                if (! dereverb::hasOpenVinoCpu) throw;
                const auto alternate = runtime == dereverb::CpuRuntime::openVino
                                         ? dereverb::CpuRuntime::onnxRuntime : dereverb::CpuRuntime::openVino;
                factory = createFactory (alternate);
                preparedRuntime.store (alternate);
                auto expected = runtime;
                if (requestedRuntime.compare_exchange_strong (expected, alternate))
                    runtimeFallback.store (true);
            }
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
            dereverb::RoomMonitor* monitor = nullptr;
#if DEREVERB_LOCAL_MODEL_SET
            monitor = &roomMonitor;
#endif
            engine = std::make_unique<dereverb::HostRateEngine> (std::move (factory), channels, rate,
                                                               true, maxBlockSamples, preparedSchedulingMs, synchronous, monitor);
        }
        const int spectralLatency = spectral ? dereverb::SpectralTail::latency : 0;
        const auto latency = (engine ? engine->latencySamples() : 0) + spectralLatency;
        chain = std::make_unique<dereverb::AdvancedChain> (channels, rate, maxBlockSamples, latency, post, spectral);
        setLatencySamples (latency);
        // Keep a stable maximum tail across parameter changes. This covers
        // either pause choice even if a host caches getTailLengthSeconds().
        const auto neuralTail = engine && engine->backendInfo().handlesSilenceInternally ? 2.0 : 0.0;
        silenceDrainSamples = (engine ? engine->tailSamples() : 0) + 2 * spectralLatency;
        reportedTailSeconds.store (neuralTail + silenceDrainSamples / rate);
        ready.store (true);
    }
    catch (const std::exception& e)
    {
        engine.reset();
        cpuSharing.reset();
        chain.reset();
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
    cpuSharing.reset();
    chain.reset();
}

void DeReverbProcessor::resetAudioPath() noexcept
{
    if (engine) engine->requestReset();
    if (chain) chain->requestReset();
}

void DeReverbProcessor::reset()
{
    debugResets.fetch_add (1, std::memory_order_relaxed);
    levelMeters.reset();
    // Audio-side buffers reset on the next callback; model state resets on its
    // worker. Epoch tags reject queued results from the previous transport.
    resetAudioPath();
    silentInputSamples = 0;
    silenceSuspended.store (false);
    transport.clearPosition();
    hostSilenceDrained = false;
}

void DeReverbProcessor::updateTransport (int samples) noexcept
{
    if (samples <= 0) return;
    auto* head = getPlayHead();
    if (! head) return;
    const auto position = head->getPosition();
    if (! position) return;
    const bool running = position->getIsPlaying() || position->getIsRecording();
    if (running && cpuSharing && preparedRuntime.load() == dereverb::CpuRuntime::openVino)
        cpuSharing->markActive();
    const auto sample = position->getTimeInSamples();
    const bool drained = hostSilenceDrained && silenceMode && silenceMode->load() > 0;
    if (transport.needsReset (running, sample ? std::optional<int64_t> (*sample) : std::nullopt, samples, drained) && chain)
    {
        debugResets.fetch_add (1, std::memory_order_relaxed);
        resetAudioPath();
        silentInputSamples = 0;
        silenceSuspended.store (false);
        hostSilenceDrained = false;
    }
    if (! running) hostSilenceDrained = false;
}

void DeReverbProcessor::process (juce::AudioBuffer<float>& audio, bool bypassed)
{
    juce::ScopedNoDenormals noDenormals;
    const auto roomPoints = roomChange ? std::exchange (roomChange->count, 0) : 0;
    if (const auto token = restoredRoom.exchange (-1); token >= 0) lastRoom = token;
#if DEREVERB_LOCAL_MODEL_SET
    // With Neural off, changing the model does not rebuild the engine.
    // Use the selector for cuts in this state.
    if (! engine)
    {
        const auto selected = dereverb::RoomModel (dereverb::modelSlotForChoice (int (mode->load())));
        const auto cut = [this, selected] (int token)
        {
            if (token != lastRoom) roomMonitor.forgetModel (selected);
            lastRoom = token;
        };
        if (roomPoints == 0) cut (roomChange->get());
        for (int i = 0; i < roomPoints; ++i) cut (roomChange->points[static_cast<size_t> (i)].token);
    }
#endif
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
        const dereverb::SignalPeaks& peaks;
        ~PublishPeaks() { meters.publish (peaks); }
    } publishPeaks { levelMeters, peaks };
    updateTransport (audio.getNumSamples());
    if (! chain || audio.getNumSamples() == 0)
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
        const dereverb::BandSettings bands { { bandAmount[0]->load() / 100.0f, bandAmount[1]->load() / 100.0f,
                                               bandAmount[2]->load() / 100.0f },
                                              bandLowHz->load(), bandHighHz->load() };
        chain->process (pointers, samples, spectralStrength->load() * 0.01f,
                        juce::roundToInt (spectralTailTime->load()),
                        silenceMode ? static_cast<int> (silenceMode->load()) : 2,
                        spectralLiveBypass->load() >= 0.5f,
                        chainDelta->load() >= 0.5f, chainBypass->load() >= 0.5f, bypassed, bands, capture, spectrum, history,
                        [&] (float* const* block, int size)
        {
            if (! engine) return;
            const auto clean = cleanEnabled->load() >= 0.5f
                ? juce::Decibels::decibelsToGain (cleanLevel->load(), -60.0f) : 0.0f;
            const auto reverb = reverbEnabled->load() >= 0.5f
                ? juce::Decibels::decibelsToGain (reverbLevel->load(), -60.0f) : 0.0f;
            engine->process (block, size, strength->load() * 0.01f,
                             juce::Decibels::decibelsToGain (output->load()),
                             isNonRealtime(), clean, reverb, capture, neuralLiveBypass->load() >= 0.5f);
        });
        if (engine)
            processingWarning.observe (engine->missedDeadlines(), engine->droppedInputs(), ! isNonRealtime());
    };
    if (! engine)
    {
        processSpan (0, audio.getNumSamples());
        return;
    }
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
        // Stopped transport can still carry live input. Wait through the
        // neural tail as well, even in a host without playhead information.
        if (cpuSharing && preparedRuntime.load() == dereverb::CpuRuntime::openVino
            && (isNonRealtime() || silentInputSamples < drain || silentInputSamples < audio.getNumSamples()))
            cpuSharing->markActive();
        int offset = 0;
#if DEREVERB_LOCAL_MODEL_SET
        engine->setRoomLearning (autoLearn->load() >= 0.5f);
        const auto change = [&] (int sample, int token)
        {
            if (token == lastRoom) return;
            lastRoom = token;
            sample = juce::jlimit (offset, audio.getNumSamples(), sample);
            if (sample > offset) processSpan (offset, sample - offset);
            offset = sample;
            const bool pre = preparedSpectral.load() && ! preparedPost.load();
            engine->requestRoomChange (pre ? dereverb::SpectralTail::latency : 0);
        };
        if (roomPoints == 0) change (0, roomChange->get());
        for (int i = 0; i < roomPoints; ++i)
        {
            const auto point = roomChange->points[static_cast<size_t> (i)];
            change (point.offset, point.token);
        }
#else
        juce::ignoreUnused (roomPoints);
#endif
        if (offset < audio.getNumSamples()) processSpan (offset, audio.getNumSamples() - offset);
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
            resetAudioPath();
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
                resetAudioPath(); // discard any queued silent worker hops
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
    return ready.load() && chain && (! engine || ! engine->hasFailed());
}

#if DEREVERB_LOCAL_MODEL_SET
std::array<int, 4> DeReverbProcessor::modelLatencyMs() const
{
    std::array<int, 4> ms { -1, -1, -1, -1 };
    const std::unique_lock lock (lifecycleMutex, std::try_to_lock);
    if (! lock || ! ready.load() || ! engine || processingOptionsChanged()) return ms;
    const auto spectral = preparedSpectral.load() ? dereverb::SpectralTail::latency : 0;
    for (int slot = 0; slot < dereverb::embeddedModelCount; ++slot)
    {
        const auto timing = mcrnet::timing (static_cast<mcrnet::Variant> (slot));
        const int samples = engine->latencyFor (timing);
        if (samples >= 0)
            ms[static_cast<size_t> (dereverb::modelChoiceForSlot (slot))] =
                juce::roundToInt (1000.0 * (samples + spectral) / preparedSampleRate);
    }
    return ms;
}

std::optional<DeReverbProcessor::ProcessingInfo> DeReverbProcessor::processingInfo() const
{
    // Keep the rate and PDC from the same preparation. Skip an editor tick
    // if the host is rebuilding the chain, which can take several seconds.
    const std::unique_lock lock (lifecycleMutex, std::try_to_lock);
    if (! lock) return std::nullopt;
    const bool prepared = ready.load() && chain;
    const bool neural = prepared ? engine != nullptr : neuralBypass->load() < 0.5f;
    const auto modelId = prepared && neural ? dereverb::modelChoiceForSlot (preparedModel.load()) + 1
                                           : static_cast<int> (mode->load()) + 1;
    auto failure = preparationError;
    if (prepared && engine && engine->hasFailed())
        failure = "Inference stopped: " + juce::String (engine->error()) + ". Using aligned dry before level controls.";
    return ProcessingInfo { modelId, neural,
                            prepared && neural ? gpu->route() : dereverb::GpuController::Route::cpu,
                            prepared ? getLatencySamples() : -1, prepared ? preparedSampleRate : 0.0, failure };
}
#endif

juce::String DeReverbProcessor::statusText() const
{
    const std::lock_guard lock (lifecycleMutex);
    if (preparationError.isNotEmpty()) return preparationError;
    if (! chain) return "Waiting for audio.";
    const auto latencyMs = 1000.0 * getLatencySamples() / preparedSampleRate;
    if (! engine)
        return spectralBypass->load() < 0.5f ? "Spectral / CPU  |  Latency "
            + juce::String (latencyMs, 1) + " ms" : "Both stages bypassed.";
    if (engine->hasFailed()) return "Inference stopped: " + juce::String (engine->error()) + ". Using aligned dry before level controls.";
    const auto modelRateText = juce::String (engine->backendInfo().sampleRate / 1000.0, 1);
    auto route = engine->isResampling()
        ? juce::String (engine->sampleRate() / 1000.0, 3).trimCharactersAtEnd ("0").trimCharactersAtEnd (".")
            + " kHz host / " + modelRateText + " kHz model / r8brain"
        : modelRateText + " kHz host/model / direct";
    route += preparedSyncMode.load() ? " / Sync" : " / Async";
#if DEREVERB_FASTENHANCER_PROTOTYPE
    route += isGpuRequested() ? " / GPU requested, CPU fallback: " : " / CPU: ";
    route += dereverb::cpuRuntimeName (preparedRuntime.load());
    const int count = preparedThreads.load();
    route += " / " + juce::String (count) + (count == 1 ? " thread" : " threads");
    if (didRuntimeFallback()) route += " (fallback)";
    if (cpuSharing)
    {
        route += " / Shared";
        if (preparedRuntime.load() == dereverb::CpuRuntime::openVino)
        {
            const auto streams = cpuSharing->streams.load();
            route += " / " + juce::String (streams) + (streams == 1 ? " stream" : " streams");
            if (cpuSharing->resizeFailed.load()) route += " (resize failed, kept previous model)";
        }
    }
#endif
    if (spectralBypass->load() < 0.5f)
        route = preparedPost.load() ? route + " / Spectral" : "Spectral / " + route;
    if (silenceSuspended.load())
        return route + "\nSleeping on digital silence  |  Latency "
            + juce::String (latencyMs, 1) + " ms";
    return route + "\nInference budget " + juce::String (engine->cpuLoad() * 100.0, 1) + "%  |  Latency "
         + juce::String (latencyMs, 1) + " ms  |  Late hops "
         + juce::String (static_cast<juce::int64> (engine->missedDeadlines()))
         + "  |  Dropped " + juce::String (static_cast<juce::int64> (engine->droppedInputs()));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new DeReverbProcessor (juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
                                      .getChildFile ("DeReverb/settings.json"));
}
