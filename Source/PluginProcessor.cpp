#include "EnhancementBackend.h"
#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <cmath>
#include <cstdlib>
#include "MCRNetModelFactory.h"

DeReverbProcessor::DeReverbProcessor (juce::File defaultsFile)
    : AudioProcessor (BusesProperties().withInput ("Input", juce::AudioChannelSet::stereo(), true)
                                     .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      parameters (*this, nullptr, "DeReverbState", makeParameters()),
      settingsFile (std::move (defaultsFile)),
      gpu (std::make_shared<dereverb::GpuController> (dereverb::availableGpuProvider())),
      roomMonitor (dereverb::embeddedRoomWeights())
{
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
    commitCpuSettings();
}

void DeReverbProcessor::setCpuRuntime (dereverb::CpuRuntime runtime)
{
    runtime = dereverb::supportedRuntime (runtime);
    if (requestedRuntime.exchange (runtime) == runtime) return;
    runtimeFallback.store (false);
    commitCpuSettings();
}

void DeReverbProcessor::setSaveRam (bool enable)
{
    if (isGpuRequested()) return;
    auto& preference = cpuRuntime() == dereverb::CpuRuntime::openVino ? saveRamOpenVino : saveRamOnnx;
    if (preference.exchange (enable) == enable) return;
    commitCpuSettings();
}

void DeReverbProcessor::commitCpuSettings()
{
    applyProcessingOptions();
    updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

dereverb::ProjectSettings::Values DeReverbProcessor::panelSettings() const
{
    return { cpuRuntime(), cpuThreads(), editorScale, saveRamOpenVino.load(),
             saveRamOnnx.load(), isGpuRequested() };
}

int DeReverbProcessor::applyToProject()
{
    return projectSettings.send (panelSettings());
}

void DeReverbProcessor::receiveSettings (const dereverb::ProjectSettings::Values& values)
{
    const auto current = panelSettings();
    if (values == current) return;
    editorScale = values.scale;
    if (! values.gpu && current.gpu) setGpuEnabled (false);

    // Batch CPU changes into one reconfiguration. Enable GPU afterwards so
    // we never start loading a model into an engine about to be replaced.
    if (current.runtime != values.runtime || current.threads != values.threads
        || current.shareOpenVino != values.shareOpenVino || current.shareOnnx != values.shareOnnx)
    {
        if (requestedRuntime.exchange (values.runtime) != values.runtime) runtimeFallback = false;
        requestedThreads = values.threads;
        saveRamOpenVino = values.shareOpenVino;
        saveRamOnnx = values.shareOnnx;
        commitCpuSettings();
    }
    if (values.gpu && ! current.gpu && hasGpuAcceleration()) setGpuEnabled (true);
}

void DeReverbProcessor::timerCallback()
{
    if (const auto values = projectSettings.take()) receiveSettings (*values);
    if (ready.load()) applyProcessingOptions();
    // Let hosts that cache plug-in state know when there is a room to save.
    // Never call the host from audio or dirty the project on every refresh.
    if (roomMonitor.takeNewProfile())
        updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withNonParameterStateChanged (true));
}

bool DeReverbProcessor::syncRequested() const noexcept
{
    return syncMode.load() >= 0.5f;
}

bool DeReverbProcessor::processingOptionsChanged() const noexcept
{
    const bool neural = neuralBypass.load() < 0.5f;
    const bool spectral = spectralBypass.load() < 0.5f;
    if (neural != preparedNeural.load() || spectral != preparedSpectral.load()
        || (neural && spectral && (spectralAfter.load() >= 0.5f) != preparedPost.load()))
        return true;
    if (! neural) return false;
    if (cpuRuntime() != preparedRuntime.load() || cpuThreads() != preparedThreads.load()) return true;
    if (saveRam() != preparedSharing.load()) return true;
    if (dereverb::modelSlotForChoice (int (mode.load())) != preparedModel.load() || pendingRoomRecall.load()) return true;
    if (selectedFilter (preparedModel.load()) != preparedQuality.load()) return true;
    const auto synchronous = syncRequested();
    return synchronous != preparedSyncMode.load()
        || (! synchronous && safeMode.load() >= 0.5f) != preparedSafeMode.load();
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
    s.cleanEnabled = cleanEnabled.load() >= 0.5f; s.reverbEnabled = reverbEnabled.load() >= 0.5f;
    s.cleanDb = cleanLevel.load(); s.reverbDb = reverbLevel.load(); s.outputDb = output.load();
    s.strength = strength.load(); s.model = static_cast<int> (mode.load()); s.resets = debugResets.load();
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
    roomMonitor.forgetModel (dereverb::modelForChoice (int (mode.load())).slot);
    const int next = (roomChange.get() + 1) % (roomChange.last + 1);
    roomChange.beginChangeGesture();
    roomChange.setValueNotifyingHost (roomChange.convertTo0to1 (static_cast<float> (next)));
    roomChange.endChangeGesture();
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

dereverb::BackendFactory DeReverbProcessor::prepareBackend (int selectedModel, int threads, dereverb::CpuRuntime runtime)
{
    // Compile only the selected runtime, including the CPU path used
    // during GPU warm-up and recovery. No second idle CPU session.
    const auto createFactory = [&] (dereverb::CpuRuntime selected)
    {
        const bool share = sharingPreference (selected);
        preparedSharing.store (share);
        cpuSharing = share ? std::make_shared<dereverb::CpuSharing>() : nullptr;
        return dereverb::makeEmbeddedFactory (
            selectedModel, threads,
            [this] { return static_cast<int> (silenceMode.load()) * 1000; }, gpu, selected, cpuSharing);
    };
    try
    {
        return createFactory (runtime);
    }
    catch (const std::exception&)
    {
        if (! dereverb::hasOpenVinoCpu) throw;
        const auto alternate = runtime == dereverb::CpuRuntime::openVino
                                 ? dereverb::CpuRuntime::onnxRuntime : dereverb::CpuRuntime::openVino;
        auto factory = createFactory (alternate);
        preparedRuntime.store (alternate);
        auto expected = runtime;
        if (requestedRuntime.compare_exchange_strong (expected, alternate))
            runtimeFallback.store (true);
        return factory;
    }
}

void DeReverbProcessor::prepareEngine (double rate, int maxBlockSamples)
{
    debugResets.fetch_add (1, std::memory_order_relaxed);
    levelMeters.reset();
    clearEngine();
    processingWarning.reset();
    preparationError.clear();
    preparedSampleRate = rate;
    preparedBlockSize = maxBlockSamples;
    roomMonitor.resetCapture();
    roomMonitor.missedFits.store (0);
    restoredRoom.store (-1);
    lastRoom = roomChange.get();
    const auto synchronous = syncRequested();
    preparedSyncMode.store (synchronous);
    const auto runtime = cpuRuntime();
    preparedRuntime.store (runtime);
    const auto threads = cpuThreads();
    preparedThreads.store (threads);
    const bool useSafeMode = ! synchronous && safeMode.load() >= 0.5f;
    preparedSafeMode.store (useSafeMode);
    pendingRoomRecall.store (false);
    const auto selectedModel = dereverb::modelSlotForChoice (int (mode.load()));
    preparedModel.store (selectedModel);
    const auto selectedQuality = selectedFilter (selectedModel);
    preparedQuality.store (selectedQuality);
    roomMonitor.configure (dereverb::RoomModel (selectedModel), dereverb::RoomQuality (selectedQuality));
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
    hostSilenceDrained = false;
    reportedTailSeconds.store (0);
    const bool neural = neuralBypass.load() < 0.5f;
    const bool post = spectralAfter.load() >= 0.5f;
    const bool spectral = spectralBypass.load() < 0.5f;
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
            auto factory = prepareBackend (selectedModel, threads, runtime);
            engine = std::make_unique<dereverb::HostRateEngine> (std::move (factory), channels, rate,
                                                               true, maxBlockSamples, preparedSchedulingMs, synchronous, &roomMonitor);
        }
        const int spectralLatency = spectral ? dereverb::SpectralTail::latency : 0;
        const auto latency = (engine ? engine->latencySamples() : 0) + spectralLatency;
        chain = std::make_unique<dereverb::AdvancedChain> (channels, rate, maxBlockSamples, latency, post, spectral);
        setLatencySamples (latency);
        // Keep a stable maximum tail across parameter changes. This covers
        // either pause choice even if a host caches getTailLengthSeconds().
        const auto neuralTail = engine ? 2.0 : 0.0;
        const auto drainSamples = (engine ? engine->tailSamples() : 0) + 2 * spectralLatency;
        reportedTailSeconds.store (neuralTail + drainSamples / rate);
        ready.store (true);
    }
    catch (const std::exception& e)
    {
        clearEngine();
        setLatencySamples (0);
        preparationError = "Model unavailable: " + juce::String (e.what()) + ". Audio is passing through unchanged.";
    }
}

void DeReverbProcessor::clearEngine() noexcept
{
    ready.store (false);
    engine.reset();
    cpuSharing.reset();
    chain.reset();
}

void DeReverbProcessor::releaseResources()
{
    levelMeters.reset();
    const std::lock_guard lock (lifecycleMutex);
    clearEngine();
}

void DeReverbProcessor::resetAudioPath() noexcept
{
    if (engine) engine->requestReset();
    if (chain) chain->requestReset();
    silentInputSamples = 0;
    hostSilenceDrained = false;
}

void DeReverbProcessor::reset()
{
    debugResets.fetch_add (1, std::memory_order_relaxed);
    levelMeters.reset();
    // Audio-side buffers reset on the next callback; model state resets on its
    // worker. Epoch tags reject queued results from the previous transport.
    resetAudioPath();
    transport.clearPosition();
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
    const bool drained = hostSilenceDrained && silenceMode.load() > 0;
    if (transport.needsReset (running, sample ? std::optional<int64_t> (*sample) : std::nullopt, samples, drained) && chain)
    {
        debugResets.fetch_add (1, std::memory_order_relaxed);
        resetAudioPath();
    }
    if (! running) hostSilenceDrained = false;
}

namespace
{
// Only the uninterrupted suffix matters. A normal block usually needs just
// one sample inspected. Either channel can break a run of digital silence.
int trailingSilence (const juce::AudioBuffer<float>& audio) noexcept
{
    const int size = audio.getNumSamples();
    for (int i = size; i > 0; --i)
        for (int ch = 0; ch < audio.getNumChannels(); ++ch)
            if (audio.getSample (ch, i - 1) != 0.0f) return size - i;
    return size;
}
}

void DeReverbProcessor::process (juce::AudioBuffer<float>& audio, bool bypassed)
{
    juce::ScopedNoDenormals noDenormals;
    dereverb::SignalPeaks peaks;
    const auto logging = debugLog.isEnabled();
    const auto begin = logging ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
    processAudio (audio, bypassed, levelMeters.isActive() || logging ? &peaks : nullptr);
    levelMeters.publish (peaks);
    if (logging) captureDebug (audio, peaks, bypassed, begin);
}

void DeReverbProcessor::processAudio (juce::AudioBuffer<float>& audio, bool bypassed, dereverb::SignalPeaks* peaks)
{
    const int samples = audio.getNumSamples();
    const auto points = roomChange.takePoints();
    if (const auto token = restoredRoom.exchange (-1); token >= 0) lastRoom = token;
    if (! engine)
    {
        // With Neural off, a model change does not rebuild the engine.
        const auto selected = dereverb::modelForChoice (int (mode.load())).slot;
        for (auto point : points)
        {
            if (point.token != lastRoom) roomMonitor.forgetModel (selected);
            lastRoom = point.token;
        }
    }

    updateTransport (samples);
    if (! chain || samples == 0)
    {
        if (peaks)
            for (int ch = 0; ch < audio.getNumChannels(); ++ch)
                for (int i = 0; i < samples; ++i)
                    peaks->observe (audio.getSample (ch, i), audio.getSample (ch, i), 0);
        return;
    }
    if (! engine)
    {
        processSpan (audio, 0, samples, bypassed, peaks);
        return;
    }

    // MCRNet pauses inference internally while the analysis grid and resampler
    // keep running. Only transport and CPU sharing need a drain estimate here.
    // Inspect the input before in-place processing, including live input at stop.
    const auto drain = static_cast<juce::int64> (std::ceil (getTailLengthSeconds() * preparedSampleRate));
    const auto zeros = trailingSilence (audio);
    silentInputSamples = std::min (drain, (zeros == samples ? silentInputSamples : 0) + zeros);
    if (cpuSharing && preparedRuntime.load() == dereverb::CpuRuntime::openVino
        && (isNonRealtime() || silentInputSamples < drain || silentInputSamples < samples))
        cpuSharing->markActive();

    engine->setRoomLearning (autoLearn.load() >= 0.5f);
    int offset = 0;
    for (auto point : points)
    {
        if (point.token == lastRoom) continue;
        lastRoom = point.token;
        const int boundary = juce::jlimit (offset, samples, point.offset);
        if (boundary > offset) processSpan (audio, offset, boundary - offset, bypassed, peaks);
        offset = boundary;
        const bool pre = preparedSpectral.load() && ! preparedPost.load();
        engine->requestRoomChange (pre ? dereverb::SpectralTail::latency : 0);
    }
    if (offset < samples) processSpan (audio, offset, samples - offset, bypassed, peaks);
    hostSilenceDrained = silenceMode.load() > 0 && silentInputSamples >= drain && trailingSilence (audio) == samples;
}

void DeReverbProcessor::processSpan (juce::AudioBuffer<float>& audio, int offset, int samples,
                                     bool bypassed, dereverb::SignalPeaks* peaks)
{
    float* pointers[2] { audio.getWritePointer (0, offset),
                         audio.getNumChannels() == 2 ? audio.getWritePointer (1, offset) : nullptr };
    const dereverb::AdvancedChain::Controls controls {
        .spectralAmount = spectralStrength.load() * 0.01f,
        .tailTimeMs = juce::roundToInt (spectralTailTime.load()),
        .pauseSeconds = static_cast<int> (silenceMode.load()),
        .spectralBypass = spectralLiveBypass.load() >= 0.5f,
        .delta = chainDelta.load() >= 0.5f,
        .bypass = chainBypass.load() >= 0.5f,
        .hostBypass = bypassed,
        .bands = { { bandLow.load() / 100.0f, bandMid.load() / 100.0f, bandHigh.load() / 100.0f },
                   bandLowHz.load(), bandHighHz.load() }
    };
    chain->process (pointers, samples, controls, peaks, spectrum, history, [&] (float* const* block, int size)
    {
        if (! engine) return;
        const auto clean = cleanEnabled.load() >= 0.5f
            ? juce::Decibels::decibelsToGain (cleanLevel.load(), -60.0f) : 0.0f;
        const auto reverb = reverbEnabled.load() >= 0.5f
            ? juce::Decibels::decibelsToGain (reverbLevel.load(), -60.0f) : 0.0f;
        engine->process (block, size, strength.load() * 0.01f, juce::Decibels::decibelsToGain (output.load()),
                         isNonRealtime(), clean, reverb, peaks, neuralLiveBypass.load() >= 0.5f);
    });
    if (engine)
        processingWarning.observe (engine->missedDeadlines(), engine->droppedInputs(), ! isNonRealtime());
}

void DeReverbProcessor::processBlock (juce::AudioBuffer<float>& b, juce::MidiBuffer&) { process (b, false); }
void DeReverbProcessor::processBlockBypassed (juce::AudioBuffer<float>& b, juce::MidiBuffer&) { process (b, true); }
juce::AudioProcessorEditor* DeReverbProcessor::createEditor() { return new DeReverbEditor (*this); }

bool DeReverbProcessor::isReady() const
{
    const std::lock_guard lock (lifecycleMutex);
    return ready.load() && chain && (! engine || ! engine->hasFailed());
}

dereverb::ModelLatencies DeReverbProcessor::modelLatencyMs() const
{
    dereverb::ModelLatencies ms;
    ms.fill (-1);
    const std::unique_lock lock (lifecycleMutex, std::try_to_lock);
    if (! lock || ! ready.load() || ! engine || processingOptionsChanged()) return ms;
    const auto spectral = preparedSpectral.load() ? dereverb::SpectralTail::latency : 0;
    for (std::size_t choice = 0; choice < dereverb::hostModels.size(); ++choice)
    {
        const int samples = engine->latencyFor (mcrnet::timing (dereverb::hostModels[choice].slot));
        if (samples >= 0)
            ms[choice] = juce::roundToInt (1000.0 * (samples + spectral) / preparedSampleRate);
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
    const bool neural = prepared ? engine != nullptr : neuralBypass.load() < 0.5f;
    const auto modelId = prepared && neural ? dereverb::modelChoiceForSlot (preparedModel.load()) + 1
                                           : static_cast<int> (mode.load()) + 1;
    auto failure = preparationError;
    if (prepared && engine && engine->hasFailed())
        failure = "Inference stopped: " + juce::String (engine->error()) + ". Using aligned dry before level controls.";
    return ProcessingInfo { modelId, neural,
                            prepared && neural ? gpu->route() : dereverb::GpuController::Route::cpu,
                            prepared ? getLatencySamples() : -1, prepared ? preparedSampleRate : 0.0, failure };
}

juce::String DeReverbProcessor::statusText() const
{
    const std::lock_guard lock (lifecycleMutex);
    if (preparationError.isNotEmpty()) return preparationError;
    if (! chain) return "Waiting for audio.";
    const auto latencyMs = 1000.0 * getLatencySamples() / preparedSampleRate;
    if (! engine)
        return spectralBypass.load() < 0.5f ? "Spectral / CPU  |  Latency "
            + juce::String (latencyMs, 1) + " ms" : "Both stages bypassed.";
    if (engine->hasFailed()) return "Inference stopped: " + juce::String (engine->error()) + ". Using aligned dry before level controls.";
    const auto modelRateText = juce::String (engine->backendInfo().sampleRate / 1000.0, 1);
    auto route = engine->isResampling()
        ? juce::String (engine->sampleRate() / 1000.0, 3).trimCharactersAtEnd ("0").trimCharactersAtEnd (".")
            + " kHz host / " + modelRateText + " kHz model / r8brain"
        : modelRateText + " kHz host/model / direct";
    route += preparedSyncMode.load() ? " / Sync" : " / Async";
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
    if (spectralBypass.load() < 0.5f)
        route = preparedPost.load() ? route + " / Spectral" : "Spectral / " + route;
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
