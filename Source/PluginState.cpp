#include "PluginProcessor.h"

namespace
{
#if DEREVERB_LOCAL_MODEL_SET
constexpr int modelSetVersion = 7;
// Stable identifiers in host parameter order. The editor lists A, B, C, D
// and the inference engine has its own slot order.
const auto defaultModelIds = []
{
    juce::StringArray ids;
    for (const auto& model : dereverb::hostModels) ids.add (model.savedId);
    return ids;
}();
const juce::StringArray defaultFilterIds { "standard", "light", "full" };
#else
constexpr int modelSetVersion = 3;
const juce::StringArray defaultModelIds { "B", "A" };
#endif

const char* runtimeId (dereverb::CpuRuntime runtime) noexcept
{
    return runtime == dereverb::CpuRuntime::openVino ? "openvino" : "onnxruntime";
}

dereverb::CpuRuntime runtimeFromId (const juce::String& id) noexcept
{
    if (id == "onnxruntime") return dereverb::CpuRuntime::onnxRuntime;
    if (id == "openvino") return dereverb::supportedRuntime (dereverb::CpuRuntime::openVino);
    return dereverb::defaultCpuRuntime;
}

// Fill only missing fields. Legacy projects must not inherit parameters from
// the previous project or the machine's saved new-instance settings.
void migrateParameters (juce::ValueTree& state)
{
    const auto legacySafe = static_cast<float> (state.getChildWithProperty ("id", "safeMode")
                                                    .getProperty ("value", 0.f));
    for (const auto& [id, value] : { std::pair { "strength", 100.0f },
                                     std::pair { "output", 0.0f },
                                     std::pair { "cleanLevel", 0.0f },
                                     std::pair { "reverbLevel", -60.0f },
                                     std::pair { "mode", 0.0f },
                                     std::pair { "safeMode", 0.0f },
                                     std::pair { "syncMode", legacySafe >= 0.5f ? 0.0f : 1.0f },
                                     std::pair { "silenceMode", 2.0f },
                                     std::pair { "autoLearn", 0.0f },
                                     std::pair { "roomQuality", 0.0f },
#if DEREVERB_LOCAL_MODEL_SET
                                     std::pair { "fastRoomQuality", float (dereverb::RoomQuality::light) },
#endif
                                     std::pair { "roomChange", 0.0f },
                                     std::pair { "neuralBypass", 0.0f },
                                     std::pair { "spectralBypass", 1.0f },
                                     std::pair { "neuralLiveBypass", 0.0f },
                                     std::pair { "spectralLiveBypass", 0.0f },
                                     std::pair { "spectralAfter", 1.0f },
                                     std::pair { "spectralStrength", dereverb::SpectralTail::defaultStrengthPercent },
                                     std::pair { "spectralTailTime", static_cast<float> (dereverb::SpectralTail::defaultTailTimeMs) },
                                     std::pair { "chainDelta", 0.0f },
                                     std::pair { "chainBypass", 0.0f },
                                     std::pair { "bandLow", 100.0f },
                                     std::pair { "bandMid", 100.0f },
                                     std::pair { "bandHigh", 100.0f },
                                     std::pair { "bandLowHz", 350.0f },
                                     std::pair { "bandHighHz", 3000.0f } })
        if (! state.getChildWithProperty ("id", id).isValid())
        {
            juce::ValueTree parameter ("PARAM");
            parameter.setProperty ("id", id, nullptr);
            parameter.setProperty ("value", value, nullptr);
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
    // Old Best/Latest + Small/Medium presets restore to Model B.
    auto selection = state.getChildWithProperty ("id", "mode");
    const int version = state.getProperty ("modelSetVersion", 0);
    if (version <= 0)
        selection.setProperty ("value", 0.f, nullptr);
#if DEREVERB_FASTENHANCER_PROTOTYPE
    else if (version < 5 && version < modelSetVersion)
    {
        const int previous = juce::roundToInt (static_cast<float> (selection.getProperty ("value")));
        // Version 4 used B/C/A. Its A and C did not process the
        // Auto Learn flag. Do not silently add room correction to old C.
        if (version == 4)
        {
            selection.setProperty ("value", float (dereverb::modelChoiceForSlot (previous)), nullptr);
            if (previous == 1)
                state.getChildWithProperty ("id", "autoLearn").setProperty ("value", 0.0f, nullptr);
        }
        else
        {
            // Version 2 used B/C/A. Versions 1 and 3 used B/A.
            const auto wasFast = previous == (version == 2 ? 2 : 1);
            selection.setProperty ("value", wasFast ? (modelSetVersion >= 4 ? 3.f : 1.f) : 0.f, nullptr);
        }
    }
#endif
#if DEREVERB_LOCAL_MODEL_SET
    // Fast ignored Auto Learn in older sessions even when the switch was on.
    if (version < 6 && int (selection.getProperty ("value")) == dereverb::modelChoiceForSlot (int (dereverb::RoomModel::fast)))
        state.getChildWithProperty ("id", "autoLearn").setProperty ("value", 0.0f, nullptr);
#endif
    state.setProperty ("modelSetVersion", modelSetVersion, nullptr);
    // Discard obsolete fields so re-saving a development preset cannot carry them forward.
    for (auto id : { "modelSize", "roomPostFilter", "chainMix" })
        if (const auto retired = state.getChildWithProperty ("id", id); retired.isValid())
            state.removeChild (retired, nullptr);
}
}

void DeReverbProcessor::loadSettings()
{
    // Keep machine defaults separate from project state. Read once before a
    // host can recall a preset, with no preferences I/O in the audio path.
    if (juce::SystemStats::getEnvironmentVariable ("DEREVERB_IGNORE_SETTINGS", {}) == "1") return;
    if (settingsFile == juce::File{} || ! settingsFile.existsAsFile() || settingsFile.getSize() > 4096) return;
    const auto settings = juce::JSON::parse (settingsFile);
    if (! settings.isObject() || ! settings["version"].isInt()
        || ! settings["cpuRuntime"].isString() || ! settings["async"].isBool()
        || ! settings["safe"].isBool() || ! settings["gpu"].isBool()) return;
    const int version = settings["version"];
    if (version != 1 && version != 2) return;
    const auto id = settings["cpuRuntime"].toString();
    if (id != "openvino" && id != "onnxruntime") return;
    if (version == 2)
    {
        const auto model = defaultModelIds.indexOf (settings["model"].toString());
        if (model < 0) return;
#if DEREVERB_LOCAL_MODEL_SET
        const auto filter = defaultFilterIds.indexOf (settings["roomFilter"].toString());
        const int fastFilter = settings.hasProperty ("fastRoomFilter")
            ? defaultFilterIds.indexOf (settings["fastRoomFilter"].toString()) : int (dereverb::RoomQuality::light);
        if (filter < 0 || fastFilter < 0 || ! settings["autoLearn"].isBool()) return;
        auto* fast = parameters.getParameter ("fastRoomQuality");
        fast->setValueNotifyingHost (fast->convertTo0to1 (float (fastFilter)));
        auto* quality = parameters.getParameter ("roomQuality");
        quality->setValueNotifyingHost (quality->convertTo0to1 (float (filter)));
        parameters.getParameter ("autoLearn")->setValueNotifyingHost (bool (settings["autoLearn"]) ? 1.f : 0.f);
#endif
        auto* choice = parameters.getParameter ("mode");
        choice->setValueNotifyingHost (choice->convertTo0to1 (float (model)));
    }
    requestedRuntime.store (runtimeFromId (id));
    saveRamOpenVino.store (settings["saveRamOpenVino"].isBool() && bool (settings["saveRamOpenVino"]));
    saveRamOnnx.store (settings["saveRamOnnx"].isBool() && bool (settings["saveRamOnnx"]));
    if (settings["cpuThreads"].isInt())
        requestedThreads.store (juce::jlimit (1, maxCpuThreads(), int (settings["cpuThreads"])));
    parameters.getParameter ("syncMode")->setValueNotifyingHost (bool (settings["async"]) ? 0.f : 1.f);
    parameters.getParameter ("safeMode")->setValueNotifyingHost (bool (settings["safe"]) ? 1.f : 0.f);
    const int scale = settings["editorScale"];
    if (scale >= 100 && scale <= 200 && scale % 25 == 0) editorScale = scale;
    if (settings["advanced"].isBool()) setAdvancedView (bool (settings["advanced"]));
    if (hasGpuAcceleration() && bool (settings["gpu"])) setGpuEnabled (true);
}

juce::Result DeReverbProcessor::saveSettings() const
{
    if (settingsFile == juce::File{}) return juce::Result::fail ("Settings file unavailable.");
    if (auto result = settingsFile.getParentDirectory().createDirectory(); result.failed()) return result;

    // Store filter choices, but keep the room profile, room-change events,
    // levels, monitoring and debug logs out of the next recording.
    juce::var settings (new juce::DynamicObject());
    auto& object = *settings.getDynamicObject();
    object.setProperty ("version", 2);
    object.setProperty ("editorScale", editorScale);
    object.setProperty ("advanced", isAdvancedView());
    object.setProperty ("cpuRuntime", runtimeId (cpuRuntime()));
    object.setProperty ("cpuThreads", cpuThreads());
    object.setProperty ("saveRamOpenVino", saveRamOpenVino.load());
    object.setProperty ("saveRamOnnx", saveRamOnnx.load());
    object.setProperty ("async", ! syncRequestedForModel());
    object.setProperty ("safe", safeMode->load() >= 0.5f);
    object.setProperty ("gpu", isGpuRequested());
    object.setProperty ("model", defaultModelIds[juce::roundToInt (mode->load())]);
#if DEREVERB_LOCAL_MODEL_SET
    object.setProperty ("autoLearn", autoLearn->load() >= 0.5f);
    object.setProperty ("roomFilter", defaultFilterIds[juce::roundToInt (roomQuality->load())]);
    object.setProperty ("fastRoomFilter", defaultFilterIds[juce::roundToInt (fastRoomQuality->load())]);
#endif
    // Verify the small temporary file before replacing the last good settings.
    // A buffered write can fail at close, for example when the disk is full.
    const auto contents = juce::JSON::toString (settings, true) + "\n";
    const juce::TemporaryFile temp (settingsFile, juce::TemporaryFile::useHiddenFile);
    if (! temp.getFile().appendData (contents.toRawUTF8(), contents.getNumBytesAsUTF8())
        || temp.getFile().loadFileAsString() != contents || ! temp.overwriteTargetFileWithTemporary())
        return juce::Result::fail ("Could not write " + settingsFile.getFullPathName());
    return juce::Result::ok();
}

juce::File DeReverbProcessor::spectralPresetFile (int slot) const
{
    if (settingsFile == juce::File{} || slot < 1 || slot > 3) return {};
    return settingsFile.getSiblingFile (settingsFile.getFileNameWithoutExtension()
                                        + "-spectral-" + juce::String (slot) + ".json");
}

bool DeReverbProcessor::saveSpectralPreset (int slot) const
{
    const auto file = spectralPresetFile (slot);
    if (file == juce::File{} || file.getParentDirectory().createDirectory().failed()) return false;
    juce::var data (new juce::DynamicObject());
    data.getDynamicObject()->setProperty ("amount", juce::roundToInt (spectralStrength->load() * 10));
    data.getDynamicObject()->setProperty ("ms", juce::roundToInt (spectralTailTime->load()));
    return file.replaceWithText (juce::JSON::toString (data, true));
}

void DeReverbProcessor::getStateInformation (juce::MemoryBlock& data)
{
    auto state = parameters.copyState();
    state.setProperty ("modelSetVersion", modelSetVersion, nullptr);
    state.setProperty ("cpuRuntime", runtimeId (cpuRuntime()), nullptr);
    state.setProperty ("cpuThreads", cpuThreads(), nullptr);
    state.setProperty ("saveRamOpenVino", saveRamOpenVino.load(), nullptr);
    state.setProperty ("saveRamOnnx", saveRamOnnx.load(), nullptr);
    state.setProperty ("advancedView", isAdvancedView(), nullptr);
    bool frozen = false;
    const auto seed = roomMonitor.save (&frozen);
    if (! seed.empty())
    {
        state.setProperty (seed.front() == 3.f ? "roomProfilesV3" : "roomProfileV2", juce::Base64::toBase64 (seed.data(), seed.size() * sizeof (float)), nullptr);
        if (frozen) state.setProperty ("roomFrozen", true, nullptr);
    }
    if (auto xml = state.createXml()) copyXmlToBinary (*xml, data);
}
void DeReverbProcessor::setStateInformation (const void* data, int bytes)
{
    if (auto xml = getXmlFromBinary (data, bytes); xml && xml->hasTagName (parameters.state.getType()))
    {
        auto state = juce::ValueTree::fromXml (*xml);
        // Old projects use the previous platform default, irrespective of
        // local defaults. Hardware-specific GPU opt-in never travels in a preset.
        requestedRuntime.store (runtimeFromId (state.getProperty ("cpuRuntime").toString()));
        runtimeFallback.store (false);
        state.removeProperty ("cpuRuntime", nullptr);
        requestedThreads.store (juce::jlimit (1, maxCpuThreads(), int (state.getProperty ("cpuThreads", 1))));
        state.removeProperty ("cpuThreads", nullptr);
        saveRamOpenVino.store (bool (state.getProperty ("saveRamOpenVino", false)));
        saveRamOnnx.store (bool (state.getProperty ("saveRamOnnx", false)));
        state.removeProperty ("saveRamOpenVino", nullptr);
        state.removeProperty ("saveRamOnnx", nullptr);
        const bool multiple = state.hasProperty ("roomProfilesV3");
        const auto encoded = state.getProperty ("roomProfilesV3", state.getProperty ("roomProfileV2", state.getProperty ("wideRoomV1"))).toString();
        state.removeProperty ("roomProfilesV3", nullptr);
        // Earlier Pin Room snapshots seeded playback but kept adapting.
        const bool frozen = state.getProperty ("roomFrozen", false);
        state.removeProperty ("roomFrozen", nullptr);
        state.removeProperty ("roomProfileV2", nullptr);
        state.removeProperty ("wideRoomV1", nullptr);
        const bool replaceRoom = encoded.isNotEmpty() || roomMonitor.hasStoredProfile() || roomMonitor.progress.load() != 0;
        if (replaceRoom)
        {
            juce::MemoryOutputStream decoded;
            // Version 7 changed the frequency grid and every recurrent network.
            // A previous profile has the same length but incompatible GRU states.
            const bool compatible = int (state.getProperty ("modelSetVersion", 0)) == modelSetVersion;
            if (compatible && encoded.isNotEmpty() && encoded.length() <= (multiple ? 8388608 : 1400000)
                && juce::Base64::convertFromBase64 (decoded, encoded))
                roomMonitor.restore (decoded.getData(), decoded.getDataSize(), frozen);
            else
                roomMonitor.forgetAll();
        }
        migrateParameters (state);
        setAdvancedView (static_cast<bool> (state.getProperty ("advancedView", false)));
        editorHistory.invalidate();
        parameters.replaceState (state);
        // Loading a saved step value is not a new edit. Retain the profile
        // that was just restored even when a host reuses a prepared processor.
        if (roomChange) restoredRoom.store (roomChange->get());
#if DEREVERB_LOCAL_MODEL_SET
        if (replaceRoom) pendingRoomRecall.store (true);
#else
        juce::ignoreUnused (replaceRoom);
#endif
    }
}
