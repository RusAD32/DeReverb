# The stock JUCE VST3 client marks only kOffline as non-realtime. Our neural
# worker must also drain synchronously for kPrefetch: hosts may call it much
# faster than wall clock, and waiting for a background worker would cause dry
# fallback/queue overflow. Keep identical model, samples and latency in all modes.
# Generate a project-local wrapper copy; never modify the supplied JUCE tree.
set(dereverb_client "${JUCE_MODULES_DIR}/juce_audio_plugin_client/juce_audio_plugin_client_VST3.cpp")
file(READ "${dereverb_client}" dereverb_client_code)
foreach(prefix data newSetup)
    set(old "${prefix}.processMode == Vst::kOffline")
    string(FIND "${dereverb_client_code}" "${old}" match)
    if(match EQUAL -1)
        message(FATAL_ERROR "JUCE VST3 process-mode code changed; review the DeReverb prefetch adaptation")
    endif()
    string(REPLACE "${old}" "${prefix}.processMode != Vst::kRealtime"
        dereverb_client_code "${dereverb_client_code}")
endforeach()
# Preserve the offsets of Room Change automation, including multiple edges
# inside a block. All parameters still take JUCE's normal final-value path.
set(room_hook "if (auto* param = comPluginInstance->getParamForVSTParamID (vstParamID))
                        setValueAndNotifyIfChanged (*param, (float) change->value);")
string(FIND "${dereverb_client_code}" "${room_hook}" match)
if(match EQUAL -1)
    message(FATAL_ERROR "JUCE parameter handling changed; review Room Change automation")
endif()
set(room_callback [=[if (auto* param = comPluginInstance->getParamForVSTParamID (vstParamID))
                    {
                        if (auto* room = dynamic_cast<::dereverb::RoomChangeParameter*> (param))
                        {
                            room->clearPoints();
                            for (Steinberg::int32 point = 0; point < numPoints; ++point)
                                if (const auto edge = getPointFromQueue (paramQueue, point))
                                    room->push (edge->offsetSamples, static_cast<float> (edge->value));
                        }
                        setValueAndNotifyIfChanged (*param, (float) change->value);
                    }]=])
string(REPLACE "${room_hook}" "${room_callback}" dereverb_client_code "${dereverb_client_code}")
string(REPLACE "#include <juce_audio_processors_headless/format_types/juce_LegacyAudioParameter.h>"
    "#include <juce_audio_processors_headless/format_types/juce_LegacyAudioParameter.h>\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/Source/RoomChangeParameter.h\""
    dereverb_client_code "${dereverb_client_code}")
set(dereverb_generated_client "${CMAKE_CURRENT_BINARY_DIR}/DeReverbVST3Client.cpp")
set(existing "")
if(EXISTS "${dereverb_generated_client}")
    file(READ "${dereverb_generated_client}" existing)
endif()
if(NOT existing STREQUAL dereverb_client_code)
    file(WRITE "${dereverb_generated_client}" "${dereverb_client_code}")
endif()
get_target_property(dereverb_client_links DeReverb_VST3 LINK_LIBRARIES)
list(FILTER dereverb_client_links EXCLUDE REGEX "juce_audio_plugin_client_VST3")
set_property(TARGET DeReverb_VST3 PROPERTY LINK_LIBRARIES "${dereverb_client_links}")
target_sources(DeReverb_VST3 PRIVATE "${dereverb_generated_client}")
target_compile_definitions(DeReverb_VST3 PRIVATE
    JucePlugin_Build_AU=0 JucePlugin_Build_AUv3=0 JucePlugin_Build_AAX=0
    JucePlugin_Build_LV2=0 JucePlugin_Build_Standalone=0 JucePlugin_Build_Unity=0
    JucePlugin_Build_VST=0 JucePlugin_Build_VST3=1)
if(APPLE)
    enable_language(OBJCXX)
    set_source_files_properties("${dereverb_generated_client}" PROPERTIES LANGUAGE OBJCXX)
endif()
