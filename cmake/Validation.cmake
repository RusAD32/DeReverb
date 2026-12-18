# Validate the package a host will scan, not just the shared object.
set(DEREVERB_VST3_VALIDATOR "" CACHE FILEPATH "Steinberg VST3 SDK validator executable")
set(DEREVERB_PLUGINVAL "" CACHE FILEPATH "Tracktion pluginval executable")
set(DEREVERB_PLUGINVAL_LEVEL 10 CACHE STRING "pluginval strictness, 1 through 10")

function(dereverb_validator name executable)
    if(NOT EXISTS "${executable}" OR IS_DIRECTORY "${executable}")
        message(FATAL_ERROR "Cannot find ${name} at ${executable}")
    endif()
    add_test(NAME DeReverb.${name} COMMAND "${executable}" ${ARGN}
        "$<TARGET_GENEX_EVAL:DeReverb_VST3,$<TARGET_PROPERTY:DeReverb_VST3,JUCE_PLUGIN_ARTEFACT_FILE>>")
    set_tests_properties(DeReverb.${name} PROPERTIES
        LABELS "VST3;external" RUN_SERIAL TRUE TIMEOUT 1200
        ENVIRONMENT "DEREVERB_IGNORE_SETTINGS=1;DEREVERB_DEBUG_LOG=0")
endfunction()

set_tests_properties(DeReverb.VST3Factory PROPERTIES LABELS "VST3"
    ENVIRONMENT "DEREVERB_IGNORE_SETTINGS=1;DEREVERB_DEBUG_LOG=0")
if(DEREVERB_VST3_VALIDATOR)
    dereverb_validator(Steinberg "${DEREVERB_VST3_VALIDATOR}" -e)
endif()
if(DEREVERB_PLUGINVAL)
    if(NOT DEREVERB_PLUGINVAL_LEVEL MATCHES "^([1-9]|10)$")
        message(FATAL_ERROR "DEREVERB_PLUGINVAL_LEVEL must be an integer from 1 to 10")
    endif()
    dereverb_validator(Pluginval "${DEREVERB_PLUGINVAL}"
        --strictness-level "${DEREVERB_PLUGINVAL_LEVEL}" --timeout-ms 120000 --random-seed 1234 --validate)
endif()
