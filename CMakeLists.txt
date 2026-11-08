cmake_minimum_required(VERSION 3.22)
project(DeReverb VERSION 0.9.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(DEREVERB_BUILD_TESTS "Build DSP, processor and inference validation tools" ON)
option(DEREVERB_FASTENHANCER_PROTOTYPE "Compare full-cycle FastEnhancer checkpoints" ON)
option(DEREVERB_FASTENHANCER_INT8 "Embed dynamic INT8 FastEnhancer dense/GRU weights; retain FP32 signal/state" ON)
option(DEREVERB_TCN_INT8 "Embed calibrated INT8 TCN pointwise layers; retain FP32 depthwise, signal and state" ON)
option(DEREVERB_UVR_PROTOTYPE "Build the UVR context comparison prototype" ON)
if(DEREVERB_FASTENHANCER_PROTOTYPE)
    set(DEREVERB_UVR_PROTOTYPE OFF)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/Models/selected_models.json" SELECTED_MODELS)
    foreach(model IN ITEMS a_fast b_quality)
        string(JSON EXPECTED_SHA GET "${SELECTED_MODELS}" ${model} sha256)
        file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/Models/model_${model}.onnx" ACTUAL_SHA)
        if(NOT ACTUAL_SHA STREQUAL EXPECTED_SHA)
            message(FATAL_ERROR "Embedded ${model} model differs from selected checkpoint")
        endif()
    endforeach()
endif()
if(DEREVERB_UVR_PROTOTYPE AND NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Models/uvr_dereverb_44100_wave.onnx")
    message(FATAL_ERROR "Run scripts/export_uvr_model.py in the development Python environment first")
endif()
set(DEREVERB_INFERENCE_THREADS "1" CACHE STRING "Threads per ONNX session: 1, 2 or 4")
set_property(CACHE DEREVERB_INFERENCE_THREADS PROPERTY STRINGS 1 2 4)
if(NOT DEREVERB_INFERENCE_THREADS MATCHES "^(1|2|4)$")
    message(FATAL_ERROR "DEREVERB_INFERENCE_THREADS must be 1, 2 or 4")
endif()
option(DEREVERB_UVR_OPENVINO "Run the UVR neural network on OpenVINO CPU FP32" ON)
set(DEREVERB_UVR_THREAD_DEFAULT 4)
if(DEREVERB_UVR_OPENVINO)
    set(DEREVERB_UVR_THREAD_DEFAULT 2)
endif()
set(DEREVERB_UVR_THREADS "${DEREVERB_UVR_THREAD_DEFAULT}" CACHE STRING "UVR threads per session: 1, 2 or 4")
if(NOT DEREVERB_UVR_THREADS MATCHES "^(1|2|4)$")
    message(FATAL_ERROR "DEREVERB_UVR_THREADS must be 1, 2 or 4")
endif()
set(OPENVINO_ROOT "" CACHE PATH "Pinned native OpenVINO SDK")
if(NOT APPLE AND (DEREVERB_FASTENHANCER_PROTOTYPE OR (DEREVERB_UVR_PROTOTYPE AND DEREVERB_UVR_OPENVINO)))
    if(NOT OPENVINO_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/openvino-path.txt")
        file(STRINGS "Dependencies/openvino-path.txt" OPENVINO_ROOT LIMIT_COUNT 1)
    endif()
    if(NOT EXISTS "${OPENVINO_ROOT}/cmake/OpenVINOConfig.cmake")
        message(FATAL_ERROR "Run python3 scripts/fetch_openvino.py first, or set OPENVINO_ROOT")
    endif()
    find_package(OpenVINO 2026.4.1 EXACT REQUIRED COMPONENTS Runtime PATHS "${OPENVINO_ROOT}/cmake" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
    if(DEREVERB_UVR_PROTOTYPE)
    foreach(part analysis mask synthesis)
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Models/uvr_${part}.onnx")
            message(FATAL_ERROR "Run scripts/split_uvr_model.py after exporting the UVR model")
        endif()
    endforeach()
    endif()
endif()
set(JUCE_PATH "" CACHE PATH "Optional JUCE 8.0.12 source tree")
if(NOT JUCE_PATH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../JUCE-8.0.12/CMakeLists.txt")
    set(JUCE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../JUCE-8.0.12")
endif()
if(JUCE_PATH AND NOT EXISTS "${JUCE_PATH}/CMakeLists.txt")
    message(FATAL_ERROR "JUCE_PATH does not point to a JUCE source tree")
endif()
set(ONNXRUNTIME_ROOT "" CACHE PATH "Native CPU ONNX Runtime distribution")
if(NOT ONNXRUNTIME_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/runtime-path.txt")
    file(STRINGS "Dependencies/runtime-path.txt" ONNXRUNTIME_ROOT LIMIT_COUNT 1)
endif()
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h"
   OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Models/dpdfnet2_48khz_hr.onnx"
   OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Models/dpdfnet8_48khz_hr.onnx"
   OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/kissfft/kiss_fft.c")
    message(FATAL_ERROR "Run python3 scripts/fetch_dependencies.py first")
endif()

# Same pinned r8brain/PFFFT-double configuration as PeakGuard. Keep this
# dependency local to DeReverb so it also builds outside that sibling project.
set(R8B_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/r8brain-free-src-26f847bf05853fa9e69a90c088c51a2ee46f3c97")
if(NOT EXISTS "${R8B_SOURCE}/CDSPResampler.h")
    message(FATAL_ERROR "Run python3 scripts/fetch_dependencies.py to fetch r8brain 7.4")
endif()
# The bundled double implementation reuses a float-source header with
# '#define float double', but that does not remove rounded 'f' literals.
# Generate a private double-only header so 3/5-radix postfilter FFTs retain
# double accuracy. The vendor files and the float implementation stay intact.
set(PFFFT_DOUBLE_BUILD "${CMAKE_CURRENT_BINARY_DIR}/pffft-double")
file(MAKE_DIRECTORY "${PFFFT_DOUBLE_BUILD}")
file(READ "${R8B_SOURCE}/fft/pffft_priv_impl.h" PFFFT_DOUBLE_CODE)
string(REGEX REPLACE "(^|[^A-Za-z0-9_])(([0-9]+\\.[0-9]*|\\.[0-9]+)([eE][-+]?[0-9]+)?)f" "\\1\\2" PFFFT_DOUBLE_CODE "${PFFFT_DOUBLE_CODE}")
file(CONFIGURE OUTPUT "${PFFFT_DOUBLE_BUILD}/pffft_priv_impl.h" CONTENT "${PFFFT_DOUBLE_CODE}" @ONLY)
configure_file("${R8B_SOURCE}/fft/pffft_double.c" "${PFFFT_DOUBLE_BUILD}/pffft_double.c" COPYONLY)
add_library(DeReverbR8brain STATIC "${PFFFT_DOUBLE_BUILD}/pffft_double.c")
target_include_directories(DeReverbR8brain SYSTEM PRIVATE "${R8B_SOURCE}/fft")
target_include_directories(DeReverbR8brain SYSTEM PUBLIC "${R8B_SOURCE}")
target_compile_definitions(DeReverbR8brain PUBLIC
    PFFFT_ENABLE_NEON=1 R8B_EXTFFT=0 R8B_PFFFT_DOUBLE=1)
set_source_files_properties("${PFFFT_DOUBLE_BUILD}/pffft_double.c" PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANG_AND_ID:C,AppleClang,Clang,GNU>:-w>;$<$<COMPILE_LANG_AND_ID:C,MSVC>:/W0>")

if(JUCE_PATH)
    add_subdirectory("${JUCE_PATH}" "${CMAKE_BINARY_DIR}/JUCE" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE
        URL https://github.com/juce-framework/JUCE/archive/refs/tags/8.0.12.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(JUCE)
endif()
include(cmake/JuceVBlankShutdown.cmake)
add_library(onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_ROOT}/include")
if(APPLE)
    find_library(ORT_LIBRARY NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib"
        NO_DEFAULT_PATH NO_CACHE REQUIRED)
elseif(WIN32)
    set(ORT_LIBRARY "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
    set_target_properties(onnxruntime PROPERTIES IMPORTED_IMPLIB "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
else()
    set(ORT_LIBRARY "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so.1.31.0")
endif()
set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION "${ORT_LIBRARY}")

add_library(DeReverbPffft STATIC "${R8B_SOURCE}/fft/pffft.c")
target_include_directories(DeReverbPffft SYSTEM PUBLIC "${R8B_SOURCE}/fft")
target_compile_definitions(DeReverbPffft PRIVATE PFFFT_ENABLE_NEON=1)

add_library(DeReverbDSP STATIC Source/DpdfNetBackend.cpp Source/FastEnhancerBackend.cpp Source/MediumEnhancerBackend.cpp Source/UvrBackend.cpp Source/UvrInference.cpp Source/SelectableBackend.cpp Source/StreamingEngine.cpp Source/HostRateEngine.cpp )
target_include_directories(DeReverbDSP PUBLIC Source)
target_link_libraries(DeReverbDSP PUBLIC onnxruntime DeReverbR8brain DeReverbPffft)
target_compile_definitions(DeReverbDSP PRIVATE DEREVERB_INFERENCE_THREADS=${DEREVERB_INFERENCE_THREADS} DEREVERB_UVR_THREADS=${DEREVERB_UVR_THREADS})
if(WIN32)
    target_compile_definitions(DeReverbDSP PUBLIC ORT_API_MANUAL_INIT=1)
endif()
if(DEREVERB_FASTENHANCER_PROTOTYPE)
    target_sources(DeReverbDSP PRIVATE Source/NewTcnBackend.cpp)
endif()
if(NOT APPLE AND (DEREVERB_FASTENHANCER_PROTOTYPE OR (DEREVERB_UVR_PROTOTYPE AND DEREVERB_UVR_OPENVINO)))
    target_link_libraries(DeReverbDSP PUBLIC openvino::runtime)
    if(DEREVERB_UVR_PROTOTYPE)
        target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_UVR_OPENVINO=1)
    endif()
endif()
if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(DeReverbDSP PUBLIC Threads::Threads)
endif()

juce_add_plugin(DeReverb
    COMPANY_NAME "RusAD"
    COMPANY_WEBSITE "https://github.com/RusAD32"
    BUNDLE_ID "org.rusad.DeReverb"
    PLUGIN_MANUFACTURER_CODE RsAD
    PLUGIN_CODE DrVb
    FORMATS VST3 Standalone
    PRODUCT_NAME "DeReverb"
    DESCRIPTION "CPU speech dereverberation prototype"
    IS_SYNTH FALSE NEEDS_MIDI_INPUT FALSE NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    NEEDS_WEB_BROWSER FALSE NEEDS_CURL FALSE
    VST3_CATEGORIES Fx Restoration)
juce_generate_juce_header(DeReverb)
if(DEREVERB_FASTENHANCER_PROTOTYPE)
    add_library(DeReverbModel INTERFACE)
else()
    juce_add_binary_data(DeReverbModel NAMESPACE DeReverbModel HEADER_NAME DeReverbModel.h
        SOURCES Models/dpdfnet2_48khz_hr.onnx Models/dpdfnet8_48khz_hr.onnx)
endif()
if(DEREVERB_FASTENHANCER_PROTOTYPE)
    set(FAST_MODEL_SOURCES Models/model_a_fast.onnx Models/model_b_quality.onnx)
    juce_add_binary_data(DeReverbFastModel NAMESPACE DeReverbFastModel HEADER_NAME DeReverbFastModel.h
        SOURCES ${FAST_MODEL_SOURCES})
    target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_FASTENHANCER_INT8=$<BOOL:${DEREVERB_FASTENHANCER_INT8}>)
    target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_TCN_INT8=$<BOOL:${DEREVERB_TCN_INT8}>)
    target_link_libraries(DeReverb PRIVATE DeReverbFastModel)
    target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_FASTENHANCER_PROTOTYPE=1)
endif()
if(DEREVERB_UVR_PROTOTYPE)
    if(DEREVERB_UVR_OPENVINO)
        set(UVR_ASSETS Models/uvr_analysis.onnx Models/uvr_mask.onnx Models/uvr_synthesis.onnx)
    else()
        set(UVR_ASSETS Models/uvr_dereverb_44100_wave.onnx)
    endif()
    juce_add_binary_data(DeReverbUvrModel NAMESPACE DeReverbUvrModel HEADER_NAME DeReverbUvrModel.h SOURCES ${UVR_ASSETS})
    target_link_libraries(DeReverb PRIVATE DeReverbUvrModel)
    target_compile_definitions(DeReverb PUBLIC DEREVERB_UVR_PROTOTYPE=1)
endif()
juce_add_binary_data(DeReverbArtwork NAMESPACE DeReverbArtwork HEADER_NAME DeReverbArtwork.h
    SOURCES Resources/RusADLogo.svg)
target_sources(DeReverb PRIVATE Source/PluginProcessor.cpp Source/PluginProcessor.h
    Source/PluginEditor.cpp Source/PluginEditor.h Source/RealtimeDebugLog.cpp Source/RealtimeDebugLog.h)
target_compile_definitions(DeReverb PUBLIC
    JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(DeReverb PRIVATE DeReverbDSP DeReverbModel DeReverbArtwork juce::juce_audio_utils
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
include(cmake/PrefetchClient.cmake)
if(WIN32)
    target_sources(DeReverb PRIVATE Source/WindowsRuntimeLoader.cpp)
    target_link_libraries(DeReverb PUBLIC delayimp)
    target_link_options(DeReverb PUBLIC
        /DELAYLOAD:onnxruntime.dll /DELAYLOAD:openvino.dll
        /INCLUDE:__pfnDliNotifyHook2)
endif()

file(GLOB_RECURSE DEREVERB_LICENSE_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Licenses/*")
if(NOT APPLE AND (DEREVERB_FASTENHANCER_PROTOTYPE OR (DEREVERB_UVR_PROTOTYPE AND DEREVERB_UVR_OPENVINO)))
    file(GLOB OPENVINO_RUNTIME_LIBS
        "${OPENVINO_ROOT}/libs/libopenvino.*" "${OPENVINO_ROOT}/libs/openvino.dll"
        "${OPENVINO_ROOT}/libs/*openvino_onnx_frontend*" "${OPENVINO_ROOT}/libs/*openvino_ir_frontend*"
        "${OPENVINO_ROOT}/libs/*cpu_plugin*" "${OPENVINO_ROOT}/libs/libtbb*"
        "${OPENVINO_ROOT}/libs/tbb*.dll" "${OPENVINO_ROOT}/libs/libhwloc*" "${OPENVINO_ROOT}/libs/hwloc*.dll")
endif()
foreach(target DeReverb_VST3 DeReverb_Standalone)
    set(OPENVINO_COPY_COMMANDS)
    if(APPLE)
        set(OPENVINO_DEST "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks")
    else()
        set(OPENVINO_DEST "$<TARGET_FILE_DIR:${target}>")
    endif()
    foreach(library IN LISTS OPENVINO_RUNTIME_LIBS)
        list(APPEND OPENVINO_COPY_COMMANDS COMMAND ${CMAKE_COMMAND} -E copy_if_different "${library}" "${OPENVINO_DEST}/")
    endforeach()
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${DEREVERB_LICENSE_FILES})
    if(APPLE)
        set(FRAMEWORK_CLEAN_COMMAND)
        if(DEREVERB_FASTENHANCER_PROTOTYPE)
            # A reused 0.7 build directory may contain unused OpenVINO dylibs.
            set(FRAMEWORK_CLEAN_COMMAND COMMAND ${CMAKE_COMMAND} -E remove_directory "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks")
        endif()
        # Ship the native runtime inside both bundles. Never rely on the build
        # machine's dependency directory when loading the finished plugin.
        set_property(TARGET ${target} PROPERTY BUILD_WITH_INSTALL_RPATH TRUE)
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH "@loader_path/../Frameworks")
        add_custom_command(TARGET ${target} POST_BUILD
            ${FRAMEWORK_CLEAN_COMMAND}
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks"
            COMMAND ${CMAKE_COMMAND} -E rm -f "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks/libonnxruntime.1.31.0.dylib"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_LIBRARY}"
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks/libonnxruntime.1.23.0.dylib"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/Licenses"
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Resources/Licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Resources/Licenses/ONNXRuntime-ThirdPartyNotices.txt"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/LICENSE"
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Resources/Licenses/ONNXRuntime-MIT.txt"
            ${OPENVINO_COPY_COMMANDS}
            COMMAND /usr/bin/codesign --force --sign - "$<TARGET_BUNDLE_DIR:${target}>"
            VERBATIM)
    elseif(WIN32)
        file(GLOB ORT_WINDOWS_RUNTIME_LIBS "${ONNXRUNTIME_ROOT}/lib/*.dll")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ORT_WINDOWS_RUNTIME_LIBS} "$<TARGET_FILE_DIR:${target}>"
            ${OPENVINO_COPY_COMMANDS}
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/Licenses"
                "$<TARGET_FILE_DIR:${target}>/Licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/LICENSE"
                "$<TARGET_FILE_DIR:${target}>/Licenses/ONNXRuntime-MIT.txt"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
                "$<TARGET_FILE_DIR:${target}>/Licenses/ONNXRuntime-ThirdPartyNotices.txt"
            VERBATIM)
    else()
        set_property(TARGET ${target} PROPERTY BUILD_RPATH "$ORIGIN")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_LIBRARY}" "$<TARGET_FILE_DIR:${target}>/libonnxruntime.so.1"
            ${OPENVINO_COPY_COMMANDS}
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/Licenses"
                "$<TARGET_FILE_DIR:${target}>/../Resources/Licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/LICENSE"
                "$<TARGET_FILE_DIR:${target}>/../Resources/Licenses/ONNXRuntime-MIT.txt"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
                "$<TARGET_FILE_DIR:${target}>/../Resources/Licenses/ONNXRuntime-ThirdPartyNotices.txt"
            VERBATIM)
    endif()
endforeach()

if(DEREVERB_BUILD_TESTS)
    add_executable(DeReverbRealFFTTests Tests/RealFFTTests.cpp Dependencies/kissfft/kiss_fft.c Dependencies/kissfft/kiss_fftr.c)
    target_include_directories(DeReverbRealFFTTests PRIVATE Source Dependencies/kissfft)
    target_link_libraries(DeReverbRealFFTTests PRIVATE DeReverbPffft DeReverbR8brain)
    add_test(NAME DeReverb.RealFFT COMMAND DeReverbRealFFTTests)
    enable_testing()
    add_executable(DeReverbEngineTests Tests/EngineTests.cpp)
    target_link_libraries(DeReverbEngineTests PRIVATE DeReverbDSP)
    add_test(NAME DeReverb.Engine COMMAND DeReverbEngineTests)
    add_executable(DeReverbDebugLogTests Tests/DebugLogTests.cpp Source/RealtimeDebugLog.cpp)
    target_include_directories(DeReverbDebugLogTests PRIVATE Source)
    if(UNIX)
        target_link_libraries(DeReverbDebugLogTests PRIVATE Threads::Threads)
    endif()
    add_test(NAME DeReverb.DebugLog COMMAND DeReverbDebugLogTests)
    add_executable(DeReverbResamplingTests Tests/ResamplingTests.cpp)
    target_link_libraries(DeReverbResamplingTests PRIVATE DeReverbDSP)
    add_test(NAME DeReverb.Resampling COMMAND DeReverbResamplingTests)
    set_tests_properties(DeReverb.Resampling PROPERTIES TIMEOUT 180)
    add_executable(DeReverbRender Tests/Render.cpp)
    target_link_libraries(DeReverbRender PRIVATE DeReverbDSP DeReverbModel juce::juce_audio_formats)
    if(DEREVERB_FASTENHANCER_PROTOTYPE)
        target_link_libraries(DeReverbRender PRIVATE DeReverbFastModel)
    endif()
    if(DEREVERB_UVR_PROTOTYPE)
        target_link_libraries(DeReverbRender PRIVATE DeReverbUvrModel)
        target_compile_definitions(DeReverbRender PRIVATE DEREVERB_UVR_PROTOTYPE=1)
    endif()
    target_compile_definitions(DeReverbRender PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
    add_executable(DeReverbProcessorTests Tests/ProcessorTests.cpp)
    target_include_directories(DeReverbProcessorTests PRIVATE
        "${CMAKE_BINARY_DIR}/DeReverb_artefacts/JuceLibraryCode" "${JUCE_MODULES_DIR}")
    target_link_libraries(DeReverbProcessorTests PRIVATE DeReverb DeReverbDSP DeReverbModel)
    if(DEREVERB_FASTENHANCER_PROTOTYPE)
        target_link_libraries(DeReverbProcessorTests PRIVATE DeReverbFastModel)
    endif()
    if(DEREVERB_UVR_PROTOTYPE)
        target_link_libraries(DeReverbProcessorTests PRIVATE DeReverbUvrModel)
    endif()
    add_test(NAME DeReverb.Processor COMMAND DeReverbProcessorTests)
    add_executable(DeReverbEditorTests Tests/EditorTests.cpp)
    target_include_directories(DeReverbEditorTests PRIVATE
        "${CMAKE_BINARY_DIR}/DeReverb_artefacts/JuceLibraryCode" "${JUCE_MODULES_DIR}")
    target_link_libraries(DeReverbEditorTests PRIVATE DeReverb DeReverbDSP DeReverbModel)
    add_test(NAME DeReverb.Editor COMMAND DeReverbEditorTests)
    if(WIN32)
        add_executable(DeReverbEditorWindowTests Tests/EditorWindowTests.cpp)
        target_include_directories(DeReverbEditorWindowTests PRIVATE
            "${CMAKE_BINARY_DIR}/DeReverb_artefacts/JuceLibraryCode" "${JUCE_MODULES_DIR}")
        target_link_libraries(DeReverbEditorWindowTests PRIVATE DeReverb DeReverbDSP DeReverbModel)
    endif()
    set_tests_properties(DeReverb.Engine DeReverb.Processor PROPERTIES TIMEOUT 300)
    add_executable(DeReverbVST3FactoryTests Tests/VST3FactoryTests.cpp
        "${JUCE_MODULES_DIR}/juce_audio_processors_headless/format_types/VST3_SDK/pluginterfaces/base/coreiids.cpp"
        "${JUCE_MODULES_DIR}/juce_audio_processors_headless/format_types/VST3_SDK/public.sdk/source/vst/vstinitiids.cpp")
    if(DEREVERB_FASTENHANCER_PROTOTYPE)
        target_compile_definitions(DeReverbVST3FactoryTests PRIVATE DEREVERB_FASTENHANCER_PROTOTYPE=1)
    endif()
    target_include_directories(DeReverbVST3FactoryTests SYSTEM PRIVATE
        "${JUCE_MODULES_DIR}/juce_audio_processors_headless/format_types/VST3_SDK")
    if(APPLE)
        target_link_libraries(DeReverbVST3FactoryTests PRIVATE "-framework CoreFoundation")
    elseif(UNIX)
        target_link_libraries(DeReverbVST3FactoryTests PRIVATE ${CMAKE_DL_LIBS})
    endif()
    if(DEREVERB_UVR_PROTOTYPE)
        target_compile_definitions(DeReverbVST3FactoryTests PRIVATE DEREVERB_UVR_PROTOTYPE=1)
    endif()
    add_dependencies(DeReverbVST3FactoryTests DeReverb_VST3)
    add_test(NAME DeReverb.VST3Factory COMMAND DeReverbVST3FactoryTests "$<TARGET_FILE:DeReverb_VST3>")
    set_tests_properties(DeReverb.VST3Factory PROPERTIES TIMEOUT 300)
endif()
