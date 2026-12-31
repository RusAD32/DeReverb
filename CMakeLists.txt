cmake_minimum_required(VERSION 3.22)
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()
project(DeReverb VERSION 0.9.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(DEREVERB_CUDA_CONCURRENT_RUNS "Allow concurrent CUDA Run calls on a shared session" ON)
option(DEREVERB_GPU_PROFILING "Instrument GPU benchmark stages (development only)" OFF)
option(DEREVERB_BUILD_TESTS "Build DSP, processor and inference validation tools" ON)
set(DEREVERB_CUDA_MEMORY_MB "256" CACHE STRING "CUDA arena budget per shared model in MiB")
if(NOT DEREVERB_CUDA_MEMORY_MB MATCHES "^[0-9]+$" OR DEREVERB_CUDA_MEMORY_MB LESS 64 OR DEREVERB_CUDA_MEMORY_MB GREATER 65536)
    message(FATAL_ERROR "DEREVERB_CUDA_MEMORY_MB must be between 64 and 65536")
endif()
option(DEREVERB_FASTENHANCER_PROTOTYPE "Build the MCRNet plug-in (off selects historical prototypes)" ON)
option(DEREVERB_GPU_MODEL_FOLDING "Prepare/embed derived GPU models (requires Python numpy/onnx)" OFF)
option(DEREVERB_CUDA_FOLDED_MODELS "Embed experimental folded CUDA graphs (slower on validated models)" OFF)
option(DEREVERB_COREML_MODELS "Embed prepared CoreML graphs with supported PReLU/Gather layouts" OFF)
option(DEREVERB_TENSORRT "Enable optional TensorRT provider (requires TensorRT runtime libraries)" OFF)
if((DEREVERB_TENSORRT OR DEREVERB_CUDA_FOLDED_MODELS) AND NOT DEREVERB_GPU_MODEL_FOLDING)
    message(FATAL_ERROR "Derived GPU graphs require -DDEREVERB_GPU_MODEL_FOLDING=ON for model preparation")
endif()
set(DEREVERB_GPU_MODEL_PYTHON "" CACHE FILEPATH "Python with numpy/onnx for GPU model preparation")
option(DEREVERB_FASTENHANCER_INT8 "Embed dynamic INT8 FastEnhancer dense/GRU weights; retain FP32 signal/state" ON)
option(DEREVERB_TCN_INT8 "Embed calibrated INT8 TCN pointwise layers; retain FP32 depthwise, signal and state" ON)
option(DEREVERB_UVR_PROTOTYPE "Build the UVR context comparison prototype" ON)
if(DEREVERB_FASTENHANCER_PROTOTYPE)
    set(DEREVERB_UVR_PROTOTYPE OFF)
    set(MODEL_SET a_fast b_quality c_alternate d_large room_broad room_delay room_adaptive
        room_delay_quality_a room_delay_quality_b)
    set(MODEL_MANIFEST selected_models.json)
    set(DEREVERB_LOCAL_MODEL_SET ON)
    # The temporal decoder and its host-side delay rings form a single model.
    set(MCRNET_LARGE_PREVIEW_HOPS 94 CACHE STRING "Preview of the embedded Large export" FORCE)
    set(MODEL_MANIFEST_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Models/${MODEL_MANIFEST}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MODEL_MANIFEST_PATH}")
    file(READ "${MODEL_MANIFEST_PATH}" SELECTED_MODELS)
    foreach(model IN LISTS MODEL_SET)
        string(JSON EXPECTED_SHA GET "${SELECTED_MODELS}" ${model} sha256)
        string(JSON MODEL_FILE GET "${SELECTED_MODELS}" ${model} file)
        set(MODEL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Models/${MODEL_FILE}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MODEL_PATH}")
        file(SHA256 "${MODEL_PATH}" ACTUAL_SHA)
        if(NOT ACTUAL_SHA STREQUAL EXPECTED_SHA)
            message(FATAL_ERROR "Embedded ${model} model differs from selected checkpoint")
        endif()
        set(MODEL_PATH_${model} "${MODEL_PATH}")
        list(APPEND FAST_MODEL_SOURCES "${MODEL_PATH}")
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
set(ONNXRUNTIME_ROOT "" CACHE PATH "Native ONNX Runtime distribution (CPU, CUDA, or DirectML)")
if(NOT ONNXRUNTIME_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/runtime-path.txt")
    file(STRINGS "Dependencies/runtime-path.txt" ONNXRUNTIME_ROOT LIMIT_COUNT 1)
endif()
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h"
   OR (NOT DEREVERB_LOCAL_MODEL_SET AND
       (NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Models/dpdfnet2_48khz_hr.onnx" OR
        NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Models/dpdfnet8_48khz_hr.onnx"))
   OR (DEREVERB_BUILD_TESTS AND NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/kissfft/kiss_fft.c"))
    message(FATAL_ERROR "Run python3 scripts/fetch_dependencies.py first")
endif()

if(JUCE_PATH)
    add_subdirectory("${JUCE_PATH}" "${CMAKE_BINARY_DIR}/JUCE" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE
        URL https://github.com/juce-framework/JUCE/archive/refs/tags/8.0.12.tar.gz
        URL_HASH SHA256=dec1a8baee5aaec4502b717a421b850e257ab7e9c2efd03766185ec1957cf102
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
if(APPLE)
    # SDK distributions have different install names (major-only or full
    # version). Bundle the exact name dyld will request, including GPU SDKs.
    execute_process(COMMAND otool -D "${ORT_LIBRARY}" OUTPUT_VARIABLE ORT_INSTALL_ID
        OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX REPLACE "^[^\n]*\n[ \t]*" "" ORT_INSTALL_ID "${ORT_INSTALL_ID}")
    get_filename_component(ORT_BUNDLE_NAME "${ORT_INSTALL_ID}" NAME)
endif()

# The release pins an engine revision. Development checkouts can build
# directly against a sibling repository, without a network connection.
set(MCRNET_R8BRAIN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/Dependencies/r8brain-free-src-26f847bf05853fa9e69a90c088c51a2ee46f3c97")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(DEREVERB_LINUX_CUDA_ROOT "" CACHE PATH "Optional local NVIDIA Python runtime package directory")
endif()
set(MCRNET_CUDA_ROOT "${DEREVERB_LINUX_CUDA_ROOT}")
set(MCRNET_CUDA_MEMORY_MB "${DEREVERB_CUDA_MEMORY_MB}")
set(MCRNET_CUDA_CONCURRENT_RUNS "${DEREVERB_CUDA_CONCURRENT_RUNS}")
set(MCRNET_GPU_PROFILING "${DEREVERB_GPU_PROFILING}")
set(MCRNET_INFERENCE_THREADS "${DEREVERB_INFERENCE_THREADS}")
set(MCRNET_BUILD_TESTS "${DEREVERB_BUILD_TESTS}")
if(DEREVERB_BUILD_TESTS)
    enable_testing()
endif()
include(cmake/MCRNet.cmake)

add_library(DeReverbDSP STATIC Source/SelectableBackend.cpp Source/SpectralTail.cpp)
if(NOT DEREVERB_LOCAL_MODEL_SET)
    target_sources(DeReverbDSP PRIVATE Source/DpdfNetBackend.cpp Source/UvrBackend.cpp Source/UvrInference.cpp)
endif()
target_link_libraries(DeReverbDSP PUBLIC mcrnet::inference)
target_include_directories(DeReverbDSP PUBLIC Source)
target_compile_definitions(DeReverbDSP PRIVATE DEREVERB_UVR_THREADS=${DEREVERB_UVR_THREADS})
if(DEREVERB_UVR_PROTOTYPE AND DEREVERB_UVR_OPENVINO AND NOT APPLE)
    target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_UVR_OPENVINO=1)
endif()
if(UNIX)
    find_package(Threads REQUIRED)
endif()

set(DEREVERB_PRODUCT "DeReverb")
set(DEREVERB_BUNDLE_ID "org.rusad.DeReverb")
set(DEREVERB_PLUGIN_CODE DrVb)
if(DEREVERB_LOCAL_MODEL_SET)
    target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_LOCAL_MODEL_SET=1)
endif()

juce_add_plugin(DeReverb
    COMPANY_NAME "RusAD"
    COMPANY_WEBSITE "https://github.com/RusAD32"
    BUNDLE_ID "${DEREVERB_BUNDLE_ID}"
    PLUGIN_MANUFACTURER_CODE RsAD
    PLUGIN_CODE ${DEREVERB_PLUGIN_CODE}
    FORMATS VST3 Standalone
    PRODUCT_NAME "${DEREVERB_PRODUCT}"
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
    if(DEREVERB_GPU_MODEL_FOLDING OR DEREVERB_COREML_MODELS)
        message(FATAL_ERROR "The upstream derived graphs require the old checkpoints. Build the local models with the native GPU provider.")
    endif()
    target_compile_definitions(DeReverbDSP PUBLIC DEREVERB_COREML_MODELS=$<BOOL:${DEREVERB_COREML_MODELS}>
        DEREVERB_GPU_MODEL_FOLDING=$<BOOL:${DEREVERB_GPU_MODEL_FOLDING}>
        DEREVERB_CUDA_FOLDED_MODELS=$<BOOL:${DEREVERB_CUDA_FOLDED_MODELS}>
        DEREVERB_TENSORRT=$<BOOL:${DEREVERB_TENSORRT}>)
    include(cmake/EmbedModels.cmake)
    dereverb_embed_models(${FAST_MODEL_SOURCES})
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
if(DEREVERB_LOCAL_MODEL_SET)
    # Keep the complete notices readable in a host even without a browser or
    # access to the repository. The unmodified files also ship in Licenses/.
    set(DIALOGS_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/Licenses/TrainingData/LangswapOpenRAIL.md")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${DIALOGS_LICENSE}")
    file(SHA256 "${DIALOGS_LICENSE}" DIALOGS_LICENSE_SHA256)
    if(NOT DIALOGS_LICENSE_SHA256 STREQUAL "e136a6af001dd43a9002f20f39dd56d200afa9a6d408e28a625d90c9a0c22143")
        message(FATAL_ERROR "The complete Dialogs license for the training revision is required")
    endif()
    juce_add_binary_data(DeReverbNotices NAMESPACE DeReverbNotices HEADER_NAME DeReverbNotices.h
        SOURCES Licenses/TrainingData/TrainingData.txt Licenses/TrainingData/LangswapOpenRAIL.md
                Licenses/Copyright-Contact.txt THIRD_PARTY_NOTICES.md
                Licenses/TrainingData/CC0.txt Licenses/TrainingData/CCBY40.txt
                Licenses/TrainingData/CCBYSA40.txt Licenses/TrainingData/CCBYNC40.txt
                Licenses/TrainingData/CCBYNCSA40.txt Licenses/TrainingData/HiFiTTS.txt
                Licenses/TrainingData/AachenAIR.txt Licenses/TrainingData/BRUDEX.txt
                Licenses/TrainingData/RIRGenerator.txt)
    target_link_libraries(DeReverb PRIVATE DeReverbNotices)
endif()
target_sources(DeReverb PRIVATE Source/PluginProcessor.cpp Source/PluginProcessor.h
    Source/PluginState.cpp Source/PluginParameters.cpp Source/TransportClock.h
    Source/PluginEditor.cpp Source/PluginEditor.h Source/SpectrumPanel.cpp Source/SpectrumPanel.h
    Source/RealtimeDebugLog.cpp Source/RealtimeDebugLog.h)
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
list(APPEND DEREVERB_LICENSE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md")
if(NOT APPLE AND (DEREVERB_FASTENHANCER_PROTOTYPE OR (DEREVERB_UVR_PROTOTYPE AND DEREVERB_UVR_OPENVINO)))
    file(GLOB OPENVINO_RUNTIME_LIBS
        "${OPENVINO_ROOT}/libs/libopenvino.*" "${OPENVINO_ROOT}/libs/openvino.dll"
        "${OPENVINO_ROOT}/libs/*openvino_onnx_frontend*" "${OPENVINO_ROOT}/libs/*openvino_ir_frontend*"
        "${OPENVINO_ROOT}/libs/*cpu_plugin*" "${OPENVINO_ROOT}/libs/*gpu_plugin*" "${OPENVINO_ROOT}/libs/libtbb*"
        "${OPENVINO_ROOT}/libs/tbb*.dll" "${OPENVINO_ROOT}/libs/libhwloc*" "${OPENVINO_ROOT}/libs/hwloc*.dll")
endif()
foreach(target DeReverb_VST3 DeReverb_Standalone)
    set(OPENVINO_COPY_COMMANDS)
    if(APPLE)
        set(OPENVINO_DEST "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks")
    else()
        set(OPENVINO_DEST "$<TARGET_FILE_DIR:${target}>")
    endif()
    # Optional vendor runtime directories are explicitly supplied by the builder.
    # Keep GPU libraries adjacent to the module so a DAW needs no PATH changes.
    set(GPU_RUNTIME_COPY_COMMANDS)
    if(WIN32)
        set(DEREVERB_NVIDIA_RUNTIME_DIRS "" CACHE STRING "Semicolon-separated CUDA/cuDNN/TensorRT DLL directories to bundle")
        foreach(directory IN LISTS DEREVERB_NVIDIA_RUNTIME_DIRS)
            if(NOT IS_DIRECTORY "${directory}")
                message(FATAL_ERROR "NVIDIA runtime directory does not exist: ${directory}")
            endif()
            file(GLOB GPU_RUNTIME_DLLS CONFIGURE_DEPENDS "${directory}/*.dll")
            foreach(library IN LISTS GPU_RUNTIME_DLLS)
                list(APPEND GPU_RUNTIME_COPY_COMMANDS COMMAND ${CMAKE_COMMAND} -E copy_if_different "${library}" "$<TARGET_FILE_DIR:${target}>/")
            endforeach()
        endforeach()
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
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Frameworks/${ORT_BUNDLE_NAME}"
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/Licenses"
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Resources/Licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
                "$<TARGET_BUNDLE_DIR:${target}>/Contents/Resources/THIRD_PARTY_NOTICES.md"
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
            ${GPU_RUNTIME_COPY_COMMANDS}
            ${OPENVINO_COPY_COMMANDS}
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/Licenses"
                "$<TARGET_FILE_DIR:${target}>/Licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
                "$<TARGET_FILE_DIR:${target}>/THIRD_PARTY_NOTICES.md"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/LICENSE"
                "$<TARGET_FILE_DIR:${target}>/Licenses/ONNXRuntime-MIT.txt"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
                "$<TARGET_FILE_DIR:${target}>/Licenses/ONNXRuntime-ThirdPartyNotices.txt"
            VERBATIM)
    else()
        file(GLOB ORT_PROVIDER_LIBS "${ONNXRUNTIME_ROOT}/lib/libonnxruntime_providers*.so*")
        set(ORT_PROVIDER_COPY_COMMANDS)
        foreach(library IN LISTS ORT_PROVIDER_LIBS)
            list(APPEND ORT_PROVIDER_COPY_COMMANDS COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${library}" "$<TARGET_FILE_DIR:${target}>/")
        endforeach()
        set_property(TARGET ${target} PROPERTY BUILD_RPATH "$ORIGIN")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_LIBRARY}" "$<TARGET_FILE_DIR:${target}>/libonnxruntime.so.1"
            ${ORT_PROVIDER_COPY_COMMANDS}
            ${OPENVINO_COPY_COMMANDS}
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/Licenses"
                "$<TARGET_FILE_DIR:${target}>/../Resources/Licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
                "$<TARGET_FILE_DIR:${target}>/../Resources/THIRD_PARTY_NOTICES.md"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/LICENSE"
                "$<TARGET_FILE_DIR:${target}>/../Resources/Licenses/ONNXRuntime-MIT.txt"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
                "$<TARGET_FILE_DIR:${target}>/../Resources/Licenses/ONNXRuntime-ThirdPartyNotices.txt"
            VERBATIM)
    endif()
endforeach()

if(DEREVERB_BUILD_TESTS)
    if(DEREVERB_LOCAL_MODEL_SET)
        # Exercise the file-based library API with the same checked weights as the bundle.
        add_test(NAME DeReverb.SelectedModels COMMAND MCRNetInferenceTests
            "${MODEL_PATH_a_fast}" "${MODEL_PATH_b_quality}" "${MODEL_PATH_c_alternate}" "${MODEL_PATH_d_large}")
        set_tests_properties(DeReverb.SelectedModels PROPERTIES TIMEOUT 180)
    endif()
    if(DEREVERB_FASTENHANCER_PROTOTYPE)
        add_executable(DeReverbGpuBenchmark Tests/GpuBenchmark.cpp)
        target_link_libraries(DeReverbGpuBenchmark PRIVATE DeReverbDSP DeReverbFastModel)
        set(DEREVERB_CUPTI_ROOT "" CACHE PATH "Optional CUPTI package for development tracing")
        set(DEREVERB_CUDA_INCLUDE_DIR "" CACHE PATH "CUDA headers for CUPTI collector")
        set(DEREVERB_CUDA_CRT_INCLUDE_DIR "" CACHE PATH "Additional CUDA compiler headers containing crt/")
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND DEREVERB_GPU_PROFILING AND DEREVERB_CUPTI_ROOT AND DEREVERB_CUDA_INCLUDE_DIR)
            find_library(DEREVERB_CUPTI_LIBRARY NAMES cupti libcupti.so.12
                PATHS "${DEREVERB_CUPTI_ROOT}/lib" "${DEREVERB_CUPTI_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
            add_library(DeReverbCudaTrace SHARED Tests/CudaActivityTrace.cpp)
            set_target_properties(DeReverbCudaTrace PROPERTIES OUTPUT_NAME dereverb_cuda_trace)
            target_include_directories(DeReverbCudaTrace PRIVATE "${DEREVERB_CUPTI_ROOT}/include"
                "${DEREVERB_CUDA_INCLUDE_DIR}" "${DEREVERB_CUDA_CRT_INCLUDE_DIR}")
            target_link_libraries(DeReverbCudaTrace PRIVATE "${DEREVERB_CUPTI_LIBRARY}" Threads::Threads)
        endif()
    endif()
    add_executable(DeReverbGpuTests Tests/GpuTests.cpp)
    target_link_libraries(DeReverbGpuTests PRIVATE DeReverbDSP)
    if(DEREVERB_FASTENHANCER_PROTOTYPE)
        target_link_libraries(DeReverbGpuTests PRIVATE DeReverbFastModel)
    endif()
    add_test(NAME DeReverb.GpuSwitching COMMAND DeReverbGpuTests)
    if(WIN32)
        add_library(DeReverbGpuLibraryDependency SHARED Tests/WindowsGpuLibraryDependency.cpp)
        set_target_properties(DeReverbGpuLibraryDependency PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/gpu-loader-dependency")
        add_library(DeReverbGpuLibraryProbe SHARED Tests/WindowsGpuLibraryProbe.cpp)
        target_link_libraries(DeReverbGpuLibraryProbe PRIVATE DeReverbGpuLibraryDependency)
        add_library(DeReverbGpuLibraryClient SHARED Tests/WindowsGpuLibraryClient.cpp)
        target_include_directories(DeReverbGpuLibraryClient PRIVATE Source "$<TARGET_PROPERTY:mcrnet::inference,INTERFACE_INCLUDE_DIRECTORIES>")
        foreach(fixture DeReverbGpuLibraryProbe DeReverbGpuLibraryClient)
            set_target_properties(${fixture} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/gpu-loader-fixture")
        endforeach()
        add_executable(DeReverbGpuLibraryTests Tests/WindowsGpuLibraryTests.cpp)
        add_dependencies(DeReverbGpuLibraryTests DeReverbGpuLibraryClient DeReverbGpuLibraryProbe)
        add_test(NAME DeReverb.GpuLibraryDiscovery COMMAND DeReverbGpuLibraryTests "$<TARGET_FILE:DeReverbGpuLibraryClient>" "$<TARGET_FILE_DIR:DeReverbGpuLibraryDependency>")
    endif()
    add_executable(DeReverbRealFFTTests Tests/RealFFTTests.cpp Dependencies/kissfft/kiss_fft.c Dependencies/kissfft/kiss_fftr.c)
    target_include_directories(DeReverbRealFFTTests PRIVATE Source Dependencies/kissfft)
    target_link_libraries(DeReverbRealFFTTests PRIVATE mcrnet::inference)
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
    if(DEREVERB_LOCAL_MODEL_SET AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # Manual device benchmark. Requires the local validation audio panel.
        add_executable(DeReverbMultiBenchmark EXCLUDE_FROM_ALL Tests/MultiInstanceBenchmark.cpp)
        target_include_directories(DeReverbMultiBenchmark PRIVATE
            "${CMAKE_BINARY_DIR}/DeReverb_artefacts/JuceLibraryCode" "${JUCE_MODULES_DIR}")
        target_link_libraries(DeReverbMultiBenchmark PRIVATE DeReverb DeReverbDSP DeReverbModel DeReverbFastModel)
    endif()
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
    if(DEREVERB_LOCAL_MODEL_SET)
        target_compile_definitions(DeReverbVST3FactoryTests PRIVATE DEREVERB_LOCAL_MODEL_SET=1)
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
    include(cmake/Validation.cmake)
endif()

option(DEREVERB_COVERAGE "Instrument first-party plug-in code with GCC gcov" OFF)
if(DEREVERB_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "DEREVERB_COVERAGE requires GCC on Linux")
    endif()
    # Leave JUCE, external libraries and the inference kernels uninstrumented.
    set_property(SOURCE Source/PluginProcessor.cpp Source/PluginParameters.cpp Source/PluginState.cpp
        Source/PluginEditor.cpp Source/SpectrumPanel.cpp Source/RealtimeDebugLog.cpp
        Source/SpectralTail.cpp Source/SelectableBackend.cpp
        Tests/EngineTests.cpp Tests/EditorTests.cpp Tests/ProcessorTests.cpp
        APPEND PROPERTY COMPILE_OPTIONS --coverage -O0 -fprofile-update=atomic)
    target_link_libraries(DeReverbDSP PUBLIC gcov)
    if(TARGET DeReverbDebugLogTests)
        target_link_libraries(DeReverbDebugLogTests PRIVATE gcov)
    endif()
endif()
