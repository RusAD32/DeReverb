# Avoid making the C++ compiler parse 60 million integer literals per build.
# Keep the same data/size interface as JUCE on native toolchains without incbin.
function(dereverb_embed_models)
    if(NOT ((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR MINGW OR (WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")) AND
            CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        juce_add_binary_data(DeReverbFastModel NAMESPACE DeReverbFastModel
            HEADER_NAME DeReverbFastModel.h SOURCES ${ARGN})
        return()
    endif()
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/EmbeddedModels")
    set(header "#pragma once\nnamespace DeReverbFastModel {\n")
    set(source "#include \"DeReverbFastModel.h\"\n")
    if(WIN32)
        set(section ".section .rdata,\"dr\"")
    else()
        set(section ".section .rodata")
    endif()
    foreach(path IN LISTS ARGN)
        get_filename_component(name "${path}" NAME)
        string(MAKE_C_IDENTIFIER "${name}" id)
        file(SIZE "${path}" bytes)
        string(APPEND header
            "extern \"C\" const char dereverb_${id}[];\n"
            "inline constexpr const char* ${id} = dereverb_${id};\n"
            "inline constexpr int ${id}Size = ${bytes};\n")
        string(APPEND source "__asm__(R\"(\n${section}\n.balign 64\n.global dereverb_${id}\n")
        if(NOT WIN32)
            string(APPEND source ".hidden dereverb_${id}\n")
        endif()
        string(APPEND source "dereverb_${id}:\n.incbin \"${path}\"\n.text\n)\");\n")
    endforeach()
    file(CONFIGURE OUTPUT "${dir}/DeReverbFastModel.h" CONTENT "${header}}\n" @ONLY)
    file(CONFIGURE OUTPUT "${dir}/DeReverbFastModel.cpp" CONTENT "${source}" @ONLY)
    set_source_files_properties("${dir}/DeReverbFastModel.cpp" PROPERTIES OBJECT_DEPENDS "${ARGN}")
    add_library(DeReverbFastModel STATIC "${dir}/DeReverbFastModel.cpp")
    set_target_properties(DeReverbFastModel PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(DeReverbFastModel PUBLIC "${dir}")
endfunction()
