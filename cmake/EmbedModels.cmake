# Avoid making the C++ compiler parse 60 million integer literals per build.
# Keep the same data/size interface as JUCE on native toolchains without incbin.
function(dereverb_embed_models)
    if(NOT ((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE OR MINGW OR (WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")) AND
            CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
        juce_add_binary_data(DeReverbFastModel NAMESPACE DeReverbFastModel
            HEADER_NAME DeReverbFastModel.h SOURCES ${ARGN})
        return()
    endif()
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/EmbeddedModels")
    set(header "#pragma once\nnamespace DeReverbFastModel {\n")
    set(source "#include \"DeReverbFastModel.h\"\n")
    if(APPLE)
        # Keep the large weights out of the C++ parser on memory-limited
        # macOS runners. Mach-O uses a leading underscore for C symbols.
        set(section ".section __TEXT,__const")
    elseif(WIN32)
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
        set(symbol "dereverb_${id}")
        if(APPLE)
            set(symbol "_${symbol}")
        endif()
        string(APPEND source "__asm__(R\"(\n${section}\n.balign 64\n.global ${symbol}\n")
        if(APPLE)
            string(APPEND source ".private_extern ${symbol}\n")
        elseif(NOT WIN32)
            string(APPEND source ".hidden ${symbol}\n")
        endif()
        string(APPEND source "${symbol}:\n.incbin \"${path}\"\n.text\n)\");\n")
    endforeach()
    file(CONFIGURE OUTPUT "${dir}/DeReverbFastModel.h" CONTENT "${header}}\n" @ONLY)
    file(CONFIGURE OUTPUT "${dir}/DeReverbFastModel.cpp" CONTENT "${source}" @ONLY)
    set_source_files_properties("${dir}/DeReverbFastModel.cpp" PROPERTIES OBJECT_DEPENDS "${ARGN}")
    add_library(DeReverbFastModel STATIC "${dir}/DeReverbFastModel.cpp")
    set_target_properties(DeReverbFastModel PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(DeReverbFastModel PUBLIC "${dir}")
endfunction()
