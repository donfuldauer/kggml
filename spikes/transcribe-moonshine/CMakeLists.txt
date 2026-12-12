# Spike #401 (throwaway, never merged): build transcribe.cpp's Moonshine streaming family against :kggml-runtime's
# ggml instead of transcribe.cpp's vendored ggml/ (rule 1: one ggml per process).
#
#   cmake -S spikes/transcribe-moonshine -B build/spike-moonshine -G Ninja \
#     -DTRANSCRIBE_SOURCE_DIR=<transcribe.cpp checkout @ v0.6.0> \
#     -DCMAKE_PREFIX_PATH=<kggml-runtime install prefix (lib/cmake/ggml)>
#
# Only the families in KGGML_TRANSCRIBE_FAMILIES are compiled; the arch registry is regenerated for them and the two
# public-API uses of transcribe.cpp's ggml patches (0002 backend registration filter, 0006 device UUID) are removed from
# a patched copy of src/transcribe.cpp (cmake/kggml-transcribe-patch.cmake). The vendored ggml/ is never configured.
cmake_minimum_required(VERSION 3.22)
project(kggml_transcribe_spike LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TRANSCRIBE_SOURCE_DIR "" CACHE PATH "transcribe.cpp checkout (v0.6.0, fcdf11ce)")
set(KGGML_TRANSCRIBE_FAMILIES "moonshine_streaming" CACHE STRING "transcribe.cpp families to compile")
option(KGGML_TRANSCRIBE_BUILD_CLI "Build the spike's timing driver" ON)

if(NOT EXISTS "${TRANSCRIBE_SOURCE_DIR}/include/transcribe.h")
    message(FATAL_ERROR "TRANSCRIBE_SOURCE_DIR does not point at a transcribe.cpp checkout: ${TRANSCRIBE_SOURCE_DIR}")
endif()

# :kggml-runtime's ggml (installed by kggml-runtime/native/scripts/build-host.sh --install, or its Android build).
find_package(ggml REQUIRED CONFIG)

set(_src "${TRANSCRIBE_SOURCE_DIR}/src")

# Shared scaffolding every family needs (top level of src/ plus the shared graph helpers).
set(_core
    transcribe-asr.cpp
    transcribe-diarize.cpp
    transcribe-langid.cpp
    transcribe-vad.cpp
    transcribe-turn.cpp
    transcribe-loader.cpp
    transcribe-meta.cpp
    transcribe-kaldi-fbank.cpp
    transcribe-mel.cpp
    transcribe-model.cpp
    transcribe-tokenizer.cpp
    transcribe-prompting.cpp
    transcribe-phrase-boost.cpp
    transcribe-unicode.cpp
    transcribe-unicode-data.cpp
    transcribe-debug.cpp
    transcribe-env.cpp
    transcribe-flash-policy.cpp
    transcribe-backend.cpp
    transcribe-load-common.cpp
    transcribe-mmap.cpp
    transcribe-weights-util.cpp
    transcribe-bin-loader.cpp
    transcribe-batch-util.cpp
    conformer/conformer.cpp
)
list(TRANSFORM _core PREPEND "${_src}/")

set(_family_sources "")
foreach(_family IN LISTS KGGML_TRANSCRIBE_FAMILIES)
    file(GLOB _fam_cpp "${_src}/arch/${_family}/*.cpp")
    if(NOT _fam_cpp)
        message(FATAL_ERROR "unknown transcribe.cpp family: ${_family}")
    endif()
    list(APPEND _family_sources ${_fam_cpp})
endforeach()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-transcribe-patch.cmake")
set(_patched "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched")
kggml_transcribe_patch("${_src}" "${_patched}" "${KGGML_TRANSCRIBE_FAMILIES}")

add_library(
    kggml_transcribe
    SHARED
    ${_core}
    ${_family_sources}
    "${_patched}/transcribe.cpp"
    "${_patched}/transcribe-arch.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kggml_transcribe_stubs.cpp"
)
target_include_directories(
    kggml_transcribe
    PUBLIC "${TRANSCRIBE_SOURCE_DIR}/include"
    PRIVATE "${_src}"
)
target_compile_definitions(
    kggml_transcribe
    PRIVATE TRANSCRIBE_BUILD TRANSCRIBE_SHARED TRANSCRIBE_COMMIT="fcdf11ce"
    INTERFACE TRANSCRIBE_SHARED
)
# One ggml: link the runtime's shared ggml, never a copy.
target_link_libraries(kggml_transcribe PRIVATE ggml::ggml ggml::ggml-base)
if(ANDROID)
    target_link_libraries(kggml_transcribe PRIVATE log)
endif()

if(KGGML_TRANSCRIBE_BUILD_CLI)
    add_executable(kggml-transcribe-spike src/spike_main.cpp)
    target_link_libraries(kggml-transcribe-spike PRIVATE kggml_transcribe)
endif()
