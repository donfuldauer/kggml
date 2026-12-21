# Kggml transcribe.cpp speech-to-text engine (:kggml-transcribe native layer, #402).
#
# Builds the shared library kggml_transcribe (for Apple Kotlin/Native a prelinked static libkggml_transcribe.a, issue
# #285) from the pinned transcribe.cpp (git submodule third_party/transcribe.cpp): its model-independent scaffolding
# (loader, frontends, tokenizer, streaming commit policy), the model families listed in KGGML_TRANSCRIBE_FAMILIES and
# the Kggml C ABI wrapper (include/kggml_transcribe.h). Families not listed there are never compiled into it.
#
# Model-family add-ons (#403, docs/MODULES.md): kggml_transcribe_fastconformer (:kggml-transcribe-fastconformer) holds
# transcribe.cpp's parakeet family (src/arch/parakeet) behind its own C ABI (include/kggml_transcribe_fastconformer.h)
# and registers it with kggml_transcribe at run time (src/kggml_transcribe_addon.h). It compiles its own hidden copy of
# the scaffolding helpers it reaches (so apps without it do not ship them in kggml_transcribe) and links kggml_transcribe
# only for the core they must share: transcribe.cpp's log sink and two C functions (src/kggml_transcribe.map).
#
# ggml is NOT built here: transcribe.cpp's vendored ggml (third_party/transcribe.cpp/ggml) is never compiled. The
# library links the shared ggml of :kggml-runtime dynamically, found through the runtime's CMake package:
#
#   cmake -S kggml-transcribe/native -B build/native-transcribe -Dkggml-runtime_DIR=<repo>/build/native
#
# The few transcribe.cpp sites that need API of transcribe.cpp's patched ggml are patched in build-tree copies
# (cmake/kggml-transcribe-patch.cmake). Exports: the kggml_transcribe_* C ABI and the shared core the add-ons link
# (transcribe::log_msg, transcribe_ext_check, transcribe_status_string); transcribe.cpp's own C API (transcribe_*) is
# localized at link time.

cmake_minimum_required(VERSION 3.24)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-version.cmake") # KGGML_VERSION

project(kggml_transcribe VERSION ${KGGML_VERSION} DESCRIPTION "Kggml transcribe.cpp speech-to-text" LANGUAGES C CXX)

# Shared build settings of every Kggml native project (issue #137).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake")

# Pinned upstream (keep in sync with the submodule gitlink and NOTICE).
set(KGGML_TRANSCRIBE_UPSTREAM_COMMIT "fcdf11ce393741db1bf7a84c9d3b6d74c6684866")
set(KGGML_TRANSCRIBE_UPSTREAM_VERSION "0.6.0")
set(KGGML_TRANSCRIBE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/transcribe.cpp")

if(
    NOT EXISTS "${KGGML_TRANSCRIBE_SOURCE_DIR}/src/transcribe.cpp"
    OR NOT EXISTS "${KGGML_TRANSCRIBE_SOURCE_DIR}/include/transcribe.h"
)
    message(
        FATAL_ERROR
        "transcribe.cpp sources not found at ${KGGML_TRANSCRIBE_SOURCE_DIR}.\n"
        "Run: git submodule update --init kggml-transcribe/native/third_party/transcribe.cpp"
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------

include(CMakeDependentOption)

option(KGGML_TRANSCRIBE_BUILD_TESTS "kggml-transcribe: build the GoogleTest/CTest suite" OFF)
option(
    KGGML_TRANSCRIBE_BUILD_FASTCONFORMER
    "kggml-transcribe: build the FastConformer add-on kggml_transcribe_fastconformer (parakeet family)"
    ON
)
cmake_dependent_option(
    KGGML_TRANSCRIBE_TEST_HOOKS
    "kggml-transcribe: compile test hooks into kggml_transcribe (never ship)"
    ON
    "KGGML_TRANSCRIBE_BUILD_TESTS"
    OFF
)
# The model families compiled in (transcribe.cpp src/arch/<family>, GGUF general.architecture). moonshine_streaming is
# the engine's base family, so it stays in this library rather than an add-on module (docs/MODULES.md, #450): without a
# family the engine transcribes nothing, and it is ~115 KB of the ~670 KB stripped x86_64 library (the rest is the
# shared scaffolding every family needs). Further families ship as add-ons (kggml_transcribe_fastconformer below).
set(KGGML_TRANSCRIBE_FAMILIES
    "moonshine_streaming"
    CACHE STRING
    "kggml-transcribe: transcribe.cpp model families to compile (;-separated)"
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------------------------------------
# :kggml-runtime (shared ggml) - consumed, never built here
# ---------------------------------------------------------------------------------------------------------

find_package(Threads REQUIRED)
find_package(kggml-runtime ${KGGML_VERSION} CONFIG REQUIRED)

if(NOT TARGET kggml::runtime OR NOT TARGET kggml::ggml)
    message(FATAL_ERROR "kggml-runtime package does not provide kggml::runtime / kggml::ggml")
endif()
foreach(_t ggml ggml-base ggml-cpu transcribe)
    if(TARGET ${_t})
        message(
            FATAL_ERROR
            "A local '${_t}' target exists: kggml-transcribe must link the runtime's shared ggml only "
            "and compile transcribe.cpp into kggml_transcribe itself"
        )
    endif()
endforeach()

if(NOT DEFINED KGGML_RUNTIME_MONOLITHIC)
    set(KGGML_RUNTIME_MONOLITHIC OFF)
endif()
message(
    STATUS
    "kggml-transcribe: using kggml-runtime from ${kggml-runtime_DIR} (monolithic=${KGGML_RUNTIME_MONOLITHIC}, "
    "ggml ${KGGML_GGML_PINNED_VERSION} @ ${KGGML_GGML_PINNED_COMMIT})"
)

find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${KGGML_TRANSCRIBE_SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_TRANSCRIBE_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_transcribe_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_transcribe_head AND NOT _kggml_transcribe_head STREQUAL KGGML_TRANSCRIBE_UPSTREAM_COMMIT)
        message(
            WARNING
            "kggml-transcribe/native/third_party/transcribe.cpp is at ${_kggml_transcribe_head}, expected pinned "
            "${KGGML_TRANSCRIBE_UPSTREAM_COMMIT}. Run: git submodule update --init "
            "kggml-transcribe/native/third_party/transcribe.cpp"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_transcribe shared library = transcribe.cpp scaffolding + the listed families + Kggml C ABI
# ---------------------------------------------------------------------------------------------------------

set(_kggml_tc_src_dir "${KGGML_TRANSCRIBE_SOURCE_DIR}/src")
# transcribe.cpp's model-independent translation units (upstream src/CMakeLists.txt, minus the patched
# transcribe.cpp / transcribe-arch.cpp / transcribe-debug.cpp below, the blocks only other families use (sanm/, causal_lm/,
# granite_conformer/) and miniz, which only the whisper family's .bin loader needs). conformer/ holds the graph helpers
# (layer norm, conv1d) the moonshine families build on.
set(_kggml_tc_src)
foreach(
    _name
    asr
    diarize
    langid
    vad
    turn
    loader
    meta
    kaldi-fbank
    mel
    model
    tokenizer
    prompting
    phrase-boost
    unicode
    unicode-data
    env
    flash-policy
    backend
    load-common
    mmap
    weights-util
    bin-loader
    batch-util
)
    list(APPEND _kggml_tc_src "${_kggml_tc_src_dir}/transcribe-${_name}.cpp")
endforeach()
list(APPEND _kggml_tc_src "${_kggml_tc_src_dir}/conformer/conformer.cpp")
# The FastConformer add-on (#403) compiles its own hidden copy of these helpers (it links only the ones it reaches).
set(_kggml_tc_helper_src ${_kggml_tc_src})
foreach(_family IN LISTS KGGML_TRANSCRIBE_FAMILIES)
    file(GLOB _family_src CONFIGURE_DEPENDS "${_kggml_tc_src_dir}/arch/${_family}/*.cpp")
    if(NOT _family_src)
        message(FATAL_ERROR "kggml-transcribe: transcribe.cpp has no model family '${_family}' (src/arch/${_family})")
    endif()
    list(APPEND _kggml_tc_src ${_family_src})
endforeach()
foreach(_source ${_kggml_tc_src})
    if(NOT EXISTS "${_source}")
        message(FATAL_ERROR "transcribe.cpp source ${_source} not found: the pin changed, update the list")
    endif()
endforeach()

# Patched copies (the submodule stays pristine): see cmake/kggml-transcribe-patch.cmake.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-transcribe-patch.cmake")
set(_kggml_tc_patched_dir "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched/transcribe.cpp")
kggml_patch_transcribe("${_kggml_tc_src_dir}" "${_kggml_tc_patched_dir}" ${KGGML_TRANSCRIBE_FAMILIES})
list(APPEND _kggml_tc_src "${_kggml_tc_patched_dir}/transcribe.cpp" "${_kggml_tc_patched_dir}/transcribe-arch.cpp")
# Each library has a private copy of the dumper. Both must use the thread-safe version (#495).
list(APPEND _kggml_tc_src "${_kggml_tc_patched_dir}/transcribe-debug.cpp")
list(APPEND _kggml_tc_helper_src "${_kggml_tc_patched_dir}/transcribe-debug.cpp")
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-transcribe-patch.cmake"
            "${_kggml_tc_src_dir}/transcribe.cpp"
            "${_kggml_tc_src_dir}/transcribe-arch.cpp"
            "${_kggml_tc_src_dir}/transcribe-debug.cpp"
)

set(_kggml_own_sources src/kggml_transcribe.cpp src/errors.cpp src/addon.cpp)

# #403: the family add-ons compile their own hidden copy of transcribe.cpp's helpers and share only the core with this
# library: the log sink and status strings of the patched transcribe.cpp, which therefore keeps default visibility (its
# export list below decides what leaves the library). Everything else, Kggml's own sources included, stays hidden.
if(NOT MSVC)
    set_property(SOURCE "${_kggml_tc_patched_dir}/transcribe.cpp" APPEND PROPERTY COMPILE_OPTIONS -fvisibility=default)
endif()

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_transcribe_library_type STATIC)
else()
    set(_kggml_transcribe_library_type SHARED)
endif()
add_library(kggml_transcribe ${_kggml_transcribe_library_type} ${_kggml_own_sources} ${_kggml_tc_src})
add_library(kggml::transcribe ALIAS kggml_transcribe)

target_include_directories(
    kggml_transcribe
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${KGGML_SHARED_INCLUDE_DIR} # kggml/ffi_guard.hpp (internal, never installed)
)
# Upstream headers are third-party: SYSTEM keeps KGGML_WARNING_FLAGS / KGGML_WERROR on Kggml's own code (issue #204).
# transcribe.h is a private header here: the installed API is kggml_transcribe.h only.
target_include_directories(kggml_transcribe SYSTEM PRIVATE ${KGGML_TRANSCRIBE_SOURCE_DIR}/include ${_kggml_tc_src_dir})

# TRANSCRIBE_STATIC: transcribe.h's TRANSCRIBE_API stays empty on Windows (nothing upstream is dllexported); elsewhere
# it is default visibility, localized by the export list below.
target_compile_definitions(
    kggml_transcribe
    PRIVATE
        KGGML_TRANSCRIBE_BUILD
        TRANSCRIBE_BUILD
        TRANSCRIBE_STATIC
        TRANSCRIBE_COMMIT="${KGGML_TRANSCRIBE_UPSTREAM_COMMIT}"
        KGGML_TRANSCRIBE_VERSION_STRING="${PROJECT_VERSION}"
        KGGML_TRANSCRIBE_UPSTREAM_VERSION="${KGGML_TRANSCRIBE_UPSTREAM_VERSION}"
        KGGML_TRANSCRIBE_UPSTREAM_COMMIT="${KGGML_TRANSCRIBE_UPSTREAM_COMMIT}"
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${WIN32}>:_USE_MATH_DEFINES>
        $<$<BOOL:${WIN32}>:NOMINMAX>
        $<$<BOOL:${KGGML_TRANSCRIBE_TEST_HOOKS}>:KGGML_TRANSCRIBE_TEST_HOOKS=1>
    PUBLIC KGGML_TRANSCRIBE_SHARED
)
string(REPLACE ";" "," _kggml_tc_families_csv "${KGGML_TRANSCRIBE_FAMILIES}")
set_property(
    SOURCE src/kggml_transcribe.cpp src/addon.cpp
    APPEND
    PROPERTY COMPILE_DEFINITIONS KGGML_TRANSCRIBE_FAMILIES_STRING="${_kggml_tc_families_csv}"
)
if(APPLE)
    # Accelerate (vDSP FFT, cblas) for the log-mel frontends, as upstream. TRANSCRIBE_HAS_METAL: :kggml-runtime always
    # links ggml-metal on Apple; transcribe.cpp then asks it whether the GPU has simdgroup matrix multiply (Apple7+)
    # and warns on an explicit Metal request on an older GPU, whose results ggml's fallback kernels get wrong.
    target_compile_definitions(kggml_transcribe PRIVATE TRANSCRIBE_HAS_BLAS=1 TRANSCRIBE_HAS_METAL=1)
    target_link_libraries(kggml_transcribe PRIVATE "-framework Accelerate")
endif()

set_target_properties(
    kggml_transcribe
    PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        EXPORT_NAME transcribe
)
if(NOT ANDROID)
    set_target_properties(kggml_transcribe PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

# Export the kggml_transcribe_* C ABI and, for the add-ons (#403), the core they share (see src/kggml_transcribe.map):
# transcribe::log_msg and the two C functions. Windows has no per-symbol visibility in the sources: the DLL exports
# every symbol it defines (an add-on's own copies of the helpers win over the import library's).
set(_kggml_transcribe_macho_exports
    "_kggml_transcribe_*"
    "__ZN10transcribe7log_msgE*"
    "_transcribe_ext_check"
    "_transcribe_status_string"
)
if(APPLE)
    if(NOT KGGML_RUNTIME_MONOLITHIC)
        foreach(_pattern ${_kggml_transcribe_macho_exports})
            target_link_options(kggml_transcribe PRIVATE "LINKER:-exported_symbol,${_pattern}")
        endforeach()
    endif()
elseif(WIN32)
    set_target_properties(kggml_transcribe PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
    set(_kggml_transcribe_map "${CMAKE_CURRENT_SOURCE_DIR}/src/kggml_transcribe.map")
    target_link_options(kggml_transcribe PRIVATE "LINKER:--version-script=${_kggml_transcribe_map}")
    set_property(TARGET kggml_transcribe APPEND PROPERTY LINK_DEPENDS "${_kggml_transcribe_map}")
endif()

if(MSVC)
    # As upstream: /EHs so exceptions thrown through ggml's extern "C" frames unwind to transcribe.cpp's handlers.
    target_compile_options(kggml_transcribe PRIVATE /EHs /EHc- /utf-8 /bigobj)
endif()
set_source_files_properties(${_kggml_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")

target_link_libraries(kggml_transcribe PUBLIC kggml::runtime kggml::ggml PRIVATE Threads::Threads)

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    # Only the C ABI and the scaffolding the add-ons link stay global in the prelinked archive.
    kggml_apple_static_prelink(kggml_transcribe kggml_transcribe EXPORTED_SYMBOLS ${_kggml_transcribe_macho_exports})
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_transcribe_fastconformer: the FastConformer add-on (#403) = transcribe.cpp's parakeet family + its C ABI
# (include/kggml_transcribe_fastconformer.h), plus a hidden copy of the scaffolding helpers (section garbage collection
# keeps the ones it reaches). It contains no ggml and not the shared core: both resolve against kggml_transcribe and the
# runtime's ggml (on Apple, the prelinked archive leaves them unresolved for the Kotlin/Native final link, which resolves
# them against the :kggml-transcribe and :kggml-runtime klibs). Exports only kggml_transcribe_fastconformer_*.
# ---------------------------------------------------------------------------------------------------------

if(KGGML_TRANSCRIBE_BUILD_FASTCONFORMER)
    # The parakeet family plus the sortformer sources it calls for multitalker bundles (an embedded Sortformer
    # diarizer): their own registry entry is never registered, so sortformer is not a family the add-on offers.
    file(GLOB _kggml_fc_family_src CONFIGURE_DEPENDS "${_kggml_tc_src_dir}/arch/parakeet/*.cpp")
    file(GLOB _kggml_fc_diarizer_src CONFIGURE_DEPENDS "${_kggml_tc_src_dir}/arch/sortformer/*.cpp")
    if(NOT _kggml_fc_family_src OR NOT _kggml_fc_diarizer_src)
        message(FATAL_ERROR "kggml-transcribe: transcribe.cpp has no parakeet / sortformer family (src/arch)")
    endif()
    list(APPEND _kggml_fc_family_src ${_kggml_fc_diarizer_src})
    foreach(_family parakeet sortformer)
        if(_family IN_LIST KGGML_TRANSCRIBE_FAMILIES)
            message(
                FATAL_ERROR
                "kggml-transcribe: ${_family} is part of the FastConformer add-on; drop it from KGGML_TRANSCRIBE_FAMILIES"
            )
        endif()
    endforeach()
    set(_kggml_fc_own_sources src/fastconformer/fastconformer.cpp)
    add_library(
        kggml_transcribe_fastconformer
        ${_kggml_transcribe_library_type}
        ${_kggml_fc_own_sources}
        ${_kggml_fc_family_src}
        ${_kggml_tc_helper_src}
    )
    add_library(kggml::transcribe_fastconformer ALIAS kggml_transcribe_fastconformer)
    target_include_directories(
        kggml_transcribe_fastconformer
        PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_include_directories(
        kggml_transcribe_fastconformer
        SYSTEM
        PRIVATE ${KGGML_TRANSCRIBE_SOURCE_DIR}/include ${_kggml_tc_src_dir}
    )
    target_compile_definitions(
        kggml_transcribe_fastconformer
        PRIVATE
            KGGML_TRANSCRIBE_FASTCONFORMER_BUILD
            KGGML_TRANSCRIBE_FASTCONFORMER_VERSION_STRING="${PROJECT_VERSION}"
            TRANSCRIBE_BUILD
            TRANSCRIBE_STATIC
            TRANSCRIBE_COMMIT="${KGGML_TRANSCRIBE_UPSTREAM_COMMIT}"
            $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
            $<$<BOOL:${WIN32}>:_USE_MATH_DEFINES>
            $<$<BOOL:${WIN32}>:NOMINMAX>
        PUBLIC KGGML_TRANSCRIBE_FASTCONFORMER_SHARED
    )
    if(APPLE)
        target_compile_definitions(kggml_transcribe_fastconformer PRIVATE TRANSCRIBE_HAS_BLAS=1 TRANSCRIBE_HAS_METAL=1)
        target_link_libraries(kggml_transcribe_fastconformer PRIVATE "-framework Accelerate")
    endif()
    set_target_properties(
        kggml_transcribe_fastconformer
        PROPERTIES
            C_VISIBILITY_PRESET hidden
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            EXPORT_NAME transcribe_fastconformer
    )
    # Only the helpers the family reaches are linked: section garbage collection (the Android NDK's default).
    if(APPLE)
        target_link_options(kggml_transcribe_fastconformer PRIVATE "LINKER:-dead_strip")
    elseif(NOT MSVC)
        target_compile_options(kggml_transcribe_fastconformer PRIVATE -ffunction-sections -fdata-sections)
        target_link_options(kggml_transcribe_fastconformer PRIVATE "LINKER:--gc-sections")
    else()
        target_link_options(kggml_transcribe_fastconformer PRIVATE /OPT:REF /OPT:ICF)
    endif()
    if(NOT ANDROID)
        set_target_properties(
            kggml_transcribe_fastconformer
            PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
        )
    endif()
    if(APPLE)
        if(NOT KGGML_RUNTIME_MONOLITHIC)
            target_link_options(
                kggml_transcribe_fastconformer
                PRIVATE "LINKER:-exported_symbol,_kggml_transcribe_fastconformer_*"
            )
        endif()
    elseif(NOT WIN32)
        set(_kggml_fc_map "${CMAKE_CURRENT_SOURCE_DIR}/src/fastconformer/kggml_transcribe_fastconformer.map")
        target_link_options(kggml_transcribe_fastconformer PRIVATE "LINKER:--version-script=${_kggml_fc_map}")
        set_property(TARGET kggml_transcribe_fastconformer APPEND PROPERTY LINK_DEPENDS "${_kggml_fc_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_transcribe_fastconformer PRIVATE /EHs /EHc- /utf-8 /bigobj)
    endif()
    set_source_files_properties(${_kggml_fc_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")
    target_link_libraries(
        kggml_transcribe_fastconformer
        PUBLIC kggml_transcribe kggml::runtime kggml::ggml
        PRIVATE Threads::Threads
    )
    if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
        kggml_apple_static_prelink(kggml_transcribe_fastconformer kggml_transcribe_fastconformer
            EXPORTED_SYMBOLS "_kggml_transcribe_fastconformer_*"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# Install + exported CMake package (kggml-transcribe-config.cmake -> kggml::transcribe)
# ---------------------------------------------------------------------------------------------------------

include(CMakePackageConfigHelpers)
set(KGGML_TRANSCRIBE_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/kggml-transcribe")

set(_kggml_transcribe_install_targets kggml_transcribe)
if(KGGML_TRANSCRIBE_BUILD_FASTCONFORMER)
    list(APPEND _kggml_transcribe_install_targets kggml_transcribe_fastconformer)
endif()
install(
    TARGETS ${_kggml_transcribe_install_targets}
    EXPORT kggmlTranscribeTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    FILES include/kggml_transcribe.h include/kggml_transcribe_fastconformer.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    EXPORT kggmlTranscribeTargets
    NAMESPACE kggml::
    FILE kggml-transcribe-targets.cmake
    DESTINATION ${KGGML_TRANSCRIBE_CMAKE_DIR}
)
configure_package_config_file(
    cmake/kggml-transcribe-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-transcribe-config.cmake"
    INSTALL_DESTINATION ${KGGML_TRANSCRIBE_CMAKE_DIR}
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-transcribe-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-transcribe-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-transcribe-config-version.cmake"
    DESTINATION ${KGGML_TRANSCRIBE_CMAKE_DIR}
)
export(
    EXPORT kggmlTranscribeTargets
    NAMESPACE kggml::
    FILE "${CMAKE_CURRENT_BINARY_DIR}/kggml-transcribe-targets.cmake"
)

# ---------------------------------------------------------------------------------------------------------
# kggml_transcribe_jni: JNI bridge for the Kotlin TranscribeEngine on Android + JVM Desktop (not used in the Apple
# static slices, which call the C ABI directly through cinterop). Links kggml_transcribe and the runtime (its PCM
# converter, kggml_pcm.h) dynamically.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_TRANSCRIBE_JNI_INCLUDE_DIRS "")
if(ANDROID)
    set(_kggml_transcribe_jni_default ON) # jni.h ships in the NDK sysroot
elseif((APPLE AND KGGML_RUNTIME_MONOLITHIC) OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_transcribe_jni_default OFF)
else()
    find_package(JNI QUIET)
    if(JAVA_INCLUDE_PATH AND JAVA_INCLUDE_PATH2)
        set(_kggml_transcribe_jni_default ON)
        set(KGGML_TRANSCRIBE_JNI_INCLUDE_DIRS "${JAVA_INCLUDE_PATH}" "${JAVA_INCLUDE_PATH2}")
    else()
        set(_kggml_transcribe_jni_default OFF)
    endif()
endif()
option(
    KGGML_TRANSCRIBE_BUILD_JNI
    "kggml-transcribe: build the kggml_transcribe_jni JNI bridge (Android / JVM Desktop)"
    ${_kggml_transcribe_jni_default}
)

if(KGGML_TRANSCRIBE_BUILD_JNI)
    if(NOT ANDROID AND NOT KGGML_TRANSCRIBE_JNI_INCLUDE_DIRS)
        message(FATAL_ERROR "KGGML_TRANSCRIBE_BUILD_JNI=ON but JNI headers were not found (set JAVA_HOME)")
    endif()
    add_library(kggml_transcribe_jni SHARED jni/kggml_transcribe_jni.cpp)
    target_include_directories(
        kggml_transcribe_jni
        PRIVATE ${KGGML_TRANSCRIBE_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_transcribe_jni PRIVATE kggml_transcribe kggml::runtime)
    target_compile_definitions(
        kggml_transcribe_jni
        PRIVATE $<$<BOOL:${KGGML_TRANSCRIBE_TEST_HOOKS}>:KGGML_TRANSCRIBE_TEST_HOOKS=1>
    )
    set_target_properties(
        kggml_transcribe_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        set(_kggml_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_transcribe_jni.map")
        target_link_options(kggml_transcribe_jni PRIVATE "LINKER:--version-script=${_kggml_jni_map}")
        set_property(TARGET kggml_transcribe_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_transcribe_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_transcribe_jni)
    install(
        TARGETS kggml_transcribe_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )

    # #403: the FastConformer add-on's JNI bridge (FastConformer.install() on Android / JVM desktop).
    if(KGGML_TRANSCRIBE_BUILD_FASTCONFORMER)
        add_library(kggml_transcribe_fastconformer_jni SHARED jni/kggml_transcribe_fastconformer_jni.cpp)
        target_include_directories(
            kggml_transcribe_fastconformer_jni
            PRIVATE ${KGGML_TRANSCRIBE_JNI_INCLUDE_DIRS} ${KGGML_SHARED_INCLUDE_DIR}
        )
        target_link_libraries(
            kggml_transcribe_fastconformer_jni
            PRIVATE kggml_transcribe_fastconformer kggml_transcribe
        )
        set_target_properties(
            kggml_transcribe_fastconformer_jni
            PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
        )
        if(NOT APPLE AND NOT WIN32)
            target_link_options(kggml_transcribe_fastconformer_jni PRIVATE "LINKER:--version-script=${_kggml_jni_map}")
            set_property(TARGET kggml_transcribe_fastconformer_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_jni_map}")
        endif()
        if(MSVC)
            target_compile_options(kggml_transcribe_fastconformer_jni PRIVATE /EHsc)
        else()
            # Its two entry points have no stack buffer, so -fstack-protector-strong would protect nothing and the
            # library would not import __stack_chk_fail, which the hardening audit requires of every shipped library.
            target_compile_options(kggml_transcribe_fastconformer_jni PRIVATE -fstack-protector-all)
        endif()
        kggml_target_warnings(kggml_transcribe_fastconformer_jni)
        install(
            TARGETS kggml_transcribe_fastconformer_jni
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------

if(KGGML_TRANSCRIBE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(
    STATUS
    "kggml-transcribe: ${PROJECT_VERSION}, transcribe.cpp ${KGGML_TRANSCRIBE_UPSTREAM_VERSION} @ "
    "${KGGML_TRANSCRIBE_UPSTREAM_COMMIT}, families: ${KGGML_TRANSCRIBE_FAMILIES}"
)
message(
    STATUS
    "kggml-transcribe: jni=${KGGML_TRANSCRIBE_BUILD_JNI} tests=${KGGML_TRANSCRIBE_BUILD_TESTS} hooks=${KGGML_TRANSCRIBE_TEST_HOOKS} "
    "fastconformer=${KGGML_TRANSCRIBE_BUILD_FASTCONFORMER}"
)
