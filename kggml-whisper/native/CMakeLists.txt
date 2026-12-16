# Kggml whisper.cpp engine (:kggml-whisper native layer).
#
# Builds ONE shared library, kggml_whisper (for Apple Kotlin/Native a prelinked static libkggml_whisper.a, issue #285), from the pinned whisper.cpp
# sources (git submodule third_party/whisper.cpp) plus the Kggml C ABI wrapper (include/kggml_whisper.h):
# PCM resampler / downmixer, backend toggle (use_gpu), CoreML gate, abort plumbing and FFI error mapping.
#
# ggml is NOT built here. The library links the shared ggml of :kggml-runtime dynamically, found through the
# runtime's CMake package (build tree or install prefix):
#
#   cmake -S kggml-whisper/native -B build/native-whisper -Dkggml-runtime_DIR=<repo>/build/native
#
# whisper.cpp's vendored ggml/ copy and its own CMakeLists.txt are never used, so the binary cannot contain
# a second set of ggml symbols (audited by scripts/ci/audit-whisper-linkage.sh).

cmake_minimum_required(VERSION 3.24)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-version.cmake") # KGGML_VERSION

project(kggml_whisper VERSION ${KGGML_VERSION} DESCRIPTION "Kggml whisper.cpp engine" LANGUAGES C CXX)

# MSVC STL mutex guard (issue #65), Android 16 KB pages + unversioned sonames, C++17, PIC, default build type,
# GNUInstallDirs, install RPATH and output directories: shared with every Kggml native project (issue #137).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake") # shared build settings

# Exact upstream whisper.cpp pin (v1.9.6-184-g19788774). Keep in sync with the submodule gitlink and NOTICE.
set(KGGML_WHISPER_UPSTREAM_COMMIT "197887742188b0ca0368e350b6815e57a80e1375")
set(KGGML_WHISPER_UPSTREAM_VERSION "1.9.6")
set(KGGML_WHISPER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper.cpp")

if(NOT EXISTS "${KGGML_WHISPER_SOURCE_DIR}/src/whisper.cpp")
    message(
        FATAL_ERROR
        "whisper.cpp sources not found at ${KGGML_WHISPER_SOURCE_DIR}.\n"
        "Run: git submodule update --init --recursive"
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------

include(CMakeDependentOption)

# Core ML by default on iOS; the macOS static slice (macos-static preset, issue #93) turns it on too, the JVM desktop
# macOS host build stays without it.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_whisper_coreml_default ON)
else()
    set(_kggml_whisper_coreml_default OFF)
endif()

option(KGGML_WHISPER_BUILD_TESTS "kggml-whisper: build the GoogleTest/CTest suite" OFF)
cmake_dependent_option(
    KGGML_WHISPER_TEST_HOOKS
    "kggml-whisper: compile test hooks into kggml_whisper (never ship)"
    ON
    "KGGML_WHISPER_BUILD_TESTS"
    OFF
)
option(
    KGGML_WHISPER_COREML
    "kggml-whisper: compile the CoreML encoder (WHISPER_COREML, Apple only, runtime-gated per context)"
    ${_kggml_whisper_coreml_default}
)

if(KGGML_WHISPER_COREML AND NOT APPLE)
    message(WARNING "KGGML_WHISPER_COREML is only supported on Apple platforms; disabling")
    set(KGGML_WHISPER_COREML OFF CACHE BOOL "" FORCE)
endif()
if(KGGML_WHISPER_COREML)
    enable_language(OBJC)
    enable_language(OBJCXX)
endif()

# ---------------------------------------------------------------------------------------------------------
# Build settings specific to this engine (the shared ones come from kggml-common.cmake above)
# ---------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------
# :kggml-runtime (shared ggml) - consumed, never built here
# ---------------------------------------------------------------------------------------------------------

find_package(Threads REQUIRED)
find_package(kggml-runtime ${KGGML_VERSION} CONFIG REQUIRED)

if(NOT TARGET kggml::runtime OR NOT TARGET kggml::ggml)
    message(FATAL_ERROR "kggml-runtime package does not provide kggml::runtime / kggml::ggml")
endif()
foreach(_t ggml ggml-base ggml-cpu)
    if(TARGET ${_t})
        message(FATAL_ERROR "A local '${_t}' target exists: kggml-whisper must link the runtime's shared ggml only")
    endif()
endforeach()

# Monolithic runtime (Apple static libkggml_runtime.a): kggml::ggml is an alias of kggml::runtime.
if(NOT DEFINED KGGML_RUNTIME_MONOLITHIC)
    set(KGGML_RUNTIME_MONOLITHIC OFF)
endif()
message(
    STATUS
    "kggml-whisper: using kggml-runtime from ${kggml-runtime_DIR} (monolithic=${KGGML_RUNTIME_MONOLITHIC}, "
    "ggml ${KGGML_GGML_PINNED_VERSION} @ ${KGGML_GGML_PINNED_COMMIT})"
)

# Warn when the checked-out submodule does not match the pin recorded above / in NOTICE.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${KGGML_WHISPER_SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_WHISPER_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_whisper_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_whisper_head AND NOT _kggml_whisper_head STREQUAL KGGML_WHISPER_UPSTREAM_COMMIT)
        message(
            WARNING
            "third_party/whisper.cpp is at ${_kggml_whisper_head}, expected pinned ${KGGML_WHISPER_UPSTREAM_COMMIT}. "
            "Run: git submodule update --init --recursive"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_whisper shared library = whisper.cpp + Kggml C ABI
# ---------------------------------------------------------------------------------------------------------

# #274: compile a patched copy of src/whisper.cpp whose model loader fails the load when a weight buffer cannot be
# allocated, instead of aborting the process on the unallocated tensors; see cmake/kggml-whisper-patch.cmake. The
# submodule stays pristine.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-whisper-patch.cmake")
set(_kggml_whisper_patched_dir "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched/whisper.cpp")
kggml_patch_whisper("${KGGML_WHISPER_SOURCE_DIR}/src" "${_kggml_whisper_patched_dir}")
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-whisper-patch.cmake"
            "${KGGML_WHISPER_SOURCE_DIR}/src/whisper.cpp"
)

set(KGGML_WHISPER_SOURCES
    src/kggml_whisper.cpp
    src/pcm.cpp
    src/resampler.cpp
    src/errors.cpp
    src/coreml_gate.cpp
    src/weight_alloc.cpp
    src/vad_splice.cpp
    "${_kggml_whisper_patched_dir}/whisper.cpp"
    "${KGGML_WHISPER_SOURCE_DIR}/src/aneforge/whisper-aneforge.cpp"
)

if(KGGML_WHISPER_COREML)
    set(_kggml_coreml_dir "${KGGML_WHISPER_SOURCE_DIR}/src/coreml")
    list(
        APPEND KGGML_WHISPER_SOURCES
        "${_kggml_coreml_dir}/whisper-compat.m"
        "${_kggml_coreml_dir}/whisper-encoder.mm"
        "${_kggml_coreml_dir}/whisper-encoder-impl.m"
    )
    set_source_files_properties(
        "${_kggml_coreml_dir}/whisper-compat.m"
        "${_kggml_coreml_dir}/whisper-encoder.mm"
        "${_kggml_coreml_dir}/whisper-encoder-impl.m"
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    # The upstream loader is renamed; src/coreml_gate.cpp provides whisper_coreml_init() as a runtime gate.
    set_source_files_properties(
        "${_kggml_coreml_dir}/whisper-encoder.mm"
        PROPERTIES COMPILE_DEFINITIONS "whisper_coreml_init=kggml_upstream_whisper_coreml_init"
    )
endif()

# Apple static distribution (issue #285): next to the runtime's Apple static layout (KGGML_RUNTIME_MONOLITHIC on
# Apple) the engine is a static library, prelinked into ONE object (libkggml_whisper.a) with ggml left unresolved: the
# Kotlin/Native final link resolves it against the runtime's libkggml_runtime.a, the single ggml of the app.
if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_whisper_library_type STATIC)
else()
    set(_kggml_whisper_library_type SHARED)
endif()
add_library(kggml_whisper ${_kggml_whisper_library_type} ${KGGML_WHISPER_SOURCES})
add_library(kggml::whisper ALIAS kggml_whisper)

target_include_directories(
    kggml_whisper
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
) # kggml/ffi_guard.hpp (internal, never installed)
# Upstream headers are third-party: SYSTEM keeps KGGML_WARNING_FLAGS / KGGML_WERROR on Kggml's own code (issue #204).
target_include_directories(
    kggml_whisper
    SYSTEM
    PUBLIC $<BUILD_INTERFACE:${KGGML_WHISPER_SOURCE_DIR}/include>
    PRIVATE ${KGGML_WHISPER_SOURCE_DIR}/src
)

target_compile_definitions(
    kggml_whisper
    PRIVATE
        KGGML_WHISPER_BUILD
        WHISPER_BUILD
        KGGML_WHISPER_VERSION_STRING="${PROJECT_VERSION}"
        KGGML_WHISPER_UPSTREAM_VERSION="${KGGML_WHISPER_UPSTREAM_VERSION}"
        KGGML_WHISPER_UPSTREAM_COMMIT="${KGGML_WHISPER_UPSTREAM_COMMIT}"
        WHISPER_VERSION="${KGGML_WHISPER_UPSTREAM_VERSION}"
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${KGGML_WHISPER_COREML}>:WHISPER_USE_COREML>
        $<$<BOOL:${KGGML_WHISPER_COREML}>:WHISPER_COREML_ALLOW_FALLBACK>
        $<$<BOOL:${KGGML_WHISPER_COREML}>:KGGML_WHISPER_COREML=1>
        $<$<BOOL:${KGGML_WHISPER_TEST_HOOKS}>:KGGML_WHISPER_TEST_HOOKS=1>
    PUBLIC KGGML_WHISPER_SHARED WHISPER_SHARED
)

# Exported: the kggml_whisper_* C ABI and whisper.cpp's own WHISPER_API. Everything else stays hidden.
set_target_properties(
    kggml_whisper
    PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        OBJC_VISIBILITY_PRESET hidden
        OBJCXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        EXPORT_NAME whisper
)

if(NOT ANDROID)
    set_target_properties(kggml_whisper PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

# Warnings for Kggml's own sources only; upstream whisper.cpp is compiled with its defaults.
set(_kggml_own_sources
    src/kggml_whisper.cpp
    src/pcm.cpp
    src/resampler.cpp
    src/errors.cpp
    src/coreml_gate.cpp
    src/weight_alloc.cpp
    src/vad_splice.cpp
)
if(MSVC)
    target_compile_options(kggml_whisper PRIVATE /EHsc /utf-8)
endif()
set_source_files_properties(${_kggml_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")

# Dynamic linkage only: NEEDED / LC_LOAD_DYLIB on libggml(+base, cpu, ...) and libkggml_runtime. In the Apple static
# layout (iOS, macOS Kotlin/Native) this only carries the usage requirements: ggml stays unresolved in the prelinked archive.
target_link_libraries(kggml_whisper PUBLIC kggml::runtime PRIVATE kggml::ggml Threads::Threads)

if(KGGML_WHISPER_COREML)
    find_library(KGGML_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(KGGML_COREML_FRAMEWORK CoreML REQUIRED)
    target_link_libraries(kggml_whisper PRIVATE ${KGGML_FOUNDATION_FRAMEWORK} ${KGGML_COREML_FRAMEWORK})
    set_target_properties(kggml_whisper PROPERTIES XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC YES)
endif()

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    kggml_apple_static_prelink(kggml_whisper kggml_whisper) # -> ${CMAKE_BINARY_DIR}/apple-static/libkggml_whisper.a
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_whisper_jni: JNI bridge for the Kotlin WhisperEngine on Android + JVM Desktop (not used in the Apple static
# slices for iOS and macOS Kotlin/Native, which call the C ABI directly through cinterop). Links kggml_whisper dynamically.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_WHISPER_JNI_INCLUDE_DIRS "")
if(ANDROID)
    set(_kggml_whisper_jni_default ON) # jni.h ships in the NDK sysroot
elseif((APPLE AND KGGML_RUNTIME_MONOLITHIC) OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_whisper_jni_default OFF)
else()
    # Only the headers are needed (the JVM provides the symbols at load time).
    find_package(JNI QUIET)
    if(JAVA_INCLUDE_PATH AND JAVA_INCLUDE_PATH2)
        set(_kggml_whisper_jni_default ON)
        set(KGGML_WHISPER_JNI_INCLUDE_DIRS "${JAVA_INCLUDE_PATH}" "${JAVA_INCLUDE_PATH2}")
    else()
        set(_kggml_whisper_jni_default OFF)
    endif()
endif()
option(
    KGGML_WHISPER_BUILD_JNI
    "kggml-whisper: build the kggml_whisper_jni JNI bridge (Android / JVM Desktop)"
    ${_kggml_whisper_jni_default}
)

if(KGGML_WHISPER_BUILD_JNI)
    if(NOT ANDROID AND NOT KGGML_WHISPER_JNI_INCLUDE_DIRS)
        message(FATAL_ERROR "KGGML_WHISPER_BUILD_JNI=ON but JNI headers were not found (set JAVA_HOME)")
    endif()
    add_library(kggml_whisper_jni SHARED jni/kggml_whisper_jni.cpp)
    target_include_directories(
        kggml_whisper_jni
        PRIVATE ${KGGML_WHISPER_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_whisper_jni PRIVATE kggml_whisper kggml::runtime)
    target_compile_definitions(
        kggml_whisper_jni
        PRIVATE $<$<BOOL:${KGGML_WHISPER_TEST_HOOKS}>:KGGML_WHISPER_TEST_HOOKS=1>
    )
    # Exports only the Java_* entry points. Unversioned (loaded by file name from Java), like on Android.
    set_target_properties(
        kggml_whisper_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        # ELF: hidden visibility does not cover std:: template instantiations (e.g. std::vector<int>), so an explicit
        # version script keeps every non-JNI symbol local.
        set(_kggml_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_whisper_jni.map")
        target_link_options(kggml_whisper_jni PRIVATE "LINKER:--version-script=${_kggml_jni_map}")
        set_property(TARGET kggml_whisper_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_whisper_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_whisper_jni)
    # Installed next to kggml_whisper but not part of the exported CMake package (private to the Kotlin bindings).
    install(
        TARGETS kggml_whisper_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Install + exported CMake package (kggml-whisper-config.cmake -> kggml::whisper)
# ---------------------------------------------------------------------------------------------------------

include(CMakePackageConfigHelpers)
set(KGGML_WHISPER_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/kggml-whisper")

install(
    TARGETS kggml_whisper
    EXPORT kggmlWhisperTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    FILES include/kggml_whisper.h "${KGGML_WHISPER_SOURCE_DIR}/include/whisper.h"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    EXPORT kggmlWhisperTargets
    NAMESPACE kggml::
    FILE kggml-whisper-targets.cmake
    DESTINATION ${KGGML_WHISPER_CMAKE_DIR}
)
configure_package_config_file(
    cmake/kggml-whisper-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-whisper-config.cmake"
    INSTALL_DESTINATION ${KGGML_WHISPER_CMAKE_DIR}
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-whisper-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-whisper-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-whisper-config-version.cmake"
    DESTINATION ${KGGML_WHISPER_CMAKE_DIR}
)
export(EXPORT kggmlWhisperTargets NAMESPACE kggml:: FILE "${CMAKE_CURRENT_BINARY_DIR}/kggml-whisper-targets.cmake")

# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------

if(KGGML_WHISPER_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(
    STATUS
    "kggml-whisper: ${PROJECT_VERSION}, whisper.cpp ${KGGML_WHISPER_UPSTREAM_VERSION} @ ${KGGML_WHISPER_UPSTREAM_COMMIT}"
)
message(
    STATUS
    "kggml-whisper: coreml=${KGGML_WHISPER_COREML} jni=${KGGML_WHISPER_BUILD_JNI} tests=${KGGML_WHISPER_BUILD_TESTS} hooks=${KGGML_WHISPER_TEST_HOOKS}"
)
