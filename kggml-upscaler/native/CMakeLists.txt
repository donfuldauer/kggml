# Kggml ESRGAN image upscaler (:kggml-upscaler native layer, #292).
#
# Builds ONE shared library, kggml_upscaler (for Apple Kotlin/Native a prelinked static libkggml_upscaler.a, issue
# #285), from the ESRGAN subset of the pinned stable-diffusion.cpp (the git submodule of :kggml-diffusion,
# kggml-diffusion/native/third_party/stable-diffusion.cpp: src/upscaler.cpp, src/esrgan.hpp and the model loading /
# tensor / backend support code they need) plus the Kggml C ABI wrapper (include/kggml_upscaler.h). The diffusion
# models, samplers and tokenizer vocabularies are never compiled, so an app that only upscales does not ship them.
#
# ggml is NOT built here. The library links the shared ggml of :kggml-runtime dynamically, found through the
# runtime's CMake package (build tree or install prefix):
#
#   cmake -S kggml-upscaler/native -B build/native-upscaler -Dkggml-runtime_DIR=<repo>/build/native
#
# Exports: only the kggml_upscaler_* C ABI. stable-diffusion.cpp's own API (SD_API: new_upscaler_ctx, sd_*, ...) has
# default visibility upstream; it is localized at link time (ELF version script, Apple -exported_symbol, and on Windows
# SD_API is empty without SD_BUILD_SHARED_LIB), so libkggml_upscaler and libkggml_diffusion, built from the same
# upstream sources, can share one process (and, on Apple, one final link) without a clash or symbol interposition.
#
# ggml ABI: stable-diffusion.cpp requires GGML_MAX_NAME >= 128, a PUBLIC compile definition of kggml::runtime.

cmake_minimum_required(VERSION 3.24)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-version.cmake") # KGGML_VERSION

project(kggml_upscaler VERSION ${KGGML_VERSION} DESCRIPTION "Kggml ESRGAN image upscaler" LANGUAGES C CXX)

# Shared build settings of every Kggml native project (issue #137).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake")

# The same pin as :kggml-diffusion (one submodule, kggml-diffusion/native/third_party/stable-diffusion.cpp). Keep in
# sync with kggml-diffusion/native/CMakeLists.txt, the submodule gitlink and NOTICE.
set(KGGML_UPSCALER_UPSTREAM_COMMIT "3b4d26f3d92c8db0199d7326f66260f4c18f4b41")
set(KGGML_UPSCALER_UPSTREAM_VERSION "master-612-d7ecbe1-2-g3b4d26f")
set(KGGML_DIFFUSION_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-diffusion/native")
get_filename_component(KGGML_DIFFUSION_NATIVE_DIR "${KGGML_DIFFUSION_NATIVE_DIR}" ABSOLUTE)
set(KGGML_UPSCALER_SD_SOURCE_DIR "${KGGML_DIFFUSION_NATIVE_DIR}/third_party/stable-diffusion.cpp")

if(
    NOT EXISTS "${KGGML_UPSCALER_SD_SOURCE_DIR}/src/upscaler.cpp"
    OR NOT EXISTS "${KGGML_UPSCALER_SD_SOURCE_DIR}/include/stable-diffusion.h"
)
    message(
        FATAL_ERROR
        "stable-diffusion.cpp sources not found at ${KGGML_UPSCALER_SD_SOURCE_DIR}.\n"
        "Run: git submodule update --init kggml-diffusion/native/third_party/stable-diffusion.cpp"
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------

include(CMakeDependentOption)

option(KGGML_UPSCALER_BUILD_TESTS "kggml-upscaler: build the GoogleTest/CTest suite" OFF)
cmake_dependent_option(
    KGGML_UPSCALER_TEST_HOOKS
    "kggml-upscaler: compile test hooks into kggml_upscaler (never ship)"
    ON
    "KGGML_UPSCALER_BUILD_TESTS"
    OFF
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
foreach(
    _t
    ggml
    ggml-base
    ggml-cpu
    stable-diffusion
    zip
)
    if(TARGET ${_t})
        message(
            FATAL_ERROR
            "A local '${_t}' target exists: kggml-upscaler must link the runtime's shared ggml only "
            "and compile stable-diffusion.cpp's upscaler into kggml_upscaler itself"
        )
    endif()
endforeach()

if(NOT DEFINED KGGML_GGML_MAX_NAME OR KGGML_GGML_MAX_NAME LESS 128)
    message(
        FATAL_ERROR
        "kggml-runtime at ${kggml-runtime_DIR} was built with GGML_MAX_NAME=${KGGML_GGML_MAX_NAME} (< 128 or unknown); "
        "stable-diffusion.cpp needs 128. Rebuild :kggml-runtime (kggml-runtime/native/scripts/build-host.sh --clean)."
    )
endif()

if(NOT DEFINED KGGML_RUNTIME_MONOLITHIC)
    set(KGGML_RUNTIME_MONOLITHIC OFF)
endif()
if(NOT DEFINED KGGML_CPU_BACKEND_DL)
    set(KGGML_CPU_BACKEND_DL OFF)
endif()
if(NOT DEFINED KGGML_CPU_STATIC_VARIANTS)
    set(KGGML_CPU_STATIC_VARIANTS OFF)
endif()
message(
    STATUS
    "kggml-upscaler: using kggml-runtime from ${kggml-runtime_DIR} (monolithic=${KGGML_RUNTIME_MONOLITHIC}, "
    "cpu_dl=${KGGML_CPU_BACKEND_DL}, cpu_static_variants=${KGGML_CPU_STATIC_VARIANTS}, "
    "ggml ${KGGML_GGML_PINNED_VERSION} @ ${KGGML_GGML_PINNED_COMMIT}, GGML_MAX_NAME=${KGGML_GGML_MAX_NAME})"
)

find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${KGGML_UPSCALER_SD_SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_UPSCALER_SD_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_sd_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_sd_head AND NOT _kggml_sd_head STREQUAL KGGML_UPSCALER_UPSTREAM_COMMIT)
        message(
            WARNING
            "kggml-diffusion/native/third_party/stable-diffusion.cpp is at ${_kggml_sd_head}, expected pinned "
            "${KGGML_UPSCALER_UPSTREAM_COMMIT}. Run: git submodule update --init "
            "kggml-diffusion/native/third_party/stable-diffusion.cpp"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_upscaler shared library = stable-diffusion.cpp's ESRGAN upscaler + Kggml C ABI
# ---------------------------------------------------------------------------------------------------------

# The translation units ESRGAN needs (everything else of upstream's library target is never compiled): the upscaler
# itself, the model loader with its file formats (.pth via the zip / pickle readers, .safetensors, .gguf) and name
# conversion, the backend manager, the graph-cut support of ggml_extend.hpp, and the shared utilities.
set(_kggml_sd_src_dir "${KGGML_UPSCALER_SD_SOURCE_DIR}/src")
file(GLOB _kggml_sd_model_io CONFIGURE_DEPENDS "${_kggml_sd_src_dir}/model_io/*.cpp")
set(_kggml_sd_src
    "${_kggml_sd_src_dir}/ggml_extend_backend.cpp"
    "${_kggml_sd_src_dir}/ggml_graph_cut.cpp"
    "${_kggml_sd_src_dir}/name_conversion.cpp"
    ${_kggml_sd_model_io}
)
foreach(_source ${_kggml_sd_src} "${_kggml_sd_src_dir}/util.cpp")
    if(NOT EXISTS "${_source}")
        message(FATAL_ERROR "stable-diffusion.cpp source ${_source} not found: the pin changed, update the list")
    endif()
endforeach()

# Patched copies (the submodule stays pristine):
# - src/upscaler.cpp (#292): free on throw, keep the process's ggml logger (cmake/kggml-upscaler-patch.cmake);
# - src/util.cpp (#292): a thread-local log buffer, so concurrent upscalers do not race on it (same file);
# - src/model.cpp (#317): GPU weight uploads that fail without aborting (:kggml-diffusion's kggml-sd-patch.cmake; that
#   function also writes the copies only :kggml-diffusion compiles).
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-upscaler-patch.cmake")
set(_kggml_sd_patched_dir "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched/stable-diffusion.cpp")
kggml_patch_stable_diffusion("${_kggml_sd_src_dir}" "${_kggml_sd_patched_dir}")
kggml_patch_sd_upscaler("${_kggml_sd_src_dir}" "${_kggml_sd_patched_dir}")
list(
    APPEND _kggml_sd_src
    "${_kggml_sd_patched_dir}/upscaler.cpp"
    "${_kggml_sd_patched_dir}/model.cpp"
    "${_kggml_sd_patched_dir}/util.cpp"
)
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-upscaler-patch.cmake"
            "${KGGML_DIFFUSION_NATIVE_DIR}/cmake/kggml-sd-patch.cmake"
            "${KGGML_DIFFUSION_NATIVE_DIR}/src/sd_phase.hpp"
            "${_kggml_sd_src_dir}/upscaler.cpp"
            "${_kggml_sd_src_dir}/util.cpp"
            "${_kggml_sd_src_dir}/model.cpp"
            "${_kggml_sd_src_dir}/conditioner.hpp"
            "${_kggml_sd_src_dir}/stable-diffusion.cpp"
            "${_kggml_sd_src_dir}/diffusion_model.hpp"
            "${_kggml_sd_src_dir}/hidream_o1.hpp"
)

set(_kggml_sd_zip_src "${KGGML_UPSCALER_SD_SOURCE_DIR}/thirdparty/zip.c")
if(KGGML_SANITIZE MATCHES "undefined")
    # As in :kggml-diffusion: miniz's unaligned loads trip UBSan's alignment check (#138).
    set_source_files_properties(
        ${_kggml_sd_zip_src}
        PROPERTIES COMPILE_DEFINITIONS MINIZ_USE_UNALIGNED_LOADS_AND_STORES=0
    )
endif()

# Kggml's own sources; tensor_alloc.cpp (#276 / #317) is :kggml-diffusion's, compiled into this library as well (hidden
# visibility, so each library has its own copy).
set(_kggml_own_sources src/kggml_upscaler.cpp src/errors.cpp "${KGGML_DIFFUSION_NATIVE_DIR}/src/tensor_alloc.cpp")

set(KGGML_UPSCALER_GGML_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/third_party/ggml"
    CACHE PATH
    "kggml-upscaler: source tree of the :kggml-runtime ggml (for ggml-impl.h)"
)
get_filename_component(KGGML_UPSCALER_GGML_SOURCE_DIR "${KGGML_UPSCALER_GGML_SOURCE_DIR}" ABSOLUTE)
include("${KGGML_DIFFUSION_NATIVE_DIR}/cmake/kggml-sd-shims.cmake")
set(_kggml_ggml_shim "${CMAKE_CURRENT_BINARY_DIR}/sd-ggml-shim")
kggml_sd_prepare_sources(
    SOURCES ${_kggml_sd_src}
    SHIM_DIR "${_kggml_ggml_shim}"
    GGML_SOURCE_DIR "${KGGML_UPSCALER_GGML_SOURCE_DIR}"
    UTIL_SOURCE "${_kggml_sd_patched_dir}/util.cpp"
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(SOURCE ${_kggml_sd_zip_src} APPEND PROPERTY COMPILE_DEFINITIONS _LARGEFILE64_SOURCE=1)
elseif(ANDROID)
    set_property(SOURCE ${_kggml_sd_zip_src} APPEND PROPERTY COMPILE_OPTIONS "-Wno-#pragma-messages")
endif()

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_upscaler_library_type STATIC)
else()
    set(_kggml_upscaler_library_type SHARED)
endif()
add_library(kggml_upscaler ${_kggml_upscaler_library_type} ${_kggml_own_sources} ${_kggml_sd_src} ${_kggml_sd_zip_src})
add_library(kggml::upscaler ALIAS kggml_upscaler)

target_include_directories(
    kggml_upscaler
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${KGGML_DIFFUSION_NATIVE_DIR}/src # tensor_alloc.hpp
        ${KGGML_SHARED_INCLUDE_DIR} # kggml/ffi_guard.hpp (internal, never installed)
        ${_kggml_ggml_shim}/include
)
# Upstream headers are third-party: SYSTEM keeps KGGML_WARNING_FLAGS / KGGML_WERROR on Kggml's own code (issue #204).
# stable-diffusion.h is a private header here: the installed API is kggml_upscaler.h only.
target_include_directories(
    kggml_upscaler
    SYSTEM
    PRIVATE
        ${KGGML_UPSCALER_SD_SOURCE_DIR}/include
        ${_kggml_sd_src_dir}
        ${KGGML_UPSCALER_SD_SOURCE_DIR}
        ${KGGML_UPSCALER_SD_SOURCE_DIR}/thirdparty
)

target_compile_definitions(
    kggml_upscaler
    PRIVATE
        KGGML_UPSCALER_BUILD
        KGGML_UPSCALER_VERSION_STRING="${PROJECT_VERSION}"
        KGGML_UPSCALER_UPSTREAM_VERSION="${KGGML_UPSCALER_UPSTREAM_VERSION}"
        KGGML_UPSCALER_UPSTREAM_COMMIT="${KGGML_UPSCALER_UPSTREAM_COMMIT}"
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${WIN32}>:_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING>
        $<$<BOOL:${KGGML_UPSCALER_TEST_HOOKS}>:KGGML_UPSCALER_TEST_HOOKS=1>
    PUBLIC KGGML_UPSCALER_SHARED
) # SD_BUILD_DLL / SD_BUILD_SHARED_LIB stay undefined: on Windows SD_API is then empty (nothing upstream is exported)

set_target_properties(
    kggml_upscaler
    PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON EXPORT_NAME upscaler
)
if(NOT ANDROID)
    set_target_properties(kggml_upscaler PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

# Export only the kggml_upscaler_* C ABI (see the header of this file).
if(APPLE)
    if(NOT KGGML_RUNTIME_MONOLITHIC)
        target_link_options(kggml_upscaler PRIVATE "LINKER:-exported_symbol,_kggml_upscaler_*")
    endif()
elseif(NOT WIN32)
    set(_kggml_upscaler_map "${CMAKE_CURRENT_SOURCE_DIR}/src/kggml_upscaler.map")
    target_link_options(kggml_upscaler PRIVATE "LINKER:--version-script=${_kggml_upscaler_map}")
    set_property(TARGET kggml_upscaler APPEND PROPERTY LINK_DEPENDS "${_kggml_upscaler_map}")
endif()

if(MSVC)
    # Abort unwinds a private C++ exception from the progress callback through stable-diffusion.cpp's C++ frames up to
    # kggml_upscaler_upscale(), passing upscale(), which is declared extern "C". /EHsc lets MSVC assume extern "C"
    # functions never throw (and drop the handler), so use /EHs /EHc- for the whole library.
    target_compile_options(kggml_upscaler PRIVATE /EHs /EHc- /utf-8 /bigobj)
endif()
set_source_files_properties(${_kggml_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")

target_link_libraries(kggml_upscaler PUBLIC kggml::runtime kggml::ggml PRIVATE Threads::Threads)

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    # Only _kggml_upscaler_* stays global in the prelinked archive (the upstream symbols become local).
    kggml_apple_static_prelink(kggml_upscaler kggml_upscaler EXPORTED_SYMBOLS "_kggml_upscaler_*")
endif()

# ---------------------------------------------------------------------------------------------------------
# Install + exported CMake package (kggml-upscaler-config.cmake -> kggml::upscaler)
# ---------------------------------------------------------------------------------------------------------

include(CMakePackageConfigHelpers)
set(KGGML_UPSCALER_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/kggml-upscaler")

install(
    TARGETS kggml_upscaler
    EXPORT kggmlUpscalerTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES include/kggml_upscaler.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(
    EXPORT kggmlUpscalerTargets
    NAMESPACE kggml::
    FILE kggml-upscaler-targets.cmake
    DESTINATION ${KGGML_UPSCALER_CMAKE_DIR}
)
configure_package_config_file(
    cmake/kggml-upscaler-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-upscaler-config.cmake"
    INSTALL_DESTINATION ${KGGML_UPSCALER_CMAKE_DIR}
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-upscaler-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-upscaler-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-upscaler-config-version.cmake"
    DESTINATION ${KGGML_UPSCALER_CMAKE_DIR}
)
export(EXPORT kggmlUpscalerTargets NAMESPACE kggml:: FILE "${CMAKE_CURRENT_BINARY_DIR}/kggml-upscaler-targets.cmake")

# ---------------------------------------------------------------------------------------------------------
# kggml_upscaler_jni: JNI bridge for the Kotlin ImageUpscaler on Android + JVM Desktop (not used in the Apple static
# slices, which call the C ABI directly through cinterop). Links kggml_upscaler dynamically.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_UPSCALER_JNI_INCLUDE_DIRS "")
if(ANDROID)
    set(_kggml_upscaler_jni_default ON) # jni.h ships in the NDK sysroot
elseif((APPLE AND KGGML_RUNTIME_MONOLITHIC) OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_upscaler_jni_default OFF)
else()
    find_package(JNI QUIET)
    if(JAVA_INCLUDE_PATH AND JAVA_INCLUDE_PATH2)
        set(_kggml_upscaler_jni_default ON)
        set(KGGML_UPSCALER_JNI_INCLUDE_DIRS "${JAVA_INCLUDE_PATH}" "${JAVA_INCLUDE_PATH2}")
    else()
        set(_kggml_upscaler_jni_default OFF)
    endif()
endif()
option(
    KGGML_UPSCALER_BUILD_JNI
    "kggml-upscaler: build the kggml_upscaler_jni JNI bridge (Android / JVM Desktop)"
    ${_kggml_upscaler_jni_default}
)

if(KGGML_UPSCALER_BUILD_JNI)
    if(NOT ANDROID AND NOT KGGML_UPSCALER_JNI_INCLUDE_DIRS)
        message(FATAL_ERROR "KGGML_UPSCALER_BUILD_JNI=ON but JNI headers were not found (set JAVA_HOME)")
    endif()
    add_library(kggml_upscaler_jni SHARED jni/kggml_upscaler_jni.cpp)
    target_include_directories(
        kggml_upscaler_jni
        PRIVATE ${KGGML_UPSCALER_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_upscaler_jni PRIVATE kggml_upscaler kggml::runtime)
    target_compile_definitions(
        kggml_upscaler_jni
        PRIVATE $<$<BOOL:${KGGML_UPSCALER_TEST_HOOKS}>:KGGML_UPSCALER_TEST_HOOKS=1>
    )
    set_target_properties(
        kggml_upscaler_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        set(_kggml_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_upscaler_jni.map")
        target_link_options(kggml_upscaler_jni PRIVATE "LINKER:--version-script=${_kggml_jni_map}")
        set_property(TARGET kggml_upscaler_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_upscaler_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_upscaler_jni)
    install(
        TARGETS kggml_upscaler_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------

if(KGGML_UPSCALER_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(
    STATUS
    "kggml-upscaler: ${PROJECT_VERSION}, stable-diffusion.cpp ${KGGML_UPSCALER_UPSTREAM_VERSION} @ ${KGGML_UPSCALER_UPSTREAM_COMMIT}"
)
message(
    STATUS
    "kggml-upscaler: jni=${KGGML_UPSCALER_BUILD_JNI} tests=${KGGML_UPSCALER_BUILD_TESTS} hooks=${KGGML_UPSCALER_TEST_HOOKS}"
)
