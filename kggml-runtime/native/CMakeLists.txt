# Kggml shared ggml runtime (:kggml-runtime native layer).
#
# Builds upstream ggml (pinned git submodule under third_party/ggml) into SHARED dynamic libraries
# (ggml-base, ggml-cpu, ggml-metal, ggml-vulkan, ggml; on Android the CPU backend is a runtime-loaded module per CPU
# variant, see KGGML_CPU_BACKEND_DL) plus the `kggml_runtime` C ABI library that every
# Kggml engine (whisper / llama / diffusion) links against dynamically. Engines must never embed a static
# copy of ggml: they consume `kggml::ggml` / `kggml::runtime` from this build tree or from the installed
# `kggml-runtime` CMake package.
#
# On Apple (iOS, and the Kotlin/Native macosArm64 slice) the same sources are built statically and prelinked into
# ONE static archive, libkggml_runtime.a (KGGML_RUNTIME_MONOLITHIC, issue #285), which the Apple klibs of
# :kggml-runtime carry; the engines' Apple archives leave ggml unresolved and the Kotlin/Native final link resolves
# them against this single copy.

cmake_minimum_required(VERSION 3.24) # $<LINK_LIBRARY:WHOLE_ARCHIVE,...> for the monolithic layout

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-version.cmake") # KGGML_VERSION from gradle.properties

project(kggml_runtime VERSION ${KGGML_VERSION} DESCRIPTION "Kggml shared ggml runtime" LANGUAGES C CXX)

# MSVC STL mutex guard (issue #65), Android 16 KB pages + unversioned sonames, C++17, PIC, default build type,
# GNUInstallDirs, install RPATH and output directories: shared with every Kggml native project (issue #137).
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-common.cmake")

# Exact upstream ggml pin (tag v1.1.1). Keep in sync with the submodule gitlink and NOTICE.
set(KGGML_GGML_PINNED_COMMIT "bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4")
set(KGGML_GGML_PINNED_VERSION "1.1.1")
set(KGGML_GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")

if(NOT EXISTS "${KGGML_GGML_SOURCE_DIR}/CMakeLists.txt")
    message(
        FATAL_ERROR
        "ggml sources not found at ${KGGML_GGML_SOURCE_DIR}.\n"
        "Run: git submodule update --init --recursive"
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------

include(CMakeDependentOption)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_monolithic_default ON)
else()
    set(_kggml_monolithic_default OFF)
endif()

option(KGGML_RUNTIME_BUILD_TESTS "kggml: build the GoogleTest/CTest suite" OFF)
cmake_dependent_option(
    KGGML_RUNTIME_TEST_HOOKS
    "kggml: compile fault-injection test hooks into kggml_runtime (never ship)"
    ON
    "KGGML_RUNTIME_BUILD_TESTS"
    OFF
)
option(
    KGGML_RUNTIME_MONOLITHIC
    "kggml: ggml + kggml_runtime as ONE binary (Apple: the prelinked static libkggml_runtime.a; else one shared library)"
    ${_kggml_monolithic_default}
)
option(KGGML_RUNTIME_PORTABLE_CPU "kggml: portable CPU flags instead of -march=native" ON)
option(
    KGGML_ENABLE_METAL
    "kggml: build ggml-metal (Apple only; shaders precompiled, see KGGML_METAL_PRECOMPILE)"
    ${APPLE}
)
cmake_dependent_option(
    KGGML_METAL_PRECOMPILE
    "kggml: embed Metal libraries compiled at build time; OFF compiles the shader source on the device (#243)"
    ON
    "KGGML_ENABLE_METAL"
    OFF
)
option(KGGML_ENABLE_VULKAN "kggml: build ggml-vulkan (needs Vulkan headers/loader + glslc)" OFF)
option(KGGML_ENABLE_BLAS "kggml: build ggml-blas (Accelerate BLAS on Apple)" ${APPLE})
option(KGGML_ENABLE_COREML "kggml: advertise the CoreML capability flag (Apple only)" OFF)
option(KGGML_ARM_I8MM "kggml: add +i8mm to the arm64 -march (SIGILL on cores without it)" OFF)
# KleidiAI (#412): Arm's micro-kernels for quantized (Q4_0, Q8_0, Q4_K) and F16/F32 matrix multiplication with dot
# product, i8mm, SVE and SME, compiled into ggml's CPU backend (GGML_CPU_KLEIDIAI) on the arm64 Android, Apple and
# Linux targets. Each kernel is compiled for its own ISA and chosen at run time from the CPU's features, so one copy
# serves every CPU variant. The sources are the pinned submodule third_party/kleidiai (the release ggml's
# ggml-cpu/CMakeLists.txt names, checked by scripts/ci/verify-ggml-pin.sh), never downloaded. Not on Windows arm64:
# its LLVM clang (MSVC ABI) defines _MSC_VER, for which KleidiAI's assembly uses armasm syntax only MSVC's armasm64
# assembles (docs/KNOWN_LIMITATIONS.md).
set(_kggml_kleidiai_default OFF)
if(
    (APPLE OR CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
    AND (
        CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a"
        OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64"
        OR (NOT CMAKE_OSX_ARCHITECTURES AND NOT ANDROID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    )
)
    set(_kggml_kleidiai_default ON)
endif()
option(
    KGGML_CPU_KLEIDIAI
    "kggml: compile Arm KleidiAI kernels into the arm64 ggml CPU backend (pinned third_party/kleidiai)"
    ${_kggml_kleidiai_default}
)
set(KGGML_KLEIDIAI_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/kleidiai")
set(KGGML_ARM_ARCH
    ""
    CACHE STRING
    "kggml: arm64 -march baseline for portable builds (empty = compiler default, e.g. apple-m1 on macOS)"
)
# Android (issue #159): the CPU backend is a GGML_BACKEND_DL module, not linked. arm64 builds every ggml CPU variant
# (libggml-cpu-android_armv8.0_1.so ... armv9.2_2) and kggml_runtime_load_cpu_backend() picks the best one the device
# supports at run time; x86_64 builds one baseline module. Other platforms link a single CPU backend. ON elsewhere
# (e.g. a Linux host) exercises the same loader in CTest.
if(ANDROID)
    set(_kggml_cpu_dl_default ON)
else()
    set(_kggml_cpu_dl_default OFF)
endif()
option(
    KGGML_CPU_BACKEND_DL
    "kggml: build the ggml CPU backend as runtime-loaded module(s) (GGML_BACKEND_DL) instead of linking it"
    ${_kggml_cpu_dl_default}
)
cmake_dependent_option(
    KGGML_CPU_ALL_VARIANTS
    "kggml: with KGGML_CPU_BACKEND_DL, build every ggml CPU variant and load the best at run time"
    ON
    "KGGML_CPU_BACKEND_DL"
    OFF
)
# iOS (issue #161): the linked CPU backend stays ARMv8.0 (A9/A10 iPads run iPadOS 16.4) and newer-CPU copies of it
# are linked in too; kggml_runtime_load_cpu_backend() switches to the best one this device supports
# (cmake/kggml-cpu-static-variants.cmake). Also buildable on a macOS arm64 or Linux x86_64 host, for CTest.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_cpu_static_default ON)
else()
    set(_kggml_cpu_static_default OFF)
endif()
option(
    KGGML_CPU_STATIC_VARIANTS
    "kggml: link newer-CPU variants of the ggml CPU backend and switch to the best one at run time (iOS)"
    ${_kggml_cpu_static_default}
)
set(KGGML_X86_LEVEL "AVX2" CACHE STRING "kggml: x86 portable ISA level (AVX2 or SSE42)")
set_property(CACHE KGGML_X86_LEVEL PROPERTY STRINGS AVX2 SSE42)

if(KGGML_ENABLE_METAL AND NOT APPLE)
    message(WARNING "KGGML_ENABLE_METAL is only supported on Apple platforms; disabling")
    set(KGGML_ENABLE_METAL OFF CACHE BOOL "" FORCE)
endif()
if(KGGML_ENABLE_COREML AND NOT APPLE)
    message(WARNING "KGGML_ENABLE_COREML is only meaningful on Apple platforms; disabling")
    set(KGGML_ENABLE_COREML OFF CACHE BOOL "" FORCE)
endif()

if(KGGML_CPU_BACKEND_DL AND WIN32)
    message(FATAL_ERROR "KGGML_CPU_BACKEND_DL is only implemented for dlopen() platforms (Android, Linux, macOS)")
endif()
if(KGGML_CPU_BACKEND_DL AND KGGML_RUNTIME_MONOLITHIC)
    message(FATAL_ERROR "KGGML_CPU_BACKEND_DL needs the split (shared ggml) layout, not KGGML_RUNTIME_MONOLITHIC")
endif()
if(KGGML_CPU_STATIC_VARIANTS AND KGGML_CPU_BACKEND_DL)
    message(FATAL_ERROR "KGGML_CPU_STATIC_VARIANTS and KGGML_CPU_BACKEND_DL are alternatives; enable one")
endif()
if(KGGML_CPU_BACKEND_DL AND KGGML_ENABLE_VULKAN)
    # A linked ggml-vulkan needs GGML_BACKEND_DL OFF; the Android Vulkan backend is the kggml-runtime-vulkan add-on.
    message(WARNING "KGGML_ENABLE_VULKAN is not supported with KGGML_CPU_BACKEND_DL; disabling")
    set(KGGML_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
endif()

if(KGGML_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    find_program(KGGML_GLSLC_EXECUTABLE glslc HINTS "$ENV{VULKAN_SDK}/bin")
    if(NOT Vulkan_FOUND OR NOT KGGML_GLSLC_EXECUTABLE)
        message(WARNING "KGGML_ENABLE_VULKAN=ON but Vulkan SDK/glslc not found; building without ggml-vulkan")
        set(KGGML_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
    elseif(NOT SPIRV-Headers_DIR)
        set(_kggml_spirv_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime-vulkan/native/third_party/SPIRV-Headers")
        if(EXISTS "${_kggml_spirv_dir}/include/spirv/unified1/spirv.hpp")
            set(_kggml_spirv_cmake_dir "${CMAKE_CURRENT_BINARY_DIR}/spirv-headers-cmake")
            file(MAKE_DIRECTORY "${_kggml_spirv_cmake_dir}")
            file(
                CONFIGURE
                OUTPUT "${_kggml_spirv_cmake_dir}/SPIRV-HeadersConfig.cmake"
                CONTENT
                    "if (NOT TARGET SPIRV-Headers::SPIRV-Headers)
    add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES \"${_kggml_spirv_dir}/include\")
endif()
set(SPIRV-Headers_FOUND TRUE)
"
            )
            set(SPIRV-Headers_DIR "${_kggml_spirv_cmake_dir}" CACHE PATH "" FORCE)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# Upstream ggml configuration
# ---------------------------------------------------------------------------------------------------------

if(KGGML_RUNTIME_MONOLITHIC)
    # ggml objects are whole-archived into the single kggml_runtime shared binary below.
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "ggml: build shared libraries" FORCE)
else()
    set(BUILD_SHARED_LIBS ON CACHE BOOL "ggml: build shared libraries" FORCE)
endif()

# Backends are linked directly (GGML_BACKEND_DL OFF), except with KGGML_CPU_BACKEND_DL, where the CPU backend is a
# module loaded by kggml_runtime_load_cpu_backend() (GPU backends are never linked in that layout).
set(GGML_BACKEND_DL ${KGGML_CPU_BACKEND_DL} CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CPU ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE) # ggml's own threadpool; avoids shipping libomp on Android
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(GGML_ACCELERATE ${APPLE} CACHE BOOL "" FORCE)
set(GGML_BLAS ${KGGML_ENABLE_BLAS} CACHE BOOL "" FORCE)
set(GGML_METAL ${KGGML_ENABLE_METAL} CACHE BOOL "" FORCE)
# Embed mode embeds the Metal shader *source* (compiled on the device at run time), not a .metallib; it is kept as the
# fallback for what the precompiled libraries do not cover (cmake/kggml-ggml-metal.cmake, #243).
set(GGML_METAL_EMBED_LIBRARY ${KGGML_ENABLE_METAL} CACHE BOOL "" FORCE)
set(GGML_VULKAN ${KGGML_ENABLE_VULKAN} CACHE BOOL "" FORCE)
# KleidiAI from the pinned submodule, never downloaded. It is made available here, before ggml: ggml-cpu/CMakeLists.txt
# then finds it populated (FetchContent_GetProperties) and the `kleidiai` target defined, so it skips its own
# FetchContent_Populate(kleidiai), which CMake >= 3.30 deprecates (CMP0169; an error under the native step's
# -Werror=author), and its wrapper directory, whose settings are applied here instead (a static library, no tests or
# benchmark, upstream warnings silenced).
set(GGML_CPU_KLEIDIAI ${KGGML_CPU_KLEIDIAI} CACHE BOOL "" FORCE)
if(KGGML_CPU_KLEIDIAI)
    if(NOT EXISTS "${KGGML_KLEIDIAI_SOURCE_DIR}/CMakeLists.txt")
        message(
            FATAL_ERROR
            "KleidiAI sources not found at ${KGGML_KLEIDIAI_SOURCE_DIR} (KGGML_CPU_KLEIDIAI=ON).\n"
            "Run: git submodule update --init kggml-runtime/native/third_party/kleidiai"
        )
    endif()
    include(FetchContent)
    set(FETCHCONTENT_SOURCE_DIR_KLEIDIAI "${KGGML_KLEIDIAI_SOURCE_DIR}" CACHE PATH "" FORCE)
    set(KLEIDIAI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(KLEIDIAI_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(kleidiai SOURCE_DIR "${KGGML_KLEIDIAI_SOURCE_DIR}")
    # Inherited by the KleidiAI directory only: a static library, and none of its install rules (it is linked into
    # the CPU backends, never installed on its own).
    set(_kggml_saved_shared ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    set(CMAKE_SKIP_INSTALL_RULES TRUE)
    FetchContent_MakeAvailable(kleidiai)
    unset(CMAKE_SKIP_INSTALL_RULES)
    set(BUILD_SHARED_LIBS ${_kggml_saved_shared})
    set_property(DIRECTORY "${KGGML_KLEIDIAI_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
    if(NOT TARGET kleidiai)
        message(FATAL_ERROR "KleidiAI (${KGGML_KLEIDIAI_SOURCE_DIR}) defined no kleidiai target")
    endif()
    if(MSVC)
        target_compile_options(kleidiai PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:/WX-;/w>")
    else()
        target_compile_options(kleidiai PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:-Wno-error;-w>")
    endif()
endif()

# All variants: only for architectures ggml has a variant list for on this OS (Android arm64; x86 everywhere).
set(_kggml_cpu_all_variants OFF)
if(KGGML_CPU_ALL_VARIANTS)
    if(
        (ANDROID AND CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a")
        OR (NOT ANDROID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    )
        set(_kggml_cpu_all_variants ON)
    endif()
endif()
set(GGML_CPU_ALL_VARIANTS ${_kggml_cpu_all_variants} CACHE BOOL "" FORCE)

if(_kggml_cpu_all_variants)
    # Every variant sets its own ISA flags; ggml refuses GGML_CPU_ARM_ARCH together with GGML_CPU_ALL_VARIANTS.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ARM_ARCH "" CACHE STRING "" FORCE)
elseif(KGGML_RUNTIME_PORTABLE_CPU)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

    if(
        CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|i[3-6]86)$"
        OR CMAKE_OSX_ARCHITECTURES MATCHES "x86_64"
        OR CMAKE_ANDROID_ARCH_ABI STREQUAL "x86_64"
    )
        if(KGGML_X86_LEVEL STREQUAL "AVX2")
            set(_kggml_avx2 ON)
        else()
            set(_kggml_avx2 OFF) # x86_64 Android ABI only guarantees SSE4.2 + POPCNT
        endif()
        set(GGML_SSE42 ON CACHE BOOL "" FORCE)
        set(GGML_AVX ${_kggml_avx2} CACHE BOOL "" FORCE)
        set(GGML_AVX2 ${_kggml_avx2} CACHE BOOL "" FORCE)
        set(GGML_FMA ${_kggml_avx2} CACHE BOOL "" FORCE)
        set(GGML_F16C ${_kggml_avx2} CACHE BOOL "" FORCE)
        set(GGML_BMI2 ${_kggml_avx2} CACHE BOOL "" FORCE)
    else()
        set(_kggml_arm_arch "${KGGML_ARM_ARCH}")
        if(KGGML_ARM_I8MM)
            if(_kggml_arm_arch STREQUAL "")
                set(_kggml_arm_arch "armv8.6-a+dotprod+fp16+i8mm")
            elseif(NOT _kggml_arm_arch MATCHES "\\+i8mm")
                string(APPEND _kggml_arm_arch "+i8mm")
            endif()
        endif()
        set(GGML_CPU_ARM_ARCH "${_kggml_arm_arch}" CACHE STRING "" FORCE)
    endif()
else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()

# Split layout: keep ggml's own install rules too, so its upstream `ggml-config.cmake` (ggml::ggml) is
# installed next to ours for engines whose upstream CMake expects find_package(ggml) (e.g. whisper.cpp's
# WHISPER_USE_SYSTEM_GGML). Monolithic layout: ggml archives are internal and must not be installed.
if(KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_ggml_exclude EXCLUDE_FROM_ALL)
else()
    set(_kggml_ggml_exclude "")
endif()
add_subdirectory("${KGGML_GGML_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/ggml" ${_kggml_ggml_exclude})

# KleidiAI (#412) is linked statically into the CPU backend(s): its C entry points stay internal to them (hidden), like
# the rest of ggml-cpu's internals, instead of joining each CPU module's (or the Apple archive's) exported symbols.
if(TARGET kleidiai)
    set_target_properties(kleidiai PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)
endif()

# Every ggml library target that actually got configured (backend list is maintained by ggml itself).
set(KGGML_GGML_TARGETS ggml-base ggml)
foreach(_backend IN LISTS GGML_AVAILABLE_BACKENDS)
    if(TARGET ${_backend})
        list(APPEND KGGML_GGML_TARGETS ${_backend})
    endif()
endforeach()
list(REMOVE_DUPLICATES KGGML_GGML_TARGETS)
message(STATUS "kggml: ggml targets: ${KGGML_GGML_TARGETS}")

# ggml-metal (#243): compile a patched copy of ggml-metal-device.m that loads the Metal library on first use instead of
# when the backend registers (so CPU_ONLY engines never load it), and that loads the libraries precompiled at build time
# before compiling the embedded shader source. The submodule stays pristine; see cmake/kggml-ggml-metal.cmake.
if(GGML_METAL)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-metal.cmake")
    set(_kggml_metal_src "${KGGML_GGML_SOURCE_DIR}/src/ggml-metal/ggml-metal-device.m")
    set(_kggml_metal_patched "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched/ggml-metal/ggml-metal-device.m")
    kggml_patch_ggml_metal("${_kggml_metal_src}" "${_kggml_metal_patched}")
    set_property(
        DIRECTORY
        APPEND
        PROPERTY
            CMAKE_CONFIGURE_DEPENDS "${_kggml_metal_src}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-metal.cmake"
    )
    get_target_property(_kggml_metal_sources ggml-metal SOURCES)
    list(FIND _kggml_metal_sources "ggml-metal-device.m" _kggml_metal_index)
    if(_kggml_metal_index EQUAL -1)
        message(FATAL_ERROR "ggml-metal target has no ggml-metal-device.m source to patch: ${_kggml_metal_sources}")
    endif()
    list(REMOVE_AT _kggml_metal_sources ${_kggml_metal_index})
    list(INSERT _kggml_metal_sources ${_kggml_metal_index} "${_kggml_metal_patched}")
    set_property(TARGET ggml-metal PROPERTY SOURCES ${_kggml_metal_sources})
    # The copy's quoted includes (ggml-metal-device.h, ...) still resolve from the original directory.
    target_include_directories(ggml-metal PRIVATE "${KGGML_GGML_SOURCE_DIR}/src/ggml-metal")
    if(KGGML_METAL_PRECOMPILE)
        kggml_ggml_metal_precompile("${KGGML_GGML_SOURCE_DIR}" ggml-metal)
    endif()
endif()
# ggml's headers are third-party: consumers in this tree (kggml_runtime, its JNI library and tests) see them as system
# headers, so KGGML_WARNING_FLAGS / KGGML_WERROR apply to Kggml's own code only (issue #204; CMake >= 3.25, older
# versions ignore the property).
set_target_properties(${KGGML_GGML_TARGETS} PROPERTIES SYSTEM ON)

# The CPU backend module(s) of the KGGML_CPU_BACKEND_DL layout, in ggml's variant order: every ggml-cpu* target ggml
# configured as a MODULE (or SHARED) library. Their file names are compiled into kggml_runtime
# (kggml_cpu_variants.h), which dlopen()s them by name, so they must sit next to it: lib/ in the build tree (ggml
# writes backend modules to the RUNTIME directory, bin/), and every jniLibs / install directory.
# Takes ggml's KleidiAI glue (GGML_USE_CPU_KLEIDIAI, ggml-cpu/kleidiai/*.cpp) and the kleidiai library back out of one
# ggml CPU backend target that ggml configured with GGML_CPU_KLEIDIAI (#412).
function(kggml_cpu_backend_without_kleidiai target)
    get_target_property(_sources ${target} SOURCES)
    list(FILTER _sources EXCLUDE REGEX "(^|/)kleidiai/")
    set_property(TARGET ${target} PROPERTY SOURCES ${_sources})
    get_target_property(_defines ${target} COMPILE_DEFINITIONS)
    list(REMOVE_ITEM _defines GGML_USE_CPU_KLEIDIAI)
    set_property(TARGET ${target} PROPERTY COMPILE_DEFINITIONS ${_defines})
    get_target_property(_links ${target} LINK_LIBRARIES)
    list(REMOVE_ITEM _links kleidiai)
    set_property(TARGET ${target} PROPERTY LINK_LIBRARIES ${_links})
endfunction()

set(KGGML_CPU_MODULE_TARGETS "")
if(KGGML_CPU_BACKEND_DL)
    get_property(_kggml_ggml_src_targets DIRECTORY "${KGGML_GGML_SOURCE_DIR}/src" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_t IN LISTS _kggml_ggml_src_targets)
        if(_t MATCHES "^ggml-cpu")
            get_target_property(_kggml_type ${_t} TYPE)
            if(_kggml_type STREQUAL "MODULE_LIBRARY" OR _kggml_type STREQUAL "SHARED_LIBRARY")
                list(APPEND KGGML_CPU_MODULE_TARGETS ${_t})
            endif()
        endif()
    endforeach()
    if(NOT KGGML_CPU_MODULE_TARGETS)
        message(FATAL_ERROR "KGGML_CPU_BACKEND_DL: ggml configured no ggml-cpu* module target")
    endif()
    set(_kggml_cpu_names "")
    foreach(_t IN LISTS KGGML_CPU_MODULE_TARGETS)
        set_target_properties(
            ${_t}
            PROPERTIES
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        )
        if(ANDROID)
            # Packaged as jniLibs by plain file name (the Android linker never loads libX.so.0).
            set_target_properties(
                ${_t}
                PROPERTIES VERSION "" SOVERSION "" NO_SONAME ON
            )
        endif()
        list(APPEND _kggml_cpu_names "\"$<TARGET_FILE_NAME:${_t}>\"")
        # KleidiAI (#412) needs the dot product instructions, which the ARMv8.0 module is loaded only for cores
        # without: there its kernels (about 170 KiB stripped) would never run, so that module is built without them.
        if(GGML_CPU_KLEIDIAI AND _t MATCHES "_armv8\\.0_")
            kggml_cpu_backend_without_kleidiai(${_t})
        endif()
    endforeach()
    list(JOIN _kggml_cpu_names ", " _kggml_cpu_names)
    message(STATUS "kggml: CPU backend modules: ${KGGML_CPU_MODULE_TARGETS}")
else()
    set(_kggml_cpu_names "")
endif()
set(_kggml_cpu_static_list "")
set(_kggml_cpu_static_baseline "")
if(KGGML_CPU_STATIC_VARIANTS)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-cpu-static-variants.cmake")
    foreach(_tag IN LISTS KGGML_CPU_STATIC_VARIANT_SPECS)
        string(APPEND _kggml_cpu_static_list " X(${_tag})")
    endforeach()
    set(_kggml_cpu_static_baseline "${KGGML_CPU_STATIC_BASELINE}")
endif()
file(
    GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/kggml_cpu_variants.h"
    CONTENT
        "// Generated by kggml-runtime/native/CMakeLists.txt: ggml CPU backend modules (KGGML_CPU_BACKEND_DL), by file name,
// and the CPU variants linked in (KGGML_CPU_STATIC_VARIANTS), by tag, worst first.
#pragma once
#define KGGML_CPU_BACKEND_DL $<IF:$<BOOL:${KGGML_CPU_BACKEND_DL}>,1,0>
#define KGGML_CPU_VARIANT_LIBS ${_kggml_cpu_names}
#define KGGML_CPU_STATIC_VARIANTS $<IF:$<BOOL:${KGGML_CPU_STATIC_VARIANTS}>,1,0>
#define KGGML_CPU_STATIC_BASELINE \"${_kggml_cpu_static_baseline}\"
#define KGGML_CPU_STATIC_VARIANT_LIST(X)${_kggml_cpu_static_list}
"
)

# ABI: GGML_MAX_NAME sizes `char name[GGML_MAX_NAME]` inside `struct ggml_tensor`, so ggml itself and EVERY
# translation unit that includes ggml.h (whisper.cpp, llama.cpp, stable-diffusion.cpp, the Kggml wrappers, JNI
# bridges, tests) must agree on it. stable-diffusion.cpp needs >= 128 (static_assert in ggml_extend.hpp; its
# tensor names exceed 64 chars), so the shared runtime is built with 128 and exports it as a PUBLIC usage
# requirement of every ggml target (and of kggml_runtime below, which covers the monolithic iOS layout).
# Consumers that link kggml::ggml / kggml::runtime inherit it automatically; anything compiling against ggml.h
# without these targets must pass -DGGML_MAX_NAME=128 itself (see README.md, "ggml ABI: GGML_MAX_NAME").
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-abi.cmake") # KGGML_GGML_MAX_NAME, shared with the GPU add-ons
foreach(_t IN LISTS KGGML_GGML_TARGETS)
    target_compile_definitions(${_t} PUBLIC GGML_MAX_NAME=${KGGML_GGML_MAX_NAME})
endforeach()

# Warn when the checked-out submodule does not match the pin recorded above / in NOTICE.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${KGGML_GGML_SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_GGML_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_ggml_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_ggml_head AND NOT _kggml_ggml_head STREQUAL KGGML_GGML_PINNED_COMMIT)
        message(
            WARNING
            "third_party/ggml is at ${_kggml_ggml_head}, expected pinned ${KGGML_GGML_PINNED_COMMIT}. "
            "Run: git submodule update --init --recursive"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_runtime C ABI library
# ---------------------------------------------------------------------------------------------------------

# Apple monolithic layout (issue #285): a static library, prelinked with every ggml archive below.
if(KGGML_RUNTIME_MONOLITHIC AND APPLE)
    set(_kggml_runtime_library_type STATIC)
else()
    set(_kggml_runtime_library_type SHARED)
endif()
add_library(
    kggml_runtime
    ${_kggml_runtime_library_type}
    src/kggml_runtime.cpp
    src/cpu_kleidiai.cpp
    src/cpu_topology.cpp
    src/cpu_variant.cpp
    src/device_policy.cpp
    src/duplicate_ggml.cpp
    src/native_log.cpp
    src/pcm.cpp
    src/resampler.cpp
)
add_library(kggml::runtime ALIAS kggml_runtime)

target_include_directories(
    kggml_runtime
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR}/generated ${KGGML_SHARED_INCLUDE_DIR}
) # kggml/ffi_guard.hpp (internal, never installed)
# ggml-feats.h (ggml's run-time arm64 feature probe, static inline) for src/cpu_kleidiai.cpp (#412).
target_include_directories(kggml_runtime SYSTEM PRIVATE ${KGGML_GGML_SOURCE_DIR}/src)
if(KGGML_CPU_MODULE_TARGETS)
    add_dependencies(kggml_runtime ${KGGML_CPU_MODULE_TARGETS}) # built (and staged next to it) with the runtime
endif()
# dlopen(RTLD_NOLOAD) / dlsym: the CPU backend modules and the duplicate-ggml scan (src/duplicate_ggml.cpp, #285).
if(CMAKE_DL_LIBS)
    target_link_libraries(kggml_runtime PRIVATE ${CMAKE_DL_LIBS})
endif()
if(ANDROID)
    target_link_libraries(kggml_runtime PRIVATE log) # __android_log_*: the chosen CPU variant, ggml log + stderr (#220)
endif()

if(KGGML_CPU_STATIC_VARIANTS)
    # Prelinked variant archives (POST_BUILD of each kggml-cpu-<tag> target); kggml_runtime.cpp references their
    # entry points, so the linker pulls each one in.
    add_dependencies(kggml_runtime ${KGGML_CPU_STATIC_VARIANT_TARGETS})
    target_link_libraries(
        kggml_runtime
        PRIVATE ${KGGML_CPU_STATIC_VARIANT_ARCHIVES} ${KGGML_CPU_STATIC_VARIANT_LINK_LIBRARIES}
    )
endif()

target_compile_definitions(
    kggml_runtime
    PRIVATE
        KGGML_RUNTIME_BUILD
        KGGML_RUNTIME_VERSION_STRING="${PROJECT_VERSION}"
        KGGML_GGML_PINNED_COMMIT="${KGGML_GGML_PINNED_COMMIT}"
        KGGML_GGML_PINNED_VERSION="${KGGML_GGML_PINNED_VERSION}"
        $<$<BOOL:${KGGML_ENABLE_COREML}>:KGGML_HAS_COREML=1>
        $<$<BOOL:${KGGML_RUNTIME_TEST_HOOKS}>:KGGML_RUNTIME_TEST_HOOKS=1>
    PUBLIC KGGML_RUNTIME_SHARED GGML_MAX_NAME=${KGGML_GGML_MAX_NAME}
) # ggml ABI, see KGGML_GGML_MAX_NAME above

set_target_properties(
    kggml_runtime
    PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON EXPORT_NAME runtime
)

if(NOT ANDROID)
    set_target_properties(kggml_runtime PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

if(MSVC)
    target_compile_options(kggml_runtime PRIVATE /EHsc)
endif()
kggml_target_warnings(kggml_runtime)

# KleidiAI's assembly kernels declare their entry points global with default visibility (KAI_ASM_GLOBAL), which the
# hidden preset above cannot reach: keep them out of every shared library that links the static kleidiai (#412),
# so an app that also ships another KleidiAI copy never binds one library's kernels to the other's.
if(TARGET kleidiai)
    foreach(_t IN LISTS KGGML_GGML_TARGETS KGGML_CPU_MODULE_TARGETS ITEMS kggml_runtime)
        get_target_property(_kggml_type ${_t} TYPE)
        if(NOT _kggml_type MATCHES "^(SHARED|MODULE)_LIBRARY$")
            continue()
        endif()
        if(APPLE)
            target_link_options(${_t} PRIVATE "LINKER:-unexported_symbol,_kai_*")
        elseif(NOT MSVC)
            target_link_options(${_t} PRIVATE "LINKER:--exclude-libs,libkleidiai.a")
        endif()
    endforeach()
endif()

if(KGGML_RUNTIME_MONOLITHIC AND APPLE)
    # Apple static distribution (issue #285): kggml_runtime and every ggml archive (plus the prelinked CPU static
    # variants) are prelinked into ONE object, packed as ${CMAKE_BINARY_DIR}/apple-static/libkggml_runtime.a. ggml's
    # public API (default visibility) stays global for the engines' archives; hidden symbols become local.
    # No target_link_libraries(... ggml): a static library would carry $<LINK_ONLY:ggml> in its exported interface
    # (export() fails: ggml is in no export set) and nothing links it anyway. It takes ggml's compile usage
    # requirements (GGML_USE_<BACKEND>, ...) privately; the build order comes from DEPENDS below.
    foreach(_t IN LISTS KGGML_GGML_TARGETS)
        target_compile_definitions(kggml_runtime PRIVATE $<TARGET_PROPERTY:${_t},INTERFACE_COMPILE_DEFINITIONS>)
        target_include_directories(kggml_runtime PRIVATE $<TARGET_PROPERTY:${_t},INTERFACE_INCLUDE_DIRECTORIES>)
    endforeach()
    set(_kggml_prelink_archives "")
    set(_kggml_prelink_targets ${KGGML_GGML_TARGETS})
    if(TARGET kleidiai)
        # ggml-cpu (and every CPU static variant) calls the KleidiAI kernels: one copy, prelinked with them (#412).
        list(APPEND _kggml_prelink_targets kleidiai)
    endif()
    foreach(_t IN LISTS _kggml_prelink_targets)
        list(APPEND _kggml_prelink_archives "$<TARGET_FILE:${_t}>")
    endforeach()
    kggml_apple_static_prelink(
        kggml_runtime
        kggml_runtime
        ARCHIVES ${_kggml_prelink_archives} ${KGGML_CPU_STATIC_VARIANT_ARCHIVES}
        DEPENDS ${_kggml_prelink_targets}
        UNEXPORTED_SYMBOLS "_kai_*"
    )
    target_include_directories(kggml_runtime SYSTEM PUBLIC $<BUILD_INTERFACE:${KGGML_GGML_SOURCE_DIR}/include>)
    # Downstream consumers see the same logical targets in both layouts.
    add_library(kggml::ggml ALIAS kggml_runtime)
elseif(KGGML_RUNTIME_MONOLITHIC)
    # One shared binary carries ggml + kggml_runtime. ggml's public API stays exported (default visibility, not
    # affected by kggml_runtime's hidden preset because it is compiled in ggml's own targets).
    # Every ggml archive (including the ones pulled in transitively through `ggml`) is linked whole, so
    # the full ggml API is exported and no backend object is dropped by the linker. The regular link
    # item still carries the transitive system deps (Threads, ...).
    target_link_libraries(kggml_runtime PRIVATE "$<BUILD_INTERFACE:ggml>")
    string(REPLACE ";" "," _kggml_whole_archive "${KGGML_GGML_TARGETS}")
    set_property(TARGET kggml_runtime PROPERTY LINK_LIBRARY_OVERRIDE "WHOLE_ARCHIVE,${_kggml_whole_archive}")
    target_include_directories(kggml_runtime SYSTEM PUBLIC $<BUILD_INTERFACE:${KGGML_GGML_SOURCE_DIR}/include>)

    # Downstream consumers see the same logical targets in both layouts.
    add_library(kggml::ggml ALIAS kggml_runtime)
else()
    target_link_libraries(kggml_runtime PUBLIC ggml) # dynamic NEEDED on libggml / libggml-base

    foreach(_t IN LISTS KGGML_GGML_TARGETS)
        set_target_properties(${_t} PROPERTIES EXPORT_NAME ${_t})
    endforeach()
    # ggml lists its PUBLIC_HEADER files relative to its own source dir; make them absolute so the
    # install(TARGETS ...) below (issued from this directory) can find them.
    get_target_property(_kggml_ggml_headers ggml PUBLIC_HEADER)
    if(_kggml_ggml_headers)
        list(TRANSFORM _kggml_ggml_headers PREPEND "${KGGML_GGML_SOURCE_DIR}/" REGEX "^[^/]")
        set_target_properties(ggml PROPERTIES PUBLIC_HEADER "${_kggml_ggml_headers}")
    endif()
    add_library(kggml::ggml ALIAS ggml)
    add_library(kggml::ggml-base ALIAS ggml-base)
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_runtime_jni: JNI bridge for the Kotlin bindings on Android + JVM Desktop (not used on iOS, where
# Kotlin/Native calls the C ABI directly through cinterop). Links kggml_runtime dynamically.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_JNI_INCLUDE_DIRS "")
if(ANDROID)
    set(_kggml_jni_default ON) # jni.h ships in the NDK sysroot
elseif(KGGML_RUNTIME_MONOLITHIC OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_jni_default OFF)
else()
    # Only the headers are needed (the JVM provides the symbols at load time), so do not require JNI_FOUND
    # (which also demands libjawt / libjvm on some CMake versions).
    find_package(JNI QUIET)
    if(JAVA_INCLUDE_PATH AND JAVA_INCLUDE_PATH2)
        set(_kggml_jni_default ON)
        set(KGGML_JNI_INCLUDE_DIRS "${JAVA_INCLUDE_PATH}" "${JAVA_INCLUDE_PATH2}")
    else()
        set(_kggml_jni_default OFF)
    endif()
endif()
option(
    KGGML_RUNTIME_BUILD_JNI
    "kggml: build the kggml_runtime_jni JNI bridge (Android / JVM Desktop)"
    ${_kggml_jni_default}
)

if(KGGML_RUNTIME_BUILD_JNI)
    if(NOT ANDROID AND NOT KGGML_JNI_INCLUDE_DIRS)
        message(FATAL_ERROR "KGGML_RUNTIME_BUILD_JNI=ON but JNI headers were not found (set JAVA_HOME)")
    endif()
    add_library(kggml_runtime_jni SHARED jni/kggml_runtime_jni.cpp)
    target_include_directories(
        kggml_runtime_jni
        PRIVATE ${KGGML_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_runtime_jni PRIVATE kggml_runtime)
    target_compile_definitions(
        kggml_runtime_jni
        PRIVATE $<$<BOOL:${KGGML_RUNTIME_TEST_HOOKS}>:KGGML_RUNTIME_TEST_HOOKS=1>
    )
    # Exports only the Java_* entry points. Unversioned (loaded by file name from Java), like on Android.
    set_target_properties(
        kggml_runtime_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(MSVC)
        target_compile_options(kggml_runtime_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_runtime_jni)
    # Installed next to kggml_runtime but deliberately not part of the exported CMake package: it is a
    # private implementation detail of the Kotlin bindings.
    install(
        TARGETS kggml_runtime_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Install + exported CMake package (kggml-runtime-config.cmake → kggml::runtime, kggml::ggml)
# ---------------------------------------------------------------------------------------------------------

include(CMakePackageConfigHelpers)

set(KGGML_RUNTIME_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/kggml-runtime")

if(KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_install_targets kggml_runtime)
else()
    set(_kggml_install_targets kggml_runtime ${KGGML_GGML_TARGETS})
endif()

install(
    TARGETS ${_kggml_install_targets}
    EXPORT kggmlRuntimeTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(FILES include/kggml_runtime.h include/kggml_pcm.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(KGGML_RUNTIME_MONOLITHIC)
    # Split layout installs ggml headers through ggml's PUBLIC_HEADER property above.
    install(
        DIRECTORY "${KGGML_GGML_SOURCE_DIR}/include/"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING
        PATTERN "*.h"
    )
endif()

install(
    EXPORT kggmlRuntimeTargets
    NAMESPACE kggml::
    FILE kggml-runtime-targets.cmake
    DESTINATION ${KGGML_RUNTIME_CMAKE_DIR}
)

configure_package_config_file(
    cmake/kggml-runtime-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-runtime-config.cmake"
    INSTALL_DESTINATION ${KGGML_RUNTIME_CMAKE_DIR}
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-runtime-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-runtime-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-runtime-config-version.cmake"
    DESTINATION ${KGGML_RUNTIME_CMAKE_DIR}
)

# Build-tree export so sibling builds can find_package(kggml-runtime) without installing.
export(EXPORT kggmlRuntimeTargets NAMESPACE kggml:: FILE "${CMAKE_CURRENT_BINARY_DIR}/kggml-runtime-targets.cmake")

# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------

if(KGGML_RUNTIME_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(STATUS "kggml: runtime ${PROJECT_VERSION}, ggml ${KGGML_GGML_PINNED_VERSION} @ ${KGGML_GGML_PINNED_COMMIT}")
message(
    STATUS
    "kggml: monolithic=${KGGML_RUNTIME_MONOLITHIC} metal=${GGML_METAL} metal_precompile=${KGGML_METAL_PRECOMPILE} "
    "vulkan=${GGML_VULKAN} "
    "blas=${GGML_BLAS} coreml=${KGGML_ENABLE_COREML} jni=${KGGML_RUNTIME_BUILD_JNI} native=${GGML_NATIVE} "
    "arm_arch='${GGML_CPU_ARM_ARCH}' cpu_dl=${KGGML_CPU_BACKEND_DL} cpu_all_variants=${GGML_CPU_ALL_VARIANTS} "
    "cpu_static_variants=${KGGML_CPU_STATIC_VARIANTS} kleidiai=${GGML_CPU_KLEIDIAI} "
    "tests=${KGGML_RUNTIME_BUILD_TESTS}"
)
