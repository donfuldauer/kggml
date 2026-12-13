# Kggml stable-diffusion.cpp engine (:kggml-diffusion native layer).
#
# Builds ONE shared library, kggml_diffusion (for Apple Kotlin/Native a prelinked static libkggml_diffusion.a, issue #285), from the pinned stable-diffusion.cpp
# sources (git submodule third_party/stable-diffusion.cpp: src/, include/ and the vendored thirdparty/zip.c) plus the
# Kggml C ABI wrapper (include/kggml_diffusion.h): context lifecycle, backend selection, txt2img generation with a
# per-step progress callback and a mid-generation abort, and FFI error mapping.
#
# ggml is NOT built here. The library links the shared ggml of :kggml-runtime dynamically, found through the
# runtime's CMake package (build tree or install prefix):
#
#   cmake -S kggml-diffusion/native -B build/native-diffusion -Dkggml-runtime_DIR=<repo>/build/native
#
# stable-diffusion.cpp's own CMakeLists.txt, its vendored ggml/ submodule (never initialised), libwebp / libwebm and
# the examples / server are never used, so the binary cannot contain a second set of ggml symbols (audited by
# scripts/ci/audit-diffusion-linkage.sh).
#
# ggml ABI: stable-diffusion.cpp requires GGML_MAX_NAME >= 128 (static_assert in src/ggml_extend.hpp). The value is
# NOT set here: it is a PUBLIC compile definition (GGML_MAX_NAME=128) of the kggml::runtime / kggml::ggml targets,
# so this library, whisper, llama and the runtime's ggml all agree on struct ggml_tensor's layout. See README.md.

cmake_minimum_required(VERSION 3.24)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-version.cmake") # KGGML_VERSION

project(kggml_diffusion VERSION ${KGGML_VERSION} DESCRIPTION "Kggml stable-diffusion.cpp engine" LANGUAGES C CXX)

# MSVC STL mutex guard (issue #65), Android 16 KB pages + unversioned sonames, C++17, PIC, default build type,
# GNUInstallDirs, install RPATH and output directories: shared with every Kggml native project (issue #137).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake") # shared build settings

# Exact upstream stable-diffusion.cpp pin (no release tag; `git describe` = master-612-d7ecbe1-2-g3b4d26f). It is
# the newest commit targeting upstream ggml rather than leejet's ggml fork, built against :kggml-runtime's ggml v1.1.1
# (bb877c0c) via the sd_ggml_compat.h shim below. Keep in sync with the submodule gitlink and NOTICE.
set(KGGML_DIFFUSION_UPSTREAM_COMMIT "3b4d26f3d92c8db0199d7326f66260f4c18f4b41")
set(KGGML_DIFFUSION_UPSTREAM_VERSION "master-612-d7ecbe1-2-g3b4d26f")
set(KGGML_DIFFUSION_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stable-diffusion.cpp")

if(
    NOT EXISTS "${KGGML_DIFFUSION_SOURCE_DIR}/src/stable-diffusion.cpp"
    OR NOT EXISTS "${KGGML_DIFFUSION_SOURCE_DIR}/include/stable-diffusion.h"
)
    message(
        FATAL_ERROR
        "stable-diffusion.cpp sources not found at ${KGGML_DIFFUSION_SOURCE_DIR}.\n"
        "Run: git submodule update --init kggml-diffusion/native/third_party/stable-diffusion.cpp"
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------

include(CMakeDependentOption)

option(KGGML_DIFFUSION_BUILD_TESTS "kggml-diffusion: build the GoogleTest/CTest suite" OFF)
cmake_dependent_option(
    KGGML_DIFFUSION_TEST_HOOKS
    "kggml-diffusion: compile test hooks into kggml_diffusion (never ship)"
    ON
    "KGGML_DIFFUSION_BUILD_TESTS"
    OFF
)

# ---------------------------------------------------------------------------------------------------------
# Build settings specific to this engine (the shared ones come from kggml-common.cmake above)
# ---------------------------------------------------------------------------------------------------------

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
            "A local '${_t}' target exists: kggml-diffusion must link the runtime's shared ggml only "
            "and compile stable-diffusion.cpp into kggml_diffusion itself"
        )
    endif()
endforeach()

# stable-diffusion.cpp static_asserts GGML_MAX_NAME >= 128; the runtime must export a matching ABI value.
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
    set(KGGML_CPU_BACKEND_DL OFF) # runtime packages from before issue #159 always link the CPU backend
endif()
if(NOT DEFINED KGGML_CPU_STATIC_VARIANTS)
    set(KGGML_CPU_STATIC_VARIANTS OFF) # runtime packages from before issue #161
endif()
message(
    STATUS
    "kggml-diffusion: using kggml-runtime from ${kggml-runtime_DIR} (monolithic=${KGGML_RUNTIME_MONOLITHIC}, "
    "cpu_dl=${KGGML_CPU_BACKEND_DL}, cpu_static_variants=${KGGML_CPU_STATIC_VARIANTS}, "
    "ggml ${KGGML_GGML_PINNED_VERSION} @ ${KGGML_GGML_PINNED_COMMIT}, GGML_MAX_NAME=${KGGML_GGML_MAX_NAME})"
)

# Warn when the checked-out submodule does not match the pin recorded above / in NOTICE.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${KGGML_DIFFUSION_SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_DIFFUSION_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_sd_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_sd_head AND NOT _kggml_sd_head STREQUAL KGGML_DIFFUSION_UPSTREAM_COMMIT)
        message(
            WARNING
            "third_party/stable-diffusion.cpp is at ${_kggml_sd_head}, expected pinned ${KGGML_DIFFUSION_UPSTREAM_COMMIT}. "
            "Run: git submodule update --init kggml-diffusion/native/third_party/stable-diffusion.cpp"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_diffusion shared library = stable-diffusion.cpp + Kggml C ABI
# ---------------------------------------------------------------------------------------------------------

# Every translation unit of upstream's `stable-diffusion` library target (same GLOB as its CMakeLists.txt at the
# pinned commit) plus its `zip` object library (thirdparty/zip.c, which includes miniz.h). The vendored json.hpp
# and darts.h are header-only and compiled as part of these sources; stb_image* / httplib.h are only used by the
# upstream examples and are not compiled.
file(
    GLOB _kggml_sd_src
    CONFIGURE_DEPENDS
    "${KGGML_DIFFUSION_SOURCE_DIR}/src/*.cpp"
    "${KGGML_DIFFUSION_SOURCE_DIR}/src/model_io/*.cpp"
    "${KGGML_DIFFUSION_SOURCE_DIR}/src/tokenizers/*.cpp"
)
# #450: upstream's src/tokenizers/vocab/vocab.cpp (all six tokenizer vocabularies, ~20 MB) is replaced by Kggml's
# src/vocab_registry.cpp, which embeds only CLIP; T5, UMT5, Qwen2 and Mistral are the tokenizer add-ons'
# (libkggml_diffusion_vocab_<name>, built below).
# #238: compile a patched copy of src/stable-diffusion.cpp (with copies of the headers that lead to conditioner.hpp)
# whose `GGML_ASSERT(!result.empty())` after a graph compute throw instead of aborting the process; see
# cmake/kggml-sd-patch.cmake. The submodule stays pristine.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-sd-patch.cmake")
set(_kggml_sd_patched_dir "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched/stable-diffusion.cpp")
kggml_patch_stable_diffusion("${KGGML_DIFFUSION_SOURCE_DIR}/src" "${_kggml_sd_patched_dir}")
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-sd-patch.cmake"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_phase.hpp"
            "${KGGML_DIFFUSION_SOURCE_DIR}/src/conditioner.hpp"
            "${KGGML_DIFFUSION_SOURCE_DIR}/src/stable-diffusion.cpp"
            "${KGGML_DIFFUSION_SOURCE_DIR}/src/diffusion_model.hpp"
            "${KGGML_DIFFUSION_SOURCE_DIR}/src/hidream_o1.hpp"
            "${KGGML_DIFFUSION_SOURCE_DIR}/src/model.cpp"
)
# The patched copies of src/stable-diffusion.cpp and (#317) src/model.cpp replace the submodule's.
foreach(_kggml_sd_patched_source stable-diffusion.cpp model.cpp)
    list(FIND _kggml_sd_src "${KGGML_DIFFUSION_SOURCE_DIR}/src/${_kggml_sd_patched_source}" _kggml_sd_main_index)
    if(_kggml_sd_main_index EQUAL -1)
        message(
            FATAL_ERROR
            "src/${_kggml_sd_patched_source} is not among the stable-diffusion.cpp sources: ${_kggml_sd_src}"
        )
    endif()
    list(REMOVE_AT _kggml_sd_src ${_kggml_sd_main_index})
    list(INSERT _kggml_sd_src ${_kggml_sd_main_index} "${_kggml_sd_patched_dir}/${_kggml_sd_patched_source}")
endforeach()

set(_kggml_sd_zip_src "${KGGML_DIFFUSION_SOURCE_DIR}/thirdparty/zip.c")
# UBSan builds (KGGML_SANITIZE, issue #138): miniz.h deliberately reads unaligned 32-bit words on x86/arm64
# (MINIZ_USE_UNALIGNED_LOADS_AND_STORES, e.g. MZ_READ_LE32 in mz_zip_reader_locate_header_sig), which UBSan's
# alignment check reports. Runtime suppressions cannot help: -fno-sanitize-recover=undefined aborts in the handler.
# Build miniz with its portable byte-wise loads in those builds only; release builds are unchanged.
if(KGGML_SANITIZE MATCHES "undefined")
    set_source_files_properties(
        ${_kggml_sd_zip_src}
        PROPERTIES COMPILE_DEFINITIONS MINIZ_USE_UNALIGNED_LOADS_AND_STORES=0
    )
endif()

set(_kggml_own_sources src/kggml_diffusion.cpp src/errors.cpp src/tensor_alloc.cpp src/vocab_registry.cpp)

# src/ggml_graph_cut.cpp does `#include "../ggml/src/ggml-impl.h"` (the vendored ggml submodule, never initialised
# here) for struct ggml_cgraph's internals. Those internals must be the ones of the ggml we actually link, so a
# generated shim resolves that include to :kggml-runtime's pinned ggml (same repository, same commit as the shared
# libggml-base). An include directory <shim>/include makes "../ggml/src/ggml-impl.h" -> <shim>/ggml/src/ggml-impl.h.
set(KGGML_DIFFUSION_GGML_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/third_party/ggml"
    CACHE PATH
    "kggml-diffusion: source tree of the :kggml-runtime ggml (for ggml-impl.h)"
)
get_filename_component(KGGML_DIFFUSION_GGML_SOURCE_DIR "${KGGML_DIFFUSION_GGML_SOURCE_DIR}" ABSOLUTE)
if(NOT EXISTS "${KGGML_DIFFUSION_GGML_SOURCE_DIR}/src/ggml-impl.h")
    message(
        FATAL_ERROR
        "ggml-impl.h not found under ${KGGML_DIFFUSION_GGML_SOURCE_DIR}/src (the :kggml-runtime ggml "
        "submodule). Run: git submodule update --init kggml-runtime/native/third_party/ggml"
    )
endif()
if(GIT_FOUND AND EXISTS "${KGGML_DIFFUSION_GGML_SOURCE_DIR}/.git" AND KGGML_GGML_PINNED_COMMIT)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_DIFFUSION_GGML_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_ggml_src_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_ggml_src_head AND NOT _kggml_ggml_src_head STREQUAL KGGML_GGML_PINNED_COMMIT)
        message(
            FATAL_ERROR
            "${KGGML_DIFFUSION_GGML_SOURCE_DIR} is at ${_kggml_ggml_src_head} but the linked "
            "kggml-runtime was built from ${KGGML_GGML_PINNED_COMMIT} (ggml-impl.h must match)"
        )
    endif()
endif()
set(_kggml_ggml_shim "${CMAKE_CURRENT_BINARY_DIR}/sd-ggml-shim")
file(MAKE_DIRECTORY "${_kggml_ggml_shim}/include")
file(
    CONFIGURE
    OUTPUT "${_kggml_ggml_shim}/ggml/src/ggml-impl.h"
    CONTENT
        "// Generated by kggml-diffusion/native/CMakeLists.txt: stable-diffusion.cpp's \"../ggml/src/ggml-impl.h\" -> the
// :kggml-runtime ggml it links against.
#pragma once
#include \"${KGGML_DIFFUSION_GGML_SOURCE_DIR}/src/ggml-impl.h\"
"
)
# ggml v1.0.0+ unified ggml_mul_mat_set_prec() and ggml_flash_attn_ext_set_prec() into ggml_prec_set_acc().
# stable-diffusion.cpp 3b4d26f (the last commit targeting upstream ggml rather than leejet/ggml's fork) still calls
# the older helper names; a static inline shim keeps it building cleanly against the shared runtime ggml without
# patching the submodule or emitting any symbols.
file(
    CONFIGURE
    OUTPUT "${_kggml_ggml_shim}/sd_ggml_compat.h"
    CONTENT
        "// Generated by kggml-diffusion/native/CMakeLists.txt: ggml v1.1+ compatibility shim for stable-diffusion.cpp 3b4d26f.
#pragma once
#include \"ggml.h\"
static inline void ggml_mul_mat_set_prec(struct ggml_tensor * a, enum ggml_prec prec) {
    ggml_prec_set_acc(a, prec);
}
static inline void ggml_flash_attn_ext_set_prec(struct ggml_tensor * a, enum ggml_prec prec) {
    ggml_prec_set_acc(a, prec);
}
// #276: every tensor-buffer allocation throws instead of returning a NULL buffer upstream may not check
// (src/tensor_alloc.hpp). ggml-alloc.h is included first, so its declaration is not renamed.
#include \"${CMAKE_CURRENT_SOURCE_DIR}/src/tensor_alloc.hpp\"
#define ggml_backend_alloc_ctx_tensors(ctx, backend) \\
    ::kggml::diffusion::tensor_alloc::alloc_ctx_tensors((ctx), (backend))
"
)
# Android (issue #159): the runtime ships the ggml CPU backend as runtime-loaded modules (KGGML_CPU_BACKEND_DL), so
# kggml::ggml does not link it and the ggml-cpu.h functions stable-diffusion.cpp calls directly (ggml_backend_cpu_init,
# ggml_backend_is_cpu, ggml_backend_cpu_set_n_threads, ggml_cpu_has_*) are not linkable. This shim includes ggml-cpu.h
# once (its declarations stay intact) and then maps every such call onto the backend registry, which reaches the CPU
# module the runtime registered. iOS (issue #161, KGGML_CPU_STATIC_VARIANTS) uses the same shim: the CPU backend is
# linked there, but the direct calls would reach the ARMv8.0 baseline instead of the variant the runtime registered.
if(KGGML_CPU_BACKEND_DL OR KGGML_CPU_STATIC_VARIANTS)
    set(_kggml_cpu_has "")
    foreach(
        _feat
        SSE3
        SSSE3
        AVX
        AVX_VNNI
        AVX2
        BMI2
        F16C
        FMA
        AVX512
        AVX512_VBMI
        AVX512_VNNI
        AVX512_BF16
        AMX_INT8
        NEON
        ARM_FMA
        FP16_VA
        DOTPROD
        MATMUL_INT8
        SVE
        SME
        SME2
        RISCV_V
        VSX
        VXE
        WASM_SIMD
        LLAMAFILE
    )
        string(TOLOWER "${_feat}" _feat_lower)
        string(APPEND _kggml_cpu_has "#define ggml_cpu_has_${_feat_lower}() kggml_sd_cpu_has(\"${_feat}\")\n")
    endforeach()
    file(
        CONFIGURE
        OUTPUT "${_kggml_ggml_shim}/sd_ggml_cpu_dl.h"
        CONTENT
            "// Generated by kggml-diffusion/native/CMakeLists.txt: ggml-cpu.h calls of stable-diffusion.cpp -> the backend registry
// (the runtime registers the CPU backend module (issue #159) or CPU variant (issue #161) it chose for this CPU).
#pragma once
#include \"ggml-backend.h\"
#include \"ggml-cpu.h\"
#include <cstring>

static inline ggml_backend_reg_t kggml_sd_cpu_reg() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
}
static inline ggml_backend_t kggml_sd_cpu_init() {
    return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}
static inline bool kggml_sd_is_cpu(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    return dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}
static inline void kggml_sd_cpu_set_n_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_reg_t reg = kggml_sd_cpu_reg();
    auto fn = reg != nullptr ? reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, \"ggml_backend_set_n_threads\")) : nullptr;
    if (fn != nullptr) fn(backend, n_threads);
}
static inline int kggml_sd_cpu_has(const char * feature) {
    ggml_backend_reg_t reg = kggml_sd_cpu_reg();
    auto fn = reg != nullptr ? reinterpret_cast<ggml_backend_get_features_t>(
        ggml_backend_reg_get_proc_address(reg, \"ggml_backend_get_features\")) : nullptr;
    for (ggml_backend_feature * f = fn != nullptr ? fn(reg) : nullptr; f != nullptr && f->name != nullptr; ++f) {
        if (std::strcmp(f->name, feature) == 0) return 1;
    }
    return 0;
}

#define ggml_backend_cpu_init() kggml_sd_cpu_init()
#define ggml_backend_is_cpu(backend) kggml_sd_is_cpu(backend)
#define ggml_backend_cpu_set_n_threads(backend, n_threads) kggml_sd_cpu_set_n_threads(backend, n_threads)
${_kggml_cpu_has}"
    )
    set(_kggml_sd_force_includes "${_kggml_ggml_shim}/sd_ggml_compat.h" "${_kggml_ggml_shim}/sd_ggml_cpu_dl.h")
else()
    set(_kggml_sd_force_includes "${_kggml_ggml_shim}/sd_ggml_compat.h")
endif()
if(MSVC)
    set_source_files_properties(${_kggml_sd_src} PROPERTIES COMPILE_OPTIONS "/FI${_kggml_ggml_shim}/sd_ggml_compat.h")
else()
    list(TRANSFORM _kggml_sd_force_includes PREPEND "-include;")
    # Third-party warnings of the pinned stable-diffusion.cpp (#197), silenced on its own sources only (never on
    # Kggml's: _kggml_own_sources keeps -Wall -Wextra -Wpedantic below). The pin cannot move (every newer commit
    # targets leejet's ggml fork, not upstream ggml), and patching ~25 sites spread over seven headers that the sources
    # include relative to themselves would mean shadowing most of src/, so these are scoped suppressions
    # (README.md, "Compiler warnings"):
    # - clang's -Winconsistent-missing-override: upstream marks some virtual overrides `override` and not others
    #   (GGMLBlock::forward, get_desc, init_params, ...). Harmless: the functions do override.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND _kggml_sd_force_includes "-Wno-inconsistent-missing-override")
    endif()
    set_source_files_properties(${_kggml_sd_src} PROPERTIES COMPILE_OPTIONS "${_kggml_sd_force_includes}")
    # - -Wdeprecated-declarations in src/util.cpp only: utf8_to_utf32() / utf32_to_utf8() use std::wstring_convert
    #   with std::codecvt_utf8<char32_t> (deprecated in C++17, still provided by libc++ / libstdc++). MSVC gets the same
    #   via _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING below.
    set_property(
        SOURCE "${KGGML_DIFFUSION_SOURCE_DIR}/src/util.cpp"
        APPEND
        PROPERTY COMPILE_OPTIONS "-Wno-deprecated-declarations"
    )
endif()
# thirdparty/miniz.h (via zip.c) picks its large-file I/O by platform and emits a `#pragma message` when it falls back
# to plain fopen / ftello / fseeko (#197):
# - glibc: _LARGEFILE64_SOURCE selects miniz's fopen64 / ftello64 path (what miniz's own docs ask for); no message.
# - Android: bionic declares no __USE_LARGEFILE64, so miniz always takes the fallback. Every shipped ABI (arm64-v8a,
#   x86_64) is LP64 with a 64-bit off_t, so that path does support large files; the informational message is
#   silenced on zip.c only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_property(SOURCE ${_kggml_sd_zip_src} APPEND PROPERTY COMPILE_DEFINITIONS _LARGEFILE64_SOURCE=1)
elseif(ANDROID)
    set_property(SOURCE ${_kggml_sd_zip_src} APPEND PROPERTY COMPILE_OPTIONS "-Wno-#pragma-messages")
endif()

# Apple static distribution (issue #285): next to the runtime's Apple static layout (KGGML_RUNTIME_MONOLITHIC on
# Apple) the engine is a static library, prelinked into ONE object (libkggml_diffusion.a) with ggml left unresolved: the
# Kotlin/Native final link resolves it against the runtime's libkggml_runtime.a, the single ggml of the app.
if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_diffusion_library_type STATIC)
else()
    set(_kggml_diffusion_library_type SHARED)
endif()
add_library(
    kggml_diffusion
    ${_kggml_diffusion_library_type}
    ${_kggml_own_sources}
    ${_kggml_sd_src}
    ${_kggml_sd_zip_src}
)
add_library(kggml::diffusion ALIAS kggml_diffusion)

target_include_directories(
    kggml_diffusion
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${KGGML_SHARED_INCLUDE_DIR} # kggml/ffi_guard.hpp (internal, never installed)
        ${_kggml_ggml_shim}/include
)
# Upstream headers are third-party: SYSTEM keeps KGGML_WARNING_FLAGS / KGGML_WERROR on Kggml's own code (issue #204).
target_include_directories(
    kggml_diffusion
    SYSTEM
    PUBLIC $<BUILD_INTERFACE:${KGGML_DIFFUSION_SOURCE_DIR}/include>
    PRIVATE ${KGGML_DIFFUSION_SOURCE_DIR}/src ${KGGML_DIFFUSION_SOURCE_DIR} ${KGGML_DIFFUSION_SOURCE_DIR}/thirdparty
)

target_compile_definitions(
    kggml_diffusion
    PRIVATE
        KGGML_DIFFUSION_BUILD
        SD_BUILD_DLL
        KGGML_DIFFUSION_VERSION_STRING="${PROJECT_VERSION}"
        KGGML_DIFFUSION_UPSTREAM_VERSION="${KGGML_DIFFUSION_UPSTREAM_VERSION}"
        KGGML_DIFFUSION_UPSTREAM_COMMIT="${KGGML_DIFFUSION_UPSTREAM_COMMIT}"
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${WIN32}>:_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING>
        $<$<BOOL:${KGGML_DIFFUSION_TEST_HOOKS}>:KGGML_DIFFUSION_TEST_HOOKS=1>
    PUBLIC KGGML_DIFFUSION_SHARED SD_BUILD_SHARED_LIB
) # SD_API = dllexport here (SD_BUILD_DLL), dllimport for consumers on Windows

# Upstream bakes `git describe` / short SHA into sd_version() / sd_commit(); use the recorded pin instead so the
# result does not depend on the checkout (shallow CI clones, source tarballs).
string(SUBSTRING "${KGGML_DIFFUSION_UPSTREAM_COMMIT}" 0 7 _kggml_sd_short_commit)
set_property(
    SOURCE "${KGGML_DIFFUSION_SOURCE_DIR}/src/version.cpp"
    APPEND
    PROPERTY
        COMPILE_DEFINITIONS
            SDCPP_BUILD_COMMIT=${_kggml_sd_short_commit}
            SDCPP_BUILD_VERSION=${KGGML_DIFFUSION_UPSTREAM_VERSION}
)

# Exported: the kggml_diffusion_* C ABI and stable-diffusion.cpp's own SD_API. Everything else stays hidden.
set_target_properties(
    kggml_diffusion
    PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        EXPORT_NAME diffusion
)

if(NOT ANDROID)
    set_target_properties(kggml_diffusion PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

# Warnings for Kggml's own sources only; upstream stable-diffusion.cpp is compiled with its defaults.
if(MSVC)
    # Abort unwinds a private C++ exception from the progress callback through stable-diffusion.cpp's C++ frames up
    # to kggml_diffusion_generate(), passing generate_image(), which is declared extern "C". /EHsc lets MSVC assume
    # extern "C" functions never throw (and drop the handler), so use /EHs /EHc- for the whole library.
    target_compile_options(kggml_diffusion PRIVATE /EHs /EHc- /utf-8 /bigobj)
endif()
set_source_files_properties(${_kggml_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")

# Dynamic linkage only: NEEDED / LC_LOAD_DYLIB on libggml(+base, cpu, ...) and libkggml_runtime. In the Apple static
# layout (iOS, macOS Kotlin/Native) this only carries the usage requirements: ggml stays unresolved in the prelinked archive.
# kggml::runtime also carries GGML_MAX_NAME=128.
target_link_libraries(kggml_diffusion PUBLIC kggml::runtime kggml::ggml PRIVATE Threads::Threads)

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    kggml_apple_static_prelink(kggml_diffusion kggml_diffusion) # -> ${CMAKE_BINARY_DIR}/apple-static/libkggml_diffusion.a
endif()

# ---------------------------------------------------------------------------------------------------------
# Install + exported CMake package (kggml-diffusion-config.cmake -> kggml::diffusion)
# ---------------------------------------------------------------------------------------------------------

include(CMakePackageConfigHelpers)
set(KGGML_DIFFUSION_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/kggml-diffusion")

install(
    TARGETS kggml_diffusion
    EXPORT kggmlDiffusionTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    FILES
        include/kggml_diffusion.h
        include/kggml_diffusion_vocab.h
        include/kggml_diffusion_vocab_addons.h
        "${KGGML_DIFFUSION_SOURCE_DIR}/include/stable-diffusion.h"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    EXPORT kggmlDiffusionTargets
    NAMESPACE kggml::
    FILE kggml-diffusion-targets.cmake
    DESTINATION ${KGGML_DIFFUSION_CMAKE_DIR}
)
configure_package_config_file(
    cmake/kggml-diffusion-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-diffusion-config.cmake"
    INSTALL_DESTINATION ${KGGML_DIFFUSION_CMAKE_DIR}
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-diffusion-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-diffusion-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-diffusion-config-version.cmake"
    DESTINATION ${KGGML_DIFFUSION_CMAKE_DIR}
)
export(EXPORT kggmlDiffusionTargets NAMESPACE kggml:: FILE "${CMAKE_CURRENT_BINARY_DIR}/kggml-diffusion-targets.cmake")

# ---------------------------------------------------------------------------------------------------------
# kggml_diffusion_jni: JNI bridge for the Kotlin DiffusionEngine on Android + JVM Desktop (not used in the Apple static
# slices for iOS and macOS Kotlin/Native, which call the C ABI directly through cinterop). Links kggml_diffusion dynamically.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_DIFFUSION_JNI_INCLUDE_DIRS "")
if(ANDROID)
    set(_kggml_diffusion_jni_default ON) # jni.h ships in the NDK sysroot
elseif((APPLE AND KGGML_RUNTIME_MONOLITHIC) OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_diffusion_jni_default OFF)
else()
    # Only the headers are needed (the JVM provides the symbols at load time).
    find_package(JNI QUIET)
    if(JAVA_INCLUDE_PATH AND JAVA_INCLUDE_PATH2)
        set(_kggml_diffusion_jni_default ON)
        set(KGGML_DIFFUSION_JNI_INCLUDE_DIRS "${JAVA_INCLUDE_PATH}" "${JAVA_INCLUDE_PATH2}")
    else()
        set(_kggml_diffusion_jni_default OFF)
    endif()
endif()
option(
    KGGML_DIFFUSION_BUILD_JNI
    "kggml-diffusion: build the kggml_diffusion_jni JNI bridge (Android / JVM Desktop)"
    ${_kggml_diffusion_jni_default}
)

if(KGGML_DIFFUSION_BUILD_JNI)
    if(NOT ANDROID AND NOT KGGML_DIFFUSION_JNI_INCLUDE_DIRS)
        message(FATAL_ERROR "KGGML_DIFFUSION_BUILD_JNI=ON but JNI headers were not found (set JAVA_HOME)")
    endif()
    add_library(kggml_diffusion_jni SHARED jni/kggml_diffusion_jni.cpp)
    target_include_directories(
        kggml_diffusion_jni
        PRIVATE ${KGGML_DIFFUSION_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_diffusion_jni PRIVATE kggml_diffusion kggml::runtime)
    target_compile_definitions(
        kggml_diffusion_jni
        PRIVATE $<$<BOOL:${KGGML_DIFFUSION_TEST_HOOKS}>:KGGML_DIFFUSION_TEST_HOOKS=1>
    )
    # Exports only the Java_* entry points. Unversioned (loaded by file name from Java), like on Android.
    set_target_properties(
        kggml_diffusion_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        # ELF: hidden visibility does not cover std:: template instantiations, so an explicit version script keeps
        # every non-JNI symbol local.
        set(_kggml_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_diffusion_jni.map")
        target_link_options(kggml_diffusion_jni PRIVATE "LINKER:--version-script=${_kggml_jni_map}")
        set_property(TARGET kggml_diffusion_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_diffusion_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_diffusion_jni)
    # Installed next to kggml_diffusion but not part of the exported CMake package (private to the Kotlin bindings).
    install(
        TARGETS kggml_diffusion_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# The tokenizer add-ons (#450): kggml_diffusion_vocab_<name> holds one vocabulary as static data (upstream's
# generated tokenizers/vocab/<header>) and exports one accessor (kggml_diffusion_vocab.h); it links nothing, not even
# the engine. kggml_diffusion_vocab_<name>_jni hands the data's address to the Kotlin add-on, which registers it with
# the engine (kggml_diffusion_register_vocab()). Same library type as the engine: SHARED, or STATIC (prelinked) in the
# Apple static layout.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_DIFFUSION_VOCAB_ADDONS t5 umt5 qwen mistral)
foreach(_vocab IN LISTS KGGML_DIFFUSION_VOCAB_ADDONS)
    set(_target kggml_diffusion_vocab_${_vocab})
    add_library(${_target} ${_kggml_diffusion_library_type} src/vocab_addon/${_target}.cpp)
    add_library(kggml::diffusion_vocab_${_vocab} ALIAS ${_target})
    target_include_directories(
        ${_target}
        PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    # The generated vocabulary headers are third-party data.
    target_include_directories(${_target} SYSTEM PRIVATE ${KGGML_DIFFUSION_SOURCE_DIR}/src)
    target_compile_definitions(${_target} PRIVATE KGGML_DIFFUSION_VOCAB_ADDON_BUILD)
    set_target_properties(
        ${_target}
        PROPERTIES
            C_VISIBILITY_PRESET hidden
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            EXPORT_NAME diffusion_vocab_${_vocab}
    )
    if(NOT ANDROID)
        set_target_properties(${_target} PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
    endif()
    if(MSVC)
        target_compile_options(${_target} PRIVATE /utf-8 /bigobj)
    elseif(KGGML_HARDENING)
        # A data library has no stack buffer, so -fstack-protector-strong instruments nothing and the hardening audit
        # (every shipped library imports __stack_chk_fail) would fail: protect every function instead (one accessor).
        target_compile_options(${_target} PRIVATE -fstack-protector-all)
    endif()
    kggml_target_warnings(${_target})
    if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
        kggml_apple_static_prelink(${_target} ${_target}) # -> ${CMAKE_BINARY_DIR}/apple-static/lib<target>.a
    endif()
    install(
        TARGETS ${_target}
        EXPORT kggmlDiffusionTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )

    if(KGGML_DIFFUSION_BUILD_JNI)
        add_library(${_target}_jni SHARED jni/${_target}_jni.cpp)
        target_include_directories(${_target}_jni PRIVATE ${KGGML_DIFFUSION_JNI_INCLUDE_DIRS})
        target_link_libraries(${_target}_jni PRIVATE ${_target})
        set_target_properties(
            ${_target}_jni
            PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
        )
        if(NOT APPLE AND NOT WIN32)
            set(_kggml_vocab_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/${_target}_jni.map")
            target_link_options(${_target}_jni PRIVATE "LINKER:--version-script=${_kggml_vocab_jni_map}")
            set_property(TARGET ${_target}_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_vocab_jni_map}")
        endif()
        if(NOT MSVC AND KGGML_HARDENING)
            target_compile_options(${_target}_jni PRIVATE -fstack-protector-all) # as for the data library above
        endif()
        kggml_target_warnings(${_target}_jni)
        install(
            TARGETS ${_target}_jni
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        )
    endif()
endforeach()

# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------

if(KGGML_DIFFUSION_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(
    STATUS
    "kggml-diffusion: ${PROJECT_VERSION}, stable-diffusion.cpp ${KGGML_DIFFUSION_UPSTREAM_VERSION} @ ${KGGML_DIFFUSION_UPSTREAM_COMMIT}"
)
message(
    STATUS
    "kggml-diffusion: jni=${KGGML_DIFFUSION_BUILD_JNI} tests=${KGGML_DIFFUSION_BUILD_TESTS} hooks=${KGGML_DIFFUSION_TEST_HOOKS}"
)
