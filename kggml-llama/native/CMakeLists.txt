# Kggml llama.cpp engine (:kggml-llama native layer) and its multimodal add-on (:kggml-llama-multimodal, #450).
#
# Builds two shared libraries (for Apple Kotlin/Native prelinked static archives, issue #285) from the pinned llama.cpp
# sources (git submodule third_party/llama.cpp):
# - kggml_llama (libkggml_llama.a on Apple): src/ = libllama and from common/ only the Jinja chat template engine
#   common/jinja/ with its helpers common/json.cpp and common/unicode.cpp (issue #289), plus the Kggml C ABI wrapper
#   (include/kggml_llama.h): model / context lifecycle, backend selection, abort plumbing, KV-cache state
#   serialization, GBNF grammar samplers, embeddings, chat templates and FFI error mapping.
# - kggml_llama_mtmd (libkggml_llama_mtmd.a): tools/mtmd/ = libmtmd plus its wrapper (include/kggml_llama_mtmd.h,
#   src/mtmd/): in-memory multimodal evaluation. It links kggml_llama for llama.cpp and reaches the engine's objects
#   through its add-on interface (src/kggml_llama_addon.h); an app that does not use images never ships it.
#
# ggml is NOT built here. The library links the shared ggml of :kggml-runtime dynamically, found through the
# runtime's CMake package (build tree or install prefix):
#
#   cmake -S kggml-llama/native -B build/native-llama -Dkggml-runtime_DIR=<repo>/build/native
#
# llama.cpp's vendored ggml/ copy, the rest of its common/ helpers (common.cpp, chat.cpp, sampling, logging, ...) and
# its own CMakeLists.txt are never used, so the binary cannot contain a second set of ggml symbols (audited by
# scripts/ci/audit-llama-linkage.sh, which also checks that the Jinja / JSON code stays hidden).

cmake_minimum_required(VERSION 3.24)

include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-version.cmake") # KGGML_VERSION

project(kggml_llama VERSION ${KGGML_VERSION} DESCRIPTION "Kggml llama.cpp + libmtmd engine" LANGUAGES C CXX)

# MSVC STL mutex guard (issue #65), Android 16 KB pages + unversioned sonames, C++17, PIC, default build type,
# GNUInstallDirs, install RPATH and output directories: shared with every Kggml native project (issue #137).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake") # shared build settings

# Exact upstream llama.cpp pin (release tag b12816, matching ggml v1.1.1, the :kggml-runtime pin).
# libmtmd is built from the same commit (tools/mtmd). Keep in sync with the submodule gitlink and NOTICE.
set(KGGML_LLAMA_UPSTREAM_COMMIT "7b74cb92d67384373e87512f4ffd2dbef756b944")
set(KGGML_LLAMA_UPSTREAM_VERSION "b12816")
set(KGGML_LLAMA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")

if(NOT EXISTS "${KGGML_LLAMA_SOURCE_DIR}/src/llama.cpp" OR NOT EXISTS "${KGGML_LLAMA_SOURCE_DIR}/tools/mtmd/mtmd.cpp")
    message(
        FATAL_ERROR
        "llama.cpp sources not found at ${KGGML_LLAMA_SOURCE_DIR}.\n"
        "Run: git submodule update --init --recursive"
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------

include(CMakeDependentOption)

option(KGGML_LLAMA_BUILD_TESTS "kggml-llama: build the GoogleTest/CTest suite" OFF)
cmake_dependent_option(
    KGGML_LLAMA_TEST_HOOKS
    "kggml-llama: compile test hooks into kggml_llama (never ship)"
    ON
    "KGGML_LLAMA_BUILD_TESTS"
    OFF
)
# libFuzzer builds of the fuzz targets in tests/fuzz (scripts/ci/native-sanitizers.sh fuzz; issue #204): every target
# of this project is instrumented for libFuzzer's coverage feedback. Combine with KGGML_SANITIZE=address,undefined
# (the *-asan presets) and a Clang ASan :kggml-runtime build.
option(KGGML_LLAMA_FUZZ "kggml-llama: build tests/fuzz as libFuzzer targets (Clang only, needs the tests)" OFF)
if(KGGML_LLAMA_FUZZ)
    if(NOT KGGML_LLAMA_BUILD_TESTS OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR MSVC)
        message(FATAL_ERROR "KGGML_LLAMA_FUZZ=ON needs KGGML_LLAMA_BUILD_TESTS=ON and Clang (libFuzzer)")
    endif()
    add_compile_options(-fsanitize=fuzzer-no-link)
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
foreach(
    _t
    ggml
    ggml-base
    ggml-cpu
    llama
    mtmd
)
    if(TARGET ${_t})
        message(
            FATAL_ERROR
            "A local '${_t}' target exists: kggml-llama must link the runtime's shared ggml only "
            "and compile llama.cpp / libmtmd into kggml_llama itself"
        )
    endif()
endforeach()

if(NOT DEFINED KGGML_RUNTIME_MONOLITHIC)
    set(KGGML_RUNTIME_MONOLITHIC OFF)
endif()
message(
    STATUS
    "kggml-llama: using kggml-runtime from ${kggml-runtime_DIR} (monolithic=${KGGML_RUNTIME_MONOLITHIC}, "
    "ggml ${KGGML_GGML_PINNED_VERSION} @ ${KGGML_GGML_PINNED_COMMIT})"
)

# Warn when the checked-out submodule does not match the pin recorded above / in NOTICE.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${KGGML_LLAMA_SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${KGGML_LLAMA_SOURCE_DIR}"
        OUTPUT_VARIABLE _kggml_llama_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_kggml_llama_head AND NOT _kggml_llama_head STREQUAL KGGML_LLAMA_UPSTREAM_COMMIT)
        message(
            WARNING
            "third_party/llama.cpp is at ${_kggml_llama_head}, expected pinned ${KGGML_LLAMA_UPSTREAM_COMMIT}. "
            "Run: git submodule update --init --recursive"
        )
    endif()
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_llama shared library = libllama + Kggml C ABI (libmtmd: the kggml_llama_mtmd add-on below)
# ---------------------------------------------------------------------------------------------------------

# libllama: every translation unit of upstream src/CMakeLists.txt (src/*.cpp + src/models/*.cpp; verified equal
# to the upstream list at the pinned commit). libmtmd: the library sources of upstream tools/mtmd/CMakeLists.txt
# (the CLI / debug executables and ffmpeg video helper are not built).
file(
    GLOB _kggml_llama_src
    CONFIGURE_DEPENDS
    "${KGGML_LLAMA_SOURCE_DIR}/src/*.cpp"
    "${KGGML_LLAMA_SOURCE_DIR}/src/models/*.cpp"
)
set(_kggml_mtmd_dir "${KGGML_LLAMA_SOURCE_DIR}/tools/mtmd")
file(GLOB _kggml_mtmd_models CONFIGURE_DEPENDS "${_kggml_mtmd_dir}/models/*.cpp")
set(_kggml_mtmd_src
    "${_kggml_mtmd_dir}/mtmd.cpp"
    "${_kggml_mtmd_dir}/mtmd-audio.cpp"
    "${_kggml_mtmd_dir}/mtmd-image.cpp"
    "${_kggml_mtmd_dir}/mtmd-helper.cpp"
    "${_kggml_mtmd_dir}/mtmd-helper-gen.cpp"
    "${_kggml_mtmd_dir}/mtmd-model.cpp"
    "${_kggml_mtmd_dir}/mtmd-subcontext.cpp"
    "${_kggml_mtmd_dir}/mtmd-graph.cpp"
    "${KGGML_LLAMA_SOURCE_DIR}/vendor/hash/hash.cpp"
    "${KGGML_LLAMA_SOURCE_DIR}/vendor/hash/sha256/sha256.c"
    ${_kggml_mtmd_models}
)

# Upstream src/llama.cpp includes the configured llama-version.h (from src/llama-version.h.in).
set(LLAMA_VERSION "${KGGML_LLAMA_UPSTREAM_VERSION}")
string(SUBSTRING "${KGGML_LLAMA_UPSTREAM_COMMIT}" 0 9 LLAMA_BUILD_COMMIT)
configure_file("${KGGML_LLAMA_SOURCE_DIR}/src/llama-version.h.in" "${CMAKE_CURRENT_BINARY_DIR}/llama-version.h" @ONLY)

# UBSan builds (KGGML_SANITIZE, the llama fuzz targets of #204): two upstream files memcpy() zero bytes into an empty
# std::vector's data(), i.e. memcpy(NULL, p, 0): llama_io_read_host::read (src/llama-context.cpp) for a zero-length
# string field of a restored KV-cache state, and the mtmd_bitmap constructor (tools/mtmd/mtmd.cpp) for a decoded image
# with a zero width or height (which mtmd_bridge.cpp then rejects). Harmless, but UBSan's nonnull-attribute check
# aborts on it under -fno-sanitize-recover, and runtime suppressions are never consulted then. That one check is off
# for those two upstream files in sanitizer builds only; release builds are unchanged.
# (APPEND: the mtmd sources also get a warning option below, appended too.)
if(KGGML_SANITIZE MATCHES "undefined")
    set_property(
        SOURCE "${KGGML_LLAMA_SOURCE_DIR}/src/llama-context.cpp" "${KGGML_LLAMA_SOURCE_DIR}/tools/mtmd/mtmd.cpp"
        APPEND
        PROPERTY COMPILE_OPTIONS -fno-sanitize=nonnull-attribute
    )
endif()

# UBSan builds (#298, fuzz_sampler): llama_token_data_array_partial_sort (src/llama-sampler.cpp) buckets every
# candidate with int(bucket_scale * logit + bucket_inter) before clamping the bucket, so a -INFINITY logit (a grammar's
# or a logit bias's ban) or a huge one (a large bias or penalty) is an out-of-range float-to-int conversion once a
# top-p / typical / mirostat sort covers more than 128 candidates. The clamp makes the result the first or last bucket
# on every supported CPU, but UBSan's float-cast-overflow check aborts under -fno-sanitize-recover. That one check is
# off for that upstream file in sanitizer builds only; release builds are unchanged.
if(KGGML_SANITIZE MATCHES "undefined")
    set_property(
        SOURCE "${KGGML_LLAMA_SOURCE_DIR}/src/llama-sampler.cpp"
        APPEND
        PROPERTY COMPILE_OPTIONS -fno-sanitize=float-cast-overflow
    )
endif()

# #276: libmtmd's projector loader (tools/mtmd/mtmd-model.cpp) hands an unchecked
# ggml_backend_alloc_ctx_tensors_from_buft() result to ggml_backend_buffer_set_usage(), whose GGML_ASSERT(buffer) ends
# the process when a GPU refuses the projector weights. src/mtmd/mtmd_alloc_shim.h, force-included into that one source,
# routes the call through src/mtmd/projector_alloc.cpp, which throws instead (libmtmd's own load-failure path) and records
# the failure for kggml_llama_mtmd_init(). The submodule stays pristine. The call must appear exactly once: a llama.cpp
# bump that changes it fails here instead of silently shipping an unguarded loader.
set(_kggml_mtmd_model_src "${_kggml_mtmd_dir}/mtmd-model.cpp")
file(READ "${_kggml_mtmd_model_src}" _kggml_mtmd_model_text)
string(REGEX MATCHALL "ggml_backend_alloc_ctx_tensors_from_buft\\(" _kggml_mtmd_allocs "${_kggml_mtmd_model_text}")
list(LENGTH _kggml_mtmd_allocs _kggml_mtmd_alloc_count)
if(NOT _kggml_mtmd_alloc_count EQUAL 1)
    message(
        FATAL_ERROR
        "kggml #276: tools/mtmd/mtmd-model.cpp has ${_kggml_mtmd_alloc_count} ggml_backend_alloc_ctx_tensors_from_buft() "
        "calls, expected 1; llama.cpp changed, review kggml-llama/native/src/mtmd/mtmd_alloc_shim.h"
    )
endif()
set(_kggml_mtmd_alloc_shim "${CMAKE_CURRENT_SOURCE_DIR}/src/mtmd/mtmd_alloc_shim.h")
if(MSVC)
    set_property(SOURCE "${_kggml_mtmd_model_src}" APPEND PROPERTY COMPILE_OPTIONS "/FI${_kggml_mtmd_alloc_shim}")
else()
    set_property(SOURCE "${_kggml_mtmd_model_src}" APPEND PROPERTY COMPILE_OPTIONS -include "${_kggml_mtmd_alloc_shim}")
endif()
set_property(SOURCE "${_kggml_mtmd_model_src}" APPEND PROPERTY OBJECT_DEPENDS "${_kggml_mtmd_alloc_shim}")

# Chat templates (issue #289): llama.cpp's Jinja engine and its three helpers, the only common/ sources built (verified
# against the jinja/ entries of upstream common/CMakeLists.txt at the pinned commit; json.cpp wraps the vendored
# nlohmann/json 3.12.0, whose JSON_ASSERT is GGML_ASSERT, so it needs ggml.h and ggml_abort from the runtime).
# They are an OBJECT library with their own include order: common/jinja/lexer.cpp and value.cpp include "unicode.h",
# which must be common/unicode.h, while libllama's src/ (first on kggml_llama's include path) has a different
# unicode.h. Compiled with upstream's defaults (no Kggml warning flags), hidden like the rest of kggml_llama; the
# objects go into kggml_llama.
# runtime.cpp, value.cpp and chat-tts-norm.cpp are compiled from copies patched at configure time so the engine charges the execution
# budget of src/jinja_budget.hpp (issue #335: loops and value sizes of untrusted templates are bounded).
set(_kggml_common_dir "${KGGML_LLAMA_SOURCE_DIR}/common")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-jinja-patch.cmake")
set(_kggml_jinja_patched_dir "${CMAKE_CURRENT_BINARY_DIR}/kggml-jinja-patched")
kggml_patch_jinja("${_kggml_common_dir}/jinja" "${_kggml_jinja_patched_dir}")
kggml_patch_tts_norm("${_kggml_common_dir}" "${_kggml_jinja_patched_dir}")
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${_kggml_common_dir}/jinja/runtime.cpp"
            "${_kggml_common_dir}/jinja/value.cpp"
            "${_kggml_common_dir}/chat-tts-norm.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-jinja-patch.cmake"
)
set(_kggml_chat_src
    "${_kggml_common_dir}/jinja/lexer.cpp"
    "${_kggml_common_dir}/jinja/parser.cpp"
    "${_kggml_jinja_patched_dir}/runtime.cpp"
    "${_kggml_jinja_patched_dir}/value.cpp"
    "${_kggml_common_dir}/jinja/string.cpp"
    "${_kggml_common_dir}/jinja/caps.cpp"
    "${_kggml_common_dir}/json.cpp"
    "${_kggml_common_dir}/unicode.cpp"
    # Text normalisation functions of "tts" templates (#414, src/tts_prompt.cpp), patched like the two above.
    "${_kggml_jinja_patched_dir}/chat-tts-norm.cpp"
)
add_library(kggml_llama_chat OBJECT ${_kggml_chat_src})
target_include_directories(kggml_llama_chat SYSTEM PRIVATE ${_kggml_common_dir} ${KGGML_LLAMA_SOURCE_DIR}/vendor)
# src/jinja_budget.hpp for the patched runtime.cpp / value.cpp.
target_include_directories(kggml_llama_chat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(kggml_llama_chat PRIVATE $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>)
# ggml.h only (usage requirements of the imported target; an OBJECT library links nothing).
target_link_libraries(kggml_llama_chat PRIVATE kggml::ggml)
set_target_properties(
    kggml_llama_chat
    PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
)
if(MSVC)
    target_compile_options(kggml_llama_chat PRIVATE /EHsc /utf-8 /bigobj)
endif()

set(_kggml_own_sources
    src/kggml_llama.cpp
    src/addon.cpp
    src/compute_lock.cpp
    src/errors.cpp
    src/chat_template.cpp
    src/tts_prompt.cpp
    src/lora.cpp
    src/model_source.cpp
    src/rerank.cpp
    src/speculative.cpp
    src/jinja_budget.cpp
)

# Apple static distribution (issue #285): next to the runtime's Apple static layout (KGGML_RUNTIME_MONOLITHIC on
# Apple) the engine is a static library, prelinked into ONE object (libkggml_llama.a) with ggml left unresolved: the
# Kotlin/Native final link resolves it against the runtime's libkggml_runtime.a, the single ggml of the app.
if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    set(_kggml_llama_library_type STATIC)
else()
    set(_kggml_llama_library_type SHARED)
endif()
add_library(
    kggml_llama
    ${_kggml_llama_library_type}
    ${_kggml_own_sources}
    ${_kggml_llama_src}
    $<TARGET_OBJECTS:kggml_llama_chat>
)
add_library(kggml::llama ALIAS kggml_llama)

target_include_directories(
    kggml_llama
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${KGGML_SHARED_INCLUDE_DIR} # kggml/ffi_guard.hpp (internal, never installed)
        ${CMAKE_CURRENT_BINARY_DIR}
)
# Upstream headers are third-party: SYSTEM keeps KGGML_WARNING_FLAGS / KGGML_WERROR on Kggml's own code (issue #204).
target_include_directories(
    kggml_llama
    SYSTEM
    PUBLIC $<BUILD_INTERFACE:${KGGML_LLAMA_SOURCE_DIR}/include>
    PRIVATE
        ${KGGML_LLAMA_SOURCE_DIR}/src
        ${KGGML_LLAMA_SOURCE_DIR}
        ${KGGML_LLAMA_SOURCE_DIR}/vendor
        ${_kggml_common_dir} # jinja/*.h and json.h for src/chat_template.cpp (after src/: see kggml_llama_chat)
)

target_compile_definitions(
    kggml_llama
    PRIVATE
        KGGML_LLAMA_BUILD
        LLAMA_BUILD
        KGGML_LLAMA_VERSION_STRING="${PROJECT_VERSION}"
        KGGML_LLAMA_UPSTREAM_VERSION="${KGGML_LLAMA_UPSTREAM_VERSION}"
        KGGML_LLAMA_UPSTREAM_COMMIT="${KGGML_LLAMA_UPSTREAM_COMMIT}"
        _USE_MATH_DEFINES
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>
    PUBLIC KGGML_LLAMA_SHARED LLAMA_SHARED
)

# Exported: the kggml_llama_* C ABI and llama.cpp's own LLAMA_API / MTMD_API. Everything else stays hidden.
set_target_properties(
    kggml_llama
    PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON EXPORT_NAME llama
)

if(NOT ANDROID)
    set_target_properties(kggml_llama PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

# Warnings for Kggml's own sources only; upstream llama.cpp is compiled with its defaults.
if(MSVC)
    target_compile_options(kggml_llama PRIVATE /EHsc /utf-8 /bigobj)
else()
endif()
set_source_files_properties(${_kggml_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")

# Dynamic linkage only: NEEDED / LC_LOAD_DYLIB on libggml(+base, cpu, ...) and libkggml_runtime. In the Apple static
# layout (iOS, macOS Kotlin/Native) this only carries the usage requirements: ggml stays unresolved in the prelinked archive.
target_link_libraries(kggml_llama PUBLIC kggml::runtime kggml::ggml PRIVATE Threads::Threads)

if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    kggml_apple_static_prelink(kggml_llama kggml_llama) # -> ${CMAKE_BINARY_DIR}/apple-static/libkggml_llama.a
endif()

# ---------------------------------------------------------------------------------------------------------
# Install + exported CMake package (kggml-llama-config.cmake -> kggml::llama)
# ---------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------
# kggml_llama_mtmd: the multimodal add-on (#450) = libmtmd + its Kggml C ABI (include/kggml_llama_mtmd.h and, for
# speech synthesis (#414), include/kggml_llama_mtmd_tts.h)
# ---------------------------------------------------------------------------------------------------------

# It links kggml_llama (llama.cpp's API, the add-on interface of src/kggml_llama_addon.h) and the runtime's ggml, so it
# holds no copy of either (scripts/ci/audit-llama-linkage.sh checks both libraries).
set(_kggml_mtmd_own_sources
    src/mtmd/mtmd_bridge.cpp
    src/mtmd/projector_alloc.cpp
    src/mtmd/tts.cpp
    src/mtmd/video.cpp
    src/mtmd/errors.cpp
)
add_library(kggml_llama_mtmd ${_kggml_llama_library_type} ${_kggml_mtmd_own_sources} ${_kggml_mtmd_src})
add_library(kggml::llama_mtmd ALIAS kggml_llama_mtmd)
target_include_directories(
    kggml_llama_mtmd
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/mtmd
        ${CMAKE_CURRENT_SOURCE_DIR}/src # kggml_llama_addon.h, kggml_llama_testing.h (fault values)
        ${KGGML_SHARED_INCLUDE_DIR} # kggml/ffi_guard.hpp (internal, never installed)
)
target_include_directories(
    kggml_llama_mtmd
    SYSTEM
    PUBLIC $<BUILD_INTERFACE:${_kggml_mtmd_dir}>
    PRIVATE ${KGGML_LLAMA_SOURCE_DIR} ${KGGML_LLAMA_SOURCE_DIR}/vendor ${KGGML_LLAMA_SOURCE_DIR}/vendor/hash
)
target_compile_definitions(
    kggml_llama_mtmd
    PRIVATE
        KGGML_LLAMA_MTMD_BUILD
        KGGML_LLAMA_MTMD_VERSION_STRING="${PROJECT_VERSION}"
        _USE_MATH_DEFINES
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_MTMD_TEST_HOOKS=1>
    PUBLIC KGGML_LLAMA_MTMD_SHARED
)
if(WIN32)
    # libmtmd's MTMD_API is dllexport with LLAMA_BUILD and dllimport with only LLAMA_SHARED (kggml_llama's interface):
    # its own definitions need the former. llama.cpp's functions they call still resolve through kggml_llama's import
    # library.
    set_property(SOURCE ${_kggml_mtmd_src} APPEND PROPERTY COMPILE_DEFINITIONS LLAMA_BUILD)
endif()
set_target_properties(
    kggml_llama_mtmd
    PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        EXPORT_NAME llama_mtmd
)
if(NOT ANDROID)
    set_target_properties(kggml_llama_mtmd PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()
if(MSVC)
    target_compile_options(kggml_llama_mtmd PRIVATE /EHsc /utf-8 /bigobj)
else()
    # Upstream sets this for stb_image.h / miniaudio.h (tools/mtmd/CMakeLists.txt).
    set_property(SOURCE ${_kggml_mtmd_src} APPEND PROPERTY COMPILE_OPTIONS -Wno-cast-qual)
endif()
set_source_files_properties(${_kggml_mtmd_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")
target_link_libraries(kggml_llama_mtmd PUBLIC kggml_llama kggml::runtime kggml::ggml PRIVATE Threads::Threads)
if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    # llama.cpp and the engine's add-on interface stay unresolved: the Kotlin/Native final link resolves them against
    # the :kggml-llama klib's libkggml_llama.a, as the engines' archives resolve ggml (#285).
    kggml_apple_static_prelink(kggml_llama_mtmd kggml_llama_mtmd) # -> apple-static/libkggml_llama_mtmd.a
endif()

# ---------------------------------------------------------------------------------------------------------
# kggml_llama_agent: the agent add-on (#407) = llama.cpp's chat layer (common/chat*.cpp: templates rendered as
# llama-server renders them, the per-model reply parsers separating reasoning from content) + its Kggml C ABI
# (include/kggml_llama_agent.h, src/agent/)
# ---------------------------------------------------------------------------------------------------------

# It links kggml_llama for llama.cpp's API and the add-on interface. common.cpp / sampling.cpp / log.cpp are not built
# (common.cpp reaches into libllama's internals): src/agent/common_shim.cpp defines the few helpers the chat layer uses.
# The Jinja engine (with json.cpp, unicode.cpp and the budget of #335) is compiled again, hidden: the chat layer drives
# it directly, and C++ objects cannot cross the engine library's C ABI portably (no dllexport on Windows, typeinfo
# identity on libc++). Unreferenced sections are dropped at link time.
include("${_kggml_common_dir}/parsers/sources.cmake")
set(_kggml_agent_upstream_src
    "${_kggml_common_dir}/chat.cpp"
    "${_kggml_common_dir}/chat-auto-parser-generator.cpp"
    "${_kggml_common_dir}/chat-auto-parser-helpers.cpp"
    "${_kggml_common_dir}/chat-diff-analyzer.cpp"
    "${_kggml_common_dir}/chat-peg-parser.cpp"
    "${_kggml_common_dir}/peg-parser.cpp"
    "${_kggml_common_dir}/json-schema-to-grammar.cpp"
    "${_kggml_common_dir}/json-schema.cpp"
    "${_kggml_common_dir}/trie.cpp"
    ${LLAMA_CHAT_PARSERS_SOURCES}
    ${_kggml_chat_src}
)
list(FILTER _kggml_agent_upstream_src EXCLUDE REGEX "\\.h$")
set(_kggml_agent_own_sources
    src/agent/agent_bridge.cpp
    src/agent/common_shim.cpp
    src/agent/errors.cpp
    src/jinja_budget.cpp
)
add_library(kggml_llama_agent ${_kggml_llama_library_type} ${_kggml_agent_own_sources} ${_kggml_agent_upstream_src})
add_library(kggml::llama_agent ALIAS kggml_llama_agent)
target_include_directories(
    kggml_llama_agent
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/agent
        ${CMAKE_CURRENT_SOURCE_DIR}/src # kggml_llama_addon.h, jinja_budget.hpp
        ${KGGML_SHARED_INCLUDE_DIR} # kggml/ffi_guard.hpp (internal, never installed)
)
# common/ first: its unicode.h, not libllama's src/unicode.h (which is not on this path at all).
target_include_directories(kggml_llama_agent SYSTEM PRIVATE ${_kggml_common_dir} ${KGGML_LLAMA_SOURCE_DIR}/vendor)
target_compile_definitions(
    kggml_llama_agent
    PRIVATE
        KGGML_LLAMA_AGENT_BUILD
        KGGML_LLAMA_AGENT_VERSION_STRING="${PROJECT_VERSION}"
        _USE_MATH_DEFINES
        $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
        $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_AGENT_TEST_HOOKS=1>
    PUBLIC KGGML_LLAMA_AGENT_SHARED
)
set_target_properties(
    kggml_llama_agent
    PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        EXPORT_NAME llama_agent
)
if(NOT ANDROID)
    set_target_properties(kggml_llama_agent PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
endif()
if(MSVC)
    target_compile_options(
        kggml_llama_agent
        PRIVATE /EHsc /utf-8 /bigobj /Gy /Gw
    )
    target_link_options(kggml_llama_agent PRIVATE /OPT:REF /OPT:ICF)
else()
    target_compile_options(kggml_llama_agent PRIVATE -ffunction-sections -fdata-sections)
    if(APPLE)
        if(NOT KGGML_RUNTIME_MONOLITHIC)
            target_link_options(kggml_llama_agent PRIVATE LINKER:-dead_strip)
        endif()
    else()
        target_link_options(kggml_llama_agent PRIVATE LINKER:--gc-sections)
    endif()
endif()
set_source_files_properties(${_kggml_agent_own_sources} PROPERTIES COMPILE_OPTIONS "${KGGML_LIBRARY_WARNING_FLAGS}")
target_link_libraries(kggml_llama_agent PUBLIC kggml_llama kggml::runtime kggml::ggml PRIVATE Threads::Threads)
if(APPLE AND KGGML_RUNTIME_MONOLITHIC)
    # Only the C ABI stays global: the add-on's private copies of llama.cpp's Jinja engine and chat helpers (also compiled
    # into libkggml_llama.a) become local, so both archives link into one app. llama.cpp's vocabulary API stays
    # unresolved and resolves against the :kggml-llama klib, as for kggml_llama_mtmd.
    kggml_apple_static_prelink(kggml_llama_agent kggml_llama_agent EXPORTED_SYMBOLS "_kggml_llama_agent_*") # -> apple-static/libkggml_llama_agent.a
endif()

include(CMakePackageConfigHelpers)
set(KGGML_LLAMA_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/kggml-llama")

install(
    TARGETS kggml_llama kggml_llama_mtmd kggml_llama_agent
    EXPORT kggmlLlamaTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FRAMEWORK DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(
    FILES
        include/kggml_llama.h
        include/kggml_llama_mtmd.h
        include/kggml_llama_mtmd_tts.h
        include/kggml_llama_agent.h
        "${KGGML_LLAMA_SOURCE_DIR}/include/llama.h"
        "${_kggml_mtmd_dir}/mtmd.h"
        "${_kggml_mtmd_dir}/mtmd-helper.h"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT kggmlLlamaTargets NAMESPACE kggml:: FILE kggml-llama-targets.cmake DESTINATION ${KGGML_LLAMA_CMAKE_DIR})
configure_package_config_file(
    cmake/kggml-llama-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-llama-config.cmake"
    INSTALL_DESTINATION ${KGGML_LLAMA_CMAKE_DIR}
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/kggml-llama-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-llama-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/kggml-llama-config-version.cmake"
    DESTINATION ${KGGML_LLAMA_CMAKE_DIR}
)
export(EXPORT kggmlLlamaTargets NAMESPACE kggml:: FILE "${CMAKE_CURRENT_BINARY_DIR}/kggml-llama-targets.cmake")

# ---------------------------------------------------------------------------------------------------------
# kggml_llama_jni: JNI bridge for the Kotlin LlamaEngine on Android + JVM Desktop (not used in the Apple static
# slices for iOS and macOS Kotlin/Native, which call the C ABI directly through cinterop). Links kggml_llama dynamically.
# ---------------------------------------------------------------------------------------------------------

set(KGGML_LLAMA_JNI_INCLUDE_DIRS "")
if(ANDROID)
    set(_kggml_llama_jni_default ON) # jni.h ships in the NDK sysroot
elseif((APPLE AND KGGML_RUNTIME_MONOLITHIC) OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_kggml_llama_jni_default OFF)
else()
    # Only the headers are needed (the JVM provides the symbols at load time).
    find_package(JNI QUIET)
    if(JAVA_INCLUDE_PATH AND JAVA_INCLUDE_PATH2)
        set(_kggml_llama_jni_default ON)
        set(KGGML_LLAMA_JNI_INCLUDE_DIRS "${JAVA_INCLUDE_PATH}" "${JAVA_INCLUDE_PATH2}")
    else()
        set(_kggml_llama_jni_default OFF)
    endif()
endif()
option(
    KGGML_LLAMA_BUILD_JNI
    "kggml-llama: build the kggml_llama_jni JNI bridge (Android / JVM Desktop)"
    ${_kggml_llama_jni_default}
)

if(KGGML_LLAMA_BUILD_JNI)
    if(NOT ANDROID AND NOT KGGML_LLAMA_JNI_INCLUDE_DIRS)
        message(FATAL_ERROR "KGGML_LLAMA_BUILD_JNI=ON but JNI headers were not found (set JAVA_HOME)")
    endif()
    add_library(kggml_llama_jni SHARED jni/kggml_llama_jni.cpp)
    target_include_directories(
        kggml_llama_jni
        PRIVATE ${KGGML_LLAMA_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_llama_jni PRIVATE kggml_llama kggml::runtime)
    target_compile_definitions(kggml_llama_jni PRIVATE $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>)
    # Exports only the Java_* entry points. Unversioned (loaded by file name from Java), like on Android.
    set_target_properties(
        kggml_llama_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        # ELF: hidden visibility does not cover std:: template instantiations (e.g. std::vector<int>), so an explicit
        # version script keeps every non-JNI symbol local.
        set(_kggml_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_llama_jni.map")
        target_link_options(kggml_llama_jni PRIVATE "LINKER:--version-script=${_kggml_jni_map}")
        set_property(TARGET kggml_llama_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_llama_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_llama_jni)
    # Installed next to kggml_llama but not part of the exported CMake package (private to the Kotlin bindings).
    install(
        TARGETS kggml_llama_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )

    # The multimodal add-on's JNI bridge (com.donfuldauer.kggml.llama.multimodal.KggmlLlamaMtmdJni, #450).
    add_library(kggml_llama_mtmd_jni SHARED jni/kggml_llama_mtmd_jni.cpp)
    target_include_directories(
        kggml_llama_mtmd_jni
        PRIVATE ${KGGML_LLAMA_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src/mtmd ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_llama_mtmd_jni PRIVATE kggml_llama_mtmd kggml_llama kggml::runtime)
    target_compile_definitions(
        kggml_llama_mtmd_jni
        PRIVATE $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>
    )
    set_target_properties(
        kggml_llama_mtmd_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        set(_kggml_mtmd_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_llama_mtmd_jni.map")
        target_link_options(kggml_llama_mtmd_jni PRIVATE "LINKER:--version-script=${_kggml_mtmd_jni_map}")
        set_property(TARGET kggml_llama_mtmd_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_mtmd_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_llama_mtmd_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_llama_mtmd_jni)
    install(
        TARGETS kggml_llama_mtmd_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )

    # The agent add-on's JNI bridge (com.donfuldauer.kggml.llama.agent.KggmlLlamaAgentJni, #407).
    add_library(kggml_llama_agent_jni SHARED jni/kggml_llama_agent_jni.cpp)
    target_include_directories(
        kggml_llama_agent_jni
        PRIVATE ${KGGML_LLAMA_JNI_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(kggml_llama_agent_jni PRIVATE kggml_llama_agent kggml_llama kggml::runtime)
    target_compile_definitions(
        kggml_llama_agent_jni
        PRIVATE $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>
    )
    set_target_properties(
        kggml_llama_agent_jni
        PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    )
    if(NOT APPLE AND NOT WIN32)
        set(_kggml_agent_jni_map "${CMAKE_CURRENT_SOURCE_DIR}/jni/kggml_llama_agent_jni.map")
        target_link_options(kggml_llama_agent_jni PRIVATE "LINKER:--version-script=${_kggml_agent_jni_map}")
        set_property(TARGET kggml_llama_agent_jni APPEND PROPERTY LINK_DEPENDS "${_kggml_agent_jni_map}")
    endif()
    if(MSVC)
        target_compile_options(kggml_llama_agent_jni PRIVATE /EHsc)
    endif()
    kggml_target_warnings(kggml_llama_agent_jni)
    install(
        TARGETS kggml_llama_agent_jni
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------

if(KGGML_LLAMA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

message(
    STATUS
    "kggml-llama: ${PROJECT_VERSION}, llama.cpp ${KGGML_LLAMA_UPSTREAM_VERSION} @ ${KGGML_LLAMA_UPSTREAM_COMMIT}"
)
message(
    STATUS
    "kggml-llama: jni=${KGGML_LLAMA_BUILD_JNI} tests=${KGGML_LLAMA_BUILD_TESTS} hooks=${KGGML_LLAMA_TEST_HOOKS}"
)
