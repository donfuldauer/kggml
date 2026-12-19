# Build settings shared by every first-party Kggml native CMake project (issue #137): :kggml-runtime, the GPU add-ons
# (:kggml-runtime-vulkan, :kggml-runtime-opencl) and the engines (:kggml-whisper, :kggml-llama, :kggml-diffusion).
#
# Include it right after project() (it needs the compilers and the target platform):
#
#   include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake")
#
# Only settings that are identical in every project belong here. Per-project differences (extra RPATH entries for the
# Apple engine frameworks, a C standard, ...) stay in that project's CMakeLists.txt, after this include.

include_guard(GLOBAL)

# MSVC >= 19.40 (VS 2022 17.10) made std::mutex's constructor constexpr; code built that way crashes in
# msvcp140.dll when the host process (e.g. a JVM that bundles its own, older copy) loads msvcp140 < 14.40.
# Keep the runtime-compatible constructor for every target in the including tree, ggml included (issue #65).
# clang targeting the MSVC ABI (the windows-arm64 preset) uses the same STL, so it needs it too.
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

# Android packages jniLibs by plain file name, so sonames must never be versioned (libggml.so, not .so.0).
# Android 15+ devices may use 16 KB pages; NDK r27 still defaults to 4 KB ELF segment alignment.
if(ANDROID)
    set(CMAKE_PLATFORM_NO_VERSIONED_SONAME ON)
    add_link_options("LINKER:-z,max-page-size=16384")
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT DEFINED CMAKE_CXX_STANDARD_REQUIRED)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# compile_commands.json for clang-tidy and IDEs (issue #139).
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

# Internal header-only C++ helpers shared by the runtime and the engines (issue #146): the FFI exception firewall
# (kggml/ffi_guard.hpp) and the RAII JNI pinned-array helper (kggml/jni_pinned_array.hpp). Add it as a PRIVATE
# include directory only: it is never installed and never copied into an xcframework's Headers/ (the public
# kggml-runtime/native/include directory is).
set(KGGML_SHARED_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../shared/include")
cmake_path(NORMAL_PATH KGGML_SHARED_INCLUDE_DIR)

# Installed / relocated shared libraries find their siblings next to themselves. Projects append their own entries
# (e.g. the engines' Apple framework paths) with list(APPEND CMAKE_INSTALL_RPATH ...).
if(NOT DEFINED CMAKE_INSTALL_RPATH)
    if(APPLE)
        set(CMAKE_MACOSX_RPATH ON)
        set(CMAKE_INSTALL_RPATH "@loader_path;@loader_path/../${CMAKE_INSTALL_LIBDIR}")
    elseif(UNIX)
        set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    endif()
endif()

# Put every runtime artifact in one directory so tests (and Windows DLL lookup) find them without RPATH games.
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if(NOT CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()
if(NOT CMAKE_ARCHIVE_OUTPUT_DIRECTORY)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()

# Opt-in sanitizer builds of the host CTest suites (issue #138): KGGML_SANITIZE is empty (off), "address,undefined"
# (ASan + UBSan; "address" or "undefined" alone also work) or "thread" (TSan). Set by the *-asan / *-tsan host presets
# and scripts/ci/native-sanitizers.sh. The flags are added globally, so ggml and the upstream libraries built in the
# same tree are instrumented too and reports carry full stacks. A sanitized engine must link a runtime built with the
# same KGGML_SANITIZE value: the sanitizer presets give each one its own build directory.
set(KGGML_SANITIZE "" CACHE STRING "Sanitizers for host test builds: empty (off), address,undefined or thread")
set_property(
    CACHE KGGML_SANITIZE
    PROPERTY STRINGS "" "address,undefined" "address" "undefined" "thread"
)
if(KGGML_SANITIZE)
    if(
        MSVC
        OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"
        OR WIN32
        OR ANDROID
        OR IOS
        OR NOT (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    )
        message(
            FATAL_ERROR
            "KGGML_SANITIZE='${KGGML_SANITIZE}' needs Clang or GCC on a Linux or macOS host "
            "(compiler: ${CMAKE_CXX_COMPILER_ID}, system: ${CMAKE_SYSTEM_NAME})"
        )
    endif()
    string(REPLACE "," ";" _kggml_sanitizers "${KGGML_SANITIZE}")
    foreach(_kggml_sanitizer IN LISTS _kggml_sanitizers)
        if(NOT _kggml_sanitizer MATCHES "^(address|undefined|thread)$")
            message(
                FATAL_ERROR
                "KGGML_SANITIZE: unsupported sanitizer '${_kggml_sanitizer}' "
                "(supported: address,undefined or thread)"
            )
        endif()
    endforeach()
    if("thread" IN_LIST _kggml_sanitizers AND "address" IN_LIST _kggml_sanitizers)
        message(FATAL_ERROR "KGGML_SANITIZE: 'thread' cannot be combined with 'address'")
    endif()
    add_compile_options("-fsanitize=${KGGML_SANITIZE}" -fno-omit-frame-pointer -g)
    # Clang's UBSan includes -fsanitize=function (GCC's has no such check): ggml-cpu.c calls its vec_dot kernels
    # through a pointer type that differs from their definitions (upstream ggml, e.g. ggml_vec_dot_f32), which aborts
    # every matmul under -fno-sanitize-recover. The upstream finding is worked around here, not suppressed.
    if("undefined" IN_LIST _kggml_sanitizers AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_compile_options(-fno-sanitize=function)
    endif()
    add_link_options("-fsanitize=${KGGML_SANITIZE}")
    if("undefined" IN_LIST _kggml_sanitizers)
        add_compile_options(-fno-sanitize-recover=undefined)
        add_link_options(-fno-sanitize-recover=undefined)
    endif()
    message(STATUS "Kggml: sanitizers enabled: ${KGGML_SANITIZE}")
endif()

# Source-based code coverage of the host CTest suites (issue #204; scripts/ci/native-coverage.sh): Clang's
# -fprofile-instr-generate -fcoverage-mapping on the whole tree (the report keeps Kggml's own sources only). Never
# for shipped builds.
option(KGGML_COVERAGE "Instrument the build for llvm-cov source-based coverage (host test builds, Clang only)" OFF)
if(KGGML_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR MSVC)
        message(FATAL_ERROR "KGGML_COVERAGE needs Clang with the GNU driver (compiler: ${CMAKE_CXX_COMPILER_ID})")
    endif()
    add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
    add_link_options(-fprofile-instr-generate)
    message(STATUS "Kggml: llvm-cov source-based coverage enabled")
endif()

# Hardening of every shipped binary (issue #204), applied to the whole tree: ggml and the upstream libraries are
# compiled into the libraries Kggml ships, so they get it too. KGGML_HARDENING=OFF builds without (e.g. to measure).
#   stack protector    -fstack-protector-strong (MSVC: /GS, on by default)
#   FORTIFY            -D_FORTIFY_SOURCE=3 (2 on Apple and Android) in optimised builds; not with sanitizers, which
#                      intercept the same libc calls
#   ELF (Linux,        -z relro -z now (full RELRO: the GOT is read-only after loading) and -z noexecstack
#   Android)
#   control flow       -fcf-protection=full on x86_64 (CET IBT + shadow stack markers), -mbranch-protection=standard
#                      on arm64 Linux / Android (PAC + BTI); MSVC: /guard:cf, plus /CETCOMPAT on x64
# The audits check the result: scripts/ci/audit-host-linkage.sh, audit-android-linkage.sh, audit_pe_linkage.py.
option(KGGML_HARDENING "Build every binary with stack protector, FORTIFY, full RELRO / noexecstack and CFI flags" ON)
if(KGGML_HARDENING)
    if(MSVC)
        add_compile_options(/guard:cf)
        add_link_options(/guard:cf)
        if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64)$")
            add_link_options(/CETCOMPAT)
        endif()
    elseif(NOT WIN32)
        # (The windows-arm64 preset's clang driver targets the MSVC ABI with lld-link, whose defaults already give
        # /DYNAMICBASE + /NXCOMPAT; GNU-style stack protector / CFG flags do not apply there.)
        add_compile_options(-fstack-protector-strong)
        if(NOT KGGML_SANITIZE)
            if(APPLE OR ANDROID)
                set(_kggml_fortify 2)
            else()
                set(_kggml_fortify 3)
            endif()
            # -U first: some toolchains (Ubuntu's GCC) predefine a level, and a redefinition is a warning.
            add_compile_options(
                "$<$<NOT:$<CONFIG:Debug>>:-U_FORTIFY_SOURCE>"
                "$<$<NOT:$<CONFIG:Debug>>:-D_FORTIFY_SOURCE=${_kggml_fortify}>"
            )
            unset(_kggml_fortify)
        endif()
        if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
            add_link_options("LINKER:-z,relro" "LINKER:-z,now" "LINKER:-z,noexecstack")
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
                add_compile_options(-fcf-protection=full)
            elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
                add_compile_options(-mbranch-protection=standard)
            endif()
        elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64)$")
            add_compile_options(-fcf-protection=full)
        endif()
    endif()
endif()

# Compiler warnings for Kggml's own sources (issue #204). KGGML_WARNING_FLAGS is never applied globally, so ggml and
# the upstream libraries built in the same tree keep their own flags; each project adds them to its first-party targets
# with kggml_target_warnings(<target>) (libraries, JNI) / kggml_test_warnings(<target>) (tests), or to its first-party
# sources of an upstream-shared target with set_source_files_properties(... COMPILE_OPTIONS
# "${KGGML_LIBRARY_WARNING_FLAGS}").
#
# KGGML_WERROR turns those warnings into errors (-Werror, /WX on MSVC and clang-cl). It is OFF by default, like
# -Pkggml.werror, so a newer compiler on a consumer's machine never breaks a build; CI and scripts/ci-local.sh set the
# environment variable KGGML_WERROR=1, which every configure reads (it overrides a cached value, so a reused build
# tree follows it; KGGML_WERROR=0 forces it off).
option(KGGML_WERROR "Treat compiler warnings in Kggml's own sources as errors" OFF)
# $ENV{} is read only when the variable is set: an unset one is an uninitialized-variable error under the native
# step's --warn-uninitialized -Werror=dev configure.
if(DEFINED ENV{KGGML_WERROR})
    set(_kggml_werror_env "$ENV{KGGML_WERROR}")
    if(_kggml_werror_env)
        set(KGGML_WERROR ON CACHE BOOL "Treat compiler warnings in Kggml's own sources as errors" FORCE)
    elseif(NOT _kggml_werror_env STREQUAL "")
        set(KGGML_WERROR OFF CACHE BOOL "Treat compiler warnings in Kggml's own sources as errors" FORCE)
    endif()
    unset(_kggml_werror_env)
endif()

if(MSVC)
    set(KGGML_WARNING_FLAGS /W4)
    if(KGGML_WERROR)
        list(APPEND KGGML_WARNING_FLAGS /WX)
    endif()
else()
    set(KGGML_WARNING_FLAGS
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wcast-qual
        -Wformat=2
        # GCC's -Wnull-dereference depends on the optimizer and reports false positives in inlined libstdc++ code
        # (std::basic_streambuf::gptr() at -O3), which SYSTEM headers cannot hide; Clang's is a frontend check.
        "$<$<CXX_COMPILER_ID:Clang,AppleClang>:-Wnull-dereference>"
        -Wimplicit-fallthrough
        "$<$<COMPILE_LANGUAGE:CXX>:-Wnon-virtual-dtor>"
    )
    if(KGGML_WERROR)
        list(APPEND KGGML_WARNING_FLAGS -Werror)
    endif()
endif()
# The Microsoft CRT deprecates standard C functions (getenv, fopen, ...) in favour of its own _s variants (C4996, or
# -Wdeprecated-declarations with the clang driver of the windows-arm64 preset); Kggml uses the portable ones everywhere.
if(WIN32)
    list(APPEND KGGML_WARNING_FLAGS -D_CRT_SECURE_NO_WARNINGS)
endif()
# Shipped code (libraries and JNI bridges) also gets implicit-conversion warnings; the test suites, which index vectors
# with int loop counters throughout, keep KGGML_WARNING_FLAGS (MSVC's /W4 already covers both, as C4244 / C4267).
set(KGGML_LIBRARY_WARNING_FLAGS ${KGGML_WARNING_FLAGS})
if(NOT MSVC)
    list(APPEND KGGML_LIBRARY_WARNING_FLAGS -Wconversion -Wsign-conversion)
endif()
if(KGGML_WERROR)
    message(STATUS "Kggml: warnings in Kggml's own sources are errors (KGGML_WERROR)")
endif()

# Adds KGGML_LIBRARY_WARNING_FLAGS to every source of a first-party library or JNI target.
function(kggml_target_warnings target)
    target_compile_options(${target} PRIVATE ${KGGML_LIBRARY_WARNING_FLAGS})
endfunction()

# Adds KGGML_WARNING_FLAGS to every source of a first-party test target.
function(kggml_test_warnings target)
    target_compile_options(${target} PRIVATE ${KGGML_WARNING_FLAGS})
endfunction()

# Windows has no RPATH: copies the runtime DLLs <target> imports (the kggml-runtime / ggml DLLs) next to it after it
# links; a no-op elsewhere. The test executables of one project share a bin/ directory, and two copies of the same DLL
# at once fail on Windows ("Permission denied"), so every target using this links in one Ninja job pool of size 1 (the
# Ninja generator runs POST_BUILD commands in the link step).
function(kggml_copy_runtime_dlls target)
    if(NOT WIN32)
        return()
    endif()
    # CMake falls back to CMAKE_JOB_POOLS only while the global property is unset: carry those pools over first.
    get_property(_pools_set GLOBAL PROPERTY JOB_POOLS SET)
    if(NOT _pools_set AND DEFINED CMAKE_JOB_POOLS)
        set_property(GLOBAL PROPERTY JOB_POOLS ${CMAKE_JOB_POOLS})
    endif()
    get_property(_pools GLOBAL PROPERTY JOB_POOLS)
    if(NOT "kggml_runtime_dll_copy=1" IN_LIST _pools)
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS kggml_runtime_dll_copy=1)
    endif()
    set_property(TARGET ${target} PROPERTY JOB_POOL_LINK kggml_runtime_dll_copy)
    add_custom_command(
        TARGET ${target}
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:${target}> $<TARGET_FILE_DIR:${target}>
        COMMAND_EXPAND_LISTS
    )
endfunction()

# Apple static distribution (issue #285): the Apple klibs carry each native library as ONE prelinked static archive
# (cmake/kggml-prelink-apple.sh), written to ${CMAKE_BINARY_DIR}/apple-static/lib<name>.a after <target> builds.
# <target> is the project's STATIC library; ARCHIVES are more static archives prelinked with it (paths or generator
# expressions, e.g. $<TARGET_FILE:ggml-base>), DEPENDS targets that must be built first. EXPORTED_SYMBOLS (ld64
# -exported_symbol patterns, e.g. "_kggml_upscaler_*") keeps only the matching symbols global and makes every other
# definition local, for a library that compiles third-party sources with default visibility another Kggml archive also
# contains (:kggml-upscaler, #292). UNEXPORTED_SYMBOLS (ld64 -unexported_symbol patterns) makes the matching
# definitions local and keeps the rest as they are, e.g. KleidiAI's default-visibility assembly kernels (#412).
#   kggml_apple_static_prelink(<target> <name> [ARCHIVES <archive>...] [DEPENDS <target>...]
#                              [EXPORTED_SYMBOLS <pattern>...] [UNEXPORTED_SYMBOLS <pattern>...])
set(KGGML_PRELINK_APPLE_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/kggml-prelink-apple.sh")
function(kggml_apple_static_prelink target name)
    cmake_parse_arguments(_kasp "" "" "ARCHIVES;DEPENDS;EXPORTED_SYMBOLS;UNEXPORTED_SYMBOLS" ${ARGN})
    set(_arch "${CMAKE_OSX_ARCHITECTURES}")
    if(NOT _arch)
        set(_arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    list(LENGTH _arch _arch_count)
    if(NOT _arch_count EQUAL 1)
        message(FATAL_ERROR "kggml_apple_static_prelink: one architecture per build, got '${_arch}'")
    endif()
    if(_kasp_DEPENDS)
        add_dependencies(${target} ${_kasp_DEPENDS})
    endif()
    set(_out "${CMAKE_BINARY_DIR}/apple-static/lib${name}.a")
    set(_exports "")
    foreach(_pattern ${_kasp_EXPORTED_SYMBOLS})
        list(APPEND _exports "--exported-symbol" "${_pattern}")
    endforeach()
    foreach(_pattern ${_kasp_UNEXPORTED_SYMBOLS})
        list(APPEND _exports "--unexported-symbol" "${_pattern}")
    endforeach()
    add_custom_command(
        TARGET ${target}
        POST_BUILD
        BYPRODUCTS "${_out}"
        COMMAND
            sh "${KGGML_PRELINK_APPLE_SCRIPT}" ${_exports} "${_out}" "${_arch}" "$<TARGET_FILE:${target}>"
            ${_kasp_ARCHIVES}
        COMMENT "kggml: prelinking lib${name}.a (Apple static distribution)"
        VERBATIM
    )
endfunction()
