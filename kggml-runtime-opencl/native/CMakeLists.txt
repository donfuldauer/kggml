# kggml-runtime-opencl/native - ggml's OpenCL backend as a dynamically loadable ggml backend module (libggml-opencl.so)
# for the Android OpenCL add-on (Qualcomm Adreno: ggml's OpenCL kernels, incl. the Adreno-optimized matmuls).
#
# Built from :kggml-runtime's pinned ggml with GGML_BACKEND_DL: the module exports ggml_backend_init and links
# libggml-base.so dynamically, which at run time resolves to the libggml-base.so shipped by :kggml-runtime (same ggml
# commit). Only libggml-opencl.so is packaged.
#
# OpenCL: headers from the pinned Khronos OpenCL-Headers submodule (compiled in); the module links "libOpenCL.so",
# built here from the pinned Khronos OpenCL-ICD-Loader only to link against and never shipped: at run time the device's
# vendor libOpenCL.so is used (the AAR manifest declares it with <uses-native-library android:required="false">). On
# devices without OpenCL the module fails to load and the runtime stays on the CPU. Kernels are embedded at build time
# (Python 3).
cmake_minimum_required(VERSION 3.21)
project(kggml_runtime_opencl LANGUAGES C CXX)

if (NOT ANDROID)
    message(FATAL_ERROR "kggml-runtime-opencl builds the Android OpenCL add-on only")
endif()

set(KGGML_GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/third_party/ggml")
set(KGGML_OPENCL_HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/OpenCL-Headers")
set(KGGML_OPENCL_LOADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/OpenCL-ICD-Loader")
foreach(_required IN ITEMS "${KGGML_GGML_SOURCE_DIR}/CMakeLists.txt" "${KGGML_OPENCL_HEADERS_DIR}/CL/cl.h"
                           "${KGGML_OPENCL_LOADER_DIR}/CMakeLists.txt")
    if (NOT EXISTS "${_required}")
        message(FATAL_ERROR "missing ${_required}: run `git submodule update --init` (ggml, OpenCL-Headers, OpenCL-ICD-Loader)")
    endif()
endforeach()

# Same conventions as :kggml-runtime (issue #137): Android unversioned sonames (jniLibs are packaged by file name) and
# 16 KB pages, C++17, PIC, bin/ + lib/ output directories.
# The module is staged from the build tree, never installed: no install RPATH (kggml-common.cmake would otherwise set
# one, and CMake then reserves RUNPATH space in the build-tree binary for it).
set(CMAKE_INSTALL_RPATH "")
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-common.cmake") # shared build settings

# Link-time libOpenCL.so (soname libOpenCL.so, unversioned): the Khronos ICD loader. Never packaged.
set(OPENCL_ICD_LOADER_HEADERS_DIR "${KGGML_OPENCL_HEADERS_DIR}" CACHE PATH "" FORCE)
set(OPENCL_ICD_LOADER_BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(OPENCL_ICD_LOADER_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ENABLE_OPENCL_LAYERS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
add_subdirectory("${KGGML_OPENCL_LOADER_DIR}" opencl-icd-loader EXCLUDE_FROM_ALL)
# #197: bionic has neither secure_getenv nor __secure_getenv, so the loader's khrIcd_secure_getenv falls back to getenv
# and says so with a `#pragma message` (printed as a -W#pragma-messages warning). This loader is only linked against,
# never packaged (the device's own libOpenCL.so is used at run time), so the message is silenced on that one file.
if (ANDROID AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE "${KGGML_OPENCL_LOADER_DIR}/loader/linux/icd_linux_envvars.c" TARGET_DIRECTORY OpenCL
        APPEND PROPERTY COMPILE_OPTIONS "-Wno-#pragma-messages")
endif()

# FindOpenCL (ggml-opencl's find_package(OpenCL)): the pinned headers and the loader target (a target name, so the
# module links it with a build dependency).
set(OpenCL_INCLUDE_DIR "${KGGML_OPENCL_HEADERS_DIR}" CACHE PATH "" FORCE)
set(OpenCL_LIBRARY OpenCL CACHE STRING "" FORCE)

# ggml: only the OpenCL backend, as a GGML_BACKEND_DL module.
set(BUILD_SHARED_LIBS     ON  CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL       ON  CACHE BOOL "" FORCE)
set(GGML_CPU              OFF CACHE BOOL "" FORCE) # the CPU backend lives in :kggml-runtime
set(GGML_OPENCL           ON  CACHE BOOL "" FORCE)
set(GGML_OPENCL_EMBED_KERNELS      ON CACHE BOOL "" FORCE)
set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
set(GGML_METAL            OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN           OFF CACHE BOOL "" FORCE)
set(GGML_BLAS             OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE           OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE           OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
# The module runs against :kggml-runtime's libggml-base, so it must share its ggml ABI (struct ggml_tensor layout).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/cmake/kggml-ggml-abi.cmake")
add_compile_definitions(GGML_MAX_NAME=${KGGML_GGML_MAX_NAME})
add_subdirectory("${KGGML_GGML_SOURCE_DIR}" ggml EXCLUDE_FROM_ALL)

if (NOT TARGET ggml-opencl)
    message(FATAL_ERROR "ggml did not define the ggml-opencl target")
endif()

# Compile a patched copy of ggml-opencl.cpp (#156: lazy backend context in the buffer-type callbacks, see
# cmake/kggml-ggml-opencl-patch.cmake); the submodule stays pristine. Its quoted includes (cl-program-cache.h,
# fa_tune.h, ...) still resolve from the original directory.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-opencl-patch.cmake")
set(_kggml_opencl_src "${KGGML_GGML_SOURCE_DIR}/src/ggml-opencl/ggml-opencl.cpp")
set(_kggml_opencl_patched "${CMAKE_BINARY_DIR}/kggml-patched/ggml-opencl/ggml-opencl.cpp")
kggml_patch_ggml_opencl("${_kggml_opencl_src}" "${_kggml_opencl_patched}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${_kggml_opencl_src}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-opencl-patch.cmake")
get_target_property(_kggml_opencl_sources ggml-opencl SOURCES)
list(FIND _kggml_opencl_sources "ggml-opencl.cpp" _kggml_opencl_index)
if (_kggml_opencl_index EQUAL -1)
    message(FATAL_ERROR "ggml-opencl target has no ggml-opencl.cpp source to patch: ${_kggml_opencl_sources}")
endif()
list(REMOVE_AT _kggml_opencl_sources ${_kggml_opencl_index})
list(INSERT _kggml_opencl_sources ${_kggml_opencl_index} "${_kggml_opencl_patched}")
set_property(TARGET ggml-opencl PROPERTY SOURCES ${_kggml_opencl_sources})
target_include_directories(ggml-opencl PRIVATE "${KGGML_GGML_SOURCE_DIR}/src/ggml-opencl")
add_custom_target(kggml_runtime_opencl ALL DEPENDS ggml-opencl)
