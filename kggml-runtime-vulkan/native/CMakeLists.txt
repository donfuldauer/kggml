# kggml-runtime-vulkan/native - ggml's Vulkan backend as a dynamically loadable ggml backend module
# (libggml-vulkan.so / ggml-vulkan.dll) for the GPU add-on on Android and on JVM desktop Linux / Windows (issue #92).
#
# Built from :kggml-runtime's pinned ggml with GGML_BACKEND_DL: the module exports ggml_backend_init and links
# libggml-base.so dynamically, which at run time resolves to the libggml-base.so shipped by :kggml-runtime (same ggml
# commit). The runtime registers it with kggml_runtime_load_backend when the add-on is packaged in the app; the CPU
# backend and the backend registry stay in :kggml-runtime. Only libggml-vulkan.so is packaged; the libggml-base.so /
# libggml.so built here exist to link against and are never shipped.
#
# Vulkan headers: the pinned Khronos Vulkan-Headers submodule (vulkan.h + vulkan.hpp of one version; the NDK has no
# vulkan.hpp). Loader: the NDK's libvulkan.so stub (the device's loader at run time) of API level 28, the first that
# exports the Vulkan 1.1 entry points ggml-vulkan calls: on Android 8.x the module fails to load and the runtime stays
# on the CPU. Shader compiler: the NDK's glslc.
#
# Desktop (Linux, Windows): the same pinned headers; the Vulkan loader to link against and glslc come from the build
# machine (Linux: the libvulkan-dev and glslc packages; Windows: the Vulkan SDK). At run time the module needs the
# user's Vulkan loader (libvulkan.so.1 / vulkan-1.dll, installed with any Vulkan GPU driver); without it the module
# fails to load and the runtime stays on the CPU. macOS uses Metal (linked into the runtime) instead.
cmake_minimum_required(VERSION 3.21)
project(kggml_runtime_vulkan LANGUAGES C CXX)

if (APPLE OR NOT (ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "Linux" OR WIN32))
    message(FATAL_ERROR "kggml-runtime-vulkan builds the GPU add-on for Android, Linux and Windows "
                        "(Apple platforms use Metal)")
endif()

set(KGGML_GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../kggml-runtime/native/third_party/ggml")
set(KGGML_VULKAN_HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Vulkan-Headers")
set(KGGML_SPIRV_HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SPIRV-Headers")
foreach(_required IN ITEMS "${KGGML_GGML_SOURCE_DIR}/CMakeLists.txt"
                           "${KGGML_VULKAN_HEADERS_DIR}/include/vulkan/vulkan.hpp"
                           "${KGGML_SPIRV_HEADERS_DIR}/include/spirv/unified1/spirv.hpp")
    if (NOT EXISTS "${_required}")
        message(FATAL_ERROR "missing ${_required}: run `git submodule update --init` (ggml, Vulkan-Headers, SPIRV-Headers)")
    endif()
endforeach()

if (ANDROID)
    # Same Android conventions as :kggml-runtime: unversioned sonames (jniLibs are packaged by file name), 16 KB pages.
    set(CMAKE_PLATFORM_NO_VERSIONED_SONAME ON)
    add_link_options("LINKER:-z,max-page-size=16384")
endif()
# Same as :kggml-runtime (issue #65): ggml-vulkan uses std::mutex, and the JVM may load an older msvcp140.dll.
if (MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if (ANDROID)
# Vulkan for the ggml-vulkan CMake (find_package(Vulkan COMPONENTS glslc)): pinned headers, NDK loader stub and glslc.
string(REGEX REPLACE "^android-" "" _api "${ANDROID_PLATFORM}")
if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(_triple "aarch64-linux-android")
elseif (ANDROID_ABI STREQUAL "x86_64")
    set(_triple "x86_64-linux-android")
else()
    message(FATAL_ERROR "kggml-runtime-vulkan: unsupported ANDROID_ABI ${ANDROID_ABI} (arm64-v8a, x86_64)")
endif()
set(_ndk_sysroot_lib "${ANDROID_TOOLCHAIN_ROOT}/sysroot/usr/lib/${_triple}/${_api}")
file(GLOB _ndk_glslc "${ANDROID_NDK}/shader-tools/*/glslc")
if (NOT EXISTS "${_ndk_sysroot_lib}/libvulkan.so" OR NOT _ndk_glslc)
    message(FATAL_ERROR "NDK at ${ANDROID_NDK} lacks libvulkan.so (${_ndk_sysroot_lib}) or shader-tools/*/glslc")
endif()
list(GET _ndk_glslc 0 _ndk_glslc)
set(Vulkan_INCLUDE_DIR "${KGGML_VULKAN_HEADERS_DIR}/include" CACHE PATH "" FORCE)
set(Vulkan_LIBRARY "${_ndk_sysroot_lib}/libvulkan.so" CACHE FILEPATH "" FORCE)
set(Vulkan_GLSLC_EXECUTABLE "${_ndk_glslc}" CACHE FILEPATH "" FORCE)
else()
# Desktop: pinned headers (one vulkan.h / vulkan.hpp version on every platform); the machine's loader and glslc.
set(Vulkan_INCLUDE_DIR "${KGGML_VULKAN_HEADERS_DIR}/include" CACHE PATH "" FORCE)
find_package(Vulkan COMPONENTS glslc)
if (NOT Vulkan_LIBRARY OR NOT Vulkan_GLSLC_EXECUTABLE)
    message(FATAL_ERROR "kggml-runtime-vulkan needs the Vulkan loader library and glslc on the build machine "
                        "(Linux: apt install libvulkan-dev glslc; Windows: the Vulkan SDK). "
                        "Found library='${Vulkan_LIBRARY}' glslc='${Vulkan_GLSLC_EXECUTABLE}'")
endif()
endif()

# ggml-vulkan (since ggml v1.1.0) requires find_package(SPIRV-Headers CONFIG REQUIRED) for spirv/unified1/spirv.hpp.
# Provide a local CMake config backed by the pinned Khronos SPIRV-Headers submodule so Android NDK, Linux, and Windows
# builds all resolve the exact same headers without relying on an OS package.
set(_spirv_cmake_dir "${CMAKE_CURRENT_BINARY_DIR}/spirv-headers-cmake")
file(MAKE_DIRECTORY "${_spirv_cmake_dir}")
file(CONFIGURE OUTPUT "${_spirv_cmake_dir}/SPIRV-HeadersConfig.cmake" CONTENT
"if (NOT TARGET SPIRV-Headers::SPIRV-Headers)
    add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES \"${KGGML_SPIRV_HEADERS_DIR}/include\")
endif()
set(SPIRV-Headers_FOUND TRUE)
")
set(SPIRV-Headers_DIR "${_spirv_cmake_dir}" CACHE PATH "" FORCE)

# ggml: only the Vulkan backend, as a GGML_BACKEND_DL module.
set(BUILD_SHARED_LIBS     ON  CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL       ON  CACHE BOOL "" FORCE)
set(GGML_CPU              OFF CACHE BOOL "" FORCE) # the CPU backend lives in :kggml-runtime
set(GGML_VULKAN           ON  CACHE BOOL "" FORCE)
set(GGML_METAL            OFF CACHE BOOL "" FORCE)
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

if (NOT TARGET ggml-vulkan)
    message(FATAL_ERROR "ggml did not define the ggml-vulkan target")
endif()

# Compile a patched copy of ggml-vulkan.cpp (#157: initialize Vulkan-Hpp's dispatcher with the logical device, see
# cmake/kggml-ggml-vulkan-patch.cmake); the submodule stays pristine. Its quoted includes (ggml-vulkan-common.h, ...)
# still resolve from the original directory, and the generated shader header from the target's binary directory.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-vulkan-patch.cmake")
set(_kggml_vulkan_src "${KGGML_GGML_SOURCE_DIR}/src/ggml-vulkan/ggml-vulkan.cpp")
set(_kggml_vulkan_patched "${CMAKE_BINARY_DIR}/kggml-patched/ggml-vulkan/ggml-vulkan.cpp")
kggml_patch_ggml_vulkan("${_kggml_vulkan_src}" "${_kggml_vulkan_patched}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${_kggml_vulkan_src}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-ggml-vulkan-patch.cmake")
get_target_property(_kggml_vulkan_sources ggml-vulkan SOURCES)
list(FIND _kggml_vulkan_sources "ggml-vulkan.cpp" _kggml_vulkan_index)
if (_kggml_vulkan_index EQUAL -1)
    message(FATAL_ERROR "ggml-vulkan target has no ggml-vulkan.cpp source to patch: ${_kggml_vulkan_sources}")
endif()
list(REMOVE_AT _kggml_vulkan_sources ${_kggml_vulkan_index})
list(INSERT _kggml_vulkan_sources ${_kggml_vulkan_index} "${_kggml_vulkan_patched}")
set_property(TARGET ggml-vulkan PROPERTY SOURCES ${_kggml_vulkan_sources})
target_include_directories(ggml-vulkan PRIVATE "${KGGML_GGML_SOURCE_DIR}/src/ggml-vulkan")
add_custom_target(kggml_runtime_vulkan ALL DEPENDS ggml-vulkan)
