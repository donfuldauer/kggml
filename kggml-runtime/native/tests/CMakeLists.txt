# kggml_runtime GoogleTest / CTest suite (enabled with -DKGGML_RUNTIME_BUILD_TESTS=ON).

include(FetchContent)

option(KGGML_RUNTIME_USE_SYSTEM_GTEST "kggml: use an installed GTest package instead of FetchContent" OFF)

if(KGGML_RUNTIME_USE_SYSTEM_GTEST)
    find_package(GTest 1.15 REQUIRED)
else()
    # googletest v1.18.0, pinned by commit SHA (test-only dependency, never shipped).
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG 063de7e9578f82b369302001269680b4b1553359 # v1.18.0
        EXCLUDE_FROM_ALL
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE) # MSVC: match the runtime's /MD CRT
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    # googletest must stay a static test-only library even though BUILD_SHARED_LIBS is ON for ggml.
    set(_kggml_saved_shared ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_MakeAvailable(googletest)
    set(BUILD_SHARED_LIBS ${_kggml_saved_shared})
endif()

include(GoogleTest)

add_executable(
    kggml_runtime_tests
    test_lifecycle.cpp
    test_backends.cpp
    test_cpu_topology.cpp
    test_versions.cpp
    test_errors.cpp
    test_abi.cpp
    test_ffi_guard.cpp
    # Internal (hidden-visibility) code under test is compiled straight into the test binary.
    ${PROJECT_SOURCE_DIR}/src/cpu_kleidiai.cpp
    ${PROJECT_SOURCE_DIR}/src/cpu_topology.cpp
    ${PROJECT_SOURCE_DIR}/src/cpu_variant.cpp
    ${PROJECT_SOURCE_DIR}/src/device_policy.cpp
    ${PROJECT_SOURCE_DIR}/src/duplicate_ggml.cpp
    ${PROJECT_SOURCE_DIR}/src/native_log.cpp
    test_native_log.cpp
    test_duplicate_ggml.cpp
    test_cpu_variant.cpp
    test_cpu_backend.cpp
    test_cpu_kleidiai.cpp
    test_device_policy.cpp
    test_pcm.cpp
    test_pcm_resampler.cpp
    ${PROJECT_SOURCE_DIR}/src/resampler.cpp
)
# ggml-feats.h for src/cpu_kleidiai.cpp (#412).
target_include_directories(kggml_runtime_tests SYSTEM PRIVATE ${KGGML_GGML_SOURCE_DIR}/src)

# Metal library loading (#243) is observed through ggml's own log and API, linked directly in the split layout only.
if(GGML_METAL AND NOT KGGML_RUNTIME_MONOLITHIC)
    target_sources(kggml_runtime_tests PRIVATE test_metal_library.cpp)
endif()

target_include_directories(
    kggml_runtime_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_BINARY_DIR}/generated ${KGGML_SHARED_INCLUDE_DIR}
)
target_link_libraries(kggml_runtime_tests PRIVATE kggml::runtime GTest::gtest_main)
kggml_test_warnings(kggml_runtime_tests)

if(KGGML_RUNTIME_MONOLITHIC)
    target_include_directories(kggml_runtime_tests SYSTEM PRIVATE ${KGGML_GGML_SOURCE_DIR}/include)
else()
    # Tests compare runtime answers against the linked ggml directly (dynamic, same shared libggml).
    target_link_libraries(kggml_runtime_tests PRIVATE kggml::ggml)
endif()

target_compile_definitions(
    kggml_runtime_tests
    PRIVATE
        KGGML_TEST_EXPECT_RUNTIME_VERSION="${PROJECT_VERSION}"
        KGGML_TEST_EXPECT_GGML_VERSION="${KGGML_GGML_PINNED_VERSION}"
        KGGML_TEST_EXPECT_GGML_COMMIT="${KGGML_GGML_PINNED_COMMIT}"
        KGGML_TEST_EXPECT_METAL=$<BOOL:${GGML_METAL}>
        KGGML_TEST_EXPECT_METAL_PRECOMPILED=$<BOOL:${KGGML_METAL_PRECOMPILE}>
        KGGML_TEST_EXPECT_VULKAN=$<BOOL:${GGML_VULKAN}>
        KGGML_TEST_EXPECT_COREML=$<BOOL:${KGGML_ENABLE_COREML}>
        KGGML_TEST_EXPECT_KLEIDIAI=$<BOOL:${GGML_CPU_KLEIDIAI}>
        $<$<BOOL:${KGGML_RUNTIME_TEST_HOOKS}>:KGGML_RUNTIME_TEST_HOOKS=1>
)

# Two copies of one test library instantiating kggml/ffi_guard.hpp with the same tag, built like the shipped libraries
# (hidden visibility): each must keep its own last-error storage (test_ffi_guard.cpp, issue #146).
foreach(_probe IN ITEMS a b)
    add_library(kggml_ffi_probe_${_probe} MODULE ffi_probe_library.cpp)
    target_include_directories(
        kggml_ffi_probe_${_probe}
        PRIVATE ${PROJECT_SOURCE_DIR}/include ${KGGML_SHARED_INCLUDE_DIR}
    )
    set_target_properties(
        kggml_ffi_probe_${_probe}
        PROPERTIES
            C_VISIBILITY_PRESET hidden
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules"
    )
    add_dependencies(kggml_runtime_tests kggml_ffi_probe_${_probe})
endforeach()
# A second, unrelated "ggml" (two exported ggml symbols, nothing else) for the duplicate-ggml scan (#285).
add_library(kggml_fake_second_ggml MODULE fake_second_ggml.cpp)
set_target_properties(
    kggml_fake_second_ggml
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules"
)
add_dependencies(kggml_runtime_tests kggml_fake_second_ggml)
target_compile_definitions(
    kggml_runtime_tests
    PRIVATE
        KGGML_TEST_FAKE_SECOND_GGML="$<TARGET_FILE:kggml_fake_second_ggml>"
        KGGML_TEST_FFI_PROBE_A="$<TARGET_FILE:kggml_ffi_probe_a>"
        KGGML_TEST_FFI_PROBE_B="$<TARGET_FILE:kggml_ffi_probe_b>"
)
if(CMAKE_DL_LIBS)
    target_link_libraries(kggml_runtime_tests PRIVATE ${CMAKE_DL_LIBS})
endif()

# kggml_runtime_load_backend against fake ggml backend modules (GGML_BACKEND_DL entry point, no devices). Only with a
# shared libggml: backend modules (the Android GPU add-ons) link it, and the test queries its registry directly.
if(NOT KGGML_RUNTIME_MONOLITHIC)
    target_sources(kggml_runtime_tests PRIVATE test_backend_modules.cpp)
    # #317: kggml/backend_transfer.hpp through a fake backend buffer (ggml-backend-impl.h) and libggml-base's
    # ggml_backend_tensor_set().
    target_sources(kggml_runtime_tests PRIVATE test_backend_transfer.cpp)
    target_include_directories(kggml_runtime_tests SYSTEM PRIVATE ${KGGML_GGML_SOURCE_DIR}/src)
    foreach(_fake IN ITEMS good bad)
        add_library(kggml_fake_backend_${_fake} MODULE fake_backend_module.cpp)
        target_include_directories(
            kggml_fake_backend_${_fake}
            PRIVATE ${KGGML_GGML_SOURCE_DIR}/include ${KGGML_GGML_SOURCE_DIR}/src
        )
        target_compile_definitions(
            kggml_fake_backend_${_fake}
            PRIVATE GGML_BACKEND_DL GGML_BACKEND_SHARED GGML_BACKEND_BUILD
        )
        add_dependencies(kggml_runtime_tests kggml_fake_backend_${_fake})
        # Test-only modules stay out of lib/ and bin/, which hold the runtime's shipped libraries (binary audits read them).
        set_target_properties(
            kggml_fake_backend_${_fake}
            PROPERTIES
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules"
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules"
        )
    endforeach()
    target_compile_definitions(kggml_fake_backend_good PRIVATE KGGML_FAKE_BACKEND_NAME="KggmlFake")
    target_compile_definitions(
        kggml_fake_backend_bad
        PRIVATE KGGML_FAKE_BACKEND_NAME="KggmlFakeBad" KGGML_FAKE_BAD_API_VERSION=1
    )
    target_compile_definitions(
        kggml_runtime_tests
        PRIVATE
            KGGML_TEST_BACKEND_MODULE="$<TARGET_FILE:kggml_fake_backend_good>"
            KGGML_TEST_BAD_BACKEND_MODULE="$<TARGET_FILE:kggml_fake_backend_bad>"
    )
endif()

gtest_discover_tests(kggml_runtime_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-runtime")

# The patched ggml-opencl.cpp of :kggml-runtime-opencl on a stub OpenCL library (#564): several engines at once, no
# device. Linux hosts only: that is where CI runs ThreadSanitizer, and the module itself ships for Android only.
set(KGGML_OPENCL_NATIVE_DIR "${PROJECT_SOURCE_DIR}/../../kggml-runtime-opencl/native")
set(KGGML_OPENCL_HEADERS_DIR "${KGGML_OPENCL_NATIVE_DIR}/third_party/OpenCL-Headers")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING AND NOT KGGML_RUNTIME_MONOLITHIC)
    if(NOT EXISTS "${KGGML_OPENCL_HEADERS_DIR}/CL/cl.h")
        message(FATAL_ERROR "missing ${KGGML_OPENCL_HEADERS_DIR}: run `git submodule update --init` (OpenCL-Headers)")
    endif()
    include("${KGGML_OPENCL_NATIVE_DIR}/cmake/kggml-ggml-opencl-patch.cmake")
    set(_opencl_source_dir "${KGGML_GGML_SOURCE_DIR}/src/ggml-opencl")
    set(_opencl_patched "${CMAKE_CURRENT_BINARY_DIR}/kggml-patched/ggml-opencl.cpp")
    kggml_patch_ggml_opencl("${_opencl_source_dir}/ggml-opencl.cpp" "${_opencl_patched}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_opencl_source_dir}/ggml-opencl.cpp")
    # Upstream code, so without the first-party warnings. The options are the Android build's, except that the kernel
    # sources are not embedded: the stub never compiles them.
    add_library(kggml_test_ggml_opencl STATIC "${_opencl_patched}" "${_opencl_source_dir}/cl-program-cache.cpp")
    target_include_directories(
        kggml_test_ggml_opencl
        SYSTEM
        PRIVATE "${_opencl_source_dir}" "${KGGML_GGML_SOURCE_DIR}/src" "${KGGML_OPENCL_HEADERS_DIR}"
    )
    target_compile_definitions(
        kggml_test_ggml_opencl
        PRIVATE GGML_OPENCL_SOA_Q GGML_OPENCL_USE_ADRENO_KERNELS GGML_OPENCL_TARGET_VERSION=300
    )
    target_link_libraries(kggml_test_ggml_opencl PUBLIC kggml::ggml)
    set_target_properties(kggml_test_ggml_opencl PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test-modules")

    add_executable(kggml_opencl_tests opencl/test_opencl_backend.cpp opencl/stub_opencl.cpp)
    target_include_directories(kggml_opencl_tests SYSTEM PRIVATE "${KGGML_OPENCL_HEADERS_DIR}")
    target_compile_definitions(kggml_opencl_tests PRIVATE CL_TARGET_OPENCL_VERSION=300)
    target_link_libraries(kggml_opencl_tests PRIVATE kggml_test_ggml_opencl GTest::gtest_main)
    kggml_test_warnings(kggml_opencl_tests)
    gtest_discover_tests(kggml_opencl_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-runtime" TIMEOUT 120)
endif()
