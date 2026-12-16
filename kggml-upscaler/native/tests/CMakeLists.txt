# kggml_upscaler GoogleTest / CTest suite (enabled with -DKGGML_UPSCALER_BUILD_TESTS=ON).

include(FetchContent)

option(KGGML_UPSCALER_USE_SYSTEM_GTEST "kggml-upscaler: use an installed GTest package instead of FetchContent" OFF)

if(KGGML_UPSCALER_USE_SYSTEM_GTEST)
    find_package(GTest 1.15 REQUIRED)
else()
    # googletest v1.18.0, pinned by commit SHA (test-only dependency, never shipped). Same pin as kggml-runtime.
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG 063de7e9578f82b369302001269680b4b1553359 # v1.18.0
        EXCLUDE_FROM_ALL
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

if(NOT KGGML_UPSCALER_TEST_HOOKS)
    message(FATAL_ERROR "the kggml-upscaler tests need KGGML_UPSCALER_TEST_HOOKS=ON")
endif()

add_executable(kggml_upscaler_tests test_upscaler.cpp test_errors.cpp fixtures.cpp)

target_include_directories(
    kggml_upscaler_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${KGGML_SHARED_INCLUDE_DIR}
)
# kggml::runtime / kggml::ggml (GGML_MAX_NAME=128) for the gguf_* fixture writer; ggml.h for the logger checks.
target_link_libraries(
    kggml_upscaler_tests
    PRIVATE kggml::upscaler kggml::runtime kggml::ggml GTest::gtest_main Threads::Threads ${CMAKE_DL_LIBS}
)
target_compile_definitions(
    kggml_upscaler_tests
    PRIVATE
        KGGML_TEST_EXPECT_UPSCALER_VERSION="${PROJECT_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_VERSION="${KGGML_UPSCALER_UPSTREAM_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_COMMIT="${KGGML_UPSCALER_UPSTREAM_COMMIT}"
        KGGML_UPSCALER_TEST_HOOKS=1
)
if(MSVC)
    target_compile_options(kggml_upscaler_tests PRIVATE /EHsc /utf-8)
endif()
kggml_test_warnings(kggml_upscaler_tests)

# Windows has no RPATH: put the runtime / ggml DLLs (imported from the kggml-runtime build) next to the tests.
kggml_copy_runtime_dlls(kggml_upscaler_tests)

gtest_discover_tests(kggml_upscaler_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-upscaler")

# #292: the build-tree patch of src/upscaler.cpp applies to the pinned sources and refuses sources it does not fit.
add_test(
    NAME UpscalerPatch.FreeOnThrowAndLogger
    COMMAND
        ${CMAKE_COMMAND} "-DKGGML_SD_SRC_DIR=${KGGML_UPSCALER_SD_SOURCE_DIR}/src"
        "-DKGGML_UPSCALER_PATCH_SCRIPT=${PROJECT_SOURCE_DIR}/cmake/kggml-upscaler-patch.cmake"
        "-DKGGML_SD_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/upscaler-patch-test" -P
        "${CMAKE_CURRENT_SOURCE_DIR}/upscaler_patch_test.cmake"
)
set_tests_properties(UpscalerPatch.FreeOnThrowAndLogger PROPERTIES LABELS "kggml-upscaler")
