# kggml_diffusion GoogleTest / CTest suite (enabled with -DKGGML_DIFFUSION_BUILD_TESTS=ON).

include(FetchContent)

option(KGGML_DIFFUSION_USE_SYSTEM_GTEST "kggml-diffusion: use an installed GTest package instead of FetchContent" OFF)

if(KGGML_DIFFUSION_USE_SYSTEM_GTEST)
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

if(NOT KGGML_DIFFUSION_TEST_HOOKS)
    message(FATAL_ERROR "the kggml-diffusion tests need KGGML_DIFFUSION_TEST_HOOKS=ON")
endif()

add_executable(
    kggml_diffusion_tests
    test_errors.cpp
    test_context.cpp
    test_progress_abort.cpp
    test_gpu_failure.cpp
    test_upload.cpp
    fixtures.cpp
    # #317: UploadFailures (internal, hidden visibility) is compiled straight into the test binary.
    ${PROJECT_SOURCE_DIR}/src/tensor_alloc.cpp
)

target_include_directories(kggml_diffusion_tests PRIVATE ${PROJECT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR})
# test_upload.cpp builds a fake GPU backend buffer (ggml-backend-impl.h).
target_include_directories(kggml_diffusion_tests SYSTEM PRIVATE ${KGGML_DIFFUSION_GGML_SOURCE_DIR}/src)
# kggml::diffusion carries kggml::runtime / kggml::ggml (and GGML_MAX_NAME=128) for the gguf_* fixture writer.
target_link_libraries(kggml_diffusion_tests PRIVATE kggml::diffusion GTest::gtest_main Threads::Threads)
target_compile_definitions(
    kggml_diffusion_tests
    PRIVATE
        KGGML_TEST_EXPECT_DIFFUSION_VERSION="${PROJECT_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_VERSION="${KGGML_DIFFUSION_UPSTREAM_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_COMMIT="${KGGML_DIFFUSION_UPSTREAM_COMMIT}"
        KGGML_DIFFUSION_TEST_HOOKS=1
)
if(MSVC)
    target_compile_options(kggml_diffusion_tests PRIVATE /EHsc /utf-8)
endif()
kggml_test_warnings(kggml_diffusion_tests)

# Windows has no RPATH: put the runtime / ggml DLLs (imported from the kggml-runtime build) next to the tests.
if(WIN32)
    add_custom_command(
        TARGET kggml_diffusion_tests
        POST_BUILD
        COMMAND
            ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:kggml_diffusion_tests>
            $<TARGET_FILE_DIR:kggml_diffusion_tests>
        COMMAND_EXPAND_LISTS
    )
endif()

gtest_discover_tests(kggml_diffusion_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-diffusion")

# #304: the build-tree patch of stable-diffusion.cpp adds kggml_sd_spatial_multiple() and refuses sources that lack the
# accessors it relies on.
add_test(
    NAME DiffusionSdPatch.SpatialMultipleAccessor
    COMMAND
        ${CMAKE_COMMAND} "-DKGGML_SD_SRC_DIR=${KGGML_DIFFUSION_SOURCE_DIR}/src"
        "-DKGGML_SD_PATCH_SCRIPT=${PROJECT_SOURCE_DIR}/cmake/kggml-sd-patch.cmake"
        "-DKGGML_SD_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/sd-patch-test" -P
        "${CMAKE_CURRENT_SOURCE_DIR}/sd_patch_test.cmake"
)
set_tests_properties(DiffusionSdPatch.SpatialMultipleAccessor PROPERTIES LABELS "kggml-diffusion")
