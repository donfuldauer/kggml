# kggml_transcribe GoogleTest / CTest suite (#402) (enabled with -DKGGML_TRANSCRIBE_BUILD_TESTS=ON).

include(FetchContent)

option(KGGML_TRANSCRIBE_USE_SYSTEM_GTEST "kggml-transcribe: use an installed GTest package instead of FetchContent" OFF)

if(KGGML_TRANSCRIBE_USE_SYSTEM_GTEST)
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

if(NOT KGGML_TRANSCRIBE_TEST_HOOKS)
    message(FATAL_ERROR "the kggml-transcribe tests need KGGML_TRANSCRIBE_TEST_HOOKS=ON")
endif()

add_executable(kggml_transcribe_tests test_transcribe.cpp test_stream_align.cpp fixtures.cpp)

target_include_directories(
    kggml_transcribe_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${KGGML_SHARED_INCLUDE_DIR}
)
# kggml::runtime / kggml::ggml for the gguf_* fixture writer.
target_link_libraries(
    kggml_transcribe_tests
    PRIVATE kggml::transcribe kggml::runtime kggml::ggml GTest::gtest_main Threads::Threads ${CMAKE_DL_LIBS}
)
target_compile_definitions(
    kggml_transcribe_tests
    PRIVATE
        KGGML_TEST_EXPECT_TRANSCRIBE_VERSION="${PROJECT_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_VERSION="${KGGML_TRANSCRIBE_UPSTREAM_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_COMMIT="${KGGML_TRANSCRIBE_UPSTREAM_COMMIT}"
        KGGML_TRANSCRIBE_TEST_HOOKS=1
)
if(MSVC)
    target_compile_options(kggml_transcribe_tests PRIVATE /EHsc /utf-8)
endif()
kggml_test_warnings(kggml_transcribe_tests)

# Windows has no RPATH: put the runtime / ggml DLLs (imported from the kggml-runtime build) next to the tests.
kggml_copy_runtime_dlls(kggml_transcribe_tests)

gtest_discover_tests(kggml_transcribe_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-transcribe")

# #403: the FastConformer add-on, in its own executable (kggml_transcribe_tests checks a process without it).
if(KGGML_TRANSCRIBE_BUILD_FASTCONFORMER)
    add_executable(kggml_transcribe_fastconformer_tests test_fastconformer.cpp fixtures.cpp)
    target_include_directories(
        kggml_transcribe_fastconformer_tests
        PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${KGGML_SHARED_INCLUDE_DIR}
    )
    target_link_libraries(
        kggml_transcribe_fastconformer_tests
        PRIVATE
            kggml::transcribe_fastconformer
            kggml::transcribe
            kggml::runtime
            kggml::ggml
            GTest::gtest_main
            Threads::Threads
            ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(kggml_transcribe_fastconformer_tests PRIVATE KGGML_TRANSCRIBE_TEST_HOOKS=1)
    if(MSVC)
        target_compile_options(kggml_transcribe_fastconformer_tests PRIVATE /EHsc /utf-8)
    endif()
    kggml_test_warnings(kggml_transcribe_fastconformer_tests)
    kggml_copy_runtime_dlls(kggml_transcribe_fastconformer_tests)
    gtest_discover_tests(
        kggml_transcribe_fastconformer_tests
        DISCOVERY_MODE PRE_TEST
        PROPERTIES LABELS "kggml-transcribe"
    )
endif()

# #402: the build-tree patches of transcribe.cpp apply to the pinned sources and refuse sources they do not fit.
add_test(
    NAME TranscribePatch.PinnedSourcesAndRefusals
    COMMAND
        ${CMAKE_COMMAND} "-DKGGML_TRANSCRIBE_SRC_DIR=${KGGML_TRANSCRIBE_SOURCE_DIR}/src"
        "-DKGGML_TRANSCRIBE_PATCH_SCRIPT=${PROJECT_SOURCE_DIR}/cmake/kggml-transcribe-patch.cmake"
        "-DKGGML_TRANSCRIBE_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/transcribe-patch-test" -P
        "${CMAKE_CURRENT_SOURCE_DIR}/transcribe_patch_test.cmake"
)
set_tests_properties(TranscribePatch.PinnedSourcesAndRefusals PROPERTIES LABELS "kggml-transcribe")
