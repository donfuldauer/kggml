# kggml_llama GoogleTest / CTest suite (enabled with -DKGGML_LLAMA_BUILD_TESTS=ON).

include(FetchContent)

option(KGGML_LLAMA_USE_SYSTEM_GTEST "kggml-llama: use an installed GTest package instead of FetchContent" OFF)

if(KGGML_LLAMA_USE_SYSTEM_GTEST)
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

add_executable(
    kggml_llama_tests
    test_decode_batch.cpp
    test_embed_batch.cpp
    test_errors.cpp
    test_model.cpp
    test_model_source.cpp
    test_context.cpp
    test_score.cpp
    test_abort.cpp
    test_sampler.cpp
    test_chat.cpp
    test_flash_attention.cpp
    test_shift.cpp
    test_kv_cache.cpp
    test_recurrent.cpp
    test_lora.cpp
    test_positions.cpp
    test_rerank.cpp
    test_shared_model.cpp
    test_speculative.cpp
    tiny_model.cpp
)

target_include_directories(kggml_llama_tests PRIVATE ${PROJECT_SOURCE_DIR}/src ${KGGML_SHARED_INCLUDE_DIR})
target_link_libraries(kggml_llama_tests PRIVATE kggml::llama GTest::gtest_main Threads::Threads)
target_compile_definitions(
    kggml_llama_tests
    PRIVATE
        KGGML_TEST_EXPECT_LLAMA_VERSION="${PROJECT_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_VERSION="${KGGML_LLAMA_UPSTREAM_VERSION}"
        KGGML_TEST_EXPECT_UPSTREAM_COMMIT="${KGGML_LLAMA_UPSTREAM_COMMIT}"
        KGGML_TEST_TEMPLATES_DIR="${KGGML_LLAMA_SOURCE_DIR}/models/templates" # chat templates read by test_chat.cpp
        $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>
)
if(MSVC)
    target_compile_options(kggml_llama_tests PRIVATE /EHsc /utf-8)
endif()
kggml_test_warnings(kggml_llama_tests)

# Windows has no RPATH: put the runtime / ggml DLLs (imported from the kggml-runtime build) next to the tests.
kggml_copy_runtime_dlls(kggml_llama_tests)

gtest_discover_tests(kggml_llama_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-llama")

# The multimodal add-on (libkggml_llama_mtmd, #450) has its own suite: kggml_llama_tests above links the engine only,
# which proves the engine works without the add-on.
add_executable(
    kggml_llama_mtmd_tests
    test_mtmd.cpp
    test_mtmd_audio.cpp
    test_mtmd_shared.cpp
    test_mtmd_tts.cpp
    test_mtmd_video.cpp
    tiny_model.cpp
    tiny_tts_model.cpp
)
target_include_directories(
    kggml_llama_mtmd_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/mtmd ${KGGML_SHARED_INCLUDE_DIR}
)
target_link_libraries(kggml_llama_mtmd_tests PRIVATE kggml::llama_mtmd kggml::llama GTest::gtest_main Threads::Threads)
target_compile_definitions(kggml_llama_mtmd_tests PRIVATE $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>)
if(MSVC)
    target_compile_options(kggml_llama_mtmd_tests PRIVATE /EHsc /utf-8)
endif()
kggml_test_warnings(kggml_llama_mtmd_tests)
kggml_copy_runtime_dlls(kggml_llama_mtmd_tests)
gtest_discover_tests(kggml_llama_mtmd_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-llama")

# The agent add-on (libkggml_llama_agent, #407): llama.cpp's chat layer, tested with the templates and reply strings of
# llama.cpp's own tests/test-chat.cpp.
add_executable(kggml_llama_agent_tests test_agent.cpp tiny_model.cpp)
target_include_directories(
    kggml_llama_agent_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/agent ${KGGML_SHARED_INCLUDE_DIR}
)
target_link_libraries(
    kggml_llama_agent_tests
    PRIVATE kggml::llama_agent kggml::llama GTest::gtest_main Threads::Threads
)
target_compile_definitions(
    kggml_llama_agent_tests
    PRIVATE
        KGGML_TEST_TEMPLATES_DIR="${KGGML_LLAMA_SOURCE_DIR}/models/templates"
        $<$<BOOL:${KGGML_LLAMA_TEST_HOOKS}>:KGGML_LLAMA_TEST_HOOKS=1>
)
if(MSVC)
    target_compile_options(kggml_llama_agent_tests PRIVATE /EHsc /utf-8)
endif()
kggml_test_warnings(kggml_llama_agent_tests)
kggml_copy_runtime_dlls(kggml_llama_agent_tests)
gtest_discover_tests(kggml_llama_agent_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "kggml-llama")

# Fuzz targets (GBNF grammars, KV-cache snapshots, libmtmd images): replayed over their seed corpus here, or built for
# libFuzzer with KGGML_LLAMA_FUZZ=ON (tests/fuzz/CMakeLists.txt).
add_subdirectory(fuzz)
