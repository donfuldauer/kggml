# kggml-llama fuzz targets (issue #204): fuzz_grammar (GBNF constraints), fuzz_state (KV-cache snapshot restore),
# fuzz_image (in-memory images handed to libmtmd), fuzz_audio (in-memory audio clips handed to libmtmd, issue #297), fuzz_chat_template (chat templates run by the Jinja engine, issue
# #289), fuzz_sampler (every kggml_llama_sampler_params field, issue #298), fuzz_lora (LoRA adapter files, issue #296). Added by tests/CMakeLists.txt with the GoogleTest suite.
#
# Unlike the whisper PCM targets they drive the real library (kggml::llama, llama.cpp and libmtmd) on the generated
# tiny model and projector (tests/tiny_model.cpp), so they are built inside the kggml-llama project:
#   - by default as *_replay executables (the whisper fuzz harness's replay_main.cpp) that CTest runs over the
#     generated seed corpus on every PR, with any compiler;
#   - with KGGML_LLAMA_FUZZ=ON (Clang) as libFuzzer targets, the whole kggml_llama library instrumented with
#     -fsanitize=fuzzer-no-link,address,undefined against an ASan + UBSan :kggml-runtime build (Clang as well).
#     scripts/ci/native-sanitizers.sh fuzz builds them into build/native-llama-fuzz and runs each for
#     KGGML_FUZZ_SECONDS.

set(_kggml_fuzz_harness "${PROJECT_SOURCE_DIR}/../../kggml-whisper/native/tests/fuzz")

add_library(kggml_llama_fuzz_fixture STATIC ${PROJECT_SOURCE_DIR}/tests/tiny_model.cpp)
target_compile_definitions(kggml_llama_fuzz_fixture PUBLIC KGGML_TINY_MODEL_STANDALONE=1)
target_include_directories(kggml_llama_fuzz_fixture PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kggml_llama_fuzz_fixture PUBLIC kggml::llama kggml::ggml)

set(_kggml_llama_fuzz_targets
    grammar
    state
    image
    audio
    chat_template
    sampler
    lora
)
foreach(_target IN LISTS _kggml_llama_fuzz_targets)
    if(KGGML_LLAMA_FUZZ)
        add_executable(fuzz_llama_${_target} fuzz_${_target}.cpp)
        target_link_options(fuzz_llama_${_target} PRIVATE -fsanitize=fuzzer)
    else()
        add_executable(fuzz_llama_${_target} fuzz_${_target}.cpp ${_kggml_fuzz_harness}/replay_main.cpp)
    endif()
    target_link_libraries(fuzz_llama_${_target} PRIVATE kggml_llama_fuzz_fixture)
    if(_target STREQUAL "image" OR _target STREQUAL "audio")
        # Images and audio go through the multimodal add-on (libkggml_llama_mtmd, #450).
        target_link_libraries(fuzz_llama_${_target} PRIVATE kggml::llama_mtmd)
    endif()
    kggml_test_warnings(fuzz_llama_${_target})
endforeach()

add_executable(kggml_llama_fuzz_corpus make_corpus.cpp)
target_link_libraries(kggml_llama_fuzz_corpus PRIVATE kggml_llama_fuzz_fixture)
# The chat_template seeds are the real templates shipped in the llama.cpp submodule (read when the corpus is written).
target_compile_definitions(
    kggml_llama_fuzz_corpus
    PRIVATE KGGML_TEST_TEMPLATES_DIR="${KGGML_LLAMA_SOURCE_DIR}/models/templates"
)
kggml_test_warnings(kggml_llama_fuzz_corpus)

foreach(
    _exe
    IN
    ITEMS
        kggml_llama_fuzz_corpus
        fuzz_llama_grammar
        fuzz_llama_state
        fuzz_llama_image
        fuzz_llama_audio
        fuzz_llama_chat_template
        fuzz_llama_sampler
        fuzz_llama_lora
)
    kggml_copy_runtime_dlls(${_exe})
endforeach()

if(NOT KGGML_LLAMA_FUZZ)
    set(_corpus "${CMAKE_CURRENT_BINARY_DIR}/corpus")
    add_test(NAME llama_fuzz_corpus COMMAND kggml_llama_fuzz_corpus "${_corpus}")
    set_tests_properties(llama_fuzz_corpus PROPERTIES FIXTURES_SETUP kggml_llama_fuzz_corpus LABELS "kggml-llama")
    foreach(_target IN LISTS _kggml_llama_fuzz_targets)
        add_test(NAME fuzz_llama_${_target}_replay COMMAND fuzz_llama_${_target} "${_corpus}/${_target}")
        set_tests_properties(
            fuzz_llama_${_target}_replay
            PROPERTIES FIXTURES_REQUIRED kggml_llama_fuzz_corpus LABELS "kggml-llama"
        )
    endforeach()
endif()
