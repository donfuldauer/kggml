# kggml-whisper fuzz targets: fuzz_resampler, fuzz_pcm (PCM path, issue #151), fuzz_vad_splice (Silero VAD splice and
# time mapping, #302).
#
# Standalone project, independent of the :kggml-runtime build: the targets compile the PCM sources of the runtime
# (kggml-runtime/native/src/pcm.cpp, resampler.cpp; kggml_pcm.h, #402) and whisper's VAD splice directly, which only
# need the runtime's headers. Run through
# scripts/ci/native-sanitizers.sh fuzz (nightly CI, `ci-local.sh --only sanitizers`), or by hand:
#
#   cmake -S kggml-whisper/native/tests/fuzz -B build/native-whisper-fuzz -G Ninja \
#         -DCMAKE_CXX_COMPILER=clang++ -DKGGML_FUZZ=ON
#   cmake --build build/native-whisper-fuzz
#   build/native-whisper-fuzz/fuzz_resampler -max_total_time=60 <corpus copy> kggml-whisper/native/tests/fuzz/corpus/resampler
#
# KGGML_FUZZ=ON needs Clang with libFuzzer (Linux: the libclang-rt-dev package, scripts/ci/setup/linux.sh --fuzz) and
# builds with -fsanitize=fuzzer,address,undefined (the ASan + UBSan flags of issue #138). Without it the same targets
# are built as *_replay executables (replay_main.cpp) that run files / directories once; the regular whisper CTest
# suite builds those too (tests/CMakeLists.txt), so the corpus is replayed on every PR.
cmake_minimum_required(VERSION 3.24)
project(kggml_whisper_fuzz LANGUAGES CXX)

option(KGGML_FUZZ "Build the libFuzzer targets (Clang only) instead of the replay executables" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(_whisper_native "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
get_filename_component(_runtime_native "${_whisper_native}/../../kggml-runtime/native" ABSOLUTE)

if(KGGML_FUZZ)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "KGGML_FUZZ=ON needs Clang (libFuzzer); got ${CMAKE_CXX_COMPILER_ID}")
    endif()
    set(_fuzz_flags
        -fsanitize=fuzzer-no-link,address,undefined
        -fno-sanitize-recover=undefined
        -fno-omit-frame-pointer
        -g
    )
    add_compile_options(${_fuzz_flags})
    add_link_options(-fsanitize=address,undefined)
endif()

# The PCM code under test, built once for both targets.
add_library(
    kggml_whisper_pcm_fuzz
    STATIC
    ${_runtime_native}/src/pcm.cpp
    ${_runtime_native}/src/resampler.cpp
    ${_whisper_native}/src/errors.cpp
    ${_whisper_native}/src/vad_splice.cpp
)
target_include_directories(
    kggml_whisper_pcm_fuzz
    PUBLIC
        ${_whisper_native}/include
        ${_whisper_native}/src
        ${_runtime_native}/include
        ${_runtime_native}/shared/include
)

foreach(_target IN ITEMS resampler pcm vad_splice)
    if(KGGML_FUZZ)
        add_executable(fuzz_${_target} fuzz_${_target}.cpp)
        target_link_options(fuzz_${_target} PRIVATE -fsanitize=fuzzer)
    else()
        add_executable(fuzz_${_target} fuzz_${_target}.cpp replay_main.cpp)
    endif()
    target_link_libraries(fuzz_${_target} PRIVATE kggml_whisper_pcm_fuzz)
    if(NOT MSVC)
        target_compile_options(fuzz_${_target} PRIVATE -Wall -Wextra)
    endif()
endforeach()

# Seed corpus generator (no binary fixtures are committed): kggml_whisper_fuzz_corpus <dir>.
add_executable(kggml_whisper_fuzz_corpus make_corpus.cpp)

if(NOT KGGML_FUZZ)
    enable_testing()
    set(_corpus "${CMAKE_CURRENT_BINARY_DIR}/corpus")
    add_test(NAME fuzz_corpus COMMAND kggml_whisper_fuzz_corpus "${_corpus}")
    set_tests_properties(fuzz_corpus PROPERTIES FIXTURES_SETUP kggml_whisper_fuzz_corpus)
    foreach(_target IN ITEMS resampler pcm vad_splice)
        add_test(NAME fuzz_${_target}_replay COMMAND fuzz_${_target} "${_corpus}/${_target}")
        set_tests_properties(fuzz_${_target}_replay PROPERTIES FIXTURES_REQUIRED kggml_whisper_fuzz_corpus)
    endforeach()
endif()
