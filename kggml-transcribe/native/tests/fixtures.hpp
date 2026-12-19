// fixtures.hpp - RAII helpers and generated (never committed) model-file fixtures for the kggml_transcribe tests.
#pragma once

#include "kggml_transcribe.h"
#include "kggml_transcribe_testing.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kggml::test {

struct ContextDeleter {
    void operator()(kggml_transcribe_context * c) const noexcept { kggml_transcribe_free(c); }
};
using ContextPtr = std::unique_ptr<kggml_transcribe_context, ContextDeleter>;

/// Shape of the generated moonshine_streaming model (random weights; tiny, so a run takes milliseconds).
struct TinyMoonshineOptions {
    std::string architecture = "moonshine_streaming";
    std::string variant = "kggml-test-tiny";
    bool streaming = true;
    /// Decoder position table: bounds the decoded tokens and the audio (max_pos * 4 frames of 5 ms).
    uint32_t max_position_embeddings = 256;
    /// Drop this tensor from the file (a broken model).
    std::string omit_tensor;
};

/// <gtest temp dir>/<stem><pid>-<n><ext>, unique per call.
std::string temp_path(const char * stem, const char * ext);

/// Writes `bytes` verbatim to a fresh temp file and returns its path.
std::string write_file(const char * stem, const char * ext, const std::string & bytes);

/// Writes a GGUF moonshine_streaming model with random (deterministic) weights through the runtime's gguf_* API:
/// one encoder and one decoder layer of width 8, a byte-fallback BPE vocabulary of 264 tokens. It loads and runs like
/// a real model of the family but transcribes nothing meaningful.
std::string write_tiny_moonshine(const TinyMoonshineOptions & options = {});

/// `seconds` of deterministic 16 kHz noise in [-0.5, 0.5].
std::vector<float> noise(double seconds, uint32_t seed = 1);

/// Loads `path` on the CPU with one thread; fails the test on error.
ContextPtr load(const std::string & path);

} // namespace kggml::test
