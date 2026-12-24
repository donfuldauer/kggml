// tiny_tts_model.hpp - writes the two tiny speech models of the text-to-speech tests (#414): a Kokoro and a Pocket TTS
// backbone, each with its projector, structurally valid for llama.cpp's loaders and graphs, with constant or
// deterministic pseudo-random weights. Their audio is noise; its length is exact, which is what the tests check.
// Everything is generated at test time through the gguf_* API; nothing is committed. TinySpeechModels.kt in
// kggml-llama's commonTest is a byte-for-byte Kotlin port: change both together.
#pragma once

#include <cstdint>
#include <string>

namespace kggml::test {

constexpr int32_t kTinyTtsSampleRate = 24000;

// Kokoro: one token per known character, one padding token on each end, every token kTinyKokoroFramesPerToken frames of
// 600 samples. Its vocabulary is " ", "a".."z", ".", "," (upper case and digits have no sound). A segment holds at most
// kTinyKokoroContext - 2 characters. Voices: "af_tiny" (the default) and "am_tiny".
constexpr int32_t kTinyKokoroFramesPerToken = 2;
constexpr int32_t kTinyKokoroSamplesPerFrame = 600;
constexpr int32_t kTinyKokoroContext = 64;

/// Samples the tiny Kokoro model makes of `known` characters that fit one segment.
constexpr int64_t tiny_kokoro_samples(int32_t known) {
    return int64_t{known + 2} * kTinyKokoroFramesPerToken * kTinyKokoroSamplesPerFrame;
}

// Pocket TTS: never predicts the end of speech, so a text runs to upstream's frame budget, ceil((tokens / 3 + 2) * 12.5)
// frames of 1920 samples, 8 frames at a time. Voices: "alba" (the default) and "bob"; it can also clone a clip.
constexpr int32_t kTinyPocketSamplesPerFrame = 1920;
constexpr int32_t kTinyPocketFramesPerChunk = 8;

struct TinySpeechModel {
    std::string model;
    std::string mmproj;
};

/// The tiny Kokoro pair, generated once per process.
const TinySpeechModel & tiny_kokoro();

/// The tiny Kokoro pair with a "tts" template (`tokenizer.chat_template.tts`) and a dictionary "words" that maps "hi" to
/// "hello": written anew on each call, removed by the caller.
std::string write_tiny_kokoro_with_template(const char * tts_template);

/// The tiny Pocket TTS pair with its speaker encoder, generated once per process.
const TinySpeechModel & tiny_pocket();

/// The Pocket TTS projector without the speaker encoder, as the published weights come: voices only.
const std::string & tiny_pocket_voices_only_mmproj();

/// The Pocket TTS projector with the speaker encoder and no predefined voices.
const std::string & tiny_pocket_clone_only_mmproj();

} // namespace kggml::test
