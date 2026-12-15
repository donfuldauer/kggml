// tiny_silero_model.hpp - writes synthetic Silero VAD models (whisper.cpp's "silero-16k" ggml format) for tests (#302).
//
// The files have the real model's architecture and shapes (whisper.cpp's VAD graph is fixed: 512-sample windows, a
// 258 x 256 STFT basis, four 1-D convolutions 129 -> 128 -> 64 -> 64 -> 128, a 128-wide LSTM and a final 1x1
// convolution) with seeded pseudo-random weights, so no Silero weights are committed or downloaded. Generated at test
// time; the Kotlin twin TinySileroModel.kt (commonTest) writes the same bytes and asserts the same SHA-256.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kggml::test {

enum class SileroVariant {
    RANDOM, // final bias 0: probabilities vary with the input (equivalence tests)
    ALWAYS, // final bias +100: every probability is ~1 (speech everywhere)
    NEVER,  // final bias -100: every probability is ~0 (no speech)
};

/// The model file contents of `variant`.
std::vector<uint8_t> tiny_silero_bytes(SileroVariant variant);

/// Path of the `variant` model, written once per test process under the GoogleTest temp dir.
const std::string & tiny_silero_model_path(SileroVariant variant);

/// A RANDOM model whose header declares 5 encoder layers (whisper.cpp only accepts 4).
const std::string & tiny_silero_bad_layers_path();

/// The RANDOM model cut off in the middle of its tensors.
const std::string & tiny_silero_truncated_path();

/// The RANDOM fixture's complete header with no tensor after it (a download cut short right after the header).
const std::string & tiny_silero_header_only_path();

/// The RANDOM fixture missing the last two bytes of its final tensor's payload (a download cut short at the very end).
const std::string & tiny_silero_short_last_tensor_path();

/// Lower-case hex SHA-256 of `bytes`.
std::string sha256_hex(const std::vector<uint8_t> & bytes);

/// SHA-256 of tiny_silero_bytes() per variant (also asserted by TinySileroModelTest.kt).
inline constexpr const char * kTinySileroSha256Random =
    "ca4232b57ba9a0d2c8844478e77b9313a2a3dd3bc762d6e73a70cfd2dd948ab8";
inline constexpr const char * kTinySileroSha256Always =
    "aaa7ce4632dc40f5d80a848a1e093620fba81b29b860b2dd81ecb87e844da33c";
inline constexpr const char * kTinySileroSha256Never =
    "b1a30bef9b2a562d4553655e2ad533eebd529e339cb8bf8d73d4498003848258";

} // namespace kggml::test
