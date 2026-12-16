// fixtures.hpp - RAII helpers and generated (never committed) model-file fixtures for the kggml_upscaler tests.
#pragma once

#include "kggml_upscaler.h"
#include "kggml_upscaler_testing.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kggml::test {

struct UpscalerDeleter {
    void operator()(kggml_upscaler * u) const noexcept { kggml_upscaler_free(u); }
};
using UpscalerPtr = std::unique_ptr<kggml_upscaler, UpscalerDeleter>;

/// Owns a kggml_upscaler_image (freed with kggml_upscaler_image_free()).
struct Image {
    kggml_upscaler_image img{};
    Image() = default;
    Image(const Image &) = delete;
    Image & operator=(const Image &) = delete;
    Image(Image &&) = delete;
    Image & operator=(Image &&) = delete;
    ~Image() { kggml_upscaler_image_free(&img); }
    kggml_upscaler_image * out() { return &img; }
};

/// A deterministic RGB8 test image (pixel (x, y) = {x * 16, y * 16, (x + y) * 8}, wrapping) and its view.
struct Rgb {
    std::vector<uint8_t> pixels;
    kggml_upscaler_image_view view{};
    Rgb(uint32_t width, uint32_t height, uint32_t channels = 3);
};

inline UpscalerPtr make_stub(int32_t scale) {
    kggml_upscaler * u = nullptr;
    EXPECT_EQ(kggml_upscaler_test_create_stub(scale, &u), KGGML_STATUS_OK) << kggml_upscaler_last_error();
    return UpscalerPtr(u);
}

/// The params keep `model_path`'s pointer: pass a string literal or a string that outlives every use of the params.
inline kggml_upscaler_params cpu_params(const char * model_path) {
    kggml_upscaler_params p{};
    EXPECT_EQ(kggml_upscaler_default_params(&p), KGGML_STATUS_OK);
    p.model_path = model_path;
    p.n_threads = 2;
    return p;
}

inline kggml_upscaler_params cpu_params(const std::string & model_path) {
    return cpu_params(model_path.c_str());
}

/// A temporary string would leave the params with a dangling model_path.
kggml_upscaler_params cpu_params(std::string && model_path) = delete;

/// <gtest temp dir>/<stem><pid>-<n><ext>, unique per call.
std::string temp_path(const char * stem, const char * ext);

/// Writes `bytes` verbatim to a fresh temp file and returns its path.
std::string write_file(const char * stem, const char * ext, const std::string & bytes);

/// Writes a valid GGUF (via the ggml gguf_* API of the shared runtime) holding one F32 tensor of `n_floats`
/// deterministic values named `tensor_name`. It is a well-formed file but not an ESRGAN model.
std::string write_gguf(const char * stem, const std::string & tensor_name, int64_t n_floats);

/// The bytes of the tiny synthetic ESRGAN model (see write_tiny_esrgan()); TinyEsrganModel.kt writes the same bytes.
std::string tiny_esrgan_bytes(int32_t scale);

/// Writes tiny_esrgan_bytes(scale) to a fresh temp .gguf and returns its path.
std::string write_tiny_esrgan(int32_t scale);

/// Reads a whole file.
std::string read_file(const std::string & path);

} // namespace kggml::test
