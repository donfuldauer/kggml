// fixtures.cpp - see fixtures.hpp.
#include "fixtures.hpp"

#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

#if defined(_WIN32)
#    include <process.h>
#    define KGGML_GETPID _getpid
#else
#    include <unistd.h>
#    define KGGML_GETPID getpid
#endif

namespace kggml::test {

Rgb::Rgb(uint32_t width, uint32_t height, uint32_t channels) {
    pixels.resize(static_cast<size_t>(width) * height * channels);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t * p = pixels.data() + (static_cast<size_t>(y) * width + x) * channels;
            for (uint32_t c = 0; c < channels; ++c) {
                const uint32_t v = c == 0 ? x * 16u : c == 1 ? y * 16u : (x + y) * 8u;
                p[c] = static_cast<uint8_t>(v & 255u);
            }
        }
    }
    view = kggml_upscaler_image_view{pixels.data(), width, height, channels};
}

std::string temp_path(const char * stem, const char * ext) {
    static std::atomic<int> counter{0};
    return ::testing::TempDir() + stem + std::to_string(KGGML_GETPID()) + "-" + std::to_string(counter.fetch_add(1)) +
           ext;
}

std::string write_file(const char * stem, const char * ext, const std::string & bytes) {
    const std::string path = temp_path(stem, ext);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write " + path);
    return path;
}

std::string write_gguf(const char * stem, const std::string & tensor_name, int64_t n_floats) {
    const std::string path = temp_path(stem, ".gguf");

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4 + static_cast<size_t>(n_floats) * sizeof(float) + 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) throw std::runtime_error("ggml_init failed");
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_floats);
    ggml_set_name(t, tensor_name.c_str());
    auto * data = static_cast<float *>(t->data);
    uint32_t s = 0x9E3779B9u;
    for (int64_t i = 0; i < n_floats; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        data[i] = static_cast<float>(s & 0xFFFF) / 65535.0f - 0.5f;
    }

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "kggml-test");
    gguf_set_val_str(gguf, "general.name", "kggml-upscaler-not-a-model");
    gguf_add_tensor(gguf, t);
    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    gguf_free(gguf);
    ggml_free(ctx);
    if (!ok) throw std::runtime_error("gguf_write_to_file failed for " + path);
    return path;
}

// The tiny ESRGAN: an original-layout (Real-ESRGAN `conv_first` / `body.N` / ...) RRDBNet with NO RRDB block
// (num_block = 0, which the pinned loader accepts: it counts `body.N` tensors), 64 features and 3 -> 64 -> ... -> 3
// channels: conv_first, conv_body, conv_up1 (scale >= 2), conv_up2 (scale 4), conv_hr, conv_last, each a 3x3 conv
// (.weight ne = [3, 3, in, out], .bias ne = [out]) of deterministic xorshift32 values in [-0.05, 0.05]. About 150k
// parameters at x4 (~600 KB F32). MIT (Kggml), generated at test time, never committed (NOTICE). TinyEsrganModel.kt
// (kggml-upscaler/src/commonTest) is a byte-for-byte port; a jvmTest compares the SHA-256 of both.
std::string tiny_esrgan_bytes(int32_t scale) {
    constexpr int64_t kFeat = 64;
    struct Conv {
        const char * name;
        int64_t in;
        int64_t out;
    };
    std::vector<Conv> convs = {{"conv_first", 3, kFeat}, {"conv_body", kFeat, kFeat}};
    if (scale >= 2) convs.push_back({"conv_up1", kFeat, kFeat});
    if (scale == 4) convs.push_back({"conv_up2", kFeat, kFeat});
    convs.push_back({"conv_hr", kFeat, kFeat});
    convs.push_back({"conv_last", kFeat, 3});

    size_t floats = 0;
    for (const Conv & c : convs) floats += static_cast<size_t>(9 * c.in * c.out + c.out);
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (convs.size() * 2 + 2) + floats * sizeof(float) + 4096;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) throw std::runtime_error("ggml_init failed");

    uint32_t s = 0x9E3779B9u;
    const auto fill = [&s](ggml_tensor * t) {
        auto * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            data[i] = (static_cast<float>(s & 0xFFFFFFu) / static_cast<float>(0xFFFFFF) * 2.0f - 1.0f) * 0.05f;
        }
    };

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-esrgan");
    for (const Conv & c : convs) {
        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, c.in, c.out);
        ggml_set_name(w, (std::string(c.name) + ".weight").c_str());
        fill(w);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.out);
        ggml_set_name(b, (std::string(c.name) + ".bias").c_str());
        fill(b);
        gguf_add_tensor(gguf, w);
        gguf_add_tensor(gguf, b);
    }
    const std::string path = temp_path("kggml-tiny-esrgan-", ".gguf");
    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    gguf_free(gguf);
    ggml_free(ctx);
    if (!ok) throw std::runtime_error("gguf_write_to_file failed for " + path);
    std::string bytes = read_file(path);
    static_cast<void>(std::remove(path.c_str())); // only the bytes are kept
    return bytes;
}

std::string write_tiny_esrgan(int32_t scale) {
    return write_file("kggml-tiny-esrgan-", ".gguf", tiny_esrgan_bytes(scale));
}

std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

} // namespace kggml::test
