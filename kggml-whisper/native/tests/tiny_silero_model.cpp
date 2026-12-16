// tiny_silero_model.cpp - see tiny_silero_model.hpp.
#include "tiny_silero_model.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>

#if defined(_WIN32)
#    include <process.h>
#    define KGGML_SILERO_GETPID _getpid
#else
#    include <unistd.h>
#    define KGGML_SILERO_GETPID getpid
#endif

namespace kggml::test {
namespace {

constexpr uint32_t kGgmlMagic = 0x67676d6c; // "ggml"
constexpr int32_t kWindow = 512;
constexpr int32_t kContext = 64;
constexpr int32_t kHidden = 128;
constexpr std::array<std::array<int32_t, 2>, 4> kEncoder = {{{129, 128}, {128, 64}, {64, 64}, {64, 128}}};
constexpr int32_t kKernel = 3;

/// IEEE-754 binary32 -> binary16, round-to-nearest-even (normal values; tiny ones flush to zero). Same as tiny_model.cpp.
uint16_t to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

class Writer {
public:
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes_.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void str(const std::string & s) { bytes_.insert(bytes_.end(), s.begin(), s.end()); }

    /// Next pseudo-random value in [-scale, scale] (LCG, same sequence as tiny_model.cpp and TinySileroModel.kt).
    float next(float scale) {
        state_ = state_ * 1664525u + 1013904223u;
        return scale * (static_cast<float>(state_ >> 8) / 8388608.0f - 1.0f);
    }

    /// A tensor of random values in [-scale, scale] plus `offset`, F16 or F32.
    void tensor(const std::string & name, const std::vector<int32_t> & ne, bool f16, float scale, float offset = 0.0f) {
        i32(static_cast<int32_t>(ne.size()));
        i32(static_cast<int32_t>(name.size()));
        i32(f16 ? 1 : 0);
        size_t n = 1;
        for (const int32_t d : ne) {
            i32(d);
            n *= static_cast<size_t>(d);
        }
        str(name);
        for (size_t i = 0; i < n; ++i) {
            const float v = next(scale) + offset;
            if (f16) {
                const uint16_t h = to_f16(v);
                bytes_.push_back(static_cast<uint8_t>(h & 0xffu));
                bytes_.push_back(static_cast<uint8_t>(h >> 8));
            } else {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof bits);
                u32(bits);
            }
        }
    }

    std::vector<uint8_t> take() { return std::move(bytes_); }

private:
    std::vector<uint8_t> bytes_;
    uint32_t state_ = 20250302u;
};

std::vector<uint8_t> silero_bytes(SileroVariant variant, int32_t encoder_layers, bool header_only = false) {
    Writer w;
    w.u32(kGgmlMagic);
    const std::string type = "silero-16k";
    w.i32(static_cast<int32_t>(type.size()));
    w.str(type);
    for (const int32_t v : {6, 2, 0, kWindow, kContext, encoder_layers}) w.i32(v);
    for (const auto & layer : kEncoder) {
        w.i32(layer[0]);
        w.i32(layer[1]);
        w.i32(kKernel);
    }
    for (const int32_t v : {kHidden, kHidden, kHidden, 1}) w.i32(v); // LSTM input / hidden, final conv in / out
    if (header_only) return w.take();

    // Tensor order of whisper.cpp's models/convert-silero-vad-to-ggml.py.
    for (size_t i = 0; i < kEncoder.size(); ++i) {
        const std::string p = "_model.encoder." + std::to_string(i) + ".reparam_conv.";
        w.tensor(p + "weight", {kKernel, kEncoder[i][0], kEncoder[i][1]}, true, 0.15f);
        w.tensor(p + "bias", {kEncoder[i][1]}, false, 0.05f);
    }
    w.tensor("_model.decoder.rnn.weight_ih", {kHidden, 4 * kHidden}, false, 0.2f);
    w.tensor("_model.decoder.rnn.weight_hh", {kHidden, 4 * kHidden}, false, 0.2f);
    w.tensor("_model.decoder.rnn.bias_ih", {4 * kHidden}, false, 0.1f);
    w.tensor("_model.decoder.rnn.bias_hh", {4 * kHidden}, false, 0.1f);
    w.tensor("_model.decoder.decoder.2.weight", {kHidden}, true, 4.0f);
    const float bias = variant == SileroVariant::ALWAYS ? 100.0f : variant == SileroVariant::NEVER ? -100.0f : 0.0f;
    w.tensor("_model.decoder.decoder.2.bias", {1}, false, 0.0f, bias);
    w.tensor("_model.stft.forward_basis_buffer", {256, 1, 258}, true, 0.2f);
    return w.take();
}

std::string write_file(const std::string & name, const std::vector<uint8_t> & bytes) {
    const std::string path =
        ::testing::TempDir() + "kggml-silero-" + name + "-" + std::to_string(KGGML_SILERO_GETPID()) + ".bin";
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path);
    return path;
}

// ---- SHA-256 (FIPS 180-4) ------------------------------------------------------------------------------------

constexpr std::array<uint32_t, 64> kK = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

} // namespace

std::string sha256_hex(const std::vector<uint8_t> & bytes) {
    std::array<uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::vector<uint8_t> msg(bytes);
    const uint64_t bit_len = static_cast<uint64_t>(bytes.size()) * 8u;
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) msg.push_back(0);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (8 * i)) & 0xffu));
    std::array<uint32_t, 64> w{};
    for (size_t chunk = 0; chunk < msg.size(); chunk += 64) {
        for (size_t i = 0; i < 16; ++i) {
            const size_t o = chunk + 4 * i;
            w[i] = (static_cast<uint32_t>(msg[o]) << 24) | (static_cast<uint32_t>(msg[o + 1]) << 16) |
                   (static_cast<uint32_t>(msg[o + 2]) << 8) | static_cast<uint32_t>(msg[o + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<uint32_t, 8> v = h;
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const uint32_t ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const uint32_t t1 = v[7] + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const uint32_t t2 = s0 + maj;
            v = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
        }
        for (size_t i = 0; i < 8; ++i) h[i] += v[i];
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    for (const uint32_t x : h) {
        for (int i = 28; i >= 0; i -= 4) out.push_back(kHex[(x >> i) & 0xfu]);
    }
    return out;
}

std::vector<uint8_t> tiny_silero_bytes(SileroVariant variant) {
    return silero_bytes(variant, 4);
}

const std::string & tiny_silero_model_path(SileroVariant variant) {
    static const std::string random = write_file("random", tiny_silero_bytes(SileroVariant::RANDOM));
    static const std::string always = write_file("always", tiny_silero_bytes(SileroVariant::ALWAYS));
    static const std::string never = write_file("never", tiny_silero_bytes(SileroVariant::NEVER));
    switch (variant) {
        case SileroVariant::ALWAYS: return always;
        case SileroVariant::NEVER: return never;
        case SileroVariant::RANDOM:
        default: return random;
    }
}

const std::string & tiny_silero_bad_layers_path() {
    static const std::string path = write_file("bad-layers", silero_bytes(SileroVariant::RANDOM, 5));
    return path;
}

const std::string & tiny_silero_truncated_path() {
    static const std::string path = [] {
        std::vector<uint8_t> bytes = tiny_silero_bytes(SileroVariant::RANDOM);
        bytes.resize(bytes.size() / 2);
        return write_file("truncated", bytes);
    }();
    return path;
}

const std::string & tiny_silero_header_only_path() {
    static const std::string path = write_file("header-only", silero_bytes(SileroVariant::RANDOM, 4, true));
    return path;
}

const std::string & tiny_silero_short_last_tensor_path() {
    static const std::string path = [] {
        std::vector<uint8_t> bytes = tiny_silero_bytes(SileroVariant::RANDOM);
        bytes.resize(bytes.size() - 2); // ends inside the final tensor's payload
        return write_file("short-last-tensor", bytes);
    }();
    return path;
}

} // namespace kggml::test
