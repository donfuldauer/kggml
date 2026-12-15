// audio_clips.hpp - in-memory audio test clips for the kggml_llama_mtmd audio tests and fuzz seeds (#297): synthesized
// sine sweeps, 16-bit PCM WAV files and FLAC files (verbatim subframes, so no encoder is needed). Nothing is written to
// disk or committed.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace kggml::test {

/// Deterministic sine sweep (200 Hz -> 2 kHz over `seconds`, amplitude 0.5) sampled at `rate` Hz.
inline std::vector<float> sweep(double seconds, int32_t rate) {
    constexpr double kPi = 3.14159265358979323846;
    const auto n = static_cast<size_t>(seconds * rate);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / rate;
        const double phase = 2.0 * kPi * (200.0 * t + 1800.0 * t * t / (2.0 * seconds));
        out[i] = static_cast<float>(0.5 * std::sin(phase));
    }
    return out;
}

inline int16_t to_s16(float v) {
    const float scaled = std::round(v * 32768.0f);
    return static_cast<int16_t>(std::clamp(scaled, -32768.0f, 32767.0f));
}

inline std::vector<int16_t> to_s16(const std::vector<float> & in) {
    std::vector<int16_t> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = to_s16(in[i]);
    return out;
}

/// Every sample repeated `channels` times (interleaved, identical channels).
template <typename T>
std::vector<T> duplicate_channels(const std::vector<T> & mono, int32_t channels) {
    std::vector<T> out;
    out.reserve(mono.size() * static_cast<size_t>(channels));
    for (const T v : mono) {
        for (int32_t c = 0; c < channels; ++c) out.push_back(v);
    }
    return out;
}

/// A 16-bit PCM WAV file (RIFF, "fmt " chunk, "data" chunk) of interleaved samples.
inline std::vector<uint8_t> wav_s16(const std::vector<int16_t> & interleaved, int32_t rate, int32_t channels) {
    const auto data_bytes = static_cast<uint32_t>(interleaved.size() * sizeof(int16_t));
    std::vector<uint8_t> out;
    // The buffer is passed explicitly, so the appends are visible side effects (CodeQL cpp/useless-expression).
    const auto put = [](std::vector<uint8_t> & o, uint32_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) o.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    const auto tag = [](std::vector<uint8_t> & o, const char * t) { o.insert(o.end(), t, t + 4); };
    tag(out, "RIFF");
    put(out, 36 + data_bytes, 4);
    tag(out, "WAVE");
    tag(out, "fmt ");
    put(out, 16, 4);
    put(out, 1, 2); // PCM
    put(out, static_cast<uint32_t>(channels), 2);
    put(out, static_cast<uint32_t>(rate), 4);
    put(out, static_cast<uint32_t>(rate * channels * 2), 4); // byte rate
    put(out, static_cast<uint32_t>(channels * 2), 2);        // block align
    put(out, 16, 2);                                         // bits per sample
    tag(out, "data");
    put(out, data_bytes, 4);
    for (const int16_t s : interleaved) put(out, static_cast<uint16_t>(s), 2);
    return out;
}

namespace detail {

inline uint8_t flac_crc8(const uint8_t * p, size_t n) {
    uint8_t crc = 0;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) crc = static_cast<uint8_t>((crc & 0x80) != 0 ? (crc << 1) ^ 0x07 : crc << 1);
    }
    return crc;
}

inline uint16_t flac_crc16(const uint8_t * p, size_t n) {
    uint16_t crc = 0;
    for (size_t i = 0; i < n; ++i) {
        crc = static_cast<uint16_t>(crc ^ (p[i] << 8));
        for (int b = 0; b < 8; ++b) {
            crc = static_cast<uint16_t>((crc & 0x8000) != 0 ? (crc << 1) ^ 0x8005 : crc << 1);
        }
    }
    return crc;
}

} // namespace detail

/// A FLAC file: "fLaC", a STREAMINFO block (16-bit, `rate` Hz, mono) declaring `declared_samples` (0 = the real
/// count), then frames of up to 256 samples with one verbatim subframe each. With `declared_samples` larger than the
/// real count it is the decompression-bomb shape: a few bytes declaring hours.
inline std::vector<uint8_t> flac_mono_s16(const std::vector<int16_t> & samples, int32_t rate,
                                          uint64_t declared_samples = 0) {
    constexpr size_t kBlock = 256;
    std::vector<uint8_t> out{'f', 'L', 'a', 'C', 0x80, 0, 0, 34}; // last metadata block, STREAMINFO, 34 bytes
    // The buffer is passed explicitly, so the appends are visible side effects (CodeQL cpp/useless-expression).
    const auto put_be = [](std::vector<uint8_t> & o, uint64_t v, int bytes) {
        for (int i = bytes - 1; i >= 0; --i) o.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    put_be(out, kBlock, 2); // min block size
    put_be(out, kBlock, 2); // max block size
    put_be(out, 0, 3);      // min frame size: unknown
    put_be(out, 0, 3);      // max frame size: unknown
    const uint64_t total = declared_samples != 0 ? declared_samples : samples.size();
    put_be(out,
           (static_cast<uint64_t>(rate) << 44) | (uint64_t{0} << 41) | (uint64_t{15} << 36) | (total & 0xFFFFFFFFFull),
           8);                    // rate (20 bits), channels - 1 (3), bits per sample - 1 (5), total samples (36)
    out.insert(out.end(), 16, 0); // MD5: unset
    for (size_t start = 0, frame = 0; start < samples.size(); start += kBlock, ++frame) {
        const size_t n = std::min(kBlock, samples.size() - start);
        const size_t begin = out.size();
        out.push_back(0xFF);
        out.push_back(0xF8); // sync, fixed block size
        out.push_back(0x70); // block size: 16-bit (n - 1) at the end; rate: from STREAMINFO
        out.push_back(0x08); // mono, 16 bits per sample
        if (frame < 0x80) {  // frame number, UTF-8 coded (up to 2047 frames here)
            out.push_back(static_cast<uint8_t>(frame));
        } else {
            out.push_back(static_cast<uint8_t>(0xC0 | ((frame >> 6) & 0x1F)));
            out.push_back(static_cast<uint8_t>(0x80 | (frame & 0x3F)));
        }
        put_be(out, n - 1, 2);
        out.push_back(detail::flac_crc8(out.data() + begin, out.size() - begin));
        out.push_back(0x02); // verbatim subframe, no wasted bits
        for (size_t i = 0; i < n; ++i) put_be(out, static_cast<uint16_t>(samples[start + i]), 2);
        const uint16_t crc = detail::flac_crc16(out.data() + begin, out.size() - begin);
        put_be(out, crc, 2);
    }
    return out;
}

} // namespace kggml::test
