// make_corpus.cpp - writes the seed corpus of the kggml-whisper fuzz targets (issue #151).
//
// Usage: kggml_whisper_fuzz_corpus <dir>  ->  <dir>/resampler/seed-*, <dir>/pcm/seed-*, <dir>/vad_splice/seed-*
//
// The repository commits no binary fixtures (NOTICE, scripts/ci/verify-licenses.sh): the seeds are small synthetic
// sine / noise PCM buffers with headers in the layout fuzz_resampler.cpp / fuzz_pcm.cpp read, generated here at test
// time. A crash libFuzzer finds becomes a GoogleTest case in test_resampler.cpp / test_pcm.cpp (bytes inline), not a
// committed file.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace {

class Bytes {
public:
    Bytes & u8(uint32_t v) {
        data.push_back(static_cast<uint8_t>(v));
        return *this;
    }
    Bytes & u16(uint32_t v) { return u8(v).u8(v >> 8); }
    Bytes & u32(uint32_t v) { return u16(v).u16(v >> 16); }
    Bytes & f32(float v) {
        uint32_t bits = 0;
        static_assert(sizeof bits == sizeof v);
        std::memcpy(&bits, &v, sizeof v);
        return u32(bits);
    }
    std::vector<uint8_t> data;
};

/// Interleaved sine (a different frequency per channel), as float32 or int16.
void sine(Bytes & b, int frames, int channels, int rate, bool s16) {
    for (int f = 0; f < frames; ++f) {
        for (int c = 0; c < channels; ++c) {
            const double x = 0.8 * std::sin(2.0 * 3.141592653589793 * (440.0 * (c + 1)) * f / rate);
            if (s16) {
                b.u16(static_cast<uint16_t>(static_cast<int16_t>(std::lround(x * 32767.0))));
            } else {
                b.f32(static_cast<float>(x));
            }
        }
    }
}

/// fuzz_resampler header: mode, in_rate, out_rate, channels, format, quality, 8 chunking bytes.
Bytes resampler_header(uint8_t mode, uint32_t in_rate, uint32_t out_rate, uint8_t channels, uint8_t format,
                       uint8_t quality, uint8_t chunk) {
    Bytes b;
    // Rates are reduced modulo the supported span (1000 + x % 383001); write x so the target sees the given rate.
    b.u8(mode).u32(in_rate - 1000).u32(out_rate - 1000).u8(channels - 1).u8(format).u8(quality);
    for (int i = 0; i < 8; ++i) {
        b.u8(chunk + i * 37);
    }
    return b;
}

bool write(const std::filesystem::path & file, const std::vector<uint8_t> & bytes) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(out);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <corpus dir>\n", argv[0]);
        return 2;
    }
    const std::filesystem::path root(argv[1]);
    std::filesystem::create_directories(root / "resampler");
    std::filesystem::create_directories(root / "pcm");
    std::filesystem::create_directories(root / "vad_splice");
    int written = 0;
    auto put = [&](const char * dir, const std::string & name, const Bytes & b) {
        if (!write(root / dir / name, b.data)) {
            std::fprintf(stderr, "cannot write %s/%s\n", dir, name.c_str());
            std::exit(1);
        }
        ++written;
    };

    struct Case {
        const char * name;
        uint32_t in_rate, out_rate;
        uint8_t channels, format, quality, chunk;
        int frames;
    };
    // mode 1: mapped parameters; mode 9 would pick a common output rate, so explicit rates use mode 1.
    const Case cases[] = {
        {"44k1-stereo-s16-sinc", 44100, 16000, 2, 1, 1, 3, 441},
        {"48k-mono-f32-linear", 48000, 16000, 1, 0, 0, 200, 480},
        {"8k-to-48k-upsample", 8000, 48000, 1, 1, 1, 17, 80},
        {"16k-passthrough", 16000, 16000, 1, 0, 1, 1, 160},
        {"6ch-f32-sinc", 96000, 22050, 6, 0, 1, 99, 96},
        {"extreme-down", 384000, 1000, 2, 1, 1, 5, 768},
        {"extreme-up", 1000, 384000, 1, 0, 1, 250, 4},
        {"coprime-rates", 44101, 16001, 3, 1, 0, 64, 300},
    };
    for (const Case & c : cases) {
        Bytes b = resampler_header(1, c.in_rate, c.out_rate, c.channels, c.format, c.quality, c.chunk);
        sine(b, c.frames, c.channels, static_cast<int>(c.in_rate), c.format == 1);
        put("resampler", std::string("seed-") + c.name, b);
    }
    // mode 0: raw parameters, rejected (rate 0, 0 channels, unknown format / quality).
    Bytes raw;
    raw.u8(0).u32(0).u32(16000).u8(0).u8(7).u8(9);
    for (int i = 0; i < 8; ++i) {
        raw.u8(0);
    }
    put("resampler", "seed-raw-invalid", raw);

    // fuzz_pcm: channels byte, min_samples (u16), payload.
    auto pcm = [&](const char * name, uint8_t channels, uint16_t min_samples, int frames, int ch_payload) {
        Bytes b;
        b.u8(channels).u16(min_samples);
        sine(b, frames, ch_payload, 16000, false);
        put("pcm", std::string("seed-") + name, b);
    };
    pcm("stereo-pad", 2, 1000, 50, 2);
    pcm("mono-no-pad", 1, 10, 64, 1);
    pcm("8ch", 8, 0, 16, 8);
    pcm("invalid-channels", 0, 16000, 8, 1);
    Bytes special;
    special.u8(3).u16(4);
    for (float v : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -0.0f,
                    std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::denorm_min()}) {
        special.f32(v);
    }
    put("pcm", "seed-special-floats", special);

    // fuzz_vad_splice (#302): sorted flag, n_samples, overlap, n_regions, regions (sorted: gap + length, else start +
    // end, each u32), timestamps (count, then each u32).
    auto splice = [&](const char * name, uint8_t unsorted, uint32_t samples, uint32_t overlap,
                      std::initializer_list<uint32_t> regions, std::initializer_list<uint32_t> times) {
        Bytes b;
        b.u8(unsorted).u32(samples).u32(overlap).u32(static_cast<uint32_t>(regions.size() / 2));
        for (const uint32_t v : regions) b.u32(v);
        b.u32(static_cast<uint32_t>(times.size()));
        for (const uint32_t v : times) b.u32(v);
        put("vad_splice", std::string("seed-") + name, b);
    };
    splice("one-region", 0, 48000, 1600, {50, 99}, {0, 5, 40, 60, 200});
    splice("two-regions-gap", 0, 160000, 1600, {100, 99, 300, 99}, {0, 50, 105, 118, 170, 400});
    splice("adjacent-edge", 0, 32000, 1600, {0, 99, 0, 149}, {10, 90, 100, 110, 240});
    splice("past-the-end", 0, 16000, 0, {10, 39, 150, 99}, {0, 20, 100});
    splice("unsorted", 1, 64000, 800, {300, 100, 50, 4000, 3999, 2}, {7, 70, 700});
    splice("no-audio", 0, 0, 0, {0, 10}, {1});

    std::printf("wrote %d seed(s) to %s\n", written, root.string().c_str());
    return 0;
}
