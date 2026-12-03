// fuzz_resampler.cpp - libFuzzer target for the streaming PCM resampler (issue #151).
//
// Input layout: a header (rates, channels, format, quality, chunking seed), then the PCM payload. Most inputs map
// the header into the supported ranges; one in eight passes the raw values, which must be rejected with
// KGGML_STATUS_INVALID_ARGUMENT rather than crash. Each accepted input is converted through the public C API
// (pcm.cpp, the functions test_resampler.cpp and test_pcm.cpp cover) and checked against its documented contract:
//   - the streaming resampler fed in fuzzer-chosen chunks writes exactly kggml_whisper_resampled_length() frames,
//     never more than max_output() per call, and is bit-exact with one-shot conversion;
//   - kggml_whisper_pcm_to_whisper() (to 16 kHz) agrees with a 16 kHz streaming resampler and reports
//     BUFFER_TOO_SMALL with the required size when the buffer is one frame short;
//   - a reset resampler reproduces the same output.
#include "fuzz_input.hpp"
#include "kggml_whisper.h"

#include <algorithm>
#include <cstring>
#include <vector>

using kggml::whisper::fuzz::FuzzInput;

namespace {

constexpr int32_t kMinRate = 1000;
constexpr int32_t kMaxRate = 384000;
// Each output costs 2 * half-width kernel taps (up to ~12k for 384 kHz -> 1 kHz), and every input is converted four
// times; a small cap keeps libFuzzer at a few hundred inputs per second under ASan.
constexpr size_t kMaxOutputFrames = 1024;
constexpr int32_t kMaxChannels = 8;

/// Streams `frames` frames through `r` in chunks drawn from `chunks`, then flushes. Returns the output.
std::vector<float> stream(kggml_whisper_resampler * r, const uint8_t * pcm, size_t frames, size_t frame_bytes,
                          FuzzInput chunks) {
    std::vector<float> out;
    size_t done = 0;
    while (done < frames) {
        const size_t n = std::min<size_t>(frames - done, 1 + chunks.u16() % 4096);
        size_t bound = 0;
        KGGML_FUZZ_CHECK(kggml_whisper_resampler_max_output(r, n, &bound) == KGGML_STATUS_OK);
        const size_t at = out.size();
        out.resize(at + bound);
        size_t written = 0;
        if (bound > 0) {
            // One frame short must be refused with the required size, and leave the state untouched.
            size_t required = 0;
            KGGML_FUZZ_CHECK(kggml_whisper_resampler_process(r, pcm + done * frame_bytes, n, out.data() + at, bound - 1,
                                                             &required) == KGGML_STATUS_BUFFER_TOO_SMALL);
            KGGML_FUZZ_CHECK(required == bound);
        }
        KGGML_FUZZ_CHECK(kggml_whisper_resampler_process(r, pcm + done * frame_bytes, n, out.data() + at, bound,
                                                         &written) == KGGML_STATUS_OK);
        KGGML_FUZZ_CHECK(written <= bound);
        out.resize(at + written);
        done += n;
    }
    size_t bound = 0;
    KGGML_FUZZ_CHECK(kggml_whisper_resampler_max_output(r, 0, &bound) == KGGML_STATUS_OK);
    const size_t at = out.size();
    out.resize(at + bound);
    size_t written = 0;
    KGGML_FUZZ_CHECK(kggml_whisper_resampler_flush(r, out.data() + at, bound, &written) == KGGML_STATUS_OK);
    KGGML_FUZZ_CHECK(written <= bound);
    out.resize(at + written);
    return out;
}

bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    FuzzInput in(data, size);
    const uint8_t mode = in.u8();
    const uint32_t raw_in_rate = in.u32();
    const uint32_t raw_out_rate = in.u32();
    const uint8_t raw_channels = in.u8();
    const uint8_t raw_format = in.u8();
    const uint8_t raw_quality = in.u8();
    const uint8_t chunk_seed[8] = {in.u8(), in.u8(), in.u8(), in.u8(), in.u8(), in.u8(), in.u8(), in.u8()};

    if ((mode & 7) == 0) {
        // Raw, possibly invalid parameters: either a working resampler or INVALID_ARGUMENT, nothing else.
        kggml_whisper_resampler * r = nullptr;
        const kggml_status s = kggml_whisper_resampler_create(
            static_cast<int32_t>(raw_in_rate), static_cast<int32_t>(raw_out_rate), static_cast<int8_t>(raw_channels),
            static_cast<int8_t>(raw_format), static_cast<int8_t>(raw_quality), &r);
        KGGML_FUZZ_CHECK(s == KGGML_STATUS_OK || s == KGGML_STATUS_INVALID_ARGUMENT);
        KGGML_FUZZ_CHECK((s == KGGML_STATUS_OK) == (r != nullptr));
        kggml_whisper_resampler_free(r);
        size_t n = 0;
        const kggml_status ls = kggml_whisper_resampled_length(in.remaining(), static_cast<int32_t>(raw_in_rate),
                                                               static_cast<int32_t>(raw_out_rate), &n);
        KGGML_FUZZ_CHECK(ls == KGGML_STATUS_OK || ls == KGGML_STATUS_INVALID_ARGUMENT);
        return 0;
    }

    const int32_t in_rate = kMinRate + static_cast<int32_t>(raw_in_rate % (kMaxRate - kMinRate + 1));
    // Half the time pick one of the rates apps really use, so the precomputed-table path is hit often.
    static constexpr int32_t kCommon[] = {8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000};
    const int32_t out_rate = (mode & 8) != 0
                                 ? kCommon[raw_out_rate % 9]
                                 : kMinRate + static_cast<int32_t>(raw_out_rate % (kMaxRate - kMinRate + 1));
    const int32_t channels = 1 + raw_channels % kMaxChannels;
    const int32_t format = raw_format % 2; // KGGML_PCM_F32 / KGGML_PCM_S16
    const int32_t quality = raw_quality % 2;
    const size_t frame_bytes = static_cast<size_t>(channels) * (format == 0 ? sizeof(float) : sizeof(int16_t));

    // Payload: whole frames, copied so float / int16 loads are aligned; capped so the output stays small.
    size_t frames = in.remaining() / frame_bytes;
    size_t total = 0;
    KGGML_FUZZ_CHECK(kggml_whisper_resampled_length(frames, in_rate, out_rate, &total) == KGGML_STATUS_OK);
    while (total > kMaxOutputFrames) {
        frames /= 2;
        KGGML_FUZZ_CHECK(kggml_whisper_resampled_length(frames, in_rate, out_rate, &total) == KGGML_STATUS_OK);
    }
    std::vector<uint8_t> pcm(frames * frame_bytes + 1); // +1: data() is never NULL
    if (frames > 0) { // rest() is NULL once the input is used up; memcpy forbids NULL even for 0 bytes
        std::memcpy(pcm.data(), in.rest(), frames * frame_bytes);
    }

    kggml_whisper_resampler * r = nullptr;
    KGGML_FUZZ_CHECK(kggml_whisper_resampler_create(in_rate, out_rate, channels, format, quality, &r) ==
                     KGGML_STATUS_OK);
    const std::vector<float> chunked =
        stream(r, pcm.data(), frames, frame_bytes, FuzzInput(chunk_seed, sizeof chunk_seed));
    KGGML_FUZZ_CHECK(chunked.size() == total);

    // One-shot (a single chunk) is bit-exact with the chunked stream; flush() reset the state, so reuse it.
    static const uint8_t kOneChunk[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    if (frames <= 4096) {
        KGGML_FUZZ_CHECK(same_bits(chunked, stream(r, pcm.data(), frames, frame_bytes, FuzzInput(kOneChunk, 8))));
    }
    // reset() after a partial stream also starts over.
    if (frames > 0) {
        size_t bound = 0;
        KGGML_FUZZ_CHECK(kggml_whisper_resampler_max_output(r, 1, &bound) == KGGML_STATUS_OK);
        std::vector<float> scratch(bound + 1);
        size_t written = 0;
        KGGML_FUZZ_CHECK(kggml_whisper_resampler_process(r, pcm.data(), 1, scratch.data(), bound, &written) ==
                         KGGML_STATUS_OK);
        KGGML_FUZZ_CHECK(kggml_whisper_resampler_reset(r) == KGGML_STATUS_OK);
        KGGML_FUZZ_CHECK(
            same_bits(chunked, stream(r, pcm.data(), frames, frame_bytes, FuzzInput(chunk_seed, sizeof chunk_seed))));
    }
    kggml_whisper_resampler_free(r);

    // The one-shot 16 kHz helper agrees with a 16 kHz streaming resampler.
    size_t required = 0;
    const kggml_status probe =
        kggml_whisper_pcm_to_whisper(pcm.data(), format, frames, channels, in_rate, quality, nullptr, 0, &required);
    size_t expected = 0;
    KGGML_FUZZ_CHECK(kggml_whisper_resampled_length(frames, in_rate, KGGML_WHISPER_SAMPLE_RATE, &expected) ==
                     KGGML_STATUS_OK);
    KGGML_FUZZ_CHECK(required == expected);
    KGGML_FUZZ_CHECK(probe == (expected == 0 ? KGGML_STATUS_OK : KGGML_STATUS_BUFFER_TOO_SMALL));
    if (expected <= kMaxOutputFrames) {
        std::vector<float> whole(expected + 1);
        size_t written = 0;
        KGGML_FUZZ_CHECK(kggml_whisper_pcm_to_whisper(pcm.data(), format, frames, channels, in_rate, quality,
                                                      whole.data(), expected, &written) == KGGML_STATUS_OK);
        KGGML_FUZZ_CHECK(written == expected);
        whole.resize(written);
        kggml_whisper_resampler * r16 = nullptr;
        KGGML_FUZZ_CHECK(kggml_whisper_resampler_create(in_rate, KGGML_WHISPER_SAMPLE_RATE, channels, format, quality,
                                                        &r16) == KGGML_STATUS_OK);
        KGGML_FUZZ_CHECK(same_bits(whole, stream(r16, pcm.data(), frames, frame_bytes, FuzzInput(kOneChunk, 8))));
        kggml_whisper_resampler_free(r16);
    }
    return 0;
}
