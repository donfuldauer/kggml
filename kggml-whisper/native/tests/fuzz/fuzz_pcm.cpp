// fuzz_pcm.cpp - libFuzzer target for the stateless PCM helpers (issue #151).
//
// Covers kggml_whisper_pcm_s16_to_f32, kggml_whisper_pcm_downmix_f32 (separate and in-place output) and the
// internal pad_to_min_length() guard used before whisper_full_with_state(), with lengths and channel counts taken
// from the input. Invariants:
//   - s16 -> f32 is exactly x / 32768 and lies in [-1, 1);
//   - downmix accepts channels in [1, 8] and rejects anything else with INVALID_ARGUMENT; every output sample of
//     finite input lies within the frame's min / max; in-place and out-of-place downmix are bit-identical;
//   - padding returns max(n, min) samples: the input unchanged, then zeros.
#include "fuzz_input.hpp"
#include "kggml_whisper.h"
#include "resampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using kggml::whisper::fuzz::FuzzInput;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t * data, size_t size) {
    FuzzInput in(data, size);
    const uint8_t raw_channels = in.u8();
    const uint16_t min_samples = in.u16();
    const uint8_t * payload = in.rest();
    const size_t bytes = in.remaining();

    // int16 -> float32.
    {
        const size_t count = bytes / sizeof(int16_t);
        std::vector<int16_t> s16(count + 1);
        if (count > 0) { // payload is NULL once the input is used up; memcpy forbids NULL even for 0 bytes
            std::memcpy(s16.data(), payload, count * sizeof(int16_t));
        }
        std::vector<float> f32(count + 1);
        KGGML_FUZZ_CHECK(kggml_whisper_pcm_s16_to_f32(s16.data(), count, f32.data()) == KGGML_STATUS_OK);
        for (size_t i = 0; i < count; ++i) {
            // Exact: compared bit for bit (both sides are the same finite division, never NaN or -0.0f).
            const float expected = static_cast<float>(s16[i]) / 32768.0f;
            KGGML_FUZZ_CHECK(std::memcmp(&f32[i], &expected, sizeof(float)) == 0);
            KGGML_FUZZ_CHECK(f32[i] >= -1.0f && f32[i] < 1.0f);
        }
        KGGML_FUZZ_CHECK(kggml_whisper_pcm_s16_to_f32(nullptr, 0, nullptr) == KGGML_STATUS_OK);
        if (count > 0) {
            KGGML_FUZZ_CHECK(kggml_whisper_pcm_s16_to_f32(nullptr, count, f32.data()) == KGGML_STATUS_INVALID_ARGUMENT);
        }
    }

    // Interleaved float32 -> mono.
    {
        const int32_t channels = static_cast<int8_t>(raw_channels) % 12; // includes 0, negatives and > 8
        const size_t samples = bytes / sizeof(float);
        std::vector<float> interleaved(samples + 1);
        if (samples > 0) {
            std::memcpy(interleaved.data(), payload, samples * sizeof(float));
        }
        if (channels < 1 || channels > 8) {
            std::vector<float> out(samples + 1);
            KGGML_FUZZ_CHECK(kggml_whisper_pcm_downmix_f32(interleaved.data(), samples, channels, out.data()) ==
                             KGGML_STATUS_INVALID_ARGUMENT);
        } else {
            const auto ch = static_cast<size_t>(channels);
            const size_t frames = samples / ch;
            std::vector<float> out(frames + 1);
            KGGML_FUZZ_CHECK(kggml_whisper_pcm_downmix_f32(interleaved.data(), frames, channels, out.data()) ==
                             KGGML_STATUS_OK);
            for (size_t f = 0; f < frames; ++f) {
                const float * frame = interleaved.data() + f * ch;
                if (!std::all_of(frame, frame + ch, [](float x) { return std::isfinite(x); })) {
                    continue;
                }
                const auto [lo, hi] = std::minmax_element(frame, frame + ch);
                if (std::isfinite(out[f])) {
                    // Float rounding of the sum can move the mean by a few ulps past the extremes.
                    const float slack = 1e-5f * std::max(std::fabs(*lo), std::fabs(*hi));
                    KGGML_FUZZ_CHECK(out[f] >= *lo - slack && out[f] <= *hi + slack);
                }
            }
            std::vector<float> in_place(interleaved);
            KGGML_FUZZ_CHECK(kggml_whisper_pcm_downmix_f32(in_place.data(), frames, channels, in_place.data()) ==
                             KGGML_STATUS_OK);
            KGGML_FUZZ_CHECK(frames == 0 || std::memcmp(in_place.data(), out.data(), frames * sizeof(float)) == 0);
        }
    }

    // Minimum-length guard (1000 ms floor before whisper_full_with_state()).
    {
        const size_t n = bytes / sizeof(float);
        std::vector<float> samples(n + 1);
        if (n > 0) {
            std::memcpy(samples.data(), payload, n * sizeof(float));
        }
        std::vector<float> scratch;
        size_t out_n = 0;
        const float * feed = kggml::whisper::pad_to_min_length(samples.data(), n, min_samples, scratch, out_n);
        KGGML_FUZZ_CHECK(out_n == std::max<size_t>(n, min_samples));
        KGGML_FUZZ_CHECK(n == 0 || std::memcmp(feed, samples.data(), n * sizeof(float)) == 0);
        for (size_t i = n; i < out_n; ++i) {
            KGGML_FUZZ_CHECK(feed[i] == 0.0f && !std::signbit(feed[i]));
        }
    }
    return 0;
}
