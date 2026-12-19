// pad.hpp - INTERNAL minimum-length guard for whisper_full_with_state() (rule 4: a >= 1,000 ms floor).
#pragma once

#include <cstddef>
#include <cstring>
#include <vector>

namespace kggml::whisper {

/// Copies `samples` into `scratch` zero-padded to `min_samples` when shorter and returns the buffer to feed whisper
/// (either `samples` itself or `scratch`); `out_n` receives its length.
inline const float * pad_to_min_length(const float * samples, size_t n_samples, size_t min_samples,
                                       std::vector<float> & scratch, size_t & out_n) {
    if (n_samples >= min_samples) {
        out_n = n_samples;
        return samples;
    }
    scratch.assign(min_samples, 0.0f);
    if (n_samples > 0) {
        std::memcpy(scratch.data(), samples, n_samples * sizeof(float));
    }
    out_n = min_samples;
    return scratch.data();
}

} // namespace kggml::whisper
