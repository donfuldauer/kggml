// pcm.cpp - extern "C" PCM conversion API of kggml_pcm.h (Int16 normalization, downmix, streaming resampler).
#include "kggml_pcm.h"

#include "guard.hpp"
#include "resampler.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

struct kggml_pcm_resampler {
    explicit kggml_pcm_resampler(kggml::pcm::Resampler r) : impl(std::move(r)) {}
    kggml::pcm::Resampler impl;
};

using kggml::detail::fail;
using kggml::detail::guarded;

namespace {

/// Resampler parameter validation errors are caller mistakes, not native failures.
template <typename Fn>
kggml_status with_invalid_argument(Fn && fn) {
    try {
        return std::forward<Fn>(fn)();
    } catch (const std::invalid_argument & e) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, e.what());
    }
}

kggml_status buffer_too_small(size_t required, size_t * out_frames) {
    if (out_frames != nullptr) {
        *out_frames = required;
    }
    return fail(KGGML_STATUS_BUFFER_TOO_SMALL,
                ("output buffer too small, need " + std::to_string(required) + " frames").c_str());
}

static_assert(KGGML_PCM_MIN_SAMPLE_RATE == kggml::pcm::Resampler::kMinRate, "kggml_pcm.h out of sync");
static_assert(KGGML_PCM_MAX_SAMPLE_RATE == kggml::pcm::Resampler::kMaxRate, "kggml_pcm.h out of sync");
static_assert(KGGML_PCM_MAX_CHANNELS == kggml::pcm::Resampler::kMaxChannels, "kggml_pcm.h out of sync");
static_assert(static_cast<int32_t>(kggml::pcm::SampleFormat::S16) == KGGML_PCM_S16, "kggml_pcm.h out of sync");
static_assert(static_cast<int32_t>(kggml::pcm::Quality::Sinc) == KGGML_RESAMPLE_SINC, "kggml_pcm.h out of sync");

constexpr size_t kMaxFrames = std::numeric_limits<size_t>::max() / (sizeof(float) * 8);

} // namespace

extern "C" {

KGGML_API kggml_status kggml_pcm_s16_to_f32(const int16_t * in, size_t count, float * out) {
    return guarded(__func__, [&] {
        if (count > 0 && (in == nullptr || out == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "in/out is NULL");
        }
        kggml::pcm::s16_to_f32(in, count, out);
        return KGGML_STATUS_OK;
    });
}

KGGML_API kggml_status kggml_pcm_downmix_f32(const float * in, size_t frames, int32_t channels, float * out) {
    return guarded(__func__, [&] {
        if (channels < 1 || channels > kggml::pcm::Resampler::kMaxChannels) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "channels must be within [1, 8]");
        }
        if (frames > 0 && (in == nullptr || out == nullptr)) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "in/out is NULL");
        }
        if (frames > kMaxFrames) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "frame count overflows");
        }
        kggml::pcm::downmix_f32(in, frames, channels, out);
        return KGGML_STATUS_OK;
    });
}

KGGML_API kggml_status kggml_pcm_resampled_length(size_t in_frames, int32_t in_rate, int32_t out_rate,
                                                  size_t * out_frames) {
    return guarded(__func__, [&] {
        if (out_frames == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_frames is NULL");
        }
        using R = kggml::pcm::Resampler;
        if (in_rate < R::kMinRate || in_rate > R::kMaxRate || out_rate < R::kMinRate || out_rate > R::kMaxRate) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "sample rate out of range [1000, 384000]");
        }
        if (in_frames > kMaxFrames) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "frame count overflows");
        }
        // The output is a float buffer too: a length past kMaxFrames could not be allocated, or did not fit 64 bits.
        const uint64_t length = R::output_length(in_frames, in_rate, out_rate);
        if (length > kMaxFrames) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampled frame count overflows");
        }
        *out_frames = static_cast<size_t>(length);
        return KGGML_STATUS_OK;
    });
}

KGGML_API kggml_status kggml_pcm_convert(const void * in, int32_t format, size_t frames, int32_t channels,
                                         int32_t in_rate, int32_t out_rate, int32_t quality, float * out,
                                         size_t out_capacity, size_t * out_frames) {
    return guarded(__func__, [&] {
        return with_invalid_argument([&] {
            if (out_frames == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_frames is NULL");
            }
            *out_frames = 0;
            if (frames > kMaxFrames) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, "frame count overflows");
            }
            kggml::pcm::Resampler r(in_rate, out_rate, channels, static_cast<kggml::pcm::SampleFormat>(format),
                                    static_cast<kggml::pcm::Quality>(quality));
            const uint64_t length = kggml::pcm::Resampler::output_length(frames, in_rate, out_rate);
            if (length > kMaxFrames) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampled frame count overflows");
            }
            const auto required = static_cast<size_t>(length);
            if (out_capacity < required || (required > 0 && out == nullptr)) {
                return buffer_too_small(required, out_frames);
            }
            if (frames > 0 && in == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, "in is NULL");
            }
            size_t written = r.process(in, frames, out);
            written += r.flush(out + written);
            *out_frames = written;
            return KGGML_STATUS_OK;
        });
    });
}

KGGML_API kggml_status kggml_pcm_resampler_create(int32_t in_rate, int32_t out_rate, int32_t channels, int32_t format,
                                                  int32_t quality, kggml_pcm_resampler ** out_resampler) {
    return guarded(__func__, [&] {
        return with_invalid_argument([&] {
            if (out_resampler == nullptr) {
                return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_resampler is NULL");
            }
            *out_resampler = nullptr;
            auto r = std::make_unique<kggml_pcm_resampler>(
                kggml::pcm::Resampler(in_rate, out_rate, channels, static_cast<kggml::pcm::SampleFormat>(format),
                                      static_cast<kggml::pcm::Quality>(quality)));
            *out_resampler = r.release();
            return KGGML_STATUS_OK;
        });
    });
}

KGGML_API void kggml_pcm_resampler_free(kggml_pcm_resampler * resampler) {
    delete resampler;
}

KGGML_API kggml_status kggml_pcm_resampler_max_output(const kggml_pcm_resampler * resampler, size_t in_frames,
                                                      size_t * out_frames) {
    return guarded(__func__, [&] {
        if (resampler == nullptr || out_frames == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler/out_frames is NULL");
        }
        if (in_frames > kMaxFrames) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "frame count overflows");
        }
        const size_t bound = resampler->impl.max_output(in_frames);
        if (bound > kMaxFrames) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampled frame count overflows");
        }
        *out_frames = bound;
        return KGGML_STATUS_OK;
    });
}

KGGML_API kggml_status kggml_pcm_resampler_process(kggml_pcm_resampler * resampler, const void * in, size_t in_frames,
                                                   float * out, size_t out_capacity, size_t * out_frames) {
    return guarded(__func__, [&] {
        if (resampler == nullptr || out_frames == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler/out_frames is NULL");
        }
        *out_frames = 0;
        if (in_frames > kMaxFrames) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "frame count overflows");
        }
        if (in_frames > 0 && in == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "in is NULL");
        }
        const size_t bound = resampler->impl.max_output(in_frames);
        if (out_capacity < bound || (bound > 0 && out == nullptr)) {
            return buffer_too_small(bound, out_frames);
        }
        *out_frames = resampler->impl.process(in, in_frames, out);
        return KGGML_STATUS_OK;
    });
}

KGGML_API kggml_status kggml_pcm_resampler_flush(kggml_pcm_resampler * resampler, float * out, size_t out_capacity,
                                                 size_t * out_frames) {
    return guarded(__func__, [&] {
        if (resampler == nullptr || out_frames == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler/out_frames is NULL");
        }
        *out_frames = 0;
        const size_t bound = resampler->impl.max_output(0);
        if (out_capacity < bound || (bound > 0 && out == nullptr)) {
            return buffer_too_small(bound, out_frames);
        }
        *out_frames = resampler->impl.flush(out);
        return KGGML_STATUS_OK;
    });
}

KGGML_API kggml_status kggml_pcm_resampler_reset(kggml_pcm_resampler * resampler) {
    return guarded(__func__, [&] {
        if (resampler == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler is NULL");
        }
        resampler->impl.reset();
        return KGGML_STATUS_OK;
    });
}

} // extern "C"
