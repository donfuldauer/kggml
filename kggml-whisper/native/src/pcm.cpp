// pcm.cpp - extern "C" PCM conversion API of kggml_whisper.h: forwards to the runtime's converter (kggml_pcm.h,
// #402) and copies a failure's message into whisper's own last error, so existing callers see no change.
#include "kggml_pcm.h"
#include "kggml_whisper.h"

#include "guard.hpp"

#include <memory>

struct kggml_whisper_resampler {
    explicit kggml_whisper_resampler(kggml_pcm_resampler * r) noexcept : impl(r) {}
    ~kggml_whisper_resampler() { kggml_pcm_resampler_free(impl); }
    kggml_whisper_resampler(const kggml_whisper_resampler &) = delete;
    kggml_whisper_resampler & operator=(const kggml_whisper_resampler &) = delete;
    kggml_whisper_resampler(kggml_whisper_resampler &&) = delete;
    kggml_whisper_resampler & operator=(kggml_whisper_resampler &&) = delete;

    kggml_pcm_resampler * impl;
};

using kggml::whisper::fail;
using kggml::whisper::guarded;

namespace {

/// The runtime's status, with its message recorded as whisper's last error on failure.
kggml_status forward(kggml_status status) noexcept {
    return status == KGGML_STATUS_OK ? KGGML_STATUS_OK : fail(status, kggml_runtime_last_error());
}

} // namespace

extern "C" {

KGGML_WHISPER_API kggml_status kggml_whisper_pcm_s16_to_f32(const int16_t * in, size_t count, float * out) {
    return guarded(__func__, [&] { return forward(kggml_pcm_s16_to_f32(in, count, out)); });
}

KGGML_WHISPER_API kggml_status kggml_whisper_pcm_downmix_f32(const float * in, size_t frames, int32_t channels,
                                                             float * out) {
    return guarded(__func__, [&] { return forward(kggml_pcm_downmix_f32(in, frames, channels, out)); });
}

KGGML_WHISPER_API kggml_status kggml_whisper_resampled_length(size_t in_frames, int32_t in_rate, int32_t out_rate,
                                                              size_t * out_frames) {
    return guarded(__func__,
                   [&] { return forward(kggml_pcm_resampled_length(in_frames, in_rate, out_rate, out_frames)); });
}

KGGML_WHISPER_API kggml_status kggml_whisper_pcm_to_whisper(const void * in, int32_t format, size_t frames,
                                                            int32_t channels, int32_t sample_rate, int32_t quality,
                                                            float * out, size_t out_capacity, size_t * out_frames) {
    return guarded(__func__, [&] {
        return forward(kggml_pcm_convert(in, format, frames, channels, sample_rate, KGGML_WHISPER_SAMPLE_RATE, quality,
                                         out, out_capacity, out_frames));
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_resampler_create(int32_t in_rate, int32_t out_rate, int32_t channels,
                                                              int32_t format, int32_t quality,
                                                              kggml_whisper_resampler ** out_resampler) {
    return guarded(__func__, [&] {
        if (out_resampler == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_resampler is NULL");
        }
        *out_resampler = nullptr;
        kggml_pcm_resampler * impl = nullptr;
        const kggml_status status = kggml_pcm_resampler_create(in_rate, out_rate, channels, format, quality, &impl);
        if (status != KGGML_STATUS_OK) {
            return forward(status);
        }
        auto r = std::make_unique<kggml_whisper_resampler>(impl);
        *out_resampler = r.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_WHISPER_API void kggml_whisper_resampler_free(kggml_whisper_resampler * resampler) {
    delete resampler;
}

KGGML_WHISPER_API kggml_status kggml_whisper_resampler_max_output(const kggml_whisper_resampler * resampler,
                                                                  size_t in_frames, size_t * out_frames) {
    return guarded(__func__, [&] {
        if (resampler == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler/out_frames is NULL");
        }
        return forward(kggml_pcm_resampler_max_output(resampler->impl, in_frames, out_frames));
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_resampler_process(kggml_whisper_resampler * resampler, const void * in,
                                                               size_t in_frames, float * out, size_t out_capacity,
                                                               size_t * out_frames) {
    return guarded(__func__, [&] {
        if (resampler == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler/out_frames is NULL");
        }
        return forward(kggml_pcm_resampler_process(resampler->impl, in, in_frames, out, out_capacity, out_frames));
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_resampler_flush(kggml_whisper_resampler * resampler, float * out,
                                                             size_t out_capacity, size_t * out_frames) {
    return guarded(__func__, [&] {
        if (resampler == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler/out_frames is NULL");
        }
        return forward(kggml_pcm_resampler_flush(resampler->impl, out, out_capacity, out_frames));
    });
}

KGGML_WHISPER_API kggml_status kggml_whisper_resampler_reset(kggml_whisper_resampler * resampler) {
    return guarded(__func__, [&] {
        if (resampler == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "resampler is NULL");
        }
        return forward(kggml_pcm_resampler_reset(resampler->impl));
    });
}

} // extern "C"
