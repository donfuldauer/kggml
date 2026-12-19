/*
 * kggml_pcm.h - PCM conversion of the shared Kggml runtime (libkggml_runtime): Int16 normalization, downmixing to
 * mono and a streaming, band-limited resampler, for every speech engine (Whisper today, transcribe.cpp's families
 * with #402), so each one calls this single copy instead of carrying its own.
 *
 * Conventions are those of kggml_runtime.h: every function returning kggml_status is wrapped in a C++ try/catch, and
 * on failure a diagnostic message is stored thread-locally (kggml_runtime_last_error()).
 *
 * Threading: the stateless helpers have no shared state. A kggml_pcm_resampler must be used by one thread at a time;
 * different instances are independent. None of these functions needs kggml_runtime_init().
 */
#ifndef KGGML_PCM_H
#define KGGML_PCM_H

#include "kggml_runtime.h" /* kggml_status, KGGML_API */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Sample formats of the PCM input (interleaved frames). */
typedef enum kggml_pcm_format {
    KGGML_PCM_F32 = 0, /* interleaved float32, nominal range [-1, 1]                  */
    KGGML_PCM_S16 = 1  /* interleaved signed 16-bit, normalized as sample / 32768.0f  */
} kggml_pcm_format;

typedef enum kggml_resample_quality {
    KGGML_RESAMPLE_LINEAR = 0, /* 2-tap linear interpolation: cheapest, no anti-aliasing filter            */
    KGGML_RESAMPLE_SINC = 1    /* Kaiser-windowed sinc low-pass (default): band-limited, alias-suppressing */
} kggml_resample_quality;

/** Supported sample rates (input and output) and channel counts. */
#define KGGML_PCM_MIN_SAMPLE_RATE 1000
#define KGGML_PCM_MAX_SAMPLE_RATE 384000
#define KGGML_PCM_MAX_CHANNELS    8

/** Converts `count` int16 samples to float32 (sample / 32768.0f, so the range is [-1, 1)). In-place unsafe. */
KGGML_API kggml_status kggml_pcm_s16_to_f32(const int16_t * in, size_t count, float * out);

/**
 * Averages `channels` interleaved float32 channels into mono. `out` receives `frames` samples and may alias
 * `in` (the write position never overtakes the read position). channels == 1 is a copy.
 */
KGGML_API kggml_status kggml_pcm_downmix_f32(const float * in, size_t frames, int32_t channels, float * out);

/**
 * Exact number of output frames produced when `in_frames` frames at `in_rate` are fully converted
 * (process + flush) to `out_rate`: ceil(in_frames * out_rate / in_rate).
 */
KGGML_API kggml_status kggml_pcm_resampled_length(size_t in_frames, int32_t in_rate, int32_t out_rate,
                                                  size_t * out_frames);

/**
 * One-shot conversion of interleaved `format` PCM (`channels`, `in_rate`) to mono float32 at `out_rate`.
 * `out_capacity` must be >= kggml_pcm_resampled_length(frames, in_rate, out_rate); otherwise
 * KGGML_STATUS_BUFFER_TOO_SMALL is returned and `out_frames` receives the required size (pass out = NULL,
 * out_capacity = 0 to query). Supported: 1 <= channels <= 8, 1000 <= in_rate, out_rate <= 384000.
 */
KGGML_API kggml_status kggml_pcm_convert(const void * in, int32_t format, size_t frames, int32_t channels,
                                         int32_t in_rate, int32_t out_rate, int32_t quality, float * out,
                                         size_t out_capacity, size_t * out_frames);

/** Streaming resampler: chunked input produces the same samples as one-shot conversion of the whole stream. */
typedef struct kggml_pcm_resampler kggml_pcm_resampler;

/**
 * Creates a streaming converter from interleaved `format` PCM (`channels`, `in_rate`) to mono float32 at
 * `out_rate`. Free with kggml_pcm_resampler_free().
 */
KGGML_API kggml_status kggml_pcm_resampler_create(int32_t in_rate, int32_t out_rate, int32_t channels, int32_t format,
                                                  int32_t quality, kggml_pcm_resampler ** out_resampler);

/** Frees a resampler. NULL is a no-op. */
KGGML_API void kggml_pcm_resampler_free(kggml_pcm_resampler * resampler);

/** Upper bound of frames the next process() call with `in_frames` input frames (or flush(), with 0) emits. */
KGGML_API kggml_status kggml_pcm_resampler_max_output(const kggml_pcm_resampler * resampler, size_t in_frames,
                                                      size_t * out_frames);

/**
 * Feeds `in_frames` interleaved frames and writes every output sample that is now fully determined.
 * Output lags input by the filter half-width; call kggml_pcm_resampler_flush() at end of stream.
 * If `out_capacity` < kggml_pcm_resampler_max_output(in_frames), returns BUFFER_TOO_SMALL without
 * consuming anything and stores that bound in `out_frames`.
 */
KGGML_API kggml_status kggml_pcm_resampler_process(kggml_pcm_resampler * resampler, const void * in, size_t in_frames,
                                                   float * out, size_t out_capacity, size_t * out_frames);

/** Emits the remaining tail (input treated as followed by silence) and resets the resampler for a new stream. */
KGGML_API kggml_status kggml_pcm_resampler_flush(kggml_pcm_resampler * resampler, float * out, size_t out_capacity,
                                                 size_t * out_frames);

/** Discards all buffered input and restarts at stream position 0. */
KGGML_API kggml_status kggml_pcm_resampler_reset(kggml_pcm_resampler * resampler);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_PCM_H */
