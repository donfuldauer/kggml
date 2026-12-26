/*
 * kggml_whisper.h - C ABI of the Kggml whisper.cpp engine (:kggml-whisper native layer).
 *
 * libkggml_whisper (KggmlWhisper.framework on iOS) contains whisper.cpp plus this wrapper and links the
 * shared ggml from :kggml-runtime dynamically. It never contains a copy of ggml.
 *
 * Conventions (same as kggml_runtime.h):
 *   - Every function returning kggml_status is wrapped in a C++ try/catch. No exception ever crosses this
 *     boundary: std::bad_alloc -> KGGML_STATUS_OUT_OF_MEMORY, other std::exception ->
 *     KGGML_STATUS_NATIVE_FAILURE, anything else -> KGGML_STATUS_UNKNOWN.
 *   - On failure a diagnostic message is stored thread-locally; read it with kggml_whisper_last_error().
 *   - Status codes 0..6 equal com.donfuldauer.kggml.core.NativeErrorCode.
 *
 * Threading: a kggml_whisper_context is NOT thread-safe. Callers serialize init / transcribe / free on one
 * thread (the Kotlin engines use a dedicated single-threaded dispatcher per instance). The only exceptions
 * are kggml_whisper_request_abort() and kggml_whisper_abort_requested(), which are lock-free and may be
 * called from any thread at any time while the context is alive. Streaming states (kggml_whisper_state) belong
 * to their context and follow the same rule: serialize them with the context's other calls.
 *
 * Resamplers and the stateless PCM helpers have no shared state: each kggml_whisper_resampler must be
 * used by one thread at a time, different instances are independent.
 */
#ifndef KGGML_WHISPER_H
#define KGGML_WHISPER_H

#include "kggml_pcm.h"     /* kggml_pcm_format, kggml_resample_quality */
#include "kggml_runtime.h" /* kggml_status, kggml_backend_kind */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_WHISPER_BUILD)
#        define KGGML_WHISPER_API __declspec(dllexport)
#    elif defined(KGGML_WHISPER_SHARED)
#        define KGGML_WHISPER_API __declspec(dllimport)
#    else
#        define KGGML_WHISPER_API
#    endif
#else
#    define KGGML_WHISPER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Sample rate whisper.cpp expects (WHISPER_SAMPLE_RATE). */
#define KGGML_WHISPER_SAMPLE_RATE 16000

/** Minimum audio length handed to whisper_full_with_state(); shorter input is zero-padded to it (1000 ms). */
#define KGGML_WHISPER_MIN_SAMPLES 16000

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & capabilities                                                                                 */
/* ------------------------------------------------------------------------------------------------------ */

/** Kggml whisper module version (KGGML_VERSION, from VERSION_NAME in gradle.properties). Static string. */
KGGML_WHISPER_API const char * kggml_whisper_version(void);

/** Upstream whisper.cpp release this build was pinned to, e.g. "1.8.4". Static string. */
KGGML_WHISPER_API const char * kggml_whisper_upstream_version(void);

/** Full 40-char upstream whisper.cpp commit SHA (see NOTICE). Static string. */
KGGML_WHISPER_API const char * kggml_whisper_upstream_commit(void);

/** whisper_print_system_info() of the linked whisper.cpp + ggml (CPU features etc). Static string. */
KGGML_WHISPER_API const char * kggml_whisper_system_info(void);

/**
 * 1 if this build compiled the CoreML encoder (WHISPER_COREML, iOS / macOS only), otherwise 0. When 1, a
 * context created with backend KGGML_BACKEND_COREML loads "<model>-encoder.mlmodelc" next to the model
 * and runs the encoder on the Apple Neural Engine; when that bundle is missing it falls back to the GPU
 * (Metal) or CPU encoder automatically.
 */
KGGML_WHISPER_API int32_t kggml_whisper_has_coreml(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Errors                                                                                                  */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Message describing the most recent failing kggml_whisper_* call on the calling thread ("" after a
 * success). Valid until the next kggml_whisper_* call on the same thread.
 */
KGGML_WHISPER_API const char * kggml_whisper_last_error(void);

/** Clears the calling thread's whisper last error. */
KGGML_WHISPER_API void kggml_whisper_clear_last_error(void);

/* ------------------------------------------------------------------------------------------------------ */
/* PCM conversion (16 kHz mono Float32 is the only format whisper.cpp accepts)                             */
/* ------------------------------------------------------------------------------------------------------ */

/*
 * These functions forward to the runtime's PCM converter (kggml_pcm.h, which defines kggml_pcm_format and
 * kggml_resample_quality); they stay for existing callers, with errors reported through kggml_whisper_last_error().
 */

/** Converts `count` int16 samples to float32 (sample / 32768.0f, so the range is [-1, 1)). In-place unsafe. */
KGGML_WHISPER_API kggml_status kggml_whisper_pcm_s16_to_f32(const int16_t * in, size_t count, float * out);

/**
 * Averages `channels` interleaved float32 channels into mono. `out` receives `frames` samples and may alias
 * `in` (the write position never overtakes the read position). channels == 1 is a copy.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_pcm_downmix_f32(const float * in, size_t frames, int32_t channels,
                                                             float * out);

/**
 * Exact number of output frames produced when `in_frames` frames at `in_rate` are fully converted
 * (process + flush) to `out_rate`: ceil(in_frames * out_rate / in_rate).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_resampled_length(size_t in_frames, int32_t in_rate, int32_t out_rate,
                                                              size_t * out_frames);

/**
 * One-shot conversion of interleaved `format` PCM (`channels`, `sample_rate`) to 16 kHz mono float32.
 * `out_capacity` must be >= kggml_whisper_resampled_length(frames, sample_rate, 16000); otherwise
 * KGGML_STATUS_BUFFER_TOO_SMALL is returned and `out_frames` receives the required size (pass out = NULL,
 * out_capacity = 0 to query). Supported: 1 <= channels <= 8, 1000 <= sample_rate <= 384000.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_pcm_to_whisper(const void * in, int32_t format, size_t frames,
                                                            int32_t channels, int32_t sample_rate, int32_t quality,
                                                            float * out, size_t out_capacity, size_t * out_frames);

/** Streaming resampler: chunked input produces the same samples as one-shot conversion of the whole stream. */
typedef struct kggml_whisper_resampler kggml_whisper_resampler;

/**
 * Creates a streaming converter from interleaved `format` PCM (`channels`, `in_rate`) to mono float32 at
 * `out_rate` (normally KGGML_WHISPER_SAMPLE_RATE). Free with kggml_whisper_resampler_free().
 */
KGGML_WHISPER_API kggml_status kggml_whisper_resampler_create(int32_t in_rate, int32_t out_rate, int32_t channels,
                                                              int32_t format, int32_t quality,
                                                              kggml_whisper_resampler ** out_resampler);

/** Frees a resampler. NULL is a no-op. */
KGGML_WHISPER_API void kggml_whisper_resampler_free(kggml_whisper_resampler * resampler);

/** Upper bound of frames the next process() call with `in_frames` input frames (or flush(), with 0) emits. */
KGGML_WHISPER_API kggml_status kggml_whisper_resampler_max_output(const kggml_whisper_resampler * resampler,
                                                                  size_t in_frames, size_t * out_frames);

/**
 * Feeds `in_frames` interleaved frames and writes every output sample that is now fully determined.
 * Output lags input by the filter half-width; call kggml_whisper_resampler_flush() at end of stream.
 * If `out_capacity` < kggml_whisper_resampler_max_output(in_frames), returns BUFFER_TOO_SMALL without
 * consuming anything and stores that bound in `out_frames`.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_resampler_process(kggml_whisper_resampler * resampler, const void * in,
                                                               size_t in_frames, float * out, size_t out_capacity,
                                                               size_t * out_frames);

/** Emits the remaining tail (input treated as followed by silence) and resets the resampler for a new stream. */
KGGML_WHISPER_API kggml_status kggml_whisper_resampler_flush(kggml_whisper_resampler * resampler, float * out,
                                                             size_t out_capacity, size_t * out_frames);

/** Discards all buffered input and restarts at stream position 0. */
KGGML_WHISPER_API kggml_status kggml_whisper_resampler_reset(kggml_whisper_resampler * resampler);

/* ------------------------------------------------------------------------------------------------------ */
/* Context                                                                                                 */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_whisper_context kggml_whisper_context;

typedef struct kggml_whisper_context_params {
    /**
     * kggml_backend_kind. KGGML_BACKEND_CPU sets whisper_context_params.use_gpu = false *before*
     * whisper_init_from_file_with_params_no_state(), so ggml never creates a GPU backend (on iOS this keeps
     * all work on Accelerate / NEON, which stays legal in the background). KGGML_BACKEND_METAL /
     * KGGML_BACKEND_VULKAN set use_gpu = true. KGGML_BACKEND_COREML additionally enables the CoreML
     * encoder (see kggml_whisper_has_coreml()); the decoder then uses the GPU when one is available.
     * Default: KGGML_BACKEND_CPU.
     */
    int32_t backend;
    int32_t gpu_device; /* ggml GPU device index, default 0                       */
    int32_t flash_attn; /* 1 = whisper flash attention (upstream default, all backends) */
    /**
     * kggml_whisper_alignment_heads (#303), default KGGML_WHISPER_AHEADS_NONE. Anything else turns on whisper.cpp's
     * DTW token timestamps (dtw_token_timestamps) with these cross-attention alignment heads, and forces flash_attn
     * off (upstream silently disables DTW with flash attention). The model's header is read first: AUTO picks the
     * preset of the model's family (or the top half of the decoder layers, WHISPER_AHEADS_N_TOP_MOST, for any other
     * shape), and an explicit preset that does not fit the model fails with KGGML_STATUS_INVALID_ARGUMENT.
     */
    int32_t alignment_heads;
} kggml_whisper_context_params;

/** DTW alignment heads of kggml_whisper_context_params.alignment_heads (whisper_alignment_heads_preset). */
typedef enum kggml_whisper_alignment_heads {
    KGGML_WHISPER_AHEADS_NONE = 0, /* DTW off (default)                                                    */
    KGGML_WHISPER_AHEADS_AUTO = 1, /* the preset of the model's family, else the top half of decoder layers */
    KGGML_WHISPER_AHEADS_TINY_EN = 2,
    KGGML_WHISPER_AHEADS_TINY = 3,
    KGGML_WHISPER_AHEADS_BASE_EN = 4,
    KGGML_WHISPER_AHEADS_BASE = 5,
    KGGML_WHISPER_AHEADS_SMALL_EN = 6,
    KGGML_WHISPER_AHEADS_SMALL = 7,
    KGGML_WHISPER_AHEADS_MEDIUM_EN = 8,
    KGGML_WHISPER_AHEADS_MEDIUM = 9,
    KGGML_WHISPER_AHEADS_LARGE_V1 = 10,
    KGGML_WHISPER_AHEADS_LARGE_V2 = 11,
    KGGML_WHISPER_AHEADS_LARGE_V3 = 12,
    KGGML_WHISPER_AHEADS_LARGE_V3_TURBO = 13
} kggml_whisper_alignment_heads;

/** Fills `params` with defaults (CPU, device 0, flash attention on, no DTW alignment heads). */
KGGML_WHISPER_API kggml_status kggml_whisper_context_default_params(kggml_whisper_context_params * params);

/**
 * Loads a whisper ggml model (.bin) from `model_path`. Returns KGGML_STATUS_MODEL_LOAD_FAILED when the file
 * is missing or invalid, KGGML_STATUS_BACKEND_UNAVAILABLE when the requested backend is not compiled into
 * the runtime / not present on this device (CoreML: not compiled into this module), or when a GPU backend
 * fails the load-time warm-up (1 s of silence encoded, the decoder run at its batch widths, so a compute
 * pipeline the driver cannot build fails here instead of in the first transcription; the reason is logged). `params` may be NULL
 * for defaults. Holds one kggml_runtime_init() reference until kggml_whisper_free().
 */
KGGML_WHISPER_API kggml_status kggml_whisper_init_from_file(const char * model_path,
                                                            const kggml_whisper_context_params * params,
                                                            kggml_whisper_context ** out_context);

/**
 * kggml_whisper_init_from_file() for a model inside an open file (#418): `length` bytes (-1 = up to the end of the file)
 * at `offset` of `fd`, e.g. an uncompressed Android asset. The range is read with pread(), never copied as a whole, and
 * the file offset of `fd` is neither used nor moved. `fd` is only borrowed: the caller may close it once this returns.
 * INVALID_ARGUMENT for a negative `fd` / `offset`, a `length` that is neither positive nor -1, and on Windows;
 * MODEL_LOAD_FAILED when `fd` is not a readable regular file, the file does not hold the whole range, a read fails, or
 * the model is truncated or invalid. KGGML_BACKEND_COREML runs its encoder on Metal: no `.mlmodelc` can be looked up.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_init_from_fd(int32_t fd, int64_t offset, int64_t length,
                                                          const kggml_whisper_context_params * params,
                                                          kggml_whisper_context ** out_context);

/**
 * kggml_whisper_init_from_file() for the `size` bytes of a model at `data` (#418), borrowed until this returns. The
 * weights are copied into the context, so both exist during the load. Otherwise as kggml_whisper_init_from_fd().
 */
KGGML_WHISPER_API kggml_status kggml_whisper_init_from_buffer(const void * data, size_t size,
                                                              const kggml_whisper_context_params * params,
                                                              kggml_whisper_context ** out_context);

/**
 * Duplicates `fd` (close-on-exec) into `*out_fd`, for a caller that loads the model again after the descriptor it was
 * given is closed. INVALID_ARGUMENT for a negative `fd` and on Windows, MODEL_LOAD_FAILED when `fd` is not open.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_dup_fd(int32_t fd, int32_t * out_fd);

/** Closes a descriptor kggml_whisper_dup_fd() returned. A negative `fd` is a no-op. */
KGGML_WHISPER_API void kggml_whisper_close_fd(int32_t fd);

/** Frees a context. NULL is a no-op. Must not race with any other call on the same context. */
KGGML_WHISPER_API void kggml_whisper_free(kggml_whisper_context * context);

/** Effective backend: kggml_backend_kind actually used (COREML only if the .mlmodelc encoder loaded). */
KGGML_WHISPER_API kggml_status kggml_whisper_get_backend(const kggml_whisper_context * context, int32_t * out_backend);

/** 1 when whisper_context_params.use_gpu was true for this context, otherwise 0. */
KGGML_WHISPER_API kggml_status kggml_whisper_uses_gpu(const kggml_whisper_context * context, int32_t * out_uses_gpu);

/** 1 if the model is multilingual. */
KGGML_WHISPER_API kggml_status kggml_whisper_is_multilingual(const kggml_whisper_context * context, int32_t * out);

/**
 * The context's DTW alignment heads after AUTO was resolved (#303): KGGML_WHISPER_AHEADS_NONE when DTW is off, the
 * preset AUTO picked for a known model family, or KGGML_WHISPER_AHEADS_AUTO when AUTO fell back to the top half of
 * the decoder layers.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_get_alignment_heads(const kggml_whisper_context * context,
                                                                 int32_t * out_heads);

/* ------------------------------------------------------------------------------------------------------ */
/* Languages (#301)                                                                                        */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Number of languages whisper.cpp knows (whisper_lang_max_id() + 1, 100 for the pinned version). Language ids are
 * 0 ..< this count, in whisper's order ("en" = 0, ..., "yue" = 99).
 */
KGGML_WHISPER_API int32_t kggml_whisper_lang_table_size(void);

/**
 * Number of languages the loaded model supports, ids 0 ..< count: 99 for multilingual models before large-v3, 100
 * for large-v3 / turbo, 1 ("en") for English-only models. Derived from the model's vocabulary size.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_lang_count(const kggml_whisper_context * context, int32_t * out_count);

/** whisper's code ("de") of language `id` (0 ..< kggml_whisper_lang_table_size()), in static storage. */
KGGML_WHISPER_API kggml_status kggml_whisper_lang_code(int32_t id, const char ** out_code);

/** whisper's lower-case English name ("german") of language `id`, in static storage. */
KGGML_WHISPER_API kggml_status kggml_whisper_lang_name(int32_t id, const char ** out_name);

/**
 * Resolves a language code or whisper name, case-insensitively ("de", "DE", "German"), to an id the loaded model
 * supports. INVALID_ARGUMENT for an unknown language, a language beyond the model's count ("yue" on a 99-language
 * model) and any language other than "en" on an English-only model. "auto" is not a language.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_lang_id(const kggml_whisper_context * context, const char * language,
                                                     int32_t * out_id);

/**
 * Detects the spoken language of `n_samples` 16 kHz mono float32 samples (one encoder pass and one decoder step on the
 * context's built-in state). Only the first 30 s are used; input shorter than KGGML_WHISPER_MIN_SAMPLES is zero-padded
 * to 1000 ms. Writes one probability per supported language (renormalized over the model's languages, summing to 1)
 * into out_probs[0 .. *out_count) and the most likely id into *out_top (ties: the lower id).
 *
 * `capacity` must be >= kggml_whisper_lang_count(); otherwise BUFFER_TOO_SMALL is returned before any work, with the
 * required count in *out_count (pass out_probs = NULL, capacity = 0 to query). INVALID_ARGUMENT for an English-only
 * model or empty input. Abortable like a transcription (kggml_whisper_request_abort(): CANCELLED). Invalidates the
 * segments of the previous kggml_whisper_transcribe() (count 0). `n_threads` 0 = performance thread count.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_detect_language(kggml_whisper_context * context, const float * samples,
                                                             size_t n_samples, int32_t n_threads, float * out_probs,
                                                             int32_t capacity, int32_t * out_count, int32_t * out_top);

/* ------------------------------------------------------------------------------------------------------ */
/* Abort (any thread)                                                                                      */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Atomically requests cancellation of the transcription running (or next started) on `context`. Lock-free
 * and safe from any thread, e.g. a Kotlin Job.invokeOnCompletion handler. whisper.cpp polls it through
 * whisper_full_params.abort_callback (inside every ggml graph compute) and encoder_begin_callback, and the
 * interrupted kggml_whisper_transcribe() returns KGGML_STATUS_CANCELLED. The request stays latched until
 * kggml_whisper_clear_abort().
 */
KGGML_WHISPER_API void kggml_whisper_request_abort(kggml_whisper_context * context);

/** Clears a latched abort request. Call it before starting a new transcription. */
KGGML_WHISPER_API void kggml_whisper_clear_abort(kggml_whisper_context * context);

/** 1 if an abort is currently requested, otherwise 0 (0 for NULL). */
KGGML_WHISPER_API int32_t kggml_whisper_abort_requested(const kggml_whisper_context * context);

/* ------------------------------------------------------------------------------------------------------ */
/* Voice activity detection: Silero VAD (#302)                                                             */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * One Silero VAD model (whisper.cpp's ggml format, e.g. ggml-silero-v6.2.0.bin) and its LSTM state. Always runs on the
 * CPU (whisper.cpp forces it), so it is legal in the iOS background. Not thread-safe: serialize every call on a handle
 * (except kggml_whisper_vad_request_abort()). Independent of any whisper context; it holds one kggml_runtime_init()
 * reference until kggml_whisper_vad_free().
 */
typedef struct kggml_whisper_vad kggml_whisper_vad;

/**
 * Speech segmentation parameters (whisper.cpp's whisper_vad_params, units made explicit). max_speech_s is a
 * segmentation setting, not a bound on the returned regions: speech running longer is split (at a silence where there
 * is one), but pieces less than 200 ms apart are merged again afterwards. overlap_ms never extends a region past the
 * next region's end.
 */
typedef struct kggml_whisper_vad_params {
    float threshold;        /* speech probability threshold, in (0, 1) [0.5]                                        */
    int32_t min_speech_ms;  /* >= 0 [250]: shorter speech is dropped                                                 */
    int32_t min_silence_ms; /* >= 0 [100]: shorter silence does not end a region                                     */
    int32_t max_speech_s;   /* >= 0 [0 = unlimited]: split longer speech (whole seconds; see above)                  */
    int32_t speech_pad_ms;  /* >= 0 [30]: padding added before and after each region                                 */
    int32_t overlap_ms; /* >= 0 [100]: audio after each region (except the last) kept when splicing a transcription */
} kggml_whisper_vad_params;

/** A region of detected speech, in milliseconds from the start of the analysed audio. */
typedef struct kggml_whisper_speech_region {
    int64_t start_ms;
    int64_t end_ms;
} kggml_whisper_speech_region;

/** Fills `params` with whisper.cpp's defaults (0.5, 250 ms, 100 ms, unlimited, 30 ms, 100 ms). */
KGGML_WHISPER_API kggml_status kggml_whisper_vad_default_params(kggml_whisper_vad_params * params);

/**
 * Loads a Silero VAD model on the CPU with `n_threads` threads (0 = kggml_runtime_performance_thread_count()).
 * MODEL_LOAD_FAILED for a missing or invalid file, OUT_OF_MEMORY when its weights cannot be allocated.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_vad_init_from_file(const char * path, int32_t n_threads,
                                                                kggml_whisper_vad ** out_vad);

/** Frees a VAD handle. NULL is a no-op. Must not race with any other call on it. */
KGGML_WHISPER_API void kggml_whisper_vad_free(kggml_whisper_vad * vad);

/** Samples per probability (the model's window: 512 = 32 ms for the 16 kHz Silero models). */
KGGML_WHISPER_API kggml_status kggml_whisper_vad_window_samples(const kggml_whisper_vad * vad, int32_t * out);

/** Resets the LSTM state (the start of a new, unrelated audio stream). */
KGGML_WHISPER_API kggml_status kggml_whisper_vad_reset(kggml_whisper_vad * vad);

/**
 * Requests cancellation of the kggml_whisper_vad_probabilities() / kggml_whisper_vad_detect_speech() call running (or
 * next started) on `vad`: it returns CANCELLED at the next 30.72 s block. Lock-free, any thread, like
 * kggml_whisper_request_abort(). The request stays latched until kggml_whisper_vad_clear_abort().
 */
KGGML_WHISPER_API void kggml_whisper_vad_request_abort(kggml_whisper_vad * vad);

/** Clears a latched kggml_whisper_vad_request_abort(). Call it before starting a new detection. */
KGGML_WHISPER_API void kggml_whisper_vad_clear_abort(kggml_whisper_vad * vad);

/**
 * Streaming: one speech probability per window of `samples` (16 kHz mono, `n_samples`), continuing the LSTM state of
 * the previous call (no reset); a partial last window is zero-padded. Needs `capacity` >= ceil(n_samples / window):
 * otherwise BUFFER_TOO_SMALL before any work, with that count in *out_count (pass out_probs = NULL, capacity = 0 to
 * query). CANCELLED when aborted (the LSTM state is then undefined: clear the abort and reset before reuse).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_vad_probabilities(kggml_whisper_vad * vad, const float * samples,
                                                               int32_t n_samples, float * out_probs, int32_t capacity,
                                                               int32_t * out_count);

/**
 * Offline: resets the LSTM state, detects speech in `samples` (16 kHz mono) in abortable 30.72 s blocks and returns its
 * regions (ms, within the input) with upstream's segmentation (`params` may be NULL for defaults). If `capacity` is too
 * small (or out_regions is NULL with regions found), returns BUFFER_TOO_SMALL with the region count in *out_count; the
 * result is kept for the immediate retry only: the next kggml_whisper_vad_detect_speech() with the same samples
 * pointer, count and params returns it without detecting again, and any other call on the handle (reset,
 * probabilities, a different request) drops it. Do not refill the buffer between the query and the retry.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_vad_detect_speech(kggml_whisper_vad * vad, const float * samples,
                                                               int32_t n_samples,
                                                               const kggml_whisper_vad_params * params,
                                                               kggml_whisper_speech_region * out_regions,
                                                               int32_t capacity, int32_t * out_count);

/* ------------------------------------------------------------------------------------------------------ */
/* Transcription                                                                                           */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_whisper_transcribe_params {
    /* Language code or whisper name (case-insensitive, see kggml_whisper_lang_id), "auto" or NULL. NULL / "auto" detect
       the language on multilingual models (kggml_whisper_detect_language's path, abortable) and mean "en" on
       English-only models, which reject every other language with INVALID_ARGUMENT. */
    const char * language;
    const char * initial_prompt; /* optional decoder prompt (NULL = none)                                      */
    int32_t n_threads;           /* 0 = kggml_runtime_performance_thread_count()                               */
    int32_t translate;           /* 1 = translate to English                                                    */
    int32_t no_context;          /* 1 = do not carry text context over from the previous call                  */
    int32_t single_segment;      /* 1 = force a single output segment (streaming)                              */
    int32_t no_timestamps;       /* 1 = do not decode timestamp tokens                                          */
    int32_t max_tokens;          /* max tokens per segment, 0 = no limit                                        */
    float temperature;           /* initial sampling temperature, 0 = greedy; finite (no fallback above 1)      */
    float temperature_inc;       /* fallback increment, finite; 0 = no fallback, else raised to >= 0.01     */
    /* Decoding strategy and fallback thresholds (#300). The defaults equal whisper.cpp's greedy defaults. */
    int32_t decoding;       /* kggml_whisper_decoding [GREEDY] */
    int32_t best_of;        /* 1..KGGML_WHISPER_MAX_DECODERS [5]: sampled decoders at temperature > 0 */
    int32_t beam_size;      /* 1..KGGML_WHISPER_MAX_DECODERS [5]: beams at temperature 0 (BEAM_SEARCH) */
    float no_speech_thold;  /* 0..1 [0.6]: no-speech probability above which a low-logprob segment drops */
    float entropy_thold;    /* finite, >= 0 [2.4]: a > 32-token decode below it is a repetition failure */
    float logprob_thold;    /* <= 0, may be -INFINITY [-1]: average log-prob below it fails the decode */
    int32_t suppress_blank; /* 1 = suppress blank outputs at the start of a segment [1] */
    int32_t suppress_nst;   /* 1 = suppress non-speech tokens [0] */
    /*
     * Token-level timestamps (#303). With token_timestamps = 0 and max_len = 0 (the defaults) whisper.cpp runs with
     * its own defaults and none of these fields is read.
     */
    int32_t token_timestamps; /* 1 = whisper_full_params.token_timestamps (heuristic token times) [0] */
    float thold_pt;           /* 0..1 [0.01]: timestamp token probability threshold */
    float thold_ptsum;        /* 0..1 [0.01]: timestamp token sum probability threshold */
    int32_t max_len;       /* >= 0 [0 = no limit]: re-split segments to at most this many characters (soft: never inside
                                 a token, and with split_on_word never inside a word); > 0 implies token_timestamps */
    int32_t split_on_word; /* 1 = with max_len, split at word rather than token boundaries [1] */
    /*
     * Encoder window (#399): whisper_full_params.audio_ctx, in encoder frames of 20 ms. 0 (default) encodes the
     * model's full window (kggml_whisper_n_audio_ctx(), 1500 = 30 s for released models) whatever the input length.
     * 1 .. n_audio_ctx encodes only that many frames, which makes the encoder pass proportionally cheaper for short
     * input. A window shorter than the input (after the 1000 ms padding floor) is widened to fit it, and input longer
     * than the model's window encodes the full window, so no audio is ever cut off. A context or state that encodes
     * with Core ML (fixed 30 s input) always encodes the full window. Negative values and values above the model's
     * window are INVALID_ARGUMENT. Language detection always encodes the full window.
     */
    int32_t audio_ctx;
    /*
     * Silero VAD (#302). NULL (default) decodes the whole input. Otherwise speech is detected first (on this handle,
     * borrowed: it must outlive the call; abortable through the context's abort flag), only the speech is decoded
     * (regions spliced with vad_params.overlap_ms of following audio and 100 ms of silence between them; "auto"
     * language detection runs on it), and every segment / token time is mapped back to the input. No speech: no
     * decode, zero segments. The regions are readable with kggml_whisper_speech_region_count() / _get_speech_region().
     */
    kggml_whisper_vad * vad;
    kggml_whisper_vad_params vad_params;
} kggml_whisper_transcribe_params;

/** Decoding strategy of kggml_whisper_transcribe_params.decoding (whisper_sampling_strategy). */
typedef enum kggml_whisper_decoding {
    KGGML_WHISPER_DECODING_GREEDY = 0,     /* 1 decoder at temperature 0, best_of sampled decoders above */
    KGGML_WHISPER_DECODING_BEAM_SEARCH = 1 /* beam_size beams at temperature 0, best_of sampled decoders above */
} kggml_whisper_decoding;

/**
 * The model's encoder window in encoder frames of 20 ms (hparams.n_audio_ctx: 1500 = 30 s for released Whisper models),
 * the largest kggml_whisper_transcribe_params.audio_ctx (#399).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_n_audio_ctx(const kggml_whisper_context * context, int32_t * out_frames);

/** Upper bound of best_of and beam_size (whisper.cpp's WHISPER_MAX_DECODERS). */
#define KGGML_WHISPER_MAX_DECODERS 8

/**
 * Fills `params` with defaults (auto language, greedy with best_of 5, temperature fallback 0.2, whisper.cpp's
 * default thresholds 0.6 / 2.4 / -1, suppress_blank 1, no token timestamps (thresholds 0.01 / 0.01, split_on_word 1),
 * the full encoder window (audio_ctx 0), no VAD (vad NULL, vad_params at kggml_whisper_vad_default_params()), every
 * other flag 0).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_transcribe_default_params(kggml_whisper_transcribe_params * params);

/**
 * Runs whisper_full_with_state() on `n_samples` 16 kHz mono float32 samples (zero-copy: `samples` is read
 * in place, except that input shorter than KGGML_WHISPER_MIN_SAMPLES is copied and zero-padded to 1000 ms).
 * `params` may be NULL for defaults. Returns KGGML_STATUS_CANCELLED if kggml_whisper_request_abort() was
 * called before or during the run; segments of a cancelled run are discarded (count 0). A decoder KV cache that
 * cannot be allocated (more decoders: best_of / beam_size) returns KGGML_STATUS_OUT_OF_MEMORY: the context's state is
 * replaced by a fresh one (text context carried over from earlier calls is dropped) and stays usable, e.g. with fewer
 * decoders; if even a fresh state cannot be allocated, every later call returns KGGML_STATUS_OUT_OF_MEMORY until the
 * context is freed and the model loaded again. kggml_whisper_transcribe_with_state() treats its state the same way.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_transcribe(kggml_whisper_context * context, const float * samples,
                                                        size_t n_samples,
                                                        const kggml_whisper_transcribe_params * params);

typedef struct kggml_whisper_segment {
    int64_t t0_ms;        /* segment start, milliseconds from the start of the transcribed buffer */
    int64_t t1_ms;        /* segment end                                                         */
    float no_speech_prob; /* whisper no-speech probability of the segment                       */
    const char * text;    /* UTF-8, NUL-terminated; valid until the next transcribe / free       */
} kggml_whisper_segment;

/**
 * Speech regions (ms of the input) of the last successful kggml_whisper_transcribe() with a VAD; 0 without one, after
 * a failure and after language detection.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_speech_region_count(const kggml_whisper_context * context, int32_t * out);

/** Speech region `index` (0 <= index < count) of the last kggml_whisper_transcribe() with a VAD. */
KGGML_WHISPER_API kggml_status kggml_whisper_get_speech_region(const kggml_whisper_context * context, int32_t index,
                                                               kggml_whisper_speech_region * out);

/** Number of segments produced by the last successful kggml_whisper_transcribe(). */
KGGML_WHISPER_API kggml_status kggml_whisper_segment_count(const kggml_whisper_context * context, int32_t * out_count);

/** Segment `index` (0 <= index < count) of the last transcription. */
KGGML_WHISPER_API kggml_status kggml_whisper_get_segment(const kggml_whisper_context * context, int32_t index,
                                                         kggml_whisper_segment * out_segment);

/** kggml_whisper_token.flags bit: a special token (id >= whisper_token_eot: <|endoftext|>, task / language, timestamps). */
#define KGGML_WHISPER_TOKEN_SPECIAL 1

/** One decoded token of a segment (#303). Times are milliseconds from the start of the transcribed buffer. */
typedef struct kggml_whisper_token {
    int32_t id;        /* vocabulary id                                                                          */
    int32_t flags;     /* KGGML_WHISPER_TOKEN_* bits                                                             */
    int64_t t0_ms;     /* heuristic start (token_timestamps), -1 when not computed                              */
    int64_t t1_ms;     /* heuristic end, -1 when not computed                                                    */
    int64_t dtw_t0_ms; /* DTW start (t_dtw_start), -1 when the context has no alignment heads or the token is special */
    int64_t dtw_t1_ms; /* DTW end (t_dtw), -1 likewise                                                            */
    float p;           /* probability of the token                                                               */
    float plog;        /* log probability of the token                                                           */
    const char * text; /* raw bytes of the token piece (whisper_token_to_str), NUL-terminated; may be an incomplete
                           UTF-8 sequence. Owned by the model: valid until the context is freed.                */
} kggml_whisper_token;

/**
 * Tokens of segment `index` of the last kggml_whisper_transcribe(), in decode order, special tokens included (and
 * flagged). If `capacity` is too small (or `out` is NULL), returns KGGML_STATUS_BUFFER_TOO_SMALL with the required
 * count in `out_count`.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_get_segment_token_data(const kggml_whisper_context * context,
                                                                    int32_t index, kggml_whisper_token * out,
                                                                    int32_t capacity, int32_t * out_count);

/**
 * Language the last successful kggml_whisper_transcribe() decoded with: its id (see kggml_whisper_lang_code) and, when
 * it was auto-detected, the detection probability, else -1. *out_id is -1 when no transcription has succeeded since
 * the last failure / detection.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_result_language(const kggml_whisper_context * context, int32_t * out_id,
                                                             float * out_probability);

/**
 * Where the last kggml_whisper_transcribe() spent its time (#413), from whisper.cpp's per-state counters: each
 * transcription resets them when it starts and keeps a copy when it ends, so later work on the context (a language
 * detection) does not change them. Times in milliseconds.
 */
typedef struct kggml_whisper_timings {
    double mel_ms;    /**< log-mel spectrogram */
    double encode_ms; /**< encoder passes, including language detection */
    double decode_ms; /**< decoder passes: prompt, single-token and batched */
    double sample_ms; /**< token sampling */
    int32_t n_encode; /**< encoder passes */
    int32_t n_decode; /**< tokens run through the decoder (prompt included, every decoder and fallback) */
} kggml_whisper_timings;

/**
 * Timings of the last kggml_whisper_transcribe() on `context` (zero before the first one, and for a call that was
 * rejected, cancelled before it started or decoded nothing, e.g. no speech under a VAD). A call cancelled mid-run
 * reports the partial counters of the work it did: check its status before reading them.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_get_timings(const kggml_whisper_context * context,
                                                         kggml_whisper_timings * out);

/**
 * Called synchronously on the thread running kggml_whisper_transcribe_with_callbacks() each time whisper.cpp
 * finalizes new segments (#409): segments [first_index, first_index + n_new) of `context` are then readable through
 * kggml_whisper_get_segment() / kggml_whisper_get_segment_token_data() (from inside the callback; times already mapped
 * back to the input with a VAD). No segment is announced twice, but with DTW alignment heads whisper.cpp may skip the
 * callback for a 30 s window: after the call, read kggml_whisper_segment_count() to pick up the rest.
 * Return KGGML_STATUS_OK (0) to continue; any other kggml_status stops decoding at the next abort poll and becomes the
 * result of kggml_whisper_transcribe_with_callbacks() (unless an abort request makes it CANCELLED).
 * The callback must not call kggml_whisper_transcribe*() or free the context.
 */
typedef int32_t (*kggml_whisper_segment_callback)(kggml_whisper_context * context, int32_t first_index, int32_t n_new,
                                                  void * user_data);

/**
 * Called synchronously on the thread running kggml_whisper_transcribe_with_callbacks() with the share of the decoded
 * input in percent (0..100; of the detected speech with a VAD), at the start of every decoder window (#409). Values
 * strictly increase within one call; whisper.cpp's last report may stay below 100 (it stops 100 ms before the end), a
 * successful return means 100. Return KGGML_STATUS_OK (0) to continue; any other kggml_status stops decoding like a
 * kggml_whisper_segment_callback's.
 */
typedef int32_t (*kggml_whisper_progress_callback)(int32_t progress, void * user_data);

/**
 * kggml_whisper_transcribe() that also reports its progress (#409): `on_segments` (optional) for every batch of newly
 * finalized segments and `on_progress` (optional) for the decoded share of the input, both with `user_data`. Results,
 * accessors and every other behaviour equal kggml_whisper_transcribe()'s: segments of a cancelled or failed run are
 * discarded (count 0) once the call returns, also those already announced.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_transcribe_with_callbacks(kggml_whisper_context * context,
                                                                       const float * samples, size_t n_samples,
                                                                       const kggml_whisper_transcribe_params * params,
                                                                       kggml_whisper_segment_callback on_segments,
                                                                       kggml_whisper_progress_callback on_progress,
                                                                       void * user_data);

/* ------------------------------------------------------------------------------------------------------ */
/* Streaming states (whisper_init_state / whisper_free_state)                                              */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * An additional, separately allocated whisper_state (KV caches, compute buffers, decoded results) on a loaded
 * context. A live audio stream owns one so that its decodes never disturb kggml_whisper_transcribe() results
 * (which use the context's built-in state) or other streams. States share the context's model weights and
 * its abort flag. Like the context, a state is not thread-safe: every call on a context and its states is
 * serialized on one thread.
 */
typedef struct kggml_whisper_state kggml_whisper_state;

/**
 * Creates a state on `context` via whisper_init_state() (same backend / CoreML choice as the context). Free it
 * with kggml_whisper_state_free() BEFORE kggml_whisper_free() of its context.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_state_create(kggml_whisper_context * context,
                                                          kggml_whisper_state ** out_state);

/** Frees a state via whisper_free_state(). NULL is a no-op. Must not race with any call on the state. */
KGGML_WHISPER_API void kggml_whisper_state_free(kggml_whisper_state * state);

/**
 * Maximum number of prompt tokens whisper.cpp conditions a decode on (n_text_ctx / 2 - 1, i.e. 223 for every
 * released Whisper model). Longer prompt_tokens arrays are accepted; whisper.cpp keeps their newest tokens.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_max_prompt_tokens(const kggml_whisper_context * context,
                                                               int32_t * out_count);

/**
 * Called synchronously on the thread running kggml_whisper_transcribe_with_state() each time whisper.cpp
 * finalizes new segments: segments [first_index, first_index + n_new) of `state` are then readable through
 * kggml_whisper_state_get_segment() / kggml_whisper_state_get_segment_tokens() /
 * kggml_whisper_state_get_segment_token_data() (from inside the callback). No segment is announced twice, also with
 * DTW alignment heads (#303), but with them whisper.cpp may skip the callback for a 30 s window: after the call, read
 * kggml_whisper_state_segment_count() to pick up segments that were not announced.
 * Return KGGML_STATUS_OK (0) to continue; any other kggml_status stops decoding at the next abort poll and
 * becomes the result of kggml_whisper_transcribe_with_state() (unless an abort request makes it CANCELLED).
 * The callback must not call kggml_whisper_transcribe*() or free the context / state.
 */
typedef int32_t (*kggml_whisper_new_segment_callback)(kggml_whisper_state * state, int32_t first_index, int32_t n_new,
                                                      void * user_data);

/**
 * Like kggml_whisper_transcribe(), but runs whisper_full_with_state() on `state` (which must have been created
 * on `context`) and additionally:
 *   - conditions the decoder on `prompt_tokens` (whisper_full_params.prompt_tokens; NULL / 0 = none). Every
 *     id must be a vocabulary id (0 <= id < n_vocab), normally text tokens carried over from earlier segments
 *     (kggml_whisper_state_get_segment_tokens()). When prompt tokens are given, params->initial_prompt is
 *     ignored (upstream semantics). With params->no_context = 1 they are the ONLY decoder history, which makes
 *     a stream's carry-over explicit and deterministic.
 *   - invokes `callback` (optional) for every newly finalized segment.
 * Input shorter than KGGML_WHISPER_MIN_SAMPLES is zero-padded to 1000 ms exactly as in kggml_whisper_transcribe().
 * Segments of a cancelled or failed run are discarded (count 0).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_transcribe_with_state(
    kggml_whisper_context * context, kggml_whisper_state * state, const float * samples, size_t n_samples,
    const kggml_whisper_transcribe_params * params, const int32_t * prompt_tokens, int32_t n_prompt_tokens,
    kggml_whisper_new_segment_callback callback, void * user_data);

/** Number of segments of the last successful kggml_whisper_transcribe_with_state() on `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_state_segment_count(const kggml_whisper_state * state,
                                                                 int32_t * out_count);

/** Segment `index` of `state` (text valid until the next transcription on / free of the state). */
KGGML_WHISPER_API kggml_status kggml_whisper_state_get_segment(const kggml_whisper_state * state, int32_t index,
                                                               kggml_whisper_segment * out_segment);

/**
 * Text token ids of segment `index` of `state`, in decode order, excluding special and timestamp tokens
 * (ids >= whisper_token_eot). These are what a stream carries forward as prompt_tokens. If `capacity` is too
 * small (or `out_tokens` is NULL), returns KGGML_STATUS_BUFFER_TOO_SMALL with the required count in `out_count`.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_state_get_segment_tokens(const kggml_whisper_state * state, int32_t index,
                                                                      int32_t * out_tokens, int32_t capacity,
                                                                      int32_t * out_count);

/** Like kggml_whisper_get_segment_token_data(), for segment `index` of streaming state `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_state_get_segment_token_data(const kggml_whisper_state * state,
                                                                          int32_t index, kggml_whisper_token * out,
                                                                          int32_t capacity, int32_t * out_count);

/** kggml_whisper_speech_region_count() for the last kggml_whisper_transcribe_with_state() on `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_state_speech_region_count(const kggml_whisper_state * state,
                                                                       int32_t * out);

/** kggml_whisper_get_speech_region() for streaming state `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_state_get_speech_region(const kggml_whisper_state * state, int32_t index,
                                                                     kggml_whisper_speech_region * out);

/** kggml_whisper_result_language() for the last successful kggml_whisper_transcribe_with_state() on `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_state_result_language(const kggml_whisper_state * state, int32_t * out_id,
                                                                   float * out_probability);

/** kggml_whisper_get_timings() for the last kggml_whisper_transcribe_with_state() on `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_state_get_timings(const kggml_whisper_state * state,
                                                               kggml_whisper_timings * out);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_WHISPER_H */
