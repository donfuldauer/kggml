/*
 * kggml_transcribe.h - C ABI of the Kggml transcribe.cpp engine (:kggml-transcribe native layer, #402).
 *
 * libkggml_transcribe contains transcribe.cpp's shared scaffolding (loader, frontends, tokenizer, streaming commit
 * policy) plus the model families this build compiled ("moonshine_streaming") and this wrapper. Further families come
 * from add-on libraries that register with it (#403; FastConformer: kggml_transcribe_fastconformer.h). It links the shared ggml of :kggml-runtime and never contains a copy of ggml. transcribe.cpp's own
 * 0.x API (transcribe.h) is not exported: everything JNI and cinterop see is declared here.
 *
 * Conventions (same as kggml_runtime.h):
 *   - Every function returning kggml_status is wrapped in a C++ try/catch. No exception ever crosses this
 *     boundary: std::bad_alloc -> KGGML_STATUS_OUT_OF_MEMORY, other std::exception ->
 *     KGGML_STATUS_NATIVE_FAILURE, anything else -> KGGML_STATUS_UNKNOWN.
 *   - transcribe.cpp's statuses map to kggml_status: a missing, unreadable or unsupported model file ->
 *     KGGML_STATUS_MODEL_LOAD_FAILED; a bad argument, an unsupported language or task, or audio the model cannot take ->
 *     KGGML_STATUS_INVALID_ARGUMENT; a backend that cannot run the model -> KGGML_STATUS_BACKEND_UNAVAILABLE; out of
 *     memory -> KGGML_STATUS_OUT_OF_MEMORY; an abort -> KGGML_STATUS_CANCELLED; anything else ->
 *     KGGML_STATUS_NATIVE_FAILURE. The message (kggml_transcribe_last_error()) names transcribe.cpp's status.
 *   - On failure a diagnostic message is stored thread-locally; read it with kggml_transcribe_last_error().
 *
 * Threading: a kggml_transcribe_context (one model plus one session) is NOT thread-safe, and transcribe.cpp allows
 * one run or active stream per model at a time. Callers serialize every call on a context on one thread (the Kotlin
 * engine uses a dedicated single-threaded dispatcher per instance); two contexts are independent. The only
 * exceptions are kggml_transcribe_request_abort() and kggml_transcribe_abort_requested(), which are lock-free and may
 * be called from any thread at any time while the context is alive.
 *
 * Audio: 16 kHz mono float32 PCM (KGGML_TRANSCRIBE_SAMPLE_RATE), the only format transcribe.cpp accepts. Convert
 * other input with the runtime's converter (kggml_pcm.h).
 */
#ifndef KGGML_TRANSCRIBE_H
#define KGGML_TRANSCRIBE_H

#include "kggml_runtime.h" /* kggml_status, kggml_backend_kind */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(KGGML_TRANSCRIBE_BUILD)
#        define KGGML_TRANSCRIBE_API __declspec(dllexport)
#    elif defined(KGGML_TRANSCRIBE_SHARED)
#        define KGGML_TRANSCRIBE_API __declspec(dllimport)
#    else
#        define KGGML_TRANSCRIBE_API
#    endif
#else
#    define KGGML_TRANSCRIBE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Sample rate of every PCM buffer passed to this API. */
#define KGGML_TRANSCRIBE_SAMPLE_RATE 16000

/* ------------------------------------------------------------------------------------------------------ */
/* Versions & capabilities                                                                                 */
/* ------------------------------------------------------------------------------------------------------ */

/** Kggml transcribe module version (KGGML_VERSION, from VERSION_NAME in gradle.properties). Static string. */
KGGML_TRANSCRIBE_API const char * kggml_transcribe_version(void);

/** Upstream transcribe.cpp release this build was pinned to, e.g. "0.6.0". Static string. */
KGGML_TRANSCRIBE_API const char * kggml_transcribe_upstream_version(void);

/** Full 40-char upstream transcribe.cpp commit SHA (see NOTICE). Static string. */
KGGML_TRANSCRIBE_API const char * kggml_transcribe_upstream_commit(void);

/**
 * The model families (GGUF general.architecture values) that load, comma-separated: those this build compiled, then
 * those add-ons registered (e.g. "moonshine_streaming,parakeet"). A model of any other family fails to load with
 * KGGML_STATUS_MODEL_LOAD_FAILED (naming the add-on module that provides it, if one does). The string stays valid for
 * the life of the process; a later registration returns a new one.
 */
KGGML_TRANSCRIBE_API const char * kggml_transcribe_families(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Errors                                                                                                  */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Message describing the most recent failing kggml_transcribe_* call on the calling thread ("" after a success).
 * Valid until the next kggml_transcribe_* call on the same thread.
 */
KGGML_TRANSCRIBE_API const char * kggml_transcribe_last_error(void);

/** Clears the calling thread's transcribe last error. */
KGGML_TRANSCRIBE_API void kggml_transcribe_clear_last_error(void);

/* ------------------------------------------------------------------------------------------------------ */
/* Context (one model + one session)                                                                       */
/* ------------------------------------------------------------------------------------------------------ */

typedef struct kggml_transcribe_context kggml_transcribe_context;

typedef struct kggml_transcribe_context_params {
    /**
     * kggml_backend_kind: KGGML_BACKEND_CPU (default), KGGML_BACKEND_METAL or KGGML_BACKEND_VULKAN. The kind must be
     * available in this runtime (kggml_runtime_backend_available()), otherwise KGGML_STATUS_BACKEND_UNAVAILABLE.
     * KGGML_BACKEND_COREML and KGGML_BACKEND_OPENCL are not supported by transcribe.cpp (BACKEND_UNAVAILABLE).
     */
    int32_t backend;
    /** CPU threads; 0 (default) = kggml_runtime_performance_thread_count(). */
    int32_t n_threads;
    /** 1 (default) memory-maps the weights where the device can use host memory; 0 copies them. */
    int32_t use_mmap;
} kggml_transcribe_context_params;

/** Fills `params` with defaults (CPU, automatic thread count, memory-mapped weights). */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_context_default_params(kggml_transcribe_context_params * params);

/**
 * Loads the GGUF model at `model_path` (UTF-8) and creates its session. `params` may be NULL for defaults. Holds one
 * kggml_runtime_init() reference until kggml_transcribe_free(). Legacy ggml `.bin` files and models of a family this
 * build did not compile fail with KGGML_STATUS_MODEL_LOAD_FAILED.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_init_from_file(const char * model_path,
                                                                  const kggml_transcribe_context_params * params,
                                                                  kggml_transcribe_context ** out_context);

/** Frees the session, the model and the runtime reference. NULL is a no-op. An active stream is abandoned. */
KGGML_TRANSCRIBE_API void kggml_transcribe_free(kggml_transcribe_context * context);

/* ------------------------------------------------------------------------------------------------------ */
/* Model information (valid for the context's lifetime)                                                    */
/* ------------------------------------------------------------------------------------------------------ */

/** The model's family (GGUF general.architecture), e.g. "moonshine_streaming". */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_model_family(const kggml_transcribe_context * context,
                                                                const char ** out_family);

/** The model's variant (GGUF stt.variant, or the family's default name), e.g. "moonshine-streaming-tiny". */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_model_variant(const kggml_transcribe_context * context,
                                                                 const char ** out_variant);

/** Number of languages the model declares (GGUF general.languages; 0 when it declares none). */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_language_count(const kggml_transcribe_context * context,
                                                                  int32_t * out_count);

/** Language `index` (0 <= index < count), a short code such as "en". */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_language(const kggml_transcribe_context * context, int32_t index,
                                                            const char ** out_language);

/** 1 if the model can detect the spoken language (a NULL language hint is then allowed), otherwise 0. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_detects_language(const kggml_transcribe_context * context,
                                                                    int32_t * out_detects);

/** 1 if the model streams (kggml_transcribe_stream_*), otherwise 0. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_supports_streaming(const kggml_transcribe_context * context,
                                                                      int32_t * out_streams);

/**
 * Number of stream chunk sizes the model offers (kggml_transcribe_stream_begin()'s `chunk_ms`): 0 for a model without
 * a choice (moonshine_streaming, offline models). FastConformer cache-aware streaming models (Nemotron ASR streaming)
 * offer the chunks they were trained with, e.g. 1120, 560, 320 and 80 ms.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_chunk_count(const kggml_transcribe_context * context,
                                                                      int32_t * out_count);

/** Stream chunk size `index` (0 <= index < count) in milliseconds; index 0 is the model's default. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_chunk_ms(const kggml_transcribe_context * context,
                                                                   int32_t index, int32_t * out_chunk_ms);

/** The backend the model runs on, as transcribe.cpp names it: "cpu", "metal" or "vulkan". */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_backend_name(const kggml_transcribe_context * context,
                                                                const char ** out_name);

/* ------------------------------------------------------------------------------------------------------ */
/* One-shot transcription                                                                                  */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Transcribes `n_samples` samples (16 kHz mono float32, every sample finite). `language` is a hint from the model's
 * language list, or NULL for the model's default (detection where supported). Empty input returns OK with an empty
 * result. Returns KGGML_STATUS_CANCELLED when kggml_transcribe_request_abort() was called (before or during the run);
 * the request stays latched until kggml_transcribe_clear_abort(). Ends an active stream first (abandoned).
 *
 * A decode that stopped before the model's end of text (the decoder's context ran out, or the output started repeating
 * itself and the repeats were dropped) still returns OK with the partial transcript; kggml_transcribe_truncated()
 * then reports 1.
 *
 * The result (kggml_transcribe_text(), kggml_transcribe_segment()) stays readable until the next run, stream call
 * or kggml_transcribe_free(); a failed or cancelled run leaves an empty result.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_run(kggml_transcribe_context * context, const float * samples,
                                                       size_t n_samples, const char * language);

/** The last run's whole transcript (UTF-8, "" when empty). Borrowed: valid until the next run / stream call. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_text(const kggml_transcribe_context * context,
                                                        const char ** out_text);

/** The language the last run used or detected (e.g. "en"), or "" when the model reports none. Borrowed as above. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_detected_language(const kggml_transcribe_context * context,
                                                                     const char ** out_language);

/** 1 if the last run's transcript is incomplete (see kggml_transcribe_run()), otherwise 0. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_truncated(const kggml_transcribe_context * context,
                                                             int32_t * out_truncated);

/** Number of segments of the last run. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_segment_count(const kggml_transcribe_context * context,
                                                                 int32_t * out_count);

/**
 * Segment `index` of the last run: its text (borrowed as above) and its span in milliseconds from the start of the
 * audio. A segment the model gives no timestamps for (moonshine_streaming) spans the whole input; a non-empty
 * transcript without segments is reported as one such segment.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_segment(const kggml_transcribe_context * context, int32_t index,
                                                           const char ** out_text, int64_t * out_start_ms,
                                                           int64_t * out_end_ms);

/* ------------------------------------------------------------------------------------------------------ */
/* Streaming                                                                                               */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Starts a stream (replacing any previous result or stream). `language` as for kggml_transcribe_run().
 * `min_decode_interval_ms`: the minimum audio time between partial decodes (Moonshine streaming's decode throttle,
 * rounded up to whole encoder frames); -1 for the family's default cadence, 0 for a decode on every encoder advance.
 * Ignored by families without such a throttle. `chunk_ms`: the audio the encoder advances by per step, one of the
 * sizes the model offers (kggml_transcribe_stream_chunk_ms()), or -1 for the model's default; smaller chunks lower
 * the latency at some accuracy cost. A value the model does not offer (any value but -1 for a model without a choice)
 * fails with KGGML_STATUS_INVALID_ARGUMENT. Fails with KGGML_STATUS_INVALID_ARGUMENT when the model does not stream
 * (kggml_transcribe_supports_streaming()). A latched abort request fails it with KGGML_STATUS_CANCELLED.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_begin(kggml_transcribe_context * context,
                                                                const char * language, int32_t min_decode_interval_ms,
                                                                int32_t chunk_ms);

/**
 * Feeds `n_samples` (> 0, every sample finite) to the active stream. Each call costs roughly a fixed amount of work
 * whatever its length (tens of ms on a phone CPU), so feed at least ~100 ms per call. On success `out_changed` (may
 * be NULL) is 1 when the committed or tentative text changed. CANCELLED on an abort: the stream then has ended (its
 * text stays readable). Any other failure also ends the stream, except INVALID_ARGUMENT for a bad argument (NULL or
 * non-finite samples, n_samples == 0 or > INT32_MAX, no active stream), which leaves it unchanged.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_feed(kggml_transcribe_context * context,
                                                               const float * samples, size_t n_samples,
                                                               int32_t * out_changed);

/** Ends the active stream: decodes the buffered audio and commits the remaining text. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_finalize(kggml_transcribe_context * context);

/** Abandons the active stream without decoding the rest and clears its text. A no-op without a stream. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_reset(kggml_transcribe_context * context);

/** 1 while a stream is active (begun, neither finalized, reset nor failed), otherwise 0. */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_active(const kggml_transcribe_context * context,
                                                                 int32_t * out_active);

/**
 * The stream's text: `committed` is append-only for the life of the stream (bytes once reported never change),
 * `tentative` is the volatile hypothesis after it (replaced on every feed, empty after finalize). Both are UTF-8 and
 * NUL-terminated; the byte counts are their lengths. Both are "" before the first stream. Borrowed: valid until the
 * next call on the context.
 * Committed text can disagree with the model's latest raw hypothesis (moonshine_streaming re-attends over the growing
 * audio and may revise punctuation or casing it already committed); it is never rewritten. `tentative` is then the
 * hypothesis after the committed words (aligned by words, not bytes), and the stream keeps committing: each feed
 * appends what the family's stable prefix of the hypothesis (moonshine_streaming's committed tokens) adds after the
 * committed words, and finalize appends the rest of the hypothesis.
 */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_stream_text(const kggml_transcribe_context * context,
                                                               const char ** out_committed,
                                                               size_t * out_committed_bytes,
                                                               const char ** out_tentative,
                                                               size_t * out_tentative_bytes);

/* ------------------------------------------------------------------------------------------------------ */
/* Abort (any thread)                                                                                      */
/* ------------------------------------------------------------------------------------------------------ */

/**
 * Requests that the running (or next) run / stream_begin / stream_feed / stream_finalize of `context` stops: transcribe.cpp
 * polls it between chunks and after every decode step, and the call returns KGGML_STATUS_CANCELLED. Lock-free and
 * callable from any thread while the context is alive; NULL is a no-op. The request stays latched until
 * kggml_transcribe_clear_abort().
 */
KGGML_TRANSCRIBE_API void kggml_transcribe_request_abort(kggml_transcribe_context * context);

/** Clears a latched abort request. Call it before starting new work. */
KGGML_TRANSCRIBE_API void kggml_transcribe_clear_abort(kggml_transcribe_context * context);

/** 1 if an abort is currently requested, otherwise 0 (0 for NULL). */
KGGML_TRANSCRIBE_API int32_t kggml_transcribe_abort_requested(const kggml_transcribe_context * context);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_TRANSCRIBE_H */
