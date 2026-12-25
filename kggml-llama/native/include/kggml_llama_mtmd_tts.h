/*
 * kggml_llama_mtmd_tts.h - speech synthesis part of the Kggml multimodal add-on's C ABI (libkggml_llama_mtmd, #414):
 * text to mono PCM with llama.cpp's libmtmd speech models. Supported families: Kokoro and Pocket TTS.
 *
 * A kggml_llama_mtmd_tts owns everything it needs (its own model, context and projector), so it is independent of any
 * kggml_llama_model the app holds. Conventions are those of kggml_llama_mtmd.h; errors are read with
 * kggml_llama_mtmd_last_error().
 *
 * One segment of text at a time: kggml_llama_mtmd_tts_begin(), then kggml_llama_mtmd_tts_next() until `out_done` is 1.
 * Threading: the caller serializes every call on an object, except kggml_llama_mtmd_tts_request_abort(), which any
 * thread may call while the object is alive.
 */
#ifndef KGGML_LLAMA_MTMD_TTS_H
#define KGGML_LLAMA_MTMD_TTS_H

#include "kggml_llama_mtmd.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kggml_llama_mtmd_tts kggml_llama_mtmd_tts;

typedef struct kggml_llama_mtmd_tts_params {
    int32_t backend;    /* kggml_backend_kind of the model and the projector, default KGGML_BACKEND_CPU  */
    int32_t gpu_layers; /* model layers offloaded to the GPU, -1 = all (ignored for CPU), default -1     */
    int32_t n_threads;  /* 0 = kggml_runtime_performance_thread_count() (default)                        */
    int32_t flash_attn; /* -1 = auto (default), 0 = off, 1 = on                                          */
    int32_t use_mmap;   /* 1 = mmap the model file (default), 0 = read it into memory                    */
} kggml_llama_mtmd_tts_params;

/** Fills `params` with defaults. */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_default_params(kggml_llama_mtmd_tts_params * params);

/**
 * Loads the speech model `model_path` with its projector `mmproj_path` (both GGUF). `params` may be NULL (defaults).
 * MODEL_LOAD_FAILED when a file is missing or invalid, or when the pair is not a Kokoro or Pocket TTS model;
 * BACKEND_UNAVAILABLE and OUT_OF_MEMORY as for kggml_llama_model_load() and kggml_llama_mtmd_init().
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_load(const char * model_path, const char * mmproj_path,
                                                            const kggml_llama_mtmd_tts_params * params,
                                                            kggml_llama_mtmd_tts ** out_tts);

/** Frees a synthesizer. NULL is a no-op. Must not race with any other call on it. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_tts_free(kggml_llama_mtmd_tts * tts);

typedef struct kggml_llama_mtmd_tts_info {
    int32_t sample_rate;       /* Hz of the generated PCM                                               */
    int32_t n_voices;          /* predefined voices (kggml_llama_mtmd_tts_voice_name())                 */
    int32_t speaker_reference; /* 1 = kggml_llama_mtmd_tts_options.speaker is accepted (voice cloning)  */
} kggml_llama_mtmd_tts_info;

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_get_info(const kggml_llama_mtmd_tts * tts,
                                                                kggml_llama_mtmd_tts_info * out_info);

/** Name of predefined voice `index` (0 = the default voice); NULL when out of range. Valid as long as `tts`. */
KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_tts_voice_name(const kggml_llama_mtmd_tts * tts, int32_t index);

/* Longest text of one kggml_llama_mtmd_tts_begin() call, in UTF-8 bytes: split longer text at sentence ends. Speech
 * quality drops on long segments, and a text template's work grows faster than the text. */
#define KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES 300

/* Longest speaker clip, in seconds. */
#define KGGML_LLAMA_MTMD_TTS_MAX_SPEAKER_SECONDS 30

typedef struct kggml_llama_mtmd_tts_options {
    const char * voice;                /* a predefined voice, NULL = the default one; NULL with `speaker` set     */
    const kggml_llama_media * speaker; /* KGGML_LLAMA_MEDIA_AUDIO_PCM_* clip of the voice to clone, NULL = none   */
    const char * language;             /* e.g. "en-us", NULL = from the voice (used by Kokoro's text template)    */
    uint32_t seed;                     /* the same seed gives the same audio; UINT32_MAX = random                 */
} kggml_llama_mtmd_tts_options;

/**
 * Starts speaking `text` (UTF-8, 1..KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES bytes) and drops whatever an earlier call left
 * unfinished. `options` may be NULL. The buffers are only read during the call. INVALID_ARGUMENT for empty or too long
 * text, an unknown voice, a model without voices and no speaker clip, an unusable speaker clip, or text the model has
 * no sounds for; CANCELLED after
 * kggml_llama_mtmd_tts_request_abort().
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_begin(kggml_llama_mtmd_tts * tts, const char * text,
                                                             size_t text_len,
                                                             const kggml_llama_mtmd_tts_options * options);

/**
 * Generates until new audio is available or the text is finished. `*out_samples` (`*out_n` mono floats in [-1, 1], may
 * be 0 with the last call) stays valid until the next call on `tts`; `*out_done` = 1 ends the segment. Pocket TTS
 * returns 0.64 s at a time, Kokoro the whole segment. INVALID_ARGUMENT without a started segment; CANCELLED after
 * kggml_llama_mtmd_tts_request_abort() (checked inside the model's graphs). After a failure the segment is over.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_next(kggml_llama_mtmd_tts * tts, const float ** out_samples,
                                                            size_t * out_n, int32_t * out_done);

/**
 * Asks the running (or next) kggml_llama_mtmd_tts_begin() / _next() to stop. Lock-free, any thread. The request stays
 * latched until kggml_llama_mtmd_tts_clear_abort().
 */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_tts_request_abort(kggml_llama_mtmd_tts * tts);

/** Clears a latched abort request, before new work. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_tts_clear_abort(kggml_llama_mtmd_tts * tts);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_MTMD_TTS_H */
