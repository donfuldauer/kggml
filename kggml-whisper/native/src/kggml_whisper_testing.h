/*
 * kggml_whisper_testing.h - INTERNAL fault-injection hooks for the kggml_whisper test suite.
 *
 * Only compiled in when KGGML_WHISPER_TEST_HOOKS is ON (implied by KGGML_WHISPER_BUILD_TESTS). Release and
 * packaging builds never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_WHISPER_TESTING_H
#define KGGML_WHISPER_TESTING_H

#include "kggml_whisper.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum kggml_whisper_test_fault {
    KGGML_WHISPER_TEST_FAULT_NONE = 0,
    KGGML_WHISPER_TEST_FAULT_BAD_ALLOC = 1,     /* std::bad_alloc            -> OUT_OF_MEMORY  */
    KGGML_WHISPER_TEST_FAULT_RUNTIME_ERROR = 2, /* std::runtime_error        -> NATIVE_FAILURE */
    KGGML_WHISPER_TEST_FAULT_LOGIC_ERROR = 3,   /* std::out_of_range         -> NATIVE_FAILURE */
    KGGML_WHISPER_TEST_FAULT_NON_STD = 4        /* throw 42                  -> UNKNOWN        */
} kggml_whisper_test_fault;

/** Arms a one-shot fault: the next guarded kggml_whisper_* call on this thread throws it inside its guard. */
KGGML_WHISPER_API void kggml_whisper_test_inject_fault(int32_t fault);

/**
 * Invokes the exact abort callback and encoder-begin callback that kggml_whisper_transcribe() installs in
 * whisper_full_params for `context` and reports their results (1 = abort / 0 = continue for the abort
 * callback; 1 = continue / 0 = stop for encoder-begin).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_poll_callbacks(kggml_whisper_context * context, int32_t * out_abort,
                                                                 int32_t * out_encoder_continue);

/**
 * Arms a test-only countdown: after `n` further abort-callback polls during the next transcription the
 * context requests abort on itself, simulating a cancellation that lands mid-inference. -1 disarms.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_abort_after_polls(kggml_whisper_context * context, int32_t n);

/** Number of abort-callback polls whisper.cpp made during the last transcription (proves plumbing). */
KGGML_WHISPER_API kggml_status kggml_whisper_test_abort_poll_count(const kggml_whisper_context * context,
                                                                   int64_t * out_polls);

/** whisper_context_params.use_gpu that kggml_whisper_init_from_file() would pass for `params`. */
KGGML_WHISPER_API kggml_status kggml_whisper_test_resolve_use_gpu(const kggml_whisper_context_params * params,
                                                                  int32_t * out_use_gpu, int32_t * out_coreml_allowed);

/**
 * Load-time warm-up (#219) of kggml_whisper_init_from_file(): 0 (default) warms up GPU contexts only, 1 warms up
 * every context (CPU included), 2 also makes the warm-up fail so the init returns BACKEND_UNAVAILABLE.
 */
KGGML_WHISPER_API void kggml_whisper_test_warmup_mode(int32_t mode);

/**
 * Makes the next `n` weight-buffer allocations of whisper.cpp's model loader fail, as a GPU / device refusing the
 * buffer does (#274), process-wide; 0 disarms. kggml_whisper_init_from_file() then reports BACKEND_UNAVAILABLE for a
 * GPU context and OUT_OF_MEMORY for the CPU, and never aborts.
 */
KGGML_WHISPER_API void kggml_whisper_test_fail_weight_allocs(int32_t n);

/** Number of kggml_whisper_state objects currently alive in this process (leak / deterministic-free checks). */
KGGML_WHISPER_API int64_t kggml_whisper_test_live_state_count(void);

/**
 * The prompt_tokens the last kggml_whisper_transcribe_with_state() on `state` handed to whisper.cpp (after
 * validation). Same BUFFER_TOO_SMALL protocol as kggml_whisper_state_get_segment_tokens().
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_state_last_prompt(const kggml_whisper_state * state,
                                                                    int32_t * out_tokens, int32_t capacity,
                                                                    int32_t * out_count);

/** The decoding-related whisper_full_params that a transcription with given kggml params runs with (#300). */
typedef struct kggml_whisper_test_full_params {
    int32_t strategy;         /* whisper_sampling_strategy                                                    */
    int32_t greedy_best_of;   /* whisper_full_params.greedy.best_of                                           */
    int32_t beam_size;        /* whisper_full_params.beam_search.beam_size                                    */
    float beam_patience;      /* whisper_full_params.beam_search.patience                                     */
    float length_penalty;     /* whisper_full_params.length_penalty                                           */
    float temperature;        /* whisper_full_params.temperature                                              */
    float temperature_inc;    /* whisper_full_params.temperature_inc                                          */
    float no_speech_thold;    /* whisper_full_params.no_speech_thold                                          */
    float entropy_thold;      /* whisper_full_params.entropy_thold                                            */
    float logprob_thold;      /* whisper_full_params.logprob_thold                                            */
    int32_t suppress_blank;   /* whisper_full_params.suppress_blank                                           */
    int32_t suppress_nst;     /* whisper_full_params.suppress_nst                                             */
    int32_t n_decoders_first; /* decoders whisper.cpp runs at the first temperature                           */
    int32_t n_decoders_max;   /* decoders whisper.cpp sizes the KV cache for (n_decoders, max 8 or it fails) */
    int32_t token_timestamps; /* whisper_full_params.token_timestamps (#303)                                  */
    float thold_pt;           /* whisper_full_params.thold_pt                                                 */
    float thold_ptsum;        /* whisper_full_params.thold_ptsum                                              */
    int32_t max_len;          /* whisper_full_params.max_len                                                  */
    int32_t split_on_word;    /* whisper_full_params.split_on_word                                            */
} kggml_whisper_test_full_params;

/**
 * Resolves `params` (NULL = defaults) exactly as kggml_whisper_transcribe() does and reports the decoding-related
 * whisper_full_params it would run with. Fails like the transcription would on invalid params.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_effective_full_params(const kggml_whisper_context * context,
                                                                        const kggml_whisper_transcribe_params * params,
                                                                        kggml_whisper_test_full_params * out);

/**
 * One-shot: the next kggml_whisper_transcribe() / kggml_whisper_transcribe_with_state() on `context` skips
 * whisper.cpp and treats `rc` as whisper_full_with_state()'s return code (e.g. -7, a KV cache allocation failure).
 * 0 disarms.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_force_full_rc(kggml_whisper_context * context, int32_t rc);

/**
 * Makes the next `n` KV-cache allocations (whisper_kv_cache_init: state creation and the decoder cache growth of
 * whisper_full_with_state) fail, process-wide (#300); 0 disarms.
 */
KGGML_WHISPER_API void kggml_whisper_test_fail_kv_allocs(int32_t n);

/**
 * Runs `callback(user_data)` on the allocating thread whenever a KV-cache allocation is made to fail
 * (kggml_whisper_test_fail_kv_allocs), e.g. to request an abort at that exact moment; NULL removes it. Set it only
 * while no transcription runs.
 */
KGGML_WHISPER_API void kggml_whisper_test_on_forced_kv_failure(void (*callback)(void *), void * user_data);

/** whisper_context_params.flash_attn `context` was loaded with (forced off by DTW alignment heads, #303). */
KGGML_WHISPER_API kggml_status kggml_whisper_test_flash_attn(const kggml_whisper_context * context,
                                                             int32_t * out_flash_attn);

/**
 * Reads the header of `model_path` and resolves `alignment_heads` against it exactly as kggml_whisper_init_from_file()
 * does (#303), without loading the model: `out_preset` / `out_n_top` receive the whisper_alignment_heads_preset and
 * dtw_n_top whisper.cpp would get, `out_resolved` what kggml_whisper_get_alignment_heads() would report.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_resolve_alignment_heads(const char * model_path,
                                                                          int32_t alignment_heads, int32_t * out_preset,
                                                                          int32_t * out_n_top, int32_t * out_resolved);

/** The kggml_status a whisper_full_with_state() return code maps to (status_from_full_rc). */
KGGML_WHISPER_API kggml_status kggml_whisper_test_status_from_full_rc(int32_t rc);

/**
 * The encoder window (whisper.cpp's state exp_n_audio_ctx, 0 = the model's full window) the last decode ran with on
 * `state`, or on the context's own state when `state` is NULL (#399).
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_audio_ctx(const kggml_whisper_context * context,
                                                            const kggml_whisper_state * state, int32_t * out_audio_ctx);

/**
 * The audio_ctx a decode of `n_samples` (already padded to the 1000 ms floor) runs with for a requested `requested`
 * on a model of `model_ctx` frames, `coreml` != 0 for a Core ML state (#399, fit_audio_ctx).
 */
KGGML_WHISPER_API int32_t kggml_whisper_test_fit_audio_ctx(int32_t requested, int32_t model_ctx, size_t n_samples,
                                                           int32_t coreml);

/* ---- Silero VAD (#302) ---------------------------------------------------------------------------------- */

/** Number of whisper_full_with_state() calls (or their forced replacements) in this process. */
KGGML_WHISPER_API int64_t kggml_whisper_test_full_call_count(void);

/** Number of kggml_whisper_vad handles currently alive in this process. */
KGGML_WHISPER_API int64_t kggml_whisper_test_live_vad_count(void);

/**
 * Arms a countdown on `vad`: once `n` detection blocks (30.72 s each) of a call ran, the call is cancelled as if
 * aborted (a standalone call through the VAD's own flag, a transcription through its context's abort flag). -1 disarms.
 */
KGGML_WHISPER_API kggml_status kggml_whisper_test_vad_abort_after_blocks(kggml_whisper_vad * vad, int32_t n);

/** Detection blocks the last call on `vad` ran. */
KGGML_WHISPER_API kggml_status kggml_whisper_test_vad_block_count(const kggml_whisper_vad * vad, int64_t * out);

/** Spliced speech samples the last transcription with a VAD decoded (before padding) on `context` or `state`. */
KGGML_WHISPER_API kggml_status kggml_whisper_test_spliced_samples(const kggml_whisper_context * context,
                                                                  const kggml_whisper_state * state, int64_t * out);

/** A log message: ggml_log_level as an int, the text. */
typedef void (*kggml_whisper_test_log_fn)(int32_t level, const char * text, void * user_data);

/**
 * Sends every message that passes kggml's whisper log filter to `callback` instead of the logger it captured (NULL
 * restores that logger). Installs the filter first if no context / VAD did yet.
 */
KGGML_WHISPER_API void kggml_whisper_test_capture_log(kggml_whisper_test_log_fn callback, void * user_data);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_WHISPER_TESTING_H */
