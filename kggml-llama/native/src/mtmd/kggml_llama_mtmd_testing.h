/*
 * kggml_llama_mtmd_testing.h - INTERNAL fault-injection and introspection hooks for the kggml_llama_mtmd test suite.
 *
 * Only compiled in when KGGML_LLAMA_MTMD_TEST_HOOKS is ON (with KGGML_LLAMA_BUILD_TESTS). Release and packaging builds
 * never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_LLAMA_MTMD_TESTING_H
#define KGGML_LLAMA_MTMD_TESTING_H

#include "kggml_llama_mtmd.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Arms a one-shot fault (a kggml_llama_test_fault value): the next guarded kggml_llama_mtmd_* call throws it. */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_inject_fault(int32_t fault);

/** Number of kggml_llama_mtmd projectors and chunks currently alive. */
KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_live_objects(void);

/**
 * Makes the next `n` libmtmd projector weight-buffer allocations (with tensors to allocate) fail as if ggml could not
 * allocate them (#276): kggml_llama_mtmd_init() then returns BACKEND_UNAVAILABLE (GPU buffer type) or OUT_OF_MEMORY
 * (CPU) instead of aborting. Process-wide; 0 disarms.
 */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_fail_projector_allocs(int32_t n);

/**
 * Overrides the projector's "audio usable in prompts" flag (kggml_llama_mtmd_get_caps() `out_audio`, #297), e.g. 0 to
 * stand in for a realtime-only or speech-generation projector, whose audio must be rejected before mtmd_tokenize().
 */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_set_audio_ok(kggml_llama_mtmd * mtmd, int32_t audio_ok);

/** -1 while no context encodes media with the projector, otherwise the number of contexts waiting for their turn. */
KGGML_LLAMA_MTMD_API int32_t kggml_llama_mtmd_test_encoding_waiters(kggml_llama_mtmd * mtmd);

/** Process-wide number of mtmd_tokenize() calls made by kggml_llama_mtmd_tokenize*() so far. */
KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_tokenize_calls(void);

/** Process-wide number of clips handed to libmtmd straight from the caller's buffer (mono F32 at the model rate). */
KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_audio_direct(void);

/** Process-wide number of clips converted (S16, channels, rate) into an intermediate buffer first. */
KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_audio_converted(void);

/**
 * Runs the conversion kggml_llama_mtmd_tokenize_media() applies to one audio item (`media`) and copies up to
 * `capacity` of the resulting mono F32 samples (at the projector's rate) into `out` (may be NULL); `out_n` receives
 * their total count. Same validation and errors as tokenizing (named "media 0").
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_test_audio_samples(kggml_llama_mtmd * mtmd,
                                                                      const kggml_llama_media * media, float * out,
                                                                      size_t capacity, size_t * out_n);

/**
 * Chunk-by-chunk view of tokenized chunks: for each of the first `capacity` chunks its type (libmtmd's
 * MTMD_INPUT_CHUNK_TYPE_*: 0 text, 1 image, 2 audio) and token count; `out_n` receives the number of chunks. Either
 * array may be NULL.
 */
KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_test_chunks(const kggml_llama_mtmd_chunks * chunks,
                                                               int32_t * out_types, int32_t * out_tokens,
                                                               int32_t capacity, int32_t * out_n);

/**
 * Arms a one-shot abort: the next kggml_llama_mtmd_eval_chunks() on this thread calls kggml_llama_request_abort() on
 * its context right after evaluating chunk index `n` - 1 (so it stops at the boundary before chunk `n`, as a
 * kggml_llama_request_abort() from another thread during that chunk would). 0 disarms.
 */
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_abort_after_chunks(int32_t n);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_MTMD_TESTING_H */
