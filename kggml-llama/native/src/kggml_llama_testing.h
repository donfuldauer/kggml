/*
 * kggml_llama_testing.h - INTERNAL fault-injection and introspection hooks for the kggml_llama test suite.
 *
 * Only compiled in when KGGML_LLAMA_TEST_HOOKS is ON (implied by KGGML_LLAMA_BUILD_TESTS). Release and
 * packaging builds never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_LLAMA_TESTING_H
#define KGGML_LLAMA_TESTING_H

#include "kggml_llama.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum kggml_llama_test_fault {
    KGGML_LLAMA_TEST_FAULT_NONE = 0,
    KGGML_LLAMA_TEST_FAULT_BAD_ALLOC = 1,     /* std::bad_alloc            -> OUT_OF_MEMORY  */
    KGGML_LLAMA_TEST_FAULT_RUNTIME_ERROR = 2, /* std::runtime_error        -> NATIVE_FAILURE */
    KGGML_LLAMA_TEST_FAULT_LOGIC_ERROR = 3,   /* std::out_of_range         -> NATIVE_FAILURE */
    KGGML_LLAMA_TEST_FAULT_NON_STD = 4        /* throw 42                  -> UNKNOWN        */
} kggml_llama_test_fault;

/** Arms a one-shot fault: the next guarded kggml_llama_* call on this thread throws it inside its guard. */
KGGML_LLAMA_API void kggml_llama_test_inject_fault(int32_t fault);

/**
 * Invokes the exact abort callback that kggml_llama_context_create() registered with llama_set_abort_callback()
 * and reports its result (1 = abort, 0 = continue).
 */
KGGML_LLAMA_API kggml_status kggml_llama_test_poll_abort(kggml_llama_context * context, int32_t * out_abort);

/**
 * Arms a test-only countdown: after `n` further abort-callback polls the context requests abort on itself,
 * simulating a cancellation that lands in the middle of a llama_decode() graph compute. -1 disarms.
 */
KGGML_LLAMA_API kggml_status kggml_llama_test_abort_after_polls(kggml_llama_context * context, int32_t n);

/** Number of abort-callback polls llama.cpp made on `context` since it was created (proves the plumbing). */
KGGML_LLAMA_API kggml_status kggml_llama_test_abort_poll_count(const kggml_llama_context * context,
                                                               int64_t * out_polls);

/** Number of kggml_llama models / contexts / samplers / chat templates currently alive (the add-on counts its own). */
KGGML_LLAMA_API int64_t kggml_llama_test_live_objects(void);

/**
 * Resolves the llama.cpp device list kggml_llama_model_load() would pass for `params`: `out_n_devices` = number
 * of GPU devices handed to llama.cpp (0 for CPU, which means "no offload at all"), `out_n_gpu_layers` the
 * llama_model_params.n_gpu_layers value.
 */
KGGML_LLAMA_API kggml_status kggml_llama_test_resolve_devices(const kggml_llama_model_params * params,
                                                              int32_t * out_n_devices, int32_t * out_n_gpu_layers);

/**
 * Load-time warm-up (#223) of kggml_llama_context_create(): 0 (default) warms up contexts of GPU models only, 1 warms
 * up every context (CPU included), 2 also makes the warm-up fail so the create returns BACKEND_UNAVAILABLE.
 */
KGGML_LLAMA_API void kggml_llama_test_warmup_mode(int32_t mode);

/**
 * 1 makes every model take the compute lock that only OpenCL models need (#415), so its users run one at a time on the
 * CPU too; 2 also makes every cache edit take it, as for DeepSeek-V4 (memory_lock()); 0 (default) restores the normal rule. Change it only while no kggml_llama_* call runs.
 */
KGGML_LLAMA_API void kggml_llama_test_force_compute_lock(int32_t force);

/**
 * Marks `context` as unable to shift (#290): kggml_llama_context_can_shift() then reports 0 and
 * kggml_llama_memory_seq_shift() returns INVALID_ARGUMENT, as for an M-RoPE, recurrent or hybrid model.
 */
KGGML_LLAMA_API kggml_status kggml_llama_test_force_no_shift(kggml_llama_context * context);

/**
 * The llama_sampler_name()s of `sampler`'s chain (#298), in order, joined by ',' (the separate grammar sampler is not
 * part of it), NUL-terminated into `buf`. `*out_len` = the length without the NUL; BUFFER_TOO_SMALL when `cap` is
 * smaller than `*out_len + 1`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_test_sampler_chain(kggml_llama_sampler * sampler, char * buf, size_t cap,
                                                            size_t * out_len);

/**
 * The log-probability record kggml_llama_sampler_sample() keeps for `logits` (#298, #387): the top `n` tokens and their
 * log-probabilities into `out_tokens` / `out_logprobs`, and token 0's log-probability into `*out_token0_logprob`.
 */
KGGML_LLAMA_API kggml_status kggml_llama_test_top_logprobs(const float * logits, int32_t n_vocab, int32_t n,
                                                           kggml_llama_token * out_tokens, float * out_logprobs,
                                                           float * out_token0_logprob);

/* Draft properties kggml_llama_test_speculative_perturb() changes in kggml_llama_speculative_create()'s checks (#299). */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_NONE       0
#define KGGML_LLAMA_TEST_SPEC_PERTURB_VOCAB_TYPE 1 /* the draft's vocabulary type differs                  */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_ADD_BOS    2 /* the draft's add_bos differs                          */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_BOS        3 /* the draft's BOS id differs                           */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_ADD_EOS    4 /* the draft's add_eos differs                          */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_SIZE       5 /* the draft's vocabulary is 129 tokens larger          */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_TEXT       6 /* the text of the draft's token 5 differs              */
#define KGGML_LLAMA_TEST_SPEC_PERTURB_RECURRENT  7 /* the draft model counts as recurrent                  */

/** Makes kggml_llama_speculative_create() see the draft with one property changed (KGGML_LLAMA_TEST_SPEC_PERTURB_*). */
KGGML_LLAMA_API void kggml_llama_test_speculative_perturb(int32_t what);

/** Makes the next `n` draft decodes of `spec` fail with NATIVE_FAILURE (a draft failure: the step falls back). */
KGGML_LLAMA_API kggml_status kggml_llama_test_speculative_fail_draft(kggml_llama_speculative * spec, int32_t n);

/** Whether `spec` drafts (0 after a draft failure until the next sync) and the length of its draft history. */
KGGML_LLAMA_API kggml_status kggml_llama_test_speculative_drafting(const kggml_llama_speculative * spec,
                                                                   int32_t * out_drafting, int32_t * out_draft_history);

/**
 * Makes descriptor loads (#418) behave as if the system refused to open the descriptor's file again, so a mapping uses
 * the file offset shared with the caller's descriptor.
 */
KGGML_LLAMA_API void kggml_llama_test_fd_no_reopen(int32_t no_reopen);

/** 1 when the last kggml_llama_model_load_from_fd() / _from_buffer() on this thread memory-mapped the model. */
KGGML_LLAMA_API int32_t kggml_llama_test_last_load_mapped(void);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_TESTING_H */
