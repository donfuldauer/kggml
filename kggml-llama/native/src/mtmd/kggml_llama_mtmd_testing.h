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

#ifdef __cplusplus
}
#endif

#endif /* KGGML_LLAMA_MTMD_TESTING_H */
