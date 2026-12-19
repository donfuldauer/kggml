/*
 * kggml_transcribe_testing.h - INTERNAL fault-injection and introspection hooks for the kggml_transcribe test suite.
 *
 * Only compiled in when KGGML_TRANSCRIBE_TEST_HOOKS is ON (implied by KGGML_TRANSCRIBE_BUILD_TESTS). Release and
 * packaging builds never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_TRANSCRIBE_TESTING_H
#define KGGML_TRANSCRIBE_TESTING_H

#include "kggml_transcribe.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum kggml_transcribe_test_fault {
    KGGML_TRANSCRIBE_TEST_FAULT_NONE = 0,
    KGGML_TRANSCRIBE_TEST_FAULT_BAD_ALLOC = 1,     /* std::bad_alloc     -> OUT_OF_MEMORY  */
    KGGML_TRANSCRIBE_TEST_FAULT_RUNTIME_ERROR = 2, /* std::runtime_error -> NATIVE_FAILURE */
    KGGML_TRANSCRIBE_TEST_FAULT_LOGIC_ERROR = 3,   /* std::out_of_range  -> NATIVE_FAILURE */
    KGGML_TRANSCRIBE_TEST_FAULT_NON_STD = 4        /* throw 42           -> UNKNOWN        */
} kggml_transcribe_test_fault;

/** Arms a one-shot fault: the next guarded kggml_transcribe_* call on this thread throws it inside its guard. */
KGGML_TRANSCRIBE_API void kggml_transcribe_test_inject_fault(int32_t fault);

/** Live kggml_transcribe_context objects in this process. */
KGGML_TRANSCRIBE_API int64_t kggml_transcribe_test_live_contexts(void);

/** The kggml_status a transcribe.cpp status maps to (see kggml_transcribe.h). */
KGGML_TRANSCRIBE_API kggml_status kggml_transcribe_test_map_status(int32_t transcribe_status);

/**
 * Makes the abort callback transcribe.cpp polls request an abort by itself (as kggml_transcribe_request_abort() would)
 * at its `polls`-th next poll (0 = the next one); -1 disarms. Also resets the poll counter.
 */
KGGML_TRANSCRIBE_API void kggml_transcribe_test_abort_after_polls(kggml_transcribe_context * context, int64_t polls);

/** How often transcribe.cpp polled the context's abort callback since the last kggml_transcribe_test_abort_after_polls(). */
KGGML_TRANSCRIBE_API int64_t kggml_transcribe_test_abort_polls(const kggml_transcribe_context * context);

/** Sends `text` through the transcribe.cpp log sink this library installs, at transcribe_log_level `level`. */
KGGML_TRANSCRIBE_API void kggml_transcribe_test_emit_log(int32_t level, const char * text);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_TRANSCRIBE_TESTING_H */
