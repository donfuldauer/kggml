/*
 * kggml_upscaler_testing.h - INTERNAL fault-injection and introspection hooks for the kggml_upscaler test suite.
 *
 * Only compiled in when KGGML_UPSCALER_TEST_HOOKS is ON (implied by KGGML_UPSCALER_BUILD_TESTS). Release and
 * packaging builds never export these symbols. Not part of the public include/ directory.
 */
#ifndef KGGML_UPSCALER_TESTING_H
#define KGGML_UPSCALER_TESTING_H

#include "kggml_upscaler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum kggml_upscaler_test_fault {
    KGGML_UPSCALER_TEST_FAULT_NONE = 0,
    KGGML_UPSCALER_TEST_FAULT_BAD_ALLOC = 1,     /* std::bad_alloc     -> OUT_OF_MEMORY  */
    KGGML_UPSCALER_TEST_FAULT_RUNTIME_ERROR = 2, /* std::runtime_error -> NATIVE_FAILURE */
    KGGML_UPSCALER_TEST_FAULT_LOGIC_ERROR = 3,   /* std::out_of_range  -> NATIVE_FAILURE */
    KGGML_UPSCALER_TEST_FAULT_NON_STD = 4,       /* throw 42           -> UNKNOWN        */
    /* A tensor buffer a GPU (5) / the CPU (6) refused, as kggml-diffusion's src/tensor_alloc.cpp throws it (#276): an
     * upscale then fails with BACKEND_UNAVAILABLE (5) / OUT_OF_MEMORY (6) and retires the upscaler. */
    KGGML_UPSCALER_TEST_FAULT_GPU_ALLOC_FAILURE = 5,
    KGGML_UPSCALER_TEST_FAULT_CPU_ALLOC_FAILURE = 6
} kggml_upscaler_test_fault;

/** Arms a one-shot fault: the next guarded kggml_upscaler_* call on this thread throws it inside its guard. */
KGGML_UPSCALER_API void kggml_upscaler_test_inject_fault(int32_t fault);

/** Live kggml_upscaler objects (real and stub) in this process. */
KGGML_UPSCALER_API int64_t kggml_upscaler_test_live_objects(void);

/**
 * Creates an upscaler WITHOUT a model (no stable-diffusion.cpp context, no runtime reference) and the given `scale`
 * (1, 2 or 4), so the abort flag and kggml_upscaler_test_simulate_upscale() can be exercised without weights. Free
 * with kggml_upscaler_free(). kggml_upscaler_upscale() on it returns KGGML_STATUS_INVALID_ARGUMENT.
 */
KGGML_UPSCALER_API kggml_status kggml_upscaler_test_create_stub(int32_t scale, kggml_upscaler ** out_upscaler);

/**
 * Runs the exact machinery of kggml_upscaler_upscale() (argument checks, latched-abort and retirement checks, the
 * per-thread progress / abort dispatch, the AbortSignal unwind, the image hand-over and the guard) with the ESRGAN
 * graph replaced by a loop that reports tiles 0..`tiles` through upstream's own pretty_progress() -- i.e. through the
 * process-wide sd_set_progress_callback() hook exactly as process_tiles_2d() does (none for `tiles` = 0) -- and a
 * nearest-neighbour x scale copy of `input` as the result.
 *
 * `fault_at_tile` >= 0 with `fault` != NONE throws that fault from inside the progress dispatch when that tile is
 * reported (it unwinds through upstream frames like an abort would). `upscaler` may be a stub or a real upscaler.
 */
KGGML_UPSCALER_API kggml_status kggml_upscaler_test_simulate_upscale(
    kggml_upscaler * upscaler, const kggml_upscaler_image_view * input, int32_t tiles,
    kggml_upscaler_progress_callback progress_cb, kggml_upscaler_abort_callback abort_cb, void * user_data,
    int32_t fault_at_tile, int32_t fault, kggml_upscaler_image * out_image);

/** Sends `text` through stable-diffusion.cpp's logger at sd_log_level_t `level` (as upstream's LOG_* macros do). */
KGGML_UPSCALER_API void kggml_upscaler_test_emit_sd_log(int32_t level, const char * text);

/** The next `n` tensor-buffer allocations fail as if ggml returned NULL (#276); 0 disarms. Process-wide. */
KGGML_UPSCALER_API void kggml_upscaler_test_fail_tensor_allocs(int32_t n);

/**
 * gpu_budget_shortfall(): 1 (reason written to `buffer`, truncated to `capacity`) when `weight_bytes` plus the compute
 * reserve does not fit in `free_bytes`, 0 when it does or `total_bytes` is 0, -1 on an internal error.
 */
KGGML_UPSCALER_API int32_t kggml_upscaler_test_gpu_budget_shortfall(uint64_t weight_bytes, uint64_t free_bytes,
                                                                    uint64_t total_bytes, char * buffer,
                                                                    size_t capacity);

#ifdef __cplusplus
}
#endif

#endif /* KGGML_UPSCALER_TESTING_H */
