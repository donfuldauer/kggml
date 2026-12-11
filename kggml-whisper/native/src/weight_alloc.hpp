// weight_alloc.hpp - INTERNAL: whisper.cpp weight-buffer allocation that fails the load instead of aborting (#274).
//
// The patched whisper.cpp (cmake/kggml-whisper-patch.cmake) allocates every weight buffer through
// kggml_whisper_alloc_weight_buffer() and fails whisper_model_load() when it returns NULL for a non-empty context.
// kggml_whisper_init_from_file() opens a Scope around whisper_init_from_file_with_params_no_state() and asks it
// whether a weight buffer could not be allocated, to report OUT_OF_MEMORY / BACKEND_UNAVAILABLE instead of
// MODEL_LOAD_FAILED.
#pragma once

#include "ggml-backend.h"

#include <cstdint>

extern "C" {
/// ggml_backend_alloc_ctx_tensors_from_buft() that records a failed allocation for the calling thread's Scope.
ggml_backend_buffer_t kggml_whisper_alloc_weight_buffer(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);

/// ggml_backend_alloc_ctx_tensors() of whisper_kv_cache_init() (every KV cache, #300); tests can make it fail.
ggml_backend_buffer_t kggml_whisper_alloc_kv_buffer(struct ggml_context * ctx, ggml_backend_t backend);
}

namespace kggml::whisper::weight_alloc {

/// RAII: records the weight-buffer allocations that fail on this thread inside the scope.
class Scope {
public:
    Scope() noexcept;
    ~Scope();
    Scope(const Scope &) = delete;
    Scope & operator=(const Scope &) = delete;
    Scope(Scope &&) = delete;
    Scope & operator=(Scope &&) = delete;

    /// True if a weight buffer could not be allocated inside this scope.
    [[nodiscard]] bool failed() const noexcept;
};

/// Test hook (kggml_whisper_test_fail_weight_allocs): makes the next `n` weight-buffer allocations fail.
void fail_next(int32_t n) noexcept;

/// Test hook (kggml_whisper_test_fail_kv_allocs): makes the next `n` KV-cache allocations fail (#300).
void fail_next_kv(int32_t n) noexcept;

/// Test hook (kggml_whisper_test_on_forced_kv_failure): `callback(user_data)` runs on every forced KV failure; NULL
/// removes it. Not synchronized with running allocations: set it only while no transcription runs.
void on_forced_kv_failure(void (*callback)(void *), void * user_data) noexcept;

} // namespace kggml::whisper::weight_alloc
