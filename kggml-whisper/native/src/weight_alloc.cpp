// weight_alloc.cpp - see weight_alloc.hpp.
#include "weight_alloc.hpp"

#include "ggml-alloc.h"
#include "ggml.h"

#include <atomic>

namespace kggml::whisper::weight_alloc {

namespace {
thread_local bool t_failed = false;
/// Weight-buffer allocations still to fail (test hook); 0 in production.
std::atomic<int32_t> g_fail_next{0};

/// Consumes one forced failure, if any is armed.
bool take_forced_failure() noexcept {
    int32_t remaining = g_fail_next.load(std::memory_order_relaxed);
    while (remaining > 0) {
        if (g_fail_next.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed)) return true;
    }
    return false;
}
} // namespace

Scope::Scope() noexcept {
    t_failed = false;
}

Scope::~Scope() {
    t_failed = false;
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): read through the scope that owns the thread state
bool Scope::failed() const noexcept {
    return t_failed;
}

void fail_next(int32_t n) noexcept {
    g_fail_next.store(n > 0 ? n : 0, std::memory_order_relaxed);
}

} // namespace kggml::whisper::weight_alloc

extern "C" ggml_backend_buffer_t kggml_whisper_alloc_weight_buffer(struct ggml_context * ctx,
                                                                   ggml_backend_buffer_type_t buft) {
    namespace wa = kggml::whisper::weight_alloc;
    // An empty context legitimately yields NULL (nothing to allocate); only a non-empty one is a failure.
    if (ggml_get_first_tensor(ctx) == nullptr) return ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t buffer =
        wa::take_forced_failure() ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buffer == nullptr) wa::t_failed = true;
    return buffer;
}
