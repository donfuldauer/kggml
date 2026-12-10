// weight_alloc.cpp - see weight_alloc.hpp.
#include "weight_alloc.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <atomic>

namespace kggml::whisper::weight_alloc {

namespace {
thread_local bool t_failed = false;
/// Weight-buffer allocations still to fail (test hook); 0 in production.
std::atomic<int32_t> g_fail_next{0};
/// KV-cache allocations still to fail (test hook); 0 in production.
std::atomic<int32_t> g_fail_next_kv{0};
/// Called on every forced KV failure (test hook); NULL in production.
void (*g_on_forced_kv_failure)(void *) = nullptr;
void * g_on_forced_kv_failure_data = nullptr;

/// Consumes one forced failure of `counter`, if any is armed.
bool take_forced_failure(std::atomic<int32_t> & counter) noexcept {
    int32_t remaining = counter.load(std::memory_order_relaxed);
    while (remaining > 0) {
        if (counter.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed)) return true;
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

void fail_next_kv(int32_t n) noexcept {
    g_fail_next_kv.store(n > 0 ? n : 0, std::memory_order_relaxed);
}

void on_forced_kv_failure(void (*callback)(void *), void * user_data) noexcept {
    g_on_forced_kv_failure = callback;
    g_on_forced_kv_failure_data = user_data;
}

} // namespace kggml::whisper::weight_alloc

extern "C" ggml_backend_buffer_t kggml_whisper_alloc_weight_buffer(struct ggml_context * ctx,
                                                                   ggml_backend_buffer_type_t buft) {
    namespace wa = kggml::whisper::weight_alloc;
    // An empty context legitimately yields NULL (nothing to allocate); only a non-empty one is a failure.
    if (ggml_get_first_tensor(ctx) == nullptr) return ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t buffer =
        wa::take_forced_failure(wa::g_fail_next) ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buffer == nullptr) wa::t_failed = true;
    return buffer;
}

extern "C" ggml_backend_buffer_t kggml_whisper_alloc_kv_buffer(struct ggml_context * ctx, ggml_backend_t backend) {
    namespace wa = kggml::whisper::weight_alloc;
    if (wa::take_forced_failure(wa::g_fail_next_kv)) {
        if (wa::g_on_forced_kv_failure != nullptr) wa::g_on_forced_kv_failure(wa::g_on_forced_kv_failure_data);
        return nullptr;
    }
    return ggml_backend_alloc_ctx_tensors(ctx, backend);
}
