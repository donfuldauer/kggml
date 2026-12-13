// projector_alloc.cpp - see projector_alloc.hpp.
#include "projector_alloc.hpp"

#include "ggml.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace kggml::llama_mtmd::projector_alloc {

namespace {

struct Failure {
    bool failed = false;
    bool gpu = false;
    std::string buffer_type;
};

thread_local Failure t_failure;
/// Projector weight allocations still to fail (test hook); 0 in production.
std::atomic<int32_t> g_fail_next{0};

/// Consumes one forced failure, if any is armed.
bool take_forced_failure() noexcept {
    int32_t remaining = g_fail_next.load(std::memory_order_relaxed);
    while (remaining > 0) {
        if (g_fail_next.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed)) return true;
    }
    return false;
}

/// Whether ggml would allocate anything for `ctx`: a tensor without data that is not a view (ggml-backend.cpp's own
/// test). Checked before the call, since a failed multi-buffer allocation leaves dangling data pointers behind.
bool has_tensors_to_allocate(ggml_context * ctx) noexcept {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr && t->view_src == nullptr) return true;
    }
    return false;
}

bool is_gpu(ggml_backend_buffer_type_t buft) noexcept {
    ggml_backend_dev_t device = ggml_backend_buft_get_device(buft);
    return device != nullptr && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

} // namespace

ggml_backend_buffer_t alloc_weight_buffer(ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    if (!has_tensors_to_allocate(ctx)) return ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t buffer =
        take_forced_failure() ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buffer != nullptr) return buffer;
    const char * name = ggml_backend_buft_name(buft);
    t_failure.failed = true;
    t_failure.gpu = is_gpu(buft);
    t_failure.buffer_type = name != nullptr ? name : "";
    throw std::runtime_error("failed to allocate the " + t_failure.buffer_type + " projector weight buffer");
}

Scope::Scope() noexcept {
    t_failure = Failure{};
}

Scope::~Scope() {
    t_failure = Failure{};
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): read through the scope that owns the thread state
bool Scope::failed() const noexcept {
    return t_failure.failed;
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): read through the scope that owns the thread state
bool Scope::failed_on_gpu() const noexcept {
    return t_failure.gpu;
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): read through the scope that owns the thread state
const char * Scope::buffer_type() const noexcept {
    return t_failure.buffer_type.c_str();
}

void fail_next(int32_t n) noexcept {
    g_fail_next.store(n > 0 ? n : 0, std::memory_order_relaxed);
}

} // namespace kggml::llama_mtmd::projector_alloc
