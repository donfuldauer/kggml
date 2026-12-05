// tensor_alloc.cpp - see tensor_alloc.hpp.
#include "tensor_alloc.hpp"

#include "ggml.h"

#include <atomic>

namespace kggml::diffusion::tensor_alloc {

namespace {

/// Allocations still to fail (test hook); 0 in production.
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

std::string describe(bool gpu, const std::string & buffer_type) {
    return "kggml: failed to allocate a " + buffer_type + " tensor buffer (" +
           (gpu ? "the GPU refused it" : "out of memory") + ")";
}

} // namespace

AllocationError::AllocationError(bool gpu, const std::string & buffer_type)
    : std::runtime_error(describe(gpu, buffer_type)), gpu_(gpu) {}

ggml_backend_buffer_t alloc_ctx_tensors(ggml_context * ctx, ggml_backend_t backend) {
    if (ctx == nullptr || !has_tensors_to_allocate(ctx)) return ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_t buffer = take_forced_failure() ? nullptr : ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer != nullptr) return buffer;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    const bool gpu = device != nullptr && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
    const char * name = buft != nullptr ? ggml_backend_buft_name(buft) : nullptr;
    throw AllocationError(gpu, name != nullptr ? name : "?");
}

void fail_next(int32_t n) noexcept {
    g_fail_next.store(n > 0 ? n : 0, std::memory_order_relaxed);
}

} // namespace kggml::diffusion::tensor_alloc
