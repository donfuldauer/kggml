// compute_lock.cpp - see compute_lock.hpp, and the add-ons' access to it (kggml_llama_addon.h).
#include "compute_lock.hpp"

#include "kggml_llama_addon.h"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"
#endif

#include <atomic>
#include <memory>
#include <new>
#include <system_error>

struct kggml_llama_addon_compute_lock {
    kggml::llama::ComputeLock lock;
    explicit kggml_llama_addon_compute_lock(const kggml_llama_context * context) noexcept : lock(context) {}
    explicit kggml_llama_addon_compute_lock(const kggml_llama_model * model) noexcept : lock(model) {}
};

namespace kggml::llama {
namespace {

TurnLock & compute_turns() noexcept {
    static TurnLock turns;
    return turns;
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
std::atomic<bool> g_force_lock{false}; // kggml_llama_test_force_compute_lock()
#endif

bool needs_lock(const kggml_llama_model * model) noexcept {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    if (g_force_lock.load(std::memory_order_relaxed)) return true;
#endif
    return model != nullptr && model->backend == KGGML_BACKEND_OPENCL;
}

} // namespace

ComputeLock::ComputeLock(const kggml_llama_model * model) noexcept {
    if (!needs_lock(model)) return;
    try {
        if (compute_turns().lock([] { return false; })) guard_.adopt(compute_turns());
    } catch (const std::system_error &) { // NOLINT(bugprone-empty-catch): only for a mutex misuse this class excludes
    }
}

ComputeLock::ComputeLock(const kggml_llama_context * context) noexcept {
    if (!needs_lock(context->owner)) return;
    try {
        if (compute_turns().lock([context] { return abort_requested(context); })) {
            guard_.adopt(compute_turns());
        } else {
            aborted_ = true;
        }
    } catch (const std::system_error &) { // NOLINT(bugprone-empty-catch): only for a mutex misuse this class excludes
    }
}

void clear_memory_data(const kggml_llama_context * context) {
    const ComputeLock lock(context->owner);
    llama_memory_clear(llama_get_memory(context->ctx), true);
}

} // namespace kggml::llama

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_addon_compute_lock_acquire(const kggml_llama_model * model,
                                                                    const kggml_llama_context * context,
                                                                    kggml_llama_addon_compute_lock ** out_lock) {
    *out_lock = nullptr;
    if (!kggml::llama::needs_lock(context != nullptr ? context->owner : model)) return KGGML_STATUS_OK;
    try {
        auto lock = context != nullptr ? std::make_unique<kggml_llama_addon_compute_lock>(context)
                                       : std::make_unique<kggml_llama_addon_compute_lock>(model);
        if (lock->lock.aborted()) return KGGML_STATUS_CANCELLED;
        *out_lock = lock.release();
        return KGGML_STATUS_OK;
    } catch (const std::bad_alloc &) {
        return KGGML_STATUS_OUT_OF_MEMORY;
    }
}

KGGML_LLAMA_API void kggml_llama_addon_compute_lock_release(kggml_llama_addon_compute_lock * lock) {
    delete lock;
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
KGGML_LLAMA_API void kggml_llama_test_force_compute_lock(int32_t force) {
    kggml::llama::g_force_lock.store(force != 0, std::memory_order_relaxed);
}
#endif

} // extern "C"
