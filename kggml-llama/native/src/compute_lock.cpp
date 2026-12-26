// compute_lock.cpp - see compute_lock.hpp, and the add-ons' access to it (kggml_llama_addon.h).
#include "compute_lock.hpp"

#include "kggml_llama_addon.h"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"
#endif

#include <array>
#include <atomic>
#include <string_view>
#include <system_error>

/// The lock is one for the process, so all its holders get the same handle and acquiring it allocates nothing: it cannot
/// fail where a caller could only go on without it (a destructor).
struct kggml_llama_addon_compute_lock {};

namespace kggml::llama {
namespace {

kggml_llama_addon_compute_lock g_held; // the handle of the held lock

TurnLock & compute_turns() noexcept {
    static TurnLock turns;
    return turns;
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
std::atomic<int32_t> g_force_lock{0}; // kggml_llama_test_force_compute_lock()
#endif

bool edits_need_lock(const kggml_llama_context * context) noexcept {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    if (g_force_lock.load(std::memory_order_relaxed) == 2) return true;
#endif
    return context->owner->edits_use_backend;
}

bool needs_lock(const kggml_llama_model * model) noexcept {
    if (model == nullptr) return false;
#if defined(KGGML_LLAMA_TEST_HOOKS)
    if (g_force_lock.load(std::memory_order_relaxed) != 0) return true;
#endif
    return model->backend == KGGML_BACKEND_OPENCL;
}

} // namespace

ComputeLock::ComputeLock(const kggml_llama_model * model, bool always) noexcept {
    if (!always && !needs_lock(model)) return;
    try {
        if (compute_turns().lock([] { return false; })) guard_.adopt(compute_turns());
    } catch (const std::system_error &) { // NOLINT(bugprone-empty-catch): only for a mutex misuse this class excludes
    }
}

ComputeLock::ComputeLock(const kggml_llama_context * context, bool always) noexcept {
    if (!always && !needs_lock(context->owner)) return;
    try {
        if (compute_turns().lock([context] { return abort_requested(context); })) {
            guard_.adopt(compute_turns());
        } else {
            aborted_ = true;
        }
    } catch (const std::system_error &) { // NOLINT(bugprone-empty-catch): only for a mutex misuse this class excludes
    }
}

void ComputeLock::end_turn() {
    compute_turns().unlock();
}

bool edits_use_backend(const llama_model * model) {
    std::array<char, 64> arch{};
    if (llama_model_meta_val_str(model, "general.architecture", arch.data(), arch.size()) < 0) return false;
    const std::string_view name(arch.data());
    return name == "deepseek4" || name == "deepseek41";
}

ComputeLock memory_lock(const kggml_llama_context * context) noexcept {
    return ComputeLock(edits_need_lock(context) ? context->owner : nullptr);
}

void clear_memory_data(const kggml_llama_context * context) {
    if (edits_need_lock(context)) {
        const ComputeLock lock = memory_lock(context);
        llama_memory_clear(llama_get_memory(context->ctx), true);
        return;
    }
    const ComputeLock lock(context);
    llama_memory_clear(llama_get_memory(context->ctx), !lock.aborted());
}

} // namespace kggml::llama

extern "C" {

KGGML_LLAMA_API kggml_status kggml_llama_addon_compute_lock_acquire(const kggml_llama_model * model,
                                                                    const kggml_llama_context * context, int32_t always,
                                                                    kggml_llama_addon_compute_lock ** out_lock) {
    *out_lock = nullptr;
    if (context != nullptr) {
        kggml::llama::ComputeLock lock(context, always != 0);
        if (lock.aborted()) return KGGML_STATUS_CANCELLED;
        if (lock.detach()) *out_lock = &kggml::llama::g_held;
    } else {
        kggml::llama::ComputeLock lock(model, always != 0);
        if (lock.detach()) *out_lock = &kggml::llama::g_held;
    }
    return KGGML_STATUS_OK;
}

KGGML_LLAMA_API void kggml_llama_addon_compute_lock_release(kggml_llama_addon_compute_lock * lock) {
    if (lock != nullptr) kggml::llama::ComputeLock::end_turn();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
KGGML_LLAMA_API void kggml_llama_test_force_compute_lock(int32_t force) {
    kggml::llama::g_force_lock.store(force, std::memory_order_relaxed);
}
#endif

} // extern "C"
