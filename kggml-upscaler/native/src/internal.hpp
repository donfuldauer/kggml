// internal.hpp - INTERNAL object layout of kggml_upscaler (#292).
#pragma once

#include "kggml_upscaler.h"

#include "stable-diffusion.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace kggml::upscaler {

#if defined(KGGML_UPSCALER_TEST_HOOKS)
/// Live kggml_upscaler objects (leak / deterministic-free checks).
extern std::atomic<int64_t> g_live_objects;
#endif

/// Counts one live object for the lifetime of the owner (test builds only).
struct LiveCounter {
    LiveCounter() noexcept {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
        g_live_objects.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    ~LiveCounter() {
#if defined(KGGML_UPSCALER_TEST_HOOKS)
        g_live_objects.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
    LiveCounter(const LiveCounter &) = delete;
    LiveCounter & operator=(const LiveCounter &) = delete;
    LiveCounter(LiveCounter &&) = delete;
    LiveCounter & operator=(LiveCounter &&) = delete;
};

} // namespace kggml::upscaler

struct kggml_upscaler {
    kggml::upscaler::LiveCounter live;
    upscaler_ctx_t * ctx = nullptr; // NULL only for test stubs
    bool holds_runtime_ref = false;
    int32_t backend = KGGML_BACKEND_CPU; // effective backend
    bool uses_gpu = false;
    int32_t n_threads = 1;
    int32_t tile_size = KGGML_UPSCALER_DEFAULT_TILE_SIZE;
    int32_t scale = 1; // the model's factor (get_upscale_factor())

    std::atomic<bool> abort{false}; // latched by kggml_upscaler_request_abort() (any thread)

    /// Non-empty once an upscale left the runner in an unknown state (a compute buffer the backend refused, #276):
    /// every later upscale fails with this reason instead of running. Only touched by upscales, which callers
    /// serialize per upscaler.
    std::string failed_reason;

    kggml_upscaler() = default;
    kggml_upscaler(const kggml_upscaler &) = delete;
    kggml_upscaler & operator=(const kggml_upscaler &) = delete;
    kggml_upscaler(kggml_upscaler &&) = delete;
    kggml_upscaler & operator=(kggml_upscaler &&) = delete;
    ~kggml_upscaler();
};
