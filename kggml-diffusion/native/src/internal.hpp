// internal.hpp - INTERNAL object layouts shared by the kggml_diffusion translation units.
#pragma once

#include "kggml_diffusion.h"

#include "stable-diffusion.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace kggml::diffusion {

#if defined(KGGML_DIFFUSION_TEST_HOOKS)
/// Live kggml_diffusion_context objects (leak / deterministic-free checks).
extern std::atomic<int64_t> g_live_objects;
#endif

/// Counts one live object for the lifetime of the owner (test builds only).
struct LiveCounter {
    LiveCounter() noexcept {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
        g_live_objects.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    ~LiveCounter() {
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
        g_live_objects.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
    LiveCounter(const LiveCounter &) = delete;
    LiveCounter & operator=(const LiveCounter &) = delete;
    LiveCounter(LiveCounter &&) = delete;
    LiveCounter & operator=(LiveCounter &&) = delete;
};

} // namespace kggml::diffusion

struct kggml_diffusion_context {
    kggml::diffusion::LiveCounter live;
    sd_ctx_t * sd = nullptr; // NULL only for test stubs
    bool holds_runtime_ref = false;
    int32_t backend = KGGML_BACKEND_CPU; // effective backend
    bool uses_gpu = false;
    int32_t n_threads = 1;
    std::string backend_spec; // stable-diffusion.cpp backend assignment, e.g. "CPU" / "Vulkan0"

    /// Created with vae_decode_only (no VAE encoder): init images are rejected (#291). Stubs: see
    /// kggml_diffusion_test_set_vae_encoder().
    bool vae_decode_only = true;

    /// Created with a taesd_path: KGGML_DIFFUSION_PREVIEW_TAE previews are accepted (#410).
    bool has_taesd = false;

    /// Created with a control_net_path: control images are accepted (#419).
    bool has_control_net = false;

    /// Spatial multiple of a test stub (no model, #304): the multiple-of-8 lower bound every model shares.
    int32_t stub_spatial_multiple = 8;

    std::atomic<bool> abort{false}; // latched by kggml_diffusion_request_abort() (any thread)

    /// Non-empty once a generation detected that the GPU backend computed on unallocated (nil) buffers (#239): the
    /// backend state is no longer trustworthy, so every later generation on this context fails with this reason
    /// instead of running. Also set when a buffer allocation (#276) or a LoRA merge failed part-way. Only touched by
    /// generations, which callers serialize per context.
    std::string failed_reason;
    /// Identities (path, size, modification time) of the LoRA files already checked against this context's model
    /// (#411): each file is loaded for the check once, not on every generation. A file checked only at weight 0 has an
    /// entry of its own, which does not count for other weights. Only touched by generations.
    std::unordered_set<std::string> checked_loras;
    /// The identity each LoRA path had when a generation last used it (#411): a file merged into the weights (MERGE
    /// mode) must still be the same file when a later generation takes it out again.
    std::unordered_map<std::string, std::string> lora_keys;
    /// Model evaluations the step cache replaced in the last successful generation (#423). Only touched by generations.
    int32_t cached_steps = 0;
    /// Metal context: a generation that could not watch ggml's log for nil buffers for its whole run fails (#239).
    bool watch_gpu_log = false;

    kggml_diffusion_context() = default;
    kggml_diffusion_context(const kggml_diffusion_context &) = delete;
    kggml_diffusion_context & operator=(const kggml_diffusion_context &) = delete;
    kggml_diffusion_context(kggml_diffusion_context &&) = delete;
    kggml_diffusion_context & operator=(kggml_diffusion_context &&) = delete;
    ~kggml_diffusion_context();
};
