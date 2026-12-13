// internal.hpp - INTERNAL object layouts shared by the kggml_llama translation units.
#pragma once

#include "kggml_llama.h"

#include "llama.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace kggml::llama {

#if defined(KGGML_LLAMA_TEST_HOOKS)
/// Live kggml_llama_{model,context,sampler,chat_template,lora} objects (leak / deterministic-free checks).
extern std::atomic<int64_t> g_live_objects;
#endif

/// Counts one live object for the lifetime of the owner (test builds only).
struct LiveCounter {
    LiveCounter() noexcept {
#if defined(KGGML_LLAMA_TEST_HOOKS)
        g_live_objects.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    ~LiveCounter() {
#if defined(KGGML_LLAMA_TEST_HOOKS)
        g_live_objects.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
    LiveCounter(const LiveCounter &) = delete;
    LiveCounter & operator=(const LiveCounter &) = delete;
    LiveCounter(LiveCounter &&) = delete;
    LiveCounter & operator=(LiveCounter &&) = delete;
};

int32_t resolve_threads(int32_t requested) noexcept;

} // namespace kggml::llama

struct kggml_llama_model {
    kggml::llama::LiveCounter live;
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    bool holds_runtime_ref = false;
    int32_t backend = KGGML_BACKEND_CPU; // effective backend
    bool uses_gpu = false;

    kggml_llama_model() = default;
    kggml_llama_model(const kggml_llama_model &) = delete;
    kggml_llama_model & operator=(const kggml_llama_model &) = delete;
    kggml_llama_model(kggml_llama_model &&) = delete;
    kggml_llama_model & operator=(kggml_llama_model &&) = delete;
    ~kggml_llama_model();
};

struct kggml_llama_lora {
    kggml::llama::LiveCounter live;
    const kggml_llama_model * owner = nullptr;
    llama_adapter_lora * adapter = nullptr;
    kggml_llama_lora_info info{};

    kggml_llama_lora() = default;
    kggml_llama_lora(const kggml_llama_lora &) = delete;
    kggml_llama_lora & operator=(const kggml_llama_lora &) = delete;
    kggml_llama_lora(kggml_llama_lora &&) = delete;
    kggml_llama_lora & operator=(kggml_llama_lora &&) = delete;
    ~kggml_llama_lora();
};

struct kggml_llama_context {
    kggml::llama::LiveCounter live;
    kggml_llama_model * owner = nullptr;
    llama_context * ctx = nullptr;
    uint32_t n_seq_max = 1;
    uint32_t n_outputs_max = 1; // effective output rows per llama_decode() call (>= 1; n_batch by default)
    bool logits_valid = false;  // the last decode computed outputs for its final token
    bool embeddings = false;    // created with embeddings = 1 (no logits for kggml_llama_score)
    bool can_shift = false;     // kggml_llama_memory_seq_shift() is supported (kggml_llama_context_can_shift)
    bool shift_pending = false; // a shift's K rotation waits for the next successful decode (state save refuses)

    std::atomic<bool> abort{false};
    std::atomic<int64_t> abort_polls{0};
#if defined(KGGML_LLAMA_TEST_HOOKS)
    std::atomic<int64_t> abort_after_polls{-1};
#endif

    // Reused by kggml_llama_decode (capacity llama_n_batch); NULL until the context is initialised.
    llama_batch_ext * batch = nullptr;

    kggml_llama_context() = default;
    kggml_llama_context(const kggml_llama_context &) = delete;
    kggml_llama_context & operator=(const kggml_llama_context &) = delete;
    kggml_llama_context(kggml_llama_context &&) = delete;
    kggml_llama_context & operator=(kggml_llama_context &&) = delete;
    ~kggml_llama_context();
};

namespace kggml::llama {

/// The ggml_abort_callback registered with llama_set_abort_callback(). Polled from inside ggml graph compute,
/// possibly on ggml worker threads, so it only touches atomics.
bool abort_callback(void * user_data);

/// INVALID_ARGUMENT unless `context` is a live context.
kggml_status check_context(const kggml_llama_context * context) noexcept;

/// INVALID_ARGUMENT unless 0 <= seq_id < n_seq_max.
kggml_status check_seq(const kggml_llama_context * context, int32_t seq_id);

} // namespace kggml::llama
