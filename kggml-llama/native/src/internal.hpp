// internal.hpp - INTERNAL object layouts shared by the kggml_llama translation units.
#pragma once

#include "kggml_llama.h"

#include "llama.h"

#include <atomic>
#include <cstdint>
#include <string>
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
    bool edits_use_backend = false;      // removing cells writes KV cache data (memory_lock(), compute_lock.hpp)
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
    int32_t outputs_first = 0;  // batch index of output 0 of the last decode (kggml_llama_sampler_sample idx >= 0)
    int32_t outputs_count = 0;  // outputs of the last decode addressable with idx >= 0 (0: only idx = -1)
    /// Batch index of the last token of each sequence of the last kggml_llama_embed_batch() (#417); empty after any
    /// other decode.
    std::vector<int32_t> seq_outputs;
    /// Batch index of each output of the last kggml_llama_decode_batch() (#421), whose outputs need not be adjacent;
    /// empty after decode_tokens(), whose outputs start at outputs_first.
    std::vector<int32_t> batch_outputs;

    std::atomic<bool> abort{false};
    /// The abort flag of another context this one also stops on: a speculative draft context follows its target's
    /// (#299, kggml_llama_speculative_create()), so one kggml_llama_request_abort() on the target stops both.
    std::atomic<const std::atomic<bool> *> linked_abort{nullptr};
    /// The speculative object whose history a draft context's sequence 0 holds (objects may share a draft context);
    /// nullptr when none does. Only compared, never dereferenced.
    const kggml_llama_speculative * drafted_by = nullptr;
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

/// True when an abort was requested on `context` or on the context it follows (linked_abort).
inline bool abort_requested(const kggml_llama_context * context) noexcept {
    if (context->abort.load(std::memory_order_acquire)) return true;
    const std::atomic<bool> * linked = context->linked_abort.load(std::memory_order_acquire);
    return linked != nullptr && linked->load(std::memory_order_acquire);
}

/// Which outputs decode_tokens() computes.
enum class DecodeOutputs : int32_t {
    NONE = 0,
    LAST = 1, // the last token's (kggml_llama_decode logits_last = 1)
    ALL = 2,  // every token's: needs n_tokens <= n_batch and <= n_outputs_max (one llama_decode() call)
};

/// Decodes `tokens` at positions pos0.. of `seq_id` in llama_n_batch() slices (arguments validated by the caller) and
/// records the outputs: logits_valid, outputs_first / outputs_count. Defined in kggml_llama.cpp.
kggml_status decode_tokens(kggml_llama_context * context, const kggml_llama_token * tokens, int32_t n_tokens,
                           int32_t pos0, int32_t seq_id, DecodeOutputs outputs);

/// Samples from output `idx` of the last decode of `context` (-1 = last) and accepts the token into the sampler, as
/// kggml_llama_sampler_sample() does, but appends its log-probability record to the sampler's records instead of
/// replacing them (a speculative step samples several times, #299). Defined in kggml_llama.cpp.
kggml_status sample_into(kggml_llama_sampler * sampler, kggml_llama_context * context, int32_t idx,
                         kggml_llama_token * out_token);

/// Drops the sampler's log-probability records (the start of a sampling call). Defined in kggml_llama.cpp.
void clear_sample_records(kggml_llama_sampler * sampler) noexcept;

/// INVALID_ARGUMENT unless `sampler` is a live sampler. Defined in kggml_llama.cpp.
kggml_status check_live_sampler(const kggml_llama_sampler * sampler) noexcept;

/// The ggml_abort_callback registered with llama_set_abort_callback(). Polled from inside ggml graph compute,
/// possibly on ggml worker threads, so it only touches atomics.
bool abort_callback(void * user_data);

/// INVALID_ARGUMENT unless `model` is a loaded model. Defined in kggml_llama.cpp.
kggml_status check_model(const kggml_llama_model * model) noexcept;

/// True if the model has a classification head that RANK pooling can score with (#416). Defined in rerank.cpp.
bool is_reranker(const kggml_llama_model * model) noexcept;

/// Positions `model` has embeddings for, 0 when it has no such limit (#559). Models with learned absolute positions
/// (BERT, GPT-2, StarCoder, some MPT) read one row of a table per position, and ggml aborts the process past its end.
int32_t position_limit(const kggml_llama_model * model) noexcept;

/// Positions one sequence of `context` can use: n_ctx, or less with a position_limit().
int32_t usable_positions(const kggml_llama_context * context);

/// INVALID_ARGUMENT unless `model` has embeddings for the `count` positions from `first`; `what` names the tokens.
kggml_status check_positions(const kggml_llama_model * model, int64_t first, int64_t count,
                             const std::string & what = "the tokens");

/// INVALID_ARGUMENT unless `context` is a live context.
kggml_status check_context(const kggml_llama_context * context) noexcept;

/// INVALID_ARGUMENT unless 0 <= seq_id < n_seq_max.
kggml_status check_seq(const kggml_llama_context * context, int32_t seq_id);

} // namespace kggml::llama
