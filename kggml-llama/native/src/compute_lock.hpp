// compute_lock.hpp - INTERNAL serialization of the backends that cannot compute for several contexts at once (#415).
#pragma once

#include "internal.hpp"
#include "turn_lock.hpp"

namespace kggml::llama {

/// Held around every use of a model's backend: weights, KV cache data and llama_process(). Contexts of one model (and of
/// different ones) run concurrently on the CPU, Metal and Vulkan, whose per-context backends share only locked device
/// state. ggml's OpenCL backend instead gives every context of a device the same backend object, with one set of
/// cl_kernel arguments and scratch buffers. Kggml's patch of that backend already runs one graph or transfer at a time,
/// whatever library asks (kggml/backend_transfer.hpp, #317, #564). This lock adds what a mutex inside the backend cannot
/// give: llama's contexts take turns in order, and one that is aborted stops waiting. It is one for the process, and a
/// no-op for models on any other backend. Not recursive. Always taken before the backend's mutex, never while holding
/// it.
class ComputeLock {
public:
    /// Waits as long as it takes. `always` takes the lock whatever the model's backend, for work on another one.
    explicit ComputeLock(const kggml_llama_model * model, bool always = false) noexcept;
    /// Gives up, unlocked, once an abort is requested on `context`: see aborted().
    explicit ComputeLock(const kggml_llama_context * context, bool always = false) noexcept;
    ~ComputeLock() = default;

    ComputeLock(const ComputeLock &) = delete;
    ComputeLock & operator=(const ComputeLock &) = delete;
    ComputeLock(ComputeLock &&) = delete;
    ComputeLock & operator=(ComputeLock &&) = delete;

    /// True when the wait ended because of an abort: the caller must not use the backend.
    [[nodiscard]] bool aborted() const noexcept { return aborted_; }

    /// Leaves the lock held past this object, for end_turn(); false when none is held.
    [[nodiscard]] bool detach() noexcept { return guard_.detach(); }

    /// Ends the turn a detach()ed lock holds.
    static void end_turn();

private:
    TurnGuard guard_;
    bool aborted_ = false;
};

/// Whether llama.cpp writes to the backend when it removes cells from `model`'s cache, even without being asked to clear
/// the data: the compressed cache of DeepSeek-V4 (llama_kv_cache_dsv4) does. Set once, when the model is loaded.
bool edits_use_backend(const llama_model * model);

/// Held around llama_memory_seq_rm / _seq_cp / _clear(data = false): the ComputeLock where edits_use_backend, which then
/// waits its turn even after an abort, since the cache must not keep the cells. A no-op for every other model.
[[nodiscard]] ComputeLock memory_lock(const kggml_llama_context * context) noexcept;

/// llama_memory_clear() under the ComputeLock of the context's model. The data buffers are zeroed too, unless an abort is
/// requested where the lock is needed: a cancelled engine then empties its cache without waiting for a turn. The cells
/// alone decide what is read, so that is enough; a model with edits_use_backend always waits.
void clear_memory_data(const kggml_llama_context * context);

} // namespace kggml::llama
