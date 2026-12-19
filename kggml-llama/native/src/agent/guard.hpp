// guard.hpp - INTERNAL FFI boundary helpers for kggml_llama_agent (the agent add-on, #407): its own last-error
// storage and exception firewall (kggml/ffi_guard.hpp), so kggml_llama_agent_last_error() reports only the add-on's
// errors, and its own live-object counter for the test suite.
#pragma once

#include "kggml_llama_agent.h"

#include <kggml/ffi_guard.hpp>

#include <atomic>
#include <cstdint>
#include <utility>

namespace kggml::llama_agent {

/// Identifies kggml_llama_agent's last-error storage and firewall hooks (see kggml/ffi_guard.hpp).
struct AgentTag {
#if defined(KGGML_LLAMA_AGENT_TEST_HOOKS)
    static constexpr bool kTestHooks = true;
    /// Throws the fault armed with kggml_llama_agent_test_inject_fault() on this thread (once), if any (errors.cpp).
    static void maybe_throw_injected_fault();
#else
    static constexpr bool kTestHooks = false;
#endif
};

using LastError = ffi::LastError<AgentTag>;

/// Records `message` and returns `status`.
inline kggml_status fail(kggml_status status, const char * message) noexcept {
    return ffi::fail<AgentTag>(status, message);
}

/// Runs `body` (returning kggml_status) behind the FFI exception firewall.
template <typename Fn>
kggml_status guarded(const char * where, Fn && body) noexcept {
    return ffi::guarded<AgentTag>(where, std::forward<Fn>(body));
}

#if defined(KGGML_LLAMA_AGENT_TEST_HOOKS)
/// Live kggml_llama_agent_templates / kggml_llama_agent_session objects (leak / deterministic-free checks).
extern std::atomic<int64_t> g_live_objects;
#endif

/// Counts one live object for the lifetime of the owner (test builds only).
struct LiveCounter {
    LiveCounter() noexcept {
#if defined(KGGML_LLAMA_AGENT_TEST_HOOKS)
        g_live_objects.fetch_add(1, std::memory_order_relaxed);
#endif
    }
    ~LiveCounter() {
#if defined(KGGML_LLAMA_AGENT_TEST_HOOKS)
        g_live_objects.fetch_sub(1, std::memory_order_relaxed);
#endif
    }
    LiveCounter(const LiveCounter &) = delete;
    LiveCounter & operator=(const LiveCounter &) = delete;
    LiveCounter(LiveCounter &&) = delete;
    LiveCounter & operator=(LiveCounter &&) = delete;
};

} // namespace kggml::llama_agent
