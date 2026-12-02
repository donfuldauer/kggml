// guard.hpp - INTERNAL FFI boundary helpers for kggml_llama.
//
// Every extern "C" entry point returning kggml_status runs its body through kggml::llama::guarded(), which
// converts any C++ exception (from this wrapper, llama.cpp or ggml) into a kggml_status and records a
// thread-local diagnostic message. No exception may escape into JNI or Kotlin/Native. The firewall and the
// last-error storage are the shared kggml::ffi templates (kggml/ffi_guard.hpp), instantiated with this library's
// own tag so kggml_llama_last_error() reports only kggml_llama's errors.
#pragma once

#include "kggml_llama.h"

#include <kggml/ffi_guard.hpp>

#include <utility>

namespace kggml::llama {

/// Identifies kggml_llama's last-error storage and firewall hooks (see kggml/ffi_guard.hpp).
struct LlamaTag {
#if defined(KGGML_LLAMA_TEST_HOOKS)
    static constexpr bool kTestHooks = true;
    /// Throws the fault armed with kggml_llama_test_inject_fault() on this thread (once), if any (errors.cpp).
    static void maybe_throw_injected_fault();
#else
    static constexpr bool kTestHooks = false;
#endif
};

using LastError = ffi::LastError<LlamaTag>;

/// Records "<where>: <prefix><detail>" as the calling thread's last error. Every argument may be NULL.
inline void set_last_error(const char * where, const char * prefix, const char * detail) noexcept {
    LastError::set(where, prefix, detail);
}
inline void set_last_error(const char * message) noexcept {
    LastError::set(message);
}
inline void clear_last_error() noexcept {
    LastError::clear();
}
inline const char * last_error() noexcept {
    return LastError::get();
}

/// Records `message` and returns `status`.
inline kggml_status fail(kggml_status status, const char * message) noexcept {
    return ffi::fail<LlamaTag>(status, message);
}

/// Runs `body` (returning kggml_status) behind the FFI exception firewall.
template <typename Fn>
kggml_status guarded(const char * where, Fn && body) noexcept {
    return ffi::guarded<LlamaTag>(where, std::forward<Fn>(body));
}

} // namespace kggml::llama
