// guard.hpp - INTERNAL FFI boundary helpers for kggml_runtime.
//
// Every extern "C" entry point runs its body through kggml::detail::guarded(), which converts any C++
// exception into a kggml_status and records a thread-local diagnostic message. No exception may escape.
// The firewall and the last-error storage are the shared kggml::ffi templates (kggml/ffi_guard.hpp),
// instantiated with this library's own tag so kggml_runtime_last_error() reports only kggml_runtime's errors.
#pragma once

#include "kggml_runtime.h"

#include <kggml/ffi_guard.hpp>

#include <string>
#include <utility>

namespace kggml::detail {

/// Identifies kggml_runtime's last-error storage and firewall hooks (see kggml/ffi_guard.hpp).
struct RuntimeTag {
#if defined(KGGML_RUNTIME_TEST_HOOKS)
    static constexpr bool kTestHooks = true;
    /// Throws the armed test fault (if any) for the calling thread and disarms it (kggml_runtime.cpp).
    static void maybe_throw_injected_fault();
#else
    static constexpr bool kTestHooks = false;
#endif
};

using LastError = ffi::LastError<RuntimeTag>;

/// Thread-local last-error storage (empty string == no error).
inline std::string & last_error_storage() noexcept {
    return LastError::storage();
}

/// Records `message` as the calling thread's last error. Never throws (drops the message on OOM).
inline void set_last_error(const char * message) noexcept {
    LastError::set(message);
}
/// Records "<where>: <prefix><detail>"; every argument may be NULL. Never throws.
inline void set_last_error(const char * where, const char * prefix, const char * detail) noexcept {
    LastError::set(where, prefix, detail != nullptr ? detail : "(no detail)");
}
inline void clear_last_error() noexcept {
    LastError::clear();
}

/// Convenience: records `message` and returns `status`.
inline kggml_status fail(kggml_status status, const char * message) noexcept {
    return ffi::fail<RuntimeTag>(status, message);
}

/// Runs `body` (returning kggml_status) behind the FFI exception firewall.
template <typename Fn>
kggml_status guarded(const char * where, Fn && body) noexcept {
    return ffi::guarded<RuntimeTag>(where, std::forward<Fn>(body));
}

} // namespace kggml::detail
