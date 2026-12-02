// guard.hpp - INTERNAL FFI boundary helpers for kggml_whisper.
//
// Every extern "C" entry point returning kggml_status runs its body through kggml::whisper::guarded(), which
// converts any C++ exception (from this wrapper, whisper.cpp or ggml) into a kggml_status and records a
// thread-local diagnostic message. No exception may escape into JNI or Kotlin/Native. The firewall and the
// last-error storage are the shared kggml::ffi templates (kggml/ffi_guard.hpp), instantiated with this library's
// own tag so kggml_whisper_last_error() reports only kggml_whisper's errors.
#pragma once

#include "kggml_whisper.h"

#include <kggml/ffi_guard.hpp>

#include <utility>

namespace kggml::whisper {

/// Identifies kggml_whisper's last-error storage and firewall hooks (see kggml/ffi_guard.hpp).
struct WhisperTag {
#if defined(KGGML_WHISPER_TEST_HOOKS)
    static constexpr bool kTestHooks = true;
    /// Throws the fault armed with kggml_whisper_test_inject_fault() on this thread (once), if any (errors.cpp).
    static void maybe_throw_injected_fault();
#else
    static constexpr bool kTestHooks = false;
#endif
};

using LastError = ffi::LastError<WhisperTag>;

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
    return ffi::fail<WhisperTag>(status, message);
}

/// Runs `body` (returning kggml_status) behind the FFI exception firewall.
template <typename Fn>
kggml_status guarded(const char * where, Fn && body) noexcept {
    return ffi::guarded<WhisperTag>(where, std::forward<Fn>(body));
}

} // namespace kggml::whisper
