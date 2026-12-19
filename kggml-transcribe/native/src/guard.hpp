// guard.hpp - INTERNAL FFI boundary helpers for kggml_transcribe.
//
// Every extern "C" entry point returning kggml_status runs its body through kggml::transcribe::guarded(), which
// converts any C++ exception (from this wrapper, transcribe.cpp or ggml) into a kggml_status and records a
// thread-local diagnostic message. No exception may escape into JNI or Kotlin/Native. The firewall and the last-error
// storage are the shared kggml::ffi templates (kggml/ffi_guard.hpp), instantiated with this library's own tag so
// kggml_transcribe_last_error() reports only kggml_transcribe's errors; this header adds the captured transcribe.cpp
// error log line.
#pragma once

#include "kggml_transcribe.h"

#include <kggml/ffi_guard.hpp>

#include <utility>

namespace kggml::transcribe {

/// Identifies kggml_transcribe's last-error storage and firewall hooks (see kggml/ffi_guard.hpp).
struct TranscribeTag {
#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
    static constexpr bool kTestHooks = true;
    /// Throws the fault armed with kggml_transcribe_test_inject_fault() on this thread (once), if any (errors.cpp).
    static void maybe_throw_injected_fault();
#else
    static constexpr bool kTestHooks = false;
#endif
    /// Drops the captured transcribe.cpp error log line together with the last error (errors.cpp).
    static void on_clear() noexcept;
};

using LastError = ffi::LastError<TranscribeTag>;

/// Records "<where>: <prefix><detail>" as the calling thread's last error. Every argument may be NULL.
inline void set_last_error(const char * where, const char * prefix, const char * detail) noexcept {
    LastError::set(where, prefix, detail);
}
inline void set_last_error(const char * message) noexcept {
    LastError::set(message);
}
/// Clears the last error AND the captured transcribe.cpp error log line of the calling thread.
inline void clear_last_error() noexcept {
    LastError::clear();
}
inline const char * last_error() noexcept {
    return LastError::get();
}

/// Records the first transcribe.cpp ERROR log line emitted on the calling thread since clear_last_error().
void record_upstream_error_line(const char * text) noexcept;
/// That line ("" if none since the last clear_last_error()).
const char * upstream_error_line() noexcept;

/// Records `message` and returns `status`.
inline kggml_status fail(kggml_status status, const char * message) noexcept {
    return ffi::fail<TranscribeTag>(status, message);
}

/// Records `message` plus " (transcribe.cpp: <first error log line>)" when upstream logged one, returns `status`.
kggml_status fail_with_upstream_log(kggml_status status, const char * message) noexcept;

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
/// Throws `fault` (a kggml_transcribe_test_fault value); no-op for KGGML_TRANSCRIBE_TEST_FAULT_NONE.
void throw_fault(int fault);
#endif

/// Runs `body` (returning kggml_status) behind the FFI exception firewall (kggml::ffi::guarded()).
template <typename Fn>
kggml_status guarded(const char * where, Fn && body) noexcept {
    return ffi::guarded<TranscribeTag>(where, std::forward<Fn>(body));
}

} // namespace kggml::transcribe
