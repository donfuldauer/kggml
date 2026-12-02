// ffi_guard.hpp - INTERNAL, header-only FFI boundary helpers shared by every first-party Kggml native library
// (kggml_runtime, kggml_whisper, kggml_llama, kggml_diffusion).
//
// Every extern "C" entry point returning kggml_status runs its body through kggml::ffi::guarded<Tag>(), which
// converts any C++ exception into a kggml_status and records a thread-local diagnostic message, so no exception
// ever crosses into JNI or Kotlin/Native.
//
// NOT a public header: it lives outside every library's public include/ directory, is never installed and never
// copied into an xcframework's Headers/. Targets reach it through KGGML_SHARED_INCLUDE_DIR (kggml-common.cmake).
//
// Per-library storage. Each library instantiates LastError<Tag> with its OWN tag type, declared in a named
// namespace of that library (never in an anonymous namespace: every translation unit would then get its own
// storage). The libraries build with CXX_VISIBILITY_PRESET hidden + VISIBILITY_INLINES_HIDDEN, so even the inline
// storage functions stay private to each shared library: kggml_whisper_last_error() only ever reports
// kggml_whisper's errors, whatever else is loaded into the process.
//
// A tag is a struct with these members:
//
//   static constexpr bool kTestHooks;           // required: true in test-hook builds only
//   static void maybe_throw_injected_fault();   // required (declared) when kTestHooks: throws the armed fault, once
//   static void on_clear() noexcept;            // optional: extra per-thread state to drop with the last error
#pragma once

#include "kggml_runtime.h" // kggml_status

#include <exception>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

namespace kggml::ffi {

namespace detail {

template <typename Tag, typename = void>
struct has_on_clear : std::false_type {};

template <typename Tag>
struct has_on_clear<Tag, std::void_t<decltype(Tag::on_clear())>> : std::true_type {};

} // namespace detail

/// Thread-local last-error message of the library identified by `Tag` (empty string == no error).
template <typename Tag>
struct LastError {
    /// The calling thread's message. One instance per tag, per thread, per shared library (hidden visibility).
    static std::string & storage() noexcept {
        thread_local std::string message;
        return message;
    }

    /// Records `message` (NULL == empty). Never throws: on OOM the text is dropped and the status kept.
    static void set(const char * message) noexcept {
        try {
            storage().assign(message != nullptr ? message : "");
        } catch (...) {
            storage().clear();
        }
    }

    /// Records "<where>: <prefix><detail>"; a NULL argument contributes nothing. Never throws.
    static void set(const char * where, const char * prefix, const char * detail) noexcept {
        try {
            std::string & s = storage();
            s.clear();
            if (where != nullptr) {
                s.append(where).append(": ");
            }
            if (prefix != nullptr) {
                s.append(prefix);
            }
            if (detail != nullptr) {
                s.append(detail);
            }
        } catch (...) {
            storage().clear();
        }
    }

    /// Clears the message and, when the tag has one, runs `Tag::on_clear()`.
    static void clear() noexcept {
        storage().clear();
        if constexpr (detail::has_on_clear<Tag>::value) {
            Tag::on_clear();
        }
    }

    /// The calling thread's message; valid until the next set()/clear() on this thread.
    static const char * get() noexcept { return storage().c_str(); }
};

/// Records `message` as the last error of `Tag`'s library and returns `status`.
template <typename Tag>
kggml_status fail(kggml_status status, const char * message) noexcept {
    LastError<Tag>::set(message);
    return status;
}

/// Runs `body` (returning kggml_status) behind the FFI exception firewall of `Tag`'s library:
/// clears the last error, throws the armed test fault (test-hook builds), then maps
/// std::bad_alloc -> OUT_OF_MEMORY ("<where>: out of memory: <what>"), std::exception -> NATIVE_FAILURE
/// ("<where>: <what>") and anything else -> UNKNOWN ("<where>: unknown non-standard C++ exception").
/// Libraries that unwind with their own non-std signal type catch it inside `body` (see kggml_diffusion).
template <typename Tag, typename Fn>
kggml_status guarded(const char * where, Fn && body) noexcept {
    try {
        LastError<Tag>::clear();
        if constexpr (Tag::kTestHooks) {
            Tag::maybe_throw_injected_fault();
        }
        return std::forward<Fn>(body)();
    } catch (const std::bad_alloc & e) {
        LastError<Tag>::set(where, "out of memory: ", e.what());
        return KGGML_STATUS_OUT_OF_MEMORY;
    } catch (const std::exception & e) {
        LastError<Tag>::set(where, "", e.what());
        return KGGML_STATUS_NATIVE_FAILURE;
    } catch (...) {
        LastError<Tag>::set(where, "", "unknown non-standard C++ exception");
        return KGGML_STATUS_UNKNOWN;
    }
}

} // namespace kggml::ffi
