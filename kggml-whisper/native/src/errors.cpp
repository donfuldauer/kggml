// errors.cpp - thread-local last-error storage and (test builds only) fault injection for kggml_whisper.
#include "guard.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"
#endif

namespace kggml::whisper {

namespace {

std::string & storage() noexcept {
    thread_local std::string message;
    return message;
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
thread_local int32_t g_armed_fault = KGGML_WHISPER_TEST_FAULT_NONE;
#endif

} // namespace

void set_last_error(const char * message) noexcept {
    try {
        storage().assign(message != nullptr ? message : "");
    } catch (...) {
        storage().clear(); // OOM while recording the message: keep the status, drop the text
    }
}

void set_last_error(const char * where, const char * prefix, const char * detail) noexcept {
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

void clear_last_error() noexcept {
    storage().clear();
}

const char * last_error() noexcept {
    return storage().c_str();
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
void maybe_throw_injected_fault() {
    const int32_t fault = g_armed_fault;
    g_armed_fault = KGGML_WHISPER_TEST_FAULT_NONE;
    switch (fault) {
        case KGGML_WHISPER_TEST_FAULT_BAD_ALLOC: throw std::bad_alloc();
        case KGGML_WHISPER_TEST_FAULT_RUNTIME_ERROR: throw std::runtime_error("injected runtime_error");
        case KGGML_WHISPER_TEST_FAULT_LOGIC_ERROR: throw std::out_of_range("injected out_of_range");
        case KGGML_WHISPER_TEST_FAULT_NON_STD: throw 42;
        default: break;
    }
}
#endif

} // namespace kggml::whisper

extern "C" {

KGGML_WHISPER_API const char * kggml_whisper_last_error(void) {
    return kggml::whisper::last_error();
}

KGGML_WHISPER_API void kggml_whisper_clear_last_error(void) {
    kggml::whisper::clear_last_error();
}

#if defined(KGGML_WHISPER_TEST_HOOKS)
KGGML_WHISPER_API void kggml_whisper_test_inject_fault(int32_t fault) {
    kggml::whisper::g_armed_fault = fault;
}
#endif

} // extern "C"

// iOS devices (#161): iPadOS 16.4 still runs on A9/A10 iPads, which have no ARMv8.2 FP16 arithmetic, so engine code
// stays at the ARMv8.0 compiler default (newer-CPU code lives only in kggml-runtime's CPU variants, chosen at run
// time). Fail the build if a global -mcpu / -march raises the device baseline.
#if defined(__APPLE__)
#    include <TargetConditionals.h>
#    if TARGET_OS_IOS && !TARGET_OS_SIMULATOR && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#        error "iOS device code must stay ARMv8.0 (A9/A10 iPads): do not build it with -mcpu=apple-a11 or newer"
#    endif
#endif
