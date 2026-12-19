// errors.cpp - the captured transcribe.cpp error log line, the exported last-error C functions and (test builds only)
// fault injection for kggml_transcribe. The last-error storage itself is ffi::LastError<TranscribeTag> (guard.hpp,
// kggml/ffi_guard.hpp).
#include "guard.hpp"

#include <string>

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
#    include "kggml_transcribe_testing.h"

#    include <new>
#    include <stdexcept>
#endif

namespace kggml::transcribe {

namespace {

std::string & upstream_storage() noexcept {
    thread_local std::string line;
    return line;
}

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
thread_local int32_t g_armed_fault = KGGML_TRANSCRIBE_TEST_FAULT_NONE;
#endif

} // namespace

void TranscribeTag::on_clear() noexcept {
    upstream_storage().clear();
}

void record_upstream_error_line(const char * text) noexcept {
    try {
        std::string & s = upstream_storage();
        if (!s.empty()) {
            return; // keep the FIRST error of the failing call: it names the root cause, later ones are fallout
        }
        s.assign(text != nullptr ? text : "");
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
            s.pop_back();
        }
    } catch (...) {
        upstream_storage().clear();
    }
}

const char * upstream_error_line() noexcept {
    return upstream_storage().c_str();
}

kggml_status fail_with_upstream_log(kggml_status status, const char * message) noexcept {
    try {
        std::string s = message != nullptr ? message : "";
        if (!upstream_storage().empty()) {
            s.append(" (transcribe.cpp: ").append(upstream_storage()).append(")");
        }
        set_last_error(s.c_str());
    } catch (...) {
        set_last_error(message);
    }
    return status;
}

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
void throw_fault(int fault) {
    switch (fault) {
        case KGGML_TRANSCRIBE_TEST_FAULT_BAD_ALLOC: throw std::bad_alloc();
        case KGGML_TRANSCRIBE_TEST_FAULT_RUNTIME_ERROR: throw std::runtime_error("injected runtime_error");
        case KGGML_TRANSCRIBE_TEST_FAULT_LOGIC_ERROR: throw std::out_of_range("injected out_of_range");
        case KGGML_TRANSCRIBE_TEST_FAULT_NON_STD: throw 42;
        default: break;
    }
}

void TranscribeTag::maybe_throw_injected_fault() {
    const int32_t fault = g_armed_fault;
    g_armed_fault = KGGML_TRANSCRIBE_TEST_FAULT_NONE;
    throw_fault(fault);
}
#endif

} // namespace kggml::transcribe

extern "C" {

KGGML_TRANSCRIBE_API const char * kggml_transcribe_last_error(void) {
    return kggml::transcribe::last_error();
}

KGGML_TRANSCRIBE_API void kggml_transcribe_clear_last_error(void) {
    kggml::transcribe::clear_last_error();
}

#if defined(KGGML_TRANSCRIBE_TEST_HOOKS)
KGGML_TRANSCRIBE_API void kggml_transcribe_test_inject_fault(int32_t fault) {
    kggml::transcribe::g_armed_fault = fault;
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
