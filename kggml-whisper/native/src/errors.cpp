// errors.cpp - exported last-error C functions and (test builds only) fault injection for kggml_whisper.
// The storage itself is ffi::LastError<WhisperTag> (guard.hpp, kggml/ffi_guard.hpp).
#include "guard.hpp"

#if defined(KGGML_WHISPER_TEST_HOOKS)
#    include "kggml_whisper_testing.h"

#    include <new>
#    include <stdexcept>

namespace kggml::whisper {

namespace {
thread_local int32_t g_armed_fault = KGGML_WHISPER_TEST_FAULT_NONE;
} // namespace

void WhisperTag::maybe_throw_injected_fault() {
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

} // namespace kggml::whisper
#endif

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
