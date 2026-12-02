// errors.cpp - exported last-error C functions and (test builds only) fault injection for kggml_llama.
// The storage itself is ffi::LastError<LlamaTag> (guard.hpp, kggml/ffi_guard.hpp).
#include "guard.hpp"

#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_testing.h"

#    include <new>
#    include <stdexcept>

namespace kggml::llama {

namespace {
thread_local int32_t g_armed_fault = KGGML_LLAMA_TEST_FAULT_NONE;
} // namespace

void LlamaTag::maybe_throw_injected_fault() {
    const int32_t fault = g_armed_fault;
    g_armed_fault = KGGML_LLAMA_TEST_FAULT_NONE;
    switch (fault) {
        case KGGML_LLAMA_TEST_FAULT_BAD_ALLOC: throw std::bad_alloc();
        case KGGML_LLAMA_TEST_FAULT_RUNTIME_ERROR: throw std::runtime_error("injected runtime_error");
        case KGGML_LLAMA_TEST_FAULT_LOGIC_ERROR: throw std::out_of_range("injected out_of_range");
        case KGGML_LLAMA_TEST_FAULT_NON_STD: throw 42;
        default: break;
    }
}

} // namespace kggml::llama
#endif

extern "C" {

KGGML_LLAMA_API const char * kggml_llama_last_error(void) {
    return kggml::llama::last_error();
}

KGGML_LLAMA_API void kggml_llama_clear_last_error(void) {
    kggml::llama::clear_last_error();
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
KGGML_LLAMA_API void kggml_llama_test_inject_fault(int32_t fault) {
    kggml::llama::g_armed_fault = fault;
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
