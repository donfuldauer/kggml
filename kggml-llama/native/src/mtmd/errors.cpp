// errors.cpp - kggml_llama_mtmd's version, last-error and engine-check C functions and (test builds only) its test
// hooks. The storage itself is ffi::LastError<MtmdTag> (guard.hpp, kggml/ffi_guard.hpp).
#include "guard.hpp"
#include "kggml_llama_addon.h"
#include "kggml_llama_mtmd.h"

#include <cstring>
#include <string>

#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
#    include "kggml_llama_mtmd_testing.h"
#    include "kggml_llama_testing.h" // kggml_llama_test_fault values
#    include "projector_alloc.hpp"

#    include <new>
#    include <stdexcept>

namespace kggml::llama_mtmd {

std::atomic<int64_t> g_live_objects{0};

namespace {
thread_local int32_t g_armed_fault = KGGML_LLAMA_TEST_FAULT_NONE;
} // namespace

void MtmdTag::maybe_throw_injected_fault() {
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

} // namespace kggml::llama_mtmd
#endif

extern "C" {

KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_version(void) {
    return KGGML_LLAMA_MTMD_VERSION_STRING;
}

KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_last_error(void) {
    return kggml::llama_mtmd::LastError::get();
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_clear_last_error(void) {
    kggml::llama_mtmd::LastError::clear();
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_check_engine(void) {
    return kggml::llama_mtmd::guarded(__func__, [&]() -> kggml_status {
        const char * engine = kggml_llama_version();
        const int32_t interface = kggml_llama_addon_interface();
        if (engine == nullptr || std::strcmp(engine, KGGML_LLAMA_MTMD_VERSION_STRING) != 0 ||
            interface != KGGML_LLAMA_ADDON_INTERFACE) {
            const std::string message = std::string("kggml-llama-multimodal ") + KGGML_LLAMA_MTMD_VERSION_STRING +
                                        " (add-on interface " + std::to_string(KGGML_LLAMA_ADDON_INTERFACE) +
                                        ") cannot run with kggml-llama " + (engine != nullptr ? engine : "?") +
                                        " (add-on interface " + std::to_string(interface) +
                                        "): use the same Kggml version for both (the kggml-bom aligns them)";
            return kggml::llama_mtmd::fail(KGGML_STATUS_INVALID_ARGUMENT, message.c_str());
        }
        return KGGML_STATUS_OK;
    });
}

#if defined(KGGML_LLAMA_MTMD_TEST_HOOKS)
KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_inject_fault(int32_t fault) {
    kggml::llama_mtmd::g_armed_fault = fault;
}

KGGML_LLAMA_MTMD_API int64_t kggml_llama_mtmd_test_live_objects(void) {
    return kggml::llama_mtmd::g_live_objects.load(std::memory_order_relaxed);
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_test_fail_projector_allocs(int32_t n) {
    kggml::llama_mtmd::projector_alloc::fail_next(n);
}
#endif

} // extern "C"

// iOS devices (#161): engine code stays at the ARMv8.0 compiler default (see kggml-llama/native/src/errors.cpp).
#if defined(__APPLE__)
#    include <TargetConditionals.h>
#    if TARGET_OS_IOS && !TARGET_OS_SIMULATOR && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#        error "iOS device code must stay ARMv8.0 (A9/A10 iPads): do not build it with -mcpu=apple-a11 or newer"
#    endif
#endif
