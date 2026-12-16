// errors.cpp - the captured stable-diffusion.cpp error log line, the exported last-error C functions and (test
// builds only) fault injection for kggml_upscaler. The last-error storage itself is ffi::LastError<UpscalerTag>
// (guard.hpp, kggml/ffi_guard.hpp).
#include "guard.hpp"

#include <string>

#if defined(KGGML_UPSCALER_TEST_HOOKS)
#    include "kggml_upscaler_testing.h"
#    include "tensor_alloc.hpp"

#    include <new>
#    include <stdexcept>
#endif

namespace kggml::upscaler {

namespace {

std::string & sd_storage() noexcept {
    thread_local std::string line;
    return line;
}

#if defined(KGGML_UPSCALER_TEST_HOOKS)
thread_local int32_t g_armed_fault = KGGML_UPSCALER_TEST_FAULT_NONE;
#endif

} // namespace

void UpscalerTag::on_clear() noexcept {
    sd_storage().clear();
}

void record_sd_error_line(const char * text) noexcept {
    try {
        std::string & s = sd_storage();
        if (!s.empty()) {
            return; // keep the FIRST error of the failing call: it names the root cause, later ones are fallout
        }
        s.assign(text != nullptr ? text : "");
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
            s.pop_back();
        }
    } catch (...) {
        sd_storage().clear();
    }
}

const char * sd_error_line() noexcept {
    return sd_storage().c_str();
}

kggml_status fail_with_sd_log(kggml_status status, const char * message) noexcept {
    try {
        std::string s = message != nullptr ? message : "";
        if (!sd_storage().empty()) {
            s.append(" (stable-diffusion.cpp: ").append(sd_storage()).append(")");
        }
        set_last_error(s.c_str());
    } catch (...) {
        set_last_error(message);
    }
    return status;
}

#if defined(KGGML_UPSCALER_TEST_HOOKS)
void throw_fault(int fault) {
    switch (fault) {
        case KGGML_UPSCALER_TEST_FAULT_BAD_ALLOC: throw std::bad_alloc();
        case KGGML_UPSCALER_TEST_FAULT_RUNTIME_ERROR: throw std::runtime_error("injected runtime_error");
        case KGGML_UPSCALER_TEST_FAULT_LOGIC_ERROR: throw std::out_of_range("injected out_of_range");
        case KGGML_UPSCALER_TEST_FAULT_NON_STD: throw 42;
        case KGGML_UPSCALER_TEST_FAULT_GPU_ALLOC_FAILURE:
            throw ::kggml::diffusion::tensor_alloc::AllocationError(true, "Vulkan0");
        case KGGML_UPSCALER_TEST_FAULT_CPU_ALLOC_FAILURE:
            throw ::kggml::diffusion::tensor_alloc::AllocationError(false, "CPU");
        default: break;
    }
}

void UpscalerTag::maybe_throw_injected_fault() {
    const int32_t fault = g_armed_fault;
    g_armed_fault = KGGML_UPSCALER_TEST_FAULT_NONE;
    throw_fault(fault);
}
#endif

} // namespace kggml::upscaler

extern "C" {

KGGML_UPSCALER_API const char * kggml_upscaler_last_error(void) {
    return kggml::upscaler::last_error();
}

KGGML_UPSCALER_API void kggml_upscaler_clear_last_error(void) {
    kggml::upscaler::clear_last_error();
}

#if defined(KGGML_UPSCALER_TEST_HOOKS)
KGGML_UPSCALER_API void kggml_upscaler_test_inject_fault(int32_t fault) {
    kggml::upscaler::g_armed_fault = fault;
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
