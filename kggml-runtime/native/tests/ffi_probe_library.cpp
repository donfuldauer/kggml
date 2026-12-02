// A test-only shared library built twice (kggml_ffi_probe_a / _b) from this one source, so both copies instantiate
// kggml::ffi::LastError<> with the SAME tag type: the worst case for per-library last-error storage. Built with the
// shipped libraries' hidden visibility, each copy must keep its own storage (test_ffi_guard.cpp).
#include <kggml/ffi_guard.hpp>

#include <new>
#include <stdexcept>

#if defined(_WIN32)
#    define KGGML_PROBE_EXPORT extern "C" __declspec(dllexport)
#else
#    define KGGML_PROBE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace kggml::probe {
struct ProbeTag {
    static constexpr bool kTestHooks = false;
};
} // namespace kggml::probe

using kggml::probe::ProbeTag;

/// Throws std::runtime_error(message) behind the firewall: NATIVE_FAILURE, last error "kggml_probe_throw: <message>".
KGGML_PROBE_EXPORT kggml_status kggml_probe_throw(const char * message) {
    return kggml::ffi::guarded<ProbeTag>("kggml_probe_throw",
                                         [&]() -> kggml_status { throw std::runtime_error(message); });
}

/// Succeeds behind the firewall (clears this library's last error).
KGGML_PROBE_EXPORT kggml_status kggml_probe_ok(void) {
    return kggml::ffi::guarded<ProbeTag>("kggml_probe_ok", []() { return KGGML_STATUS_OK; });
}

KGGML_PROBE_EXPORT const char * kggml_probe_last_error(void) {
    return kggml::ffi::LastError<ProbeTag>::get();
}
