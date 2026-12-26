// backend_transfer.hpp - INTERNAL, header-only serialization of a ggml GPU backend's tensor transfers, and the
// "throw instead of abort" mode its error checks use inside them (#317).
//
// ggml's OpenCL backend repacks quantized weights on upload (ggml_backend_opencl_buffer_set_tensor) through
// function-level `static` scratch buffers and `clSetKernelArg` on cl_kernel objects shared by every caller; neither is
// thread-safe, and stable-diffusion.cpp uploads weights from several loader threads, so concurrent repacks raced and an
// OpenCL call failed (CL_CHECK -> GGML_ASSERT(0) -> the process aborted). The Kggml patch of ggml-opencl.cpp
// (kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake) opens a transfer_scope at the top of every buffer
// transfer callback (set_tensor, get_tensor, clear) and of graph_compute, which share those kernels and statics:
// - one process-wide recursive mutex serializes them all (the statics are process-wide, not per device; GPU work on a
//   device goes through one in-order queue anyway);
// - a throwing scope (the transfer callbacks) makes errors_throw() true on its thread, and the patched CL_CHECK then
//   throws backend_error instead of GGML_ASSERT(0). ggml_backend_tensor_set() / _get() pass it on to their caller
//   (C++ all the way; every Android library uses the shared libc++; MSVC's /EHsc could not unwind through
//   ggml's extern "C" API, but ggml-opencl is built for Android only), which can fail the load and fall back to the CPU
//   instead of the process dying. graph_compute keeps upstream's abort.
// The entry points that create, compile kernels for or count references to the device's one shared backend context hold
// the same mutex in a non-throwing scope (#564).
//
// NOT a public header: never installed. The patched ggml-opencl.cpp includes it by absolute path; the runtime's CTest
// suite tests it with a fake backend buffer (test_backend_transfer.cpp). Header-only and hidden-visibility (each
// library that includes it gets its own mutex), so only libggml-opencl.so's copy guards the OpenCL backend.
#pragma once

#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace kggml::backend_transfer {

/// A backend call that failed inside a throwing transfer_scope: what() is "<backend>: <call> error <code> at
/// <file>:<line>", the line upstream logs before its assert.
class backend_error : public std::runtime_error {
public:
    backend_error(const std::string & message, long code) : std::runtime_error(message), code_(code) {}
    /// The backend's error code (an OpenCL cl_int for ggml-opencl).
    [[nodiscard]] long code() const noexcept { return code_; }

private:
    long code_;
};

/// The process-wide (per library) mutex every transfer_scope holds. Recursive: a transfer callback may reach another.
inline std::recursive_mutex & mutex() noexcept {
    static std::recursive_mutex m;
    return m;
}

/// Number of throwing scopes open on the calling thread.
inline int & throw_depth() noexcept {
    thread_local int depth = 0;
    return depth;
}

/// True when a backend error on this thread should throw backend_error (inside a throwing transfer_scope).
inline bool errors_throw() noexcept {
    return throw_depth() > 0;
}

/// Formats the message of a failed backend call: "<backend>: <call> error <code> at <file>:<line>".
inline std::string format_error(const char * backend, const char * call, long code, const char * file, int line) {
    char buffer[1024];
    const int n = std::snprintf(buffer, sizeof(buffer), "%s: %s error %ld at %s:%d", backend != nullptr ? backend : "",
                                call != nullptr ? call : "", code, file != nullptr ? file : "", line);
    if (n < 0) return std::string(backend != nullptr ? backend : "") + ": backend call failed";
    return std::string(buffer); // truncated to the buffer when longer
}

/// Throws backend_error for a failed backend call.
[[noreturn]] inline void throw_error(const char * backend, const char * call, long code, const char * file, int line) {
    throw backend_error(format_error(backend, call, code, file, line), code);
}

/// Holds mutex() for its lifetime; a throwing scope also makes errors_throw() true on this thread until it closes
/// (also when an exception leaves it).
class transfer_scope {
public:
    explicit transfer_scope(bool throwing) : lock_(mutex()), throwing_(throwing) {
        if (throwing_) ++throw_depth();
    }
    ~transfer_scope() {
        if (throwing_) --throw_depth();
    }
    transfer_scope(const transfer_scope &) = delete;
    transfer_scope & operator=(const transfer_scope &) = delete;
    transfer_scope(transfer_scope &&) = delete;
    transfer_scope & operator=(transfer_scope &&) = delete;

private:
    std::lock_guard<std::recursive_mutex> lock_;
    bool throwing_;
};

} // namespace kggml::backend_transfer
