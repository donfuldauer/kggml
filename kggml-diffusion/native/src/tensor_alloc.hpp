// tensor_alloc.hpp - INTERNAL: stable-diffusion.cpp's tensor-buffer allocations, failing instead of aborting (#276),
// and its loader threads' GPU weight uploads (UploadFailures, #317).
//
// stable-diffusion.cpp allocates every weight / cache / control buffer with ggml_backend_alloc_ctx_tensors() and does
// not always check the result: GGMLRunner::alloc_params_buffer() returns false on a NULL buffer, but
// StableDiffusionGGML::init() ignores that for the text encoders and the diffusion model(s) and loads their weights
// into unallocated tensors (GGML_ASSERT(buffer)), ggml_extend.hpp's cache buffer is GGML_ASSERTed and control.hpp's
// control buffer is not checked at all. Any of them ends the process when a GPU (or the CPU) refuses the buffer.
//
// The generated sd_ggml_compat.h, force-included into every stable-diffusion.cpp source (CMakeLists.txt), maps
// ggml_backend_alloc_ctx_tensors() onto alloc_ctx_tensors() below, which throws AllocationError instead of returning
// NULL for a context that still has tensors to allocate. Upstream unwinds like it does for its own errors:
// - in new_sd_ctx() (patched, cmake/kggml-sd-patch.cmake, to free the half-built context and rethrow);
//   kggml_diffusion_context_create() reports BACKEND_UNAVAILABLE for a GPU buffer (the engine may fall back to the
//   CPU) and OUT_OF_MEMORY for a CPU one;
// - in a generation: kggml_diffusion_generate() reports the same statuses and retires the context, whose runner
//   state the unwind may have left inconsistent.
// A successful allocation, and a context with nothing to allocate (NULL, as upstream), behave exactly as before.
//
// C++ functions, not extern "C": they throw, and MSVC's /EHsc assumes extern "C" functions never do.
#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace kggml::diffusion::tensor_alloc {

/// A tensor buffer ggml could not allocate.
class AllocationError : public std::runtime_error {
public:
    AllocationError(bool gpu, const std::string & buffer_type);
    /// Whether the refused buffer type belongs to a non-CPU (GPU) device.
    [[nodiscard]] bool gpu() const noexcept { return gpu_; }

private:
    bool gpu_;
};

/// ggml_backend_alloc_ctx_tensors() for stable-diffusion.cpp: throws AllocationError when `ctx` has tensors to
/// allocate and no buffer could be allocated for them (or a test armed fail_next()); returns the buffer otherwise.
ggml_backend_buffer_t alloc_ctx_tensors(ggml_context * ctx, ggml_backend_t backend);

/// Test hook: the next `n` allocations (with tensors to allocate) fail as if ggml returned NULL. 0 disarms.
/// Process-wide; production never arms it.
void fail_next(int32_t n) noexcept;

/// A weight upload into a GPU buffer that failed in stable-diffusion.cpp's model loader (#317), e.g. an OpenCL error
/// the patched ggml-opencl reports by throwing instead of aborting (kggml/backend_transfer.hpp).
/// kggml_diffusion_context_create() reports it as BACKEND_UNAVAILABLE, so the engine may fall back to the CPU.
class UploadError : public std::runtime_error {
public:
    explicit UploadError(const std::string & cause);
};

/// The weight uploads of one ModelLoader::load_tensors() file pass, whose worker threads cannot throw (#317; the
/// patched src/model.cpp, cmake/kggml-sd-patch.cmake): each worker uploads through set_tensor(), which keeps the first
/// failure instead of letting it escape the thread, and the loading thread calls rethrow_first() after joining them.
/// Thread-safe.
class UploadFailures {
public:
    /// ggml_backend_tensor_set(); false when it threw (or a test armed fail_next_uploads()), keeping the first error.
    bool set_tensor(ggml_tensor * tensor, const void * data, size_t offset, size_t size) noexcept;
    /// Throws UploadError with the first failure set_tensor() kept, if any.
    void rethrow_first() const;

private:
    void record(const char * cause) noexcept;

    mutable std::mutex mutex_;
    bool failed_ = false;    // guarded by mutex_
    std::string first_;      // guarded by mutex_
};

/// Test hook: the next `n` UploadFailures::set_tensor() calls fail as if the backend threw. 0 disarms. Process-wide;
/// production never arms it.
void fail_next_uploads(int32_t n) noexcept;

} // namespace kggml::diffusion::tensor_alloc
