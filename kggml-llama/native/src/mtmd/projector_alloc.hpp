// projector_alloc.hpp - INTERNAL: libmtmd projector weight-buffer allocation that fails the load instead of aborting.
//
// #276: libmtmd's projector loader (tools/mtmd/mtmd-model.cpp) passes the result of
// ggml_backend_alloc_ctx_tensors_from_buft() straight to ggml_backend_buffer_set_usage(), whose GGML_ASSERT(buffer)
// ends the process when a GPU (or the CPU) refuses the projector weights. mtmd_alloc_shim.h, force-included into
// that one upstream source, routes the call through alloc_weight_buffer() below, which throws std::runtime_error
// instead of returning NULL for a context that still has tensors to allocate. libmtmd's own error path
// (mtmd_init_from_file() turns a throw into NULL, unique_ptr members free what was allocated) then fails the load,
// and kggml_llama_mtmd_init() reports it through the Scope's record: BACKEND_UNAVAILABLE for a GPU buffer type (the
// engine may fall back to the CPU), OUT_OF_MEMORY for the CPU's. A successful allocation behaves exactly as before.
//
// A C++ function, not extern "C": it throws, and MSVC's /EHsc assumes extern "C" functions never do.
#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>

namespace kggml::llama_mtmd::projector_alloc {

/// ggml_backend_alloc_ctx_tensors_from_buft() for libmtmd's projector weights: throws std::runtime_error (after
/// recording the failure for the calling thread's Scope) when `ctx` has tensors to allocate and no buffer could be
/// allocated for them, or a test armed fail_next(). Returns the buffer otherwise (NULL for a context with nothing
/// to allocate, as upstream).
ggml_backend_buffer_t alloc_weight_buffer(ggml_context * ctx, ggml_backend_buffer_type_t buft);

/// Brackets a projector load on the calling thread: clears the failure record on entry and exit.
class Scope {
public:
    Scope() noexcept;
    ~Scope();
    Scope(const Scope &) = delete;
    Scope & operator=(const Scope &) = delete;
    Scope(Scope &&) = delete;
    Scope & operator=(Scope &&) = delete;

    /// Whether alloc_weight_buffer() refused an allocation on this thread since the scope opened.
    [[nodiscard]] bool failed() const noexcept;
    /// Whether that allocation was for a non-CPU (GPU) buffer type.
    [[nodiscard]] bool failed_on_gpu() const noexcept;
    /// The refused buffer type's name ("" if none).
    [[nodiscard]] const char * buffer_type() const noexcept;
};

/// Test hook: the next `n` projector weight allocations (with tensors to allocate) fail as if ggml returned NULL.
/// 0 disarms. Process-wide; production never arms it.
void fail_next(int32_t n) noexcept;

} // namespace kggml::llama_mtmd::projector_alloc
