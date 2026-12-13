// mtmd_alloc_shim.h - force-included (CMakeLists.txt) into libmtmd's tools/mtmd/mtmd-model.cpp ONLY (#276).
//
// Routes the projector loader's ggml_backend_alloc_ctx_tensors_from_buft() through
// kggml::llama_mtmd::projector_alloc::alloc_weight_buffer(), which throws instead of returning a NULL buffer that the next
// line's ggml_backend_buffer_set_usage() would GGML_ASSERT on (projector_alloc.hpp). ggml-alloc.h is included first,
// so its declaration is not renamed. The submodule stays pristine.
#pragma once

#include "projector_alloc.hpp"

#define ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)                                                            \
    ::kggml::llama_mtmd::projector_alloc::alloc_weight_buffer((ctx), (buft))
