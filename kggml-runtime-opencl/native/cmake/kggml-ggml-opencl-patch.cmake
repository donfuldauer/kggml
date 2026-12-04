# Kggml patch of the pinned ggml OpenCL backend (src/ggml-opencl/ggml-opencl.cpp), applied to a copy in the build tree;
# the ggml submodule itself is never modified. Fixes #156: three buffer-type callbacks dereference
# dev_ctx->backend_ctx, which is only set by ggml_cl_init(dev), so they segfault (null backend_ctx) when an engine
# allocates weights in an OpenCL buffer before it creates any OpenCL backend (whisper.cpp does, in
# whisper_init_with_params_no_state; llama.cpp and stable-diffusion.cpp also allocate weights during model load). The
# device's supports_op reads backend_ctx too (MUL_MAT with IQ-quantized or Hadamard-hinted weights), and llama.cpp
# calls it while choosing weight buffer types, also before any backend exists. Each callback now gets the context through ggml_cl_init(device), which is idempotent and returns the cached context,
# exactly as ggml_backend_opencl_buffer_type_alloc_buffer already does. get_max_size also loses its function-level
# static cache, which was shared across devices.
#
# It also turns upstream's informational `#pragma message` TODO in supports_op into a comment (#197: it printed as a
# compiler warning in every build).
#
# Every replacement must match exactly once: if a ggml bump changes these functions, configuring fails here instead of
# silently shipping an unpatched module. Drop the patch once upstream ggml initializes backend_ctx lazily itself.
#
# Use from CMake:   kggml_patch_ggml_opencl(<ggml-opencl.cpp> <patched output path>)
# Or as a script:   cmake -DKGGML_OPENCL_SRC=<ggml-opencl.cpp> -DKGGML_OPENCL_OUT=<output> -P kggml-ggml-opencl-patch.cmake

function(_kggml_opencl_replace_once content_var old new label)
    string(FIND "${${content_var}}" "${old}" _first)
    if(_first EQUAL -1)
        message(
            FATAL_ERROR
            "kggml OpenCL patch (#156): '${label}' not found in ggml-opencl.cpp; ggml changed, update "
            "kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake"
        )
    endif()
    string(FIND "${${content_var}}" "${old}" _last REVERSE)
    if(NOT _first EQUAL _last)
        message(FATAL_ERROR "kggml OpenCL patch (#156): '${label}' matches more than once in ggml-opencl.cpp")
    endif()
    string(REPLACE "${old}" "${new}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

function(kggml_patch_ggml_opencl src out)
    file(READ "${src}" _content)

    _kggml_opencl_replace_once(_content
"static size_t ggml_backend_opencl_buffer_type_get_alignment(ggml_backend_buffer_type_t buffer_type) {
    ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer_type->device->context;
    return dev_ctx->backend_ctx->alignment;
}"
"static size_t ggml_backend_opencl_buffer_type_get_alignment(ggml_backend_buffer_type_t buffer_type) {
    // kggml #156: backend_ctx is null until ggml_cl_init runs; weights can be allocated before any backend exists.
    return ggml_cl_init(buffer_type->device)->alignment;
}"
        "buffer_type_get_alignment"
    )

    _kggml_opencl_replace_once(_content
"static size_t ggml_backend_opencl_buffer_type_get_max_size(ggml_backend_buffer_type_t buffer_type) {
    static size_t max_size = -1;
    if (max_size == (size_t)-1) {
        ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buffer_type->device->context;
        max_size = dev_ctx->backend_ctx->max_alloc_size;
    }
    return max_size;
}"
"static size_t ggml_backend_opencl_buffer_type_get_max_size(ggml_backend_buffer_type_t buffer_type) {
    // kggml #156: lazy ggml_cl_init (see get_alignment); no static cache, it was shared across devices.
    return ggml_cl_init(buffer_type->device)->max_alloc_size;
}"
        "buffer_type_get_max_size"
    )

    _kggml_opencl_replace_once(_content
"        ggml_backend_opencl_device_context * dev_ctx = (ggml_backend_opencl_device_context *) buft->device->context;
        size += 4 * dev_ctx->backend_ctx->alignment;"
"        // kggml #156: lazy ggml_cl_init (see get_alignment).
        size += 4 * ggml_cl_init(buft->device)->alignment;"
        "buffer_type_get_alloc_size"
    )

    _kggml_opencl_replace_once(_content
"static bool ggml_opencl_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_backend_opencl_device_context * dev_ctx     = (ggml_backend_opencl_device_context *)dev->context;
    ggml_backend_opencl_context *        backend_ctx = dev_ctx->backend_ctx;"
"static bool ggml_opencl_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    ggml_backend_opencl_device_context * dev_ctx     = (ggml_backend_opencl_device_context *)dev->context;
    // kggml #156: lazy ggml_cl_init (see get_alignment); llama.cpp probes supports_op while choosing weight buffers.
    ggml_backend_opencl_context *        backend_ctx = ggml_cl_init(dev);"
        "supports_op"
    )

    # kggml #197: upstream's `#pragma message("TODO: ...")` in supports_op (SET_ROWS) prints as a compiler warning
    # (-W#pragma-messages) in every build; it is a note for ggml developers, not about this build. Keep it as a comment.
    _kggml_opencl_replace_once(_content
"#pragma message(\"TODO: implement BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL support (https://github.com/ggml-org/llama.cpp/pull/14661)\")"
"// kggml #197 (was a #pragma message): TODO: implement BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL support (https://github.com/ggml-org/llama.cpp/pull/14661)"
        "set_rows_pragma_message"
    )

    # Write only when the content changed, so reconfiguring does not force a rebuild of the (large) backend.
    set(_existing "")
    if(EXISTS "${out}")
        file(READ "${out}" _existing)
    endif()
    if(NOT _existing STREQUAL _content)
        file(WRITE "${out}" "${_content}")
    endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_OPENCL_SRC OR NOT DEFINED KGGML_OPENCL_OUT)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_OPENCL_SRC=<ggml-opencl.cpp> -DKGGML_OPENCL_OUT=<out> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_ggml_opencl("${KGGML_OPENCL_SRC}" "${KGGML_OPENCL_OUT}")
endif()
