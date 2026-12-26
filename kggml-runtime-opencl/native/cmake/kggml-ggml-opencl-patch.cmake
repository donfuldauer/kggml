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
# It also makes graph_compute fail an op the backend cannot run instead of aborting and logs the node in front of
# every remaining "not implemented" abort (#238, see below).
#
# It also serializes tensor transfers and graph compute behind one mutex and makes an OpenCL error inside a transfer
# throw instead of aborting (#317, see below), and with them everything else that writes the state all contexts of a
# device share: its lazy creation, the kernel compilation and the reference count (#564, see below).
#
# It also turns off by default the Adreno KQ GQA image kernels that give wrong results for head dim 128 with GQA 4 or 8
# (#343, see below); their environment variables can still turn them on.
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

# Replaces every occurrence of `old`; fails when there is none (a ggml bump removed them: update the patch).
function(_kggml_opencl_replace_all content_var old new label)
    string(FIND "${${content_var}}" "${old}" _first)
    if(_first EQUAL -1)
        message(
            FATAL_ERROR
            "kggml OpenCL patch (#238): '${label}' not found in ggml-opencl.cpp; ggml changed, update "
            "kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake"
        )
    endif()
    string(REPLACE "${old}" "${new}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

# Fails unless `text` occurs exactly once: upstream code the patch relies on without changing it.
function(_kggml_opencl_expect_once content text label)
    _kggml_opencl_replace_once(content "${text}" "${text}" "${label}")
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

    # kggml #238: an op the OpenCL backend cannot run must fail the graph, never abort the process.
    # stable-diffusion.cpp computes each whole graph on one backend with ggml_backend_graph_compute (no
    # ggml_backend_sched, so supports_op is never asked), and SD-Turbo's Q8_0 token embedding reached GET_ROWS, whose
    # OpenCL kernel only exists for F32 / F16 / I32 / Q4_0: GGML_ASSERT(false && "not implemented") killed the app.
    # graph_compute now checks every node it would run against supports_op before enqueueing anything and returns
    # GGML_STATUS_FAILED (logging the op and its types) instead; stable-diffusion.cpp reports that as a failed
    # generation. A node compute_forward does not handle also returns GGML_STATUS_FAILED instead of GGML_ASSERT(ok).
    # Every remaining "not implemented" abort (a type / shape combination supports_op accepted) first logs the node
    # being computed, so logcat names the missing kernel.
    _kggml_opencl_replace_all(_content
        "GGML_ABORT(\"not implemented\")"
        "KGGML_CL_NOT_IMPLEMENTED()"
        "abort_not_implemented"
    )
    _kggml_opencl_replace_all(_content
        "GGML_ASSERT(false && \"not implemented\")"
        "KGGML_CL_NOT_IMPLEMENTED()"
        "assert_not_implemented"
    )

    _kggml_opencl_replace_once(_content
"#define UNUSED(x) (void)(x)
"
"#define UNUSED(x) (void)(x)

// kggml #238: the node ggml_backend_opencl_graph_compute is computing on this thread (null outside it), named by the
// log line in front of every \"not implemented\" abort.
static thread_local const ggml_tensor * kggml_cl_current_node = nullptr;

// kggml #238: logs `node`'s op and the types of its sources and result through GGML_LOG_ERROR.
static void kggml_cl_log_node(const char * what, const ggml_tensor * node) {
    if (node == nullptr) {
        GGML_LOG_ERROR(\"ggml_opencl: %s (no graph node being computed)\\n\", what);
        return;
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    GGML_LOG_ERROR(\"ggml_opencl: %s: op %s, node '%s', src0 %s, src1 %s, dst %s\\n\", what, ggml_op_desc(node),
        node->name, src0 != nullptr ? ggml_type_name(src0->type) : \"-\",
        src1 != nullptr ? ggml_type_name(src1->type) : \"-\", ggml_type_name(node->type));
}

#define KGGML_CL_NOT_IMPLEMENTED()                                              \\
    do {                                                                        \\
        kggml_cl_log_node(\"not implemented\", kggml_cl_current_node);          \\
        GGML_ABORT(\"not implemented\");                                        \\
    } while (0)
"
        "not_implemented_logging"
    )

    _kggml_opencl_replace_once(_content
"static ggml_status ggml_backend_opencl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
"
"static bool ggml_opencl_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op);

// kggml #238: true if graph_compute would skip `node` (no kernel runs for it).
static bool kggml_cl_skips_node(const ggml_tensor * node) {
    return ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE ||
           node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE ||
           (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
}

static ggml_status ggml_backend_opencl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    // kggml #317: serialized with tensor transfers (shared kernels and scratch buffers); errors still abort here.
    const kggml::backend_transfer::transfer_scope kggml_transfer(false);
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    // kggml #238: callers that compute a whole graph here without ggml_backend_sched (stable-diffusion.cpp) never
    // asked supports_op; reject the graph before enqueueing anything instead of aborting on the first such node.
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!kggml_cl_skips_node(node) && !ggml_opencl_supports_op(backend->device, node)) {
            kggml_cl_log_node(\"op not supported, graph not computed\", node);
            return GGML_STATUS_FAILED;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        kggml_cl_current_node = node;
"
        "graph_compute_supports_op"
    )

    _kggml_opencl_replace_once(_content
"        bool ok = ggml_cl_compute_forward(backend, node);
        if (!ok) {
            GGML_LOG_ERROR(\"%s: error: op not supported %s (%s)\\n\", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
    }

    return GGML_STATUS_SUCCESS;
}"
"        bool ok = ggml_cl_compute_forward(backend, node);
        if (!ok) {
            // kggml #238: a failed graph, not an abort.
            kggml_cl_log_node(\"op not supported\", node);
            kggml_cl_current_node = nullptr;
            return GGML_STATUS_FAILED;
        }
    }

    kggml_cl_current_node = nullptr;
    return GGML_STATUS_SUCCESS;
}"
        "graph_compute_failed_status"
    )

    # kggml #317: tensor transfers into the OpenCL backend are serialized, and an OpenCL error inside one throws
    # instead of aborting. stable-diffusion.cpp's ModelLoader::load_tensors() uploads weights from several threads;
    # set_tensor repacks quantized (Adreno) weights through function-level `static` scratch buffers and clSetKernelArg
    # on cl_kernel objects shared by every caller, none of it thread-safe, so concurrent repacks raced and
    # clCreateSubBuffer in transpose_2d() failed: CL_CHECK -> GGML_ASSERT(0) killed the app during model load.
    # kggml/backend_transfer.hpp (kggml-runtime/native/shared/include) holds one process-wide recursive mutex, taken by
    # set_tensor, get_tensor, clear and graph_compute (which share those kernels and statics). Inside set_tensor,
    # get_tensor and clear a failing CL_CHECK throws kggml::backend_transfer::backend_error (after logging the failed
    # call as before) through ggml_backend_tensor_set() / _get() to the caller; stable-diffusion.cpp's loader (patched,
    # kggml-diffusion/native/cmake/kggml-sd-patch.cmake) turns that into a failed GPU load, and the engine falls back
    # to the CPU. Everywhere else CL_CHECK still asserts.
    cmake_path(
        SET _kggml_transfer_header
        NORMALIZE
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../kggml-runtime/native/shared/include/kggml/backend_transfer.hpp"
    )
    if(NOT EXISTS "${_kggml_transfer_header}")
        message(FATAL_ERROR "kggml OpenCL patch (#317): missing ${_kggml_transfer_header}")
    endif()
    # A throwing CL_CHECK makes a failed scratch allocation recoverable, so ggml_cl_buffer::allocate must not keep
    # claiming the capacity of a buffer it failed to create (upstream sets `size` first): the next transfer of the same
    # size would skip the allocation and use a null buffer. Capacity is committed only once the buffer exists.
    _kggml_opencl_replace_once(_content
[=[        if (new_size > size) {
            size = new_size;
            if (buffer) {
                CL_CHECK(clReleaseMemObject(buffer));
            }
            cl_int err;
            CL_CHECK((buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, size, NULL, &err), err));
        }]=]
[=[        if (new_size > size) {
            // kggml #317: commit the capacity only after the buffer was created (CL_CHECK may throw).
            cl_mem old = buffer;
            buffer = nullptr;
            size = 0;
            if (old) {
                CL_CHECK(clReleaseMemObject(old));
            }
            cl_int err;
            CL_CHECK((buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, new_size, NULL, &err), err));
            size = new_size;
        }]=]
        "cl_buffer_allocate_commit"
    )
    _kggml_opencl_replace_once(_content
        "#define CL_CHECK(err)"
        "// kggml #317: serialized transfers; CL_CHECK throws inside them (kggml-ggml-opencl-patch.cmake).
#include \"${_kggml_transfer_header}\"

#define CL_CHECK(err)"
        "cl_check_include"
    )
    _kggml_opencl_replace_once(_content
        [=[            GGML_ASSERT(0);                                         \]=]
        [=[            if (kggml::backend_transfer::errors_throw()) {                    \
                kggml::backend_transfer::throw_error(                       \
                    "ggml_opencl", #err, (long) err_, __FILE__, __LINE__);  \
            }                                                               \
            GGML_ASSERT(0);                                         \]=]
        "cl_check_throw"
    )
    _kggml_opencl_replace_once(_content
[=[static void ggml_backend_opencl_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
]=]
[=[static void ggml_backend_opencl_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(true); // kggml #317: serialized, errors throw
]=]
        "set_tensor_transfer_scope"
    )
    _kggml_opencl_replace_once(_content
[=[static void ggml_backend_opencl_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
]=]
[=[static void ggml_backend_opencl_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(true); // kggml #317: serialized, errors throw
]=]
        "get_tensor_transfer_scope"
    )
    _kggml_opencl_replace_once(_content
[=[static void ggml_backend_opencl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
]=]
[=[static void ggml_backend_opencl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(true); // kggml #317: serialized, errors throw
]=]
        "clear_transfer_scope"
    )

    # kggml #564: engines on several threads also share what the scopes above do not cover: ggml_cl_init() creates the
    # device's one backend context on first use, alloc_buffer compiles its kernels, supports_op compiles the argmax /
    # argsort kernels (and reads the others), and creating and freeing a ggml_backend_t counts references without an
    # atomic, the last free releasing the image pools. Two engines that load or close at the same time raced there. They
    # now hold the same mutex; errors still abort there (or throw inside a transfer, as before). The mutex is taken
    # after ggml_backend_opencl_reg()'s own one, never before it. Tested on a stub OpenCL library with
    # ThreadSanitizer: kggml-runtime/native/tests/opencl/.
    _kggml_opencl_replace_once(_content
"static ggml_backend_opencl_context * ggml_cl_init(ggml_backend_dev_t dev) {
"
"static ggml_backend_opencl_context * ggml_cl_init(ggml_backend_dev_t dev) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: created once
"
        "cl_init_scope"
    )
    _kggml_opencl_replace_once(_content
"static void ggml_cl_free(ggml_backend_t backend) {
"
"static void ggml_cl_free(ggml_backend_t backend) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: ref_count, image pools
"
        "cl_free_scope"
    )
    _kggml_opencl_replace_once(_content
"static ggml_backend_buffer_t ggml_backend_opencl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buffer_type, size_t size) {
"
"static ggml_backend_buffer_t ggml_backend_opencl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buffer_type, size_t size) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: compiles the kernels
"
        "alloc_buffer_scope"
    )
    _kggml_opencl_replace_once(_content
"ggml_backend_t ggml_backend_opencl_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0);
"
"ggml_backend_t ggml_backend_opencl_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0);
    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: ref_count
"
        "opencl_init_scope"
    )
    _kggml_opencl_replace_once(_content
"static ggml_backend_t ggml_backend_opencl_device_init(ggml_backend_dev_t dev, const char * params) {
"
"static ggml_backend_t ggml_backend_opencl_device_init(ggml_backend_dev_t dev, const char * params) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: ref_count
"
        "device_init_scope"
    )
    _kggml_opencl_replace_once(_content
"static bool ggml_backend_opencl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
"
"static bool ggml_backend_opencl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: compiles argmax / argsort
"
        "device_supports_op_scope"
    )
    # get_buffer_type rewrote the device's one buffer type on every call, while other threads read it through the pointer
    # an earlier call returned: write it once.
    _kggml_opencl_replace_once(_content
"    auto * dev_ctx = static_cast<ggml_backend_opencl_device_context *>(dev->context);

    dev_ctx->buffer_type = ggml_backend_buffer_type{"
"    const kggml::backend_transfer::transfer_scope kggml_transfer(false); // kggml #564: written once
    auto * dev_ctx = static_cast<ggml_backend_opencl_device_context *>(dev->context);
    if (dev_ctx->buffer_type.device != nullptr) {
        return &dev_ctx->buffer_type;
    }

    dev_ctx->buffer_type = ggml_backend_buffer_type{"
        "device_get_buffer_type_once"
    )

    # Upstream releases the context but never the ggml_backend_t itself (the other ggml backends delete it): a small leak
    # per engine, found by that test.
    _kggml_opencl_replace_once(_content
"static void ggml_backend_opencl_free(ggml_backend_t backend) {
    ggml_cl_free(backend);
"
"static void ggml_backend_opencl_free(ggml_backend_t backend) {
    ggml_cl_free(backend);
    delete backend; // kggml #564: leaked upstream
"
        "opencl_free_delete"
    )

    # The callbacks without a scope were checked one by one for #564: they read what ggml_cl_init() or the device probe
    # wrote once, change only the caller's own buffer, or make OpenCL calls without a kernel. Upstream leaves the others
    # NULL. A ggml bump that fills one in or adds one fails here until it is checked too.
    _kggml_opencl_expect_once("${_content}"
[=[static ggml_backend_i ggml_backend_opencl_i = {
    /* .get_name                = */ ggml_backend_opencl_name,
    /* .free                    = */ ggml_backend_opencl_free,
    /* .set_tensor_async        = */ NULL,  /* ggml_backend_opencl_set_tensor_async */
    /* .get_tensor_async        = */ NULL,  /* ggml_backend_opencl_get_tensor_async */
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  /* ggml_backend_opencl_cpy_tensor_async */
    /* .synchronize             = */ ggml_backend_opencl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_opencl_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};]=]
        "backend_callbacks"
    )
    _kggml_opencl_expect_once("${_content}"
[=[static ggml_backend_buffer_i ggml_backend_opencl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_opencl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_opencl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_opencl_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_opencl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_opencl_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_opencl_buffer_clear,
    /* .reset           = */ ggml_backend_opencl_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};]=]
        "buffer_callbacks"
    )
    _kggml_opencl_expect_once("${_content}"
[=[static ggml_backend_buffer_type_i ggml_backend_opencl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_opencl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_opencl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_opencl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_opencl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_opencl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};]=]
        "buffer_type_callbacks"
    )
    _kggml_opencl_expect_once("${_content}"
[=[struct ggml_backend_device_i ggml_backend_opencl_device_i = {
    /* .get_name             = */ ggml_backend_opencl_device_get_name,
    /* .get_description      = */ ggml_backend_opencl_device_get_description,
    /* .get_memory           = */ ggml_backend_opencl_device_get_memory,
    /* .get_type             = */ ggml_backend_opencl_device_get_type,
    /* .get_props            = */ ggml_backend_opencl_device_get_props,
    /* .init_backend         = */ ggml_backend_opencl_device_init,
    /* .get_buffer_type      = */ ggml_backend_opencl_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_opencl_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_opencl_device_supports_op,
    /* .supports_buft        = */ ggml_backend_opencl_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};]=]
        "device_callbacks"
    )
    _kggml_opencl_expect_once("${_content}"
[=[static struct ggml_backend_reg_i ggml_backend_opencl_reg_i = {
    /* .get_name         = */ ggml_backend_opencl_reg_get_name,
    /* .device_count     = */ ggml_backend_opencl_reg_device_count,
    /* .device_get       = */ ggml_backend_opencl_reg_device_get,
    /* .get_proc_address = */ NULL,
};]=]
        "registry_callbacks"
    )

    # #343: the Adreno KQ GQA image kernels kernel_mul_mat_f16_f32_l4_x8_gqa4_img (GQA ratio 8) and
    # kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img (ratio 4) compute garbage for single-token decode KQ products with head
    # dim 128 on an Adreno 730 (test-backend-ops MUL_MAT f16/bf16, k=128, n=1, nr=4/8; error ~1.0). Both are now off
    # unless GGML_OPENCL_MM_KQ_GQA_IMG / GGML_OPENCL_MM_KQ_GQA_R4_IMG is set to a value not starting with '0'; the
    # matmul then takes the generic path. Kggml never calls setenv: the environment is process-wide and ggml caches
    # the values in function statics. Drop this once upstream fixes the kernels.
    _kggml_opencl_replace_once(_content
        [=[static const bool mm_kq_gqa_img_on = (mm_kq_gqa_img_env == nullptr || mm_kq_gqa_img_env[0] != '0');]=]
        [=[static const bool mm_kq_gqa_img_on = (mm_kq_gqa_img_env != nullptr && mm_kq_gqa_img_env[0] != '0'); // kggml #343: off by default]=]
        "mm_kq_gqa_img_default_off"
    )
    _kggml_opencl_replace_once(_content
        [=[static const bool mm_kq_gqa_r4_img_on = (mm_kq_gqa_r4_img_env == nullptr || mm_kq_gqa_r4_img_env[0] != '0');]=]
        [=[static const bool mm_kq_gqa_r4_img_on = (mm_kq_gqa_r4_img_env != nullptr && mm_kq_gqa_r4_img_env[0] != '0'); // kggml #343: off by default]=]
        "mm_kq_gqa_r4_img_default_off"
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
