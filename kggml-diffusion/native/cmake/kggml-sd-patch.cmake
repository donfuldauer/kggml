# Kggml patch of the pinned stable-diffusion.cpp, applied to copies in the build tree; the submodule itself is never
# modified (same approach as kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake).
#
# #238: a text-encoder, UNet or VAE graph whose compute fails (e.g. ggml's OpenCL backend rejecting an op it has no
# kernel for, which the patched backend reports as GGML_STATUS_FAILED instead of aborting) makes the runner return an
# empty tensor. The denoising loop and the VAE decode already return failure on an empty result, but the conditioners
# (src/conditioner.hpp) and three call sites in src/stable-diffusion.cpp `GGML_ASSERT(!result.empty())`, which kills
# the process. Each of those asserts now throws std::runtime_error instead; kggml_diffusion_generate() catches it
# (run_generation) and reports KGGML_STATUS_NATIVE_FAILURE. Unwinding through stable-diffusion.cpp is already how an
# abort is delivered (AbortSignal), and every non-empty result behaves exactly as before.
#
# Only src/stable-diffusion.cpp reaches conditioner.hpp (directly and through diffusion_model.hpp -> hidream_o1.hpp),
# and every one of those includes is quoted, so it resolves relative to the including file first. The patched
# conditioner.hpp is therefore written next to verbatim copies of stable-diffusion.cpp, diffusion_model.hpp and
# hidream_o1.hpp; CMakeLists.txt compiles that stable-diffusion.cpp instead of the submodule's, and every other quoted
# include falls through to the submodule's src/ include directory.
#
# #276: Kggml's tensor-buffer allocation (src/tensor_alloc.hpp) throws when a GPU (or the CPU) refuses a buffer, and
# that can happen inside StableDiffusionGGML::init(). new_sd_ctx() only cleans up when init() returns false, so a throw
# would leak the half-built context with every buffer it already allocated (on the GPU, the memory a CPU fallback then
# lacks). The patched new_sd_ctx() frees the context and rethrows; kggml_diffusion_context_create() maps the error.
# init() itself also holds a raw ggml_init() context (alphas_cumprod, 10 MiB) that it frees only on its own return
# paths; a guard declared right after it frees it when init() is left by an exception (LeakSanitizer, nightly CI).
#
# #304: stable-diffusion.cpp rounds a generation request up to a "spatial multiple" (align_image_size(): the VAE scale
# factor times the diffusion model's down factor, 64 for SD 1.x / 2.x / XL) and only logs a warning, so a size that is
# a multiple of 8 but not of that one came back larger than requested, after the whole generation. sd_ctx_t is opaque
# in the public header, so kggml_sd_spatial_multiple() is appended to the patched copy (declared in src/sd_spatial.hpp,
# hidden visibility); kggml_diffusion_context_get_info() reports it and kggml_diffusion_generate() rejects other sizes
# before any stable-diffusion.cpp call. Configuring fails when the accessors it calls or align_image_size() are gone.
#
# Every pattern must match the expected number of times: if a stable-diffusion.cpp bump changes these files,
# configuring fails here instead of silently shipping an unpatched library.
#
# Use from CMake:   kggml_patch_stable_diffusion(<stable-diffusion.cpp src dir> <output dir>)
# Or as a script:   cmake -DKGGML_SD_SRC_DIR=<src dir> -DKGGML_SD_OUT_DIR=<output dir> -P kggml-sd-patch.cmake

# Writes `content` to `path` only when it changed, so reconfiguring does not force a rebuild.
function(_kggml_sd_write_if_changed path content)
    set(_existing "")
    if(EXISTS "${path}")
        file(READ "${path}" _existing)
    endif()
    if(NOT _existing STREQUAL content)
        file(WRITE "${path}" "${content}")
    endif()
endfunction()

# Replaces every `GGML_ASSERT(!<name>.empty());` in `content_var` with a throw; fails unless there are `expected`.
function(_kggml_sd_assert_to_throw content_var expected label)
    set(_pattern "GGML_ASSERT\\(!([A-Za-z_0-9]+)\\.empty\\(\\)\\);")
    # Counted without the trailing `;`, which would split the match list.
    string(REGEX MATCHALL "GGML_ASSERT\\(![A-Za-z_0-9]+\\.empty\\(\\)\\)" _matches "${${content_var}}")
    list(LENGTH _matches _count)
    if(NOT _count EQUAL expected)
        message(
            FATAL_ERROR
            "kggml stable-diffusion.cpp patch (#238): ${label} has ${_count} `GGML_ASSERT(!x.empty())`, expected "
            "${expected}; stable-diffusion.cpp changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
        )
    endif()
    string(
        REGEX REPLACE "${_pattern}"
        "if (\\1.empty()) { throw std::runtime_error(\"kggml #238: ${label}: '\\1' is empty (a graph compute failed)\"); }"
        _patched
        "${${content_var}}"
    )
    set(${content_var}
        "// kggml #238: patched copy (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include <stdexcept>
${_patched}"
        PARENT_SCOPE
    )
endfunction()

# #276: makes new_sd_ctx() free the context when StableDiffusionGGML::init() throws, then rethrow.
function(_kggml_sd_free_on_init_throw content_var)
    set(_needle "    if (!sd_ctx->sd->init(sd_ctx_params)) {")
    set(_replacement
        "    bool kggml_init_ok = false;
    try {
        kggml_init_ok = sd_ctx->sd->init(sd_ctx_params);
    } catch (...) {
        // kggml #276: e.g. a tensor buffer the backend refused (src/tensor_alloc.hpp); free what was built.
        delete sd_ctx->sd;
        sd_ctx->sd = nullptr;
        free(sd_ctx);
        throw;
    }
    if (!kggml_init_ok) {"
    )
    string(LENGTH "${${content_var}}" _before)
    string(REPLACE "${_needle}" "" _without "${${content_var}}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${_needle}" _needle_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_needle_length}")
    if(NOT _count EQUAL 1)
        message(
            FATAL_ERROR
            "kggml stable-diffusion.cpp patch (#276): stable-diffusion.cpp has ${_count} `sd_ctx->sd->init()` calls in "
            "new_sd_ctx(), expected 1; stable-diffusion.cpp changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
        )
    endif()
    string(REPLACE "${_needle}" "${_replacement}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

# #276: frees init()'s local ggml context when an exception leaves init(). Every upstream `ggml_free(ctx)` in init()
# is immediately followed by a return, so the guard (which acts only while an exception unwinds) never double-frees.
function(_kggml_sd_free_init_ctx_on_throw content_var)
    set(_needle
        "        ggml_context* ctx = ggml_init(params);  // for  alphas_cumprod and is_using_v_parameterization check\n"
    )
    set(_replacement
        "${_needle}        // kggml #276: free ctx if a tensor-buffer allocation (src/tensor_alloc.hpp) throws out of init().
        struct KggmlFreeCtxOnThrow {
            ggml_context*& ctx;
            int uncaught = std::uncaught_exceptions();
            ~KggmlFreeCtxOnThrow() {
                if (std::uncaught_exceptions() > uncaught) {
                    ggml_free(ctx);
                }
            }
        } kggml_free_ctx_on_throw{ctx};
"
    )
    string(LENGTH "${${content_var}}" _before)
    string(REPLACE "${_needle}" "" _without "${${content_var}}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${_needle}" _needle_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_needle_length}")
    if(NOT _count EQUAL 1)
        message(
            FATAL_ERROR
            "kggml stable-diffusion.cpp patch (#276): stable-diffusion.cpp has ${_count} `ggml_init()` contexts for "
            "alphas_cumprod in init(), expected 1; stable-diffusion.cpp changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
        )
    endif()
    string(REPLACE "${_needle}" "${_replacement}" _patched "${${content_var}}")
    set(${content_var} "#include <exception>\n${_patched}" PARENT_SCOPE)
endfunction()

# #304: appends kggml_sd_spatial_multiple() (src/sd_spatial.hpp); fails unless the accessors it relies on still exist.
function(_kggml_sd_append_spatial_multiple content_var)
    foreach(_needle "int get_vae_scale_factor() {" "int get_diffusion_model_down_factor() {" "void align_image_size(")
        string(FIND "${${content_var}}" "${_needle}" _position)
        if(_position EQUAL -1)
            message(
                FATAL_ERROR
                "kggml stable-diffusion.cpp patch (#304): stable-diffusion.cpp no longer contains `${_needle}`; "
                "stable-diffusion.cpp changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
            )
        endif()
    endforeach()
    cmake_path(SET _kggml_sd_spatial_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_spatial.hpp")
    set(${content_var}
        "${${content_var}}
// Appended by kggml-sd-patch.cmake (#304): the size multiple align_image_size() rounds a request up to.
#include \"${_kggml_sd_spatial_header}\"
int kggml_sd_spatial_multiple(const sd_ctx_t* sd_ctx) {
    if (sd_ctx == nullptr || sd_ctx->sd == nullptr) {
        return 0;
    }
    return sd_ctx->sd->get_vae_scale_factor() * sd_ctx->sd->get_diffusion_model_down_factor();
}
"
        PARENT_SCOPE
    )
endfunction()

function(kggml_patch_stable_diffusion src_dir out_dir)
    file(MAKE_DIRECTORY "${out_dir}")

    file(READ "${src_dir}/conditioner.hpp" _conditioner)
    _kggml_sd_assert_to_throw(_conditioner 15 "conditioner.hpp")
    _kggml_sd_write_if_changed("${out_dir}/conditioner.hpp" "${_conditioner}")

    file(READ "${src_dir}/stable-diffusion.cpp" _sd)
    _kggml_sd_assert_to_throw(_sd 3 "stable-diffusion.cpp")
    _kggml_sd_free_on_init_throw(_sd)
    _kggml_sd_free_init_ctx_on_throw(_sd)
    _kggml_sd_append_spatial_multiple(_sd)
    _kggml_sd_write_if_changed("${out_dir}/stable-diffusion.cpp" "${_sd}")

    # Verbatim copies, so their quoted `#include "conditioner.hpp"` / `"hidream_o1.hpp"` resolve to this directory.
    foreach(_header diffusion_model.hpp hidream_o1.hpp)
        file(READ "${src_dir}/${_header}" _content)
        _kggml_sd_write_if_changed("${out_dir}/${_header}" "${_content}")
    endforeach()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_SD_SRC_DIR OR NOT DEFINED KGGML_SD_OUT_DIR)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_SD_SRC_DIR=<src dir> -DKGGML_SD_OUT_DIR=<out dir> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_stable_diffusion("${KGGML_SD_SRC_DIR}" "${KGGML_SD_OUT_DIR}")
endif()
