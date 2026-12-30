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
# #317: ModelLoader::load_tensors() (src/model.cpp) uploads weights into GPU buffers from several worker threads, and a
# GPU backend may now throw from such an upload (the patched ggml-opencl reports an OpenCL error inside a transfer that
# way instead of aborting: kggml-runtime/native/shared/include/kggml/backend_transfer.hpp). An exception escaping a
# std::thread would std::terminate, so the patched copy of src/model.cpp uploads through
# kggml::diffusion::tensor_alloc::UploadFailures (src/tensor_alloc.hpp): a failing upload stops the workers like
# upstream's own read errors, and the loading thread rethrows it as UploadError after joining them. new_sd_ctx()
# (patched, #276) frees the context; kggml_diffusion_context_create() reports BACKEND_UNAVAILABLE and the engine may
# fall back to the CPU. Every upload that succeeds behaves exactly as before.
#
# #317: StableDiffusionGGML::init() also resets ggml's process-wide logger to ggml's stderr default before creating
# its backends, so every ggml log line of a model load (e.g. ggml-opencl's failed-call line) bypassed Kggml's logcat
# logger and reached logcat only through the asynchronous stderr pipe (#220), if at all. The patched copy keeps the
# logger the process has (kggml_diffusion_context_create() still restores it around new_sd_ctx()).
#
# #291: stable-diffusion.cpp reports denoising steps and VAE tiles (of a tiled encode or decode) through the same
# progress hook, with nothing telling them apart, and an image-to-image request encodes before it denoises. The patched
# copy opens a kggml_sd_phase_scope (src/sd_phase.hpp) as the first statement of
# StableDiffusionGGML::encode_to_vae_latents() and decode_first_stage(), so kggml_diffusion_progress_phase() can report
# KGGML_DIFFUSION_PHASE_VAE_ENCODE / _VAE_DECODE from inside the progress callback (denoising otherwise). The scope only
# sets a thread_local; every result is exactly as before. Configuring fails unless each function is found exactly once.
#
# #411: stable-diffusion.cpp GGML_ASSERTs (killing the process) when a LoRA delta does not have the element count of the
# weight it patches, e.g. an SDXL LoRA on an SD 1.5 model. A copy of src/lora.hpp throws kggml::diffusion::LoraMismatch
# (src/sd_lora.hpp) there instead, and src/sd_lora_check.inl is appended to the patched stable-diffusion.cpp:
# kggml_sd_check_lora() loads a LoRA on the CPU and builds (never computes) every delta against the model before a
# generation applies it, so kggml_diffusion_generate() reports a LoRA that does not fit as INVALID_ARGUMENT before any
# weight is touched; kggml_sd_merged_loras() reports what MERGE mode has merged (upstream's curr_lora_state), so a merged
# file that changed since cannot be "un-merged" with the wrong delta. StableDiffusionGGML::apply_loras() opens a
# kggml_sd_phase_scope with the internal kSdPhaseLoadingLoras phase (src/sd_phase.hpp): the model loader it runs reports
# progress through the generation's hook while its worker threads are joinable, and the progress dispatch ignores those
# points instead of reporting them as steps or throwing an abort through them. stable-diffusion.cpp includes "lora.hpp"
# (and pmid.hpp, which includes it too) with quotes, so the patched copy next to the patched stable-diffusion.cpp wins;
# pmid.hpp is copied verbatim for the same reason.
#
# LoRA merging (MERGE mode, StableDiffusionGGML::apply_loras_immediately() and LoraModel::apply()): upstream recorded what
# it merged only after merging every LoRA, skipped a LoRA it could not load and ignored a failed merge graph, so a failure
# left curr_lora_state and the weights out of step and later generations ran on wrong weights. The patched copies record
# each LoRA as it is merged, throw LoraMismatch for one that cannot be loaded and std::runtime_error for a failed graph,
# and keep kggml_lora_merge_incomplete set when the weights may hold part of a LoRA (kggml_sd_lora_merge_incomplete();
# kggml_diffusion_generate() retires the context). LoRAs whose weight did not change are skipped: upstream merged them
# again with a delta of 0. lora.hpp casts quantized tensors to F32 with ggml_cast() instead of ggml_ext_cast_f32(), whose
# ggml_mul_mat() with a quantized second operand aborts the process on the CPU backend (Vulkan keeps upstream's cast).
#
# kggml_sd_free_compute_buffers() (src/sd_compute_buffers.hpp) is appended to the patched stable-diffusion.cpp: a
# generation left by an exception (an abort) frees the compute buffers upstream frees only on its return paths.
#
# #410: stable-diffusion.cpp's live-preview hook (sd_set_preview_callback()) and its mode / denoised / noisy settings are
# process-wide, and its interval is never applied. The patched copy reads them from the generation running on the
# calling thread instead (src/sd_preview.hpp): prepare_sample_preview_context() takes kggml_sd_preview_callback() /
# kggml_sd_preview_mode(), each `sd_should_preview_denoised()` / `sd_should_preview_noisy()` test becomes
# kggml_sd_preview_due(step, ...) (which applies the interval before a preview is computed), and preview_image() opens a
# kggml_sd_preview_scope so the tiles of a preview's own VAE decode are not reported as progress. Upstream's
# tae_preview_only also registered the full VAE's tensors a second time under a "vae." prefix instead of the preview
# TAESD's under "tae.", so every such load failed ("tensor 'vae.…' not in model file"); the patched copy registers the
# preview TAESD's tensors, and its preview_image() decoded VAE previews with that TAESD too; the patched copy uses the
# full VAE for them. Without a preview request every result is exactly as before.
#
# #422: generate_image() samples batch_count images, decodes them all and returns them together, and its progress does not
# say which image it is working on. The patched copy calls kggml_sd_image_begin() (src/sd_batch.hpp) at the top of the
# sampling loop and of decode_image_outputs()'s decode loop, and hands each image to kggml_sd_image_ready() right after its
# decode when the generation has an image callback (the returned array then holds no pixels), so a batch delivers its
# images one by one and never holds more than one decoded image. Without an image callback every result is as before.
#
# #419: ControlNets (src/sd_control.hpp). control.hpp is patched too: its copy gets the ControlNet's width from
# kggml_sd_control_channels() (320; smaller in tests) and ends with src/sd_control.inl. init() builds the ControlNet from the
# file's own tensor map and throws ControlNetMismatch for one that does not fit the model; a failed ControlNet compute
# throws instead of silently continuing without the control image; the control image is VAE-encoded only for the models
# that read its latent. Upstream's preprocess_canny() (preprocessing.hpp, which only util.cpp includes) suppressed
# non-maxima along the edge instead of across it and dropped vertical edges from bright to dark, left the faintest
# gradients in its result, found edges in the rounding errors of a flat image, marked every pixel of a black one and kept
# a line 3 px from the right and bottom borders.
#
# #423: step caches (src/sd_cache.hpp). A cache mode that does not support the model only logs a warning upstream, and so
# does the number of steps a cache replaced. kggml_sd_cache_modes() is appended, so a request can be rejected first, and the
# sampler reports the replaced steps of each image to kggml_sd_steps_cached().
#
# #567: DiscreteScheduler::get_sigmas() counts its timesteps down to 0 in float, so for some step counts (22; also 20 where
# the compiler fuses the multiply and the subtraction, e.g. on ARM64) the last one lands just below 0 and
# CompVisDenoiser::t_to_sigma() read log_sigmas[-1]. The patched copy of denoiser.hpp clamps it to the table, as upstream
# does since. sample-cache.cpp and sample-cache.h, which include denoiser.hpp too, are copied verbatim next to it, so the
# whole library sees one definition (ucache.hpp and easycache.hpp come after it: include guard).
#
# #569: the same copy handles the step counts at the ends of the range. With 1 step GITSScheduler read before its table and
# KarrasScheduler / ExponentialScheduler divided by 0 (a NaN sigma); the fixes are upstream's. linear_interp() (AYS and
# GITS) limited only the last position to the reference range, but the ones before it are summed up in float and can pass
# the end too (from 8283 steps on x86_64), and then read past it: every position is limited.
#
# #524: util.cpp's Windows branch asks for file attributes and maps files through the ANSI versions of the Windows API, so a
# model under a path with non-ASCII characters is not found. The patched copy (kggml_sd_patch_utf8_paths(), also applied to
# :kggml-upscaler's) calls the wide versions; the std::ifstream uses of every source are handled by src/sd_utf8_paths.hpp.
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

# Replaces the single occurrence of `old` in `content_var` with `new`; fails unless it occurs exactly once.
function(_kggml_sd_replace_once content_var old new label)
    string(LENGTH "${${content_var}}" _before)
    string(REPLACE "${old}" "" _without "${${content_var}}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${old}" _old_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_old_length}")
    if(NOT _count EQUAL 1)
        message(
            FATAL_ERROR
            "kggml stable-diffusion.cpp patch (${label}): found ${_count} times, expected 1; stable-diffusion.cpp "
            "changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
        )
    endif()
    string(REPLACE "${old}" "${new}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

# #524: util.cpp's Windows file calls take UTF-8 names (kggml::utf8_path(), force-included by kggml-sd-shims.cmake).
function(kggml_sd_patch_utf8_paths content_var)
    set(_content "${${content_var}}")
    foreach(_name filename path)
        _kggml_sd_replace_once(_content
            "GetFileAttributesA(${_name}.c_str())"
            "GetFileAttributesW(kggml::utf8_path(${_name}).c_str())"
            "#524 GetFileAttributesA(${_name})"
        )
    endforeach()
    _kggml_sd_replace_once(_content
        "CreateFileA(\n        filename.c_str(),"
        "CreateFileW(\n        kggml::utf8_path(filename).c_str(),"
        "#524 CreateFileA"
    )
    set(${content_var} "${_content}" PARENT_SCOPE)
endfunction()

# #317: ModelLoader::load_tensors() uploads through UploadFailures and rethrows a failed upload after the join.
function(_kggml_sd_patch_model_loader content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
[=[        std::atomic<bool> failed(false);
]=]
[=[        std::atomic<bool> failed(false);
        // kggml #317: keeps the first GPU upload a worker failed; rethrown after the join.
        ::kggml::diffusion::tensor_alloc::UploadFailures kggml_upload_failures;
]=]
        "#317 load_tensors failed flag"
    )
    _kggml_sd_replace_once(_content
[=[                        ggml_backend_tensor_set(dst_tensor, convert_buf, 0, ggml_nbytes(dst_tensor));
]=]
[=[                        if (!kggml_upload_failures.set_tensor(dst_tensor, convert_buf, 0, ggml_nbytes(dst_tensor))) {
                            failed = true; // kggml #317: stop every worker, like a read error
                            break;
                        }
]=]
        "#317 load_tensors GPU upload"
    )
    _kggml_sd_replace_once(_content
[=[        for (auto& w : workers) {
            w.join();
        }
]=]
[=[        for (auto& w : workers) {
            w.join();
        }
        kggml_upload_failures.rethrow_first(); // kggml #317
]=]
        "#317 load_tensors worker join"
    )
    set(${content_var}
        "// kggml #317: patched copy (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)\n${_content}"
        PARENT_SCOPE
    )
endfunction()

# Replaces each of the `expected` occurrences of `old` in `content_var` with `new`; fails on any other count.
function(
    _kggml_sd_replace_n
    content_var
    old
    new
    expected
    label
)
    string(LENGTH "${${content_var}}" _before)
    string(REPLACE "${old}" "" _without "${${content_var}}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${old}" _old_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_old_length}")
    if(NOT _count EQUAL expected)
        message(
            FATAL_ERROR
            "kggml stable-diffusion.cpp patch (${label}): found ${_count} times, expected ${expected}; "
            "stable-diffusion.cpp changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
        )
    endif()
    string(REPLACE "${old}" "${new}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

# #410: routes the live-preview hook per thread (src/sd_preview.hpp) and fixes tae_preview_only's tensor registration.
function(_kggml_sd_patch_previews content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
[=[        return SamplePreviewContext{sd_get_preview_callback(),
                                    sd_get_preview_callback_data(),
                                    sd_get_preview_mode()};
]=]
[=[        return SamplePreviewContext{kggml_sd_preview_callback(), nullptr, kggml_sd_preview_mode()};  // kggml #410
]=]
        "#410 prepare_sample_preview_context"
    )
    _kggml_sd_replace_n(_content
        "if (sd_should_preview_denoised() && preview.callback != nullptr) {"
        "if (kggml_sd_preview_due(step, false) && preview.callback != nullptr) {  // kggml #410"
        2
        "#410 denoised preview test"
    )
    _kggml_sd_replace_once(_content
        "if (sd_should_preview_noisy() && preview.callback != nullptr) {"
        "if (kggml_sd_preview_due(step, true) && preview.callback != nullptr) {  // kggml #410"
        "#410 noisy preview test"
    )
    _kggml_sd_replace_once(_content
        "                       bool is_noisy) {\n        if (preview_mode == PREVIEW_PROJ) {\n"
        "                       bool is_noisy) {\n        kggml_sd_preview_scope kggml_preview;  // kggml #410\n        if (preview_mode == PREVIEW_PROJ) {\n"
        "#410 preview_image scope"
    )
    _kggml_sd_replace_once(_content
        [=[get_param_tensors_p(first_stage_model, vae_mmap, "vae");]=]
        [=[get_param_tensors_p(preview_vae, vae_mmap, "tae");  // kggml #410: upstream registered the VAE again]=]
        "#410 tae_preview_only tensors"
    )
    _kggml_sd_replace_once(_content
        "            if (preview_vae) {\n                vae_latents = preview_vae->diffusion_to_vae_latents(latents);\n"
        "            if (preview_vae && preview_mode == PREVIEW_TAE) {  // kggml #410: VAE previews use the full VAE\n                vae_latents = preview_vae->diffusion_to_vae_latents(latents);\n"
        "#410 preview decoder selection"
    )
    cmake_path(SET _kggml_sd_preview_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_preview.hpp")
    set(${content_var}
        "// kggml #410: per-thread live previews (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include \"${_kggml_sd_preview_header}\"
${_content}"
        PARENT_SCOPE
    )
endfunction()

# #422: tells the generation which image of a batch is worked on, and hands each decoded image over right away.
function(_kggml_sd_patch_batch content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
[=[        LOG_INFO("generating image: %i/%i - seed %" PRId64, b + 1, request.batch_count, cur_seed);
]=]
[=[        LOG_INFO("generating image: %i/%i - seed %" PRId64, b + 1, request.batch_count, cur_seed);
        kggml_sd_image_begin(b);  // kggml #422
]=]
        "#422 batch sampling loop"
    )
    _kggml_sd_replace_once(_content
[=[        sd::Tensor<float> image = sd_ctx->sd->decode_first_stage(final_latents[i]);
]=]
[=[        kggml_sd_image_begin(static_cast<int>(i));  // kggml #422
        sd::Tensor<float> image = sd_ctx->sd->decode_first_stage(final_latents[i]);
]=]
        "#422 batch decode loop"
    )
    _kggml_sd_replace_once(_content
[=[        decoded_images.push_back(std::move(image));
        int64_t t2 = ggml_time_ms();
]=]
[=[        if (kggml_sd_wants_images()) {  // kggml #422: delivered now, not collected
            kggml_sd_image_ready(static_cast<int>(i), tensor_to_sd_image(image));
        } else {
            decoded_images.push_back(std::move(image));
        }
        int64_t t2 = ggml_time_ms();
]=]
        "#422 decoded image hand-over"
    )
    cmake_path(SET _kggml_sd_batch_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_batch.hpp")
    set(${content_var}
        "// kggml #422: batches (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include \"${_kggml_sd_batch_header}\"
${_content}"
        PARENT_SCOPE
    )
endfunction()

# #423: reports the steps a cache replaced, sends the noisy previews of the steps SPECTRUM predicts (upstream returns before
# its noisy preview), and appends kggml_sd_cache_modes().
function(_kggml_sd_patch_cache content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
        "        sd_sample::log_sample_cache_summary(cache_runtime, steps);\n"
        "        sd_sample::log_sample_cache_summary(cache_runtime, steps);
        kggml_sd_steps_cached(cache_runtime.easycache.total_steps_skipped + cache_runtime.ucache.total_steps_skipped +
                              cache_runtime.cachedit.total_steps_skipped +
                              cache_runtime.spectrum.total_steps_skipped);  // kggml #423\n"
        "#423 cached steps"
    )
    _kggml_sd_replace_once(_content
[=[                    cache_runtime.spectrum.predict(&denoised);
]=]
[=[                    if (kggml_sd_preview_due(step, true) && preview.callback != nullptr) {  // kggml #423
                        preview_image(step, noised_input, version, preview.mode, preview.callback, preview.data, true);
                    }
                    cache_runtime.spectrum.predict(&denoised);
]=]
        "#423 noisy preview of a predicted step"
    )
    cmake_path(SET _kggml_sd_cache_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_cache.hpp")
    set(${content_var}
        "// kggml #423: step caches (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include \"${_kggml_sd_cache_header}\"
${_content}
// Appended by kggml-sd-patch.cmake (#423): the conditions of the init_*_runtime() functions in sample-cache.cpp.
int32_t kggml_sd_cache_modes(const sd_ctx_t* sd_ctx) noexcept {
    if (sd_ctx == nullptr || sd_ctx->sd == nullptr) {
        return 0;
    }
    if (sd_version_is_unet(sd_ctx->sd->version)) {
        return (1 << SD_CACHE_UCACHE) | (1 << SD_CACHE_SPECTRUM);
    }
    if (sd_version_is_dit(sd_ctx->sd->version)) {
        return (1 << SD_CACHE_EASYCACHE) | (1 << SD_CACHE_DBCACHE) | (1 << SD_CACHE_SPECTRUM);
    }
    return 0;
}
"
        PARENT_SCOPE
    )
endfunction()

# #567, #569: keeps the sampling schedules inside their tables and finite for every step count.
function(_kggml_sd_patch_denoiser content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
        "        int low_idx     = static_cast<int>(std::floor(t));\n"
        "        t               = std::max(0.0f, std::min(t, static_cast<float>(TIMESTEPS - 1)));  // kggml #567
        int low_idx     = static_cast<int>(std::floor(t));\n"
        "#567 t_to_sigma clamp"
    )
    _kggml_sd_replace_once(_content
        "(log_sigma_max - log_sigma_min) / (n - 1);"
        "(log_sigma_max - log_sigma_min) / std::max((float)n - 1.f, 1.f);  // kggml #569"
        "#569 exponential schedule"
    )
    _kggml_sd_replace_once(_content
        "(float)i / ((float)n - 1.f) * (min_inv_rho - max_inv_rho)"
        "(float)i / std::max((float)n - 1.f, 1.f) * (min_inv_rho - max_inv_rho)"
        "#569 Karras schedule"
    )
    _kggml_sd_replace_once(_content
        "        if (n <= 20) {
            sigmas = (selected_noise)[n - 2];\n"
        "        if (n == 1) {  // kggml #569: the tables start at two steps
            sigmas = {selected_noise.front().front(), 0.0f};
        } else if (n <= 20) {
            sigmas = (selected_noise)[n - 2];\n"
        "#569 GITS schedule"
    )
    _kggml_sd_replace_once(_content
        "        new_x.back() = ref_x.back();
    }\n"
        "        new_x.back() = ref_x.back();
    }
    for (float& x : new_x) {  // kggml #569
        x = std::max(ref_x.front(), std::min(x, ref_x.back()));
    }\n"
        "#569 interpolation range"
    )
    set(${content_var} "${_content}" PARENT_SCOPE)
endfunction()

# #291: opens a VAE phase scope at the start of encode_to_vae_latents() and decode_first_stage().
function(_kggml_sd_patch_phases content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
        "    sd::Tensor<float> encode_to_vae_latents(const sd::Tensor<float>& x) {\n"
        "    sd::Tensor<float> encode_to_vae_latents(const sd::Tensor<float>& x) {\n        kggml_sd_phase_scope kggml_phase(KGGML_DIFFUSION_PHASE_VAE_ENCODE);  // kggml #291\n"
        "#291 encode_to_vae_latents phase"
    )
    _kggml_sd_replace_once(_content
        "    void apply_loras(const sd_lora_t* loras, uint32_t lora_count) {\n"
        "    void apply_loras(const sd_lora_t* loras, uint32_t lora_count) {\n        kggml_sd_phase_scope kggml_phase(kggml::diffusion::kSdPhaseLoadingLoras);  // kggml #411\n"
        "#411 apply_loras loading phase"
    )
    _kggml_sd_replace_once(_content
        "    sd::Tensor<float> decode_first_stage(const sd::Tensor<float>& x, bool decode_video = false) {\n"
        "    sd::Tensor<float> decode_first_stage(const sd::Tensor<float>& x, bool decode_video = false) {\n        kggml_sd_phase_scope kggml_phase(KGGML_DIFFUSION_PHASE_VAE_DECODE);  // kggml #291\n"
        "#291 decode_first_stage phase"
    )
    cmake_path(SET _kggml_sd_phase_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_phase.hpp")
    set(${content_var}
        "// kggml #291: VAE phase scopes (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include \"${_kggml_sd_phase_header}\"
${_content}"
        PARENT_SCOPE
    )
endfunction()

# #411: a LoRA delta with the wrong element count throws LoraMismatch instead of GGML_ASSERTing.
function(_kggml_sd_patch_lora content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
        "            GGML_ASSERT(ggml_nelements(diff) == ggml_nelements(model_tensor));\n"
        "            if (ggml_nelements(diff) != ggml_nelements(model_tensor)) {  // kggml #411
                throw kggml::diffusion::LoraMismatch(\"the delta for '\" + model_tensor_name + \"' has \" +
                                                     std::to_string(ggml_nelements(diff)) + \" elements, the weight \" +
                                                     std::to_string(ggml_nelements(model_tensor)));
            }\n"
        "#411 lora.hpp delta size assert"
    )
    _kggml_sd_replace_once(_content
[=[        dry_run = false;
        model_loader.load_tensors(on_new_tensor_cb, n_threads);
]=]
[=[        dry_run = false;
        if (!model_loader.load_tensors(on_new_tensor_cb, n_threads)) {  // kggml: upstream used the partly read LoRA
            return false;
        }
]=]
        "LoRA load failure"
    )
    _kggml_sd_replace_once(_content
[=[        GGMLRunner::compute<float>(get_graph, n_threads, false, true);
]=]
[=[        if (!GGMLRunner::compute<float>(get_graph, n_threads, false, true).has_value()) {  // kggml: upstream ignored it
            throw std::runtime_error("merging LoRA '" + file_path + "' into the model's weights failed (a graph compute failed)");
        }
]=]
        "LoRA merge compute failure"
    )
    # Every cast of a LoRA or model tensor goes through kggml_sd_cast_f32(), defined after ggml_extend.hpp below.
    _kggml_sd_replace_n(_content "ggml_ext_cast_f32(" "kggml_sd_cast_f32(" 18 "LoRA casts to F32")
    _kggml_sd_replace_once(_content
[=[#include "ggml_extend.hpp"
]=]
[=[#include "ggml_extend.hpp"

// kggml: ggml_ext_cast_f32() for quantized tensors too; its ggml_mul_mat() aborts the process on the CPU backend there.
inline ggml_tensor* kggml_sd_cast_f32(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* a) {
    if (ggml_is_quantized(a->type) && !sd_backend_is(backend, "Vulkan")) {
        return ggml_cast(ctx, a, GGML_TYPE_F32);
    }
    return ggml_ext_cast_f32(ctx, backend, a);
}
]=]
        "LoRA cast helper"
    )
    cmake_path(SET _kggml_sd_lora_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_lora.hpp")
    set(${content_var}
        "// kggml #411: patched copy (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include \"${_kggml_sd_lora_header}\"
#include <stdexcept>
#include <string>
${_content}"
        PARENT_SCOPE
    )
endfunction()

# #419: the ControlNet's width, and the loading helpers at the end of control.hpp.
function(_kggml_sd_patch_control_net content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
        "    int model_channels  = 320;\n"
        "    int model_channels  = kggml_sd_control_channels();  // kggml #419\n"
        "#419 control.hpp model_channels"
    )
    cmake_path(SET _kggml_sd_control NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_control")
    _kggml_sd_replace_once(_content
        "#endif  // __CONTROL_HPP__"
        "#include \"${_kggml_sd_control}.inl\"  // kggml #419\n\n#endif  // __CONTROL_HPP__"
        "#419 control.hpp end"
    )
    set(${content_var}
        "// kggml #419: patched copy (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)
#include \"${_kggml_sd_control}.hpp\"
${_content}"
        PARENT_SCOPE
    )
endfunction()

# #419: init() loads a ControlNet that fits the model or throws, and a failed ControlNet compute throws.
function(_kggml_sd_patch_control content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
[=[                control_net = std::make_shared<ControlNet>(backend_for(SDBackendModule::CONTROL_NET),
                                                           params_backend_for(SDBackendModule::CONTROL_NET),
                                                           tensor_storage_map,
                                                           version);
]=]
[=[                control_net = kggml_sd_create_control_net(backend_for(SDBackendModule::CONTROL_NET),  // kggml #419
                                                          params_backend_for(SDBackendModule::CONTROL_NET),
                                                          sd_ctx_params->control_net_path,
                                                          version);
]=]
        "#419 ControlNet creation"
    )
    _kggml_sd_replace_once(_content
[=[                if (!control_net->load_from_file(SAFE_STR(sd_ctx_params->control_net_path), n_threads)) {
                    ggml_free(ctx);
                    return false;
                }
]=]
[=[                kggml_sd_load_control_net(*control_net, sd_ctx_params->control_net_path, n_threads);  // kggml #419
]=]
        "#419 ControlNet loading"
    )
    _kggml_sd_replace_once(_content
[=[            LOG_ERROR("controlnet compute failed");
            return;
]=]
[=[            throw std::runtime_error("the ControlNet failed (a graph compute failed)");  // kggml #419
]=]
        "#419 ControlNet compute failure"
    )
    _kggml_sd_replace_once(_content
        "    if (!control_image_tensor.empty() && !sd_ctx->sd->vae_decode_only) {\n"
        "    // kggml #419: only these models read control_latent.
    if (!control_image_tensor.empty() && !sd_ctx->sd->vae_decode_only &&
        (sd_version_is_control(sd_ctx->sd->version) || sd_ctx->sd->version == VERSION_FLEX_2)) {\n"
        "#419 control image VAE encode"
    )
    set(${content_var} "${_content}" PARENT_SCOPE)
endfunction()

# #419: corrects preprocess_canny()'s non-maximum suppression, thresholds and border.
function(_kggml_sd_patch_canny content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
[=[            if ((0 >= angle && angle < 22.5f) || (157.5f >= angle && angle <= 180.0f)) {
                q = preprocessing_get_4d(G, ix, iy + 1, 0, 0);
                r = preprocessing_get_4d(G, ix, iy - 1, 0, 0);
            } else if (22.5f >= angle && angle < 67.5f) {
                q = preprocessing_get_4d(G, ix + 1, iy - 1, 0, 0);
                r = preprocessing_get_4d(G, ix - 1, iy + 1, 0, 0);
            } else if (67.5f >= angle && angle < 112.5f) {
                q = preprocessing_get_4d(G, ix + 1, iy, 0, 0);
                r = preprocessing_get_4d(G, ix - 1, iy, 0, 0);
            } else if (112.5f >= angle && angle < 157.5f) {
                q = preprocessing_get_4d(G, ix - 1, iy - 1, 0, 0);
                r = preprocessing_get_4d(G, ix + 1, iy + 1, 0, 0);
            }
]=]
[=[            // kggml #419: the two neighbours across the edge; iY points up (kY), so 45 degrees is up and right.
            if (angle < 22.5f || angle >= 157.5f) {
                q = preprocessing_get_4d(G, ix + 1, iy, 0, 0);
                r = preprocessing_get_4d(G, ix - 1, iy, 0, 0);
            } else if (angle < 67.5f) {
                q = preprocessing_get_4d(G, ix + 1, iy - 1, 0, 0);
                r = preprocessing_get_4d(G, ix - 1, iy + 1, 0, 0);
            } else if (angle < 112.5f) {
                q = preprocessing_get_4d(G, ix, iy + 1, 0, 0);
                r = preprocessing_get_4d(G, ix, iy - 1, 0, 0);
            } else {
                q = preprocessing_get_4d(G, ix - 1, iy - 1, 0, 0);
                r = preprocessing_get_4d(G, ix + 1, iy + 1, 0, 0);
            }
]=]
        "#419 Canny non-maximum suppression"
    )
    _kggml_sd_replace_once(_content
        "(cur >= q && cur >= r) ? cur : 0.0f"
        "(cur > q && cur >= r) ? cur : 0.0f"
        "#419 Canny plateau of two equal gradients"
    )
    _kggml_sd_replace_once(_content
[=[    normalize_tensor(&G);
    sd::Tensor<float> theta = tensor_arctan2(iX, iY);
]=]
[=[    // kggml #419: rounding errors must neither count as edges of a flat image nor decide between equal gradients
    // (they differ between CPUs). 1/1024 is a sixteenth of the gradient between two neighbouring 8-bit values.
    for (int64_t i = 0; i < G.numel(); ++i) {
        G[i] = std::round(G[i] * 1024.0f) / 1024.0f;
    }
    normalize_tensor(&G);
    sd::Tensor<float> theta = tensor_arctan2(iX, iY);
]=]
        "#419 Canny gradient rounding"
    )
    _kggml_sd_replace_once(_content
[=[        if (img_v >= ht) {
            (*img)[i] = strong;
        } else if (img_v <= ht && img_v >= lt) {
            (*img)[i] = weak;
        }
]=]
[=[        if (img_v <= 0.0f || img_v < lt) {  // kggml #419: upstream kept these gradients in the result
            (*img)[i] = 0.0f;
        } else {
            (*img)[i] = img_v >= ht ? strong : weak;
        }
]=]
        "#419 Canny thresholds"
    )
    _kggml_sd_replace_once(_content
        "if (!(ix >= 3 && ix <= img->shape()[0] - 3 && iy >= 3 && iy <= img->shape()[1] - 3)) {"
        "if (!(ix >= 3 && ix < img->shape()[0] - 3 && iy >= 3 && iy < img->shape()[1] - 3)) {  // kggml #419"
        "#419 Canny border"
    )
    _kggml_sd_replace_once(_content
[=[    for (int64_t iy = 1; iy < img->shape()[1] - 1; ++iy) {
        for (int64_t ix = 1; ix < img->shape()[0] - 1; ++ix) {
            float imd_v = preprocessing_get_4d(*img, ix, iy, 0, 0);
            if (imd_v == weak) {
                bool has_strong_neighbor =
                    preprocessing_get_4d(*img, ix + 1, iy - 1, 0, 0) == strong ||
                    preprocessing_get_4d(*img, ix + 1, iy, 0, 0) == strong ||
                    preprocessing_get_4d(*img, ix, iy - 1, 0, 0) == strong ||
                    preprocessing_get_4d(*img, ix, iy + 1, 0, 0) == strong ||
                    preprocessing_get_4d(*img, ix - 1, iy - 1, 0, 0) == strong ||
                    preprocessing_get_4d(*img, ix - 1, iy, 0, 0) == strong;
                preprocessing_set_4d(*img, has_strong_neighbor ? strong : 0.0f, ix, iy, 0, 0);
            }
        }
    }
]=]
[=[    // kggml #419: a weak pixel stays when a run of weak pixels links it to a strong one. Upstream's single pass dropped
    // the runs it met before their strong pixel. Strong pixels are never on the (cleared) border, so neighbours exist.
    std::vector<std::pair<int64_t, int64_t>> kggml_strong;
    for (int64_t iy = 0; iy < img->shape()[1]; ++iy) {
        for (int64_t ix = 0; ix < img->shape()[0]; ++ix) {
            if (preprocessing_get_4d(*img, ix, iy, 0, 0) == strong) {
                kggml_strong.emplace_back(ix, iy);
            }
        }
    }
    while (!kggml_strong.empty()) {
        const auto [sx, sy] = kggml_strong.back();
        kggml_strong.pop_back();
        for (int64_t iy = sy - 1; iy <= sy + 1; ++iy) {
            for (int64_t ix = sx - 1; ix <= sx + 1; ++ix) {
                if (preprocessing_get_4d(*img, ix, iy, 0, 0) == weak) {
                    preprocessing_set_4d(*img, strong, ix, iy, 0, 0);
                    kggml_strong.emplace_back(ix, iy);
                }
            }
        }
    }
    for (int64_t i = 0; i < img->numel(); ++i) {
        if ((*img)[i] == weak) {
            (*img)[i] = 0.0f;
        }
    }
]=]
        "#419 Canny hysteresis"
    )
    set(${content_var}
        "// kggml #419: patched copy (kggml-diffusion/native/cmake/kggml-sd-patch.cmake)\n${_content}"
        PARENT_SCOPE
    )
endfunction()

# Keeps curr_lora_state in step with the weights when merging LoRAs fails, and skips LoRAs that did not change.
function(_kggml_sd_patch_lora_merge content_var)
    set(_content "${${content_var}}")
    _kggml_sd_replace_once(_content
[=[    std::unordered_map<std::string, float> curr_lora_state;
]=]
[=[    std::unordered_map<std::string, float> curr_lora_state;
    // kggml: a LoRA merge failed after it may have changed weights (kggml_sd_lora_merge_incomplete()).
    bool kggml_lora_merge_incomplete = false;
]=]
        "LoRA merge state"
    )
    _kggml_sd_replace_once(_content
[=[        if (lora_state_diff.empty()) {
            return;
        }

        LOG_INFO("apply lora immediately");

        size_t rm = lora_state_diff.size() - lora_state.size();
]=]
[=[        size_t rm = lora_state_diff.size() - lora_state.size();
        // kggml: upstream merged a LoRA whose multiplier did not change again, with a delta of 0.
        for (auto it = lora_state_diff.begin(); it != lora_state_diff.end();) {
            it = it->second == 0.f ? lora_state_diff.erase(it) : std::next(it);
        }

        if (lora_state_diff.empty()) {
            curr_lora_state = lora_state;
            return;
        }

        LOG_INFO("apply lora immediately");

]=]
        "LoRA merge of unchanged LoRAs"
    )
    _kggml_sd_replace_once(_content
[=[            if (!lora || lora->lora_tensors.empty()) {
                continue;
            }
            lora->apply(tensors, version, n_threads);
            lora->free_params_buffer();
]=]
[=[            if (!lora || lora->lora_tensors.empty()) {
                // kggml: upstream skipped it and still recorded it as merged.
                throw kggml::diffusion::LoraMismatch("LoRA '" + kv.first + "' could not be loaded to merge it");
            }
            kggml_lora_merge_incomplete = true;
            try {
                lora->apply(tensors, version, n_threads);
            } catch (const kggml::diffusion::LoraMismatch&) {
                kggml_lora_merge_incomplete = false;  // thrown while building the graph: no weight changed
                throw;
            }
            kggml_lora_merge_incomplete = false;
            lora->free_params_buffer();
            // kggml: recorded per LoRA, so a later one that fails leaves the state matching the weights.
            if (auto merged = lora_state.find(kv.first); merged != lora_state.end()) {
                curr_lora_state[kv.first] = merged->second;
            } else {
                curr_lora_state.erase(kv.first);
            }
]=]
        "LoRA merge loop"
    )
    set(${content_var} "${_content}" PARENT_SCOPE)
endfunction()

# Appends kggml_sd_free_compute_buffers() (src/sd_compute_buffers.hpp).
function(_kggml_sd_append_free_compute_buffers content_var)
    cmake_path(
        SET _kggml_sd_buffers_header
        NORMALIZE
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_compute_buffers.hpp"
    )
    set(${content_var}
        "${${content_var}}
// Appended by kggml-sd-patch.cmake: frees the compute buffers of a generation left by an exception.
#include \"${_kggml_sd_buffers_header}\"
void kggml_sd_free_compute_buffers(sd_ctx_t* sd_ctx) noexcept {
    if (sd_ctx == nullptr || sd_ctx->sd == nullptr) {
        return;
    }
    StableDiffusionGGML& sd = *sd_ctx->sd;
    for (const auto& model : {sd.diffusion_model, sd.high_noise_diffusion_model}) {
        if (model) {
            model->free_compute_buffer();
        }
    }
    if (sd.control_net) {
        sd.control_net->free_control_ctx();
        sd.control_net->free_compute_buffer();
    }
    for (const auto& vae : {sd.first_stage_model, sd.preview_vae}) {
        if (vae) {
            vae->free_compute_buffer();
        }
    }
}
"
        PARENT_SCOPE
    )
endfunction()

# #411: appends the LoRA check (src/sd_lora_check.inl) to the patched stable-diffusion.cpp.
function(_kggml_sd_append_lora_check content_var)
    foreach(
        _needle
        "struct LoraModel"
        "    std::map<std::string, ggml_tensor*> tensors;\n"
        "    SDVersion version;\n"
        "    bool apply_lora_immediately = false;\n"
        "    std::unordered_map<std::string, float> curr_lora_state;\n"
    )
        string(FIND "${${content_var}}${_kggml_sd_lora_hpp}" "${_needle}" _position)
        if(_position EQUAL -1)
            message(
                FATAL_ERROR
                "kggml stable-diffusion.cpp patch (#411): stable-diffusion.cpp no longer contains `${_needle}`; "
                "stable-diffusion.cpp changed, update kggml-diffusion/native/cmake/kggml-sd-patch.cmake"
            )
        endif()
    endforeach()
    cmake_path(SET _kggml_sd_lora_header NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_lora.hpp")
    cmake_path(SET _kggml_sd_lora_check NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_lora_check.inl")
    set(${content_var}
        "${${content_var}}
// Appended by kggml-sd-patch.cmake (#411): checks a LoRA against the loaded model before a generation applies it.
#include \"${_kggml_sd_lora_header}\"
#include \"${_kggml_sd_lora_check}\"
"
        PARENT_SCOPE
    )
endfunction()

# Appends the test hooks' model (src/sd_test_model.inl), compiled in KGGML_DIFFUSION_TEST_HOOKS builds only.
function(_kggml_sd_append_test_model content_var)
    cmake_path(SET _kggml_sd_test_model NORMALIZE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/sd_test_model")
    set(${content_var}
        "${${content_var}}
// Appended by kggml-sd-patch.cmake: the fake model of the test hooks.
#if defined(KGGML_DIFFUSION_TEST_HOOKS)
#include \"${_kggml_sd_test_model}.hpp\"
#include \"${_kggml_sd_test_model}.inl\"
#endif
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
    file(READ "${src_dir}/lora.hpp" _kggml_sd_lora_hpp)
    _kggml_sd_append_lora_check(_sd)
    _kggml_sd_patch_lora_merge(_sd)
    _kggml_sd_append_free_compute_buffers(_sd)
    _kggml_sd_append_test_model(_sd)
    _kggml_sd_patch_lora(_kggml_sd_lora_hpp)
    _kggml_sd_patch_phases(_sd)
    _kggml_sd_patch_previews(_sd)
    _kggml_sd_patch_batch(_sd)
    _kggml_sd_patch_cache(_sd)
    _kggml_sd_patch_control(_sd)
    _kggml_sd_replace_once(_sd
        "        ggml_log_set(ggml_log_callback_default, nullptr);\n"
        "        // kggml #317: keeps the process's ggml logger (upstream reset it to ggml's stderr default here).\n"
        "#317 init logger reset"
    )
    # The comment changes the file: build trees and compiler caches from before the copy existed do not notice a new header.
    _kggml_sd_replace_once(_sd
        "#include \"denoiser.hpp\"\n"
        "#include \"denoiser.hpp\"  // kggml #567: the patched copy next to this file\n"
        "#567 denoiser include"
    )
    _kggml_sd_write_if_changed("${out_dir}/stable-diffusion.cpp" "${_sd}")

    file(READ "${src_dir}/model.cpp" _model)
    _kggml_sd_patch_model_loader(_model)
    _kggml_sd_write_if_changed("${out_dir}/model.cpp" "${_model}")

    _kggml_sd_write_if_changed("${out_dir}/lora.hpp" "${_kggml_sd_lora_hpp}")

    file(READ "${src_dir}/control.hpp" _control)
    _kggml_sd_patch_control_net(_control)
    _kggml_sd_write_if_changed("${out_dir}/control.hpp" "${_control}")

    file(READ "${src_dir}/denoiser.hpp" _denoiser)
    _kggml_sd_patch_denoiser(_denoiser)
    _kggml_sd_write_if_changed("${out_dir}/denoiser.hpp" "${_denoiser}")

    # Verbatim copies, so their quoted `#include "conditioner.hpp"` / `"hidream_o1.hpp"` / `"lora.hpp"` (#411) /
    # `"denoiser.hpp"` (#567) resolve to this directory.
    foreach(
        _header
        diffusion_model.hpp
        hidream_o1.hpp
        pmid.hpp
        sample-cache.h
        sample-cache.cpp
    )
        file(READ "${src_dir}/${_header}" _content)
        _kggml_sd_write_if_changed("${out_dir}/${_header}" "${_content}")
    endforeach()
endfunction()

# #419: writes the corrected preprocessing.hpp (preprocess_canny()) and, so that its quoted include finds it, a copy of
# util.cpp next to it. #578: that copy's log_printf() formats into a buffer per thread; upstream's threads, such as those
# loading a model's tensors, all wrote one static buffer. Apart from kggml_patch_stable_diffusion(): :kggml-upscaler has a util.cpp of its own (#292).
function(kggml_patch_sd_preprocessing src_dir out_dir)
    file(READ "${src_dir}/preprocessing.hpp" _preprocessing)
    _kggml_sd_patch_canny(_preprocessing)
    _kggml_sd_write_if_changed("${out_dir}/preprocessing.hpp" "${_preprocessing}")
    file(READ "${src_dir}/util.cpp" _util)
    _kggml_sd_replace_once(_util
        "    static char log_buffer[LOG_BUFFER_SIZE + 1];\n"
        "    // kggml #578: one buffer per thread (upstream shared one between every thread that logs).\n    thread_local static char log_buffer[LOG_BUFFER_SIZE + 1];\n"
        "#578 util.cpp thread-local log buffer"
    )
    kggml_sd_patch_utf8_paths(_util)
    _kggml_sd_write_if_changed("${out_dir}/util.cpp" "${_util}")
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_SD_SRC_DIR OR NOT DEFINED KGGML_SD_OUT_DIR)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_SD_SRC_DIR=<src dir> -DKGGML_SD_OUT_DIR=<out dir> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_stable_diffusion("${KGGML_SD_SRC_DIR}" "${KGGML_SD_OUT_DIR}")
    kggml_patch_sd_preprocessing("${KGGML_SD_SRC_DIR}" "${KGGML_SD_OUT_DIR}")
endif()
