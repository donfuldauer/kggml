# Kggml patch of the pinned stable-diffusion.cpp's src/upscaler.cpp and src/util.cpp (#292), applied to a copy in the build tree; the
# submodule (shared with :kggml-diffusion) is never modified. Same approach and helpers as
# kggml-diffusion/native/cmake/kggml-sd-patch.cmake.
#
# - new_upscaler_ctx() frees its allocations only when UpscalerGGML::load_from_file() returns false. A THROW (Kggml's
#   tensor-buffer allocation, kggml-diffusion/native/src/tensor_alloc.hpp, #276; std::bad_alloc; a GPU upload error,
#   #317) would leak the malloc'd upscaler_ctx_t, the UpscalerGGML and every weight buffer already allocated (on a GPU,
#   the memory a CPU fallback then lacks). The patched copy frees both and rethrows; kggml_upscaler_create() maps the
#   error.
# - UpscalerGGML::load_from_file() resets ggml's process-wide logger to ggml's stderr default, so the ggml log lines of
#   every engine in the process would bypass Kggml's routing (logcat on Android) from then on. The patched copy keeps
#   the logger the process has (kggml_upscaler_create() still restores it around the load, for a backend that resets
#   it).
# - UpscalerGGML::upscale_tensor() frees the ESRGAN runner's compute buffer (ggml_gallocr; VRAM on a GPU) only on a
#   normal return. kggml_upscaler_upscale() aborts by throwing from the progress callback through the tile loop (as does
#   a refused compute buffer), which skipped it, so the buffer stayed allocated until the next upscale or free. The
#   patched copy frees it from a scope guard on every exit (a second free_compute_buffer() is a no-op).
# - log_printf() (src/util.cpp) formats every stable-diffusion.cpp log line into one function-static buffer, so two
#   upscalers working on different threads (ESRGAN logs per tile) race on it: torn or swapped log lines, and a data race
#   (undefined behaviour) ThreadSanitizer reports. The patched copy makes the buffer thread_local; each line is still
#   formatted and handed to the callback exactly as before.
#
# Every pattern must match exactly once: if a stable-diffusion.cpp bump changes the file, configuring fails here instead
# of silently shipping an unpatched library. The copy's quoted `#include "upscaler.h"` (and the others) fall through to
# the submodule's src/ include directory.
#
# Use from CMake:   kggml_patch_sd_upscaler(<stable-diffusion.cpp src dir> <output dir>)
# Or as a script:   cmake -DKGGML_SD_SRC_DIR=<src dir> -DKGGML_SD_OUT_DIR=<output dir> -P kggml-upscaler-patch.cmake

include("${CMAKE_CURRENT_LIST_DIR}/../../../kggml-diffusion/native/cmake/kggml-sd-patch.cmake") # _kggml_sd_* helpers

function(kggml_patch_sd_upscaler src_dir out_dir)
    file(MAKE_DIRECTORY "${out_dir}")
    file(READ "${src_dir}/upscaler.cpp" _upscaler)
    _kggml_sd_replace_once(_upscaler
        "    ggml_log_set(ggml_log_callback_default, nullptr);\n"
        "    // kggml #292: keeps the process's ggml logger (upstream reset it to ggml's stderr default here).\n"
        "#292 upscaler logger reset"
    )
    _kggml_sd_replace_once(_upscaler
[=[    if (!upscaler_ctx->upscaler->load_from_file(esrgan_path, offload_params_to_cpu, n_threads)) {
]=]
[=[    bool kggml_load_ok = false;
    try {
        kggml_load_ok = upscaler_ctx->upscaler->load_from_file(esrgan_path, offload_params_to_cpu, n_threads);
    } catch (...) {
        // kggml #292: e.g. a tensor buffer the backend refused (tensor_alloc.hpp, #276); free what was built.
        delete upscaler_ctx->upscaler;
        upscaler_ctx->upscaler = nullptr;
        free(upscaler_ctx);
        throw;
    }
    if (!kggml_load_ok) {
]=]
        "#292 new_upscaler_ctx free on throw"
    )
    _kggml_sd_replace_once(_upscaler
[=[sd::Tensor<float> UpscalerGGML::upscale_tensor(const sd::Tensor<float>& input_tensor) {
    sd::Tensor<float> upscaled;
]=]
[=[sd::Tensor<float> UpscalerGGML::upscale_tensor(const sd::Tensor<float>& input_tensor) {
    // kggml B042: frees the compute buffer (and restores offloaded params) also when an exception unwinds through the
    // tile loop (kggml_upscaler_upscale()'s abort signal, a refused buffer); upstream frees it only on a normal return.
    struct KggmlComputeBufferGuard {
        ESRGAN* esrgan;
        ~KggmlComputeBufferGuard() {
            if (esrgan != nullptr) {
                esrgan->free_compute_buffer();
            }
        }
    } kggml_compute_buffer_guard{esrgan_upscaler.get()};
    sd::Tensor<float> upscaled;
]=]
        "B042 upscale_tensor frees the compute buffer on throw"
    )
    _kggml_sd_write_if_changed(
        "${out_dir}/upscaler.cpp"
        "// kggml #292: patched copy (kggml-upscaler/native/cmake/kggml-upscaler-patch.cmake)\n${_upscaler}"
    )

    file(READ "${src_dir}/util.cpp" _util)
    _kggml_sd_replace_once(_util
        "    static char log_buffer[LOG_BUFFER_SIZE + 1];\n"
        "    // kggml #292: one buffer per thread (upstream shared one between every thread that logs).\n    thread_local static char log_buffer[LOG_BUFFER_SIZE + 1];\n"
        "#292 util.cpp thread-local log buffer"
    )
    kggml_sd_patch_utf8_paths(_util)
    _kggml_sd_write_if_changed(
        "${out_dir}/util.cpp"
        "// kggml #292: patched copy (kggml-upscaler/native/cmake/kggml-upscaler-patch.cmake)\n${_util}"
    )
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_SD_SRC_DIR OR NOT DEFINED KGGML_SD_OUT_DIR)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_SD_SRC_DIR=<src dir> -DKGGML_SD_OUT_DIR=<out dir> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_sd_upscaler("${KGGML_SD_SRC_DIR}" "${KGGML_SD_OUT_DIR}")
endif()
