# Kggml patch of the pinned whisper.cpp, applied to a copy in the build tree; the submodule itself is never modified
# (same approach as kggml-diffusion/native/cmake/kggml-sd-patch.cmake).
#
# #300: the KV cache allocation of whisper_kv_cache_init() goes through kggml_whisper_alloc_kv_buffer() (behaviour
# unchanged; a test hook can make it fail), see below.
#
# #274: whisper_model_load() skips a weight buffer that ggml_backend_alloc_ctx_tensors_from_buft() could not allocate
# (`if (buf) { ... }`) and goes on loading the weights into the unallocated tensors, where
# ggml_backend_buffer_is_host(tensor->buffer) hits GGML_ASSERT(buffer) and aborts the process: a Metal / Vulkan
# buffer refused under memory pressure, or a model too large for the device, kills the app instead of failing the
# load. The patched copy allocates each weight buffer through kggml_whisper_alloc_weight_buffer()
# (src/weight_alloc.cpp, which records the failure for kggml_whisper_init_from_file() and lets the tests force one)
# and, when a non-empty context gets no buffer, fails: whisper_model_load frees the buffers and contexts allocated so
# far and returns false; the identical loop in whisper_vad_init_with_params releases the whole VAD context
# (whisper_vad_free) and returns nullptr. A successful allocation behaves exactly as before.
#
# #301: whisper_lang_auto_detect_with_state() calls the static whisper_lang_auto_detect_internal() without an abort
# callback, so a language detection could not be cancelled. The patched copy appends kggml_upstream_lang_auto_detect(),
# a thin wrapper that passes kggml's abort callback through. It is hidden like every symbol of the library that is not
# WHISPER_API / KGGML_WHISPER_API (CXX_VISIBILITY_PRESET hidden), so it is never part of the exported C ABI.
#
# #399: whisper_full_params.audio_ctx (a shorter encoder window) is stored in the state (exp_n_audio_ctx) and stays
# there after the call, so a later language detection on the same state would encode only that window. The wrapper
# above resets it to 0 (the model's full 30 s window) first, so detection always sees the first 30 s as before. Two
# more hidden accessors read the state: kggml_upstream_state_audio_ctx() (the encoder window of the last call) and
# kggml_upstream_state_uses_coreml() (the state runs the Core ML encoder, whose input is fixed at 30 s).
#
# The patched src/whisper.cpp is compiled instead of the submodule's; its quoted includes ("whisper-arch.h",
# "coreml/whisper-encoder.h", ...) resolve through the submodule's src/ include directory.
#
# The pattern must match the expected number of times: if a whisper.cpp bump changes this code, configuring fails
# here instead of silently shipping an unpatched library.
#
# Use from CMake:   kggml_patch_whisper(<whisper.cpp src dir> <output dir>)
# Or as a script:   cmake -DKGGML_WHISPER_SRC_DIR=<src dir> -DKGGML_WHISPER_OUT_DIR=<output dir> -P kggml-whisper-patch.cmake

# Writes `content` to `path` only when it changed, so reconfiguring does not force a rebuild.
function(_kggml_whisper_write_if_changed path content)
    set(_existing "")
    if(EXISTS "${path}")
        file(READ "${path}" _existing)
    endif()
    if(NOT _existing STREQUAL content)
        file(WRITE "${path}" "${content}")
    endif()
endfunction()

function(kggml_patch_whisper src_dir out_dir)
    file(MAKE_DIRECTORY "${out_dir}")
    file(READ "${src_dir}/whisper.cpp" _whisper)

    set(_needle
        "        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf) {"
    )
    # whisper_model_load (first occurrence): free what was allocated and fail; whisper_init_with_params_no_state()
    # then deletes the context and returns NULL.
    set(_model_replacement
        "        ggml_backend_buffer_t buf = kggml_whisper_alloc_weight_buffer(ctx, buft);
        if (!buf && ggml_get_first_tensor(ctx) != nullptr) {
            WHISPER_LOG_ERROR(\"%s: failed to allocate the %s weight buffer\\n\", __func__, ggml_backend_buft_name(buft));
            for (ggml_backend_buffer_t allocated : model.buffers) {
                ggml_backend_buffer_free(allocated);
            }
            model.buffers.clear();
            for (ggml_context * allocated : model.ctxs) {
                ggml_free(allocated);
            }
            model.ctxs.clear();
            return false;
        }
        if (buf) {"
    )
    # whisper_vad_init_with_params (second occurrence): the caller gets NULL and cannot free vctx, so release it here;
    # whisper_vad_free() frees the model buffers / contexts, the hparams arrays and the (not yet created) backends.
    set(_vad_replacement
        "        ggml_backend_buffer_t buf = kggml_whisper_alloc_weight_buffer(ctx, buft);
        if (!buf && ggml_get_first_tensor(ctx) != nullptr) {
            WHISPER_LOG_ERROR(\"%s: failed to allocate the %s weight buffer\\n\", __func__, ggml_backend_buft_name(buft));
            whisper_vad_free(vctx);
            return nullptr;
        }
        if (buf) {"
    )

    # Count the occurrences (string(REPLACE) has no count of its own).
    string(LENGTH "${_whisper}" _before)
    string(REPLACE "${_needle}" "" _without "${_whisper}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${_needle}" _needle_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_needle_length}")
    if(NOT _count EQUAL 2)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#274): src/whisper.cpp has ${_count} unchecked weight-buffer allocations, "
            "expected 2; whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(FIND "${_whisper}" "${_needle}" _first)
    string(FIND "${_whisper}" "${_needle}" _second REVERSE)
    string(FIND "${_whisper}" "struct whisper_vad_context * whisper_vad_init_with_params(" _vad_start)
    if(_vad_start EQUAL -1 OR _first GREATER _vad_start OR _second LESS _vad_start)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#274): expected the first unchecked weight-buffer allocation in "
            "whisper_model_load and the second in whisper_vad_init_with_params; update kggml-whisper-patch.cmake"
        )
    endif()
    math(EXPR _after_first "${_first} + ${_needle_length}")
    math(EXPR _between_length "${_second} - ${_after_first}")
    math(EXPR _after_second "${_second} + ${_needle_length}")
    string(SUBSTRING "${_whisper}" 0 ${_first} _head)
    string(SUBSTRING "${_whisper}" ${_after_first} ${_between_length} _middle)
    string(SUBSTRING "${_whisper}" ${_after_second} -1 _tail)
    set(_patched "${_head}${_model_replacement}${_middle}${_vad_replacement}${_tail}")

    # #300: every KV cache (whisper_kv_cache_init) is allocated through kggml_whisper_alloc_kv_buffer()
    # (src/weight_alloc.cpp), which calls ggml_backend_alloc_ctx_tensors() unchanged and lets the tests make it fail,
    # so the recovery after whisper_full_with_state()'s -7 (decoder KV cache growth failed) is tested for real.
    set(_kv_needle "    cache.buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);")
    string(LENGTH "${_patched}" _before)
    string(REPLACE "${_kv_needle}" "" _without "${_patched}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${_kv_needle}" _kv_needle_length)
    math(EXPR _kv_count "(${_before} - ${_after}) / ${_kv_needle_length}")
    if(NOT _kv_count EQUAL 1)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#300): src/whisper.cpp has ${_kv_count} KV cache allocations in "
            "whisper_kv_cache_init, expected 1; whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        REPLACE "${_kv_needle}"
        "    cache.buffer = kggml_whisper_alloc_kv_buffer(ctx, backend);"
        _patched
        "${_patched}"
    )

    # #301: the abortable language detection wrapper is appended; the static function it calls must exist once.
    set(_detect_needle "static int whisper_lang_auto_detect_internal(")
    string(LENGTH "${_patched}" _before)
    string(REPLACE "${_detect_needle}" "" _without "${_patched}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${_detect_needle}" _needle_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_needle_length}")
    if(NOT _count EQUAL 1)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#301): src/whisper.cpp defines '${_detect_needle}' ${_count} times, expected 1; "
            "whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        APPEND _patched
        "
// kggml #301: abortable language detection (whisper_lang_auto_detect_with_state() passes no abort callback). Hidden
// (the library's visibility preset), not exported; declared in kggml-whisper/native/src/kggml_whisper.cpp.
extern \"C\" int kggml_upstream_lang_auto_detect(struct whisper_context * ctx, struct whisper_state * state,
                                                int n_threads, float * lang_probs, ggml_abort_callback abort_callback,
                                                void * abort_callback_data) {
    // kggml #399: detection always encodes the model's full window, whatever audio_ctx the last decode used.
    state->exp_n_audio_ctx = 0;
    return whisper_lang_auto_detect_internal(ctx, state, 0, n_threads, lang_probs, abort_callback, abort_callback_data);
}

// kggml #399: the encoder window (whisper_full_params.audio_ctx) the last whisper_full_with_state() on `state` ran with,
// 0 = the model's full window. Hidden like the wrapper above.
extern \"C\" int kggml_upstream_state_audio_ctx(const struct whisper_state * state) {
    return state->exp_n_audio_ctx;
}

// kggml #399: 1 if `state` encodes with the Core ML model, whose input is fixed at the full 30 s window.
extern \"C\" int kggml_upstream_state_uses_coreml(const struct whisper_state * state) {
#ifdef WHISPER_USE_COREML
    return state->ctx_coreml != nullptr ? 1 : 0;
#else
    (void) state;
    return 0;
#endif
}
"
    )

    _kggml_whisper_write_if_changed(
        "${out_dir}/whisper.cpp"
        "// kggml #274, #300, #301, #399: patched copy (kggml-whisper/native/cmake/kggml-whisper-patch.cmake)
#include \"ggml-backend.h\"
// src/weight_alloc.cpp: ggml_backend_alloc_ctx_tensors_from_buft() that records a failure (and lets tests force one).
extern \"C\" ggml_backend_buffer_t kggml_whisper_alloc_weight_buffer(struct ggml_context * ctx,
                                                                   ggml_backend_buffer_type_t buft);
// src/weight_alloc.cpp: ggml_backend_alloc_ctx_tensors() of every KV cache (tests can make it fail, #300).
extern \"C\" ggml_backend_buffer_t kggml_whisper_alloc_kv_buffer(struct ggml_context * ctx, ggml_backend_t backend);
${_patched}"
    )
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_WHISPER_SRC_DIR OR NOT DEFINED KGGML_WHISPER_OUT_DIR)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_WHISPER_SRC_DIR=<src dir> -DKGGML_WHISPER_OUT_DIR=<out dir> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_whisper("${KGGML_WHISPER_SRC_DIR}" "${KGGML_WHISPER_OUT_DIR}")
endif()
