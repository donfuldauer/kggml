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
# #413: whisper_get_timings() / whisper_reset_timings() read and reset only ctx->state, which kggml never uses (every
# transcription runs on an explicit whisper_state). Two more hidden accessors read and reset a state's time counters:
# kggml_upstream_state_timings() and kggml_upstream_state_reset_timings().
#
# #302: kggml runs the Silero VAD itself (block-wise, abortable; src/kggml_whisper.cpp) and appends two hidden helpers:
# kggml_upstream_vad_segments_from_probs() (upstream's whisper_vad_segments_from_probs() over probabilities kggml
# accumulated) and kggml_upstream_vad_n_window(). whisper_vad_init_with_params() is patched to value-initialize its
# context and free it on every early failure return (an invalid or truncated VAD model leaked it).
#
# #418: when whisper_model_load() rejects a model after allocating its weights (a truncated file, an unknown tensor),
# whisper_init_with_params_no_state() only deletes the context, which leaks the weight buffers and ggml contexts. The
# patched copy releases it with whisper_free().
#
# #578: whisper_backend_init_gpu() (every context, state and VAD creation) put whisper.cpp's logger back into ggml with
# ggml_log_set(), an unsynchronized process-wide write that raced between engines loading at the same time and replaced
# a logger another engine had installed since. The patched copy leaves ggml's logger alone: install_log_filter()
# (src/kggml_whisper.cpp) sets it once per process, before the first model loads.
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

    # #302: whisper_vad_init_with_params() leaks its context on every early `return nullptr;` after allocating it (a
    # truncated or invalid VAD model file), and allocates it with `new whisper_vad_context;`, which leaves the hparams
    # arrays uninitialized. The patched copy value-initializes the context (zeroed pointers, so whisper_vad_free() is
    # safe at any point of the load) and frees it on each of those returns.
    set(_vad_new_needle "    whisper_vad_context * vctx = new whisper_vad_context;")
    set(_vad_init_end_needle "    if (!whisper_vad_init_context(vctx)) {")
    string(FIND "${_whisper}" "${_vad_new_needle}" _vad_new)
    string(FIND "${_whisper}" "${_vad_new_needle}" _vad_new_last REVERSE)
    string(FIND "${_whisper}" "${_vad_init_end_needle}" _vad_init_end)
    if(_vad_new EQUAL -1 OR NOT _vad_new EQUAL _vad_new_last OR _vad_init_end LESS _vad_new)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#302): expected one 'new whisper_vad_context;' before whisper_vad_init_context() "
            "in whisper_vad_init_with_params; whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    math(EXPR _vad_load_length "${_vad_init_end} - ${_vad_new}")
    string(SUBSTRING "${_whisper}" 0 ${_vad_new} _vad_head)
    string(SUBSTRING "${_whisper}" ${_vad_new} ${_vad_load_length} _vad_load)
    string(SUBSTRING "${_whisper}" ${_vad_init_end} -1 _vad_tail)
    string(LENGTH "${_vad_load}" _before)
    string(REPLACE "return nullptr;" "" _without "${_vad_load}")
    string(LENGTH "${_without}" _after)
    math(EXPR _count "(${_before} - ${_after}) / 15")
    if(NOT _count EQUAL 8)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#302): whisper_vad_init_with_params has ${_count} early returns after allocating "
            "its context, expected 8; whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(REPLACE "return nullptr;" "return (whisper_vad_free(vctx), nullptr);" _vad_load "${_vad_load}")
    string(
        REPLACE "${_vad_new_needle}"
        "    whisper_vad_context * vctx = new whisper_vad_context(); // kggml #302: value-initialized"
        _vad_load
        "${_vad_load}"
    )
    # #302: the VAD file loader reports the bytes it asked for, not the bytes it read, so a model cut off inside its last
    # tensor loaded "successfully" with partial weights. The patched loader returns the byte count actually read
    # (gcount), and the two weight reads of whisper_vad_init_with_params fail the load on a short read.
    foreach(
        _read_needle
        IN
        ITEMS
            "loader->read(loader->context, tensor->data, ggml_nbytes(tensor));"
            "loader->read(loader->context, read_buf.data(), read_buf.size());"
    )
        string(FIND "${_vad_load}" "${_read_needle}" _at)
        string(FIND "${_vad_load}" "${_read_needle}" _at_last REVERSE)
        if(_at EQUAL -1 OR NOT _at EQUAL _at_last)
            message(
                FATAL_ERROR
                "kggml whisper.cpp patch (#302): expected one '${_read_needle}' in whisper_vad_init_with_params; "
                "whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
            )
        endif()
    endforeach()
    string(
        REPLACE "loader->read(loader->context, tensor->data, ggml_nbytes(tensor));"
        "if (loader->read(loader->context, tensor->data, ggml_nbytes(tensor)) != ggml_nbytes(tensor)) {
                    WHISPER_LOG_ERROR(\"%s: VAD model file is truncated\\n\", __func__);
                    return (whisper_vad_free(vctx), nullptr);
                }"
        _vad_load
        "${_vad_load}"
    )
    string(
        REPLACE "loader->read(loader->context, read_buf.data(), read_buf.size());"
        "if (loader->read(loader->context, read_buf.data(), read_buf.size()) != read_buf.size()) {
                    WHISPER_LOG_ERROR(\"%s: VAD model file is truncated\\n\", __func__);
                    return (whisper_vad_free(vctx), nullptr);
                }"
        _vad_load
        "${_vad_load}"
    )
    # #302: a VAD file that ends after its header (no tensor at all) loaded as upstream's "empty model for testing";
    # kggml requires every tensor.
    set(_vad_empty_needle
        "WHISPER_LOG_WARN(\"%s: WARN no tensors loaded from model file - assuming empty model for testing\\n\", __func__);"
    )
    string(FIND "${_vad_load}" "${_vad_empty_needle}" _at)
    string(FIND "${_vad_load}" "${_vad_empty_needle}" _at_last REVERSE)
    if(_at EQUAL -1 OR NOT _at EQUAL _at_last)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#302): expected one empty-model warning in whisper_vad_init_with_params; "
            "whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        REPLACE "${_vad_empty_needle}"
        "WHISPER_LOG_ERROR(\"%s: VAD model file has no tensors (truncated)\\n\", __func__);
            return (whisper_vad_free(vctx), nullptr);"
        _vad_load
        "${_vad_load}"
    )
    set(_vad_loader_needle
        "        fin->read((char *)output, read_size);
        return read_size;"
    )
    string(FIND "${_vad_head}" "struct whisper_vad_context * whisper_vad_init_from_file_with_params(" _vad_file_start)
    if(_vad_file_start EQUAL -1)
        message(FATAL_ERROR "kggml whisper.cpp patch (#302): whisper_vad_init_from_file_with_params not found")
    endif()
    string(SUBSTRING "${_vad_head}" 0 ${_vad_file_start} _vad_head_before)
    string(SUBSTRING "${_vad_head}" ${_vad_file_start} -1 _vad_file)
    string(FIND "${_vad_file}" "${_vad_loader_needle}" _at)
    string(FIND "${_vad_file}" "${_vad_loader_needle}" _at_last REVERSE)
    if(_at EQUAL -1 OR NOT _at EQUAL _at_last)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#302): expected one file read lambda in whisper_vad_init_from_file_with_params; "
            "whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        REPLACE "${_vad_loader_needle}"
        "        fin->read((char *)output, read_size);
        return static_cast<size_t>(fin->gcount()); // kggml #302: the bytes actually read"
        _vad_file
        "${_vad_file}"
    )
    set(_whisper "${_vad_head_before}${_vad_file}${_vad_load}${_vad_tail}")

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

    # #418: a rejected model releases its weight buffers and ggml contexts.
    set(_load_needle
        "        WHISPER_LOG_ERROR(\"%s: failed to load model\\n\", __func__);
        delete ctx;"
    )
    string(FIND "${_patched}" "${_load_needle}" _at)
    string(FIND "${_patched}" "${_load_needle}" _at_last REVERSE)
    if(_at EQUAL -1 OR NOT _at EQUAL _at_last)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#418): expected one 'failed to load model' followed by 'delete ctx;' in "
            "whisper_init_with_params_no_state; whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        REPLACE "${_load_needle}"
        "        WHISPER_LOG_ERROR(\"%s: failed to load model\\n\", __func__);
        whisper_free(ctx); // kggml #418: with the weights allocated so far"
        _patched
        "${_patched}"
    )

    # #578: loading a model no longer writes ggml's process-wide logger.
    set(_logger_needle
        "static ggml_backend_t whisper_backend_init_gpu(const whisper_context_params & params) {
    ggml_log_set(g_state.log_callback, g_state.log_callback_user_data);
"
    )
    string(FIND "${_patched}" "${_logger_needle}" _at)
    string(FIND "${_patched}" "${_logger_needle}" _at_last REVERSE)
    if(_at EQUAL -1 OR NOT _at EQUAL _at_last)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#578): expected one ggml_log_set() at the start of whisper_backend_init_gpu; "
            "whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        REPLACE "${_logger_needle}"
        "static ggml_backend_t whisper_backend_init_gpu(const whisper_context_params & params) {
    // kggml #578: ggml's process-wide logger is set once, by install_log_filter() (upstream set it here every time).
"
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

// kggml #413: the time counters of `state` (whisper_get_timings() reads only ctx->state, which kggml never uses). Fills
// out_us[4] (mel, encode, decode incl. batched and prompt decodes, sample; microseconds) and out_n[2] (encoder passes,
// tokens run through the decoder; upstream never counts n_sample). Hidden like the wrappers above.
extern \"C\" void kggml_upstream_state_timings(const struct whisper_state * state, int64_t * out_us, int32_t * out_n) {
    out_us[0] = state->t_mel_us;
    out_us[1] = state->t_encode_us;
    out_us[2] = state->t_decode_us + state->t_batchd_us + state->t_prompt_us;
    out_us[3] = state->t_sample_us;
    out_n[0] = state->n_encode;
    out_n[1] = state->n_decode + state->n_batchd + state->n_prompt;
}

// kggml #413: whisper_reset_timings() for `state` (upstream's resets only ctx->state); every transcription calls it first.
extern \"C\" void kggml_upstream_state_reset_timings(struct whisper_state * state) {
    state->t_mel_us = 0;
    state->t_sample_us = 0;
    state->t_encode_us = 0;
    state->t_decode_us = 0;
    state->t_batchd_us = 0;
    state->t_prompt_us = 0;
    state->n_sample = 0;
    state->n_encode = 0;
    state->n_decode = 0;
    state->n_batchd = 0;
    state->n_prompt = 0;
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

    # #302: kggml runs the VAD itself (block-wise, abortable) and segments the probabilities it accumulated with
    # upstream's own whisper_vad_segments_from_probs(), which reads them from vctx->probs: the appended wrapper swaps
    # them in for the call. It needs the definition of whisper_vad_context, which must exist exactly once.
    set(_vad_struct_needle "struct whisper_vad_context {")
    string(LENGTH "${_patched}" _before)
    string(REPLACE "${_vad_struct_needle}" "" _without "${_patched}")
    string(LENGTH "${_without}" _after)
    string(LENGTH "${_vad_struct_needle}" _needle_length)
    math(EXPR _count "(${_before} - ${_after}) / ${_needle_length}")
    if(NOT _count EQUAL 1)
        message(
            FATAL_ERROR
            "kggml whisper.cpp patch (#302): src/whisper.cpp defines '${_vad_struct_needle}' ${_count} times, expected 1; "
            "whisper.cpp changed, update kggml-whisper/native/cmake/kggml-whisper-patch.cmake"
        )
    endif()
    string(
        APPEND _patched
        "
// kggml #302: upstream's speech segmentation over probabilities kggml accumulated itself (block-wise detection). The
// probabilities are swapped into vctx->probs for the call and back out afterwards. Hidden like the wrappers above;
// declared in kggml-whisper/native/src/upstream_vad.hpp.
struct whisper_vad_segments * kggml_upstream_vad_segments_from_probs(struct whisper_vad_context * vctx,
                                                                     struct whisper_vad_params params,
                                                                     std::vector<float> & probs) {
    std::swap(vctx->probs, probs);
    struct whisper_vad_segments * out = nullptr;
    try {
        out = whisper_vad_segments_from_probs(vctx, params);
    } catch (...) {
        std::swap(vctx->probs, probs);
        throw;
    }
    std::swap(vctx->probs, probs);
    return out;
}

// kggml #302: samples per VAD probability (512 for the 16 kHz Silero models).
int kggml_upstream_vad_n_window(const struct whisper_vad_context * vctx) {
    return vctx->n_window;
}
"
    )

    _kggml_whisper_write_if_changed(
        "${out_dir}/whisper.cpp"
        "// kggml #274, #300, #301, #302, #399, #413, #418, #578: patched copy (kggml-whisper/native/cmake/kggml-whisper-patch.cmake)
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
