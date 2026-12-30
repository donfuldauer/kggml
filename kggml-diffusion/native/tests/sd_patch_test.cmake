# CTest script (#304, #291, #410, #411, #419, #422, #423, #567, #569): checks cmake/kggml-sd-patch.cmake against the pinned stable-diffusion.cpp sources.
# - The patched copy of src/stable-diffusion.cpp defines kggml_sd_spatial_multiple() and opens the VAE encode / decode
#   phase scopes (#291) as the first statement of encode_to_vae_latents() / decode_first_stage().
# - Patching fails (configuring would fail) when a copy lacks any accessor kggml_sd_spatial_multiple() relies on, or
#   either function the phase scopes go into.
#
# cmake -DKGGML_SD_SRC_DIR=<stable-diffusion.cpp src> -DKGGML_SD_PATCH_SCRIPT=<kggml-sd-patch.cmake>
#       -DKGGML_SD_WORK_DIR=<scratch dir> -P sd_patch_test.cmake

foreach(_var KGGML_SD_SRC_DIR KGGML_SD_PATCH_SCRIPT KGGML_SD_WORK_DIR)
    if(NOT DEFINED ${_var})
        message(FATAL_ERROR "sd_patch_test.cmake: ${_var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE "${KGGML_SD_WORK_DIR}")
set(_files
    conditioner.hpp
    stable-diffusion.cpp
    diffusion_model.hpp
    hidream_o1.hpp
    denoiser.hpp
    lora.hpp
    pmid.hpp
    sample-cache.h
    sample-cache.cpp
)

# The pinned sources patch cleanly and gain the accessor.
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${KGGML_SD_SRC_DIR}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/ok" -P
        "${KGGML_SD_PATCH_SCRIPT}"
    RESULT_VARIABLE _result
    ERROR_VARIABLE _error
)
if(NOT _result EQUAL 0)
    message(FATAL_ERROR "patching the pinned stable-diffusion.cpp failed: ${_error}")
endif()
file(READ "${KGGML_SD_WORK_DIR}/ok/stable-diffusion.cpp" _patched)
foreach(
    _needle
    "int kggml_sd_spatial_multiple(const sd_ctx_t* sd_ctx) {"
    "sd_spatial.hpp"
    "sd_phase.hpp"
    "encode_to_vae_latents(const sd::Tensor<float>& x) {\n        kggml_sd_phase_scope kggml_phase(KGGML_DIFFUSION_PHASE_VAE_ENCODE);"
    "bool decode_video = false) {\n        kggml_sd_phase_scope kggml_phase(KGGML_DIFFUSION_PHASE_VAE_DECODE);"
    "sd_lora_check.inl"
    "void kggml_sd_free_compute_buffers(sd_ctx_t* sd_ctx) noexcept {"
    "kggml_lora_merge_incomplete = true;"
    "curr_lora_state.erase(kv.first);"
    "sd_preview.hpp"
    "return SamplePreviewContext{kggml_sd_preview_callback(), nullptr, kggml_sd_preview_mode()};"
    "if (kggml_sd_preview_due(step, true) && preview.callback != nullptr) {"
    "bool is_noisy) {\n        kggml_sd_preview_scope kggml_preview;"
    "get_param_tensors_p(preview_vae, vae_mmap, \"tae\");"
    "if (preview_vae && preview_mode == PREVIEW_TAE) {"
    "sd_batch.hpp"
    "        kggml_sd_image_begin(b);"
    "kggml_sd_image_ready(static_cast<int>(i), tensor_to_sd_image(image));"
    "sd_cache.hpp"
    "        kggml_sd_steps_cached(cache_runtime.easycache.total_steps_skipped"
    "int32_t kggml_sd_cache_modes(const sd_ctx_t* sd_ctx) noexcept {"
    "control_net = kggml_sd_create_control_net("
    "kggml_sd_load_control_net(*control_net, sd_ctx_params->control_net_path, n_threads);"
    "throw std::runtime_error(\"the ControlNet failed (a graph compute failed)\");"
    "(sd_version_is_control(sd_ctx->sd->version) || sd_ctx->sd->version == VERSION_FLEX_2)) {"
)
    string(FIND "${_patched}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched stable-diffusion.cpp lacks `${_needle}`")
    endif()
endforeach()

# #567: the timestep is clamped before CompVisDenoiser::t_to_sigma() uses it as an index.
file(READ "${KGGML_SD_WORK_DIR}/ok/denoiser.hpp" _denoiser)
string(
    REGEX MATCH
        "std::max\\(0\\.0f, std::min\\(t, static_cast<float>\\(TIMESTEPS - 1\\)\\)\\);[^\n]*\n        int low_idx     = static_cast<int>\\(std::floor\\(t\\)\\);"
    _clamp
    "${_denoiser}"
)
if(_clamp STREQUAL "")
    message(FATAL_ERROR "the patched denoiser.hpp does not clamp the timestep in t_to_sigma()")
endif()
foreach(_file sample-cache.h sample-cache.cpp)
    if(NOT EXISTS "${KGGML_SD_WORK_DIR}/ok/${_file}")
        message(FATAL_ERROR "${_file} was not copied next to the patched denoiser.hpp")
    endif()
endforeach()

# A copy without each accessor makes the patch fail, naming #304.
foreach(_needle "int get_vae_scale_factor() {" "int get_diffusion_model_down_factor() {" "void align_image_size(")
    string(MAKE_C_IDENTIFIER "${_needle}" _name)
    set(_src "${KGGML_SD_WORK_DIR}/src-${_name}")
    file(MAKE_DIRECTORY "${_src}")
    foreach(_file IN LISTS _files)
        file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
        if(_file STREQUAL "stable-diffusion.cpp")
            string(REPLACE "${_needle}" "kggml_renamed_by_test(" _content "${_content}")
        endif()
        file(WRITE "${_src}/${_file}" "${_content}")
    endforeach()
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-${_name}" -P
            "${KGGML_SD_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching succeeded although stable-diffusion.cpp lacks `${_needle}`")
    endif()
    string(FIND "${_error}" "(#304)" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "patching without `${_needle}` failed for another reason: ${_error}")
    endif()
endforeach()

# #291: a copy without either function the phase scopes go into makes the patch fail, naming #291.
foreach(
    _needle
    "    sd::Tensor<float> encode_to_vae_latents(const sd::Tensor<float>& x) {"
    "    sd::Tensor<float> decode_first_stage(const sd::Tensor<float>& x, bool decode_video = false) {"
)
    string(MAKE_C_IDENTIFIER "${_needle}" _name)
    set(_src "${KGGML_SD_WORK_DIR}/src-${_name}")
    file(MAKE_DIRECTORY "${_src}")
    foreach(_file IN LISTS _files)
        file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
        if(_file STREQUAL "stable-diffusion.cpp")
            string(REPLACE "${_needle}" "    sd::Tensor<float> kggml_renamed_by_test() {" _content "${_content}")
        endif()
        file(WRITE "${_src}/${_file}" "${_content}")
    endforeach()
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-${_name}" -P
            "${KGGML_SD_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching succeeded although stable-diffusion.cpp lacks `${_needle}`")
    endif()
    string(FIND "${_error}" "(#291" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "patching without `${_needle}` failed for another reason: ${_error}")
    endif()
endforeach()

# #410: upstream's process-wide preview settings are gone from the sampler (each test now asks the calling thread's
# generation), and a copy without one of the patched preview sites makes the patch fail, naming #410.
foreach(_needle "sd_should_preview_denoised()" "sd_should_preview_noisy()" "sd_get_preview_mode()")
    string(FIND "${_patched}" "${_needle}" _position)
    if(NOT _position EQUAL -1)
        message(FATAL_ERROR "the patched stable-diffusion.cpp still calls `${_needle}`")
    endif()
endforeach()
foreach(
    _needle
    "if (sd_should_preview_noisy() && preview.callback != nullptr) {"
    "        return SamplePreviewContext{sd_get_preview_callback(),"
)
    string(MAKE_C_IDENTIFIER "${_needle}" _name)
    set(_src "${KGGML_SD_WORK_DIR}/src-${_name}")
    file(MAKE_DIRECTORY "${_src}")
    foreach(_file IN LISTS _files)
        file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
        if(_file STREQUAL "stable-diffusion.cpp")
            string(REPLACE "${_needle}" "kggml_renamed_by_test();" _content "${_content}")
        endif()
        file(WRITE "${_src}/${_file}" "${_content}")
    endforeach()
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-${_name}" -P
            "${KGGML_SD_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching succeeded although stable-diffusion.cpp lacks `${_needle}`")
    endif()
    string(FIND "${_error}" "(#410" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "patching without `${_needle}` failed for another reason: ${_error}")
    endif()
endforeach()

# #422: a copy without one of the patched batch sites makes the patch fail, naming #422.
foreach(
    _needle
    "        LOG_INFO(\"generating image: %i/%i - seed %\" PRId64, b + 1, request.batch_count, cur_seed);"
    "        sd::Tensor<float> image = sd_ctx->sd->decode_first_stage(final_latents[i]);"
    "        decoded_images.push_back(std::move(image));"
)
    string(MAKE_C_IDENTIFIER "${_needle}" _name)
    set(_src "${KGGML_SD_WORK_DIR}/src-${_name}")
    file(MAKE_DIRECTORY "${_src}")
    foreach(_file IN LISTS _files)
        file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
        if(_file STREQUAL "stable-diffusion.cpp")
            string(REPLACE "${_needle}" "kggml_renamed_by_test();" _content "${_content}")
        endif()
        file(WRITE "${_src}/${_file}" "${_content}")
    endforeach()
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-${_name}" -P
            "${KGGML_SD_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching succeeded although stable-diffusion.cpp lacks `${_needle}`")
    endif()
    string(FIND "${_error}" "(#422" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "patching without `${_needle}` failed for another reason: ${_error}")
    endif()
endforeach()

# #423: a copy without the patched cache site makes the patch fail, naming #423.
foreach(_needle "        sd_sample::log_sample_cache_summary(cache_runtime, steps);")
    string(MAKE_C_IDENTIFIER "${_needle}" _name)
    set(_src "${KGGML_SD_WORK_DIR}/src-${_name}")
    file(MAKE_DIRECTORY "${_src}")
    foreach(_file IN LISTS _files)
        file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
        if(_file STREQUAL "stable-diffusion.cpp")
            string(REPLACE "${_needle}" "kggml_renamed_by_test();" _content "${_content}")
        endif()
        file(WRITE "${_src}/${_file}" "${_content}")
    endforeach()
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-${_name}" -P
            "${KGGML_SD_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching succeeded although stable-diffusion.cpp lacks `${_needle}`")
    endif()
    string(FIND "${_error}" "(#423" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "patching without `${_needle}` failed for another reason: ${_error}")
    endif()
endforeach()

# #411: the patched lora.hpp throws instead of asserting on a delta of the wrong size, and pmid.hpp is copied next to it.
file(READ "${KGGML_SD_WORK_DIR}/ok/lora.hpp" _patched_lora)
foreach(
    _needle
    "sd_lora.hpp"
    "throw kggml::diffusion::LoraMismatch("
    "return ggml_cast(ctx, a, GGML_TYPE_F32);"
    "(a graph compute failed)"
)
    string(FIND "${_patched_lora}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched lora.hpp lacks `${_needle}`")
    endif()
endforeach()
string(FIND "${_patched_lora}" "GGML_ASSERT(ggml_nelements(diff) == ggml_nelements(model_tensor));" _position)
if(NOT _position EQUAL -1)
    message(FATAL_ERROR "the patched lora.hpp still asserts on the delta size")
endif()
if(NOT EXISTS "${KGGML_SD_WORK_DIR}/ok/pmid.hpp")
    message(FATAL_ERROR "pmid.hpp was not copied next to the patched lora.hpp")
endif()

# #411: a copy whose lora.hpp lacks the delta size assert makes the patch fail, naming #411.
set(_src "${KGGML_SD_WORK_DIR}/src-lora")
file(MAKE_DIRECTORY "${_src}")
foreach(_file IN LISTS _files)
    file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
    if(_file STREQUAL "lora.hpp")
        string(
            REPLACE "GGML_ASSERT(ggml_nelements(diff) == ggml_nelements(model_tensor));"
            "kggml_renamed_by_test();"
            _content
            "${_content}"
        )
    endif()
    file(WRITE "${_src}/${_file}" "${_content}")
endforeach()
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-lora" -P
        "${KGGML_SD_PATCH_SCRIPT}"
    RESULT_VARIABLE _result
    ERROR_VARIABLE _error
)
if(_result EQUAL 0)
    message(FATAL_ERROR "patching succeeded although lora.hpp lacks the delta size assert")
endif()
string(FIND "${_error}" "(#411" _position)
if(_position EQUAL -1)
    message(FATAL_ERROR "patching without the lora.hpp assert failed for another reason: ${_error}")
endif()

# #419: control.hpp and preprocessing.hpp are patched too, and util.cpp is copied next to the latter.
file(READ "${KGGML_SD_WORK_DIR}/ok/control.hpp" _patched_control)
file(READ "${KGGML_SD_WORK_DIR}/ok/preprocessing.hpp" _patched_preprocessing)
string(FIND "${_patched_control}" "model_channels  = kggml_sd_control_channels();" _width)
string(FIND "${_patched_control}" "sd_control.inl" _helpers)
string(FIND "${_patched_preprocessing}" "if (angle < 22.5f || angle >= 157.5f) {" _canny)
if(_width EQUAL -1 OR _helpers EQUAL -1 OR _canny EQUAL -1)
    message(FATAL_ERROR "the patched control.hpp or preprocessing.hpp lacks a #419 change")
endif()
if(NOT EXISTS "${KGGML_SD_WORK_DIR}/ok/util.cpp")
    message(FATAL_ERROR "util.cpp was not copied next to the patched preprocessing.hpp")
endif()

# #578: log_printf() of the util.cpp copy formats into a buffer per thread.
file(READ "${KGGML_SD_WORK_DIR}/ok/util.cpp" _patched_util)
string(FIND "${_patched_util}" "    thread_local static char log_buffer[LOG_BUFFER_SIZE + 1];" _log_buffer)
if(_log_buffer EQUAL -1)
    message(FATAL_ERROR "the patched util.cpp lacks the #578 thread-local log buffer")
endif()

# #524: its Windows file calls take UTF-8 names.
string(FIND "${_patched_util}" "A(filename.c_str())" _ansi_attributes)
string(FIND "${_patched_util}" "CreateFileA(" _ansi_open)
string(FIND "${_patched_util}" "CreateFileW(\n        kggml::utf8_path(filename).c_str()," _wide_open)
if(NOT _ansi_attributes EQUAL -1 OR NOT _ansi_open EQUAL -1 OR _wide_open EQUAL -1)
    message(FATAL_ERROR "the patched util.cpp still opens files with ANSI names (#524)")
endif()

# #419: a copy without one of the patched ControlNet or Canny sites makes the patch fail, naming #419.
set(_index 0)
foreach(
    _needle
    "control_net = std::make_shared<ControlNet>("
    "if (!control_net->load_from_file("
    "LOG_ERROR(\"controlnet compute failed\")"
    "if (!control_image_tensor.empty() && !sd_ctx->sd->vae_decode_only) {"
    "int model_channels  = 320"
    "#endif  // __CONTROL_HPP__"
    "if ((0 >= angle && angle < 22.5f)"
    "(cur >= q && cur >= r) ? cur : 0.0f"
    "    normalize_tensor(&G)"
    "if (img_v >= ht) {"
    "ix <= img->shape()[0] - 3"
    "bool has_strong_neighbor ="
)
    math(EXPR _index "${_index} + 1")
    set(_src "${KGGML_SD_WORK_DIR}/src-419-${_index}")
    file(MAKE_DIRECTORY "${_src}")
    foreach(_file IN LISTS _files ITEMS model.cpp control.hpp preprocessing.hpp util.cpp)
        file(READ "${KGGML_SD_SRC_DIR}/${_file}" _content)
        string(REPLACE "${_needle}" "kggml_renamed_by_test" _content "${_content}")
        file(WRITE "${_src}/${_file}" "${_content}")
    endforeach()
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${_src}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/out-419" -P
            "${KGGML_SD_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching succeeded although stable-diffusion.cpp lacks `${_needle}`")
    endif()
    string(FIND "${_error}" "(#419" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "patching without `${_needle}` failed for another reason: ${_error}")
    endif()
endforeach()

file(REMOVE_RECURSE "${KGGML_SD_WORK_DIR}")
message(STATUS "kggml-sd-patch.cmake (#304, #291, #410, #411, #419, #422, #423): OK")
