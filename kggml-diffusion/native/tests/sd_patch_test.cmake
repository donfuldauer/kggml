# CTest script (#304, #291, #410): checks cmake/kggml-sd-patch.cmake against the pinned stable-diffusion.cpp sources.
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
set(_files conditioner.hpp stable-diffusion.cpp diffusion_model.hpp hidream_o1.hpp)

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
    "sd_preview.hpp"
    "return SamplePreviewContext{kggml_sd_preview_callback(), nullptr, kggml_sd_preview_mode()};"
    "if (kggml_sd_preview_due(step, true) && preview.callback != nullptr) {"
    "bool is_noisy) {\n        kggml_sd_preview_scope kggml_preview;"
    "get_param_tensors_p(preview_vae, vae_mmap, \"tae\");"
)
    string(FIND "${_patched}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched stable-diffusion.cpp lacks `${_needle}`")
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

file(REMOVE_RECURSE "${KGGML_SD_WORK_DIR}")
message(STATUS "kggml-sd-patch.cmake (#304, #291, #410): OK")
