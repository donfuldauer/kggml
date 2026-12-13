# CTest script (#292): checks cmake/kggml-upscaler-patch.cmake against the pinned stable-diffusion.cpp sources.
# - The patched copy of src/upscaler.cpp frees new_upscaler_ctx()'s allocations when load_from_file() throws, and no
#   longer resets ggml's process-wide logger.
# - Patching fails (configuring would fail) when a copy lacks either patched site.
#
# cmake -DKGGML_SD_SRC_DIR=<stable-diffusion.cpp src> -DKGGML_UPSCALER_PATCH_SCRIPT=<kggml-upscaler-patch.cmake>
#       -DKGGML_SD_WORK_DIR=<scratch dir> -P upscaler_patch_test.cmake

foreach(_var KGGML_SD_SRC_DIR KGGML_UPSCALER_PATCH_SCRIPT KGGML_SD_WORK_DIR)
    if(NOT DEFINED ${_var})
        message(FATAL_ERROR "upscaler_patch_test.cmake: ${_var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE "${KGGML_SD_WORK_DIR}")

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${KGGML_SD_SRC_DIR}" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/ok" -P
        "${KGGML_UPSCALER_PATCH_SCRIPT}"
    RESULT_VARIABLE _result
    ERROR_VARIABLE _error
)
if(NOT _result EQUAL 0)
    message(FATAL_ERROR "patching the pinned src/upscaler.cpp failed: ${_error}")
endif()
file(READ "${KGGML_SD_WORK_DIR}/ok/upscaler.cpp" _patched)
foreach(_needle "kggml_load_ok = upscaler_ctx->upscaler->load_from_file(" "free(upscaler_ctx);\n        throw;")
    string(FIND "${_patched}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched upscaler.cpp lacks `${_needle}`")
    endif()
endforeach()
string(FIND "${_patched}" "ggml_log_set(ggml_log_callback_default" _position)
if(NOT _position EQUAL -1)
    message(FATAL_ERROR "the patched upscaler.cpp still resets ggml's logger")
endif()

# A source without the patched sites is refused.
foreach(_site "ggml_log_set(ggml_log_callback_default, nullptr);" "->load_from_file(esrgan_path, offload_params_to_cpu")
    file(MAKE_DIRECTORY "${KGGML_SD_WORK_DIR}/src")
    file(READ "${KGGML_SD_SRC_DIR}/upscaler.cpp" _source)
    string(REPLACE "${_site}" "/* removed */" _source "${_source}")
    file(WRITE "${KGGML_SD_WORK_DIR}/src/upscaler.cpp" "${_source}")
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${KGGML_SD_WORK_DIR}/src" "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/bad"
            -P "${KGGML_UPSCALER_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching a src/upscaler.cpp without `${_site}` did not fail")
    endif()
endforeach()
message(STATUS "upscaler patch: OK")
