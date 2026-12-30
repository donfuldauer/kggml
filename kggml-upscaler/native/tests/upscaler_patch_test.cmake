# CTest script (#292): checks cmake/kggml-upscaler-patch.cmake against the pinned stable-diffusion.cpp sources.
# - The patched copy of src/upscaler.cpp frees new_upscaler_ctx()'s allocations when load_from_file() throws, and no
#   longer resets ggml's process-wide logger; its upscale_tensor() frees the compute buffer on every exit (B042).
# - The patched copy of src/util.cpp formats log lines into a thread_local buffer.
# - Patching fails (configuring would fail) when a copy lacks any patched site.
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
foreach(
    _needle
    "kggml_load_ok = upscaler_ctx->upscaler->load_from_file("
    "free(upscaler_ctx);\n        throw;"
    "} kggml_compute_buffer_guard{esrgan_upscaler.get()};"
)
    string(FIND "${_patched}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched upscaler.cpp lacks `${_needle}`")
    endif()
endforeach()
string(FIND "${_patched}" "ggml_log_set(ggml_log_callback_default" _position)
if(NOT _position EQUAL -1)
    message(FATAL_ERROR "the patched upscaler.cpp still resets ggml's logger")
endif()

file(READ "${KGGML_SD_WORK_DIR}/ok/util.cpp" _patched_util)
string(FIND "${_patched_util}" "thread_local static char log_buffer[" _position)
if(_position EQUAL -1)
    message(FATAL_ERROR "the patched util.cpp does not make log_printf()'s buffer thread_local")
endif()
string(FIND "${_patched_util}" "CreateFileA(" _position)
if(NOT _position EQUAL -1)
    message(FATAL_ERROR "the patched util.cpp still opens files with ANSI names (#524)")
endif()

# A source without the patched sites is refused.
foreach(
    _case
    "upscaler.cpp|ggml_log_set(ggml_log_callback_default, nullptr);"
    "upscaler.cpp|->load_from_file(esrgan_path, offload_params_to_cpu"
    "upscaler.cpp|UpscalerGGML::upscale_tensor(const sd::Tensor<float>& input_tensor) {"
    "util.cpp|static char log_buffer[LOG_BUFFER_SIZE + 1];"
    "util.cpp|CreateFileA("
    "util.cpp|GetFileAttributesA(path.c_str())"
)
    string(FIND "${_case}" "|" _bar)
    string(SUBSTRING "${_case}" 0 ${_bar} _file)
    math(EXPR _bar "${_bar} + 1")
    string(SUBSTRING "${_case}" ${_bar} -1 _site)
    file(REMOVE_RECURSE "${KGGML_SD_WORK_DIR}/src")
    file(MAKE_DIRECTORY "${KGGML_SD_WORK_DIR}/src")
    foreach(_copy upscaler.cpp util.cpp)
        file(COPY "${KGGML_SD_SRC_DIR}/${_copy}" DESTINATION "${KGGML_SD_WORK_DIR}/src")
    endforeach()
    file(READ "${KGGML_SD_SRC_DIR}/${_file}" _source)
    string(REPLACE "${_site}" "/* removed */" _source "${_source}")
    file(WRITE "${KGGML_SD_WORK_DIR}/src/${_file}" "${_source}")
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_SD_SRC_DIR=${KGGML_SD_WORK_DIR}/src"
            "-DKGGML_SD_OUT_DIR=${KGGML_SD_WORK_DIR}/bad" -P "${KGGML_UPSCALER_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(_result EQUAL 0)
        message(FATAL_ERROR "patching a src/${_file} without `${_site}` did not fail")
    endif()
endforeach()
message(STATUS "upscaler patch: OK")
