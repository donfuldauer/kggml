# CTest script (#402): checks cmake/kggml-transcribe-patch.cmake against the pinned transcribe.cpp sources.
# - The patched src/transcribe.cpp installs no ggml backend-registration filter, leaves ggml's log callback alone,
#   reports no device UUID and refuses legacy .bin files.
# - The patched src/transcribe-arch.cpp registers exactly the requested families and then the add-on ones (#403).
# - Both libraries use the patched debug helper, with one-time initialization and per-thread chunk prefixes (#495).
# - Patching fails (configuring would fail) when a copy lacks any patched site, or for an unknown family.
#
# cmake -DKGGML_TRANSCRIBE_SRC_DIR=<transcribe.cpp src> -DKGGML_TRANSCRIBE_PATCH_SCRIPT=<kggml-transcribe-patch.cmake>
#       -DKGGML_TRANSCRIBE_WORK_DIR=<scratch dir> -P transcribe_patch_test.cmake

foreach(_var KGGML_TRANSCRIBE_SRC_DIR KGGML_TRANSCRIBE_PATCH_SCRIPT KGGML_TRANSCRIBE_WORK_DIR)
    if(NOT DEFINED ${_var})
        message(FATAL_ERROR "transcribe_patch_test.cmake: ${_var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE "${KGGML_TRANSCRIBE_WORK_DIR}")

function(_patch src out families result_var)
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" "-DKGGML_TRANSCRIBE_SRC_DIR=${src}" "-DKGGML_TRANSCRIBE_OUT_DIR=${out}"
            "-DKGGML_TRANSCRIBE_FAMILIES=${families}" -P "${KGGML_TRANSCRIBE_PATCH_SCRIPT}"
        RESULT_VARIABLE _result
        OUTPUT_QUIET
        ERROR_VARIABLE _error
    )
    set(${result_var} "${_result}" PARENT_SCOPE)
    set(${result_var}_error "${_error}" PARENT_SCOPE)
endfunction()

_patch("${KGGML_TRANSCRIBE_SRC_DIR}" "${KGGML_TRANSCRIBE_WORK_DIR}/ok" "moonshine_streaming" _ok)
if(NOT _ok EQUAL 0)
    message(FATAL_ERROR "patching the pinned transcribe.cpp failed: ${_ok_error}")
endif()
file(READ "${KGGML_TRANSCRIBE_WORK_DIR}/ok/transcribe.cpp" _patched)
foreach(
    _needle
    "s_backend_reg_filter_installed = (static_cast<void>(&backend_reg_filter), false);"
    "static_cast<void>(&transcribe_ggml_log_bridge);"
    "staged.device_uuid  = nullptr;"
    "return TRANSCRIBE_ERR_UNSUPPORTED_ARCH;"
)
    string(FIND "${_patched}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched transcribe.cpp lacks `${_needle}`")
    endif()
endforeach()
foreach(
    _gone
    "ggml_backend_set_reg_filter(&backend_reg_filter)"
    "ggml_log_set(&transcribe_ggml_log_bridge"
    "= props.device_uuid"
    "load_from_bin_header(path"
)
    string(FIND "${_patched}" "${_gone}" _position)
    if(NOT _position EQUAL -1)
        message(FATAL_ERROR "the patched transcribe.cpp still calls `${_gone}`")
    endif()
endforeach()

file(READ "${KGGML_TRANSCRIBE_WORK_DIR}/ok/transcribe-arch.cpp" _registry)
string(REGEX MATCHALL "&[a-z0-9_]+::arch," _entries "${_registry}")
if(NOT _entries STREQUAL "&moonshine_streaming::arch,")
    message(FATAL_ERROR "the patched architecture registry lists `${_entries}`, expected only moonshine_streaming")
endif()
# #403: an unlisted family is looked up among the families add-on modules registered.
string(FIND "${_registry}" "return kggml_transcribe_find_addon_arch(name);" _position)
if(_position EQUAL -1)
    message(FATAL_ERROR "the patched architecture registry does not consult the add-on families")
endif()

file(READ "${KGGML_TRANSCRIBE_WORK_DIR}/ok/transcribe-debug.cpp" _debug)
foreach(
    _needle
    "std::call_once(g_init"
    "g_enabled.load(std::memory_order_acquire)"
    "thread_local std::vector<std::string> g_name_prefix_stack"
)
    string(FIND "${_debug}" "${_needle}" _position)
    if(_position EQUAL -1)
        message(FATAL_ERROR "the patched transcribe-debug.cpp lacks `${_needle}`")
    endif()
endforeach()

_patch("${KGGML_TRANSCRIBE_SRC_DIR}" "${KGGML_TRANSCRIBE_WORK_DIR}/unknown" "no_such_family" _unknown)
if(_unknown EQUAL 0)
    message(FATAL_ERROR "patching with an unknown model family did not fail")
endif()

# A source without one of the patched sites is refused.
foreach(
    _case
    "transcribe.cpp|ggml_backend_set_reg_filter(&backend_reg_filter);"
    "transcribe.cpp|ggml_log_set(&transcribe_ggml_log_bridge, nullptr);"
    "transcribe.cpp|staged.device_uuid  = props.device_uuid;"
    "transcribe.cpp|transcribe::whisper::load_from_bin_header(path, out);"
    "transcribe-arch.cpp|static const Arch * const k_archs[] = {"
    "transcribe-arch.cpp|const Arch * find_arch(const char * name) {"
    "transcribe-debug.cpp|#include <cmath>"
    "transcribe-debug.cpp|bool        g_initialized = false;"
    "transcribe-debug.cpp|std::vector<std::string> g_name_prefix_stack;"
    "transcribe-debug.cpp|return g_initialized && g_enabled;"
)
    string(FIND "${_case}" "|" _bar)
    string(SUBSTRING "${_case}" 0 ${_bar} _file)
    math(EXPR _bar "${_bar} + 1")
    string(SUBSTRING "${_case}" ${_bar} -1 _site)
    file(REMOVE_RECURSE "${KGGML_TRANSCRIBE_WORK_DIR}/src")
    file(MAKE_DIRECTORY "${KGGML_TRANSCRIBE_WORK_DIR}/src")
    foreach(_copy transcribe.cpp transcribe-arch.cpp transcribe-debug.cpp)
        file(COPY "${KGGML_TRANSCRIBE_SRC_DIR}/${_copy}" DESTINATION "${KGGML_TRANSCRIBE_WORK_DIR}/src")
    endforeach()
    file(READ "${KGGML_TRANSCRIBE_SRC_DIR}/${_file}" _source)
    string(REPLACE "${_site}" "/* removed */" _source "${_source}")
    file(WRITE "${KGGML_TRANSCRIBE_WORK_DIR}/src/${_file}" "${_source}")
    _patch("${KGGML_TRANSCRIBE_WORK_DIR}/src" "${KGGML_TRANSCRIBE_WORK_DIR}/bad" "moonshine_streaming" _bad)
    if(_bad EQUAL 0)
        message(FATAL_ERROR "patching a src/${_file} without `${_site}` did not fail")
    endif()
endforeach()
message(STATUS "transcribe patch: OK")
