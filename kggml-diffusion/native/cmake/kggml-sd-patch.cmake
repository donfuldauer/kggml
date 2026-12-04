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

function(kggml_patch_stable_diffusion src_dir out_dir)
    file(MAKE_DIRECTORY "${out_dir}")

    file(READ "${src_dir}/conditioner.hpp" _conditioner)
    _kggml_sd_assert_to_throw(_conditioner 15 "conditioner.hpp")
    _kggml_sd_write_if_changed("${out_dir}/conditioner.hpp" "${_conditioner}")

    file(READ "${src_dir}/stable-diffusion.cpp" _sd)
    _kggml_sd_assert_to_throw(_sd 3 "stable-diffusion.cpp")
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
