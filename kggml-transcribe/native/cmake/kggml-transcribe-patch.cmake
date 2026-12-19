# Kggml patches of the pinned transcribe.cpp (#402), applied to copies in the build tree; the submodule is never
# modified. They let transcribe.cpp's src/ compile against :kggml-runtime's unpatched ggml (transcribe.cpp vendors a
# ggml with six downstream patches, two of which add API its dispatcher calls) and compile only the model families
# Kggml ships (docs/spikes/STT_ENGINES.md, section 1):
#
# - src/transcribe.cpp:
#   - drops the ggml_backend_set_reg_filter() call (an API of transcribe.cpp's patched ggml). :kggml-runtime owns
#     backend registration (kggml_runtime_load_backend); transcribe.cpp's allowed-backend mask still filters the
#     devices it uses.
#   - keeps transcribe_log_set() from replacing ggml's log callback: :kggml-runtime routes ggml's log
#     (kggml_runtime_set_log_callback), and transcribe.cpp's own messages still reach the transcribe log sink.
#   - reports transcribe_device_info.device_uuid as NULL ("unknown", which transcribe.h allows): ggml's
#     ggml_backend_dev_props has no device_uuid without the patch.
#   - rejects legacy ggml `.bin` files with TRANSCRIBE_ERR_UNSUPPORTED_ARCH instead of calling the whisper and
#     silero_vad families' .bin loaders, which are not compiled (src/kggml_transcribe.cpp maps it to a typed error).
# - src/transcribe-arch.cpp: the architecture registry, regenerated to list only the compiled families
#   (KGGML_TRANSCRIBE_FAMILIES), so the other families' code is never linked. A name it does not list is looked up in
#   the families the engine's add-on modules registered at run time (#403; kggml_transcribe_addon.h,
#   src/addon.cpp: kggml_transcribe_find_addon_arch()).
#
# Every pattern must match exactly once: if a transcribe.cpp bump changes a patched site, configuring fails here
# instead of silently building an unpatched library. The copies' quoted includes fall through to the submodule's src/
# include directory.
#
# Use from CMake:   kggml_patch_transcribe(<transcribe.cpp src dir> <output dir> <family>...)
# Or as a script:   cmake -DKGGML_TRANSCRIBE_SRC_DIR=<src dir> -DKGGML_TRANSCRIBE_OUT_DIR=<output dir>
#                         -DKGGML_TRANSCRIBE_FAMILIES=<family;...> -P kggml-transcribe-patch.cmake

# Replaces the single occurrence of `old` in the variable named `var`; fails when it occurs zero or several times.
function(_kggml_transcribe_replace_once var old new what)
    set(_text "${${var}}")
    string(FIND "${_text}" "${old}" _first)
    if(_first EQUAL -1)
        message(FATAL_ERROR "kggml-transcribe patch '${what}': pattern not found (transcribe.cpp changed?)")
    endif()
    string(FIND "${_text}" "${old}" _last REVERSE)
    if(NOT _first EQUAL _last)
        message(FATAL_ERROR "kggml-transcribe patch '${what}': pattern found more than once")
    endif()
    string(REPLACE "${old}" "${new}" _text "${_text}")
    set(${var} "${_text}" PARENT_SCOPE)
endfunction()

# Writes `content` to `path` only when it differs, so an unchanged patch does not rebuild the copy.
function(_kggml_transcribe_write path content)
    if(EXISTS "${path}")
        file(READ "${path}" _old)
        if(_old STREQUAL content)
            return()
        endif()
    endif()
    file(WRITE "${path}" "${content}")
endfunction()

function(kggml_patch_transcribe src_dir out_dir)
    set(_families ${ARGN})
    if(NOT _families)
        message(FATAL_ERROR "kggml_patch_transcribe: no model family given")
    endif()
    file(MAKE_DIRECTORY "${out_dir}")

    # --- src/transcribe.cpp ---------------------------------------------------------------------------------------
    file(READ "${src_dir}/transcribe.cpp" _dispatcher)
    _kggml_transcribe_replace_once(_dispatcher
[=[static const bool s_backend_reg_filter_installed = [] {
    ggml_backend_set_reg_filter(&backend_reg_filter);
    return true;
}();
]=]
[=[// kggml #402: ggml_backend_set_reg_filter() exists only in transcribe.cpp's patched ggml; :kggml-runtime registers
// the backends. The filter stays referenced (no unused-function warning) but is never installed.
[[maybe_unused]] static const bool s_backend_reg_filter_installed = (static_cast<void>(&backend_reg_filter), false);
]=]
        "#402 backend registration filter"
    )
    _kggml_transcribe_replace_once(_dispatcher
        "    ggml_log_set(&transcribe_ggml_log_bridge, nullptr);\n"
        "    static_cast<void>(&transcribe_ggml_log_bridge); // kggml #402: :kggml-runtime owns ggml's log callback\n"
        "#402 ggml log callback"
    )
    _kggml_transcribe_replace_once(_dispatcher
        "    staged.device_uuid  = props.device_uuid;\n"
        "    staged.device_uuid  = nullptr; // kggml #402: ggml_backend_dev_props has no device_uuid upstream\n"
        "#402 device uuid"
    )
    _kggml_transcribe_replace_once(_dispatcher
[=[    if (magic == 0x67676d6cu) {
        auto header = [&](transcribe_model ** out) {
            return silero_bin ? transcribe::silero_vad::load_from_bin_header(path, out) :
                                transcribe::whisper::load_from_bin_header(path, out);
        };
        auto weights = [&](transcribe_model * model) {
            return silero_bin ? transcribe::silero_vad::load_from_bin_weights(params, model) :
                                transcribe::whisper::load_from_bin_weights(params, model);
        };
        return load_phases(params, header, weights, out_model);
    }
]=]
[=[    if (magic == 0x67676d6cu) {
        // kggml #402: legacy ggml .bin files belong to the whisper / silero_vad families, which Kggml does not compile.
        static_cast<void>(silero_bin);
        return TRANSCRIBE_ERR_UNSUPPORTED_ARCH;
    }
]=]
        "#402 legacy .bin loader"
    )
    _kggml_transcribe_write("${out_dir}/transcribe.cpp" "${_dispatcher}")

    # --- src/transcribe-arch.cpp -------------------------------------------------------------------------------------
    file(READ "${src_dir}/transcribe-arch.cpp" _registry)
    string(FIND "${_registry}" "    static const Arch * const k_archs[] = {" _begin)
    if(_begin EQUAL -1)
        message(FATAL_ERROR "kggml-transcribe patch '#402 architecture registry': k_archs not found")
    endif()
    string(SUBSTRING "${_registry}" ${_begin} -1 _tail)
    string(FIND "${_tail}" "    };\n" _end)
    if(_end EQUAL -1)
        message(FATAL_ERROR "kggml-transcribe patch '#402 architecture registry': end of k_archs not found")
    endif()
    string(SUBSTRING "${_tail}" 0 ${_end} _old_list)
    set(_new_list "    // kggml #402: only the families compiled into this library (KGGML_TRANSCRIBE_FAMILIES).\n")
    string(APPEND _new_list "    static const Arch * const k_archs[] = {\n")
    foreach(_family IN LISTS _families)
        if(NOT _family MATCHES "^[a-z0-9_]+$")
            message(FATAL_ERROR "kggml-transcribe: invalid model family name '${_family}'")
        endif()
        string(FIND "${_old_list}" "&${_family}::arch," _known)
        if(_known EQUAL -1)
            message(FATAL_ERROR "kggml-transcribe: model family '${_family}' is not in transcribe.cpp's registry")
        endif()
        string(APPEND _new_list "        &${_family}::arch,\n")
    endforeach()
    _kggml_transcribe_replace_once(_registry "${_old_list}" "${_new_list}" "#402 architecture registry"
    )
    _kggml_transcribe_replace_once(_registry
        "const Arch * find_arch(const char * name) {\n"
[=[// kggml #403: the families the engine's add-on modules registered (src/addon.cpp).
const Arch * kggml_transcribe_find_addon_arch(const char * name);

const Arch * find_arch(const char * name) {
]=]
        "#403 add-on registry declaration"
    )
    _kggml_transcribe_replace_once(_registry
[=[        if (std::strcmp(a->name, name) == 0) {
            return a;
        }
    }
    return nullptr;
}
]=]
[=[        if (std::strcmp(a->name, name) == 0) {
            return a;
        }
    }
    return kggml_transcribe_find_addon_arch(name); // kggml #403: a family an add-on module registered, or nullptr
}
]=]
        "#403 add-on registry lookup"
    )
    _kggml_transcribe_write("${out_dir}/transcribe-arch.cpp" "${_registry}")
endfunction()

if(CMAKE_SCRIPT_MODE_FILE AND CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT KGGML_TRANSCRIBE_SRC_DIR OR NOT KGGML_TRANSCRIBE_OUT_DIR OR NOT KGGML_TRANSCRIBE_FAMILIES)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_TRANSCRIBE_SRC_DIR=<dir> -DKGGML_TRANSCRIBE_OUT_DIR=<dir> "
            "-DKGGML_TRANSCRIBE_FAMILIES=<family;...> -P kggml-transcribe-patch.cmake"
        )
    endif()
    kggml_patch_transcribe("${KGGML_TRANSCRIBE_SRC_DIR}" "${KGGML_TRANSCRIBE_OUT_DIR}" ${KGGML_TRANSCRIBE_FAMILIES})
endif()
