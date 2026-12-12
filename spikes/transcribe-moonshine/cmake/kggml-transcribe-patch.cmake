# Configure-time patching for the spike (same pattern as kggml-whisper's kggml-whisper-patch.cmake): the submodule stays
# pristine, patched copies are written to the build tree.
#
# 1. src/transcribe.cpp uses two APIs that only transcribe.cpp's patched ggml has:
#    - ggml_backend_set_reg_filter (patches/ggml/0002-backend-reg-filter.patch): an allowed-backend mask consulted while
#      ggml registers backends. kggml's runtime owns backend registration (kggml_runtime_load_backend), so the filter is
#      dropped; transcribe_init_backends_ex's mask then only limits which registered devices transcribe.cpp uses.
#    - ggml_backend_dev_props::device_uuid (0006-dev-props-device-uuid.patch): reported as NULL ("unknown", which the
#      public header already allows).
# 2. src/transcribe-arch.cpp lists every family; it is regenerated for the families being compiled.
function(kggml_transcribe_patch src_dir out_dir families)
    file(READ "${src_dir}/transcribe.cpp" _tc)
    set(_n_before "${_tc}")
    string(
        REPLACE
        "    ggml_backend_set_reg_filter(&backend_reg_filter);\n    return true;"
        "    (void) &backend_reg_filter;  // kggml: no registration filter in upstream ggml\n    return true;"
        _tc
        "${_tc}"
    )
    if(_tc STREQUAL _n_before)
        message(FATAL_ERROR "kggml-transcribe-patch: ggml_backend_set_reg_filter call not found")
    endif()
    set(_n_before "${_tc}")
    string(
        REPLACE
        "staged.device_uuid  = props.device_uuid;"
        "staged.device_uuid  = nullptr;  // kggml: upstream ggml has no device UUID"
        _tc
        "${_tc}"
    )
    if(_tc STREQUAL _n_before)
        message(FATAL_ERROR "kggml-transcribe-patch: device_uuid assignment not found")
    endif()
    file(CONFIGURE OUTPUT "${out_dir}/transcribe.cpp" CONTENT "${_tc}" @ONLY)

    set(_decls "")
    set(_refs "")
    foreach(_family IN LISTS families)
        string(APPEND _decls "namespace ${_family} {\nextern const Arch arch;\n}\n")
        string(APPEND _refs "        &${_family}::arch,\n")
    endforeach()
    file(READ "${src_dir}/transcribe-arch.cpp" _arch)
    # Keep everything after the registry array (lookup loop, helpers); replace the declarations and the array.
    string(FIND "${_arch}" "    constexpr size_t k_n = sizeof(k_archs)" _tail_at)
    string(FIND "${_arch}" "namespace transcribe {" _head_at)
    if(_tail_at EQUAL -1 OR _head_at EQUAL -1)
        message(FATAL_ERROR "kggml-transcribe-patch: unexpected src/transcribe-arch.cpp layout")
    endif()
    string(SUBSTRING "${_arch}" 0 ${_head_at} _head)
    string(SUBSTRING "${_arch}" ${_tail_at} -1 _tail)
    set(_out
        "${_head}namespace transcribe {\n\n${_decls}\nconst Arch * find_arch(const char * name) {\n    if (name == nullptr) {\n        return nullptr;\n    }\n\n    static const Arch * const k_archs[] = {\n${_refs}    };\n${_tail}"
    )
    file(CONFIGURE OUTPUT "${out_dir}/transcribe-arch.cpp" CONTENT "${_out}" @ONLY)
endfunction()
