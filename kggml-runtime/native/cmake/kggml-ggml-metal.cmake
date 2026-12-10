# Kggml changes to the pinned ggml Metal backend (#243), applied to a copy of src/ggml-metal/ggml-metal-device.m in the
# build tree; the ggml submodule itself is never modified.
#
# With GGML_METAL_EMBED_LIBRARY, ggml embeds the Metal shader *source* and compiles it on the device in
# ggml_metal_library_init (37 libraries, ~13 s on a freshly installed iPhone 13 app; the system shader cache makes
# later launches fast, but every install and app update pays again). And it does so while the backend registers:
# ggml_backend_metal_reg() creates every device, and ggml_metal_device_init() loaded the library, so the first ggml
# registry call (made by every engine, CPU_ONLY too) paid the compile.
#
# 1. Lazy library (kggml_patch_ggml_metal): ggml_metal_device_init no longer loads the library; the single accessor,
#    ggml_metal_device_get_library, loads it once, under a per-device lock, the first time a Metal backend context or
#    graph encoder needs it. Registering the backend, counting devices and reading their memory (the AUTO probe) never
#    touch it, so a CPU_ONLY engine never loads or compiles Metal code.
# 2. Precompiled library (kggml_ggml_metal_precompile): the kernels ggml lists in METALLIB_KERNEL_SOURCES are compiled
#    at build time with `xcrun metal` and linked with `xcrun metallib` into two libraries for the target SDK and
#    deployment target: `base` (no bfloat kernels) and `bf16` (GGML_METAL_HAS_BF16, MSL 3.1: macOS 14 / iOS 17). Both
#    are embedded read-only in ggml-metal (.incbin, hidden symbols kggml_metallib_<variant>_{start,end}), and the
#    patched ggml_metal_library_init loads the matching one with -[MTLDevice newLibraryWithData:] (milliseconds) before
#    falling back to compiling the embedded source. That fallback stays for what is not shipped: devices with the
#    tensor API (M5 / A19 and later; the kernels need MSL 4 and per-device macros) and a library that fails to load.
#    The source compile ran with GGML_METAL_HAS_BF16 exactly when the device has bfloat; the runtime compiler then
#    drops the bfloat kernels below MSL 3.1 (kernels/common.h), so a bfloat device on an older OS gets `base`, as before.
#
# Every replacement must match exactly once: if a ggml bump changes this code, configuring fails here instead of
# silently shipping an unpatched backend (scripts/ci/verify-ggml-pin.sh checks it on every ggml pin change). Drop the
# patch once upstream ggml loads the library lazily and embeds a compiled library.
#
# Use from CMake:   kggml_patch_ggml_metal(<ggml-metal-device.m> <patched output path>)
#                   kggml_ggml_metal_precompile(<ggml source dir> <ggml-metal target>)
# Or as a script:   cmake -DKGGML_METAL_SRC=<ggml-metal-device.m> -DKGGML_METAL_OUT=<output> -P kggml-ggml-metal.cmake

function(_kggml_metal_replace_once content_var old new label)
    string(FIND "${${content_var}}" "${old}" _first)
    if(_first EQUAL -1)
        message(
            FATAL_ERROR
            "kggml Metal patch (#243): '${label}' not found in ggml-metal-device.m; ggml changed, update "
            "kggml-runtime/native/cmake/kggml-ggml-metal.cmake"
        )
    endif()
    string(FIND "${${content_var}}" "${old}" _last REVERSE)
    if(NOT _first EQUAL _last)
        message(FATAL_ERROR "kggml Metal patch (#243): '${label}' matches more than once in ggml-metal-device.m")
    endif()
    string(REPLACE "${old}" "${new}" _patched "${${content_var}}")
    set(${content_var} "${_patched}" PARENT_SCOPE)
endfunction()

# Writes `content` to `path` only when it changed, so reconfiguring does not force a rebuild.
function(_kggml_metal_write_if_changed path content)
    set(_existing "")
    if(EXISTS "${path}")
        file(READ "${path}" _existing)
    endif()
    if(NOT _existing STREQUAL content)
        file(WRITE "${path}" "${content}")
    endif()
endfunction()

function(kggml_patch_ggml_metal src out)
    file(READ "${src}" _content)

    # 1. The device keeps a lock and a "tried" flag for the library it now loads on first use.
    _kggml_metal_replace_once(_content
"    ggml_metal_library_t library;

    struct ggml_metal_device_props props;
"
"    ggml_metal_library_t library;

    // kggml #243: the library is loaded on first use (ggml_metal_device_get_library), not when the device is created
    NSLock * kggml_library_lock;
    bool     kggml_library_tried;

    struct ggml_metal_device_props props;
"
        "struct ggml_metal_device library field"
    )

    _kggml_metal_replace_once(_content
"                dev->library = ggml_metal_library_init(dev);
                if (!dev->library) {
                    GGML_LOG_ERROR(\"%s: error: failed to create library\\n\", __func__);
                }
"
"                // kggml #243: registering the backend creates every device, so loading the library here made every
                // engine (CPU_ONLY too) pay for it. ggml_metal_device_get_library loads it the first time it is needed.
                dev->library             = NULL;
                dev->kggml_library_lock  = [NSLock new];
                dev->kggml_library_tried = false;
"
        "ggml_metal_device_init library load"
    )

    _kggml_metal_replace_once(_content
"        ggml_metal_library_free(dev->library);
        dev->library = NULL;
"
"        ggml_metal_library_free(dev->library);
        dev->library = NULL;

        [dev->kggml_library_lock release]; // kggml #243
        dev->kggml_library_lock = nil;
"
        "ggml_metal_device_free library"
    )

    _kggml_metal_replace_once(_content
"ggml_metal_library_t ggml_metal_device_get_library(ggml_metal_device_t dev) {
    return dev->library;
}
"
"ggml_metal_library_t ggml_metal_device_get_library(ggml_metal_device_t dev) {
    // kggml #243: load the library once, the first time a backend context or encoder asks for it. A failed load is
    // not retried here (ggml_metal_init then tries once more itself, as it did for a device without a library).
    if (dev->kggml_library_lock == nil) {
        return dev->library; // no Metal device: ggml_metal_device_init never created one
    }

    [dev->kggml_library_lock lock];
    if (!dev->kggml_library_tried) {
        dev->kggml_library_tried = true;
        dev->library = ggml_metal_library_init(dev);
        if (!dev->library) {
            GGML_LOG_ERROR(\"%s: error: failed to create library\\n\", __func__);
        }
    }
    ggml_metal_library_t res = dev->library;
    [dev->kggml_library_lock unlock];

    return res;
}
"
        "ggml_metal_device_get_library"
    )

    # 2. Load the precompiled library embedded by kggml_ggml_metal_precompile before compiling the embedded source.
    _kggml_metal_replace_once(_content
"ggml_metal_library_t ggml_metal_library_init(ggml_metal_device_t dev) {
"
"#if GGML_METAL_EMBED_LIBRARY && defined(KGGML_METAL_PRECOMPILED)
// kggml #243: Metal libraries compiled at build time (xcrun metal + xcrun metallib, kggml-ggml-metal.cmake) and
// embedded read-only in this binary: `base` without the bfloat kernels, for the deployment target, and `bf16` with
// them (MSL 3.1: macOS 14, iOS 17). Loading one takes milliseconds; compiling the embedded source took ~13 s on the
// first launch after an install.
extern const char kggml_metallib_base_start[];
extern const char kggml_metallib_base_end[];
extern const char kggml_metallib_bf16_start[];
extern const char kggml_metallib_bf16_end[];

static bool kggml_metal_library_load_precompiled(ggml_metal_library_t res, id<MTLDevice> device, bool has_bfloat) {
    const char * start   = kggml_metallib_base_start;
    const char * end     = kggml_metallib_base_end;
    const char * variant = \"base\";
    if (has_bfloat) {
        if (@available(macOS 14.0, iOS 17.0, *)) {
            start   = kggml_metallib_bf16_start;
            end     = kggml_metallib_bf16_end;
            variant = \"bf16\";
        }
    }

    const int64_t t_start = ggml_time_us();

    bool ok = false;
    @autoreleasepool {
        // the bytes stay mapped in this binary for the life of the process: no copy, nothing to free
        dispatch_data_t data = dispatch_data_create(start, (size_t) (end - start), NULL, ^{});

        NSError * error = nil;
        id<MTLLibrary> lib = [device newLibraryWithData:data error:&error];
        dispatch_release(data);

        if (lib == nil) {
            GGML_LOG_WARN(\"%s: the precompiled '%s' Metal library did not load (%s), compiling the embedded source\\n\",
                          __func__, variant, error ? [[error description] UTF8String] : \"unknown error\");
        } else {
            res->objs[0]        = lib;
            res->single_library = true;
            ok = true;
        }
    }

    if (ok) {
        GGML_LOG_INFO(\"%s: loaded the precompiled '%s' Metal library in %.3f sec\\n\",
                      __func__, variant, (ggml_time_us() - t_start) / 1e6);
    }
    return ok;
}
#endif

ggml_metal_library_t ggml_metal_library_init(ggml_metal_device_t dev) {
"
        "ggml_metal_library_init definition"
    )

    _kggml_metal_replace_once(_content
"#if GGML_METAL_EMBED_LIBRARY
    GGML_LOG_INFO(\"%s: using embedded metal library\\n\", __func__);
"
"#if GGML_METAL_EMBED_LIBRARY && defined(KGGML_METAL_PRECOMPILED)
    // kggml #243: devices with the tensor API (M5 / A19 and later) need its kernels, which are compiled from the source
    if (!ggml_metal_device_get_props(dev)->has_tensor &&
        kggml_metal_library_load_precompiled(res, device, ggml_metal_device_get_props(dev)->has_bfloat)) {
        return res;
    }
#endif

#if GGML_METAL_EMBED_LIBRARY
    GGML_LOG_INFO(\"%s: using embedded metal library\\n\", __func__);
"
        "embedded library source compile"
    )

    _kggml_metal_write_if_changed("${out}" "${_content}")
endfunction()

# Compiles ggml's Metal kernels into the `base` and `bf16` libraries for the configured Apple SDK and deployment
# target, embeds them in `target` (ggml-metal) and defines KGGML_METAL_PRECOMPILED for its (patched) sources.
function(kggml_ggml_metal_precompile ggml_source_dir target)
    set(_metal_dir "${ggml_source_dir}/src/ggml-metal")

    # ggml's own list of kernel sources (src/ggml-metal/CMakeLists.txt), so a ggml bump cannot leave one out.
    get_directory_property(_sources DIRECTORY "${_metal_dir}" DEFINITION METALLIB_KERNEL_SOURCES)
    if(NOT _sources)
        message(FATAL_ERROR "kggml Metal (#243): ggml defines no METALLIB_KERNEL_SOURCES in ${_metal_dir}")
    endif()

    if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
        set(_os ios)
        set(_bf16_min 17.0)
        set(_default_sdk iphoneos)
    else()
        set(_os macos)
        set(_bf16_min 14.0)
        set(_default_sdk macosx)
    endif()
    set(_sdk "${CMAKE_OSX_SYSROOT}") # an SDK name or path: xcrun accepts both
    if(NOT _sdk)
        set(_sdk ${_default_sdk})
    endif()
    set(_sim "")
    if(_sdk MATCHES "[Ss]imulator")
        set(_sim "-simulator")
    endif()

    execute_process(
        COMMAND xcrun -sdk "${_sdk}" metal --version
        RESULT_VARIABLE _rc
        OUTPUT_QUIET
        ERROR_VARIABLE _err
    )
    if(NOT _rc EQUAL 0)
        message(
            FATAL_ERROR
            "kggml Metal (#243): the Metal shader compiler is not available (xcrun -sdk ${_sdk} metal: ${_err}). "
            "Xcode 26 ships it as a separate component: run scripts/ci/setup/macos.sh (or "
            "xcodebuild -downloadComponent MetalToolchain), or configure with -DKGGML_METAL_PRECOMPILE=OFF to compile "
            "the shaders on the device at run time instead."
        )
    endif()

    # Base library: the deployment target (its default MSL version). bf16: at least macOS 14 / iOS 17 (MSL 3.1).
    set(_base_os "")
    set(_bf16_os "${_bf16_min}")
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
        set(_base_os "${CMAKE_OSX_DEPLOYMENT_TARGET}")
        if(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_GREATER _bf16_min)
            set(_bf16_os "${CMAKE_OSX_DEPLOYMENT_TARGET}")
        endif()
    endif()

    file(GLOB _kernel_headers CONFIGURE_DEPENDS "${_metal_dir}/kernels/*.h")
    set(_headers
        ${_kernel_headers}
        "${_metal_dir}/kernels/fa_common.metal"
        "${_metal_dir}/kernels/fa_vec_common.metal"
        "${_metal_dir}/ggml-metal-impl.h"
        "${ggml_source_dir}/src/ggml-common.h"
    )

    set(_out_dir "${CMAKE_CURRENT_BINARY_DIR}/kggml-metallib")
    set(_libs "")
    set(_asm "")
    foreach(_variant IN ITEMS base bf16)
        # -O3 as ggml's own non-embedded build; fast math is the Metal compiler's default, as for the runtime compile.
        set(_flags
            -O3
            -I
            "${_metal_dir}"
            -I
            "${ggml_source_dir}/src"
        )
        if(_variant STREQUAL "bf16")
            list(APPEND _flags -DGGML_METAL_HAS_BF16 "-mtargetos=${_os}${_bf16_os}${_sim}")
        elseif(_base_os)
            list(APPEND _flags "-mtargetos=${_os}${_base_os}${_sim}")
        endif()

        file(MAKE_DIRECTORY "${_out_dir}/${_variant}")
        set(_air_files "")
        foreach(_src IN LISTS _sources)
            get_filename_component(_name "${_src}" NAME_WE)
            set(_air "${_out_dir}/${_variant}/${_name}.air")
            add_custom_command(
                OUTPUT "${_air}"
                COMMAND xcrun -sdk "${_sdk}" metal ${_flags} -c "${_metal_dir}/${_src}" -o "${_air}"
                DEPENDS "${_metal_dir}/${_src}" ${_headers}
                COMMENT "kggml: compiling Metal kernels ${_src} (${_variant})"
                VERBATIM
            )
            list(APPEND _air_files "${_air}")
        endforeach()

        set(_lib "${_out_dir}/ggml-${_variant}.metallib")
        add_custom_command(
            OUTPUT "${_lib}"
            COMMAND xcrun -sdk "${_sdk}" metallib ${_air_files} -o "${_lib}"
            DEPENDS ${_air_files}
            COMMENT "kggml: linking the precompiled ${_variant} Metal library"
            VERBATIM
        )
        list(APPEND _libs "${_lib}")

        string(
            APPEND _asm
            "\t.section __TEXT,__const\n"
            "\t.p2align 4\n"
            "\t.globl _kggml_metallib_${_variant}_start\n"
            "\t.private_extern _kggml_metallib_${_variant}_start\n"
            "_kggml_metallib_${_variant}_start:\n"
            "\t.incbin \"${_lib}\"\n"
            "\t.globl _kggml_metallib_${_variant}_end\n"
            "\t.private_extern _kggml_metallib_${_variant}_end\n"
            "_kggml_metallib_${_variant}_end:\n"
        )
    endforeach()

    set(_asm_file "${_out_dir}/kggml-metallib-embed.s")
    _kggml_metal_write_if_changed("${_asm_file}" "${_asm}")

    add_custom_target(kggml_ggml_metallib DEPENDS ${_libs})
    add_dependencies(${target} kggml_ggml_metallib)
    target_sources(${target} PRIVATE "${_asm_file}")
    # .incbin reads the libraries when the assembler runs: rebuild the object when they change.
    set_source_files_properties("${_asm_file}" TARGET_DIRECTORY ${target} PROPERTIES OBJECT_DEPENDS "${_libs}")
    target_compile_definitions(${target} PRIVATE KGGML_METAL_PRECOMPILED=1)
    message(
        STATUS
        "kggml: precompiled Metal libraries for ${_sdk} (base: ${_os}${_base_os}${_sim}, bf16: ${_os}${_bf16_os}${_sim})"
    )
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    if(NOT DEFINED KGGML_METAL_SRC OR NOT DEFINED KGGML_METAL_OUT)
        message(
            FATAL_ERROR
            "usage: cmake -DKGGML_METAL_SRC=<ggml-metal-device.m> -DKGGML_METAL_OUT=<out> -P ${CMAKE_CURRENT_LIST_FILE}"
        )
    endif()
    kggml_patch_ggml_metal("${KGGML_METAL_SRC}" "${KGGML_METAL_OUT}")
endif()
