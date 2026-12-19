# CPU backend variants linked into kggml_runtime itself (KGGML_CPU_STATIC_VARIANTS, ON for iOS; issue #161).
#
# The linked ggml CPU backend (target ggml-cpu) stays the baseline every supported device can run (ARMv8.0 on iOS:
# A9/A10 iPads still run iPadOS 16.4). Each variant is another copy of ggml-cpu compiled for a newer CPU. It is
# prelinked into one relocatable object (`ld -r`) in which only its two renamed entry points stay global, so its
# copy of ggml-cpu cannot clash with the baseline:
#   kggml_cpu_<tag>_backend_init  (ggml_backend_init: returns the variant's ggml_backend_reg_t)
#   kggml_cpu_<tag>_backend_score (ggml_backend_score: 0 when this CPU lacks a required feature)
# kggml_runtime_load_cpu_backend() scores the variants and, when one beats the baseline, unregisters the baseline
# CPU backend and registers the variant (src/kggml_runtime.cpp). Unlike KGGML_CPU_BACKEND_DL (Android) nothing is
# dlopen()ed, so the iOS distribution stays a single GgmlRuntime.framework with Metal and BLAS linked in.
#
# Variant lists, best last (the score decides; ties keep the earlier one):
#   Apple arm64 (iOS, and a macOS host test build): apple_a11 (+FP16), apple_a13 (+DOTPROD), apple_a15 (+I8MM).
#     -mcpu=apple-aNN defines exactly __ARM_FEATURE_FP16_VECTOR_ARITHMETIC / _DOTPROD / _MATMUL_INT8.
#   Linux x86_64 (host test build only): x86_avx2, the portable AVX2 level again, to run the mechanism under CTest.

# kggml_cpu_static_variant(<tag> FLAGS <compile flags...> FEATURES <ggml score defines...> EXPECT <macros...>)
# FEATURES are the GGML_USE_* / GGML_<isa> defines ggml's cpu-feats.cpp scores; EXPECT are compiler feature macros
# the variant must define (checked at compile time by a generated <tag>_check.c).
set(KGGML_CPU_STATIC_VARIANT_SPECS "")
macro(kggml_cpu_static_variant tag)
    cmake_parse_arguments(_kv "" "" "FLAGS;FEATURES;EXPECT" ${ARGN})
    list(APPEND KGGML_CPU_STATIC_VARIANT_SPECS ${tag})
    set(KGGML_CPU_STATIC_VARIANT_${tag}_FLAGS "${_kv_FLAGS}")
    set(KGGML_CPU_STATIC_VARIANT_${tag}_FEATURES "${_kv_FEATURES}")
    set(KGGML_CPU_STATIC_VARIANT_${tag}_EXPECT "${_kv_EXPECT}")
endmacro()

if(
    APPLE
    AND (
        CMAKE_OSX_ARCHITECTURES STREQUAL "arm64"
        OR (NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    )
)
    set(KGGML_CPU_STATIC_ARCH arm)
    set(KGGML_CPU_STATIC_BASELINE "armv8.0")
    kggml_cpu_static_variant(apple_a11 FLAGS -mcpu=apple-a11
        FEATURES GGML_USE_FP16_VECTOR_ARITHMETIC
        EXPECT __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    )
    kggml_cpu_static_variant(apple_a13 FLAGS -mcpu=apple-a13
        FEATURES GGML_USE_DOTPROD GGML_USE_FP16_VECTOR_ARITHMETIC
        EXPECT __ARM_FEATURE_DOTPROD __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    )
    kggml_cpu_static_variant(apple_a15 FLAGS -mcpu=apple-a15
        FEATURES GGML_USE_DOTPROD GGML_USE_FP16_VECTOR_ARITHMETIC GGML_USE_MATMUL_INT8
        EXPECT __ARM_FEATURE_DOTPROD __ARM_FEATURE_FP16_VECTOR_ARITHMETIC __ARM_FEATURE_MATMUL_INT8
    )
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(KGGML_CPU_STATIC_ARCH x86)
    set(KGGML_CPU_STATIC_BASELINE "x86_baseline")
    kggml_cpu_static_variant(x86_avx2 FLAGS -msse4.2 -mavx -mavx2 -mfma -mf16c -mbmi2
        FEATURES GGML_SSE42 GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2
        EXPECT __AVX2__ __FMA__ __F16C__
    )
else()
    message(
        FATAL_ERROR
        "KGGML_CPU_STATIC_VARIANTS is implemented for Apple arm64 (iOS, macOS) and Linux x86_64 "
        "(got ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR} '${CMAKE_OSX_ARCHITECTURES}')"
    )
endif()

if(NOT TARGET ggml-cpu)
    message(FATAL_ERROR "KGGML_CPU_STATIC_VARIANTS needs ggml's linked CPU backend (target ggml-cpu)")
endif()

# The baseline ggml-cpu target's sources and compile settings, reused for every variant. Its arch flags (none on
# iOS: the compiler default; AVX2 on a Linux x86_64 host) come first, so a variant's own flags win.
get_target_property(_kcsv_src_dir ggml-cpu SOURCE_DIR)
get_target_property(_kcsv_sources ggml-cpu SOURCES)
set(_kcsv_abs_sources "")
foreach(_s IN LISTS _kcsv_sources)
    if(_s MATCHES "\\.(c|cc|cpp)$")
        if(NOT IS_ABSOLUTE "${_s}")
            set(_s "${_kcsv_src_dir}/${_s}")
        endif()
        list(APPEND _kcsv_abs_sources "${_s}")
    endif()
endforeach()
set(_kcsv_props "")
foreach(_p INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FEATURES)
    get_target_property(_kcsv_${_p} ggml-cpu ${_p})
    if(NOT _kcsv_${_p})
        set(_kcsv_${_p} "")
    endif()
endforeach()
# Directory-scope settings of ggml/src (add_compile_definitions / add_compile_options there and in its parents,
# e.g. _XOPEN_SOURCE, _DARWIN_C_SOURCE, GGML_SCHED_MAX_COPIES) apply to ggml-cpu but are not target properties.
foreach(_p COMPILE_DEFINITIONS COMPILE_OPTIONS)
    get_directory_property(_kcsv_dir_${_p} DIRECTORY "${_kcsv_src_dir}" ${_p})
    list(PREPEND _kcsv_${_p} ${_kcsv_dir_${_p}})
endforeach()
# What ggml-cpu links besides ggml itself (Accelerate on Apple, Threads, ...): the variants' objects end up in
# kggml_runtime, which must link it too (in the split layout nothing else brings it in).
get_target_property(_kcsv_link ggml-cpu LINK_LIBRARIES)
set(KGGML_CPU_STATIC_VARIANT_LINK_LIBRARIES "")
# KleidiAI (#412) is a target of this build: the Apple static layout prelinks its archive into libkggml_runtime.a
# instead (a static kggml_runtime linking it would export a dependency on a target in no export set).
foreach(_l IN LISTS _kcsv_link)
    if(_l STREQUAL "kleidiai" AND KGGML_RUNTIME_MONOLITHIC)
        continue()
    endif()
    if(NOT _l MATCHES "^(ggml|ggml-base)$" AND _l)
        list(APPEND KGGML_CPU_STATIC_VARIANT_LINK_LIBRARIES "${_l}")
    endif()
endforeach()
get_target_property(_kcsv_c_std ggml-cpu C_STANDARD)
get_target_property(_kcsv_cxx_std ggml-cpu CXX_STANDARD)

set(_kcsv_out_dir "${CMAKE_CURRENT_BINARY_DIR}/cpu-static-variants")
file(MAKE_DIRECTORY "${_kcsv_out_dir}")
set(KGGML_CPU_STATIC_VARIANT_ARCHIVES "")
set(KGGML_CPU_STATIC_VARIANT_TARGETS "")

foreach(_tag IN LISTS KGGML_CPU_STATIC_VARIANT_SPECS)
    set(_lib kggml-cpu-${_tag})
    set(_feats kggml-cpu-${_tag}-feats)
    set(_rename ggml_backend_init=kggml_cpu_${_tag}_backend_init ggml_backend_score=kggml_cpu_${_tag}_backend_score)
    # GGML_BACKEND_DL makes ggml-cpu define ggml_backend_init / ggml_backend_score (renamed per variant above);
    # GGML_BACKEND_BUILD + GGML_BACKEND_SHARED give them default visibility, everything else is hidden.
    set(_dl_defs GGML_BACKEND_DL GGML_BACKEND_BUILD GGML_BACKEND_SHARED ${_rename})

    # The variant's copy of ggml-cpu, compiled for its CPU.
    # Fails the build when the variant's flags do not enable the features it is scored (and selected) for.
    set(_check "${_kcsv_out_dir}/${_tag}_check.c")
    set(_check_src "// Generated by cmake/kggml-cpu-static-variants.cmake: CPU features variant ${_tag} must have.\n")
    foreach(_m IN LISTS KGGML_CPU_STATIC_VARIANT_${_tag}_EXPECT)
        string(APPEND _check_src "#ifndef ${_m}\n#error \"CPU variant ${_tag} is not compiled with ${_m}\"\n#endif\n")
    endforeach()
    string(APPEND _check_src "int kggml_cpu_${_tag}_check = 0;\n")
    file(CONFIGURE OUTPUT "${_check}" CONTENT "${_check_src}" @ONLY)
    add_library(${_lib} STATIC ${_kcsv_abs_sources} "${_check}")
    set_target_properties(
        ${_lib}
        PROPERTIES
            INCLUDE_DIRECTORIES "${_kcsv_INCLUDE_DIRECTORIES}"
            COMPILE_DEFINITIONS "${_kcsv_COMPILE_DEFINITIONS}"
            COMPILE_OPTIONS "${_kcsv_COMPILE_OPTIONS}"
            COMPILE_FEATURES "${_kcsv_COMPILE_FEATURES}"
            POSITION_INDEPENDENT_CODE ON
            C_VISIBILITY_PRESET hidden
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            INTERPROCEDURAL_OPTIMIZATION OFF
    )
    if(_kcsv_c_std)
        set_target_properties(${_lib} PROPERTIES C_STANDARD ${_kcsv_c_std})
    endif()
    if(_kcsv_cxx_std)
        set_target_properties(${_lib} PROPERTIES CXX_STANDARD ${_kcsv_cxx_std})
    endif()
    target_link_libraries(${_lib} PRIVATE ggml-base) # usage requirements only (GGML_MAX_NAME, include dirs)
    if(TARGET kleidiai)
        # KleidiAI's headers and defines (GGML_CPU_KLEIDIAI, #412). Its kernels stay out of the prelinked variant:
        # they pick their ISA at run time, so the variants and the baseline share one copy (linked by kggml_runtime,
        # prelinked into libkggml_runtime.a on Apple), and only the variant's own ggml-cpu glue is duplicated.
        target_link_libraries(${_lib} PRIVATE kleidiai)
    endif()
    target_compile_definitions(${_lib} PRIVATE ${_dl_defs})
    # -fno-common: uninitialized C globals (ggml's ggml_table_f32_f16 & co.) would otherwise be common symbols, which
    # `ld -r` keeps global (Apple clang still defaults to -fcommon): every variant would share the baseline's tables.
    target_compile_options(
        ${_lib}
        PRIVATE ${KGGML_CPU_STATIC_VARIANT_${_tag}_FLAGS} $<$<COMPILE_LANGUAGE:C>:-fno-common>
    )

    # The variant's score, compiled WITHOUT its CPU flags (it runs before anything checks the CPU), as ggml does
    # for its own variants (ggml_add_cpu_backend_features).
    add_library(${_feats} STATIC "${KGGML_GGML_SOURCE_DIR}/src/ggml-cpu/arch/${KGGML_CPU_STATIC_ARCH}/cpu-feats.cpp")
    set_target_properties(
        ${_feats}
        PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
            INTERPROCEDURAL_OPTIMIZATION OFF
    )
    if(_kcsv_cxx_std)
        set_target_properties(${_feats} PROPERTIES CXX_STANDARD ${_kcsv_cxx_std})
    endif()
    target_include_directories(${_feats} PRIVATE "${KGGML_GGML_SOURCE_DIR}/src" "${KGGML_GGML_SOURCE_DIR}/include")
    target_link_libraries(${_feats} PRIVATE ggml-base)
    target_compile_definitions(${_feats} PRIVATE ${_dl_defs} ${KGGML_CPU_STATIC_VARIANT_${_tag}_FEATURES})

    # Prelink both archives into one object with only the two entry points global, packed as an archive.
    set(_exports "${_kcsv_out_dir}/${_tag}.exports")
    if(APPLE)
        file(WRITE "${_exports}" "_kggml_cpu_${_tag}_backend_init\n_kggml_cpu_${_tag}_backend_score\n")
        set(_arch "${CMAKE_OSX_ARCHITECTURES}")
        if(NOT _arch)
            set(_arch "${CMAKE_SYSTEM_PROCESSOR}")
        endif()
    else()
        file(WRITE "${_exports}" "kggml_cpu_${_tag}_backend_init\nkggml_cpu_${_tag}_backend_score\n")
        set(_arch "")
    endif()
    set(_archive "${_kcsv_out_dir}/libkggml_cpu_${_tag}.a")
    add_dependencies(${_lib} ${_feats})
    add_custom_command(
        TARGET ${_lib}
        POST_BUILD
        BYPRODUCTS "${_archive}"
        COMMAND
            sh "${CMAKE_CURRENT_SOURCE_DIR}/cmake/kggml-prelink-variant.sh" "${_archive}" "${_exports}" "${_arch}"
            "$<TARGET_FILE:${_lib}>" "$<TARGET_FILE:${_feats}>"
        COMMENT "kggml: prelinking CPU variant ${_tag}"
        VERBATIM
    )
    list(APPEND KGGML_CPU_STATIC_VARIANT_ARCHIVES "${_archive}")
    list(APPEND KGGML_CPU_STATIC_VARIANT_TARGETS ${_lib})
endforeach()
message(
    STATUS
    "kggml: CPU static variants (baseline ${KGGML_CPU_STATIC_BASELINE}): ${KGGML_CPU_STATIC_VARIANT_SPECS}"
    " (links: ${KGGML_CPU_STATIC_VARIANT_LINK_LIBRARIES})"
)
