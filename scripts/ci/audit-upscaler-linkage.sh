#!/usr/bin/env bash
# Audits that libkggml_upscaler (stable-diffusion.cpp's ESRGAN upscaler + Kggml C ABI, #292) links the :kggml-runtime
# ggml dynamically, contains no copy of ggml and exports nothing but the kggml_upscaler_* C ABI.
#
#   host               Linux / macOS desktop build in build/native-upscaler (runtime in build/native).
#   android [abi ...]  Android build in build/native-upscaler-android-<abi> (runtime in build/native-android-<abi>);
#                      default ABIs: arm64-v8a x86_64.
#
# Checks: NEEDED / LC_LOAD_DYLIB entries on libggml, libggml-base and libkggml_runtime; no symbol that ggml exports
# is *defined* in libkggml_upscaler (any binding, so a static copy hidden by visibility is caught too); the kggml C ABI
# is exported and NOTHING else (stable-diffusion.cpp's own default-visibility API, which libkggml_diffusion exports from
# the same sources, must stay local so the two libraries never interpose each other); no whisper.cpp / llama.cpp /
# libmtmd symbol and no diffusion model code (new_sd_ctx / generate_image) is defined; Android sonames are unversioned
# and test hooks are absent from release (Android) builds; the libkggml_upscaler_jni bridge (ELF) links
# libkggml_upscaler dynamically, defines no ggml / gguf / engine symbols and exports only Java_* entry points. Shared
# by CI and ./scripts/ci-local.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() {
  echo "FAIL: $*" >&2
  exit 1
}
contains() { grep -Eq -- "$2" <<<"$1"; }

# ggml C API names (ggml_* / gguf_*) exported by the runtime's ggml libraries vs names defined anywhere in the
# upscaler library. (C++ std:: template instantiations legitimately appear in both and are ignored.)
check_no_duplicate_ggml() {
  local label="$1" sd_defs="$2" ggml_exports
  ggml_exports="$(grep -E '^_?(ggml|gguf)_' <<<"$3" || true)"
  local dups
  dups="$(comm -12 <(sort -u <<<"${sd_defs}") <(sort -u <<<"${ggml_exports}") || true)"
  if [[ -n "${dups}" ]]; then
    echo "${dups}" | head -n 20 >&2
    fail "${label}: libkggml_upscaler defines $(wc -l <<<"${dups}") symbol(s) that ggml exports (embedded ggml copy)"
  fi
  contains "${ggml_exports}" '^_?ggml_init$' || fail "${label}: could not read ggml exports (ggml_init missing)"
  if grep -Eq '^_?(whisper|llama|mtmd)_' <<<"${sd_defs}"; then
    fail "${label}: libkggml_upscaler embeds whisper.cpp / llama.cpp / libmtmd symbols"
  fi
}

REQUIRED_EXPORTS=(kggml_upscaler_create kggml_upscaler_free kggml_upscaler_upscale kggml_upscaler_image_free
  kggml_upscaler_request_abort kggml_upscaler_clear_abort kggml_upscaler_last_error kggml_upscaler_upstream_commit)

# Only the C ABI (plus the ELF linker's own markers) may be exported.
check_only_abi_exported() {
  local label="$1" exports="$2" prefix="$3" extra
  extra="$(grep -Ev "^${prefix}kggml_upscaler_|^(_init|_fini|_edata|_end|__bss_start)$" <<<"${exports}" || true)"
  if [[ -n "${extra}" ]]; then
    echo "${extra}" | head -n 20 >&2
    fail "${label}: libkggml_upscaler exports $(wc -l <<<"${extra}") symbol(s) besides the kggml_upscaler_* C ABI"
  fi
}

# No diffusion model, sampler or tokenizer code: an upscaling app must not ship them (#292).
check_no_diffusion_code() {
  local label="$1" defs="$2"
  if grep -Eq '^_?(new_sd_ctx|free_sd_ctx|generate_image|generate_video|sd_ctx_params_init)$' <<<"${defs}"; then
    fail "${label}: libkggml_upscaler contains stable-diffusion.cpp's diffusion API"
  fi
}

elf_audit() {
  local label="$1" sd_so="$2" ggml_dir="$3" expect_versioned="$4"
  [[ -f "${sd_so}" ]] || fail "${label}: ${sd_so} not found"
  local dyn
  dyn="$(readelf -d "${sd_so}")"
  echo "${dyn}" | grep -E 'NEEDED|SONAME' || true
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: libkggml_upscaler does not link ${lib}.so dynamically"
  done
  if contains "${dyn}" 'NEEDED.*\[lib(whisper|llama|kggml_whisper|kggml_llama)'; then
    fail "${label}: libkggml_upscaler depends on another engine"
  fi
  if [[ "${expect_versioned}" == "no" ]]; then
    contains "${dyn}" 'SONAME.*\[libkggml_upscaler\.so\]' || fail "${label}: libkggml_upscaler.so has a versioned SONAME"
    if contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then fail "${label}: versioned NEEDED entry (Android loads by file name)"; fi
  fi
  local sd_defs ggml_exports exports
  sd_defs="$(nm --defined-only "${sd_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  [[ -n "${sd_defs}" ]] || sd_defs="$(nm -D --defined-only "${sd_so}" | awk '{print $3}')"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.so; do nm -D --defined-only "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${sd_defs}" "${ggml_exports}"
  exports="$(nm -D --defined-only "${sd_so}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^${sym}$" || fail "${label}: ${sym} is not exported"
  done
  check_only_abi_exported "${label}" "${exports}" ""
  check_no_diffusion_code "${label}" "${sd_defs}"
  if [[ "${expect_versioned}" == "no" ]] && contains "${exports}" '^kggml_upscaler_test_'; then
    fail "${label}: release build exports test hooks"
  fi
  echo "${label}: OK"
  jni_elf_audit "${label}" "$(dirname "${sd_so}")/libkggml_upscaler_jni.so" "${ggml_exports}" "${expect_versioned}"
}

# The ImageUpscaler JNI bridge must link libkggml_upscaler dynamically, embed neither ggml / gguf nor any engine
# (whisper.cpp, llama.cpp, stable-diffusion.cpp), and export nothing but its JNI entry points (version script).
jni_elf_audit() {
  local label="$1" jni_so="$2" ggml_exports="$3" expect_versioned="$4"
  [[ -f "${jni_so}" ]] || fail "${label}: ${jni_so} not found (KggmlUpscaler JNI bridge)"
  local dyn defs exports
  dyn="$(readelf -d "${jni_so}")"
  contains "${dyn}" 'NEEDED.*\[libkggml_upscaler\.so' || fail "${label}: libkggml_upscaler_jni does not link libkggml_upscaler.so"
  if [[ "${expect_versioned}" == "no" ]] && contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then
    fail "${label}: libkggml_upscaler_jni has a versioned NEEDED entry (Android loads by file name)"
  fi
  defs="$(nm --defined-only "${jni_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  check_no_duplicate_ggml "${label} (jni)" "${defs}" "${ggml_exports}"
  if grep -Eq '^_?(ggml_|gguf_|whisper_|llama_|mtmd_)' <<<"${defs}"; then
    fail "${label}: libkggml_upscaler_jni defines ggml / gguf / whisper / llama symbols"
  fi
  if grep -Eq '^_?(new_upscaler_ctx|free_upscaler_ctx|new_sd_ctx|generate_image)$' <<<"${defs}"; then
    fail "${label}: libkggml_upscaler_jni embeds stable-diffusion.cpp"
  fi
  exports="$(nm -D --defined-only "${jni_so}" | awk '{print $3}')"
  contains "${exports}" '^Java_com_donfuldauer_kggml_upscaler_KggmlUpscalerJni_nativeUpscale$' \
    || fail "${label}: libkggml_upscaler_jni does not export nativeUpscale"
  if grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | grep -q .; then
    grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | head -n 10 >&2
    fail "${label}: libkggml_upscaler_jni exports non-JNI symbols"
  fi
  echo "${label}: libkggml_upscaler_jni OK"
}

macho_audit() {
  local label="$1" sd_dylib="$2" ggml_dir="$3"
  [[ -f "${sd_dylib}" ]] || fail "${label}: ${sd_dylib} not found"
  local libs
  libs="$(otool -L "${sd_dylib}")"
  echo "${libs}"
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${libs}" "${lib}\." || fail "${label}: libkggml_upscaler does not link ${lib} dynamically"
  done
  local sd_defs ggml_exports exports
  sd_defs="$(nm -U "${sd_dylib}" | awk 'NF >= 3 {print $3}')"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.dylib; do [[ -L "${f}" ]] || nm -gU "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${sd_defs}" "${ggml_exports}"
  exports="$(nm -gU "${sd_dylib}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^_${sym}$" || fail "${label}: _${sym} is not exported"
  done
  check_only_abi_exported "${label}" "${exports}" "_"
  check_no_diffusion_code "${label}" "${sd_defs}"
  echo "${label}: OK"
}

mode="${1:-host}"
shift || true
case "${mode}" in
  host)
    case "$(uname -s)" in
      Linux) elf_audit "linux-x64" "${REPO_ROOT}/build/native-upscaler/lib/libkggml_upscaler.so" \
        "${REPO_ROOT}/build/native/lib" "yes" ;;
      Darwin) macho_audit "macos-arm64" "${REPO_ROOT}/build/native-upscaler/lib/libkggml_upscaler.dylib" \
        "${REPO_ROOT}/build/native/lib" ;;
      *) fail "unsupported host for upscaler linkage audit: $(uname -s)" ;;
    esac
    ;;
  android)
    abis=("$@")
    [[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)
    for abi in "${abis[@]}"; do
      elf_audit "android-${abi}" "${REPO_ROOT}/build/native-upscaler-android-${abi}/lib/libkggml_upscaler.so" \
        "${REPO_ROOT}/build/native-android-${abi}/lib" "no"
    done
    ;;
  *) fail "unknown mode '${mode}' (host | android [abi ...])" ;;
esac
# Hardening of the engine's shipped libraries (#204; scripts/ci/audit-hardening.sh).
if [[ "${mode}" == host ]]; then
  cet=()
  [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]] || cet=(--cet)
  "${REPO_ROOT}/scripts/ci/audit-hardening.sh" ${cet[@]+"${cet[@]}"} "${REPO_ROOT}/build/native-upscaler/lib"
else
  for abi in "${abis[@]}"; do
    "${REPO_ROOT}/scripts/ci/audit-hardening.sh" "${REPO_ROOT}/build/native-upscaler-android-${abi}/lib"
  done
fi
echo "upscaler linkage audit: OK"
