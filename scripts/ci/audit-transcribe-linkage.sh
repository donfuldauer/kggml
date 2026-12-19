#!/usr/bin/env bash
# Audits that libkggml_transcribe (transcribe.cpp + Kggml C ABI, #402) links the :kggml-runtime ggml dynamically,
# contains no copy of ggml, exports nothing but the kggml_transcribe_* C ABI and compiles only the model families it
# ships.
#
#   host [build dir]   Linux / macOS desktop build in build/native-transcribe (runtime in build/native).
#   android [abi ...]  Android build in build/native-transcribe-android-<abi> (runtime in build/native-android-<abi>);
#                      default ABIs: arm64-v8a x86_64.
#
# Checks: NEEDED / LC_LOAD_DYLIB entries on libggml, libggml-base and libkggml_runtime; no symbol that ggml exports is
# *defined* in libkggml_transcribe (any binding, so a static copy hidden by visibility is caught too); the kggml C ABI
# is exported and NOTHING else (transcribe.cpp's own default-visibility transcribe_* API stays local); no whisper.cpp /
# llama.cpp / stable-diffusion.cpp symbol is defined; transcribe.cpp's model families other than KGGML_FAMILIES are
# absent; Android sonames are unversioned and test hooks are absent from release (Android) builds; the
# libkggml_transcribe_jni bridge (ELF) links libkggml_transcribe dynamically, defines no ggml / gguf / engine symbols
# and exports only Java_* entry points; hardening (scripts/ci/audit-hardening.sh). Shared by CI and
# ./scripts/ci-local.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() {
  echo "FAIL: $*" >&2
  exit 1
}
contains() { grep -Eq -- "$2" <<<"$1"; }

# The families the library compiles (KGGML_TRANSCRIBE_FAMILIES in kggml-transcribe/native/CMakeLists.txt).
KGGML_FAMILIES=(moonshine_streaming)

REQUIRED_EXPORTS=(kggml_transcribe_init_from_file kggml_transcribe_free kggml_transcribe_run kggml_transcribe_text
  kggml_transcribe_stream_begin kggml_transcribe_stream_feed kggml_transcribe_stream_finalize
  kggml_transcribe_request_abort kggml_transcribe_last_error kggml_transcribe_upstream_commit)

# ggml C API names (ggml_* / gguf_*) exported by the runtime's ggml libraries vs names defined anywhere in the library.
check_no_duplicate_ggml() {
  local label="$1" defs="$2" ggml_exports dups
  ggml_exports="$(grep -E '^_?(ggml|gguf)_' <<<"$3" || true)"
  dups="$(comm -12 <(sort -u <<<"${defs}") <(sort -u <<<"${ggml_exports}") || true)"
  if [[ -n "${dups}" ]]; then
    echo "${dups}" | head -n 20 >&2
    fail "${label}: libkggml_transcribe defines $(wc -l <<<"${dups}") symbol(s) that ggml exports (embedded ggml copy)"
  fi
  contains "${ggml_exports}" '^_?ggml_init$' || fail "${label}: could not read ggml exports (ggml_init missing)"
  if grep -Eq '^_?(whisper|llama|mtmd|sd)_' <<<"${defs}"; then
    fail "${label}: libkggml_transcribe embeds whisper.cpp / llama.cpp / libmtmd / stable-diffusion.cpp symbols"
  fi
}

# Only the C ABI (plus the ELF linker's own markers) may be exported.
check_only_abi_exported() {
  local label="$1" exports="$2" prefix="$3" extra
  extra="$(grep -Ev "^${prefix}kggml_transcribe_|^(_init|_fini|_edata|_end|__bss_start)$" <<<"${exports}" || true)"
  if [[ -n "${extra}" ]]; then
    echo "${extra}" | head -n 20 >&2
    fail "${label}: libkggml_transcribe exports $(wc -l <<<"${extra}") symbol(s) besides the kggml_transcribe_* C ABI"
  fi
}

# transcribe.cpp's per-family code lives in namespace transcribe::<family>; only the shipped families may be linked.
check_families() {
  local label="$1" demangled="$2" namespaces family allowed
  namespaces="$(grep -oE 'transcribe::[a-z0-9_]+::' <<<"${demangled}" | sort -u | sed -e 's/^transcribe:://' -e 's/::$//')"
  for family in "${KGGML_FAMILIES[@]}"; do
    grep -qx "${family}" <<<"${namespaces}" || fail "${label}: model family ${family} is not linked"
  done
  local foreign=()
  for family in parakeet canary cohere cohere_v2 qwen3_asr moss sortformer silero_vad smart_turn voxtral \
    voxtral_realtime canary_qwen whisper moonshine sensevoice funasr_nano gigaam granite medasr ecapa_tdnn sava \
    nemotron3_diar; do
    allowed=0
    for keep in "${KGGML_FAMILIES[@]}"; do [[ "${family}" != "${keep}" ]] || allowed=1; done
    if [[ ${allowed} -eq 0 ]] && grep -qx "${family}" <<<"${namespaces}"; then foreign+=("${family}"); fi
  done
  [[ ${#foreign[@]} -eq 0 ]] || fail "${label}: model families that are not shipped are linked: ${foreign[*]}"
}

elf_audit() {
  local label="$1" so="$2" ggml_dir="$3" expect_versioned="$4"
  [[ -f "${so}" ]] || fail "${label}: ${so} not found"
  local dyn defs ggml_exports exports
  dyn="$(readelf -d "${so}")"
  echo "${dyn}" | grep -E 'NEEDED|SONAME' || true
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: libkggml_transcribe does not link ${lib}.so dynamically"
  done
  if contains "${dyn}" 'NEEDED.*\[lib(whisper|llama|kggml_whisper|kggml_llama|kggml_diffusion|kggml_upscaler)'; then
    fail "${label}: libkggml_transcribe depends on another engine"
  fi
  if [[ "${expect_versioned}" == "no" ]]; then
    contains "${dyn}" 'SONAME.*\[libkggml_transcribe\.so\]' || fail "${label}: libkggml_transcribe.so has a versioned SONAME"
    if contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then fail "${label}: versioned NEEDED entry (Android loads by file name)"; fi
  fi
  defs="$(nm --defined-only "${so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  [[ -n "${defs}" ]] || fail "${label}: libkggml_transcribe has no symbol table (stripped?): cannot audit"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.so; do nm -D --defined-only "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${defs}" "${ggml_exports}"
  exports="$(nm -D --defined-only "${so}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^${sym}$" || fail "${label}: ${sym} is not exported"
  done
  check_only_abi_exported "${label}" "${exports}" ""
  check_families "${label}" "$(nm -C --defined-only "${so}")"
  if [[ "${expect_versioned}" == "no" ]] && contains "${exports}" '^kggml_transcribe_test_'; then
    fail "${label}: release build exports test hooks"
  fi
  echo "${label}: OK"
  jni_elf_audit "${label}" "$(dirname "${so}")/libkggml_transcribe_jni.so" "${ggml_exports}" "${expect_versioned}"
}

# The TranscribeEngine JNI bridge must link libkggml_transcribe dynamically, embed neither ggml / gguf nor any engine
# (transcribe.cpp, whisper.cpp, llama.cpp, stable-diffusion.cpp), and export nothing but its JNI entry points.
jni_elf_audit() {
  local label="$1" jni_so="$2" ggml_exports="$3" expect_versioned="$4"
  [[ -f "${jni_so}" ]] || fail "${label}: ${jni_so} not found (KggmlTranscribe JNI bridge)"
  local dyn defs exports extra
  dyn="$(readelf -d "${jni_so}")"
  contains "${dyn}" 'NEEDED.*\[libkggml_transcribe\.so' \
    || fail "${label}: libkggml_transcribe_jni does not link libkggml_transcribe.so"
  if [[ "${expect_versioned}" == "no" ]] && contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then
    fail "${label}: libkggml_transcribe_jni has a versioned NEEDED entry (Android loads by file name)"
  fi
  defs="$(nm --defined-only "${jni_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  check_no_duplicate_ggml "${label} (jni)" "${defs}" "${ggml_exports}"
  if grep -Eq '^_?(ggml_|gguf_|whisper_|llama_|mtmd_|transcribe_)' <<<"${defs}"; then
    fail "${label}: libkggml_transcribe_jni defines ggml / gguf / engine / transcribe.cpp symbols"
  fi
  exports="$(nm -D --defined-only "${jni_so}" | awk '{print $3}')"
  contains "${exports}" '^Java_com_donfuldauer_kggml_transcribe_KggmlTranscribeJni_nativeStreamFeed$' \
    || fail "${label}: libkggml_transcribe_jni does not export nativeStreamFeed"
  extra="$(grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" || true)"
  if [[ -n "${extra}" ]]; then
    echo "${extra}" | head -n 10 >&2
    fail "${label}: libkggml_transcribe_jni exports non-JNI symbols"
  fi
  echo "${label}: libkggml_transcribe_jni OK"
}

macho_audit() {
  local label="$1" dylib="$2" ggml_dir="$3"
  [[ -f "${dylib}" ]] || fail "${label}: ${dylib} not found"
  local libs defs ggml_exports exports
  libs="$(otool -L "${dylib}")"
  echo "${libs}"
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${libs}" "${lib}\." || fail "${label}: libkggml_transcribe does not link ${lib} dynamically"
  done
  defs="$(nm -U "${dylib}" | awk 'NF >= 3 {print $3}')"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.dylib; do [[ -L "${f}" ]] || nm -gU "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${defs}" "${ggml_exports}"
  exports="$(nm -gU "${dylib}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^_${sym}$" || fail "${label}: _${sym} is not exported"
  done
  check_only_abi_exported "${label}" "${exports}" "_"
  check_families "${label}" "$(nm -U "${dylib}" | c++filt)"
  echo "${label}: OK"
}

mode="${1:-host}"
shift || true
case "${mode}" in
  host)
    build_dir="${1:-${REPO_ROOT}/build/native-transcribe}"
    case "$(uname -s)" in
      Linux) elf_audit "linux-x64" "${build_dir}/lib/libkggml_transcribe.so" "${REPO_ROOT}/build/native/lib" "yes" ;;
      Darwin) macho_audit "macos-arm64" "${build_dir}/lib/libkggml_transcribe.dylib" "${REPO_ROOT}/build/native/lib" ;;
      *) fail "unsupported host for transcribe linkage audit: $(uname -s)" ;;
    esac
    # Hardening of the engine's shipped library (#204; scripts/ci/audit-hardening.sh).
    cet=()
    [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]] || cet=(--cet)
    "${REPO_ROOT}/scripts/ci/audit-hardening.sh" ${cet[@]+"${cet[@]}"} "${build_dir}/lib"
    ;;
  android)
    abis=("$@")
    [[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)
    for abi in "${abis[@]}"; do
      lib_dir="${REPO_ROOT}/build/native-transcribe-android-${abi}/lib"
      elf_audit "android-${abi}" "${lib_dir}/libkggml_transcribe.so" "${REPO_ROOT}/build/native-android-${abi}/lib" "no"
      "${REPO_ROOT}/scripts/ci/audit-hardening.sh" "${lib_dir}"
    done
    ;;
  *) fail "unknown mode '${mode}' (host [build dir] | android [abi ...])" ;;
esac
echo "transcribe linkage audit: OK"
