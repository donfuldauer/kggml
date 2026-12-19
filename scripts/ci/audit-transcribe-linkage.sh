#!/usr/bin/env bash
# Audits that libkggml_transcribe (transcribe.cpp + Kggml C ABI, #402) links the :kggml-runtime ggml dynamically,
# contains no copy of ggml, exports nothing but the kggml_transcribe_* C ABI and compiles only the model families it
# ships.
#
#   host [build dir]   Linux / macOS desktop build in build/native-transcribe (runtime in build/native).
#
# Checks: NEEDED / LC_LOAD_DYLIB entries on libggml, libggml-base and libkggml_runtime; no symbol that ggml exports is
# *defined* in libkggml_transcribe (any binding, so a static copy hidden by visibility is caught too); the kggml C ABI
# is exported and NOTHING else (transcribe.cpp's own default-visibility transcribe_* API stays local); no whisper.cpp /
# llama.cpp / stable-diffusion.cpp symbol is defined; transcribe.cpp's model families other than KGGML_FAMILIES are
# absent; hardening (scripts/ci/audit-hardening.sh). Shared by CI and ./scripts/ci-local.sh.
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
  local label="$1" so="$2" ggml_dir="$3"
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
  echo "${label}: OK"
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
case "${mode}" in
  host)
    build_dir="${2:-${REPO_ROOT}/build/native-transcribe}"
    case "$(uname -s)" in
      Linux) elf_audit "linux-x64" "${build_dir}/lib/libkggml_transcribe.so" "${REPO_ROOT}/build/native/lib" ;;
      Darwin) macho_audit "macos-arm64" "${build_dir}/lib/libkggml_transcribe.dylib" "${REPO_ROOT}/build/native/lib" ;;
      *) fail "unsupported host for transcribe linkage audit: $(uname -s)" ;;
    esac
    # Hardening of the engine's shipped library (#204; scripts/ci/audit-hardening.sh).
    cet=()
    [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]] || cet=(--cet)
    "${REPO_ROOT}/scripts/ci/audit-hardening.sh" ${cet[@]+"${cet[@]}"} "${build_dir}/lib"
    ;;
  *) fail "unknown mode '${mode}' (host [build dir])" ;;
esac
echo "transcribe linkage audit: OK"
