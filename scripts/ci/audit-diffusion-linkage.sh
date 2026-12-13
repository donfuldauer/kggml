#!/usr/bin/env bash
# Audits that libkggml_diffusion (stable-diffusion.cpp + Kggml C ABI) links the :kggml-runtime ggml dynamically and
# contains no copy of ggml.
#
#   host               Linux / macOS desktop build in build/native-diffusion (runtime in build/native).
#   android [abi ...]  Android build in build/native-diffusion-android-<abi> (runtime in build/native-android-<abi>);
#                      default ABIs: arm64-v8a x86_64.
#
# Checks: NEEDED / LC_LOAD_DYLIB entries on libggml, libggml-base and libkggml_runtime; no symbol that ggml exports
# is *defined* in libkggml_diffusion (any binding, so a static copy hidden by visibility is caught too); the
# stable-diffusion.cpp + kggml C ABI is exported; no whisper.cpp / llama.cpp / libmtmd symbol is defined; Android
# sonames are unversioned and test hooks are absent from release (Android) builds; the libkggml_diffusion_jni bridge
# (ELF) links libkggml_diffusion dynamically, defines no ggml / gguf / whisper.cpp / llama.cpp / stable-diffusion.cpp
# symbols and exports only Java_* entry points. The tokenizer add-ons' libraries (#450, libkggml_diffusion_vocab_<name>
# and its _jni bridge) link no Kggml or ggml library, export only their accessor (the bridge: only Java_* entry points,
# linking its data library), and the engine defines none of their accessors. Shared by CI and ./scripts/ci-local.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() {
  echo "FAIL: $*" >&2
  exit 1
}
contains() { grep -Eq -- "$2" <<<"$1"; }

# ggml C API names (ggml_* / gguf_*) exported by the runtime's ggml libraries vs names defined anywhere in the
# diffusion library. (C++ std:: template instantiations legitimately appear in both and are ignored.)
check_no_duplicate_ggml() {
  local label="$1" sd_defs="$2" ggml_exports
  ggml_exports="$(grep -E '^_?(ggml|gguf)_' <<<"$3" || true)"
  local dups
  dups="$(comm -12 <(sort -u <<<"${sd_defs}") <(sort -u <<<"${ggml_exports}") || true)"
  if [[ -n "${dups}" ]]; then
    echo "${dups}" | head -n 20 >&2
    fail "${label}: libkggml_diffusion defines $(wc -l <<<"${dups}") symbol(s) that ggml exports (embedded ggml copy)"
  fi
  contains "${ggml_exports}" '^_?ggml_init$' || fail "${label}: could not read ggml exports (ggml_init missing)"
  if grep -Eq '^_?(whisper|llama|mtmd)_' <<<"${sd_defs}"; then
    fail "${label}: libkggml_diffusion embeds whisper.cpp / llama.cpp / libmtmd symbols"
  fi
}

REQUIRED_EXPORTS=(new_sd_ctx free_sd_ctx generate_image sd_set_progress_callback sd_get_system_info
  kggml_diffusion_context_create kggml_diffusion_context_free kggml_diffusion_generate kggml_diffusion_image_free
  kggml_diffusion_request_abort kggml_diffusion_clear_abort kggml_diffusion_last_error kggml_diffusion_upstream_commit)

elf_audit() {
  local label="$1" sd_so="$2" ggml_dir="$3" expect_versioned="$4"
  [[ -f "${sd_so}" ]] || fail "${label}: ${sd_so} not found"
  local dyn
  dyn="$(readelf -d "${sd_so}")"
  echo "${dyn}" | grep -E 'NEEDED|SONAME' || true
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: libkggml_diffusion does not link ${lib}.so dynamically"
  done
  if contains "${dyn}" 'NEEDED.*\[lib(whisper|llama|kggml_whisper|kggml_llama)'; then
    fail "${label}: libkggml_diffusion depends on another engine"
  fi
  if [[ "${expect_versioned}" == "no" ]]; then
    contains "${dyn}" 'SONAME.*\[libkggml_diffusion\.so\]' || fail "${label}: libkggml_diffusion.so has a versioned SONAME"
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
  # The vendored zip / miniz helpers are internal (hidden), never part of the ABI.
  if contains "${exports}" '^(zip_|mz_|tdefl_|tinfl_)'; then fail "${label}: vendored zip / miniz symbols are exported"; fi
  if [[ "${expect_versioned}" == "no" ]] && contains "${exports}" '^kggml_diffusion_test_'; then
    fail "${label}: release build exports test hooks"
  fi
  echo "${label}: OK"
  jni_elf_audit "${label}" "$(dirname "${sd_so}")/libkggml_diffusion_jni.so" "${ggml_exports}" "${expect_versioned}"
  vocab_elf_audit "${label}" "$(dirname "${sd_so}")" "${expect_versioned}"
}

# The DiffusionEngine JNI bridge must link libkggml_diffusion dynamically, embed neither ggml / gguf nor any engine
# (whisper.cpp, llama.cpp, stable-diffusion.cpp), and export nothing but its JNI entry points (version script).
jni_elf_audit() {
  local label="$1" jni_so="$2" ggml_exports="$3" expect_versioned="$4"
  [[ -f "${jni_so}" ]] || fail "${label}: ${jni_so} not found (KggmlDiffusion JNI bridge)"
  local dyn defs exports
  dyn="$(readelf -d "${jni_so}")"
  contains "${dyn}" 'NEEDED.*\[libkggml_diffusion\.so' || fail "${label}: libkggml_diffusion_jni does not link libkggml_diffusion.so"
  if [[ "${expect_versioned}" == "no" ]] && contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then
    fail "${label}: libkggml_diffusion_jni has a versioned NEEDED entry (Android loads by file name)"
  fi
  defs="$(nm --defined-only "${jni_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  check_no_duplicate_ggml "${label} (jni)" "${defs}" "${ggml_exports}"
  if grep -Eq '^_?(ggml_|gguf_|whisper_|llama_|mtmd_)' <<<"${defs}"; then
    fail "${label}: libkggml_diffusion_jni defines ggml / gguf / whisper / llama symbols"
  fi
  if grep -Eq '^_?(new_sd_ctx|free_sd_ctx|generate_image|sd_get_system_info)$' <<<"${defs}"; then
    fail "${label}: libkggml_diffusion_jni embeds stable-diffusion.cpp"
  fi
  exports="$(nm -D --defined-only "${jni_so}" | awk '{print $3}')"
  contains "${exports}" '^Java_com_donfuldauer_kggml_diffusion_KggmlDiffusionJni_nativeGenerate$' \
    || fail "${label}: libkggml_diffusion_jni does not export nativeGenerate"
  if grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | grep -q .; then
    grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | head -n 10 >&2
    fail "${label}: libkggml_diffusion_jni exports non-JNI symbols"
  fi
  echo "${label}: libkggml_diffusion_jni OK"
}

VOCAB_ADDONS=(t5 umt5 qwen mistral)
VOCAB_JNI_CLASSES=(KggmlT5VocabJni KggmlUmt5VocabJni KggmlQwenVocabJni KggmlMistralVocabJni)

# The tokenizer add-ons (#450): data libraries that link nothing of Kggml / ggml and export only their accessor.
vocab_elf_audit() {
  local label="$1" dir="$2" expect_versioned="$3" i name so jni dyn exports
  local engine_exports
  engine_exports="$(nm -D --defined-only "${dir}/libkggml_diffusion.so" | awk '{print $3}')"
  if contains "${engine_exports}" '^kggml_diffusion_vocab_(t5|umt5|qwen|mistral)$'; then
    fail "${label}: libkggml_diffusion defines a tokenizer add-on's accessor (its vocabulary is embedded)"
  fi
  for i in "${!VOCAB_ADDONS[@]}"; do
    name="${VOCAB_ADDONS[${i}]}"
    so="${dir}/libkggml_diffusion_vocab_${name}.so"
    jni="${dir}/libkggml_diffusion_vocab_${name}_jni.so"
    [[ -f "${so}" && -f "${jni}" ]] || fail "${label}: libkggml_diffusion_vocab_${name}(_jni).so not found in ${dir}"
    dyn="$(readelf -d "${so}")"
    if contains "${dyn}" 'NEEDED.*\[lib(ggml|kggml_|stable)'; then
      fail "${label}: libkggml_diffusion_vocab_${name} links a Kggml / ggml library (it is data only)"
    fi
    if [[ "${expect_versioned}" == "no" ]]; then
      contains "${dyn}" "SONAME.*\[libkggml_diffusion_vocab_${name}\.so\]" \
        || fail "${label}: libkggml_diffusion_vocab_${name}.so has a versioned SONAME"
    fi
    exports="$(nm -D --defined-only "${so}" | awk '{print $3}' | grep -Ev '^(_init|_fini|_edata|_end|__bss_start)$' || true)"
    [[ "${exports}" == "kggml_diffusion_vocab_${name}" ]] \
      || fail "${label}: libkggml_diffusion_vocab_${name} must export only kggml_diffusion_vocab_${name}, got: $(echo "${exports}" | xargs)"
    dyn="$(readelf -d "${jni}")"
    contains "${dyn}" "NEEDED.*\[libkggml_diffusion_vocab_${name}\.so" \
      || fail "${label}: libkggml_diffusion_vocab_${name}_jni does not link libkggml_diffusion_vocab_${name}.so"
    if contains "${dyn}" 'NEEDED.*\[lib(ggml|kggml_(runtime|diffusion\.))'; then
      fail "${label}: libkggml_diffusion_vocab_${name}_jni links the engine or ggml"
    fi
    exports="$(nm -D --defined-only "${jni}" | awk '{print $3}')"
    contains "${exports}" "^Java_com_donfuldauer_kggml_diffusion_tokenizer_${name}_${VOCAB_JNI_CLASSES[${i}]}_nativeData$" \
      || fail "${label}: libkggml_diffusion_vocab_${name}_jni does not export its nativeData entry point"
    if grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | grep -q .; then
      fail "${label}: libkggml_diffusion_vocab_${name}_jni exports non-JNI symbols"
    fi
  done
  echo "${label}: tokenizer add-ons (${VOCAB_ADDONS[*]}) OK"
  vocab_placement "${dir}/libkggml_diffusion.so" "${dir}/libkggml_diffusion_vocab_%s.so"
}

# The engine embeds the CLIP merges and none of the add-ons' vocabularies, each of which is in its own add-on
# (scripts/ci/check_vocab_placement.py samples the pinned upstream data). $2: the add-on path, %s = the vocabulary.
vocab_placement() {
  local engine="$1" pattern="$2" name args=()
  for name in "${VOCAB_ADDONS[@]}"; do
    # shellcheck disable=SC2059 # the pattern is ours, with one %s for the vocabulary name
    args+=("${name}=$(printf "${pattern}" "${name}")")
  done
  # shellcheck source=scripts/ci/python.sh
  source "${REPO_ROOT}/scripts/ci/python.sh" && kggml_require_python 3.9
  kggml_python "${REPO_ROOT}/scripts/ci/check_vocab_placement.py" \
    "${REPO_ROOT}/kggml-diffusion/native/third_party/stable-diffusion.cpp/src" "${engine}" "${args[@]}" \
    || fail "tokenizer vocabularies are not where they belong (see above)"
}

vocab_macho_audit() {
  local label="$1" dir="$2" name exports
  for name in "${VOCAB_ADDONS[@]}"; do
    local dylib="${dir}/libkggml_diffusion_vocab_${name}.dylib"
    [[ -f "${dylib}" ]] || fail "${label}: ${dylib} not found"
    # otool -L lists the library's own install name (LC_ID_DYLIB) after the file name: neither is a dependency.
    # Captured first: grep -q on a pipe can end it early, and pipefail would then turn a match into a pass.
    local deps
    deps="$(otool -L "${dylib}" | tail -n +2 | grep -v "libkggml_diffusion_vocab_${name}\." || true)"
    if grep -Eq 'lib(ggml|kggml_)' <<<"${deps}"; then
      fail "${label}: libkggml_diffusion_vocab_${name} links a Kggml / ggml library (it is data only)"
    fi
    # (Linker-provided header symbols, __mh_*, are not part of the library's API.)
    exports="$(nm -gU "${dylib}" | awk '{print $3}' | grep -v '^__mh_' || true)"
    [[ "${exports}" == "_kggml_diffusion_vocab_${name}" ]] \
      || fail "${label}: libkggml_diffusion_vocab_${name} must export only _kggml_diffusion_vocab_${name}, got: $(echo "${exports}" | xargs)"
  done
  echo "${label}: tokenizer add-ons (${VOCAB_ADDONS[*]}) OK"
  vocab_placement "${dir}/libkggml_diffusion.dylib" "${dir}/libkggml_diffusion_vocab_%s.dylib"
}

macho_audit() {
  local label="$1" sd_dylib="$2" ggml_dir="$3"
  [[ -f "${sd_dylib}" ]] || fail "${label}: ${sd_dylib} not found"
  local libs
  libs="$(otool -L "${sd_dylib}")"
  echo "${libs}"
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${libs}" "${lib}\." || fail "${label}: libkggml_diffusion does not link ${lib} dynamically"
  done
  local sd_defs ggml_exports exports
  sd_defs="$(nm -U "${sd_dylib}" | awk 'NF >= 3 {print $3}')"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.dylib; do [[ -L "${f}" ]] || nm -gU "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${sd_defs}" "${ggml_exports}"
  exports="$(nm -gU "${sd_dylib}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^_${sym}$" || fail "${label}: _${sym} is not exported"
  done
  if contains "${exports}" '^_(zip_|mz_|tdefl_|tinfl_)'; then fail "${label}: vendored zip / miniz symbols are exported"; fi
  echo "${label}: OK"
  vocab_macho_audit "${label}" "$(dirname "${sd_dylib}")"
}

mode="${1:-host}"
shift || true
case "${mode}" in
  host)
    case "$(uname -s)" in
      Linux) elf_audit "linux-x64" "${REPO_ROOT}/build/native-diffusion/lib/libkggml_diffusion.so" \
        "${REPO_ROOT}/build/native/lib" "yes" ;;
      Darwin) macho_audit "macos-arm64" "${REPO_ROOT}/build/native-diffusion/lib/libkggml_diffusion.dylib" \
        "${REPO_ROOT}/build/native/lib" ;;
      *) fail "unsupported host for diffusion linkage audit: $(uname -s)" ;;
    esac
    ;;
  android)
    abis=("$@")
    [[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)
    for abi in "${abis[@]}"; do
      elf_audit "android-${abi}" "${REPO_ROOT}/build/native-diffusion-android-${abi}/lib/libkggml_diffusion.so" \
        "${REPO_ROOT}/build/native-android-${abi}/lib" "no"
    done
    ;;
  *) fail "unknown mode '${mode}' (host | android [abi ...])" ;;
esac
# Hardening of the engine's shipped libraries (#204; scripts/ci/audit-hardening.sh).
if [[ "${mode}" == host ]]; then
  cet=()
  [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]] || cet=(--cet)
  "${REPO_ROOT}/scripts/ci/audit-hardening.sh" ${cet[@]+"${cet[@]}"} "${REPO_ROOT}/build/native-diffusion/lib"
else
  for abi in "${abis[@]}"; do
    "${REPO_ROOT}/scripts/ci/audit-hardening.sh" "${REPO_ROOT}/build/native-diffusion-android-${abi}/lib"
  done
fi
echo "diffusion linkage audit: OK"
