#!/usr/bin/env bash
# Audits that libkggml_llama (llama.cpp + Kggml C ABI), its multimodal add-on libkggml_llama_mtmd (libmtmd + its C
# ABI, #450) and its agent add-on libkggml_llama_agent (llama.cpp's chat layer + its C ABI, #407) link the
# :kggml-runtime ggml dynamically and contain no copy of ggml, that the engine holds no libmtmd code and the add-ons no
# llama.cpp (they link libkggml_llama for it).
#
#   host               Linux / macOS desktop build in build/native-llama (runtime in build/native).
#   android [abi ...]  Android build in build/native-llama-android-<abi> (runtime in build/native-android-<abi>);
#                      default ABIs: arm64-v8a x86_64.
#
# Checks: NEEDED / LC_LOAD_DYLIB entries on libggml, libggml-base and libkggml_runtime; no symbol that ggml
# exports is *defined* in libkggml_llama (any binding, so a static copy hidden by visibility is caught too);
# the llama.cpp + kggml C ABI is exported and no Jinja / JSON symbol is; no whisper.cpp symbol is defined; no libmtmd
# (mtmd_* / clip_*) symbol is defined in libkggml_llama; libkggml_llama_mtmd links libkggml_llama, defines no llama.cpp
# and exports the libmtmd + kggml_llama_mtmd C ABI; libkggml_llama_agent links libkggml_llama, defines no llama.cpp,
# exports its C ABI and keeps its private Jinja / JSON / chat-layer copy hidden; Android sonames are unversioned and test hooks are absent from
# release (Android) builds; the JNI bridges (ELF) link their library dynamically and export only Java_* entry points.
# Shared by CI and ./scripts/ci-local.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() {
  echo "FAIL: $*" >&2
  exit 1
}
contains() { grep -Eq -- "$2" <<<"$1"; }

# ggml C API names (ggml_* / gguf_*) exported by the runtime's ggml libraries vs names defined anywhere in the
# llama library. (C++ std:: template instantiations legitimately appear in both and are ignored.)
check_no_duplicate_ggml() {
  local label="$1" llama_defs="$2" ggml_exports
  ggml_exports="$(grep -E '^_?(ggml|gguf)_' <<<"$3" || true)"
  local dups
  dups="$(comm -12 <(sort -u <<<"${llama_defs}") <(sort -u <<<"${ggml_exports}") || true)"
  if [[ -n "${dups}" ]]; then
    echo "${dups}" | head -n 20 >&2
    fail "${label}: libkggml_llama defines $(wc -l <<<"${dups}") symbol(s) that ggml exports (embedded ggml copy)"
  fi
  contains "${ggml_exports}" '^_?ggml_init$' || fail "${label}: could not read ggml exports (ggml_init missing)"
  if grep -Eq '^_?whisper_' <<<"${llama_defs}"; then fail "${label}: libkggml_llama embeds whisper.cpp symbols"; fi
}

REQUIRED_EXPORTS=(llama_decode llama_model_load_from_file llama_set_abort_callback llama_sampler_init_grammar
  llama_state_seq_get_data kggml_llama_model_load kggml_llama_decode kggml_llama_request_abort kggml_llama_state_save
  kggml_llama_sampler_create kggml_llama_get_embeddings kggml_llama_chat_template_apply kggml_llama_memory_seq_shift
  kggml_llama_addon_interface kggml_llama_addon_check_context)
# The multimodal add-on (#450): libmtmd's API and the kggml_llama_mtmd C ABI.
MTMD_REQUIRED_EXPORTS=(mtmd_init_from_file mtmd_tokenize mtmd_helper_bitmap_init_from_buf kggml_llama_mtmd_eval
  kggml_llama_mtmd_tokenize kggml_llama_mtmd_eval_chunks kggml_llama_mtmd_chunks_free kggml_llama_mtmd_check_engine
  kggml_llama_mtmd_last_error)
# The agent add-on (#407): its C ABI.
AGENT_REQUIRED_EXPORTS=(kggml_llama_agent_version kggml_llama_agent_check_engine kggml_llama_agent_last_error
  kggml_llama_agent_templates_init kggml_llama_agent_session_init kggml_llama_agent_session_feed
  kggml_llama_agent_session_message)

# libkggml_llama holds no libmtmd code (#450): no defined symbol of libmtmd's C API or its clip encoder.
check_no_mtmd() {
  local label="$1" llama_defs="$2" found
  found="$(grep -E '^_?(mtmd_|clip_|kggml_llama_mtmd_)' <<<"${llama_defs}" || true)"
  if [[ -n "${found}" ]]; then
    echo "${found}" | head -n 10 >&2
    fail "${label}: libkggml_llama defines $(wc -l <<<"${found}") libmtmd symbol(s) (they belong in libkggml_llama_mtmd)"
  fi
}

# llama.cpp's Jinja chat-template engine and its JSON wrapper (common/jinja, common/json.cpp; nlohmann/json) are
# compiled into libkggml_llama (and libkggml_llama_agent's own copy, with the chat layer, #407) but must stay hidden
# (issue #289): no exported symbol may name them (the C ABI's own kggml_llama_* functions, e.g.
# kggml_llama_chat_template_is_jinja, excepted).
check_no_chat_exports() {
  local label="$1" exports="$2" lib="${3:-libkggml_llama}" leaked
  leaked="$(grep -E 'jinja|common_|nlohmann|peg_parser' <<<"${exports}" | grep -Ev '^_?kggml_llama_' || true)"
  if [[ -n "${leaked}" ]]; then
    echo "${leaked}" | head -n 10 >&2
    fail "${label}: ${lib} exports $(wc -l <<<"${leaked}") Jinja / JSON / chat-layer symbol(s) (must be hidden)"
  fi
}

elf_audit() {
  local label="$1" llama_so="$2" ggml_dir="$3" expect_versioned="$4"
  [[ -f "${llama_so}" ]] || fail "${label}: ${llama_so} not found"
  local dyn
  dyn="$(readelf -d "${llama_so}")"
  echo "${dyn}" | grep -E 'NEEDED|SONAME' || true
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: libkggml_llama does not link ${lib}.so dynamically"
  done
  if [[ "${expect_versioned}" == "no" ]]; then
    contains "${dyn}" 'SONAME.*\[libkggml_llama\.so\]' || fail "${label}: libkggml_llama.so has a versioned SONAME"
    if contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then fail "${label}: versioned NEEDED entry (Android loads by file name)"; fi
  fi
  local llama_defs ggml_exports exports
  llama_defs="$(nm --defined-only "${llama_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  [[ -n "${llama_defs}" ]] || llama_defs="$(nm -D --defined-only "${llama_so}" | awk '{print $3}')"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.so; do nm -D --defined-only "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${llama_defs}" "${ggml_exports}"
  exports="$(nm -D --defined-only "${llama_so}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^${sym}$" || fail "${label}: ${sym} is not exported"
  done
  check_no_chat_exports "${label}" "${exports}"
  check_no_mtmd "${label}" "${llama_defs}"
  if [[ "${expect_versioned}" == "no" ]] && contains "${exports}" '^kggml_llama_test_'; then
    fail "${label}: release build exports test hooks"
  fi
  jni_elf_audit "${label}" "$(dirname "${llama_so}")/libkggml_llama_jni.so" "${ggml_exports}" "${expect_versioned}" \
    libkggml_llama 'Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_nativeDecode'
  mtmd_elf_audit "${label}" "$(dirname "${llama_so}")/libkggml_llama_mtmd.so" "${ggml_exports}" "${expect_versioned}"
  agent_elf_audit "${label}" "$(dirname "${llama_so}")/libkggml_llama_agent.so" "${ggml_exports}" "${expect_versioned}"
  echo "${label}: OK"
}

# The agent add-on: links libkggml_llama and the runtime's ggml dynamically, embeds neither ggml nor llama.cpp, exports
# its C ABI and none of its private chat-layer copy; its JNI bridge links it and exports only JNI entry points.
agent_elf_audit() {
  local label="$1" agent_so="$2" ggml_exports="$3" expect_versioned="$4"
  [[ -f "${agent_so}" ]] || fail "${label}: ${agent_so} not found (agent add-on)"
  local dyn defs exports
  dyn="$(readelf -d "${agent_so}")"
  for lib in libkggml_llama libggml-base; do
    contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: libkggml_llama_agent does not link ${lib}.so dynamically"
  done
  if [[ "${expect_versioned}" == "no" ]]; then
    contains "${dyn}" 'SONAME.*\[libkggml_llama_agent\.so\]' || fail "${label}: libkggml_llama_agent.so has a versioned SONAME"
    if contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then fail "${label}: versioned NEEDED entry in libkggml_llama_agent"; fi
  fi
  defs="$(nm --defined-only "${agent_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  [[ -n "${defs}" ]] || defs="$(nm -D --defined-only "${agent_so}" | awk '{print $3}')"
  check_no_duplicate_ggml "${label} (agent)" "${defs}" "${ggml_exports}"
  if grep -Eq '^_?(llama_decode|llama_model_load_from_file|llama_tokenize|kggml_llama_decode|mtmd_tokenize)$' <<<"${defs}"; then
    fail "${label}: libkggml_llama_agent embeds llama.cpp, libmtmd or the engine"
  fi
  exports="$(nm -D --defined-only "${agent_so}" | awk '{print $3}')"
  for sym in "${AGENT_REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^${sym}$" || fail "${label}: libkggml_llama_agent does not export ${sym}"
  done
  check_no_chat_exports "${label}" "${exports}" libkggml_llama_agent
  if [[ "${expect_versioned}" == "no" ]] && contains "${exports}" '^kggml_llama_agent_test_'; then
    fail "${label}: release libkggml_llama_agent exports test hooks"
  fi
  jni_elf_audit "${label}" "$(dirname "${agent_so}")/libkggml_llama_agent_jni.so" "${ggml_exports}" "${expect_versioned}" \
    libkggml_llama_agent 'Java_com_donfuldauer_kggml_llama_agent_KggmlLlamaAgentJni_nativeSessionFeed'
  echo "${label}: libkggml_llama_agent OK"
}

# The multimodal add-on: links libkggml_llama and the runtime's ggml dynamically, embeds neither ggml nor llama.cpp,
# exports libmtmd's API and its C ABI; its JNI bridge links it and exports only JNI entry points.
mtmd_elf_audit() {
  local label="$1" mtmd_so="$2" ggml_exports="$3" expect_versioned="$4"
  [[ -f "${mtmd_so}" ]] || fail "${label}: ${mtmd_so} not found (multimodal add-on)"
  local dyn defs exports
  dyn="$(readelf -d "${mtmd_so}")"
  for lib in libkggml_llama libggml-base; do
    contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: libkggml_llama_mtmd does not link ${lib}.so dynamically"
  done
  if [[ "${expect_versioned}" == "no" ]]; then
    contains "${dyn}" 'SONAME.*\[libkggml_llama_mtmd\.so\]' || fail "${label}: libkggml_llama_mtmd.so has a versioned SONAME"
    if contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then fail "${label}: versioned NEEDED entry in libkggml_llama_mtmd"; fi
  fi
  defs="$(nm --defined-only "${mtmd_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  [[ -n "${defs}" ]] || defs="$(nm -D --defined-only "${mtmd_so}" | awk '{print $3}')"
  check_no_duplicate_ggml "${label} (mtmd)" "${defs}" "${ggml_exports}"
  if grep -Eq '^_?(llama_decode|llama_model_load_from_file|llama_tokenize|kggml_llama_decode)$' <<<"${defs}"; then
    fail "${label}: libkggml_llama_mtmd embeds llama.cpp or the engine"
  fi
  exports="$(nm -D --defined-only "${mtmd_so}" | awk '{print $3}')"
  for sym in "${MTMD_REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^${sym}$" || fail "${label}: libkggml_llama_mtmd does not export ${sym}"
  done
  if [[ "${expect_versioned}" == "no" ]] && contains "${exports}" '^kggml_llama_mtmd_test_'; then
    fail "${label}: release libkggml_llama_mtmd exports test hooks"
  fi
  jni_elf_audit "${label}" "$(dirname "${mtmd_so}")/libkggml_llama_mtmd_jni.so" "${ggml_exports}" "${expect_versioned}" \
    libkggml_llama_mtmd 'Java_com_donfuldauer_kggml_llama_multimodal_KggmlLlamaMtmdJni_nativeMtmdEvalChunks'
  echo "${label}: libkggml_llama_mtmd OK"
}

# A JNI bridge (<lib>_jni) must link <lib> dynamically, embed neither ggml nor llama.cpp / libmtmd, and export nothing
# but its JNI entry points (version script).
jni_elf_audit() {
  local label="$1" jni_so="$2" ggml_exports="$3" expect_versioned="$4" lib="$5" entry="$6"
  local jni
  jni="$(basename "${jni_so}" .so)"
  [[ -f "${jni_so}" ]] || fail "${label}: ${jni_so} not found (JNI bridge of ${lib})"
  local dyn defs exports
  dyn="$(readelf -d "${jni_so}")"
  contains "${dyn}" "NEEDED.*\[${lib}\.so" || fail "${label}: ${jni} does not link ${lib}.so"
  if [[ "${expect_versioned}" == "no" ]] && contains "${dyn}" 'NEEDED.*\.so\.[0-9]'; then
    fail "${label}: ${jni} has a versioned NEEDED entry (Android loads by file name)"
  fi
  defs="$(nm --defined-only "${jni_so}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  check_no_duplicate_ggml "${label} (jni)" "${defs}" "${ggml_exports}"
  if grep -Eq '^_?(llama_decode|llama_model_load_from_file|mtmd_init_from_file|mtmd_tokenize)$' <<<"${defs}"; then
    fail "${label}: ${jni} embeds llama.cpp or libmtmd"
  fi
  exports="$(nm -D --defined-only "${jni_so}" | awk '{print $3}')"
  contains "${exports}" "^${entry}\$" || fail "${label}: ${jni} does not export ${entry}"
  if grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | grep -q .; then
    grep -Ev '^(Java_|JNI_On|_init$|_fini$|_edata$|_end$|__bss_start)' <<<"${exports}" | head -n 10 >&2
    fail "${label}: ${jni} exports non-JNI symbols"
  fi
  echo "${label}: ${jni} OK"
}

macho_audit() {
  local label="$1" llama_dylib="$2" ggml_dir="$3"
  [[ -f "${llama_dylib}" ]] || fail "${label}: ${llama_dylib} not found"
  local libs
  libs="$(otool -L "${llama_dylib}")"
  echo "${libs}"
  for lib in libggml libggml-base libkggml_runtime; do
    contains "${libs}" "${lib}\." || fail "${label}: libkggml_llama does not link ${lib} dynamically"
  done
  local llama_defs ggml_exports exports
  llama_defs="$(nm -U "${llama_dylib}" | awk 'NF >= 3 {print $3}')"
  ggml_exports="$(for f in "${ggml_dir}"/libggml*.dylib; do [[ -L "${f}" ]] || nm -gU "${f}" | awk '{print $3}'; done)"
  check_no_duplicate_ggml "${label}" "${llama_defs}" "${ggml_exports}"
  exports="$(nm -gU "${llama_dylib}" | awk '{print $3}')"
  for sym in "${REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^_${sym}$" || fail "${label}: _${sym} is not exported"
  done
  check_no_chat_exports "${label}" "${exports}"
  check_no_mtmd "${label}" "${llama_defs}"
  # The multimodal add-on next to it.
  local mtmd_dylib
  mtmd_dylib="$(dirname "${llama_dylib}")/libkggml_llama_mtmd.dylib"
  [[ -f "${mtmd_dylib}" ]] || fail "${label}: ${mtmd_dylib} not found (multimodal add-on)"
  libs="$(otool -L "${mtmd_dylib}")"
  contains "${libs}" 'libkggml_llama\.' || fail "${label}: libkggml_llama_mtmd does not link libkggml_llama dynamically"
  llama_defs="$(nm -U "${mtmd_dylib}" | awk 'NF >= 3 {print $3}')"
  check_no_duplicate_ggml "${label} (mtmd)" "${llama_defs}" "${ggml_exports}"
  if grep -Eq '^_(llama_decode|llama_model_load_from_file|kggml_llama_decode)$' <<<"${llama_defs}"; then
    fail "${label}: libkggml_llama_mtmd embeds llama.cpp or the engine"
  fi
  exports="$(nm -gU "${mtmd_dylib}" | awk '{print $3}')"
  for sym in "${MTMD_REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^_${sym}$" || fail "${label}: libkggml_llama_mtmd does not export _${sym}"
  done
  # The agent add-on next to it (#407).
  local agent_dylib
  agent_dylib="$(dirname "${llama_dylib}")/libkggml_llama_agent.dylib"
  [[ -f "${agent_dylib}" ]] || fail "${label}: ${agent_dylib} not found (agent add-on)"
  libs="$(otool -L "${agent_dylib}")"
  contains "${libs}" 'libkggml_llama\.' || fail "${label}: libkggml_llama_agent does not link libkggml_llama dynamically"
  llama_defs="$(nm -U "${agent_dylib}" | awk 'NF >= 3 {print $3}')"
  check_no_duplicate_ggml "${label} (agent)" "${llama_defs}" "${ggml_exports}"
  if grep -Eq '^_(llama_decode|llama_model_load_from_file|kggml_llama_decode)$' <<<"${llama_defs}"; then
    fail "${label}: libkggml_llama_agent embeds llama.cpp or the engine"
  fi
  exports="$(nm -gU "${agent_dylib}" | awk '{print $3}')"
  for sym in "${AGENT_REQUIRED_EXPORTS[@]}"; do
    contains "${exports}" "^_${sym}$" || fail "${label}: libkggml_llama_agent does not export _${sym}"
  done
  check_no_chat_exports "${label}" "${exports}" libkggml_llama_agent
  echo "${label}: OK"
}

mode="${1:-host}"
shift || true
case "${mode}" in
  host)
    case "$(uname -s)" in
      Linux) elf_audit "linux-x64" "${REPO_ROOT}/build/native-llama/lib/libkggml_llama.so" \
        "${REPO_ROOT}/build/native/lib" "yes" ;;
      Darwin) macho_audit "macos-arm64" "${REPO_ROOT}/build/native-llama/lib/libkggml_llama.dylib" \
        "${REPO_ROOT}/build/native/lib" ;;
      *) fail "unsupported host for llama linkage audit: $(uname -s)" ;;
    esac
    ;;
  android)
    abis=("$@")
    [[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)
    for abi in "${abis[@]}"; do
      elf_audit "android-${abi}" "${REPO_ROOT}/build/native-llama-android-${abi}/lib/libkggml_llama.so" \
        "${REPO_ROOT}/build/native-android-${abi}/lib" "no"
    done
    ;;
  *) fail "unknown mode '${mode}' (host | android [abi ...])" ;;
esac
# Hardening of the engine's shipped libraries (#204; scripts/ci/audit-hardening.sh).
if [[ "${mode}" == host ]]; then
  cet=()
  [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]] || cet=(--cet)
  "${REPO_ROOT}/scripts/ci/audit-hardening.sh" ${cet[@]+"${cet[@]}"} "${REPO_ROOT}/build/native-llama/lib"
else
  for abi in "${abis[@]}"; do
    "${REPO_ROOT}/scripts/ci/audit-hardening.sh" "${REPO_ROOT}/build/native-llama-android-${abi}/lib"
  done
fi
echo "llama linkage audit: OK"
