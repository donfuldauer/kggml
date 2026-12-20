#!/usr/bin/env bash
# Regression test for scripts/ci/check-c-abi.sh (issue #150) with a fake `nm` over synthetic export lists, so it
# needs no native build. Covers: --update writes the snapshots, an unchanged build passes, an added or removed
# kggml_* / JNI export fails, test hooks and non-kggml symbols are ignored, and a missing library or snapshot fails.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="${REPO_ROOT}/scripts/ci/check-c-abi.sh"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

case "$(uname -s)" in
  Linux)
    ext=so
    prefix=""
    ;;
  Darwin)
    ext=dylib
    prefix="_"
    ;;
  *)
    echo "skip: unsupported host"
    exit 0
    ;;
esac

# The fake nm prints "<addr> T <symbol>" for every line of <library>.exports (the "library" file is never read).
mkdir -p "$T/bin"
cat >"$T/bin/nm" <<'EOF'
#!/usr/bin/env bash
lib="${*: -1}"
while IFS= read -r sym; do [[ -n "$sym" ]] && echo "0000000000001000 T ${KGGML_FAKE_PREFIX}${sym}"; done <"${lib}.exports"
EOF
chmod +x "$T/bin/nm"
export NM="$T/bin/nm" KGGML_FAKE_PREFIX="${prefix}"

# lib <build-dir> <name> <symbols...>
lib() {
  local dir="$T/build/$1/lib" name="$2"
  shift 2
  mkdir -p "$dir"
  : >"$dir/lib${name}.${ext}"
  printf '%s\n' "$@" >"$dir/lib${name}.${ext}.exports"
}
reset_build() {
  rm -rf "$T/build"
  lib native kggml_runtime kggml_runtime_init kggml_runtime_ggml_version ggml_init kggml_runtime_test_inject_fault
  lib native kggml_runtime_jni Java_com_donfuldauer_kggml_runtime_KggmlRuntimeJni_nativeInit JNI_OnLoad
  lib native-whisper kggml_whisper kggml_whisper_transcribe kggml_whisper_test_inject_fault whisper_full
  lib native-whisper kggml_whisper_jni Java_com_donfuldauer_kggml_whisper_KggmlWhisperJni_nativeTestHooksAvailable
  lib native-llama kggml_llama kggml_llama_generate
  lib native-llama kggml_llama_jni Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_nativeGenerate
  # kggml-llama-multimodal's add-on library (issue #450), built by llama's native project.
  lib native-llama kggml_llama_mtmd kggml_llama_mtmd_tokenize
  lib native-llama kggml_llama_mtmd_jni Java_com_donfuldauer_kggml_llama_multimodal_KggmlLlamaMtmdJni_nativeMtmdFree
  # kggml-llama-agent's add-on library (issue #407), built by llama's native project.
  lib native-llama kggml_llama_agent kggml_llama_agent_templates_init
  lib native-llama kggml_llama_agent_jni Java_com_donfuldauer_kggml_llama_agent_KggmlLlamaAgentJni_nativeTemplatesInit
  lib native-diffusion kggml_diffusion kggml_diffusion_generate
  lib native-diffusion kggml_diffusion_jni Java_com_donfuldauer_kggml_diffusion_KggmlDiffusionJni_nativeGenerate
  lib native-upscaler kggml_upscaler kggml_upscaler_upscale
  lib native-upscaler kggml_upscaler_jni Java_com_donfuldauer_kggml_upscaler_KggmlUpscalerJni_nativeUpscale
  lib native-transcribe kggml_transcribe kggml_transcribe_run
  lib native-transcribe kggml_transcribe_jni Java_com_donfuldauer_kggml_transcribe_KggmlTranscribeJni_nativeStreamFeed
  # kggml-transcribe-fastconformer's add-on library (issue #403), built by transcribe's native project.
  lib native-transcribe kggml_transcribe_fastconformer kggml_transcribe_fastconformer_install
  lib native-transcribe kggml_transcribe_fastconformer_jni \
    Java_com_donfuldauer_kggml_transcribe_fastconformer_KggmlTranscribeFastConformerJni_nativeInstall
  # The tokenizer add-ons (issue #450), built by diffusion's native project.
  local vocab
  for vocab in t5 umt5 qwen mistral; do
    lib native-diffusion "kggml_diffusion_vocab_${vocab}" "kggml_diffusion_vocab_${vocab}"
    lib native-diffusion "kggml_diffusion_vocab_${vocab}_jni" "Java_com_donfuldauer_kggml_diffusion_tokenizer_${vocab}_VocabJni_nativeData"
  done
}

fails=0
expect() { # name want args...
  local name="$1" want="$2"
  shift 2
  set +e
  "${SCRIPT}" --build-root "$T/build" --abi-root "$T/abi" "$@" >"$T/out" 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}
expect_out() { # name pattern
  if grep -Eq -- "$2" "$T/out"; then echo "ok   $1"; else
    echo "FAIL $1: output lacks /$2/"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}

reset_build
expect "missing snapshots fail" 1
expect_out "missing snapshot names --update" 'check-c-abi.sh --update'
expect "--update writes snapshots" 0 --update
runtime_snap="$T/abi/kggml-runtime/native/abi/libkggml_runtime.symbols"
if [[ "$(cat "${runtime_snap}")" == $'kggml_runtime_ggml_version\nkggml_runtime_init' ]]; then
  echo "ok   snapshot is sorted, filtered (no ggml_*, no _test_ hooks)"
else
  echo "FAIL snapshot content:"
  cat "${runtime_snap}"
  fails=$((fails + 1))
fi
if grep -q 'JNI_OnLoad' "$T/abi/kggml-runtime/native/abi/libkggml_runtime_jni.symbols"; then
  echo "FAIL JNI_OnLoad leaked into the JNI snapshot"
  fails=$((fails + 1))
else
  echo "ok   JNI snapshot keeps only Java_com_donfuldauer_* exports"
fi
if grep -q 'nativeTestHooksAvailable' "$T/abi/kggml-whisper/native/abi/libkggml_whisper_jni.symbols"; then
  echo "ok   JNI test entry points (always exported) stay in the snapshot"
else
  echo "FAIL JNI test entry point dropped"
  fails=$((fails + 1))
fi
expect "unchanged build passes" 0

lib native-whisper kggml_whisper kggml_whisper_transcribe kggml_whisper_new_function
expect "added C export fails" 1
expect_out "diff shows the added export" '^\+kggml_whisper_new_function$'

reset_build
lib native-llama kggml_llama_jni JNI_OnLoad Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_nativeFree
expect "removed JNI export fails" 1
expect_out "diff shows the removed export" '^-Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_nativeGenerate$'

reset_build
lib native kggml_runtime kggml_runtime_init kggml_runtime_ggml_version kggml_runtime_test_new_hook ggml_new_thing
expect "new test hook / ggml export is ignored" 0

reset_build
rm "$T/build/native-diffusion/lib/libkggml_diffusion.${ext}"
expect "missing library fails" 1
expect_out "missing library is named" "libkggml_diffusion\.${ext} not found"
expect "partial --update fails" 1 --update
expect_out "partial --update says so" '--update was partial: 1 snapshot'
expect "--modules skips the modules not named (the missing diffusion build)" 0 --modules "kggml-runtime kggml-llama"
expect "--modules still checks a named module that is missing" 1 --modules "kggml-diffusion"
lib native-llama kggml_llama kggml_llama_new_function
expect "--modules still compares a named module" 1 --modules "kggml-llama"
expect "--modules rejects an unknown module" 2 --modules "kggml-lamma"
expect "--modules rejects a Gradle path" 2 --modules ":kggml-llama"

if [[ $fails -eq 0 ]]; then
  echo "check-c-abi tests: all passed"
else
  echo "check-c-abi tests: ${fails} failed"
  exit 1
fi
