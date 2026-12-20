#!/usr/bin/env bash
# Exported C ABI snapshot check (issue #150): every kggml native library's exported `kggml_*` C functions and
# `Java_com_donfuldauer_*` JNI entry points must match the committed `kggml-<module>/native/abi/<lib>.symbols`.
# Adding, removing or renaming an export without updating the snapshot fails this check, so every C ABI change is
# explicit and reviewed in the PR diff. Test hooks (`kggml_*_test_*`, exported only by `KGGML_<ENGINE>_TEST_HOOKS`
# host builds) are filtered out.
#
# Expects the host builds (./kggml-runtime/native/scripts/build-host.sh and each engine's build-host.sh) in
# build/native, build/native-whisper, build/native-llama, build/native-diffusion, build/native-upscaler and
# build/native-transcribe.
# Shared by CI (.github/workflows/ci.yml, Linux native step) and ./scripts/ci-local.sh (native step).
#
# Usage: scripts/ci/check-c-abi.sh [--update] [--build-root DIR] [--abi-root DIR] [--modules "MODULE ..."]
#   --update          rewrite the .symbols files from the current build instead of comparing
#   --modules LIST    only these modules (e.g. "kggml-runtime kggml-llama"; default: every one), for a local run that
#                     built only the changed modules (./scripts/ci-local.sh)
#   --build-root DIR  directory holding native, native-whisper, ... (default: <repo>/build)
#   --abi-root DIR    directory holding kggml-<module>/native/abi (default: the repository root)
# Linux reads `nm -D --defined-only`; macOS reads `nm -gU` (leading `_` stripped).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
build_root="${REPO_ROOT}/build"
abi_root="${REPO_ROOT}"
update=false
modules=""
NM="${NM:-nm}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --update) update=true ;;
    --build-root)
      build_root="$2"
      shift
      ;;
    --abi-root)
      abi_root="$2"
      shift
      ;;
    --modules)
      modules="$2"
      shift
      ;;
    -h | --help)
      sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

case "$(uname -s)" in
  Linux) ext=so ;;
  Darwin) ext=dylib ;;
  *)
    echo "FAIL: unsupported host $(uname -s)" >&2
    exit 1
    ;;
esac

# Prints the sorted kggml C / JNI exports of a shared library.
exports_of() {
  local raw
  if [[ "${ext}" == "so" ]]; then
    raw="$("${NM}" -D --defined-only "$1" | awk 'NF >= 3 {print $3}')"
  else
    raw="$("${NM}" -gU "$1" | awk 'NF >= 3 {print $3}' | sed 's/^_//')"
  fi
  grep -E '^(kggml_|Java_com_donfuldauer_)' <<<"${raw}" | grep -Ev '^kggml_[a-z0-9_]*_test_' | LC_ALL=C sort -u || true
}

# module  build-dir  library names
targets=(
  "kggml-runtime native kggml_runtime kggml_runtime_jni"
  "kggml-whisper native-whisper kggml_whisper kggml_whisper_jni"
  "kggml-llama native-llama kggml_llama kggml_llama_jni kggml_llama_mtmd kggml_llama_mtmd_jni kggml_llama_agent kggml_llama_agent_jni"
  "kggml-diffusion native-diffusion kggml_diffusion kggml_diffusion_jni kggml_diffusion_vocab_t5 kggml_diffusion_vocab_t5_jni kggml_diffusion_vocab_umt5 kggml_diffusion_vocab_umt5_jni kggml_diffusion_vocab_qwen kggml_diffusion_vocab_qwen_jni kggml_diffusion_vocab_mistral kggml_diffusion_vocab_mistral_jni"
  "kggml-upscaler native-upscaler kggml_upscaler kggml_upscaler_jni"
  "kggml-transcribe native-transcribe kggml_transcribe kggml_transcribe_jni kggml_transcribe_fastconformer kggml_transcribe_fastconformer_jni"
)

# Every --modules name must be a target: a typo (or a Gradle path) would otherwise check nothing and pass.
for wanted in ${modules}; do
  known=false
  for entry in "${targets[@]}"; do
    if [[ "${entry%% *}" == "${wanted}" ]]; then known=true; fi
  done
  if [[ "${known}" != true ]]; then
    echo "unknown --modules entry: ${wanted} (known: kggml-runtime kggml-whisper kggml-llama kggml-diffusion kggml-upscaler kggml-transcribe)" >&2
    exit 2
  fi
done

failures=0
for entry in "${targets[@]}"; do
  read -r module dir libs <<<"${entry}"
  if [[ -n "${modules}" && " ${modules} " != *" ${module} "* ]]; then
    continue
  fi
  for lib in ${libs}; do
    binary="${build_root}/${dir}/lib/lib${lib}.${ext}"
    snapshot="${abi_root}/${module}/native/abi/lib${lib}.symbols"
    if [[ ! -e "${binary}" ]]; then
      echo "FAIL: ${binary} not found (run ${module}/native/scripts/build-host.sh first)" >&2
      failures=$((failures + 1))
      continue
    fi
    current="$(exports_of "${binary}")"
    if [[ -z "${current}" ]]; then
      echo "FAIL: lib${lib}: no kggml_* / Java_com_donfuldauer_* exports read from ${binary}" >&2
      failures=$((failures + 1))
      continue
    fi
    if [[ "${update}" == true ]]; then
      mkdir -p "$(dirname "${snapshot}")"
      printf '%s\n' "${current}" >"${snapshot}"
      echo "updated ${snapshot#"${abi_root}/"} ($(wc -l <"${snapshot}" | tr -d ' ') symbols)"
      continue
    fi
    if [[ ! -f "${snapshot}" ]]; then
      echo "FAIL: ${snapshot#"${abi_root}/"} is missing (create it with scripts/ci/check-c-abi.sh --update)" >&2
      failures=$((failures + 1))
      continue
    fi
    if ! diff_out="$(diff -u --label "${snapshot#"${abi_root}/"} (committed)" --label "lib${lib} (built)" \
      "${snapshot}" <(printf '%s\n' "${current}"))"; then
      echo "${diff_out}" >&2
      echo "FAIL: lib${lib} exports differ from ${snapshot#"${abi_root}/"}" >&2
      failures=$((failures + 1))
      continue
    fi
    echo "lib${lib}: OK ($(wc -l <<<"${current}" | tr -d ' ') exports)"
  done
done

if [[ "${failures}" -gt 0 ]]; then
  if [[ "${update}" == true ]]; then
    echo "FAIL: --update was partial: ${failures} snapshot(s) not written (see the FAIL lines above); the other" \
      "snapshots were refreshed. Fix the builds and run --update again." >&2
    exit 1
  fi
  cat >&2 <<'EOF'

The exported C ABI changed. If the change is intended, run scripts/ci/check-c-abi.sh --update after the host
builds, commit the .symbols files in the same PR, and note removed or changed functions in the PR description
(docs/RELEASING.md, "API compatibility").
EOF
  exit 1
fi
[[ "${update}" == true ]] || echo "C ABI snapshots: OK"
