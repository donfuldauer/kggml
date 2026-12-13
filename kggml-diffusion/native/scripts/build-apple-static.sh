#!/usr/bin/env bash
# Builds :kggml-diffusion's Apple static library (issue #285) for iOS device (arm64), iOS simulator (arm64) and macOS
# (arm64; the Kotlin/Native macosArm64 target, #93).
#
# Each slice is ONE prelinked static archive, libkggml_diffusion.a: stable-diffusion.cpp + the Kggml C ABI, with ggml left
# unresolved. The Kotlin/Native final link resolves ggml against :kggml-runtime's libkggml_runtime.a, the single ggml
# of the app. The runtime slices are built first with kggml-runtime/native/scripts/build-apple-static.sh when missing.
#
# Requirements: macOS host with Xcode (xcodebuild, xcrun) and CMake >= 3.24.
# Output: <repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/libkggml_diffusion.a
#
# Usage: kggml-diffusion/native/scripts/build-apple-static.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
SUBMODULE="kggml-diffusion/native/third_party/stable-diffusion.cpp"
# shellcheck source=kggml-runtime/native/scripts/apple-static-lib.sh
source "${REPO_ROOT}/kggml-runtime/native/scripts/apple-static-lib.sh"
# shellcheck source=scripts/ci/python.sh
source "${REPO_ROOT}/scripts/ci/python.sh" # kggml_python: the vocabulary placement check (#450)
kggml_require_python 3.9

extra_args=()
case "${1:-}" in
  "") ;;
  -h | --help)
    sed -n '2,14p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac
kggml_apple_require_xcode

if [[ ! -f "${REPO_ROOT}/${SUBMODULE}/src/stable-diffusion.cpp" ]]; then
  echo "${SUBMODULE} missing; running: git submodule update --init ${SUBMODULE}" >&2
  git -C "${REPO_ROOT}" submodule update --init "${SUBMODULE}"
fi

for preset in "${KGGML_APPLE_PRESET_LIST[@]}"; do
  slice="$(kggml_apple_slice "${preset}")"
  if [[ ! -f "${REPO_ROOT}/build/native-${preset}/kggml-runtime-config.cmake" ||
    ! -f "${KGGML_APPLE_OUT_ROOT}/${slice}/libkggml_runtime.a" ]]; then
    echo "==> :kggml-runtime Apple slices missing; building them first"
    "${REPO_ROOT}/kggml-runtime/native/scripts/build-apple-static.sh"
    break
  fi
done

for preset in "${KGGML_APPLE_PRESET_LIST[@]}"; do
  lib="$(kggml_apple_build "${NATIVE_DIR}" "${REPO_ROOT}/build/native-diffusion-${preset}" "${preset}" kggml_diffusion \
    ${extra_args[@]+"${extra_args[@]}"})"
  runtime_lib="${KGGML_APPLE_OUT_ROOT}/$(kggml_apple_slice "${preset}")/libkggml_runtime.a"
  # Audit: the C ABI and the upstream API are defined, ggml is referenced but not embedded, no test hooks, no symbols
  # of another engine.
  kggml_apple_require_symbols "${lib}" _kggml_diffusion_generate _kggml_diffusion_context_create _kggml_diffusion_request_abort _generate_image _new_sd_ctx
  kggml_apple_audit_engine "${lib}" "${runtime_lib}" \
    '^_(whisper|llama|mtmd)_|^_kggml_diffusion_vocab_(t5|umt5|qwen|mistral)$'
  # The same build produced the tokenizer add-ons' archives (#450): data only, so each defines just its accessor and
  # references neither ggml nor any Kggml library. Captured first: grep -q on a pipe can end nm early (pipefail).
  for vocab in t5 umt5 qwen mistral; do
    vocab_lib="$(dirname "${lib}")/libkggml_diffusion_vocab_${vocab}.a"
    built_vocab="${REPO_ROOT}/build/native-diffusion-${preset}/apple-static/libkggml_diffusion_vocab_${vocab}.a"
    [[ -f "${built_vocab}" ]] || {
      echo "${built_vocab} was not produced (kggml_apple_static_prelink)" >&2
      exit 1
    }
    cp "${built_vocab}" "${vocab_lib}"
    echo "    ${vocab_lib} ($(du -h "${vocab_lib}" | cut -f1))"
    vocab_defined="$(nm -gU "${vocab_lib}" 2>/dev/null | awk 'NF >= 3 {print $3}' | sort -u)"
    [[ "${vocab_defined}" == "_kggml_diffusion_vocab_${vocab}" ]] || {
      echo "libkggml_diffusion_vocab_${vocab}.a must define only _kggml_diffusion_vocab_${vocab}, got: $(echo "${vocab_defined}" | xargs)" >&2
      exit 1
    }
    vocab_undefined="$(nm -u "${vocab_lib}" 2>/dev/null)"
    if grep -Eq '^_(ggml|gguf|kggml)_' <<<"${vocab_undefined}"; then
      echo "libkggml_diffusion_vocab_${vocab}.a references ggml or a Kggml library (it is data only)" >&2
      exit 1
    fi
  done
  # The engine archive holds the CLIP merges only; each add-on archive its own vocabulary.
  slice_dir="$(dirname "${lib}")"
  kggml_python "${REPO_ROOT}/scripts/ci/check_vocab_placement.py" "${REPO_ROOT}/${SUBMODULE}/src" "${lib}" \
    "t5=${slice_dir}/libkggml_diffusion_vocab_t5.a" "umt5=${slice_dir}/libkggml_diffusion_vocab_umt5.a" \
    "qwen=${slice_dir}/libkggml_diffusion_vocab_qwen.a" "mistral=${slice_dir}/libkggml_diffusion_vocab_mistral.a"
done
echo "==> ${KGGML_APPLE_OUT_ROOT}"
