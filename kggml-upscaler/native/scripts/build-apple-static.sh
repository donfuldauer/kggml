#!/usr/bin/env bash
# Builds :kggml-upscaler's Apple static library (issue #285) for iOS device (arm64), iOS simulator (arm64) and macOS
# (arm64; the Kotlin/Native macosArm64 target, #93).
#
# Each slice is ONE prelinked static archive, libkggml_upscaler.a: stable-diffusion.cpp's ESRGAN upscaler + the Kggml C ABI, with ggml left
# unresolved. The Kotlin/Native final link resolves ggml against :kggml-runtime's libkggml_runtime.a, the single ggml
# of the app. The runtime slices are built first with kggml-runtime/native/scripts/build-apple-static.sh when missing.
#
# Requirements: macOS host with Xcode (xcodebuild, xcrun) and CMake >= 3.24.
# Output: <repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/libkggml_upscaler.a
#
# Usage: kggml-upscaler/native/scripts/build-apple-static.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
SUBMODULE="kggml-diffusion/native/third_party/stable-diffusion.cpp" # shared with :kggml-diffusion (#292)
# shellcheck source=kggml-runtime/native/scripts/apple-static-lib.sh
source "${REPO_ROOT}/kggml-runtime/native/scripts/apple-static-lib.sh"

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

if [[ ! -f "${REPO_ROOT}/${SUBMODULE}/src/upscaler.cpp" ]]; then
  echo "${SUBMODULE} missing; running: git submodule update --init ${SUBMODULE}" >&2
  git -C "${REPO_ROOT}" submodule update --init "${SUBMODULE}"
fi

for preset in "${KGGML_APPLE_PRESET_LIST[@]}"; do
  slice="$(kggml_apple_slice "${preset}")"
  if [[ ! -f "${REPO_ROOT}/build/native-${preset}/kggml-runtime-config.cmake"
    || ! -f "${KGGML_APPLE_OUT_ROOT}/${slice}/libkggml_runtime.a" ]]; then
    echo "==> :kggml-runtime Apple slices missing; building them first"
    "${REPO_ROOT}/kggml-runtime/native/scripts/build-apple-static.sh"
    break
  fi
done

for preset in "${KGGML_APPLE_PRESET_LIST[@]}"; do
  lib="$(kggml_apple_build "${NATIVE_DIR}" "${REPO_ROOT}/build/native-upscaler-${preset}" "${preset}" kggml_upscaler \
    ${extra_args[@]+"${extra_args[@]}"})"
  runtime_lib="${KGGML_APPLE_OUT_ROOT}/$(kggml_apple_slice "${preset}")/libkggml_runtime.a"
  # Audit: the C ABI is defined, ggml is referenced but not embedded, no test hooks, no symbols of another engine and
  # no global stable-diffusion.cpp symbol: only _kggml_upscaler_* is exported (-exported_symbol), so an app that also
  # links :kggml-diffusion's archive (the same upstream sources) has no duplicate symbol (#292).
  kggml_apple_require_symbols "${lib}" _kggml_upscaler_create _kggml_upscaler_upscale _kggml_upscaler_request_abort
  kggml_apple_audit_engine "${lib}" "${runtime_lib}" '^_(whisper|llama|mtmd|sd|new_sd|free_sd|new_upscaler|free_upscaler|upscale|get_upscale_factor|generate_image|convert)(_|$)|^__Z'
  # No global symbol in common with :kggml-diffusion's archive of the same slice (built from the same upstream
  # sources), so an app linking both klibs links (checked whenever that archive is built too).
  diffusion_lib="${KGGML_APPLE_OUT_ROOT}/$(kggml_apple_slice "${preset}")/libkggml_diffusion.a"
  if [[ -f "${diffusion_lib}" ]]; then
    shared="$(comm -12 <(nm -gU "${lib}" 2>/dev/null | awk 'NF >= 3 {print $3}' | sort -u) \
      <(nm -gU "${diffusion_lib}" 2>/dev/null | awk 'NF >= 3 {print $3}' | sort -u))"
    if [[ -n "${shared}" ]]; then
      echo "${shared}" | head -n 20 >&2
      echo "libkggml_upscaler.a and libkggml_diffusion.a define the same global symbols (duplicate symbols in an app)" >&2
      exit 1
    fi
  fi
done
echo "==> ${KGGML_APPLE_OUT_ROOT}"
