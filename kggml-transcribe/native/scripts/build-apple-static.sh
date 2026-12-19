#!/usr/bin/env bash
# Builds :kggml-transcribe's Apple static library (issue #285) for iOS device (arm64), iOS simulator (arm64) and macOS
# (arm64; the Kotlin/Native macosArm64 target, #93).
#
# Each slice is ONE prelinked static archive, libkggml_transcribe.a: transcribe.cpp (moonshine_streaming) + the Kggml C
# ABI, with ggml left unresolved. The Kotlin/Native final link resolves ggml against :kggml-runtime's
# libkggml_runtime.a, the single ggml of the app. The runtime slices are built first with
# kggml-runtime/native/scripts/build-apple-static.sh when missing.
#
# Requirements: macOS host with Xcode (xcodebuild, xcrun) and CMake >= 3.24.
# Output: <repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/libkggml_transcribe.a
#
# Usage: kggml-transcribe/native/scripts/build-apple-static.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
SUBMODULE="kggml-transcribe/native/third_party/transcribe.cpp"
# shellcheck source=kggml-runtime/native/scripts/apple-static-lib.sh
source "${REPO_ROOT}/kggml-runtime/native/scripts/apple-static-lib.sh"

case "${1:-}" in
  "") ;;
  -h | --help)
    sed -n '2,13p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac
kggml_apple_require_xcode

if [[ ! -f "${REPO_ROOT}/${SUBMODULE}/src/transcribe.cpp" ]]; then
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
  lib="$(kggml_apple_build "${NATIVE_DIR}" "${REPO_ROOT}/build/native-transcribe-${preset}" "${preset}" kggml_transcribe)"
  runtime_lib="${KGGML_APPLE_OUT_ROOT}/$(kggml_apple_slice "${preset}")/libkggml_runtime.a"
  # Audit: the C ABI is defined, ggml is referenced but not embedded, no test hooks, no symbols of another engine and
  # no global transcribe.cpp symbol: only _kggml_transcribe_* is exported (-exported_symbol).
  kggml_apple_require_symbols "${lib}" _kggml_transcribe_init_from_file _kggml_transcribe_run \
    _kggml_transcribe_stream_feed _kggml_transcribe_request_abort
  kggml_apple_audit_engine "${lib}" "${runtime_lib}" '^_(whisper|llama|mtmd|sd|transcribe)(_|$)|^__Z'
done
echo "==> ${KGGML_APPLE_OUT_ROOT}"
