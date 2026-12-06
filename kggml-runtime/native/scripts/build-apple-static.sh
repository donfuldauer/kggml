#!/usr/bin/env bash
# Builds :kggml-runtime's Apple static library (issue #285) for iOS device (arm64), iOS simulator (arm64) and macOS
# (arm64; the Kotlin/Native macosArm64 target, #93).
#
# Each slice is ONE prelinked static archive, libkggml_runtime.a (KGGML_RUNTIME_MONOLITHIC on Apple): ggml-base +
# ggml-cpu (ARMv8.0 baseline + the A11/A13/A15 static variants on iOS) + ggml-blas (Accelerate) + ggml-metal (embedded
# Metal library) + kggml_runtime. The Apple klibs of :kggml-runtime carry it (cinterop -staticLibrary); the engines'
# archives resolve ggml against it in the Kotlin/Native final link, so every app has exactly one ggml.
#
# Requirements: macOS host with Xcode (xcodebuild, xcrun) and CMake >= 3.24.
# Output: <repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/libkggml_runtime.a
#
# Usage: kggml-runtime/native/scripts/build-apple-static.sh [--coreml]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
# shellcheck source=kggml-runtime/native/scripts/apple-static-lib.sh
source "${SCRIPT_DIR}/apple-static-lib.sh"

extra_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --coreml) extra_args+=("-DKGGML_ENABLE_COREML=ON") ;;
    -h | --help)
      sed -n '2,13p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done
kggml_apple_require_xcode

for preset in ios-device ios-simulator-arm64 macos-static; do
  lib="$(kggml_apple_build "${NATIVE_DIR}" "${REPO_ROOT}/build/native-${preset}" "${preset}" kggml_runtime \
    ${extra_args[@]+"${extra_args[@]}"})"
  # Sanity: the kggml C ABI and ggml's API (incl. the Metal backend) are defined globally in the one archive.
  kggml_apple_require_symbols "${lib}" _kggml_runtime_init _ggml_init _ggml_backend_metal_reg _ggml_backend_cpu_reg
done
echo "==> ${KGGML_APPLE_OUT_ROOT}"
