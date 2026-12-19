#!/usr/bin/env bash
# Builds the Apple static libraries the Apple klibs carry (issue #285) into build/native-apple (macOS only): one
# prelinked archive per module and slice (ios-arm64, ios-arm64-simulator, macos-arm64).
#   all (default)   runtime, whisper, llama, diffusion, upscaler, transcribe (samples/kggml-showcase, every SDK module's Apple
#                   tests)
#   whisper         runtime, whisper                     (samples/whisper-only-minimal)
#   bench           runtime, whisper, llama              (kggml-benchmark)
# Gradle's Apple cinterops embed them in the klibs (-staticLibrary), so build them before compiling, testing or
# publishing an Apple target from this checkout. Each one is skipped when it is already built; pass --rebuild to
# build them again. KGGML_APPLE_PRESETS (kggml-runtime/native/scripts/apple-static-lib.sh) limits the slices, e.g.
# KGGML_APPLE_PRESETS="ios-simulator-arm64 macos-static" for the simulator and macOS tests only.
#
# Usage: scripts/ios/build-apple-static.sh [all|whisper|bench] [--rebuild]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
set_name="all"
rebuild=false
for arg in "$@"; do
  case "${arg}" in
    all | whisper | bench) set_name="${arg}" ;;
    --rebuild) rebuild=true ;;
    *)
      echo "usage: $0 [all|whisper|bench] [--rebuild]" >&2
      exit 2
      ;;
  esac
done

modules=(runtime whisper)
case "${set_name}" in
  all) modules+=(llama diffusion upscaler transcribe) ;;
  bench) modules+=(llama) ;;
esac
for module in "${modules[@]}"; do
  slices=()
  for preset in ${KGGML_APPLE_PRESETS:-ios-device ios-simulator-arm64 macos-static}; do
    case "${preset}" in
      ios-device) slices+=(ios-arm64) ;;
      ios-simulator-arm64) slices+=(ios-arm64-simulator) ;;
      macos-static) slices+=(macos-arm64) ;;
      *)
        echo "unknown Apple preset in KGGML_APPLE_PRESETS: ${preset}" >&2
        exit 2
        ;;
    esac
  done
  built=true
  for slice in "${slices[@]}"; do
    [[ -f "build/native-apple/${slice}/libkggml_${module}.a" ]] || built=false
  done
  if [[ "${rebuild}" == false && "${built}" == true ]]; then
    echo "libkggml_${module}.a: already built (--rebuild to build it again)"
    continue
  fi
  "./kggml-${module}/native/scripts/build-apple-static.sh"
done
