#!/usr/bin/env bash
# Builds :kggml-transcribe's Apple static library (issue #285) for iOS device (arm64), iOS simulator (arm64) and macOS
# (arm64; the Kotlin/Native macosArm64 target, #93).
#
# Each slice is ONE prelinked static archive, libkggml_transcribe.a: transcribe.cpp (moonshine_streaming) + the Kggml C
# ABI, with ggml left unresolved. The Kotlin/Native final link resolves ggml against :kggml-runtime's
# libkggml_runtime.a, the single ggml of the app. The runtime slices are built first with
# kggml-runtime/native/scripts/build-apple-static.sh when missing. The same build produces the FastConformer add-on's
# archive (#403), libkggml_transcribe_fastconformer.a: transcribe.cpp's parakeet family, its own private copy of
# transcribe.cpp's helpers and its C ABI, with ggml and the core it shares with the engine (transcribe::log_msg and two
# C functions) left unresolved (the final link resolves them against libkggml_transcribe.a and libkggml_runtime.a).
#
# Requirements: macOS host with Xcode (xcodebuild, xcrun) and CMake >= 3.24.
# Output: <repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/libkggml_transcribe{,_fastconformer}.a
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
    sed -n '2,17p' "$0"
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
  # Audit: the C ABI is defined, ggml is referenced but not embedded, no test hooks, no symbols of another engine and,
  # besides the C ABI, only the core the add-ons share is global (-exported_symbol): transcribe::log_msg,
  # transcribe_ext_check and transcribe_status_string.
  kggml_apple_require_symbols "${lib}" _kggml_transcribe_init_from_file _kggml_transcribe_run \
    _kggml_transcribe_stream_feed _kggml_transcribe_request_abort _transcribe_status_string _transcribe_ext_check
  kggml_apple_audit_engine "${lib}" "${runtime_lib}" '^_(whisper|llama|mtmd|sd)_|^_kggml_transcribe_fastconformer_'
  shared_re='^_(kggml_transcribe_|transcribe_ext_check$|transcribe_status_string$|_ZN10transcribe7log_msgE)'
  globals="$(nm -gU "${lib}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  grep -q '^__ZN10transcribe7log_msgE' <<<"${globals}" || {
    echo "libkggml_transcribe.a does not export transcribe::log_msg (the add-ons' log sink)" >&2
    exit 1
  }
  if grep -Ev "${shared_re}" <<<"${globals}" | grep -q .; then
    grep -Ev "${shared_re}" <<<"${globals}" | head -n 10 >&2
    echo "libkggml_transcribe.a defines global symbols beyond its C ABI and the core the add-ons share" >&2
    exit 1
  fi

  # The FastConformer add-on's archive (kggml_apple_static_prelink of kggml_transcribe_fastconformer, #403): only its
  # C ABI is global; ggml and the shared core stay unresolved.
  fc_lib="$(dirname "${lib}")/libkggml_transcribe_fastconformer.a"
  built_fc="${REPO_ROOT}/build/native-transcribe-${preset}/apple-static/libkggml_transcribe_fastconformer.a"
  [[ -f "${built_fc}" ]] || {
    echo "${built_fc} was not produced (kggml_apple_static_prelink)" >&2
    exit 1
  }
  cp "${built_fc}" "${fc_lib}"
  echo "    ${fc_lib} ($(du -h "${fc_lib}" | cut -f1))"
  kggml_apple_require_symbols "${fc_lib}" _kggml_transcribe_fastconformer_install
  kggml_apple_audit_engine "${fc_lib}" "${runtime_lib}" '^_(whisper|llama|mtmd|sd|transcribe)_'
  fc_globals="$(nm -gU "${fc_lib}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  if grep -Ev '^_kggml_transcribe_fastconformer_' <<<"${fc_globals}" | grep -q .; then
    grep -Ev '^_kggml_transcribe_fastconformer_' <<<"${fc_globals}" | head -n 10 >&2
    echo "libkggml_transcribe_fastconformer.a defines global symbols beyond its C ABI" >&2
    exit 1
  fi
  fc_undefined="$(nm -u "${fc_lib}" 2>/dev/null)"
  for sym in _kggml_transcribe_addon_register_family _transcribe_status_string '__ZN10transcribe7log_msgE.*'; do
    grep -q "^${sym}\$" <<<"${fc_undefined}" || {
      echo "libkggml_transcribe_fastconformer.a does not reference ${sym} (expected unresolved shared core)" >&2
      exit 1
    }
  done
done
echo "==> ${KGGML_APPLE_OUT_ROOT}"
