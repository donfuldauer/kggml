#!/usr/bin/env bash
# Builds :kggml-llama's Apple static library (issue #285) and those of its add-ons :kggml-llama-multimodal (#450) and
# :kggml-llama-agent (#407) for iOS device (arm64), iOS simulator (arm64) and macOS (arm64; the Kotlin/Native macosArm64 target, #93).
#
# Each slice of each library is ONE prelinked static archive: libkggml_llama.a (llama.cpp + the Kggml C ABI) and
# libkggml_llama_mtmd.a (libmtmd + its C ABI, with llama.cpp and the engine's add-on interface left unresolved), and
# libkggml_llama_agent.a (llama.cpp's chat layer behind its C ABI, the only global symbols; likewise unresolved). ggml
# is left unresolved in both: the Kotlin/Native final link resolves it against :kggml-runtime's libkggml_runtime.a, the
# single ggml of the app, and the add-on's llama.cpp references against libkggml_llama.a. The runtime slices are built
# first with kggml-runtime/native/scripts/build-apple-static.sh when missing.
#
# Requirements: macOS host with Xcode (xcodebuild, xcrun) and CMake >= 3.24.
# Output: <repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/libkggml_llama{,_mtmd,_agent}.a
#
# Usage: kggml-llama/native/scripts/build-apple-static.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
SUBMODULE="kggml-llama/native/third_party/llama.cpp"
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

if [[ ! -f "${REPO_ROOT}/${SUBMODULE}/src/llama.cpp" ]]; then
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
  lib="$(kggml_apple_build "${NATIVE_DIR}" "${REPO_ROOT}/build/native-llama-${preset}" "${preset}" kggml_llama \
    ${extra_args[@]+"${extra_args[@]}"})"
  runtime_lib="${KGGML_APPLE_OUT_ROOT}/$(kggml_apple_slice "${preset}")/libkggml_runtime.a"
  # The same build produced the add-on's archive (kggml_apple_static_prelink of kggml_llama_mtmd).
  mtmd_lib="$(dirname "${lib}")/libkggml_llama_mtmd.a"
  built_mtmd="${REPO_ROOT}/build/native-llama-${preset}/apple-static/libkggml_llama_mtmd.a"
  [[ -f "${built_mtmd}" ]] || {
    echo "${built_mtmd} was not produced (kggml_apple_static_prelink)" >&2
    exit 1
  }
  cp "${built_mtmd}" "${mtmd_lib}"
  echo "    ${mtmd_lib} ($(du -h "${mtmd_lib}" | cut -f1))"
  # Audit: the C ABI and the upstream API are defined, ggml is referenced but not embedded, no test hooks, no symbols
  # of another engine. The engine holds no libmtmd (#450); the add-on holds no llama.cpp and leaves it unresolved.
  kggml_apple_require_symbols "${lib}" _kggml_llama_decode _kggml_llama_addon_interface _llama_decode
  kggml_apple_audit_engine "${lib}" "${runtime_lib}" '^_(whisper|sd|mtmd|clip|kggml_llama_mtmd)_'
  kggml_apple_require_symbols "${mtmd_lib}" _kggml_llama_mtmd_eval _kggml_llama_mtmd_check_engine _mtmd_tokenize
  kggml_apple_audit_engine "${mtmd_lib}" "${runtime_lib}" '^_(whisper|sd|llama)_'
  # It reaches llama.cpp (batches, contexts) and the engine (its add-on interface) through unresolved references;
  # captured first, as grep -q on a pipe can end nm early and pipefail would turn a match into a failure.
  mtmd_undefined="$(nm -u "${mtmd_lib}" 2>/dev/null)"
  for sym in _llama_get_model _kggml_llama_addon_interface; do
    grep -q "^${sym}\$" <<<"${mtmd_undefined}" || {
      echo "libkggml_llama_mtmd.a does not reference ${sym} (expected unresolved llama.cpp / engine symbols)" >&2
      exit 1
    }
  done
  # The agent add-on's archive (kggml_apple_static_prelink of kggml_llama_agent, #407): only its C ABI is global; its
  # private chat-layer and Jinja copies are local, llama.cpp's vocabulary API stays unresolved.
  agent_lib="$(dirname "${lib}")/libkggml_llama_agent.a"
  built_agent="${REPO_ROOT}/build/native-llama-${preset}/apple-static/libkggml_llama_agent.a"
  [[ -f "${built_agent}" ]] || {
    echo "${built_agent} was not produced (kggml_apple_static_prelink)" >&2
    exit 1
  }
  cp "${built_agent}" "${agent_lib}"
  echo "    ${agent_lib} ($(du -h "${agent_lib}" | cut -f1))"
  kggml_apple_require_symbols "${agent_lib}" _kggml_llama_agent_session_feed _kggml_llama_agent_check_engine
  kggml_apple_audit_engine "${agent_lib}" "${runtime_lib}" '^_(whisper|sd|llama|mtmd|common)_'
  agent_globals="$(nm -gU "${agent_lib}" 2>/dev/null | awk 'NF >= 3 {print $3}')"
  if grep -Ev '^_kggml_llama_agent_' <<<"${agent_globals}" | grep -q .; then
    grep -Ev '^_kggml_llama_agent_' <<<"${agent_globals}" | head -n 10 >&2
    echo "libkggml_llama_agent.a defines global symbols beyond its C ABI" >&2
    exit 1
  fi
  agent_undefined="$(nm -u "${agent_lib}" 2>/dev/null)"
  for sym in _llama_vocab_n_tokens _kggml_llama_addon_interface; do
    grep -q "^${sym}\$" <<<"${agent_undefined}" || {
      echo "libkggml_llama_agent.a does not reference ${sym} (expected unresolved llama.cpp / engine symbols)" >&2
      exit 1
    }
  done
done
echo "==> ${KGGML_APPLE_OUT_ROOT}"
