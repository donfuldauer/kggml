#!/usr/bin/env bash
# Builds the prebuilt native libraries that ci.yml restores from the Actions cache (keyed on classify_changes.py's
# native_cache_key) when a pull request leaves native code alone: run by native-cache.yml on main after every change
# to the native sources, so pull requests find them instead of rebuilding them (docs/CI_WORKFLOWS.md, "Native caches").
#
#   host   the host shared libraries of the runtime and the engines (build/native*/lib), as ci.yml's host build
#          steps produce them without CTest (Linux and macOS)
#   apple  the Apple static libraries (build/native-apple) of the slices in KGGML_APPLE_PRESETS, the pull request
#          slices `ios-simulator-arm64 macos-static` by default (macOS)
#
# Usage: scripts/ci/build-native-cache.sh host|apple ...
# KGGML_DRY_RUN=1 prints the commands instead of running them.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

run() {
  if [[ "${KGGML_DRY_RUN:-0}" == "1" ]]; then
    echo "$*"
  else
    "$@"
  fi
}

[[ $# -gt 0 ]] || {
  echo "usage: $0 host|apple ..." >&2
  exit 2
}
for what in "$@"; do
  case "${what}" in
    host)
      for module in runtime whisper llama diffusion upscaler transcribe; do
        run "./kggml-${module}/native/scripts/build-host.sh" --clean --skip-ctest
      done
      ;;
    apple)
      # The slices a pull request tests (ci.yml macOS job, KGGML_APPLE_PRESETS without ci_apple_device).
      export KGGML_APPLE_PRESETS="${KGGML_APPLE_PRESETS:-ios-simulator-arm64 macos-static}"
      run ./scripts/ios/build-apple-static.sh all --rebuild
      ;;
    -h | --help)
      sed -n '2,13p' "$0"
      exit 0
      ;;
    *)
      echo "unknown target: ${what} (host, apple)" >&2
      exit 2
      ;;
  esac
done
