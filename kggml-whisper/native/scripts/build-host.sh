#!/usr/bin/env bash
# Builds the :kggml-whisper native layer for the current desktop host and runs its CTest suite.
#
# Links against the :kggml-runtime host build in <repo>/build/native (built first, without running its
# tests, if it is missing). Output: <repo>/build/native-whisper, so
# `ctest --test-dir build/native-whisper --output-on-failure` works from the repository root.
#
# Usage: kggml-whisper/native/scripts/build-host.sh [--clean] [--no-tests] [--skip-ctest] [--sanitize=asan|tsan]
#   --no-tests    configure with KGGML_WHISPER_BUILD_TESTS=OFF (no GoogleTest download, no test hooks)
#   --skip-ctest  build the tests but do not run them
#   --sanitize    ASan + UBSan (asan) or TSan (tsan) build with the <host>-asan / <host>-tsan preset into
#                 <repo>/build/native-whisper-asan / -tsan, linked against the matching sanitized runtime in
#                 <repo>/build/native-asan / -tsan (built first if missing). Linux x86_64 and macOS arm64 hosts
#                 only (issue #138); CTest runs with the options of scripts/ci/sanitizers/env.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build/native-whisper"
RUNTIME_DIR="${REPO_ROOT}/build/native"

clean=0
build_tests=1
run_tests=1
sanitize=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) clean=1 ;;
    --no-tests)
      build_tests=0
      run_tests=0
      ;;
    --skip-ctest) run_tests=0 ;;
    --sanitize=*) sanitize="${1#--sanitize=}" ;;
    --sanitize)
      sanitize="${2:?--sanitize needs asan or tsan}"
      shift
      ;;
    -h | --help)
      sed -n '2,15p' "$0"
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
  Linux) preset="linux-x64" ;;
  Darwin) preset="macos-arm64" ;;
  MINGW* | MSYS* | CYGWIN*) preset="windows-x64" ;;
  *)
    echo "unsupported host: $(uname -s)" >&2
    exit 1
    ;;
esac

runtime_args=(--skip-ctest)
if [[ -n "${sanitize}" ]]; then
  case "${sanitize}" in
    asan | tsan) ;;
    *)
      echo "unsupported --sanitize: ${sanitize} (supported: asan, tsan)" >&2
      exit 2
      ;;
  esac
  if [[ "${preset}" == linux-x64 && "$(uname -m)" != x86_64 ]] || [[ "${preset}" == windows-x64 ]]; then
    echo "--sanitize needs a Linux x86_64 or macOS arm64 host" >&2
    exit 2
  fi
  preset="${preset}-${sanitize}"
  BUILD_DIR="${REPO_ROOT}/build/native-whisper-${sanitize}"
  RUNTIME_DIR="${REPO_ROOT}/build/native-${sanitize}"
  runtime_args+=("--sanitize=${sanitize}")
  # shellcheck source=../../../scripts/ci/sanitizers/env.sh
  source "${REPO_ROOT}/scripts/ci/sanitizers/env.sh"
  kggml_sanitizer_env "${sanitize}"
fi

if [[ ! -f "${NATIVE_DIR}/third_party/whisper.cpp/src/whisper.cpp" ]]; then
  echo "whisper.cpp submodule missing; running: git submodule update --init --recursive" >&2
  git -C "${REPO_ROOT}" submodule update --init --recursive
fi

if [[ ! -f "${RUNTIME_DIR}/kggml-runtime-config.cmake" ]]; then
  echo "==> :kggml-runtime host build not found in ${RUNTIME_DIR}; building it first"
  "${REPO_ROOT}/kggml-runtime/native/scripts/build-host.sh" "${runtime_args[@]}"
fi

[[ ${clean} -eq 1 ]] && rm -rf "${BUILD_DIR}"

if command -v nproc >/dev/null 2>&1; then
  jobs="$(nproc)"
else
  jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi
config="Release"
[[ -z "${sanitize}" ]] || config="RelWithDebInfo"
tests_flag="ON"
[[ ${build_tests} -eq 1 ]] || tests_flag="OFF"

echo "==> Configuring preset ${preset} -> ${BUILD_DIR}"
# KGGML_WERROR=1 (CI, scripts/ci-local.sh) also configures with CMake's developer warnings as errors and reports
# uninitialized variables (#204; arguments per CMake version: scripts/ci/cmake-dev-checks.sh).
# shellcheck source=../../../scripts/ci/cmake-dev-checks.sh
source "${REPO_ROOT}/scripts/ci/cmake-dev-checks.sh"
kggml_cmake_dev_checks
kggml_cmake_launchers
cmake -S "${NATIVE_DIR}" --preset "${preset}" -B "${BUILD_DIR}" ${cmake_dev_checks[@]+"${cmake_dev_checks[@]}"} "${cmake_launchers[@]}" -DKGGML_WHISPER_BUILD_TESTS="${tests_flag}"

echo "==> Building (-j${jobs})"
cmake --build "${BUILD_DIR}" --config "${config}" -j "${jobs}"

if [[ ${run_tests} -eq 1 ]]; then
  echo "==> Running CTest"
  ctest --test-dir "${BUILD_DIR}" --build-config "${config}" --output-on-failure -j "${jobs}"
fi
