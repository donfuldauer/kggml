#!/usr/bin/env bash
# Builds the :kggml-upscaler native layer for the current desktop host and runs its CTest suite.
#
# Links against the :kggml-runtime host build in <repo>/build/native (built first, without running its
# tests, if it is missing). Output: <repo>/build/native-upscaler, so
# `ctest --test-dir build/native-upscaler --output-on-failure` works from the repository root.
#
# Usage: kggml-upscaler/native/scripts/build-host.sh [--clean] [--no-tests] [--skip-ctest] [--sanitize=asan|tsan]
#                                                [--build-dir <dir>] [--runtime-dir <dir>] [--install <prefix>]
#                                                [--target <platform>]
#   --no-tests    configure with KGGML_UPSCALER_BUILD_TESTS=OFF (no GoogleTest download, no test hooks)
#   --build-dir   build tree to use instead of <repo>/build/native-upscaler (e.g. a release tree for packaging)
#   --runtime-dir the :kggml-runtime CMake build tree to link against instead of <repo>/build/native (it must exist;
#                 e.g. the release runtime tree, for the libraries the JVM jars ship, issue #389)
#   --install     install kggml_upscaler and kggml_upscaler_jni into <prefix> after the build (the release packaging installs
#                 them into the runtime's prefix, :kggml-upscaler:stageJvmNativeResources)
#   --target      cross-compile for another JVM platform instead of the host: linux-aarch64 on an x86_64 Linux host
#                 (linux-arm64-cross preset; links <repo>/build/native-linux-aarch64 unless --runtime-dir is given;
#                 CTest runs under qemu-aarch64, or is skipped when qemu-user is not installed)
#   --skip-ctest  build the tests but do not run them
#   --sanitize    ASan + UBSan (asan) or TSan (tsan) build with the <host>-asan / <host>-tsan preset into
#                 <repo>/build/native-upscaler-asan / -tsan, linked against the matching sanitized runtime in
#                 <repo>/build/native-asan / -tsan (built first if missing). Linux x86_64 and macOS arm64 hosts
#                 only (issue #138); CTest runs with the options of scripts/ci/sanitizers/env.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build/native-upscaler"
RUNTIME_DIR="${REPO_ROOT}/build/native"
SUBMODULE="kggml-diffusion/native/third_party/stable-diffusion.cpp" # shared with :kggml-diffusion (#292)

clean=0
build_tests=1
run_tests=1
sanitize=""
install_prefix=""
target=""
build_dir_given=0
runtime_dir_given=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) clean=1 ;;
    --build-dir)
      BUILD_DIR="${2:?--build-dir needs a directory}"
      build_dir_given=1
      shift
      ;;
    --runtime-dir)
      RUNTIME_DIR="${2:?--runtime-dir needs a directory}"
      runtime_dir_given=1
      shift
      ;;
    --install)
      install_prefix="${2:?--install needs a prefix}"
      shift
      ;;
    --target)
      target="${2:?--target needs a platform}"
      shift
      ;;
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
      sed -n '2,26p' "$0"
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
case "${target}" in
  "") ;;
  linux-aarch64)
    if [[ "${preset}" != linux-x64 ]]; then
      echo "--target linux-aarch64 needs a Linux host" >&2
      exit 2
    fi
    if [[ "$(uname -m)" == x86_64 ]]; then
      preset="linux-arm64-cross"
      [[ ${build_dir_given} -eq 1 ]] || BUILD_DIR="${REPO_ROOT}/build/native-upscaler-linux-aarch64"
      [[ ${runtime_dir_given} -eq 1 ]] || RUNTIME_DIR="${REPO_ROOT}/build/native-linux-aarch64"
      runtime_args+=(--target linux-aarch64)
      if [[ ${run_tests} -eq 1 ]] && ! command -v qemu-aarch64 >/dev/null && ! command -v qemu-aarch64-static >/dev/null; then
        echo "qemu-aarch64 not found: building linux-aarch64 without running CTest (install qemu-user to run it)" >&2
        run_tests=0
      fi
    fi
    ;;
  *)
    echo "unsupported --target: ${target} (supported: linux-aarch64)" >&2
    exit 2
    ;;
esac
if [[ -n "${sanitize}" ]]; then
  if [[ -n "${target}" ]]; then
    echo "--sanitize and --target cannot be combined" >&2
    exit 2
  fi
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
  [[ ${build_dir_given} -eq 1 ]] || BUILD_DIR="${REPO_ROOT}/build/native-upscaler-${sanitize}"
  [[ ${runtime_dir_given} -eq 1 ]] || RUNTIME_DIR="${REPO_ROOT}/build/native-${sanitize}"
  runtime_args+=("--sanitize=${sanitize}")
  # shellcheck source=../../../scripts/ci/sanitizers/env.sh
  source "${REPO_ROOT}/scripts/ci/sanitizers/env.sh"
  kggml_sanitizer_env "${sanitize}"
fi

# Only this submodule, never recursively: stable-diffusion.cpp's own ggml / libwebp / libwebm submodules are unused.
if [[ ! -f "${REPO_ROOT}/${SUBMODULE}/src/upscaler.cpp" ]]; then
  echo "stable-diffusion.cpp submodule missing; running: git submodule update --init ${SUBMODULE}" >&2
  git -C "${REPO_ROOT}" submodule update --init "${SUBMODULE}"
fi

# CMake resolves a relative <Pkg>_DIR against the build tree, not the working directory.
[[ "${RUNTIME_DIR}" == /* || "${RUNTIME_DIR}" == [A-Za-z]:* ]] || RUNTIME_DIR="${PWD}/${RUNTIME_DIR}"
if [[ ! -f "${RUNTIME_DIR}/kggml-runtime-config.cmake" && ${runtime_dir_given} -eq 1 ]]; then
  echo "--runtime-dir ${RUNTIME_DIR} holds no :kggml-runtime build (no kggml-runtime-config.cmake)" >&2
  exit 1
elif [[ ! -f "${RUNTIME_DIR}/kggml-runtime-config.cmake" ]]; then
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

# An ordinary build clears KGGML_SANITIZE explicitly: a cached value from an earlier --sanitize run in the same
# --build-dir would otherwise survive (CMake keeps a cached variable the preset does not set).
sanitize_args=()
[[ -n "${sanitize}" ]] || sanitize_args+=("-DKGGML_SANITIZE=")
echo "==> Configuring preset ${preset} -> ${BUILD_DIR}"
# KGGML_WERROR=1 (CI, scripts/ci-local.sh) also configures with CMake's developer warnings as errors and reports
# uninitialized variables (#204; arguments per CMake version: scripts/ci/cmake-dev-checks.sh).
# shellcheck source=../../../scripts/ci/cmake-dev-checks.sh
source "${REPO_ROOT}/scripts/ci/cmake-dev-checks.sh"
kggml_cmake_dev_checks
kggml_cmake_launchers
cmake -S "${NATIVE_DIR}" --preset "${preset}" -B "${BUILD_DIR}" ${cmake_dev_checks[@]+"${cmake_dev_checks[@]}"} "${cmake_launchers[@]}" -DKGGML_UPSCALER_BUILD_TESTS="${tests_flag}" \
  "-Dkggml-runtime_DIR=${RUNTIME_DIR}" ${sanitize_args[@]+"${sanitize_args[@]}"}

echo "==> Building (-j${jobs})"
cmake --build "${BUILD_DIR}" --config "${config}" -j "${jobs}"

if [[ ${run_tests} -eq 1 ]]; then
  echo "==> Running CTest"
  ctest --test-dir "${BUILD_DIR}" --build-config "${config}" --output-on-failure -j "${jobs}"
fi

if [[ -n "${install_prefix}" ]]; then
  echo "==> Installing to ${install_prefix}"
  cmake --install "${BUILD_DIR}" --config "${config}" --prefix "${install_prefix}"
fi
