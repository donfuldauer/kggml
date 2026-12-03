#!/usr/bin/env bash
# Builds the :kggml-runtime native layer for the current desktop host and runs its CTest suite.
#
# Output: <repo>/build/native (so `ctest --test-dir build/native --output-on-failure` works from the root).
#
# Usage: kggml-runtime/native/scripts/build-host.sh [--clean] [--no-tests] [--skip-ctest] [--vulkan]
#                                                  [--cpu-static-variants]
#                                                  [--install <prefix>] [--build-dir <dir>] [--target <platform>]
#                                                  [--sanitize=asan|tsan]
#   --cpu-static-variants  KGGML_CPU_STATIC_VARIANTS=ON: link the iOS-style CPU variants (macOS arm64, Linux x86_64)
#                 and test switching to the best one (scripts/ci/test-cpu-static-variants.sh; issue #161)
#   --no-tests    configure with KGGML_RUNTIME_BUILD_TESTS=OFF (no GoogleTest download, no test hooks)
#   --skip-ctest  build the tests but do not run them
#   --build-dir   build tree to use instead of <repo>/build/native (e.g. a release tree for packaging)
#   --target      cross-compile for another JVM platform instead of the host (issue #91):
#                 linux-aarch64 on an x86_64 Linux host (needs g++-aarch64-linux-gnu; CTest runs under qemu-aarch64,
#                 or is skipped when qemu-user is not installed). Windows arm64 is built from cmd with the
#                 windows-arm64 preset instead (see the preset), because it needs an MSVC developer environment.
#   --sanitize    ASan + UBSan (asan) or TSan (tsan) build with the <host>-asan / <host>-tsan preset into
#                 <repo>/build/native-asan / native-tsan (issue #138; Linux x86_64 and macOS arm64 hosts only).
#                 CTest runs with the options of scripts/ci/sanitizers/env.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build/native"

clean=0
build_tests=1
run_tests=1
extra_args=()
install_prefix=""
target=""
build_dir_given=0
sanitize=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) clean=1 ;;
    --no-tests)
      build_tests=0
      run_tests=0
      ;;
    --skip-ctest) run_tests=0 ;;
    --vulkan) extra_args+=("-DKGGML_ENABLE_VULKAN=ON") ;;
    --cpu-static-variants) extra_args+=("-DKGGML_CPU_STATIC_VARIANTS=ON") ;;
    --install)
      install_prefix="${2:?--install needs a prefix}"
      shift
      ;;
    --build-dir)
      BUILD_DIR="${2:?--build-dir needs a directory}"
      build_dir_given=1
      shift
      ;;
    --target)
      target="${2:?--target needs a platform}"
      shift
      ;;
    --sanitize=*) sanitize="${1#--sanitize=}" ;;
    --sanitize)
      sanitize="${2:?--sanitize needs asan or tsan}"
      shift
      ;;
    -h | --help)
      sed -n '2,21p' "$0"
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
  Linux)
    case "$(uname -m)" in
      aarch64 | arm64)
        preset="linux-arm64"
        host_platform="linux-aarch64"
        ;;
      *)
        preset="linux-x64"
        host_platform="linux-x86_64"
        ;;
    esac
    ;;
  Darwin)
    preset="macos-arm64"
    host_platform="macos-aarch64"
    ;;
  MINGW* | MSYS* | CYGWIN*)
    preset="windows-x64"
    host_platform="windows-x86_64"
    ;;
  *)
    echo "unsupported host: $(uname -s)" >&2
    exit 1
    ;;
esac

case "${target}" in
  "" | "${host_platform}") ;;
  linux-aarch64)
    if [[ "${preset}" == linux-x64 ]]; then
      preset="linux-arm64-cross"
      # Keep the host tree (build/native) intact: Gradle's JVM tests load the x86_64 runtime from it.
      [[ ${build_dir_given} -eq 1 ]] || BUILD_DIR="${REPO_ROOT}/build/native-linux-aarch64"
      if [[ ${run_tests} -eq 1 ]] && ! command -v qemu-aarch64 >/dev/null && ! command -v qemu-aarch64-static >/dev/null; then
        echo "qemu-aarch64 not found: building linux-aarch64 without running CTest (install qemu-user to run it)" >&2
        run_tests=0
      fi
    elif [[ "${preset}" != linux-arm64 ]]; then
      echo "--target linux-aarch64 needs a Linux host" >&2
      exit 2
    fi
    ;;
  *)
    echo "unsupported --target: ${target} (supported: ${host_platform}, linux-aarch64)" >&2
    exit 2
    ;;
esac

if [[ -n "${sanitize}" ]]; then
  case "${sanitize}" in
    asan | tsan) ;;
    *)
      echo "unsupported --sanitize: ${sanitize} (supported: asan, tsan)" >&2
      exit 2
      ;;
  esac
  case "${preset}" in
    linux-x64 | macos-arm64) ;;
    *)
      echo "--sanitize needs a Linux x86_64 or macOS arm64 host build (preset ${preset})" >&2
      exit 2
      ;;
  esac
  preset="${preset}-${sanitize}"
  [[ ${build_dir_given} -eq 1 ]] || BUILD_DIR="${REPO_ROOT}/build/native-${sanitize}"
  # shellcheck source=../../../scripts/ci/sanitizers/env.sh
  source "${REPO_ROOT}/scripts/ci/sanitizers/env.sh"
  kggml_sanitizer_env "${sanitize}"
fi

if [[ ! -f "${NATIVE_DIR}/third_party/ggml/CMakeLists.txt" ]]; then
  echo "ggml submodule missing; running: git submodule update --init --recursive" >&2
  git -C "${REPO_ROOT}" submodule update --init --recursive
fi

if [[ ${clean} -eq 1 ]]; then
  rm -rf "${BUILD_DIR}"
fi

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
# --build-dir would otherwise keep instrumenting it (the cache wins over the absent preset value).
[[ -n "${sanitize}" ]] || extra_args+=("-DKGGML_SANITIZE=")

echo "==> Configuring preset ${preset} -> ${BUILD_DIR}"
# KGGML_WERROR=1 (CI, scripts/ci-local.sh) also configures with CMake's developer checks as errors: an uninitialized
# variable or a deprecated / dev-warning construct in the CMake code fails the configure (#204).
cmake_dev_checks=()
case "${KGGML_WERROR:-0}" in 1 | ON | on | true | TRUE | yes) cmake_dev_checks=(--warn-uninitialized -Werror=dev -Wno-error=non-target-directive) ;; esac
# CMake 4.5 added the dev warning non-target-directive for add_compile_options() & co., which ggml, GoogleTest and
# kggml-common.cmake all use on purpose: it stays a warning (older CMake ignores the unknown category).
cmake -S "${NATIVE_DIR}" --preset "${preset}" -B "${BUILD_DIR}" ${cmake_dev_checks[@]+"${cmake_dev_checks[@]}"} -DKGGML_RUNTIME_BUILD_TESTS="${tests_flag}" ${extra_args[@]+"${extra_args[@]}"}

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
