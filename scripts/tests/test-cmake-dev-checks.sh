#!/usr/bin/env bash
# Tests for scripts/ci/cmake-dev-checks.sh (#204) with stub cmake binaries: the developer-check arguments the host
# build scripts pass under KGGML_WERROR, per CMake version (the 4.5 spellings from 4.5 on, the old ones before and when
# the version cannot be read), and none without KGGML_WERROR; and the compiler launcher kggml_cmake_launchers picks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

passed=0
failed=0

# expect <cmake version or "broken"> <KGGML_WERROR> <expected arguments>
expect() {
  local version="$1" werror="$2" expected="$3" bin="${WORK}/$1" got
  mkdir -p "${bin}"
  if [[ "${version}" == broken ]]; then
    printf '#!/bin/sh\nexit 1\n' >"${bin}/cmake"
  else
    printf '#!/bin/sh\necho "cmake version %s"\necho\necho "CMake suite maintained and supported by Kitware (kitware.com/cmake)."\n' \
      "${version}" >"${bin}/cmake"
  fi
  chmod +x "${bin}/cmake"
  got="$(PATH="${bin}:${PATH}" KGGML_WERROR="${werror}" bash -c '
    set -euo pipefail
    source "$1"
    kggml_cmake_dev_checks
    echo "${cmake_dev_checks[*]:-}"' _ "${REPO_ROOT}/scripts/ci/cmake-dev-checks.sh")"
  if [[ "${got}" == "${expected}" ]]; then
    echo "  ok   cmake ${version}, KGGML_WERROR=${werror}: ${expected:-(none)}"
    passed=$((passed + 1))
  else
    echo "  FAIL cmake ${version}, KGGML_WERROR=${werror}: got '${got}', expected '${expected}'" >&2
    failed=$((failed + 1))
  fi
}

old="--warn-uninitialized -Werror=dev"
new="-Wuninitialized -Werror=author -Wno-error=non-target-directive"
expect 3.28.3 1 "${old}"
expect 4.4.2 1 "${old}"
expect 4.5.0 1 "${new}"
expect 4.5.1 ON "${new}"
expect 4.10.0 true "${new}"
expect 5.0.0 yes "${new}"
expect broken 1 "${old}"
expect 4.5.1 0 ""
expect 3.28.3 "" ""

# expect_launchers <ccache installed: yes|no> <uname -s> <expected arguments> [VAR=value ...]: runs
# kggml_cmake_launchers with a PATH holding only a stub uname (and a stub ccache) and the given environment.
expect_launchers() {
  local ccache="$1" system="$2" expected="$3" bin got
  shift 3
  bin="${WORK}/launchers-${ccache}-${system}"
  mkdir -p "${bin}"
  printf '#!/bin/sh\necho %s\n' "${system}" >"${bin}/uname"
  chmod +x "${bin}/uname"
  if [[ "${ccache}" == yes ]]; then
    printf '#!/bin/sh\nexit 0\n' >"${bin}/ccache"
    chmod +x "${bin}/ccache"
  fi
  # The stub-only PATH has no bash, hence "${BASH}"; the single-quoted script expands in that shell.
  # shellcheck disable=SC2016 # expanded by the inner shell, not here
  got="$(env -u CMAKE_C_COMPILER_LAUNCHER -u CMAKE_CXX_COMPILER_LAUNCHER -u KGGML_CCACHE "$@" PATH="${bin}" \
    "${BASH}" -c '
    set -euo pipefail
    source "$1"
    kggml_cmake_launchers 2>/dev/null
    echo "${cmake_launchers[*]}"' _ "${REPO_ROOT}/scripts/ci/cmake-dev-checks.sh")"
  if [[ "${got}" == "${expected}" ]]; then
    echo "  ok   launchers (ccache ${ccache}, ${system}${*:+, $*}): ${expected}"
    passed=$((passed + 1))
  else
    echo "  FAIL launchers (ccache ${ccache}, ${system}${*:+, $*}): got '${got}', expected '${expected}'" >&2
    failed=$((failed + 1))
  fi
}

on="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
off="-DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER="
expect_launchers yes Linux "${on}"
expect_launchers yes Darwin "${on}"
expect_launchers no Linux "${off}"
expect_launchers yes Linux "${off}" KGGML_CCACHE=0
expect_launchers yes Linux "${on}" KGGML_CCACHE=1
expect_launchers yes MINGW64_NT-10.0 "${off}"
expect_launchers no MSYS_NT-10.0 "-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" \
  CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_CXX_COMPILER_LAUNCHER=ccache
expect_launchers yes Linux "-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache" \
  CMAKE_C_COMPILER_LAUNCHER=sccache CMAKE_CXX_COMPILER_LAUNCHER=sccache
expect_launchers yes Linux "-DCMAKE_C_COMPILER_LAUNCHER= -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" CMAKE_C_COMPILER_LAUNCHER=

echo "cmake-dev-checks tests: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
