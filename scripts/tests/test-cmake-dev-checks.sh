#!/usr/bin/env bash
# Tests for scripts/ci/cmake-dev-checks.sh (#204) with stub cmake binaries: the developer-check arguments the host
# build scripts pass under KGGML_WERROR, per CMake version (the 4.5 spellings from 4.5 on, the old ones before and when
# the version cannot be read), and none without KGGML_WERROR.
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

echo "cmake-dev-checks tests: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
