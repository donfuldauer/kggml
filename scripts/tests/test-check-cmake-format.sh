#!/usr/bin/env bash
# Tests for scripts/ci/check-cmake-format.sh (#204): a formatted first-party tree passes, a misformatted first-party
# CMake file fails, third_party/ is ignored, --fix repairs the tree without touching third_party/, and a gersemi of
# another version is rejected.
#
# Needs the pinned gersemi (scripts/ci/check-cmake-format.sh --find); exits 3 without it.
# Usage: scripts/tests/test-check-cmake-format.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/ci/check-cmake-format.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

gersemi="$("${CHECK}" --find 2>/dev/null)" || exit 3

passed=0
failed=0
ok() {
  echo "  ok   $1"
  passed=$((passed + 1))
}
ko() {
  echo "  FAIL $1" >&2
  failed=$((failed + 1))
}

repo="${WORK}/repo"
mkdir -p "${repo}/kggml-demo/native/cmake" "${repo}/kggml-demo/native/third_party/up"
cp "${REPO_ROOT}/.gersemirc" "${repo}/"
cat >"${repo}/kggml-demo/native/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.24)
project(demo LANGUAGES CXX)
if(WIN32)
    add_compile_definitions(DEMO_WINDOWS)
endif()
CMAKE
printf 'set(DEMO_VALUE 1)\n' >"${repo}/kggml-demo/native/cmake/demo.cmake"
# Third-party CMake is never checked, however it is formatted.
printf 'IF  (  UPSTREAM )\n  SET( X   1 )\nENDIF( )\n' >"${repo}/kggml-demo/native/third_party/up/CMakeLists.txt"
git -C "${repo}" init -q
git -C "${repo}" add -A

run() { KGGML_CMAKE_FORMAT_ROOT="${repo}" KGGML_GERSEMI="${gersemi}" "${CHECK}" "$@"; }

if run >/dev/null 2>&1; then ok "formatted first-party tree passes (third_party/ ignored)"; else ko "formatted tree passes"; fi

listed="$(run --list)"
if [[ "${listed}" == $'kggml-demo/native/CMakeLists.txt\nkggml-demo/native/cmake/demo.cmake' ]]; then
  ok "--list names only first-party CMake files"
else
  ko "--list output: ${listed}"
fi

printf 'IF  (  DEMO )\n  SET( Y   2 )\nENDIF( )\n' >>"${repo}/kggml-demo/native/cmake/demo.cmake"
if run >/dev/null 2>&1; then ko "misformatted first-party file must fail"; else ok "misformatted first-party file fails"; fi

third_before="$(cat "${repo}/kggml-demo/native/third_party/up/CMakeLists.txt")"
run --fix >/dev/null
if run >/dev/null 2>&1; then ok "--fix repairs the tree"; else ko "--fix should repair the tree"; fi
if [[ "$(cat "${repo}/kggml-demo/native/third_party/up/CMakeLists.txt")" == "${third_before}" ]]; then
  ok "--fix leaves third_party/ untouched"
else
  ko "--fix rewrote third_party/"
fi

fake="${WORK}/gersemi"
printf '#!/bin/sh\necho "gersemi 0.0.1"\n' >"${fake}"
chmod +x "${fake}"
if KGGML_CMAKE_FORMAT_ROOT="${repo}" KGGML_GERSEMI="${fake}" "${CHECK}" >/dev/null 2>&1; then
  ko "a gersemi of another version must be rejected"
else
  ok "a gersemi of another version is rejected"
fi

echo "test-check-cmake-format: ${passed} passed, ${failed} failed"
[[ "${failed}" -eq 0 ]]
