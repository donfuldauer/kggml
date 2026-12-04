#!/usr/bin/env bash
# Sourced by the host build scripts (kggml-*/native/scripts/build-host.sh, #204): with KGGML_WERROR set (CI,
# scripts/ci-local.sh), kggml_cmake_dev_checks fills the array cmake_dev_checks with the cmake arguments that make the
# CMake code's developer warnings errors and report uninitialized variables; otherwise it leaves it empty.
#
# CMake 4.5 renamed the options and deprecated the old spellings (a deprecation warning, which gradle-strict.sh then
# fails on), so the arguments depend on the version of the cmake on PATH:
#   CMake >= 4.5   -Wuninitialized -Werror=author -Wno-error=non-target-directive
#   older          --warn-uninitialized -Werror=dev
# non-target-directive (new in 4.5, part of the author warnings) flags every add_compile_options() /
# include_directories(), which ggml, GoogleTest and kggml-common.cmake use on purpose: it stays a warning.

# Sets cmake_dev_checks (an array) for the current KGGML_WERROR and cmake.
# shellcheck disable=SC2034 # cmake_dev_checks is read by the build scripts that source this file
kggml_cmake_dev_checks() {
  cmake_dev_checks=()
  case "${KGGML_WERROR:-0}" in
    1 | ON | on | true | TRUE | yes) ;;
    *) return 0 ;;
  esac
  local version major minor
  version="$(cmake --version 2>/dev/null | sed -n '1s/^cmake version \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' || true)"
  major="${version%%.*}"
  minor="${version#*.}"
  if [[ -n "${version}" ]] && ((major > 4 || (major == 4 && minor >= 5))); then
    cmake_dev_checks=(-Wuninitialized -Werror=author -Wno-error=non-target-directive)
  else
    cmake_dev_checks=(--warn-uninitialized -Werror=dev)
  fi
}
