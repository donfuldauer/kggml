#!/usr/bin/env bash
# Sourced by the host build scripts (kggml-*/native/scripts/build-host.sh, #204): with KGGML_WERROR set (CI,
# scripts/ci-local.sh), kggml_cmake_dev_checks fills the array cmake_dev_checks with the cmake arguments that make the
# CMake code's developer warnings errors and report uninitialized variables; otherwise it leaves it empty.
# kggml_cmake_launchers (end of this file) picks their compiler launcher (ccache when installed).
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

# Sets cmake_launchers (an array) to the compiler-launcher arguments of a host build, so every build script routes its
# compiles through ccache when it is installed, as CI does: repeat builds and fresh checkouts with a warm ccache
# recompile only what changed. Per language: an explicit CMAKE_<LANG>_COMPILER_LAUNCHER in the environment wins (also
# an empty one, or sccache); otherwise ccache when it is on PATH and KGGML_CCACHE is not 0; otherwise none. The value
# is always passed, so turning ccache off (KGGML_CCACHE=0) also takes effect in a build tree configured with it. Not
# automatic on Windows hosts (MSVC's /Zi debug information is not cacheable): set the variables there to opt in.
# shellcheck disable=SC2034 # cmake_launchers is read by the build scripts that source this file
kggml_cmake_launchers() {
  cmake_launchers=()
  local default="" lang var
  case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) ;;
    *)
      if [[ "${KGGML_CCACHE:-1}" != "0" ]] && command -v ccache >/dev/null 2>&1; then
        default="ccache"
      fi
      ;;
  esac
  for lang in C CXX; do
    var="CMAKE_${lang}_COMPILER_LAUNCHER"
    if [[ -n "${!var+set}" ]]; then
      cmake_launchers+=("-D${var}=${!var}")
    else
      cmake_launchers+=("-D${var}=${default}")
    fi
  done
  local shown="${cmake_launchers[1]#*=}"
  echo "==> Compiler launcher: ${shown:-none}" >&2
}
