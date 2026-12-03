#!/usr/bin/env bash
# Checks (or fixes) the formatting of Kggml's first-party CMake files against the root .gersemirc, with the pinned
# gersemi of scripts/ci/requirements-cmake-format.txt so every machine produces the same output (#204).
#
# First-party CMake files: tracked CMakeLists.txt, *.cmake and *.cmake.in outside third_party/ (git submodules), which
# are never checked or rewritten.
#
# Usage: scripts/ci/check-cmake-format.sh [--fix | --find | --list]
#   (no option)  fail (exit 1) when any first-party file is not formatted; prints the diff
#   --fix        reformat the first-party files in place
#   --find       print the pinned gersemi binary and exit 0, or exit 3 when it is not installed
#   --list       print the first-party files that are checked
#
# Environment:
#   KGGML_GERSEMI             gersemi binary to use (must still be the pinned version)
#   KGGML_CMAKE_FORMAT_VENV   virtual environment holding it (default: ~/.cache/kggml/cmake-format)
#   KGGML_CMAKE_FORMAT_ROOT   repository to check (default: this repository; used by scripts/tests/)
#
# Install the pinned version with scripts/ci/setup/linux.sh --cmake-format (or macos.sh --cmake-format).
set -euo pipefail

mode=check
case "${1:-}" in
  "") ;;
  --fix) mode=fix ;;
  --find) mode="find" ;;
  --list) mode=list ;;
  -h | --help)
    sed -n '2,19p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${KGGML_CMAKE_FORMAT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PINNED="$(sed -nE 's/^gersemi==([0-9.]+).*/\1/p' "${SCRIPT_DIR}/requirements-cmake-format.txt")"

# Prints the version of the gersemi binary $1, or nothing.
version_of() {
  "$1" --version 2>/dev/null | sed -nE 's/^gersemi ([0-9.]+).*/\1/p' | head -n 1
}

find_gersemi() {
  local candidate
  if [[ -n "${KGGML_GERSEMI:-}" ]]; then
    if [[ "$(version_of "${KGGML_GERSEMI}")" == "${PINNED}" ]]; then
      echo "${KGGML_GERSEMI}"
      return
    fi
    echo "check-cmake-format: KGGML_GERSEMI=${KGGML_GERSEMI} is not gersemi ${PINNED}" >&2
    return 3
  fi
  for candidate in "${KGGML_CMAKE_FORMAT_VENV:-${HOME}/.cache/kggml/cmake-format}/bin/gersemi" gersemi; do
    if [[ "${candidate}" != */* ]]; then candidate="$(command -v "${candidate}" 2>/dev/null)" || continue; fi
    [[ -x "${candidate}" ]] || continue
    if [[ "$(version_of "${candidate}")" == "${PINNED}" ]]; then
      echo "${candidate}"
      return
    fi
  done
  echo "check-cmake-format: gersemi ${PINNED} not found" \
    "(install: scripts/ci/setup/linux.sh --cmake-format, or set KGGML_GERSEMI)" >&2
  return 3
}

# Prints the first-party CMake files NUL-delimited.
list_files() {
  local file
  git -C "${ROOT}" ls-files -z -- ':(exclude,glob)**/third_party/**' | while IFS= read -r -d '' file; do
    case "${file##*/}" in
      CMakeLists.txt | *.cmake | *.cmake.in) printf '%s\0' "${file}" ;;
    esac
  done
}

if [[ "${mode}" == list ]]; then
  list_files | tr '\0' '\n'
  exit 0
fi

gersemi="$(find_gersemi)" || exit 3
if [[ "${mode}" == find ]]; then
  echo "${gersemi}"
  exit 0
fi

if [[ ! -f "${ROOT}/.gersemirc" ]]; then
  echo "check-cmake-format: ${ROOT}/.gersemirc is missing" >&2
  exit 1
fi

files=()
while IFS= read -r -d '' f; do files+=("${f}"); done < <(list_files)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "check-cmake-format: no first-party CMake files found under ${ROOT}" >&2
  exit 1
fi

cd "${ROOT}"
if [[ "${mode}" == fix ]]; then
  "${gersemi}" --safe --in-place "${files[@]}"
  echo "check-cmake-format: formatted ${#files[@]} file(s) with gersemi ${PINNED}"
  exit 0
fi

if "${gersemi}" --check --diff "${files[@]}"; then
  echo "check-cmake-format: ${#files[@]} first-party CMake file(s) match .gersemirc (gersemi ${PINNED})"
else
  echo >&2
  echo "check-cmake-format: first-party CMake files are not formatted. Fix with: scripts/ci/check-cmake-format.sh --fix" >&2
  exit 1
fi
