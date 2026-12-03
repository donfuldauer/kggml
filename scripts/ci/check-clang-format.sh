#!/usr/bin/env bash
# Checks (or fixes) the formatting of Kggml's first-party C/C++/Objective-C++ sources against the root .clang-format,
# with a pinned clang-format major version so every machine produces the same output (#142).
#
# First-party sources: tracked *.c, *.cc, *.cpp, *.h, *.hpp, *.m, *.mm under kggml-*/native/{src,jni,include,tests,shared}/.
# Nothing under third_party/ (git submodules) is ever checked or rewritten.
#
# Usage: scripts/ci/check-clang-format.sh [--fix | --find | --list]
#   (no option)  fail (exit 1) when any first-party file is not formatted; prints the offending lines
#   --fix        reformat the first-party files in place
#   --find       print the pinned clang-format binary and exit 0, or exit 3 when it is not installed
#   --list       print the first-party files that are checked
#
# Environment:
#   KGGML_CLANG_FORMAT        clang-format binary to use (must still be the pinned major version)
#   KGGML_CLANG_FORMAT_ROOT   repository to check (default: this repository; used by scripts/tests/)
#
# Install the pinned version with scripts/ci/setup/linux.sh --clang-format (apt clang-format-18); on macOS,
# `brew install llvm@18` and KGGML_CLANG_FORMAT="$(brew --prefix llvm@18)/bin/clang-format".
set -euo pipefail

CLANG_FORMAT_MAJOR=18

mode=check
case "${1:-}" in
  "") ;;
  --fix) mode=fix ;;
  --find) mode="find" ;;
  --list) mode=list ;;
  -h | --help)
    sed -n '2,20p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac

ROOT="${KGGML_CLANG_FORMAT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

# Prints the major version of the clang-format binary $1, or nothing.
major_of() {
  "$1" --version 2>/dev/null | sed -nE 's/.*clang-format version ([0-9]+)\..*/\1/p' | head -n 1
}

# Prints $1 as an absolute path (resolved through PATH when it has no slash), so it stays valid after `cd`.
absolute_path() {
  local path="$1"
  if [[ "${path}" != */* ]]; then path="$(command -v "${path}")" || return 1; fi
  if [[ "${path}" != /* ]]; then path="$(cd "$(dirname "${path}")" && pwd)/$(basename "${path}")"; fi
  printf '%s\n' "${path}"
}

find_clang_format() {
  local candidate
  if [[ -n "${KGGML_CLANG_FORMAT:-}" ]]; then
    if [[ "$(major_of "${KGGML_CLANG_FORMAT}")" == "${CLANG_FORMAT_MAJOR}" ]]; then
      absolute_path "${KGGML_CLANG_FORMAT}"
      return
    fi
    echo "check-clang-format: KGGML_CLANG_FORMAT=${KGGML_CLANG_FORMAT} is not clang-format ${CLANG_FORMAT_MAJOR}" >&2
    return 3
  fi
  for candidate in "clang-format-${CLANG_FORMAT_MAJOR}" clang-format \
    "/usr/lib/llvm-${CLANG_FORMAT_MAJOR}/bin/clang-format" \
    "/opt/homebrew/opt/llvm@${CLANG_FORMAT_MAJOR}/bin/clang-format" \
    "/usr/local/opt/llvm@${CLANG_FORMAT_MAJOR}/bin/clang-format"; do
    command -v "${candidate}" >/dev/null 2>&1 || continue
    if [[ "$(major_of "${candidate}")" == "${CLANG_FORMAT_MAJOR}" ]]; then
      absolute_path "${candidate}"
      return
    fi
  done
  echo "check-clang-format: clang-format ${CLANG_FORMAT_MAJOR} not found" \
    "(install: scripts/ci/setup/linux.sh --clang-format, or set KGGML_CLANG_FORMAT)" >&2
  return 3
}

# Prints the first-party sources NUL-delimited: `git ls-files -z` keeps non-ASCII names literal (no quoting).
list_files() {
  local file
  git -C "${ROOT}" ls-files -z -- \
    'kggml-*/native/src/*' 'kggml-*/native/jni/*' 'kggml-*/native/include/*' 'kggml-*/native/tests/*' \
    'kggml-*/native/shared/*' \
    ':(exclude,glob)**/third_party/**' \
    | while IFS= read -r -d '' file; do
      case "${file}" in
        *.c | *.cc | *.cpp | *.h | *.hpp | *.m | *.mm) printf '%s\0' "${file}" ;;
      esac
    done
}

if [[ "${mode}" == list ]]; then
  list_files | tr '\0' '\n'
  exit 0
fi

clang_format="$(find_clang_format)" || exit 3
if [[ "${mode}" == find ]]; then
  echo "${clang_format}"
  exit 0
fi

if [[ ! -f "${ROOT}/.clang-format" ]]; then
  echo "check-clang-format: ${ROOT}/.clang-format is missing" >&2
  exit 1
fi

files=()
while IFS= read -r -d '' f; do files+=("${f}"); done < <(list_files)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "check-clang-format: no first-party C/C++ sources found under ${ROOT}" >&2
  exit 1
fi

cd "${ROOT}"
if [[ "${mode}" == fix ]]; then
  "${clang_format}" -i --style=file "${files[@]}"
  echo "check-clang-format: formatted ${#files[@]} file(s) with $("${clang_format}" --version)"
  exit 0
fi

if "${clang_format}" --dry-run --Werror --style=file "${files[@]}"; then
  echo "check-clang-format: ${#files[@]} first-party file(s) match .clang-format ($("${clang_format}" --version))"
else
  echo >&2
  echo "check-clang-format: first-party C/C++ sources are not formatted. Fix with: scripts/ci/check-clang-format.sh --fix" >&2
  exit 1
fi
