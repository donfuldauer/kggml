#!/usr/bin/env bash
# Lints (Ruff), checks the formatting (Ruff) and type-checks (mypy) every first-party Python script (#204).
#
# First-party scripts: tracked *.py files (today scripts/ci/*.py, incl. the release tooling and the CI change
# classifier). Nothing under third_party/ (git submodules) is ever checked or rewritten. Ruff settings live in the root
# ruff.toml, mypy settings (non-strict, bodies of unannotated functions checked) in the root mypy.ini. Every finding is
# fixed or carries an inline reasoned `# noqa: <code>  # <why>` / `# type: ignore[<code>]  # <why>`; there is no
# baseline.
#
# Usage: scripts/ci/lint-python.sh [--fix | --find | --list]
#   (no option)  fail (exit 1) on any Ruff lint finding, unformatted script or mypy error
#   --fix        apply Ruff's safe fixes and reformat the scripts in place (the rest has to be fixed by hand)
#   --find       print the pinned ruff and mypy binaries and exit 0, or exit 3 when either is missing
#   --list       print the first-party scripts that are checked
#
# The tools are pinned in scripts/ci/requirements-python-lint.txt (PyPI: ruff, mypy; Dependabot bumps them) and
# installed into a virtual environment by scripts/ci/setup/linux.sh --python-lint (or macos.sh --python-lint).
# Another installation is used only when it reports exactly the pinned version.
#
# Environment:
#   KGGML_RUFF / KGGML_MYPY    binaries to use (must still be the pinned versions)
#   KGGML_PYTHON_LINT_VENV     virtual environment of the setup scripts (default: ~/.cache/kggml/python-lint)
#   KGGML_PYTHON_LINT_ROOT     repository to check (default: this repository; used by scripts/tests/)
set -euo pipefail

mode=check
case "${1:-}" in
  "") ;;
  --fix) mode=fix ;;
  --find) mode="find" ;;
  --list) mode=list ;;
  -h | --help)
    sed -n '2,23p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${KGGML_PYTHON_LINT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
REQUIREMENTS="${SCRIPT_DIR}/requirements-python-lint.txt"
VENV="${KGGML_PYTHON_LINT_VENV:-${HOME}/.cache/kggml/python-lint}"

# Prints the version pinned for the PyPI package $1.
pinned_version() {
  sed -nE "s/^$1==([0-9]+\.[0-9]+\.[0-9]+).*/\1/p" "${REQUIREMENTS}"
}

# Prints the version a ruff / mypy binary reports ("ruff 0.17.6", "mypy 2.4.1 (compiled: yes)").
version_of() {
  "$1" --version 2>/dev/null | sed -nE "1s/^$2 ([0-9]+\.[0-9]+\.[0-9]+).*/\1/p"
}

# Prints $1 as an absolute path (resolved through PATH when it has no slash), so it stays valid after `cd`.
absolute_path() {
  local path="$1"
  if [[ "${path}" != */* ]]; then path="$(command -v "${path}")" || return 1; fi
  if [[ "${path}" != /* ]]; then path="$(cd "$(dirname "${path}")" && pwd)/$(basename "${path}")"; fi
  printf '%s\n' "${path}"
}

# Prints the absolute path of the pinned $1 (ruff or mypy), or returns 3.
find_tool() {
  local tool="$1" override want candidate path
  want="$(pinned_version "${tool}")"
  if [[ "${tool}" == ruff ]]; then override="${KGGML_RUFF:-}"; else override="${KGGML_MYPY:-}"; fi
  if [[ -n "${override}" ]]; then
    if [[ "$(version_of "${override}" "${tool}")" == "${want}" ]]; then
      absolute_path "${override}"
      return
    fi
    echo "lint-python: ${override} is not ${tool} ${want}" >&2
    return 3
  fi
  for candidate in "${VENV}/bin/${tool}" "${tool}"; do
    path="$(absolute_path "${candidate}" 2>/dev/null)" && [[ -x "${path}" ]] || continue
    if [[ "$(version_of "${path}" "${tool}")" == "${want}" ]]; then
      echo "${path}"
      return
    fi
  done
  echo "lint-python: ${tool} ${want} not found (install: scripts/ci/setup/linux.sh --python-lint," \
    "or set KGGML_$(tr '[:lower:]' '[:upper:]' <<<"${tool}"))" >&2
  return 3
}

# Prints the first-party Python scripts NUL-delimited: tracked *.py files outside third_party/.
list_files() {
  git -C "${ROOT}" ls-files -z -- '*.py' ':(exclude,glob)**/third_party/**'
}

if [[ "${mode}" == list ]]; then
  list_files | tr '\0' '\n'
  exit 0
fi

ruff="$(find_tool ruff)" || exit 3
mypy="$(find_tool mypy)" || exit 3
if [[ "${mode}" == find ]]; then
  printf '%s\n%s\n' "${ruff}" "${mypy}"
  exit 0
fi

files=()
while IFS= read -r -d '' f; do files+=("${f}"); done < <(list_files)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "lint-python: no first-party Python scripts found under ${ROOT}" >&2
  exit 1
fi

cd "${ROOT}"
# Ruff reads ruff.toml from the repository; --force-exclude applies its excludes to the files named here too.
if [[ "${mode}" == fix ]]; then
  "${ruff}" check --force-exclude --fix --quiet "${files[@]}" || true
  "${ruff}" format --force-exclude --quiet "${files[@]}"
  echo "lint-python: applied Ruff $(version_of "${ruff}" ruff) fixes and formatting to ${#files[@]} script(s);" \
    "run scripts/ci/lint-python.sh for what is left"
  exit 0
fi

status=0
if ! "${ruff}" check --force-exclude --no-fix --output-format concise "${files[@]}"; then
  echo "lint-python: Ruff findings above. Fix them (scripts/ci/lint-python.sh --fix applies the safe ones), or add" \
    "\`# noqa: <code>  # <why>\` for a false positive." >&2
  status=1
fi
if ! "${ruff}" format --force-exclude --check "${files[@]}"; then
  echo "lint-python: scripts are not formatted. Fix with: scripts/ci/lint-python.sh --fix" >&2
  status=1
fi
mypy_args=(--no-color-output --no-error-summary)
[[ -f mypy.ini ]] && mypy_args+=(--config-file mypy.ini)
if ! "${mypy}" "${mypy_args[@]}" "${files[@]}"; then
  echo "lint-python: mypy errors above. Fix them, or add \`# type: ignore[<code>]  # <why>\` where a finding cannot" \
    "apply." >&2
  status=1
fi
if [[ ${status} -eq 0 ]]; then
  echo "lint-python: ${#files[@]} first-party script(s) pass Ruff $(version_of "${ruff}" ruff) (lint + format) and" \
    "mypy $(version_of "${mypy}" mypy)"
fi
exit "${status}"
