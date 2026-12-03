#!/usr/bin/env bash
# Lints (ShellCheck) and checks the formatting (shfmt) of every first-party shell script (#204).
#
# First-party scripts: tracked *.sh files plus the git hooks under .githooks/. Nothing under third_party/ (git
# submodules) is ever checked or rewritten. ShellCheck settings live in the root .shellcheckrc; every finding is fixed
# or carries an inline `# shellcheck disable=SCxxxx # <why>` (there is no baseline).
#
# Usage: scripts/ci/lint-shell.sh [--fix | --find | --list]
#   (no option)  fail (exit 1) on any ShellCheck finding (severity style and up) or unformatted script
#   --fix        reformat the scripts in place with shfmt (ShellCheck findings still have to be fixed by hand)
#   --find       print the pinned shellcheck and shfmt binaries and exit 0, or exit 3 when either is missing
#   --list       print the first-party scripts that are checked
#
# The tools are pinned in scripts/ci/requirements-shell-lint.txt (PyPI wheels: shellcheck-py, shfmt-py; Dependabot
# bumps them) and installed into a virtual environment by scripts/ci/setup/linux.sh --shell-lint (or macos.sh
# --shell-lint). Another installation is used only when it reports exactly the pinned versions.
#
# Environment:
#   KGGML_SHELLCHECK / KGGML_SHFMT   binaries to use (must still be the pinned versions)
#   KGGML_SHELL_LINT_VENV            virtual environment of the setup scripts (default: ~/.cache/kggml/shell-lint)
#   KGGML_SHELL_LINT_ROOT            repository to check (default: this repository; used by scripts/tests/)
set -euo pipefail

# shfmt options: 2-space indent, indented `case` arms, binary operators (&&, ||, |) at the start of a continued line.
SHFMT_OPTS=(-i 2 -ci -bn)

mode=check
case "${1:-}" in
  "") ;;
  --fix) mode=fix ;;
  --find) mode="find" ;;
  --list) mode=list ;;
  -h | --help)
    sed -n '2,21p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${KGGML_SHELL_LINT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
REQUIREMENTS="${SCRIPT_DIR}/requirements-shell-lint.txt"
VENV="${KGGML_SHELL_LINT_VENV:-${HOME}/.cache/kggml/shell-lint}"

# Prints the version of the tool the PyPI package $1 pins, or returns 3. shellcheck-py: the pin's first three
# components (0.11.0 for shellcheck-py==0.11.0.1: the fourth is the wheel's own build number). shfmt-py versions itself
# independently of shfmt, so its pin carries a `# shfmt-py <pin> bundles shfmt <version>` line, which must name the
# current pin.
pinned_version() {
  local pin bundled
  pin="$(sed -nE "s/^$1==([0-9][0-9a-zA-Z.]*).*/\1/p" "${REQUIREMENTS}")"
  if [[ "$1" != shfmt-py ]]; then
    sed -nE 's/^([0-9]+\.[0-9]+\.[0-9]+).*/\1/p' <<<"${pin}"
    return
  fi
  bundled="$(sed -nE "s/^# shfmt-py ${pin//./\\.} bundles shfmt ([0-9]+\.[0-9]+\.[0-9]+)\$/\1/p" "${REQUIREMENTS}")"
  if [[ -z "${pin}" || -z "${bundled}" ]]; then
    echo "lint-shell: ${REQUIREMENTS#"${ROOT}/"} has no '# shfmt-py ${pin:-<pin>} bundles shfmt <version>' line:" \
      "install the pin (scripts/ci/setup/linux.sh --shell-lint), record its \`shfmt --version\` there, then run" \
      "scripts/ci/lint-shell.sh --fix" >&2
    return 3
  fi
  echo "${bundled}"
}

# Prints the version a shellcheck / shfmt binary reports, without a leading "v".
version_of() {
  case "$2" in
    shellcheck) "$1" --version 2>/dev/null | sed -nE 's/^version: ([0-9.]+).*/\1/p' ;;
    shfmt) "$1" --version 2>/dev/null | sed -nE 's/^v?([0-9]+\.[0-9]+\.[0-9]+).*/\1/p' ;;
  esac
}

# Prints $1 as an absolute path (resolved through PATH when it has no slash), so it stays valid after `cd`.
absolute_path() {
  local path="$1"
  if [[ "${path}" != */* ]]; then path="$(command -v "${path}")" || return 1; fi
  if [[ "${path}" != /* ]]; then path="$(cd "$(dirname "${path}")" && pwd)/$(basename "${path}")"; fi
  printf '%s\n' "${path}"
}

# Prints the absolute path of the pinned $1 (shellcheck or shfmt), or returns 3.
find_tool() {
  local tool="$1" override want candidate path
  want="$(pinned_version "${tool}-py")" || return 3
  if [[ "${tool}" == shellcheck ]]; then override="${KGGML_SHELLCHECK:-}"; else override="${KGGML_SHFMT:-}"; fi
  if [[ -n "${override}" ]]; then
    if [[ "$(version_of "${override}" "${tool}")" == "${want}" ]]; then
      absolute_path "${override}"
      return
    fi
    echo "lint-shell: ${override} is not ${tool} ${want}" >&2
    return 3
  fi
  for candidate in "${VENV}/bin/${tool}" "${tool}"; do
    path="$(absolute_path "${candidate}" 2>/dev/null)" && [[ -x "${path}" ]] || continue
    if [[ "$(version_of "${path}" "${tool}")" == "${want}" ]]; then
      echo "${path}"
      return
    fi
  done
  echo "lint-shell: ${tool} ${want} not found (install: scripts/ci/setup/linux.sh --shell-lint," \
    "or set KGGML_$(tr '[:lower:]' '[:upper:]' <<<"${tool}"))" >&2
  return 3
}

# Prints the first-party scripts NUL-delimited: tracked *.sh files and the git hooks.
list_files() {
  git -C "${ROOT}" ls-files -z -- '*.sh' '.githooks/*' ':(exclude,glob)**/third_party/**'
}

if [[ "${mode}" == list ]]; then
  list_files | tr '\0' '\n'
  exit 0
fi

shellcheck="$(find_tool shellcheck)" || exit 3
shfmt="$(find_tool shfmt)" || exit 3
if [[ "${mode}" == find ]]; then
  printf '%s\n%s\n' "${shellcheck}" "${shfmt}"
  exit 0
fi

files=()
while IFS= read -r -d '' f; do files+=("${f}"); done < <(list_files)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "lint-shell: no first-party shell scripts found under ${ROOT}" >&2
  exit 1
fi

cd "${ROOT}"
if [[ "${mode}" == fix ]]; then
  "${shfmt}" "${SHFMT_OPTS[@]}" -w "${files[@]}"
  echo "lint-shell: formatted ${#files[@]} script(s) with shfmt $(version_of "${shfmt}" shfmt)"
  exit 0
fi

status=0
if ! "${shellcheck}" --severity=style --format=gcc "${files[@]}"; then
  echo "lint-shell: ShellCheck findings above. Fix them, or add \`# shellcheck disable=SCxxxx # <why>\` for a false" \
    "positive." >&2
  status=1
fi
if ! "${shfmt}" "${SHFMT_OPTS[@]}" -d "${files[@]}"; then
  echo "lint-shell: scripts are not formatted. Fix with: scripts/ci/lint-shell.sh --fix" >&2
  status=1
fi
if [[ ${status} -eq 0 ]]; then
  echo "lint-shell: ${#files[@]} first-party script(s) pass ShellCheck $(version_of "${shellcheck}" shellcheck)" \
    "and shfmt $(version_of "${shfmt}" shfmt)"
fi
exit "${status}"
