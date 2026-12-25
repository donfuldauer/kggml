#!/usr/bin/env bash
# Lints the GitHub Actions workflows with actionlint and audits them (and the composite
# actions of .github/actions/ and .github/dependabot.yml) with zizmor (#204).
#
# actionlint checks workflow syntax, `${{ }}` expressions, job/step references and action inputs, and runs ShellCheck
# on every `run:` block (with the pinned ShellCheck of scripts/ci/lint-shell.sh). Its settings live in
# .github/actionlint.yaml. zizmor audits workflow security: template injection, persisted checkout credentials,
# actions not pinned by commit SHA, too-broad token permissions, dangerous triggers, cache poisoning. Its settings live
# in .github/zizmor.yml; it runs offline (no GitHub API: the same result with or without a token). Every finding is
# fixed or carries an inline reasoned ignore (`# shellcheck disable=SCxxxx # <why>` in a `run:` block,
# `# zizmor: ignore[<audit>] <why>` on the reported line); there is no baseline.
#
# Usage: scripts/ci/lint-workflows.sh [--find | --list]
#   (no option)  fail (exit 1) on any actionlint or zizmor finding
#   --find       print the pinned actionlint, zizmor and shellcheck binaries and exit 0, or exit 3 when one is missing
#   --list       print the files that are checked
#
# The tools are pinned in scripts/ci/requirements-workflow-lint.txt (PyPI: actionlint-py, zizmor; Dependabot bumps
# them) and installed into a virtual environment by scripts/ci/setup/linux.sh --workflow-lint (or macos.sh
# --workflow-lint), which also installs the pinned ShellCheck. Another installation is used only when it reports
# exactly the pinned version.
#
# Environment:
#   KGGML_ACTIONLINT / KGGML_ZIZMOR   binaries to use (must still be the pinned versions); KGGML_SHELLCHECK as in
#                                     scripts/ci/lint-shell.sh
#   KGGML_WORKFLOW_LINT_VENV          virtual environment of the setup scripts (default: ~/.cache/kggml/workflow-lint)
#   KGGML_WORKFLOW_LINT_ROOT          repository to check (default: this repository; used by scripts/tests/)
set -euo pipefail

mode=check
case "${1:-}" in
  "") ;;
  --find) mode="find" ;;
  --list) mode=list ;;
  -h | --help)
    sed -n '2,27p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${KGGML_WORKFLOW_LINT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
REQUIREMENTS="${SCRIPT_DIR}/requirements-workflow-lint.txt"
VENV="${KGGML_WORKFLOW_LINT_VENV:-${HOME}/.cache/kggml/workflow-lint}"

# Prints the version pinned for the PyPI package $1 (e.g. 1.7.12 for actionlint-py==1.7.12.25: the wheel's fourth
# component is its own build number).
pinned_version() {
  sed -nE "s/^$1==([0-9]+\.[0-9]+\.[0-9]+).*/\1/p" "${REQUIREMENTS}"
}

# Prints the version an actionlint / zizmor binary reports.
version_of() {
  case "$2" in
    actionlint) "$1" --version 2>/dev/null | sed -nE '1s/^v?([0-9]+\.[0-9]+\.[0-9]+).*/\1/p' ;;
    zizmor) "$1" --version 2>/dev/null | sed -nE 's/^zizmor ([0-9]+\.[0-9]+\.[0-9]+).*/\1/p' ;;
  esac
}

# Prints $1 as an absolute path (resolved through PATH when it has no slash), so it stays valid after `cd`.
absolute_path() {
  local path="$1"
  if [[ "${path}" != */* ]]; then path="$(command -v "${path}")" || return 1; fi
  if [[ "${path}" != /* ]]; then path="$(cd "$(dirname "${path}")" && pwd)/$(basename "${path}")"; fi
  printf '%s\n' "${path}"
}

# Prints the absolute path of the pinned $1 (actionlint or zizmor), or returns 3.
find_tool() {
  local tool="$1" package override want candidate path
  if [[ "${tool}" == actionlint ]]; then
    package="actionlint-py"
    override="${KGGML_ACTIONLINT:-}"
  else
    package=zizmor
    override="${KGGML_ZIZMOR:-}"
  fi
  want="$(pinned_version "${package}")"
  if [[ -n "${override}" ]]; then
    if [[ "$(version_of "${override}" "${tool}")" == "${want}" ]]; then
      absolute_path "${override}"
      return
    fi
    echo "lint-workflows: ${override} is not ${tool} ${want}" >&2
    return 3
  fi
  for candidate in "${VENV}/bin/${tool}" "${tool}"; do
    path="$(absolute_path "${candidate}" 2>/dev/null)" && [[ -x "${path}" ]] || continue
    if [[ "$(version_of "${path}" "${tool}")" == "${want}" ]]; then
      echo "${path}"
      return
    fi
  done
  echo "lint-workflows: ${tool} ${want} not found (install: scripts/ci/setup/linux.sh --workflow-lint," \
    "or set KGGML_$(tr '[:lower:]' '[:upper:]' <<<"${tool}"))" >&2
  return 3
}

# Prints the checked files NUL-delimited: tracked workflows, composite actions (zizmor only: actionlint does not check
# them) and the Dependabot configuration.
list_files() {
  git -C "${ROOT}" ls-files -z -- '.github/workflows/*.yml' '.github/workflows/*.yaml' \
    '.github/actions/*/action.yml' '.github/actions/*/action.yaml' \
    '.github/dependabot.yml' '.github/dependabot.yaml'
}

if [[ "${mode}" == list ]]; then
  list_files | tr '\0' '\n'
  exit 0
fi

actionlint="$(find_tool actionlint)" || exit 3
zizmor="$(find_tool zizmor)" || exit 3
# The pinned ShellCheck that actionlint runs on `run:` blocks: the one scripts/ci/lint-shell.sh uses.
shellcheck="$("${SCRIPT_DIR}/lint-shell.sh" --find | sed -n 1p)" || {
  echo "lint-workflows: actionlint needs the pinned ShellCheck (scripts/ci/setup/linux.sh --workflow-lint)" >&2
  exit 3
}
if [[ "${mode}" == find ]]; then
  printf '%s\n%s\n%s\n' "${actionlint}" "${zizmor}" "${shellcheck}"
  exit 0
fi

workflows=()
others=()
while IFS= read -r -d '' f; do
  if [[ "${f}" == .github/workflows/* ]]; then workflows+=("${f}"); else others+=("${f}"); fi
done < <(list_files)
if [[ ${#workflows[@]} -eq 0 ]]; then
  echo "lint-workflows: no workflows found under ${ROOT}/.github/workflows" >&2
  exit 1
fi

cd "${ROOT}"
status=0
# actionlint reads .github/actionlint.yaml from the repository it runs in. -shellcheck= with the pinned binary, never
# whatever shellcheck is on PATH.
if ! "${actionlint}" -no-color -shellcheck="${shellcheck}" "${workflows[@]}"; then
  echo "lint-workflows: actionlint findings above. Fix them; for a ShellCheck false positive in a \`run:\` block add" \
    "\`# shellcheck disable=SCxxxx # <why>\` before the command." >&2
  status=1
fi
zizmor_args=(--offline --quiet --no-progress --color=never)
[[ -f .github/zizmor.yml ]] && zizmor_args+=(--config .github/zizmor.yml)
if ! "${zizmor}" "${zizmor_args[@]}" "${workflows[@]}" "${others[@]}"; then
  echo "lint-workflows: zizmor findings above. Fix them, or add \`# zizmor: ignore[<audit>] <why>\` on the reported" \
    "line when a finding cannot apply." >&2
  status=1
fi
if [[ ${status} -eq 0 ]]; then
  echo "lint-workflows: ${#workflows[@]} workflow(s) and ${#others[@]} other file(s) pass actionlint" \
    "$(version_of "${actionlint}" actionlint) and zizmor $(version_of "${zizmor}" zizmor)"
fi
exit "${status}"
