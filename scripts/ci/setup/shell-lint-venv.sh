#!/usr/bin/env bash
# Installs the pinned ShellCheck and shfmt of scripts/ci/lint-shell.sh (scripts/ci/requirements-shell-lint.txt) into a
# Python virtual environment, only when it does not already hold exactly those versions. Called by
# scripts/ci/setup/linux.sh --shell-lint and scripts/ci/setup/macos.sh --shell-lint (#204).
#
# Environment: KGGML_SHELL_LINT_VENV  the environment (default: ~/.cache/kggml/shell-lint; lint-shell.sh looks there)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REQUIREMENTS="${REPO_ROOT}/scripts/ci/requirements-shell-lint.txt"
VENV="${KGGML_SHELL_LINT_VENV:-${HOME}/.cache/kggml/shell-lint}"
# shellcheck source=../python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.9

# Succeeds when the environment holds every pinned requirement at exactly its pinned version.
up_to_date() {
  local installed requirement
  [[ -x "${VENV}/bin/pip" && -x "${VENV}/bin/shellcheck" && -x "${VENV}/bin/shfmt" ]] || return 1
  # pip prints normalized names (shellcheck_py): compare with every "_" read as "-".
  installed="$("${VENV}/bin/pip" freeze --disable-pip-version-check 2>/dev/null | tr '_' '-')" || return 1
  while IFS= read -r requirement; do
    [[ -z "${requirement}" || "${requirement}" == \#* ]] && continue
    grep -qixF -- "${requirement//_/-}" <<<"${installed}" || return 1
  done <"${REQUIREMENTS}"
}

if up_to_date; then
  echo "runner setup: shell linters present in ${VENV} ($("${VENV}/bin/shellcheck" --version | sed -n 2p), shfmt $("${VENV}/bin/shfmt" --version))"
  exit 0
fi
echo "runner setup: installing the pinned shell linters into ${VENV}"
mkdir -p "$(dirname "${VENV}")"
kggml_python -m venv "${VENV}"
"${VENV}/bin/pip" install --quiet --disable-pip-version-check --require-virtualenv -r "${REQUIREMENTS}"
echo "runner setup: $("${VENV}/bin/shellcheck" --version | sed -n 2p), shfmt $("${VENV}/bin/shfmt" --version)"
