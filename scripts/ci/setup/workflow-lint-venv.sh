#!/usr/bin/env bash
# Installs the pinned actionlint and zizmor of scripts/ci/lint-workflows.sh (scripts/ci/requirements-workflow-lint.txt)
# into a Python virtual environment, only when it does not already hold exactly those versions. Called by
# scripts/ci/setup/linux.sh --workflow-lint and scripts/ci/setup/macos.sh --workflow-lint (#204), which also install
# the pinned ShellCheck that actionlint runs on `run:` blocks (scripts/ci/setup/shell-lint-venv.sh).
#
# Environment: KGGML_WORKFLOW_LINT_VENV  the environment (default: ~/.cache/kggml/workflow-lint; lint-workflows.sh
#              looks there)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REQUIREMENTS="${REPO_ROOT}/scripts/ci/requirements-workflow-lint.txt"
VENV="${KGGML_WORKFLOW_LINT_VENV:-${HOME}/.cache/kggml/workflow-lint}"
# shellcheck source=../python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11 # zizmor 1.33 requires Python >= 3.11

# Succeeds when the environment holds every pinned requirement at exactly its pinned version.
up_to_date() {
  local installed requirement
  [[ -x "${VENV}/bin/pip" && -x "${VENV}/bin/actionlint" && -x "${VENV}/bin/zizmor" ]] || return 1
  # pip prints normalized names (actionlint_py): compare with every "_" read as "-".
  installed="$("${VENV}/bin/pip" freeze --disable-pip-version-check 2>/dev/null | tr '_' '-')" || return 1
  while IFS= read -r requirement; do
    [[ -z "${requirement}" || "${requirement}" == \#* ]] && continue
    grep -qixF -- "${requirement//_/-}" <<<"${installed}" || return 1
  done <"${REQUIREMENTS}"
}

versions() {
  echo "actionlint $("${VENV}/bin/actionlint" --version | head -n 1), $("${VENV}/bin/zizmor" --version)"
}

if up_to_date; then
  echo "runner setup: workflow linters present in ${VENV} ($(versions))"
  exit 0
fi
echo "runner setup: installing the pinned workflow linters into ${VENV}"
mkdir -p "$(dirname "${VENV}")"
kggml_python -m venv "${VENV}"
"${VENV}/bin/pip" install --quiet --disable-pip-version-check --require-virtualenv -r "${REQUIREMENTS}"
echo "runner setup: $(versions)"
