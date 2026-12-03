#!/usr/bin/env bash
# Installs the pinned Ruff and mypy of scripts/ci/lint-python.sh (scripts/ci/requirements-python-lint.txt) into a
# Python virtual environment, only when it does not already hold exactly those versions. Called by
# scripts/ci/setup/linux.sh --python-lint and scripts/ci/setup/macos.sh --python-lint (#204).
#
# Environment: KGGML_PYTHON_LINT_VENV  the environment (default: ~/.cache/kggml/python-lint; lint-python.sh looks there)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REQUIREMENTS="${REPO_ROOT}/scripts/ci/requirements-python-lint.txt"
VENV="${KGGML_PYTHON_LINT_VENV:-${HOME}/.cache/kggml/python-lint}"
# shellcheck source=../python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11 # the scripts' own minimum (tomllib), which mypy.ini checks against

# Succeeds when the environment holds every pinned requirement at exactly its pinned version.
up_to_date() {
  local installed requirement
  [[ -x "${VENV}/bin/pip" && -x "${VENV}/bin/ruff" && -x "${VENV}/bin/mypy" ]] || return 1
  installed="$("${VENV}/bin/pip" freeze --disable-pip-version-check 2>/dev/null | tr '_' '-')" || return 1
  while IFS= read -r requirement; do
    [[ -z "${requirement}" || "${requirement}" == \#* ]] && continue
    grep -qixF -- "${requirement//_/-}" <<<"${installed}" || return 1
  done <"${REQUIREMENTS}"
}

versions() {
  echo "$("${VENV}/bin/ruff" --version), $("${VENV}/bin/mypy" --version)"
}

if up_to_date; then
  echo "runner setup: Python linters present in ${VENV} ($(versions))"
  exit 0
fi
echo "runner setup: installing the pinned Python linters into ${VENV}"
mkdir -p "$(dirname "${VENV}")"
kggml_python -m venv "${VENV}"
"${VENV}/bin/pip" install --quiet --disable-pip-version-check --require-virtualenv -r "${REQUIREMENTS}"
echo "runner setup: $(versions)"
