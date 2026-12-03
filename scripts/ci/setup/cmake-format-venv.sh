#!/usr/bin/env bash
# Installs the pinned gersemi of scripts/ci/check-cmake-format.sh (scripts/ci/requirements-cmake-format.txt) into a
# Python virtual environment, only when it does not already hold exactly that version. Called by
# scripts/ci/setup/linux.sh --cmake-format and scripts/ci/setup/macos.sh --cmake-format (#204).
#
# Environment: KGGML_CMAKE_FORMAT_VENV  the environment (default: ~/.cache/kggml/cmake-format, where
#                                       check-cmake-format.sh looks)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REQUIREMENTS="${REPO_ROOT}/scripts/ci/requirements-cmake-format.txt"
VENV="${KGGML_CMAKE_FORMAT_VENV:-${HOME}/.cache/kggml/cmake-format}"
# shellcheck source=../python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.10 # gersemi 0.29 needs Python >= 3.10

# Succeeds when the environment holds every pinned requirement at exactly its pinned version.
up_to_date() {
  local installed requirement
  [[ -x "${VENV}/bin/pip" && -x "${VENV}/bin/gersemi" ]] || return 1
  installed="$("${VENV}/bin/pip" freeze --disable-pip-version-check 2>/dev/null | tr '_' '-')" || return 1
  while IFS= read -r requirement; do
    [[ -z "${requirement}" || "${requirement}" == \#* ]] && continue
    grep -qixF -- "${requirement//_/-}" <<<"${installed}" || return 1
  done <"${REQUIREMENTS}"
}

versions() {
  "${VENV}/bin/gersemi" --version | head -n 1
}

if up_to_date; then
  echo "runner setup: CMake formatter present in ${VENV} ($(versions))"
  exit 0
fi
echo "runner setup: installing the pinned CMake formatter into ${VENV}"
mkdir -p "$(dirname "${VENV}")"
kggml_python -m venv "${VENV}"
"${VENV}/bin/pip" install --quiet --disable-pip-version-check --require-virtualenv -r "${REQUIREMENTS}"
echo "runner setup: $(versions)"
