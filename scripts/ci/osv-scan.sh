#!/usr/bin/env bash
# Looks up the pinned native submodules' commits in the OSV database (#204; scripts/ci/osv_scan.py). Report-only
# unless --fail is given. Run nightly by .github/workflows/osv-scanner.yml and by ci-local.sh step `pin`.
#
# Usage: scripts/ci/osv-scan.sh [--fail]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11
kggml_python "${REPO_ROOT}/scripts/ci/osv_scan.py" --repo "${REPO_ROOT}" "$@"
