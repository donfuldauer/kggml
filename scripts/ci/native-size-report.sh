#!/usr/bin/env bash
# Native size report (issue #450): strips and measures every native library the checkout has built (Android jniLibs,
# the JVM desktop release libraries, the Apple prelinked archives), prints a table, and fails when a library grows
# beyond its budget in scripts/ci/native-size-budget.txt by more than the tolerance (default 5 %), or when a shipped
# library has no budget. A deliberate increase updates the budget in the same pull request (--update).
# Run by scripts/ci/build-android-natives.sh (ci.yml's Ubuntu job and ./scripts/ci-local.sh step android) after the
# Android build; details and options: scripts/ci/native_size_report.py and docs/MODULES.md ("Binary size").
#
# Usage: scripts/ci/native-size-report.sh [--platform P ...] [--require P ...] [--tolerance PCT] [--update] [--markdown]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/ci/python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11
kggml_python -I -B "${REPO_ROOT}/scripts/ci/native_size_report.py" "$@"
