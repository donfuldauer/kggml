#!/usr/bin/env bash
# Installs what CI needs on a macOS machine (the hosted macos-* runner, or a contributor's Mac), only when missing.
# Idempotent; a no-op on a prepared machine.
#
# Command-line tools come from Homebrew, which must NOT run as root (Homebrew refuses), so this runs as the current
# user. Xcode itself cannot be installed unattended (App Store / Apple ID), so it is only checked: a missing Xcode or
# iOS simulator runtime fails here with the fix instead of deep inside a build.
#
# Usage: scripts/ci/setup/macos.sh [--shell-lint] [--workflow-lint] [--python-lint] [--cmake-format]
#   --shell-lint  also install the pinned ShellCheck + shfmt of scripts/ci/lint-shell.sh into a virtual environment
#                 (scripts/ci/setup/shell-lint-venv.sh; #204)
#   --workflow-lint also --shell-lint, then the pinned actionlint + zizmor of scripts/ci/lint-workflows.sh
#                 (scripts/ci/setup/workflow-lint-venv.sh; #204)
#   --python-lint also install the pinned Ruff + mypy of scripts/ci/lint-python.sh into a virtual environment
#                 (scripts/ci/setup/python-lint-venv.sh; #204)
#   --cmake-format also install the pinned gersemi of scripts/ci/check-cmake-format.sh into a virtual environment
#                 (scripts/ci/setup/cmake-format-venv.sh; #204)
set -euo pipefail

shell_lint=0
workflow_lint=0
python_lint=0
cmake_format=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --shell-lint) shell_lint=1 ;;
    --workflow-lint)
      shell_lint=1
      workflow_lint=1
      ;;
    --python-lint) python_lint=1 ;;
    --cmake-format) cmake_format=1 ;;
    -h | --help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

[[ "$(id -u)" -ne 0 ]] || {
  echo "runner setup (macos): do not run as root (Homebrew refuses root)" >&2
  exit 1
}

# Before any early exit: every job that builds runs this script before its first Gradle call. On GitHub Actions this
# points Gradle at Maven Central mirrors (Central answers the hosted runners' shared egress IPs with HTTP 429).
"$(dirname "${BASH_SOURCE[0]}")/../../install-gradle-mirror.sh"

missing=()
for tool in ninja cmake; do command -v "${tool}" >/dev/null 2>&1 || missing+=("${tool}"); done
if [[ ${#missing[@]} -gt 0 ]]; then
  command -v brew >/dev/null 2>&1 || {
    echo "runner setup (macos): missing ${missing[*]} and Homebrew is not installed (https://brew.sh)" >&2
    exit 1
  }
  echo "runner setup (macos): installing ${missing[*]} with Homebrew"
  HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install "${missing[@]}"
fi

xcodebuild -version >/dev/null 2>&1 || {
  echo "runner setup (macos): Xcode is not installed or not selected (install it, then: sudo xcode-select -s /Applications/Xcode.app)" >&2
  exit 1
}
xcrun simctl list runtimes 2>/dev/null | grep -q '^iOS ' || {
  echo "runner setup (macos): no iOS simulator runtime (install one: xcodebuild -downloadPlatform iOS)" >&2
  exit 1
}
# The Metal shader compiler (xcrun metal) builds :kggml-runtime's precompiled Metal libraries (#243). Xcode 26 ships it
# as a separate component: download it when it is missing.
if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  echo "runner setup (macos): installing the Metal toolchain (xcodebuild -downloadComponent MetalToolchain)"
  xcodebuild -downloadComponent MetalToolchain
  xcrun -sdk macosx metal --version >/dev/null 2>&1 || {
    echo "runner setup (macos): the Metal shader compiler is still missing (xcrun -sdk macosx metal)" >&2
    exit 1
  }
fi
echo "runner setup (macos): ninja $(ninja --version), $(cmake --version | head -n1), $(xcodebuild -version | head -n1)"
[[ ${shell_lint} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/shell-lint-venv.sh"
[[ ${workflow_lint} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/workflow-lint-venv.sh"
[[ ${python_lint} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/python-lint-venv.sh"
[[ ${cmake_format} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/cmake-format-venv.sh"
