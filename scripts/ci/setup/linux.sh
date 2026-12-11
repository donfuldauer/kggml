#!/usr/bin/env bash
# Installs what CI needs on a Linux machine (the hosted ubuntu-* runner, or a contributor's machine), only when missing,
# so a job never depends on what happened to be installed by hand. Idempotent; a no-op on a prepared machine.
#
# Packages are installed with apt-get as root: directly when already root, else through passwordless `sudo -n`
# (hosted runners have it). Without it the script fails and names the missing packages instead of hanging on a
# password prompt.
#
# Usage: scripts/ci/setup/linux.sh [--arm64-cross] [--vulkan] [--clang-tidy] [--fuzz] [--clang-format] [--shell-lint]
#                                   [--workflow-lint] [--python-lint] [--cmake-format] [--bench]
#   (always)       ninja-build, cmake, python3
#   --arm64-cross  g++-aarch64-linux-gnu, qemu-user: the linux-aarch64 cross build and its CTest under qemu (#91)
#   --vulkan       libvulkan-dev, glslc, mesa-vulkan-drivers: the desktop Vulkan add-on module and its test on Mesa's
#                  software lavapipe device (#92)
#   --clang-tidy   clang-tidy (provides clang-tidy and run-clang-tidy): scripts/ci/clang-tidy.sh on first-party C++ (#139)
#   --fuzz         clang, libclang-rt-dev, llvm: Clang with libFuzzer + sanitizer / profile runtimes for
#                  `scripts/ci/native-sanitizers.sh fuzz` (#151), and llvm-profdata / llvm-cov for
#                  `scripts/ci/native-coverage.sh` (#204; not pulled in by clang without recommends)
#   --clang-format clang-format-18: the pinned formatter of scripts/ci/check-clang-format.sh (#142)
#   --shell-lint   python3-venv, then the pinned ShellCheck + shfmt of scripts/ci/lint-shell.sh in a virtual environment
#                  (scripts/ci/setup/shell-lint-venv.sh, scripts/ci/requirements-shell-lint.txt; #204)
#   --workflow-lint everything --shell-lint installs, then the pinned actionlint + zizmor of scripts/ci/lint-workflows.sh
#                  in a virtual environment (scripts/ci/setup/workflow-lint-venv.sh,
#                  scripts/ci/requirements-workflow-lint.txt; #204)
#   --python-lint  python3-venv, then the pinned Ruff + mypy of scripts/ci/lint-python.sh in a virtual environment
#                  (scripts/ci/setup/python-lint-venv.sh, scripts/ci/requirements-python-lint.txt; #204)
#   --cmake-format python3-venv, then the pinned gersemi of scripts/ci/check-cmake-format.sh in a virtual environment
#                  (scripts/ci/setup/cmake-format-venv.sh, scripts/ci/requirements-cmake-format.txt; #204)
#   --bench        time (GNU time, /usr/bin/time): the peak RSS of each benchmark process for scripts/ci/benchmark.py
#                  run (#288)
# On GitHub Actions it also points Gradle at Maven Central mirrors (scripts/install-gradle-mirror.sh): Central answers
# the hosted runners' shared egress IPs with HTTP 429.
set -euo pipefail

want=(ninja-build cmake python3)
shell_lint=0
workflow_lint=0
python_lint=0
cmake_format=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm64-cross) want+=(g++-aarch64-linux-gnu qemu-user) ;;
    --vulkan) want+=(libvulkan-dev glslc mesa-vulkan-drivers) ;;
    --clang-tidy) want+=(clang-tidy) ;;
    --fuzz) want+=(clang libclang-rt-dev llvm) ;;
    --clang-format) want+=(clang-format-18) ;;
    --bench) want+=(time) ;;
    --shell-lint)
      want+=(python3-venv)
      shell_lint=1
      ;;
    --workflow-lint)
      want+=(python3-venv)
      shell_lint=1
      workflow_lint=1
      ;;
    --python-lint)
      want+=(python3-venv)
      python_lint=1
      ;;
    --cmake-format)
      want+=(python3-venv)
      cmake_format=1
      ;;
    -h | --help)
      sed -n '2,32p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

# Before any early exit: every job that builds runs this script before its first Gradle call.
"$(dirname "${BASH_SOURCE[0]}")/../../install-gradle-mirror.sh"

missing=()
for pkg in "${want[@]}"; do
  dpkg-query -W -f='${Status}' "${pkg}" 2>/dev/null | grep -q 'install ok installed' || missing+=("${pkg}")
done
install_shell_lint() {
  [[ ${shell_lint} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/shell-lint-venv.sh"
  [[ ${workflow_lint} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/workflow-lint-venv.sh"
  [[ ${python_lint} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/python-lint-venv.sh"
  [[ ${cmake_format} -eq 0 ]] || "$(dirname "${BASH_SOURCE[0]}")/cmake-format-venv.sh"
}
if [[ ${#missing[@]} -eq 0 ]]; then
  echo "runner setup (linux): everything present (${want[*]})"
  install_shell_lint
  exit 0
fi

if [[ "$(id -u)" -eq 0 ]]; then
  as_root=()
elif sudo -n true 2>/dev/null; then
  as_root=(sudo -n)
else
  echo "runner setup (linux): missing ${missing[*]}, and $(id -un) cannot run sudo without a password." >&2
  echo "Install them once (sudo apt-get install -y ${missing[*]}) or run this script with sudo available." >&2
  exit 1
fi
echo "runner setup (linux): installing ${missing[*]}"
"${as_root[@]}" env DEBIAN_FRONTEND=noninteractive apt-get update -q
"${as_root[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends "${missing[@]}"
install_shell_lint
