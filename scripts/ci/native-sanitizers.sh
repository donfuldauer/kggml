#!/usr/bin/env bash
# Builds the :kggml-runtime native layer and the three engines (whisper, llama, diffusion) with sanitizers and runs
# their CTest suites (issue #138):
#   asan  AddressSanitizer + UndefinedBehaviorSanitizer (+ LeakSanitizer on Linux) -> build/native{,-<engine>}-asan
#   tsan  ThreadSanitizer                                                          -> build/native{,-<engine>}-tsan
#   all   both, one after the other; a failing asan run does not stop the tsan run (the exit code reports both)
# The regular build trees (build/native, build/native-<engine>) are never touched. Runtime options come from
# scripts/ci/sanitizers/env.sh, suppressions from scripts/ci/sanitizers/*.supp (upstream code only, each one commented).
# Linux x86_64 and macOS arm64 hosts with Clang or GCC; Windows is out of scope.
# Shared by ./scripts/ci-local.sh (step `sanitizers`, only with --only) and the nightly / ci:full `sanitizers` job of
# .github/workflows/ci.yml.
#
# Usage: scripts/ci/native-sanitizers.sh [asan|tsan|all] [--clean]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

mode="all"
clean=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    asan|tsan|all) mode="$1" ;;
    --clean) clean=(--clean) ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (usage: $0 [asan|tsan|all] [--clean])" >&2; exit 2 ;;
  esac
  shift
done

case "$(uname -s)/$(uname -m)" in
  Linux/x86_64|Darwin/arm64) ;;
  *) echo "native-sanitizers: unsupported host $(uname -s)/$(uname -m) (Linux x86_64 or macOS arm64)" >&2; exit 2 ;;
esac

kinds=("${mode}")
[[ "${mode}" == all ]] && kinds=(asan tsan)

failed=()
for kind in "${kinds[@]}"; do
  echo "==> [${kind}] :kggml-runtime"
  if ! ./kggml-runtime/native/scripts/build-host.sh --sanitize="${kind}" ${clean[@]+"${clean[@]}"}; then
    failed+=("${kind}:runtime")
    continue   # the engines link this runtime
  fi
  for engine in whisper llama diffusion; do
    echo "==> [${kind}] :kggml-${engine}"
    ./kggml-${engine}/native/scripts/build-host.sh --sanitize="${kind}" ${clean[@]+"${clean[@]}"} \
      || failed+=("${kind}:${engine}")
  done
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "native-sanitizers: FAILED: ${failed[*]}" >&2
  exit 1
fi
echo "native-sanitizers: ${kinds[*]} passed (runtime, whisper, llama, diffusion)"
