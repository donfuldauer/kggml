#!/usr/bin/env bash
# Tests for scripts/ci/benchmark.py (the benchmark driver, issue #288), run by repo-hygiene.yml `script-tests` and
# ./scripts/ci-local.sh:
#   - benchmarks/models.json is valid (commit-pinned URLs, 64-hex SHA-256, licence allowlist) and broken entries fail;
#   - /usr/bin/time output parsing (GNU `-v` on Linux: KiB; BSD `-l` on macOS: bytes) and the statistics;
#   - `compare` on synthetic histories: no baseline, a single regression (passes), two consecutive regressions (fail),
#     a noisy metric (skipped), other fingerprints / version lines / triggers (ignored), A/B against one file;
#   - the "since last release" ancestor selection on a temporary git repository;
#   - A/B: other / missing host fingerprints exit 2, rows are matched on the active backend, a non-positive RSS
#     baseline is never divided by; a JVM child that exits non-zero fails its scenario;
#   - reports contain no absolute paths (paths with spaces too) and the runner name is a safe label; manifest ids are
#     strings matched in full;
#   - a download, and a same-size cache hit, is SHA-256 verified before use; Android inputs get digest-qualified names;
#   - a timed-out JVM child's whole process group is killed.
# The unit tests live in scripts/tests/test_benchmark.py; this wrapper also checks the command-line entry points.
#
# Usage: scripts/tests/test-benchmark.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DRIVER="${REPO_ROOT}/scripts/ci/benchmark.py"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

passed=0
failed=0
ok() {
  echo "  ok   $1"
  passed=$((passed + 1))
}
ko() {
  echo "  FAIL $1" >&2
  failed=$((failed + 1))
}

echo "benchmark.py unit tests:"
if python3 -I "${REPO_ROOT}/scripts/tests/test_benchmark.py"; then ok "test_benchmark.py"; else ko "test_benchmark.py"; fi

echo "benchmark.py command line:"
if python3 -I "${DRIVER}" validate-manifest >/dev/null 2>&1; then ok "validate-manifest accepts benchmarks/models.json"; else
  ko "validate-manifest accepts benchmarks/models.json"
fi

sed 's|/resolve/[0-9a-f]\{40\}/|/resolve/main/|' "${REPO_ROOT}/benchmarks/models.json" >"${WORK}/unpinned.json"
if out="$(python3 -I "${DRIVER}" validate-manifest --manifest "${WORK}/unpinned.json" 2>&1)"; then
  ko "validate-manifest rejects a URL pinned to a branch"
elif grep -q 'pinned to a commit' <<<"${out}"; then ok "validate-manifest rejects a URL pinned to a branch"; else
  ko "validate-manifest rejects a URL pinned to a branch (${out})"
fi

sed 's|"license": "MIT"|"license": "CC-BY-NC-4.0"|' "${REPO_ROOT}/benchmarks/models.json" >"${WORK}/licence.json"
if python3 -I "${DRIVER}" validate-manifest --manifest "${WORK}/licence.json" >/dev/null 2>&1; then
  ko "validate-manifest rejects a licence outside the allowlist"
else ok "validate-manifest rejects a licence outside the allowlist"; fi

if python3 -I "${DRIVER}" run --backends cuda >/dev/null 2>&1; then ko "run rejects an unknown backend"; else
  ok "run rejects an unknown backend"
fi

if python3 -I "${DRIVER}" --help >/dev/null && python3 -I "${DRIVER}" compare --help >/dev/null; then ok "--help"; else
  ko "--help"
fi

echo "${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
