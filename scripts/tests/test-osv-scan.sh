#!/usr/bin/env bash
# Tests for scripts/ci/osv_scan.py (#204) without the network: canned OSV answers (KGGML_OSV_RESPONSES) for a
# throwaway repository with two pinned submodules. Report-only by default, --fail fails on an advisory, and an
# unreachable API is exit 3.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../ci/python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.11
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

# A repository whose HEAD pins two submodules (gitlinks written directly: no network, no nested repositories).
repo="${WORK}/repo"
git init -q "${repo}"
ggml=1111111111111111111111111111111111111111
llama=2222222222222222222222222222222222222222
git -C "${repo}" update-index --add --cacheinfo "160000,${ggml},third_party/ggml"
git -C "${repo}" update-index --add --cacheinfo "160000,${llama},third_party/llama.cpp"
git -C "${repo}" -c user.name=t -c user.email=t@example.invalid commit -q -m pins

run() { kggml_python "${REPO_ROOT}/scripts/ci/osv_scan.py" --repo "${repo}" "$@" >"${WORK}/out" 2>&1; }

printf '{}\n' >"${WORK}/clean.json"
if KGGML_OSV_RESPONSES="${WORK}/clean.json" run --fail && grep -q "2 submodule(s), 0 advisory" "${WORK}/out"; then
  ok "no advisory: passes, lists both submodules"
else
  ko "clean answers should pass"
  cat "${WORK}/out" >&2
fi

printf '{"%s": [{"id": "OSV-2026-1", "aliases": ["CVE-2026-0001"], "summary": "heap overflow in gguf parsing"}]}\n' \
  "${llama}" >"${WORK}/vuln.json"
if KGGML_OSV_RESPONSES="${WORK}/vuln.json" run && grep -q "OSV-2026-1 (CVE-2026-0001): heap overflow" "${WORK}/out" \
  && grep -q "third_party/llama.cpp" "${WORK}/out"; then
  ok "advisory reported, report-only exit 0"
else
  ko "an advisory should be reported without failing"
  cat "${WORK}/out" >&2
fi
if KGGML_OSV_RESPONSES="${WORK}/vuln.json" run --fail; then
  ko "--fail should fail on an advisory"
else
  ok "--fail fails on an advisory"
fi

set +e
KGGML_OSV_API="http://127.0.0.1:9" run
status=$?
set -e
if [[ ${status} -eq 3 ]]; then ok "unreachable API: exit 3"; else ko "unreachable API: want exit 3, got ${status}"; fi

echo "test-osv-scan: ${passed} passed, ${failed} failed"
[[ "${failed}" -eq 0 ]]
