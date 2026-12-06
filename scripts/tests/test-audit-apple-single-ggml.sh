#!/usr/bin/env bash
# Tests for scripts/ci/audit-apple-single-ggml.sh with a fake nm (no Apple toolchain needed): one ggml passes (local
# copies allowed); a second global copy, a missing ggml, a missing binary and no argument fail.
#
# Usage: scripts/tests/test-audit-apple-single-ggml.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIT="${REPO_ROOT}/scripts/ci/audit-apple-single-ggml.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

# The fake nm prints the file's own content: each test binary is its nm listing.
cat >"${WORK}/nm" <<'NM'
#!/usr/bin/env bash
cat "$1"
NM
chmod +x "${WORK}/nm"
export KGGML_NM="${WORK}/nm"

passed=0
failed=0
expect() {
  local want="$1" name="$2"
  shift 2
  local rc=0
  "${AUDIT}" "$@" >"${WORK}/out" 2>&1 || rc=$?
  if [[ ("${want}" == pass && ${rc} -eq 0) || ("${want}" == fail && ${rc} -ne 0) ]]; then
    echo "  ok   ${name}"
    passed=$((passed + 1))
  else
    echo "  FAIL ${name} (exit ${rc})" >&2
    cat "${WORK}/out" >&2
    failed=$((failed + 1))
  fi
}

one="${WORK}/one"
cat >"${one}" <<'SYMS'
0000000000001000 T _ggml_init
0000000000001100 T _ggml_backend_cpu_reg
0000000000001200 T _gguf_init_from_file
                 U _ggml_init
0000000000001300 t _ggml_backend_cpu_reg
0000000000001400 t _ggml_backend_cpu_reg
0000000000002000 T _whisper_full_with_state
0000000000003000 T _llama_decode
SYMS
two="${WORK}/two"
{
  cat "${one}"
  echo "0000000000009000 T _ggml_init"
} >"${two}"
none="${WORK}/none"
printf '0000000000002000 T _whisper_full_with_state\n                 U _ggml_init\n' >"${none}"

expect pass "one ggml (undefined references and local CPU-variant copies ignored)" "${one}"
expect pass "several binaries, each with one ggml" "${one}" "${one}"
expect fail "second ggml copy" "${two}"
expect fail "no ggml" "${none}"
expect fail "one good, one duplicate" "${one}" "${two}"
expect fail "missing binary" "${WORK}/missing"
expect fail "no argument"

echo "test-audit-apple-single-ggml: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
