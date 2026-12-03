#!/usr/bin/env bash
# Tests for scripts/ci/swift_package.py (the generated SwiftPM manifest, issue #162) against throwaway repositories.
#
# Renders a manifest from a synthetic SHA256SUMS and asserts that `check` passes for it, for the committed
# Package.swift, and with matching --version / --sums, and FAILS for: a hand-edited manifest, a checksum that does not
# match SHA256SUMS, a release newer than VERSION_NAME, a wrong expected version, mixed release versions, a missing
# Package.swift, and a SHA256SUMS without one of the xcframeworks (render).
#
# Usage: scripts/tests/test-swift-package.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOL="${REPO_ROOT}/scripts/ci/swift_package.py"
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
expect_pass() {
  local name="$1"
  shift
  if "$@" >"${WORK}/out" 2>&1; then ok "${name}"; else
    ko "${name}"
    cat "${WORK}/out" >&2
  fi
}
expect_fail() {
  local name="$1" pattern="$2"
  shift 2
  if "$@" >"${WORK}/out" 2>&1; then
    ko "${name} (passed)"
    return
  fi
  if grep -q -- "${pattern}" "${WORK}/out"; then ok "${name}"; else
    ko "${name} (no '${pattern}')"
    cat "${WORK}/out" >&2
  fi
}
tool() { python3 -I "${TOOL}" "$@"; }

sha() { printf '%s' "$1" | sha256sum | cut -d' ' -f1; }
SUMS="${WORK}/SHA256SUMS"
for fw in GgmlRuntime KggmlDiffusion KggmlLlama KggmlWhisper; do
  printf '%s  %s.xcframework.zip\n' "$(sha "${fw}")" "${fw}"
done >"${SUMS}"

# make_repo <dir> <VERSION_NAME>
make_repo() {
  mkdir -p "$1"
  printf 'GROUP=com.donfuldauer\nVERSION_NAME=%s\n' "$2" >"$1/gradle.properties"
}

echo "==> swift_package.py"
repo="${WORK}/repo"
make_repo "${repo}" 1.2.0
expect_pass "render writes Package.swift" tool --repo "${repo}" render --version 1.1.0 --sums "${SUMS}"
# Prints ok/FAIL for the description $1 depending on whether `grep -q "$2" "$3"` matches.
expect_grep() {
  if grep -q -- "$2" "$3"; then ok "$1"; else ko "$1"; fi
}
expect_grep "binaryTarget URL names the release asset" \
  'url: "https://github.com/donfuldauer/kggml/releases/download/v1.1.0/KggmlWhisper.xcframework.zip"' "${repo}/Package.swift"
expect_grep "checksum is the zip's SHA-256 from SHA256SUMS" "checksum: \"$(sha KggmlWhisper)\"" "${repo}/Package.swift"
expect_grep "engine product brings GgmlRuntime" \
  '.library(name: "KggmlWhisper", targets: \["KggmlWhisper", "GgmlRuntime"\])' "${repo}/Package.swift"
expect_pass "check passes for the rendered manifest" tool --repo "${repo}" check
expect_pass "check passes with matching --version and --sums" tool --repo "${repo}" check --version 1.1.0 --sums "${SUMS}"
expect_fail "check rejects a wrong expected version" "expected v1.2.0" tool --repo "${repo}" check --version 1.2.0
expect_fail "check rejects a release newer than VERSION_NAME" "newer than 1.0.0" \
  tool --repo "${repo}" check --max-version 1.0.0

cp "${repo}/Package.swift" "${WORK}/good.swift"
sed -i.bak 's/name: "Kggml"/name: "Other"/' "${repo}/Package.swift"
expect_fail "check rejects a hand-edited manifest" "differs from the generated manifest" tool --repo "${repo}" check

cp "${WORK}/good.swift" "${repo}/Package.swift"
sed -i.bak "s/$(sha KggmlLlama)/$(sha other)/" "${repo}/Package.swift"
expect_pass "a consistent manifest with other checksums still renders identically" tool --repo "${repo}" check
expect_fail "check rejects a checksum that does not match SHA256SUMS" "KggmlLlama checksum" \
  tool --repo "${repo}" check --sums "${SUMS}"

cp "${WORK}/good.swift" "${repo}/Package.swift"
sed -i.bak 's|download/v1.1.0/GgmlRuntime|download/v1.0.0/GgmlRuntime|' "${repo}/Package.swift"
expect_fail "check rejects mixed release versions" "one release" tool --repo "${repo}" check

rm -f "${repo}/Package.swift"
expect_fail "check rejects a missing Package.swift" "missing" tool --repo "${repo}" check

grep -v KggmlLlama "${SUMS}" >"${WORK}/partial"
expect_fail "render rejects a SHA256SUMS without every xcframework" "KggmlLlama.xcframework.zip" \
  tool --repo "${repo}" render --version 1.1.0 --sums "${WORK}/partial"
expect_fail "render rejects a non-release version" "not a release version" \
  tool --repo "${repo}" render --version latest --sums "${SUMS}"

expect_pass "the committed Package.swift passes check" tool --repo "${REPO_ROOT}" check

echo
echo "swift-package tests: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
