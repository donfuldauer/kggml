#!/usr/bin/env bash
# Tests for scripts/ci/codeql-kotlin-diagnose.sh (codeql.yml job `analyze-kotlin`, #357): the kotlin-version-too-new
# diagnostic found by file name or by content becomes an error annotation and step summary naming the project's
# Kotlin version; no diagnostic, or no database, reports another cause and still exits 0.
#
# Usage: scripts/tests/test-codeql-kotlin-diagnose.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="${REPO_ROOT}/scripts/ci/codeql-kotlin-diagnose.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
KOTLIN="$(sed -nE 's/^kotlin[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "${REPO_ROOT}/gradle/libs.versions.toml" | head -n 1)"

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
# expect <name> <exit code> <output substring> <command...>
expect() {
  local name="$1" want_rc="$2" want_out="$3"
  shift 3
  local rc=0
  "$@" >"${WORK}/out" 2>&1 || rc=$?
  if [[ "${rc}" == "${want_rc}" ]] && grep -qF -- "${want_out}" "${WORK}/out"; then ok "${name}"; else
    ko "${name} (exit ${rc}, want ${want_rc} and '${want_out}')"
    cat "${WORK}/out" >&2
  fi
}

expect "rejects a missing argument" 2 "usage:" "${SCRIPT}"
expect "no database: another cause" 0 "failed for another reason" "${SCRIPT}" "${WORK}/missing"

mkdir -p "${WORK}/other/java/diagnostic/extractors/java"
echo '{"source":{"id":"java/other"}}' >"${WORK}/other/java/diagnostic/extractors/java/x.json"
expect "unrelated diagnostic: another cause" 0 "failed for another reason" "${SCRIPT}" "${WORK}/other"

mkdir -p "${WORK}/byname/java/diagnostic/extractors/java"
echo '{"plaintextMessage":"Kotlin 9.9 is too new"}' \
  >"${WORK}/byname/java/diagnostic/extractors/java/kotlin-version-too-new.json"
expect "diagnostic by file name: error annotation" 0 "::error title=CodeQL does not support Kotlin ${KOTLIN} yet::" \
  env GITHUB_STEP_SUMMARY="${WORK}/summary.md" "${SCRIPT}" "${WORK}/byname"
expect "diagnostic by file name: CodeQL's message" 0 "CodeQL: Kotlin 9.9 is too new" "${SCRIPT}" "${WORK}/byname"
if grep -qF "### CodeQL does not support Kotlin ${KOTLIN} yet" "${WORK}/summary.md" \
  && grep -qF "Kotlin 9.9 is too new" "${WORK}/summary.md"; then
  ok "step summary explains the failure"
else
  ko "step summary explains the failure"
fi

mkdir -p "${WORK}/bycontent/java/diagnostic/extractors/java"
echo '{"source":{"id":"java/kotlin-extractor/kotlin-version-too-new"}}' \
  >"${WORK}/bycontent/java/diagnostic/extractors/java/1234-5.json"
expect "diagnostic by content: error annotation" 0 "::error title=CodeQL does not support Kotlin" \
  "${SCRIPT}" "${WORK}/bycontent"

echo "codeql-kotlin-diagnose: ${passed} passed, ${failed} failed"
[[ "${failed}" == 0 ]]
