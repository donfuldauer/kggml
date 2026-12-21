#!/usr/bin/env bash
# CodeQL's JVM build can skip only an unsupported compiler. Test both diagnostic formats, the Actions outputs
# and build failures that the weekly scan must still report (#465).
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
# Do not write to the parent Actions step from these tests.
export GITHUB_OUTPUT="${WORK}/outputs" GITHUB_ENV="${WORK}/env" GITHUB_STEP_SUMMARY="${WORK}/summary.md"
touch "${GITHUB_OUTPUT}" "${GITHUB_ENV}" "${GITHUB_STEP_SUMMARY}"
expect "no database: fail" 1 "see the Gradle failure" "${SCRIPT}" "${WORK}/missing"

other="${WORK}/other/java/diagnostic/extractors/java"
mkdir -p "${other}"
echo '{"source":{"id":"java/other"},"plaintextMessage":"mentions kotlin-version-too-new"}' >"${other}/x.json"
echo '{"source":{"id":"java/kotlin-extractor/kotlin-version-too-new"}}' >"${WORK}/other/unrelated.json"
echo 'invalid' >"${other}/kotlin-version-too-new.json"
expect "unrelated or corrupt diagnostics: fail" 1 "see the Gradle failure" "${SCRIPT}" "${WORK}/other"
if [[ ! -s "${GITHUB_OUTPUT}" && ! -s "${GITHUB_ENV}" && ! -s "${GITHUB_STEP_SUMMARY}" ]]; then
  ok "other failures keep analysis failure reporting enabled"
else
  ko "other failures keep analysis failure reporting enabled"
fi

mkdir -p "${WORK}/byname/java/diagnostic/extractors/java"
echo '{"plaintextMessage":"Kotlin 9.9 is too new"}' \
  >"${WORK}/byname/java/diagnostic/extractors/java/kotlin-version-too-new-1.json"
expect "numbered diagnostic: warning" 0 "::warning title=CodeQL JVM scan skipped for Kotlin ${KOTLIN}::" \
  "${SCRIPT}" "${WORK}/byname"
if grep -qF "### CodeQL JVM scan skipped for Kotlin ${KOTLIN}" "${GITHUB_STEP_SUMMARY}" \
  && grep -qF "Java and Kotlin were not scanned" "${GITHUB_STEP_SUMMARY}" \
  && grep -qF "Kotlin 9.9 is too new" "${GITHUB_STEP_SUMMARY}"; then
  ok "summary identifies the coverage gap"
else
  ko "summary identifies the coverage gap"
fi
if [[ "$(cat "${GITHUB_OUTPUT}")" == "unsupported=true" ]] \
  && [[ "$(cat "${GITHUB_ENV}")" == "CODEQL_ACTION_SKIP_GENERATE_FAILED_SARIF=true" ]]; then
  ok "skip analysis and the init post-action's failed SARIF"
else
  ko "skip analysis and the init post-action's failed SARIF"
fi

mkdir -p "${WORK}/bycontent/java/diagnostic/extractors/java"
for reason in too-new too-old; do
  printf '{"source":{"id":"java/kotlin-extractor/kotlin-version-%s"}}\n' "${reason}" \
    >"${WORK}/bycontent/java/diagnostic/extractors/java/1234-5.json"
  expect "diagnostic id: ${reason}" 0 "::warning title=CodeQL JVM scan skipped" "${SCRIPT}" "${WORK}/bycontent"
done

echo "codeql-kotlin-diagnose: ${passed} passed, ${failed} failed"
[[ "${failed}" == 0 ]]
