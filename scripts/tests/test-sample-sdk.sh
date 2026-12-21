#!/usr/bin/env bash
# Tests where the standalone samples' Kggml comes from (kggml.sdk / KGGML_SDK in samples/*/settings.gradle.kts, #305)
# by configuring samples/whisper-only-minimal (`gradlew projects`, nothing is built):
#   -Pkggml.sdk=checkout                 this checkout is an included build (composite)
#   -Pkggml.sdk=central                  no included build (Maven Central)
#   KGGML_SDK=central                    the environment variable when the property is unset
#   -Pkggml.sdk=bogus                    configuration fails naming the allowed values
#   a copy outside a Kggml checkout      -Pkggml.sdk=checkout fails naming the missing ../../gradle.properties, and the
#                                        default there is central
# Needs a JDK and the Android SDK (ANDROID_HOME), like any sample build. Run by ci-local.sh step `sample` and the
# ci.yml Ubuntu job when the samples change.
#
# Usage: scripts/tests/test-sample-sdk.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SAMPLE="${REPO_ROOT}/samples/whisper-only-minimal"
STRICT="${REPO_ROOT}/scripts/ci/gradle-strict.sh"
# The defaults are under test: an inherited KGGML_SDK would override them (the KGGML_SDK case sets its own).
unset KGGML_SDK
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
# expect <name> <pass|fail> <dir> <output substring> [<absent substring>] -- <gradle args...>
expect() {
  local name="$1" want="$2" dir="$3" present="$4" absent="${5:-}"
  shift 5
  [[ "${1:-}" == "--" ]] && shift
  local rc=0
  (cd "${dir}" && "${STRICT}" --console=plain --no-configuration-cache -q projects "$@") >"${WORK}/out" 2>&1 || rc=$?
  local result=pass
  [[ ${rc} -eq 0 ]] || result=fail
  if [[ "${result}" == "${want}" ]] && grep -qF -- "${present}" "${WORK}/out" \
    && { [[ -z "${absent}" ]] || ! grep -qF -- "${absent}" "${WORK}/out"; }; then
    ok "${name}"
  else
    local without=""
    [[ -z "${absent}" ]] || without=" and without \"${absent}\""
    ko "${name} (${result}, want ${want} with \"${present}\"${without})"
    tail -n 30 "${WORK}/out" >&2
  fi
}

echo "==> samples/*/settings.gradle.kts: kggml.sdk"
# Gradle names the included build after its directory, which can differ across clones and worktrees.
expect "kggml.sdk=checkout includes this checkout" pass "${SAMPLE}" "Included build ':${REPO_ROOT##*/}'" "" -- -Pkggml.sdk=checkout
expect "kggml.sdk=central includes nothing" pass "${SAMPLE}" "Project ':androidApp'" "Included build" -- \
  -Pkggml.sdk=central
KGGML_SDK=central expect "KGGML_SDK=central when the property is unset" pass "${SAMPLE}" "Project ':androidApp'" \
  "Included build" --
expect "a bad kggml.sdk fails" fail "${SAMPLE}" "kggml.sdk must be checkout or central, got 'bogus'" "" -- \
  -Pkggml.sdk=bogus

# A copy outside any Kggml checkout: its ../../ has no gradle.properties.
outside="${WORK}/a/b/whisper-only-minimal"
mkdir -p "${outside}"
(cd "${SAMPLE}" && git ls-files -z . | tar --null -T - -cf -) | tar -xf - -C "${outside}"
expect "kggml.sdk=checkout outside a checkout fails" fail "${outside}" \
  "kggml.sdk=checkout needs the sample inside a Kggml checkout (../../gradle.properties not found)" "" -- \
  -Pkggml.sdk=checkout
expect "the default outside a checkout is central" pass "${outside}" "Project ':androidApp'" "Included build" --

echo
echo "test-sample-sdk.sh: ${passed} passed, ${failed} failed"
((failed == 0))
