#!/usr/bin/env bash
# Tests for scripts/ci/verify-gradle-wrappers.sh against throwaway wrapper trees and a file:// checksum server.
#
# Passes: three matching wrappers whose jar and distribution checksums are the published ones (online and --offline).
# Fails: a missing distributionSha256Sum, a malformed one, an -all or non-services.gradle.org distribution, a sample
# on another version, checksum or jar, a missing wrapper, a jar or distribution checksum that differs from the
# published one, and an unreadable published checksum.
#
# Usage: scripts/tests/test-verify-gradle-wrappers.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/ci/verify-gradle-wrappers.sh"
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

DIST_SUM="$(printf 'distribution' | sha256sum | cut -d' ' -f1)"
OTHER_SUM="$(printf 'other' | sha256sum | cut -d' ' -f1)"
DIRS=(. samples/kggml-showcase samples/whisper-only-minimal)

# make_tree <dir>: three identical wrappers for Gradle 9.9.3, plus the published checksums under <dir>.dists.
make_tree() {
  local dir="$1" d
  for d in "${DIRS[@]}"; do
    mkdir -p "${dir}/${d}/gradle/wrapper"
    printf 'wrapper jar' >"${dir}/${d}/gradle/wrapper/gradle-wrapper.jar"
    cat >"${dir}/${d}/gradle/wrapper/gradle-wrapper.properties" <<PROPS
distributionBase=GRADLE_USER_HOME
distributionPath=wrapper/dists
distributionSha256Sum=${DIST_SUM}
distributionUrl=https\\://services.gradle.org/distributions/gradle-9.9.3-bin.zip
zipStoreBase=GRADLE_USER_HOME
zipStorePath=wrapper/dists
PROPS
  done
  mkdir -p "${dir}.dists"
  sha256sum "${dir}/gradle/wrapper/gradle-wrapper.jar" | cut -d' ' -f1 >"${dir}.dists/gradle-9.9.3-wrapper.jar.sha256"
  printf '%s' "${DIST_SUM}" >"${dir}.dists/gradle-9.9.3-bin.zip.sha256"
}

# check <name> <expected exit 0|1> <dir> [args...]
check() {
  local name="$1" want="$2" dir="$3" got=0
  shift 3
  KGGML_GRADLE_DISTRIBUTIONS_URL="file://${dir}.dists" "${CHECK}" --root "${dir}" "$@" >"${WORK}/out" 2>&1 || got=$?
  if [[ "${got}" == "${want}" ]]; then ok "${name}"; else
    ko "${name} (exit ${got}, expected ${want})"
    sed 's/^/       /' "${WORK}/out" >&2
  fi
}

n=0
fresh() {
  n=$((n + 1))
  make_tree "${WORK}/t${n}"
  echo "${WORK}/t${n}"
}
props() { echo "$1/$2/gradle/wrapper/gradle-wrapper.properties"; }

echo "verify-gradle-wrappers.sh:"
t="$(fresh)"
check "matching published wrappers pass" 0 "${t}"
check "matching wrappers pass offline" 0 "${t}" --offline

t="$(fresh)"
sed -i '/^distributionSha256Sum=/d' "$(props "${t}" samples/kggml-showcase)"
check "missing distributionSha256Sum fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do sed -i 's/^distributionSha256Sum=.*/distributionSha256Sum=abc/' "$(props "${t}" "${d}")"; done
check "malformed distributionSha256Sum fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do sed -i 's/-bin\.zip/-all.zip/' "$(props "${t}" "${d}")"; done
check "an -all distribution fails" 1 "${t}" --offline

t="$(fresh)"
sed -i 's#https\\://services.gradle.org#https\\://example.com#' "$(props "${t}" .)"
check "a distribution outside services.gradle.org fails" 1 "${t}" --offline

t="$(fresh)"
sed -i 's/9\.9\.3/9.9.2/' "$(props "${t}" samples/whisper-only-minimal)"
check "a sample on another Gradle version fails" 1 "${t}" --offline

t="$(fresh)"
sed -i "s/^distributionSha256Sum=.*/distributionSha256Sum=${OTHER_SUM}/" "$(props "${t}" samples/whisper-only-minimal)"
check "a sample with another distribution checksum fails" 1 "${t}" --offline

t="$(fresh)"
printf 'tampered' >"${t}/samples/kggml-showcase/gradle/wrapper/gradle-wrapper.jar"
check "a sample with another wrapper jar fails" 1 "${t}" --offline

t="$(fresh)"
rm "${t}/samples/whisper-only-minimal/gradle/wrapper/gradle-wrapper.jar"
check "a missing wrapper fails" 1 "${t}" --offline

t="$(fresh)"
printf '%s' "${OTHER_SUM}" >"${t}.dists/gradle-9.9.3-wrapper.jar.sha256"
check "a jar that is not the published one fails" 1 "${t}"
check "... but passes offline" 0 "${t}" --offline

t="$(fresh)"
printf '%s' "${OTHER_SUM}" >"${t}.dists/gradle-9.9.3-bin.zip.sha256"
check "a distribution checksum that is not the published one fails" 1 "${t}"

t="$(fresh)"
rm "${t}.dists/gradle-9.9.3-bin.zip.sha256"
check "an unreadable published checksum fails" 1 "${t}"

echo "${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
