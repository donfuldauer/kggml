#!/usr/bin/env bash
# Tests for scripts/ci/verify-gradle-wrappers.sh against throwaway wrapper trees and a file:// checksum server.
#
# Passes: three matching wrappers whose jar and distribution checksums are the published ones (online and --offline).
# Fails: a missing distributionSha256Sum, a malformed or repeated one, a repeated or re-spelled distributionUrl, escaped keys, `:` separators, continuation lines, carriage returns, NUL bytes, an -all or non-services.gradle.org distribution, a sample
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

# sha256 [file]: SHA-256 of a file or stdin (sha256sum, or shasum -a 256 on macOS).
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@" | cut -d' ' -f1; else shasum -a 256 "$@" | cut -d' ' -f1; fi
}
# edit <sed script> <file>: in-place sed that works with both GNU and BSD sed.
edit() {
  sed -i.bak "$1" "$2"
  rm -f "$2.bak"
}

DIST_SUM="$(printf 'distribution' | sha256)"
OTHER_SUM="$(printf 'other' | sha256)"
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
  sha256 "${dir}/gradle/wrapper/gradle-wrapper.jar" >"${dir}.dists/gradle-9.9.3-wrapper.jar.sha256"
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
edit '/^distributionSha256Sum=/d' "$(props "${t}" samples/kggml-showcase)"
check "missing distributionSha256Sum fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do edit 's/^distributionSha256Sum=.*/distributionSha256Sum=abc/' "$(props "${t}" "${d}")"; done
check "malformed distributionSha256Sum fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do echo "distributionSha256Sum=${OTHER_SUM}" >>"$(props "${t}" "${d}")"; done
check "a repeated distributionSha256Sum fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do edit 's/^distributionUrl=/distributionUrl = /' "$(props "${t}" "${d}")"; done
check "a re-spelled distributionUrl key fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do echo 'distributionUrl=https\://services.gradle.org/distributions/gradle-9.9.2-bin.zip' >>"$(props "${t}" "${d}")"; done
check "a repeated distributionUrl fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do
  printf '%s\n' 'distribution\u0055rl=https\://example.invalid/gradle-9.9.3-bin.zip' \
    "distributionSha256\\u0053um=${OTHER_SUM}" >>"$(props "${t}" "${d}")"
done
check "Unicode-escaped duplicate keys fail" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do printf '%s\n' "networkTimeout=10000\\" 'distributionUrl=x' >>"$(props "${t}" "${d}")"; done
check "a continuation line fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do echo 'distributionUrl:https\://example.invalid/x-bin.zip' >>"$(props "${t}" "${d}")"; done
check "a colon-separated duplicate key fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do
  printf '# comment\r%s\n' 'distributionUrl=https\://example.invalid/gradle-9.9.3-bin.zip' \
    "distributionSha256Sum=${OTHER_SUM}" >>"$(props "${t}" "${d}")"
done
check "keys hidden after a carriage return in a comment fail" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do
  f="$(props "${t}" "${d}")"
  # 256 KiB of comments, then a NUL in a comment and escaped duplicate keys (grep would treat the file as binary).
  for _ in $(seq 4096); do printf '# %061d\n' 0 >>"${f}"; done
  printf '# nul\0\n%s\n' 'distribution\u0055rl=https\://example.invalid/gradle-9.9.3-bin.zip' >>"${f}"
done
check "a late NUL byte followed by escaped keys fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do
  f="$(props "${t}" "${d}")"
  awk '{ printf "%s\r\n", $0 }' "${f}" >"${f}.crlf"
  mv "${f}.crlf" "${f}"
done
check "CRLF line ends fail" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do echo '! a Java-style comment' >>"$(props "${t}" "${d}")"; done
check "a ! comment line fails" 1 "${t}" --offline

t="$(fresh)"
for d in "${DIRS[@]}"; do edit 's/-bin\.zip/-all.zip/' "$(props "${t}" "${d}")"; done
check "an -all distribution fails" 1 "${t}" --offline

t="$(fresh)"
edit 's#https\\://services.gradle.org#https\\://example.com#' "$(props "${t}" .)"
check "a distribution outside services.gradle.org fails" 1 "${t}" --offline

t="$(fresh)"
edit 's/9\.9\.3/9.9.2/' "$(props "${t}" samples/whisper-only-minimal)"
check "a sample on another Gradle version fails" 1 "${t}" --offline

t="$(fresh)"
edit "s/^distributionSha256Sum=.*/distributionSha256Sum=${OTHER_SUM}/" "$(props "${t}" samples/whisper-only-minimal)"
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
