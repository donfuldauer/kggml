#!/usr/bin/env bash
# Verifies the repository's Gradle wrappers (#263): the root build's and both samples'.
#
# Offline (always):
#   - each gradle/wrapper/gradle-wrapper.properties names a Gradle `-bin` distribution and pins its
#     `distributionSha256Sum` (so the wrapper checksum-verifies the distribution it downloads);
#   - all three wrappers use the same distribution, the same checksum and byte-identical gradle-wrapper.jar files.
# Online (unless --offline):
#   - each gradle-wrapper.jar's SHA-256 is the one Gradle publishes for that version
#     (<base>/gradle-<version>-wrapper.jar.sha256);
#   - distributionSha256Sum is the one Gradle publishes for the distribution (<distributionUrl>.sha256).
#
# CI runs this next to gradle/actions/wrapper-validation (repo-hygiene.yml job `wrapper-validation`, every ready PR);
# ./scripts/ci-local.sh runs it in its `parity` step. Updating the wrapper (update-dependencies skill): regenerate it
# with `./gradlew wrapper --gradle-version <V> --distribution-type bin --gradle-distribution-sha256-sum <SUM>` and copy
# gradle/wrapper/ to both samples.
#
# Usage: scripts/ci/verify-gradle-wrappers.sh [--offline] [--root <dir>]
#   KGGML_GRADLE_DISTRIBUTIONS_URL overrides the checksum base URL (default https://services.gradle.org/distributions;
#   the tests use a file:// URL).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
offline=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --offline) offline=1 ;;
    --root)
      root="${2:?--root needs a directory}"
      shift
      ;;
    -h | --help)
      sed -n '2,21p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done
base_url="${KGGML_GRADLE_DISTRIBUTIONS_URL:-https://services.gradle.org/distributions}"

wrappers=(. samples/kggml-showcase samples/whisper-only-minimal)
errors=0
fail() {
  echo "verify-gradle-wrappers: $*" >&2
  errors=$((errors + 1))
}

# prop <file> <key>: the value of a .properties key, with the `\:` escapes removed.
prop() { sed -n "s/^$2=//p" "$1" | tail -n 1 | sed 's/\\:/:/g'; }

# fetch_sum <url>: the first field of a published .sha256 file.
fetch_sum() {
  local out
  out="$(curl -fsSL --retry 3 --retry-delay 2 "$1")" || return 1
  out="${out%%[[:space:]]*}"
  [[ "${out}" =~ ^[0-9a-f]{64}$ ]] || return 1
  printf '%s\n' "${out}"
}

ref_url="" ref_sum="" ref_jar=""
for dir in "${wrappers[@]}"; do
  props="${root}/${dir}/gradle/wrapper/gradle-wrapper.properties"
  jar="${root}/${dir}/gradle/wrapper/gradle-wrapper.jar"
  name="${dir#./}/gradle/wrapper"
  name="${name#./}"
  if [[ ! -f "${props}" || ! -f "${jar}" ]]; then
    fail "${name}: gradle-wrapper.properties or gradle-wrapper.jar is missing"
    continue
  fi
  url="$(prop "${props}" distributionUrl)"
  sum="$(prop "${props}" distributionSha256Sum)"
  jar_sum="$(sha256sum "${jar}" | cut -d' ' -f1)"
  if [[ ! "${url}" =~ ^https://services\.gradle\.org/distributions/gradle-([0-9][0-9A-Za-z.-]*)-bin\.zip$ ]]; then
    fail "${name}: distributionUrl '${url}' is not a Gradle -bin distribution on services.gradle.org"
    continue
  fi
  version="${BASH_REMATCH[1]}"
  if [[ ! "${sum}" =~ ^[0-9a-f]{64}$ ]]; then
    fail "${name}: distributionSha256Sum is missing or not a SHA-256 (add the one of ${url}.sha256)"
  fi
  if [[ -z "${ref_url}" ]]; then
    ref_url="${url}" ref_sum="${sum}" ref_jar="${jar_sum}"
  else
    [[ "${url}" == "${ref_url}" ]] || fail "${name}: distributionUrl ${url} differs from the root build's ${ref_url}"
    [[ "${sum}" == "${ref_sum}" ]] || fail "${name}: distributionSha256Sum differs from the root build's"
    [[ "${jar_sum}" == "${ref_jar}" ]] || fail "${name}: gradle-wrapper.jar differs from the root build's"
  fi
  if [[ ${offline} -eq 0 ]]; then
    if ! published_jar="$(fetch_sum "${base_url}/gradle-${version}-wrapper.jar.sha256")"; then
      fail "${name}: cannot read the published wrapper jar checksum for Gradle ${version}"
    elif [[ "${jar_sum}" != "${published_jar}" ]]; then
      fail "${name}: gradle-wrapper.jar SHA-256 ${jar_sum} is not Gradle ${version}'s published ${published_jar}"
    fi
    if ! published_dist="$(fetch_sum "${base_url}/gradle-${version}-bin.zip.sha256")"; then
      fail "${name}: cannot read the published distribution checksum for Gradle ${version}"
    elif [[ "${sum}" != "${published_dist}" ]]; then
      fail "${name}: distributionSha256Sum is not Gradle ${version}'s published ${published_dist}"
    fi
  fi
done

if [[ ${errors} -gt 0 ]]; then
  echo "verify-gradle-wrappers: ${errors} problem(s)" >&2
  exit 1
fi
mode="checksums verified against ${base_url}"
[[ ${offline} -eq 1 ]] && mode="offline: consistency only"
echo "verify-gradle-wrappers: ${#wrappers[@]} wrappers OK (${ref_url##*/}; ${mode})"
