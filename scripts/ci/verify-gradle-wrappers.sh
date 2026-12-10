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
# CI runs this next to gradle/actions/wrapper-validation (gradle-wrapper-validation.yml: every ready PR through
# repo-hygiene.yml job `wrapper-validation`, every push to main and weekly before Scorecard, #355);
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

# prop <file> <key>: the value of a .properties key, with the `\:` escapes removed. The key must appear exactly once,
# spelled `key=value` (no whitespace or `:` separator), so the value checked here is the one Gradle reads; otherwise it
# prints nothing and returns 1.
prop() {
  local lines
  lines="$(LC_ALL=C grep -aE "^[[:space:]]*$2([[:space:]]|[=:]|\$)" "$1" || true)"
  [[ -n "${lines}" && "${lines}" != *$'\n'* && "${lines}" == "$2="* ]] || return 1
  printf '%s\n' "${lines#"$2="}" | sed 's/\\:/:/g'
}

# plain_properties <file>: every line is blank, a `#` comment, or `key=value` with a plain key ([A-Za-z0-9._-]) and no
# trailing backslash, and the file holds only printable ASCII and line feeds. java.util.Properties also accepts escaped
# keys (`distribution\u0055rl`), `:` or whitespace separators, continuation lines and a lone carriage return or form
# feed as a line end (which would end a `#` comment); rejecting those makes the simple reading in prop() the one Gradle
# sees.
plain_properties() {
  local bad
  # tr, not grep: GNU grep treats a file with a NUL byte as binary and can stop matching lines after it.
  if [[ "$(LC_ALL=C tr -d ' -~\n' <"$1" | wc -c)" -ne 0 ]]; then
    echo "    a byte other than printable ASCII or a line feed (e.g. a carriage return or NUL)" >&2
    return 1
  fi
  bad="$(LC_ALL=C grep -anvE '^(#.*|[A-Za-z0-9._-]+=([^\\]|\\.)*|)$' "$1" || true)"
  [[ -z "${bad}" ]] && return 0
  printf '%s\n' "${bad}" | sed 's/^/    line /' >&2
  return 1
}

# sha256 <file>: the file's SHA-256 (sha256sum, or shasum -a 256 on macOS).
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    echo "verify-gradle-wrappers: neither sha256sum nor shasum is installed" >&2
    return 1
  fi
}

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
  if ! plain_properties "${props}"; then
    fail "${name}: gradle-wrapper.properties may only hold \`#\` comments and plain key=value lines in printable ASCII with LF line ends (no escaped keys, \`:\` or whitespace separators, continuation lines or carriage returns)"
    continue
  fi
  if ! url="$(prop "${props}" distributionUrl)"; then
    fail "${name}: distributionUrl must be set exactly once, as distributionUrl=<url>"
    continue
  fi
  sum="$(prop "${props}" distributionSha256Sum)" || sum=""
  jar_sum="$(sha256 "${jar}")" || exit 1
  if [[ ! "${url}" =~ ^https://services\.gradle\.org/distributions/gradle-([0-9][0-9A-Za-z.-]*)-bin\.zip$ ]]; then
    fail "${name}: distributionUrl '${url}' is not a Gradle -bin distribution on services.gradle.org"
    continue
  fi
  version="${BASH_REMATCH[1]}"
  if [[ ! "${sum}" =~ ^[0-9a-f]{64}$ ]]; then
    fail "${name}: distributionSha256Sum must be set exactly once, as distributionSha256Sum=<SHA-256 of ${url}.sha256>"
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
