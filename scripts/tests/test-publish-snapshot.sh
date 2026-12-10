#!/usr/bin/env bash
# Tests for scripts/ci/publish-snapshot.sh and the snapshot workflows without Maven or GitHub:
#   - version: a -SNAPSHOT exits 0, a release version 3, anything else fails;
#   - retire against a stub `gh` that records every write: the pre-release snapshot-<version> and its tag are deleted,
#     nothing is written for a line without one, a malformed version is rejected;
#   - the removed iOS xcframework pre-release (issue #285): publish-snapshot.sh has no `prerelease` / `properties`
#     command, snapshot.yml has no `prerelease` job and uploads the published marker from its publish job, and
#     post-release.yml still retires an earlier nightly's pre-release.
#
# Usage: scripts/tests/test-publish-snapshot.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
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

# A throwaway repository holding a copy of the script and its own VERSION_NAME.
repo="${WORK}/repo"
mkdir -p "${repo}/scripts/ci"
cp "${REPO_ROOT}/scripts/ci/publish-snapshot.sh" "${repo}/scripts/ci/"
printf 'GROUP=com.donfuldauer\nVERSION_NAME=0.3.0-SNAPSHOT\n' >"${repo}/gradle.properties"
git init -q "${repo}"
git -C "${repo}" add -A
git -C "${repo}" -c user.name=t -c user.email=t@example.invalid commit -q -m init

# Stub gh on PATH.
bin="${WORK}/bin"
mkdir -p "${bin}"
cat >"${bin}/gh" <<'SH'
#!/usr/bin/env bash
# Fake gh. State in ${FAKE_GH}: release-<tag> (JSON of an existing release), tag-<tag> (an existing tag),
# fail (every call fails).
# Every call is appended to ${FAKE_GH}/log.
state="${FAKE_GH:?}"
args="$*"
echo "${args//$'\n'/ }" >>"${state}/log"
[[ -f "${state}/fail" ]] && { echo "gh: Server Error (HTTP 500)" >&2; exit 1; }
not_found() { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }
if [[ "$1" == api && "$2" != -X ]]; then
  path="$2"
  case "${path}" in
    */releases/tags/*) f="${state}/release-${path##*/}"; [[ -f "${f}" ]] && cat "${f}" || not_found ;;
    */git/ref/tags/*) [[ -f "${state}/tag-${path##*/}" ]] && echo '{}' || not_found ;;
    *) echo "fake gh: unexpected GET ${path}" >&2; exit 2 ;;
  esac
fi
exit 0
SH
chmod +x "${bin}/gh"
export PATH="${bin}:${PATH}"
export GITHUB_REPOSITORY=owner/kggml

# --- version ------------------------------------------------------------------------------------------------------
if [[ "$("${repo}/scripts/ci/publish-snapshot.sh" version)" == 0.3.0-SNAPSHOT ]]; then
  ok "version: a -SNAPSHOT prints it and exits 0"
else
  ko "version: a -SNAPSHOT"
fi
printf 'GROUP=com.donfuldauer\nVERSION_NAME=0.3.0\n' >"${repo}/gradle.properties"
rc=0
"${repo}/scripts/ci/publish-snapshot.sh" version >/dev/null || rc=$?
if ((rc == 3)); then ok "version: a release version exits 3"; else ko "version: a release version exited ${rc}"; fi
printf 'GROUP=com.donfuldauer\nVERSION_NAME=0.3\n' >"${repo}/gradle.properties"
rc=0
"${repo}/scripts/ci/publish-snapshot.sh" version >/dev/null 2>&1 || rc=$?
if ((rc == 1)); then ok "version: a malformed version fails"; else ko "version: a malformed version exited ${rc}"; fi
printf 'GROUP=com.donfuldauer\nVERSION_NAME=0.3.0-SNAPSHOT\n' >"${repo}/gradle.properties"

# --- retire ---------------------------------------------------------------------------------------------------------
writes() { grep -E '^(api -X|release )' "${FAKE_GH}/log" || true; }
new_state() {
  export FAKE_GH="${WORK}/gh-$1"
  rm -rf "${FAKE_GH}"
  mkdir -p "${FAKE_GH}"
  : >"${FAKE_GH}/log"
}

new_state retire
printf '{"id": 5}\n' >"${FAKE_GH}/release-snapshot-0.2.0"
touch "${FAKE_GH}/tag-snapshot-0.2.0"
if "${repo}/scripts/ci/publish-snapshot.sh" retire 0.2.0 >"${WORK}/log" 2>&1 \
  && [[ "$(writes)" == $'api -X DELETE repos/owner/kggml/releases/5\napi -X DELETE repos/owner/kggml/git/refs/tags/snapshot-0.2.0' ]]; then
  ok "retire: deletes the pre-release and its tag"
else
  ko "retire: $(cat "${WORK}/log") / $(writes)"
fi
new_state retire-none
if "${repo}/scripts/ci/publish-snapshot.sh" retire 0.1.2 >/dev/null 2>&1 && [[ -z "$(writes)" ]]; then
  ok "retire: nothing to delete for a line without a pre-release"
else
  ko "retire: a line without a pre-release"
fi
if "${repo}/scripts/ci/publish-snapshot.sh" retire v0.2.0 >/dev/null 2>&1; then
  ko "retire: 'v0.2.0' must be rejected"
else
  ok "retire: rejects anything but MAJOR.MINOR.PATCH"
fi

new_state apierror
touch "${FAKE_GH}/fail"
if "${repo}/scripts/ci/publish-snapshot.sh" retire 0.2.0 >/dev/null 2>&1; then
  ko "retire: a GitHub API error must fail"
else
  ok "retire: a GitHub API error fails"
fi

# --- the removed xcframework pre-release (issue #285) ------------------------------------------------------------------
for command in prerelease properties; do
  if "${repo}/scripts/ci/publish-snapshot.sh" "${command}" "${WORK}/x" >/dev/null 2>&1; then
    ko "publish-snapshot.sh ${command} must no longer exist"
  else
    ok "publish-snapshot.sh has no ${command} command"
  fi
done
# job_lines <workflow> <job>: the lines of that job (until the next job).
job_lines() {
  awk -v job="  $2:" '
    $0 == job { in_job = 1; next }
    in_job && /^  [A-Za-z0-9_-]+:$/ { exit }
    in_job { print }
  ' "${REPO_ROOT}/.github/workflows/$1"
}
if [[ -z "$(job_lines snapshot.yml prerelease)" ]] \
  && ! grep -qi 'xcframework.zip\|package-xcframeworks\|snapshot-ios' "${REPO_ROOT}/.github/workflows/snapshot.yml"; then
  ok "snapshot.yml: no prerelease job and no xcframework artifact"
else
  ko "snapshot.yml still has the xcframework pre-release"
fi
if job_lines snapshot.yml publish | grep -q 'name: snapshot-published-'; then
  ok "snapshot.yml: the publish job uploads the published marker"
else
  ko "snapshot.yml: the publish job must upload the snapshot-published-<version>-<sha> marker"
fi
if job_lines post-release.yml retire-snapshot | grep -q 'publish-snapshot.sh retire'; then
  ok "post-release.yml: retire-snapshot deletes an earlier nightly's pre-release"
else
  ko "post-release.yml: retire-snapshot must run publish-snapshot.sh retire"
fi

echo "publish-snapshot tests: ${passed} passed, ${failed} failed"
((failed == 0))
