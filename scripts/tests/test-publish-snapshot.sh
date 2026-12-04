#!/usr/bin/env bash
# Tests for the iOS xcframework side of the nightly snapshots (issue #235) without macOS, Maven or GitHub:
#   - scripts/ci/package-xcframeworks.sh with a stub `ditto`: four zips and a SHA256SUMS that `shasum -c` accepts;
#   - scripts/ci/publish-snapshot.sh properties: the timestamped kggml-bom version from a local maven-metadata.xml;
#   - publish-snapshot.sh prerelease / retire against a stub `gh` that records every write: a new pre-release, an
#     existing one updated in place (tag moved, stale asset deleted), an immutable one refused before any change, a
#     released line skipped (its stale pre-release retired), older snapshot lines deleted, never a v* release
#     touched; a checksum mismatch, a malformed snapshot.properties or a GitHub API error fail before or instead of
#     any write.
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

# A throwaway repository holding copies of the scripts and its own VERSION_NAME.
repo="${WORK}/repo"
mkdir -p "${repo}/scripts/ci"
cp "${REPO_ROOT}/scripts/ci/publish-snapshot.sh" "${REPO_ROOT}/scripts/ci/package-xcframeworks.sh" "${repo}/scripts/ci/"
printf 'GROUP=com.donfuldauer\nVERSION_NAME=0.3.0-SNAPSHOT\n' >"${repo}/gradle.properties"
git init -q "${repo}"
git -C "${repo}" add -A
git -C "${repo}" -c user.name=t -c user.email=t@example.invalid commit -q -m init
commit="$(git -C "${repo}" rev-parse HEAD)"

# Stub tools on PATH: ditto (macOS only) and gh.
bin="${WORK}/bin"
mkdir -p "${bin}"
cat >"${bin}/ditto" <<'SH'
#!/usr/bin/env bash
# ditto -c -k --keepParent <src> <zip>
[[ "$1 $2 $3" == "-c -k --keepParent" ]] || { echo "unexpected ditto args: $*" >&2; exit 2; }
printf 'zip of %s\n' "$4" >"$5"
SH
cat >"${bin}/gh" <<'SH'
#!/usr/bin/env bash
# Fake gh. State in ${FAKE_GH}: release-<tag> (JSON of an existing release), tag-<tag> (an existing tag),
# releases.json (page 1 of the release list), assets (asset names of the existing release), fail (every call fails).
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
    */releases\?per_page=100\&page=1) cat "${state}/releases.json" 2>/dev/null || echo '[]' ;;
    */releases\?per_page=100\&page=2) [[ -f "${state}/fail-page2" ]] && { echo "gh: Bad Gateway (HTTP 502)" >&2; exit 1; }; echo '[]' ;;
    */releases\?per_page=100\&page=*) echo '[]' ;;
    */assets\?per_page=100) cat "${state}/assets" 2>/dev/null || true ;;
    *) echo "fake gh: unexpected GET ${path}" >&2; exit 2 ;;
  esac
fi
exit 0
SH
chmod +x "${bin}/ditto" "${bin}/gh"
export PATH="${bin}:${PATH}"
export GITHUB_REPOSITORY=owner/kggml

# --- package-xcframeworks.sh ------------------------------------------------------------------------------------
src="${WORK}/native-ios"
for fw in GgmlRuntime KggmlWhisper KggmlLlama KggmlDiffusion; do mkdir -p "${src}/${fw}.xcframework"; done
out="${WORK}/out"
mkdir -p "${out}"
echo stale >"${out}/Old.xcframework.zip"
echo keep >"${out}/Package.swift"
if "${repo}/scripts/ci/package-xcframeworks.sh" --src "${src}" --out "${out}" >"${WORK}/log" 2>&1 \
  && (cd "${out}" && shasum -a 256 --check --strict SHA256SUMS >/dev/null) \
  && [[ "$(wc -l <"${out}/SHA256SUMS")" -eq 4 && ! -e "${out}/Old.xcframework.zip" && -f "${out}/Package.swift" ]] \
  && grep -q "zip of KggmlLlama.xcframework" "${out}/KggmlLlama.xcframework.zip"; then
  ok "package-xcframeworks: four zips, SHA256SUMS checks, stale zips replaced, other files kept"
else
  ko "package-xcframeworks: $(cat "${WORK}/log")"
fi
rm -rf "${src}/KggmlDiffusion.xcframework"
if "${repo}/scripts/ci/package-xcframeworks.sh" --src "${src}" --out "${WORK}/out2" >"${WORK}/log" 2>&1; then
  ko "package-xcframeworks: a missing xcframework must fail"
else
  ok "package-xcframeworks: a missing xcframework fails"
fi

# --- properties ---------------------------------------------------------------------------------------------------
meta_dir="${repo}/build/kggml-staging-repo/com/donfuldauer/kggml-bom/0.3.0-SNAPSHOT"
mkdir -p "${meta_dir}"
cat >"${meta_dir}/maven-metadata.xml" <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<metadata modelVersion="1.1.0">
  <groupId>com.donfuldauer</groupId>
  <artifactId>kggml-bom</artifactId>
  <version>0.3.0-SNAPSHOT</version>
  <versioning>
    <snapshot>
      <timestamp>20261204.151432</timestamp>
      <buildNumber>7</buildNumber>
    </snapshot>
    <lastUpdated>20261204151432</lastUpdated>
  </versioning>
</metadata>
XML
props="${out}/snapshot.properties"
if "${repo}/scripts/ci/publish-snapshot.sh" properties "${props}" --dry-run >"${WORK}/log" 2>&1 \
  && grep -qx "version=0.3.0-20261204.151432-7" "${props}" && grep -qx "baseVersion=0.3.0-SNAPSHOT" "${props}" \
  && grep -qx "commit=${commit}" "${props}"; then
  ok "properties: timestamped version, base version and commit from the staging repository"
else
  ko "properties: $(cat "${WORK}/log" "${props}" 2>/dev/null)"
fi
if KGGML_SNAPSHOTS_URL="file://${repo}/build/kggml-staging-repo" \
  "${repo}/scripts/ci/publish-snapshot.sh" properties "${WORK}/p2" >/dev/null 2>&1 \
  && grep -qx "version=0.3.0-20261204.151432-7" "${WORK}/p2"; then
  ok "properties: KGGML_SNAPSHOTS_URL repository"
else
  ko "properties: KGGML_SNAPSHOTS_URL repository"
fi
sed -i.bak '/<buildNumber>/d' "${meta_dir}/maven-metadata.xml"
if "${repo}/scripts/ci/publish-snapshot.sh" properties "${WORK}/p3" --dry-run >/dev/null 2>&1; then
  ko "properties: metadata without a buildNumber must fail"
else
  ok "properties: metadata without a buildNumber fails"
fi

# --- prerelease / retire --------------------------------------------------------------------------------------------
# run_pre <name>: fresh fake gh state; the caller seeds it through the `seed` function.
writes() { grep -E '^(api -X|release )' "${FAKE_GH}/log" || true; }
new_state() {
  export FAKE_GH="${WORK}/gh-$1"
  rm -rf "${FAKE_GH}"
  mkdir -p "${FAKE_GH}"
  : >"${FAKE_GH}/log"
}
prerelease() { "${repo}/scripts/ci/publish-snapshot.sh" prerelease "${out}" >"${WORK}/log" 2>&1; }

new_state create
echo '[{"tag_name":"snapshot-0.2.0","prerelease":true},{"tag_name":"v0.2.0","prerelease":false},
  {"tag_name":"snapshot-0.3.0","prerelease":true}]' >"${FAKE_GH}/releases.json"
printf '{"id": 41}\n' >"${FAKE_GH}/release-snapshot-0.2.0"
touch "${FAKE_GH}/tag-snapshot-0.2.0"
if prerelease; then
  w="$(writes)"
  if grep -q "^api -X POST repos/owner/kggml/git/refs -f ref=refs/tags/snapshot-0.3.0 -f sha=${commit}" <<<"${w}" \
    && grep -q '^release create snapshot-0.3.0 .*GgmlRuntime.xcframework.zip.*SHA256SUMS .*snapshot.properties --verify-tag --prerelease --latest=false' <<<"${w}" \
    && grep -q '^api -X DELETE repos/owner/kggml/releases/41' <<<"${w}" \
    && grep -q '^api -X DELETE repos/owner/kggml/git/refs/tags/snapshot-0.2.0' <<<"${w}" \
    && ! grep -q 'v0\.2\.0' <<<"${w}"; then
    ok "prerelease: new tag + pre-release (not latest), older line deleted, v* release untouched"
  else
    ko "prerelease create: ${w}"
  fi
else
  ko "prerelease create failed: $(cat "${WORK}/log")"
fi

new_state update
printf '{"id": 77, "immutable": false}\n' >"${FAKE_GH}/release-snapshot-0.3.0"
touch "${FAKE_GH}/tag-snapshot-0.3.0"
printf '%s\n' GgmlRuntime.xcframework.zip SHA256SUMS snapshot.properties stale.zip >"${FAKE_GH}/assets"
if prerelease; then
  w="$(writes)"
  if grep -q "^api -X PATCH repos/owner/kggml/git/refs/tags/snapshot-0.3.0 -f sha=${commit} -F force=true" <<<"${w}" \
    && grep -q '^api -X PATCH repos/owner/kggml/releases/77 .*-F prerelease=true .*-f make_latest=false' <<<"${w}" \
    && grep -q '^release upload snapshot-0.3.0 .*--clobber' <<<"${w}" \
    && grep -q '^release delete-asset snapshot-0.3.0 stale.zip' <<<"${w}" \
    && [[ "$(grep -c '^release delete-asset' <<<"${w}")" -eq 1 ]] \
    && ! grep -q '^release create\|DELETE' <<<"${w}"; then
    ok "prerelease: existing pre-release updated in place (tag moved, assets replaced, stale asset deleted)"
  else
    ko "prerelease update: ${w}"
  fi
else
  ko "prerelease update failed: $(cat "${WORK}/log")"
fi

new_state immutable
printf '{"id": 88, "immutable": true}\n' >"${FAKE_GH}/release-snapshot-0.3.0"
touch "${FAKE_GH}/tag-snapshot-0.3.0"
if prerelease; then
  ko "prerelease: an immutable pre-release must fail"
elif [[ -z "$(writes)" ]] && grep -q "immutable" "${WORK}/log"; then
  ok "prerelease: an immutable pre-release fails before any change (its tag could never be used again)"
else
  ko "prerelease immutable: $(writes)"
fi

new_state released
printf '{"id": 90}\n' >"${FAKE_GH}/release-v0.3.0"
printf '{"id": 91}\n' >"${FAKE_GH}/release-snapshot-0.3.0"
touch "${FAKE_GH}/tag-snapshot-0.3.0"
if prerelease; then
  w="$(writes)"
  if [[ "${w}" == $'api -X DELETE repos/owner/kggml/releases/91\napi -X DELETE repos/owner/kggml/git/refs/tags/snapshot-0.3.0' ]]; then
    ok "prerelease: a line already released gets no pre-release (a stale one is retired)"
  else
    ko "prerelease released line: ${w}"
  fi
else
  ko "prerelease released line failed: $(cat "${WORK}/log")"
fi

new_state released-others
# This line (0.3.0) and 0.2.0 are released; 0.4.0 (main's next line) is not: a replaced retire of 0.2.0 is redone,
# 0.4.0 is kept.
printf '{"id": 90}\n' >"${FAKE_GH}/release-v0.3.0"
printf '{"id": 80}\n' >"${FAKE_GH}/release-v0.2.0"
printf '{"id": 91}\n' >"${FAKE_GH}/release-snapshot-0.3.0"
printf '{"id": 81}\n' >"${FAKE_GH}/release-snapshot-0.2.0"
printf '{"id": 92}\n' >"${FAKE_GH}/release-snapshot-0.4.0"
touch "${FAKE_GH}/tag-snapshot-0.3.0" "${FAKE_GH}/tag-snapshot-0.2.0" "${FAKE_GH}/tag-snapshot-0.4.0"
echo '[{"tag_name":"snapshot-0.4.0","prerelease":true},{"tag_name":"snapshot-0.3.0","prerelease":true},
  {"tag_name":"v0.3.0","prerelease":false},{"tag_name":"snapshot-0.2.0","prerelease":true}]' >"${FAKE_GH}/releases.json"
if prerelease; then
  w="$(writes)"
  if grep -q 'releases/81$' <<<"${w}" && grep -q 'tags/snapshot-0.2.0$' <<<"${w}" \
    && grep -q 'releases/91$' <<<"${w}" && grep -q 'tags/snapshot-0.3.0$' <<<"${w}" \
    && ! grep -q '92\|snapshot-0.4.0\|release create\|POST' <<<"${w}"; then
    ok "prerelease: a released line retires every released line's pre-release, keeps an unreleased line's"
  else
    ko "prerelease released (other lines): ${w}"
  fi
else
  ko "prerelease released (other lines) failed: $(cat "${WORK}/log")"
fi

for case in update released; do
  new_state "page2-${case}"
  touch "${FAKE_GH}/fail-page2"
  echo '[{"tag_name":"snapshot-0.2.0","prerelease":true}]' >"${FAKE_GH}/releases.json"
  printf '{"id": 81}\n' >"${FAKE_GH}/release-snapshot-0.2.0"
  touch "${FAKE_GH}/tag-snapshot-0.2.0"
  [[ "${case}" == released ]] && printf '{"id": 90}\n' >"${FAKE_GH}/release-v0.3.0"
  if prerelease; then
    ko "prerelease (${case}): a failed page of the release list must fail the command"
  elif ! grep -q 'DELETE' <<<"$(writes)"; then
    ok "prerelease (${case}): a failed page of the release list fails before any deletion"
  else
    ko "prerelease (${case}) deleted from a partial list: $(writes)"
  fi
done

new_state apierror
touch "${FAKE_GH}/fail"
if prerelease; then ko "prerelease: a GitHub API error must fail"; else ok "prerelease: a GitHub API error fails"; fi

new_state checksum
cp "${out}/KggmlWhisper.xcframework.zip" "${WORK}/whisper.bak"
echo tampered >>"${out}/KggmlWhisper.xcframework.zip"
if prerelease || [[ -s "${FAKE_GH}/log" ]]; then
  ko "prerelease: a zip that does not match SHA256SUMS must fail before any gh call"
else
  ok "prerelease: a checksum mismatch fails before any gh call"
fi
cp "${WORK}/whisper.bak" "${out}/KggmlWhisper.xcframework.zip"

new_state badprops
cp "${props}" "${WORK}/props.bak"
sed -i.bak 's/^version=.*/version=0.2.0-20261204.151432-7/' "${props}"
if prerelease || [[ -s "${FAKE_GH}/log" ]]; then
  ko "prerelease: a version of another line must fail before any gh call"
else
  ok "prerelease: a version of another line fails before any gh call"
fi
cp "${WORK}/props.bak" "${props}"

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

# --- workflows ------------------------------------------------------------------------------------------------------
# snapshot.yml's prerelease job checks for v<line> and publishes in one step; post-release.yml's retire-snapshot job
# retires after the GitHub release is published. Only a shared concurrency group keeps a nightly from publishing
# between the two, so both jobs must declare it.
job_group() { # <workflow> <job>: the concurrency group of that job
  awk -v job="  $2:" '
    $0 == job { in_job = 1; next }
    in_job && /^  [A-Za-z0-9_-]+:$/ { exit }
    in_job && /^ +group: / { sub(/^ +group: /, ""); print; exit }
  ' "${REPO_ROOT}/.github/workflows/$1"
}
snapshot_group="$(job_group snapshot.yml prerelease)"
retire_group="$(job_group post-release.yml retire-snapshot)"
if [[ -n "${snapshot_group}" && "${snapshot_group}" == "${retire_group}" ]] \
  && grep -q 'publish-snapshot.sh retire' "${REPO_ROOT}/.github/workflows/post-release.yml"; then
  ok "workflows: prerelease and retire-snapshot share the concurrency group ${snapshot_group}"
else
  ko "workflows: prerelease (${snapshot_group:-none}) and retire-snapshot (${retire_group:-none}) must share a group"
fi

echo "publish-snapshot tests: ${passed} passed, ${failed} failed"
((failed == 0))
