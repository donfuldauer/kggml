#!/usr/bin/env bash
# Tests for scripts/ci/api-docs.sh (the versioned API reference of api-docs.yml) without Gradle or GitHub: a throwaway
# repository with release tags, a stub scripts/ci/verify-api-docs.sh standing in for Dokka (it writes a site that
# lists the older versions it was given) and a stub `gh` serving the older releases' kggml-api-docs-<version>.zip.
#   - older releases come from their archives (a release without one, a tag without a release, a newer release and a
#     non-release tag are left out); the site and the zip are written, the zip without older/; --upload attaches it;
#   - every site (the one built and each older release's) gets the Kggml branding files;
#   - the init script is passed only to a build that does not read kggml.dokkaOlderVersionsDir itself;
#   - a GitHub API error, an archive of the wrong version, a checkout that is not the tag, a VERSION_NAME that is not
#     the tag's, a malformed tag and a site without the version dropdown fail.
#
# Usage: scripts/tests/test-api-docs.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="${REPO_ROOT}/scripts/ci/api-docs.sh"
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
check() { # check <description> <command...>
  local description="$1"
  shift
  if "$@"; then ok "${description}"; else ko "${description}"; fi
}

# Archives of older releases, as api-docs.sh writes them: the site's files, version.json at the root.
archive() { # archive <version> <zip>
  local dir="${WORK}/archive-$1"
  mkdir -p "${dir}"
  printf '{"version":"%s"}' "$1" >"${dir}/version.json"
  printf '<html>%s</html>\n' "$1" >"${dir}/index.html"
  (cd "${dir}" && zip -q -r "$2" .)
}
assets="${WORK}/assets"
mkdir -p "${assets}"
archive 0.2.0 "${assets}/kggml-api-docs-0.2.0.zip"
archive 0.2.1 "${assets}/kggml-api-docs-0.2.1.zip"
archive 9.9.9 "${assets}/wrong-version.zip"

# The throwaway repository: tags v0.1.0 (no API reference), v0.2.0, v0.2.1, v0.3.0 (the one built) and v0.4.0
# (newer: never listed), plus a non-release tag.
make_repo() { # make_repo <dir> <reads the property: true|false>
  local repo="$1"
  mkdir -p "${repo}/scripts/ci"
  cat >"${repo}/scripts/ci/verify-api-docs.sh" <<'SH'
#!/usr/bin/env bash
# Stub Dokka: records its arguments, writes build/dokka/html with a version label and, when older versions are
# given, a dropdown linking each and its copy under older/.
set -euo pipefail
printf '%s\n' "$@" >"${STUB_LOG:?}"
older=""
for arg in "$@"; do
  case "${arg}" in -Pkggml.dokkaOlderVersionsDir=*) older="${arg#*=}" ;; esac
done
version="$(sed -n 's/^VERSION_NAME=//p' gradle.properties)"
site=build/dokka/html
rm -rf "${site}" && mkdir -p "${site}"
printf '{"version":"%s"}' "${version}" >"${site}/version.json"
{
  echo '<div id="library-version">'
  if [[ -z "${STUB_NO_DROPDOWN:-}" && -n "${older}" && -n "$(ls -A "${older}")" ]]; then
    echo '<div class="versions-dropdown">'
    for dir in "${older}"/*/; do
      v="$(basename "${dir}")"
      mkdir -p "${site}/older/${v}" && cp -R "${dir}." "${site}/older/${v}/"
      echo "<a href=\"older/${v}/index.html\">${v}</a>"
    done
    echo '</div>'
  fi
  echo "${version}</div>"
} >"${site}/index.html"
SH
  chmod +x "${repo}/scripts/ci/verify-api-docs.sh"
  if [[ "$2" == true ]]; then
    echo 'providers.gradleProperty("kggml.dokkaOlderVersionsDir")' >"${repo}/build.gradle.kts"
  else
    echo 'dokka { }' >"${repo}/build.gradle.kts"
  fi
  git init -q "${repo}"
  local version
  for version in 0.1.0 0.2.0 0.2.1 0.4.0 0.3.0; do
    printf 'VERSION_NAME=%s\n' "${version}" >"${repo}/gradle.properties"
    git -C "${repo}" add -A
    git -C "${repo}" -c user.name=t -c user.email=t@example.invalid commit -q -m "${version}"
    git -C "${repo}" tag "v${version}"
  done
  git -C "${repo}" tag snapshot-0.3.0
}

# Stub gh. ${FAKE_GH}/fail: every call fails with HTTP 500; ${FAKE_GH}/wrong: v0.2.1's asset holds another version.
bin="${WORK}/bin"
mkdir -p "${bin}"
cat >"${bin}/gh" <<'SH'
#!/usr/bin/env bash
state="${FAKE_GH:?}"
echo "$*" >>"${state}/log"
[[ -f "${state}/fail" ]] && { echo "gh: Server Error (HTTP 500)" >&2; exit 1; }
not_found() { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }
if [[ "$1" == api && "$2" == repos/acme/kggml/releases/tags/* ]]; then
  case "${2##*/}" in
    v0.1.0) exit 0 ;;   # a release without the archive
    v0.2.0) echo 200 ;;
    v0.2.1) echo 201 ;;
    *) not_found ;;
  esac
elif [[ "$1 $2 $3" == "api -H Accept: application/octet-stream" ]]; then
  case "$4" in
    repos/acme/kggml/releases/assets/200) cat "${ASSETS:?}/kggml-api-docs-0.2.0.zip" ;;
    repos/acme/kggml/releases/assets/201)
      if [[ -f "${state}/wrong" ]]; then cat "${ASSETS}/wrong-version.zip"; else cat "${ASSETS}/kggml-api-docs-0.2.1.zip"; fi ;;
    *) not_found ;;
  esac
elif [[ "$1 $2" == "release upload" ]]; then
  exit 0
else
  echo "unexpected gh call: $*" >&2
  exit 2
fi
SH
chmod +x "${bin}/gh"
export PATH="${bin}:${PATH}" ASSETS="${assets}"

run() { # run <case> <api-docs.sh args...>; output in ${WORK}/<case>.out, exit status in ${status}
  local name="$1"
  shift
  export FAKE_GH="${WORK}/gh-${name}" STUB_LOG="${WORK}/${name}.args"
  mkdir -p "${FAKE_GH}"
  [[ -n "${GH_FAIL:-}" ]] && touch "${FAKE_GH}/fail"
  [[ -n "${GH_WRONG:-}" ]] && touch "${FAKE_GH}/wrong"
  set +e
  GITHUB_REPOSITORY=acme/kggml "${SCRIPT}" "$@" >"${WORK}/${name}.out" 2>&1
  status=$?
  set -e
}

echo "==> a release whose build reads kggml.dokkaOlderVersionsDir"
make_repo "${WORK}/new" true
run new --tag v0.3.0 --src "${WORK}/new" --out "${WORK}/new-out" --upload
check "exits 0" test "${status}" -eq 0
check "the site's root is 0.3.0" grep -q '"version":"0.3.0"' "${WORK}/new-out/site/version.json"
check "0.2.0 and 0.2.1 are under older/" test -f "${WORK}/new-out/site/older/0.2.0/index.html" -a \
  -f "${WORK}/new-out/site/older/0.2.1/index.html"
check "0.1.0 (no archive) and 0.4.0 (newer) are left out" test ! -e "${WORK}/new-out/site/older/0.1.0" -a \
  ! -e "${WORK}/new-out/site/older/0.4.0"
check "0.4.0 is never looked up" bash -c "! grep -q 'tags/v0.4.0' '${WORK}/gh-new/log'"
check "the site's logo stylesheet is this checkout's" cmp -s "${REPO_ROOT}/docs/api/styles/logo-styles.css" \
  "${WORK}/new-out/site/styles/logo-styles.css"
for branded in styles/logo-styles.css images/logo-icon.svg images/kggml-icon-dark.svg images/kggml-social.png; do
  check "the site has ${branded}" test -f "${WORK}/new-out/site/${branded}"
  check "0.2.0's site has ${branded}" test -f "${WORK}/new-out/site/older/0.2.0/${branded}"
done
check "the build gets the older versions" grep -qx -- "-Pkggml.dokkaOlderVersionsDir=${WORK}/new-out/older" "${WORK}/new.args"
check "no init script" bash -c "! grep -q -- '--init-script' '${WORK}/new.args'"
check "the archive holds the site" bash -c "unzip -l '${WORK}/new-out/kggml-api-docs-0.3.0.zip' | grep -q ' version.json$'"
check "the archive leaves out older/" bash -c "! unzip -l '${WORK}/new-out/kggml-api-docs-0.3.0.zip' | grep -q ' older/'"
check "--upload attaches it to v0.3.0" grep -q "^release upload v0.3.0 ${WORK}/new-out/kggml-api-docs-0.3.0.zip --repo acme/kggml --clobber$" "${WORK}/gh-new/log"

echo "==> a release tagged before the build configured versions (0.2.0)"
make_repo "${WORK}/old" false
run old --tag v0.3.0 --src "${WORK}/old" --out "${WORK}/old-out"
check "exits 0" test "${status}" -eq 0
check "the build gets the init script" grep -qx -- "${REPO_ROOT}/scripts/ci/dokka-versioning.init.gradle" "${WORK}/old.args"
check "no upload without --upload" bash -c "! grep -q '^release upload' '${WORK}/gh-old/log'"

echo "==> the oldest release with an API reference (no older versions)"
git -C "${WORK}/new" checkout -q v0.2.0
run first --tag v0.2.0 --src "${WORK}/new" --out "${WORK}/first-out"
check "exits 0" test "${status}" -eq 0
check "no older/" test ! -e "${WORK}/first-out/site/older"
git -C "${WORK}/new" checkout -q v0.3.0

echo "==> failures"
GH_FAIL=1 run gh-error --tag v0.3.0 --src "${WORK}/new" --out "${WORK}/x"
check "a GitHub API error fails" test "${status}" -ne 0
GH_WRONG=1 run wrong --tag v0.3.0 --src "${WORK}/new" --out "${WORK}/x"
check "an archive of another version fails" grep -q "version.json names '9.9.9', expected 0.2.1" "${WORK}/wrong.out"
run not-tag --tag v0.2.1 --src "${WORK}/new" --out "${WORK}/x"
check "a checkout that is not the tag fails" grep -q "not v0.2.1" "${WORK}/not-tag.out"
git -C "${WORK}/new" tag v0.3.1 v0.3.0
run version --tag v0.3.1 --src "${WORK}/new" --out "${WORK}/x"
check "a VERSION_NAME that is not the tag's fails" grep -q "VERSION_NAME=0.3.0, expected 0.3.1" "${WORK}/version.out"
run bad-tag --tag snapshot-0.3.0 --src "${WORK}/new" --out "${WORK}/x"
check "a malformed tag exits 2" test "${status}" -eq 2
STUB_NO_DROPDOWN=1 run no-dropdown --tag v0.3.0 --src "${WORK}/new" --out "${WORK}/x"
check "a site without the version dropdown fails" grep -q "has no version dropdown" "${WORK}/no-dropdown.out"

echo
echo "${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
