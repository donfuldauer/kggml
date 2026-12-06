#!/usr/bin/env bash
# Builds the versioned API reference of one release for GitHub Pages (.github/workflows/api-docs.yml,
# docs/RELEASING.md, "API reference").
#
# The site's root documents the release <tag> (its version shown next to the name, the default of the version
# dropdown); every older release that has an API reference is copied under older/<version>/ and listed in the dropdown
# (Dokka's versioning plugin, root build.gradle.kts). Each release's own site is kept as the asset
# kggml-api-docs-<version>.zip of its GitHub release: older releases come from there, and --upload attaches <tag>'s
# (the site without older/) so the next release can list it.
#
#   1. downloads kggml-api-docs-<version>.zip of every v<X.Y.Z> tag below <tag> (a release without one, e.g. 0.1.0,
#      which predates the API reference, is left out of the dropdown) into <out>/older/<version>/;
#   2. builds the site in <src> (a checkout of <tag>) with the tag's scripts/ci/verify-api-docs.sh and
#      -Pkggml.dokkaOlderVersionsDir; for a tag whose build predates the versioning set-up (0.2.0), also with
#      scripts/ci/dokka-versioning.init.gradle;
#   3. checks the site's version, its dropdown and every older version, then writes <out>/site (the Pages site) and
#      <out>/kggml-api-docs-<version>.zip;
#   4. with --upload, attaches the zip to <tag>'s GitHub release (draft or published; replaces an earlier one).
#
# Every site it handles (the older releases' and the one built) gets this checkout's Kggml branding files
# (BRANDING below: the header logo for each theme, the accent colour, the favicons and the link-preview image), so a
# site built before the branding (0.2.0) shows the current logo and favicon too; its pages' HTML (footer, link-preview
# tags) stays as built.
#
# Needs git, unzip, zip, and gh signed in (GH_TOKEN): the downloads use the REST API, the upload `gh release upload`.
#
# Usage: scripts/ci/api-docs.sh --tag v<X.Y.Z> [--src <checkout of the tag>] [--out <dir>] [--repo <owner/name>]
#                               [--upload] [-- <gradle args>...]
#   --src     default: this repository (its HEAD must be the tag)
#   --out     default: <src>/build/api-docs
#   --repo    the GitHub repository of the releases; default: $GITHUB_REPOSITORY, else <src>'s origin
set -euo pipefail

TOOLS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
INIT_SCRIPT="${TOOLS_ROOT}/scripts/ci/dokka-versioning.init.gradle"

# Branding files copied into every site: <site path>=<file in this checkout>. Dokka's own pages link
# styles/logo-styles.css and images/logo-icon.svg, so replacing them rebrands an older site without touching its HTML.
BRANDING=(
  "styles/logo-styles.css=docs/api/styles/logo-styles.css"
  "images/logo-icon.svg=docs/api/images/logo-icon.svg"
  "images/kggml-icon-light.svg=docs/assets/logo/kggml-icon-light.svg"
  "images/kggml-icon-dark.svg=docs/assets/logo/kggml-icon-dark.svg"
  "images/favicon-32.png=docs/api/images/favicon-32.png"
  "images/apple-touch-icon.png=docs/api/images/apple-touch-icon.png"
  "images/kggml-social.png=docs/api/images/kggml-social.png"
)

brand_site() { # brand_site <site dir>
  local entry
  for entry in "${BRANDING[@]}"; do
    mkdir -p "$1/$(dirname "${entry%%=*}")"
    cp "${TOOLS_ROOT}/${entry#*=}" "$1/${entry%%=*}"
  done
}

usage() { sed -n '/^# Usage:/,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//' >&2; }

tag=""
src="${TOOLS_ROOT}"
out=""
repo="${GITHUB_REPOSITORY:-}"
upload=false
gradle_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) tag="${2:?--tag needs a value}" && shift 2 ;;
    --src) src="${2:?--src needs a value}" && shift 2 ;;
    --out) out="${2:?--out needs a value}" && shift 2 ;;
    --repo) repo="${2:?--repo needs a value}" && shift 2 ;;
    --upload) upload=true && shift ;;
    --) shift && gradle_args=("$@") && break ;;
    -h | --help) usage && exit 0 ;;
    *) echo "unknown argument: $1" >&2 && usage && exit 2 ;;
  esac
done

[[ "${tag}" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]] || {
  echo "--tag must be a release tag v<X.Y.Z> (got '${tag}')" >&2
  exit 2
}
version="${BASH_REMATCH[1]}"
src="$(cd "${src}" && pwd)"
out="${out:-${src}/build/api-docs}"
mkdir -p "${out}"
out="$(cd "${out}" && pwd)"
if [[ -z "${repo}" ]]; then
  # owner/name from the checkout's origin (https, ssh or a proxy URL ending in /<owner>/<name>[.git]).
  repo="$(git -C "${src}" remote get-url origin | sed -E 's#\.git$##; s#^.*[/:]([^/:]+/[^/]+)$#\1#')"
fi
[[ "${repo}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || {
  echo "cannot tell the GitHub repository (got '${repo}'): pass --repo <owner>/<name>" >&2
  exit 2
}

# The checkout must be the tag: the site's root is labelled with this version.
head="$(git -C "${src}" rev-parse HEAD)"
tagged="$(git -C "${src}" rev-parse "${tag}^{commit}")"
[[ "${head}" == "${tagged}" ]] || {
  echo "${src} is at ${head}, not ${tag} (${tagged})" >&2
  exit 1
}
built_version="$(sed -n 's/^VERSION_NAME=//p' "${src}/gradle.properties")"
[[ "${built_version}" == "${version}" ]] || {
  echo "${tag}: gradle.properties has VERSION_NAME=${built_version}, expected ${version}" >&2
  exit 1
}

# 1. Older releases' sites.
older="${out}/older"
rm -rf "${older}" "${out}/site" "${out}"/kggml-api-docs-*.zip
mkdir -p "${older}"
downloads="$(mktemp -d)"
trap 'rm -rf "${downloads}"' EXIT
older_versions=()
while IFS= read -r older_tag; do
  older_version="${older_tag#v}"
  asset="kggml-api-docs-${older_version}.zip"
  # REST only (works where gh's GraphQL is refused). A tag without a GitHub release, or a release without the asset,
  # is left out; any other error fails rather than silently dropping a version.
  if ! assets="$(gh api "repos/${repo}/releases/tags/${older_tag}" \
    --jq ".assets[] | select(.name == \"${asset}\") | .id" 2>"${downloads}/gh.err")"; then
    grep -q 'HTTP 404' "${downloads}/gh.err" || {
      echo "cannot read the GitHub release ${older_tag} of ${repo}: $(cat "${downloads}/gh.err")" >&2
      exit 1
    }
    assets=""
  fi
  if [[ -z "${assets}" ]]; then
    echo "==> ${older_tag}: no ${asset} on its GitHub release, left out of the version dropdown"
    continue
  fi
  gh api -H 'Accept: application/octet-stream' "repos/${repo}/releases/assets/${assets%%$'\n'*}" >"${downloads}/${asset}"
  mkdir -p "${older}/${older_version}"
  unzip -q "${downloads}/${asset}" -d "${older}/${older_version}"
  got="$(sed -n 's/.*"version" *: *"\([^"]*\)".*/\1/p' "${older}/${older_version}/version.json" 2>/dev/null || true)"
  [[ "${got}" == "${older_version}" ]] || {
    echo "${asset}: version.json names '${got}', expected ${older_version}" >&2
    exit 1
  }
  brand_site "${older}/${older_version}"
  older_versions+=("${older_version}")
  echo "==> ${older_tag}: ${asset}"
done < <(git -C "${src}" tag --list 'v*' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V \
  | awk -v target="${tag}" '$0 == target { exit } { print }')

# 2. The site. A tag whose build does not read kggml.dokkaOlderVersionsDir yet gets the init script.
args=("-Pkggml.dokkaOlderVersionsDir=${older}")
if ! grep -q 'kggml.dokkaOlderVersionsDir' "${src}/build.gradle.kts"; then
  echo "==> ${tag} predates the versioned API reference: adding ${INIT_SCRIPT#"${TOOLS_ROOT}/"}"
  args+=(--init-script "${INIT_SCRIPT}")
fi
(cd "${src}" && ./scripts/ci/verify-api-docs.sh "${args[@]}" ${gradle_args[@]+"${gradle_args[@]}"})

# 3. Checks and outputs.
site="${src}/build/dokka/html"
brand_site "${site}"
errors=0
fail() {
  echo "FAIL: $*" >&2
  errors=$((errors + 1))
}
grep -q "\"version\":\"${version}\"" "${site}/version.json" || fail "${site}/version.json does not name ${version}"
grep -q 'id="library-version"' "${site}/index.html" || fail "${site}/index.html has no version label"
if [[ ${#older_versions[@]} -gt 0 ]]; then
  grep -q 'versions-dropdown' "${site}/index.html" || fail "${site}/index.html has no version dropdown"
  for older_version in "${older_versions[@]}"; do
    [[ -f "${site}/older/${older_version}/index.html" ]] || fail "the site has no older/${older_version}/index.html"
    grep -q "older/${older_version}/index.html" "${site}/index.html" \
      || fail "the version dropdown does not link ${older_version}"
  done
fi
[[ ${errors} -eq 0 ]] || exit 1

cp -R "${site}" "${out}/site"
archive="${out}/kggml-api-docs-${version}.zip"
(cd "${site}" && zip -q -r -X "${archive}" . -x 'older/*')
echo "API reference ${version}: ${out}/site (older: ${older_versions[*]:-none}), ${archive}"

# 4. Keep this release's site for the next releases' dropdowns.
if [[ "${upload}" == true ]]; then
  gh release upload "${tag}" "${archive}" --repo "${repo}" --clobber
  echo "Attached $(basename "${archive}") to the GitHub release ${tag}"
fi
