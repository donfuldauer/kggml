#!/usr/bin/env bash
# Nightly -SNAPSHOT publishing to the Maven Central Publisher Portal snapshot repository
# (https://central.sonatype.com/repository/maven-snapshots/). Used by .github/workflows/snapshot.yml, never by PR CI.
#
#   version          prints VERSION_NAME. Exits 0 when it is a -SNAPSHOT (main between releases: the next release,
#                    e.g. 0.2.0-SNAPSHOT), 3 when it is a release version (a release commit about to be tagged, which
#                    release.yml publishes: no snapshot).
#   published <version> <sha>
#                    exits 0 when snapshot <version> of commit <sha> was already published (snapshot.yml uploads a
#                    `snapshot-published-<version>-<sha>` workflow artifact once a real publish and its iOS pre-release succeeded), 1 when not.
#                    Needs gh with GH_TOKEN (actions: read) and GITHUB_REPOSITORY. A failed lookup prints a warning
#                    and exits 1, so the nightly publishes rather than silently skipping.
#   publish [--dry-run] [-- <gradle args>]
#                    publishes every publication to the snapshot repository (`kggmlSnapshots`, enabled by
#                    -Pkggml.publishSnapshots=true in the kggml.publishing convention plugin). Signed when
#                    ORG_GRADLE_PROJECT_signingInMemoryKey is set; Central does not require signatures for snapshots.
#                    Credentials: a Central Portal user token in ORG_GRADLE_PROJECT_kggmlSnapshotsUsername /
#                    ORG_GRADLE_PROJECT_kggmlSnapshotsPassword. --dry-run publishes to build/kggml-staging-repo instead
#                    and needs no credentials.
#   properties <file> [--dry-run]
#                    after `publish`: writes the snapshot.properties of the rolling iOS pre-release (issue #235):
#                    `version` (the exact timestamped version Maven resolved for kggml-bom, e.g.
#                    0.2.0-20261204.151432-2, read from its maven-metadata.xml in the snapshot repository, or in
#                    build/kggml-staging-repo with --dry-run), `baseVersion` (VERSION_NAME) and `commit` (HEAD).
#                    KGGML_SNAPSHOTS_URL overrides the repository URL.
#   prerelease <dir> needs <dir> with the four <Name>.xcframework.zip, SHA256SUMS (scripts/ci/package-xcframeworks.sh)
#                    and snapshot.properties. Checks the zips against SHA256SUMS, then makes the GitHub pre-release
#                    snapshot-<baseVersion without -SNAPSHOT> (never a v* tag, never "latest") hold exactly these files
#                    with its tag on `commit`: an existing one is updated in place (tag moved, assets replaced). An
#                    immutable one fails the command before anything changes: GitHub never lets the tag of a deleted
#                    immutable release be used again, so it cannot be replaced (immutable releases must stay off).
#                    Publishes nothing once v<x.y.z> is released (a nightly that started before the release), and
#                    deletes the pre-release of every released line instead. Then deletes the pre-releases (and tags) of every other
#                    snapshot-<x.y.z> line. Needs gh with GH_TOKEN (contents: write) and GITHUB_REPOSITORY.
#   retire <version> deletes the pre-release snapshot-<version> and its tag, if there is one (post-release.yml, once
#                    v<version> is released). Same credentials as prerelease.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

usage() { sed -n '2,36p' "$0"; }

version_name() { sed -n 's/^VERSION_NAME=//p' gradle.properties | tail -n 1; }

SNAPSHOT_TAG_RE='^snapshot-[0-9]+\.[0-9]+\.[0-9]+$'
XCFRAMEWORKS=(GgmlRuntime KggmlWhisper KggmlLlama KggmlDiffusion)

github_repo() { echo "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY (owner/name) is not set}"; }

# api_get <path>: sets API_BODY to the response and returns 0, returns 1 on HTTP 404, fails the script on any other
# error. Never call it in a command substitution (its exit would only leave the subshell).
API_BODY=""
api_get() {
  local out
  API_BODY=""
  if out="$(gh api "$1" 2>&1)"; then
    API_BODY="${out}"
    return 0
  fi
  if [[ "${out}" == *"HTTP 404"* ]]; then
    return 1
  fi
  echo "FAIL: gh api $1: ${out}" >&2
  exit 1
}

# prop <file> <key>: the value of key=value in a properties file (empty when absent).
prop() { sed -n "s/^$2=//p" "$1" | tail -n 1; }

# delete_prerelease <tag>: deletes the GitHub release of <tag> (when there is one) and the tag itself.
delete_prerelease() {
  local repo id
  repo="$(github_repo)"
  if api_get "repos/${repo}/releases/tags/$1"; then
    id="$(jq -r .id <<<"${API_BODY}")"
    gh api -X DELETE "repos/${repo}/releases/${id}" >/dev/null
    echo "Deleted the pre-release $1"
  fi
  if api_get "repos/${repo}/git/ref/tags/$1"; then
    gh api -X DELETE "repos/${repo}/git/refs/tags/$1" >/dev/null
    echo "Deleted the tag $1"
  fi
}

# snapshot_prereleases: prints the tag of every snapshot-<x.y.z> pre-release. Every page is listed before the caller
# deletes anything, so a deletion cannot shift a later release onto a page already read. Returns 1 on any failed
# request: callers run it in a command substitution, where set -e does not apply, so errors are returned explicitly.
snapshot_prereleases() {
  local repo json page count
  repo="$(github_repo)" || return 1
  for ((page = 1; ; page++)); do
    json="$(gh api "repos/${repo}/releases?per_page=100&page=${page}")" || return 1
    count="$(jq length <<<"${json}")" || return 1
    [[ "${count}" == 0 ]] && break
    jq -r --arg re "${SNAPSHOT_TAG_RE}" '.[] | select(.prerelease) | .tag_name | select(test($re))' \
      <<<"${json}" || return 1
  done
}

# set_tag <tag> <commit>: creates the lightweight tag, or moves it to <commit>.
set_tag() {
  local repo
  repo="$(github_repo)"
  if api_get "repos/${repo}/git/ref/tags/$1"; then
    gh api -X PATCH "repos/${repo}/git/refs/tags/$1" -f sha="$2" -F force=true >/dev/null
  else
    gh api -X POST "repos/${repo}/git/refs" -f ref="refs/tags/$1" -f sha="$2" >/dev/null
  fi
}

case "${1:-}" in
  version)
    current="$(version_name)"
    [[ "${current}" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-SNAPSHOT)?$ ]] \
      || {
        echo "FAIL: VERSION_NAME '${current}' is not MAJOR.MINOR.PATCH[-SNAPSHOT]" >&2
        exit 1
      }
    echo "${current}"
    [[ "${current}" == *-SNAPSHOT ]] || exit 3
    ;;
  published)
    version="${2:?usage: publish-snapshot.sh published <version> <sha>}"
    sha="${3:?usage: publish-snapshot.sh published <version> <sha>}"
    [[ "${version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+-SNAPSHOT$ ]] \
      || {
        echo "FAIL: '${version}' is not MAJOR.MINOR.PATCH-SNAPSHOT" >&2
        exit 2
      }
    [[ "${sha}" =~ ^[0-9a-f]{40}$ ]] || {
      echo "FAIL: '${sha}' is not a full commit SHA" >&2
      exit 2
    }
    repo="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY (owner/name) is not set}"
    # The marker name carries the version and the published commit; trust it only if snapshot.yml uploaded it from a
    # run on main of this repository (a fork PR run could upload an artifact of the same name). The run's own head_sha
    # is not compared: a workflow_run-triggered run takes main's latest commit, possibly newer than the one published.
    if ! runs="$(gh api "repos/${repo}/actions/artifacts?name=snapshot-published-${version}-${sha}&per_page=100" \
      --jq '.artifacts[] | select((.expired | not) and .workflow_run.head_branch == "main"
              and .workflow_run.head_repository_id == .workflow_run.repository_id) | .workflow_run.id' 2>&1)"; then
      echo "WARNING: cannot list the artifacts of ${repo} (${runs}); publishing anyway" >&2
      exit 1
    fi
    for run in ${runs}; do
      [[ "${run}" =~ ^[0-9]+$ ]] || continue
      path="$(gh api "repos/${repo}/actions/runs/${run}" --jq .path 2>/dev/null)" || continue
      if [[ "${path}" == .github/workflows/snapshot.yml ]]; then
        echo "Snapshot ${version} of commit ${sha} is already published (run ${run})"
        exit 0
      fi
    done
    echo "Snapshot ${version} of commit ${sha} is not published yet"
    exit 1
    ;;
  publish)
    shift
    dry_run=0
    gradle_args=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --dry-run) dry_run=1 ;;
        --)
          shift
          gradle_args=("$@")
          break
          ;;
        *)
          echo "unknown argument: $1" >&2
          exit 2
          ;;
      esac
      shift
    done
    version="$(version_name)"
    [[ "${version}" == *-SNAPSHOT ]] \
      || {
        echo "FAIL: VERSION_NAME ${version} is not a -SNAPSHOT (release.yml publishes releases)" >&2
        exit 1
      }
    if [[ ${dry_run} -eq 1 ]]; then
      task=publishAllPublicationsToKggmlStagingRepository
      rm -rf build/kggml-staging-repo
    else
      task=publishAllPublicationsToKggmlSnapshotsRepository
      : "${ORG_GRADLE_PROJECT_kggmlSnapshotsUsername:?ORG_GRADLE_PROJECT_kggmlSnapshotsUsername (Central Portal user token name) is not set}"
      : "${ORG_GRADLE_PROJECT_kggmlSnapshotsPassword:?ORG_GRADLE_PROJECT_kggmlSnapshotsPassword (Central Portal user token password) is not set}"
    fi
    if [[ -n "${ORG_GRADLE_PROJECT_signingInMemoryKey:-}" ]]; then
      echo "==> Signing with the configured key"
    else
      echo "==> No signing key: publishing unsigned snapshots"
    fi
    echo "==> Publishing ${version} (${task})"
    console_args=(--console=plain)
    for arg in ${gradle_args[@]+"${gradle_args[@]}"}; do
      [[ "${arg}" == --console || "${arg}" == --console=* ]] && console_args=()
    done
    # Through gradle-strict.sh: a Gradle deprecation outside the allowlist fails the run (issue #152).
    "${REPO_ROOT}/scripts/ci/gradle-strict.sh" "${task}" -Pkggml.publishSnapshots=true \
      ${console_args[@]+"${console_args[@]}"} ${gradle_args[@]+"${gradle_args[@]}"}
    echo "Published com.donfuldauer:kggml-bom:${version}"
    ;;
  properties)
    file="${2:?usage: publish-snapshot.sh properties <file> [--dry-run]}"
    version="$(version_name)"
    [[ "${version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+-SNAPSHOT$ ]] \
      || {
        echo "FAIL: VERSION_NAME ${version} is not a -SNAPSHOT" >&2
        exit 1
      }
    case "${3:-}" in
      --dry-run) repository="file://${REPO_ROOT}/build/kggml-staging-repo" ;;
      "") repository="${KGGML_SNAPSHOTS_URL:-https://central.sonatype.com/repository/maven-snapshots}" ;;
      *)
        echo "unknown argument: $3" >&2
        exit 2
        ;;
    esac
    url="${repository%/}/com/donfuldauer/kggml-bom/${version}/maven-metadata.xml"
    if ! metadata="$(curl --silent --show-error --fail --location --retry 5 --retry-all-errors "${url}")"; then
      echo "FAIL: cannot read ${url}" >&2
      exit 1
    fi
    timestamp="$(sed -n 's:.*<timestamp>\([0-9.]*\)</timestamp>.*:\1:p' <<<"${metadata}" | head -n 1)"
    build="$(sed -n 's:.*<buildNumber>\([0-9]*\)</buildNumber>.*:\1:p' <<<"${metadata}" | head -n 1)"
    resolved="${version%-SNAPSHOT}-${timestamp}-${build}"
    [[ "${resolved}" =~ ^[0-9]+\.[0-9]+\.[0-9]+-[0-9]{8}\.[0-9]{6}-[0-9]+$ ]] \
      || {
        echo "FAIL: ${url} names no snapshot timestamp/buildNumber (got '${resolved}')" >&2
        exit 1
      }
    mkdir -p "$(dirname "${file}")"
    {
      echo "# Kggml nightly snapshot whose iOS xcframeworks this pre-release holds (snapshot.yml)."
      echo "version=${resolved}"
      echo "baseVersion=${version}"
      echo "commit=$(git rev-parse HEAD)"
    } >"${file}"
    echo "Snapshot ${resolved} (${version}) recorded in ${file}"
    ;;
  prerelease)
    dir="${2:?usage: publish-snapshot.sh prerelease <dir>}"
    repo="$(github_repo)"
    props="${dir}/snapshot.properties"
    [[ -f "${props}" && -f "${dir}/SHA256SUMS" ]] || {
      echo "FAIL: ${dir} needs snapshot.properties and SHA256SUMS" >&2
      exit 1
    }
    base="$(prop "${props}" baseVersion)"
    resolved="$(prop "${props}" version)"
    commit="$(prop "${props}" commit)"
    [[ "${base}" =~ ^[0-9]+\.[0-9]+\.[0-9]+-SNAPSHOT$ ]] || {
      echo "FAIL: ${props}: baseVersion '${base}' is not MAJOR.MINOR.PATCH-SNAPSHOT" >&2
      exit 1
    }
    line="${base%-SNAPSHOT}"
    [[ "${resolved}" =~ ^${line//./\\.}-[0-9]{8}\.[0-9]{6}-[0-9]+$ ]] || {
      echo "FAIL: ${props}: version '${resolved}' is not a timestamped ${base}" >&2
      exit 1
    }
    [[ "${commit}" =~ ^[0-9a-f]{40}$ ]] || {
      echo "FAIL: ${props}: commit '${commit}' is not a full commit SHA" >&2
      exit 1
    }
    assets=()
    for fw in "${XCFRAMEWORKS[@]}"; do
      zip="${fw}.xcframework.zip"
      grep -Eq "^[0-9a-f]{64}  \*?${zip}\$" "${dir}/SHA256SUMS" || {
        echo "FAIL: ${dir}/SHA256SUMS has no line for ${zip}" >&2
        exit 1
      }
      assets+=("${dir}/${zip}")
    done
    (cd "${dir}" && shasum -a 256 --check --strict -- SHA256SUMS) || {
      echo "FAIL: the zips in ${dir} do not match SHA256SUMS" >&2
      exit 1
    }
    assets+=("${dir}/SHA256SUMS" "${props}")
    tag="snapshot-${line}"
    [[ "${tag}" =~ ${SNAPSHOT_TAG_RE} ]] || exit 1 # never a v* tag (release.yml)
    title="Kggml ${base} iOS xcframeworks (nightly snapshot)"
    notes="iOS xcframeworks of the newest nightly snapshot of ${base} only: Maven version ${resolved}, commit ${commit}.
Replaced by every nightly snapshot of ${base} and deleted once ${line} is released. Each zip is listed in SHA256SUMS; \
snapshot.properties names the snapshot. Not a release: consumers on releases use v<version> (docs/RELEASING.md, \
\"Nightly snapshots\")."

    # A nightly that started before v<line> was released must not bring back the pre-release post-release.yml
    # retired.
    if api_get "repos/${repo}/releases/tags/v${line}"; then
      echo "v${line} is released: no snapshot pre-release for its line"
      # Retires every released line's pre-release (post-release.yml's retire-snapshot of another line may have
      # replaced the pending one of this or an earlier line), never one of a line not released yet (main's next).
      released=()
      list="$(snapshot_prereleases)" # a failed listing fails the command (set -e)
      mapfile -t snapshots <<<"${list}"
      for other in "${snapshots[@]}"; do
        [[ -n "${other}" && "${other}" != "${tag}" ]] || continue
        api_get "repos/${repo}/releases/tags/v${other#snapshot-}" && released+=("${other}")
      done
      for other in ${released[@]+"${released[@]}"} "${tag}"; do delete_prerelease "${other}"; done
      exit 0
    fi
    release=""
    api_get "repos/${repo}/releases/tags/${tag}" && release="${API_BODY}"
    if [[ -n "${release}" && "$(jq -r '.immutable // false' <<<"${release}")" == true ]]; then
      echo "FAIL: the pre-release ${tag} is immutable (published while immutable releases were enabled): its assets" \
        "cannot be replaced, and its tag stays reserved even if it is deleted or the setting is turned off. Nothing" \
        "was changed. It keeps its snapshot until ${line} is released; disable immutable releases so the next line's" \
        "pre-release stays mutable (docs/RELEASING.md, \"Nightly snapshots\")." >&2
      exit 1
    fi
    set_tag "${tag}" "${commit}"
    if [[ -n "${release}" ]]; then
      id="$(jq -r .id <<<"${release}")"
      gh api -X PATCH "repos/${repo}/releases/${id}" -f name="${title}" -f body="${notes}" -F prerelease=true \
        -F draft=false -f make_latest=false >/dev/null
      gh release upload "${tag}" "${assets[@]}" --clobber --repo "${repo}"
      keep=" $(for a in "${assets[@]}"; do basename "${a}"; done | tr '\n' ' ')"
      while IFS= read -r name; do
        [[ -z "${name}" || "${keep}" == *" ${name} "* ]] && continue
        gh release delete-asset "${tag}" "${name}" --yes --repo "${repo}"
      done < <(gh api "repos/${repo}/releases/${id}/assets?per_page=100" --jq '.[].name')
      echo "Updated the pre-release ${tag} to ${resolved} (${commit})"
    else
      gh release create "${tag}" "${assets[@]}" --verify-tag --prerelease --latest=false --title "${title}" \
        --notes "${notes}" --repo "${repo}" >/dev/null
      echo "Created the pre-release ${tag} for ${resolved} (${commit})"
    fi

    # Retention: only the current snapshot line keeps a pre-release.
    list="$(snapshot_prereleases)"
    mapfile -t snapshots <<<"${list}"
    for other in "${snapshots[@]}"; do
      if [[ -n "${other}" && "${other}" != "${tag}" ]]; then delete_prerelease "${other}"; fi
    done
    ;;
  retire)
    version="${2:?usage: publish-snapshot.sh retire <version>}"
    [[ "snapshot-${version}" =~ ${SNAPSHOT_TAG_RE} ]] || {
      echo "FAIL: '${version}' is not MAJOR.MINOR.PATCH" >&2
      exit 2
    }
    delete_prerelease "snapshot-${version}"
    ;;
  -h | --help) usage ;;
  *)
    usage >&2
    exit 2
    ;;
esac
