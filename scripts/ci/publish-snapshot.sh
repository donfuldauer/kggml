#!/usr/bin/env bash
# Nightly -SNAPSHOT publishing to the Maven Central Publisher Portal snapshot repository
# (https://central.sonatype.com/repository/maven-snapshots/). Used by .github/workflows/snapshot.yml, never by PR CI.
#
#   version          prints VERSION_NAME. Exits 0 when it is a -SNAPSHOT (main between releases: the next release,
#                    e.g. 0.2.0-SNAPSHOT), 3 when it is a release version (a release commit about to be tagged, which
#                    release.yml publishes: no snapshot).
#   published <version> <sha>
#                    exits 0 when snapshot <version> of commit <sha> was already published (snapshot.yml uploads a
#                    `snapshot-published-<version>-<sha>` workflow artifact once a real publish succeeded), 1 when not.
#                    Needs gh with GH_TOKEN (actions: read) and GITHUB_REPOSITORY. A failed lookup prints a warning
#                    and exits 1, so the nightly publishes rather than silently skipping.
#   publish [--dry-run] [-- <gradle args>]
#                    publishes every publication to the snapshot repository (`kggmlSnapshots`, enabled by
#                    -Pkggml.publishSnapshots=true in the kggml.publishing convention plugin). Signed when
#                    ORG_GRADLE_PROJECT_signingInMemoryKey is set; Central does not require signatures for snapshots.
#                    Credentials: a Central Portal user token in ORG_GRADLE_PROJECT_kggmlSnapshotsUsername /
#                    ORG_GRADLE_PROJECT_kggmlSnapshotsPassword. --dry-run publishes to build/kggml-staging-repo instead
#                    and needs no credentials. The Apple klibs carry their static native libraries (issue #285), so
#                    the snapshot repository alone is a complete snapshot on every platform.
#   retire <version> deletes the GitHub pre-release snapshot-<version> and its tag, if there is one (post-release.yml,
#                    once v<version> is released): the iOS xcframework pre-release nightlies published before issue
#                    #285. Needs gh with GH_TOKEN (contents: write) and GITHUB_REPOSITORY.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

usage() { sed -n '2,23p' "$0"; }

version_name() { sed -n 's/^VERSION_NAME=//p' gradle.properties | tail -n 1; }

SNAPSHOT_TAG_RE='^snapshot-[0-9]+\.[0-9]+\.[0-9]+$'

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
