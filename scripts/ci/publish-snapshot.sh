#!/usr/bin/env bash
# Nightly -SNAPSHOT publishing to the Maven Central Publisher Portal snapshot repository
# (https://central.sonatype.com/repository/maven-snapshots/). Used by .github/workflows/snapshot.yml, never by PR CI.
#
#   version          prints the snapshot version: main works toward the next minor release, so the snapshot is
#                    MAJOR.(MINOR+1).0-SNAPSHOT (0.1.0 or 0.1.1 -> 0.2.0-SNAPSHOT). Only an untagged MAJOR.MINOR.0
#                    VERSION_NAME (a minor/major release being prepared, or none released yet) is used as is
#                    (0.2.0 before v0.2.0 is tagged -> 0.2.0-SNAPSHOT). Patch releases come from a maintenance branch
#                    (docs/RELEASING.md, "Patch releases"), so a snapshot always sorts after every release.
#                    KGGML_SNAPSHOT_RELEASED=1 / 0 skips the tag lookup (offline use, tests).
#   apply <version>  writes <version> into VERSION_NAME in gradle.properties (this checkout only), so the Maven
#                    artifacts and the native libraries (kggml-version.cmake drops "-SNAPSHOT") carry the same version.
#   published <version> <sha>
#                    exits 0 when snapshot <version> of commit <sha> was already published (snapshot.yml uploads a
#                    `snapshot-published-<version>-<sha>` workflow artifact after each real publish; a new tag on the
#                    same commit changes <version>, so it publishes again), 1 when not. Needs gh with
#                    GH_TOKEN (actions: read) and GITHUB_REPOSITORY. A failed lookup prints a warning and exits 1, so
#                    the nightly publishes rather than silently skipping.
#   publish [--dry-run] [-- <gradle args>]
#                    publishes every publication to the snapshot repository (`kggmlSnapshots`, enabled by
#                    -Pkggml.publishSnapshots=true in the kggml.publishing convention plugin). Signed when
#                    ORG_GRADLE_PROJECT_signingInMemoryKey is set; Central does not require signatures for snapshots.
#                    Credentials: a Central Portal user token in ORG_GRADLE_PROJECT_kggmlSnapshotsUsername /
#                    ORG_GRADLE_PROJECT_kggmlSnapshotsPassword. --dry-run publishes to build/kggml-staging-repo instead
#                    and needs no credentials.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

usage() { sed -n '2,25p' "$0"; }

version_name() { sed -n 's/^VERSION_NAME=//p' gradle.properties | tail -n 1; }

snapshot_version() {
  local current base released major minor patch
  current="$(version_name)"
  base="${current%-SNAPSHOT}"
  [[ "${base}" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] \
    || { echo "FAIL: VERSION_NAME '${current}' is not MAJOR.MINOR.PATCH[-SNAPSHOT]" >&2; return 1; }
  major="${BASH_REMATCH[1]}" minor="${BASH_REMATCH[2]}" patch="${BASH_REMATCH[3]}"
  if (( patch > 0 )); then
    # A patch version (released, or being prepared on a maintenance branch) never names main's next release.
    echo "${major}.$((minor + 1)).0-SNAPSHOT"
    return 0
  fi
  released="${KGGML_SNAPSHOT_RELEASED:-}"
  if [[ -z "${released}" ]]; then
    local status=0
    git ls-remote --exit-code --tags origin "refs/tags/v${base}" >/dev/null 2>&1 || status=$?
    case "${status}" in
      0) released=1 ;;
      2) released=0 ;;
      *) echo "FAIL: cannot list the tags of origin (git ls-remote exit ${status})" >&2; return 1 ;;
    esac
  fi
  if [[ "${released}" == 1 ]]; then
    echo "${major}.$((minor + 1)).0-SNAPSHOT"
  else
    echo "${base}-SNAPSHOT"
  fi
}

case "${1:-}" in
  version)
    snapshot_version
    ;;
  published)
    version="${2:?usage: publish-snapshot.sh published <version> <sha>}"
    sha="${3:?usage: publish-snapshot.sh published <version> <sha>}"
    [[ "${version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+-SNAPSHOT$ ]] \
      || { echo "FAIL: '${version}' is not MAJOR.MINOR.PATCH-SNAPSHOT" >&2; exit 2; }
    [[ "${sha}" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: '${sha}' is not a full commit SHA" >&2; exit 2; }
    repo="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY (owner/name) is not set}"
    if ! count="$(gh api "repos/${repo}/actions/artifacts?name=snapshot-published-${version}-${sha}&per_page=100" \
        --jq '[.artifacts[] | select(.expired | not)] | length' 2>&1)"; then
      echo "WARNING: cannot list the artifacts of ${repo} (${count}); publishing anyway" >&2
      exit 1
    fi
    if [[ "${count}" =~ ^[0-9]+$ ]] && (( count > 0 )); then
      echo "Snapshot ${version} of commit ${sha} is already published"
      exit 0
    fi
    echo "Snapshot ${version} of commit ${sha} is not published yet"
    exit 1
    ;;
  apply)
    target="${2:?usage: publish-snapshot.sh apply <version>-SNAPSHOT}"
    [[ "${target}" =~ ^[0-9]+\.[0-9]+\.[0-9]+-SNAPSHOT$ ]] \
      || { echo "FAIL: '${target}' is not MAJOR.MINOR.PATCH-SNAPSHOT" >&2; exit 1; }
    grep -q '^VERSION_NAME=' gradle.properties || { echo "FAIL: no VERSION_NAME in gradle.properties" >&2; exit 1; }
    sed -i.bak "s/^VERSION_NAME=.*/VERSION_NAME=${target}/" gradle.properties && rm -f gradle.properties.bak
    echo "VERSION_NAME=$(version_name)"
    ;;
  publish)
    shift
    dry_run=0
    gradle_args=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --dry-run) dry_run=1 ;;
        --) shift; gradle_args=("$@"); break ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
      esac
      shift
    done
    version="$(version_name)"
    [[ "${version}" == *-SNAPSHOT ]] \
      || { echo "FAIL: VERSION_NAME ${version} is not a -SNAPSHOT; run 'publish-snapshot.sh apply' first" >&2; exit 1; }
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
  -h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
