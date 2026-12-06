#!/usr/bin/env bash
# Builds both standalone samples of a Kggml release against that release on Maven Central (kggml.sdk=central): no
# Kggml checkout build, no native build, no Maven local (#305). Proves a user can `git checkout v<version>`,
# `cd samples/<sample>` and build. The desktop tests run with -Pkggml.requireRuntime=true, so they load the native
# libraries from the published -jvm jars. Called by samples-at-tag.yml (post-release.yml, job samples-at-tag, once
# Maven Central serves the release) and by `./scripts/ci-local.sh --only samples-at-tag`.
#
# Usage: scripts/ci/samples-at-tag.sh [--dry-run] [<tag>]
#   <tag>      v<major>.<minor>.<patch>: checked out into a temporary git worktree (fetched from origin when it is
#              not here), removed again on exit. Without it the current checkout is built (the workflow's own checkout).
#   --dry-run  print the Gradle commands instead of running them (scripts/tests/test-samples-at-tag.sh)
# Fails up front when the checkout's VERSION_NAME is a -SNAPSHOT (not a release) or when Maven local holds that version
# (~/.m2/repository/com/donfuldauer/*/<version>: it would shadow Maven Central in samples that still list mavenLocal).
# KGGML_SAMPLES_AT_TAG_ROOT overrides the repository (tests).
set -euo pipefail

REPO_ROOT="${KGGML_SAMPLES_AT_TAG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
STRICT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gradle-strict.sh"

dry_run=0
tag=""
while (($# > 0)); do
  case "$1" in
    --dry-run) dry_run=1 ;;
    -h | --help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    -*)
      echo "samples-at-tag: unknown option $1" >&2
      exit 2
      ;;
    *)
      [[ -z "${tag}" ]] || {
        echo "usage: $0 [--dry-run] [<tag>]" >&2
        exit 2
      }
      tag="$1"
      ;;
  esac
  shift
done

dir="${REPO_ROOT}"
worktree=""
cleanup() {
  if [[ -n "${worktree}" ]]; then
    git -C "${REPO_ROOT}" worktree remove --force "${worktree}" >/dev/null 2>&1 || true
    rm -rf "$(dirname "${worktree}")"
  fi
}
trap cleanup EXIT

if [[ -n "${tag}" ]]; then
  [[ "${tag}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
    echo "samples-at-tag: '${tag}' is not a release tag v<major>.<minor>.<patch>" >&2
    exit 2
  }
  if ! git -C "${REPO_ROOT}" rev-parse --verify --quiet "refs/tags/${tag}^{commit}" >/dev/null; then
    git -C "${REPO_ROOT}" fetch --quiet --no-tags --depth=1 origin "+refs/tags/${tag}:refs/tags/${tag}" || {
      echo "samples-at-tag: tag ${tag} not found here or on origin" >&2
      exit 1
    }
  fi
  worktree="$(mktemp -d)/kggml-${tag}"
  git -C "${REPO_ROOT}" worktree add --quiet --detach "${worktree}" "${tag}"
  dir="${worktree}"
  echo "samples-at-tag: building the samples of ${tag} in ${worktree}"
fi

version="$(sed -n 's/^VERSION_NAME=//p' "${dir}/gradle.properties" | tail -n 1)"
if [[ -z "${version}" || "${version}" == *-SNAPSHOT ]]; then
  echo "samples-at-tag: VERSION_NAME '${version}' is not a release: the samples build against Maven Central only at a" \
    "release tag" >&2
  exit 1
fi
shopt -s nullglob
local_copies=("${HOME}"/.m2/repository/com/donfuldauer/*/"${version}")
shopt -u nullglob
if ((${#local_copies[@]} > 0)); then
  echo "samples-at-tag: Maven local holds Kggml ${version} (${local_copies[0]}, ...), which would shadow Maven Central:" \
    "delete ~/.m2/repository/com/donfuldauer/*/${version} first" >&2
  exit 1
fi

run() {
  local sample="$1"
  shift
  if ((dry_run)); then
    echo "(cd samples/${sample} && gradle-strict.sh $*)"
  else
    (cd "${dir}/samples/${sample}" && "${STRICT}" "$@")
  fi
}

common=(-Pkggml.sdk=central -Pkggml.requireRuntime=true --console=plain check :androidApp:assembleDebug)
# iOS is not checked off macOS (nothing links there), but a tag's sample build may still fetch its XCFrameworks for
# the skipped iOS link tasks, and up to v0.2.0 it refused a release whose checksums post-release had not pinned yet.
skip_xcframeworks() {
  if [[ "$(uname -s)" != Darwin ]] && grep -q fetchKggmlXcframeworks "${dir}/samples/$1/build.gradle.kts" 2>/dev/null; then
    printf '%s\n' -x fetchKggmlXcframeworks
  fi
}
showcase_args=() minimal_args=()
while IFS= read -r arg; do showcase_args+=("${arg}"); done < <(skip_xcframeworks kggml-showcase)
while IFS= read -r arg; do minimal_args+=("${arg}"); done < <(skip_xcframeworks whisper-only-minimal)
run kggml-showcase "${common[@]}" desktopJar ${showcase_args[@]+"${showcase_args[@]}"}
run whisper-only-minimal "${common[@]}" ${minimal_args[@]+"${minimal_args[@]}"}
echo "samples-at-tag: both samples of Kggml ${version} build and pass their checks against Maven Central"
