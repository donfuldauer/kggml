#!/usr/bin/env bash
# The Kggml SDK the standalone samples build against (samples/*/gradle/libs.versions.toml, `kggml = "x.y.z"`).
#
# The samples resolve com.donfuldauer from Maven local first, then Maven Central (samples/*/settings.gradle.kts). Their
# version is LATEST_RELEASE (on Maven Central) or, from the release pull request (prepare-release.yml) or by hand, the
# release main is preparing (VERSION_NAME without -SNAPSHOT), which is on Maven Central only once it is released. Until
# then this script publishes it to Maven local from this checkout, and the samples load the host native libraries
# and the iOS XCFrameworks from this checkout's build directories (the published jars of a local build bundle none).
# Bash 3.2 compatible (the macOS runners' and macOS's own /bin/bash).
#
# Usage: scripts/ci/samples-sdk.sh <command> [<args>]
#   version       print the samples' Kggml version (fails unless every sample pins the same one)
#   needs-local   exit 0 when that version is not released yet (not LATEST_RELEASE), 1 when it is on Maven Central
#   publish [<gradle args>]
#                 when needs-local: `./gradlew publishToMavenLocal -PVERSION_NAME=<version> <gradle args>` here, unless
#                 it already did from the same state of the checkout with the same arguments (build/samples-sdk/);
#                 otherwise print that Maven Central serves it and do nothing
#   gradle-args   when needs-local: print the Gradle arguments a sample build needs to find this checkout's native
#                 builds (-Pkggml.native.path, -Pkggml.<engine>.native.path, -Pkggml.xcframeworks.dir) for the
#                 directories that exist, and off macOS `-x iosSimulatorArm64Test` (a publish there has no iOS
#                 klibs); otherwise print nothing. One argument per line.
#   gradle <sample> <gradle args>
#                 run scripts/ci/gradle-strict.sh <gradle args> in samples/<sample>, followed by the gradle-args
#                 (each kept whole, also in a checkout path with spaces)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

samples_version() {
  local versions
  versions="$(sed -n 's/^kggml[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' samples/*/gradle/libs.versions.toml | sort -u)"
  if [[ -z "${versions}" || "${versions}" == *$'\n'* ]]; then
    echo "FAIL: the samples must pin one Kggml version (samples/*/gradle/libs.versions.toml), found: ${versions:-none}" >&2
    return 1
  fi
  echo "${versions}"
}

latest_release() {
  sed -n 's/^LATEST_RELEASE=//p' gradle.properties | tail -n 1
}

needs_local() {
  local version
  version="$(samples_version)" || exit 1
  [[ "${version}" != "$(latest_release)" ]]
}

# SHA-256 of stdin, hex: sha256sum (Linux, Git Bash) or shasum (macOS).
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | cut -d' ' -f1
  else
    shasum -a 256 | cut -d' ' -f1
  fi
}

# What a publish is made from: the arguments, HEAD, the tracked changes and the untracked files' contents.
checkout_state() {
  echo "$*"
  git rev-parse HEAD
  git status --porcelain
  git diff HEAD
  git ls-files --others --exclude-standard -z | xargs -0 git hash-object --
}

gradle_args() {
  needs_local || return 0
  local libdir=lib engine dir
  case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) libdir=bin ;;
  esac
  if [[ -d "build/native/${libdir}" ]]; then echo "-Pkggml.native.path=${REPO_ROOT}/build/native/${libdir}"; fi
  for engine in whisper llama diffusion; do
    dir="build/native-${engine}/${libdir}"
    if [[ -d "${dir}" ]]; then echo "-Pkggml.${engine}.native.path=${REPO_ROOT}/${dir}"; fi
  done
  if [[ -d build/native-ios ]]; then echo "-Pkggml.xcframeworks.dir=${REPO_ROOT}/build/native-ios"; fi
  # Only macOS publishes the iOS klibs: elsewhere the iOS test task (which resolves them, even where it cannot run)
  # is left out.
  if [[ "$(uname -s)" != Darwin ]]; then printf '%s\n' -x iosSimulatorArm64Test; fi
}

command="${1:-}"
shift || true
case "${command}" in
  version)
    samples_version
    ;;
  needs-local)
    needs_local
    ;;
  publish)
    version="$(samples_version)"
    if ! needs_local; then
      echo "samples-sdk: the samples use Kggml ${version} (LATEST_RELEASE) from Maven Central: nothing to publish."
      exit 0
    fi
    # One publish per state of the checkout: CI and ci-local.sh call this before each group of sample builds.
    stamp="build/samples-sdk/published-${version}"
    fingerprint="$(checkout_state "$@" | sha256)"
    bom="${HOME}/.m2/repository/com/donfuldauer/kggml-bom/${version}/kggml-bom-${version}.pom"
    if [[ -f "${bom}" && -f "${stamp}" && "$(cat "${stamp}")" == "${fingerprint}" ]]; then
      echo "samples-sdk: Kggml ${version} is in Maven local, published from this state of the checkout."
      exit 0
    fi
    echo "samples-sdk: the samples use Kggml ${version}, not released yet: publishing it to Maven local."
    ./scripts/ci/gradle-strict.sh publishToMavenLocal "-PVERSION_NAME=${version}" "$@"
    mkdir -p "$(dirname "${stamp}")"
    echo "${fingerprint}" >"${stamp}"
    ;;
  gradle-args)
    gradle_args
    ;;
  gradle)
    sample="${1:?usage: $0 gradle <sample> <gradle args>}"
    shift
    [[ -d "samples/${sample}" ]] || {
      echo "samples-sdk: no sample samples/${sample}" >&2
      exit 2
    }
    sdk_args=()
    while IFS= read -r arg; do
      sdk_args+=("${arg}")
    done < <(gradle_args)
    cd "samples/${sample}"
    exec ../../scripts/ci/gradle-strict.sh "$@" ${sdk_args[@]+"${sdk_args[@]}"}
    ;;
  -h | --help)
    sed -n '2,23p' "$0"
    ;;
  *)
    echo "usage: $0 version|needs-local|publish|gradle-args|gradle [<args>]" >&2
    exit 2
    ;;
esac
