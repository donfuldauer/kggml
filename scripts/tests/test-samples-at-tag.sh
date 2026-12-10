#!/usr/bin/env bash
# Tests for scripts/ci/samples-at-tag.sh (the release tag's samples against Maven Central, #305) on a throwaway
# repository, with --dry-run so no Gradle build runs: argument handling, the -SNAPSHOT and Maven local refusals, the
# temporary worktree of a tag (and its removal), and the Gradle commands it would run: on Linux, and on macOS
# (KGGML_SAMPLES_AT_TAG_OS=Darwin) with the iOS framework links and the Xcode apps (#285), which a tag whose samples
# still fetch XCFrameworks skips.
#
# Usage: scripts/tests/test-samples-at-tag.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="${REPO_ROOT}/scripts/ci/samples-at-tag.sh"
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
# expect <name> <exit code> <output substring> <command...>
expect() {
  local name="$1" want_rc="$2" want_out="$3"
  shift 3
  local rc=0
  "$@" >"${WORK}/out" 2>&1 || rc=$?
  if [[ "${rc}" == "${want_rc}" ]] && grep -qF -- "${want_out}" "${WORK}/out"; then ok "${name}"; else
    ko "${name} (exit ${rc}, want ${want_rc} and '${want_out}')"
    cat "${WORK}/out" >&2
  fi
}

repo="${WORK}/repo"
mkdir -p "${repo}"
git -C "${repo}" init -q
git -C "${repo}" config user.email test@example.com
git -C "${repo}" config user.name test
git -C "${repo}" config commit.gpgsign false
git -C "${repo}" config core.hooksPath /dev/null
printf 'VERSION_NAME=0.9.0\nLATEST_RELEASE=0.8.0\n' >"${repo}/gradle.properties"
# v0.8.0: samples from before #285, which fetch XCFrameworks from the GitHub release; v0.9.0: static Apple klibs.
mkdir -p "${repo}/samples/kggml-showcase" "${repo}/samples/whisper-only-minimal"
printf 'VERSION_NAME=0.8.0\nLATEST_RELEASE=0.7.0\n' >"${repo}/gradle.properties"
printf 'val fetchKggmlXcframeworks = 1\n' >"${repo}/samples/kggml-showcase/build.gradle.kts"
printf 'plugins {}\n' >"${repo}/samples/whisper-only-minimal/build.gradle.kts"
git -C "${repo}" add -A && git -C "${repo}" commit -qm old-release && git -C "${repo}" tag v0.8.0
printf 'VERSION_NAME=0.9.0\nLATEST_RELEASE=0.8.0\n' >"${repo}/gradle.properties"
printf 'plugins {}\n' >"${repo}/samples/kggml-showcase/build.gradle.kts"
git -C "${repo}" commit -qam release && git -C "${repo}" tag v0.9.0
printf 'VERSION_NAME=0.10.0-SNAPSHOT\nLATEST_RELEASE=0.9.0\n' >"${repo}/gradle.properties"
git -C "${repo}" commit -qam snapshot && git -C "${repo}" tag v0.9.1

export KGGML_SAMPLES_AT_TAG_ROOT="${repo}"
export HOME="${WORK}/home"
mkdir -p "${HOME}"
at_tag() { KGGML_SAMPLES_AT_TAG_OS=Linux "${SCRIPT}" "$@"; }
at_tag_macos() { KGGML_SAMPLES_AT_TAG_OS=Darwin "${SCRIPT}" "$@"; }

echo "==> samples-at-tag.sh"
expect "a malformed tag is refused" 2 "is not a release tag" at_tag --dry-run 0.9.0
expect "a tag with a suffix is refused" 2 "is not a release tag" at_tag --dry-run v0.9.0-rc1
expect "an unknown option is refused" 2 "unknown option" at_tag --frobnicate
expect "two tags are refused" 2 "usage:" at_tag v0.9.0 v0.9.1
expect "the current checkout at a -SNAPSHOT is refused" 1 "is not a release" at_tag --dry-run
expect "a tag whose VERSION_NAME is a -SNAPSHOT is refused" 1 "'0.10.0-SNAPSHOT' is not a release" \
  at_tag --dry-run v0.9.1
expect "a release tag builds both samples against Maven Central" 0 \
  "(cd samples/whisper-only-minimal && gradle-strict.sh -Pkggml.sdk=central -Pkggml.requireRuntime=true" \
  at_tag --dry-run v0.9.0
if grep -qF "check :androidApp:assembleDebug desktopJar" "${WORK}/out"; then
  ok "...the showcase also builds its desktop jar"
else ko "...the showcase also builds its desktop jar"; fi
if grep -qF "(cd samples/kggml-showcase && gradle-strict.sh -Pkggml.sdk=central -Pkggml.requireRuntime=true \
--console=plain check :androidApp:assembleDebug desktopJar)" "${WORK}/out"; then
  ok "...the showcase command is exactly that on Linux"
else ko "...the showcase command is exactly that on Linux"; fi
if ! grep -q 'linkDebugFramework\|build-sample-apps' "${WORK}/out"; then
  ok "...no iOS link or Xcode build off macOS"
else ko "...no iOS link or Xcode build off macOS"; fi
if grep -qF "(cd samples/whisper-only-minimal && gradle-strict.sh -Pkggml.sdk=central -Pkggml.requireRuntime=true \
--console=plain check :androidApp:assembleDebug)" "${WORK}/out"; then
  ok "...and not naming a task the minimal build does not have"
else ko "...and not naming a task the minimal build does not have"; fi
if [[ "$(git -C "${repo}" worktree list | wc -l)" -eq 1 ]]; then ok "...and the temporary worktree is removed"; else
  ko "...and the temporary worktree is removed"
  git -C "${repo}" worktree list >&2
fi
expect "on macOS both samples also link their iOS frameworks" 0 \
  "(cd samples/whisper-only-minimal && gradle-strict.sh -Pkggml.sdk=central -Pkggml.requireRuntime=true \
--console=plain check :androidApp:assembleDebug linkDebugFrameworkIosArm64 linkDebugFrameworkIosSimulatorArm64)" \
  at_tag_macos --dry-run v0.9.0
if grep -qF "(cd samples/kggml-showcase && gradle-strict.sh -Pkggml.sdk=central -Pkggml.requireRuntime=true \
--console=plain check :androidApp:assembleDebug desktopJar linkDebugFrameworkIosArm64 \
linkDebugFrameworkIosSimulatorArm64)" "${WORK}/out"; then
  ok "...the showcase too"
else ko "...the showcase too"; fi
if grep -qxF "KGGML_SDK=central scripts/ios/build-sample-apps.sh all" "${WORK}/out"; then
  ok "...and both Xcode apps are built against Maven Central"
else ko "...and both Xcode apps are built against Maven Central"; fi
expect "on macOS a tag whose samples predate #285 is not built" 0 "predate the static Apple klibs" \
  at_tag_macos --dry-run v0.8.0
if ! grep -q 'gradle-strict.sh\|build-sample-apps' "${WORK}/out"; then
  ok "...no Gradle or Xcode build for it"
else ko "...no Gradle or Xcode build for it"; fi
expect "off macOS that tag still builds" 0 "(cd samples/kggml-showcase && gradle-strict.sh" at_tag --dry-run v0.8.0
expect "an unknown tag is refused" 1 "not found" at_tag --dry-run v9.9.9
mkdir -p "${HOME}/.m2/repository/com/donfuldauer/kggml-bom/0.9.0"
expect "a copy of the release in Maven local is refused" 1 "Maven local holds Kggml 0.9.0" at_tag --dry-run v0.9.0

echo
echo "samples-at-tag.sh: ${passed} passed, ${failed} failed"
((failed == 0))
