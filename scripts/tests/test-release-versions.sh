#!/usr/bin/env bash
# Tests for scripts/ci/release_versions.py (the automated release workflows' version helper) against throwaway
# repositories: the release version a branch makes, the next -SNAPSHOT, version ordering, gradle.properties updates,
# and set-latest-release, whose result must pass verify_docs.py's coordinate check and leave NOTICE, other libraries'
# versions and longer version numbers alone.
#
# Usage: scripts/tests/test-release-versions.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOL="${REPO_ROOT}/scripts/ci/release_versions.py"
AUDIT="${REPO_ROOT}/scripts/ci/verify_docs.py"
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
expect_out() {
  local name="$1" want="$2"
  shift 2
  local got
  if got="$("$@" 2>"${WORK}/err")" && [[ "${got}" == "${want}" ]]; then ok "${name}"; else
    ko "${name} (got '${got}')"
    cat "${WORK}/err" >&2
  fi
}
expect_rc() {
  local name="$1" want="$2"
  shift 2
  local rc=0
  "$@" >"${WORK}/out" 2>&1 || rc=$?
  if [[ "${rc}" == "${want}" ]]; then ok "${name}"; else
    ko "${name} (exit ${rc}, want ${want})"
    cat "${WORK}/out" >&2
  fi
}
expect_grep() {
  local name="$1" pattern="$2" file="$3"
  if grep -q -- "${pattern}" "${file}"; then ok "${name}"; else ko "${name} (no '${pattern}' in ${file})"; fi
}

repo="${WORK}/repo"
export KGGML_DOCS_AUDIT_ROOT="${repo}"
tool() { python3 -I "${TOOL}" "$@"; }

# make_repo <VERSION_NAME> <LATEST_RELEASE>
make_repo() {
  rm -rf "${repo}"
  mkdir -p "${repo}/kggml-bom" "${repo}/docs-snippets" "${repo}/samples/app/gradle"
  printf 'GROUP=com.donfuldauer\nVERSION_NAME=%s\nLATEST_RELEASE=%s\n' "$1" "$2" >"${repo}/gradle.properties"
  printf 'val kggmlLibraryModules = listOf(":kggml-core-api", ":kggml-whisper")\n' >"${repo}/kggml-bom/build.gradle.kts"
  cat >"${repo}/README.md" <<'EOF'
# Kggml

Add `com.donfuldauer:kggml-bom:0.1.0` and `com.donfuldauer:kggml-whisper`. Release `0.1.0` (tag v0.1.0,
<https://github.com/donfuldauer/kggml/releases/download/v0.1.0/GgmlRuntime.xcframework.zip>).
Not ours: `org.example:lib:0.1.0`, version 10.1.0, 0.1.0.1.
EOF
  printf 'Third-party: libfoo 0.1.0 (MIT)\n' >"${repo}/NOTICE"
  printf 'implementation(platform("com.donfuldauer:kggml-bom:0.1.0"))\nval kggmlVersion = "0.1.0"\n' \
    >"${repo}/docs-snippets/Snippets.kts"
  printf '[versions]\nkggml = "0.1.0"\nother = "0.1.0"\n' >"${repo}/samples/app/gradle/libs.versions.toml"
  printf 'Downloads the published v0.1.0 XCFrameworks.\n' >"${repo}/samples/app/README.md"
  git -C "${repo}" init -q
  git -C "${repo}" add -A
}

# Portable in-place edit (BSD sed on macOS reads a bare -i's next argument as the backup suffix).
drop_latest_release() {
  sed -i.bak '/^LATEST_RELEASE=/d' "${repo}/gradle.properties" && rm -f "${repo}/gradle.properties.bak"
}

echo "==> release_versions.py"
make_repo 0.2.0-SNAPSHOT 0.1.0
expect_out "main releases VERSION_NAME without -SNAPSHOT" 0.2.0 tool release-version
expect_out "an explicit newer version is taken" 1.0.0 tool release-version --version 1.0.0
expect_rc "main refuses a version not newer than LATEST_RELEASE" 2 tool release-version --version 0.1.0
expect_rc "a non-semver version is refused" 2 tool release-version --version 0.2
expect_rc "a feature branch cannot release" 2 tool release-version --branch feature/x
make_repo 0.1.1 0.1.1
expect_out "a maintenance branch after a release makes the next patch" 0.1.2 tool release-version --branch release/0.1.x
expect_rc "a maintenance branch refuses another line's version" 2 tool release-version --branch release/0.1.x --version 0.2.0
make_repo 0.1.2-SNAPSHOT 0.2.0
expect_out "a maintenance branch at a -SNAPSHOT releases it" 0.1.2 tool release-version --branch release/0.1.x
make_repo 0.1.0 0.1.0
drop_latest_release
expect_out "a maintenance branch cut from a tag without LATEST_RELEASE (v0.1.0) releases its next patch" 0.1.1 \
  tool release-version --branch release/0.1.x

expect_out "next snapshot after 0.2.0" 0.3.0-SNAPSHOT tool next-snapshot 0.2.0
expect_out "next snapshot after 1.9.3" 1.10.0-SNAPSHOT tool next-snapshot 1.9.3
expect_rc "0.10.0 is newer than 0.9.0 (numeric order)" 0 tool newer 0.10.0 0.9.0
expect_rc "equal versions are not newer" 1 tool newer 0.2.0 0.2.0
expect_rc "an older patch is not newer" 1 tool newer 0.1.2 0.2.0
expect_rc "newer rejects a -SNAPSHOT" 2 tool newer 0.2.0-SNAPSHOT 0.1.0

make_repo 0.2.0 0.1.0
expect_rc "set-version" 0 tool set-version 0.3.0-SNAPSHOT
expect_out "get reads it back" 0.3.0-SNAPSHOT tool get VERSION_NAME
expect_rc "set-version refuses garbage" 2 tool set-version banana
expect_out "artifacts lists the BOM and its libraries" "kggml-bom kggml-core-api kggml-whisper" \
  bash -c "python3 -I '${TOOL}' artifacts | tr '\n' ' ' | sed 's/ \$//'"

make_repo 0.2.0 0.1.0
expect_rc "set-latest-release 0.2.0" 0 tool set-latest-release 0.2.0
expect_out "LATEST_RELEASE moved" 0.2.0 tool get LATEST_RELEASE
expect_out "VERSION_NAME untouched" 0.2.0 tool get VERSION_NAME
expect_grep "README coordinate moved" 'com.donfuldauer:kggml-bom:0.2.0`' "${repo}/README.md"
# shellcheck disable=SC2016 # literal backticks: Markdown code spans in the README
expect_grep "README prose and tag mentions moved" 'Release `0.2.0` (tag v0.2.0,' "${repo}/README.md"
expect_grep "README release URL moved" 'download/v0.2.0/GgmlRuntime' "${repo}/README.md"
expect_grep "other group untouched" 'org.example:lib:0.1.0' "${repo}/README.md"
expect_grep "longer versions untouched" 'version 10.1.0, 0.1.0.1.' "${repo}/README.md"
expect_grep "NOTICE untouched" 'libfoo 0.1.0' "${repo}/NOTICE"
expect_grep "snippet coordinate moved" 'kggml-bom:0.2.0"' "${repo}/docs-snippets/Snippets.kts"
expect_grep "snippet kggmlVersion moved" 'kggmlVersion = "0.2.0"' "${repo}/docs-snippets/Snippets.kts"
expect_grep "sample catalog kggml moved" '^kggml = "0.2.0"' "${repo}/samples/app/gradle/libs.versions.toml"
expect_grep "sample catalog other entry untouched" '^other = "0.1.0"' "${repo}/samples/app/gradle/libs.versions.toml"
expect_grep "sample README moved" 'published v0.2.0 XCFrameworks' "${repo}/samples/app/README.md"
expect_rc "the result passes verify_docs.py's coordinate check" 0 python3 -I "${AUDIT}" --only coordinates

# post-release.yml reads the artifact list from the released tag, whose gradle.properties may predate LATEST_RELEASE.
make_repo 0.1.0 0.1.0
drop_latest_release
expect_out "artifacts needs only the BOM (an older tag)" "kggml-bom kggml-core-api kggml-whisper" \
  bash -c "python3 -I '${TOOL}' artifacts | tr '\n' ' ' | sed 's/ \$//'"

make_repo 0.2.0 0.1.0
printf 'val unrelated = 1\n' >"${repo}/kggml-bom/build.gradle.kts"
expect_rc "artifacts refuses an unreadable BOM" 2 tool artifacts
expect_rc "set-latest-release refuses an unreadable BOM" 2 tool set-latest-release 0.2.0
expect_out "...without moving LATEST_RELEASE" 0.1.0 tool get LATEST_RELEASE
expect_grep "...or touching the documents" 'kggml-bom:0.1.0`' "${repo}/README.md"
expect_grep "...or the version pins" 'kggmlVersion = "0.1.0"' "${repo}/docs-snippets/Snippets.kts"

# The release pull request (prepare-release.yml) pins the samples to the release it makes; on main they pin
# LATEST_RELEASE. They also download the XCFrameworks Package.swift names.
make_repo 0.2.0-SNAPSHOT 0.1.0
expect_out "sample-version reads the samples' pin" 0.1.0 tool sample-version
expect_rc "main with the samples at LATEST_RELEASE passes verify_docs.py's coordinate check" 0 \
  python3 -I "${AUDIT}" --only coordinates
tool set-version 0.2.0
expect_rc "set-sample-version 0.2.0" 0 tool set-sample-version 0.2.0
expect_grep "sample catalog kggml moved to the release" '^kggml = "0.2.0"' \
  "${repo}/samples/app/gradle/libs.versions.toml"
expect_grep "...other entry untouched" '^other = "0.1.0"' "${repo}/samples/app/gradle/libs.versions.toml"
expect_out "...sample-version reads it back" 0.2.0 tool sample-version
expect_out "...LATEST_RELEASE untouched" 0.1.0 tool get LATEST_RELEASE
expect_rc "the release commit passes verify_docs.py's coordinate check" 0 python3 -I "${AUDIT}" --only coordinates
expect_rc "set-sample-version refuses garbage" 2 tool set-sample-version 0.2
tool set-sample-version 0.3.0 >/dev/null
expect_rc "verify_docs.py refuses a sample version other than VERSION_NAME on a release commit" 1 \
  python3 -I "${AUDIT}" --only coordinates
mkdir -p "${repo}/samples/other/gradle"
printf '[versions]\nkggml = "0.2.0"\n' >"${repo}/samples/other/gradle/libs.versions.toml"
git -C "${repo}" add -A
expect_rc "sample-version refuses samples pinning different versions" 2 tool sample-version

# A patch release while main prepares the next minor: set-latest-release keeps the samples on the release in preparation.
make_repo 0.2.0 0.1.0
tool set-sample-version 0.2.0 >/dev/null
expect_rc "set-latest-release 0.1.1 with the samples ahead" 0 tool set-latest-release 0.1.1
expect_grep "...keeps the sample pin of the release in preparation" '^kggml = "0.2.0"' \
  "${repo}/samples/app/gradle/libs.versions.toml"
expect_rc "...and passes verify_docs.py's coordinate check" 0 python3 -I "${AUDIT}" --only coordinates

sha() { printf '%064d' "$1"; }
# write_package <version> <sha digit>: a Package.swift naming that release's GgmlRuntime and KggmlWhisper
write_package() {
  {
    echo 'let package = Package(targets: ['
    for name in GgmlRuntime KggmlWhisper; do
      printf '    .binaryTarget(\n        name: "%s",\n' "${name}"
      printf '        url: "https://github.com/donfuldauer/kggml/releases/download/v%s/%s.xcframework.zip",\n' "$1" "${name}"
      printf '        checksum: "%s"\n    ),\n' "$(sha "$2")"
    done
    echo '])'
  } >"${repo}/Package.swift"
}
make_repo 0.3.0-SNAPSHOT 0.1.0
write_package 0.1.0 1
{
  echo 'val xcframeworksVersion = "0.1.0"'
  echo 'val pins = mapOf('
  # shellcheck disable=SC2016 # a literal Kotlin string template
  printf '    "GgmlRuntime" to "$releaseBaseUrl/GgmlRuntime.xcframework.zip|%s",\n' "$(sha 1)"
  echo '    "KggmlWhisper" to'
  # shellcheck disable=SC2016 # a literal Kotlin string template
  printf '        "$releaseBaseUrl/KggmlWhisper.xcframework.zip|%s",\n' "$(sha 1)"
  echo ')'
} >"${repo}/samples/app/build.gradle.kts"
git -C "${repo}" add -A
expect_rc "sample XCFramework pins matching Package.swift pass verify_docs.py" 0 python3 -I "${AUDIT}" --only coordinates
write_package 0.2.0 2
expect_rc "verify_docs.py refuses pins of another release than Package.swift's" 1 python3 -I "${AUDIT}" --only coordinates
expect_out "set-sample-xcframeworks updates the sample build" samples/app/build.gradle.kts tool set-sample-xcframeworks
expect_grep "...xcframeworksVersion moved" '^val xcframeworksVersion = "0.2.0"' "${repo}/samples/app/build.gradle.kts"
expect_grep "...GgmlRuntime checksum moved" "GgmlRuntime.xcframework.zip|$(sha 2)" "${repo}/samples/app/build.gradle.kts"
expect_grep "...KggmlWhisper checksum moved (wrapped line)" "KggmlWhisper.xcframework.zip|$(sha 2)" \
  "${repo}/samples/app/build.gradle.kts"
expect_rc "...and passes verify_docs.py" 0 python3 -I "${AUDIT}" --only coordinates
expect_out "set-sample-xcframeworks is idempotent" "" tool set-sample-xcframeworks
sed -i.bak "s/GgmlRuntime.xcframework.zip|$(sha 2)/GgmlRuntime.xcframework.zip|not-a-sha/" \
  "${repo}/samples/app/build.gradle.kts"
expect_rc "verify_docs.py refuses a malformed checksum" 1 python3 -I "${AUDIT}" --only coordinates
expect_grep "...naming it" "not a lowercase hex SHA-256" "${WORK}/out"
expect_out "set-sample-xcframeworks repairs it" samples/app/build.gradle.kts tool set-sample-xcframeworks
expect_rc "...and passes verify_docs.py" 0 python3 -I "${AUDIT}" --only coordinates

echo
echo "release_versions.py: ${passed} passed, ${failed} failed"
((failed == 0))
