#!/usr/bin/env bash
# Tests for scripts/ci/release_notes.py (changelog fragments, CHANGELOG.md and the GitHub release notes, docs/RELEASING.md
# "Release notes") against throwaway repositories, plus a render of the repository's own newest release.
#
# Covers: fragment and CHANGELOG.md validation; the pull request check (a fragment is required for published-module
# changes, an `### Upgrading` entry for removed API dump lines, and the label / trailer / variable that waive both);
# `release` (sections in order, known limitations copied, fragments deleted, empty releases refused); `render` (template
# conditions, upstream pin bumps from the previous tag's NOTICE, artifacts the template must list, unwrapped lines);
# and `import` (a maintenance release's section placed in version order).
#
# Usage: scripts/tests/test-release-notes.sh
# shellcheck disable=SC2016 # the fixtures and expected output are literal Markdown, backticks included
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOL="${REPO_ROOT}/scripts/ci/release_notes.py"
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
  if grep -qF -- "${pattern}" "${file}"; then ok "${name}"; else
    ko "${name} (no '${pattern}' in ${file})"
    cat "${file}" >&2
  fi
}
expect_no_grep() {
  local name="$1" pattern="$2" file="$3"
  if ! grep -qF -- "${pattern}" "${file}"; then ok "${name}"; else ko "${name} ('${pattern}' found in ${file})"; fi
}

repo="${WORK}/repo"
export KGGML_DOCS_AUDIT_ROOT="${repo}"
unset KGGML_CHANGELOG_SKIP
tool() { python3 -I "${TOOL}" "$@"; }
g() { git -C "${repo}" "$@"; }
commit() { g add -A && g commit -qm "$1"; }

notice() { # notice <whisper sha> [<extra row>]
  cat <<EOF
# Third-Party Notices and Attribution

| Component | Upstream Repository | License | Pinned Commit / Tag | Module |
| --- | --- | --- | --- | --- |
| \`ggml\` | https://github.com/ggml-org/ggml | MIT | \`bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4\` (tag \`v1.1.1\`, git submodule) | \`:kggml-runtime\` |
| \`whisper.cpp\` | https://github.com/ggml-org/whisper.cpp | MIT | \`$1\` (\`v1.9.6-$2\`, git submodule) | \`:kggml-whisper\` |
| \`stb_image\` (vendored) | https://github.com/nothings/stb | MIT | as vendored at llama.cpp \`7b74cb92d67384373e87512f4ffd2dbef756b944\` | \`:kggml-llama\` |
${3:-}

### Build- and test-only tooling (not redistributed)

| Component | Upstream Repository | License | Pinned Commit / Tag | Used By |
| --- | --- | --- | --- | --- |
| GoogleTest | https://github.com/google/googletest | BSD-3-Clause | \`063de7e9578f82b369302001269680b4b1553359\` (tag \`v1.18.0\`) | tests |
EOF
}

make_repo() {
  rm -rf "${repo}"
  mkdir -p "${repo}/kggml-bom" "${repo}/changelog.d" "${repo}/docs" "${repo}/scripts/ci" \
    "${repo}/kggml-whisper/src/commonMain" "${repo}/kggml-whisper/api" "${repo}/kggml-whisper/src/commonTest"
  g init -q -b main
  g config user.name test
  g config user.email test@example.com
  printf 'GROUP=com.donfuldauer\nVERSION_NAME=0.2.0-SNAPSHOT\nLATEST_RELEASE=0.1.0\n' >"${repo}/gradle.properties"
  printf 'val kggmlLibraryModules = listOf(":kggml-core-api", ":kggml-whisper")\n' >"${repo}/kggml-bom/build.gradle.kts"
  cat >"${repo}/README.md" <<'EOF'
# Kggml

### Minimum Kotlin version

Kggml is built with Kotlin 2.5.0 (the Kotlin badge above).

| Your targets | Minimum Kotlin | Why |
| --- | --- | --- |
| Android, JVM | 2.4.0 | metadata |
| iOS, macOS (Kotlin/Native) | 2.5.0 | klib ABI |
EOF
  cat >"${repo}/scripts/ci/release-notes-template.md" <<'EOF'
<!-- A comment the renderer drops, mentioning {{nothing}}. -->
Kggml {{version}}
<!-- if:summary -->
{{summary}}
<!-- end:summary -->
<!-- if:pre1 -->
PRE-1.0<!-- if:upgrading --> see {{upgrading_title}}<!-- end:upgrading -->.
<!-- end:pre1 -->
com.donfuldauer:kggml-bom com.donfuldauer:kggml-core-api com.donfuldauer:kggml-whisper
Kotlin: {{minimum_kotlin}}
<!-- if:highlights -->
## Highlights
{{highlights}}
<!-- end:highlights -->
<!-- if:security -->
## Security

{{security}}
<!-- end:security -->
<!-- if:upgrading -->
## {{upgrading_title}}
{{upgrading}}
<!-- end:upgrading -->
## Pins
{{pins}}
<!-- if:internal -->
## Quality & tooling
{{internal}}
<!-- end:internal -->
<!-- if:known_limitations -->
## Known limitations in {{version}}
{{known_limitations}}
<!-- end:known_limitations -->
https://github.com/{{repo}}<!-- if:previous --> compare v{{previous}}...v{{version}}<!-- end:previous -->
EOF
  cat >"${repo}/docs/KNOWN_LIMITATIONS.md" <<'EOF'
# Known limitations

Intro text.

- **PowerVR:** excluded from Vulkan
  by default.
- **macOS engines:** follow in #93.
EOF
  printf '# Changelog fragments\n\n### Not parsed\n' >"${repo}/changelog.d/README.md"
  cat >"${repo}/CHANGELOG.md" <<'EOF'
# Changelog

Intro.

## 0.1.0 — 2026-11-28

Initial release.

### New APIs

- Engines.
EOF
  notice 79b11911aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa 181-g79b11911 >"${repo}/NOTICE"
  echo 'class A' >"${repo}/kggml-whisper/src/commonMain/A.kt"
  printf 'public final class A {\n  public fun old(): kotlin/Unit\n}\n' >"${repo}/kggml-whisper/api/kggml-whisper.api"
  commit "release 0.1.0"
  g tag v0.1.0
}

echo "== validation"
make_repo
expect_rc "a clean repository passes" 0 tool check
printf '### Fixes\n\n- Fixed a crash (#1).\n' >"${repo}/changelog.d/fix.md"
expect_rc "a well-formed fragment passes" 0 tool check
printf -- '- No heading.\n' >"${repo}/changelog.d/bad.md"
expect_rc "a fragment without a section heading fails" 1 tool check
printf '### Bugfixes\n\n- x\n' >"${repo}/changelog.d/bad.md"
expect_rc "an unknown section fails" 1 tool check
expect_grep "  and names the allowed sections" "Platforms & distribution" "${WORK}/out"
printf '### Fixes\n\n- x\n\n### Fixes\n\n- y\n' >"${repo}/changelog.d/bad.md"
expect_rc "a repeated section fails" 1 tool check
printf '### Fixes\n\n### Performance\n\n- y\n' >"${repo}/changelog.d/bad.md"
expect_rc "an empty section fails" 1 tool check
printf '## Fixes\n\n- y\n' >"${repo}/changelog.d/bad.md"
expect_rc "a level-2 heading fails" 1 tool check
printf '### Fixes\n\n- y\n' >"${repo}/changelog.d/bad.txt"
rm "${repo}/changelog.d/bad.md"
expect_rc "a fragment that is not Markdown fails" 1 tool check
rm "${repo}/changelog.d/bad.txt"
printf '### Fixes\n\n```kotlin\n# not a heading\n```\n- y\n' >"${repo}/changelog.d/fence.md"
expect_rc "a # line in a code fence is not a heading" 0 tool check
rm "${repo}/changelog.d/fence.md"

cp "${repo}/CHANGELOG.md" "${WORK}/changelog"
printf '\n## Unreleased\n\n- x\n' >>"${repo}/CHANGELOG.md"
expect_rc "an Unreleased section in CHANGELOG.md fails" 1 tool check
expect_grep "  and points at changelog.d/" "changelog.d/" "${WORK}/out"
cp "${WORK}/changelog" "${repo}/CHANGELOG.md"
printf '\n## 0.2.0 — 2026-12-05\n\n### Fixes\n\n- x\n' >>"${repo}/CHANGELOG.md"
expect_rc "an older-first CHANGELOG.md fails" 1 tool check
cp "${WORK}/changelog" "${repo}/CHANGELOG.md"
sed -i 's/2026-11-28/2026-13-40/' "${repo}/CHANGELOG.md"
expect_rc "an impossible date fails" 1 tool check
cp "${WORK}/changelog" "${repo}/CHANGELOG.md"
sed -i 's/^# Changelog$/# Changes/' "${repo}/CHANGELOG.md"
expect_rc "a CHANGELOG.md without its title fails" 1 tool check
cp "${WORK}/changelog" "${repo}/CHANGELOG.md"
printf '\n## Notes\n' >>"${repo}/docs/KNOWN_LIMITATIONS.md"
expect_rc "a heading after the known limitations fails" 1 tool check
g checkout -q -- docs/KNOWN_LIMITATIONS.md

echo "== pull request check"
make_repo
g switch -qc feature
echo 'class A { fun new() {} }' >"${repo}/kggml-whisper/src/commonMain/A.kt"
expect_rc "an uncommitted published change without a fragment fails" 1 tool check --base main
expect_grep "  and names the file" "kggml-whisper/src/commonMain/A.kt" "${WORK}/out"
commit "feature"
expect_rc "a committed published change without a fragment fails (--head)" 1 tool check --base main --head HEAD
expect_rc "--skip (the no-changelog label) waives it" 0 tool check --base main --head HEAD --skip
expect_rc "KGGML_CHANGELOG_SKIP=1 waives it" 0 env KGGML_CHANGELOG_SKIP=1 python3 -I "${TOOL}" check --base main
g commit -q --allow-empty -m $'chore: internal\n\nChangelog: none'
expect_rc "a 'Changelog: none' trailer waives it" 0 tool check --base main --head HEAD
g reset -q --hard HEAD~1
printf '### New APIs\n\n- `A.new()`.\n' >"${repo}/changelog.d/feature.md"
commit "fragment"
expect_rc "a published change with a fragment passes" 0 tool check --base main --head HEAD

make_repo
g switch -qc tests-only
echo 'class T' >"${repo}/kggml-whisper/src/commonTest/T.kt"
echo '# docs' >"${repo}/kggml-whisper/README.md"
commit "tests"
expect_rc "test sources and docs need no fragment" 0 tool check --base main --head HEAD

make_repo
g switch -qc api-break
printf 'public final class A {\n  public fun renamed(): kotlin/Unit\n}\n' >"${repo}/kggml-whisper/api/kggml-whisper.api"
printf '### New APIs\n\n- `A.renamed()`.\n' >"${repo}/changelog.d/rename.md"
commit "rename"
expect_rc "a removed API dump line without an Upgrading entry fails" 1 tool check --base main --head HEAD
expect_grep "  and quotes the removed line" "public fun old()" "${WORK}/out"
printf '### New APIs\n\n- `A.renamed()`.\n\n### Upgrading\n\n- `A.old()` is now `A.renamed()`.\n' \
  >"${repo}/changelog.d/rename.md"
commit "upgrading"
expect_rc "with an Upgrading entry it passes" 0 tool check --base main --head HEAD
make_repo
g switch -qc api-add
printf 'public final class A {\n  public fun old(): kotlin/Unit\n  public fun added(): kotlin/Unit\n}\n' \
  >"${repo}/kggml-whisper/api/kggml-whisper.api"
printf '### New APIs\n\n- `A.added()`.\n' >"${repo}/changelog.d/add.md"
commit "add"
expect_rc "an API addition needs no Upgrading entry" 0 tool check --base main --head HEAD

echo "== release"
make_repo
expect_rc "release refuses an empty release" 2 tool release 0.2.0 --date 2026-12-05
printf '### Summary\n\nA summary.\n\n### Fixes\n\n- Fix B (#2).\n' >"${repo}/changelog.d/b.md"
printf '### Performance\n\n- Faster (#3).\n\n### Fixes\n\n- Fix A (#1).\n' >"${repo}/changelog.d/a.md"
printf '### Upgrading\n\n- Changed default (#4).\n' >"${repo}/changelog.d/c.md"
expect_rc "release folds the fragments into CHANGELOG.md" 0 tool release 0.2.0 --date 2026-12-05
expect_grep "  prints CHANGELOG.md" "CHANGELOG.md" "${WORK}/out"
expect_grep "  prints each deleted fragment" "changelog.d/a.md" "${WORK}/out"
if [[ ! -e "${repo}/changelog.d/a.md" && -e "${repo}/changelog.d/README.md" ]]; then
  ok "  deletes the fragments, keeps changelog.d/README.md"
else ko "  deletes the fragments, keeps changelog.d/README.md"; fi
cat >"${WORK}/want" <<'EOF'
## 0.2.0 — 2026-12-05

A summary.

### Fixes

- Fix A (#1).
- Fix B (#2).

### Performance

- Faster (#3).

### Upgrading

- Changed default (#4).

### Known limitations

- **PowerVR:** excluded from Vulkan
  by default.
- **macOS engines:** follow in #93.

## 0.1.0 — 2026-11-28
EOF
if sed -n '/^## 0.2.0/,/^## 0.1.0/p' "${repo}/CHANGELOG.md" | diff -u "${WORK}/want" - >"${WORK}/diff"; then
  ok "  section order, fragment order and known limitations"
else
  ko "  section order, fragment order and known limitations"
  cat "${WORK}/diff" >&2
fi
expect_rc "  the result passes the check" 0 tool check
expect_rc "release refuses a version CHANGELOG.md has" 2 tool release 0.2.0 --allow-empty
expect_rc "release --allow-empty makes an empty release" 0 tool release 0.2.1 --date 2026-12-06 --allow-empty
expect_grep "  with the known limitations only" "## 0.2.1 — 2026-12-06" "${repo}/CHANGELOG.md"
expect_rc "release refuses a bad date" 2 tool release 0.3.0 --date 2026-02-30 --allow-empty

echo "== render"
make_repo
printf '### Summary\n\nThis release is\nwrapped.\n\n### New APIs\n\n- **X** (#5): a long\n  entry.\n' >"${repo}/changelog.d/x.md"
printf '### Security\n\n- Out-of-bounds read in the GGUF parser (GHSA-xxxx-yyyy-zzzz, #8).\n\n### Internal\n\n- Lint (#6).\n' \
  >"${repo}/changelog.d/y.md"
notice 1978877400000000000000000000000000000000 184-g19788774 \
  '| `zlib` | https://github.com/madler/zlib | Zlib | `abcdef0123456789abcdef0123456789abcdef01` (tag `v1.3`) | x |' \
  >"${repo}/NOTICE"
expect_rc "render --unreleased previews the fragments" 0 tool render 0.2.0 --unreleased
tool render 0.2.0 --unreleased >"${WORK}/preview"
expect_grep "  joins the summary's wrapped lines" "This release is wrapped." "${WORK}/preview"
expect_grep "  joins a list item's continuation" "- **X** (#5): a long entry." "${WORK}/preview"
expect_grep "  lists the known limitations from docs/" "- **PowerVR:** excluded from Vulkan by default." "${WORK}/preview"
tool release 0.2.0 --date 2026-12-05 >/dev/null
commit "release 0.2.0"
expect_rc "render 0.2.0 --require-previous" 0 tool render 0.2.0 --require-previous --out "${WORK}/notes"
expect_grep "  version" "Kggml 0.2.0" "${WORK}/notes"
expect_grep "  pre-1.0 status" "PRE-1.0." "${WORK}/notes"
expect_no_grep "  no Upgrading link without an Upgrading entry" "Upgrading from" "${WORK}/notes"
expect_grep "  minimum Kotlin from the README" "**2.4.0** for Android, JVM; **2.5.0** for iOS, macOS (Kotlin/Native)" "${WORK}/notes"
expect_grep "  highlights" "## Highlights" "${WORK}/notes"
expect_grep "  internal" "- Lint (#6)." "${WORK}/notes"
expect_grep "  a Security section" "## Security" "${WORK}/notes"
expect_grep "  with the fixed vulnerability" "- Out-of-bounds read in the GGUF parser (GHSA-xxxx-yyyy-zzzz, #8)." "${WORK}/notes"
expect_grep "  an unchanged pin" '- `ggml`: `v1.1.1` (`bb877c0`)' "${WORK}/notes"
expect_grep "  a bumped pin" '- `whisper.cpp`: `v1.9.6-184-g19788774` (`1978877`) — **bumped** from `v1.9.6-181-g79b11911`' "${WORK}/notes"
expect_grep "  a new pin" '- `zlib`: `v1.3` (`abcdef0`) — **new**' "${WORK}/notes"
expect_no_grep "  no vendored or test-only component" "stb_image" "${WORK}/notes"
expect_no_grep "  no GoogleTest" "GoogleTest" "${WORK}/notes"
expect_grep "  the compare link" "compare v0.1.0...v0.2.0" "${WORK}/notes"
expect_no_grep "  drops the template's comments" "{{" "${WORK}/notes"
expect_no_grep "  no comment markers left" "<!--" "${WORK}/notes"

printf '### Upgrading\n\n- Renamed `A.old()` (#7).\n' >"${repo}/changelog.d/u.md"
tool release 1.0.0 --date 2026-12-20 >/dev/null
commit "release 1.0.0"
tool render 1.0.0 >"${WORK}/notes1" 2>"${WORK}/err1"
expect_no_grep "1.0.0: no pre-1.0 status" "PRE-1.0" "${WORK}/notes1"
expect_grep "1.0.0: Upgrading from the previous release" "## Upgrading from 0.2.0" "${WORK}/notes1"
expect_grep "1.0.0: without the previous tag, a warning" "no tag v0.2.0" "${WORK}/err1"
expect_no_grep "  and no bump marks" "bumped" "${WORK}/notes1"
expect_no_grep "  no Security section without a Security entry" "## Security" "${WORK}/notes1"
expect_rc "1.0.0 --require-previous fails without the tag" 2 tool render 1.0.0 --require-previous
expect_rc "render of a version CHANGELOG.md lacks fails" 2 tool render 9.9.9

notes_length() { python3 -I -c 'import sys; print(len(open(sys.argv[1], encoding="utf-8").read()))' "$1"; }
tool render 1.0.0 >"${WORK}/full" 2>/dev/null
full="$(notes_length "${WORK}/full")"
expect_rc "--max-chars at the notes' length" 0 tool render 1.0.0 --max-chars "${full}" --out "${WORK}/cut"
if cmp -s "${WORK}/full" "${WORK}/cut"; then ok "  leaves them alone"; else ko "  leaves them alone"; fi
expect_rc "--max-chars below it" 0 tool render 1.0.0 --max-chars "$((full - 1))" --out "${WORK}/cut"
expect_grep "  says that they are cut" "Preview cut here" "${WORK}/cut"
if (($(notes_length "${WORK}/cut") < full)); then ok "  keeps within the limit"; else ko "  keeps within the limit"; fi
cat >"${WORK}/shorten.py" <<'EOF'
import sys

sys.path.insert(0, sys.argv[1])
import release_notes

for opener, closer in (("```kotlin", "```"), ("~~~kotlin", "~~~"), ("````md", "````"), ("  ```kotlin", "  ```")):
    inner = "```" if closer == "````" else "code"
    notes = "\n".join(["## Title", "", opener, *[inner] * 60, closer, "", *["- entry"] * 60, ""])
    inside = 0
    for limit in range(200, len(notes)):
        short = release_notes.shorten(notes, "1.0.0", limit)
        kept, notice, _ = short.partition("\n\n**Preview cut here")
        lines = kept.split("\n")
        assert notice and len(short) <= limit, (opener, limit)
        assert lines.count(closer) == 1, (opener, limit)
        inside += lines[-1] == closer
    assert inside > 50, (opener, inside)
EOF
expect_rc "  and closes the code block it cuts, whatever its fence" 0 python3 -I "${WORK}/shorten.py" "${REPO_ROOT}/scripts/ci"
expect_rc "--max-chars with no room for any notes fails" 2 tool render 1.0.0 --max-chars 10

sed -i 's/com.donfuldauer:kggml-whisper//' "${repo}/scripts/ci/release-notes-template.md"
expect_rc "a template missing a published artifact fails" 2 tool render 0.2.0
expect_grep "  and names it" "kggml-whisper" "${WORK}/out"
g checkout -q -- scripts/ci/release-notes-template.md
echo '{{unknown}}' >>"${repo}/scripts/ci/release-notes-template.md"
expect_rc "an unknown placeholder fails" 2 tool render 0.2.0
g checkout -q -- scripts/ci/release-notes-template.md
echo '<!-- if:nope -->x<!-- end:nope -->' >>"${repo}/scripts/ci/release-notes-template.md"
expect_rc "an unknown condition fails" 2 tool render 0.2.0
g checkout -q -- scripts/ci/release-notes-template.md
echo '<!-- if:summary -->x' >>"${repo}/scripts/ci/release-notes-template.md"
expect_rc "an unbalanced condition fails" 2 tool render 0.2.0
g checkout -q -- scripts/ci/release-notes-template.md

echo "== import"
make_repo
cat >"${WORK}/other.md" <<'EOF'
# Changelog

Intro.

## 0.1.1 — 2026-12-01

### Fixes

- Patch fix (#9).

## 0.1.0 — 2026-11-28

Initial release.
EOF
printf '### Fixes\n\n- y\n' >"${repo}/changelog.d/y.md"
tool release 0.2.0 --date 2026-12-05 >/dev/null
expect_rc "import a maintenance release" 0 tool import 0.1.1 --from "${WORK}/other.md"
expect_grep "  prints CHANGELOG.md" "CHANGELOG.md" "${WORK}/out"
if grep '^## ' "${repo}/CHANGELOG.md" | tr '\n' '|' | grep -qF '## 0.2.0 — 2026-12-05|## 0.1.1 — 2026-12-01|## 0.1.0 — 2026-11-28|'; then
  ok "  in version order"
else ko "  in version order ($(grep '^## ' "${repo}/CHANGELOG.md" | tr '\n' '|'))"; fi
expect_rc "  the result passes the check" 0 tool check
cp "${repo}/CHANGELOG.md" "${WORK}/before"
expect_rc "importing it again changes nothing" 0 tool import 0.1.1 --from "${WORK}/other.md"
if cmp -s "${WORK}/before" "${repo}/CHANGELOG.md" && [[ ! -s "${WORK}/out" ]]; then ok "  (no output, same file)"; else
  ko "  (no output, same file)"
fi
expect_rc "importing a version the source lacks fails" 2 tool import 0.1.5 --from "${WORK}/other.md"

echo "== this repository"
unset KGGML_DOCS_AUDIT_ROOT
expect_rc "the repository's changelog, fragments and known limitations pass" 0 python3 -I "${TOOL}" check
newest="$(sed -n 's/^## \([0-9][0-9.]*\) — .*/\1/p' "${REPO_ROOT}/CHANGELOG.md" | head -n 1)"
expect_rc "the newest release (${newest}) renders" 0 python3 -I "${TOOL}" render "${newest}"
expect_rc "the pending fragments render" 0 python3 -I "${TOOL}" render 99.0.0 --unreleased

echo
echo "release_notes.py tests: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
