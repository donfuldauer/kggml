#!/usr/bin/env bash
# Tests for scripts/ci/verify-docs.sh against small throwaway git repositories.
#
# Asserts the audit passes for a clean repository (and for this repository), and FAILS for: a broken relative link,
# a broken heading anchor, a local machine path and a TODO in a user-facing document, an unpublished artifact id, a
# wrong BOM version, a Kotlin / Android API badge that disagrees with the version catalog, a README Kotlin block without a snippet marker, a README block that drifted from its compiled
# snippet, an unused snippet region, and public declarations (function, property, constructor property) without
# KDoc. Also asserts --fix rewrites the README's catalog-derived versions and leaves an up-to-date README alone.
#
# Usage: scripts/tests/test-verify-docs.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIT="${REPO_ROOT}/scripts/ci/verify-docs.sh"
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

# make_repo <dir>: a clean repository the audit accepts.
make_repo() {
  local dir="$1"
  mkdir -p "${dir}/kggml-bom" "${dir}/docs" "${dir}/docs-snippets/src" "${dir}/kggml-demo/src/commonMain/kotlin"
  git -C "${dir}" init -q
  printf 'GROUP=com.donfuldauer\nVERSION_NAME=1.3.0-SNAPSHOT\nLATEST_RELEASE=1.2.3\n' >"${dir}/gradle.properties"
  cat >"${dir}/kggml-bom/build.gradle.kts" <<'EOF'
val kggmlLibraryModules: List<String> = listOf(
    ":kggml-core-api",
    ":kggml-demo",
)
EOF
  cat >"${dir}/README.md" <<'EOF'
# Demo

See [the guide](docs/GUIDE.md#getting-started), [the API section](#api) and <https://example.invalid/>.

## API

<!-- snippet: hello -->
```kotlin
implementation(platform("com.donfuldauer:kggml-bom:1.2.3"))
println("hello")
```

```bash
echo "shell blocks are not snippets"
```
EOF
  cat >"${dir}/docs/GUIDE.md" <<'EOF'
# Guide

## Getting started

Back to the [README](../README.md).
EOF
  cat >"${dir}/docs-snippets/src/Hello.kt" <<'EOF'
fun main() {
    // snippet:start hello
    implementation(platform("com.donfuldauer:kggml-bom:1.2.3"))
    println("hello")
    // snippet:end hello
}
EOF
  cat >"${dir}/kggml-demo/src/commonMain/kotlin/Demo.kt" <<'EOF'
package demo

/**
 * A demo.
 *
 * @property name the name.
 * @property size the size.
 */
public data class Demo(
    val name: String,
    public val size: Int,
) {
    /** Says hello. */
    public fun hello(): String = "hi"

    public companion object {
        /** The default. */
        public val DEFAULT: Demo = Demo("d", 1)
    }

    override fun toString(): String = name
}

/** Documented. */
@Suppress("unused")
public fun topLevel(): Int = 1

internal fun notPublic(): Int = 2
EOF
  git -C "${dir}" add -A
}

# expect <name> <pass|fail> <dir> [pattern]: run the audit on <dir>; for failures, also require <pattern> in stderr.
expect() {
  local name="$1" want="$2" dir="$3" pattern="${4:-}" out rc=0
  out="$(KGGML_DOCS_AUDIT_ROOT="${dir}" "${AUDIT}" 2>&1)" || rc=$?
  if [[ "${want}" == pass ]]; then
    if [[ ${rc} -eq 0 ]]; then ok "${name}"; else
      ko "${name}: expected pass, got:"
      echo "${out}" >&2
    fi
    return
  fi
  if [[ ${rc} -eq 0 ]]; then
    ko "${name}: expected failure, audit passed"
    return
  fi
  if [[ -n "${pattern}" ]] && ! grep -qE -- "${pattern}" <<<"${out}"; then
    ko "${name}: failed without '${pattern}':"
    echo "${out}" >&2
    return
  fi
  ok "${name}"
}

# case_repo <name>: a fresh clean repository for one failure case.
case_repo() {
  local dir="${WORK}/$1"
  make_repo "${dir}"
  echo "${dir}"
}

echo "verify-docs.sh tests"

expect "clean repository passes" pass "$(case_repo clean)"

d="$(case_repo broken-link)"
sed -i.bak 's|docs/GUIDE.md#getting-started|docs/MISSING.md|' "${d}/README.md" && git -C "${d}" add -A
expect "broken relative link fails" fail "${d}" "broken link 'docs/MISSING.md'"

d="$(case_repo broken-anchor)"
sed -i.bak 's|#getting-started|#getting-going|' "${d}/README.md" && git -C "${d}" add -A
expect "broken anchor fails" fail "${d}" "broken anchor '#getting-going'"

d="$(case_repo local-path)"
echo "Built in /home/someone/kggml." >>"${d}/README.md" && git -C "${d}" add -A
expect "local machine path fails" fail "${d}" "absolute local machine path"

d="$(case_repo todo)"
echo "TODO: write this section." >>"${d}/README.md" && git -C "${d}" add -A
expect "TODO placeholder fails" fail "${d}" "unfinished placeholder"

d="$(case_repo unknown-artifact)"
# shellcheck disable=SC2016 # literal backticks: a Markdown code span
echo 'Add `com.donfuldauer:kggml-server` to your build.' >>"${d}/README.md" && git -C "${d}" add -A
expect "unpublished artifact fails" fail "${d}" "kggml-server is not a published artifact"

d="$(case_repo wrong-version)"
sed -i.bak 's/1\.2\.3/9.9.9/' "${d}/README.md" "${d}/docs-snippets/src/Hello.kt" && git -C "${d}" add -A
expect "wrong BOM version fails" fail "${d}" "does not match LATEST_RELEASE=1.2.3"

# The samples pin LATEST_RELEASE while VERSION_NAME is a -SNAPSHOT (they build against the checkout there), and
# VERSION_NAME itself on a release commit (prepare-release.yml), so a release tag builds that release from Maven Central.
d="$(case_repo wrong-sample-version)"
mkdir -p "${d}/samples/demo/gradle" && printf '[versions]\nkggml = "1.2.2"\n' >"${d}/samples/demo/gradle/libs.versions.toml"
git -C "${d}" add -A
expect "sample version catalog behind LATEST_RELEASE fails" fail "${d}" "Kggml version 1.2.2 is not 1.2.3"

d="$(case_repo sample-next-version-on-snapshot)"
mkdir -p "${d}/samples/demo/gradle" && printf '[versions]\nkggml = "1.3.0"\n' >"${d}/samples/demo/gradle/libs.versions.toml"
git -C "${d}" add -A
expect "-SNAPSHOT with the samples at the next version fails" fail "${d}" "Kggml version 1.3.0 is not 1.2.3"

d="$(case_repo sample-release-commit)"
mkdir -p "${d}/samples/demo/gradle" && printf '[versions]\nkggml = "1.3.0"\n' >"${d}/samples/demo/gradle/libs.versions.toml"
sed -i.bak 's/^VERSION_NAME=.*/VERSION_NAME=1.3.0/' "${d}/gradle.properties" && git -C "${d}" add -A
expect "release commit with the samples at VERSION_NAME passes" pass "${d}" ""

d="$(case_repo sample-release-commit-at-latest)"
mkdir -p "${d}/samples/demo/gradle" && printf '[versions]\nkggml = "1.2.3"\n' >"${d}/samples/demo/gradle/libs.versions.toml"
sed -i.bak 's/^VERSION_NAME=.*/VERSION_NAME=1.3.0/' "${d}/gradle.properties" && git -C "${d}" add -A
expect "release commit with the samples at LATEST_RELEASE fails" fail "${d}" "Kggml version 1.2.3 is not 1.3.0"

d="$(case_repo right-sample-version)"
mkdir -p "${d}/samples/demo/gradle" && printf '[versions]\nkggml = "1.2.3"\n' >"${d}/samples/demo/gradle/libs.versions.toml"
printf '\nval kggmlVersion = "1.2.3"\n' >>"${d}/docs-snippets/src/Hello.kt" && git -C "${d}" add -A
expect "version pins at LATEST_RELEASE pass" pass "${d}" ""

d="$(case_repo badges)"
mkdir -p "${d}/gradle" && printf '[versions]\nkotlin = "2.5.0"\nandroid-minSdk = "26"\n' >"${d}/gradle/libs.versions.toml"
sed -i.bak '1a\
![Kotlin](https://img.shields.io/badge/Kotlin-2.5.0-7F52FF) ![API](https://img.shields.io/badge/API-26%2B-green)
' "${d}/README.md"
printf '%s\n' '' 'Kggml is built with Kotlin 2.5.0.' '' '| Your targets | Minimum Kotlin |' '| --- | --- |' \
  '| Android, JVM | 2.4.0 |' '| iOS, macOS (Kotlin/Native) | 2.5.0 |' >>"${d}/README.md"
git -C "${d}" add -A
expect "badges matching the version catalog pass" pass "${d}" ""
sed -i.bak 's/kotlin = "2.5.0"/kotlin = "2.6.0"/' "${d}/gradle/libs.versions.toml" && git -C "${d}" add -A
expect "stale Kotlin badge fails" fail "${d}" "Kotlin badge says 2.5.0, gradle/libs.versions.toml kotlin = 2.6.0"
sed -i.bak 's/kotlin = "2.6.0"/kotlin = "2.5.0"/; s/android-minSdk = "26"/android-minSdk = "28"/' \
  "${d}/gradle/libs.versions.toml" && git -C "${d}" add -A
expect "stale Android API badge fails" fail "${d}" "Android API badge says 26"

# Issue #246: the README's minimum consumer Kotlin versions follow the catalog's kotlin.
sed -i.bak 's/android-minSdk = "28"/android-minSdk = "26"/' "${d}/gradle/libs.versions.toml" && git -C "${d}" add -A
expect "minimum Kotlin versions matching the catalog pass" pass "${d}" ""
sed -i.bak 's/^Kggml is built with Kotlin 2.5.0/Kggml is built with Kotlin 2.4.21/' "${d}/README.md" && git -C "${d}" add -A
expect "stale built-with Kotlin fails" fail "${d}" "says Kggml is built with Kotlin 2.4.21, gradle/libs.versions.toml kotlin = 2.5.0"
sed -i.bak 's/^Kggml is built with Kotlin 2.4.21/Kggml is built with Kotlin 2.5.0/; s/^| Android, JVM | 2.4.0 |/| Android, JVM | 2.3.0 |/' \
  "${d}/README.md" && git -C "${d}" add -A
expect "stale Android/JVM minimum fails" fail "${d}" "minimum Kotlin for Android, JVM says 2.3.0, but a build with Kotlin 2.5.0 needs 2.4.0"
sed -i.bak 's/^| Android, JVM | 2.3.0 |/| Android, JVM | 2.4.0 |/; s/^| iOS, macOS (Kotlin\/Native) | 2.5.0 |/| iOS, macOS (Kotlin\/Native) | 2.4.0 |/' \
  "${d}/README.md" && git -C "${d}" add -A
expect "stale Kotlin/Native minimum fails" fail "${d}" "says 2.4.0, but a build with Kotlin 2.5.0 needs 2.5.0"
# shellcheck disable=SC2016 # literal backticks: a Markdown code span in the README table
sed -i.bak 's/^| iOS, macOS (Kotlin\/Native) | 2.4.0 |/| iOS, macOS (Kotlin\/Native) | 2.5.0 | `Incompatible ABI version 2.4.0` |/' \
  "${d}/README.md" && git -C "${d}" add -A
expect "stale klib ABI version in the Kotlin/Native error fails" fail "${d}" "quotes klib ABI version 2.4.0, but a build with Kotlin 2.5.0 has ABI version 2.5.0"
sed -i.bak '/^| iOS, macOS (Kotlin\/Native)/d' "${d}/README.md" && git -C "${d}" add -A
expect "missing Kotlin/Native minimum row fails" fail "${d}" "has no '| iOS, macOS (Kotlin/Native) | <version> |' row"

# --fix rewrites the README's catalog-derived versions (badges, built-with Kotlin, minimum Kotlin rows), then audits.
d="$(case_repo fix)"
mkdir -p "${d}/gradle" && printf '[versions]\nkotlin = "2.6.0"\nandroid-minSdk = "28"\n' >"${d}/gradle/libs.versions.toml"
sed -i.bak '1a\
![Kotlin](https://img.shields.io/badge/Kotlin-2.5.0-7F52FF) ![API](https://img.shields.io/badge/API-26%2B-green)
' "${d}/README.md"
# shellcheck disable=SC2016 # literal backticks: a Markdown code span in the README table
printf '%s\n' '' 'Kggml is built with Kotlin 2.5.0.' '' '| Your targets | Minimum Kotlin |' '| --- | --- |' \
  '| Android, JVM | 2.4.0 |' '| iOS, macOS (Kotlin/Native) | 2.5.0 | `Incompatible ABI version 2.5.0` |' >>"${d}/README.md"
rm -f "${d}/README.md.bak"
git -C "${d}" add -A
expect "stale catalog-derived versions fail without --fix" fail "${d}" "Kotlin badge says 2.5.0"
# shellcheck disable=SC2016 # literal backticks: a Markdown code span in the README table
if out="$(KGGML_DOCS_AUDIT_ROOT="${d}" "${AUDIT}" --fix 2>&1)" \
  && grep -qF 'README.md:2: Kotlin badge 2.5.0 -> 2.6.0' <<<"${out}" \
  && grep -qF 'badge/Kotlin-2.6.0-7F52FF) ![API](https://img.shields.io/badge/API-28%2B-green)' "${d}/README.md" \
  && grep -qxF 'Kggml is built with Kotlin 2.6.0.' "${d}/README.md" \
  && grep -qxF '| Android, JVM | 2.5.0 |' "${d}/README.md" \
  && grep -qxF '| iOS, macOS (Kotlin/Native) | 2.6.0 | `Incompatible ABI version 2.6.0` |' "${d}/README.md"; then
  ok "--fix rewrites badges, built-with Kotlin and minimum Kotlin rows from the catalog"
else
  ko "--fix did not rewrite the README from the catalog:"
  echo "${out:-}" >&2
  cat "${d}/README.md" >&2
fi
git -C "${d}" add -A
cp "${d}/README.md" "${WORK}/fixed-README.md"
if out="$(KGGML_DOCS_AUDIT_ROOT="${d}" "${AUDIT}" --fix 2>&1)" && ! grep -q -- '--fix:' <<<"${out}" \
  && cmp -s "${d}/README.md" "${WORK}/fixed-README.md"; then
  ok "--fix leaves an up-to-date README unchanged"
else
  ko "--fix changed an up-to-date README:"
  echo "${out:-}" >&2
fi
# A pre-release Kotlin: the whole version is written (the badge with shields.io's `--` for a dash), and only once.
sed -i.bak 's/kotlin = "2.6.0"/kotlin = "2.7.0-RC"/' "${d}/gradle/libs.versions.toml" && git -C "${d}" add -A
KGGML_DOCS_AUDIT_ROOT="${d}" "${AUDIT}" --fix >/dev/null 2>&1 || true
if out="$(KGGML_DOCS_AUDIT_ROOT="${d}" "${AUDIT}" --fix 2>&1)" && ! grep -q -- '--fix: README' <<<"${out}" \
  && grep -qF 'badge/Kotlin-2.7.0--RC-7F52FF)' "${d}/README.md" \
  && grep -qxF 'Kggml is built with Kotlin 2.7.0-RC.' "${d}/README.md" \
  && grep -qxF '| Android, JVM | 2.6.0 |' "${d}/README.md"; then
  ok "--fix writes a pre-release Kotlin version whole, once"
else
  ko "--fix mishandled the pre-release Kotlin 2.7.0-RC:"
  echo "${out:-}" >&2
  cat "${d}/README.md" >&2
fi
# Kotlin 3.0.0: the Android/JVM minimum (the last 2.x minor) cannot be derived: --fix leaves that row alone and says so.
sed -i.bak 's/kotlin = "2.7.0-RC"/kotlin = "3.0.0"/' "${d}/gradle/libs.versions.toml" && git -C "${d}" add -A
# shellcheck disable=SC2016 # literal backticks: a Markdown code span in the README table
if out="$(KGGML_DOCS_AUDIT_ROOT="${d}" "${AUDIT}" --fix 2>&1)" \
  && grep -qF 'cannot derive the minimum Kotlin for Android, JVM from Kotlin 3.0.0' <<<"${out}" \
  && grep -qF 'the minimum Kotlin for Android, JVM (2.6.0) cannot be derived from Kotlin 3.0.0' <<<"${out}" \
  && grep -qxF '| Android, JVM | 2.6.0 |' "${d}/README.md" \
  && grep -qxF '| iOS, macOS (Kotlin/Native) | 3.0.0 | `Incompatible ABI version 3.0.0` |' "${d}/README.md"; then
  ok "--fix keeps a minimum it cannot derive, and both it and the check say so"
else
  ko "--fix on Kotlin 3.0.0 did not keep the Android/JVM row, set the Kotlin/Native row, or note the manual step:"
  echo "${out:-}" >&2
  cat "${d}/README.md" >&2
fi

d="$(case_repo no-marker)"
# shellcheck disable=SC2016 # literal backticks: a Markdown code fence
printf '\n```kotlin\nprintln("unchecked")\n```\n' >>"${d}/README.md" && git -C "${d}" add -A
expect "README block without snippet marker fails" fail "${d}" "has no <!-- snippet"

d="$(case_repo drift)"
sed -i.bak 's/println("hello")/println("hello, world")/' "${d}/README.md" && git -C "${d}" add -A
expect "README block that drifted from its snippet fails" fail "${d}" "differs from snippet 'hello'"

d="$(case_repo unused)"
printf '// snippet:start orphan\nval x = 1\n// snippet:end orphan\n' >>"${d}/docs-snippets/src/Hello.kt" && git -C "${d}" add -A
expect "unused snippet region fails" fail "${d}" "snippet 'orphan' is not used"

d="$(case_repo undocumented-fun)"
sed -i.bak 's|^/\*\* Documented. \*/$||' "${d}/kggml-demo/src/commonMain/kotlin/Demo.kt" && git -C "${d}" add -A
expect "public function without KDoc fails" fail "${d}" "public fun 'topLevel' has no KDoc"

d="$(case_repo undocumented-property)"
sed -i.bak 's|^        /\*\* The default. \*/$||' "${d}/kggml-demo/src/commonMain/kotlin/Demo.kt" && git -C "${d}" add -A
expect "public property without KDoc fails" fail "${d}" "public property 'DEFAULT' has no KDoc"

d="$(case_repo undocumented-ctor-property)"
sed -i.bak '/@property size the size./d' "${d}/kggml-demo/src/commonMain/kotlin/Demo.kt" && git -C "${d}" add -A
expect "constructor property without @property fails" fail "${d}" "public property 'size' has no KDoc"

d="$(case_repo multiline-annotation)"
printf '\n/** Documented above a multi-line annotation. */\n@RequiresOptIn(\n    message = "experimental",\n)\n@Retention(AnnotationRetention.BINARY)\npublic annotation class Marker\n' \
  >>"${d}/kggml-demo/src/commonMain/kotlin/Demo.kt" && git -C "${d}" add -A
expect "KDoc above a multi-line annotation passes" pass "${d}"

d="$(case_repo multiline-annotation-undocumented)"
printf '\n@RequiresOptIn(\n    message = "experimental",\n)\npublic annotation class Marker\n' \
  >>"${d}/kggml-demo/src/commonMain/kotlin/Demo.kt" && git -C "${d}" add -A
expect "multi-line annotation without KDoc fails" fail "${d}" "public class 'Marker' has no KDoc"

expect "this repository passes" pass "${REPO_ROOT}"

echo "${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
