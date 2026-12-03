#!/usr/bin/env bash
# Runs ./gradlew (of the current directory, so it works for the root build and the standalone sample builds) with
# `--warning-mode all` and fails when the build prints a Gradle deprecation warning that is not listed in
# scripts/ci/gradle-deprecations-allowlist.txt (issue #152). It is the CI form of `--warning-mode=fail` that
# tolerates only the known deprecations coming from third-party plugins we cannot fix (each allowlist entry names
# the plugin and the release that fixes it); those stay visible in the log. A deprecated API used by our own build
# logic (e.g. an eager `tasks.create`) fails the run, even when Gradle itself succeeded.
#
# Local builds stay lenient: gradle.properties does not set org.gradle.warning.mode. Shared by ci.yml and
# ./scripts/ci-local.sh (root-build and sample-build steps), and by scripts/ci/coverage.sh and stage-release.sh.
# Works on Linux, macOS and Windows (Git Bash).
#
# Usage: scripts/ci/gradle-strict.sh <gradle args...>
#   KGGML_GRADLE_DEPRECATIONS=warn  report unlisted deprecations without failing (escape hatch for a one-off run)
#   KGGML_GRADLE_ALLOWLIST=<file>   use another allowlist (tests)
#   KGGML_GRADLEW=<path>            Gradle launcher to run instead of ./gradlew (tests)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
allowlist="${KGGML_GRADLE_ALLOWLIST:-${SCRIPT_DIR}/gradle-deprecations-allowlist.txt}"
gradlew="${KGGML_GRADLEW:-./gradlew}"

# The caller's own --warning-mode wins (Gradle rejects a repeated one); otherwise print every deprecation.
mode_args=(--warning-mode all)
for arg in "$@"; do
  [[ "${arg}" == --warning-mode || "${arg}" == --warning-mode=* ]] && mode_args=()
done

log="$(mktemp)"
trap 'rm -f "${log}"' EXIT

set +e
"${gradlew}" ${mode_args[@]+"${mode_args[@]}"} "$@" 2>&1 | tee "${log}"
status=${PIPESTATUS[0]}
set -e

# Gradle / plugin deprecation lines. Kotlin compiler warnings (`w: `) count only for the build logic itself
# (`*.gradle.kts` scripts and the build-logic included build): that is where a deprecated Gradle API such as an
# eager `tasks.create` shows up (Gradle 9 reports it only as a script compiler warning), and -Pkggml.werror does not
# cover it. Warnings in library / sample sources are -Pkggml.werror's job.
# Native toolchain output that Gradle tasks relay (CMake / Ninja builds of the engines) is not a Gradle deprecation
# either: clang / GCC diagnostics (`<file>:<line>:<col>: warning: ... is deprecated [-Wdeprecated-...]`, e.g. from a
# header bundled under third_party/), the source excerpt they print (`  24314 | ...`), MSVC diagnostics
# (`<file>(<line>[,<col>]): warning C4996: The POSIX name for this item is deprecated`) and linker warnings. The
# native builds' own warning policy covers those.
native_re='^[^[:space:]].*:[0-9]+(:[0-9]+)?: (fatal )?(warning|note|remark|error): |'
native_re+='^[^[:space:]].*\([0-9]+(,[0-9]+)?\) ?: (fatal )?(warning|note|error) [A-Z]+[0-9]+: |'
native_re+='^[[:space:]]*[0-9]+ \| |^(ld|ld64|ld64\.lld|ld\.lld|lld-link|link|LINK)(\.exe)?: (warning|note)'
deprecation_re='has been deprecated|is deprecated|scheduled to be removed in Gradle|will fail with an error in Gradle'
patterns=()
if [[ -f "${allowlist}" ]]; then
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$'\r'}"
    [[ -z "${line//[[:space:]]/}" || "${line}" == \#* ]] && continue
    patterns+=("${line}")
  done <"${allowlist}"
fi

unlisted=()
allowed=0
while IFS= read -r line; do
  line="${line%$'\r'}"
  if [[ "${line}" =~ ^[we]:\  ]]; then
    [[ "${line}" =~ ^w:\ .*(\.gradle\.kts:|build-logic/) ]] || continue
  elif [[ "${line}" =~ ${native_re} ]]; then
    continue
  fi
  matched=0
  for p in ${patterns[@]+"${patterns[@]}"}; do
    if grep -Eq -- "${p}" <<<"${line}"; then
      matched=1
      break
    fi
  done
  if [[ ${matched} -eq 1 ]]; then allowed=$((allowed + 1)); else unlisted+=("${line}"); fi
done < <(grep -E -- "${deprecation_re}" "${log}" || true)

if [[ ${allowed} -gt 0 ]]; then
  echo "gradle-strict: ${allowed} allowlisted third-party deprecation warning(s) (scripts/ci/gradle-deprecations-allowlist.txt)"
fi
if [[ ${#unlisted[@]} -gt 0 ]]; then
  {
    echo "gradle-strict: ${#unlisted[@]} Gradle deprecation warning(s) not in the allowlist:"
    printf '  %s\n' "${unlisted[@]}" | sort -u
    echo "Fix the deprecated API (run with --stacktrace to see where it is called). Only a deprecation coming from a"
    echo "third-party plugin we cannot change may be added to the allowlist, naming the release that fixes it."
  } >&2
  if [[ "${KGGML_GRADLE_DEPRECATIONS:-fail}" != warn && ${status} -eq 0 ]]; then
    status=1
  fi
fi
exit "${status}"
