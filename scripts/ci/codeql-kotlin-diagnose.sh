#!/usr/bin/env bash
# Explains a failed CodeQL java-kotlin build (codeql.yml, job `analyze-kotlin`, #357). CodeQL's Kotlin extractor runs
# as a compiler plugin, so a Kotlin version newer than the extractor supports fails the Kotlin compile itself, with
# only "Compilation in Kotlin daemon has failed" in the Gradle log. CodeQL then leaves a `kotlin-version-too-new`
# diagnostic in the database. This looks for it and turns it into a clear error annotation and step summary naming
# the project's Kotlin version (gradle/libs.versions.toml), so the failed run says why it failed.
#
# Usage: scripts/ci/codeql-kotlin-diagnose.sh <codeql database directory>
# Exits 0 after reporting what it found (the job is already failing), 2 on bad usage.
# GITHUB_STEP_SUMMARY, when set, gets the same explanation.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <codeql database directory>" >&2
  exit 2
fi
db_dir="$1"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kotlin="$(sed -nE 's/^kotlin[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "${repo_root}/gradle/libs.versions.toml" | head -n 1)"
[[ -n "${kotlin}" ]] || kotlin="(unknown)"

diagnostic=""
if [[ -d "${db_dir}" ]]; then
  # The file name or the diagnostic's id carries the marker, depending on the CodeQL release.
  diagnostic="$(find "${db_dir}" -path '*/diagnostic/*' -name '*.json' -name '*kotlin-version-too-new*' -print -quit)"
  if [[ -z "${diagnostic}" ]]; then
    diagnostic="$(grep -rlF --include='*.json' 'kotlin-version-too-new' "${db_dir}" 2>/dev/null | head -n 1 || true)"
  fi
fi

if [[ -z "${diagnostic}" ]]; then
  echo "codeql-kotlin-diagnose: no kotlin-version-too-new diagnostic under ${db_dir}; the build failed for another reason (see the Gradle log above)."
  exit 0
fi

# The extractor's own explanation, when the diagnostic carries one.
detail="$(python3 -I -c '
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        data = json.load(f)
except (OSError, ValueError):
    sys.exit(0)
print(" ".join(str(data.get(k, "")) for k in ("plaintextMessage", "markdownMessage") if data.get(k))[:500])
' "${diagnostic}")"

title="CodeQL does not support Kotlin ${kotlin} yet"
message="The CodeQL Kotlin extractor bundled with github/codeql-action does not support Kotlin ${kotlin} \
(gradle/libs.versions.toml), so the Kotlin compile fails under CodeQL. This resolves when a CodeQL release adds \
Kotlin ${kotlin} and Dependabot bumps github/codeql-action; do not downgrade Kotlin for the scan (#357)."
echo "::error title=${title}::${message}${detail:+ CodeQL: ${detail}}"
echo "codeql-kotlin-diagnose: found ${diagnostic}"
if [[ -n "${GITHUB_STEP_SUMMARY-}" ]]; then
  {
    echo "### ${title}"
    echo
    echo "${message}"
    if [[ -n "${detail}" ]]; then
      echo
      echo "CodeQL: ${detail}"
    fi
  } >>"${GITHUB_STEP_SUMMARY}"
fi
