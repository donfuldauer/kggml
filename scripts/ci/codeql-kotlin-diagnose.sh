#!/usr/bin/env bash
# Called only after CodeQL's isolated Kotlin compilation fails (codeql.yml, analyze-kotlin). The extractor is a compiler
# plugin. Gradle may only say "Compilation in Kotlin daemon has failed", so require CodeQL's own version diagnostic
# before skipping the scan. A missing database, malformed diagnostic or any other failure must still fail the job.
#
# Usage: scripts/ci/codeql-kotlin-diagnose.sh <codeql database directory>
# Exit 0 for an unsupported compiler, 1 for another build failure, 2 for bad usage.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <codeql database directory>" >&2
  exit 2
fi
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kotlin="$(sed -nE 's/^kotlin[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "${repo_root}/gradle/libs.versions.toml" | head -n 1)"
[[ -n "${kotlin}" ]] || kotlin="(unknown)"

# The extractor names its JSON files after the diagnostic (including numbered copies) or puts the id in source.id.
# A log message mentioning the marker or a file elsewhere in the database is not evidence of a version mismatch.
if ! detail="$(
  python3 -I - "$1" <<'PY'
import json
import re
import sys
from pathlib import Path

for path in (Path(sys.argv[1]) / "java" / "diagnostic").rglob("*.json"):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if not isinstance(data, dict):
        continue
    source = data.get("source")
    diagnostic = source.get("id", "") if isinstance(source, dict) else ""
    if re.fullmatch(r"kotlin-version-too-(new|old)(-\d+)?", path.stem) or (
        isinstance(diagnostic, str) and diagnostic.rsplit("/", 1)[-1] in ("kotlin-version-too-new", "kotlin-version-too-old")
    ):
        message = data.get("plaintextMessage") or data.get("markdownMessage") or ""
        print(" ".join(str(message).split())[:500])
        sys.exit(0)
sys.exit(1)
PY
)"; then
  echo "codeql-kotlin-diagnose: no unsupported Kotlin version diagnostic under $1; see the Gradle failure above." >&2
  exit 1
fi

title="CodeQL JVM scan skipped for Kotlin ${kotlin}"
message="The CodeQL extractor does not support Kotlin ${kotlin}. Java and Kotlin were not scanned. The next run will retry."
echo "::warning title=${title}::${message}${detail:+ CodeQL: ${detail}}"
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
if [[ -n "${GITHUB_OUTPUT-}" ]]; then
  echo "unsupported=true" >>"${GITHUB_OUTPUT}"
fi
# The init post-action otherwise uploads a failed SARIF whenever analyze did not run. Keep failure reporting
# enabled for every other build or analysis error.
if [[ -n "${GITHUB_ENV-}" ]]; then
  echo "CODEQL_ACTION_SKIP_GENERATE_FAILED_SARIF=true" >>"${GITHUB_ENV}"
fi
