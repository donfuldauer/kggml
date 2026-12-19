#!/usr/bin/env bash
# Merged Kover coverage of every JVM-tested module (commonTest + jvmTest / desktopTest / integration tests, plus the
# Android local unit tests of the debug/release variants) -> build/reports/kover/{html,report.xml}, and prints the
# line / branch totals. With the host native builds present (build/native*, from build-host.sh) the native-backed
# tests and JNI bridges are covered too; pass -Pkggml.requireNative=true to make their absence an error.
# Floors: KGGML_MIN_LINE_COVERAGE / KGGML_MIN_BRANCH_COVERAGE=<percent> fail the run below them. When unset, they
# come from the checked-in scripts/ci/coverage-floor.env (ratchet policy: never lower a floor; raise it when
# coverage goes up by >= 1 point; docs/CI_WORKFLOWS.md). With $GITHUB_STEP_SUMMARY set, the totals are appended to it.
# Shared by ./scripts/ci-local.sh (step `coverage`) and ci.yml (Linux job, "Kover coverage"). Works on macOS, Linux
# and Windows (Git Bash) hosts.
#
# Usage: scripts/ci/coverage.sh [extra Gradle args...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=python.sh
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.8

# Checked-in floors, overridable from the environment (e.g. KGGML_MIN_LINE_COVERAGE=99 to prove the gate fails).
floor_file="${REPO_ROOT}/scripts/ci/coverage-floor.env"
env_line="${KGGML_MIN_LINE_COVERAGE:-}"
env_branch="${KGGML_MIN_BRANCH_COVERAGE:-}"
if [[ -f "${floor_file}" ]]; then
  # shellcheck source=coverage-floor.env
  source "${floor_file}"
fi
line_floor="${env_line:-${KGGML_MIN_LINE_COVERAGE:-0}}"
branch_floor="${env_branch:-${KGGML_MIN_BRANCH_COVERAGE:-0}}"

# Gradle rejects a repeated --console, and CI's $NATIVE_GRADLE_ARGS already carries one.
gradle_args=(koverXmlReport koverHtmlReport
  -x :kggml-runtime:buildNativeHost -x :kggml-whisper:buildNativeHost
  -x :kggml-llama:buildNativeHost -x :kggml-diffusion:buildNativeHost -x :kggml-upscaler:buildNativeHost
  -x :kggml-transcribe:buildNativeHost)
[[ " $* " == *" --console"* ]] || gradle_args+=(--console=plain)
# Through gradle-strict.sh: a Gradle deprecation outside the allowlist fails the run (issue #152).
"${REPO_ROOT}/scripts/ci/gradle-strict.sh" "${gradle_args[@]}" "$@"

kggml_python - "build/reports/kover/report.xml" "${line_floor}" "${branch_floor}" "${GITHUB_STEP_SUMMARY:-}" <<'PY'
import sys
import xml.etree.ElementTree as ET

report, line_floor, branch_floor, summary = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
root = ET.parse(report).getroot()
totals = {c.get("type"): (int(c.get("missed")), int(c.get("covered"))) for c in root.findall("counter")}

def pct(kind):
    missed, covered = totals.get(kind, (0, 0))
    return 100.0 * covered / max(1, missed + covered), covered, missed + covered

line, lc, lt = pct("LINE")
branch, bc, bt = pct("BRANCH")
print(f"Kover coverage: lines {line:.1f}% ({lc}/{lt}), branches {branch:.1f}% ({bc}/{bt})")
print(f"Floors: lines {line_floor:g}%, branches {branch_floor:g}%")
print("HTML report: build/reports/kover/html/index.html")

failures = []
if line < line_floor:
    failures.append(f"line coverage {line:.1f}% is below KGGML_MIN_LINE_COVERAGE={line_floor:g}%")
if branch < branch_floor:
    failures.append(f"branch coverage {branch:.1f}% is below KGGML_MIN_BRANCH_COVERAGE={branch_floor:g}%")

if summary:
    status = "FAIL" if failures else "PASS"
    with open(summary, "a", encoding="utf-8") as out:
        out.write("### Kover coverage\n\n")
        out.write("| Counter | Coverage | Covered / total | Floor |\n| --- | --- | --- | --- |\n")
        out.write(f"| Lines | {line:.1f}% | {lc} / {lt} | {line_floor:g}% |\n")
        out.write(f"| Branches | {branch:.1f}% | {bc} / {bt} | {branch_floor:g}% |\n\n")
        out.write(f"**{status}**. HTML report: the `coverage-report` artifact of this run.\n")
        for f in failures:
            out.write(f"\n- {f}\n")

if failures:
    sys.exit("FAIL: " + "; ".join(failures) + " (floors: scripts/ci/coverage-floor.env)")
PY
