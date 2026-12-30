#!/usr/bin/env bash
# Tests for scripts/ci/report-nightly-failure.sh (the nightly full-matrix failure issue, docs/CI_WORKFLOWS.md "CI
# tiers") against a stub GitHub CLI: argument and environment checks, the failed jobs and merged pull requests in the
# body, a new issue when none is open, a comment on the open one otherwise, and the weekly CodeQL variant
# (WORKFLOW=codeql.yml, #357).
#
# Usage: scripts/tests/test-report-nightly-failure.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="${REPO_ROOT}/scripts/ci/report-nightly-failure.sh"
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

# The stub answers each `gh api` call by the endpoint (applying --jq to canned JSON with jq is not assumed: the stub
# returns what the real `--jq` would print) and logs every call to calls.log.
cat >"${WORK}/gh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
echo "$*" >>"${STUB_DIR}/calls.log"
method=GET
endpoint=""
shift # api
while [[ $# -gt 0 ]]; do
  case "$1" in
    -X) method="$2"; shift 2 ;;
    -f | --jq) shift 2 ;;
    *) endpoint="$1"; shift ;;
  esac
done
case "${method} ${endpoint}" in
  "GET repos/o/r/actions/runs/42/jobs"*) printf -- '- [%s](https://example/job/1)\n' "${STUB_JOB-macOS}" ;;
  "GET repos/o/r/actions/runs/41/jobs"*) echo skipped ;;
  "GET repos/o/r/actions/runs/40/jobs"*) echo "${STUB_JVM_RESULT-success}" ;;
  "GET repos/o/r/actions/workflows/ci.yml/runs"*) echo "${STUB_LAST_GREEN-}" ;;
  "GET repos/o/r/actions/workflows/codeql.yml/runs"*"per_page=100") printf '41\tcccccccccccccccc\n40\taaaaaaaaaaaaaaaa\n' ;;
  "GET repos/o/r/actions/workflows/codeql.yml/runs"*) echo "${STUB_LAST_GREEN-}" ;;
  "GET repos/o/r/compare/"*"page=1") # A full page (100 commits) leads to a second page.
    printf '2 Merge pull request #7 from o/feat/issue-7-x\n'
    for _ in $(seq 99); do printf '1 fix: something\n'; done ;;
  "GET repos/o/r/compare/"*"page=2") printf '1 Merge pull request #8 from a squash\n2 Merge pull request #9 from o/feat/issue-9-y\n' ;;
  "GET repos/o/r/compare/"*) echo "" ;;
  "GET repos/o/r/issues?"*) echo "${STUB_OPEN_ISSUE-}" ;;
  "POST repos/o/r/labels") echo '{}' ;;
  "POST repos/o/r/issues") echo "https://example/issues/100" ;;
  "POST repos/o/r/issues/"*"/comments") echo "https://example/issues/comment" ;;
  *) echo "unexpected call: ${method} ${endpoint}" >&2; exit 1 ;;
esac
STUB
chmod +x "${WORK}/gh"

run() {
  rm -f "${WORK}/calls.log"
  env GH="${WORK}/gh" STUB_DIR="${WORK}" GITHUB_REPOSITORY=o/r RUN_ID=42 HEAD_SHA=bbbbbbbbbbbbbbbbbbbb "$@"
}

expect "rejects an unknown argument" 2 "usage:" run "${SCRIPT}" --bogus
expect "requires RUN_ID" 2 "RUN_ID is not set" env GH="${WORK}/gh" GITHUB_REPOSITORY=o/r HEAD_SHA=b "${SCRIPT}"

expect "dry run lists the failed jobs" 0 "- [macOS](https://example/job/1)" \
  run STUB_LAST_GREEN=aaaaaaaaaaaaaaaa "${SCRIPT}" --dry-run
expect "dry run lists the merged pull requests since the last green nightly" 0 "- #9 (o/feat/issue-9-y)" \
  run STUB_LAST_GREEN=aaaaaaaaaaaaaaaa "${SCRIPT}" --dry-run
# The filter the script gives gh, on canned jobs: a job that hit its time limit is "cancelled" (#536).
filter="$(sed -n "/^failed_jobs=/,/)\"\$/p" "${SCRIPT}" | tr '\n' ' ' | sed "s/^[^']*'//; s/'[^']*\$//")"
jobs='{"jobs": [{"name": "a", "html_url": "u", "conclusion": "failure"}, {"name": "b", "html_url": "u", "conclusion": "cancelled"},
  {"name": "c", "html_url": "u", "conclusion": "success"}, {"name": "d", "html_url": "u", "conclusion": "skipped"}]}'
if [[ "$(jq -r "${filter}" <<<"${jobs}")" == $'- [a](u)\n- [b](u) (cancelled or timed out)' ]]; then
  ok "failed and cancelled jobs are listed"
else
  ko "failed and cancelled jobs are listed"
fi
if grep -q "page=2" "${WORK}/calls.log" && ! grep -q "page=3" "${WORK}/calls.log"; then
  ok "pages through the comparison until a short page"
else
  ko "pages through the comparison until a short page"
  cat "${WORK}/calls.log" >&2
fi
expect "dry run lists merged pull requests from the first page" 0 "- #7 (o/feat/issue-7-x)" \
  run STUB_LAST_GREEN=aaaaaaaaaaaaaaaa "${SCRIPT}" --dry-run
if ! grep -q -- "- #8" "${WORK}/out"; then ok "a non-merge commit naming a pull request is ignored"; else
  ko "a non-merge commit naming a pull request is ignored"
fi
expect "dry run names the last green nightly" 0 "last green nightly (\`aaaaaaaaaaaa\`)" \
  run STUB_LAST_GREEN=aaaaaaaaaaaaaaaa "${SCRIPT}" --dry-run
expect "dry run without an earlier green nightly says so" 0 "no earlier green nightly" \
  run STUB_LAST_GREEN= "${SCRIPT}" --dry-run
if [[ -f "${WORK}/calls.log" ]] && ! grep -q -- "-X POST" "${WORK}/calls.log"; then
  ok "dry run files nothing"
else
  ko "dry run files nothing"
fi

expect "opens an issue when none is open" 0 "https://example/issues/100" run STUB_LAST_GREEN=a "${SCRIPT}"
if grep -q "labels\[\]=nightly-failure" "${WORK}/calls.log" && grep -q "labels\[\]=priority:high" "${WORK}/calls.log" \
  && grep -q "title=Nightly CI failed on main (bbbbbbbbbbbb)" "${WORK}/calls.log"; then
  ok "the new issue carries the title and labels"
else
  ko "the new issue carries the title and labels"
  cat "${WORK}/calls.log" >&2
fi

expect "comments on the open issue" 0 "https://example/issues/comment" run STUB_OPEN_ISSUE=55 "${SCRIPT}"
if grep -q "issues/55/comments" "${WORK}/calls.log" && ! grep -q "repos/o/r/issues -f title" "${WORK}/calls.log"; then
  ok "no second issue while one is open"
else
  ko "no second issue while one is open"
  cat "${WORK}/calls.log" >&2
fi

# WORKFLOW=codeql.yml: the weekly CodeQL scan (#357).
expect "rejects an unknown workflow" 2 "unsupported WORKFLOW" run WORKFLOW=release.yml "${SCRIPT}" --dry-run
expect "codeql dry run names the CodeQL scan" 0 "weekly CodeQL scan (\`codeql.yml\`) failed" \
  run WORKFLOW=codeql.yml STUB_LAST_GREEN=aaaaaaaaaaaaaaaa "${SCRIPT}" --dry-run
expect "codeql dry run compares with the last green weekly scan" 0 "last green weekly CodeQL scan" \
  run WORKFLOW=codeql.yml STUB_LAST_GREEN=aaaaaaaaaaaaaaaa "${SCRIPT}" --dry-run
expect "JVM regression compares past a skipped JVM scan" 0 "last green weekly CodeQL scan with JVM analysis (\`aaaaaaaaaaaa\`)" \
  run WORKFLOW=codeql.yml STUB_JOB="CodeQL (java-kotlin)" "${SCRIPT}" --dry-run
expect "no JVM baseline when every successful workflow skipped analysis" 0 "no earlier green weekly CodeQL scan with JVM analysis" \
  run WORKFLOW=codeql.yml STUB_JOB="CodeQL (java-kotlin)" STUB_JVM_RESULT=skipped "${SCRIPT}" --dry-run
expect "codeql opens an issue when none is open" 0 "https://example/issues/100" \
  run WORKFLOW=codeql.yml STUB_LAST_GREEN=a "${SCRIPT}"
log="${WORK}/calls.log"
if grep -q "workflows/codeql.yml/runs" "${log}" \
  && grep -q "issues?labels=codeql-failure" "${log}" \
  && grep -q "labels\[\]=codeql-failure" "${log}" && grep -q "labels\[\]=priority:medium" "${log}" \
  && grep -q "title=Weekly CodeQL scan failed on main (bbbbbbbbbbbb)" "${log}"; then
  ok "the CodeQL issue carries its own title, labels and run history"
else
  ko "the CodeQL issue carries its own title, labels and run history"
  cat "${log}" >&2
fi

echo "report-nightly-failure: ${passed} passed, ${failed} failed"
[[ "${failed}" == 0 ]]
