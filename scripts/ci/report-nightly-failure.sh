#!/usr/bin/env bash
# Files a failed nightly full-matrix run of ci.yml as an issue (docs/CI_WORKFLOWS.md, "CI tiers"). Pull requests run
# the fast tier only; the cross-compiles, sample packaging, the iOS device slice and the sanitizers run nightly, so a
# nightly failure is a breakage that merged. This opens one issue (labels `nightly-failure`, `infra:ci`,
# `priority:high`) naming the failed jobs and the pull requests merged since the last green nightly, or comments on the
# one already open, so there is one place to fix it from.
#
# Environment: GITHUB_REPOSITORY (owner/name), RUN_ID (the failed run), HEAD_SHA (the commit it tested), GH_TOKEN.
# GH (default gh) names the GitHub CLI; scripts/tests/test-report-nightly-failure.sh points it at a stub.
#
# Usage: scripts/ci/report-nightly-failure.sh [--dry-run]   (--dry-run prints the issue instead of filing it)
set -euo pipefail

GH="${GH:-gh}"
dry_run=false
case "${1-}" in
  "") ;;
  --dry-run) dry_run=true ;;
  *)
    echo "usage: $0 [--dry-run]" >&2
    exit 2
    ;;
esac
for var in GITHUB_REPOSITORY RUN_ID HEAD_SHA; do
  if [[ -z "${!var-}" ]]; then
    echo "report-nightly-failure: ${var} is not set" >&2
    exit 2
  fi
done
repo="${GITHUB_REPOSITORY}"
label="nightly-failure"
short_sha="${HEAD_SHA:0:12}"
run_url="https://github.com/${repo}/actions/runs/${RUN_ID}"

failed_jobs="$("${GH}" api "repos/${repo}/actions/runs/${RUN_ID}/jobs?per_page=100" \
  --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "timed_out") | "- [\(.name)](\(.html_url))"')"
[[ -n "${failed_jobs}" ]] || failed_jobs="- (no failed job reported; see the run)"

# The pull requests merged between the last green nightly and this one: the suspects.
last_green="$("${GH}" api "repos/${repo}/actions/workflows/ci.yml/runs?event=schedule&branch=main&status=success&per_page=1" \
  --jq '.workflow_runs[0].head_sha // empty')"
if [[ -n "${last_green}" && "${last_green}" != "${HEAD_SHA}" ]]; then
  merged="$("${GH}" api "repos/${repo}/compare/${last_green}...${HEAD_SHA}" \
    --jq '.commits[] | select((.parents | length) > 1) | .commit.message | split("\n")[0]' \
    | sed -nE 's/^Merge pull request #([0-9]+) from (.*)$/- #\1 (\2)/p')"
  [[ -n "${merged}" ]] || merged="- (no merged pull request found)"
  range="Merged since the last green nightly (\`${last_green:0:12}\`):"
else
  merged="- (no earlier green nightly to compare with)"
  range="Merged pull requests:"
fi

body="The nightly full-matrix CI run failed on \`main\` at \`${short_sha}\`: ${run_url}

Failed jobs:
${failed_jobs}

${range}
${merged}

Pull requests run only the fast CI tier; this run covers what they skip (docs/CI_WORKFLOWS.md, \"CI tiers\"). Fix it
before the next release: a release pull request runs the same full matrix and cannot merge while it fails.

---
_Filed by scripts/ci/report-nightly-failure.sh (ci.yml, job \`nightly-report\`)._"

existing="$("${GH}" api "repos/${repo}/issues?labels=${label}&state=open&per_page=1" --jq '.[0].number // empty')"

if [[ "${dry_run}" == true ]]; then
  if [[ -n "${existing}" ]]; then echo "would comment on #${existing}:"; else echo "would open an issue:"; fi
  printf '%s\n' "${body}"
  exit 0
fi

if [[ -n "${existing}" ]]; then
  "${GH}" api -X POST "repos/${repo}/issues/${existing}/comments" -f body="${body}" --jq .html_url
  exit 0
fi

# The label is created on first use; 422 means it already exists.
"${GH}" api -X POST "repos/${repo}/labels" -f name="${label}" -f color=B60205 \
  -f description="The nightly full-matrix CI run failed on main" >/dev/null 2>&1 || true
"${GH}" api -X POST "repos/${repo}/issues" -f title="Nightly CI failed on main (${short_sha})" -f body="${body}" \
  -f "labels[]=${label}" -f "labels[]=infra:ci" -f "labels[]=priority:high" --jq .html_url
