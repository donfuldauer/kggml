#!/usr/bin/env bash
# Files a failed nightly full-matrix run of ci.yml as an issue (docs/CI_WORKFLOWS.md, "CI tiers"). Pull requests run
# the fast tier only; the cross-compiles, sample packaging, the iOS device slice and the sanitizers run nightly, so a
# nightly failure is a breakage that merged. This opens one issue (labels `nightly-failure`, `infra:ci`,
# `priority:high`) naming the failed jobs and the pull requests merged since the last green nightly, or comments on the
# one already open, so there is one place to fix it from.
#
# WORKFLOW=codeql.yml files a failed weekly CodeQL scan of main the same way (codeql.yml job `scheduled-report`, #357):
# label `codeql-failure`, `infra:ci`, `priority:medium`, and the pull requests merged since its last green weekly run.
#
# Environment: GITHUB_REPOSITORY (owner/name), RUN_ID (the failed run), HEAD_SHA (the commit it tested), GH_TOKEN,
# WORKFLOW (ci.yml, the default, or codeql.yml).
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
workflow="${WORKFLOW:-ci.yml}"
case "${workflow}" in
  ci.yml)
    label="nightly-failure"
    label_description="The nightly full-matrix CI run failed on main"
    priority="priority:high"
    run_name="nightly"
    title_prefix="Nightly CI failed on main"
    job="ci.yml, job \`nightly-report\`"
    ;;
  codeql.yml)
    label="codeql-failure"
    label_description="The weekly CodeQL scan failed on main"
    priority="priority:medium"
    run_name="weekly CodeQL scan"
    title_prefix="Weekly CodeQL scan failed on main"
    job="codeql.yml, job \`scheduled-report\`"
    ;;
  *)
    echo "report-nightly-failure: unsupported WORKFLOW ${workflow} (ci.yml or codeql.yml)" >&2
    exit 2
    ;;
esac
short_sha="${HEAD_SHA:0:12}"
run_url="https://github.com/${repo}/actions/runs/${RUN_ID}"

# A job that hits its timeout-minutes has the conclusion "cancelled" (#536).
failed_jobs="$("${GH}" api "repos/${repo}/actions/runs/${RUN_ID}/jobs?per_page=100" \
  --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "timed_out" or .conclusion == "cancelled")
    | "- [\(.name)](\(.html_url))" + (if .conclusion == "cancelled" then " (cancelled or timed out)" else "" end)')"
[[ -n "${failed_jobs}" ]] || failed_jobs="- (no failed job reported; see the run)"

# A green weekly run can have skipped the JVM scan (#465). For a JVM failure, compare only against a run
# that actually completed that analysis. Look back up to 100 successful weeks and never assume coverage.
green_runs="repos/${repo}/actions/workflows/${workflow}/runs?event=schedule&branch=main&status=success"
if [[ "${workflow}" == codeql.yml && "${failed_jobs}" == *"[CodeQL (java-kotlin)]"* ]]; then
  run_name="weekly CodeQL scan with JVM analysis"
  last_green=""
  candidates="$("${GH}" api "${green_runs}&per_page=100" --jq '.workflow_runs[] | [.id, .head_sha] | @tsv')"
  while read -r candidate_id sha; do
    [[ -n "${candidate_id}" ]] || continue
    if ! analysis="$("${GH}" api "repos/${repo}/actions/runs/${candidate_id}/jobs?per_page=100" \
      --jq '.jobs[] | select(.name == "CodeQL (java-kotlin)") | .steps[]? | select(.name == "Perform CodeQL analysis") | .conclusion')"; then
      echo "Cannot check JVM coverage for run ${candidate_id}, omitting the comparison." >&2
      break
    fi
    if [[ "${analysis}" == success ]]; then
      last_green="${sha}"
      break
    fi
  done <<<"${candidates}"
else
  last_green="$("${GH}" api "${green_runs}&per_page=1" --jq '.workflow_runs[0].head_sha // empty')"
fi
if [[ -n "${last_green}" && "${last_green}" != "${HEAD_SHA}" ]]; then
  # A compare response lists at most 250 commits, so page through it (100 per page; a short page is the last). Each
  # line is "<parent count> <subject>"; only merge commits name a pull request.
  commits=""
  for ((page = 1; page <= 50; page++)); do
    chunk="$("${GH}" api "repos/${repo}/compare/${last_green}...${HEAD_SHA}?per_page=100&page=${page}" \
      --jq '.commits[] | "\(.parents | length) \(.commit.message | split("\n")[0])"')"
    [[ -n "${chunk}" ]] || break
    commits+="${chunk}"$'\n'
    (($(wc -l <<<"${chunk}") == 100)) || break
  done
  merged="$(sed -nE 's/^([2-9]|[1-9][0-9]+) Merge pull request #([0-9]+) from (.*)$/- #\2 (\3)/p' <<<"${commits}")"
  [[ -n "${merged}" ]] || merged="- (no merged pull request found)"
  range="Merged since the last green ${run_name} (\`${last_green:0:12}\`):"
else
  merged="- (no earlier green ${run_name} to compare with)"
  range="Merged pull requests:"
fi

if [[ "${workflow}" == codeql.yml ]]; then
  summary="The weekly CodeQL scan (\`codeql.yml\`) failed on \`main\` at \`${short_sha}\`: ${run_url}"
  advice="Check the failed jobs above. An unsupported Kotlin compiler already skips just the JVM scan with a warning
(#465). A failed language job needs investigation."
else
  summary="The nightly full-matrix CI run failed on \`main\` at \`${short_sha}\`: ${run_url}"
  advice="Pull requests run only the fast CI tier; this run covers what they skip (docs/CI_WORKFLOWS.md, \"CI tiers\"). Fix it
before the next release: a release pull request runs the same full matrix and cannot merge while it fails."
fi

body="${summary}

Failed jobs:
${failed_jobs}

${range}
${merged}

${advice}

---
_Filed by scripts/ci/report-nightly-failure.sh (${job})._"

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
  -f description="${label_description}" >/dev/null 2>&1 || true
"${GH}" api -X POST "repos/${repo}/issues" -f title="${title_prefix} (${short_sha})" -f body="${body}" \
  -f "labels[]=${label}" -f "labels[]=infra:ci" -f "labels[]=${priority}" --jq .html_url
