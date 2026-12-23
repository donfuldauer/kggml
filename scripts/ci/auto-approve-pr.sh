#!/usr/bin/env bash
# Approve, as the release GitHub App, the owner's pull requests whose head commit has passed every check.
#
# Run by .github/workflows/auto-approve.yml each time a check on a commit finishes (a pull_request workflow run, a
# check suite of another app, a commit status). For each open pull request whose head is <sha>, it approves the head
# commit only when all of these hold:
#   - the PR is opened from a branch of this repository (never a fork) and is not a draft;
#   - its author is $AUTO_APPROVE_AUTHOR (the repository owner);
#   - the App has not already approved this head commit;
#   - scripts/ci/wait-pr-checks.sh --once --require-ci says every check is done and green and every workflow the
#     push starts has a run (so a fast workflow that finishes first is never taken for all green; scripts/ci/pr_workflows.py);
#   - the head has not moved meanwhile (the review is pinned to the commit with commit_id).
# The approval is one of the reviews the `main` ruleset requires; CodeRabbit's is still needed as well (AGENTS.md).
# A new push dismisses it (ruleset: dismiss stale approvals), and the next green head is approved again.
#
# Usage: scripts/ci/auto-approve-pr.sh <sha>
# Environment: GH_REPO (owner/name), GH_TOKEN (the App's installation token), AUTO_APPROVE_AUTHOR (login whose PRs are
# approved), AUTO_APPROVE_LOGIN (the App's bot login, <app-slug>[bot]); WAIT_PR_CHECKS overrides the waiter (tests).
# Exit codes: 0 done (approved, or nothing to approve yet), 1 bad usage or environment, 3 GitHub could not be read.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WAIT="${WAIT_PR_CHECKS:-$SCRIPT_DIR/wait-pr-checks.sh}"

[[ $# -eq 1 && "$1" =~ ^[0-9a-f]{40}$ ]] || {
  echo "usage: $0 <40-hex commit sha>" >&2
  exit 1
}
SHA="$1"
for var in GH_REPO AUTO_APPROVE_AUTHOR AUTO_APPROVE_LOGIN; do
  [[ -n "${!var:-}" ]] || {
    echo "auto-approve: $var is not set" >&2
    exit 1
  }
done

# Open PRs from this repository whose head is SHA, authored by AUTO_APPROVE_AUTHOR, not drafts.
if ! prs="$(gh api "repos/${GH_REPO}/commits/${SHA}/pulls?per_page=100" --jq \
  ".[] | select(.state == \"open\" and .draft == false and .head.sha == \"${SHA}\"
                and .head.repo.full_name == \"${GH_REPO}\" and .user.login == \"${AUTO_APPROVE_AUTHOR}\") | .number")"; then
  echo "auto-approve: cannot list the pull requests of ${SHA}" >&2
  exit 3
fi
if [[ -z "$prs" ]]; then
  echo "auto-approve: no open, non-draft pull request by ${AUTO_APPROVE_AUTHOR} from ${GH_REPO} has head ${SHA}"
  exit 0
fi

for pr in $prs; do
  # Reviews are listed oldest first, so the App's may be on any page: the filter prints one count per page.
  if ! approved="$(gh api --paginate "repos/${GH_REPO}/pulls/${pr}/reviews?per_page=100" --jq \
    "[.[] | select(.user.login == \"${AUTO_APPROVE_LOGIN}\" and .state == \"APPROVED\" and .commit_id == \"${SHA}\")] | length")" \
    || [[ ! "$approved" =~ ^[0-9]+($'\n'[0-9]+)*$ ]]; then
    echo "auto-approve: cannot read the reviews of #${pr}" >&2
    exit 3
  fi
  if [[ "$approved" =~ [1-9] ]]; then
    echo "auto-approve: #${pr}: ${SHA} is already approved"
    continue
  fi

  set +e
  verdict="$("$WAIT" "$pr" --once --require-ci 2>&1)"
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "auto-approve: #${pr}: not approved, checks are not all green (wait-pr-checks exit ${rc}):"
    while IFS= read -r line; do echo "  $line"; done <<<"$verdict"
    [[ $rc -ne 3 ]] || exit 3
    continue
  fi

  # The head may have moved (or the PR become a draft) while the checks were read.
  if ! state="$(gh api "repos/${GH_REPO}/pulls/${pr}" --jq '"\(.head.sha) \(.draft) \(.state)"')"; then
    echo "auto-approve: cannot read #${pr}" >&2
    exit 3
  fi
  if [[ "$state" != "${SHA} false open" ]]; then
    echo "auto-approve: #${pr}: head, draft or state changed (${state}); not approving ${SHA}"
    continue
  fi

  gh api -X POST "repos/${GH_REPO}/pulls/${pr}/reviews" -f event=APPROVE -f commit_id="$SHA" \
    -f body="Every status check on ${SHA} passed (scripts/ci/auto-approve-pr.sh)." --jq '.id' >/dev/null
  echo "auto-approve: #${pr}: approved ${SHA}"
done
