#!/usr/bin/env bash
# Reads and sets an issue's GitHub status (the issue page's Backlog / Todo / In progress / In review / Done /
# Not planned / Duplicate field), which drives the work-on-issue workflow: "work on next issue" only takes issues in
# Todo and ignores Backlog. `gh issue` has no flag for this field, so this uses the REST API (issue `status`), which
# also works where GraphQL is unavailable (Claude Code cloud sessions). Only "Duplicate" still uses GraphQL.
#
# Usage:
#   scripts/issue-status.sh get <issue-number>              prints the status name
#   scripts/issue-status.sh set <issue-number> "<status>" [<duplicate-of>]   e.g. "In progress"; prints the new status.
#       "Duplicate" needs the number of the issue it duplicates.
#   scripts/issue-status.sh list "<status>"                 open issue numbers in that status, lowest first
# The repository is GH_REPO=owner/name, else the one the origin remote points to.
set -euo pipefail

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}
[[ $# -ge 2 ]] || usage 2

repo="${GH_REPO:-}"
if [[ -z "${repo}" ]]; then
  url="$(git remote get-url origin)"
  repo="$(sed -E 's#\.git/?$##; s#/$##; s#^.*[:/]([^/:]+/[^/]+)$#\1#' <<<"${url}")"
fi
owner="${repo%/*}"
name="${repo#*/}"

status_of() { gh api "repos/${repo}/issues/$1" --jq '.status.name // ""'; }

case "$1" in
  get)
    status_of "$2"
    ;;
  set)
    [[ $# -eq 3 || $# -eq 4 ]] || usage 2
    if [[ "$3" == "Duplicate" ]]; then
      [[ $# -eq 4 ]] || {
        echo "issue-status: Duplicate needs the number of the issue it duplicates" >&2
        exit 2
      }
      # The REST field takes no duplicate-of issue, so this one still goes through GraphQL.
      dup_id="$(gh api "repos/${repo}/issues/$4" --jq .node_id)"
      issue_id="$(gh api "repos/${repo}/issues/$2" --jq .node_id)"
      # shellcheck disable=SC2016 # $o, $n, $i, $s, $d are GraphQL variables, not shell ones
      status_id="$(gh api graphql -f query='query($o:String!,$n:String!){repository(owner:$o,name:$n){planningStatuses(first:50){nodes{id name}}}}' \
        -f o="${owner}" -f n="${name}" --jq '.data.repository.planningStatuses.nodes[] | select(.name == "Duplicate") | .id')"
      # shellcheck disable=SC2016 # GraphQL variables, as above
      gh api graphql -f query='mutation($i:ID!,$s:ID!,$d:ID!){setIssueStatus(input:{issueId:$i,statusId:$s,duplicateIssueId:$d}){clientMutationId}}' \
        -f i="${issue_id}" -f s="${status_id}" -f d="${dup_id}" >/dev/null
    else
      gh api -X PATCH "repos/${repo}/issues/$2" -f status="$3" >/dev/null
    fi
    now="$(status_of "$2")"
    [[ "${now}" == "$3" ]] || {
      echo "issue-status: #$2 is '${now}', not '$3'" >&2
      exit 1
    }
    echo "${now}"
    ;;
  list)
    page=1
    while :; do
      nums="$(gh api -X GET search/issues -f q="repo:${repo} is:issue is:open status:\"$2\"" -f per_page=100 -f page="${page}" \
        --jq '.items[].number')"
      [[ -n "${nums}" ]] && echo "${nums}"
      [[ $(wc -l <<<"${nums}") -lt 100 ]] && break
      page=$((page + 1))
    done | sort -n
    ;;
  -h | --help | help) usage ;;
  *) usage 2 ;;
esac
