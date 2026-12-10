#!/usr/bin/env bash
# Release milestones of issues and their PRs, for the work-on-issue and release workflows. The next release milestone is the open
# milestone named v<MAJOR.MINOR.PATCH> with the lowest version above LATEST_RELEASE (gradle.properties) whose tag has
# no published GitHub release yet. Uses only the REST API, so it also works where GraphQL is unavailable (Claude Code
# cloud sessions).
#
# Usage:
#   scripts/issue-milestone.sh next                  prints the next release milestone's title, or nothing
#   scripts/issue-milestone.sh copy <issue> <pr>     when the PR is opened: gives the PR the issue's milestone and
#       prints its title; prints nothing and changes nothing when the issue has no milestone
#   scripts/issue-milestone.sh assign <issue> [<pr>] after the merge: puts the issue (and the PR) in the next release
#       milestone and prints its title; prints nothing and changes nothing when there is no such milestone (the owner
#       creates release milestones)
#   scripts/issue-milestone.sh close <tag>           once the GitHub release <tag> (v<MAJOR.MINOR.PATCH>) is published
#       (post-release.yml): closes the open milestone named <tag> and prints its title; prints nothing when there is
#       none (never created, or already closed). Open issues still in it are reported on stderr (an Actions warning)
# The repository is GH_REPO=owner/name, else the one the origin remote points to.
set -euo pipefail

usage() {
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}
[[ $# -ge 1 ]] || usage 2

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo="${GH_REPO:-}"
if [[ -z "${repo}" ]]; then
  url="$(git -C "${root}" remote get-url origin)"
  repo="$(sed -E 's#\.git/?$##; s#/$##; s#^.*[:/]([^/:]+/[^/]+)$#\1#' <<<"${url}")"
fi

latest="$(sed -n 's/^LATEST_RELEASE=//p' "${root}/gradle.properties")"
[[ "${latest}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "issue-milestone: no LATEST_RELEASE=<MAJOR.MINOR.PATCH> in gradle.properties" >&2
  exit 1
}

# "<number>\t<title>" of the next release milestone, or nothing.
next_milestone() {
  local page=1 rows="" chunk released
  while :; do
    chunk="$(gh api "repos/${repo}/milestones?state=open&per_page=100&page=${page}" --jq '.[] | "\(.number)\t\(.title)"')"
    [[ -n "${chunk}" ]] || break
    rows+="${chunk}"$'\n'
    [[ $(wc -l <<<"${chunk}") -lt 100 ]] && break
    page=$((page + 1))
  done
  [[ -n "${rows}" ]] || return 0
  released="$(gh api "repos/${repo}/releases?per_page=100" --jq '.[] | select(.draft | not) | .tag_name')"
  while IFS=$'\t' read -r number title; do
    [[ "${title}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
    version="${title#v}"
    # Already released, or not newer than LATEST_RELEASE: not the next release.
    grep -qxF "${title}" <<<"${released}" && continue
    [[ "$(printf '%s\n%s\n' "${latest}" "${version}" | sort -V | tail -n1)" == "${version}" && "${version}" != "${latest}" ]] || continue
    printf '%s\t%s\n' "${number}" "${title}"
  done <<<"${rows}" | sort -t$'\t' -k2,2V | head -n1
}

# set_milestone <issue-or-pr> <milestone-number> <milestone-title>: sets it unless already set, then checks it.
set_milestone() {
  local current now
  current="$(gh api "repos/${repo}/issues/$1" --jq '.milestone.number // ""')"
  if [[ "${current}" != "$2" ]]; then
    gh api -X PATCH "repos/${repo}/issues/$1" -F milestone="$2" >/dev/null
  fi
  now="$(gh api "repos/${repo}/issues/$1" --jq '.milestone.title // ""')"
  [[ "${now}" == "$3" ]] || {
    echo "issue-milestone: #$1 is in '${now}', not '$3'" >&2
    exit 1
  }
}

# close_milestone <tag>: closes the open milestone titled <tag>, if any, and prints its title.
close_milestone() {
  local page=1 chunk row="" number open_issues
  while :; do
    chunk="$(gh api "repos/${repo}/milestones?state=open&per_page=100&page=${page}" \
      --jq '.[] | "\(.number)\t\(.title)\t\(.open_issues)"')"
    [[ -n "${chunk}" ]] || break
    row="$(awk -F'\t' -v t="$1" '$2 == t' <<<"${chunk}" | head -n1)"
    [[ -n "${row}" ]] && break
    [[ $(wc -l <<<"${chunk}") -lt 100 ]] && break
    page=$((page + 1))
  done
  [[ -n "${row}" ]] || return 0
  IFS=$'\t' read -r number _ open_issues <<<"${row}"
  gh api -X PATCH "repos/${repo}/milestones/${number}" -f state=closed --jq .state | grep -qx closed || {
    echo "issue-milestone: milestone $1 was not closed" >&2
    exit 1
  }
  if [[ "${open_issues}" != 0 ]]; then
    local prefix="issue-milestone: "
    [[ "${GITHUB_ACTIONS:-}" == true ]] && prefix="::warning title=Milestone $1::"
    echo "${prefix}closed $1 with ${open_issues} open issue(s) or pull request(s): they did not ship in $1;" \
      "move them to the next release milestone" >&2
  fi
  echo "$1"
}

case "$1" in
  next)
    next_milestone | cut -f2
    ;;
  copy)
    [[ $# -eq 3 ]] || usage 2
    row="$(gh api "repos/${repo}/issues/$2" --jq 'if .milestone then "\(.milestone.number)\t\(.milestone.title)" else "" end')"
    [[ -n "${row}" ]] || exit 0
    set_milestone "$3" "${row%%$'\t'*}" "${row#*$'\t'}"
    echo "${row#*$'\t'}"
    ;;
  assign)
    [[ $# -eq 2 || $# -eq 3 ]] || usage 2
    row="$(next_milestone)"
    [[ -n "${row}" ]] || exit 0
    for n in "${@:2}"; do
      set_milestone "${n}" "${row%%$'\t'*}" "${row#*$'\t'}"
    done
    echo "${row#*$'\t'}"
    ;;
  close)
    [[ $# -eq 2 && "$2" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || usage 2
    close_milestone "$2"
    ;;
  -h | --help | help) usage ;;
  *) usage 2 ;;
esac
