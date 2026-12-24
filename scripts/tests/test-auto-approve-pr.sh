#!/usr/bin/env bash
# Regression test for scripts/ci/auto-approve-pr.sh against a fake `gh` and a fake waiter (no network, no GitHub).
# Run by scripts/tests/test-wait-pr-checks.sh.
#
# Each case writes $STATE_DIR/state.json: {"pulls": [pull, ...] (what commits/<sha>/pulls lists),
# "reviews": {"<pr>": [review, ...]}, "now": {"<pr>": pull} (what pulls/<pr> returns after the checks were read;
# default: the listed pull), "badreviews": true (the review list answers with an empty body)} and $STATE_DIR/wait.<pr> (the waiter's exit code for that PR; default 0). The fake gh
# applies --jq with jq (to every page of the review list with --paginate, else to the first), records every approval in $STATE_DIR/approved, and fails every call when $STATE_DIR/down exists.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APPROVE="$REPO_ROOT/scripts/ci/auto-approve-pr.sh"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin"

cat >"$T/bin/gh" <<'GH'
#!/usr/bin/env python3
import json, os, subprocess, sys
d = os.environ["STATE_DIR"]
if os.path.exists(os.path.join(d, "down")):
    sys.stderr.write("gh: HTTP 502\n")
    sys.exit(1)
state = json.load(open(os.path.join(d, "state.json")))
args = sys.argv[1:]
assert args[0] == "api", args
method, jq, fields, rest, paginate = "GET", None, {}, args[1:], False
path = None
i = 0
while i < len(rest):
    a = rest[i]
    if a == "-X":
        method = rest[i + 1]; i += 2
    elif a == "--jq":
        jq = rest[i + 1]; i += 2
    elif a == "--paginate":
        paginate = True; i += 1
    elif a == "-f":
        k, v = rest[i + 1].split("=", 1); fields[k] = v; i += 2
    else:
        path = a; i += 1
sha = "a" * 40
pages = None
if path == f"repos/o/r/commits/{sha}/pulls?per_page=100":
    out = state["pulls"]
elif path.startswith("repos/o/r/pulls/") and path.endswith("/reviews?per_page=100"):
    reviews = state.get("reviews", {}).get(path.split("/")[4], [])
    pages = [reviews[i:i + 100] for i in range(0, len(reviews), 100)] or [[]]
    if not paginate:
        pages = pages[:1]
    if state.get("badreviews"):
        pages = []
elif path.startswith("repos/o/r/pulls/") and path.endswith("/reviews") and method == "POST":
    with open(os.path.join(d, "approved"), "a") as f:
        f.write(f'{path.split("/")[4]} {fields["event"]} {fields["commit_id"]}\n')
    out = {"id": 1}
elif path.startswith("repos/o/r/pulls/"):
    n = path.split("/")[4]
    out = state.get("now", {}).get(n) or next(p for p in state["pulls"] if str(p["number"]) == n)
else:
    sys.stderr.write(f"unexpected gh call: {args}\n")
    sys.exit(2)
text = "\n".join(json.dumps(page) for page in ([out] if pages is None else pages))
if jq:
    text = subprocess.run(["jq", "-r", jq], input=text, capture_output=True, text=True, check=True).stdout
print(text, end="" if jq else "\n")
GH
chmod +x "$T/bin/gh"

cat >"$T/wait" <<'WAIT'
#!/usr/bin/env bash
echo "$*" >>"$STATE_DIR/waited"
[[ "$2 $3" == "--once --require-ci" ]] || exit 9
f="$STATE_DIR/wait.$1"
rc=0
[[ ! -f "$f" ]] || rc="$(cat "$f")"
echo "fake verdict $rc"
exit "$rc"
WAIT
chmod +x "$T/wait"

SHA="$(printf 'a%.0s' {1..40})"
OTHER="$(printf 'b%.0s' {1..40})"
# pull <number> [author] [draft] [head repo] [head sha] [state]
pull() {
  printf '{"number":%s,"user":{"login":"%s"},"draft":%s,"state":"%s","head":{"sha":"%s","repo":{"full_name":"%s"}}}' \
    "$1" "${2:-owner}" "${3:-false}" "${6:-open}" "${5:-$SHA}" "${4:-o/r}"
}
review() { printf '{"user":{"login":"%s"},"state":"%s","commit_id":"%s"}' "$1" "$2" "$3"; }

fails=0
# case <name> <state JSON>: a fresh state directory.
case_dir() {
  mkdir -p "$T/$1"
  echo "$2" >"$T/$1/state.json"
}
# expect <name> <exit> <approved lines (sorted, joined by ';', or "")> [extra args]
expect() {
  local name="$1" want_rc="$2" want="$3"
  shift 3
  set +e
  STATE_DIR="$T/$name" PATH="$T/bin:$PATH" WAIT_PR_CHECKS="$T/wait" GH_REPO=o/r AUTO_APPROVE_AUTHOR=owner \
    AUTO_APPROVE_LOGIN='bot[bot]' "$APPROVE" "${@:-$SHA}" >"$T/$name.out" 2>&1
  local rc=$?
  set -e
  local got=""
  [[ ! -f "$T/$name/approved" ]] || got="$(sort "$T/$name/approved" | paste -sd ';' -)"
  if [[ $rc -eq $want_rc && "$got" == "$want" ]]; then echo "ok   $name"; else
    echo "FAIL $name: want exit $want_rc approved [$want], got exit $rc approved [$got]"
    sed 's/^/     /' "$T/$name.out"
    fails=$((fails + 1))
  fi
}

case_dir green "{\"pulls\": [$(pull 1)]}"
expect green 0 "1 APPROVE $SHA"
# Checks pending, failed, past a deadline: no approval; GitHub unreadable: exit 3.
for rc in 1 2 4; do
  case_dir "red$rc" "{\"pulls\": [$(pull 1)]}"
  echo "$rc" >"$T/red$rc/wait.1"
  expect "red$rc" 0 ""
done
case_dir waitdown "{\"pulls\": [$(pull 1)]}"
echo 3 >"$T/waitdown/wait.1"
expect waitdown 3 ""
# Only the owner's open, non-draft PRs from this repository whose head is the commit.
case_dir others "{\"pulls\": [$(pull 1 someone), $(pull 2 owner true), $(pull 3 owner false fork/r), $(pull 4 owner false o/r "$OTHER"), $(pull 5 owner false o/r "$SHA" closed), $(pull 6)]}"
expect others 0 "6 APPROVE $SHA"
if [[ "$(cat "$T/others/waited")" != "6 --once --require-ci" ]]; then
  echo "FAIL others: the waiter ran for PRs that are not eligible: $(paste -sd ';' "$T/others/waited")"
  fails=$((fails + 1))
fi
case_dir none "{\"pulls\": [$(pull 1 someone)]}"
expect none 0 ""
# Already approved by the App on this commit: no second review (an approval of an older commit does not count).
case_dir already "{\"pulls\": [$(pull 1)], \"reviews\": {\"1\": [$(review 'bot[bot]' APPROVED "$SHA")]}}"
expect already 0 ""
case_dir stale "{\"pulls\": [$(pull 1)], \"reviews\": {\"1\": [$(review 'bot[bot]' APPROVED "$OTHER"), $(review coderabbitai APPROVED "$SHA"), $(review 'bot[bot]' COMMENTED "$SHA")]}}"
expect stale 0 "1 APPROVE $SHA"
# More than one page of reviews (oldest first): an approval of the head on a later page (or an earlier one) counts,
# and without one the head is approved once.
old100="$(review coderabbitai COMMENTED "$OTHER")"
for _ in {1..99}; do old100+=", $(review coderabbitai COMMENTED "$OTHER")"; done
case_dir page2 "{\"pulls\": [$(pull 1)], \"reviews\": {\"1\": [$old100, $(review 'bot[bot]' APPROVED "$SHA")]}}"
expect page2 0 ""
case_dir page1of2 "{\"pulls\": [$(pull 1)], \"reviews\": {\"1\": [$(review 'bot[bot]' APPROVED "$SHA"), $old100]}}"
expect page1of2 0 ""
case_dir page2stale "{\"pulls\": [$(pull 1)], \"reviews\": {\"1\": [$old100, $(review 'bot[bot]' APPROVED "$OTHER")]}}"
expect page2stale 0 "1 APPROVE $SHA"
# An answer that is not a review list is unreadable, never "not approved yet".
case_dir badreviews "{\"pulls\": [$(pull 1)], \"badreviews\": true}"
expect badreviews 3 ""
# The head moved or the PR became a draft while the checks were read.
case_dir moved "{\"pulls\": [$(pull 1)], \"now\": {\"1\": $(pull 1 owner false o/r "$OTHER")}}"
expect moved 0 ""
case_dir drafted "{\"pulls\": [$(pull 1)], \"now\": {\"1\": $(pull 1 owner true)}}"
expect drafted 0 ""
# Several eligible PRs on one head.
case_dir two "{\"pulls\": [$(pull 1), $(pull 2)]}"
echo 4 >"$T/two/wait.1"
expect two 0 "2 APPROVE $SHA"
# GitHub down; bad usage.
case_dir down "{\"pulls\": [$(pull 1)]}"
touch "$T/down/down"
expect down 3 ""
case_dir usage "{\"pulls\": []}"
expect usage 1 "" "not-a-sha"

if [[ $fails -eq 0 ]]; then
  echo "auto-approve-pr: all tests passed"
else
  echo "auto-approve-pr: $fails failure(s)"
  exit 1
fi
