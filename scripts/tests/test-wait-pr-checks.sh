#!/usr/bin/env bash
# Regression test for scripts/ci/wait-pr-checks.sh against a fake `gh` (no network, no GitHub).
#
# Each case is a directory of poll fixtures: resp.<n> (the n-th poll, 0-based) or resp.last (every later poll), a
# JSON object {"runs": {"<run name>": [job, ...], ...}, "checks": [non-Actions check, ...]}. The fake answers
# `gh pr view` (and counts the poll), `gh pr checks`, and the Actions API calls for runs and jobs from it; a file
# resp.<n>.rc makes `gh pr view` fail with that exit code instead.
# Optional fixture keys for the workflows a push starts: "workflows" {file name: workflow text} (absent: the
# repository has no .github/workflows, HTTP 404), "files" [changed file, or an entry of the API's list],
# "base" (default main), "message" (head
# commit message), "mergeable" (default true). A run "<Name>" is the workflow .github/workflows/<name>.yml.
# "head" (default abc123), "ref" (default feat/x) and "head_repo" (default o/r) are the PR's head commit, branch and repository; "run_status" /
# "run_conclusion" {run name: value} and "run_started_at" set the runs' own status, conclusion and start time;
# "run_created_at" {run name: value} their creation time. "draft" (default false) and "events" [issue event] are the
# PR's draft state and its issue events (`ready_for_review`).
# With NO_GRAPHQL=1 the fake refuses `gh pr view` / `gh pr checks` like a Claude Code cloud session (HTTP 403) and
# answers the REST fallback instead: pulls/<n>, the head's check runs ("check_runs" in the fixture, plus one
# github-actions check run per Actions job, marked failed so a script that did not skip them fails the green case)
# and its commit statuses ("statuses").
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WAIT="$REPO_ROOT/scripts/ci/wait-pr-checks.sh"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin"
cat >"$T/bin/gh" <<'GH'
#!/usr/bin/env python3
import json, os, sys
d = os.environ["STATE_DIR"]
counter = os.path.join(d, "n")
n = int(open(counter).read()) if os.path.exists(counter) else 0
args = sys.argv[1:]
if args[:2] == ["pr", "view"]:
    n += 1
    open(counter, "w").write(str(n))
poll = n - 1
f = os.path.join(d, f"resp.{poll}")
if not os.path.exists(f) and not os.path.exists(f + ".rc"):
    f = os.path.join(d, "resp.last")
if os.path.exists(f + ".rc"):
    sys.stderr.write("fake gh failure\n")
    sys.exit(int(open(f + ".rc").read()))
data = json.load(open(f))
runs = list(data.get("runs", {}).items())
workflows = data.get("workflows")
head = data.get("head", "abc123")
if args[0] == "api":
    path = args[1].replace(head, "abc123")
    if path == "repos/o/r/pulls/1":
        print(json.dumps({"head": {"sha": head, "ref": data.get("ref", "feat/x"), "repo": {"full_name": data.get("head_repo", "o/r")}}, "base": {"ref": data.get("base", "main")},
                          "mergeable": data.get("mergeable", True), "draft": data.get("draft", False)}))
        sys.exit(0)
    if path.startswith("repos/o/r/pulls/1/files?"):
        page = int(path.split("page=")[-1])
        print(json.dumps([n if isinstance(n, dict) else {"filename": n} for n in data.get("files", [])] if page == 1 else []))
        sys.exit(0)
    if path.startswith("repos/o/r/issues/1/events?"):
        page = int(path.split("page=")[-1])
        print(json.dumps(data.get("events", []) if page == 1 else []))
        sys.exit(0)
    if path == "repos/o/r/commits/abc123":
        print(json.dumps({"commit": {"message": data.get("message", "")}}))
        sys.exit(0)
    if path == "repos/o/r/contents/.github/workflows?ref=abc123":
        if workflows is None:
            sys.stderr.write("gh: Not Found (HTTP 404)\n")
            sys.exit(1)
        print(json.dumps([{"type": "file", "name": n, "path": f".github/workflows/{n}"} for n in workflows]))
        sys.exit(0)
    if path.startswith("repos/o/r/contents/.github/workflows/") and path.endswith("?ref=abc123"):
        print(workflows[path.split("/")[-1].split("?")[0]], end="")
        sys.exit(0)
if os.environ.get("NO_GRAPHQL") == "1":
    if args[0] == "pr":
        sys.stderr.write("HTTP 403: GitHub GraphQL is not available\n")
        sys.exit(1)
    if args[0] == "api" and path.startswith("repos/o/r/commits/abc123/check-runs"):
        page = int(args[1].split("page=")[-1])
        actions = [dict(j, status="completed", conclusion="failure", app={"slug": "github-actions"}) for _, js in runs for j in js]
        print(json.dumps({"check_runs": (data.get("check_runs", []) + actions) if page == 1 else []}))
        sys.exit(0)
    if args[0] == "api" and path.startswith("repos/o/r/commits/abc123/status"):
        print(json.dumps({"statuses": data.get("statuses", [])}))
        sys.exit(0)
    if args[0] == "api" and "/pulls/" in args[1]:
        sys.exit(1)
if args[:2] == ["pr", "view"]:
    print(json.dumps({"headRefOid": head, "url": "https://github.com/o/r/pull/1"}))
elif args[:2] == ["pr", "checks"]:
    print(json.dumps(data.get("checks", [])))
elif args[0] == "api" and "/jobs" in args[1]:
    run_id = int(args[1].split("/runs/")[1].split("/")[0])
    print(json.dumps({"jobs": runs[run_id][1]}))
elif args[0] == "api":
    page = int(args[1].split("page=")[-1])
    # Run names are stripped: fixtures tell two runs of one workflow apart by trailing spaces ("CI", "CI ").
    # A run's status is "run_status"[name], else in_progress while one of its jobs has no conclusion, else completed;
    # its conclusion is "run_conclusion"[name], else success.
    def status(name, jobs):
        if name in data.get("run_status", {}):
            return data["run_status"][name]
        return "in_progress" if any(j["status"] != "completed" and not j.get("conclusion") for j in jobs) else "completed"
    listed = [{"id": i, "name": name.strip(), "path": f".github/workflows/{name.strip().lower()}.yml",
               "status": status(name, jobs), "conclusion": data.get("run_conclusion", {}).get(name, "success"),
               "run_started_at": data.get("run_started_at", ""),
               "created_at": data.get("run_created_at", {}).get(name, "")}
              for i, (name, jobs) in enumerate(runs)] if page == 1 else []
    print(json.dumps({"workflow_runs": listed}))
else:
    sys.exit(2)
GH
chmod +x "$T/bin/gh"

iso() { python3 -c "import sys,datetime;print((datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=int(sys.argv[1]))).strftime('%Y-%m-%dT%H:%M:%SZ'))" "$1"; }
# Capture the ready event before NOW. On a slow runner the earlier cases can take over a minute, which would
# otherwise put readyskipped's supposedly newer run before that event.
DRAFT_AT="$(iso 30)"
READY_EVENT="\"events\": [{\"event\": \"ready_for_review\", \"created_at\": \"$(iso 1)\"}]"
NOW="$(iso 0)"
OLD="$(iso 61)"
# job <name> <status> <conclusion|null> <started_at|"">: an Actions job as the API returns it.
job() {
  local concl='null'
  [[ "$3" == null ]] || concl="\"$3\""
  local started='null'
  [[ -z "$4" ]] || started="\"$4\""
  printf '{"name":"%s","status":"%s","conclusion":%s,"started_at":%s,"html_url":"https://github.com/o/r/actions/runs/1/job/2"}' \
    "$1" "$2" "$concl" "$started"
}
pass() { job "$1" completed success "$NOW"; }
skip() { job "$1" completed skipped ""; }
# mk <case> <poll|last> <runs JSON object body> [gh exit code]
mk() {
  mkdir -p "$T/$1"
  echo "{\"runs\": {$3}}" >"$T/$1/resp.$2"
  [[ -z "${4:-}" ]] || echo "$4" >"$T/$1/resp.$2.rc"
}
fails=0
expect() { # name expected-exit args...
  local name="$1" want="$2"
  shift 2
  set +e
  STATE_DIR="$T/$name" PATH="$T/bin:$PATH" "$WAIT" 1 --poll 0 "$@" >/dev/null 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    fails=$((fails + 1))
  fi
}

mk green last "\"CI\": [$(pass a),$(skip b)]"
expect green 0
mk failfast last "\"CI\": [$(job a in_progress null "$NOW"),$(job w completed failure "$NOW")]"
expect failfast 1
mk nofailfast 0 "\"CI\": [$(job a in_progress null "$NOW"),$(job w completed failure "$NOW")]"
mk nofailfast last "\"CI\": [$(pass a),$(job w completed failure "$NOW")]"
expect nofailfast 1 --no-fail-fast
mk cancelled last "\"CI\": [$(job a completed cancelled "$NOW")]"
expect cancelled 1
mk pending 0 "\"CI\": [$(job a queued null "")]"
mk pending 1 "\"CI\": [$(job a in_progress null "$NOW")]"
mk pending last "\"CI\": [$(pass a)]"
expect pending 0
mk queued last "\"CI\": [$(job a queued null "")]"
expect queued 2 --queued-deadline 0
mk running last "\"CI\": [$(job a in_progress null "$OLD")]"
expect running 2
mk ghfail last "" 1
expect ghfail 3
# --once evaluates a single time: still pending is exit 4, a decided verdict is the same as without it.
mk once last "\"CI\": [$(job a in_progress null "$NOW")]"
expect once 4 --once
expect green 0 --once
expect failfast 1 --once
mkdir -p "$T/empty"
set +e
PATH="$T/empty" "$BASH" "$WAIT" 1 >/dev/null 2>&1
got=$?
set -e
if [[ $got -eq 3 ]]; then echo "ok   no-gh (exit $got)"; else
  echo "FAIL no-gh: want 3 got $got"
  fails=$((fails + 1))
fi

# Two runs on one head (a `labeled` run next to the push's run, or a re-run) sharing job names.
# A skipped copy in one run must not hide the same job still running in the other: wait for it.
mk hidden 0 "\"CI\": [$(pass ubuntu),$(job macos in_progress null "$NOW")], \"CI \": [$(skip ubuntu),$(skip macos)]"
mk hidden last "\"CI\": [$(pass ubuntu),$(job macos completed failure "$NOW")], \"CI \": [$(skip ubuntu),$(skip macos)]"
expect hidden 1
mk split last "\"CI\": [$(pass ubuntu),$(skip macos)], \"CI \": [$(skip ubuntu),$(pass macos)]"
expect split 0
# A hand-cancelled or superseded duplicate does not fail the PR when another copy passed; alone it does.
mk dupcancel last "\"CI\": [$(pass macos)], \"CI \": [$(job macos completed cancelled "$NOW")]"
expect dupcancel 0
mk onlycancel last "\"CI\": [$(job macos completed cancelled "$NOW")], \"CI \": [$(skip macos)]"
expect onlycancel 1
# A failure in either copy fails.
mk dupfail last "\"CI\": [$(pass macos)], \"CI \": [$(job macos completed failure "$NOW")]"
expect dupfail 1
# Checks that are not Actions jobs (apps) still count.
mkdir -p "$T/app"
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"checks\": [{\"name\":\"app\",\"bucket\":\"fail\",\"state\":\"FAILURE\",\"startedAt\":\"$NOW\",\"link\":\"https://example.invalid/app\"}]}" >"$T/app/resp.last"
expect app 1

# The workflows a push starts are waited for: GitHub creates their runs one by one, so the first poll can see only
# a fast run (here "Dep") finished while "Ci" and "Hygiene" do not exist yet. That is not green.
# wf <case> <poll|last> <extra JSON object members>: a fixture with the workflows below plus the given members.
WORKFLOWS='"workflows": {
  "ci.yml": "name: CI\non:\n  pull_request:\n    types: [opened, synchronize, reopened, labeled]\n    paths:\n      - \"**\"\n      - \"!**/*.md\"\n",
  "hygiene.yml": "name: Hygiene\n\"on\":\n  pull_request:\n  workflow_dispatch:\n",
  "release.yml": "on:\n  pull_request:\n    branches: [\"release/*\"]\n",
  "tag.yml": "on:\n  pull_request:\n    types: [closed]\n",
  "target.yml": "on: pull_request_target\n",
  "flow.yml": "on: { pull_request: null }\n"
}'
wf() {
  mkdir -p "$T/$1"
  echo "{${WORKFLOWS}, $3}" >"$T/$1/resp.$2"
}
wf early 0 "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(pass dep)]}"
wf early 1 "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(pass dep)], \"Hygiene\": [$(pass audit)]}"
wf early last "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(pass dep)], \"Hygiene\": [$(pass audit)], \"Ci\": [$(job linux completed failure "$NOW")]}"
expect early 1
wf earlygreen 0 "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(pass dep)]}"
wf earlygreen last "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(pass dep)], \"Hygiene\": [$(pass audit)], \"Ci\": [$(pass linux)]}"
expect earlygreen 0
# A pending job while another workflow has no run yet (the first poll after a push) keeps waiting; the loop's
# per-check state must not clobber the parsed response (it crashed on `state["conflict"]`, PR #221).
wf pendingearly 0 "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(job dep in_progress null "$NOW")]}"
wf pendingearly last "\"files\": [\"a.kt\"], \"runs\": {\"Dep\": [$(pass dep)], \"Hygiene\": [$(pass audit)], \"Ci\": [$(pass linux)]}"
expect pendingearly 0
# A workflow that never gets a run hits the queued deadline (no green, no hang).
wf never last "\"files\": [\"a.kt\"], \"runs\": {\"Hygiene\": [$(pass audit)]}"
expect never 2 --queued-deadline 0
# Path filters: a docs-only change does not start Ci, so only Hygiene is waited for (with a zero deadline, waiting
# for Ci would exit 2). Branch filters (release.yml on release/* only), other types (tag.yml: closed),
# pull_request_target and a trigger the parser cannot read (flow.yml, reported, not waited for) start nothing here.
wf filtered last "\"files\": [\"docs/a.md\"], \"runs\": {\"Hygiene\": [$(pass audit)]}"
expect filtered 0 --queued-deadline 0
# A rename also matches the filters with its old path: moving a source file to a Markdown one starts Ci (#538).
wf renamed last "\"files\": [{\"filename\": \"docs/a.md\", \"previous_filename\": \"a.kt\", \"status\": \"renamed\"}], \"runs\": {\"Dep\": [$(pass dep)], \"Hygiene\": [$(pass audit)]}"
expect renamed 2 --queued-deadline 0
wf released last "\"files\": [\"docs/a.md\"], \"base\": \"release/1.0.x\", \"runs\": {\"Hygiene\": [$(pass audit)]}"
expect released 2 --queued-deadline 0
wf releasedgreen last "\"files\": [\"docs/a.md\"], \"base\": \"release/1.0.x\", \"runs\": {\"Hygiene\": [$(pass audit)], \"Release\": [$(pass build)]}"
expect releasedgreen 0 --queued-deadline 0
# [skip ci] in the head commit message starts no workflow.
wf skipci last "\"files\": [\"a.kt\"], \"message\": \"wip [skip ci]\", \"runs\": {\"Dep\": [$(pass dep)]}"
expect skipci 0 --queued-deadline 0
out="$(STATE_DIR="$T/skipci" PATH="$T/bin:$PATH" "$WAIT" 1 --poll 0 --queued-deadline 0 2>/dev/null || true)"
if [[ "$out" == *"CI did not run"* ]]; then echo "ok   skipci verdict says CI did not run"; else
  echo "FAIL skipci verdict does not say CI did not run (got: $out)"
  fails=$((fails + 1))
fi
# A merge conflict: GitHub starts no pull_request run, so say so at once instead of waiting for the deadline.
wf conflict last "\"files\": [\"a.kt\"], \"mergeable\": false, \"runs\": {\"Dep\": [$(pass dep)]}"
expect conflict 1
# A job the API leaves at in_progress after giving it a conclusion and completed_at is finished.
mk concluded last "\"CI\": [{\"name\":\"a\",\"status\":\"in_progress\",\"conclusion\":\"success\",\"started_at\":\"$NOW\",\"completed_at\":\"$NOW\",\"html_url\":\"https://github.com/o/r/actions/runs/1/job/2\"}]"
expect concluded 0

# #490: a run is pending until it completes. ci.yml creates its OS jobs only once `classify` finishes, so right after
# a push its run can list nothing but a passed classify and skipped jobs while more are to come: not green.
mkdir -p "$T/runpending" "$T/runlate"
echo "{\"run_status\": {\"CI\": \"in_progress\"}, \"run_started_at\": \"$NOW\", \"runs\": {\"CI\": [$(pass classify),$(skip sanitizers)], \"Hygiene\": [$(pass audit)]}}" >"$T/runpending/resp.last"
expect runpending 4 --once
echo "{\"run_status\": {\"CI\": \"queued\"}, \"runs\": {\"CI\": [$(pass classify)]}}" >"$T/runpending/resp.last"
expect runpending 2 --queued-deadline 0
echo "{\"run_status\": {\"CI\": \"in_progress\"}, \"run_started_at\": \"$OLD\", \"runs\": {\"CI\": [$(pass classify)]}}" >"$T/runpending/resp.last"
expect runpending 2
# The later jobs then fail: the waiter must report that, not the green it would have read at the first poll.
echo "{\"run_status\": {\"CI\": \"in_progress\"}, \"run_started_at\": \"$NOW\", \"runs\": {\"CI\": [$(pass classify),$(skip sanitizers)]}}" >"$T/runlate/resp.0"
echo "{\"runs\": {\"CI\": [$(pass classify),$(skip sanitizers),$(job ubuntu completed failure "$NOW")]}}" >"$T/runlate/resp.last"
expect runlate 1
echo "{\"runs\": {\"CI\": [$(pass classify),$(skip sanitizers),$(pass ubuntu)]}}" >"$T/runlate/resp.last"
expect runlate 0
# A run that failed before creating any job (an invalid workflow file) fails; a cancelled empty one does not count.
mkdir -p "$T/startupfail" "$T/emptycancel"
echo "{\"run_conclusion\": {\"CI\": \"startup_failure\"}, \"runs\": {\"CI\": [], \"Hygiene\": [$(pass audit)]}}" >"$T/startupfail/resp.last"
expect startupfail 1
echo "{\"run_conclusion\": {\"CI\": \"cancelled\"}, \"runs\": {\"CI\": [], \"Hygiene\": [$(pass audit)]}}" >"$T/emptycancel/resp.last"
expect emptycancel 0
# An incomplete run's running deadline counts from its last finished job: a long run whose final job just ended is
# not overdue, one whose jobs all ended long ago is. Each run keeps its own record (a recent run of the same workflow
# never hides an overdue one).
done_job() { printf '{"name":"%s","status":"completed","conclusion":"success","started_at":"%s","completed_at":"%s","html_url":"https://github.com/o/r/actions/runs/1/job/2"}' "$1" "$2" "$2"; }
mkdir -p "$T/runrecent" "$T/runoverdue" "$T/runtwo"
echo "{\"run_status\": {\"CI\": \"in_progress\"}, \"run_started_at\": \"$OLD\", \"runs\": {\"CI\": [$(done_job macos "$NOW")]}}" >"$T/runrecent/resp.last"
expect runrecent 4 --once
echo "{\"run_status\": {\"CI\": \"in_progress\"}, \"run_started_at\": \"$NOW\", \"runs\": {\"CI\": [$(done_job macos "$OLD")]}}" >"$T/runoverdue/resp.last"
expect runoverdue 2
echo "{\"run_status\": {\"CI\": \"in_progress\", \"CI \": \"in_progress\"}, \"runs\": {\"CI\": [$(done_job macos "$NOW")], \"CI \": [$(done_job macos "$OLD")]}}" >"$T/runtwo/resp.last"
expect runtwo 2

# #494: a draft PR's runs skip their jobs; marking it ready creates new runs on the same head, which GitHub lists a
# few seconds late and whose jobs appear later still. The skipped draft runs must not count as the workflow's run, and
# the new run is pending while it lists no job: not green.
READY_WF='"workflows": {"ci.yml": "on:\n  pull_request:\n    types: [opened, synchronize, reopened, ready_for_review]\n",
  "bench.yml": "on:\n  pull_request:\n    types: [opened, synchronize, reopened]\n"}'
mkdir -p "$T/readynojobs" "$T/readynotlisted" "$T/readygreen" "$T/readyskipped" "$T/stilldraft"
# The new CI run exists but lists no job yet (the case of PR #492).
echo "{${READY_WF}, ${READY_EVENT}, \"run_status\": {\"Ci \": \"in_progress\"}, \"run_started_at\": \"$NOW\",
  \"run_conclusion\": {\"Ci\": \"skipped\", \"Bench\": \"skipped\"},
  \"run_created_at\": {\"Ci\": \"$DRAFT_AT\", \"Bench\": \"$DRAFT_AT\", \"Ci \": \"$NOW\"},
  \"runs\": {\"Ci\": [$(skip linux)], \"Bench\": [$(skip bench)], \"Ci \": []}}" >"$T/readynojobs/resp.last"
expect readynojobs 4 --once
expect readynojobs 2 --queued-deadline 0
# The new CI run is not listed yet: CI has not started, whatever its skipped draft run says.
echo "{${READY_WF}, ${READY_EVENT}, \"run_conclusion\": {\"Ci\": \"skipped\", \"Bench\": \"skipped\"},
  \"run_created_at\": {\"Ci\": \"$DRAFT_AT\", \"Bench\": \"$DRAFT_AT\"},
  \"runs\": {\"Ci\": [$(skip linux)], \"Bench\": [$(skip bench)]}}" >"$T/readynotlisted/resp.last"
expect readynotlisted 4 --once
expect readynotlisted 2 --queued-deadline 0
# Once the new run has its jobs and they pass, green. Bench does not start again on ready_for_review: its skipped draft
# run still counts (waiting for another would never end).
echo "{${READY_WF}, ${READY_EVENT}, \"run_conclusion\": {\"Ci\": \"skipped\", \"Bench\": \"skipped\"},
  \"run_created_at\": {\"Ci\": \"$DRAFT_AT\", \"Bench\": \"$DRAFT_AT\", \"Ci \": \"$NOW\"},
  \"runs\": {\"Ci\": [$(skip linux)], \"Bench\": [$(skip bench)], \"Ci \": [$(pass linux)]}}" >"$T/readygreen/resp.last"
expect readygreen 0 --queued-deadline 0
# A run skipped after the PR was marked ready (its jobs skip by their own conditions) is the workflow's run.
echo "{${READY_WF}, ${READY_EVENT}, \"run_conclusion\": {\"Ci\": \"skipped\", \"Bench\": \"skipped\"},
  \"run_created_at\": {\"Ci\": \"$NOW\", \"Bench\": \"$DRAFT_AT\"},
  \"runs\": {\"Ci\": [$(skip linux)], \"Bench\": [$(skip bench)]}}" >"$T/readyskipped/resp.last"
expect readyskipped 0 --queued-deadline 0
# While the PR is still a draft, its skipped runs are the runs of the push.
echo "{${READY_WF}, \"draft\": true, ${READY_EVENT}, \"run_conclusion\": {\"Ci\": \"skipped\", \"Bench\": \"skipped\"},
  \"run_created_at\": {\"Ci\": \"$DRAFT_AT\", \"Bench\": \"$DRAFT_AT\"},
  \"runs\": {\"Ci\": [$(skip linux)], \"Bench\": [$(skip bench)]}}" >"$T/stilldraft/resp.last"
expect stilldraft 0 --queued-deadline 0

# #490: right after `git push` the PR can still name the previous head, whose checks are all green. From a checkout on
# the PR's branch (feat/x), the commit last pushed there (origin/feat/x here) is waited for until the PR head is it.
g() { git -C "$T/pushed" -c user.name=t -c user.email=t@example.invalid -c core.hooksPath=/dev/null "$@"; }
git init -q "$T/pushed"
g remote add origin https://github.com/o/r.git
g checkout -q -b feat/x
g commit -q --allow-empty -m a
A="$(g rev-parse HEAD)"
g commit -q --allow-empty -m b
B="$(g rev-parse HEAD)"
g update-ref refs/remotes/origin/feat/x "$B"
mkdir -p "$T/stalehead" "$T/stalehead2" "$T/newerhead"
echo "{\"head\": \"$A\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/stalehead/resp.0"
echo "{\"head\": \"$B\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/stalehead/resp.last"
echo "{\"head\": \"$A\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/stalehead2/resp.last"
pushd "$T/pushed" >/dev/null
expect stalehead 0
expect stalehead2 4 --once
expect stalehead2 5 --queued-deadline 0
popd >/dev/null
# The same head read from another checkout, or with the PR on another branch, is taken as it is; --head waits anywhere.
expect stalehead2 0 --once
echo "{\"head\": \"$A\", \"ref\": \"feat/y\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/newerhead/resp.last"
pushd "$T/pushed" >/dev/null
expect newerhead 0 --once
popd >/dev/null
expect stalehead2 4 --once --head "${B:0:12}"
expect stalehead2 0 --once --head "${A:0:12}"
# A fork PR whose branch shares the name: origin/feat/x is not its head, so nothing is waited for.
mkdir -p "$T/forkhead"
echo "{\"head\": \"$A\", \"head_repo\": \"fork/r\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/forkhead/resp.last"
pushd "$T/pushed" >/dev/null
expect forkhead 0 --once
popd >/dev/null
# A PR head unknown to this checkout (someone else pushed on top, not fetched here) is not waited for.
C=c0ffee0c0ffee0c0ffee0c0ffee0c0ffee0c0ffe
echo "{\"head\": \"$C\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/newerhead/resp.last"
pushd "$T/pushed" >/dev/null
expect newerhead 0 --once
popd >/dev/null
# A force-push back to an ancestor: origin/feat/x moves from B to A while the PR still names B, which contains A.
# B is an earlier value of the ref (its reflog): wait for A, never take B's green checks.
mkdir -p "$T/rewind"
g update-ref refs/remotes/origin/feat/x "$A"
echo "{\"head\": \"$B\", \"runs\": {\"CI\": [$(pass a)]}}" >"$T/rewind/resp.last"
pushd "$T/pushed" >/dev/null
expect rewind 4 --once
popd >/dev/null
# The same rewind with no reflog record of B: B is still a known commit other than the pushed one, so wait (never take
# B because it contains A).
rm -f "$T/pushed/.git/logs/refs/remotes/origin/feat/x"
mkdir -p "$T/rewindnolog"
cp "$T/rewind/resp.last" "$T/rewindnolog/resp.last"
pushd "$T/pushed" >/dev/null
expect rewindnolog 4 --once
popd >/dev/null

# REST fallback (GraphQL refused, as in Claude Code cloud sessions): the same verdicts from the REST API, with the
# repository taken from $GH_REPO or the origin remote, and exit 3 when neither names one.
rest() { # name expected-exit [env...]: run case <name> with GraphQL refused
  local name="$1" want="$2"
  shift 2
  set +e
  env "$@" NO_GRAPHQL=1 STATE_DIR="$T/$name" PATH="$T/bin:$PATH" "$WAIT" 1 --poll 0 >/dev/null 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   rest-$name (exit $got)"; else
    echo "FAIL rest-$name: want $want got $got"
    fails=$((fails + 1))
  fi
}
rest green 0 GH_REPO=o/r
rest failfast 1 GH_REPO=o/r
rest pending 0 GH_REPO=o/r
rest hidden 1 GH_REPO=o/r
rest split 0 GH_REPO=o/r
rest dupcancel 0 GH_REPO=o/r
rest readygreen 0 GH_REPO=o/r
rest early 1 GH_REPO=o/r
rest earlygreen 0 GH_REPO=o/r
run() { printf '{"name":"%s","status":"%s","conclusion":%s,"started_at":"%s","html_url":"https://example.invalid/%s","app":{"slug":"%s"}}' "$@"; }
mkdir -p "$T/restapp" "$T/restapppending" "$T/reststatus" "$T/reststatuspending"
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"check_runs\": [$(run app completed '"failure"' "$NOW" app some-app)]}" >"$T/restapp/resp.last"
rest restapp 1 GH_REPO=o/r
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"check_runs\": [$(run app in_progress null "$NOW" app some-app)]}" >"$T/restapppending/resp.0"
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"check_runs\": [$(run app completed '"neutral"' "$NOW" app some-app)]}" >"$T/restapppending/resp.last"
rest restapppending 0 GH_REPO=o/r
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"statuses\": [{\"context\":\"ext\",\"state\":\"error\",\"created_at\":\"$NOW\"}]}" >"$T/reststatus/resp.last"
rest reststatus 1 GH_REPO=o/r
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"statuses\": [{\"context\":\"ext\",\"state\":\"pending\",\"created_at\":\"$NOW\"}]}" >"$T/reststatuspending/resp.0"
echo "{\"runs\": {\"CI\": [$(pass a)]}, \"statuses\": [{\"context\":\"ext\",\"state\":\"success\",\"created_at\":\"$NOW\"}]}" >"$T/reststatuspending/resp.last"
rest reststatuspending 0 GH_REPO=o/r
# Repository from the origin remote of the current directory, or none at all.
git init -q "$T/clone"
git -C "$T/clone" remote add origin https://github.com/o/r.git
git init -q "$T/noremote"
pushd "$T/clone" >/dev/null
rest green 0 -u GH_REPO
popd >/dev/null
pushd "$T/noremote" >/dev/null
rest green 3 -u GH_REPO
popd >/dev/null
mk wrongrepo last "\"CI\": [$(pass a)]"
rest wrongrepo 3 GH_REPO=x/y
# The previous PR head right after a push (#490) is waited for over REST too.
g update-ref refs/remotes/origin/feat/x "$B"
pushd "$T/pushed" >/dev/null
set +e
NO_GRAPHQL=1 GH_REPO=o/r STATE_DIR="$T/stalehead2" PATH="$T/bin:$PATH" "$WAIT" 1 --poll 0 --once >/dev/null 2>&1
got=$?
set -e
popd >/dev/null
if [[ $got -eq 4 ]]; then echo "ok   rest-stalehead (exit $got)"; else
  echo "FAIL rest-stalehead: want 4 got $got"
  fails=$((fails + 1))
fi

# The trigger parser and filter rules of scripts/ci/pr_workflows.py.
if python3 "$REPO_ROOT/scripts/tests/test_pr_workflows.py"; then echo "ok   pr_workflows unit tests"; else
  echo "FAIL pr_workflows unit tests"
  fails=$((fails + 1))
fi

# --require-ci: a head whose commit message skips CI is not green.
wf skipci last "\"files\": [\"a.kt\"], \"message\": \"wip [skip ci]\", \"runs\": {\"Dep\": [$(pass dep)]}"
expect skipci 0
expect skipci 1 --require-ci

# scripts/ci/auto-approve-pr.sh, which approves the owner's green PRs as the release App (auto-approve.yml).
if "$REPO_ROOT/scripts/tests/test-auto-approve-pr.sh"; then echo "ok   auto-approve-pr tests"; else
  echo "FAIL auto-approve-pr tests"
  fails=$((fails + 1))
fi

# The CodeRabbit approval and merge flow of scripts/ci/drift_audit.py (@coderabbitai approve, --match-head-commit).
if python3 "$REPO_ROOT/scripts/tests/test_drift_audit.py"; then echo "ok   drift_audit unit tests"; else
  echo "FAIL drift_audit unit tests"
  fails=$((fails + 1))
fi

# scripts/issue-milestone.sh, the work-on-issue step that files a merged issue under the next release milestone.
if "$REPO_ROOT/scripts/tests/test-issue-milestone.sh"; then echo "ok   issue-milestone tests"; else
  echo "FAIL issue-milestone tests"
  fails=$((fails + 1))
fi

if [[ $fails -eq 0 ]]; then
  echo "wait-pr-checks: all tests passed"
else
  echo "wait-pr-checks: $fails failure(s)"
  exit 1
fi
