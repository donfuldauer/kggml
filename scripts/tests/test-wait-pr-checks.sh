#!/usr/bin/env bash
# Regression test for scripts/ci/wait-pr-checks.sh against a fake `gh` (no network, no GitHub).
#
# Each case is a directory of poll fixtures: resp.<n> (the n-th poll, 0-based) or resp.last (every later poll), a
# JSON object {"runs": {"<run name>": [job, ...], ...}, "checks": [non-Actions check, ...]}. The fake answers
# `gh pr view` (and counts the poll), `gh pr checks`, and the Actions API calls for runs and jobs from it; a file
# resp.<n>.rc makes `gh pr view` fail with that exit code instead.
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
if os.environ.get("NO_GRAPHQL") == "1":
    if args[0] == "pr":
        sys.stderr.write("HTTP 403: GitHub GraphQL is not available\n")
        sys.exit(1)
    if args[0] == "api" and args[1] == "repos/o/r/pulls/1":
        print(json.dumps({"head": {"sha": "abc123"}}))
        sys.exit(0)
    if args[0] == "api" and args[1].startswith("repos/o/r/commits/abc123/check-runs"):
        page = int(args[1].split("page=")[-1])
        actions = [dict(j, status="completed", conclusion="failure", app={"slug": "github-actions"}) for _, js in runs for j in js]
        print(json.dumps({"check_runs": (data.get("check_runs", []) + actions) if page == 1 else []}))
        sys.exit(0)
    if args[0] == "api" and args[1].startswith("repos/o/r/commits/abc123/status"):
        print(json.dumps({"statuses": data.get("statuses", [])}))
        sys.exit(0)
    if args[0] == "api" and "/pulls/" in args[1]:
        sys.exit(1)
if args[:2] == ["pr", "view"]:
    print(json.dumps({"headRefOid": "abc123", "url": "https://github.com/o/r/pull/1"}))
elif args[:2] == ["pr", "checks"]:
    print(json.dumps(data.get("checks", [])))
elif args[0] == "api" and "/jobs" in args[1]:
    run_id = int(args[1].split("/runs/")[1].split("/")[0])
    print(json.dumps({"jobs": runs[run_id][1]}))
elif args[0] == "api":
    page = int(args[1].split("page=")[-1])
    # Run names are stripped: fixtures tell two runs of one workflow apart by trailing spaces ("CI", "CI ").
    listed = [{"id": i, "name": name.strip()} for i, (name, _) in enumerate(runs)] if page == 1 else []
    print(json.dumps({"workflow_runs": listed}))
else:
    sys.exit(2)
GH
chmod +x "$T/bin/gh"

iso() { python3 -c "import sys,datetime;print((datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=int(sys.argv[1]))).strftime('%Y-%m-%dT%H:%M:%SZ'))" "$1"; }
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

if [[ $fails -eq 0 ]]; then
  echo "wait-pr-checks: all tests passed"
else
  echo "wait-pr-checks: $fails failure(s)"
  exit 1
fi
