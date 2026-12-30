#!/usr/bin/env bash
# Wait, in the agent's own turn, until every check on a PR's head reaches a terminal state.
#
# PR activity subscriptions only wake an agent for FAILED checks, comments, reviews and the merge/close:
# a check that turns green produces no event, and in-session timers (cron / send_later) can vanish with
# the session. So an agent never ends its turn while checks are pending; it runs this script instead
# (Claude Code: Bash with run_in_background=true, whose exit re-invokes the agent; other harnesses: the
# foreground or their tracked-background equivalent). See AGENTS.md "Waiting for CI".
#
# Usage: scripts/ci/wait-pr-checks.sh <PR> [--poll SECONDS] [--queued-deadline MIN]
#                                          [--running-deadline MIN] [--no-fail-fast] [--once] [--require-ci]
#                                          [--head SHA]
#
# Exit codes:
#   0  every check finished green (pass / skipped), every workflow the push starts has a run, and every workflow run
#      on the head is completed (a run's later jobs, such as ci.yml's OS jobs after `classify`, exist only once
#      earlier ones finish)
#   1  a check failed or was cancelled (with fail-fast, as soon as the first one does); a cancelled copy of a job
#      that also passed in another run on the same head (a duplicate) does not count. Also: the PR has a merge
#      conflict while a workflow it should start has no run (GitHub starts no pull_request run until it is resolved)
#   2  deadline hit: a check stayed queued, or a workflow the push starts had no run, past --queued-deadline after
#      this script started (run it right after the push), or a check ran past --running-deadline since it started =
#      infrastructure failure
#   3  cannot query checks (no `gh`, not authenticated, PR not found): poll the check runs another way
#      (e.g. GitHub MCP `pull_request_read` method `get_check_runs`) on a short tracked timer instead
#   4  with --once: checks are still pending, a workflow the push starts has no run yet, or the PR head is not yet
#      the pushed commit
#   5  the PR head did not become the pushed commit (below) within --queued-deadline: not a runner failure, and no
#      check was read; the PR's checks describe another commit. Check what the branch holds and push again
#
# --once evaluates the checks a single time instead of polling (.github/workflows/auto-approve.yml runs it each time
# a check finishes). --require-ci does not take a head whose commit message skips CI for green: exit 1 instead.
# --head SHA waits for the PR head to be SHA (a full or abbreviated commit id) before reading any check.
#
# GitHub updates a PR's head a few seconds after a push, so right after `git push` the PR can still name the previous
# head, whose checks may all be green (#490). Without --head, when this checkout is on the PR's branch and pushes it
# to the PR's head repository, the commit it last pushed there (`@{push}`, else `<remote>/<branch>`) is waited for
# while the PR head is any other commit this checkout knows (the previous head, also after a force-push back to an
# ancestor). A head unknown here (someone else's newer push) is taken as it is; pass --head after a force-push.
#
# GitHub creates a push's workflow runs one by one, seconds apart, so the checks listed at first can all be green
# while others do not exist yet. The script therefore works out which workflows the push starts, from their
# `on.pull_request` triggers at the PR head (types, branches, paths filters, `[skip ci]`; scripts/ci/pr_workflows.py),
# and reports green only once each of them has a run on the head and every check is done. A workflow whose trigger
# it cannot predict is not waited for; the green verdict names it. When the head commit message carries a skip-CI
# marker, GitHub starts no workflow, and the green verdict says that CI did not run. A run that lists no job yet is
# pending, and the skipped runs a draft got never count for a workflow that marking the PR ready starts again (#494).
#
# Reads the PR with `gh pr view` / `gh pr checks` (GraphQL); when GraphQL is refused, as in Claude Code cloud
# sessions, it reads the same over the REST API (`gh api`) for the repository in $GH_REPO or the `origin` remote.
set -euo pipefail

usage() {
  sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'
  exit 3
}

[[ $# -ge 1 && "$1" != -h && "$1" != --help ]] || usage
PR="$1"
shift
POLL=60
QUEUED_DEADLINE=20
RUNNING_DEADLINE=60
FAIL_FAST=1
ONCE=0
REQUIRE_CI=0
WANT_HEAD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --poll)
      POLL="$2"
      shift 2
      ;;
    --queued-deadline)
      QUEUED_DEADLINE="$2"
      shift 2
      ;;
    --running-deadline)
      RUNNING_DEADLINE="$2"
      shift 2
      ;;
    --no-fail-fast)
      FAIL_FAST=0
      shift
      ;;
    --once)
      ONCE=1
      shift
      ;;
    --require-ci)
      REQUIRE_CI=1
      shift
      ;;
    --head)
      WANT_HEAD="$2"
      shift 2
      ;;
    -h | --help) usage ;;
    *)
      echo "unknown argument: $1" >&2
      usage
      ;;
  esac
done

if ! command -v gh >/dev/null 2>&1; then
  echo "wait-pr-checks: gh not found; poll the PR's check runs another way (exit 3)" >&2
  exit 3
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_EPOCH="$(date +%s)"
ERR="$(mktemp)"
WAIT_CACHE="$(mktemp -d)"
trap 'rm -rf "$ERR" "$WAIT_CACHE"' EXIT

# collect_checks: prints JSON {checks: [{name, bucket, state, startedAt, link}], missing: [workflow paths the push
# starts that have no run on the head yet], unpredictable: {workflow path: why}, conflict: bool}, exit 3 if the PR
# cannot be read. Which workflows the push starts is worked out once per head and base (cached in $WAIT_CACHE). GitHub Actions jobs come from the Actions API for every run on the head commit, not from `gh pr checks`:
# that keeps only the newest check per name, so when two runs share a job name (a `labeled` run next to the push's
# run, a re-run, a duplicate) a skipped copy in one run can hide the same job still running in the other. A job name
# is decided by its non-skipped copies: pending while any runs, failed if any failed, and a cancelled copy only counts
# when no other copy passed (a superseded or hand-cancelled duplicate does not fail the PR). Checks from apps that are
# not Actions jobs are taken from `gh pr checks` as they are.
collect_checks() {
  PR="$PR" SCRIPT_DIR="$SCRIPT_DIR" WAIT_CACHE="$WAIT_CACHE" WANT_HEAD="$WANT_HEAD" python3 - <<'PY'
import json, os, re, subprocess, sys

sys.path.insert(0, os.environ["SCRIPT_DIR"])
import pr_workflows

def gh(*args, ok=(0,)):
    p = subprocess.run(["gh", *args], capture_output=True, text=True)
    if p.returncode not in ok:
        if "no checks reported" in p.stderr.lower():
            return ""
        sys.stderr.write(p.stderr)
        sys.exit(3)
    return p.stdout

def rest_repo():
    """owner/name for the REST fallback: $GH_REPO, else the origin remote (any URL ending in <owner>/<name>[.git])."""
    if os.environ.get("GH_REPO"):
        return os.environ["GH_REPO"].split("github.com/")[-1].strip("/")
    p = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True)
    m = re.search(r"[:/]([^/:]+)/([^/]+?)(?:\.git)?/?$", p.stdout.strip()) if p.returncode == 0 else None
    return f"{m.group(1)}/{m.group(2)}" if m else None

def rest_bucket(status, conclusion):
    if status != "completed":
        return "pending"
    return {"success": "pass", "neutral": "pass", "skipped": "skipping", "stale": "skipping",
            "cancelled": "cancel"}.get(conclusion, "fail")

# `gh pr view` / `gh pr checks` use GraphQL. Where GraphQL is refused (Claude Code cloud sessions answer it with
# HTTP 403) the same data comes from REST: the head from pulls/<n>, the app checks from the head's check runs (minus
# github-actions ones, which the Actions jobs below cover) and its commit statuses.
view = subprocess.run(["gh", "pr", "view", os.environ["PR"], "--json", "headRefOid,url"], capture_output=True, text=True)
if view.returncode == 0:
    pr = json.loads(view.stdout)
    sha, url = pr["headRefOid"], pr["url"]
    repo = "/".join(url.split("/")[3:5])

    pull = json.loads(gh("api", f"repos/{repo}/pulls/{os.environ['PR']}"))

    # gh exits 8 while checks are pending.
    other = json.loads(gh("pr", "checks", os.environ["PR"], "--json", "name,bucket,state,startedAt,link", ok=(0, 8)) or "[]")
    checks = [c for c in other if "/actions/runs/" not in (c.get("link") or "")]
else:
    repo = rest_repo()
    if not repo:
        sys.stderr.write(view.stderr + "wait-pr-checks: gh pr view failed and no GitHub repository for the REST fallback\n")
        sys.exit(3)
    sys.stderr.write(f"wait-pr-checks: gh pr view failed; reading {repo} over REST\n")
    pull = json.loads(gh("api", f"repos/{repo}/pulls/{os.environ['PR']}"))
    sha = pull["head"]["sha"]
    checks = []
    for page in range(1, 11):
        batch = json.loads(gh("api", f"repos/{repo}/commits/{sha}/check-runs?per_page=100&page={page}"))["check_runs"]
        for run in batch:
            if (run.get("app") or {}).get("slug") == "github-actions":
                continue
            checks.append({
                "name": run["name"],
                "bucket": rest_bucket(run["status"], run.get("conclusion")),
                "state": (run.get("conclusion") or run["status"] or "").upper(),
                "startedAt": run.get("started_at") or "",
                "link": run.get("html_url") or "",
            })
        if len(batch) < 100:
            break
    for st in json.loads(gh("api", f"repos/{repo}/commits/{sha}/status?per_page=100"))["statuses"]:
        state = st["state"]
        checks.append({
            "name": st["context"],
            "bucket": {"pending": "pending", "success": "pass"}.get(state, "fail"),
            "state": state.upper(),
            "startedAt": st.get("created_at") or "",
            "link": st.get("target_url") or "",
        })

def git(*args):
    p = subprocess.run(["git", *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None

def awaited_head():
    """The commit the PR head must become before its checks mean anything (#490), or None. GitHub moves the PR head
    a few seconds after a push: until then the PR names the previous head, whose checks can all be green."""
    want = os.environ.get("WANT_HEAD", "").strip().lower()
    if want:
        return None if sha.lower().startswith(want) else want
    branch = git("symbolic-ref", "--short", "-q", "HEAD")
    head = pull.get("head") or {}
    if not branch or branch != head.get("ref"):
        return None
    # The remote-tracking ref of the branch's push destination, and only when that remote is the PR's head repository
    # (a fork PR's branch can share its name with one of the base repository).
    remote = git("for-each-ref", "--format=%(push:remotename)", f"refs/heads/{branch}") or "origin"
    m = re.search(r"[:/]([^/:]+)/([^/]+?)(?:\.git)?/?$", git("remote", "get-url", remote) or "")
    if not m or f"{m.group(1)}/{m.group(2)}".lower() != ((head.get("repo") or {}).get("full_name") or "").lower():
        return None
    tracking = git("rev-parse", "--symbolic-full-name", "@{push}") or f"refs/remotes/{remote}/{branch}"
    pushed = git("rev-parse", "--verify", "-q", f"{tracking}^{{commit}}")
    if not pushed or pushed == sha:
        return None
    # Any other PR head this checkout knows is one it pushed or fetched before (an ordinary push, a rebase, a
    # force-push back to an ancestor, with or without a reflog record of it): wait for the pushed commit exactly.
    # Never accept a known head because it contains the pushed commit: after a rewind the old head does. Only a head
    # unknown here (someone else's newer push, not fetched) is taken as it is; `--head <sha>` fences even that.
    if git("cat-file", "-e", f"{sha}^{{commit}}") is None:
        return None
    return pushed

awaited = awaited_head()
if awaited:
    print(json.dumps({"checks": [], "missing": [], "unpredictable": {}, "skip_ci": False, "conflict": False,
                      "stale_head": {"pr": sha, "pushed": awaited}}))
    sys.exit(0)

runs = []
for page in range(1, 11):
    batch = json.loads(gh("api", f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100&page={page}"))["workflow_runs"]
    runs += batch
    if len(batch) < 100:
        break

def bucket(job):
    # The jobs API can keep a finished job at status in_progress after giving it a conclusion and completed_at
    # (seen on a completed run): those two decide.
    if job["status"] != "completed" and not (job.get("conclusion") and job.get("completed_at")):
        return "pending"
    return {"success": "pass", "neutral": "pass", "skipped": "skipping", "cancelled": "cancel"}.get(job["conclusion"], "fail")

copies = {}
for run in runs:
    jobs = json.loads(gh("api", f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100"))["jobs"]
    entries = [{
        "name": job["name"],
        "bucket": bucket(job),
        "state": (job["conclusion"] or job["status"] or "").upper(),
        "startedAt": job.get("started_at") or "",
        "link": job.get("html_url") or "",
    } for job in jobs]
    status = run.get("status") or "completed"
    if status != "completed" and not any(e["bucket"] == "pending" for e in entries):
        # Every job listed so far is done, but the run is not: it creates further jobs once earlier ones finish
        # (ci.yml's OS jobs after `classify`, a report job after them), and the jobs API can list them late. The run
        # itself stays pending until it completes (#490). Its running deadline counts from its last finished job (from
        # the run's start when it has none): a long run whose final job just ended is not overdue. While one of its
        # jobs is pending, that job's own deadline applies, as for every check (a run with sequential jobs can take
        # longer than one job's deadline: ci.yml's ran 61 min on PR #481).
        # A run that lists no job yet (just created, #494) is queued: the queued deadline applies.
        done = [j.get("completed_at") for j in jobs if j.get("completed_at")]
        since = max(done) if done else (run.get("run_started_at") or "")
        # Keyed by run, apart from the job-name grouping of duplicate runs: one run's record never hides another's.
        copies[("\0run", str(run.get("id")))] = [{
            "name": f"{run['name']} (workflow run {status}, {'more jobs to come' if jobs else 'no jobs yet'})",
            "bucket": "pending",
            "state": status.upper() if jobs else "QUEUED",
            "startedAt": since if status == "in_progress" and jobs else "",
            "link": run.get("html_url") or "",
        }]
    elif status == "completed" and not jobs and run.get("conclusion") not in (None, "success", "neutral", "skipped",
                                                                              "cancelled", "stale"):
        # A run that failed before creating any job (an invalid workflow file: startup_failure) is a failure.
        entries.append({
            "name": f"{run['name']} (workflow run)",
            "bucket": "fail",
            "state": (run.get("conclusion") or "").upper(),
            "startedAt": run.get("run_started_at") or "",
            "link": run.get("html_url") or "",
        })
    for entry in entries:
        copies.setdefault((run["name"], entry["name"]), []).append(entry)

def expectations(base):
    """(workflow paths a push to the PR starts, {path: why unpredictable}, whether the head commit message skips CI,
    workflow paths that marking the PR ready starts again), from the workflows at the head."""
    cache = os.path.join(os.environ["WAIT_CACHE"], f"expected-{sha}-{re.sub(r'[^A-Za-z0-9._-]', '_', base)}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            saved = json.load(f)
        return saved["expected"], saved["unpredictable"], saved["skip_ci"], saved["on_ready"]
    changed = []
    for page in range(1, 31):  # the API lists at most 3000 files
        batch = json.loads(gh("api", f"repos/{repo}/pulls/{os.environ['PR']}/files?per_page=100&page={page}"))
        for f in batch:
            changed.append(f["filename"])
            # GitHub's path filters also match the old path of a renamed file (#538).
            if f.get("previous_filename"):
                changed.append(f["previous_filename"])
        if len(batch) < 100:
            break
    message = json.loads(gh("api", f"repos/{repo}/commits/{sha}"))["commit"]["message"]
    p = subprocess.run(["gh", "api", f"repos/{repo}/contents/.github/workflows?ref={sha}"], capture_output=True, text=True)
    if p.returncode != 0 and "404" not in p.stderr:
        sys.stderr.write(p.stderr)
        sys.exit(3)
    listing = json.loads(p.stdout) if p.returncode == 0 else []
    workflows = {}
    for entry in listing:
        if entry.get("type") == "file" and entry["name"].endswith((".yml", ".yaml")):
            workflows[entry["path"]] = gh("api", f"repos/{repo}/contents/{entry['path']}?ref={sha}",
                                          "-H", "Accept: application/vnd.github.raw+json")
    expected, unpredictable = pr_workflows.expected_workflows(workflows, base, changed, message)
    skip_ci = pr_workflows.skips_ci(message)
    on_ready = pr_workflows.reruns_when_ready(workflows)
    with open(cache, "w") as f:
        json.dump({"expected": expected, "unpredictable": unpredictable, "skip_ci": skip_ci, "on_ready": on_ready}, f)
    return expected, unpredictable, skip_ci, on_ready

def run_path(run):
    return (run.get("path") or "").split("@")[0]

def ready_since():
    """When the PR was last marked ready for review (an ISO timestamp), or None while it is a draft or never was one."""
    if pull.get("draft"):
        return None
    latest = None
    for page in range(1, 11):
        batch = json.loads(gh("api", f"repos/{repo}/issues/{os.environ['PR']}/events?per_page=100&page={page}"))
        for event in batch:
            if event.get("event") == "ready_for_review" and (latest is None or event["created_at"] > latest):
                latest = event["created_at"]
        if len(batch) < 100:
            break
    return latest

expected, unpredictable, skip_ci, on_ready = expectations(pull["base"]["ref"])
# A draft PR's runs of a workflow that starts again on `ready_for_review` skip their jobs; marking the PR ready creates
# a new run on the same head, which GitHub can list a few seconds late. A skipped run created before the PR was last
# marked ready is superseded: it never counts as the workflow's run, so the workflow stays not started until the new
# run is listed (#494).
draft_skipped = [run for run in runs if run_path(run) in on_ready and run.get("status") == "completed"
                 and run.get("conclusion") == "skipped"]
ready_at = ready_since() if draft_skipped else None
superseded = {run.get("id") for run in draft_skipped if ready_at and run.get("created_at") and run["created_at"] < ready_at}
started = {run_path(run) for run in runs if run.get("id") not in superseded}
missing = [path for path in expected if path not in started]

for (_, name), cs in sorted(copies.items()):
    live = [c for c in cs if c["bucket"] != "skipping"] or cs
    if any(c["bucket"] == "pending" for c in live):
        pick = [c for c in live if c["bucket"] == "pending"]
    elif any(c["bucket"] == "fail" for c in live):
        pick = [c for c in live if c["bucket"] == "fail"]
    elif any(c["bucket"] == "pass" for c in live):
        pick = [c for c in live if c["bucket"] == "pass"]
    else:
        pick = live
    checks.append(pick[0])
print(json.dumps({"checks": checks, "missing": missing, "unpredictable": unpredictable, "skip_ci": skip_ci,
                  "conflict": pull.get("mergeable") is False}))
PY
}

while :; do
  set +e
  json="$(collect_checks 2>"$ERR")"
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    cat "$ERR" >&2 || true
    echo "wait-pr-checks: cannot query checks for PR $PR (exit 3)" >&2
    exit 3
  fi

  set +e
  verdict="$(
    CHECKS_JSON="$json" START_EPOCH="$START_EPOCH" QUEUED_DEADLINE="$QUEUED_DEADLINE" \
      RUNNING_DEADLINE="$RUNNING_DEADLINE" FAIL_FAST="$FAIL_FAST" REQUIRE_CI="$REQUIRE_CI" python3 - <<'PY'
import json, os, sys, time
from datetime import datetime

state = json.loads(os.environ["CHECKS_JSON"])
checks, missing = state["checks"], state["missing"]
now = time.time()
waited_min = (now - int(os.environ["START_EPOCH"])) / 60
queued_deadline = float(os.environ["QUEUED_DEADLINE"])
running_deadline = float(os.environ["RUNNING_DEADLINE"])
fail_fast = os.environ["FAIL_FAST"] == "1"

def started_min(c):
    s = c.get("startedAt") or ""
    if not s or s.startswith("0001-"):
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
    return (now - t) / 60

pending, failed, stale = [], [], []
for c in checks:
    bucket = c.get("bucket", "")
    label = f'{c.get("name")} [{c.get("state")}] {c.get("link", "")}'
    if bucket in ("fail", "cancel"):
        failed.append(label)
    elif bucket == "pending":
        pending.append(label)
        check_state = (c.get("state") or "").upper()  # not `state`: that is the parsed CHECKS_JSON
        run_min = started_min(c)
        queued = check_state in ("QUEUED", "PENDING", "WAITING", "REQUESTED", "EXPECTED", "ACTION_REQUIRED")
        if queued or run_min is None:
            if waited_min >= queued_deadline:
                stale.append(f"queued >= {queued_deadline:.0f} min: {label}")
        elif run_min >= running_deadline:
            stale.append(f"running {run_min:.0f} min >= {running_deadline:.0f} min: {label}")

stamp = time.strftime("%H:%M:%S")
stale_head = state.get("stale_head")
if stale_head:
    print(f"[{stamp}] PR head {stale_head['pr'][:12]} is not yet the pushed commit {stale_head['pushed'][:12]}",
          file=sys.stderr)
    if waited_min >= queued_deadline:
        print(f"HEAD MISMATCH\nthe PR head is still {stale_head['pr']} {queued_deadline:.0f} min after start, "
              f"not the pushed commit {stale_head['pushed']}"); sys.exit(5)
    sys.exit(10)  # keep waiting
not_started = f", {len(missing)} workflow(s) not started" if missing else ""
print(f"[{stamp}] {len(checks)} checks: {len(pending)} pending, {len(failed)} failed{not_started}", file=sys.stderr)
if failed and (fail_fast or (not pending and not missing)):
    print("FAILED\n" + "\n".join(failed)); sys.exit(1)
if missing and state["conflict"]:
    print("FAILED\nmerge conflict: GitHub starts no pull_request workflow until it is resolved; no run yet of "
          + ", ".join(missing)); sys.exit(1)
if missing and waited_min >= queued_deadline:
    stale += [f"no run {queued_deadline:.0f} min after start: {path}" for path in missing]
if stale:
    print("DEADLINE\n" + "\n".join(stale)); sys.exit(2)
if not pending and not missing and checks:
    if state["skip_ci"] and os.environ["REQUIRE_CI"] == "1":
        print("FAILED\nthe head commit message has a skip-CI marker: GitHub started no pull_request workflow for this "
              "push, so CI did not run"); sys.exit(1)
    print("GREEN")
    if state["skip_ci"]:
        print("the head commit message has a skip-CI marker: GitHub started no pull_request workflow for this push, "
              "so CI did not run (a marker quoted in the message counts too)")
    for path, why in sorted(state["unpredictable"].items()):
        print(f"not waited for: {path}: {why}")
    sys.exit(0)
if not checks and waited_min >= queued_deadline:
    print(f"DEADLINE\nno checks reported {queued_deadline:.0f} min after start"); sys.exit(2)
sys.exit(10)  # keep waiting
PY
  )"
  code=$?
  set -e
  if [[ $code -ne 10 ]]; then
    echo "$verdict"
    exit "$code"
  fi
  if [[ $ONCE -eq 1 ]]; then
    echo "PENDING"
    exit 4
  fi
  sleep "$POLL"
done
