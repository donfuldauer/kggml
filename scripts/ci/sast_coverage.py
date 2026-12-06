#!/usr/bin/env python3
"""Keeps every pull request merged to main covered by CodeQL, as OpenSSF Scorecard's SAST check expects (#265).

Scorecard's SAST check takes the last 30 commits of the default branch, looks up the merged pull request of each
(commits that reached the branch without one are skipped) and counts the commit as checked when that pull request's
head commit has a completed code scanning check run (GitHub's `CodeQL` check, apps `github-advanced-security` /
`github-code-scanning`) that succeeded or was neutral. Two subcommands:

  audit   offline, every PR (repo-hygiene.yml `workflow-audit`, ci-local.sh step `parity`): the conditions that make
          every merged pull request get that check run.
            - codeql.yml runs on `pull_request` for opened, synchronize, reopened and ready_for_review, with no
              branches / paths filter, and has a job analysing pull requests (`github/codeql-action/analyze`) whose
              only condition, if any, skips drafts (a draft cannot be merged; ready_for_review starts the run).
            - Every workflow step that opens a pull request (`gh pr create`, `gh api .../pulls ... base=`,
              peter-evans/create-pull-request) authenticates with a GitHub App or personal token, never with the
              workflow's GITHUB_TOKEN: GitHub starts no `pull_request` workflow for a pull request that token opens,
              so CodeQL would never run on it. A `<token> || secrets.GITHUB_TOKEN` fallback is accepted only when the
              step's or job's `if:` requires the first token (a plain `&&` of comparisons with `<token> != ''`), so it cannot
              open the pull request with GITHUB_TOKEN.
  report  online, weekly (codeql.yml `sast-coverage`) or by hand: Scorecard's count for the last N commits of a
          branch, through `gh api` (needs contents, pull-requests and checks read). Prints one line per commit and a
          summary; exits 1 when a commit with a merged pull request is unchecked.

Usage: scripts/ci/sast_coverage.py audit [--root <repo>]
       scripts/ci/sast_coverage.py report --repo <owner/name> [--branch main] [--commits 30] [--summary <file>]
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_workflows import ParseError, parse_document, pull_request_trigger  # noqa: E402  # sibling module, path above

# What Scorecard's SAST check accepts (checks/raw/sast.go): the code scanning apps and these conclusions.
SAST_APPS = frozenset({"github-advanced-security", "github-code-scanning", "lgtm-com", "sonarcloud"})
SAST_CONCLUSIONS = frozenset({"success", "neutral"})
REQUIRED_TYPES = ("opened", "synchronize", "reopened", "ready_for_review")
DRAFT_ONLY_CONDITIONS = frozenset({"${{ !github.event.pull_request.draft }}", "!github.event.pull_request.draft"})
DEFAULT_TOKENS = frozenset({"github.token", "secrets.github_token"})

# A shell command that opens a pull request: `gh pr create`, or a REST call to .../pulls with a base branch.
_RE_GH_PR_CREATE = re.compile(r"\bgh\s+pr\s+create\b")
# A `gh api` command line whose endpoint is exactly .../pulls (not /pulls/<n>/..., not /pulls?query), with flags such as
# `--method POST` anywhere on it; it opens a pull request when it also sends a base branch or uses POST.
_RE_GH_API = re.compile(r"\bgh\s+api\b[^\n]*")
_RE_PULLS_ENDPOINT = re.compile(r"""(?:^|\s)["']?[^\s"'-][^\s"']*/pulls["']?(?=\s|$)""")
_RE_CREATE_ARGS = re.compile(r"""\bbase=|(?:-X|--method)[\s=]+["']?POST\b""", re.IGNORECASE)
_RE_CREATE_PR_ACTION = re.compile(r"^peter-evans/create-pull-request@")


# --------------------------------------------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------------------------------------------


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _uses_analyze(job: dict[str, object]) -> bool:
    steps = job.get("steps")
    if not isinstance(steps, list):
        return False
    # The analyze step itself must run whenever the job does: no `if:` beyond the job's draft-only one.
    return any(
        isinstance(step, dict)
        and str(step.get("uses", "")).startswith("github/codeql-action/analyze@")
        and (step.get("if") is None or str(step.get("if")).strip() in DRAFT_ONLY_CONDITIONS)
        for step in steps
    )


def audit_codeql(text: str) -> list[str]:
    """Problems that would let a merged pull request reach main without a CodeQL run; [] when there are none."""
    try:
        trigger = pull_request_trigger(text)
        doc = parse_document(text)
    except ParseError as e:
        return [f"codeql.yml: cannot read it ({e})"]
    if trigger is None:
        return ["codeql.yml: does not run on pull_request"]
    problems = [
        f"codeql.yml: on.pull_request.types lacks {kind}" for kind in REQUIRED_TYPES if kind not in trigger.types
    ]
    for name, value in (
        ("branches", trigger.branches),
        ("branches-ignore", trigger.branches_ignore),
        ("paths", trigger.paths),
        ("paths-ignore", trigger.paths_ignore),
    ):
        if value is not None:
            problems.append(f"codeql.yml: on.pull_request has a {name} filter (Scorecard expects a run on every PR)")
    jobs = _mapping(_mapping(doc).get("jobs"))
    pr_jobs = [
        name
        for name, job in jobs.items()
        if isinstance(job, dict)
        and _uses_analyze(job)
        and (job.get("if") is None or str(job.get("if")).strip() in DRAFT_ONLY_CONDITIONS)
    ]
    if not pr_jobs:
        problems.append(
            "codeql.yml: no job runs github/codeql-action/analyze on every ready pull request "
            "(its only allowed `if:` is `${{ !github.event.pull_request.draft }}`)"
        )
    return problems


def _alternatives(expression: str) -> list[str]:
    """The tokens of an expression such as `${{ secrets.A || secrets.GITHUB_TOKEN }}`, in order, lower-cased."""
    inner = expression.strip()
    if inner.startswith("${{") and inner.endswith("}}"):
        inner = inner[3:-2]
    return [alt.strip().lower() for alt in inner.split("||")]


# One term of a guard the audit can read: a context path, optionally compared with a literal or another path.
_RE_GUARD_TERM = re.compile(r"""[\w.\-]+(?:\s*(?:==|!=)\s*(?:'[^'&|()!]*'|"[^"&|()!]*"|[\w.\-]+))?""")


def _requires_token(condition: object, token: str) -> bool:
    """Whether an `if:` runs the step only when `token` is set.

    Only a plain conjunction is read: terms joined by `&&`, each a context path or a `==` / `!=` comparison with a
    literal (no parentheses, function calls, `!` or `||`), one of them `<token> != ''` (or `""`) or `<token>` alone.
    Anything else is not trusted as a guard.
    """
    if not isinstance(condition, str):
        return False
    inner = condition.strip()
    if inner.startswith("${{") and inner.endswith("}}"):
        inner = inner[3:-2]
    terms = [term.strip() for term in inner.split("&&")]
    if not all(_RE_GUARD_TERM.fullmatch(term) for term in terms):
        return False
    for term in terms:
        if term.lower() == token:
            return True
        m = re.fullmatch(r"(\S+)\s*!=\s*(?:''|\"\")", term)
        if m and m.group(1).lower() == token:
            return True
    return False


def _token_problem(token: object, conditions: list[object]) -> str | None:
    """Why a PR-opening step's token can start no pull_request workflow; None when it is fine.

    A `<token> || secrets.GITHUB_TOKEN` fallback passes only when the step's or job's `if:` requires the first token
    (`if: ${{ secrets.PAT != '' }}`, possibly `&&`-combined), so the step cannot open the pull request with
    GITHUB_TOKEN.
    """
    if not isinstance(token, str) or not token.strip():
        return "opens a pull request without an explicit App / personal token"
    alternatives = _alternatives(token)
    if alternatives[0] in DEFAULT_TOKENS:
        return (
            "opens a pull request with the workflow's GITHUB_TOKEN, which starts no pull_request workflow (no CodeQL "
            "run); use the release App token or a personal token"
        )
    if any(alt in DEFAULT_TOKENS for alt in alternatives[1:]) and not any(
        _requires_token(c, alternatives[0]) for c in conditions
    ):
        return (
            f"falls back to GITHUB_TOKEN when {alternatives[0]} is empty, and would then open a pull request no "
            f"pull_request workflow runs on; guard the step with `if: ${{{{ {alternatives[0]} != '' }}}}`"
        )
    return None


def _opens_pull_request(step: dict[str, object]) -> bool:
    if _RE_CREATE_PR_ACTION.match(str(step.get("uses", ""))):
        return True
    run = step.get("run")
    if not isinstance(run, str):
        return False
    joined = re.sub(r"\\\n\s*", " ", run)  # follow `\` line continuations
    if _RE_GH_PR_CREATE.search(joined):
        return True
    return any(
        _RE_PULLS_ENDPOINT.search(m.group(0)) and _RE_CREATE_ARGS.search(m.group(0))
        for m in _RE_GH_API.finditer(joined)
    )


def audit_pr_tokens(path: str, text: str) -> list[str]:
    """Steps of one workflow that open a pull request with the workflow's GITHUB_TOKEN (or no token at all)."""
    try:
        doc = _mapping(parse_document(text))
    except ParseError as e:
        return [f"{path}: cannot read it ({e})"]
    workflow_env = _mapping(doc.get("env"))
    problems = []
    for job_name, job in _mapping(doc.get("jobs")).items():
        if not isinstance(job, dict):
            continue
        job_env = _mapping(job.get("env"))
        steps = job.get("steps")
        for index, step in enumerate(steps if isinstance(steps, list) else []):
            if not isinstance(step, dict) or not _opens_pull_request(step):
                continue
            where = f"{path}: job {job_name}, step {step.get('name') or index + 1}"
            if str(step.get("uses", "")).startswith("peter-evans/"):
                token = _mapping(step.get("with")).get("token")
            else:
                env = {**workflow_env, **job_env, **_mapping(step.get("env"))}
                token = env.get("GH_TOKEN", env.get("GITHUB_TOKEN"))
            problem = _token_problem(token, [job.get("if"), step.get("if")])
            if problem:
                problems.append(f"{where}: {problem}")
    return problems


def audit(root: Path) -> list[str]:
    workflows = root / ".github" / "workflows"
    codeql = workflows / "codeql.yml"
    problems = audit_codeql(codeql.read_text(encoding="utf-8")) if codeql.is_file() else ["codeql.yml is missing"]
    for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
        problems += audit_pr_tokens(f".github/workflows/{path.name}", path.read_text(encoding="utf-8"))
    return problems


# --------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------

Fetch = Callable[[str], object]


def gh_fetch(path: str) -> object:
    """GET a REST path with `gh api` (GraphQL is not needed, so this works where only REST is allowed)."""
    out = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


@dataclasses.dataclass(frozen=True)
class CommitCoverage:
    sha: str
    pr: int | None  # None: no merged pull request, which Scorecard skips
    checks: tuple[str, ...]  # the qualifying SAST check runs on the pull request's head ("name (app)")

    @property
    def checked(self) -> bool:
        return self.pr is None or bool(self.checks)


def coverage(fetch: Fetch, repo: str, branch: str, count: int) -> list[CommitCoverage]:
    commits = fetch(f"repos/{repo}/commits?sha={branch}&per_page={count}")
    if not isinstance(commits, list):
        raise ValueError(f"unexpected commits response: {commits!r:.200}")
    heads: dict[str, tuple[str, ...]] = {}
    result = []
    for commit in commits:
        sha = str(commit["sha"])
        pulls = fetch(f"repos/{repo}/commits/{sha}/pulls")
        merged = [p for p in pulls if isinstance(p, dict) and p.get("merged_at")] if isinstance(pulls, list) else []
        if not merged:
            result.append(CommitCoverage(sha, None, ()))
            continue
        pr = merged[0]
        head = str(pr["head"]["sha"])
        if head not in heads:
            runs: list[dict[str, object]] = []
            for page in itertools.count(1):  # until a short page
                batch = _mapping(fetch(f"repos/{repo}/commits/{head}/check-runs?per_page=100&page={page}"))
                items = batch.get("check_runs")
                if not isinstance(items, list):
                    raise ValueError(f"unexpected check-runs response for {head}: {batch!r:.200}")
                runs += [run for run in items if isinstance(run, dict)]
                if len(items) < 100:
                    break
            heads[head] = tuple(
                f"{run.get('name')} ({_mapping(run.get('app')).get('slug')})"
                for run in runs
                if run.get("status") == "completed"
                and run.get("conclusion") in SAST_CONCLUSIONS
                and _mapping(run.get("app")).get("slug") in SAST_APPS
            )
        result.append(CommitCoverage(sha, int(pr["number"]), heads[head]))
    return result


def render(rows: list[CommitCoverage], repo: str, branch: str) -> str:
    considered = [r for r in rows if r.pr is not None]
    checked = [r for r in considered if r.checked]
    lines = [
        f"### SAST coverage of {repo}@{branch} (OpenSSF Scorecard SAST, #265)",
        "",
        f"{len(checked)} of {len(considered)} commits with a merged pull request are checked by a SAST tool "
        f"({len(rows) - len(considered)} without a pull request are skipped, as Scorecard does).",
        "",
        "| Commit | Pull request | SAST check runs on its head |",
        "| --- | --- | --- |",
    ]
    for r in rows:
        pr = f"#{r.pr}" if r.pr is not None else "none (skipped)"
        checks = ", ".join(r.checks) if r.checks else ("—" if r.pr is None else "**none**")
        lines.append(f"| `{r.sha[:12]}` | {pr} | {checks} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_audit = sub.add_parser("audit", help="offline: CodeQL triggers and the tokens of PR-opening steps")
    p_audit.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p_report = sub.add_parser("report", help="online: Scorecard's SAST count for the last commits of a branch")
    p_report.add_argument("--repo", required=True, help="owner/name")
    p_report.add_argument("--branch", default="main")
    p_report.add_argument("--commits", type=int, default=30, help="how many commits (Scorecard reads 30)")
    p_report.add_argument("--summary", type=Path, help="also append the report to this file (GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    if args.command == "audit":
        problems = audit(args.root)
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        if not problems:
            print(
                "SAST coverage audit: codeql.yml runs on every ready pull request, and no workflow opens one with "
                "GITHUB_TOKEN"
            )
        return 1 if problems else 0

    try:
        rows = coverage(gh_fetch, args.repo, args.branch, args.commits)
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError) as e:
        print(f"error: cannot read the commits / pull requests / check runs: {e}", file=sys.stderr)
        return 2
    report = render(rows, args.repo, args.branch)
    print(report, end="")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(report)
    unchecked = [r for r in rows if not r.checked]
    for r in unchecked:
        print(f"FAIL: {r.sha[:12]} (PR #{r.pr}) has no completed SAST check run on its head", file=sys.stderr)
    return 1 if unchecked else 0


if __name__ == "__main__":
    sys.exit(main())
