#!/usr/bin/env python3
"""Unit tests for scripts/ci/sast_coverage.py (#265; run by repo-hygiene.yml `workflow-audit` and ci-local.sh).

Usage: python3 scripts/tests/test_sast_coverage.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import pr_workflows as pw  # noqa: E402  # found through the path set above
import sast_coverage as sc  # noqa: E402  # found through the path set above

CODEQL_OK = """name: CodeQL
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
  schedule:
    - cron: "17 6 * * 1"
jobs:
  analyze:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: ubuntu-latest
    steps:
      - uses: github/codeql-action/init@abc # v4
      - uses: github/codeql-action/analyze@abc # v4
  weekly:
    if: ${{ github.event_name != 'pull_request' }}
    runs-on: ubuntu-latest
    steps:
      - uses: github/codeql-action/analyze@abc # v4
"""


def opener(token_env: str, job_env: str = "", command: str = 'gh api "repos/${R}/pulls" -f base=main') -> str:
    return f"""name: x
on: workflow_dispatch
jobs:
  open:
    runs-on: ubuntu-latest
{job_env}    steps:
      - name: Open it
{token_env}        run: |
          set -euo pipefail
          {command} \\
            -f head=b --jq .number
"""


class AuditCodeqlTest(unittest.TestCase):
    def test_repository_workflows_pass(self) -> None:
        self.assertEqual(sc.audit(REPO_ROOT), [])

    def test_good_workflow(self) -> None:
        self.assertEqual(sc.audit_codeql(CODEQL_OK), [])

    def test_missing_types(self) -> None:
        text = CODEQL_OK.replace("types: [opened, synchronize, reopened, ready_for_review]", "types: [opened]")
        problems = sc.audit_codeql(text)
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("ready_for_review" in p for p in problems))

    def test_default_types_lack_ready_for_review(self) -> None:
        text = CODEQL_OK.replace("    types: [opened, synchronize, reopened, ready_for_review]\n", "")
        self.assertEqual(sc.audit_codeql(text), ["codeql.yml: on.pull_request.types lacks ready_for_review"])

    def test_path_and_branch_filters(self) -> None:
        text = CODEQL_OK.replace("    types:", "    paths: ['**.cpp']\n    branches-ignore: [x]\n    types:")
        problems = sc.audit_codeql(text)
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(any("paths filter" in p for p in problems))
        self.assertTrue(any("branches-ignore filter" in p for p in problems))

    def test_no_pull_request_trigger(self) -> None:
        text = CODEQL_OK.replace("  pull_request:\n    types: [opened, synchronize, reopened, ready_for_review]\n", "")
        self.assertEqual(sc.audit_codeql(text), ["codeql.yml: does not run on pull_request"])

    def test_pr_job_with_another_condition(self) -> None:
        text = CODEQL_OK.replace(
            "${{ !github.event.pull_request.draft }}", "${{ contains(github.event.pull_request.labels.*.name, 'x') }}"
        )
        problems = sc.audit_codeql(text)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no job runs github/codeql-action/analyze", problems[0])

    def test_conditional_analyze_step(self) -> None:
        text = CODEQL_OK.replace(
            "      - uses: github/codeql-action/analyze@abc # v4\n  weekly:",
            "      - uses: github/codeql-action/analyze@abc # v4\n        if: ${{ false }}\n  weekly:",
        )
        problems = sc.audit_codeql(text)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no job runs github/codeql-action/analyze", problems[0])

    def test_pr_job_without_condition(self) -> None:
        text = CODEQL_OK.replace("    if: ${{ !github.event.pull_request.draft }}\n", "")
        self.assertEqual(sc.audit_codeql(text), [])

    def test_unreadable(self) -> None:
        self.assertIn("cannot read", sc.audit_codeql("on: [push\n")[0])


class AuditTokensTest(unittest.TestCase):
    def test_app_token_passes(self) -> None:
        text = opener("        env:\n          GH_TOKEN: ${{ steps.app-token.outputs.token }}\n")
        self.assertEqual(sc.audit_pr_tokens("w.yml", text), [])

    def test_github_token_fails(self) -> None:
        for value in ("${{ github.token }}", "${{ secrets.GITHUB_TOKEN }}", "${{ github.token || secrets.PAT }}"):
            text = opener(f"        env:\n          GH_TOKEN: {value}\n")
            problems = sc.audit_pr_tokens("w.yml", text)
            self.assertEqual(len(problems), 1, (value, problems))
            self.assertIn("job open, step Open it", problems[0])
            self.assertIn("GITHUB_TOKEN", problems[0])

    def test_unguarded_fallback_fails(self) -> None:
        text = opener("        env:\n          GH_TOKEN: ${{ secrets.PAT || secrets.GITHUB_TOKEN }}\n")
        problems = sc.audit_pr_tokens("w.yml", text)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("falls back to GITHUB_TOKEN when secrets.pat is empty", problems[0])

    def test_guarded_fallback_passes(self) -> None:
        env = "        env:\n          GH_TOKEN: ${{ secrets.PAT || secrets.GITHUB_TOKEN }}\n"
        step_guard = "        if: ${{ secrets.PAT != '' }}\n" + env
        self.assertEqual(sc.audit_pr_tokens("w.yml", opener(step_guard)), [])
        job_guard = opener(env).replace("    runs-on:", "    if: ${{ secrets.PAT != '' }}\n    runs-on:")
        self.assertEqual(sc.audit_pr_tokens("w.yml", job_guard), [])
        for guard in (
            "${{ github.event_name == 'push' && secrets.PAT != \"\" }}",
            "secrets.PAT",
        ):
            text = opener(f"        if: {guard}\n" + env)
            self.assertEqual(sc.audit_pr_tokens("w.yml", text), [], guard)

    def test_guards_that_do_not_require_the_token_fail(self) -> None:
        env = "        env:\n          GH_TOKEN: ${{ secrets.PAT || secrets.GITHUB_TOKEN }}\n"
        for guard in (
            "${{ secrets.PAT == '' }}",
            "${{ secrets.PAT != '' || github.event_name == 'push' }}",
            "${{ !secrets.PAT }}",
            "${{ !(true && secrets.PAT && true) }}",
            "${{ !(secrets.PAT != '') }}",
            "${{ contains('x && secrets.PAT && y', 'x') }}",
            "${{ github.ref == 'a && secrets.PAT' }}",
            "${{ (secrets.PAT != '') }}",
            "${{ fromJSON('true') && secrets.PAT != '' }}",
            "${{ secrets.PAT != 'x' }}",
            "${{ secrets.PATX != '' }}",
        ):
            text = opener(f"        if: {guard}\n" + env)
            self.assertEqual(len(sc.audit_pr_tokens("w.yml", text)), 1, guard)

    def test_job_env_and_step_override(self) -> None:
        job_env = "    env:\n      GH_TOKEN: ${{ github.token }}\n"
        self.assertEqual(len(sc.audit_pr_tokens("w.yml", opener("", job_env))), 1)
        step_env = "        env:\n          GH_TOKEN: ${{ secrets.PAT }}\n"
        self.assertEqual(sc.audit_pr_tokens("w.yml", opener(step_env, job_env)), [])

    def test_no_token(self) -> None:
        problems = sc.audit_pr_tokens("w.yml", opener(""))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("without an explicit", problems[0])

    def test_gh_pr_create(self) -> None:
        text = opener("        env:\n          GH_TOKEN: ${{ github.token }}\n", command="gh pr create --fill")
        self.assertEqual(len(sc.audit_pr_tokens("w.yml", text)), 1)

    def test_method_flag_before_endpoint(self) -> None:
        env = "        env:\n          GH_TOKEN: ${{ github.token }}\n"
        for command in (
            "gh api --method POST repos/o/r/pulls -f head=b",
            'gh api -X POST "repos/${R}/pulls" -f title=t',
            "gh api -H 'Accept: x' repos/o/r/pulls -f base=main",
        ):
            self.assertEqual(len(sc.audit_pr_tokens("w.yml", opener(env, command=command))), 1, command)

    def test_folded_run_block(self) -> None:
        text = """on: push
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - env:
          GH_TOKEN: ${{ github.token }}
        run: >-
          gh api repos/o/r/pulls
          -f base=main -f head=b
"""
        self.assertEqual(len(sc.audit_pr_tokens("w.yml", text)), 1)
        self.assertEqual(
            pw.parse_document(text)["jobs"]["j"]["steps"][0]["run"],  # type: ignore[index]  # test data
            "gh api repos/o/r/pulls -f base=main -f head=b",
        )

    def test_other_pulls_calls_are_ignored(self) -> None:
        for command in (
            'gh api "repos/${R}/pulls/1/reviews"',
            'gh api "repos/${R}/pulls?state=open"',
            'gh api "repos/${R}/pulls" --jq ".[].number"',  # a GET listing
        ):
            text = opener("        env:\n          GH_TOKEN: ${{ github.token }}\n", command=command)
            self.assertEqual(sc.audit_pr_tokens("w.yml", text), [], command)

    def test_create_pull_request_action(self) -> None:
        text = """on: push
jobs:
  j:
    runs-on: ubuntu-latest
    steps:
      - uses: peter-evans/create-pull-request@abc # v7
        with:
          token: ${{ secrets.GITHUB_TOKEN }}
"""
        self.assertEqual(len(sc.audit_pr_tokens("w.yml", text)), 1)
        self.assertEqual(sc.audit_pr_tokens("w.yml", text.replace("secrets.GITHUB_TOKEN", "secrets.BOT")), [])


def fake_fetch(responses: dict[str, object]) -> sc.Fetch:
    def fetch(path: str) -> object:
        return responses[path]

    return fetch


def check_run(slug: str, conclusion: str = "success", status: str = "completed", name: str = "CodeQL") -> object:
    return {"name": name, "status": status, "conclusion": conclusion, "app": {"slug": slug}}


class ReportTest(unittest.TestCase):
    def responses(self) -> dict[str, object]:
        repo = "o/r"
        return {
            f"repos/{repo}/commits?sha=main&per_page=4": [{"sha": s} for s in ("c1", "c2", "c3", "c4")],
            f"repos/{repo}/commits/c1/pulls": [{"number": 10, "merged_at": "t", "head": {"sha": "h10"}}],
            f"repos/{repo}/commits/c2/pulls": [],  # direct push: skipped
            # an open PR first, then the merged one
            f"repos/{repo}/commits/c3/pulls": [
                {"number": 12, "merged_at": None, "head": {"sha": "h12"}},
                {"number": 11, "merged_at": "t", "head": {"sha": "h11"}},
            ],
            f"repos/{repo}/commits/c4/pulls": [{"number": 10, "merged_at": "t", "head": {"sha": "h10"}}],
            f"repos/{repo}/commits/h10/check-runs?per_page=100&page=1": {
                "check_runs": [
                    check_run("github-actions", name="CodeQL (c-cpp)"),
                    check_run("github-advanced-security", conclusion="neutral"),
                ]
            },
            f"repos/{repo}/commits/h11/check-runs?per_page=100&page=1": {
                "check_runs": [
                    check_run("github-actions", name="CodeQL (c-cpp)"),  # the job, not the code scanning check
                    check_run("github-advanced-security", conclusion="failure"),
                    check_run("github-code-scanning", status="in_progress", conclusion=""),
                ]
            },
        }

    def test_coverage(self) -> None:
        calls: list[str] = []
        responses = self.responses()

        def fetch(path: str) -> object:
            calls.append(path)
            return responses[path]

        rows = sc.coverage(fetch, "o/r", "main", 4)
        self.assertEqual([(r.sha, r.pr, r.checked) for r in rows], [
            ("c1", 10, True), ("c2", None, True), ("c3", 11, False), ("c4", 10, True)
        ])  # fmt: skip
        self.assertEqual(rows[0].checks, ("CodeQL (github-advanced-security)",))
        self.assertEqual(calls.count("repos/o/r/commits/h10/check-runs?per_page=100&page=1"), 1)  # cached per head

        text = sc.render(rows, "o/r", "main")
        self.assertIn("2 of 3 commits with a merged pull request are checked", text)
        self.assertIn("1 without a pull request are skipped", text)
        self.assertIn("| `c3` | #11 | **none** |", text)
        self.assertIn("| `c2` | none (skipped) | — |", text)

    def test_check_runs_are_paged(self) -> None:
        other = [check_run("github-actions", name=f"job {i}") for i in range(100)]
        responses = {
            "repos/o/r/commits?sha=main&per_page=1": [{"sha": "c1"}],
            "repos/o/r/commits/c1/pulls": [{"number": 1, "merged_at": "t", "head": {"sha": "h"}}],
            "repos/o/r/commits/h/check-runs?per_page=100&page=1": {"check_runs": other},
            "repos/o/r/commits/h/check-runs?per_page=100&page=2": {"check_runs": [check_run("github-code-scanning")]},
        }
        rows = sc.coverage(fake_fetch(responses), "o/r", "main", 1)
        self.assertEqual(rows[0].checks, ("CodeQL (github-code-scanning)",))

    def test_check_runs_past_ten_pages(self) -> None:
        full = {"check_runs": [check_run("github-actions", name="job") for _ in range(100)]}
        responses: dict[str, object] = {
            "repos/o/r/commits?sha=main&per_page=1": [{"sha": "c1"}],
            "repos/o/r/commits/c1/pulls": [{"number": 1, "merged_at": "t", "head": {"sha": "h"}}],
        }
        for page in range(1, 11):
            responses[f"repos/o/r/commits/h/check-runs?per_page=100&page={page}"] = full
        responses["repos/o/r/commits/h/check-runs?per_page=100&page=11"] = {
            "check_runs": [check_run("github-code-scanning")]
        }
        rows = sc.coverage(fake_fetch(responses), "o/r", "main", 1)
        self.assertEqual(rows[0].checks, ("CodeQL (github-code-scanning)",))

    def test_bad_commits_response(self) -> None:
        with self.assertRaises(ValueError):
            sc.coverage(fake_fetch({"repos/o/r/commits?sha=main&per_page=1": {"message": "x"}}), "o/r", "main", 1)


class ParseDocumentTest(unittest.TestCase):
    def test_every_repository_workflow_parses(self) -> None:
        for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
            doc = pw.parse_document(path.read_text(encoding="utf-8"))
            self.assertIsInstance(doc, dict, path.name)
            assert isinstance(doc, dict)
            self.assertIsInstance(doc.get("jobs"), dict, path.name)

    def test_tabs_are_rejected(self) -> None:
        with self.assertRaises(pw.ParseError):
            pw.parse_document("on: push\njobs:\n\tx: 1\n")


if __name__ == "__main__":
    unittest.main()
