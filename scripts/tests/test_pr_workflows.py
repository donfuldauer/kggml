#!/usr/bin/env python3
"""Unit tests for scripts/ci/pr_workflows.py (run by scripts/tests/test-wait-pr-checks.sh).

Usage: python3 scripts/tests/test_pr_workflows.py
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import pr_workflows as pw  # noqa: E402  # found through the path set above


class OnBlockTest(unittest.TestCase):
    def test_inline_forms(self) -> None:
        self.assertEqual(pw.on_block("on: pull_request\njobs: {}\n"), "pull_request")
        self.assertEqual(pw.on_block("on: [push, 'pull_request']  # both\n"), ["push", "pull_request"])
        self.assertEqual(pw.on_block('"on": push\n'), "push")

    def test_block_mapping_lists_and_comments(self) -> None:
        text = """name: x
# a comment
on:
  # nested comment
  pull_request:
    types: [opened, synchronize]   # trailing
    paths:
      - "**"
      - '!docs/**'
      - kggml-*/Module.md  # keep
  schedule:
    - cron: "0 7 * * *"
  workflow_dispatch:
    inputs:
      dry_run:
        description: |
          Dry run:
          only build
        type: boolean
jobs:
  a:
    run: echo "on: not this"
"""
        self.assertEqual(
            pw.on_block(text),
            {
                "pull_request": {
                    "types": ["opened", "synchronize"],
                    "paths": ["**", "!docs/**", "kggml-*/Module.md"],
                },
                "schedule": [{"cron": "0 7 * * *"}],
                "workflow_dispatch": {
                    "inputs": {"dry_run": {"description": "Dry run:\nonly build", "type": "boolean"}}
                },
            },
        )

    def test_sequence_at_key_indent(self) -> None:
        self.assertEqual(
            pw.on_block("on:\n  pull_request:\n    branches:\n    - main\n    - 'release/*'\n"),
            {"pull_request": {"branches": ["main", "release/*"]}},
        )

    def test_unreadable(self) -> None:
        for text in (
            "jobs: {}\n",
            "on: { pull_request: null }\n",
            "on:\n  pull_request: &anchor\n",
            "on:\n  pull_request:\n      types: [opened]\n    paths: [a]\n",
        ):
            with self.subTest(text=text), self.assertRaises(pw.ParseError):
                pw.on_block(text)


class TriggerTest(unittest.TestCase):
    def test_trigger_forms(self) -> None:
        self.assertIsNone(pw.pull_request_trigger("on: push\n"))
        self.assertIsNone(pw.pull_request_trigger("on: pull_request_target\n"))
        self.assertEqual(pw.pull_request_trigger("on: [pull_request]\n"), pw.PullRequestTrigger())
        self.assertEqual(pw.pull_request_trigger("on:\n  pull_request: {}\n"), pw.PullRequestTrigger())
        self.assertEqual(
            pw.pull_request_trigger("on:\n  pull_request:\n    branches: main\n    paths-ignore: ['**.md']\n"),
            pw.PullRequestTrigger(branches=("main",), paths_ignore=("**.md",)),
        )
        with self.assertRaises(pw.ParseError):
            pw.pull_request_trigger("on:\n  pull_request:\n    paths:\n      - a: b\n")


class RunsForPushTest(unittest.TestCase):
    def test_types(self) -> None:
        runs = pw.runs_for_push
        self.assertTrue(runs(pw.PullRequestTrigger(types=("opened", "synchronize", "labeled")), "main", ["a"]))
        self.assertFalse(runs(pw.PullRequestTrigger(types=("closed",)), "main", ["a"]))
        self.assertFalse(runs(pw.PullRequestTrigger(types=("opened",)), "main", ["a"]))

    def test_branches(self) -> None:
        runs = pw.runs_for_push
        self.assertTrue(runs(pw.PullRequestTrigger(branches=("release/*",)), "release/1.0.x", ["a"]))
        self.assertFalse(runs(pw.PullRequestTrigger(branches=("release/*",)), "main", ["a"]))
        self.assertFalse(runs(pw.PullRequestTrigger(branches=("*",)), "release/1.0.x", ["a"]))
        self.assertFalse(runs(pw.PullRequestTrigger(branches=("**", "!main")), "main", ["a"]))
        self.assertFalse(runs(pw.PullRequestTrigger(branches_ignore=("main",)), "main", ["a"]))
        self.assertTrue(runs(pw.PullRequestTrigger(branches_ignore=("main",)), "dev", ["a"]))

    def test_paths(self) -> None:
        runs = pw.runs_for_push
        ci = pw.PullRequestTrigger(paths=("**", "!**/*.md", "!docs/**", "docs/api/**"))
        self.assertTrue(runs(ci, "main", ["README.md", "a/b.kt"]))
        self.assertFalse(runs(ci, "main", ["README.md", "docs/x.png"]))
        self.assertTrue(runs(ci, "main", ["docs/api/index.html"]))
        self.assertFalse(runs(ci, "main", []))
        ignore = pw.PullRequestTrigger(paths_ignore=("**.md", "docs/**"))
        self.assertFalse(runs(ignore, "main", ["README.md", "docs/a.png"]))
        self.assertTrue(runs(ignore, "main", ["README.md", "a.kt"]))
        many = [f"f{i}.kt" for i in range(pw.PATH_FILTER_FILE_LIMIT + 1)]
        self.assertIsNone(runs(ci, "main", many))
        self.assertTrue(runs(ci, "main", many[:-1]))
        self.assertTrue(runs(pw.PullRequestTrigger(), "main", many))
        # A renamed file also matches with its old path, and counts once toward the limit (#538).
        self.assertTrue(runs(ci, "main", ["README.md"], ["a.kt"]))
        self.assertTrue(runs(ignore, "main", ["README.md"], ["a.kt"]))
        self.assertTrue(runs(ci, "main", many[:-1], many[:-1]))


class ExpectedWorkflowsTest(unittest.TestCase):
    workflows = {
        ".github/workflows/a.yml": "on: pull_request\n",
        ".github/workflows/b.yml": "on:\n  pull_request:\n    paths: ['src/**']\n",
        ".github/workflows/c.yml": "on: push\n",
        ".github/workflows/d.yml": "on: { pull_request: null }\n",
    }

    def test_expected_and_unpredictable(self) -> None:
        expected, unknown = pw.expected_workflows(self.workflows, "main", ["src/a.kt"])
        self.assertEqual(expected, [".github/workflows/a.yml", ".github/workflows/b.yml"])
        self.assertEqual(list(unknown), [".github/workflows/d.yml"])
        expected, _ = pw.expected_workflows(self.workflows, "main", ["README.md"])
        self.assertEqual(expected, [".github/workflows/a.yml"])

    def test_skip_ci(self) -> None:
        for message in ("fix [skip ci]", "x\n\n[CI SKIP]", "[no ci] y", "[skip actions]", "[actions skip]"):
            with self.subTest(message=message):
                self.assertEqual(pw.expected_workflows(self.workflows, "main", ["src/a.kt"], message), ([], {}))

    def test_reruns_when_ready(self) -> None:
        workflows = dict(self.workflows)
        workflows[".github/workflows/e.yml"] = (
            "on:\n  pull_request:\n    types: [opened, synchronize, ready_for_review]\n"
        )
        self.assertEqual(pw.reruns_when_ready(workflows), [".github/workflows/e.yml"])
        ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertEqual(pw.reruns_when_ready({".github/workflows/ci.yml": ci}), [".github/workflows/ci.yml"])

    def test_repository_workflows(self) -> None:
        """Every workflow of this repository is readable, and the expectations match what GitHub starts."""
        workflows = {
            f".github/workflows/{p.name}": p.read_text(encoding="utf-8")
            for p in sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml"))
        }
        expected, unknown = pw.expected_workflows(workflows, "main", ["README.md"])
        self.assertEqual(unknown, {})
        self.assertIn(".github/workflows/repo-hygiene.yml", expected)
        self.assertNotIn(".github/workflows/ci.yml", expected)
        self.assertNotIn(".github/workflows/tag-release.yml", expected)
        expected, _ = pw.expected_workflows(workflows, "main", ["kggml-core-api/src/commonMain/kotlin/A.kt"])
        self.assertIn(".github/workflows/ci.yml", expected)

    def test_label_only_benchmarks_workflow_is_never_required(self) -> None:
        """benchmarks.yml runs on `labeled` only (ci:bench, #288): a push never starts it, so it is never waited for."""
        text = (REPO_ROOT / ".github" / "workflows" / "benchmarks.yml").read_text(encoding="utf-8")
        trigger = pw.pull_request_trigger(text)
        self.assertIsNotNone(trigger)
        assert trigger is not None
        self.assertEqual(trigger.types, ("labeled",))
        changed = ["benchmarks/models.json", "scripts/ci/benchmark.py", ".github/workflows/benchmarks.yml"]
        expected, unknown = pw.expected_workflows({".github/workflows/benchmarks.yml": text}, "main", changed)
        self.assertEqual((expected, unknown), ([], {}))

    def test_auto_approve_follows_every_pull_request_workflow(self) -> None:
        """auto-approve.yml re-evaluates the checks when any workflow a pull request starts finishes: its workflow_run
        list names every workflow with a pull_request trigger that runs on an open PR (not only on `closed`)."""
        names = set()
        for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml")):
            text = path.read_text(encoding="utf-8")
            trigger = pw.pull_request_trigger(text)
            if trigger is None or set(trigger.types) <= {"closed"}:
                continue
            match = re.search(r"^name:\s*(.+?)\s*$", text, re.MULTILINE)
            self.assertIsNotNone(match, f"{path.name} has no top-level name")
            assert match is not None
            names.add(match.group(1).strip("'\""))
        on = pw.on_block((REPO_ROOT / ".github" / "workflows" / "auto-approve.yml").read_text(encoding="utf-8"))
        assert isinstance(on, dict)
        workflow_run = on["workflow_run"]
        assert isinstance(workflow_run, dict)
        workflows = workflow_run["workflows"]
        assert isinstance(workflows, list)
        self.assertEqual(sorted(names), sorted(str(n) for n in workflows))
        self.assertEqual(workflow_run["types"], ["completed"])
        self.assertNotIn("pull_request", on)


if __name__ == "__main__":
    unittest.main(verbosity=1)
