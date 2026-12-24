#!/usr/bin/env python3
"""Unit tests for the model answer handling and the CodeRabbit approval and merge flow of scripts/ci/drift_audit.py
(run by scripts/tests/test-wait-pr-checks.sh). Every GitHub and Messages API call is faked: no network.

Usage: python3 scripts/tests/test_drift_audit.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any
from unittest import TestCase, main, mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import drift_audit as da  # noqa: E402  # found through the path set above

HEAD = "a" * 40
OLD = "b" * 40
BOT = "coderabbitai[bot]"


def review(login: str, state: str, sha: str = HEAD) -> dict[str, Any]:
    return {"user": {"login": login}, "state": state, "commit_id": sha, "body": ""}


def thread(login: str, resolved: bool) -> dict[str, Any]:
    return {"id": "T", "isResolved": resolved, "path": "x", "comments": {"nodes": [{"author": {"login": login}}]}}


def completed(rc: int = 0, out: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], rc, stdout=out)


def recorder(calls: list[list[str]]) -> Any:
    """A fake `run` that records every command and succeeds."""

    def fake_run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return completed()

    return fake_run


def message(text: str, stop_reason: str = "end_turn") -> Any:
    return types.SimpleNamespace(
        stop_reason=stop_reason, usage="u", content=[types.SimpleNamespace(type="text", text=text)]
    )


class FakeBadRequest(Exception):
    """Stands in for anthropic.BadRequestError (HTTP 400)."""


class AskModelTest(TestCase):
    """ask_model retries an answer cut off by max_tokens once with a higher limit, and never parses truncated JSON."""

    def ask(self, answers: list[Any]) -> tuple[Any, list[int]]:
        limits: list[int] = []
        pending = list(answers)

        class Stream:
            def __init__(self, **kwargs: Any) -> None:
                limits.append(kwargs["max_tokens"])

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def get_final_message(self) -> Any:
                answer = pending.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer

        client = types.SimpleNamespace(messages=types.SimpleNamespace(stream=Stream))
        fake = types.SimpleNamespace(Anthropic=lambda **_: client, BadRequestError=FakeBadRequest)
        with (
            mock.patch.dict(sys.modules, {"anthropic": fake}),
            mock.patch.dict(da.os.environ, {"ANTHROPIC_MODEL": "m"}),
            mock.patch.object(da, "mint_token", side_effect=lambda: f"t{len(limits)}") as self.mint,
            mock.patch.object(da, "log"),
        ):
            try:
                return da.ask_model("context", "task"), limits
            except da.Blocked as exc:
                return exc, limits

    def test_complete_answer_is_parsed_from_the_first_attempt(self) -> None:
        answer, limits = self.ask([message('{"actionable": false}')])
        self.assertEqual(answer, {"actionable": False})
        self.assertEqual(limits, [da.MAX_TOKENS_ATTEMPTS[0]])

    def test_fenced_answer_is_unwrapped(self) -> None:
        answer, _ = self.ask([message('```json\n{"a": 1}\n```')])
        self.assertEqual(answer, {"a": 1})

    def test_truncated_answer_is_retried_with_the_higher_limit(self) -> None:
        answer, limits = self.ask([message('{"a": "cut', "max_tokens"), message('{"a": "whole"}')])
        self.assertEqual(answer, {"a": "whole"})
        self.assertEqual(limits, list(da.MAX_TOKENS_ATTEMPTS))
        self.assertLess(limits[0], limits[1])
        self.assertEqual(self.mint.call_count, 2)  # the retry mints its own token

    def test_truncated_twice_blocks_with_the_reason(self) -> None:
        result, limits = self.ask([message('{"a": "cut', "max_tokens"), message('{"a": "cut', "max_tokens")])
        self.assertIsInstance(result, da.Blocked)
        self.assertIn("truncated", str(result))
        self.assertEqual(limits, list(da.MAX_TOKENS_ATTEMPTS))

    def test_rejected_retry_blocks_with_the_reason(self) -> None:
        # A model whose output limit is below the retry's max_tokens answers the retry with HTTP 400.
        rejected = FakeBadRequest("max_tokens: 128000 > 64000")
        result, limits = self.ask([message('{"a": "cut', "max_tokens"), rejected])
        self.assertIsInstance(result, da.Blocked)
        self.assertIn(f"max_tokens={da.MAX_TOKENS_ATTEMPTS[-1]}", str(result))
        self.assertEqual(limits, list(da.MAX_TOKENS_ATTEMPTS))

    def test_invalid_json_blocks_instead_of_crashing(self) -> None:
        result, _ = self.ask([message('{"a": "unterminated')])
        self.assertIsInstance(result, da.Blocked)
        self.assertIn("not valid JSON", str(result))

    def test_non_object_answer_blocks(self) -> None:
        result, _ = self.ask([message("[1, 2]")])
        self.assertIsInstance(result, da.Blocked)

    def test_refusal_blocks(self) -> None:
        result, limits = self.ask([message("", "refusal")])
        self.assertIsInstance(result, da.Blocked)
        self.assertIn("refusal", str(result))
        self.assertEqual(len(limits), 1)


class ApplyEditsTest(TestCase):
    """apply_edits writes model answers only into the tracked tree, never into git's own metadata or CI."""

    def apply(self, *paths: str) -> tuple[list[str], list[str]]:
        """Returns the applied paths and every file the repository root holds afterwards."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / ".git").mkdir()
            (root / "git-link").symlink_to(".git", target_is_directory=True)
            with (
                mock.patch.object(da, "REPO_ROOT", root),
                mock.patch.object(da, "submodule_paths", return_value={"third_party/ggml"}),
                mock.patch.object(da, "log"),
            ):
                applied = da.apply_edits({"file_edits": [{"path": p, "content": "x"} for p in paths]})
            return applied, sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

    def test_writes_tracked_paths(self) -> None:
        paths = ["docs/a.md", "scripts/x.gitconfig.txt"]
        self.assertEqual(self.apply(*paths), (paths, paths))

    def test_refuses_git_metadata(self) -> None:
        paths = [".git/config", "./.git/hooks/pre-commit", ".GIT/config", "kggml-x/.git", "git-link/config"]
        self.assertEqual(self.apply(*paths), ([], []))

    def test_refuses_workflows_submodules_and_paths_outside(self) -> None:
        paths = [".github/workflows/ci.yml", "third_party/ggml/a.c", "../a", "/tmp/kggml-drift-audit-test"]
        self.assertEqual(self.apply(*paths), ([], []))


class CodeRabbitApprovedTest(TestCase):
    def check(self, found: list[dict[str, Any]]) -> bool:
        with mock.patch.object(da, "reviews", return_value=found):
            return da.coderabbit_approved(1, HEAD)

    def test_only_an_approval_of_exactly_the_head_counts(self) -> None:
        self.assertTrue(self.check([review(BOT, "COMMENTED"), review(BOT, "APPROVED")]))
        self.assertFalse(self.check([review(BOT, "APPROVED", OLD)]))
        self.assertFalse(self.check([review(BOT, "COMMENTED"), review(BOT, "CHANGES_REQUESTED")]))
        self.assertFalse(self.check([review("someone", "APPROVED")]))
        self.assertFalse(self.check([]))

    def test_fails_closed_when_reviews_cannot_be_read(self) -> None:
        for error in (RuntimeError("gh api failed"), ValueError("bad json"), KeyError("user"), TypeError("none")):
            with mock.patch.object(da, "reviews", side_effect=error):
                self.assertFalse(da.coderabbit_approved(1, HEAD), error)


class OtherApprovalTest(TestCase):
    def check(self, found: list[dict[str, Any]]) -> bool:
        with mock.patch.object(da, "reviews", return_value=found):
            return da.other_approval(1, HEAD)

    def test_latest_non_coderabbit_approval_of_the_head(self) -> None:
        self.assertTrue(self.check([review("maintainer", "APPROVED")]))
        self.assertFalse(self.check([review("maintainer", "APPROVED", OLD)]))
        self.assertFalse(self.check([review("maintainer", "APPROVED"), review("maintainer", "CHANGES_REQUESTED")]))
        self.assertFalse(self.check([review(BOT, "APPROVED")]))
        self.assertFalse(self.check([review("maintainer", "COMMENTED")]))


class UnresolvedThreadsTest(TestCase):
    def test_counts_only_unresolved_coderabbit_threads(self) -> None:
        threads = [thread(BOT, False), thread(BOT, True), thread("maintainer", False), thread(BOT, False)]
        with mock.patch.object(da, "review_threads", return_value=threads):
            self.assertEqual(da.unresolved_coderabbit_threads(1), 2)


class RequestApprovalTest(TestCase):
    def poll(self, approved_at: int | None) -> tuple[bool, list[list[str]], int, int]:
        """Runs request_coderabbit_approval with CodeRabbit approving at check `approved_at` (None: never)."""
        calls: list[list[str]] = []
        checks = {"n": 0}
        sleeps: list[float] = []

        def approved(pr: int, sha: str) -> bool:
            checks["n"] += 1
            return approved_at is not None and checks["n"] - 1 >= approved_at

        with (
            mock.patch.object(da, "run", side_effect=recorder(calls)),
            mock.patch.object(da, "coderabbit_approved", side_effect=approved),
        ):
            result = da.request_coderabbit_approval(7, HEAD, sleep=sleeps.append)
        return result, calls, checks["n"], len(sleeps)

    def test_posts_one_approve_comment(self) -> None:
        _, calls, _, _ = self.poll(0)
        self.assertEqual(
            calls, [["gh", "api", f"repos/{da.REPO}/issues/7/comments", "-f", "body=@coderabbitai approve"]]
        )

    def test_immediate_approval_does_not_sleep(self) -> None:
        self.assertEqual(self.poll(0), (True, mock.ANY, 1, 0))

    def test_checks_again_at_the_deadline(self) -> None:
        # Minute 15 is the 16th check: an approval that arrives just before the deadline is still seen.
        self.assertEqual(self.poll(da.APPROVAL_POLL_MINUTES)[::2], (True, da.APPROVAL_POLL_MINUTES + 1))

    def test_no_approval_after_the_deadline(self) -> None:
        result, _, checks, sleeps = self.poll(None)
        self.assertFalse(result)
        self.assertEqual((checks, sleeps), (da.APPROVAL_POLL_MINUTES + 1, da.APPROVAL_POLL_MINUTES))


class MergeTest(TestCase):
    def test_merges_exactly_the_sha_and_never_with_admin(self) -> None:
        calls: list[list[str]] = []
        with mock.patch.object(da, "run", side_effect=recorder(calls)):
            da.merge(7, HEAD, None)
        self.assertEqual(calls, [["gh", "pr", "merge", "7", "--merge", "--match-head-commit", HEAD, "--repo", da.REPO]])

    def test_note_goes_into_the_pr_body_before_the_merge(self) -> None:
        calls: list[list[str]] = []
        with (
            mock.patch.object(da, "gh_api", return_value={"body": f"x\n\n{da.NOTES_ANCHOR}\n"}),
            mock.patch.object(da, "run", side_effect=recorder(calls)),
        ):
            da.merge(7, HEAD, "NOTE")
        self.assertEqual(calls[0][-1], f"body=x\n\nNOTE\n\n{da.NOTES_ANCHOR}\n")
        self.assertIn("--match-head-commit", calls[1])

    def test_note_without_anchor_is_appended(self) -> None:
        self.assertEqual(da.with_note("x\n", "NOTE"), "x\n\nNOTE\n")

    def test_refused_merge_blocks(self) -> None:
        with (
            mock.patch.object(da, "run", return_value=completed(1, "Head branch was modified")),
            self.assertRaisesRegex(da.Blocked, "refused"),
        ):
            da.merge(7, HEAD, None)


class DrivePrTest(TestCase):
    """The end of drive_pr with green CI and a rate-limited CodeRabbit that never reviews the head."""

    def drive(
        self, *, open_threads: int = 0, other: bool = False, approval: bool = True
    ) -> tuple[mock.MagicMock, mock.MagicMock]:
        with (
            mock.patch.object(da, "wait_checks", return_value=0),
            mock.patch.object(da, "human_blockers", return_value=[]),
            mock.patch.object(da, "head_sha", return_value=HEAD),
            mock.patch.object(da, "gh_api", return_value={"commit": {"committer": {"date": "2026-01-01T00:00:00Z"}}}),
            mock.patch.object(da, "reviews", return_value=[]),
            mock.patch.object(da, "coderabbit_rate_limited", return_value=True),
            mock.patch.object(da, "address_coderabbit_threads", return_value=False),
            mock.patch.object(da, "unresolved_coderabbit_threads", return_value=open_threads),
            mock.patch.object(da, "other_approval", return_value=other),
            mock.patch.object(da, "request_coderabbit_approval", return_value=approval) as request,
            mock.patch.object(da, "merge") as merge,
        ):
            try:
                da.drive_pr(7, "chore/drift-audit-x", "context")
            finally:
                self.request, self.merge = request, merge
        return request, merge

    def test_rate_limited_coderabbit_is_asked_to_approve_then_merged(self) -> None:
        request, merge = self.drive()
        request.assert_called_once_with(7, HEAD)
        merge.assert_called_once_with(
            7,
            HEAD,
            "CodeRabbit review unavailable (rate limit): approved with @coderabbitai approve once every thread was "
            "resolved",
        )

    def test_no_approval_blocks_without_merging(self) -> None:
        with self.assertRaisesRegex(da.Blocked, "no approval"):
            self.drive(approval=False)
        self.merge.assert_not_called()

    def test_unresolved_coderabbit_threads_block_before_asking(self) -> None:
        with self.assertRaisesRegex(da.Blocked, "unresolved"):
            self.drive(open_threads=2)
        self.request.assert_not_called()
        self.merge.assert_not_called()

    def test_another_approval_merges_without_asking(self) -> None:
        request, merge = self.drive(other=True)
        request.assert_not_called()
        merge.assert_called_once_with(7, HEAD, None)


if __name__ == "__main__":
    main(verbosity=1)
