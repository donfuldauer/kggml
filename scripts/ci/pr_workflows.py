#!/usr/bin/env python3
"""Which workflows GitHub Actions starts for a pull request's head commit (used by scripts/ci/wait-pr-checks.sh).

GitHub creates a PR's workflow runs one by one, a few seconds apart, so a waiter that only looks at the runs that
exist can see one fast run finish green before the others are even listed. This module reads each workflow's
`on.pull_request` trigger and decides, the way GitHub does, whether a push to the PR starts it:

- `types` (default opened, synchronize, reopened) must contain both `opened` and `synchronize`: a workflow that runs
  on only one of them does not run for every head, so it is not waited for (it still counts once it has a run);
- `branches` / `branches-ignore` are matched against the base branch;
- `paths` / `paths-ignore` are matched against the PR's changed files (not predictable past GitHub's 300-file limit,
  so not waited for then);
- `[skip ci]`-style markers in the head commit message skip every workflow.

Only the top-level `on:` block is read, with a small YAML-subset parser (no PyYAML on the runners). A trigger it
cannot read is reported as unknown, never guessed: the waiter then does not wait for that workflow.

Usage (inspection): scripts/ci/pr_workflows.py --base <branch> [--message <head commit message>]
                    --workflows <workflow.yml>... [--changed <file>...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_changes import gha_glob_to_regex  # noqa: E402  # sibling module, found through the path set above

DEFAULT_TYPES = ("opened", "synchronize", "reopened")
# GitHub evaluates path filters on at most this many changed files; past it the outcome cannot be predicted here.
PATH_FILTER_FILE_LIMIT = 300
SKIP_MARKERS = ("[skip ci]", "[ci skip]", "[no ci]", "[skip actions]", "[actions skip]")


class ParseError(ValueError):
    """The workflow's `on:` block uses YAML this module does not read."""


@dataclasses.dataclass(frozen=True)
class PullRequestTrigger:
    """A workflow's `on.pull_request` filters; None means the filter is absent."""

    types: tuple[str, ...] = DEFAULT_TYPES
    branches: tuple[str, ...] | None = None
    branches_ignore: tuple[str, ...] | None = None
    paths: tuple[str, ...] | None = None
    paths_ignore: tuple[str, ...] | None = None


# --------------------------------------------------------------------------------------------------------------
# YAML subset: block mappings, block sequences (of scalars or mappings), flow sequences, quoted/plain scalars and
# block scalars (| / >). Enough for any `on:` block; anything else raises ParseError.
# --------------------------------------------------------------------------------------------------------------

Value = object  # str | None | list[Value] | dict[str, Value]


def _strip_comment(text: str) -> str:
    quote = ""
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip()
    return text.rstrip()


def _split_flow(body: str) -> list[str]:
    items: list[str] = []
    quote = ""
    current = ""
    for ch in body:
        if quote:
            current += ch
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
            current += ch
        elif ch == ",":
            items.append(current.strip())
            current = ""
        elif ch in "[]{}":
            raise ParseError(f"nested flow collection in [{body}]")
        else:
            current += ch
    if quote:
        raise ParseError(f"unterminated quote in [{body}]")
    if current.strip():
        items.append(current.strip())
    return items


def _scalar(text: str) -> Value:
    text = text.strip()
    if text in ("", "~", "null", "Null", "NULL"):
        return None
    if text.startswith("["):
        if not text.endswith("]"):
            raise ParseError(f"unterminated flow sequence: {text}")
        return [_scalar(item) for item in _split_flow(text[1:-1])]
    if text.startswith("{"):
        if text.replace(" ", "") == "{}":
            return {}
        raise ParseError(f"flow mapping: {text}")
    if text.startswith('"'):
        if len(text) < 2 or not text.endswith('"'):
            raise ParseError(f"unterminated string: {text}")
        try:
            return str(json.loads(text))
        except ValueError as e:
            raise ParseError(f"string escape: {text}") from e
    if text.startswith("'"):
        if len(text) < 2 or not text.endswith("'"):
            raise ParseError(f"unterminated string: {text}")
        return text[1:-1].replace("''", "'")
    if text[0] in "&*!|>%@`":
        raise ParseError(f"unsupported YAML: {text}")
    return text


_KEY = re.compile(r"""^("(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^\s"'#\-?:,\[\]{}][^:]*?|-[^\s:][^:]*?)\s*:(?:\s+(.*))?$""")


class _Parser:
    def __init__(self, lines: list[tuple[int, str]]):
        self.lines = lines  # (indent, text) without blank or comment-only lines
        self.i = 0

    def peek(self) -> tuple[int, str] | None:
        return self.lines[self.i] if self.i < len(self.lines) else None

    def block(self, indent: int) -> Value:
        line = self.peek()
        if line is None or line[0] != indent:
            raise ParseError("expected a block")
        if line[1] == "-" or line[1].startswith("- "):
            return self.sequence(indent)
        return self.mapping(indent)

    def sequence(self, indent: int) -> list[Value]:
        items: list[Value] = []
        while (line := self.peek()) is not None and line[0] == indent and (line[1] == "-" or line[1].startswith("- ")):
            rest = line[1][1:].lstrip(" ")
            if not rest:
                self.i += 1
                nxt = self.peek()
                items.append(self.block(nxt[0]) if nxt is not None and nxt[0] > indent else None)
            elif _KEY.match(rest):
                # `- key: value` starts a mapping whose keys sit where `key` does.
                self.lines[self.i] = (indent + len(line[1]) - len(rest), rest)
                items.append(self.mapping(self.lines[self.i][0]))
            else:
                self.i += 1
                items.append(_scalar(rest))
        return items

    def block_scalar(self, indent: int, folded: bool = False) -> str:
        """A `|` (lines kept) or `>` (folded: lines joined with spaces) block scalar, each line stripped."""
        parts: list[str] = []
        while (line := self.peek()) is not None and line[0] > indent:
            parts.append(line[1])
            self.i += 1
        return (" " if folded else "\n").join(parts)

    def mapping(self, indent: int) -> dict[str, Value]:
        result: dict[str, Value] = {}
        while (line := self.peek()) is not None and line[0] == indent:
            m = _KEY.match(line[1])
            if not m or line[1].startswith("- "):
                raise ParseError(f"expected `key: value`: {line[1]}")
            key = _scalar(m.group(1))
            if not isinstance(key, str):
                raise ParseError(f"unsupported key: {m.group(1)}")
            value = (m.group(2) or "").strip()
            self.i += 1
            if value[:1] in ("|", ">"):
                result[key] = self.block_scalar(indent, folded=value[:1] == ">")
            elif value:
                result[key] = _scalar(value)
            else:
                nxt = self.peek()
                if nxt is not None and nxt[0] > indent:
                    result[key] = self.block(nxt[0])
                elif nxt is not None and nxt[0] == indent and (nxt[1] == "-" or nxt[1].startswith("- ")):
                    result[key] = self.sequence(indent)
                else:
                    result[key] = None
        line = self.peek()
        if line is not None and line[0] > indent:
            raise ParseError(f"unexpected indentation: {line[1]}")
        return result


def on_block(text: str) -> Value:
    """The parsed value of the workflow's top-level `on:` key; ParseError when there is none or it cannot be read."""
    lines = text.splitlines()
    for idx, raw in enumerate(lines):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            continue
        m = re.match(r"""^(on|"on"|'on'|true)\s*:(?:\s+(.*))?$""", _strip_comment(raw))
        if not m:
            continue
        inline = (m.group(2) or "").strip()
        if inline:
            return _scalar(inline)
        body: list[tuple[int, str]] = []
        for nxt in lines[idx + 1 :]:
            stripped = _strip_comment(nxt)
            if not stripped.strip():
                continue
            indent = len(stripped) - len(stripped.lstrip(" "))
            if indent == 0:
                break
            body.append((indent, stripped.strip()))
        if not body:
            return None
        parser = _Parser(body)
        value = parser.block(body[0][0])
        if parser.peek() is not None:
            raise ParseError(f"unexpected line in on: {parser.peek()}")
        return value
    raise ParseError("no top-level `on:` key")


def parse_document(text: str) -> Value:
    """The whole workflow file parsed with the same YAML subset as `on:` (scripts/ci/sast_coverage.py reads its jobs).

    Comments are dropped, also inside `run: |` blocks; ParseError when the file uses YAML this module does not read.
    """
    body: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = _strip_comment(raw)
        if not stripped.strip():
            continue
        if "\t" in stripped[: len(stripped) - len(stripped.lstrip())]:
            raise ParseError(f"tab indentation: {stripped.strip()}")
        body.append((len(stripped) - len(stripped.lstrip(" ")), stripped.strip()))
    if not body:
        return None
    parser = _Parser(body)
    value = parser.block(body[0][0])
    if parser.peek() is not None:
        raise ParseError(f"unexpected line: {parser.peek()}")
    return value


def _string_list(value: Value, field: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return tuple(str(v) for v in value)
    raise ParseError(f"pull_request.{field} is not a string or a list of strings")


def pull_request_trigger(text: str) -> PullRequestTrigger | None:
    """The workflow's `on.pull_request` trigger, or None when the workflow does not run on `pull_request`."""
    on = on_block(text)
    if isinstance(on, str):
        events: dict[str, Value] = {on: None}
    elif isinstance(on, list):
        events = {str(e): None for e in on}
    elif isinstance(on, dict):
        events = on
    else:
        raise ParseError("`on:` is empty")
    if "pull_request" not in events:
        return None
    spec = events["pull_request"]
    if spec is None or spec == {}:
        return PullRequestTrigger()
    if not isinstance(spec, dict):
        raise ParseError("pull_request is not a mapping")
    fields = {}
    for key, attr in (
        ("types", "types"),
        ("branches", "branches"),
        ("branches-ignore", "branches_ignore"),
        ("paths", "paths"),
        ("paths-ignore", "paths_ignore"),
    ):
        if key in spec:
            fields[attr] = _string_list(spec[key], key)
    return PullRequestTrigger(**fields)


# --------------------------------------------------------------------------------------------------------------
# Filter evaluation
# --------------------------------------------------------------------------------------------------------------


def _matches_ordered(value: str, patterns: Iterable[str]) -> bool:
    """An ordered filter list with `!` negations: the last pattern that matches decides."""
    matched = False
    for pat in patterns:
        if pat.startswith("!"):
            if gha_glob_to_regex(pat[1:]).match(value):
                matched = False
        elif gha_glob_to_regex(pat).match(value):
            matched = True
    return matched


def runs_for_push(
    trigger: PullRequestTrigger, base: str, changed: list[str], renamed_from: Sequence[str] = ()
) -> bool | None:
    """Whether a push to a PR into `base` changing `changed` starts the workflow; None when it cannot be told.
    `renamed_from` holds the old paths of renamed files: the filters match them too (#538), but a file
    counts once."""
    if "opened" not in trigger.types or "synchronize" not in trigger.types:
        return False
    if trigger.branches is not None and not _matches_ordered(base, trigger.branches):
        return False
    if trigger.branches_ignore is not None and any(gha_glob_to_regex(p).match(base) for p in trigger.branches_ignore):
        return False
    if trigger.paths is None and trigger.paths_ignore is None:
        return True
    if len(changed) > PATH_FILTER_FILE_LIMIT:
        return None
    paths = [*changed, *renamed_from]
    if trigger.paths is not None and not any(_matches_ordered(f, trigger.paths) for f in paths):
        return False
    # paths-ignore: the workflow is skipped only when every changed file is ignored.
    return trigger.paths_ignore is None or not all(
        any(gha_glob_to_regex(p).match(f) for p in trigger.paths_ignore) for f in paths
    )


def skips_ci(message: str) -> bool:
    """Whether the head commit message asks GitHub to start no workflow."""
    lowered = message.lower()
    return any(marker in lowered for marker in SKIP_MARKERS)


def expected_workflows(
    workflows: dict[str, str], base: str, changed: list[str], message: str = "", renamed_from: Sequence[str] = ()
) -> tuple[list[str], dict[str, str]]:
    """(paths of the workflows a push to the PR starts, {path: why it cannot be told} for the undecidable ones)."""
    expected: list[str] = []
    unknown: dict[str, str] = {}
    if skips_ci(message):
        return expected, unknown
    for path, text in sorted(workflows.items()):
        try:
            trigger = pull_request_trigger(text)
        except ParseError as e:
            unknown[path] = f"cannot read its trigger ({e})"
            continue
        if trigger is None:
            continue
        verdict = runs_for_push(trigger, base, changed, renamed_from)
        if verdict is None:
            unknown[path] = (
                f"path filter with {len(changed)} changed files (GitHub's limit is {PATH_FILTER_FILE_LIMIT})"
            )
        elif verdict:
            expected.append(path)
    return expected, unknown


def reruns_when_ready(workflows: dict[str, str]) -> list[str]:
    """Paths of the workflows whose `pull_request` trigger includes `ready_for_review`: marking a draft PR ready starts
    a new run of them on the same head, which supersedes the runs the draft got (#494). A trigger that cannot be read
    is left out."""
    paths: list[str] = []
    for path, text in sorted(workflows.items()):
        try:
            trigger = pull_request_trigger(text)
        except ParseError:
            continue
        if trigger is not None and "ready_for_review" in trigger.types:
            paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="the PR's base branch")
    parser.add_argument("--message", default="", help="the head commit message")
    parser.add_argument("--changed", nargs="*", default=[], help="the PR's changed files")
    parser.add_argument("--workflows", nargs="+", required=True, help="workflow files")
    args = parser.parse_args(argv)
    workflows = {f".github/workflows/{Path(f).name}": Path(f).read_text(encoding="utf-8") for f in args.workflows}
    changed = list(args.changed)
    expected, unknown = expected_workflows(workflows, args.base, changed, args.message)
    print(json.dumps({"expected": expected, "unknown": unknown}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
