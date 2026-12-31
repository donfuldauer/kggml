#!/usr/bin/env python3
"""Changelog fragments, CHANGELOG.md and the GitHub release notes rendered from them (docs/RELEASING.md).

Every pull request with a change users of the SDK can notice adds a fragment, changelog.d/<name>.md, holding one or
more `### <Section>` headings (SECTIONS below, plus `### Summary`) with Markdown bullets under them. Fragments never
conflict with each other, unlike entries appended to one file. The release pull request (prepare-release.yml) folds
them into a new `## X.Y.Z — YYYY-MM-DD` section of CHANGELOG.md (command `release`), together with the current
docs/KNOWN_LIMITATIONS.md, and deletes them; release.yml then renders the GitHub release notes from that section and
scripts/ci/release-notes-template.md (command `render`).

Every command works on the repository it runs in (KGGML_DOCS_AUDIT_ROOT overrides it, as for verify_docs.py).

  check [--base REF] [--head REF] [--skip]
      Validates CHANGELOG.md, every fragment and docs/KNOWN_LIMITATIONS.md. With --base it also checks the change
      from the merge base of REF to --head (default: the working tree, untracked files included): a change to a
      published module (PUBLISHED below) must add or edit a fragment, and a line removed from an API dump
      (kggml-*/api/, kggml-*/native/abi/*.symbols) needs an `### Upgrading` entry in one. --skip, a commit trailer
      `Changelog: none` in the change's commits, or KGGML_CHANGELOG_SKIP=1 waives both (the pull request label
      no-changelog sets --skip in CI); the files are validated all the same.
  release VERSION [--date YYYY-MM-DD] [--allow-empty]
      Adds the `## VERSION — DATE` section to CHANGELOG.md from the fragments (each section's entries in fragment file
      name order) and the known limitations, and deletes the fragments. Fails when there is no fragment entry, unless
      --allow-empty. Prints each changed or deleted file.
  render VERSION [--unreleased] [--out FILE] [--require-previous] [--max-chars N]
      Prints (or writes) the GitHub release notes of VERSION from its CHANGELOG.md section, or, with --unreleased,
      from the pending fragments (a preview of the next release). The previous release is the next lower version in
      CHANGELOG.md; its tag's NOTICE gives the "bumped" marks of the pinned upstream libraries. Without that tag the
      marks are left out with a warning, or, with --require-previous, the command fails.
      --max-chars cuts notes longer than N characters after a whole line and says so at their end (the preview in the
      release pull request: GitHub rejects a description over 65,536 characters).
  import VERSION --from FILE
      Copies the VERSION section of another CHANGELOG.md (a release made from a maintenance branch) into this one,
      in version order, unless it has one already. Prints CHANGELOG.md when it changed.
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_docs  # noqa: E402  (shares the repository root, BOM reader, README rules and heading slugs)

REPO = "donfuldauer/kggml"
CHANGELOG = "CHANGELOG.md"
FRAGMENT_DIR = "changelog.d"
FRAGMENT_README = f"{FRAGMENT_DIR}/README.md"
KNOWN_LIMITATIONS = "docs/KNOWN_LIMITATIONS.md"
TEMPLATE = "scripts/ci/release-notes-template.md"

# The sections of a release, in the order CHANGELOG.md and the release notes list them. "Known limitations" comes from
# docs/KNOWN_LIMITATIONS.md at release time, never from a fragment.
# "Security" lists each fixed vulnerability with its advisory / CVE id (OpenSSF `release_notes_vulns`); the release
# notes give it its own section instead of a highlight.
SECTIONS = ["New APIs", "Fixes", "Security", "Performance", "Platforms & distribution", "Upgrading", "Internal"]
KNOWN = "Known limitations"
SUMMARY = "Summary"
HIGHLIGHTS = ["New APIs", "Fixes", "Performance", "Platforms & distribution"]

VERSION_HEADING = re.compile(r"^## (\d+)\.(\d+)\.(\d+) — (\d{4}-\d{2}-\d{2})$")
RELEASE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
# Changes users of the SDK can notice: published modules' main sources, native code (not its tests, build scripts or
# submodule pins, whose bumps the release notes list by themselves), API dumps and build files.
PUBLISHED = re.compile(
    r"^kggml-(?!test-support/)[a-z0-9-]+/(?:src/[A-Za-z0-9]+Main/|api/|native/(?!tests/|third_party/|scripts/)|"
    r"build\.gradle\.kts$)"
)
API_DUMP = re.compile(r"^kggml-[a-z0-9-]+/(?:api/.+|native/abi/.+\.symbols)$")
SKIP_TRAILER = re.compile(r"^Changelog:\s*none\s*$", re.IGNORECASE | re.MULTILINE)


class NotesError(Exception):
    pass


def root() -> Path:
    return verify_docs.ROOT


def git(*args: str, check: bool = True) -> str:
    proc = subprocess.run(["git", "-C", str(root()), *args], capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise NotesError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout if proc.returncode == 0 else ""


def parse_version(text: str) -> tuple[int, int, int]:
    m = RELEASE.match(text)
    if not m:
        raise NotesError(f"'{text}' is not a release version (MAJOR.MINOR.PATCH)")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


# --------------------------------------------------------------------------------------------------------------
# Sections: `### Name` headings with Markdown under them


@dataclass
class Sections:
    """The `### ` sections of a fragment or a CHANGELOG.md version: name -> Markdown body (stripped)."""

    preamble: str = ""
    bodies: dict[str, str] = field(default_factory=dict)


def split_sections(text: str, where: str, allowed: list[str], preamble_ok: bool) -> Sections:
    out = Sections()
    current: str | None = None
    lines: dict[str | None, list[str]] = {None: []}
    in_fence = False
    for number, line in enumerate(text.split("\n"), start=1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        if not in_fence and line.startswith("#"):
            m = re.match(r"^### (.+?)\s*$", line)
            if not m:
                raise NotesError(f"{where}:{number}: only `### <Section>` headings belong here, not '{line.strip()}'")
            name = m.group(1)
            if name not in allowed:
                raise NotesError(f"{where}:{number}: unknown section '{name}' (one of: {', '.join(allowed)})")
            if name in lines:
                raise NotesError(f"{where}:{number}: section '{name}' appears twice")
            current = name
            lines[current] = []
            continue
        lines[current].append(line)
    if in_fence:
        raise NotesError(f"{where}: unclosed code fence")
    out.preamble = "\n".join(lines.pop(None)).strip()
    if out.preamble and not preamble_ok:
        raise NotesError(f"{where}: text before the first `### <Section>` heading: '{out.preamble.splitlines()[0]}'")
    out.bodies = {name: "\n".join(body).strip() for name, body in lines.items() if name is not None}
    return out


# --------------------------------------------------------------------------------------------------------------
# Fragments


def fragment_files() -> list[str]:
    folder = root() / FRAGMENT_DIR
    if not folder.is_dir():
        return []
    return sorted(f"{FRAGMENT_DIR}/{p.name}" for p in folder.iterdir() if p.is_file() and p.name != "README.md")


def parse_fragment(rel: str, text: str) -> Sections:
    if not rel.endswith(".md"):
        raise NotesError(f"{rel}: a changelog fragment is a Markdown file (changelog.d/<name>.md)")
    sections = split_sections(text, rel, [SUMMARY, *SECTIONS], preamble_ok=False)
    if not any(sections.bodies.values()):
        raise NotesError(f"{rel}: no entry (add Markdown bullets under a `### <Section>` heading)")
    for name, body in sections.bodies.items():
        if not body:
            raise NotesError(f"{rel}: section '{name}' is empty")
    return sections


def load_fragments() -> dict[str, Sections]:
    return {rel: parse_fragment(rel, (root() / rel).read_text(encoding="utf-8")) for rel in fragment_files()}


def merge_fragments(fragments: dict[str, Sections]) -> tuple[str, dict[str, str]]:
    """The fragments' summary paragraphs and each section's entries, in file name order."""
    summary = [f.bodies[SUMMARY] for f in fragments.values() if f.bodies.get(SUMMARY)]
    merged = {}
    for name in SECTIONS:
        bodies = [f.bodies[name] for f in fragments.values() if f.bodies.get(name)]
        if bodies:
            merged[name] = "\n".join(bodies)
    return "\n\n".join(summary), merged


# --------------------------------------------------------------------------------------------------------------
# Known limitations


def known_limitations(text: str | None = None) -> str:
    """The bullet list of docs/KNOWN_LIMITATIONS.md: everything from its first `- ` line on."""
    if text is None:
        path = root() / KNOWN_LIMITATIONS
        if not path.is_file():
            raise NotesError(f"{KNOWN_LIMITATIONS} is missing")
        text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith("- ")), None)
    if start is None:
        return ""
    body = "\n".join(lines[start:]).strip()
    for number, line in enumerate(lines[start:], start=start + 1):
        if line.startswith("#"):
            raise NotesError(f"{KNOWN_LIMITATIONS}:{number}: no heading may follow the list of limitations")
    return body


# --------------------------------------------------------------------------------------------------------------
# CHANGELOG.md


@dataclass
class Release:
    version: str
    date: str
    start: int  # line index of the `## ` heading
    end: int  # line index after the section
    summary: str
    bodies: dict[str, str]


@dataclass
class Changelog:
    lines: list[str]
    releases: list[Release]
    first_section: int  # line index of the first `## ` heading (where a new release goes)


def parse_changelog(text: str, where: str = CHANGELOG) -> Changelog:
    lines = text.split("\n")
    if not lines or lines[0] != "# Changelog":
        raise NotesError(f"{where}:1: must start with '# Changelog'")
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    releases = []
    for n, start in enumerate(starts):
        m = VERSION_HEADING.match(lines[start])
        if not m:
            raise NotesError(
                f"{where}:{start + 1}: '{lines[start]}' is not a release heading '## X.Y.Z — YYYY-MM-DD' "
                f"(pending changes go in {FRAGMENT_DIR}/, not CHANGELOG.md)"
            )
        try:
            datetime.date.fromisoformat(m.group(4))
        except ValueError as e:
            raise NotesError(f"{where}:{start + 1}: bad date {m.group(4)}") from e
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        body = "\n".join(lines[start + 1 : end])
        sections = split_sections(body, f"{where} ({lines[start][3:]})", [*SECTIONS, KNOWN], preamble_ok=True)
        version = ".".join(m.group(i) for i in (1, 2, 3))
        releases.append(Release(version, m.group(4), start, end, sections.preamble, sections.bodies))
    for older, newer in zip(releases[1:], releases[:-1], strict=True):
        if parse_version(older.version) >= parse_version(newer.version):
            raise NotesError(
                f"{where}:{older.start + 1}: {older.version} must come after (below) {newer.version}: newest first"
            )
    return Changelog(lines, releases, starts[0] if starts else len(lines))


def read_changelog() -> Changelog:
    path = root() / CHANGELOG
    if not path.is_file():
        raise NotesError(f"{CHANGELOG} is missing")
    return parse_changelog(path.read_text(encoding="utf-8"))


def format_release(version: str, date: str, summary: str, bodies: dict[str, str], known: str) -> list[str]:
    out = [f"## {version} — {date}", ""]
    if summary:
        out += [summary, ""]
    for name in SECTIONS:
        if bodies.get(name):
            out += [f"### {name}", "", bodies[name], ""]
    if known:
        out += [f"### {KNOWN}", "", known, ""]
    return out


def insert_release(log: Changelog, version: str, section: list[str]) -> list[str]:
    """CHANGELOG.md's lines with `section` added in version order."""
    at = next(
        (r.start for r in log.releases if parse_version(r.version) < parse_version(version)),
        log.releases[-1].end if log.releases else log.first_section,
    )
    lines = log.lines[:at]
    if lines and lines[-1].strip():
        lines.append("")
    rest = log.lines[at:]
    return [*lines, *section, *rest] if rest else [*lines, *section[:-1], ""]


def release(version: str, date: str, allow_empty: bool) -> list[str]:
    parse_version(version)
    log = read_changelog()
    if any(r.version == version for r in log.releases):
        raise NotesError(f"{CHANGELOG} already has a {version} section")
    fragments = load_fragments()
    summary, bodies = merge_fragments(fragments)
    if not bodies and not allow_empty:
        raise NotesError(
            f"no changelog entry in {FRAGMENT_DIR}/ for {version}: add fragments first (or pass --allow-empty)"
        )
    section = format_release(version, date, summary, bodies, known_limitations())
    text = "\n".join(insert_release(log, version, section))
    parse_changelog(text)  # never write a CHANGELOG.md the check would reject
    (root() / CHANGELOG).write_text(text, encoding="utf-8")
    for rel in fragments:
        (root() / rel).unlink()
    return [CHANGELOG, *fragments]


def import_release(version: str, source: str) -> list[str]:
    parse_version(version)
    log = read_changelog()
    if any(r.version == version for r in log.releases):
        return []
    other = parse_changelog(Path(source).read_text(encoding="utf-8"), source)
    found = next((r for r in other.releases if r.version == version), None)
    if found is None:
        raise NotesError(f"{source} has no {version} section")
    section = other.lines[found.start : found.end]
    while section and not section[-1].strip():
        section.pop()
    text = "\n".join(insert_release(log, version, [*section, ""]))
    parse_changelog(text)
    (root() / CHANGELOG).write_text(text, encoding="utf-8")
    return [CHANGELOG]


# --------------------------------------------------------------------------------------------------------------
# Rendering the GitHub release notes


@dataclass
class Pin:
    name: str
    sha: str
    label: str


def notice_pins(text: str) -> list[Pin]:
    """The redistributed upstream components of NOTICE's first table that are pinned to a commit."""
    pins: list[Pin] = []
    for line in text.split("\n"):
        if line.startswith("#") and pins:
            break  # the first table ends at the next heading (build- and test-only tooling follows)
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if len(cells) < 4:
            continue
        m = re.match(r"^`([0-9a-f]{40})`(.*)$", cells[3])
        if not m:
            continue
        name = re.match(r"^`([^`]+)`", cells[0])
        rest = m.group(2)
        label = (
            re.search(r"\b(?:release )?tag `([^`]+)`", rest)
            or re.search(r"`git describe` = `([^`]+)`", rest)
            or re.search(r"^\s*\(`([^`]+)`", rest)
        )
        pins.append(Pin(name.group(1) if name else cells[0], m.group(1), label.group(1) if label else ""))
    return pins


def render_pins(current: list[Pin], previous: list[Pin] | None) -> str:
    before = {p.name: p for p in previous or []}
    out = []
    for pin in current:
        text = f"- `{pin.name}`: " + (f"`{pin.label}` (`{pin.sha[:7]}`)" if pin.label else f"`{pin.sha[:7]}`")
        if previous is not None:
            old = before.get(pin.name)
            if old is None:
                text += " — **new**"
            elif old.sha != pin.sha:
                text += f" — **bumped** from `{old.label or old.sha[:7]}`"
        out.append(text)
    return "\n".join(out)


def minimum_kotlin() -> str:
    lines = verify_docs.read("README.md").split("\n")
    parts = []
    for label in verify_docs.MINIMUM_ROWS:
        row = verify_docs.minimum_row(label)
        found = next((m.group(1) for line in lines if (m := row.match(line))), None)
        if found is None:
            raise NotesError(f"README.md: the 'Minimum Kotlin version' table has no '{label}' row")
        parts.append(f"**{found}** for {label}")
    built = next((m.group(1) for line in lines if (m := verify_docs.BUILT_WITH.search(line))), None)
    if built is None:
        raise NotesError("README.md: no 'Kggml is built with Kotlin X' line")
    return f"{'; '.join(parts)} (Kggml is built with Kotlin {built})"


BLOCK_START = re.compile(r"^(?:[-*+] |\d+\. |\||#|>|```|~~~)")


def unwrap(markdown: str) -> str:
    """Joins hard-wrapped lines: GitHub shows each line break of a release body, unlike CHANGELOG.md's renderer.

    A line continues the previous one unless either is blank, it starts a block (list item, table row, heading, quote,
    fence) or it is inside a code fence; indented continuation lines of a list item are joined to it.
    """
    out: list[str] = []
    in_fence = False
    for line in markdown.split("\n"):
        stripped = line.strip()
        fence = stripped.startswith(("```", "~~~"))
        if in_fence or fence:
            out.append(line)
            in_fence = in_fence != fence
            continue
        previous = out[-1] if out else ""
        if (
            stripped
            and previous.strip()
            and not BLOCK_START.match(stripped)
            and not previous.lstrip().startswith(("|", "#", "```", "~~~"))
        ):
            out[-1] = f"{previous.rstrip()} {stripped}"
        else:
            out.append(line)
    return "\n".join(out)


CONDITIONAL = re.compile(r"<!-- if:(\w+) -->(.*?)<!-- end:\1 -->", re.DOTALL)
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def fill_template(template: str, values: dict[str, str], flags: dict[str, bool]) -> str:
    # The template's own comments go first; the if/end markers are comments too, kept for the next step.
    text = re.sub(r"<!--(?!\s*(?:if|end):).*?-->\n?", "", template, flags=re.DOTALL)
    while True:

        def keep(m: re.Match[str]) -> str:
            if m.group(1) not in flags:
                raise NotesError(f"{TEMPLATE}: unknown condition '{m.group(1)}'")
            return m.group(2) if flags[m.group(1)] else ""

        updated = CONDITIONAL.sub(keep, text)
        if updated == text:
            break
        text = updated
    if "<!-- if:" in text or "<!-- end:" in text:
        raise NotesError(f"{TEMPLATE}: unbalanced <!-- if:... --> / <!-- end:... --> markers")

    def value(m: re.Match[str]) -> str:
        if m.group(1) not in values:
            raise NotesError(f"{TEMPLATE}: unknown placeholder {{{{{m.group(1)}}}}}")
        return values[m.group(1)]

    text = PLACEHOLDER.sub(value, text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def previous_release(log: Changelog, version: str) -> str | None:
    older = [r.version for r in log.releases if parse_version(r.version) < parse_version(version)]
    return max(older, key=parse_version) if older else None


def render(version: str, unreleased: bool, require_previous: bool) -> str:
    major = parse_version(version)[0]
    log = read_changelog()
    if unreleased:
        summary, bodies = merge_fragments(load_fragments())
        known = known_limitations()
    else:
        found = next((r for r in log.releases if r.version == version), None)
        if found is None:
            raise NotesError(f"{CHANGELOG} has no {version} section (prepare-release.yml adds it: command `release`)")
        summary, bodies, known = found.summary, found.bodies, found.bodies.get(KNOWN, "")
    previous = previous_release(log, version)

    previous_pins: list[Pin] | None = None
    if previous:
        notice = git("show", f"v{previous}:NOTICE", check=False)
        if notice:
            previous_pins = notice_pins(notice)
        elif require_previous:
            raise NotesError(f"cannot read NOTICE at tag v{previous} (fetch the tag first)")
        else:
            print(f"release notes: warning: no tag v{previous}: upstream bumps are not marked", file=sys.stderr)
    pins = notice_pins(verify_docs.read("NOTICE"))
    if not pins:
        raise NotesError("NOTICE: no pinned upstream component found in its first table")

    template = verify_docs.read(TEMPLATE)
    artifacts = verify_docs.bom_artifacts() or set()
    missing = sorted(a for a in artifacts if f"com.donfuldauer:{a}" not in template)
    if missing:
        raise NotesError(f"{TEMPLATE}: does not list the published artifact(s) {', '.join(missing)}")

    summary = unwrap(summary)
    bodies = {name: unwrap(body) for name, body in bodies.items()}
    known = unwrap(known)
    highlights = "\n\n".join(f"### {name}\n\n{bodies[name]}" for name in HIGHLIGHTS if bodies.get(name))
    upgrading_title = f"Upgrading from {previous}" if previous else "Upgrading"
    values = {
        "version": version,
        "previous": previous or "",
        "summary": summary,
        "minimum_kotlin": minimum_kotlin(),
        "highlights": highlights,
        "upgrading_title": upgrading_title,
        "upgrading": bodies.get("Upgrading", ""),
        "security": bodies.get("Security", ""),
        "internal": bodies.get("Internal", ""),
        "known_limitations": known,
        "pins": render_pins(pins, previous_pins),
        "repo": REPO,
    }
    flags = {
        "pre1": major == 0,
        "summary": bool(summary),
        "highlights": bool(highlights),
        "upgrading": bool(values["upgrading"]),
        "security": bool(values["security"]),
        "internal": bool(values["internal"]),
        "known_limitations": bool(known),
        "previous": previous is not None,
    }
    return fill_template(template, values, flags)


def open_fence(lines: list[str]) -> str:
    """The line that closes the code block `lines` end in (the opener's indentation and characters), or ""."""
    fence = ""
    for line in lines:
        m = verify_docs.FENCE.match(line)
        if not m:
            continue
        if not fence:
            fence = m[1] + m[2]
        elif m[2].startswith(fence.strip()) and not m[3].strip():
            fence = ""
    return fence


def shorten(notes: str, version: str, limit: int) -> str:
    """The notes, cut after a whole line when they are longer than `limit`, with a last line that says so."""
    if len(notes) <= limit:
        return notes
    end = (
        "\n\n**Preview cut here: the full notes are too long for this page.** "
        f"Read the {version} section of `CHANGELOG.md`.\n"
    )
    lines = notes[: max(limit, 0) + 1].split("\n")[:-1]
    while lines:
        fence = open_fence(lines)
        short = "\n".join(lines).rstrip() + (f"\n{fence}" if fence else "") + end
        if len(short) <= limit:
            return short
        lines.pop()
    raise NotesError(f"--max-chars {limit}: too small for any of the notes")


# --------------------------------------------------------------------------------------------------------------
# check


@dataclass
class Change:
    status: str
    path: str


def changed_files(base: str, head: str | None) -> tuple[str, list[Change]]:
    merge_base = git("merge-base", base, head or "HEAD").strip()
    args = ["diff", "--name-status", "--no-renames", merge_base] + ([head] if head else [])
    changes = []
    for line in git(*args).splitlines():
        status, _, path = line.partition("\t")
        changes.append(Change(status[:1], path))
    if head is None:
        changes += [Change("A", p) for p in git("ls-files", "--others", "--exclude-standard").splitlines() if p]
    return merge_base, changes


def removed_api_lines(merge_base: str, head: str | None, path: str) -> list[str]:
    diff = git("diff", "-U0", merge_base, *([head] if head else []), "--", path)
    removed = []
    for line in diff.splitlines():
        if line.startswith("-") and not line.startswith("---"):
            content = line[1:].strip()
            if content and not content.startswith(("//", "#")):
                removed.append(content)
    return removed


def read_at(head: str | None, rel: str) -> str:
    if head is None:
        return (root() / rel).read_text(encoding="utf-8")
    return git("show", f"{head}:{rel}")


def check(base: str | None, head: str | None, skip: bool) -> list[str]:
    """Problems found (an empty list: the check passes). Notes go to stdout."""
    problems = []
    try:
        log = read_changelog()
        for r in log.releases:
            for name, body in r.bodies.items():
                if not body:
                    problems.append(f"{CHANGELOG} ({r.version}): section '{name}' is empty")
    except NotesError as e:
        problems.append(str(e))
    try:
        load_fragments()
    except NotesError as e:
        problems.append(str(e))
    try:
        if not known_limitations():
            print(f"changelog: note: {KNOWN_LIMITATIONS} lists no limitation")
    except NotesError as e:
        problems.append(str(e))
    if base is None or problems:
        return problems

    merge_base, changes = changed_files(base, head)
    commits = git("log", "--format=%B", f"{merge_base}..{head or 'HEAD'}")
    if skip or SKIP_TRAILER.search(commits) or os.environ.get("KGGML_CHANGELOG_SKIP") == "1":
        print("changelog: skipped (no-changelog label, `Changelog: none` trailer or KGGML_CHANGELOG_SKIP=1)")
        return problems
    fragments = [
        c.path
        for c in changes
        if c.status != "D" and c.path.startswith(f"{FRAGMENT_DIR}/") and c.path != FRAGMENT_README
    ]
    published = [c.path for c in changes if PUBLISHED.match(c.path) and not c.path.lower().endswith(".md")]
    if published and not fragments:
        shown = ", ".join(published[:5]) + (f" and {len(published) - 5} more" if len(published) > 5 else "")
        problems.append(
            f"this change touches published modules ({shown}) but adds no changelog fragment: add "
            f"{FRAGMENT_DIR}/<name>.md ({FRAGMENT_README}), or mark it as not user-visible (label no-changelog, "
            "or a `Changelog: none` commit trailer)"
        )
    removals = {c.path: removed_api_lines(merge_base, head, c.path) for c in changes if API_DUMP.match(c.path)}
    removals = {path: lines for path, lines in removals.items() if lines}
    if removals:
        upgrading = any(parse_fragment(rel, read_at(head, rel)).bodies.get("Upgrading") for rel in fragments)
        if not upgrading:
            listed = "; ".join(f"{path}: {lines[0][:80]}" for path, lines in sorted(removals.items()))
            problems.append(
                "this change removes or changes public API (" + listed + ") but no changelog fragment it adds has an "
                "`### Upgrading` entry saying what users must change"
            )
    if not problems:
        what = f"{len(fragments)} fragment(s)" if fragments else "no published-module change"
        print(f"changelog: ok ({what})")
    return problems


# --------------------------------------------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("--base")
    p.add_argument("--head")
    p.add_argument("--skip", action="store_true")
    p = sub.add_parser("release")
    p.add_argument("version")
    p.add_argument("--date", default=datetime.datetime.now(datetime.UTC).date().isoformat())
    p.add_argument("--allow-empty", action="store_true")
    p = sub.add_parser("render")
    p.add_argument("version")
    p.add_argument("--unreleased", action="store_true")
    p.add_argument("--out")
    p.add_argument("--require-previous", action="store_true")
    p.add_argument("--max-chars", type=int)
    p = sub.add_parser("import")
    p.add_argument("version")
    p.add_argument("--from", dest="source", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            problems = check(args.base, args.head, args.skip)
            for problem in problems:
                print(f"FAIL: {problem}", file=sys.stderr)
            return 1 if problems else 0
        if args.command == "release":
            datetime.date.fromisoformat(args.date)
            for rel in release(args.version, args.date, args.allow_empty):
                print(rel)
        elif args.command == "render":
            notes = render(args.version, args.unreleased, args.require_previous)
            if args.max_chars is not None:
                notes = shorten(notes, args.version, args.max_chars)
            if args.out:
                Path(args.out).write_text(notes, encoding="utf-8")
            else:
                sys.stdout.write(notes)
        elif args.command == "import":
            for rel in import_release(args.version, args.source):
                print(rel)
    except (NotesError, ValueError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
