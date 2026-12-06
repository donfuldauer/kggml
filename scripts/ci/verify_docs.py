#!/usr/bin/env python3
"""Documentation audit (issue #22). Run through scripts/ci/verify-docs.sh; see that file for what it checks.

Reads tracked files only (git ls-files), so build outputs and untracked scratch files are never audited.
KGGML_DOCS_AUDIT_ROOT overrides the repository root (used by scripts/tests/test-verify-docs.sh).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import textwrap
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

ROOT = Path(os.environ.get("KGGML_DOCS_AUDIT_ROOT") or Path(__file__).resolve().parents[2])

# Markdown files whose code blocks must be compiled snippets.
SNIPPET_DOCS = ["README.md"]
# Sources that hold the compiled snippet regions.
SNIPPET_SOURCE_DIR = "docs-snippets/"
# User-facing documents: checked for internal-only references and Maven coordinates.
PUBLIC_DOC_GLOBS = [
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "NOTICE",
    ".github/*.md",
    ".github/ISSUE_TEMPLATE/*.md",
    "kggml-*/README.md",
    "kggml-*/native/README.md",
    "samples/*.md",
    "samples/*/README.md",
    "docs-snippets/README.md",
    "integration-tests/README.md",
]
# Patterns that must never appear in user-facing documents.
INTERNAL_PATTERNS = [
    (re.compile(r"(?<![\w.])/(?:home|Users)/[A-Za-z0-9_.-]+"), "absolute local machine path"),
    (re.compile(r"\b[A-Za-z]:\\\\?Users\\"), "absolute local machine path"),
    (re.compile(r"claude\.ai/code/session_"), "link to a private agent session"),
    (re.compile(r"\b(?:TODO|TBD|FIXME|XXX)\b"), "unfinished placeholder"),
    (re.compile(r"lorem ipsum", re.IGNORECASE), "placeholder text"),
]
# Source sets whose public declarations must carry KDoc.
# Main source sets of the library modules; :kggml-test-support (unpublished shared engine test code) is not one.
KDOC_SOURCES = re.compile(
    r"^(?!kggml-test-support/)kggml-[a-z-]+/src/(?:common|jvm|android|ios|jni|jvmCommon|native)Main/.*\.kt$"
)

errors: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)


def tracked(*patterns: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--", *patterns], check=True, capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if line]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------
# Markdown parsing helpers


FENCE = re.compile(r"^(\s*)(```+|~~~+)(.*)$")


def split_markdown(text: str) -> tuple[list[tuple[int, str]], list[dict]]:
    """Returns (prose lines with their 1-based numbers, fenced code blocks)."""
    prose: list[tuple[int, str]] = []
    blocks: list[dict] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m:
            indent, marker, info = m.group(1), m.group(2), m.group(3).strip()
            start = i
            body: list[str] = []
            i += 1
            while i < len(lines) and not (
                lines[i].strip().startswith(marker[0] * len(marker)) and lines[i].strip().strip(marker[0]) == ""
            ):
                body.append(lines[i][len(indent) :] if lines[i].startswith(indent) else lines[i].lstrip())
                i += 1
            blocks.append({"line": start + 1, "lang": info.split()[0] if info else "", "body": "\n".join(body)})
            i += 1
            continue
        prose.append((i + 1, lines[i]))
        i += 1
    return prose, blocks


def strip_code_spans(line: str) -> str:
    return re.sub(r"(`+)(?:(?!\1).)+?\1", lambda m: " " * len(m.group(0)), line)


def github_slug(heading: str) -> str:
    text = re.sub(r"<[^>]+>", "", heading)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors_of(rel: str, cache: dict[str, set[str]]) -> set[str]:
    if rel not in cache:
        prose, _ = split_markdown(read(rel))
        seen: dict[str, int] = {}
        slugs: set[str] = set()
        for _, line in prose:
            m = re.match(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
            if not m:
                for a in re.findall(r"<a\s+(?:name|id)=\"([^\"]+)\"", line):
                    slugs.add(a)
                continue
            slug = github_slug(m.group(1))
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            slugs.add(slug if n == 0 else f"{slug}-{n}")
        cache[rel] = slugs
    return cache[rel]


LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$")
HTML_LINK = re.compile(r"<(?:a|img)\s[^>]*(?:href|src)=\"([^\"]+)\"")
AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")


def links_in(rel: str) -> list[tuple[int, str]]:
    prose, _ = split_markdown(read(rel))
    found: list[tuple[int, str]] = []
    for number, raw in prose:
        line = strip_code_spans(raw)
        m = REF_DEF.match(line)
        if m:
            found.append((number, m.group(1)))
            continue
        for pattern in (LINK, HTML_LINK, AUTOLINK):
            found.extend((number, target) for target in pattern.findall(line))
    return found


# --------------------------------------------------------------------------------------------------------------
# 1. Links


def check_links(online: bool) -> None:
    files = set(tracked())
    dirs = {str(Path(f).parent) for f in files}
    dirs |= {str(p) for f in files for p in Path(f).parents}
    anchor_cache: dict[str, set[str]] = {}
    external: dict[str, list[str]] = {}
    for rel in tracked("*.md"):
        for number, target in links_in(rel):
            where = f"{rel}:{number}"
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
                if target.startswith(("http://", "https://")):
                    if re.search(r"\s|[<>]", target):
                        err(f"{where}: malformed URL '{target}'")
                    external.setdefault(target, []).append(where)
                elif not target.startswith("mailto:"):
                    err(f"{where}: unsupported link scheme '{target}'")
                continue
            path_part, _, anchor = target.partition("#")
            if path_part:
                resolved = os.path.normpath(
                    path_part.lstrip("/") if path_part.startswith("/") else str(Path(rel).parent / path_part)
                )
                if resolved.startswith(".."):
                    err(f"{where}: link '{target}' points outside the repository")
                    continue
                if resolved not in files and resolved not in dirs:
                    err(f"{where}: broken link '{target}' ({resolved} is not a tracked file or directory)")
                    continue
            else:
                resolved = rel
            if (
                anchor
                and resolved.endswith(".md")
                and resolved in files
                and anchor not in anchors_of(resolved, anchor_cache)
            ):
                err(f"{where}: broken anchor '#{anchor}' in {resolved}")
    if online:
        check_external(external)


def check_external(urls: dict[str, list[str]]) -> None:
    for url, places in sorted(urls.items()):
        status = None
        problem = None
        for method in ("HEAD", "GET"):
            request = urllib.request.Request(url, method=method, headers={"User-Agent": "kggml-docs-link-check"})
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    status = response.status
                    problem = None
                    break
            except urllib.error.HTTPError as e:
                status, problem = e.code, f"HTTP {e.code}"
                if e.code not in (403, 405, 429, 501):
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                problem = f"unreachable ({e})"
        if problem and status not in (401, 403, 429):
            err(f"{places[0]}: external link {url} failed: {problem}")
        elif problem:
            print(f"docs audit: warning: {url} answered {problem} (not treated as broken)", file=sys.stderr)


# --------------------------------------------------------------------------------------------------------------
# 2. Internal-only references in user-facing documents


def public_docs() -> list[str]:
    return sorted(set(tracked(*PUBLIC_DOC_GLOBS)))


def check_internal_references() -> None:
    for rel in public_docs():
        for number, line in enumerate(read(rel).split("\n"), start=1):
            for pattern, what in INTERNAL_PATTERNS:
                if pattern.search(line):
                    err(f"{rel}:{number}: {what}: {line.strip()[:120]}")


# --------------------------------------------------------------------------------------------------------------
# 3. Maven coordinates


def bom_artifacts() -> set[str] | None:
    """The published artifact ids (the BOM's kggmlLibraryModules and the BOM itself), or None (and an error)."""
    bom = read("kggml-bom/build.gradle.kts")
    m = re.search(r"kggmlLibraryModules[^=]*=\s*listOf\((.*?)\)", bom, re.DOTALL)
    if not m:
        err("kggml-bom/build.gradle.kts: cannot find kggmlLibraryModules")
        return None
    modules = {name.lstrip(":") for name in re.findall(r"\"(:[\w-]+)\"", m.group(1))}
    modules.add("kggml-bom")
    return modules


def published_artifacts() -> tuple[set[str], str]:
    modules = bom_artifacts()
    if modules is None:
        return set(), ""
    # Documentation names the newest release, not the -SNAPSHOT main builds (VERSION_NAME).
    version = re.search(r"^LATEST_RELEASE=(\S+)", read("gradle.properties"), re.MULTILINE)
    group = re.search(r"^GROUP=(\S+)", read("gradle.properties"), re.MULTILINE)
    if not version or not group or group.group(1) != "com.donfuldauer":
        err("gradle.properties: GROUP must be com.donfuldauer and LATEST_RELEASE must be set")
        return modules, ""
    return modules, version.group(1)


def check_coordinates() -> None:
    artifacts, version = published_artifacts()
    sources = public_docs() + tracked(SNIPPET_SOURCE_DIR)
    for rel in sources:
        for number, line in enumerate(read(rel).split("\n"), start=1):
            for artifact, ver in re.findall(r"com\.donfuldauer:([\w.-]+?)(?::([\w.+-]+))?(?![\w.:-])", line):
                if artifact not in artifacts:
                    err(f"{rel}:{number}: com.donfuldauer:{artifact} is not a published artifact {sorted(artifacts)}")
                if ver and version and ver != version:
                    err(f"{rel}:{number}: com.donfuldauer:{artifact}:{ver} does not match LATEST_RELEASE={version}")
    # Version pins that name no coordinate: the README's xcframework helper (`val kggmlVersion = "x.y.z"`).
    pins = [(rel, re.compile(r'\bval kggmlVersion\s*=\s*"([^"]+)"')) for rel in sources]
    for rel, pattern in pins:
        for number, line in enumerate(read(rel).split("\n"), start=1):
            m = pattern.search(line)
            if m and version and m.group(1) != version:
                err(f"{rel}:{number}: Kggml version {m.group(1)} does not match LATEST_RELEASE={version}")
    check_sample_versions(version)
    check_sample_xcframeworks()
    check_badges()
    check_minimum_kotlin()


def samples_expected_version(latest: str) -> str | None:
    """The Kggml version the samples' catalogs must pin: LATEST_RELEASE while VERSION_NAME is a -SNAPSHOT (main and
    development branches, where the samples build against the checkout and the pin only serves kggml.sdk=central),
    VERSION_NAME itself on a release commit (the release pull request moves them to it, prepare-release.yml), so a
    release tag's samples build that release from Maven Central (samples/README.md)."""
    m = re.search(r"^VERSION_NAME=(\d+\.\d+\.\d+)(-SNAPSHOT)?$", read("gradle.properties"), re.MULTILINE)
    if not m:
        return latest or None
    return (latest or None) if m.group(2) else m.group(1)


def check_sample_versions(latest: str) -> None:
    """The samples' version catalogs (`kggml = "x.y.z"`) pin one Kggml version, samples_expected_version()."""
    expected = samples_expected_version(latest)
    found: set[str] = set()
    for rel in tracked("samples/*/gradle/libs.versions.toml"):
        for number, line in enumerate(read(rel).split("\n"), start=1):
            m = re.match(r'^kggml\s*=\s*"([^"]+)"', line)
            if not m:
                continue
            found.add(m.group(1))
            if expected and m.group(1) != expected:
                err(
                    f"{rel}:{number}: Kggml version {m.group(1)} is not {expected} (the samples pin LATEST_RELEASE="
                    f"{latest} while VERSION_NAME is a -SNAPSHOT, VERSION_NAME on a release commit)"
                )
    if len(found) > 1:
        err(f"samples/*/gradle/libs.versions.toml: the samples pin different Kggml versions {sorted(found)}")


def package_swift_xcframeworks() -> tuple[str, dict[str, str]] | None:
    """The release and the per-xcframework checksums Package.swift (the newest release's, post-release.yml) names."""
    if "Package.swift" not in tracked("Package.swift"):
        return None
    text = read("Package.swift")
    targets = re.findall(
        r'name:\s*"(\w+)",\s*url:\s*"[^"]*/releases/download/v([\w.-]+)/\1\.xcframework\.zip",\s*'
        r'checksum:\s*"([0-9a-f]{64})"',
        text,
    )
    versions = {version for _, version, _ in targets}
    if len(versions) != 1:
        err(f"Package.swift: expected the binary targets of one release, found {sorted(versions) or 'none'}")
        return None
    return versions.pop(), {name: checksum for name, _, checksum in targets}


def sample_builds() -> list[str]:
    """Each standalone sample's own build script, samples/<sample>/build.gradle.kts (not its subprojects')."""
    return [rel for rel in tracked("samples/*/build.gradle.kts") if rel.count("/") == 2]


# Any checksum text, so that a malformed one is reported (check_sample_xcframeworks) rather than skipped.
SAMPLE_XCFRAMEWORK_PIN = re.compile(r'"(\w+)" to\s*"\$releaseBaseUrl/\1\.xcframework\.zip\|([^"]*)"')


def check_sample_xcframeworks() -> None:
    """The XCFrameworks the samples download (`xcframeworksVersion` and each `"<Name>" to "...|<sha256>"`) are
    Package.swift's: the same release and checksums (release_versions.py set-sample-xcframeworks keeps them in step)."""
    package = package_swift_xcframeworks()
    if package is None:
        return
    release, checksums = package
    for rel in sample_builds():
        text = read(rel)
        m = re.search(r'^val xcframeworksVersion = "([^"]+)"', text, re.MULTILINE)
        if not m:
            err(f'{rel}: no `val xcframeworksVersion = "x.y.z"` (the release its XCFramework checksums belong to)')
        elif m.group(1) != release:
            err(f"{rel}: xcframeworksVersion {m.group(1)} is not Package.swift's release {release}")
        pins = SAMPLE_XCFRAMEWORK_PIN.findall(text)
        if not pins:
            err(f"{rel}: no XCFramework checksum pins found")
        for name, sha in pins:
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                err(f"{rel}: the {name} XCFramework checksum {sha!r} is not a lowercase hex SHA-256")
            elif checksums.get(name) != sha:
                err(f"{rel}: the {name} XCFramework checksum {sha} is not Package.swift's {checksums.get(name)}")


# README badges that spell out a toolchain version, and the version catalog entry each must match.
def shields_escape(text: str) -> str:
    """`text` as a static shields.io badge path segment writes it: a literal `-` or `_` is doubled."""
    return text.replace("-", "--").replace("_", "__")


# Group 1 is the version as the badge URL writes it (a pre-release such as 2.6.0-RC as 2.6.0--RC); the function turns
# the catalog version into that form.
BADGES: list[tuple[re.Pattern[str], str, str, Callable[[str], str]]] = [
    (re.compile(r"img\.shields\.io/badge/Kotlin-((?:[^-/?\s]|--)+)-"), "kotlin", "Kotlin badge", shields_escape),
    (re.compile(r"img\.shields\.io/badge/API-(\d+)%2B"), "android-minSdk", "Android API badge", str),
]


def check_badges() -> None:
    """Static README badges must name the versions the build uses (gradle/libs.versions.toml)."""
    if "gradle/libs.versions.toml" not in tracked("gradle/libs.versions.toml"):
        return
    catalog = read("gradle/libs.versions.toml")
    for number, line in enumerate(read("README.md").split("\n"), start=1):
        for pattern, key, what, encode in BADGES:
            m = pattern.search(line)
            if not m:
                continue
            want = catalog_version(catalog, key)
            if want is None:
                err(f"README.md:{number}: {what} has no '{key}' entry in gradle/libs.versions.toml to match")
            elif m.group(1) != encode(want):
                err(f"README.md:{number}: {what} says {m.group(1)}, gradle/libs.versions.toml {key} = {want}")


# The README's "Minimum Kotlin version" section (issue #246): the Kotlin Kggml is built with, and per consumer platform
# the oldest Kotlin that can read what it publishes.
# The whole version, a pre-release qualifier included (2.6.0-RC, 2.3.20-Beta2), but not a full stop after it.
KOTLIN_VERSION = r"\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?"
BUILT_WITH = re.compile(rf"Kggml is built with Kotlin ({KOTLIN_VERSION})")
# The Kotlin/Native row quotes the error an older compiler reports: its ABI version is the Kotlin/Native minimum.
KLIB_ABI = re.compile(r"Incompatible ABI version (\d+\.\d+\.\d+)")
MINIMUM_ROWS = {
    # Kotlin/JVM reads class metadata one minor version ahead of its own.
    "Android, JVM": "jvm",
    # Kotlin/Native reads only klibs whose ABI version (the compiler's major.minor.0) is not newer than its own.
    "iOS, macOS (Kotlin/Native)": "native",
}


def minimum_kotlin(built_with: str) -> dict[str, str | None]:
    """The minimum consumer Kotlin per platform for a build with Kotlin `built_with` (None: not derivable)."""
    major, minor = (int(x) for x in built_with.split(".")[:2])
    return {
        "native": f"{major}.{minor}.0",
        # The previous minor of x.0 is a different major line whose last minor is unknown here.
        "jvm": f"{major}.{minor - 1}.0" if minor > 0 else None,
    }


def minimum_row(label: str) -> re.Pattern[str]:
    """The README's "Minimum Kotlin version" table row for `label`; group 1 is its version."""
    return re.compile(rf"^\|\s*{re.escape(label)}\s*\|\s*(\d+\.\d+\.\d+)\s*\|")


def catalog_version(catalog: str, key: str) -> str | None:
    """The `key = "..."` version of gradle/libs.versions.toml text `catalog`, or None."""
    m = re.search(rf'^{re.escape(key)}\s*=\s*"([^"]+)"', catalog, re.MULTILINE)
    return m.group(1) if m else None


def fix_catalog_versions() -> None:
    """--fix: rewrite the README's versions that follow gradle/libs.versions.toml, before the checks run.

    The Kotlin and Android API badges, the "Kggml is built with Kotlin" line, the "Minimum Kotlin version" rows and
    the klib ABI version their Kotlin/Native error quotes (derived by minimum_kotlin()). A row whose minimum cannot be
    derived is left for the check to judge.
    """
    if "gradle/libs.versions.toml" not in tracked("gradle/libs.versions.toml") or not tracked("README.md"):
        return
    catalog = read("gradle/libs.versions.toml")
    rules: list[tuple[re.Pattern[str], str | None, str]] = []
    for pattern, key, what, encode in BADGES:
        want = catalog_version(catalog, key)
        rules.append((pattern, None if want is None else encode(want), what))
    kotlin = catalog_version(catalog, "kotlin")
    if kotlin and re.match(r"^\d+\.\d+\.\d+", kotlin):
        rules.append((BUILT_WITH, kotlin, "built-with Kotlin"))
        minimums = minimum_kotlin(kotlin)
        rules += [
            (minimum_row(label), minimums[key], f"minimum Kotlin for {label}") for label, key in MINIMUM_ROWS.items()
        ]
        rules.append((KLIB_ABI, minimums["native"], "klib ABI version in the Kotlin/Native error"))
        for label, key in MINIMUM_ROWS.items():
            if minimums[key] is None:
                print(
                    f"docs audit: --fix: cannot derive the minimum Kotlin for {label} from Kotlin {kotlin}: "
                    "set it by hand"
                )
    lines = read("README.md").split("\n")
    changed = False
    for index, original in enumerate(lines):
        text = original
        for pattern, want, what in rules:
            m = pattern.search(text)
            if want is None or not m or m.group(1) == want:
                continue
            print(f"docs audit: --fix: README.md:{index + 1}: {what} {m.group(1)} -> {want}")
            text = text[: m.start(1)] + want + text[m.end(1) :]
        if text != original:
            lines[index] = text
            changed = True
    if changed:
        (ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def check_minimum_kotlin() -> None:
    """The README must state the minimum consumer Kotlin per platform, derived from the catalog's `kotlin`."""
    if "gradle/libs.versions.toml" not in tracked("gradle/libs.versions.toml"):
        return
    want = re.search(r'^kotlin\s*=\s*"([^"]+)"', read("gradle/libs.versions.toml"), re.MULTILINE)
    if not want or not re.match(r"^\d+\.\d+\.\d+", want.group(1)):
        err("gradle/libs.versions.toml: no 'kotlin' version to derive the README's minimum Kotlin versions from")
        return
    kotlin = want.group(1)
    expected = minimum_kotlin(kotlin)
    lines = read("README.md").split("\n")
    built = [(n, m.group(1)) for n, line in enumerate(lines, start=1) if (m := BUILT_WITH.search(line))]
    if not built:
        err(f"README.md: no 'Kggml is built with Kotlin {kotlin}' line (section 'Minimum Kotlin version')")
    for number, version in built:
        if version != kotlin:
            err(
                f"README.md:{number}: says Kggml is built with Kotlin {version}, "
                f"gradle/libs.versions.toml kotlin = {kotlin}"
            )
    for label, key in MINIMUM_ROWS.items():
        row = minimum_row(label)
        found = [(n, m.group(1)) for n, line in enumerate(lines, start=1) if (m := row.match(line))]
        if not found:
            err(f"README.md: the 'Minimum Kotlin version' table has no '| {label} | <version> |' row")
        for number, version in found:
            need = expected[key]
            if need is None:
                # x.0.0: the previous minor is the last of the previous major line, which only a person can name.
                print(
                    f"docs audit: note: README.md:{number}: the minimum Kotlin for {label} ({version}) cannot be "
                    f"derived from Kotlin {kotlin}: check it by hand"
                )
            elif version != need:
                err(
                    f"README.md:{number}: minimum Kotlin for {label} says {version}, but a build with Kotlin {kotlin} "
                    f"needs {need}"
                )
    for number, line in enumerate(lines, start=1):
        if (m := KLIB_ABI.search(line)) and m.group(1) != expected["native"]:
            err(
                f"README.md:{number}: quotes klib ABI version {m.group(1)}, but a build with Kotlin {kotlin} "
                f"has ABI version {expected['native']}"
            )


# --------------------------------------------------------------------------------------------------------------
# 4. README code blocks are compiled snippets


MARKER = re.compile(r"^\s*<!--\s*snippet:\s*([\w-]+)\s*-->\s*$")


def snippet_regions() -> dict[str, list[tuple[str, str]]]:
    regions: dict[str, list[tuple[str, str]]] = {}
    for rel in tracked(SNIPPET_SOURCE_DIR):
        if not rel.endswith((".kt", ".kts")):
            continue
        lines = read(rel).split("\n")
        open_regions: dict[str, int] = {}
        for i, line in enumerate(lines):
            start = re.match(r"^\s*//\s*snippet:start\s+([\w-]+)\s*$", line)
            end = re.match(r"^\s*//\s*snippet:end\s+([\w-]+)\s*$", line)
            if start:
                if start.group(1) in open_regions:
                    err(f"{rel}:{i + 1}: snippet '{start.group(1)}' started twice")
                open_regions[start.group(1)] = i
            elif end:
                name = end.group(1)
                if name not in open_regions:
                    err(f"{rel}:{i + 1}: snippet:end '{name}' without snippet:start")
                    continue
                body = lines[open_regions.pop(name) + 1 : i]
                body = [line for line in body if not re.match(r"^\s*//\s*snippet:(?:start|end)\s", line)]
                regions.setdefault(name, []).append((f"{rel}:{i + 1}", textwrap.dedent("\n".join(body)).strip("\n")))
        for name, i in open_regions.items():
            err(f"{rel}:{i + 1}: snippet '{name}' is never closed")
    return regions


def check_snippets() -> None:
    regions = snippet_regions()
    used: set[str] = set()
    for name, places in regions.items():
        if len(places) > 1:
            err(f"snippet '{name}' is defined more than once: {', '.join(p for p, _ in places)}")
    for rel in SNIPPET_DOCS:
        if not (ROOT / rel).is_file():
            continue
        text = read(rel)
        lines = text.split("\n")
        _, blocks = split_markdown(text)
        for block in blocks:
            if block["lang"] not in ("kotlin", "kt", "kts", "groovy", "java", "swift"):
                continue
            where = f"{rel}:{block['line']}"
            j = block["line"] - 2
            while j >= 0 and lines[j].strip() == "":
                j -= 1
            marker = MARKER.match(lines[j]) if j >= 0 else None
            if not marker:
                err(
                    f"{where}: ```{block['lang']} block has no <!-- snippet: <name> --> marker "
                    "(README code must be compiled)"
                )
                continue
            name = marker.group(1)
            used.add(name)
            if name not in regions:
                err(f"{where}: snippet '{name}' does not exist in {SNIPPET_SOURCE_DIR}")
                continue
            source, expected = regions[name][0]
            actual = textwrap.dedent(block["body"]).strip("\n")
            if actual != expected:
                actual_lines, expected_lines = actual.split("\n"), expected.split("\n")
                diff = next(
                    (k for k, (a, b) in enumerate(zip(actual_lines, expected_lines, strict=False)) if a != b),
                    min(len(actual_lines), len(expected_lines)),
                )
                err(f"{where}: block differs from snippet '{name}' ({source}) at block line {diff + 1}")
    for name, places in regions.items():
        if name not in used:
            err(f"{places[0][0]}: snippet '{name}' is not used by {', '.join(SNIPPET_DOCS)}")


# --------------------------------------------------------------------------------------------------------------
# 5. KDoc on public API


DECL = re.compile(
    r"^(?P<indent>\s*)(?:@[\w.]+(?:\([^)]*\))?\s+)*public\s+(?P<mods>(?:[a-z]+\s+)*?)"
    r"(?P<kind>class|interface|object|fun|val|var|typealias|constructor)\b(?P<rest>.*)$"
)
DATA_PARAM = re.compile(r"^(?P<indent>\s+)(?:@[\w.]+(?:\([^)]*\))?\s+)*(?:override\s+)?va[lr]\s+(?P<name>\w+)\s*:")
CLASS_START = re.compile(
    r"^\s*(?:@[\w.]+(?:\([^)]*\))?\s+)*(?:public\s+)?(?:[a-z]+\s+)*(?:class|interface|object)\s+(\w+)"
)


def kdoc_above(lines: list[str], i: int) -> str | None:
    j = i - 1
    while j >= 0 and re.match(r"^\s*@[\w.]+", lines[j]):
        j -= 1
    if j < 0 or not lines[j].strip().endswith("*/"):
        return None
    end = j
    while j >= 0 and "/**" not in lines[j]:
        if "/*" in lines[j] and "/**" not in lines[j]:
            return None
        j -= 1
    return "\n".join(lines[j : end + 1]) if j >= 0 else None


def enclosing_class_doc(lines: list[str], i: int, indent: int) -> str | None:
    for j in range(i - 1, -1, -1):
        line = lines[j]
        if not line.strip():
            continue
        current = len(line) - len(line.lstrip())
        if current < indent and CLASS_START.match(line):
            return kdoc_above(lines, j) or ""
        if current < indent and not line.lstrip().startswith(("@", "*", "/*", "//")) and line.rstrip().endswith("{"):
            return None
    return None


def documented_by_class(lines: list[str], i: int, name: str, indent: int) -> bool:
    doc = enclosing_class_doc(lines, i, indent)
    return doc is not None and re.search(rf"@(?:property|param)\s+{re.escape(name)}\b", doc) is not None


def in_primary_constructor(lines: list[str], i: int) -> bool:
    depth = 0
    for j in range(i - 1, -1, -1):
        stripped = strip_code_spans(lines[j])
        depth += stripped.count(")") - stripped.count("(")
        if depth < 0:
            return (
                CLASS_START.match(lines[j]) is not None
                or re.search(r"\bconstructor\s*\($", lines[j].strip()) is not None
            )
        if lines[j].rstrip().endswith("{") and depth == 0:
            return False
    return False


def check_kdoc() -> None:
    for rel in tracked("kggml-*/src/*"):
        if not KDOC_SOURCES.match(rel):
            continue
        lines = read(rel).split("\n")
        in_comment = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if in_comment:
                in_comment = "*/" not in stripped
                continue
            if stripped.startswith("/*") and "*/" not in stripped:
                in_comment = True
                continue
            m = DECL.match(line)
            name = None
            if m:
                mods = m.group("mods").split()
                if "override" in mods or "actual" in mods:
                    continue
                if "companion" in mods and m.group("kind") == "object":
                    continue  # documented through its members
                name_match = re.match(r"\s*(?:<[^>]*>\s*)?(?:[\w.<>?, ]+\.)?`?(\w+)`?", m.group("rest"))
                name = name_match.group(1) if name_match else m.group("kind")
                indent = len(m.group("indent"))
            else:
                p = DATA_PARAM.match(line)
                if not p or "override" in line.split("va")[0] or not in_primary_constructor(lines, i):
                    continue
                name, indent = p.group("name"), len(p.group("indent"))
                if "public" not in line and not _public_data_class(lines, i):
                    continue
            if kdoc_above(lines, i) is not None:
                continue
            if m and m.group("kind") not in ("val", "var"):
                if m.group("kind") == "constructor" and documented_by_class(lines, i, "constructor", indent):
                    continue
                err(f"{rel}:{i + 1}: public {m.group('kind')} '{name}' has no KDoc")
                continue
            if documented_by_class(lines, i, name, indent):
                continue
            err(f"{rel}:{i + 1}: public property '{name}' has no KDoc (own /** */ or @property in its class KDoc)")


def _public_data_class(lines: list[str], i: int) -> bool:
    for j in range(i - 1, -1, -1):
        m = CLASS_START.match(lines[j])
        if m:
            decl = lines[j]
            return "data class" in decl and "private" not in decl and "internal" not in decl
    return False


# --------------------------------------------------------------------------------------------------------------


CHECKS = {
    "links": lambda args: check_links(args.online),
    "internal": lambda args: check_internal_references(),
    "coordinates": lambda args: check_coordinates(),
    "snippets": lambda args: check_snippets(),
    "kdoc": lambda args: check_kdoc(),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="also request every external http(s) link")
    parser.add_argument("--only", default=",".join(CHECKS), help=f"comma-separated subset of {','.join(CHECKS)}")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="first rewrite README.md's versions that follow gradle/libs.versions.toml (Kotlin and Android API "
        "badges, built-with Kotlin, minimum Kotlin rows)",
    )
    args = parser.parse_args()
    selected = [c for c in args.only.split(",") if c]
    unknown = [c for c in selected if c not in CHECKS]
    if unknown:
        parser.error(f"unknown check(s): {unknown}")
    if args.fix:
        fix_catalog_versions()
    for check in selected:
        CHECKS[check](args)
    for message in errors:
        print(f"docs audit: {message}", file=sys.stderr)
    if errors:
        print(f"docs audit: FAILED ({len(errors)} problem(s))", file=sys.stderr)
        return 1
    print(f"docs audit: OK ({', '.join(selected)}{', online' if args.online else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
