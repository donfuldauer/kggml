#!/usr/bin/env python3
"""Looks up the pinned native submodules in the OSV vulnerability database (issue #204).

Dependabot deliberately does not track the git submodules (ggml, whisper.cpp, llama.cpp, stable-diffusion.cpp, the
Vulkan / SPIR-V / OpenCL headers and loader): they are pinned by commit in .gitmodules + NOTICE and move together by
hand. This script asks https://osv.dev, which indexes C/C++ advisories by git commit range, whether any pinned commit
is affected, and prints the advisories (id, summary, aliases) per submodule.

Report-only by default (exit 0, findings printed and, under GitHub Actions, added to the job summary), because a known
issue in an upstream pin is fixed by a pin update, not by failing unrelated pull requests. --fail exits 1 when any
advisory is found. The nightly osv-scanner.yml workflow runs it; locally: scripts/ci/osv-scan.sh.

Usage: osv_scan.py [--fail] [--repo <dir>]
Environment: KGGML_OSV_RESPONSES  a JSON file standing in for the API (tests): {"<commit>": [<vuln>, ...]}
             KGGML_OSV_API        base URL of the OSV API (default https://api.osv.dev)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

API = os.environ.get("KGGML_OSV_API", "https://api.osv.dev")
TIMEOUT_SECONDS = 30


def submodules(repo: Path) -> list[tuple[str, str]]:
    """(path, commit) of every git submodule pinned at HEAD (gitlink entries, mode 160000)."""
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "-z", "HEAD"], check=True, capture_output=True
    ).stdout.decode("utf-8", "surrogateescape")
    pins = []
    for entry in out.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, kind, sha = meta.split()
        if mode == "160000" and kind == "commit":
            pins.append((path, sha))
    return sorted(pins)


def post(url: str, payload: dict[str, Any]) -> Any:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310  # fixed https URL
        return json.load(response)


def get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310  # fixed https URL
        return json.load(response)


def lookup(commits: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Advisories per commit: from KGGML_OSV_RESPONSES (tests) or the OSV batch API plus one detail call per id."""
    canned = os.environ.get("KGGML_OSV_RESPONSES")
    if canned:
        data = json.loads(Path(canned).read_text())
        return {c: list(data.get(c, [])) for c in commits}
    batch = post(f"{API}/v1/querybatch", {"queries": [{"commit": c} for c in commits]})
    found: dict[str, list[dict[str, Any]]] = {}
    for commit, result in zip(commits, batch.get("results", []), strict=False):
        found[commit] = [get(f"{API}/v1/vulns/{v['id']}") for v in result.get("vulns", [])]
    return found


def report(pins: list[tuple[str, str]], found: dict[str, list[dict[str, Any]]]) -> tuple[list[str], int]:
    lines = ["| Submodule | Commit | Advisories |", "| --- | --- | --- |"]
    total = 0
    for path, sha in pins:
        vulns = found.get(sha, [])
        total += len(vulns)
        cell = "none"
        if vulns:
            cell = "<br>".join(
                f"{v.get('id', '?')}"
                + (f" ({', '.join(v.get('aliases', []))})" if v.get("aliases") else "")
                + f": {v.get('summary', '').strip() or 'no summary'}"
                for v in vulns
            )
        lines.append(f"| `{path}` | `{sha[:12]}` | {cell} |")
    return lines, total


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fail", action="store_true", help="exit 1 when any advisory is found")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args(argv)

    pins = submodules(Path(args.repo))
    if not pins:
        print("osv-scan: no git submodules pinned at HEAD", file=sys.stderr)
        return 1
    try:
        found = lookup([sha for _, sha in pins])
    except OSError as e:  # urllib's URLError / HTTPError / timeouts are OSErrors
        print(f"osv-scan: cannot reach the OSV API ({e})", file=sys.stderr)
        return 3
    lines, total = report(pins, found)
    print("\n".join(lines))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## OSV advisories for the pinned native submodules\n\n" + "\n".join(lines) + "\n")
    print(f"osv-scan: {len(pins)} submodule(s), {total} advisory(ies)")
    return 1 if args.fail and total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
