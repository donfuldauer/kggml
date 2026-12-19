#!/usr/bin/env python3
"""Finishes and validates the CycloneDX SBOM of every published Kggml module (issue #204).

`./gradlew cyclonedxDirectBom` (org.cyclonedx.bom, root build.gradle.kts) writes
<module>/build/reports/cyclonedx-direct/bom.json with the module's Maven dependencies. The C/C++ code compiled into the
module's native libraries is not a Maven dependency, so this adds the git submodules pinned under
<module>/native/third_party/ (ggml in kggml-runtime, whisper.cpp in kggml-whisper, ...: the same pins NOTICE records
and scripts/ci/verify-licenses.sh checks) as `pkg:github/<owner>/<repo>@<commit>` components the module depends on,
then validates the result and writes <out>/<artifact>-<version>.cdx.json.

Validation (any failure exits 1): CycloneDX JSON, specVersion 1.5 or later, metadata.component is
pkg:maven/com.donfuldauer/<artifact>@<version>, every component has a name, version and purl, and every module that
pins submodules lists them.

Usage: sbom.py --version <version> --out <dir> [--repo <dir>] [--module kggml-<name> ...]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

MODULES = (
    "kggml-core-api",
    "kggml-runtime",
    "kggml-runtime-vulkan",
    "kggml-runtime-opencl",
    "kggml-whisper",
    "kggml-llama",
    "kggml-llama-multimodal",
    "kggml-llama-agent",
    "kggml-diffusion",
    "kggml-diffusion-tokenizer-t5",
    "kggml-diffusion-tokenizer-umt5",
    "kggml-diffusion-tokenizer-qwen",
    "kggml-diffusion-tokenizer-mistral",
    "kggml-upscaler",
    "kggml-transcribe",
    "kggml-transcribe-fastconformer",
    "kggml-model-manager",
    "kggml-audio",
)
GROUP = "com.donfuldauer"
# Modules whose native library is built from another module's pinned sources (#450): the multimodal add-on's libmtmd
# and the agent add-on's chat parser (#407) come from kggml-llama's llama.cpp submodule, the tokenizer add-ons'
# vocabularies from kggml-diffusion's stable-diffusion.cpp submodule, the FastConformer add-on's model family (#403)
# from kggml-transcribe's transcribe.cpp submodule.
NATIVE_SOURCE_MODULE = {
    "kggml-llama-multimodal": "kggml-llama",
    "kggml-llama-agent": "kggml-llama",
    "kggml-diffusion-tokenizer-t5": "kggml-diffusion",
    "kggml-diffusion-tokenizer-umt5": "kggml-diffusion",
    "kggml-diffusion-tokenizer-qwen": "kggml-diffusion",
    "kggml-diffusion-tokenizer-mistral": "kggml-diffusion",
    "kggml-transcribe-fastconformer": "kggml-transcribe",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def submodule_urls(repo: Path) -> dict[str, str]:
    """{submodule path: url} from .gitmodules."""
    out = git(repo, "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.(path|url)$")
    paths: dict[str, str] = {}
    urls: dict[str, str] = {}
    for line in out.splitlines():
        key, value = line.split(" ", 1)
        name, field = key[len("submodule.") :].rsplit(".", 1)
        (paths if field == "path" else urls)[name] = value
    return {paths[n]: urls[n] for n in paths if n in urls}


def pins(repo: Path, module: str) -> list[tuple[str, str]]:
    """(path, commit) of the submodules pinned under <module>/native/third_party/ at HEAD."""
    out = git(repo, "ls-tree", "-r", "HEAD", "--", f"{module}/native/third_party/")
    found = []
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        mode, kind, sha = meta.split()
        if mode == "160000" and kind == "commit":
            found.append((path, sha))
    return found


def github_purl(url: str, sha: str) -> tuple[str, str, str]:
    """(owner, repo, purl) of a github.com submodule URL."""
    m = re.match(r"^(?:https://github\.com/|git@github\.com:)([^/]+)/([^/]+?)(?:\.git)?/?$", url)
    if not m:
        raise ValueError(f"not a github.com submodule URL: {url}")
    owner, name = m.groups()
    return owner, name, f"pkg:github/{owner}/{name}@{sha}"


def finish(bom: dict[str, Any], module: str, version: str, native: list[tuple[str, str, str]]) -> dict[str, Any]:
    """Adds the native components (path, url, commit) and a dependency edge from the module to each."""
    root = bom.get("metadata", {}).get("component", {})
    root_ref = root.get("bom-ref") or root.get("purl")
    components = bom.setdefault("components", [])
    refs = []
    for path, url, sha in native:
        owner, name, purl = github_purl(url, sha)
        refs.append(purl)
        if any(c.get("purl") == purl for c in components):
            continue
        components.append(
            {
                "type": "library",
                "bom-ref": purl,
                "group": owner,
                "name": name,
                "version": sha,
                "purl": purl,
                "description": f"C/C++ library compiled into {module}'s native libraries (git submodule {path})",
                "externalReferences": [{"type": "vcs", "url": url}],
            }
        )
    if root_ref and refs:
        deps = bom.setdefault("dependencies", [])
        entry = next((d for d in deps if d.get("ref") == root_ref), None)
        if entry is None:
            entry = {"ref": root_ref, "dependsOn": []}
            deps.append(entry)
        entry["dependsOn"] = sorted(set(entry.get("dependsOn", [])) | set(refs))
    return bom


def validate(bom: dict[str, Any], module: str, version: str, native: list[tuple[str, str, str]]) -> list[str]:
    errors = []
    if bom.get("bomFormat") != "CycloneDX":
        errors.append("bomFormat is not CycloneDX")
    spec = str(bom.get("specVersion", "0"))
    if tuple(int(x) for x in spec.split(".")[:2]) < (1, 5):
        errors.append(f"specVersion {spec} is older than 1.5")
    expected = f"pkg:maven/{GROUP}/{module}@{version}"
    purl = str(bom.get("metadata", {}).get("component", {}).get("purl", ""))
    if purl.split("?", 1)[0] != expected:
        errors.append(f"metadata.component.purl is {purl or 'missing'}, expected {expected}")
    for c in bom.get("components", []):
        for field in ("name", "version", "purl"):
            if not c.get(field):
                errors.append(f"component {c.get('name', '?')} has no {field}")
    listed = {c.get("purl") for c in bom.get("components", [])}
    for _, url, sha in native:
        if github_purl(url, sha)[2] not in listed:
            errors.append(f"native pin {url}@{sha[:12]} is missing")
    return errors


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="the version being released (VERSION_NAME)")
    parser.add_argument("--out", required=True, help="directory for <artifact>-<version>.cdx.json")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--module", action="append", help="limit to these modules (default: every published one)")
    args = parser.parse_args(argv)

    repo = Path(args.repo)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    urls = submodule_urls(repo)
    failures = 0
    for module in args.module or MODULES:
        source = repo / module / "build" / "reports" / "cyclonedx-direct" / "bom.json"
        if not source.is_file():
            print(f"FAIL {module}: {source.relative_to(repo)} not found (run ./gradlew cyclonedxDirectBom)")
            failures += 1
            continue
        native = [(path, urls[path], sha) for path, sha in pins(repo, NATIVE_SOURCE_MODULE.get(module, module))]
        bom = finish(json.loads(source.read_text()), module, args.version, native)
        errors = validate(bom, module, args.version, native)
        for message in errors:
            print(f"FAIL {module}: {message}")
        failures += bool(errors)
        if not errors:
            target = out / f"{module}-{args.version}.cdx.json"
            target.write_text(json.dumps(bom, indent=2, sort_keys=True) + "\n")
            print(f"ok   {module}: {len(bom['components'])} components ({len(native)} native) -> {target}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
