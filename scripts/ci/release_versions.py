#!/usr/bin/env python3
"""Version arithmetic and file updates for the automated release workflows (docs/RELEASING.md).

Used by .github/workflows/prepare-release.yml, tag-release.yml and post-release.yml; every command works on the
repository it runs in (KGGML_DOCS_AUDIT_ROOT overrides it, as for verify_docs.py, whose file lists and coordinate
rules it reuses so the two never disagree on what "the documented version" is).

  release-version [--version X.Y.Z] [--branch NAME]
      The version a release from NAME (default main) makes: --version when given, else VERSION_NAME without its
      -SNAPSHOT suffix, or, when VERSION_NAME is a release already (a maintenance branch after a patch release),
      its next patch. Fails for a version that is not newer than LATEST_RELEASE on main, or that does not belong to
      a release/<major>.<minor>.x branch's line.
  next-snapshot X.Y.Z      The next development version main moves to after releasing X.Y.Z: X.(Y+1).0-SNAPSHOT.
  newer A B                Exit 0 if release version A is newer than B, 1 otherwise.
  get NAME                 Print a gradle.properties value (VERSION_NAME, LATEST_RELEASE).
  set-version VERSION      Set VERSION_NAME in gradle.properties.
  set-latest-release X.Y.Z Set LATEST_RELEASE and move every documented Kggml version to X.Y.Z: the com.donfuldauer
                           coordinates and version pins verify_docs.py checks, and plain mentions of the previous
                           release (`0.1.0`, v0.1.0) in the user-facing documents. Prints each changed file.
  sample-version           Print the Kggml version the standalone samples pin (fails unless they all pin the same one).
  set-sample-version X.Y.Z Release tooling: pin the standalone samples (`kggml = "..."` in
                           samples/*/gradle/libs.versions.toml) to X.Y.Z. The release pull request moves them to the
                           release it makes (prepare-release.yml), so its tag builds the samples against that release
                           on Maven Central (kggml.sdk=central, samples/README.md). Prints each changed file.
  set-sample-xcframeworks  Point the samples' XCFramework downloads (`xcframeworksVersion` and the SHA-256 pins in
                           samples/<sample>/build.gradle.kts) at the release Package.swift names, with its checksums
                           (post-release.yml, after taking the release's Package.swift). Prints each changed file.
  artifacts                Print every published artifact id (the BOM's libraries and the BOM itself), read from
                           kggml-bom/build.gradle.kts alone, so it also works on an older tag's checkout.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_docs  # noqa: E402  (shares the repository root, file lists and coordinate rules)

RELEASE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
SNAPSHOT = re.compile(r"^(\d+)\.(\d+)\.(\d+)-SNAPSHOT$")
MAINTENANCE_BRANCH = re.compile(r"^release/(\d+)\.(\d+)\.x$")
PROPERTIES = "gradle.properties"


class ReleaseError(Exception):
    pass


def parse(version: str) -> tuple[int, int, int]:
    m = RELEASE.match(version)
    if not m:
        raise ReleaseError(f"'{version}' is not a release version (MAJOR.MINOR.PATCH)")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def get_property(name: str) -> str:
    m = re.search(rf"^{re.escape(name)}=(\S+)\s*$", verify_docs.read(PROPERTIES), re.MULTILINE)
    if not m:
        raise ReleaseError(f"{PROPERTIES}: {name} is not set")
    return m.group(1)


def set_property(name: str, value: str) -> None:
    path = verify_docs.ROOT / PROPERTIES
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(rf"^{re.escape(name)}=\S+[ \t]*$", f"{name}={value}", text, flags=re.MULTILINE)
    if count != 1:
        raise ReleaseError(f"{PROPERTIES}: expected one {name}= line, found {count}")
    path.write_text(updated, encoding="utf-8")


def release_version(requested: str | None, branch: str) -> str:
    current = get_property("VERSION_NAME")
    if requested:
        version = parse(requested)
    elif m := SNAPSHOT.match(current):
        version = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    else:
        major, minor, patch = parse(current)
        version = (major, minor, patch + 1)
    text = ".".join(map(str, version))
    if branch == "main":
        # Read here only: a maintenance branch cut from a tag older than LATEST_RELEASE (v0.1.0) has none.
        latest = parse(get_property("LATEST_RELEASE"))
        if version <= latest:
            raise ReleaseError(f"{text} is not newer than LATEST_RELEASE={'.'.join(map(str, latest))}")
    elif m := MAINTENANCE_BRANCH.match(branch):
        if version[:2] != (int(m.group(1)), int(m.group(2))):
            raise ReleaseError(f"{text} is not a {m.group(1)}.{m.group(2)} release, so it cannot come from {branch}")
    else:
        raise ReleaseError(f"releases come from main or a release/<major>.<minor>.x branch, not '{branch}'")
    return text


def is_at_least(pinned: str, version: str) -> bool:
    """Whether release version `pinned` is `version` or newer (an unparseable pin is not)."""
    try:
        return parse(pinned) >= parse(version)
    except ReleaseError:
        return False


def next_snapshot(version: str) -> str:
    major, minor, _ = parse(version)
    return f"{major}.{minor + 1}.0-SNAPSHOT"


def bom_artifacts() -> set[str]:
    """The published artifact ids from the BOM alone (not gradle.properties, which an older tag may lack values in)."""
    artifacts = verify_docs.bom_artifacts()
    if not artifacts or artifacts == {"kggml-bom"}:
        raise ReleaseError("kggml-bom/build.gradle.kts: cannot read the published libraries (kggmlLibraryModules)")
    return artifacts


def documented_files() -> list[str]:
    files = verify_docs.public_docs() + verify_docs.tracked(verify_docs.SNIPPET_SOURCE_DIR)
    files += verify_docs.tracked("samples/*/gradle/libs.versions.toml")
    return sorted(set(files))


def set_latest_release(version: str) -> list[str]:
    parse(version)
    previous = get_property("LATEST_RELEASE")
    artifacts = bom_artifacts()  # before any file is written: an unreadable BOM must not half-update the docs
    coordinate = re.compile(r"(com\.donfuldauer:([\w.-]+?)):\d+\.\d+\.\d+(?![\w.:+-])")
    pins = [re.compile(r'(\bval kggmlVersion\s*=\s*")[^"]+(")')]
    # The samples' catalog pin moves only forward: a pin already at (or past) the new release, which the release
    # pull request sets (set-sample-version), stays.
    sample_pin = re.compile(r'(^kggml\s*=\s*")([^"]+)(")', re.MULTILINE)
    # A bare prose mention of the previous release (`0.1.0`, v0.1.0, /v0.1.0/), not part of another coordinate
    # (org.example:lib:0.1.0) or a quoted value (other = "0.1.0"). NOTICE (third-party versions) and the version
    # catalogs (only their kggml pin is ours) are skipped.
    mention = re.compile(rf"(?<![\w.:\"'=-])(v?){re.escape(previous)}(?![\w-]|\.\d)")
    changed = []
    for rel in documented_files():
        path = verify_docs.ROOT / rel
        text = path.read_text(encoding="utf-8")
        updated = coordinate.sub(lambda m: f"{m.group(1)}:{version}" if m.group(2) in artifacts else m.group(0), text)
        for pin in pins:
            updated = pin.sub(rf"\g<1>{version}\g<2>", updated)
        updated = sample_pin.sub(
            lambda m: m.group(0) if is_at_least(m.group(2), version) else f"{m.group(1)}{version}{m.group(3)}", updated
        )
        if rel != "NOTICE" and not rel.endswith(".toml") and previous != version:
            updated = mention.sub(rf"\g<1>{version}", updated)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed.append(rel)
    set_property("LATEST_RELEASE", version)
    return [PROPERTIES, *changed]


def sample_version() -> str:
    found = set()
    for rel in verify_docs.tracked("samples/*/gradle/libs.versions.toml"):
        found.update(re.findall(r'^kggml\s*=\s*"([^"]+)"', verify_docs.read(rel), re.MULTILINE))
    if len(found) != 1:
        raise ReleaseError(
            f"the samples must pin one Kggml version (samples/*/gradle/libs.versions.toml), found {sorted(found)}"
        )
    return found.pop()


def set_sample_version(version: str) -> list[str]:
    parse(version)
    pin = re.compile(r'(^kggml\s*=\s*")[^"]+(")', re.MULTILINE)
    changed = []
    for rel in verify_docs.tracked("samples/*/gradle/libs.versions.toml"):
        path = verify_docs.ROOT / rel
        text = path.read_text(encoding="utf-8")
        updated, count = pin.subn(rf"\g<1>{version}\g<2>", text)
        if count != 1:
            raise ReleaseError(f'{rel}: expected one `kggml = "x.y.z"` pin, found {count}')
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed.append(rel)
    return changed


def set_sample_xcframeworks() -> list[str]:
    package = verify_docs.package_swift_xcframeworks()
    if package is None:
        raise ReleaseError("Package.swift: cannot read the release and checksums of its XCFrameworks")
    release, checksums = package
    changed = []
    for rel in verify_docs.sample_builds():
        path = verify_docs.ROOT / rel
        text = path.read_text(encoding="utf-8")
        updated, count = re.subn(
            r'^(val xcframeworksVersion = ")[^"]+(")', rf"\g<1>{release}\g<2>", text, flags=re.MULTILINE
        )
        if count != 1:
            raise ReleaseError(f'{rel}: expected one `val xcframeworksVersion = "x.y.z"`, found {count}')

        missing = {name for name, _ in verify_docs.SAMPLE_XCFRAMEWORK_PIN.findall(updated)} - checksums.keys()
        if missing:
            raise ReleaseError(f"{rel}: Package.swift has no {', '.join(sorted(missing))} XCFramework")
        updated = verify_docs.SAMPLE_XCFRAMEWORK_PIN.sub(
            lambda m: f"{m.string[m.start(0) : m.start(2)]}{checksums[m.group(1)]}{m.string[m.end(2) : m.end(0)]}",
            updated,
        )
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed.append(rel)
    return changed


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("release-version")
    p.add_argument("--version")
    p.add_argument("--branch", default="main")
    sub.add_parser("next-snapshot").add_argument("version")
    p = sub.add_parser("newer")
    p.add_argument("a")
    p.add_argument("b")
    sub.add_parser("get").add_argument("name")
    sub.add_parser("set-version").add_argument("version")
    sub.add_parser("set-latest-release").add_argument("version")
    sub.add_parser("sample-version")
    sub.add_parser("set-sample-version").add_argument("version")
    sub.add_parser("set-sample-xcframeworks")
    sub.add_parser("artifacts")
    args = parser.parse_args(argv)
    try:
        if args.command == "release-version":
            print(release_version(args.version or None, args.branch))
        elif args.command == "next-snapshot":
            print(next_snapshot(args.version))
        elif args.command == "newer":
            return 0 if parse(args.a) > parse(args.b) else 1
        elif args.command == "get":
            print(get_property(args.name))
        elif args.command == "set-version":
            if not (RELEASE.match(args.version) or SNAPSHOT.match(args.version)):
                raise ReleaseError(f"'{args.version}' is not MAJOR.MINOR.PATCH[-SNAPSHOT]")
            set_property("VERSION_NAME", args.version)
        elif args.command == "set-latest-release":
            for rel in set_latest_release(args.version):
                print(rel)
        elif args.command == "sample-version":
            print(sample_version())
        elif args.command == "set-sample-version":
            for rel in set_sample_version(args.version):
                print(rel)
        elif args.command == "set-sample-xcframeworks":
            for rel in set_sample_xcframeworks():
                print(rel)
        elif args.command == "artifacts":
            print("\n".join(sorted(bom_artifacts())))
    except ReleaseError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
