#!/usr/bin/env python3
"""Native size report (issue #450): strips and measures every shipped native library and enforces per-library budgets.

Kggml's promise is that an app pays in binary size only for the engines and add-ons it uses, and neither R8 nor
Kotlin/Native dead-code elimination removes unused native code or data. This report keeps that measurable: it strips
each library the way an app build does (`llvm-strip --strip-unneeded`, what the Android Gradle plugin runs on an APK's
native libraries; `--strip-debug` for static archives, which still have to link), prints a table per platform, and
fails when a library grows beyond its budget in `scripts/ci/native-size-budget.txt` by more than the tolerance.

Measured (whatever of it the checkout has built):

- Android: `build/native-android-jniLibs/<abi>/` (the runtime) and `build/native-android-<module>-jniLibs/<abi>/` (the
  engines and the GPU add-ons), what the AARs package. Platform `android-<abi>`.
- JVM desktop (host build): `build/native-release-install/{lib,bin}/`, the release libraries the `-jvm` jars carry.
  Platform `<os>-<arch>` (`linux-x86_64`, ...).
- Apple: `build/native-apple/<slice>/*.a`, the prelinked archives the klibs embed. Platform `apple-<slice>`.

Rules:

- A library with a budget fails when its stripped size exceeds the budget by more than the tolerance (default 5 %,
  `--tolerance` / `KGGML_SIZE_TOLERANCE_PCT`). A deliberate increase updates the budget in the same pull request
  (`--update`).
- A library without a budget on a platform that has budgets fails too: every shipped library is tracked. A platform
  without any budget line (e.g. Apple slices on a Linux budget file) is only reported.
- A budgeted library that was not built is reported as `not built` (a scoped build), never a failure.
- A library well below its budget (by more than the tolerance) is reported, so the budget can be lowered.

Versioned file names are normalized (`libggml-base.so.0.9.4` -> `libggml-base.so`, `libggml.0.dylib` ->
`libggml.dylib`), so an upstream version bump does not change the budget keys.

Usage: native_size_report.py [--root DIR] [--budget FILE] [--tolerance PCT] [--platform P ...] [--require P ...]
                             [--update] [--markdown]
  --platform   measure only these platforms (default: every one found)
  --require    fail when nothing was measured for this platform (e.g. android-arm64-v8a after an Android build)
  --update     rewrite the budgets of the measured libraries to their current size (rounded up to a KiB)
  --markdown   also print a Markdown table (MB per library) for the README "Binary size" section
Environment: KGGML_STRIP (strip tool), ANDROID_NDK_HOME (its llvm-strip is preferred), KGGML_SIZE_TOLERANCE_PCT.
Exit status: 0 within budget, 1 over budget / unbudgeted / required platform missing, 2 usage or tool error.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BUDGET = "scripts/ci/native-size-budget.txt"
DEFAULT_TOLERANCE_PCT = 5.0
KIB = 1024

RE_ANDROID_DIR = re.compile(r"^native-android(?:-(?P<module>[a-z0-9-]+))?-jniLibs$")
RE_SHARED = re.compile(r"^(?:lib)?[A-Za-z0-9_.+-]+?(?:\.so(?:\.\d+)*|\.dylib|\.dll)$")
RE_SO_VERSION = re.compile(r"^(?P<base>.+\.so)(?:\.\d+)+$")
RE_DYLIB_VERSION = re.compile(r"^(?P<base>.+?)(?:\.\d+)+\.dylib$")


@dataclass(frozen=True)
class Library:
    """One shipped native library: where it was found and under which budget key it is measured."""

    platform: str
    name: str
    module: str
    path: Path


@dataclass
class Row:
    """A report row: a measured library, or a budgeted one that was not built (size None)."""

    platform: str
    name: str
    module: str
    size: int | None
    budget: int | None
    status: str


def normalize_name(file_name: str) -> str:
    """The budget key of a library file: version suffixes removed."""
    match = RE_SO_VERSION.match(file_name)
    if match:
        return match.group("base")
    match = RE_DYLIB_VERSION.match(file_name)
    if match:
        return match.group("base") + ".dylib"
    return file_name


def host_platform() -> str:
    """The JVM platform id of this host (JvmNativeLibraryLoader.platformId()): linux-x86_64, macos-aarch64, ..."""
    system = platform.system().lower()
    os_part = "macos" if system == "darwin" else "windows" if system.startswith("windows") else "linux"
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    return f"{os_part}-{arch}"


def android_module(dir_name: str) -> str | None:
    """`runtime` for build/native-android-jniLibs, `<module>` for build/native-android-<module>-jniLibs."""
    match = RE_ANDROID_DIR.match(dir_name)
    if not match:
        return None
    return match.group("module") or "runtime"


def module_of(file_name: str) -> str:
    """The Kggml module a desktop / Apple library belongs to, from its name (for the report only)."""
    stem = normalize_name(file_name)
    for module in ("whisper", "llama", "diffusion", "upscaler", "transcribe", "vulkan", "opencl"):
        if module in stem:
            return module
    return "runtime"


def discover(root: Path) -> list[Library]:
    """Every shipped native library the checkout has built (see the module docstring for the locations)."""
    found: list[Library] = []
    build = root / "build"
    for staged in sorted(build.glob("native-android*-jniLibs")):
        module = android_module(staged.name)
        if module is None or not staged.is_dir():
            continue
        for abi_dir in sorted(p for p in staged.iterdir() if p.is_dir()):
            for lib in sorted(abi_dir.glob("*.so")):
                if lib.is_file() and not lib.is_symlink():
                    found.append(Library(f"android-{abi_dir.name}", lib.name, module, lib))
    host = host_platform()
    for sub in ("lib", "bin"):
        directory = build / "native-release-install" / sub
        if not directory.is_dir():
            continue
        for lib in sorted(directory.iterdir()):
            if lib.is_file() and not lib.is_symlink() and RE_SHARED.match(lib.name):
                found.append(Library(host, normalize_name(lib.name), module_of(lib.name), lib))
    apple = build / "native-apple"
    if apple.is_dir():
        for slice_dir in sorted(p for p in apple.iterdir() if p.is_dir()):
            for lib in sorted(slice_dir.glob("lib*.a")):
                if lib.is_file():
                    found.append(Library(f"apple-{slice_dir.name}", lib.name, module_of(lib.name), lib))
    return found


def ndk_roots() -> list[str]:
    """NDK directories in the order the Android build scripts look: ANDROID_NDK_HOME, ANDROID_NDK_ROOT, then the
    newest `ndk/<version>` of ANDROID_HOME, ANDROID_SDK_ROOT and /opt/android-sdk."""
    roots = [os.environ.get(name, "") for name in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT")]
    for sdk in (os.environ.get("ANDROID_HOME", ""), os.environ.get("ANDROID_SDK_ROOT", ""), "/opt/android-sdk"):
        if sdk:
            roots.extend(sorted(glob.glob(os.path.join(sdk, "ndk", "*")), reverse=True))
    return [root for root in roots if root]


def find_strip() -> str | None:
    """KGGML_STRIP, else an NDK's llvm-strip (it handles every Android ABI), else llvm-strip on PATH, else (not on
    macOS, whose own strip rejects the GNU options used here) strip."""
    explicit = os.environ.get("KGGML_STRIP")
    if explicit:
        return explicit
    for ndk in ndk_roots():
        candidates = sorted(glob.glob(os.path.join(ndk, "toolchains", "llvm", "prebuilt", "*", "bin", "llvm-strip")))
        if candidates:
            return candidates[0]
    tools = ("llvm-strip",) if sys.platform == "darwin" else ("llvm-strip", "strip")
    for tool in tools:
        resolved = shutil.which(tool)
        if resolved:
            return resolved
    return None


def stripped_size(strip: str, lib: Path, scratch: Path) -> int:
    """The size of `lib` after stripping a copy of it (the original stays as built)."""
    out = scratch / "stripped"
    mode = "--strip-debug" if lib.suffix == ".a" else "--strip-unneeded"
    result = subprocess.run([strip, mode, "-o", str(out), str(lib)], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{strip} {mode} {lib} failed: {result.stderr.strip()}")
    size = out.stat().st_size
    out.unlink()
    return size


def read_budget(path: Path) -> dict[tuple[str, str], int]:
    """`<platform> <library> <KiB>` lines; `#` comments and blank lines are ignored."""
    budgets: dict[tuple[str, str], int] = {}
    if not path.is_file():
        return budgets
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3 or not fields[2].isdigit():
            raise ValueError(f"{path}:{number}: expected '<platform> <library> <KiB>', got '{raw.strip()}'")
        key = (fields[0], fields[1])
        if key in budgets:
            raise ValueError(f"{path}:{number}: duplicate budget for {fields[0]} {fields[1]}")
        budgets[key] = int(fields[2]) * KIB
    return budgets


def write_budget(path: Path, budgets: dict[tuple[str, str], int]) -> None:
    """Rewrites the budget lines, keeping the file's leading comment block."""
    header: list[str] = []
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            if raw.startswith("#") or not raw.strip():
                header.append(raw)
            else:
                break
    while header and not header[-1].strip():
        header.pop()
    lines = [*header, ""] if header else []
    current = None
    for (plat, name), size in sorted(budgets.items()):
        if current is not None and plat != current:
            lines.append("")
        current = plat
        lines.append(f"{plat:<20} {name:<44} {-(-size // KIB)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(
    measured: dict[tuple[str, str], tuple[str, int]],
    budgets: dict[tuple[str, str], int],
    tolerance_pct: float,
    platforms: set[str] | None,
) -> list[Row]:
    """One row per measured library and per budgeted library of a measured platform that was not built."""
    rows: list[Row] = []
    budgeted_platforms = {plat for plat, _ in budgets}
    measured_platforms = {plat for plat, _ in measured}
    limit = 1.0 + tolerance_pct / 100.0
    floor = 1.0 - tolerance_pct / 100.0
    for (plat, name), (module, size) in sorted(measured.items()):
        budget = budgets.get((plat, name))
        if budget is None:
            status = "UNBUDGETED" if plat in budgeted_platforms else "report-only"
        elif size > budget * limit:
            status = "OVER"
        elif size < budget * floor:
            status = "below"
        else:
            status = "ok"
        rows.append(Row(plat, name, module, size, budget, status))
    for (plat, name), budget in sorted(budgets.items()):
        if (plat, name) in measured or plat not in measured_platforms:
            continue
        if platforms is not None and plat not in platforms:
            continue
        rows.append(Row(plat, name, "", None, budget, "not built"))
    rows.sort(key=lambda r: (r.platform, r.name))
    return rows


def kib(size: int) -> str:
    """A size in KiB, rounded up: the unit of the budget file."""
    return str(-(-size // KIB))


def print_table(rows: list[Row]) -> None:
    print(f"{'platform':<20} {'library':<44} {'module':<16} {'KiB':>7} {'budget':>7} {'delta':>7}  status")
    current = None
    total = 0
    for row in rows:
        if current is not None and row.platform != current:
            print(f"{'':<20} {'total':<44} {'':<16} {kib(total):>7}")
            total = 0
        current = row.platform
        size = kib(row.size) if row.size is not None else "-"
        budget = kib(row.budget) if row.budget is not None else "-"
        delta = "-"
        if row.size is not None and row.budget:
            delta = f"{(row.size - row.budget) * 100.0 / row.budget:+.1f}%"
        total += row.size or 0
        print(f"{row.platform:<20} {row.name:<44} {row.module:<16} {size:>7} {budget:>7} {delta:>7}  {row.status}")
    if current is not None:
        print(f"{'':<20} {'total':<44} {'':<16} {kib(total):>7}")


def print_markdown(rows: list[Row]) -> None:
    platforms = sorted({r.platform for r in rows if r.size is not None})
    sizes = {(r.platform, r.name): r.size for r in rows if r.size is not None}
    modules = {r.name: r.module for r in rows if r.size is not None}
    names = sorted({name for (_, name) in sizes}, key=lambda n: (modules[n], n))
    print("| Library | Module | " + " | ".join(f"`{p}` (MB)" for p in platforms) + " |")
    print("| --- | --- | " + " | ".join("---:" for _ in platforms) + " |")
    for name in names:
        cells = [f"{sizes[(p, name)] / 1e6:.2f}" if (p, name) in sizes else "" for p in platforms]
        print(f"| `{name}` | {modules[name]} | " + " | ".join(cells) + " |")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="repository root (default: this checkout)")
    parser.add_argument("--budget", default=None, help=f"budget file (default: <root>/{DEFAULT_BUDGET})")
    parser.add_argument("--tolerance", type=float, default=None, help="allowed growth over a budget, in percent")
    parser.add_argument("--platform", action="append", default=None, help="measure only this platform")
    parser.add_argument("--require", action="append", default=[], help="fail when this platform was not measured")
    parser.add_argument("--update", action="store_true", help="rewrite the measured libraries' budgets")
    parser.add_argument("--markdown", action="store_true", help="also print a Markdown table")
    args = parser.parse_args(argv)

    root = Path(args.root) if args.root else Path(__file__).resolve().parents[2]
    budget_path = Path(args.budget) if args.budget else root / DEFAULT_BUDGET
    tolerance = args.tolerance
    if tolerance is None:
        try:
            tolerance = float(os.environ.get("KGGML_SIZE_TOLERANCE_PCT", DEFAULT_TOLERANCE_PCT))
        except ValueError:
            tolerance = math.nan
    if not math.isfinite(tolerance) or tolerance < 0:
        print("native-size-report: the tolerance must be a finite, non-negative percentage", file=sys.stderr)
        return 2
    platforms = set(args.platform) if args.platform else None

    try:
        budgets = read_budget(budget_path)
    except ValueError as error:
        print(f"native-size-report: {error}", file=sys.stderr)
        return 2

    libraries = [lib for lib in discover(root) if platforms is None or lib.platform in platforms]
    measured: dict[tuple[str, str], tuple[str, int]] = {}
    if libraries:
        strip = find_strip()
        if strip is None:
            print(
                "native-size-report: no strip tool: llvm-strip from an Android NDK or on PATH "
                "(set KGGML_STRIP, ANDROID_NDK_HOME or ANDROID_HOME)",
                file=sys.stderr,
            )
            return 2
        with tempfile.TemporaryDirectory(prefix="kggml-size-") as scratch:
            for lib in libraries:
                key = (lib.platform, lib.name)
                if key in measured:
                    print(f"native-size-report: {lib.platform} {lib.name} found twice ({lib.path})", file=sys.stderr)
                    return 2
                try:
                    measured[key] = (lib.module, stripped_size(strip, lib.path, Path(scratch)))
                except RuntimeError as error:
                    print(f"native-size-report: {error}", file=sys.stderr)
                    return 2

    if args.update:
        updated = dict(budgets)
        for key, (_, size) in measured.items():
            updated[key] = -(-size // KIB) * KIB
        write_budget(budget_path, updated)
        budgets = updated
        print(f"native-size-report: updated {len(measured)} budget(s) in {budget_path}")

    rows = evaluate(measured, budgets, tolerance, platforms)
    if not rows:
        print("native-size-report: no native libraries built (nothing to measure)")
    else:
        print_table(rows)
        if args.markdown:
            print()
            print_markdown(rows)

    failures: list[str] = []
    measured_platforms = {plat for plat, _ in measured}
    for row in rows:
        if row.status == "OVER" and row.size is not None and row.budget is not None:
            failures.append(
                f"{row.platform} {row.name}: {row.size} bytes is over its budget of {row.budget} bytes by more than "
                f"{tolerance:g} %: shrink it, or raise the budget in {DEFAULT_BUDGET} in the same pull request "
                "(--update) and say why"
            )
        elif row.status == "UNBUDGETED":
            failures.append(
                f"{row.platform} {row.name}: a new shipped library without a budget: add it to {DEFAULT_BUDGET} "
                "(--update)"
            )
        elif row.status == "below":
            print(f"note: {row.platform} {row.name} is more than {tolerance:g} % below its budget: lower it (--update)")
    for required in args.require:
        if required not in measured_platforms:
            failures.append(f"{required}: no native library was measured (build it first)")
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if failures:
        return 1
    print(f"native-size-report: {len(measured)} librar{'y' if len(measured) == 1 else 'ies'} within budget")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
