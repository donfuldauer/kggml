#!/usr/bin/env python3
"""Reassembles kggml benchmark reports from logs and summarizes them.

The benchmark harness (:kggml-benchmark) prints each report as ``KGGML_BENCH|<runId>|<i>|<n>|<base64>`` lines, so a
report can be recovered from any log that captured them: Gradle test output (JVM, iOS simulator), ``adb logcat``
(emulators), Sauce Labs device logs and JUnit XML. Text before the marker on a line (log prefixes) is ignored.

Usage: scripts/bench/collect_results.py [--out DIR] [--summary FILE] LOG [LOG ...]
  --out DIR       write every complete report to DIR/<runId>.json
  --summary FILE  also write the Markdown summary to FILE (e.g. "$GITHUB_STEP_SUMMARY")
Exit status: 0 when at least one complete report was found, 1 otherwise.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path
from typing import Any

LINE = re.compile(r"KGGML_BENCH\|([^|\s]+)\|(\d+)\|(\d+)\|([A-Za-z0-9+/=]*)")
JSON_LINE = re.compile(r"KGGML_BENCH_JSON (\{.*\})")

# Today's AUTO order (ComputeBackend.AUTO_PREFERENCE_ORDER); whisper on Android is always CPU (WhisperAutoPolicy.CPU).
AUTO_PREFERENCE_ORDER = ["NPU_COREML", "GPU_METAL", "GPU_OPENCL", "GPU_VULKAN", "CPU_ONLY"]

# Statuses of a run that produced measurements (today's default may be any of them; only "ok" can be the best).
MEASURED = ("ok", "drift", "mismatch", "substituted")

# The headline metric per engine and whether larger is better.
HEADLINE = {
    "WHISPER": ("transcribeMs", False),
    "LLAMA": ("generationTokensPerSecond", True),
}


def extract_reports(texts: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Returns the complete reports by run id, and the run ids whose chunks are incomplete.

    A text that is itself a report (a `<runId>.json` file the harness wrote, e.g. copied off an iPhone) counts too.
    """
    chunks: dict[str, dict[int, str]] = {}
    counts: dict[str, int] = {}
    for text in texts:
        for match in LINE.finditer(text):
            run_id, index, count, data = match.group(1), int(match.group(2)), int(match.group(3)), match.group(4)
            chunks.setdefault(run_id, {})[index] = data
            counts[run_id] = count
    reports: dict[str, dict[str, Any]] = {}
    incomplete: list[str] = []
    # Whole reports: a <runId>.json file, or a `KGGML_BENCH_JSON <report>` line (the iOS XCUITest driver's output).
    whole = [as_report(text) for text in texts]
    whole += [as_report(m.group(1)) for text in texts for m in JSON_LINE.finditer(text)]
    for report in whole:
        if report is not None:
            run_id = report["runId"]
            if run_id not in reports or rank(report) > rank(reports[run_id]):
                reports[run_id] = report
    for emission_id, parts in chunks.items():
        count = counts[emission_id]
        if any(i not in parts for i in range(1, count + 1)):
            incomplete.append(emission_id)
            continue
        payload = "".join(parts[i] for i in range(1, count + 1))
        report = json.loads(base64.b64decode(payload).decode("utf-8"))
        # Partial reports ("<runId>~<n>", "complete": false) are emitted after every model; keep the most complete
        # report of each run, so a run cut short still contributes the models it finished.
        run_id = report.get("runId", emission_id.split("~")[0])
        current = reports.get(run_id)
        if current is None or rank(report) > rank(current):
            reports[run_id] = report
    finished = {i.split("~")[0] for i in chunks if i not in incomplete}
    return reports, [i for i in incomplete if i.split("~")[0] not in finished]


def as_report(text: str) -> dict[str, Any] | None:
    """The report if [text] is a whole JSON report (schema + runId), else None."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict) and "schema" in value and isinstance(value.get("runId"), str):
        return value
    return None


def rank(report: dict[str, Any]) -> tuple[bool, int]:
    """Complete reports first, then the one with the most model results."""
    return (report.get("complete", True) is not False, len(report.get("results", [])))


def median(run: dict[str, Any], metric: str) -> float | None:
    value = run.get("metrics", {}).get(metric, {}).get("median")
    return float(value) if value is not None else None


def describe(config: dict[str, Any]) -> str:
    threads = config.get("cpuThreads")
    fa = config.get("useFlashAttention")
    parts = [str(config.get("backend"))]
    if config.get("backend") == "CPU_ONLY":
        parts.append(f"{threads} threads")
    parts.append("FA default" if fa is None else f"FA {'on' if fa else 'off'}")
    return ", ".join(parts)


def default_run(report: dict[str, Any], engine: str, runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The measured run closest to what BackendConfig.DEFAULT picks today on this device."""
    measured = [r for r in runs if r.get("status") in MEASURED]
    if engine == "WHISPER" and report.get("platform") == "android":
        backend = "CPU_ONLY"
    else:
        backends = {r["config"]["backend"] for r in measured}
        backend = next((b for b in AUTO_PREFERENCE_ORDER if b in backends), "CPU_ONLY")
    recommended = report.get("hardware", {}).get("recommendedThreads")
    candidates = [
        r
        for r in measured
        if r["config"]["backend"] == backend and (backend != "CPU_ONLY" or r["config"].get("cpuThreads") == recommended)
    ]
    # The default leaves flash attention to the engine (null); sweeps only measure off / on, and both engines'
    # automatic choice is "on" where the backend supports it.
    for preferred in (None, True):
        for run in candidates:
            if run["config"].get("useFlashAttention") is preferred:
                return run
    return candidates[0] if candidates else None


def summarize(report: dict[str, Any]) -> str:
    device = report.get("device", {})
    name = " ".join(
        str(device.get(k)) for k in ("manufacturer", "model", "socModel", "cpuModel") if device.get(k) not in (None, "")
    )
    partial = "" if report.get("complete", True) is not False else " (partial: run cut short)"
    title = f"### {report.get('runId')} — {report.get('platform')} {name}{partial}".rstrip()
    sdk, hardware = report.get("sdk", {}), report.get("hardware", {})
    details = (
        f"Suite `{report.get('suite')}`, runtime {sdk.get('runtimeVersion')}, "
        f"CPU variant `{sdk.get('cpuBackendVariant')}`, {hardware.get('recommendedThreads')} performance threads, "
        f"emulator: {device.get('isEmulator')}, {report.get('durationMs', 0) / 1000:.0f} s."
    )
    columns = [
        "Model",
        "Fastest correct config",
        "Headline",
        "Today's default",
        "Headline",
        "Speed-up",
        "Runs (ok / drift / mismatch / substituted / failed)",
    ]
    header = "| " + " | ".join(columns) + " |"
    lines = [title, "", details, "", header, "| --- " * len(columns) + "|"]
    for result in report.get("results", []):
        model = result.get("model", {})
        engine = model.get("engine", "")
        runs = result.get("runs", [])
        if result.get("status") != "measured":
            lines.append(f"| {model.get('id')} | {result.get('status')}: {result.get('error', '')} | | | | | |")
            continue
        metric, higher_better = HEADLINE[engine]
        ok = [r for r in runs if r.get("status") == "ok" and median(r, metric) is not None]
        counts = (
            sum(r.get("status") == "ok" for r in runs),
            sum(r.get("status") == "drift" for r in runs),
            sum(r.get("status") == "mismatch" for r in runs),
            sum(r.get("status") == "substituted" for r in runs),
            sum(r.get("status") in ("error", "unavailable", "too_slow", "unverified") for r in runs),
        )
        if not ok:
            lines.append(f"| {model.get('id')} | no correct run | | | | | {' / '.join(map(str, counts))} |")
            continue
        best = (max if higher_better else min)(ok, key=lambda r: median(r, metric) or 0.0)
        default = default_run(report, engine, runs)
        best_value = median(best, metric) or 0.0
        default_value = median(default, metric) if default else None
        if default_value:
            speedup = best_value / default_value if higher_better else default_value / best_value
            speedup_text = f"{speedup:.2f}×"
        else:
            speedup_text = "n/a"
        unit = "tok/s" if higher_better else "ms"
        lines.append(
            f"| {model.get('id')} | {describe(best['config'])} | {best_value:.1f} {unit} | "
            f"{describe(default['config']) if default else 'n/a'} | "
            f"{f'{default_value:.1f} {unit}' if default_value else 'n/a'} | {speedup_text} | "
            f"{' / '.join(map(str, counts))} |"
        )
    failures = [
        f"- {res['model']['id']} {describe(r['config'])}: **{r['status']}** {r.get('error') or ''}".rstrip()
        for res in report.get("results", [])
        for r in res.get("runs", [])
        if r.get("status") in ("drift", "mismatch", "substituted", "error", "too_slow", "unverified")
    ]
    if failures:
        lines += ["", "Mismatches and errors:", "", *failures]
    return "\n".join(lines) + "\n"


def read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)

    files = [p for root in args.logs for p in ([root] if root.is_file() else sorted(root.rglob("*"))) if p.is_file()]
    reports, incomplete = extract_reports([read_text(p) for p in files])
    for run_id in incomplete:
        print(f"warning: report {run_id} is incomplete (missing chunks)", file=sys.stderr)
    if not reports:
        print("no complete KGGML_BENCH report found", file=sys.stderr)
        return 1

    summary = "## Kggml device benchmarks\n\n" + "\n".join(summarize(r) for r in reports.values())
    print(summary)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(summary)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for run_id, report in reports.items():
            (args.out / f"{run_id}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(reports)} report(s) to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
