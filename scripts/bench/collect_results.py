#!/usr/bin/env python3
"""Reassembles kggml benchmark reports from logs and summarizes them.

The benchmark harness (:kggml-benchmark) prints each report as ``KGGML_BENCH|<runId>|<i>|<n>|<base64>`` lines, so a
report can be recovered from any log that captured them: Gradle test output (JVM, iOS simulator), ``adb logcat``
(emulators), Sauce Labs device logs and JUnit XML. Text before the marker on a line (log prefixes) is ignored.

Usage: scripts/bench/collect_results.py [--out DIR] [--summary FILE] LOG [LOG ...]
  --out DIR       write every complete report to DIR/<runId>.json
  --summary FILE  also write the Markdown summary to FILE (replaced on every run)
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_rules import config_of, default_config, reference_tokens, verdict  # noqa: E402  # sibling script

LINE = re.compile(r"KGGML_BENCH\|([^|\s]+)\|(\d+)\|(\d+)\|([A-Za-z0-9+/=]*)")
JSON_LINE = re.compile(r"KGGML_BENCH_JSON (\{.*\})")

# The headline metric per engine and whether larger is better.
HEADLINE = {
    "WHISPER": ("transcribeMs", False),
    "LLAMA": ("generationTokensPerSecond", True),
}


def extract_reports(texts: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Returns the complete reports by run id, and the run ids whose chunks are incomplete or damaged.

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
        try:
            report = json.loads(base64.b64decode(payload).decode("utf-8"))
        except ValueError:  # a damaged line: binascii.Error, UnicodeDecodeError or JSONDecodeError
            report = None
        if not isinstance(report, dict):
            incomplete.append(emission_id)
            continue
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
    """The run of what BackendConfig.DEFAULT resolves to on this device (bench_rules.default_config), whatever its
    status: a default that failed or was too slow is shown as such, never replaced by another configuration."""
    by_config = {config_of(r): r for r in runs}
    config = default_config(report, engine, by_config)
    return by_config.get(config) if config else None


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
        # Verdicts recomputed from the raw data and the backend identity, as the aggregator does.
        ref_tokens = reference_tokens(result)
        verdicts = [verdict(engine, r, ref_tokens) for r in runs]
        ok = [r for r, v in zip(runs, verdicts, strict=True) if v == "ok" and median(r, metric) is not None]
        counts = (
            verdicts.count("ok"),
            verdicts.count("drift"),
            verdicts.count("mismatch"),
            verdicts.count("substituted"),
            len(verdicts) - sum(verdicts.count(v) for v in ("ok", "drift", "mismatch", "substituted")),
        )
        if not ok:
            lines.append(f"| {model.get('id')} | no correct run | | | | | {' / '.join(map(str, counts))} |")
            continue
        best = (max if higher_better else min)(ok, key=lambda r: median(r, metric) or 0.0)
        default = default_run(report, engine, runs)
        default_status = verdict(engine, default, ref_tokens) if default else "not measured"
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
            f"{describe(default['config']) + f' ({default_status})' if default else 'n/a'} | "
            f"{f'{default_value:.1f} {unit}' if default_value else 'n/a'} | {speedup_text} | "
            f"{' / '.join(map(str, counts))} |"
        )
    failures = [
        f"- {res['model']['id']} {describe(r['config'])}: **{v}**{agreement(r)} {r.get('error') or ''}".rstrip()
        for res in report.get("results", [])
        for r in res.get("runs", [])
        if (v := verdict(res["model"]["engine"], r, reference_tokens(res))) not in ("ok", "unavailable")
    ]
    if failures:
        lines += ["", "Mismatches and errors:", "", *failures]
    return "\n".join(lines) + "\n"


def agreement(run: dict[str, Any]) -> str:
    """A llama run's teacher-forced comparison with the reference (#344, #347), e.g. " (teacher-forced 31/32 agree,
    split at steps 2; KL 0.0031 mean, 0.0712 max at step 2; perplexity +0.8 %)", or "" without one."""
    c = run.get("correctness", {})
    agreed, scored = c.get("teacherForcedAgreedSteps"), c.get("teacherForcedScoredSteps")
    if agreed is None or not scored:
        return ""
    split = ", ".join(str(step) for step in (c.get("teacherForcedDisagreements") or [])[:8])
    text = f"teacher-forced {agreed}/{scored} agree{f', split at steps {split}' if split else ''}"
    if (kl := c.get("teacherForcedMeanKlDivergence")) is not None:
        text += f"; KL {float(kl):.4f} mean"
        if (kl_max := c.get("teacherForcedMaxKlDivergence")) is not None:
            text += f", {float(kl_max):.4f} max at step {c.get('teacherForcedMaxKlDivergenceStep')}"
    if (change := c.get("teacherForcedPerplexityChange")) is not None:
        text += f"; perplexity {float(change) * 100:+.1f} %"
    return f" ({text})"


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
        print(f"warning: report {run_id} is incomplete (missing or damaged chunks)", file=sys.stderr)
    if not reports:
        print("no complete KGGML_BENCH report found", file=sys.stderr)
        return 1

    summary = "## Kggml device benchmarks\n\n" + "\n".join(summarize(r) for r in reports.values())
    print(summary)
    if args.summary:
        args.summary.write_text(summary, encoding="utf-8")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for run_id, report in reports.items():
            (args.out / f"{run_id}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(reports)} report(s) to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
