#!/usr/bin/env python3
"""Turns device benchmark reports into Kggml's per-device profiles.

Reads :kggml-benchmark reports (JSON files, logs or directories; see collect_results.py), and for every real device
and engine decides whether the SDK's automatic choice (BackendConfig.DEFAULT) should be replaced:

- Every run's verdict is recomputed from its raw data (the thresholds of Accuracy.kt), never taken from its status.
- A configuration is eligible only if it ran on the requested backend and was correct (OK) for every model of the
  engine measured on the device.
- Today's default is worked out the way the SDK resolves it (bench_rules.default_config): AUTO over the device's
  available backends (on Android the CPU for both engines), the engines' fallback chain when a backend's warm-up fails,
  the performance-core thread count, and each engine's flash attention default.
- An entry is written when the default gives wrong output for some model (the best eligible configuration replaces it,
  even if slower), or when the best eligible configuration is at least MIN_SPEEDUP faster (geometric mean over models).

Usage: scripts/bench/aggregate_profiles.py [--json PATH] [--kotlin PATH] [--check] REPORTS [REPORTS ...]
  --json    the profiles' source of truth (default kggml-runtime/profiles/device-profiles.json)
  --kotlin  the generated table (default kggml-runtime/src/commonMain/.../DeviceProfileTable.kt)
  --check   do not write: exit 1 when either file differs from what the reports produce
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_rules import (  # noqa: E402  # sibling scripts, imported after the path setup
    Config,
    config_of,
    default_config,
    metric,
    reference_run,
    reference_tokens,
    verdict,
)
from collect_results import extract_reports  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = REPO_ROOT / "kggml-runtime/profiles/device-profiles.json"
DEFAULT_KOTLIN = REPO_ROOT / "kggml-runtime/src/commonMain/kotlin/com/donfuldauer/kggml/runtime/DeviceProfileTable.kt"

# A profile replaces a correct default only for a clear gain.
MIN_SPEEDUP = 1.10
SUITE_RANK = {"smoke": 0, "standard": 1, "full": 2}
ENGINES = {"WHISPER": "whisper", "LLAMA": "llama"}


def device_key(report: dict[str, Any]) -> str | None:
    """The DeviceProfiles key of a report's device (platformDeviceKeys), or None for emulators and desktops."""
    device = report.get("device", {})
    if device.get("isEmulator"):
        return None
    if report.get("platform") == "android":
        if device.get("socModel"):
            return f"android:soc:{device['socModel']}"
        return f"android:board:{device['board']}" if device.get("board") else None
    if report.get("platform") == "ios" and device.get("machine"):
        return f"apple:machine:{device['machine']}"
    return None


def aggregate(reports: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    # Per device and model, the result from the most complete report (full > standard > smoke, then the newest).
    best: dict[tuple[str, str], tuple[tuple[int, int], dict[str, Any], dict[str, Any]]] = {}
    for report in reports:
        key = device_key(report)
        if key is None:
            continue
        rank = (SUITE_RANK.get(report.get("suite", ""), -1), int(report.get("startedAt", 0)))
        for result in report.get("results", []):
            if result.get("status") != "measured":
                continue
            model_key = (key, result["model"]["id"])
            if model_key not in best or rank > best[model_key][0]:
                best[model_key] = (rank, report, result)

    profiles: dict[str, dict[str, dict[str, Any]]] = {}
    for key in sorted({k for k, _ in best}):
        for engine, engine_key in ENGINES.items():
            models = [
                (report, result)
                for (k, _), (_, report, result) in sorted(best.items())
                if k == key and result["model"]["engine"] == engine
            ]
            if not models:
                continue
            entry = decide(engine, models)
            if entry is not None:
                profiles.setdefault(key, {})[engine_key] = entry
    return profiles


# What a profile entry records about the runs it came from (report field paths); see measured_with().
PROVENANCE = {
    "kggmlVersion": ("sdk", "runtimeVersion"),
    "ggmlCommit": ("sdk", "ggmlCommit"),
    "llamaCppCommit": ("sdk", "llamaCppCommit"),
    "whisperCppCommit": ("sdk", "whisperCppCommit"),
    "cpuBackendVariant": ("sdk", "cpuBackendVariant"),
    "manufacturer": ("device", "manufacturer"),
    "model": ("device", "model"),
    "osVersion": ("device", "osVersion"),
    "gpu": ("device", "gpuRenderer"),
}
ENGINE_COMMIT = {"WHISPER": "whisperCppCommit", "LLAMA": "llamaCppCommit"}


def measured_with(engine: str, reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Where an entry's numbers come from: the runs, the Kggml version and upstream pins, and the device as measured.

    A field the reports disagree on lists every value; a field no report has (older reports lack the engines' pins
    and the GPU) is left out, so a reader sees what is known rather than a guess."""
    out: dict[str, Any] = {
        "runIds": sorted({r["runId"] for r in reports}),
        "suites": sorted({r.get("suite", "") for r in reports}),
    }
    other_commit = {c for e, c in ENGINE_COMMIT.items() if e != engine}
    for name, (section, field) in PROVENANCE.items():
        if name in other_commit:
            continue
        values = sorted({str(v) for r in reports if (v := r.get(section, {}).get(field)) not in (None, "")})
        if name == "gpu" and not values:
            values = sorted({str(v) for r in reports if (v := r.get("device", {}).get("gpuName")) not in (None, "")})
        if values:
            out[name] = values[0] if len(values) == 1 else values
    return out


def decide(engine: str, models: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any] | None:
    # Per model: id, runs by config, the correct configs, today's default, the reference run.
    per_model: list[tuple[str, dict[Config, dict[str, Any]], set[Config], Config | None, dict[str, Any] | None]] = []
    default_verdicts: dict[str, str] = {}
    for report, result in models:
        runs = {config_of(run): run for run in result.get("runs", [])}
        ref_tokens = reference_tokens(result)
        reference = reference_run(result)
        # Without a usable CPU reference (missing, or disagreeing with itself) nothing for this model is verified.
        correct = (
            {config for config, run in runs.items() if verdict(engine, run, ref_tokens) == "ok"} if reference else set()
        )
        default = default_config(report, engine, runs)
        default_verdicts[result["model"]["id"]] = verdict(engine, runs.get(default) if default else None, ref_tokens)
        per_model.append((result["model"]["id"], runs, correct, default, reference))

    eligible = set.intersection(*(correct for _, _, correct, _, _ in per_model))
    if not eligible:
        return None

    def geometric_mean(ratios: list[float]) -> float | None:
        return math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None

    def score(config: Config) -> float:
        """Ranking: the config's metric relative to the default's, or to the CPU reference's where the default has none
        (it failed or was too slow), so a failed default never erases the ranking."""
        ratios = []
        for _, runs, _, default, reference in per_model:
            base = metric(engine, runs.get(default) if default else None) or metric(engine, reference)
            value = metric(engine, runs[config])
            if base and value:
                ratios.append(value / base)
        return geometric_mean(ratios) or 0.0

    def speedup(config: Config) -> float | None:
        """Geometric mean over the models whose default was measured; None when none was."""
        ratios = []
        for _, runs, _, default, _ in per_model:
            base = metric(engine, runs.get(default) if default else None)
            value = metric(engine, runs[config])
            if base and value:
                ratios.append(value / base)
        return geometric_mean(ratios)

    best = max(sorted(eligible, key=str), key=score)
    default_correct = all(default in correct for _, _, correct, default, _ in per_model)
    gain = speedup(best)
    if default_correct and ((gain or 0.0) < MIN_SPEEDUP or all(best == default for *_, default, _ in per_model)):
        return None
    backend, threads, flash = best
    return {
        "backend": backend,
        "cpuThreads": threads if backend == "CPU_ONLY" and threads > 0 else None,
        "useFlashAttention": flash,
        # "default-not-ok": today's default gave wrong, drifting, too slow, failed or no runs for some model.
        "reason": "default-not-ok" if not default_correct else "faster",
        "speedupOverDefault": round(gain, 2) if gain is not None else None,
        "models": [model for model, *_ in per_model],
        "defaultVerdicts": dict(sorted(default_verdicts.items())),
        "measuredWith": measured_with(engine, [report for report, _ in models]),
    }


def kotlin_table(profiles: dict[str, dict[str, dict[str, Any]]]) -> str:
    def literal(value: Any) -> str:
        return "null" if value is None else str(value).lower() if isinstance(value, bool) else str(value)

    lines = [
        "package com.donfuldauer.kggml.runtime",
        "",
        "import com.donfuldauer.kggml.core.ComputeBackend",
        "import com.donfuldauer.kggml.core.DeviceTuning",
        "",
        "// GENERATED by scripts/bench/aggregate_profiles.py from kggml-benchmark/results: do not edit. The source of",
        "// truth is kggml-runtime/profiles/device-profiles.json; regenerate both with the script.",
        "",
        "/** Measured per-device tunings: device key ([platformDeviceKeys]) -> engine key -> tuning. */",
        "internal object DeviceProfileTable {",
        "    val entries: Map<String, Map<String, DeviceTuning>> = mapOf(",
    ]
    for key, engines in sorted(profiles.items()):
        lines.append(f'        "{key}" to mapOf(')
        for engine, entry in sorted(engines.items()):
            lines += [
                f'            "{engine}" to DeviceTuning(',
                f"                backend = ComputeBackend.{entry['backend']},",
                f"                cpuThreads = {literal(entry['cpuThreads'])},",
                f"                useFlashAttention = {literal(entry['useFlashAttention'])},",
                f'                source = "{key}",',
                "            ),",
            ]
        lines.append("        ),")
    lines += ["    )", "}", ""]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--kotlin", type=Path, default=DEFAULT_KOTLIN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    files = [p for root in args.reports for p in ([root] if root.is_file() else sorted(root.rglob("*"))) if p.is_file()]
    found, incomplete = extract_reports([p.read_bytes().decode("utf-8", errors="replace") for p in files])
    for run_id in incomplete:
        print(f"warning: report {run_id} is incomplete (missing or damaged chunks)", file=sys.stderr)
    profiles = aggregate(list(found.values()))
    document = {
        "schema": 1,
        "generatedBy": "scripts/bench/aggregate_profiles.py",
        "minSpeedup": MIN_SPEEDUP,
        "profiles": profiles,
    }
    outputs = {args.json: json.dumps(document, indent=2) + "\n", args.kotlin: kotlin_table(profiles)}

    if args.check:
        stale = [str(p) for p, text in outputs.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
        for path in stale:
            print(f"out of date: {path} (run scripts/bench/aggregate_profiles.py)", file=sys.stderr)
        return 1 if stale else 0
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for key, engines in sorted(profiles.items()):
        for engine, entry in sorted(engines.items()):
            print(
                f"{key} {engine}: {entry['backend']} threads={entry['cpuThreads']} fa={entry['useFlashAttention']} "
                f"({entry['reason']}, {entry['speedupOverDefault']}x; default: {entry['defaultVerdicts']})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
