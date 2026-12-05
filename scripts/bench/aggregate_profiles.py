#!/usr/bin/env python3
"""Turns device benchmark reports into Kggml's per-device profiles.

Reads :kggml-benchmark reports (JSON files, logs or directories; see collect_results.py), and for every real device
and engine decides whether the SDK's automatic choice (BackendConfig.DEFAULT) should be replaced:

- Every run's verdict is recomputed from its raw data (the thresholds of Accuracy.kt), never taken from its status.
- A configuration is eligible only if it ran on the requested backend and was correct (OK) for every model of the
  engine measured on the device.
- Today's default is worked out the way the SDK resolves it: AUTO_PREFERENCE_ORDER over the device's available backends
  (whisper on Android: CPU), a GPU whose load-time warm-up fails falls back to the CPU, the performance-core thread
  count, and each engine's flash attention default.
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
from collect_results import extract_reports  # noqa: E402  # sibling script, imported after the path setup

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = REPO_ROOT / "kggml-runtime/profiles/device-profiles.json"
DEFAULT_KOTLIN = REPO_ROOT / "kggml-runtime/src/commonMain/kotlin/com/donfuldauer/kggml/runtime/DeviceProfileTable.kt"

# Accuracy.kt
LLAMA_OK_TOKENS = 32
LLAMA_DRIFT_TOKENS = 8
WHISPER_OK_WER = 0.1
WHISPER_DRIFT_WER = 0.25
# A profile replaces a correct default only for a clear gain.
MIN_SPEEDUP = 1.10
# ComputeBackend.AUTO_PREFERENCE_ORDER
AUTO_PREFERENCE_ORDER = ["NPU_COREML", "GPU_METAL", "GPU_OPENCL", "GPU_VULKAN", "CPU_ONLY"]
SUITE_RANK = {"smoke": 0, "standard": 1, "full": 2}
ENGINES = {"WHISPER": "whisper", "LLAMA": "llama"}
FAILED = ("unavailable", "error", "too_slow", "unverified")

Config = tuple[str, int, bool | None]  # backend, cpuThreads (-1 = auto), useFlashAttention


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


def config_of(run: dict[str, Any]) -> Config:
    c = run["config"]
    return (c["backend"], int(c["cpuThreads"]), c.get("useFlashAttention"))


def metric(engine: str, run: dict[str, Any]) -> float | None:
    """Higher is better: generation tokens/s for llama, transcriptions/s for whisper."""
    metrics = run.get("metrics", {})
    if engine == "LLAMA":
        value = metrics.get("generationTokensPerSecond", {}).get("median")
        return float(value) if value else None
    ms = metrics.get("transcribeMs", {}).get("median")
    return 1000.0 / float(ms) if ms else None


def verdict(engine: str, run: dict[str, Any] | None, reference_tokens: int) -> str:
    """Accuracy.kt's verdict recomputed from the raw data: ok, drift, mismatch, substituted, or the failure status."""
    if run is None:
        return "not-measured"
    if run.get("status") in FAILED:
        return str(run["status"])
    if run.get("activeBackend") != run["config"]["backend"]:
        return "substituted"
    correctness = run.get("correctness", {})
    if engine == "LLAMA":
        prefix = correctness.get("matchingPrefixTokens")
        if prefix is None:
            return "mismatch"
        # A reference that ended early is matched whole, and the candidate must have stopped there too. (Reports record
        # the worst repetition's tokens; older reports have no candidate length: the reference's then.)
        generated = int(correctness.get("generatedTokens", reference_tokens))
        if prefix >= min(LLAMA_OK_TOKENS, reference_tokens) and (
            reference_tokens >= LLAMA_OK_TOKENS or generated == reference_tokens
        ):
            return "ok"
        return "drift" if prefix >= min(LLAMA_DRIFT_TOKENS, reference_tokens) else "mismatch"
    wer = correctness.get("wordErrorRate")
    if wer is None:
        return "mismatch"
    return "ok" if wer <= WHISPER_OK_WER else "drift" if wer <= WHISPER_DRIFT_WER else "mismatch"


def is_correct(engine: str, run: dict[str, Any], reference_tokens: int) -> bool:
    """Accuracy.kt's OK verdict from the raw correctness data, on the requested backend only."""
    return verdict(engine, run, reference_tokens) == "ok"


def default_config(report: dict[str, Any], engine: str, runs: dict[Config, dict[str, Any]]) -> Config | None:
    """The measured configuration BackendConfig.DEFAULT resolves to on this device (see the module docstring)."""
    available = {b["backend"] for b in report.get("hardware", {}).get("backends", []) if b.get("available")}
    available.add("CPU_ONLY")
    if engine == "WHISPER":
        available.discard("NPU_COREML")  # needs a Core ML encoder next to the model
    order = ["CPU_ONLY"] if engine == "WHISPER" and report.get("platform") == "android" else AUTO_PREFERENCE_ORDER
    threads = int(report.get("hardware", {}).get("recommendedThreads", -1))
    # llama.cpp's automatic flash attention is on wherever supported, whisper's default is on: both measure as `true`.
    for backend in [b for b in order if b in available] + ["CPU_ONLY"]:
        config: Config = (backend, threads if backend == "CPU_ONLY" else -1, True)
        run = runs.get(config)
        if run is None:
            continue
        if run.get("status") == "unavailable":
            continue  # the load-time warm-up failed: the engine falls back to the next backend (the CPU)
        return config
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


def decide(engine: str, models: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any] | None:
    per_model: list[tuple[str, dict[Config, dict[str, Any]], set[Config], Config | None]] = []
    default_verdicts: dict[str, str] = {}
    for report, result in models:
        runs = {config_of(run): run for run in result.get("runs", [])}
        reference = next((r for r in result.get("runs", []) if r.get("correctness", {}).get("isReference")), None)
        reference_tokens = int((reference or {}).get("correctness", {}).get("generatedTokens", LLAMA_OK_TOKENS))
        correct = {config for config, run in runs.items() if is_correct(engine, run, reference_tokens)}
        default = default_config(report, engine, runs)
        default_verdicts[result["model"]["id"]] = verdict(
            engine, runs.get(default) if default else None, reference_tokens
        )
        per_model.append((result["model"]["id"], runs, correct, default))

    eligible = set.intersection(*(correct for _, _, correct, _ in per_model))
    if not eligible:
        return None

    def speedup(config: Config) -> float:
        """Geometric mean, over the models, of the config's metric relative to the default's (or the reference's)."""
        ratios = []
        for _, runs, _, default in per_model:
            base = metric(engine, runs[default]) if default in runs else None
            value = metric(engine, runs[config])
            if base and value:
                ratios.append(value / base)
        return math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else 0.0

    best = max(sorted(eligible, key=str), key=speedup)
    default_correct = all(default in correct for _, _, correct, default in per_model if default is not None)
    gain = speedup(best)
    if default_correct and (gain < MIN_SPEEDUP or all(best == default for *_, default in per_model)):
        return None
    backend, threads, flash = best
    return {
        "backend": backend,
        "cpuThreads": threads if backend == "CPU_ONLY" and threads > 0 else None,
        "useFlashAttention": flash,
        # "default-not-ok": today's default gave wrong, drifting, too slow or failed runs for some model.
        "reason": "default-not-ok" if not default_correct else "faster",
        "speedupOverDefault": round(gain, 2),
        "models": [model for model, *_ in per_model],
        "defaultVerdicts": dict(sorted(default_verdicts.items())),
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
    found, _ = extract_reports([p.read_bytes().decode("utf-8", errors="replace") for p in files])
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
