"""Rules shared by collect_results.py (per-run summaries) and aggregate_profiles.py (device profiles).

Both judge a benchmark run the same way, from its raw data and never from the status the device wrote:

- verdict(): Accuracy.kt's thresholds (llama: matching prefix with the CPU reference, and a candidate that keeps going
  past a reference that stopped early is not OK; whisper: word error rate), plus the backend-identity check (a run that
  ended up on another backend is "substituted").
- default_config(): the configuration BackendConfig.DEFAULT resolves to on the device, the way the engines resolve it:
  AUTO over the device's available backends (on Android both whisper and llama choose the CPU: WhisperAutoPolicy /
  LlamaAutoPolicy), then the engines' fallback chain when the chosen backend's load-time warm-up fails (Core ML ->
  Metal -> CPU; Metal, OpenCL, Vulkan -> CPU), the performance-core thread count, and flash attention left to the
  engine (measured as `null` where the suite does not sweep it, as `true` where it does: both engines' automatic
  choice).
"""

from __future__ import annotations

from typing import Any

# Accuracy.kt
LLAMA_OK_TOKENS = 32
LLAMA_DRIFT_TOKENS = 8
WHISPER_OK_WER = 0.1
WHISPER_DRIFT_WER = 0.25
# ComputeBackend.AUTO_PREFERENCE_ORDER
AUTO_PREFERENCE_ORDER = ["NPU_COREML", "GPU_METAL", "GPU_OPENCL", "GPU_VULKAN", "CPU_ONLY"]
# Where an engine goes when a backend's load-time warm-up fails.
FALLBACK = {"NPU_COREML": "GPU_METAL", "GPU_METAL": "CPU_ONLY", "GPU_OPENCL": "CPU_ONLY", "GPU_VULKAN": "CPU_ONLY"}
# Statuses of a run that has no usable measurement or could not be checked.
FAILED = ("unavailable", "error", "too_slow", "unverified")

Config = tuple[str, int, bool | None]  # backend, cpuThreads (-1 = auto), useFlashAttention


def config_of(run: dict[str, Any]) -> Config:
    c = run["config"]
    return (c["backend"], int(c["cpuThreads"]), c.get("useFlashAttention"))


def metric(engine: str, run: dict[str, Any] | None) -> float | None:
    """Higher is better: generation tokens/s for llama, transcriptions/s for whisper; None without a measurement."""
    metrics = (run or {}).get("metrics", {})
    if engine == "LLAMA":
        value = metrics.get("generationTokensPerSecond", {}).get("median")
        return float(value) if value else None
    ms = metrics.get("transcribeMs", {}).get("median")
    return 1000.0 / float(ms) if ms else None


def reference_run(result: dict[str, Any]) -> dict[str, Any] | None:
    """A result's CPU reference run, if it has a usable one: a reference must agree with itself (status ok)."""
    reference = next((r for r in result.get("runs", []) if r.get("correctness", {}).get("isReference")), None)
    return reference if reference is not None and reference.get("status") == "ok" else None


def reference_tokens(result: dict[str, Any]) -> int:
    """The length of a llama result's CPU reference output (LLAMA_OK_TOKENS when unknown).

    `referenceTokens` is the reference's own (first repetition's) length; `generatedTokens`, a run's worst
    repetition's length, is used only for older reports that lack the former."""
    correctness = (reference_run(result) or {}).get("correctness", {})
    return int(correctness.get("referenceTokens") or correctness.get("generatedTokens") or LLAMA_OK_TOKENS)


def verdict(engine: str, run: dict[str, Any] | None, ref_tokens: int) -> str:
    """ok, drift, mismatch, substituted, not-measured, or the run's failure status."""
    if run is None:
        return "not-measured"
    if run.get("status") in FAILED:
        return str(run["status"])
    if run.get("activeBackend") != run["config"]["backend"]:
        return "substituted"
    correctness = run.get("correctness", {})
    if engine == "LLAMA":
        # The length this run was checked against, when the report records it.
        ref_tokens = int(correctness.get("referenceTokens") or ref_tokens)
        prefix = correctness.get("matchingPrefixTokens")
        if prefix is None:
            return "mismatch"
        # A reference that ended early is matched whole, and the candidate must have stopped there too. (Reports record
        # the worst repetition's tokens; older reports have no candidate length: the reference's then.)
        generated = int(correctness.get("generatedTokens", ref_tokens))
        if prefix >= min(LLAMA_OK_TOKENS, ref_tokens) and (ref_tokens >= LLAMA_OK_TOKENS or generated == ref_tokens):
            return "ok"
        return "drift" if prefix >= min(LLAMA_DRIFT_TOKENS, ref_tokens) else "mismatch"
    wer = correctness.get("wordErrorRate")
    if wer is None:
        return "mismatch"
    return "ok" if wer <= WHISPER_OK_WER else "drift" if wer <= WHISPER_DRIFT_WER else "mismatch"


def default_config(report: dict[str, Any], engine: str, runs: dict[Config, dict[str, Any]]) -> Config | None:
    """The measured configuration BackendConfig.DEFAULT resolves to on this device (see the module docstring)."""
    if report.get("platform") == "android":
        backend: str | None = "CPU_ONLY"  # WhisperAutoPolicy.CPU / LlamaAutoPolicy.CPU
    else:
        available = {b["backend"] for b in report.get("hardware", {}).get("backends", []) if b.get("available")}
        available.add("CPU_ONLY")
        if engine == "WHISPER":
            available.discard("NPU_COREML")  # needs a Core ML encoder next to the model
        backend = next(b for b in AUTO_PREFERENCE_ORDER if b in available)
    threads = int(report.get("hardware", {}).get("recommendedThreads", -1))
    while backend is not None:
        measured = [
            runs[config]
            for flash in (None, True)
            if (config := (backend, threads if backend == "CPU_ONLY" else -1, flash)) in runs
        ]
        run = measured[0] if measured else None
        if run is not None and run.get("status") != "unavailable":
            return config_of(run)
        # Not measured, or the warm-up failed: the engine falls back.
        backend = FALLBACK.get(backend)
    return None
