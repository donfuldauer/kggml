"""Rules shared by collect_results.py (per-run summaries) and aggregate_profiles.py (device profiles).

Both judge a benchmark run the same way, from its raw data and never from the status the device wrote:

- verdict(): Accuracy.kt's thresholds (llama: teacher-forced comparison with the CPU reference, #344, by mean KL
  divergence and perplexity change with top-1 agreement as a floor, #347, or by top-1 agreement alone in reports from
  before #347, and repetitions that agree with each other; reports without teacher forcing: matching prefix with the CPU
  reference, and a candidate that keeps going past a reference that stopped early is not OK; whisper: word error rate),
  plus the backend-identity check (a run that ended up on another backend is "substituted").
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
LLAMA_OK_AGREEMENT = 0.9
LLAMA_DRIFT_AGREEMENT = 0.7
LLAMA_OK_KL = 0.02
LLAMA_DRIFT_KL = 0.1
LLAMA_OK_PERPLEXITY_CHANGE = 0.05
LLAMA_DRIFT_PERPLEXITY_CHANGE = 0.25
LLAMA_MIN_SCORED_STEPS = LLAMA_DRIFT_TOKENS
WHISPER_OK_WER = 0.1
WHISPER_DRIFT_WER = 0.25
# ComputeBackend.AUTO_PREFERENCE_ORDER
AUTO_PREFERENCE_ORDER = ["NPU_COREML", "GPU_METAL", "GPU_OPENCL", "GPU_VULKAN", "CPU_ONLY"]
# Where an engine goes when a backend's load-time warm-up fails.
FALLBACK = {"NPU_COREML": "GPU_METAL", "GPU_METAL": "CPU_ONLY", "GPU_OPENCL": "CPU_ONLY", "GPU_VULKAN": "CPU_ONLY"}
# Verdicts from best to worst (Accuracy.kt's worst()).
VERDICT_ORDER = ["ok", "drift", "mismatch"]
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
        return llama_verdict(correctness, ref_tokens)
    wer = correctness.get("wordErrorRate")
    if wer is None:
        return "mismatch"
    return "ok" if wer <= WHISPER_OK_WER else "drift" if wer <= WHISPER_DRIFT_WER else "mismatch"


def prefix_verdict(prefix: int, ref_tokens: int, generated: int) -> str:
    """Accuracy.kt llamaVerdict(): a free-running generation sharing `prefix` leading tokens with a reference.

    A reference that ended early is matched whole, and the candidate must have stopped there too."""
    if prefix >= min(LLAMA_OK_TOKENS, ref_tokens) and (ref_tokens >= LLAMA_OK_TOKENS or generated == ref_tokens):
        return "ok"
    return "drift" if prefix >= min(LLAMA_DRIFT_TOKENS, ref_tokens) else "mismatch"


def teacher_forced_verdict(correctness: dict[str, Any]) -> str | None:
    """Accuracy.kt teacherForcedVerdict(); None when the run was not teacher-forced or too few steps were scored.

    With the distribution measures of #347 (teacherForcedMeanKlDivergence, teacherForcedPerplexityChange) they
    decide and top-1 agreement below LLAMA_DRIFT_AGREEMENT is a mismatch; older reports are judged by top-1 agreement
    alone.
    """
    steps = correctness.get("teacherForcedSteps")
    scored = correctness.get("teacherForcedScoredSteps")
    agreed = correctness.get("teacherForcedAgreedSteps")
    if steps is None or scored is None or agreed is None:
        return None
    if int(steps) == 0:
        return "ok"
    if int(scored) < min(LLAMA_MIN_SCORED_STEPS, int(steps)) or int(scored) == 0:
        return None
    agreement = int(agreed) / int(scored)
    # A candidate that kept going where the reference stopped is never ok.
    missed_end = bool(correctness.get("teacherForcedMissedEnd"))
    if agreement < LLAMA_DRIFT_AGREEMENT:
        return "mismatch"
    kl = correctness.get("teacherForcedMeanKlDivergence")
    if kl is None:
        # A report that has the field but no value measured something non-finite: a failed measure, not an absent one
        # (Accuracy.kt keeps its measures finite, so only a broken writer gets here). Older reports lack the field.
        if (
            "teacherForcedMeanKlDivergence" in correctness
            or correctness.get("teacherForcedPerplexityChange", 0) is None
        ):
            return "mismatch"
        return "ok" if agreement >= LLAMA_OK_AGREEMENT and not missed_end else "drift"
    change = correctness.get("teacherForcedPerplexityChange")
    if change is None and "teacherForcedPerplexityChange" in correctness:
        return "mismatch"  # the field without a value: a failed (non-finite) measure, not an absent one
    change = None if change is None else abs(float(change))
    if float(kl) > LLAMA_DRIFT_KL or (change is not None and change > LLAMA_DRIFT_PERPLEXITY_CHANGE):
        return "mismatch"
    if float(kl) <= LLAMA_OK_KL and (change is None or change <= LLAMA_OK_PERPLEXITY_CHANGE) and not missed_end:
        return "ok"
    return "drift"


def llama_verdict(correctness: dict[str, Any], ref_tokens: int) -> str:
    """Accuracy.kt llamaRunVerdict() over a run's raw correctness data."""
    # The length this run was checked against, when the report records it.
    ref_tokens = int(correctness.get("referenceTokens") or ref_tokens)
    prefix = correctness.get("matchingPrefixTokens")
    if prefix is None:
        return "mismatch"
    # Reports record the worst repetition's tokens; older reports have no candidate length: the reference's then.
    generated = int(correctness.get("generatedTokens", ref_tokens))
    free_run = prefix_verdict(int(prefix), ref_tokens, generated)
    # Teacher forcing decides when the report has it (#344), the free-running prefix check otherwise.
    verdicts = [teacher_forced_verdict(correctness) or free_run]
    # The repetitions against the first one (reports from before #344 checked them only against the reference).
    if (rep_prefix := correctness.get("repetitionMatchingPrefixTokens")) is not None:
        rep_ref = int(correctness.get("repetitionReferenceTokens", ref_tokens))
        verdicts.append(prefix_verdict(int(rep_prefix), rep_ref, int(correctness.get("repetitionTokens", rep_ref))))
    # A scored stop step the candidate missed caps it at drift, even when the free-running check decides.
    if correctness.get("teacherForcedMissedEnd"):
        verdicts.append("drift")
    return max(verdicts, key=VERDICT_ORDER.index)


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
