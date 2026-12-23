#!/usr/bin/env bash
# Tests for scripts/bench/aggregate_profiles.py: the committed device profiles match the committed benchmark results,
# the real devices' decisions are the expected ones, and synthetic reports exercise each decision rule (a correct
# default kept unless a configuration is >= 10 % faster, a wrong default replaced even by a slower configuration,
# configurations wrong for any model never chosen, a substituted or unverified run never credited, a candidate longer
# than a reference that stopped early never correct, emulators ignored).
#
# Usage: scripts/tests/test-aggregate-profiles.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AGGREGATE="${REPO_ROOT}/scripts/bench/aggregate_profiles.py"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

passed=0
failed=0
ok() {
  echo "  ok   $1"
  passed=$((passed + 1))
}
fail() {
  echo "  FAIL $1"
  failed=$((failed + 1))
}

# 1. The committed profile files are what the committed results produce.
if python3 "${AGGREGATE}" --check "${REPO_ROOT}/kggml-benchmark/results"; then
  ok "committed device-profiles.json and DeviceProfileTable.kt match kggml-benchmark/results"
else
  fail "committed profiles are out of date (run scripts/bench/aggregate_profiles.py kggml-benchmark/results)"
fi

# 2. The real devices' decisions.
python3 "${AGGREGATE}" --json "${WORK}/real.json" --kotlin "${WORK}/real.kt" "${REPO_ROOT}/kggml-benchmark/results" >/dev/null
expect() { # <json> <python expression over `p` (the profiles map)> <description>
  if python3 -c "import json,sys; p=json.load(open(sys.argv[1]))['profiles']; sys.exit(0 if ($2) else 1)" "$1"; then
    ok "$3"
  else
    fail "$3"
  fi
}
expect "${WORK}/real.json" \
  "(p['android:soc:SM8450']['llama']['backend'], p['android:soc:SM8450']['llama']['cpuThreads'], p['android:soc:SM8450']['llama']['useFlashAttention']) == ('CPU_ONLY', 4, False)" \
  "Galaxy S22+ (SM8450) llama: CPU, 4 threads, flash attention off (the CPU default with flash attention is wrong, #311)"
expect "${WORK}/real.json" \
  "(p['apple:machine:iPhone14,5']['llama']['backend'], p['apple:machine:iPhone14,5']['llama']['cpuThreads']) == ('CPU_ONLY', 2)" \
  "iPhone 13 llama: CPU, 2 threads (Metal default drifts for Qwen Q4_K_M)"
expect "${WORK}/real.json" \
  "(lambda m: m['runIds'] == ['android-1796495811847-903619'] and m['kggmlVersion'] == '0.2.0' and m['ggmlCommit'].startswith('bb877c0') and m['model'] == 'SM-S906U1' and 'whisperCppCommit' not in m)(p['android:soc:SM8450']['llama']['measuredWith'])" \
  "an entry records what it measured: run ids, Kggml version, ggml pin, device (never the other engine's pin)"
expect "${WORK}/real.json" "all('whisper' not in e for e in p.values())" \
  "no whisper entries: today's default is already the best correct choice on both phones"

# 3. Synthetic reports, one per rule.
python3 - "${WORK}" <<'PY'
import json, sys
from pathlib import Path

work = Path(sys.argv[1])


def run(backend, threads, fa, tps, prefix=128, status=None, active=None, reference=False, generated=128, ref_len=None,
        extra=None):
    return {
        "config": {"backend": backend, "gpuLayers": -1 if backend != "CPU_ONLY" else 0, "cpuThreads": threads,
                   "useFlashAttention": fa},
        "status": status or "ok",
        "activeBackend": active or backend,
        "metrics": {"generationTokensPerSecond": {"median": tps}},
        "correctness": {"isReference": reference, "generatedTokens": generated, "matchingPrefixTokens": prefix,
                        **({"referenceTokens": ref_len} if ref_len is not None else {}), **(extra or {})},
    }


def forced(agreed, steps=128, scored=None, rep_prefix=128):
    """Teacher-forced correctness fields (#344): `agreed` of `scored` (default: all) steps, repetitions agreeing."""
    scored = steps if scored is None else scored
    return {"teacherForcedSteps": steps, "teacherForcedScoredSteps": scored, "teacherForcedAgreedSteps": agreed,
            "repetitionReferenceTokens": 128, "repetitionTokens": 128, "repetitionMatchingPrefixTokens": rep_prefix}


def report(name, machine, runs_by_model, emulator=False, gpu="GPU_METAL", platform="ios"):
    """An iPhone report (AUTO = Metal) by default; platform="android" for an Android one (AUTO = CPU for llama)."""
    results = [{"model": {"id": m, "engine": "LLAMA"}, "status": "measured", "runs": runs}
               for m, runs in runs_by_model.items()]
    doc = {
        "schema": 1, "runId": name, "suite": "standard", "platform": platform, "startedAt": 1, "complete": True,
        "device": {"machine": machine, "socModel": machine, "isEmulator": emulator},
        "hardware": {"recommendedThreads": 4, "backends": [{"backend": gpu, "available": True}]},
        "results": results,
    }
    (work / f"{name}.json").write_text(json.dumps(doc))


ref = lambda tps=100: run("CPU_ONLY", 4, False, tps, reference=True)  # noqa: E731
# Default (Metal, FA on) correct, CPU only 5 % faster: no entry.
report("keep", "SOC_KEEP", {"m1": [ref(105), run("CPU_ONLY", 4, True, 105), run("GPU_METAL", -1, True, 100)]})
# Default correct, CPU 50 % faster: entry, reason "faster".
report("faster", "SOC_FAST", {"m1": [ref(150), run("CPU_ONLY", 4, True, 150), run("GPU_METAL", -1, True, 100)]})
# Default wrong for one model: replaced by a slower correct configuration.
report("wrong", "SOC_WRONG", {
    "m1": [ref(50), run("CPU_ONLY", 4, True, 50), run("GPU_METAL", -1, True, 100)],
    "m2": [ref(50), run("CPU_ONLY", 4, True, 50), run("GPU_METAL", -1, True, 100, prefix=1, status="mismatch")],
})
# The fastest configuration is wrong for one model, and a substituted run is fastest of all: neither is chosen.
report("exclude", "SOC_EXCL", {
    "m1": [ref(100), run("CPU_ONLY", 4, True, 300, prefix=2, status="mismatch"), run("CPU_ONLY", 2, False, 150),
           run("GPU_METAL", -1, True, 400, active="CPU_ONLY", status="substituted"),
           run("GPU_METAL", -1, False, 100)],
    "m2": [ref(100), run("CPU_ONLY", 4, True, 300), run("CPU_ONLY", 2, False, 150),
           run("GPU_METAL", -1, True, 400, active="CPU_ONLY", status="substituted"),
           run("GPU_METAL", -1, False, 100)],
})
# A run without a CPU reference (unverified), and one that kept generating past a reference that stopped after 10
# tokens, are never chosen even when fastest.
report("unverified", "SOC_UNVER", {
    "m1": [run("CPU_ONLY", 4, False, 100, reference=True, generated=10), run("CPU_ONLY", 4, True, 400, status="unverified"),
           run("CPU_ONLY", 2, True, 300, prefix=10), run("CPU_ONLY", 2, False, 150, prefix=10, generated=10),
           run("GPU_METAL", -1, True, 100, prefix=10, generated=10)],
})
# Android: AUTO is the CPU for llama (LlamaAutoPolicy.CPU) even with a GPU available, so the CPU with the
# performance-core threads and flash attention on is the default; a 2x faster Vulkan run is still an entry ("faster").
report("android", "SOC_ANDROID", {"m1": [ref(100), run("CPU_ONLY", 4, True, 100), run("GPU_VULKAN", -1, True, 200)]},
       gpu="GPU_VULKAN", platform="android")
# Metal's warm-up failed (unavailable): the engine falls back to the CPU, which is then the default.
report("fallback", "SOC_FALLBACK", {"m1": [ref(100), run("CPU_ONLY", 4, True, 100),
                                          run("GPU_METAL", -1, True, 0, status="unavailable"), run("CPU_ONLY", 2, True, 105)]})
# The default ran too slow (no metric): candidates are still ranked by speed (relative to the reference), never by
# name, and the speed-up over the default is unknown.
report("slowdefault", "SOC_SLOW", {"m1": [run("CPU_ONLY", 1, False, 30, reference=True), run("CPU_ONLY", 2, False, 50), run("CPU_ONLY", 4, False, 100),
                                         {**run("GPU_METAL", -1, True, 0, status="too_slow"), "metrics": {}}]})
# A smoke suite measures flash attention as null (left to the engine): that run is the default.
report("smoke", "SOC_SMOKE", {"m1": [run("CPU_ONLY", 4, None, 100, reference=True), run("GPU_METAL", -1, None, 30)]})
# A run is judged against the reference length it records (referenceTokens), never a run's worst-repetition length:
# a 10-token output that matches a 128-token reference's first 10 tokens is drift, so only CPU 4 threads FA off is
# correct, a 1.5x gain over the Metal default.
report("reflen", "SOC_REFLEN", {"m1": [run("CPU_ONLY", 4, False, 150, reference=True, generated=10, ref_len=128),
                                      run("CPU_ONLY", 2, False, 300, prefix=10, generated=10, ref_len=128),
                                      run("GPU_METAL", -1, True, 100, ref_len=128)]})
# A reference that disagrees with itself (status drift) verifies nothing: no profile, however fast a run.
report("badref", "SOC_BADREF", {"m1": [run("CPU_ONLY", 4, False, 100, reference=True, status="drift"),
                                      run("CPU_ONLY", 2, False, 300), run("GPU_METAL", -1, True, 100)]})
# Teacher forcing (#344) decides over the free-running prefix: OpenCL splits at a near-tie at step 2 but agrees at
# 124 of 128 steps (ok, chosen); Vulkan is garbage (mismatch); CPU 2 threads agrees but its repetitions disagree with
# each other (mismatch); CPU 8 threads had too few scored steps, so its free-running prefix of 2 decides (mismatch);
# CPU 6 threads agrees at 124 steps but kept going where the reference stopped (drift); CPU 3 threads has too few
# scored steps, a full free-running match, and a missed end (drift).
report("forced", "SOC_FORCED", {"m1": [run("CPU_ONLY", 4, False, 100, reference=True, extra=forced(128)),
                                      run("CPU_ONLY", 4, True, 100, extra=forced(128)),
                                      run("GPU_OPENCL", -1, True, 300, prefix=2, extra=forced(124)),
                                      run("GPU_VULKAN", -1, True, 400, prefix=1, extra=forced(3)),
                                      run("CPU_ONLY", 2, True, 500, extra=forced(128, rep_prefix=1)),
                                      run("CPU_ONLY", 8, True, 600, prefix=2, extra=forced(5, scored=5)),
                                      run("CPU_ONLY", 6, True, 700, extra={**forced(124), "teacherForcedMissedEnd": True}),
                                      run("CPU_ONLY", 3, True, 800,
                                          extra={**forced(5, scored=5), "teacherForcedMissedEnd": True})]},
       gpu="GPU_OPENCL", platform="android")
# The distribution measures of #347 decide over top-1 agreement: OpenCL agrees at 26 of 32 steps (81 %, drift by
# agreement alone) but its KL divergence and perplexity are within the CPU's (ok, chosen); Vulkan agrees at every step
# but its distribution is far off (mismatch); CPU 2 threads is close in KL but its perplexity drifts by 10 % (drift);
# CPU 6 threads has the fields but no values, CPU 8 threads a KL but no perplexity change (a non-finite measure written
# as null: mismatch, not a legacy report).
measured = lambda kl, change, agreed=32: {**forced(agreed, steps=32), "teacherForcedMeanKlDivergence": kl,  # noqa: E731
                                          "teacherForcedPerplexityChange": change}
report("scored", "SOC_SCORED", {"m1": [run("CPU_ONLY", 4, False, 100, reference=True, extra=measured(0.0, 0.0)),
                                      run("CPU_ONLY", 4, True, 100, extra=measured(0.002, 0.001)),
                                      run("GPU_OPENCL", -1, True, 300, prefix=2, extra=measured(0.006, -0.01, 26)),
                                      run("GPU_VULKAN", -1, True, 400, extra=measured(0.4, 0.5)),
                                      run("CPU_ONLY", 2, True, 500, extra=measured(0.01, 0.1)),
                                      run("CPU_ONLY", 6, True, 900, extra=measured(None, None)),
                                      run("CPU_ONLY", 8, True, 950, extra=measured(0.01, None))]},
       gpu="GPU_OPENCL", platform="android")
# An emulator never gets a profile.
report("emulator", "SOC_EMU", {"m1": [ref(150), run("CPU_ONLY", 4, True, 150), run("GPU_VULKAN", -1, True, 100)]},
       emulator=True)
PY
python3 "${AGGREGATE}" --json "${WORK}/synthetic.json" --kotlin "${WORK}/synthetic.kt" "${WORK}"/{keep,faster,wrong,exclude,unverified,android,fallback,slowdefault,smoke,reflen,badref,forced,scored,emulator}.json >/dev/null
expect "${WORK}/synthetic.json" "'apple:machine:SOC_KEEP' not in p" "a correct default is kept when the best is < 10 % faster"
expect "${WORK}/synthetic.json" "p['apple:machine:SOC_FAST']['llama']['reason'] == 'faster' and p['apple:machine:SOC_FAST']['llama']['backend'] == 'CPU_ONLY'" \
  "a correct default is replaced by a >= 10 % faster configuration (reason: faster)"
expect "${WORK}/synthetic.json" "p['apple:machine:SOC_WRONG']['llama']['reason'] == 'default-not-ok' and p['apple:machine:SOC_WRONG']['llama']['backend'] == 'CPU_ONLY'" \
  "a wrong default is replaced even by a slower correct configuration (reason: default-not-ok)"
expect "${WORK}/synthetic.json" "(p['apple:machine:SOC_EXCL']['llama']['cpuThreads'], p['apple:machine:SOC_EXCL']['llama']['useFlashAttention']) == (2, False)" \
  "a configuration wrong for any model, and a substituted run, are never chosen"
expect "${WORK}/synthetic.json" "(p['apple:machine:SOC_UNVER']['llama']['cpuThreads'], p['apple:machine:SOC_UNVER']['llama']['useFlashAttention']) == (2, False)" \
  "an unverified run, and one longer than a short reference, are never chosen"
expect "${WORK}/synthetic.json" "p['android:soc:SOC_ANDROID']['llama']['backend'] == 'GPU_VULKAN' and p['android:soc:SOC_ANDROID']['llama']['speedupOverDefault'] == 2.0" \
  "Android llama: the CPU is today's default (LlamaAutoPolicy.CPU), not the available GPU"
expect "${WORK}/synthetic.json" "'apple:machine:SOC_FALLBACK' not in p" \
  "a GPU whose warm-up failed falls back to the CPU as the default (CPU 2 threads only 5 % faster: no entry)"
expect "${WORK}/synthetic.json" "p['apple:machine:SOC_SLOW']['llama']['cpuThreads'] == 4 and p['apple:machine:SOC_SLOW']['llama']['speedupOverDefault'] is None" \
  "a default without a metric still ranks candidates by speed, with no speed-up over it"
expect "${WORK}/synthetic.json" "p['apple:machine:SOC_SMOKE']['llama']['backend'] == 'CPU_ONLY' and p['apple:machine:SOC_SMOKE']['llama']['useFlashAttention'] is None" \
  "a smoke report's null flash attention run is found as the default"
expect "${WORK}/synthetic.json" "(p['apple:machine:SOC_REFLEN']['llama']['cpuThreads'], p['apple:machine:SOC_REFLEN']['llama']['useFlashAttention']) == (4, False)" \
  "a run is judged against its recorded reference length, not a worst-repetition length"
expect "${WORK}/synthetic.json" "'apple:machine:SOC_BADREF' not in p" "a reference that disagrees with itself verifies nothing"
expect "${WORK}/synthetic.json" "p['android:soc:SOC_FORCED']['llama']['backend'] == 'GPU_OPENCL' and p['android:soc:SOC_FORCED']['llama']['speedupOverDefault'] == 3.0" \
  "teacher forcing: a near-tie split is ok; garbage, disagreeing repetitions, too few scored steps and a missed end are not"
expect "${WORK}/synthetic.json" "p['android:soc:SOC_SCORED']['llama']['backend'] == 'GPU_OPENCL' and p['android:soc:SOC_SCORED']['llama']['speedupOverDefault'] == 3.0" \
  "KL divergence and perplexity (#347): a close distribution is ok below 90 % agreement; a far one, or a perplexity drift, is not"
expect "${WORK}/synthetic.json" "'apple:machine:SOC_EMU' not in p" "emulators get no profile"
if grep -q '"apple:machine:SOC_FAST" to mapOf' "${WORK}/synthetic.kt" && grep -q 'ComputeBackend.CPU_ONLY' "${WORK}/synthetic.kt"; then
  ok "the generated Kotlin table carries the entries"
else
  fail "the generated Kotlin table carries the entries"
fi

# 3. A damaged chunk set (a truncated logcat line: undecodable base64, UTF-8 or JSON) costs only that report. The run
# with a damaged final report keeps its partial snapshot; a run with nothing but damaged chunks is named and skipped.
python3 -I - "${WORK}" <<'PY'
import base64, json, sys
from pathlib import Path

work = Path(sys.argv[1])


def lines(emission: str, report: dict, cut: int = 0) -> list[str]:
    data = base64.b64encode(json.dumps(report).encode()).decode()
    chunks = [data[i : i + 80] for i in range(0, len(data), 80)]
    if cut:
        chunks[0] = chunks[0][:-cut]
    return [f"I/kggml: KGGML_BENCH|{emission}|{i}|{len(chunks)}|{c}" for i, c in enumerate(chunks, 1)]


def report(run_id: str, complete: bool, results: int) -> dict:
    return {"schema": 1, "runId": run_id, "complete": complete, "device": {}, "results": [{}] * results}


for cut in range(1, 9):
    log = lines("good", report("good", True, 2))
    log += lines("cut~1", report("cut", False, 1)) + lines("cut", report("cut", True, 2), cut)
    log += lines("lost", report("lost", True, 2), cut)
    (work / f"damaged-{cut}.log").write_text("\n".join(log) + "\n")
(work / "damaged-lost.log").write_text("\n".join(lines("lost", report("lost", True, 2), 8)) + "\n")
array = base64.b64encode(b"[]").decode()
(work / "damaged-9.log").write_text((work / "damaged-8.log").read_text() + f"KGGML_BENCH|array|1|1|{array}\n")
PY
damaged_ok=true
for cut in 1 2 3 4 5 6 7 8 9; do
  python3 -I - "${REPO_ROOT}/scripts/bench" "${WORK}/damaged-${cut}.log" <<'PY' || damaged_ok=false
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from collect_results import extract_reports

reports, incomplete = extract_reports([Path(sys.argv[2]).read_text()])
assert {r: len(v["results"]) for r, v in reports.items()} == {"good": 2, "cut": 1}, reports
assert [i for i in incomplete if i != "array"] == ["lost"], incomplete
PY
done
if [[ "${damaged_ok}" == true ]]; then
  ok "collect_results.py: a damaged report is skipped and named, every other report is kept"
else
  fail "collect_results.py: a damaged report is skipped and named, every other report is kept"
fi
if python3 "${AGGREGATE}" --json "${WORK}/d.json" --kotlin "${WORK}/d.kt" "${WORK}/keep.json" "${WORK}/damaged-lost.log" \
  2>"${WORK}/d.err" >/dev/null && grep -q 'warning: report lost is incomplete' "${WORK}/d.err"; then
  ok "aggregate_profiles.py: warns about a damaged report instead of dropping it silently"
else
  fail "aggregate_profiles.py: warns about a damaged report instead of dropping it silently"
fi

echo "test-aggregate-profiles: ${passed} passed, ${failed} failed"
((failed == 0))
