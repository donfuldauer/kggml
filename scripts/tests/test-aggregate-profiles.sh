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
  "Galaxy S22+ (SM8450) llama: CPU, 4 threads, flash attention off (OpenCL default too slow / wrong)"
expect "${WORK}/real.json" \
  "(p['apple:machine:iPhone14,5']['llama']['backend'], p['apple:machine:iPhone14,5']['llama']['cpuThreads']) == ('CPU_ONLY', 2)" \
  "iPhone 13 llama: CPU, 2 threads (Metal default drifts for Qwen Q4_K_M)"
expect "${WORK}/real.json" "all('whisper' not in e for e in p.values())" \
  "no whisper entries: today's default is already the best correct choice on both phones"

# 3. Synthetic reports, one per rule.
python3 - "${WORK}" <<'PY'
import json, sys
from pathlib import Path

work = Path(sys.argv[1])


def run(backend, threads, fa, tps, prefix=128, status=None, active=None, reference=False, generated=128):
    return {
        "config": {"backend": backend, "gpuLayers": -1 if backend != "CPU_ONLY" else 0, "cpuThreads": threads,
                   "useFlashAttention": fa},
        "status": status or "ok",
        "activeBackend": active or backend,
        "metrics": {"generationTokensPerSecond": {"median": tps}},
        "correctness": {"isReference": reference, "generatedTokens": generated, "matchingPrefixTokens": prefix},
    }


def report(name, soc, runs_by_model, emulator=False, gpu="GPU_VULKAN"):
    results = [{"model": {"id": m, "engine": "LLAMA"}, "status": "measured", "runs": runs}
               for m, runs in runs_by_model.items()]
    doc = {
        "schema": 1, "runId": name, "suite": "standard", "platform": "android", "startedAt": 1, "complete": True,
        "device": {"socModel": soc, "isEmulator": emulator},
        "hardware": {"recommendedThreads": 4, "backends": [{"backend": gpu, "available": True}]},
        "results": results,
    }
    (work / f"{name}.json").write_text(json.dumps(doc))


ref = lambda tps=100: run("CPU_ONLY", 4, False, tps, reference=True)  # noqa: E731
# Default (Vulkan, FA on) correct, CPU only 5 % faster: no entry.
report("keep", "SOC_KEEP", {"m1": [ref(105), run("CPU_ONLY", 4, True, 105), run("GPU_VULKAN", -1, True, 100)]})
# Default correct, CPU 50 % faster: entry, reason "faster".
report("faster", "SOC_FAST", {"m1": [ref(150), run("CPU_ONLY", 4, True, 150), run("GPU_VULKAN", -1, True, 100)]})
# Default wrong for one model: replaced by a slower correct configuration.
report("wrong", "SOC_WRONG", {
    "m1": [ref(50), run("CPU_ONLY", 4, True, 50), run("GPU_VULKAN", -1, True, 100)],
    "m2": [ref(50), run("CPU_ONLY", 4, True, 50), run("GPU_VULKAN", -1, True, 100, prefix=1, status="mismatch")],
})
# The fastest configuration is wrong for one model, and a substituted run is fastest of all: neither is chosen.
report("exclude", "SOC_EXCL", {
    "m1": [ref(100), run("CPU_ONLY", 4, True, 300, prefix=2, status="mismatch"), run("CPU_ONLY", 2, False, 150),
           run("GPU_VULKAN", -1, True, 400, active="CPU_ONLY", status="substituted"),
           run("GPU_VULKAN", -1, False, 100)],
    "m2": [ref(100), run("CPU_ONLY", 4, True, 300), run("CPU_ONLY", 2, False, 150),
           run("GPU_VULKAN", -1, True, 400, active="CPU_ONLY", status="substituted"),
           run("GPU_VULKAN", -1, False, 100)],
})
# A run without a CPU reference (unverified), and one that kept generating past a reference that stopped after 10
# tokens, are never chosen even when fastest.
report("unverified", "SOC_UNVER", {
    "m1": [run("CPU_ONLY", 4, False, 100, reference=True, generated=10), run("CPU_ONLY", 4, True, 400, status="unverified"),
           run("CPU_ONLY", 2, True, 300, prefix=10), run("CPU_ONLY", 2, False, 150, prefix=10, generated=10),
           run("GPU_VULKAN", -1, True, 100, prefix=10, generated=10)],
})
# An emulator never gets a profile.
report("emulator", "SOC_EMU", {"m1": [ref(150), run("CPU_ONLY", 4, True, 150), run("GPU_VULKAN", -1, True, 100)]},
       emulator=True)
PY
python3 "${AGGREGATE}" --json "${WORK}/synthetic.json" --kotlin "${WORK}/synthetic.kt" "${WORK}"/{keep,faster,wrong,exclude,unverified,emulator}.json >/dev/null
expect "${WORK}/synthetic.json" "'android:soc:SOC_KEEP' not in p" "a correct default is kept when the best is < 10 % faster"
expect "${WORK}/synthetic.json" "p['android:soc:SOC_FAST']['llama']['reason'] == 'faster' and p['android:soc:SOC_FAST']['llama']['backend'] == 'CPU_ONLY'" \
  "a correct default is replaced by a >= 10 % faster configuration (reason: faster)"
expect "${WORK}/synthetic.json" "p['android:soc:SOC_WRONG']['llama']['reason'] == 'default-not-ok' and p['android:soc:SOC_WRONG']['llama']['backend'] == 'CPU_ONLY'" \
  "a wrong default is replaced even by a slower correct configuration (reason: default-not-ok)"
expect "${WORK}/synthetic.json" "(p['android:soc:SOC_EXCL']['llama']['cpuThreads'], p['android:soc:SOC_EXCL']['llama']['useFlashAttention']) == (2, False)" \
  "a configuration wrong for any model, and a substituted run, are never chosen"
expect "${WORK}/synthetic.json" "(p['android:soc:SOC_UNVER']['llama']['cpuThreads'], p['android:soc:SOC_UNVER']['llama']['useFlashAttention']) == (2, False)" \
  "an unverified run, and one longer than a short reference, are never chosen"
expect "${WORK}/synthetic.json" "'android:soc:SOC_EMU' not in p" "emulators get no profile"
if grep -q '"android:soc:SOC_FAST" to mapOf' "${WORK}/synthetic.kt" && grep -q 'ComputeBackend.CPU_ONLY' "${WORK}/synthetic.kt"; then
  ok "the generated Kotlin table carries the entries"
else
  fail "the generated Kotlin table carries the entries"
fi

echo "test-aggregate-profiles: ${passed} passed, ${failed} failed"
((failed == 0))
