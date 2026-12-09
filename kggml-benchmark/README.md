# kggml-benchmark

On-device benchmark harness for per-device backend profiles (unpublished). For every model of a suite it measures
every candidate `BackendConfig` the device supports: each available backend, and with `standard` / `full` also CPU
thread counts and flash attention on / off. Fallback is disabled, so each result is for the backend that was requested.
Every result is checked against the CPU reference (`Accuracy.kt`): preferably the first CPU candidate, at the
recommended thread count and, when the suite sweeps it, with flash attention on (the engines' CPU default and the more
precise CPU path; #311). When that run fails or its repetitions disagree, the next CPU candidate becomes the reference,
which may use another thread count or flash attention off. Each configuration gets one status:

| Status | Meaning |
| --- | --- |
| `ok` | Same output: llama's next-token distribution matches the reference's at the teacher-forced steps (below: KL divergence and perplexity) and its repetitions agree with each other, whisper has a word error rate of 10 % or less. Only `ok` may become a default. |
| `drift` | Close but not the same: llama's distribution is near the reference's (below), whisper's word error rate is 25 % or less. Kept in the report, never a default. |
| `mismatch` | Wrong output. Never a default. |
| `substituted` | The engine ran on a different backend than requested, e.g. whisper's Core ML request running on Metal. The numbers belong to that other backend. |
| `too_slow` | Cut short at the time budget: 10× the CPU reference, at least 30 s. |
| `unavailable` | The backend could not load. |
| `error` | The configuration failed in some other way. |

llama is judged by teacher forcing (#344), not by comparing free-running generations: after the timed runs, the
candidate scores the prompt followed by the CPU reference's greedy tokens in one `LlamaEngine.score` pass (#347), which
gives its next-token distribution after the prompt plus the reference's first `i` tokens, for every `i`. The CPU
reference scores its own tokens the same way first and keeps its 40 most likely tokens at every step. Each step is
compared three ways: top-1 agreement (does the candidate's most likely token equal the reference's token `i`), the KL
divergence of the candidate's distribution from the reference's (over the reference's top 40 tokens plus the rest of
the probability mass as one more outcome, so never more than the exact divergence), and the log-probability the
candidate gives the reference's token, from which the perplexity of the reference's tokens is computed. A reference
that stopped early adds a step at which the candidate must stop too (one that keeps going there is never `ok`).

| Verdict | Mean KL divergence | Perplexity change | Top-1 agreement |
| --- | --- | --- | --- |
| `ok` | ≤ 0.02 | ≤ ±5 % | ≥ 70 % |
| `drift` | ≤ 0.1 | ≤ ±25 % | ≥ 70 % |
| `mismatch` | more | more | or < 70 % (a #343-class broken kernel) |

Backends round differently, so a free-running generation splits from the reference at the first near-tie (Qwen2.5-0.5B
has a 0.04-logit tie at its third token, #339) even when its distribution is as close as another CPU kernel's;
teacher-forced, that tie is one disagreeing step, and it barely moves the KL divergence, while a confidently wrong
token moves it a lot. Swapping CPU kernels measured about 0.002 KL over a whole text, the correct OpenCL backend 0.0036
(#339). On the benchmark's own greedy continuations (`standard` suite, Linux x86_64 desktop, SmolLM2-135M Q4_0 /
Q4_K_M / Q8_0 and Qwen2.5-0.5B Q4_0 / Q4_K_M), the CPU with flash attention off against the CPU reference with it on
measured a mean KL divergence of 0.0006–0.0019 (worst single step 0.0145) and a perplexity change of at most 1.2 %;
other thread counts matched the reference exactly. The `ok` limits leave about 10× (KL) and 4× (perplexity) room for a
GPU's coarser rounding. Reports from before #347 have no distribution measures and keep the
top-1 rule (`ok` from 90 % agreement, `drift` from 70 %). The timed repetitions must also agree with each other by the
free-running check (32 leading tokens for `ok`, 8 for `drift`), so an intermittently wrong output still fails. Each
llama run reports `teacherForcedSteps`, `teacherForcedScoredSteps`, `teacherForcedAgreedSteps`,
`teacherForcedAgreement`, `teacherForcedDisagreements` (the step positions), `teacherForcedMissedEnd`,
`teacherForcedMeanKlDivergence`, `teacherForcedMaxKlDivergence` with its step, `teacherForcedKlDivergences` (per
step), `teacherForcedReferencePerplexity`, `teacherForcedPerplexity`, `teacherForcedPerplexityChange` (candidate /
reference - 1), the free-running `matchingPrefixTokens` against the reference, and the first 400 characters of the
generated text.

Models are downloaded at run time from immutable revision URLs and verified by SHA-256 (`BenchmarkAssets.kt`); nothing is
committed. All are permissively licensed: whisper.cpp models MIT, SmolLM2 / Qwen2.5 Apache-2.0, `jfk.wav` public domain.

| Suite | Models | Sweep | Repetitions | Use |
| --- | --- | --- | --- | --- |
| `smoke` | whisper tiny.en, SmolLM2-135M Q4_0 | backends only | 1 warm-up + 2 | emulators, simulators, pipeline checks |
| `standard` | + whisper base.en, SmolLM2 Q4_K_M / Q8_0 | + threads, flash attention | 1 + 3 | real devices |
| `full` | + Qwen2.5-0.5B Q4_0 / Q4_K_M | + threads, flash attention | 1 + 5 | flagship real devices (split runs to stay under Sauce Labs' 90 min limit) |

`kggml.benchmark.models=<id>,<id>` replaces a suite's models (ids in `BenchmarkAssets.kt`).

## Output

The report (JSON, schema 1) is written to the platform log as `KGGML_BENCH|<runId>|<i>|<n>|<base64>` lines, so it can be
recovered from any log: Gradle output, `adb logcat`, Sauce Labs device logs, JUnit XML. Besides every run's raw timing
samples and correctness data, it records what was measured: Kggml's versions and the ggml, llama.cpp and whisper.cpp
pins (`sdk`), and the device (`device`: model, OS and build; Android SoC, GPU renderer and per-core maximum frequencies;
iOS machine and Metal GPU). Turn logs into reports and a
Markdown summary with:

```bash
scripts/bench/collect_results.py --out build/benchmark-reports --summary build/benchmark-reports/summary.md <log files or dirs>
```

The summary lists, for each model, the fastest correct configuration next to what today's `BackendConfig.DEFAULT` picks
on that device, and the speed-up between them. That speed-up is the evidence a device profile needs.

## Running it

| Where | Command |
| --- | --- |
| JVM desktop | `./gradlew :kggml-benchmark:jvmTest -Pkggml.benchmark=true [-Pkggml.benchmark.suite=standard]` (host native builds first: `kggml-{runtime,whisper,llama}/native/scripts/build-host.sh`) |
| Android device / emulator | `scripts/bench/run-android-apks.sh --suite smoke` after building the host app `:kggml-benchmark-app` and its test APK (a connected device, `KGGML_AVD=<avd>`, or `KGGML_BENCH_CREATE_AVD=1` with KVM) |
| iOS simulator + macOS JVM | `scripts/bench/run-apple-benchmark.sh all --suite smoke` (macOS) |
| GitHub Actions | `device-benchmarks.yml`: Android emulator (Ubuntu, KVM) and Apple silicon (iOS simulator, macOS JVM); runs on dispatch and on pushes that change the harness |
| Sauce Labs | `.sauce/espresso.yml`, see below |

Without `-Pkggml.benchmark=true` the JVM and iOS benchmark tests return immediately, so `check` and `allTests` stay fast.
No CI job runs the Android device test.

## From reports to device profiles

`scripts/bench/aggregate_profiles.py kggml-benchmark/results` turns the committed reports into
`kggml-runtime/profiles/device-profiles.json` (the source of truth, with each entry's reason, speed-up, today's
default's verdict per model, and `measuredWith`: the run ids, Kggml version, ggml and engine pins, and the device and
GPU as measured, so a profile can be re-checked against a later build) and the generated `DeviceProfileTable.kt`, which `DeviceProfiles` matches against the
device at run time (Android `Build.SOC_MODEL`, Apple `uname` machine).

How the aggregator decides, per device and engine:

1. It recomputes every verdict from the raw report data, so older reports are judged by the current rules.
2. A configuration is eligible only if it ran on the requested backend and was `ok` for every model of the engine.
3. It works out today's `BackendConfig.DEFAULT` the way the SDK resolves it.
4. It writes an entry when that default was not `ok` for some model, or when the best eligible configuration is at
   least 10 % faster (geometric mean over the models).

`--check` fails when the committed files are out of date; `scripts/tests/test-aggregate-profiles.sh` tests the rules.
Commit new results and regenerated profiles together.

## Your own phones

Local phones run exactly what Sauce Labs runs: the same APKs and `am instrument` call on Android, and the same XCUITest
on iOS. A green local run therefore predicts a green Sauce Labs run. [`RUNBOOK.md`](RUNBOOK.md) is the unattended
procedure, from preflight to committed profiles.

- **Android:** build both APKs with
  `./gradlew -Pkggml.bundleNative=true :kggml-benchmark-app:assembleDebug :kggml-benchmark-app:assembleDebugAndroidTest`,
  then run `scripts/bench/run-android-apks.sh --suite standard`. It installs both APKs, runs `am instrument` with
  `.sauce/espresso.yml`'s `testOptions` and keeps logcat as `device.log`.
- **iPhone:** `scripts/bench/run-ios-device-benchmark.sh --suite standard` (macOS, Xcode 16+, an Apple ID in Xcode) runs
  the XCUITest `BenchmarkUITests/testStandard` on the connected phone. That test launches the app
  (`kggml-benchmark/iosApp`) with the auto-run arguments and waits for the report. Opening
  `kggml-benchmark/iosApp/iosApp.xcodeproj` and running the app by hand works too: pick a suite, tap *Run benchmark*,
  share the report.

## Sauce Labs

Sauce Labs needs an application APK plus a test APK, which a library's self-instrumenting test APK is not. The host app
`:kggml-benchmark-app` runs the benchmark as its instrumentation test.

1. Export `SAUCE_USERNAME` and `SAUCE_ACCESS_KEY` (`saucectl configure` also works).
2. **Android (Espresso):**
   1. Build both APKs as above.
   2. Run `saucectl run -c .sauce/espresso.yml --select-suite real-devices-smoke --ccy 1`, then
      `real-devices-standard`.
   3. Real-device jobs return logcat as `device.log`.
3. **iOS (XCUITest):**
   1. Run `scripts/bench/package-ios-xcuitest.sh` (with `KGGML_IOS_TEAM` for signed builds) to build
      `build/ios-xcuitest/*.ipa`.
   2. Run `saucectl run -c .sauce/xcuitest.yml --select-suite iphone-smoke`, then `iphones-standard`.
4. `scripts/bench/collect_results.py --out build/benchmark-reports build/benchmark-sauce build/benchmark-sauce-ios`.
