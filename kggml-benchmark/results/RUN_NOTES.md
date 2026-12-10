# Device benchmark run notes — 2026-12-05

Runbook: `kggml-benchmark/RUNBOOK.md` at `da06747` (branch `claude/wonderful-fermat-2m7tuw`). No source changes were needed; every step ran from that commit unmodified.

## Environment

- Host: macOS 26.7.3 (25G342), Apple silicon, 14 logical CPUs; Xcode 26.4.1 (17E202); OpenJDK 17.0.21.1; Python 3.15.2; CMake 4.1.2 (Android SDK).
- Android NDK 28.2.13676358 (runbook names 27.2, which is not installed). The host shell exported a stale `ANDROID_NDK_HOME` pointing at a missing NDK 25.1, so `:kggml-runtime:buildNativeAndroid` failed until `ANDROID_NDK_HOME` was set explicitly. Environment issue, not a repo issue.
- Galaxy S22+: SM-S906U1 (SM8450, Adreno 730), Android 16 (API 36), build `S906U1UESAGZH3`, 7.5 GB RAM, charging. CPU variant chosen: `libggml-cpu-android_armv8.6_1.so`.
- iPhone 13: iPhone14,5, iOS 26.7.3, 3.8 GB RAM. Signed with the owner's personal development team, bundle `com.donfuldauer.kggml.benchmark.app` (default accepted, no retry).
- Kggml runtime 0.2.0, ggml 1.1.1 (`bb877c0c`).

## Runs

| Run | Suite | Wall time | Report | Skipped backends | Exit |
| --- | --- | --- | --- | --- | --- |
| mac-jvm-standard | standard | 262 s (bench 220 s) | complete | none | 0 |
| s22-smoke | smoke | 86 s | complete | none | 0 |
| s22-standard | standard | 866 s | complete | none | 0 |
| s22-full | full | 2327 s | complete | none | 0 |
| iphone13-smoke | smoke | 47 s | complete | none | 0 |
| iphone13-standard | standard | 247 s | complete | none | 0 |
| iphone13-full | full | 1171 s | complete | none | 0 |

300 s cooldown between suites on each phone. The first iPhone smoke attempt produced no report: the phone was locked and `xcodebuild` sat at `Unlock … to Continue` until the 60 min limit; the owner unlocked it, set Auto-Lock to Never, and the rerun above passed. No crashes on either phone, so no `--skip-backends` reruns were needed.

Note for collection: the iOS app's `Documents/benchmark-results` accumulates across runs, so `run-ios-device-benchmark.sh` copies earlier suites' JSON into each later `--out`. The results here are filed one JSON per run by its `suite` field.

## Failures, mismatches, too_slow

S22+ (no crashes):

- GPU_VULKAN unavailable for every model (clean failure, not an abort): `Vulkan backend failed the load-time warm-up: decode threw (64 tokens): vk::Device::createComputePipeline: ErrorUnknown` (llama) and the whisper equivalent from `kggml_whisper_init_from_file`. This is the Adreno 730 shader-link failure already tracked.
- Qwen2.5-0.5B (Q4_0 and Q4_K_M), CPU_ONLY with flash attention on, at 2, 4 and 8 threads: **mismatch**, `matchingPrefixTokens` 1 of 128. Flash attention off is correct (128/128) at every thread count. SmolLM2 with flash attention on is correct, and the same Qwen configs are correct on the iPhone, so this looks specific to the Android armv8.6 CPU path with flash attention.
  **Correction (#311):** not a kernel fault. Reproduced bit-exactly with qemu on the Android armv8.6 *and* armv8.0
  CPU builds: Qwen2.5 Q4_0 continues "The passage describes…" with flash attention off and "The report describes…"
  with it on (Q4_K_M: "The report describes…" / "The report is about…"), and an F32 KV cache gives the flash-attention-on
  text with flash attention on or off. The reference (flash attention off) is the less precise path: it rounds the
  softmax probabilities to F16. The harness now uses flash attention on as the CPU reference.
- Qwen2.5-0.5B GPU_OPENCL: Q4_0 FA off and Q4_K_M FA off/on **mismatch** (prefix 1/128); Q4_0 FA on **too_slow** (one run over the 30253 ms budget).
- SmolLM2-135M Q4_0, Q4_K_M, Q8_0 GPU_OPENCL FA on: **too_slow** (one run over the 30000 ms budget) in `full`.

iPhone 13: no failures, mismatches or too_slow in any suite. Metal ran whisper and llama without the #274 abort.

Observations worth a look (not failures by the harness's rules):

- iPhone `NPU_COREML` runs report `activeBackend: GPU_METAL` (`hasCoreMl: false` in the build), so summary rows labelled NPU_COREML are Metal numbers.
- iPhone llama runs pass with short matching prefixes: Qwen Q4_K_M CPU FA on 6 threads 21/128, 1 thread 34/128, Metal 21/128; SmolLM2 Q4_K_M CPU FA on 2 threads 50/117. The pass threshold may be looser than intended.

## Fastest correct config vs today's default

| Model | S22+ (full) | iPhone 13 (full) |
| --- | --- | --- |
| whisper-tiny.en | CPU 4 threads = default, 1.00× | NPU_COREML (Metal) = default, 1.00× (standard: CPU 6 threads 1.30×) |
| whisper-base.en | CPU 4 threads = default, 1.00× | NPU_COREML (Metal) = default, 1.00× |
| smollm2-135m Q4_0 | CPU 4 threads, 10.6× over OpenCL | CPU 2 threads, 1.80× over Metal |
| smollm2-135m Q4_K_M | CPU 4 threads, 11.3× over OpenCL | CPU 2 threads, 1.25× over Metal |
| smollm2-135m Q8_0 | CPU 4 threads, 10.2× over OpenCL | CPU 2 threads, 2.06× over Metal |
| qwen2.5-0.5b Q4_0 | CPU 4 threads FA off, 4.7× over OpenCL | CPU 2 threads, 1.16× over Metal |
| qwen2.5-0.5b Q4_K_M | CPU 4 threads FA off, 9.6× over OpenCL | CPU 2 threads, 1.02× over Metal |

S22+ standard showed 35–40× for SmolLM2 because its OpenCL default ran FA on (3–4 tok/s). Full per-run tables are in `SUMMARY.md` and each run's `summary.md`.

**Correction (review of #316):** the S22+ column above compares with OpenCL, but on Android `LlamaEngine`'s `AUTO`
already chooses the CPU (`LlamaAutoPolicy.CPU`, #245). Against the real default (CPU, 4 threads, flash attention on)
the S22+ profile is about as fast (1.03×) and fixes wrong output for both Qwen2.5 models (#311). The regenerated
`summary.md` files and `kggml-runtime/profiles/device-profiles.json` use the corrected baseline.

## Sauce Labs readiness

- Sauce Labs: not run (no credentials; `SAUCE_USERNAME`/`SAUCE_ACCESS_KEY` unset).
- Both APKs built (`kggml-benchmark-app-debug.apk` 81 MB, `-androidTest.apk` 0.5 MB) and passed all three suites locally via `run-android-apks.sh`, the Sauce Espresso path.
- The unsigned `.ipa` pair built via `package-ios-xcuitest.sh` (6.1 MB each). The local iPhone runs used the signed `xcodebuild test` path, not the packaged `.ipa`s.
- `standard` fits the 85 min budget with margin: S22+ 866 s, iPhone 247 s. `full` took 2327 s on the S22+ (150 min budget).
- No fixes were committed.

## Blockers

- iPhone locked during the first smoke attempt (owner-only; resolved by the owner).
- Results were not committed or pushed from the benchmark host by owner decision; they are handed off for the branch's own session to commit.
