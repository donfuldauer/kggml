# kggml-runtime native layer

This is the CMake build for the one shared `ggml` runtime used by every Kggml engine. It builds upstream
[`ggml`](https://github.com/ggml-org/ggml), pinned to `v1.1.1` /
`bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4` (see `NOTICE`), into **shared** libraries. It also builds the
`kggml_runtime` C ABI. Engines (`whisper.cpp`, `llama.cpp`, `stable-diffusion.cpp`) link these libraries
dynamically and never carry their own copy of ggml.

## Layout

| Path | Contents |
| --- | --- |
| `third_party/ggml/` | Upstream ggml git submodule (`git submodule update --init --recursive`) |
| `include/kggml_runtime.h` | Public C ABI: init/shutdown (refcounted), backends, backend modules (`kggml_runtime_load_backend`, `kggml_runtime_load_cpu_backend`), P-core count, versions, last error |
| `include/kggml_pcm.h` | Public C ABI of the shared PCM converter (`kggml_pcm_*`, [PCM conversion](#pcm-conversion)) |
| `jni/kggml_runtime_jni.cpp` | JNI bridge (`libkggml_runtime_jni`) for the Kotlin bindings on Android + JVM Desktop; links `kggml_runtime` dynamically (`KGGML_RUNTIME_BUILD_JNI`, ON when JNI headers are found / on Android, never on iOS) |
| `src/` | Implementation. `guard.hpp` instantiates the shared FFI exception firewall for the runtime. `kggml_runtime_testing.h` holds the test-only fault hooks |
| `shared/include/kggml/` | Internal header-only C++ shared by the runtime and the engines, never installed nor shipped in a published library: `ffi_guard.hpp` (the `guarded()` exception firewall and per-library thread-local last-error storage, `kggml::ffi`) and `jni_pinned_array.hpp` (RAII `GetPrimitiveArrayCritical` pin). Targets add it as a `PRIVATE` include directory through `KGGML_SHARED_INCLUDE_DIR` (`cmake/kggml-common.cmake`) |
| `tests/` | GoogleTest/CTest suite (`-DKGGML_RUNTIME_BUILD_TESTS=ON`; GoogleTest v1.18.0 via FetchContent) |
| `cmake/kggml-version.cmake` | `KGGML_VERSION`, read from `VERSION_NAME` in `gradle.properties` (the one place the version is set); the runtime and every engine use it as their CMake project version. `-DKGGML_VERSION=x.y.z` overrides it outside the repository. |
| `cmake/kggml-runtime-config.cmake.in` | Installed package: `find_package(kggml-runtime)` → `kggml::runtime`, `kggml::ggml` |
| `scripts/` | `build-host.sh`, `build-android.sh`, `build-apple-static.sh` (+ `apple-static-lib.sh`, shared with the engines), `build-windows-arm64.cmd` (+ `windows-arm64-env.cmd`, shared with the engines) |

## Outputs

| Platform | Artifacts |
| --- | --- |
| Linux / macOS / Windows | `libggml-base`, `libggml-cpu`, `libggml` (+ `libggml-metal`/`-blas` on macOS, `libggml-vulkan` when enabled), `libkggml_runtime`, `libkggml_runtime_jni` |
| Android (`arm64-v8a`, `x86_64`) | Same libraries with unversioned sonames (`libggml.so`, `libkggml_runtime.so`, `libkggml_runtime_jni.so`, …), 16 KB page aligned, `c++_shared` STL. The CPU backend is not one `libggml-cpu.so` but runtime-loaded modules: seven `libggml-cpu-android_<variant>.so` on `arm64-v8a`, one `libggml-cpu.so` on `x86_64` (see [CPU backend variants](#cpu-backend-variants-android)) |
| iOS (device, simulator arm64), macOS arm64 | `libkggml_runtime.a` per slice in `<repo>/build/native-apple/{ios-arm64,ios-arm64-simulator,macos-arm64}/`. Each is one static archive with a single prelinked object (`ld -r`, [`cmake/kggml-prelink-apple.sh`](cmake/kggml-prelink-apple.sh)) that holds ggml-base, ggml-cpu (the ARMv8.0 baseline and, on iOS, the A11 / A13 / A15 variants), ggml-blas, ggml-metal with its embedded Metal library and `kggml_runtime` (`KGGML_RUNTIME_MONOLITHIC=ON`). The Apple klibs of `:kggml-runtime` carry it (cinterop `-staticLibrary`); the `macos-arm64` slice serves the Kotlin/Native `macosArm64` target |

On desktop and Apple builds `GGML_BACKEND_DL` is OFF, so the runtime's own backends are linked directly. On desktop
`libkggml_runtime` has `NEEDED` entries on `libggml`, `libggml-base` and `libggml-cpu`; on Apple everything is in the
one static archive, and the engines' archives leave ggml unresolved, so the Kotlin/Native final link of an app or test
executable resolves them against this single copy. Because the copy is one object, the linker loads all of it once
any symbol is needed, and a second static ggml in the same binary fails the link with duplicate symbols (README,
["One ggml per app"](../../README.md#one-ggml-per-app)). On Android
(`KGGML_CPU_BACKEND_DL`, below) only `libggml` and `libggml-base` are linked and the CPU backend is loaded with
`dlopen`. The other modules loaded with `dlopen` are the optional GPU add-ons (`:kggml-runtime-vulkan`,
`:kggml-runtime-opencl`), which the Kotlin loaders register through `kggml_runtime_load_backend`. The shared
`libkggml_runtime` defines no `ggml_*` symbols. CI checks all of this with `readelf`/`nm`/`otool`
(`scripts/ci/audit-android-linkage.sh` for Android; `scripts/ci/audit-apple-single-ggml.sh` for a linked Apple
binary).

Another dynamic copy of ggml in the process (a second library that defines its own ggml symbols) is not a link error.
`kggml_runtime_init()` scans the loaded images (dyld on Apple, `dl_iterate_phdr` on Android and Linux, the module list
on Windows; [`src/duplicate_ggml.cpp`](src/duplicate_ggml.cpp)) and logs a one-time warning per image, `another copy
of ggml is loaded in this process (<image>)`. Copies built with hidden visibility are invisible to the scan.

## CPU backend variants (Android)

A single CPU build has to pick one instruction set: a baseline build gives up the dot product, i8mm, SVE and SME
kernels newer phones have, and a higher one crashes with `SIGILL` on older cores (ARMv8.0 / 8.1: Cortex-A53, A57, A72,
A73 have no dot product). So on Android (`KGGML_CPU_BACKEND_DL`, ON by default only there) ggml is built with
`GGML_BACKEND_DL` and the CPU backend becomes modules that nothing links:

- `arm64-v8a` (`GGML_CPU_ALL_VARIANTS`): `libggml-cpu-android_armv8.0_1.so` (NEON), `armv8.2_1` (+dotprod),
  `armv8.2_2` (+fp16), `armv8.6_1` (+i8mm), `armv9.0_1` (+SVE2), `armv9.2_1` (+SVE, SME) and `armv9.2_2`, each about
  0.9 MB stripped.
- `x86_64`: one SSE4.2 baseline `libggml-cpu.so`.

`kggml_runtime_load_cpu_backend()` (called by `kggml_runtime_init()`, and first thing by the Android Kotlin loader,
before the GPU add-ons) `dlopen`s each module next to `libkggml_runtime` (or by plain file name, which the Android
linker resolves inside the APK too, so `useLegacyPackaging = false` works), asks its `ggml_backend_score()` whether
this CPU supports it, keeps the highest score and registers that module with `ggml_backend_load()`. The file names
come from the build (`kggml_cpu_variants.h`, generated from ggml's `ggml-cpu*` targets). It logs the choice
(logcat tag `kggml`: `using ggml CPU backend libggml-cpu-android_armv8.6_1.so (score 15)`), and
`kggml_runtime_cpu_backend_variant()` / `KggmlRuntime.info().cpuBackendVariant` report it.

For benchmarks, `KGGML_CPU_VARIANT=<file name substring>` (for example `armv8.2_2`) prefers that variant when this CPU
supports it; otherwise it is ignored with a logged warning. On a device set it for the app process, e.g. with
`Os.setenv("KGGML_CPU_VARIANT", "armv8.2_2", true)` before the first Kggml call.

Engines link `kggml::ggml` without the CPU backend in this layout, so code calling `ggml-cpu.h` functions directly
would not link. whisper.cpp and llama.cpp only use the backend registry; stable-diffusion.cpp's direct calls
(`ggml_backend_cpu_init`, `ggml_backend_is_cpu`, `ggml_backend_cpu_set_n_threads`, `ggml_cpu_has_*`) are mapped onto
the registry by a generated header in `:kggml-diffusion` when the runtime package reports `KGGML_CPU_BACKEND_DL`.

A Linux or macOS host build can use the same layout (`-DKGGML_CPU_BACKEND_DL=ON`; every x86 variant on x86_64) to
run the loader under CTest (`tests/test_cpu_backend.cpp`, `tests/test_cpu_variant.cpp`).

Manual check (deferred, `docs/MANUAL_VERIFICATION.md`): install the showcase on a phone with i8mm (for example a
Galaxy S22+, Snapdragon 8 Gen 1) and on an ARMv8.0 device (Cortex-A53, e.g. a low-end phone or a Raspberry Pi 3 with
Android), open any engine screen and run `adb logcat -s kggml`. The S22+ logs `libggml-cpu-android_armv8.6_1.so`, the
ARMv8.0 device logs `libggml-cpu-android_armv8.0_1.so` and transcribes without crashing.

### Dropping CPU variants from an app

The seven `arm64-v8a` modules cost about 6.4 MB of an app's native code (about 0.9 MB each, stripped). A module the
loader cannot open counts as unsupported, so an app may leave variants out and the best one that is present and
supported still wins (`DroppedModulesFallBackToTheBestPresentVariant` in `tests/test_cpu_variant.cpp`). Keep
`libggml-cpu-android_armv8.0_1.so`: it is the floor every arm64 phone runs, and without any usable module engines
fail to start with `BackendUnavailableException`. For example, an app that does not want the SVE / SME kernels
(no phone in its audience has them, or they do not pay off for its models) drops the three ARMv9 modules:

```kotlin
// app/build.gradle.kts
android {
    packaging {
        jniLibs {
            excludes += listOf(
                "lib/arm64-v8a/libggml-cpu-android_armv9.0_1.so",
                "lib/arm64-v8a/libggml-cpu-android_armv9.2_1.so",
                "lib/arm64-v8a/libggml-cpu-android_armv9.2_2.so",
            )
        }
    }
}
```

The trade-off: a phone whose best variant was dropped runs the next lower one, which is slower for quantized models
(the ARMv8.2 dot product and ARMv8.6 i8mm kernels matter most; `armv8.6_1` is the best variant on most current
phones). Measure with `:kggml-benchmark` and `KGGML_CPU_VARIANT` before dropping one. `x86_64` has a single module, and
desktop jars carry one linked CPU backend per platform, nothing to drop.

## Default thread count (`AUTO_THREADS`)

`kggml_runtime_performance_thread_count()` (`src/cpu_topology.cpp`) is the thread count every engine uses for
`BackendConfig.AUTO_THREADS`. On Android and Linux it reads sysfs: when the cores report differing `cpu_capacity`
(phones), it counts the physical cores with at least 75% of the highest capacity, fastest first, at most 4 of them;
otherwise the cores with at least 90% of the highest `cpuinfo_max_freq` (per-core boost). The 75% tier rule and the cap replaced "at least half the
fastest core" (#241): a Tensor G6 (capacities 627 x2, 800 x4, 1024 x1, no little cores) passed that test with every
core, and 7 threads were the slowest setting measured there. CTest covers the rule with fake sysfs trees
(`tests/test_cpu_topology.cpp`: Tensor G4, G5, G6, Snapdragon 8 Gen 1, x86 hybrid and SMT layouts). ggml's
threadpool is not pinned to the chosen cores (`cpumask` / `strict_cpu`) and keeps its default polling: neither has
been measured on a device yet.

Manual check (deferred, `docs/MANUAL_VERIFICATION.md`): on a Pixel 11 Pro (Tensor G6) and a Galaxy S22+ (Snapdragon
8 Gen 1), install the showcase and note "Recommended threads" on the Backends screen (4 on both). The showcase has no thread
setting, so time the rest in a small app (or a debug build of the showcase): transcribe the 11 s JFK clip with
`tiny.en-q8_0` through `WhisperEngine` with `BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0,
cpuThreads = n)`, three runs each with `n` = `BackendConfig.AUTO_THREADS` and every fixed count from 1 to the core
count, and compare the median times. Auto should be within about 20%
of the best fixed count on the Pixel, and no slower than before #241 on the S22+ (it picks the same 4 cores). If the
Pixel is still far off, record the timings in a new issue: pinning the threadpool or lowering the cap is the next
step.

## Native logs on Android

An Android app's stderr goes to `/dev/null`, which would lose every native diagnostic. So on Android the runtime, the
first time `kggml_runtime_init()`, `kggml_runtime_load_cpu_backend()` or `kggml_runtime_load_backend()` runs (before
any backend module loads; `src/native_log.cpp`):

- installs a `ggml_log_set` logger that writes ggml's `GGML_LOG_*` output to logcat under tag `ggml`, with the priority
  of its level (`CONT` continuations keep the previous one; partial lines are joined, long lines split at logcat's
  4000-byte limit). `:kggml-whisper` hands the same logger to `whisper_log_set`, since whisper.cpp would otherwise put
  its own stderr logger back into ggml;
- forwards native stderr (ggml-vulkan's `std::cerr` lines such as `compute pipeline creation failed for ...`,
  llama.cpp / `libmtmd` / stable-diffusion.cpp output) to logcat, tag `ggml`, priority `W`: fd 2 is redirected into a
  pipe read line by line by a `kggml-stderr` thread. This only happens while fd 2 still points at `/dev/null`, so an
  app or test that redirected stderr itself (e.g. `Os.dup2(FileOutputStream(file).fd, 2)`) keeps its redirect.

Any failure in this setup just skips it; it never fails runtime initialization. Read the logs with
`adb logcat -s ggml kggml` (`kggml` carries the runtime's own messages, such as the chosen CPU variant).

Manual check (deferred, `docs/MANUAL_VERIFICATION.md`), on an Android device with Vulkan and nothing redirecting
stderr, with `adb logcat -s ggml` running:

1. ggml logger: run any showcase screen with `GPU_VULKAN`. ggml-vulkan's device lines appear at priority `D`
   (`ggml_vulkan: Found 1 Vulkan devices:`, `ggml_vulkan: 0 = ...`).
2. stderr forwarding: load a model on the Chat screen. llama.cpp's default logger prints to stderr, so its
   `llama_model_loader: ...` lines appear at priority `W`.

A successful run prints no `compute pipeline creation failed for ...` line: ggml-vulkan writes that (to stderr, so
`W/ggml`) only when a pipeline fails to build, as in #219.

## CPU variants (iOS)

iPadOS 16.4, the deployment target, still runs on A9/A9X/A10/A10X iPads (iPad 5th to 7th generation, iPad Pro 1st and
2nd generation). Those cores are ARMv8.0: no FP16 vector arithmetic, dot product or int8 matmul. One iOS build for the
newest CPU would crash them with `SIGILL`, and one for the oldest leaves ggml's FP16, dot product and i8mm kernels
compiled out on every iPhone. So the iOS presets build with `KGGML_CPU_STATIC_VARIANTS` (ON by default for iOS,
[`cmake/kggml-cpu-static-variants.cmake`](cmake/kggml-cpu-static-variants.cmake)):

- The linked ggml CPU backend is the baseline, at the compiler's ARMv8.0 default (`armv8.0`), like all other iOS code.
- Three more copies of ggml's CPU backend are linked into `libkggml_runtime.a`: `apple_a11` (`-mcpu=apple-a11`:
  FP16), `apple_a13` (+ dot product) and `apple_a15` (+ int8 matmul). Each is prelinked (`ld -r`) into one object in
  which only its renamed `ggml_backend_init` / `ggml_backend_score` stay global, so its copy of ggml-cpu cannot clash
  with the baseline. Each variant's build fails if its flags do not define the feature macros it is selected for.
- `kggml_runtime_load_cpu_backend()` (called by `kggml_runtime_init()` and first thing by every engine) asks each
  variant's score function, which is compiled without the variant's flags and reads the CPU's features with
  `sysctlbyname("hw.optional.arm.FEAT_*")`. If a variant beats the baseline, the baseline is unregistered and the
  variant registered as the backend registry's `CPU`. whisper.cpp and llama.cpp only use the registry.
  stable-diffusion.cpp's direct `ggml-cpu.h` calls go through the same registry shim as on Android.
- It logs the choice to stderr (`kggml: using ggml CPU backend apple_a15 (score 23)`), and
  `kggml_runtime_cpu_backend_variant()` / `KggmlRuntime.info().cpuBackendVariant` report it. `KGGML_CPU_VARIANT=<tag>`
  prefers another supported variant (benchmarks), as on Android.

Nothing is `dlopen()`ed, so each iOS slice stays one static `libkggml_runtime.a` with Metal and BLAS linked in.
Every first-party iOS source (this runtime and the three engines) fails the device build with `#error` if a global
`-mcpu` / `-march` raises the ARMv8.0 baseline again.

The same mechanism builds and runs under CTest on a macOS arm64 host (the iOS variant list) and a Linux x86_64 host
(one `x86_avx2` variant). [`scripts/ci/test-cpu-static-variants.sh`](../../scripts/ci/test-cpu-static-variants.sh)
(the CI Ubuntu and macOS jobs, and `ci-local.sh`) runs `build-host.sh --cpu-static-variants` into
`build/native-cpu-static`. There the best variant must replace the baseline, and F16 / Q8_0 / Q4_0 matrix
multiplications must match a float reference. The iOS simulator test
(`AppleNativeRuntimeTest.cpuBackendVariantIsChosenOnIos`) checks the choice on Apple silicon.

Manual checks (deferred, `docs/MANUAL_VERIFICATION.md`):

- **A9/A10 iPad** (e.g. iPad 6th or 7th generation): install the showcase, open the Whisper screen on `CPU_ONLY` and
  transcribe the sample. The Xcode console shows `kggml: using ggml CPU backend armv8.0`, and there is no crash.
- **A11+ iPhone and A15+ device**: the console shows `apple_a11` / `apple_a13` / `apple_a15` as the device allows.
- **Benchmark**: compare the chosen variant with the baseline on the benchmark suite
  ([`benchmarks/README.md`](../../benchmarks/README.md)). On a macOS arm64 host, build the runtime with
  `build-host.sh --cpu-static-variants` (and the engines as usual), then run
  `python3 -I scripts/ci/benchmark.py run --cpu-variant armv8.0 --out build/bench-armv8.0` and
  `python3 -I scripts/ci/benchmark.py run --out build/bench-best`, and compare them with
  `python3 -I scripts/ci/benchmark.py compare --baseline build/bench-armv8.0/report.json --current
  build/bench-best/report.json`; `runtime.cpuBackendVariant` in each report names the variant that ran. On an A13+
  iPhone, read the same metrics from the showcase status lines (Whisper Studio, LLM Chat) on `CPU_ONLY`, once with
  `KGGML_CPU_VARIANT=armv8.0` (Xcode scheme, Run, Environment Variables) and once without. Record the
  `transcribeMs` and `decodeTokensPerSecond` medians of both runs in issue #161; the variant must not be slower.

## KleidiAI kernels (arm64)

Arm's [KleidiAI](https://github.com/ARM-software/kleidiai) micro-kernels run ggml's matrix multiplications of Q4_0,
Q4_K, Q8_0, Q6_K and F32 weights (on SME2 cores also multi-row F16 ones, such as attention over an F16 KV cache) with
the dot product, int8 matmul, SVE and SME instructions
(#412). `KGGML_CPU_KLEIDIAI` (default ON for arm64 Android, iOS, macOS and Linux builds) sets ggml's
`GGML_CPU_KLEIDIAI`:

- The sources are the pinned submodule `third_party/kleidiai`, at the release the pinned ggml's
  `src/ggml-cpu/CMakeLists.txt` names (`KLEIDIAI_COMMIT_TAG`; `scripts/ci/verify-ggml-pin.sh` fails when they
  differ). It is handed to ggml's `FetchContent` as `FETCHCONTENT_SOURCE_DIR_KLEIDIAI`, so no build downloads it; a
  checkout without the submodule fails to configure (`git submodule update --init`), or builds without KleidiAI with
  `-DKGGML_CPU_KLEIDIAI=OFF`.
- Every kernel is compiled for its own instruction set and chosen at run time from the CPU's features, so the kernels
  are compiled once (static library `kleidiai`, hidden visibility; its assembly entry points, global in the sources,
  are kept local by the link: `--exclude-libs` on ELF, `-unexported_symbol _kai_*` on Apple) and linked into each CPU
  backend. On Android each dot product module (`armv8.2_1` and up) carries them, about 131 KiB stripped per module
  (`scripts/ci/native-size-budget.txt`); the `armv8.0_1` module is built without them, since it is only loaded on
  cores without the dot product instructions every KleidiAI kernel needs. On iOS the baseline and the `apple_a11` /
  `apple_a13` / `apple_a15` variants share one copy, prelinked into `libkggml_runtime.a`.
- Windows arm64 builds without it: its LLVM clang defines `_MSC_VER`, for which KleidiAI's assembly is written in
  `armasm64` syntax that only MSVC assembles (`docs/KNOWN_LIMITATIONS.md`).
- `kggml_runtime_cpu_kleidiai_active()` / `KggmlRuntime.info().cpuKleidiAi` report whether the kernels run: the
  registered CPU backend reports ggml's `KLEIDIAI` feature and the CPU has the dot product (or SME) instructions.
  The engines' system info strings (`whisper_print_system_info`, `llama_print_system_info`) list `KLEIDIAI = 1`.
  ggml's own variables tune it for experiments: `GGML_KLEIDIAI_SME=0` turns the SME kernels off.

Manual check (deferred, `docs/MANUAL_VERIFICATION.md`): compare the benchmark suite with and without KleidiAI on an
Android device (SM8450 class) and on a macOS arm64 host, for llama Q4_0 and Q4_K_M and Whisper, on `CPU_ONLY`. On a
macOS arm64 host, build the engines once and the runtime with the option set explicitly before each run (the option
is cached in `build/native`, so each configure names it), then run the same scenarios on both builds
(`llama-qwen05-q40` is in the `extended` set, so name the scenarios rather than `--set ci`):

```bash
set -euo pipefail   # stop at the first failed build or mode check, before anything is measured
# ON / OFF: whether a built CPU backend lists the KLEIDIAI feature; fails on a grep error (exit >= 2)
kleidiai_mode() {
  local rc=0
  grep -aq KLEIDIAI "$1" || rc=$?
  case ${rc} in 0) echo ON ;; 1) echo OFF ;; *) return "${rc}" ;; esac
}
./kggml-whisper/native/scripts/build-host.sh --no-tests
./kggml-llama/native/scripts/build-host.sh --no-tests
scenarios=llama-qwen05-q4km,llama-qwen05-q40,whisper-tiny-en-q8
cmake -S kggml-runtime/native --preset macos-arm64 -DKGGML_CPU_KLEIDIAI=ON && cmake --build build/native
found=$(kleidiai_mode build/native/lib/libggml-cpu.dylib)
[[ ${found} == ON ]]
python3 -I scripts/ci/benchmark.py run --scenarios "${scenarios}" --backends cpu --out build/bench-kleidiai
cmake -S kggml-runtime/native --preset macos-arm64 -DKGGML_CPU_KLEIDIAI=OFF && cmake --build build/native
found=$(kleidiai_mode build/native/lib/libggml-cpu.dylib)
[[ ${found} == OFF ]]
python3 -I scripts/ci/benchmark.py run --scenarios "${scenarios}" --backends cpu --out build/bench-no-kleidiai
python3 -I scripts/ci/benchmark.py compare --baseline build/bench-no-kleidiai/report.json \
  --current build/bench-kleidiai/report.json
```

`compare` flags a speed change only beyond its own 15 % threshold and does not count a missing or failed scenario
as a regression, so its exit status decides nothing here: every scenario must have a result in both reports, and
each percentage it prints is checked against this check's 3 % limit by hand. It rounds to one decimal, so a printed
`3.0 %` slowdown counts as over the limit (or compute the change from the unrounded medians in the two reports).

On Android, run the device benchmark (`:kggml-benchmark`,
[`kggml-benchmark/README.md`](../../kggml-benchmark/README.md)) with the `standard` suite (SmolLM2 Q4_0 and Q4_K_M and
Whisper; `smoke` lacks Q4_K_M), once per setting. The APKs bundle the natives, so set the option in the arm64 build
directory (`build-android.sh` keeps it) and rebuild both APKs before each run, or both runs install the same libraries:

```bash
set -euo pipefail   # stop at the first failed build or mode check, before anything is installed or measured
# ON / OFF: whether a built CPU backend lists the KLEIDIAI feature; fails on a grep error (exit >= 2)
kleidiai_mode() {
  local rc=0
  grep -aq KLEIDIAI "$1" || rc=$?
  case ${rc} in 0) echo ON ;; 1) echo OFF ;; *) return "${rc}" ;; esac
}
export ANDROID_NDK_HOME=/path/to/ndk   # the preset's toolchain file reads it
cpu_module=build/native-android-arm64-v8a/lib/libggml-cpu-android_armv8.2_1.so
for mode in OFF ON; do
  cmake -S kggml-runtime/native --preset android-arm64-v8a -DKGGML_CPU_KLEIDIAI=${mode}
  ./gradlew -Pkggml.bundleNative=true :kggml-benchmark-app:assembleDebug :kggml-benchmark-app:assembleDebugAndroidTest
  found=$(kleidiai_mode "${cpu_module}")
  [[ ${found} == "${mode}" ]]   # the module was built in the intended mode
  scripts/bench/run-android-apks.sh --suite standard --out "build/bench-kleidiai-${mode}-android"
done
```

(or the Sauce Labs `real-devices-standard` run with each pair of APKs). Each run has its own output directory, since a
run replaces `device.log` and `summary.md` in its directory. Compare the decoded `reports/*.json` of the two runs, not
`summary.md` (it shows only the fastest and the default configuration and no prompt throughput): for each model take
the same `CPU_ONLY` configuration (threads, flash attention) in both runs and record its `promptTokensPerSecond`,
`generationTokensPerSecond` and Whisper's `transcribeMs` (elapsed milliseconds) and `realTimeFactor` medians in issue
#412; KleidiAI stays on only where
nothing regresses by more than 3 %.

On both platforms, a run that failed, is missing a scenario, or differs from a repeat of itself by more than the
change being judged is inconclusive: rerun both settings before deciding.

## Metal shader libraries

On Apple platforms ggml's Metal backend needs its kernels as an `MTLLibrary`. ggml's embed mode
(`GGML_METAL_EMBED_LIBRARY`) embeds the shader *source* and compiles it on the device: about 13 s on the first launch
after every install or app update of an iPhone 13 (#243). [`cmake/kggml-ggml-metal.cmake`](cmake/kggml-ggml-metal.cmake)
changes that in two ways:

- **Precompiled libraries.** With `KGGML_METAL_PRECOMPILE` (ON whenever Metal is), the build compiles ggml's kernel
  sources with `xcrun metal` / `xcrun metallib` into two libraries for the target SDK (`ios-arm64`,
  `ios-arm64-simulator`, `macos-arm64`) and deployment target, `base` and `bf16` (bfloat kernels, MSL 3.1: iOS 17 /
  macOS 14), and embeds both read-only in `ggml-metal`. The first Metal load picks the one matching the device and
  OS and loads it with `newLibraryWithData:` (`kggml_metal_library_load_precompiled: loaded the precompiled 'bf16'
  Metal library in 0.0xx sec` in the log). The embedded source stays as the fallback for devices with the Metal
  tensor API (M5 / A19 and later, whose kernels need per-device macros) and for a library that fails to load.
- **Lazy loading.** A patched copy of ggml's `ggml-metal-device.m` loads the library the first time a Metal backend
  needs it, not when the backend registers. A `CPU_ONLY` engine and the `AUTO` device probe never load or compile
  Metal code. Configuring checks that the patch still applies (and `scripts/ci/verify-ggml-pin.sh` does on every
  host), so a ggml bump that changes this code fails loudly.

Building needs the Metal shader compiler, which Xcode 26 installs as a separate component:
[`scripts/ci/setup/macos.sh`](../../scripts/ci/setup/macos.sh) downloads it when missing
(`xcodebuild -downloadComponent MetalToolchain`). Without it, configuring fails with that hint;
`-DKGGML_METAL_PRECOMPILE=OFF` builds without precompiled libraries (the shaders are then compiled on the device).
The CTest case `MetalLibraryTest` (macOS host build) checks both: probing devices loads nothing, and the first Metal
backend loads the precompiled library and computes with it.

### Manual check: first Metal load after an install

On a physical iPhone (deferred to the release acceptance pass, `docs/MANUAL_VERIFICATION.md`):

1. Delete the showcase app, then install a fresh build (`scripts/ios/build-sample-apps.sh` or Xcode).
2. Load Whisper `tiny.en` with `CPU_ONLY`. In the Xcode console there is no `ggml_metal_library_compile_all` or
   `kggml_metal_library_load_precompiled` line, and the load takes well under a second (it took 13.4 s on an
   iPhone 13 before #243).
3. Load it again with `Metal` (or `Auto`). The console shows `loaded the precompiled ... Metal library` and no
   `ggml_metal_library_compile_all`; the first Metal load takes well under a second too.

## ggml ABI: `GGML_MAX_NAME`

ggml is built with **`GGML_MAX_NAME=128`** (upstream default: 64). The value sizes `char name[GGML_MAX_NAME]`
inside `struct ggml_tensor`, so it changes the struct's layout: ggml itself and **every** translation unit that
includes `ggml.h` (whisper.cpp, llama.cpp, stable-diffusion.cpp, the Kggml wrappers, JNI bridges and tests) must
use the same value, or they read each other's tensors at the wrong offsets. 128 is required by
`stable-diffusion.cpp` (`static_assert(GGML_MAX_NAME >= 128)` in `src/ggml_extend.hpp`; its tensor names exceed 64
characters) and is what its upstream build uses; whisper.cpp and llama.cpp work with any value >= 64.

How it is propagated:

- `CMakeLists.txt` adds `GGML_MAX_NAME=128` as a **PUBLIC** compile definition to every ggml target
  (`ggml-base`, `ggml`, `ggml-cpu`, backends) and to `kggml_runtime` (which is `kggml::ggml` in the monolithic Apple
  layout). It is therefore part of the exported targets' `INTERFACE_COMPILE_DEFINITIONS`: everything that links
  `kggml::runtime` / `kggml::ggml` (the whisper, llama and diffusion native builds, their JNI bridges and tests)
  compiles with it automatically.
- `kggml-runtime-config.cmake` exposes `KGGML_GGML_MAX_NAME` and fails if the exported `kggml::runtime` target does
  not carry the definition; `:kggml-diffusion` refuses to configure against a runtime built with less than 128.
- The Kotlin/Native cinterop `.def` files only include the `kggml_*.h` C ABIs, never `ggml.h`, so they are not
  affected. Code that compiles against the installed ggml headers **without** these CMake targets must pass
  `-DGGML_MAX_NAME=128` itself.
- `tests/test_abi.cpp` asserts the compile-time value, round-trips a 100-character tensor name through
  `ggml_set_name()` / `ggml_get_name()` of the shared library and checks that the library's `sizeof(ggml_tensor)`
  (`ggml_tensor_overhead()`) matches the consumer's.

## PCM conversion

[`include/kggml_pcm.h`](include/kggml_pcm.h) is the PCM converter every speech engine shares (#402): `:kggml-whisper`'s
`kggml_whisper_pcm_*` / `kggml_whisper_resampler_*` forward to it, so the process holds one copy.
`kggml_pcm_convert()` (one-shot) and `kggml_pcm_resampler_*` (streaming) convert interleaved Float32 or Int16 input
(Int16 is divided by 32768) with 1–8 channels (averaged to mono) from 1–384 kHz to mono Float32 at any rate in the
same range; `kggml_pcm_s16_to_f32()` and `kggml_pcm_downmix_f32()` are the stateless steps on their own. None of
them needs `kggml_runtime_init()`.

- `KGGML_RESAMPLE_SINC` (default) is a rational polyphase Kaiser-windowed sinc filter. Its cutoff sits just below
  the output Nyquist frequency, and every phase is normalized to unity DC gain. Against an ideal 16 kHz sine, the
  maximum error is below 2·10⁻³ for 44.1 and 48 kHz input. A 12 kHz tone at 48 kHz is suppressed to an RMS below
  10⁻³.
- `KGGML_RESAMPLE_LINEAR` is 2-tap interpolation without anti-aliasing.
- Streaming output is bit-identical to one-shot output for any chunking. Converting N input frames produces
  exactly `ceil(N · out_rate / in_rate)` output frames.

`tests/test_pcm.cpp` and `tests/test_pcm_resampler.cpp` cover it; the libFuzzer targets live with the whisper engine
(`kggml-whisper/native/tests/fuzz`, which compiles these sources).

## Presets

| Preset | Notes |
| --- | --- |
| `linux-x64`, `macos-arm64`, `windows-x64` | Host builds with tests into `<repo>/build/native`. Portable CPU flags: AVX2 on x86; the compiler default on Apple arm64 (Metal + Accelerate + BLAS) |
| `linux-arm64` | Host build with tests on an aarch64 Linux machine, `-march=armv8.2-a+dotprod+fp16` |
| `linux-arm64-cross` | The same, cross-compiled on x86_64 Linux into `<repo>/build/native-linux-aarch64` (`g++-aarch64-linux-gnu`; CTest runs under `qemu-aarch64` from `qemu-user`). `build-host.sh --target linux-aarch64` picks it |
| `windows-arm64` | Windows on ARM, built with LLVM clang for the MSVC ABI (ggml rejects `cl.exe` for ARM), no tests. Run [`scripts/build-windows-arm64.cmd`](scripts/build-windows-arm64.cmd), which sets up the MSVC arm64 environment through [`scripts/windows-arm64-env.cmd`](scripts/windows-arm64-env.cmd). The engines' own `windows-arm64` presets and `build-windows-arm64.cmd` link against this build (`<repo>/build/native-windows-arm64`) |
| `android-arm64-v8a` | Every ggml CPU variant (ARMv8.0 ... ARMv9.2 + SME), the best one loaded at run time. Needs `ANDROID_NDK_HOME` |
| `android-x86_64` | One SSE4.2 baseline CPU module (the x86_64 Android ABI guarantees nothing higher) |
| `ios-device`, `ios-simulator-arm64`, `macos-static` | Xcode generator, monolithic prelinked static `libkggml_runtime.a` (`build/native-<preset>/apple-static/`, copied to `build/native-apple/<slice>/` by `build-apple-static.sh`), Metal (precompiled libraries, [Metal shader libraries](#metal-shader-libraries)) + Accelerate. `macos-static` is the macOS arm64 slice. The iOS slices link the A11 / A13 / A15 CPU variants ([CPU variants (iOS)](#cpu-variants-ios)) |

Options: `KGGML_ENABLE_VULKAN` (OFF in every preset, and forced OFF when the Vulkan SDK or `glslc` is missing;
`build-host.sh --vulkan` turns it on for a host build. Published artifacts get Vulkan from the `kggml-runtime-vulkan`
add-on module instead),
`KGGML_ENABLE_METAL`, `KGGML_METAL_PRECOMPILE` (ON with Metal; see [Metal shader libraries](#metal-shader-libraries)), `KGGML_ENABLE_BLAS`, `KGGML_ENABLE_COREML` (a compile-time capability flag only),
`KGGML_ARM_ARCH`, `KGGML_ARM_I8MM` (OFF: there is no runtime CPU dispatch without `GGML_BACKEND_DL`, so `+i8mm`
would raise SIGILL on cores such as Cortex-A76 and Apple M1), `KGGML_X86_LEVEL`, `KGGML_RUNTIME_PORTABLE_CPU`
(OFF means `-march=native`), `KGGML_CPU_BACKEND_DL` / `KGGML_CPU_ALL_VARIANTS` (ON on Android; see
[CPU backend variants](#cpu-backend-variants-android); `KGGML_ARM_ARCH` and `KGGML_ARM_I8MM` do not apply when every
variant is built), and `KGGML_CPU_STATIC_VARIANTS` (ON for iOS; see [CPU variants (iOS)](#cpu-variants-ios)).

### Windows: MSVC C++ runtime compatibility

Every MSVC (or clang targeting the MSVC ABI) build here, in the GPU add-ons and in the whisper, llama and diffusion
engines defines `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR`, through the shared
[`cmake/kggml-common.cmake`](cmake/kggml-common.cmake) that every Kggml native project includes after `project()`
(with the Android 16 KB page / unversioned soname flags, C++17, PIC, install RPATH and output directories). MSVC 19.40 (Visual Studio 2022 17.10) and later otherwise emit a `constexpr`
`std::mutex` constructor that needs `msvcp140.dll` 14.40 or newer. A host process that loads an older copy first,
such as a JVM that bundles its own `msvcp140.dll` (OpenJDK 22.0.1 ships 14.36), would then crash with an access
violation in `msvcp140.dll` on the first mutex use, during `KggmlRuntime.acquire()` (#65).

## Build and test

```bash
git submodule update --init --recursive

# Host build + tests (from the repo root)
kggml-runtime/native/scripts/build-host.sh            # --vulkan, --no-tests, --skip-ctest, --clean, --install <prefix>
ctest --test-dir build/native --output-on-failure

# The same steps with presets
cmake -S kggml-runtime/native --preset linux-x64
cmake --build build/native -j"$(nproc)"

# Android (stages jniLibs under build/native-android-jniLibs/<abi>/)
ANDROID_NDK_HOME=/path/to/ndk kggml-runtime/native/scripts/build-android.sh

# iOS + macOS arm64 (macOS + Xcode) → build/native-apple/<slice>/libkggml_runtime.a
kggml-runtime/native/scripts/build-apple-static.sh   # --coreml to advertise the CoreML capability
./scripts/ios/build-apple-static.sh                  # the runtime and every engine, each skipped when already built

# Gradle helpers (opt-in, not part of `check`)
./gradlew :kggml-runtime:buildNativeHost :kggml-runtime:nativeCtest
```

## Kotlin bindings

`com.donfuldauer.kggml.runtime.KggmlRuntime` (in `kggml-runtime/src/`) exposes the C ABI to Kotlin:
`acquire()` (ref-counted `RuntimeHandle`), `isInitialized()`, `backends()`, `availableBackends()`, `resolveBackend()`,
`recommendedThreadCount()`, `hardwareThreadCount()` and `info()`. Native status codes become typed
`InferenceException`s.

| Platform | Binding | Library loading |
| --- | --- | --- |
| Android | JNI (`jniMain`) | `System.loadLibrary("kggml_runtime_jni")` from the AAR's jniLibs |
| JVM Desktop | JNI (`jniMain`) | `-Dkggml.native.path=<dir>` (or `KGGML_NATIVE_PATH`), else extracted from the jar's `/kggml/native/<os>-<arch>/` (listed in `index.txt` in load order), else `java.library.path`. Each engine jar carries its own libraries the same way (`index-<engine>.txt`, #389), extracted next to the runtime's |
| iOS, macOS (`appleMain`) | cinterop (`src/nativeInterop/cinterop/kggmlRuntime.def`) | Static: the klib embeds `libkggml_runtime.a` (`-staticLibrary`) and the `.def` lists the system frameworks (Metal, MetalKit, Foundation, Accelerate, `libc++`), so the Kotlin/Native final link of a consumer's framework or test executable needs nothing else |

```bash
# JVM tests against build/native/lib, including C++ fault injection across JNI.
# Without -Pkggml.requireNative the native-backed cases are skipped when build/native is missing.
./gradlew :kggml-runtime:jvmTest -Pkggml.requireNative=true

# Package release (no test hooks) natives: host libs into the JVM jar, arm64-v8a + x86_64 into the AAR.
ANDROID_HOME=/path/to/sdk ./gradlew :kggml-runtime:assemble -Pkggml.bundleNative=true

# iOS / macOS (macOS): build the static libraries first; without them the klibs carry no native code and the Apple test
# tasks are skipped (-Pkggml.requireNative=true or -Pkggml.release=true fails the cinterop task instead).
kggml-runtime/native/scripts/build-apple-static.sh && ./gradlew :kggml-runtime:iosSimulatorArm64Test
```

By default the JVM jar bundles only the host platform it was built on. `-Pkggml.extraJvmNativeResources=<dir>[,...]`
(with `bundleNative`) adds the `kggml/native/<platform>/` directories staged on other hosts, and
`-Pkggml.nativePlatform=<os>-<arch>` stages a cross-built runtime (`linux-aarch64`, `windows-aarch64`) instead of the
host's. The release workflow uses both to ship `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`
and `macos-aarch64` in one jar.

## Status codes

Codes `0..6` of `kggml_status` match `com.donfuldauer.kggml.core.NativeErrorCode`, so Kotlin can pass them
straight to `InferenceException.fromNativeError`. Runtime-only codes are `NOT_INITIALIZED = 100`,
`BUFFER_TOO_SMALL = 101` and `UNKNOWN = 102`. Kotlin turns these into `NativeFailureException` and keeps the
raw code. Every `extern "C"` entry point catches C++ exceptions and maps them as follows:

- `std::bad_alloc` → `OUT_OF_MEMORY`
- any other `std::exception` → `NATIVE_FAILURE`
- anything else → `UNKNOWN`

The message is stored thread-locally and is read with `kggml_runtime_last_error()`.
