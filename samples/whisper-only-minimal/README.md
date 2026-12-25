# `whisper-only-minimal`

Standalone minimal Android + iOS + JVM desktop app (`1.0.0`), plus a Kotlin/Native macOS command-line executable, that depends **only** on
`com.donfuldauer:kggml-bom` and `com.donfuldauer:kggml-whisper` (which brings `kggml-runtime`): from this Kggml
checkout on `main`, or the published version from Maven Central at a release tag ([samples/README.md](../README.md)). It exists for two reasons:

1. **Binary symbol leakage verification** (AGENTS.md §2.1): its shipped binaries must contain zero `llama.cpp`,
   `libmtmd` or `stable-diffusion.cpp` symbols, no GPU add-on (`ggml-vulkan` / `ggml-opencl` libraries or the
   `kggml-runtime-vulkan` / `kggml-runtime-opencl` classes), and exactly one copy of every `ggml` symbol (in the
   `kggml-runtime` libraries). `verifyMinimalDependencies` (part of `check`) fails if `kggml-llama` or
   `kggml-diffusion` is ever resolved; `scripts/audit-binary-symbols.sh` (via `scripts/ci/audit-minimal-sample.sh`)
   is available as a one-off script to inspect the built artifacts.
2. **Manual verification** of `WhisperEngine` on devices: PCM file transcription, the runtime
   `ComputeBackend` toggle and the iOS background `CPU_ONLY` path.

The UI uses only platform toolkits (`android.widget`, UIKit, Swing), no Compose/AndroidX; on Kotlin/Native macOS the
sample is a command-line tool ([macOS (Kotlin/Native)](#macos-kotlinnative)).

| Feature | Android | iOS | Desktop |
| --- | --- | --- | --- |
| Transcribe a PCM file (16-bit / float WAV, or raw 16 kHz mono s16le `.pcm`) | ✓ | ✓ | ✓ |
| Pick a whisper model (`.bin`) already in the app's folder, or a custom path | ✓ (radio list) | ✓ (Model menu) | ✓ (radio list, Rescan folder) |
| Backend toggle: CPU only / GPU (`GPU_METAL` on iOS / macOS, `GPU_VULKAN` elsewhere) / Auto | ✓ | ✓ | ✓ |
| Backend switch reuses the engine (`WhisperEngine.reinitialize`) | ✓ | ✓ | ✓ |
| Engine follows the app lifecycle (GPU → `CPU_ONLY` in the background) | — | ✓ (`observeAppLifecycle`; if the switch fails, nothing is transcribed and the reason is shown) | — |
| Background transcription test mode | — | ✓ | — |

The sample ships no Vulkan add-on (`kggml-runtime-vulkan`), so on Android and Linux / Windows the GPU option runs on
the CPU, unless the desktop runtime was built with Vulkan linked in (`build-host.sh --vulkan`).

Shared logic (WAV/PCM parsing, the engine session, the background test runner) lives in `commonMain` and is
covered by `commonTest` with fake engines.

## Models and audio

Not committed (license / size). Use e.g. `ggml-tiny.en.bin` from the whisper.cpp model repository (MIT) and
`jfk.wav` from `kggml-whisper/native/third_party/whisper.cpp/samples/` (16 kHz mono 16-bit).

The screen lists every whisper model (`.bin`) in the app's folder (Android: external files directory; iOS:
Documents) next to **Custom path**, rescanning when the app returns to the foreground. It starts on
`ggml-tiny.en.bin` when that is there, otherwise on the first model found; the path field always holds the model in
use and can be edited.

## Android

```bash
(cd samples/whisper-only-minimal && ./gradlew :androidApp:installDebug)
adb push ggml-tiny.en.bin jfk.wav /sdcard/Android/data/com.donfuldauer.kggml.samples.whisper/files/
# Optional scripted run:
adb shell am start -n com.donfuldauer.kggml.samples.whisper/.MainActivity --es backend CPU_ONLY --ez autostart true
```

## iOS

`iosApp/iosApp.xcodeproj` is the Xcode host app (UIKit app delegate, product `WhisperMinimalApp`). Its first build
phase runs `iosApp/scripts/xcode-kotlin-framework.sh`, which compiles the static `WhisperOnlyMinimal.framework`
(`embedAndSignAppleFrameworkForXcode`). Kggml's native code comes in with it: the Apple klibs of `kggml-runtime` and
`kggml-whisper` carry their static libraries, so the app links only that framework plus system frameworks (Metal,
MetalKit, Accelerate, CoreML, Foundation, `libc++`). Against this checkout, build its Apple static libraries first
(`./scripts/ios/build-apple-static.sh whisper`); the iOS link tasks fail early naming that script when they are
missing.

```bash
open samples/whisper-only-minimal/iosApp/iosApp.xcodeproj
```

In Xcode pick a simulator, or your iPhone after choosing your team under *Signing & Capabilities* (the project
leaves `DEVELOPMENT_TEAM` empty), and run. From the command line: `./scripts/ios/build-sample-apps.sh all
whisper-only-minimal` (unsigned simulator and device builds, as CI does).

`Info.plist` enables *UIFileSharingEnabled* and *LSSupportsOpeningDocumentsInPlace*: copy `ggml-tiny.en.bin` and
`jfk.wav` into the app's Documents folder with Finder or the Files app (or `xcrun devicectl` / `xcrun simctl
get_app_container booted com.donfuldauer.kggml.samples.whisper data` on the simulator); the **Model** menu lists the
models found there.

## Physical iOS background `CPU_ONLY` verification (Phase 2 exit criterion)

Goal: confirm that `ComputeBackend.CPU_ONLY` (`whisper_context_params.use_gpu = false`) keeps transcribing
while the app is in the background, without Metal `MTLCommandBufferErrorDomain` / `accessRevoked` aborts. This
needs a **physical device** (the simulator does not revoke GPU access).

1. Install the host app on an iPhone (Release or Debug), with the model and audio in Documents.
2. Select **CPU only**, tap **Transcribe** once and confirm the result shows
   `ran on CPU_ONLY (use_gpu=false)` and the expected text.
3. Tap **Background test (20 s)** and immediately press the Home button / swipe home (or lock the device).
4. Wait ~30 s, return to the app and read the log. Each line is
   `#n [background|foreground] CPU_ONLY use_gpu=false <ms> ms: <text>`; the last line must start with
   `PASS:` and report at least one background run completed. The same lines are written with `NSLog`
   (`kggml-whisper-bg-test`), visible in Console.app while the device is attached.
5. In Xcode's device logs / Console.app, confirm there is no `MTLCommandBufferErrorDomain`,
   `accessRevoked` or `Execution of the command buffer was aborted` entry and that the app did not crash
   (no new crash report under *Settings → Privacy → Analytics Data*).
6. Optional (lifecycle fallback): select **GPU (Metal)**, repeat steps 3–5. The engine is switched to
   `CPU_ONLY` on `UIApplicationDidEnterBackgroundNotification`, so background runs must also report
   `use_gpu=false`. A run that was executing on the GPU at the transition may be reported as
   `ABORTED (GPU run at background transition)`; it does not fail the test, but every other background run
   must succeed.

Record the device model, iOS version, model file, the summary line and the commit SHA in the Phase 2 gate
issue / PR.

## Manual check: a Maven-only iOS app on an iPhone

Goal (#285): an iOS app whose shared module depends only on the Maven Central coordinates (`kggml-bom` +
`kggml-whisper`), with no Kggml download, Swift package, embedded framework or search path, links and runs Whisper on
a **physical iPhone** with Metal, Core ML and `CPU_ONLY`. CI covers the simulator and unsigned device builds
(`samples-at-tag.yml`); this needs a real device and a signing team.

1. On a Mac with Xcode, copy this sample out of the repository at the first release tag that includes #285 (outside
   a checkout it builds with `kggml.sdk=central`, at the `kggml` version in `gradle/libs.versions.toml`):
   `git checkout v<version> && cp -R samples/whisper-only-minimal ~/kggml-ios-check`. Check that nothing besides the
   static `WhisperOnlyMinimal.framework` and system frameworks is linked or embedded (Xcode, target `iosApp`,
   *Build Phases*).
2. Open `~/kggml-ios-check/iosApp/iosApp.xcodeproj`, choose your team under *Signing & Capabilities*, pick the
   iPhone and run. The build must need no other step.
3. Copy `ggml-tiny.en.bin`, its Core ML encoder `ggml-tiny.en-encoder.mlmodelc` (whisper.cpp's
   `models/generate-coreml-model.sh`) and `jfk.wav` into the app's Documents ([iOS](#ios)).
4. Transcribe `jfk.wav` with each backend; each gives the expected text and the result line names the backend it ran
   on: **CPU only** `ran on CPU_ONLY (use_gpu=false)`, **GPU (Metal)** `ran on GPU_METAL`, **Auto** `ran on
   NPU_COREML` (the Core ML encoder next to the model).
5. In Console.app, while the device is attached, no `another copy of ggml is loaded in this process` warning appears
   and the app does not crash.

Record the device model, iOS version, Kggml version and the three result lines in #285.

## Desktop (macOS, Linux, Windows)

A Swing window (`WhisperSamplePanel`) with the same controls; the model folder is `-Dkggml.models.dir`, else
`KGGML_MODELS_DIR`, else `~/.kggml/models` (where the showcase downloads models, so they appear here too).

```bash
(cd samples/whisper-only-minimal && ./gradlew runDesktop -Pkggml.native.path=/path/to/runtime-libs -Pkggml.whisper.native.path=/path/to/whisper-libs)
# Scripted run, like the Android intent extras:
(cd samples/whisper-only-minimal && ./gradlew runDesktop -Pkggml.native.path=/path/to/runtime-libs -Pkggml.whisper.native.path=/path/to/whisper-libs --args="--model /path/ggml-tiny.en.bin --audio /path/jfk.wav --backend CPU_ONLY --autostart")
```

### Manual check: desktop natives from the published jars

Since #389 the `kggml-whisper`, `kggml-llama` and `kggml-diffusion` JVM jars carry their own native libraries, so the
desktop apps run on the published artifacts with no native path. Check it on macOS arm64 and Windows x86_64 (the
platforms CI cannot load from a jar) with `-Pkggml.sdk=central`, which resolves the published jars instead of this
checkout's projects:

- **Which build:** a release containing #389 once `gradle/libs.versions.toml` (here and in `samples/kggml-showcase`)
  names it. For a nightly snapshot before that, set the `kggml` version in both catalogs to the snapshot version and
  add the snapshot repository to both samples' `settings.gradle.kts`, as in
  [RELEASING.md, "Nightly snapshots"](../../docs/RELEASING.md#nightly-snapshots).
- **Whisper:**

  ```bash
  (cd samples/whisper-only-minimal && ./gradlew runDesktop -Pkggml.sdk=central --args="--model /path/ggml-tiny.en.bin --audio /path/jfk.wav --backend CPU_ONLY --autostart")
  ```

  Pass when the JFK sentence is transcribed.
- **Llama and diffusion:** run the showcase (`(cd samples/kggml-showcase && ./gradlew run -Pkggml.sdk=central)`), then
  load a GGUF chat model in **LLM Chat** and send one prompt, and load a diffusion model in **Diffusion Image Studio**
  and generate one image ([showcase README](../kggml-showcase/README.md)). Pass when a reply streams and the image
  appears.

Each passes only with no `kggml.*native.path` property or `KGGML_*NATIVE_PATH` variable set and no
`UnsatisfiedLinkError`.

## macOS (Kotlin/Native)

`macosArm64` builds the sample as a command-line executable (`src/macosMain`, #372) that transcribes one PCM file with
the shared session code's parser and prints the backend it ran on, why it fell back (when it did) and every segment
with its time range:

```text
whisper-only-minimal <model.bin> <audio.wav|audio.pcm> [--backend CPU_ONLY|GPU|AUTO]
```

`--backend` defaults to `CPU_ONLY`; `GPU` is `GPU_METAL`. The exit status is `0` on success, `1` when the model, the
audio or the transcription failed, and `2` for a malformed command line. Like the iOS framework it links only
`kggml-bom` + `kggml-whisper`: the Apple klibs of `kggml-runtime` and `kggml-whisper` carry their static libraries, so
the executable needs no other library. Against this checkout, build its Apple static libraries (macOS slice) first:

```bash
./scripts/ios/build-apple-static.sh whisper
(cd samples/whisper-only-minimal && ./gradlew linkReleaseExecutableMacosArm64)
samples/whisper-only-minimal/build/bin/macosArm64/releaseExecutable/whisper-only-minimal.kexe \
  ggml-tiny.en.bin kggml-whisper/native/third_party/whisper.cpp/samples/jfk.wav --backend AUTO
```

It prints, for example (timings vary by machine):

```text
Audio: …/jfk.wav (16000 Hz, 1 channel(s), 11000 ms)
Model: ggml-tiny.en.bin
Requested AUTO, ran on GPU_METAL (use_gpu=true)
1 segment(s) in 412 ms
[00:00.000 --> 00:10.500] And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

`./gradlew macosArm64Test` runs the shared tests and `MacosCommandLineTest` on the Mac: the command line against the
real engine (a synthetic model generated at test time), reading whisper.cpp's `samples/jfk.wav` from the checkout's
submodule, or the WAV named by `-Pkggml.sample.fixtureWav`. With `-Pkggml.requireNative=true` (CI) a missing fixture
fails the test. CI (macOS job, `ci_samples_packaging`) then links the release executable and audits it
(`./scripts/ci/audit-minimal-sample.sh macos`).

## Binary symbol audit (one-off)

```bash
# Android: self-test of the audit + release APK + audit of every ABI
./scripts/ci/audit-minimal-sample.sh android
# iOS (macOS, after linkDebugFrameworkIos*): the linked WhisperOnlyMinimal.framework, one ggml and no llama / diffusion
./scripts/ci/audit-minimal-sample.sh ios
# Desktop: app jar + runtime classpath
./scripts/ci/audit-minimal-sample.sh desktop
# macOS (after linkReleaseExecutableMacosArm64): the command-line executable, one ggml and no llama / diffusion
./scripts/ci/audit-minimal-sample.sh macos
# Or via ci-local.sh
./scripts/ci-local.sh --only sample-audit
# Direct use
./scripts/audit-binary-symbols.sh apk <app.apk> [abi ...]
./scripts/audit-binary-symbols.sh ios <x.framework | mach-o> ...
./scripts/audit-binary-symbols.sh elf <dir> ...
./scripts/audit-binary-symbols.sh jars <dir>
```

## Tests

```bash
(cd samples/whisper-only-minimal && ./gradlew check)                  # commonTest + MainActivityTest (Robolectric) + desktopTest + dependency audits
(cd samples/whisper-only-minimal && ./gradlew iosSimulatorArm64Test)  # macOS (Kggml's native code comes with the klibs)
./scripts/ci/run-android-instrumented.sh                              # on a device / emulator, real native libraries
./scripts/tests/test-audit-binary-symbols.sh                          # audit script incl. negative (forbidden symbol) cases
```

- `RealWhisperSampleTest` (commonTest) runs `WhisperSampleSession` on the real engine with the synthetic
  `TinyWhisperModel`: CPU-only runs, engine reuse vs. replacement, a 44.1 kHz stereo WAV, typed load errors. It runs on
  the iOS simulator, Android devices and desktop (host builds), and skips in Android local unit tests.
- `MainActivityTest` (`androidApp/src/sharedTest`, Espresso) runs under Robolectric (native runtime unavailable: the
  status and transcription failures are shown, never a crash) and on a device (real transcription from intent extras
  and from edited paths). Test dependencies never reach the audited app APK.
- `WhisperSamplePanelTest` (`src/desktopTest`) drives the Swing panel headlessly: runtime status, model picker (hint,
  preselection, choose / type / custom path, rescan), a missing audio file, and a real transcription of a folder model
  (with `-Pkggml.requireNative=true` the native libraries must load). `RealWhisperSampleTest` runs on desktop too.
