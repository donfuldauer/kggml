# Kggml samples

Both samples are standalone Gradle projects (`APP_VERSION=1.0.0`) that consume the Kggml SDK through
`com.donfuldauer:kggml-bom`. They are never published. Where Kggml comes from depends on where the sample is
(`kggml.sdk`, [docs/RELEASING.md, "The samples' Kggml version"](../docs/RELEASING.md#the-samples-kggml-version)):

- **From a release tag**, everything comes from Maven Central, at the version `kggml` in the sample's
  `gradle/libs.versions.toml` (the release itself): no Kggml build, no native build.

  ```bash
  git checkout v0.4.0
  cd samples/kggml-showcase && ./gradlew run
  ```

- **On `main`** (and any development branch) the samples build against this checkout, a Gradle included build: its
  modules, its host native libraries and, on macOS, its Apple static libraries (which the iOS klibs embed). Build
  those first, then run the sample:

  ```bash
  ./kggml-runtime/native/scripts/build-host.sh   # + kggml-{whisper,llama,diffusion}/native/scripts/build-host.sh
  ./scripts/ios/build-apple-static.sh            # macOS, for the iOS targets (argument whisper: the minimal sample only)
  cd samples/kggml-showcase && ./gradlew run
  ```

  Pass `-Pkggml.sdk=central` (or set `KGGML_SDK=central`) to use the published version from Maven Central instead.
  That is not supported on `main`, whose sample code may already use API that is not released yet.

| Sample | Targets | Purpose |
| --- | --- | --- |
| [kggml-showcase](kggml-showcase/README.md) | Android, iOS, JVM Desktop (Compose Multiplatform; the Android app adds the Vulkan and OpenCL GPU add-ons) | Five functional screens: **Hardware Backend Inspector** (`KggmlRuntime`), **Model Manager** (catalog, resumable / verified downloads, header metadata + peak-RAM estimate, manual / OS low-memory eviction), **Live Whisper Dictation & Audio Studio**, **LLM Chat, Structured Output & Vision** (streaming chat with a choice of chat template, thinking switch, template variables and the rendered prompt, thread / GPU-layer controls, KV snapshots, JSON-schema extraction, embeddings, in-memory VLM images, token scoring) and **Diffusion Image Studio** (steps / CFG / seed, sizes checked against the model, live progress, cancel, PNG export). Every engine screen shows the device-profile settings the engine runs with and why it fell back from the GPU. |
| [whisper-only-minimal](whisper-only-minimal/README.md) | Android, iOS, JVM Desktop (platform UI toolkits), Kotlin/Native macOS (command line) | Minimal app depending only on `com.donfuldauer:kggml-bom:0.4.0` + `com.donfuldauer:kggml-whisper`: PCM file transcription, runtime `ComputeBackend` toggle, an iOS background `CPU_ONLY` test mode and a `macosArm64` command-line executable. `verifyMinimalDependencies` (part of `check`) fails if `kggml-llama`, `kggml-diffusion`, or GPU add-ons are ever resolved, and `scripts/ci/audit-minimal-sample.sh` provides a one-off binary symbol leakage audit (`scripts/audit-binary-symbols.sh`). |

## Running

```bash
# JVM Desktop
(cd samples/kggml-showcase && ./gradlew run)
(cd samples/whisper-only-minimal && ./gradlew runDesktop)

# Android APKs (published AARs bundle the arm64-v8a / x86_64 native libraries; against the checkout pass
# -Pkggml.bundleNative=true to build and package them: for the showcase that compiles six native projects, so allow
# plenty of memory or add --max-workers=2)
(cd samples/kggml-showcase && ./gradlew :androidApp:assembleDebug)
(cd samples/whisper-only-minimal && ./gradlew :androidApp:assembleDebug)

# iOS static frameworks (macOS). Kggml's native code comes with the klibs: from Maven Central at a release tag, from the
# checkout's build/native-apple (scripts/ios/build-apple-static.sh) on main. The Xcode apps link nothing else.
(cd samples/kggml-showcase && ./gradlew linkDebugFrameworkIosSimulatorArm64)
(cd samples/whisper-only-minimal && ./gradlew linkDebugFrameworkIosSimulatorArm64)

# Kotlin/Native macOS command-line executable (macOS; the checkout's Apple static libraries include the macOS slice)
(cd samples/whisper-only-minimal && ./gradlew linkReleaseExecutableMacosArm64)
samples/whisper-only-minimal/build/bin/macosArm64/releaseExecutable/whisper-only-minimal.kexe ggml-tiny.en.bin jfk.wav
```

Kggml's native code is linked into an app once: the samples get it from the Kggml dependencies (on Apple platforms
inside the klibs) and must not add another copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp ([root README, "One ggml per
app"](../README.md#one-ggml-per-app)). On a Mac both samples run as JVM desktop apps, and `whisper-only-minimal` also
builds a Kotlin/Native macOS command-line executable ([whisper-only-minimal, "macOS (Kotlin/Native)"](whisper-only-minimal/README.md#macos-kotlinnative)).

Without native libraries (e.g. desktop engines when no native path is configured) the inspector or screen shows a
"Native runtime unavailable" state instead of crashing.

## Tests

```bash
(cd samples/kggml-showcase && ./gradlew check)         # commonTest + desktopTest + Robolectric + iOS (macOS)
(cd samples/whisper-only-minimal && ./gradlew check)   # commonTest + desktopTest + Robolectric + dependency audits + iOS and macOS native (macOS)
```
