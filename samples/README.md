# Kggml samples

Both samples are standalone Gradle projects (`APP_VERSION=1.0.0`) that consume the Kggml SDK through
`com.donfuldauer:kggml-bom`, at the version `kggml` in their `gradle/libs.versions.toml` pins, with zero local project
references. They are never published. That version is the newest release (`0.2.0`, from Maven Central) or, from the
release pull request on (and earlier by hand), the release in preparation, which they resolve from **Maven local**
(checked first) until Maven Central serves it. Publish it there from the repository root and pass the checkout's
native libraries to the sample build ([docs/RELEASING.md, "The samples' Kggml
version"](../docs/RELEASING.md#the-samples-kggml-version)):

```bash
./scripts/ci/samples-sdk.sh publish        # ./gradlew publishToMavenLocal -PVERSION_NAME=<the samples' version>
(cd samples/kggml-showcase && ./gradlew run $(../../scripts/ci/samples-sdk.sh gradle-args))
```

| Sample | Targets | Purpose |
| --- | --- | --- |
| [kggml-showcase](kggml-showcase/README.md) | Android, iOS, JVM Desktop (Compose Multiplatform; the Android app adds the Vulkan and OpenCL GPU add-ons) | Five functional screens: **Hardware Backend Inspector** (`KggmlRuntime`), **Model Manager** (catalog, resumable / verified downloads, header metadata + peak-RAM estimate, manual / OS low-memory eviction), **Live Whisper Dictation & Audio Studio**, **LLM Chat, Structured Output & Vision** (streaming chat, thread / GPU-layer controls, KV snapshots, JSON-schema extraction, embeddings, in-memory VLM images) and **Diffusion Image Studio** (steps / CFG / seed, live progress, cancel, PNG export). |
| [whisper-only-minimal](whisper-only-minimal/README.md) | Android, iOS, JVM Desktop (platform UI toolkits) | Minimal app depending only on `com.donfuldauer:kggml-bom:0.2.0` + `com.donfuldauer:kggml-whisper`: PCM file transcription, runtime `ComputeBackend` toggle and an iOS background `CPU_ONLY` test mode. `verifyMinimalDependencies` (part of `check`) fails if `kggml-llama`, `kggml-diffusion`, or GPU add-ons are ever resolved, and `scripts/ci/audit-minimal-sample.sh` provides a one-off binary symbol leakage audit (`scripts/audit-binary-symbols.sh`). |

## Running

```bash
# JVM Desktop
(cd samples/kggml-showcase && ./gradlew run)
(cd samples/whisper-only-minimal && ./gradlew runDesktop)

# Android APKs (published AARs already bundle arm64-v8a / x86_64 native libraries; a Maven local publish only with
# -Pkggml.bundleNative=true)
(cd samples/kggml-showcase && ./gradlew :androidApp:assembleDebug)
(cd samples/whisper-only-minimal && ./gradlew :androidApp:assembleDebug)

# iOS static frameworks (macOS; downloads the published XCFrameworks automatically, or takes
# -Pkggml.xcframeworks.dir=<checkout>/build/native-ios for a version not released yet)
(cd samples/kggml-showcase && ./gradlew linkDebugFrameworkIosSimulatorArm64)
(cd samples/whisper-only-minimal && ./gradlew linkDebugFrameworkIosSimulatorArm64)
```

Without native libraries (e.g. desktop engines when no native path is configured) the inspector or screen shows a
"Native runtime unavailable" state instead of crashing.

## Tests

```bash
(cd samples/kggml-showcase && ./gradlew check)         # commonTest + desktopTest + Robolectric + iOS (macOS)
(cd samples/whisper-only-minimal && ./gradlew check)   # commonTest + desktopTest + Robolectric + dependency audits + iOS (macOS)
```
