### Platforms & distribution

- **Kotlin/Native macOS for every module** (#93): `kggml-whisper`, `kggml-llama`, `kggml-diffusion`, `kggml-model-manager` and the GPU add-ons (no-ops there) now publish a `macosArm64` klib next to `kggml-core-api` and `kggml-runtime`, so a Kotlin/Native macOS app or command-line tool on Apple silicon (macOS 13.3+) uses the engines with the same dependencies as on iOS. The klibs carry the native code as static libraries with one ggml: CPU (Accelerate / NEON), Metal, and Core ML for the Whisper encoder with the same Metal → CPU fallback as on iOS. `WhisperEngine.observeAppLifecycle` and `IosMemoryPressureObserver` stay iOS-only; on macOS feed a `ManualMemoryPressureObserver` yourself.

### Upgrading

- `WhisperEngine.observeAppLifecycle` is unchanged but stays iOS-only (#93): its ABI dump entry is now marked for the iOS targets, since `kggml-whisper` also compiles for `macosArm64`. Call it from your `iosMain` source set, not from a shared `appleMain` that you also build for macOS.
