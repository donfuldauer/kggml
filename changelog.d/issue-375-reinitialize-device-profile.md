### Fixes

- **`WhisperEngine.reinitialize` applies the device profile** (#375): like the `WhisperEngine(modelPath, backendConfig)` factory, it now fills the settings you left on automatic (backend, CPU threads, flash attention) from Kggml's measured profile for this device when `BackendConfig.useDeviceProfile` is `true`, and `engine.backendConfig` reports what was actually loaded. Before, a reload (for example `WhisperBackgroundFallback` returning an iOS app to the foreground with `AUTO`) silently dropped the profile the engine was opened with. `LlamaEngine` and `DiffusionEngine` have no reload path and are unaffected.

### Upgrading

- `WhisperEngine.reinitialize(backendConfig)` now applies the device profile by default (#375). To reload with the configuration exactly as given, as before, pass `backendConfig.copy(useDeviceProfile = false)`.
