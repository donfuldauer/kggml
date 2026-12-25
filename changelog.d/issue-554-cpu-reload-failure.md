### New APIs

- **Wait until Whisper has left the GPU in the background (`kggml-whisper`, experimental):** when the reload on the CPU fails, the engine stays on the GPU, which iOS revokes from background apps. `WhisperBackgroundFallback.awaitReady()` waits for a switch that is under way and throws its failure, so an app can show the error instead of transcribing. On iOS, `WhisperBackgroundFallback.observeAppLifecycle()` lets a controller you created follow the app lifecycle. (#554)
