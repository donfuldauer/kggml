### Fixes

- **`WhisperEngine.observeAppLifecycle` notices an app that is already in the background (iOS, `kggml-whisper`):** when the app went to the background while the model was still loading, the engine stayed on the GPU, where iOS can abort the app. Called on the main thread, `observeAppLifecycle` now checks the app's state and queues the switch to the CPU before it returns, ahead of the first transcription. On another thread the check is posted to the main thread, so a transcription started right away may still begin on the GPU: call it on the main thread. (#551)
