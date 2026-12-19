# Kggml

Kggml is a modular on-device AI SDK for Kotlin Multiplatform (Android, iOS and JVM desktop) wrapping `ggml`:
`whisper.cpp` (speech-to-text), `llama.cpp` and `libmtmd` (text generation and vision-language models) and
`stable-diffusion.cpp` (image generation, and ESRGAN upscaling in the optional `kggml-upscaler`), and `transcribe.cpp`
(Moonshine streaming speech-to-text in the optional `kggml-transcribe`). Every engine links the single shared
`kggml-runtime`; add only the modules your app needs, version-aligned by the `com.donfuldauer:kggml-bom` BOM. Start with `kggml-core-api`, which holds the
types shared by every engine. The optional pure-Kotlin modules are `kggml-model-manager` (downloads, model
inspection, caches) and `kggml-audio` (microphone capture as a `Flow` for `WhisperEngine.transcribeStream`).
