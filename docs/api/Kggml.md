# Kggml

Kggml is a modular on-device AI SDK for Kotlin Multiplatform (Android, iOS and JVM desktop) wrapping `ggml`:
`whisper.cpp` (speech-to-text), `llama.cpp` and `libmtmd` (text generation and vision-language models) and
`stable-diffusion.cpp` (image generation). Every engine links the single shared `kggml-runtime`; add only the modules
your app needs, version-aligned by the `com.donfuldauer:kggml-bom` BOM. Start with `kggml-core-api`, which holds the
types shared by every engine.
