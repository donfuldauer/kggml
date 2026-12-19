### Internal

- **transcribe.cpp native layer** (#402): `libkggml_transcribe`, the pinned transcribe.cpp runtime with its Moonshine
  streaming model family behind a `kggml_transcribe_*` C ABI, linked against `:kggml-runtime`'s ggml, is built and
  tested on Linux, macOS and Windows. It is not published yet: the Kotlin `TranscribeEngine` follows.
