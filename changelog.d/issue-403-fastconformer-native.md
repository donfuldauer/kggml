### Platforms & distribution

- **FastConformer native add-on** (#403): `libkggml_transcribe_fastconformer` holds transcribe.cpp's `parakeet` family (NVIDIA FastConformer: Parakeet TDT v3, the cache-aware streaming Nemotron 3.5 ASR) as an add-on to `libkggml_transcribe`, so apps that use only Moonshine do not ship its ~460 KB (Android arm64-v8a). It registers with the engine at run time; a FastConformer model loaded without it fails with an error naming `com.donfuldauer:kggml-transcribe-fastconformer` and `FastConformer.install()`. The Kotlin module comes in a follow-up pull request.

### New APIs

- **Stream chunk size of FastConformer models** (#403): the `kggml_transcribe` C ABI lists the chunk sizes a cache-aware streaming model was trained for (`kggml_transcribe_stream_chunk_count` / `_stream_chunk_ms`; Nemotron 3.5 ASR: 1120, 560, 320 and 80 ms) and `kggml_transcribe_stream_begin` takes one (`chunk_ms`, -1 for the model's default).
