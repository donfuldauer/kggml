# Module kggml-transcribe-fastconformer

Optional model-family add-on for `kggml-transcribe` (#403): transcribe.cpp's FastConformer family (GGUF architecture `parakeet`), which runs NVIDIA's Nemotron 3.5 ASR streaming and Parakeet TDT v3 models, as its own native library (`libkggml_transcribe_fastconformer`), so apps for other model families do not ship it. Add it and call `FastConformer.install()` once, before creating a `TranscribeEngine` for such a model. Experimental (`@ExperimentalKggmlApi`).
