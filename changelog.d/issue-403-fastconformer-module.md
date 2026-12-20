### New APIs

- **`kggml-transcribe-fastconformer`** (#403): a new optional, experimental add-on of `kggml-transcribe` that runs NVIDIA's FastConformer models (Nemotron 3.5 ASR streaming, Parakeet TDT v3) in `TranscribeEngine`. Add `com.donfuldauer:kggml-transcribe-fastconformer` and call `FastConformer.install()` once before loading such a model; without it the model fails to load with a `ModelLoadException` naming the module.
- **Stream chunk size** (#403): `TranscribeEngineOptions.streamChunkMs` picks the chunk size a cache-aware streaming model encodes per step (Nemotron 3.5 ASR: 1120, 560, 320 or 80 ms; smaller is faster to commit, larger more accurate), and `TranscribeModelInfo.streamChunkSizesMs` lists the sizes a model offers. A size the model does not offer fails the engine's construction with `InvalidInputException`.

### Upgrading

- **`TranscribeEngineOptions` and `TranscribeModelInfo` gained a property** (#403; experimental, new in this release): code compiled against a 0.6.0 snapshot that calls their constructors or `copy` must be recompiled; source that names its arguments, or leaves the new ones at their defaults, needs no change.

### Internal

- **FastConformer benchmarks** (#403): the extended benchmark set runs Nemotron 3.5 ASR streaming and Parakeet TDT v3 (Q4_K_M) through `TranscribeEngine`, next to the Whisper and Moonshine scenarios on the same clip.
